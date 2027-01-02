//! Streaming OpenWakeWord multi-wake-word inference engine (`OWW1` v1).
//!
//! Pipeline (16 kHz mono PCM):
//! 1. **Mel-Spectrogram frontend**: 512-pt FFT (`hop = 160`, centered Hann-400 window) +
//!    32-band Slaney Mel filterbank + `10 * log10` top-80 dB clip + `x / 10 + 2` normalization.
//! 2. **Google Speech Embedding backbone**: 20-layer Conv2d (`[1, 76, 32] -> [96]`) with
//!    clipped LeakyReLU (`max(leaky_relu(x, 0.2), -0.4)`) and 5 MaxPool2d stages, stepped every
//!    8 mel frames (`80 ms` = `1280` samples).
//! 3. **Wake-Word Classifier Heads**: N bundled 3-layer MLPs (`[16, 96] = 1536 -> H -> H -> 1`)
//!    with optional LayerNorm and optional 2-stage conditional verifier MLP (e.g. `hey_jarvis`,
//!    `alexa`, `hey_mycroft`).

use tensa_zoo_rt::audio::{Fft512, N_BINS, N_FFT};
use tensa_zoo_rt::binary::BinaryReader;
use tensa_zoo_rt::conv::{Conv2dParams, conv2d_f32};
use tensa_zoo_rt::math::{log10_fast, sigmoid};
use tensa_zoo_rt::norm::layer_norm_inplace;
use tensa_zoo_rt::quant::{dequant_row_q8, linear_q8_per_channel_vec};
use tensa_zoo_rt::simd::{dot_f32, linear_vec};

/// Expected input audio sample rate (`16_000` Hz mono PCM).
pub const SAMPLE_RATE: u32 = 16_000;
/// Streaming step size in samples (`1280` samples = `80 ms` = `8` mel frames).
pub const CHUNK_SAMPLES: usize = 1280;
/// Streaming step duration in milliseconds (`80 ms`).
pub const CHUNK_MS: u32 = 80;
/// STFT hop length in samples (`160` = `10 ms`).
const STFT_HOP: usize = 160;
/// Lookback PCM context samples kept before each 1280-sample chunk (`3 * 160 = 480`).
const PCM_LOOKBACK: usize = 480;
/// Total PCM samples per 8-frame STFT batch (`480 + 1280 = 1760`).
const STFT_BATCH_SAMPLES: usize = PCM_LOOKBACK + CHUNK_SAMPLES;
/// Number of Mel frequency bins (`32`).
pub const MEL_BINS: usize = 32;
/// Number of Mel frames consumed by the Google Speech Embedding backbone (`76`).
pub const EMBED_WINDOW_FRAMES: usize = 76;
/// Number of new Mel frames produced per 80 ms step (`8`).
pub const EMBED_STEP_FRAMES: usize = 8;
/// Speech embedding vector dimensionality (`96`).
pub const EMBED_DIM: usize = 96;
/// Default number of stacked embedding frames per classifier head (`16`).
pub const CLASSIFIER_FRAMES: usize = 16;

/// Weight storage precision inside an `OWW1` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    /// Full 32-bit floating-point weights.
    Fp32 = 0,
    /// IEEE 754 half-precision FP16 weights (dequantized to FP32 on load).
    Fp16 = 1,
    /// Per-output-channel symmetric INT8 weights (`f16` scales + `i8` payload).
    Int8 = 2,
}

impl WeightPrecision {
    fn from_u16(code: u16) -> Result<Self, &'static str> {
        match code {
            0 => Ok(Self::Fp32),
            1 => Ok(Self::Fp16),
            2 => Ok(Self::Int8),
            _ => Err("OWW1: unsupported weight precision"),
        }
    }
}

/// Matrix stored either as FP32 or per-channel symmetric INT8.
#[derive(Debug, Clone)]
enum LinearWeight {
    F32 {
        data: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
    },
    Q8 {
        w_i8: Vec<i8>,
        scales: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl LinearWeight {
    fn read(
        r: &mut BinaryReader<'_>,
        prec: WeightPrecision,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, &'static str> {
        let total = out_dim
            .checked_mul(in_dim)
            .ok_or("OWW1: matrix dimension overflow")?;
        match prec {
            WeightPrecision::Fp32 => Ok(Self::F32 {
                data: r.vec_f32(total)?,
                out_dim,
                in_dim,
            }),
            WeightPrecision::Fp16 => Ok(Self::F32 {
                data: r.vec_f16_as_f32(total)?,
                out_dim,
                in_dim,
            }),
            WeightPrecision::Int8 => {
                let scales = r.vec_f16_as_f32(out_dim)?;
                let raw = r.take(total)?;
                let mut w_i8 = Vec::with_capacity(total);
                for &b in raw {
                    w_i8.push(b as i8);
                }
                Ok(Self::Q8 {
                    w_i8,
                    scales,
                    out_dim,
                    in_dim,
                })
            }
        }
    }

    fn run(&self, x: &[f32], bias: &[f32], out: &mut [f32]) {
        match self {
            Self::F32 {
                data,
                out_dim,
                in_dim,
            } => {
                linear_vec(x, *in_dim, data, *out_dim, bias, out);
            }
            Self::Q8 {
                w_i8,
                scales,
                out_dim,
                in_dim,
            } => {
                linear_q8_per_channel_vec(x, *in_dim, w_i8, scales, *out_dim, Some(bias), out);
            }
        }
    }
}

fn read_conv_weight_f32(
    r: &mut BinaryReader<'_>,
    prec: WeightPrecision,
    out_c: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = out_c
        .checked_mul(cols)
        .ok_or("OWW1: conv weight dimension overflow")?;
    match prec {
        WeightPrecision::Fp32 => r.vec_f32(total),
        WeightPrecision::Fp16 => r.vec_f16_as_f32(total),
        WeightPrecision::Int8 => {
            let scales = r.vec_f16_as_f32(out_c)?;
            let raw = r.take(total)?;
            let mut dst = vec![0.0f32; total];
            let mut row_i8 = vec![0i8; cols];
            for (oc, &scale) in scales.iter().enumerate() {
                let off = oc * cols;
                for (d, &b) in row_i8.iter_mut().zip(&raw[off..off + cols]) {
                    *d = b as i8;
                }
                dequant_row_q8(&row_i8, scale, &mut dst[off..off + cols]);
            }
            Ok(dst)
        }
    }
}

#[derive(Debug, Clone)]
struct ConvLayerWeights {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    out_c: usize,
    in_c: usize,
    kh: usize,
    kw: usize,
    pad_h: usize,
    pad_w: usize,
}

#[derive(Debug, Clone)]
struct MlpHead {
    hidden_dim: usize,
    fc1_w: LinearWeight,
    fc1_b: Vec<f32>,
    ln1: Option<(Vec<f32>, Vec<f32>)>,
    fc2_w: LinearWeight,
    fc2_b: Vec<f32>,
    ln2: Option<(Vec<f32>, Vec<f32>)>,
    fc3_w: Vec<f32>,
    fc3_b: f32,
}

impl MlpHead {
    fn read(
        r: &mut BinaryReader<'_>,
        prec: WeightPrecision,
        in_dim: usize,
    ) -> Result<Self, &'static str> {
        let hidden_dim = usize::from(r.u16()?);
        if hidden_dim == 0 || hidden_dim > 2048 {
            return Err("OWW1: invalid MLP hidden_dim");
        }
        let has_ln = r.u8()? != 0;
        let fc1_w = LinearWeight::read(r, prec, hidden_dim, in_dim)?;
        let fc1_b = r.vec_f32(hidden_dim)?;
        let ln1 = if has_ln {
            Some((r.vec_f32(hidden_dim)?, r.vec_f32(hidden_dim)?))
        } else {
            None
        };
        let fc2_w = LinearWeight::read(r, prec, hidden_dim, hidden_dim)?;
        let fc2_b = r.vec_f32(hidden_dim)?;
        let ln2 = if has_ln {
            Some((r.vec_f32(hidden_dim)?, r.vec_f32(hidden_dim)?))
        } else {
            None
        };
        let fc3_w = r.vec_f32(hidden_dim)?;
        let fc3_b = r.f32()?;
        Ok(Self {
            hidden_dim,
            fc1_w,
            fc1_b,
            ln1,
            fc2_w,
            fc2_b,
            ln2,
            fc3_w,
            fc3_b,
        })
    }

    fn forward(&self, x: &[f32], buf_a: &mut Vec<f32>, buf_b: &mut Vec<f32>) -> f32 {
        let h = self.hidden_dim;
        buf_a.resize(h, 0.0);
        buf_b.resize(h, 0.0);

        self.fc1_w.run(x, &self.fc1_b, &mut buf_a[..h]);
        if let Some((w, b)) = &self.ln1 {
            layer_norm_inplace(&mut buf_a[..h], Some(w), Some(b), 1e-5);
        }
        for v in &mut buf_a[..h] {
            if *v < 0.0 {
                *v = 0.0;
            }
        }

        self.fc2_w.run(&buf_a[..h], &self.fc2_b, &mut buf_b[..h]);
        if let Some((w, b)) = &self.ln2 {
            layer_norm_inplace(&mut buf_b[..h], Some(w), Some(b), 1e-5);
        }
        for v in &mut buf_b[..h] {
            if *v < 0.0 {
                *v = 0.0;
            }
        }

        let logit = dot_f32(&buf_b[..h], &self.fc3_w) + self.fc3_b;
        sigmoid(logit)
    }
}

#[derive(Debug, Clone)]
struct WakeWordHead {
    name: String,
    embed_frames: usize,
    primary: MlpHead,
    verifier: Option<(f32, MlpHead)>,
}

/// Static embedding CNN specification (20 Conv2d layers matching `embedding_model.onnx`).
/// Tuple: `(out_c, in_c, kh, kw, pad_h, pad_w, has_bias)`.
const EMB_LAYER_SPECS: [(usize, usize, usize, usize, usize, usize, bool); 20] = [
    (24, 1, 3, 3, 0, 1, true),   // conv2d_0
    (24, 24, 1, 3, 0, 1, true),  // conv2d_1
    (24, 24, 3, 1, 0, 0, true),  // conv2d_2 -> MaxPool(2,2)
    (48, 24, 1, 3, 0, 1, true),  // conv2d_3
    (48, 48, 3, 1, 0, 0, true),  // conv2d_4
    (48, 48, 1, 3, 0, 1, true),  // conv2d_5
    (48, 48, 3, 1, 0, 0, true),  // conv2d_6 -> MaxPool(1,2)
    (72, 48, 1, 3, 0, 1, true),  // conv2d_7
    (72, 72, 3, 1, 0, 0, true),  // conv2d_8
    (72, 72, 1, 3, 0, 1, true),  // conv2d_9
    (72, 72, 3, 1, 0, 0, true),  // conv2d_10 -> MaxPool(2,2)
    (96, 72, 1, 3, 0, 1, true),  // conv2d_11
    (96, 96, 3, 1, 0, 0, true),  // conv2d_12
    (96, 96, 1, 3, 0, 1, true),  // conv2d_13
    (96, 96, 3, 1, 0, 0, true),  // conv2d_14 -> MaxPool(1,2)
    (96, 96, 1, 3, 0, 1, true),  // conv2d_15
    (96, 96, 3, 1, 0, 0, true),  // conv2d_16
    (96, 96, 1, 3, 0, 1, true),  // conv2d_17
    (96, 96, 3, 1, 0, 0, true),  // conv2d_18 -> MaxPool(2,2)
    (96, 96, 3, 1, 0, 0, false), // conv2d_19 (linear output)
];

/// Parsed `OWW1` multi-wake-word model weights (Mel frontend + shared embedding CNN + N heads).
#[derive(Debug, Clone)]
pub struct OpenWakeWordWeights {
    /// Weight precision stored in the `.oww` binary.
    pub precision: WeightPrecision,
    /// Expected audio sample rate (`16000`).
    pub sample_rate: u32,
    stft_window: [f32; N_FFT],
    mel_w_t: Vec<f32>, // [MEL_BINS, N_BINS] = [32, 257]
    emb_convs: Vec<ConvLayerWeights>,
    heads: Vec<WakeWordHead>,
    max_embed_frames: usize,
}

impl OpenWakeWordWeights {
    /// Parses an `OWW1` v1 checkpoint from a byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        let magic = r.take(4)?;
        if magic != b"OWW1" {
            return Err("OWW1: invalid magic bytes");
        }
        let version = r.u16()?;
        if version != 1 {
            return Err("OWW1: unsupported format version");
        }
        let precision = WeightPrecision::from_u16(r.u16()?)?;
        let sample_rate = r.u32()?;
        if sample_rate != SAMPLE_RATE {
            return Err("OWW1: only 16 kHz sample rate is supported");
        }
        let num_heads = usize::from(r.u16()?);
        if num_heads == 0 || num_heads > 64 {
            return Err("OWW1: invalid wake word head count");
        }
        let _flags = r.u16()?;

        // Section 1: STFT window [512] + transposed Mel filterbank [32, 257]
        let win_vec = r.vec_f16_as_f32(N_FFT)?;
        let mut stft_window = [0.0f32; N_FFT];
        stft_window.copy_from_slice(&win_vec);
        let mel_w_t = r.vec_f16_as_f32(MEL_BINS * N_BINS)?;

        // Section 2: 20 Conv2d layers of the Google Speech Embedding backbone
        let mut emb_convs = Vec::with_capacity(EMB_LAYER_SPECS.len());
        for &(out_c, in_c, kh, kw, pad_h, pad_w, has_bias) in &EMB_LAYER_SPECS {
            let cols = in_c * kh * kw;
            let weight = read_conv_weight_f32(&mut r, precision, out_c, cols)?;
            let bias = if has_bias {
                Some(r.vec_f32(out_c)?)
            } else {
                None
            };
            emb_convs.push(ConvLayerWeights {
                weight,
                bias,
                out_c,
                in_c,
                kh,
                kw,
                pad_h,
                pad_w,
            });
        }

        // Section 3: Wake-word classifier heads
        let mut heads = Vec::with_capacity(num_heads);
        let mut max_embed_frames = CLASSIFIER_FRAMES;
        for _ in 0..num_heads {
            let name = r.string_u16()?;
            let embed_frames = usize::from(r.u16()?);
            if embed_frames == 0 || embed_frames > 64 {
                return Err("OWW1: invalid embed_frames in wake word head");
            }
            if embed_frames > max_embed_frames {
                max_embed_frames = embed_frames;
            }
            let in_dim = embed_frames * EMBED_DIM;
            let has_verifier = r.u8()? != 0;
            let verifier_threshold = if has_verifier { r.f32()? } else { 0.5 };
            let primary = MlpHead::read(&mut r, precision, in_dim)?;
            let verifier = if has_verifier {
                Some((
                    verifier_threshold,
                    MlpHead::read(&mut r, precision, in_dim)?,
                ))
            } else {
                None
            };
            heads.push(WakeWordHead {
                name,
                embed_frames,
                primary,
                verifier,
            });
        }

        Ok(Self {
            precision,
            sample_rate,
            stft_window,
            mel_w_t,
            emb_convs,
            heads,
            max_embed_frames,
        })
    }

    /// Number of bundled wake-word heads.
    #[must_use]
    pub fn wake_word_count(&self) -> usize {
        self.heads.len()
    }

    /// Names of all bundled wake-word heads in output score order.
    #[must_use]
    pub fn wake_word_names(&self) -> Vec<&str> {
        self.heads.iter().map(|h| h.name.as_str()).collect()
    }
}

/// Pure-Rust streaming multi-wake-word OpenWakeWord engine.
#[derive(Debug)]
pub struct OpenWakeWordEngine {
    weights: OpenWakeWordWeights,
    fft: Fft512,
    /// Streaming PCM buffer: always retains `PCM_LOOKBACK` (480) samples of history
    /// followed by incoming unprocessed samples.
    pcm_buf: Vec<f32>,
    /// Sliding Mel-spectrogram window `[EMBED_WINDOW_FRAMES, MEL_BINS]` (76 x 32).
    mel_buf: Vec<f32>,
    /// Sliding speech embedding window `[max_embed_frames, EMBED_DIM]` (16 x 96).
    embed_buf: Vec<f32>,
    /// Precomputed steady-state silence embedding (`mel = -8.0`) used by `reset()`.
    silence_embed: [f32; EMBED_DIM],
    /// Most recent per-wake-word probabilities `[0, 1]`.
    last_scores: Vec<f32>,
    /// Reusable scratch buffers to keep steady-state inference allocation-free.
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    conv_scratch: Vec<f32>,
    mlp_a: Vec<f32>,
    mlp_b: Vec<f32>,
    power_spec: [f32; N_BINS],
    frame_buf: [f32; N_FFT],
    fft_re: [f32; N_BINS],
    fft_im: [f32; N_BINS],
    new_mels: [f32; EMBED_STEP_FRAMES * MEL_BINS],
    new_embed: [f32; EMBED_DIM],
}

impl OpenWakeWordEngine {
    /// Parses an `OWW1` checkpoint and initializes a streaming engine.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        Ok(Self::from_weights(OpenWakeWordWeights::from_bytes(bytes)?))
    }

    /// Creates a streaming engine from pre-parsed weights.
    #[must_use]
    pub fn from_weights(weights: OpenWakeWordWeights) -> Self {
        let num_heads = weights.heads.len();
        let max_emb = weights.max_embed_frames;
        let mut engine = Self {
            weights,
            fft: Fft512::new(),
            pcm_buf: Vec::with_capacity(STFT_BATCH_SAMPLES * 2),
            mel_buf: vec![-8.0f32; EMBED_WINDOW_FRAMES * MEL_BINS],
            embed_buf: vec![0.0f32; max_emb * EMBED_DIM],
            silence_embed: [0.0f32; EMBED_DIM],
            last_scores: vec![0.0f32; num_heads],
            buf_a: Vec::with_capacity(24 * 74 * 32),
            buf_b: Vec::with_capacity(24 * 74 * 32),
            conv_scratch: Vec::with_capacity(32768),
            mlp_a: Vec::with_capacity(256),
            mlp_b: Vec::with_capacity(256),
            power_spec: [0.0f32; N_BINS],
            frame_buf: [0.0f32; N_FFT],
            fft_re: [0.0f32; N_BINS],
            fft_im: [0.0f32; N_BINS],
            new_mels: [0.0f32; EMBED_STEP_FRAMES * MEL_BINS],
            new_embed: [0.0f32; EMBED_DIM],
        };
        // Precompute the exact steady-state silence embedding once so `reset()` starts
        // in the same state as continuous ambient silence (zero warmup false triggers).
        engine.mel_buf.fill(-8.0);
        engine.run_embedding_cnn();
        engine.silence_embed = engine.new_embed;
        engine.reset();
        engine
    }

    /// Resets the streaming PCM ring, Mel window, and embedding history buffers.
    pub fn reset(&mut self) {
        self.pcm_buf.clear();
        self.pcm_buf.resize(PCM_LOOKBACK, 0.0);
        self.mel_buf.fill(-8.0);
        for chunk in self.embed_buf.as_chunks_mut::<EMBED_DIM>().0 {
            chunk.copy_from_slice(&self.silence_embed);
        }
        self.last_scores.fill(0.0);
    }

    /// Number of bundled wake-word models.
    #[must_use]
    pub fn wake_word_count(&self) -> usize {
        self.weights.heads.len()
    }

    /// Names of all bundled wake-word models in output score order.
    #[must_use]
    pub fn wake_word_names(&self) -> Vec<&str> {
        self.weights.wake_word_names()
    }

    /// Most recently computed per-wake-word probabilities `[0, 1]`.
    #[must_use]
    pub fn last_scores(&self) -> &[f32] {
        &self.last_scores
    }

    /// Appends arbitrary 16 kHz mono PCM (`[-1.0, 1.0]`) to the streaming buffer, executes
    /// every complete 80 ms (`1280`-sample) frame through Mel -> Embedding -> all wake-word
    /// heads, and returns the peak probability per wake word observed during this call.
    ///
    /// If fewer than `1280` samples have accumulated since the last step, returns the most
    /// recent scores without advancing the embedding buffer.
    pub fn process_pcm(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.pcm_buf.extend_from_slice(pcm_16k);
        let n_heads = self.weights.heads.len();
        let mut peak = vec![0.0f32; n_heads];
        let mut ran_any = false;

        let mut offset = 0usize;
        while self.pcm_buf.len() - offset >= STFT_BATCH_SAMPLES {
            self.step_80ms(offset);
            for (p, &s) in peak.iter_mut().zip(&self.last_scores) {
                if s > *p {
                    *p = s;
                }
            }
            offset += CHUNK_SAMPLES;
            ran_any = true;
        }

        if offset > 0 {
            self.pcm_buf.drain(..offset);
        }

        if ran_any {
            peak
        } else {
            self.last_scores.clone()
        }
    }

    /// Appends arbitrary 16 kHz mono PCM and returns flattened frame-by-frame probabilities
    /// `[num_steps * wake_word_count]` for every complete 80 ms step executed during this call.
    pub fn process_pcm_timeline(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.pcm_buf.extend_from_slice(pcm_16k);
        let n_heads = self.weights.heads.len();
        let avail = self.pcm_buf.len().saturating_sub(PCM_LOOKBACK);
        let n_steps = avail / CHUNK_SAMPLES;
        let mut timeline = Vec::with_capacity(n_steps * n_heads);

        let mut offset = 0usize;
        while self.pcm_buf.len() - offset >= STFT_BATCH_SAMPLES {
            self.step_80ms(offset);
            timeline.extend_from_slice(&self.last_scores);
            offset += CHUNK_SAMPLES;
        }

        if offset > 0 {
            self.pcm_buf.drain(..offset);
        }
        timeline
    }

    /// Resets the engine, scores an entire 16 kHz mono PCM utterance (flushing any partial
    /// trailing chunk with zero-padding), and returns the peak probability per wake word.
    pub fn score_pcm(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.reset();
        let mut peak = self.process_pcm(pcm_16k);
        // Flush any remaining audio + 240 ms trailing silence so utterance-end wake words
        // have full 76-frame Mel context and complete the final 80 ms step.
        let rem = self.pcm_buf.len().saturating_sub(PCM_LOOKBACK);
        let pad_len = if rem > 0 {
            (CHUNK_SAMPLES - rem) + CHUNK_SAMPLES * 2
        } else {
            CHUNK_SAMPLES * 2
        };
        let tail = vec![0.0f32; pad_len];
        let tail_peak = self.process_pcm(&tail);
        for (p, &s) in peak.iter_mut().zip(&tail_peak) {
            if s > *p {
                *p = s;
            }
        }
        peak
    }

    /// Executes a single 80 ms streaming step starting at `pcm_offset` in `self.pcm_buf`.
    fn step_80ms(&mut self, pcm_offset: usize) {
        // 1. Compute 8 Mel frames from 1760 PCM samples (scaled to official int16 range).
        self.compute_mel_8frames(pcm_offset);

        // Shift sliding 76-frame mel window left by 8 frames and append the 8 new frames.
        let shift = EMBED_STEP_FRAMES * MEL_BINS;
        let total_mel = EMBED_WINDOW_FRAMES * MEL_BINS;
        self.mel_buf.copy_within(shift..total_mel, 0);
        self.mel_buf[total_mel - shift..total_mel].copy_from_slice(&self.new_mels);

        // 2. Run 20-layer Google Speech Embedding CNN: [1, 76, 32] -> [96].
        self.run_embedding_cnn();

        // Shift sliding embedding window left by 1 frame and append the new 96-d embedding.
        let total_emb = self.weights.max_embed_frames * EMBED_DIM;
        self.embed_buf.copy_within(EMBED_DIM..total_emb, 0);
        self.embed_buf[total_emb - EMBED_DIM..total_emb].copy_from_slice(&self.new_embed);

        // 3. Score every bundled wake-word MLP head.
        let max_emb = self.weights.max_embed_frames;
        for (idx, head) in self.weights.heads.iter().enumerate() {
            let start_frame = max_emb - head.embed_frames;
            let feat = &self.embed_buf[start_frame * EMBED_DIM..total_emb];
            let p1 = head.primary.forward(feat, &mut self.mlp_a, &mut self.mlp_b);
            let score = if let Some((thresh, verifier)) = &head.verifier {
                if p1 >= *thresh {
                    verifier.forward(feat, &mut self.mlp_a, &mut self.mlp_b)
                } else {
                    p1
                }
            } else {
                p1
            };
            self.last_scores[idx] = score;
        }
    }

    /// Computes 8 Mel-spectrogram frames matching `melspectrogram.onnx` + `x / 10.0 + 2.0`.
    fn compute_mel_8frames(&mut self, pcm_offset: usize) {
        let mut max_db = f32::NEG_INFINITY;
        // Official OpenWakeWord feeds 16-bit signed integer PCM cast to float32 (`[-32768, 32767]`).
        const INT16_SCALE: f32 = 32768.0;

        for t in 0..EMBED_STEP_FRAMES {
            let start = pcm_offset + t * STFT_HOP;
            let slice = &self.pcm_buf[start..start + N_FFT];
            for (dst, (&s, &w)) in self
                .frame_buf
                .iter_mut()
                .zip(slice.iter().zip(self.weights.stft_window.iter()))
            {
                *dst = s * INT16_SCALE * w;
            }
            self.fft
                .rfft(&self.frame_buf, &mut self.fft_re, &mut self.fft_im);

            for k in 0..N_BINS {
                let re = self.fft_re[k];
                let im = self.fft_im[k];
                self.power_spec[k] = re * re + im * im;
            }

            let out_row = &mut self.new_mels[t * MEL_BINS..(t + 1) * MEL_BINS];
            for (m, dst) in out_row.iter_mut().enumerate() {
                let filter = &self.weights.mel_w_t[m * N_BINS..(m + 1) * N_BINS];
                let energy = dot_f32(&self.power_spec, filter).max(1e-10);
                let db = 10.0 * log10_fast(energy);
                if db > max_db {
                    max_db = db;
                }
                *dst = db;
            }
        }

        let floor_db = max_db - 80.0;
        for v in &mut self.new_mels {
            let clamped = if *v < floor_db { floor_db } else { *v };
            *v = clamped * 0.1 + 2.0;
        }
    }

    /// Runs the 20-layer Google Speech Embedding CNN (`[1, 76, 32] -> [96]`).
    fn run_embedding_cnn(&mut self) {
        let mut h = EMBED_WINDOW_FRAMES; // 76
        let mut w = MEL_BINS; // 32

        // Layer 0 reads directly from `self.mel_buf` -> `self.buf_a`
        let l0 = &self.weights.emb_convs[0];
        let p0 = Conv2dParams {
            in_channels: l0.in_c,
            out_channels: l0.out_c,
            in_h: h,
            in_w: w,
            kernel_h: l0.kh,
            kernel_w: l0.kw,
            stride_h: 1,
            stride_w: 1,
            pad_h: l0.pad_h,
            pad_w: l0.pad_w,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let (oh, ow) = p0.out_hw();
        self.buf_a.resize(l0.out_c * oh * ow, 0.0);
        conv2d_f32(
            &self.mel_buf,
            &l0.weight,
            l0.bias.as_deref(),
            p0,
            &mut self.buf_a,
            &mut self.conv_scratch,
        );
        clipped_leaky_relu_inplace(&mut self.buf_a);
        h = oh;
        w = ow;

        // Current activation tensor lives in `buf_a` when `in_a == true`, else `buf_b`.
        let mut in_a = true;

        for layer_idx in 1..20 {
            let layer = &self.weights.emb_convs[layer_idx];
            let p = Conv2dParams {
                in_channels: layer.in_c,
                out_channels: layer.out_c,
                in_h: h,
                in_w: w,
                kernel_h: layer.kh,
                kernel_w: layer.kw,
                stride_h: 1,
                stride_w: 1,
                pad_h: layer.pad_h,
                pad_w: layer.pad_w,
                dilation_h: 1,
                dilation_w: 1,
                groups: 1,
            };
            let (oh, ow) = p.out_hw();
            let out_len = layer.out_c * oh * ow;

            if in_a {
                self.buf_b.resize(out_len, 0.0);
                conv2d_f32(
                    &self.buf_a,
                    &layer.weight,
                    layer.bias.as_deref(),
                    p,
                    &mut self.buf_b,
                    &mut self.conv_scratch,
                );
                if layer_idx < 19 {
                    clipped_leaky_relu_inplace(&mut self.buf_b);
                }
            } else {
                self.buf_a.resize(out_len, 0.0);
                conv2d_f32(
                    &self.buf_b,
                    &layer.weight,
                    layer.bias.as_deref(),
                    p,
                    &mut self.buf_a,
                    &mut self.conv_scratch,
                );
                if layer_idx < 19 {
                    clipped_leaky_relu_inplace(&mut self.buf_a);
                }
            }
            in_a = !in_a;
            h = oh;
            w = ow;

            // Apply MaxPool2d after layers 2, 6, 10, 14, 18
            let pool_kh_kw = match layer_idx {
                2 | 10 | 18 => Some((2usize, 2usize)),
                6 | 14 => Some((1usize, 2usize)),
                _ => None,
            };
            if let Some((pkh, pkw)) = pool_kh_kw {
                let ph = h / pkh;
                let pw = w / pkw;
                let pool_len = layer.out_c * ph * pw;
                if in_a {
                    self.buf_b.resize(pool_len, 0.0);
                    max_pool2d_chw(&self.buf_a, layer.out_c, h, w, pkh, pkw, &mut self.buf_b);
                } else {
                    self.buf_a.resize(pool_len, 0.0);
                    max_pool2d_chw(&self.buf_b, layer.out_c, h, w, pkh, pkw, &mut self.buf_a);
                }
                in_a = !in_a;
                h = ph;
                w = pw;
            }
        }

        let final_buf = if in_a { &self.buf_a } else { &self.buf_b };
        self.new_embed.copy_from_slice(&final_buf[..EMBED_DIM]);
    }
}

/// Official `embedding_model.onnx` activation: `max(leaky_relu(x, 0.2), -0.4)`.
#[inline]
fn clipped_leaky_relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            let scaled = *v * 0.2;
            *v = if scaled < -0.4 { -0.4 } else { scaled };
        }
    }
}

/// Non-overlapping `kh x kw` MaxPool2d (`stride = (kh, kw)`) on `[C, H, W]`.
fn max_pool2d_chw(
    src: &[f32],
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    dst: &mut [f32],
) {
    let oh = h / kh;
    let ow = w / kw;
    let in_hw = h * w;
    let out_hw = oh * ow;
    for ch in 0..c {
        let s_ch = &src[ch * in_hw..(ch + 1) * in_hw];
        let d_ch = &mut dst[ch * out_hw..(ch + 1) * out_hw];
        for oy in 0..oh {
            let iy0 = oy * kh;
            let d_row = &mut d_ch[oy * ow..(oy + 1) * ow];
            for (ox, out_val) in d_row.iter_mut().enumerate() {
                let ix0 = ox * kw;
                let mut best = f32::NEG_INFINITY;
                for dy in 0..kh {
                    let row_off = (iy0 + dy) * w + ix0;
                    for dx in 0..kw {
                        let v = s_ch[row_off + dx];
                        if v > best {
                            best = v;
                        }
                    }
                }
                *out_val = best;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_magic_and_truncated_data() {
        assert!(OpenWakeWordWeights::from_bytes(b"NOPE").is_err());
        assert!(OpenWakeWordWeights::from_bytes(b"OWW1\x01\x00").is_err());
    }

    #[test]
    fn clipped_leaky_relu_matches_onnx_spec() {
        let mut xs = [-5.0, -2.0, -1.0, 0.0, 1.5];
        clipped_leaky_relu_inplace(&mut xs);
        assert!((xs[0] - (-0.4)).abs() < 1e-6);
        assert!((xs[1] - (-0.4)).abs() < 1e-6);
        assert!((xs[2] - (-0.2)).abs() < 1e-6);
        assert!((xs[3] - 0.0).abs() < 1e-6);
        assert!((xs[4] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn max_pool2d_1x2_and_2x2_exact() {
        let src = [1.0, 4.0, 2.0, 3.0, 9.0, 5.0, 6.0, 8.0];
        let mut dst22 = [0.0f32; 2];
        max_pool2d_chw(&src, 1, 2, 4, 2, 2, &mut dst22);
        assert_eq!(dst22, [9.0, 8.0]);

        let mut dst12 = [0.0f32; 4];
        max_pool2d_chw(&src, 1, 2, 4, 1, 2, &mut dst12);
        assert_eq!(dst12, [4.0, 3.0, 9.0, 8.0]);
    }
}
