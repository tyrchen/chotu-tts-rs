//! Pure-Rust, zero-allocation-per-chunk Silero VAD v5 (16 kHz) streaming engine backed by
//! `tensa-cpu-kernels` (`conv1d_f32`, `lstm_step_f32`, `dot_f32`, `sigmoid`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::conv::{Conv1dParams, conv1d_f32};
use tensa_zoo_rt::math::sigmoid;
use tensa_zoo_rt::rnn::lstm_step_f32;
use tensa_zoo_rt::simd::{dot_f32, relu_inplace};

/// Expected sample rate for Silero VAD v5 16 kHz checkpoints.
pub const SAMPLE_RATE: u32 = 16_000;
/// Streaming chunk size in samples (`32 ms @ 16 kHz`).
pub const CHUNK_SAMPLES: usize = 512;
/// Context samples prepended from the preceding chunk (`4 ms @ 16 kHz`).
pub const CONTEXT_SAMPLES: usize = 64;
/// Right-side reflect padding applied before STFT (`64` samples).
const REFLECT_PAD: usize = 64;
/// Total padded input length (`64 + 512 + 64 = 640`).
const PADDED_LEN: usize = CONTEXT_SAMPLES + CHUNK_SAMPLES + REFLECT_PAD;
/// STFT frame count `(640 - 256) / 128 + 1 = 4`.
const STFT_FRAMES: usize = 4;
/// LSTM hidden dimension.
const HIDDEN_DIM: usize = 128;

const MAGIC: &[u8; 4] = b"SVAD";
const FORMAT_VERSION: u16 = 1;

/// Compact `.svad` weight precision tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    /// IEEE-754 FP32 (`~1.24 MB`).
    Fp32 = 0,
    /// IEEE-754 FP16 (`~605 KB`).
    Fp16 = 1,
    /// Per-channel symmetric INT8 (`~308 KB`).
    Int8 = 2,
}

/// Detected speech interval in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechSegment {
    /// Inclusive start timestamp in milliseconds.
    pub start_ms: u32,
    /// Exclusive end timestamp in milliseconds.
    pub end_ms: u32,
}

/// Loaded Silero VAD v5 16 kHz model weights (unpacked into contiguous FP32 buffers for SIMD).
#[derive(Debug, Clone)]
pub struct SileroVadWeights {
    precision: WeightPrecision,
    stft_basis: Vec<f32>, // [258, 256]
    enc0_w: Vec<f32>,     // [128, 129, 3]
    enc0_b: Vec<f32>,     // [128]
    enc1_w: Vec<f32>,     // [64, 128, 3]
    enc1_b: Vec<f32>,     // [64]
    enc2_w: Vec<f32>,     // [64, 64, 3]
    enc2_b: Vec<f32>,     // [64]
    enc3_w: Vec<f32>,     // [128, 64, 3]
    enc3_b: Vec<f32>,     // [128]
    lstm_w_ih: Vec<f32>,  // [512, 128] (PyTorch gate order [i, f, g, o])
    lstm_w_hh: Vec<f32>,  // [512, 128]
    lstm_b: Vec<f32>,     // [512] (folded b_ih + b_hh)
    dec_w: Vec<f32>,      // [128]
    dec_b: f32,
}

impl SileroVadWeights {
    /// Parses a `.svad` binary buffer with full bounds checking.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("svad: invalid magic header");
        }
        let version = r.u16()?;
        if version != FORMAT_VERSION {
            return Err("svad: unsupported format version");
        }
        let precision = match r.u16()? {
            0 => WeightPrecision::Fp32,
            1 => WeightPrecision::Fp16,
            2 => WeightPrecision::Int8,
            _ => return Err("svad: unknown weight precision"),
        };
        let sr = r.u32()?;
        let chunk = usize::from(r.u16()?);
        let ctx = usize::from(r.u16()?);
        if sr != SAMPLE_RATE || chunk != CHUNK_SAMPLES || ctx != CONTEXT_SAMPLES {
            return Err("svad: unsupported sample rate or framing");
        }

        let stft_basis = read_matrix(&mut r, precision, 258, 256)?;
        let enc0_w = read_matrix(&mut r, precision, 128, 129 * 3)?;
        let enc0_b = r.vec_f32(128)?;
        let enc1_w = read_matrix(&mut r, precision, 64, 128 * 3)?;
        let enc1_b = r.vec_f32(64)?;
        let enc2_w = read_matrix(&mut r, precision, 64, 64 * 3)?;
        let enc2_b = r.vec_f32(64)?;
        let enc3_w = read_matrix(&mut r, precision, 128, 64 * 3)?;
        let enc3_b = r.vec_f32(128)?;
        let lstm_w_ih = read_matrix(&mut r, precision, 512, 128)?;
        let lstm_w_hh = read_matrix(&mut r, precision, 512, 128)?;
        let lstm_b = r.vec_f32(512)?;
        let dec_w = r.vec_f32(128)?;
        let dec_b = r.f32()?;

        Ok(Self {
            precision,
            stft_basis,
            enc0_w,
            enc0_b,
            enc1_w,
            enc1_b,
            enc2_w,
            enc2_b,
            enc3_w,
            enc3_b,
            lstm_w_ih,
            lstm_w_hh,
            lstm_b,
            dec_w,
            dec_b,
        })
    }

    /// Returns the weight precision recorded in the `.svad` header.
    #[must_use]
    pub const fn precision(&self) -> WeightPrecision {
        self.precision
    }
}

fn read_matrix(
    r: &mut BinaryReader<'_>,
    precision: WeightPrecision,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = rows.checked_mul(cols).ok_or("svad: matrix size overflow")?;
    match precision {
        WeightPrecision::Fp32 => r.vec_f32(total),
        WeightPrecision::Fp16 => r.vec_f16_as_f32(total),
        WeightPrecision::Int8 => {
            let scales = r.vec_f16_as_f32(rows)?;
            let raw = r.take(total)?;
            let mut out = Vec::with_capacity(total);
            for (row_idx, &scale) in scales.iter().enumerate() {
                let row = &raw[row_idx * cols..(row_idx + 1) * cols];
                for &q in row {
                    out.push(f32::from(q as i8) * scale);
                }
            }
            Ok(out)
        }
    }
}

/// Stateful streaming Silero VAD v5 engine with zero per-chunk heap allocations.
#[derive(Debug, Clone)]
pub struct SileroVadEngine {
    w: SileroVadWeights,
    context: [f32; CONTEXT_SAMPLES],
    h: [f32; HIDDEN_DIM],
    c: [f32; HIDDEN_DIM],
    // Reusable scratch workspaces
    padded: [f32; PADDED_LEN],
    stft_out: Vec<f32>, // [258 * 4]
    mag: Vec<f32>,      // [129 * 4]
    enc0_out: Vec<f32>, // [128 * 4]
    enc1_out: Vec<f32>, // [64 * 2]
    enc2_out: Vec<f32>, // [64 * 1]
    enc3_out: Vec<f32>, // [128 * 1]
    h_next: [f32; HIDDEN_DIM],
    c_next: [f32; HIDDEN_DIM],
    h_relu: [f32; HIDDEN_DIM],
    lstm_scratch: Vec<f32>, // [8 * 128]
}

impl SileroVadEngine {
    /// Creates a new engine from a `.svad` binary slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let w = SileroVadWeights::from_bytes(bytes)?;
        Ok(Self::from_weights(w))
    }

    /// Creates a new engine from parsed [`SileroVadWeights`].
    #[must_use]
    pub fn from_weights(w: SileroVadWeights) -> Self {
        Self {
            w,
            context: [0.0; CONTEXT_SAMPLES],
            h: [0.0; HIDDEN_DIM],
            c: [0.0; HIDDEN_DIM],
            padded: [0.0; PADDED_LEN],
            stft_out: vec![0.0; 258 * STFT_FRAMES],
            mag: vec![0.0; 129 * STFT_FRAMES],
            enc0_out: vec![0.0; 128 * 4],
            enc1_out: vec![0.0; 64 * 2],
            enc2_out: vec![0.0; 64],
            enc3_out: vec![0.0; 128],
            h_next: [0.0; HIDDEN_DIM],
            c_next: [0.0; HIDDEN_DIM],
            h_relu: [0.0; HIDDEN_DIM],
            lstm_scratch: vec![0.0; 8 * HIDDEN_DIM],
        }
    }

    /// Resets the streaming LSTM hidden state and 64-sample audio context.
    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    /// Returns the weight precision of the loaded model.
    #[must_use]
    pub const fn precision(&self) -> WeightPrecision {
        self.w.precision()
    }

    /// Runs one streaming 512-sample (32 ms @ 16 kHz) chunk and returns the speech probability
    /// in `[0.0, 1.0]`.
    ///
    /// Shorter final slices are zero-padded to 512 samples; longer slices use the first 512.
    pub fn process_chunk(&mut self, chunk: &[f32]) -> f32 {
        // 1. Prepend 64-sample context + copy 512-sample chunk (zero-padding if shorter)
        self.padded[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        let n = chunk.len().min(CHUNK_SAMPLES);
        self.padded[CONTEXT_SAMPLES..CONTEXT_SAMPLES + n].copy_from_slice(&chunk[..n]);
        if n < CHUNK_SAMPLES {
            self.padded[CONTEXT_SAMPLES + n..CONTEXT_SAMPLES + CHUNK_SAMPLES].fill(0.0);
        }
        // Save trailing 64 samples as context for the next chunk
        let base_len = CONTEXT_SAMPLES + CHUNK_SAMPLES;
        self.context
            .copy_from_slice(&self.padded[base_len - CONTEXT_SAMPLES..base_len]);

        // 2. Right-side ONNX reflect pad by 64 samples (edge not repeated)
        for i in 0..REFLECT_PAD {
            self.padded[base_len + i] = self.padded[base_len - 2 - i];
        }

        // 3. STFT Conv1d: [1, 640] -> [258, 4] (k=256, stride=128, pad=0)
        // Uses tensa-cpu-kernels' built-in zero-copy SIMD STFT fast path inside conv1d_f32.
        conv1d_f32(
            &self.padded,
            &self.w.stft_basis,
            None,
            Conv1dParams {
                in_channels: 1,
                out_channels: 258,
                in_len: PADDED_LEN,
                kernel_size: 256,
                stride: 128,
                padding: 0,
                dilation: 1,
                groups: 1,
            },
            &mut self.stft_out,
        );

        // Magnitude spectrum: sqrt(re^2 + im^2) -> [129, 4]
        for c in 0..129 {
            let re_row = &self.stft_out[c * STFT_FRAMES..(c + 1) * STFT_FRAMES];
            let im_row = &self.stft_out[(129 + c) * STFT_FRAMES..(129 + c + 1) * STFT_FRAMES];
            let mag_row = &mut self.mag[c * STFT_FRAMES..(c + 1) * STFT_FRAMES];
            for t in 0..STFT_FRAMES {
                let re = re_row[t];
                let im = im_row[t];
                mag_row[t] = re.mul_add(re, im * im).sqrt();
            }
        }

        // 4. Four Conv1d + ReLU encoder stages: [129,4] -> [128,4] -> [64,2] -> [64,1] -> [128,1]
        conv1d_f32(
            &self.mag,
            &self.w.enc0_w,
            Some(&self.w.enc0_b),
            Conv1dParams {
                in_channels: 129,
                out_channels: 128,
                in_len: 4,
                kernel_size: 3,
                stride: 1,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            &mut self.enc0_out,
        );
        relu_inplace(&mut self.enc0_out);

        conv1d_f32(
            &self.enc0_out,
            &self.w.enc1_w,
            Some(&self.w.enc1_b),
            Conv1dParams {
                in_channels: 128,
                out_channels: 64,
                in_len: 4,
                kernel_size: 3,
                stride: 2,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            &mut self.enc1_out,
        );
        relu_inplace(&mut self.enc1_out);

        conv1d_f32(
            &self.enc1_out,
            &self.w.enc2_w,
            Some(&self.w.enc2_b),
            Conv1dParams {
                in_channels: 64,
                out_channels: 64,
                in_len: 2,
                kernel_size: 3,
                stride: 2,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            &mut self.enc2_out,
        );
        relu_inplace(&mut self.enc2_out);

        conv1d_f32(
            &self.enc2_out,
            &self.w.enc3_w,
            Some(&self.w.enc3_b),
            Conv1dParams {
                in_channels: 64,
                out_channels: 128,
                in_len: 1,
                kernel_size: 3,
                stride: 1,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            &mut self.enc3_out,
        );
        relu_inplace(&mut self.enc3_out);

        // 5. Single-step LSTM (hidden_size = 128)
        lstm_step_f32(
            &self.enc3_out,
            &self.h,
            &self.c,
            &self.w.lstm_w_ih,
            &self.w.lstm_w_hh,
            Some(&self.w.lstm_b),
            None,
            &mut self.h_next,
            &mut self.c_next,
            &mut self.lstm_scratch,
        );
        self.h = self.h_next;
        self.c = self.c_next;

        // 6. Decoder head: ReLU(h) -> 1x1 Conv (dot + bias) -> Sigmoid
        self.h_relu = self.h;
        relu_inplace(&mut self.h_relu);
        let logit = dot_f32(&self.w.dec_w, &self.h_relu) + self.w.dec_b;
        sigmoid(logit)
    }

    /// Processes a full 16 kHz mono buffer in 512-sample chunks (32 ms step) and returns
    /// per-chunk speech probabilities alongside hysteresis-filtered speech segments.
    pub fn analyze_pcm(
        &mut self,
        pcm_16k: &[f32],
        threshold: f32,
        neg_threshold: f32,
        min_speech_ms: u32,
        min_silence_ms: u32,
    ) -> (Vec<f32>, Vec<SpeechSegment>) {
        self.reset();
        if pcm_16k.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let n_chunks = pcm_16k.len().div_ceil(CHUNK_SAMPLES);
        let mut probs = Vec::with_capacity(n_chunks);
        for chunk in pcm_16k.chunks(CHUNK_SAMPLES) {
            probs.push(self.process_chunk(chunk));
        }
        let segments = collect_segments(
            &probs,
            threshold,
            neg_threshold,
            min_speech_ms,
            min_silence_ms,
        );
        (probs, segments)
    }
}

/// Converts per-32ms-chunk probabilities into hysteresis-smoothed speech intervals.
#[must_use]
pub fn collect_segments(
    probs: &[f32],
    threshold: f32,
    neg_threshold: f32,
    min_speech_ms: u32,
    min_silence_ms: u32,
) -> Vec<SpeechSegment> {
    const CHUNK_MS: u32 = 32;
    let neg_th = neg_threshold.min(threshold);
    let mut segments = Vec::new();
    let mut triggered = false;
    let mut start_chunk = 0usize;
    let mut silence_start: Option<usize> = None;

    for (idx, &p) in probs.iter().enumerate() {
        if !triggered {
            if p >= threshold {
                triggered = true;
                start_chunk = idx;
                silence_start = None;
            }
        } else if p >= neg_th {
            silence_start = None;
        } else {
            let sil_s = *silence_start.get_or_insert(idx);
            let sil_ms = ((idx - sil_s + 1) as u32) * CHUNK_MS;
            if sil_ms >= min_silence_ms {
                let end_chunk = sil_s;
                let dur_ms = ((end_chunk.saturating_sub(start_chunk)) as u32) * CHUNK_MS;
                if dur_ms >= min_speech_ms {
                    segments.push(SpeechSegment {
                        start_ms: (start_chunk as u32) * CHUNK_MS,
                        end_ms: (end_chunk as u32) * CHUNK_MS,
                    });
                }
                triggered = false;
                silence_start = None;
            }
        }
    }

    if triggered {
        let end_chunk = silence_start.unwrap_or(probs.len());
        let dur_ms = ((end_chunk.saturating_sub(start_chunk)) as u32) * CHUNK_MS;
        if dur_ms >= min_speech_ms {
            segments.push(SpeechSegment {
                start_ms: (start_chunk as u32) * CHUNK_MS,
                end_ms: (end_chunk as u32) * CHUNK_MS,
            });
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_header_and_runs_zero_weights_cleanly() {
        assert!(SileroVadEngine::from_bytes(b"NOPE").is_err());

        // Construct a valid synthetic FP32 SVAD with zero weights and decoder bias = 0.0
        let mut blob = Vec::new();
        blob.extend_from_slice(MAGIC);
        blob.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes()); // fp32
        blob.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        blob.extend_from_slice(&(CHUNK_SAMPLES as u16).to_le_bytes());
        blob.extend_from_slice(&(CONTEXT_SAMPLES as u16).to_le_bytes());
        let total_f32 = 258 * 256
            + 128 * 129 * 3
            + 128
            + 64 * 128 * 3
            + 64
            + 64 * 64 * 3
            + 64
            + 128 * 64 * 3
            + 128
            + 512 * 128
            + 512 * 128
            + 512
            + 128
            + 1;
        blob.resize(blob.len() + total_f32 * 4, 0);

        let engine = SileroVadEngine::from_bytes(&blob);
        assert!(engine.is_ok());
        if let Ok(mut engine) = engine {
            let p = engine.process_chunk(&[0.0f32; CHUNK_SAMPLES]);
            assert!(
                (p - 0.5).abs() < 1e-6,
                "zero-weight sigmoid(0) = 0.5, got {p}"
            );
        }
    }

    #[test]
    fn hysteresis_segments_group_speech_and_ignore_brief_blips() {
        let probs = [0.1, 0.2, 0.8, 0.9, 0.7, 0.4, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1];
        let segs = collect_segments(&probs, 0.5, 0.35, 96, 128);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start_ms, 64);
        assert_eq!(segs[0].end_ms, 224);
    }
}
