//! Pure-Rust, zero-libm streaming GTCRN (16 kHz speech enhancement) inference engine backed by
//! `tensa-cpu-kernels` (`Fft512`, `conv2d_f32`, `depthwise_conv2d_f32`, `gru_step_f32`,
//! `layer_norm_inplace`, `linear_vec`, `dot_f32`, `sigmoid`, `tanh_fast`).
//!
//! Architecture (100% faithful to `gtcrn_simple.onnx`, 48.2K params):
//! - 512-point STFT / ISTFT with 256-sample hop (16 ms) and periodic sqrt-Hann analysis/synthesis window
//! - ERB frequency compression (`257 -> 129`) + Subband Feature Extraction (`SFE`, `3 -> 9`)
//! - 5-stage encoder: 2 strided Conv1d/2d stages + 3 dilated causal `GTConvBlock`s (`d = 1, 2, 5`)
//!   with TRA GRU, channel shuffle, PReLU, and per-stage causal conv caches
//! - 2 `DPGRNN` blocks: intra-frequency grouped BiGRU + inter-time grouped causal GRU + 2D LayerNorm
//! - 5-stage decoder: 3 `GTConvTransposeBlock`s (`d = 5, 2, 1`, BN folded, flipped 3x3 depthwise) +
//!   2 strided `ConvTranspose1d` stages (BN folded) + Tanh
//! - ERB frequency expansion (`129 -> 257`) + Complex Ratio Mask (CRM)

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::audio::{N_BINS, N_FFT, STFT512_HOP, Stft512};
use tensa_zoo_rt::conv::{
    Conv2dParams, ConvTranspose1dParams, conv_transpose_1d_f32, conv2d_f32, depthwise_conv2d_f32,
};
use tensa_zoo_rt::math::sigmoid;
use tensa_zoo_rt::norm::layer_norm_inplace;
use tensa_zoo_rt::rnn::gru_step_f32;
use tensa_zoo_rt::simd::{add_slice_f32, dot_f32, linear_vec, prelu_inplace, tanh_inplace};

/// Expected sample rate for GTCRN checkpoints (`16_000` Hz mono).
pub const SAMPLE_RATE: u32 = 16_000;
/// STFT FFT size in samples (`512`).
pub const N_FFT_SAMPLES: usize = N_FFT;
/// Streaming frame hop size in samples (`256` = 16 ms @ 16 kHz, 50% overlap).
pub const HOP_SAMPLES: usize = STFT512_HOP;

const MAGIC: &[u8; 4] = b"GTCR";
const FORMAT_VERSION: u16 = 1;

const ERB_LOW: usize = 65;
const ERB_HIGH_IN: usize = 192;
const ERB_HIGH_OUT: usize = 64;
const ERB_BINS: usize = ERB_LOW + ERB_HIGH_OUT; // 129
const SUBBAND_BINS: usize = 33;
const LN_ELEMS: usize = SUBBAND_BINS * 16; // 528
const LN_EPS: f32 = 1.0e-8;
const MAG_EPS: f32 = 1.0e-12;

/// Compact `.gtcrn` weight precision tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    /// IEEE-754 FP32 (`~189 KB`).
    Fp32 = 0,
    /// IEEE-754 FP16 matrices with FP32 biases/norms (`~104 KB`).
    Fp16 = 1,
}

#[derive(Debug, Clone)]
struct GruWeights {
    w_ih: Vec<f32>, // [3*H, in_dim] in PyTorch [r, z, n] gate order
    w_hh: Vec<f32>, // [3*H, H]
    b_ih: Vec<f32>, // [3*H]
    b_hh: Vec<f32>, // [3*H]
}

#[derive(Debug, Clone)]
struct GtBlockWeights {
    pc1_w: Vec<f32>, // [16, 24]
    pc1_b: Vec<f32>, // [16]
    pc1_prelu: f32,
    dc_w: Vec<f32>, // [16, 3, 3]
    dc_b: Vec<f32>, // [16]
    dc_prelu: f32,
    pc2_w: Vec<f32>, // [8, 16]
    pc2_b: Vec<f32>, // [8]
    tra_gru: GruWeights,
    tra_fc_w: Vec<f32>, // [8, 16]
    tra_fc_b: Vec<f32>, // [8]
}

#[derive(Debug, Clone)]
struct DpgrnnWeights {
    intra_g0_fwd: GruWeights, // in=8, h=4
    intra_g0_bwd: GruWeights, // in=8, h=4
    intra_g1_fwd: GruWeights, // in=8, h=4
    intra_g1_bwd: GruWeights, // in=8, h=4
    intra_fc_w: Vec<f32>,     // [16, 16]
    intra_fc_b: Vec<f32>,     // [16]
    intra_ln_w: Vec<f32>,     // [528]
    intra_ln_b: Vec<f32>,     // [528]
    inter_g0: GruWeights,     // in=8, h=8
    inter_g1: GruWeights,     // in=8, h=8
    inter_fc_w: Vec<f32>,     // [16, 16]
    inter_fc_b: Vec<f32>,     // [16]
    inter_ln_w: Vec<f32>,     // [528]
    inter_ln_b: Vec<f32>,     // [528]
}

/// Loaded GTCRN model weights unpacked into contiguous FP32 buffers for SIMD execution.
#[derive(Debug, Clone)]
pub struct GtcrnWeights {
    precision: WeightPrecision,
    erb_bm_t: Vec<f32>, // [64, 192]
    erb_bs_t: Vec<f32>, // [192, 64]
    enc0_w: Vec<f32>,   // [16, 9, 5]
    enc0_b: Vec<f32>,   // [16]
    enc0_prelu: f32,
    enc1_w: Vec<f32>, // [16, 8, 5] (groups=2)
    enc1_b: Vec<f32>, // [16]
    enc1_prelu: f32,
    enc_gt: [GtBlockWeights; 3], // dilations 1, 2, 5
    dpgrnn: [DpgrnnWeights; 2],
    dec_gt: [GtBlockWeights; 3], // dilations 5, 2, 1 (BN folded, depthwise 180° flipped)
    dec3_w: Vec<f32>,            // [16, 8, 5] (ConvTranspose1d, groups=2, BN folded)
    dec3_b: Vec<f32>,            // [16]
    dec3_prelu: f32,
    dec4_w: Vec<f32>, // [16, 2, 5] (ConvTranspose1d, groups=1, BN folded)
    dec4_b: Vec<f32>, // [2]
}

fn read_weights(
    r: &mut BinaryReader<'_>,
    precision: WeightPrecision,
    len: usize,
) -> Result<Vec<f32>, &'static str> {
    match precision {
        WeightPrecision::Fp32 => r.vec_f32(len),
        WeightPrecision::Fp16 => r.vec_f16_as_f32(len),
    }
}

fn read_gru(
    r: &mut BinaryReader<'_>,
    precision: WeightPrecision,
    hidden: usize,
    in_dim: usize,
) -> Result<GruWeights, &'static str> {
    let gates = 3 * hidden;
    Ok(GruWeights {
        w_ih: read_weights(r, precision, gates * in_dim)?,
        w_hh: read_weights(r, precision, gates * hidden)?,
        b_ih: r.vec_f32(gates)?,
        b_hh: r.vec_f32(gates)?,
    })
}

fn read_gt_block(
    r: &mut BinaryReader<'_>,
    precision: WeightPrecision,
) -> Result<GtBlockWeights, &'static str> {
    Ok(GtBlockWeights {
        pc1_w: read_weights(r, precision, 16 * 24)?,
        pc1_b: r.vec_f32(16)?,
        pc1_prelu: r.f32()?,
        dc_w: read_weights(r, precision, 16 * 9)?,
        dc_b: r.vec_f32(16)?,
        dc_prelu: r.f32()?,
        pc2_w: read_weights(r, precision, 8 * 16)?,
        pc2_b: r.vec_f32(8)?,
        tra_gru: read_gru(r, precision, 16, 8)?,
        tra_fc_w: read_weights(r, precision, 8 * 16)?,
        tra_fc_b: r.vec_f32(8)?,
    })
}

fn read_dpgrnn(
    r: &mut BinaryReader<'_>,
    precision: WeightPrecision,
) -> Result<DpgrnnWeights, &'static str> {
    Ok(DpgrnnWeights {
        intra_g0_fwd: read_gru(r, precision, 4, 8)?,
        intra_g0_bwd: read_gru(r, precision, 4, 8)?,
        intra_g1_fwd: read_gru(r, precision, 4, 8)?,
        intra_g1_bwd: read_gru(r, precision, 4, 8)?,
        intra_fc_w: read_weights(r, precision, 16 * 16)?,
        intra_fc_b: r.vec_f32(16)?,
        intra_ln_w: r.vec_f32(LN_ELEMS)?,
        intra_ln_b: r.vec_f32(LN_ELEMS)?,
        inter_g0: read_gru(r, precision, 8, 8)?,
        inter_g1: read_gru(r, precision, 8, 8)?,
        inter_fc_w: read_weights(r, precision, 16 * 16)?,
        inter_fc_b: r.vec_f32(16)?,
        inter_ln_w: r.vec_f32(LN_ELEMS)?,
        inter_ln_b: r.vec_f32(LN_ELEMS)?,
    })
}

impl GtcrnWeights {
    /// Parses a `.gtcrn` (`GTCR` v1) binary buffer with full bounds checking.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("gtcrn: invalid magic header");
        }
        let version = r.u16()?;
        if version != FORMAT_VERSION {
            return Err("gtcrn: unsupported format version");
        }
        let precision = match r.u16()? {
            0 => WeightPrecision::Fp32,
            1 => WeightPrecision::Fp16,
            _ => return Err("gtcrn: unknown weight precision"),
        };
        let sr = r.u32()?;
        let n_fft = usize::from(r.u16()?);
        let hop = usize::from(r.u16()?);
        if sr != SAMPLE_RATE || n_fft != N_FFT_SAMPLES || hop != HOP_SAMPLES {
            return Err("gtcrn: unsupported sample rate or STFT framing");
        }

        let erb_bm_t = read_weights(&mut r, precision, ERB_HIGH_OUT * ERB_HIGH_IN)?;
        let erb_bs_t = read_weights(&mut r, precision, ERB_HIGH_IN * ERB_HIGH_OUT)?;

        let enc0_w = read_weights(&mut r, precision, 16 * 9 * 5)?;
        let enc0_b = r.vec_f32(16)?;
        let enc0_prelu = r.f32()?;

        let enc1_w = read_weights(&mut r, precision, 16 * 8 * 5)?;
        let enc1_b = r.vec_f32(16)?;
        let enc1_prelu = r.f32()?;

        let enc_gt = [
            read_gt_block(&mut r, precision)?,
            read_gt_block(&mut r, precision)?,
            read_gt_block(&mut r, precision)?,
        ];
        let dpgrnn = [
            read_dpgrnn(&mut r, precision)?,
            read_dpgrnn(&mut r, precision)?,
        ];
        let dec_gt = [
            read_gt_block(&mut r, precision)?,
            read_gt_block(&mut r, precision)?,
            read_gt_block(&mut r, precision)?,
        ];

        let dec3_w = read_weights(&mut r, precision, 16 * 8 * 5)?;
        let dec3_b = r.vec_f32(16)?;
        let dec3_prelu = r.f32()?;

        let dec4_w = read_weights(&mut r, precision, 16 * 2 * 5)?;
        let dec4_b = r.vec_f32(2)?;

        Ok(Self {
            precision,
            erb_bm_t,
            erb_bs_t,
            enc0_w,
            enc0_b,
            enc0_prelu,
            enc1_w,
            enc1_b,
            enc1_prelu,
            enc_gt,
            dpgrnn,
            dec_gt,
            dec3_w,
            dec3_b,
            dec3_prelu,
            dec4_w,
            dec4_b,
        })
    }

    /// Returns the weight precision recorded in the `.gtcrn` header.
    #[must_use]
    pub const fn precision(&self) -> WeightPrecision {
        self.precision
    }
}

/// Stateful streaming GTCRN 16 kHz speech enhancement engine.
#[derive(Debug, Clone)]
pub struct GtcrnEngine {
    w: GtcrnWeights,
    stft: Stft512,

    // Streaming neural caches (each conv cache holds [16, 2*d + 1, 33])
    enc_caches: [Vec<f32>; 3],
    dec_caches: [Vec<f32>; 3],
    enc_tra_h: [[f32; 16]; 3],
    dec_tra_h: [[f32; 16]; 3],
    inter_h: [[[f32; 16]; SUBBAND_BINS]; 2],

    // Reusable scratch workspaces (zero per-frame allocations in process_frame_into)
    spec_re: [f32; N_BINS],
    spec_im: [f32; N_BINS],
    enh_re: [f32; N_BINS],
    enh_im: [f32; N_BINS],
    out_hop_tmp: [f32; HOP_SAMPLES],

    feat: [f32; 3 * N_BINS],
    erb: [f32; 3 * ERB_BINS],
    sfe0: [f32; 9 * ERB_BINS],
    enc0: [f32; 16 * 65],
    enc1: [f32; 16 * SUBBAND_BINS],
    enc2: [f32; 16 * SUBBAND_BINS],
    enc3: [f32; 16 * SUBBAND_BINS],
    enc4: [f32; 16 * SUBBAND_BINS],

    dp_x: [f32; LN_ELEMS],
    dp_intra_out: [f32; LN_ELEMS],
    dp_inter_out: [f32; LN_ELEMS],
    dp_fwd0: [[f32; 4]; SUBBAND_BINS],
    dp_bwd0: [[f32; 4]; SUBBAND_BINS],
    dp_fwd1: [[f32; 4]; SUBBAND_BINS],
    dp_bwd1: [[f32; 4]; SUBBAND_BINS],

    gt_sfe: [f32; 24 * SUBBAND_BINS],
    gt_pc1: [f32; 16 * SUBBAND_BINS],
    gt_dc: [f32; 16 * SUBBAND_BINS],
    gt_pc2: [f32; 8 * SUBBAND_BINS],
    gt_h1: [f32; 8 * SUBBAND_BINS],

    dec_buf_a: [f32; 16 * SUBBAND_BINS],
    dec_buf_b: [f32; 16 * SUBBAND_BINS],
    dec3: [f32; 16 * 65],
    m_feat: [f32; 2 * ERB_BINS],
    mask_re: [f32; N_BINS],
    mask_im: [f32; N_BINS],

    conv_scratch: Vec<f32>,
    gru_scratch: Vec<f32>,
}

impl GtcrnEngine {
    /// Creates a new streaming GTCRN engine from a `.gtcrn` binary slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let w = GtcrnWeights::from_bytes(bytes)?;
        Ok(Self::from_weights(w))
    }

    /// Creates a new streaming GTCRN engine from parsed [`GtcrnWeights`].
    #[must_use]
    pub fn from_weights(w: GtcrnWeights) -> Self {
        Self {
            w,
            stft: Stft512::new(),
            enc_caches: [
                vec![0.0; 16 * 3 * SUBBAND_BINS],
                vec![0.0; 16 * 5 * SUBBAND_BINS],
                vec![0.0; 16 * 11 * SUBBAND_BINS],
            ],
            dec_caches: [
                vec![0.0; 16 * 11 * SUBBAND_BINS],
                vec![0.0; 16 * 5 * SUBBAND_BINS],
                vec![0.0; 16 * 3 * SUBBAND_BINS],
            ],
            enc_tra_h: [[0.0; 16]; 3],
            dec_tra_h: [[0.0; 16]; 3],
            inter_h: [[[0.0; 16]; SUBBAND_BINS]; 2],
            spec_re: [0.0; N_BINS],
            spec_im: [0.0; N_BINS],
            enh_re: [0.0; N_BINS],
            enh_im: [0.0; N_BINS],
            out_hop_tmp: [0.0; HOP_SAMPLES],
            feat: [0.0; 3 * N_BINS],
            erb: [0.0; 3 * ERB_BINS],
            sfe0: [0.0; 9 * ERB_BINS],
            enc0: [0.0; 16 * 65],
            enc1: [0.0; 16 * SUBBAND_BINS],
            enc2: [0.0; 16 * SUBBAND_BINS],
            enc3: [0.0; 16 * SUBBAND_BINS],
            enc4: [0.0; 16 * SUBBAND_BINS],
            dp_x: [0.0; LN_ELEMS],
            dp_intra_out: [0.0; LN_ELEMS],
            dp_inter_out: [0.0; LN_ELEMS],
            dp_fwd0: [[0.0; 4]; SUBBAND_BINS],
            dp_bwd0: [[0.0; 4]; SUBBAND_BINS],
            dp_fwd1: [[0.0; 4]; SUBBAND_BINS],
            dp_bwd1: [[0.0; 4]; SUBBAND_BINS],
            gt_sfe: [0.0; 24 * SUBBAND_BINS],
            gt_pc1: [0.0; 16 * SUBBAND_BINS],
            gt_dc: [0.0; 16 * SUBBAND_BINS],
            gt_pc2: [0.0; 8 * SUBBAND_BINS],
            gt_h1: [0.0; 8 * SUBBAND_BINS],
            dec_buf_a: [0.0; 16 * SUBBAND_BINS],
            dec_buf_b: [0.0; 16 * SUBBAND_BINS],
            dec3: [0.0; 16 * 65],
            m_feat: [0.0; 2 * ERB_BINS],
            mask_re: [0.0; N_BINS],
            mask_im: [0.0; N_BINS],
            conv_scratch: Vec::with_capacity(4096),
            gru_scratch: Vec::with_capacity(96),
        }
    }

    /// Resets all streaming STFT buffers, causal conv caches, TRA states, and DPGRNN states.
    pub fn reset(&mut self) {
        self.stft.reset();
        for c in &mut self.enc_caches {
            c.fill(0.0);
        }
        for c in &mut self.dec_caches {
            c.fill(0.0);
        }
        self.enc_tra_h = [[0.0; 16]; 3];
        self.dec_tra_h = [[0.0; 16]; 3];
        self.inter_h = [[[0.0; 16]; SUBBAND_BINS]; 2];
    }

    /// Returns the weight precision of the loaded model.
    #[must_use]
    pub const fn precision(&self) -> WeightPrecision {
        self.w.precision()
    }

    /// Processes a single 256-sample (16 ms @ 16 kHz) frame in streaming mode and returns
    /// 256 denoised output samples (with 256-sample = 16 ms STFT/ISTFT algorithmic latency).
    ///
    /// Shorter slices are zero-padded to 256 samples; longer slices use the first 256 samples.
    pub fn process_frame(&mut self, frame_256: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; HOP_SAMPLES];
        self.process_frame_into(frame_256, &mut out);
        out
    }

    /// Zero-allocation variant of [`Self::process_frame`] writing 256 denoised samples into `out_256`.
    pub fn process_frame_into(&mut self, frame_256: &[f32], out_256: &mut [f32]) {
        // 1. Windowed 512-point analysis STFT (sqrt-Hann, 50% overlap)
        self.stft
            .analyze_hop(frame_256, &mut self.spec_re, &mut self.spec_im);

        // 2. Run neural network on single STFT frame -> enhanced complex spectrum
        self.run_spectral_step();

        // 3. Windowed 512-point synthesis ISTFT + 50% overlap-add
        self.stft
            .synthesize_hop(&self.enh_re, &self.enh_im, &mut self.out_hop_tmp);
        let out_n = out_256.len().min(HOP_SAMPLES);
        out_256[..out_n].copy_from_slice(&self.out_hop_tmp[..out_n]);
    }

    /// Denoises an entire 16 kHz mono PCM buffer, resetting internal state first and compensating
    /// for the 256-sample STFT overlap-add latency so the output is sample-aligned with `pcm_16k`.
    pub fn denoise_pcm(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.reset();
        if pcm_16k.is_empty() {
            return Vec::new();
        }
        let n_frames = pcm_16k.len().div_ceil(HOP_SAMPLES);
        let mut out = vec![0.0f32; pcm_16k.len()];
        let mut frame_out = [0.0f32; HOP_SAMPLES];
        let zero_frame = [0.0f32; HOP_SAMPLES];

        // Frame 0 primes the 256-sample analysis overlap window; discard its half-window prefix.
        let first_end = pcm_16k.len().min(HOP_SAMPLES);
        self.process_frame_into(&pcm_16k[..first_end], &mut frame_out);

        // Frames 1..n_frames + 1 flush all aligned samples.
        for fi in 1..=n_frames {
            let in_slice = if fi < n_frames {
                let s0 = fi * HOP_SAMPLES;
                let s1 = (s0 + HOP_SAMPLES).min(pcm_16k.len());
                &pcm_16k[s0..s1]
            } else {
                &zero_frame
            };
            self.process_frame_into(in_slice, &mut frame_out);

            let out_s0 = (fi - 1) * HOP_SAMPLES;
            let copy_len = HOP_SAMPLES.min(pcm_16k.len().saturating_sub(out_s0));
            out[out_s0..out_s0 + copy_len].copy_from_slice(&frame_out[..copy_len]);
        }
        out
    }

    fn run_spectral_step(&mut self) {
        // 1. Build 3-channel input features: [mag, real, imag] of shape [3, 257]
        for f in 0..N_BINS {
            let re = self.spec_re[f];
            let im = self.spec_im[f];
            self.feat[f] = (re * re + im * im + MAG_EPS).sqrt();
            self.feat[N_BINS + f] = re;
            self.feat[2 * N_BINS + f] = im;
        }

        // 2. ERB compress: [3, 257] -> [3, 129]
        for c in 0..3 {
            let src_c = &self.feat[c * N_BINS..(c + 1) * N_BINS];
            let dst_c = &mut self.erb[c * ERB_BINS..(c + 1) * ERB_BINS];
            dst_c[..ERB_LOW].copy_from_slice(&src_c[..ERB_LOW]);
            let high_in = &src_c[ERB_LOW..];
            for j in 0..ERB_HIGH_OUT {
                let w_row = &self.w.erb_bm_t[j * ERB_HIGH_IN..(j + 1) * ERB_HIGH_IN];
                dst_c[ERB_LOW + j] = dot_f32(high_in, w_row);
            }
        }

        // 3. Initial SFE: [3, 129] -> [9, 129]
        sfe_unfold(&self.erb, 3, ERB_BINS, &mut self.sfe0);

        // 4. Encoder Conv0 ([9, 129] -> [16, 65]) & Conv1 ([16, 65] -> [16, 33])
        conv2d_f32(
            &self.sfe0,
            &self.w.enc0_w,
            Some(&self.w.enc0_b),
            Conv2dParams {
                in_channels: 9,
                out_channels: 16,
                in_h: 1,
                in_w: ERB_BINS,
                kernel_h: 1,
                kernel_w: 5,
                stride_h: 1,
                stride_w: 2,
                pad_h: 0,
                pad_w: 2,
                dilation_h: 1,
                dilation_w: 1,
                groups: 1,
            },
            &mut self.enc0,
            &mut self.conv_scratch,
        );
        prelu_inplace(&mut self.enc0, self.w.enc0_prelu);

        conv2d_f32(
            &self.enc0,
            &self.w.enc1_w,
            Some(&self.w.enc1_b),
            Conv2dParams {
                in_channels: 16,
                out_channels: 16,
                in_h: 1,
                in_w: 65,
                kernel_h: 1,
                kernel_w: 5,
                stride_h: 1,
                stride_w: 2,
                pad_h: 0,
                pad_w: 2,
                dilation_h: 1,
                dilation_w: 1,
                groups: 2,
            },
            &mut self.enc1,
            &mut self.conv_scratch,
        );
        prelu_inplace(&mut self.enc1, self.w.enc1_prelu);

        // 5. Encoder GTConvBlocks (dilations 1, 2, 5)
        run_gt_block(
            &self.enc1,
            &self.w.enc_gt[0],
            &mut self.enc_caches[0],
            1,
            &mut self.enc_tra_h[0],
            &mut self.gt_sfe,
            &mut self.gt_pc1,
            &mut self.gt_dc,
            &mut self.gt_pc2,
            &mut self.gt_h1,
            &mut self.conv_scratch,
            &mut self.gru_scratch,
            &mut self.enc2,
        );
        run_gt_block(
            &self.enc2,
            &self.w.enc_gt[1],
            &mut self.enc_caches[1],
            2,
            &mut self.enc_tra_h[1],
            &mut self.gt_sfe,
            &mut self.gt_pc1,
            &mut self.gt_dc,
            &mut self.gt_pc2,
            &mut self.gt_h1,
            &mut self.conv_scratch,
            &mut self.gru_scratch,
            &mut self.enc3,
        );
        run_gt_block(
            &self.enc3,
            &self.w.enc_gt[2],
            &mut self.enc_caches[2],
            5,
            &mut self.enc_tra_h[2],
            &mut self.gt_sfe,
            &mut self.gt_pc1,
            &mut self.gt_dc,
            &mut self.gt_pc2,
            &mut self.gt_h1,
            &mut self.conv_scratch,
            &mut self.gru_scratch,
            &mut self.enc4,
        );

        // 6. Two DPGRNN blocks: transpose [16, 33] -> [33, 16]
        for c in 0..16 {
            for f in 0..SUBBAND_BINS {
                self.dp_x[f * 16 + c] = self.enc4[c * SUBBAND_BINS + f];
            }
        }
        for b in 0..2 {
            run_dpgrnn_block(
                &mut self.dp_x,
                &self.w.dpgrnn[b],
                &mut self.inter_h[b],
                &mut self.dp_fwd0,
                &mut self.dp_bwd0,
                &mut self.dp_fwd1,
                &mut self.dp_bwd1,
                &mut self.dp_intra_out,
                &mut self.dp_inter_out,
                &mut self.gru_scratch,
            );
        }

        // Transpose [33, 16] -> [16, 33] + skip enc4
        for c in 0..16 {
            for f in 0..SUBBAND_BINS {
                let idx = c * SUBBAND_BINS + f;
                self.dec_buf_a[idx] = self.dp_x[f * 16 + c] + self.enc4[idx];
            }
        }

        // 7. Decoder GTConvTransposeBlocks (dilations 5, 2, 1) + skip connections
        run_gt_block(
            &self.dec_buf_a,
            &self.w.dec_gt[0],
            &mut self.dec_caches[0],
            5,
            &mut self.dec_tra_h[0],
            &mut self.gt_sfe,
            &mut self.gt_pc1,
            &mut self.gt_dc,
            &mut self.gt_pc2,
            &mut self.gt_h1,
            &mut self.conv_scratch,
            &mut self.gru_scratch,
            &mut self.dec_buf_b,
        );
        add_slice_f32(&mut self.dec_buf_b, &self.enc3);

        run_gt_block(
            &self.dec_buf_b,
            &self.w.dec_gt[1],
            &mut self.dec_caches[1],
            2,
            &mut self.dec_tra_h[1],
            &mut self.gt_sfe,
            &mut self.gt_pc1,
            &mut self.gt_dc,
            &mut self.gt_pc2,
            &mut self.gt_h1,
            &mut self.conv_scratch,
            &mut self.gru_scratch,
            &mut self.dec_buf_a,
        );
        add_slice_f32(&mut self.dec_buf_a, &self.enc2);

        run_gt_block(
            &self.dec_buf_a,
            &self.w.dec_gt[2],
            &mut self.dec_caches[2],
            1,
            &mut self.dec_tra_h[2],
            &mut self.gt_sfe,
            &mut self.gt_pc1,
            &mut self.gt_dc,
            &mut self.gt_pc2,
            &mut self.gt_h1,
            &mut self.conv_scratch,
            &mut self.gru_scratch,
            &mut self.dec_buf_b,
        );
        add_slice_f32(&mut self.dec_buf_b, &self.enc1);

        // 8. Decoder ConvTranspose3 ([16, 33] -> [16, 65], g=2) + PReLU + skip enc0
        conv_transpose_1d_f32(
            &self.dec_buf_b,
            &self.w.dec3_w,
            Some(&self.w.dec3_b),
            ConvTranspose1dParams {
                in_channels: 16,
                out_channels: 16,
                in_len: SUBBAND_BINS,
                kernel_size: 5,
                stride: 2,
                padding: 2,
                output_padding: 0,
                dilation: 1,
                groups: 2,
            },
            &mut self.dec3,
        );
        prelu_inplace(&mut self.dec3, self.w.dec3_prelu);
        add_slice_f32(&mut self.dec3, &self.enc0);

        // 9. Decoder ConvTranspose4 ([16, 65] -> [2, 129], g=1) + Tanh
        conv_transpose_1d_f32(
            &self.dec3,
            &self.w.dec4_w,
            Some(&self.w.dec4_b),
            ConvTranspose1dParams {
                in_channels: 16,
                out_channels: 2,
                in_len: 65,
                kernel_size: 5,
                stride: 2,
                padding: 2,
                output_padding: 0,
                dilation: 1,
                groups: 1,
            },
            &mut self.m_feat,
        );
        tanh_inplace(&mut self.m_feat);

        // 10. ERB expand: [2, 129] -> [2, 257]
        let m_re = &self.m_feat[..ERB_BINS];
        let m_im = &self.m_feat[ERB_BINS..];
        self.mask_re[..ERB_LOW].copy_from_slice(&m_re[..ERB_LOW]);
        self.mask_im[..ERB_LOW].copy_from_slice(&m_im[..ERB_LOW]);
        let m_re_hi = &m_re[ERB_LOW..];
        let m_im_hi = &m_im[ERB_LOW..];
        for j in 0..ERB_HIGH_IN {
            let w_row = &self.w.erb_bs_t[j * ERB_HIGH_OUT..(j + 1) * ERB_HIGH_OUT];
            self.mask_re[ERB_LOW + j] = dot_f32(m_re_hi, w_row);
            self.mask_im[ERB_LOW + j] = dot_f32(m_im_hi, w_row);
        }

        // 11. Complex Ratio Mask (CRM): enh = spec * mask
        for f in 0..N_BINS {
            let sr = self.spec_re[f];
            let si = self.spec_im[f];
            let mr = self.mask_re[f];
            let mi = self.mask_im[f];
            self.enh_re[f] = sr * mr - si * mi;
            self.enh_im[f] = si * mr + sr * mi;
        }
    }
}

/// Subband Feature Extraction (SFE): unfolds `[C, F]` along frequency with `k=3, pad=1`
/// into `[3*C, F]` with channel-major order `out[c*3 + k, f] = x[c, f + k - 1]`.
fn sfe_unfold(input: &[f32], channels: usize, freq_bins: usize, out: &mut [f32]) {
    for c in 0..channels {
        let src = &input[c * freq_bins..(c + 1) * freq_bins];
        // k = 0: shifted right (left neighbor, 0 at f=0)
        let d0 = &mut out[(c * 3) * freq_bins..(c * 3 + 1) * freq_bins];
        d0[0] = 0.0;
        d0[1..].copy_from_slice(&src[..freq_bins - 1]);
        // k = 1: center
        let d1 = &mut out[(c * 3 + 1) * freq_bins..(c * 3 + 2) * freq_bins];
        d1.copy_from_slice(src);
        // k = 2: shifted left (right neighbor, 0 at f=freq_bins-1)
        let d2 = &mut out[(c * 3 + 2) * freq_bins..(c * 3 + 3) * freq_bins];
        d2[..freq_bins - 1].copy_from_slice(&src[1..]);
        d2[freq_bins - 1] = 0.0;
    }
}

/// Runs one causal `GTConvBlock` (or BN-folded, flipped-kernel `GTConvTransposeBlock`):
/// Channel split -> SFE -> 1x1 Conv + PReLU -> causal cache concat -> dilated 3x3 depthwise
/// Conv2d + PReLU -> 1x1 Conv -> TRA GRU attention -> channel shuffle.
#[allow(clippy::too_many_arguments)]
fn run_gt_block(
    input: &[f32],
    blk: &GtBlockWeights,
    cache: &mut [f32],
    dilation: usize,
    tra_h: &mut [f32; 16],
    sfe_buf: &mut [f32],
    pc1_buf: &mut [f32],
    dc_buf: &mut [f32],
    pc2_buf: &mut [f32],
    h1_buf: &mut [f32],
    conv_scratch: &mut Vec<f32>,
    gru_scratch: &mut Vec<f32>,
    out: &mut [f32],
) {
    let half = 8 * SUBBAND_BINS;
    let x1 = &input[..half];
    let x2 = &input[half..2 * half];

    // 1. SFE on x1: [8, 33] -> [24, 33]
    sfe_unfold(x1, 8, SUBBAND_BINS, sfe_buf);

    // 2. Pointwise Conv1: [24, 33] -> [16, 33] + PReLU
    conv2d_f32(
        sfe_buf,
        &blk.pc1_w,
        Some(&blk.pc1_b),
        Conv2dParams {
            in_channels: 24,
            out_channels: 16,
            in_h: 1,
            in_w: SUBBAND_BINS,
            kernel_h: 1,
            kernel_w: 1,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 0,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        },
        pc1_buf,
        conv_scratch,
    );
    prelu_inplace(pc1_buf, blk.pc1_prelu);

    // 3. Insert current frame into last slot of causal cache [16, 2*d + 1, 33]
    let t_len = 2 * dilation + 1;
    let ch_stride = t_len * SUBBAND_BINS;
    let last_t_off = (t_len - 1) * SUBBAND_BINS;
    for c in 0..16 {
        let dst = &mut cache[c * ch_stride + last_t_off..c * ch_stride + ch_stride];
        dst.copy_from_slice(&pc1_buf[c * SUBBAND_BINS..(c + 1) * SUBBAND_BINS]);
    }

    // 4. Dilated depthwise 3x3 Conv2d: [16, 2*d + 1, 33] -> [16, 1, 33] + PReLU
    depthwise_conv2d_f32(
        cache,
        &blk.dc_w,
        Some(&blk.dc_b),
        Conv2dParams {
            in_channels: 16,
            out_channels: 16,
            in_h: t_len,
            in_w: SUBBAND_BINS,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 1,
            dilation_h: dilation,
            dilation_w: 1,
            groups: 16,
        },
        dc_buf,
    );
    // Shift FIFO cache left by 1 frame
    for c in 0..16 {
        let base = c * ch_stride;
        cache.copy_within(base + SUBBAND_BINS..base + ch_stride, base);
    }
    prelu_inplace(dc_buf, blk.dc_prelu);

    // 5. Pointwise Conv2: [16, 33] -> [8, 33]
    conv2d_f32(
        dc_buf,
        &blk.pc2_w,
        Some(&blk.pc2_b),
        Conv2dParams {
            in_channels: 16,
            out_channels: 8,
            in_h: 1,
            in_w: SUBBAND_BINS,
            kernel_h: 1,
            kernel_w: 1,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 0,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        },
        pc2_buf,
        conv_scratch,
    );

    // 6. Temporal Recurrent Attention (TRA): mean energy -> GRU(8->16) -> FC(16->8) -> Sigmoid
    let mut zt = [0.0f32; 8];
    let inv_f = 1.0 / (SUBBAND_BINS as f32);
    for (c, z_slot) in zt.iter_mut().enumerate() {
        let row = &pc2_buf[c * SUBBAND_BINS..(c + 1) * SUBBAND_BINS];
        *z_slot = dot_f32(row, row) * inv_f;
    }
    let mut h_next = [0.0f32; 16];
    gru_step_f32(
        &zt,
        tra_h,
        &blk.tra_gru.w_ih,
        &blk.tra_gru.w_hh,
        Some(&blk.tra_gru.b_ih),
        Some(&blk.tra_gru.b_hh),
        &mut h_next,
        gru_scratch,
    );
    *tra_h = h_next;

    let mut att_logits = [0.0f32; 8];
    linear_vec(tra_h, 16, &blk.tra_fc_w, 8, &blk.tra_fc_b, &mut att_logits);
    for c in 0..8 {
        let att = sigmoid(att_logits[c]);
        let src = &pc2_buf[c * SUBBAND_BINS..(c + 1) * SUBBAND_BINS];
        let dst = &mut h1_buf[c * SUBBAND_BINS..(c + 1) * SUBBAND_BINS];
        for f in 0..SUBBAND_BINS {
            dst[f] = src[f] * att;
        }
    }

    // 7. Channel shuffle: interleave h1[c] and x2[c] -> out[2*c], out[2*c + 1]
    for c in 0..8 {
        let h1_c = &h1_buf[c * SUBBAND_BINS..(c + 1) * SUBBAND_BINS];
        let x2_c = &x2[c * SUBBAND_BINS..(c + 1) * SUBBAND_BINS];
        out[(2 * c) * SUBBAND_BINS..(2 * c + 1) * SUBBAND_BINS].copy_from_slice(h1_c);
        out[(2 * c + 1) * SUBBAND_BINS..(2 * c + 2) * SUBBAND_BINS].copy_from_slice(x2_c);
    }
}

/// Runs one DPGRNN block in-place over `x: [33, 16]`:
/// Intra-frequency grouped BiGRU + FC + 2D LayerNorm + Residual ->
/// Inter-time grouped causal GRU + FC + 2D LayerNorm + Residual.
#[allow(clippy::too_many_arguments)]
fn run_dpgrnn_block(
    x: &mut [f32; LN_ELEMS],
    w: &DpgrnnWeights,
    inter_h: &mut [[f32; 16]; SUBBAND_BINS],
    fwd0: &mut [[f32; 4]; SUBBAND_BINS],
    bwd0: &mut [[f32; 4]; SUBBAND_BINS],
    fwd1: &mut [[f32; 4]; SUBBAND_BINS],
    bwd1: &mut [[f32; 4]; SUBBAND_BINS],
    intra_out: &mut [f32; LN_ELEMS],
    inter_out: &mut [f32; LN_ELEMS],
    gru_scratch: &mut Vec<f32>,
) {
    // 1. Intra-frequency grouped BiGRU (forward pass: f = 0..33)
    let mut h0f = [0.0f32; 4];
    let mut h1f = [0.0f32; 4];
    let mut h_tmp = [0.0f32; 4];
    for f in 0..SUBBAND_BINS {
        let row = &x[f * 16..(f + 1) * 16];
        gru_step_f32(
            &row[..8],
            &h0f,
            &w.intra_g0_fwd.w_ih,
            &w.intra_g0_fwd.w_hh,
            Some(&w.intra_g0_fwd.b_ih),
            Some(&w.intra_g0_fwd.b_hh),
            &mut h_tmp,
            gru_scratch,
        );
        h0f = h_tmp;
        fwd0[f] = h0f;

        gru_step_f32(
            &row[8..],
            &h1f,
            &w.intra_g1_fwd.w_ih,
            &w.intra_g1_fwd.w_hh,
            Some(&w.intra_g1_fwd.b_ih),
            Some(&w.intra_g1_fwd.b_hh),
            &mut h_tmp,
            gru_scratch,
        );
        h1f = h_tmp;
        fwd1[f] = h1f;
    }

    // Backward pass: f = 32..=0
    let mut h0b = [0.0f32; 4];
    let mut h1b = [0.0f32; 4];
    for f in (0..SUBBAND_BINS).rev() {
        let row = &x[f * 16..(f + 1) * 16];
        gru_step_f32(
            &row[..8],
            &h0b,
            &w.intra_g0_bwd.w_ih,
            &w.intra_g0_bwd.w_hh,
            Some(&w.intra_g0_bwd.b_ih),
            Some(&w.intra_g0_bwd.b_hh),
            &mut h_tmp,
            gru_scratch,
        );
        h0b = h_tmp;
        bwd0[f] = h0b;

        gru_step_f32(
            &row[8..],
            &h1b,
            &w.intra_g1_bwd.w_ih,
            &w.intra_g1_bwd.w_hh,
            Some(&w.intra_g1_bwd.b_ih),
            Some(&w.intra_g1_bwd.b_hh),
            &mut h_tmp,
            gru_scratch,
        );
        h1b = h_tmp;
        bwd1[f] = h1b;
    }

    // Concat [fwd0, bwd0, fwd1, bwd1] -> intra_fc -> 2D LayerNorm([33, 16]) -> residual add
    let mut cat = [0.0f32; 16];
    for f in 0..SUBBAND_BINS {
        cat[0..4].copy_from_slice(&fwd0[f]);
        cat[4..8].copy_from_slice(&bwd0[f]);
        cat[8..12].copy_from_slice(&fwd1[f]);
        cat[12..16].copy_from_slice(&bwd1[f]);
        linear_vec(
            &cat,
            16,
            &w.intra_fc_w,
            16,
            &w.intra_fc_b,
            &mut intra_out[f * 16..(f + 1) * 16],
        );
    }
    layer_norm_inplace(intra_out, Some(&w.intra_ln_w), Some(&w.intra_ln_b), LN_EPS);
    add_slice_f32(x, intra_out);

    // 2. Inter-time grouped causal GRU per frequency bin -> inter_fc -> 2D LayerNorm -> residual
    let mut h0_next = [0.0f32; 8];
    let mut h1_next = [0.0f32; 8];
    for f in 0..SUBBAND_BINS {
        let row = &x[f * 16..(f + 1) * 16];
        let ih = &mut inter_h[f];
        gru_step_f32(
            &row[..8],
            &ih[..8],
            &w.inter_g0.w_ih,
            &w.inter_g0.w_hh,
            Some(&w.inter_g0.b_ih),
            Some(&w.inter_g0.b_hh),
            &mut h0_next,
            gru_scratch,
        );
        gru_step_f32(
            &row[8..],
            &ih[8..],
            &w.inter_g1.w_ih,
            &w.inter_g1.w_hh,
            Some(&w.inter_g1.b_ih),
            Some(&w.inter_g1.b_hh),
            &mut h1_next,
            gru_scratch,
        );
        ih[..8].copy_from_slice(&h0_next);
        ih[8..].copy_from_slice(&h1_next);
        linear_vec(
            ih,
            16,
            &w.inter_fc_w,
            16,
            &w.inter_fc_b,
            &mut inter_out[f * 16..(f + 1) * 16],
        );
    }
    layer_norm_inplace(inter_out, Some(&w.inter_ln_w), Some(&w.inter_ln_b), LN_EPS);
    add_slice_f32(x, inter_out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_zero_gtcrn_fp32() -> Vec<u8> {
        let mut blob = Vec::new();
        blob.extend_from_slice(MAGIC);
        blob.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes()); // fp32
        blob.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        blob.extend_from_slice(&(N_FFT_SAMPLES as u16).to_le_bytes());
        blob.extend_from_slice(&(HOP_SAMPLES as u16).to_le_bytes());

        // Exact FP32 float count matching GtcrnWeights::from_bytes
        let erb = ERB_HIGH_OUT * ERB_HIGH_IN + ERB_HIGH_IN * ERB_HIGH_OUT;
        let enc01 = (16 * 9 * 5 + 16 + 1) + (16 * 8 * 5 + 16 + 1);
        let gt_block = (16 * 24 + 16 + 1)
            + (16 * 9 + 16 + 1)
            + (8 * 16 + 8)
            + (48 * 8 + 48 * 16 + 96)
            + (8 * 16 + 8);
        let dp_block = 4 * (12 * 8 + 12 * 4 + 24)
            + (16 * 16 + 16)
            + 2 * LN_ELEMS
            + 2 * (24 * 8 + 24 * 8 + 48)
            + (16 * 16 + 16)
            + 2 * LN_ELEMS;
        let dec34 = (16 * 8 * 5 + 16 + 1) + (16 * 2 * 5 + 2);
        let total_f32 = erb + enc01 + 6 * gt_block + 2 * dp_block + dec34;
        blob.resize(blob.len() + total_f32 * 4, 0);
        blob
    }

    #[test]
    fn rejects_invalid_headers_and_truncated_blobs() {
        assert!(GtcrnEngine::from_bytes(b"NOPE").is_err());
        assert!(GtcrnEngine::from_bytes(b"GTCR\x02\x00\x01\x00").is_err());
        assert!(
            GtcrnEngine::from_bytes(b"GTCR\x01\x00\x09\x00\x80\x3e\x00\x00\x00\x02\x00\x01")
                .is_err()
        );
    }

    #[test]
    fn runs_synthetic_zero_weights_with_finite_output() {
        let blob = synthetic_zero_gtcrn_fp32();
        let parsed = GtcrnEngine::from_bytes(&blob);
        assert!(parsed.is_ok());
        if let Ok(mut engine) = parsed {
            assert_eq!(engine.precision(), WeightPrecision::Fp32);
            let frame = [0.1f32; HOP_SAMPLES];
            let out_frame = engine.process_frame(&frame);
            assert_eq!(out_frame.len(), HOP_SAMPLES);
            assert!(out_frame.iter().all(|v| v.is_finite()));
            // Zero weights produce zero mask -> zero enhanced spectrum -> zero output
            assert!(out_frame.iter().all(|v| v.abs() < 1e-6));

            let pcm = vec![0.25f32; HOP_SAMPLES * 4 + 37];
            let denoised = engine.denoise_pcm(&pcm);
            assert_eq!(denoised.len(), pcm.len());
            assert!(denoised.iter().all(|v| v.is_finite()));
        }
    }
}
