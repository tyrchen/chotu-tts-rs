//! Pure-Rust CAM++ speaker verification engine (`CAMP` v1 binary format + `tensa-zoo-rt` kernels).
//!
//! Architecture:
//! - 16 kHz Kaldi Povey 80-bin log-Mel filterbank with utterance-level CMN (`KaldiFbank80`)
//! - `FCM` 2D ResNet front-end (`conv1` -> 4 `BasicResBlock`s -> `conv2` -> zero-copy flatten
//!   `[32, 10, T]` -> `[320, T]`)
//! - Initial `TDNN` (`Conv1d(320 -> 128, k=5, stride=2, pad=2)`) + ReLU
//! - 3 `CAMDenseTDNNBlock` stages (`[12, 24, 16]` layers, growth=32, bottleneck=128, 100-frame +
//!   global context-aware masking evaluated per segment) + `TransitLayer`s
//! - Unbiased `StatsPool(ddof=1, eps=1e-7)` -> folded `DenseLayer` (`1024 -> emb_dim`) -> unit L2
//!   normalization.

use tensa_zoo_rt::{
    BinaryReader,
    audio::{KALDI_NUM_MELS, KaldiFbank80},
    conv::{Conv1dParams, Conv2dParams, conv1d_f32_fused_with_scratch, conv2d_f32_fused},
    norm::batch_norm_infer_inplace,
    quant::{dequant_row_q8, linear_q8_per_channel_batch_with_scratch},
    simd::{
        EpilogueAct, add_slice_f32, dot_f32, l2_normalize_inplace, linear_batch, linear_vec,
        relu_inplace, sigmoid_inplace, stats_pool_1d_f32, sum_sq,
    },
};

/// Binary magic header for `.camp` checkpoint files (`b"CAMP"`).
pub const CAMP_MAGIC: &[u8; 4] = b"CAMP";
/// Supported `CAMP` binary format version (`1`).
pub const CAMP_VERSION: u16 = 1;
/// Minimum number of Kaldi fbank frames required by the strided TDNN stem.
const MIN_FBANK_FRAMES: usize = 4;
/// Unbiased variance epsilon used in WeSpeaker `StatsPool` (`1e-7`).
const STATS_POOL_EPS: f32 = 1e-7;
/// L2 normalization epsilon (`1e-12`).
const L2_NORM_EPS: f32 = 1e-12;

/// Weight storage precision encoded in a `CAMP` v1 binary checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum CamPlusPlusPrecision {
    /// Full 32-bit floating-point weights.
    Fp32 = 0,
    /// Per-output-channel symmetric signed INT8 weights with FP32 channel scales.
    PerChannelI8 = 1,
}

impl CamPlusPlusPrecision {
    fn from_u16(raw: u16) -> Result<Self, String> {
        match raw {
            0 => Ok(Self::Fp32),
            1 => Ok(Self::PerChannelI8),
            other => Err(format!("campplus: unsupported precision code {other}")),
        }
    }
}

/// Architectural configuration parsed from the 32-byte `CAMP` v1 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CamPlusPlusConfig {
    /// Weight storage precision.
    pub precision: CamPlusPlusPrecision,
    /// Input filterbank dimension (`80`).
    pub feat_dim: usize,
    /// Output speaker embedding dimension (`512` for WeSpeaker VoxCeleb, `192` for 3D-Speaker).
    pub emb_dim: usize,
    /// `FCM` 2D ResNet channel width (`32`).
    pub m_channels: usize,
    /// Initial `TDNN` output channel count (`128`).
    pub init_channels: usize,
    /// Dense TDNN per-layer growth rate (`32`).
    pub growth_rate: usize,
    /// Bottleneck channel width (`128`).
    pub bn_channels: usize,
    /// Segment pooling window in TDNN frames (`100`).
    pub seg_len: usize,
    /// Layer counts across the 3 dense stages (`[12, 24, 16]`).
    pub block_layers: [usize; 3],
    /// Local Conv1d kernel sizes across the 3 dense stages (`[3, 3, 3]`).
    pub block_kernels: [usize; 3],
    /// Local Conv1d dilations across the 3 dense stages (`[1, 2, 2]`).
    pub block_dilations: [usize; 3],
    /// Whether `out_bn + ReLU` is folded directly into the final transit layer (WeSpeaker ONNX).
    pub transit_last_relu_bias: bool,
    /// Whether the 85K-parameter FCM 2D front-end weights are stored in FP16 for high cosine
    /// fidelity while all 1D TDNN/CAM/Transit/Dense weights remain per-channel INT8.
    pub fcm_fp16: bool,
}

/// Compact pre-folded eval-mode affine BatchNorm (`y = x * scale + shift`).
#[derive(Debug, Clone)]
struct AffineBn {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

/// Row-major dense matrix stored either as per-channel symmetric INT8 (SDOT-ready) or FP32.
#[derive(Debug, Clone)]
enum MatrixWeight {
    Fp32(Vec<f32>),
    I8 { q: Vec<i8>, scales: Vec<f32> },
}

impl MatrixWeight {
    #[allow(clippy::too_many_arguments)]
    fn run_batch(
        &self,
        x_tc: &[f32],
        t_len: usize,
        in_dim: usize,
        out_dim: usize,
        bias: Option<&[f32]>,
        out_tc: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Fp32(w) => {
                if let Some(b) = bias {
                    linear_batch(x_tc, in_dim, t_len, in_dim, w, out_dim, b, out_tc, false);
                } else {
                    let zeros = vec![0.0f32; out_dim];
                    linear_batch(
                        x_tc, in_dim, t_len, in_dim, w, out_dim, &zeros, out_tc, false,
                    );
                }
            }
            Self::I8 { q, scales } => {
                linear_q8_per_channel_batch_with_scratch(
                    x_tc, in_dim, t_len, in_dim, q, scales, out_dim, bias, out_tc, false, scratch,
                );
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Conv2dLayer {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Debug, Clone)]
struct BasicResBlock {
    conv1: Conv2dLayer,
    conv2: Conv2dLayer,
    shortcut: Option<Conv2dLayer>,
    stride_h: usize,
}

#[derive(Debug, Clone)]
struct FcmFrontEnd {
    conv1: Conv2dLayer,
    blocks: [BasicResBlock; 4],
    conv2: Conv2dLayer,
}

#[derive(Debug, Clone)]
struct CamLayer {
    linear_local_w: Vec<f32>, // [growth, bn_ch, k]
    linear1_w: Vec<f32>,      // [bn_ch/2, bn_ch]
    linear1_b: Vec<f32>,      // [bn_ch/2]
    linear2_w: Vec<f32>,      // [growth, bn_ch/2]
    linear2_b: Vec<f32>,      // [growth]
    kernel_size: usize,
    dilation: usize,
}

#[derive(Debug, Clone)]
struct CamDenseLayer {
    in_ch: usize,
    nonlinear1: AffineBn,
    linear1_w: MatrixWeight, // [bn_ch, in_ch]
    linear1_b: Vec<f32>,     // [bn_ch]
    cam: CamLayer,
}

#[derive(Debug, Clone)]
struct TransitLayer {
    in_ch: usize,
    out_ch: usize,
    nonlinear: AffineBn,
    linear_w: MatrixWeight, // [out_ch, in_ch]
    linear_b: Option<Vec<f32>>,
    apply_relu: bool,
}

/// Pure-Rust CAM++ speaker embedding engine backed by `tensa-zoo-rt` SIMD128 / Relaxed-SIMD
/// microkernels.
#[derive(Debug, Clone)]
pub struct CamPlusPlusEngine {
    config: CamPlusPlusConfig,
    fbank: KaldiFbank80,
    head: FcmFrontEnd,
    tdnn_w: Vec<f32>,
    tdnn_b: Vec<f32>,
    stages: Vec<(Vec<CamDenseLayer>, TransitLayer)>,
    out_bn: Option<AffineBn>,
    final_ch: usize,
    dense_w: Vec<f32>,
    dense_b: Vec<f32>,
    bn_zeros: Vec<f32>,
    bn_ones: Vec<f32>,
    max_stage_ch: usize,
}

/// Computes cosine similarity in `[-1.0, 1.0]` between two equal-length embeddings using
/// [`tensa_zoo_rt::simd::dot_f32`] and [`tensa_zoo_rt::simd::sum_sq`].
///
/// Returns `0.0` if the slices are empty, differ in length, or have near-zero norm.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let na = sum_sq(a);
    let nb = sum_sq(b);
    let denom = (na * nb).sqrt();
    if denom <= L2_NORM_EPS || !denom.is_finite() {
        return 0.0;
    }
    (dot_f32(a, b) / denom).clamp(-1.0, 1.0)
}

fn read_bn(r: &mut BinaryReader<'_>, channels: usize) -> Result<AffineBn, String> {
    let scale = r.vec_f32(channels).map_err(str::to_owned)?;
    let shift = r.vec_f32(channels).map_err(str::to_owned)?;
    Ok(AffineBn { scale, shift })
}

fn read_weight_f32(
    r: &mut BinaryReader<'_>,
    precision: CamPlusPlusPrecision,
    out_c: usize,
    in_elems: usize,
) -> Result<Vec<f32>, String> {
    let total = out_c
        .checked_mul(in_elems)
        .ok_or_else(|| "campplus: weight size overflow".to_owned())?;
    match precision {
        CamPlusPlusPrecision::Fp32 => r.vec_f32(total).map_err(str::to_owned),
        CamPlusPlusPrecision::PerChannelI8 => {
            let scales = r.vec_f32(out_c).map_err(str::to_owned)?;
            let raw = r.take(total).map_err(str::to_owned)?;
            r.align4().map_err(str::to_owned)?;
            let mut q_row = vec![0i8; in_elems];
            let mut out = vec![0.0f32; total];
            for c in 0..out_c {
                let src = &raw[c * in_elems..(c + 1) * in_elems];
                for (dst, &b) in q_row.iter_mut().zip(src.iter()) {
                    *dst = b as i8;
                }
                dequant_row_q8(
                    &q_row,
                    scales[c],
                    &mut out[c * in_elems..(c + 1) * in_elems],
                );
            }
            Ok(out)
        }
    }
}

fn read_weight_matrix(
    r: &mut BinaryReader<'_>,
    precision: CamPlusPlusPrecision,
    out_c: usize,
    in_c: usize,
) -> Result<MatrixWeight, String> {
    let total = out_c
        .checked_mul(in_c)
        .ok_or_else(|| "campplus: matrix weight size overflow".to_owned())?;
    match precision {
        CamPlusPlusPrecision::Fp32 => {
            Ok(MatrixWeight::Fp32(r.vec_f32(total).map_err(str::to_owned)?))
        }
        CamPlusPlusPrecision::PerChannelI8 => {
            let scales = r.vec_f32(out_c).map_err(str::to_owned)?;
            let raw = r.take(total).map_err(str::to_owned)?;
            r.align4().map_err(str::to_owned)?;
            let mut q = Vec::with_capacity(total);
            for &b in raw {
                q.push(b as i8);
            }
            Ok(MatrixWeight::I8 { q, scales })
        }
    }
}

fn read_conv2d(
    r: &mut BinaryReader<'_>,
    precision: CamPlusPlusPrecision,
    fcm_fp16: bool,
    out_c: usize,
    in_c: usize,
    k_h: usize,
    k_w: usize,
) -> Result<Conv2dLayer, String> {
    let weight = if fcm_fp16 {
        let total = out_c
            .checked_mul(in_c * k_h * k_w)
            .ok_or_else(|| "campplus: conv2d weight size overflow".to_owned())?;
        let w = r.vec_f16_as_f32(total).map_err(str::to_owned)?;
        r.align4().map_err(str::to_owned)?;
        w
    } else {
        read_weight_f32(r, precision, out_c, in_c * k_h * k_w)?
    };
    let bias = r.vec_f32(out_c).map_err(str::to_owned)?;
    Ok(Conv2dLayer { weight, bias })
}

#[inline]
fn transpose_cl_to_tc(src_cl: &[f32], channels: usize, t_len: usize, dst_tc: &mut [f32]) {
    for c in 0..channels {
        let ch = &src_cl[c * t_len..(c + 1) * t_len];
        for (t, &v) in ch.iter().enumerate() {
            dst_tc[t * channels + c] = v;
        }
    }
}

#[inline]
fn transpose_tc_to_cl(src_tc: &[f32], t_len: usize, channels: usize, dst_cl: &mut [f32]) {
    for t in 0..t_len {
        let row = &src_tc[t * channels..(t + 1) * channels];
        for (c, &v) in row.iter().enumerate() {
            dst_cl[c * t_len + t] = v;
        }
    }
}

impl CamPlusPlusEngine {
    /// Parses a `CAMP` v1 binary checkpoint into a ready-to-run inference engine.
    ///
    /// # Errors
    ///
    /// Returns an error string if the header magic/version is invalid, dimensions are
    /// inconsistent, or the buffer is truncated.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = BinaryReader::new(bytes);
        let magic = r.take(4).map_err(str::to_owned)?;
        if magic != CAMP_MAGIC {
            return Err("campplus: invalid magic header (expected CAMP)".to_owned());
        }
        let version = r.u16().map_err(str::to_owned)?;
        if version != CAMP_VERSION {
            return Err(format!("campplus: unsupported CAMP version {version}"));
        }
        let precision = CamPlusPlusPrecision::from_u16(r.u16().map_err(str::to_owned)?)?;
        let feat_dim = usize::from(r.u16().map_err(str::to_owned)?);
        let emb_dim = usize::from(r.u16().map_err(str::to_owned)?);
        let m_channels = usize::from(r.u16().map_err(str::to_owned)?);
        let init_channels = usize::from(r.u16().map_err(str::to_owned)?);
        let growth_rate = usize::from(r.u16().map_err(str::to_owned)?);
        let bn_channels = usize::from(r.u16().map_err(str::to_owned)?);
        let seg_len = usize::from(r.u16().map_err(str::to_owned)?);
        let block_layers = [
            usize::from(r.u8().map_err(str::to_owned)?),
            usize::from(r.u8().map_err(str::to_owned)?),
            usize::from(r.u8().map_err(str::to_owned)?),
        ];
        let block_kernels = [
            usize::from(r.u8().map_err(str::to_owned)?),
            usize::from(r.u8().map_err(str::to_owned)?),
            usize::from(r.u8().map_err(str::to_owned)?),
        ];
        let block_dilations = [
            usize::from(r.u8().map_err(str::to_owned)?),
            usize::from(r.u8().map_err(str::to_owned)?),
            usize::from(r.u8().map_err(str::to_owned)?),
        ];
        let flags = r.u8().map_err(str::to_owned)?;
        let transit_last_relu_bias = (flags & 1) != 0;
        let fcm_fp16 = (flags & 2) != 0;

        if feat_dim != KALDI_NUM_MELS
            || emb_dim == 0
            || m_channels == 0
            || init_channels == 0
            || growth_rate == 0
            || bn_channels < 2
            || !bn_channels.is_multiple_of(2)
            || seg_len == 0
        {
            return Err("campplus: invalid architecture dimensions in CAMP header".to_owned());
        }

        let config = CamPlusPlusConfig {
            precision,
            feat_dim,
            emb_dim,
            m_channels,
            init_channels,
            growth_rate,
            bn_channels,
            seg_len,
            block_layers,
            block_kernels,
            block_dilations,
            transit_last_relu_bias,
            fcm_fp16,
        };

        // 1. FCM 2D ResNet front-end
        let head_conv1 = read_conv2d(&mut r, precision, fcm_fp16, m_channels, 1, 3, 3)?;
        let strides = [2usize, 1, 2, 1];
        let mut block_vec = Vec::with_capacity(4);
        for stride_h in strides {
            let conv1 = read_conv2d(&mut r, precision, fcm_fp16, m_channels, m_channels, 3, 3)?;
            let conv2 = read_conv2d(&mut r, precision, fcm_fp16, m_channels, m_channels, 3, 3)?;
            let shortcut = if stride_h > 1 {
                Some(read_conv2d(
                    &mut r, precision, fcm_fp16, m_channels, m_channels, 1, 1,
                )?)
            } else {
                None
            };
            block_vec.push(BasicResBlock {
                conv1,
                conv2,
                shortcut,
                stride_h,
            });
        }
        let blocks: [BasicResBlock; 4] = block_vec
            .try_into()
            .map_err(|_| "campplus: failed to build FCM blocks".to_owned())?;
        let head_conv2 = read_conv2d(&mut r, precision, fcm_fp16, m_channels, m_channels, 3, 3)?;
        let head = FcmFrontEnd {
            conv1: head_conv1,
            blocks,
            conv2: head_conv2,
        };

        // 2. Initial TDNN (k=5, stride=2, pad=2)
        let fcm_out_ch = m_channels * (feat_dim / 8);
        let tdnn_w = read_weight_f32(&mut r, precision, init_channels, fcm_out_ch * 5)?;
        let tdnn_b = r.vec_f32(init_channels).map_err(str::to_owned)?;

        // 3. 3 CAMDenseTDNN stages + Transit layers
        let mut ch = init_channels;
        let mut max_stage_ch = init_channels;
        let mut stages = Vec::with_capacity(3);
        let reduced = bn_channels / 2;

        for stage_idx in 0..3 {
            let num_layers = block_layers[stage_idx];
            let k = block_kernels[stage_idx];
            let d = block_dilations[stage_idx];
            let mut layers = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let nonlinear1 = read_bn(&mut r, ch)?;
                let linear1_w = read_weight_matrix(&mut r, precision, bn_channels, ch)?;
                let linear1_b = r.vec_f32(bn_channels).map_err(str::to_owned)?;
                let linear_local_w =
                    read_weight_f32(&mut r, precision, growth_rate, bn_channels * k)?;
                let cam_l1_w = read_weight_f32(&mut r, precision, reduced, bn_channels)?;
                let cam_l1_b = r.vec_f32(reduced).map_err(str::to_owned)?;
                let cam_l2_w = read_weight_f32(&mut r, precision, growth_rate, reduced)?;
                let cam_l2_b = r.vec_f32(growth_rate).map_err(str::to_owned)?;
                layers.push(CamDenseLayer {
                    in_ch: ch,
                    nonlinear1,
                    linear1_w,
                    linear1_b,
                    cam: CamLayer {
                        linear_local_w,
                        linear1_w: cam_l1_w,
                        linear1_b: cam_l1_b,
                        linear2_w: cam_l2_w,
                        linear2_b: cam_l2_b,
                        kernel_size: k,
                        dilation: d,
                    },
                });
                ch += growth_rate;
                if ch > max_stage_ch {
                    max_stage_ch = ch;
                }
            }

            let nonlinear = read_bn(&mut r, ch)?;
            let out_ch = ch / 2;
            let is_last_folded = stage_idx == 2 && transit_last_relu_bias;
            let linear_w = read_weight_matrix(&mut r, precision, out_ch, ch)?;
            let linear_b = if is_last_folded {
                Some(r.vec_f32(out_ch).map_err(str::to_owned)?)
            } else {
                None
            };
            stages.push((
                layers,
                TransitLayer {
                    in_ch: ch,
                    out_ch,
                    nonlinear,
                    linear_w,
                    linear_b,
                    apply_relu: is_last_folded,
                },
            ));
            ch = out_ch;
        }

        let out_bn = if transit_last_relu_bias {
            None
        } else {
            Some(read_bn(&mut r, ch)?)
        };

        // 4. Final dense layer (with dense_bn and optional mean_vec folded)
        let dense_w = read_weight_f32(&mut r, precision, emb_dim, ch * 2)?;
        let dense_b = r.vec_f32(emb_dim).map_err(str::to_owned)?;

        if r.remaining() != 0 {
            return Err(format!(
                "campplus: trailing {} unconsumed bytes in CAMP file",
                r.remaining()
            ));
        }

        Ok(Self {
            config,
            fbank: KaldiFbank80::default(),
            head,
            tdnn_w,
            tdnn_b,
            stages,
            out_bn,
            final_ch: ch,
            dense_w,
            dense_b,
            bn_zeros: vec![0.0f32; max_stage_ch],
            bn_ones: vec![1.0f32; max_stage_ch],
            max_stage_ch,
        })
    }

    /// Returns the parsed checkpoint architecture configuration.
    #[must_use]
    pub const fn config(&self) -> CamPlusPlusConfig {
        self.config
    }

    /// Output voiceprint embedding dimension.
    #[must_use]
    pub const fn embedding_dim(&self) -> usize {
        self.config.emb_dim
    }

    /// Extracts a unit L2-normalized speaker voiceprint embedding directly from 16 kHz mono PCM.
    ///
    /// Returns an empty vector if `pcm_16k` produces fewer than 4 frames (55 ms) or contains
    /// non-finite samples.
    #[must_use]
    pub fn extract_embedding(&self, pcm_16k: &[f32]) -> Vec<f32> {
        let Some((fbank_t80, num_frames)) = self.fbank.extract(pcm_16k, true) else {
            return Vec::new();
        };
        self.extract_embedding_from_fbank(&fbank_t80, num_frames)
    }

    /// Extracts a unit L2-normalized speaker voiceprint embedding from `[num_frames, 80]`
    /// utterance-CMN Kaldi Povey log-Mel filterbank features.
    #[must_use]
    pub fn extract_embedding_from_fbank(&self, fbank_t80: &[f32], num_frames: usize) -> Vec<f32> {
        let mut raw = self.forward_fbank_raw(fbank_t80, num_frames);
        if raw.is_empty() {
            return raw;
        }
        l2_normalize_inplace(&mut raw, L2_NORM_EPS);
        raw
    }

    /// Computes the raw (pre-L2-normalization) speaker embedding matching ONNX Runtime's `embs`
    /// output from `[num_frames, 80]` filterbank features.
    #[must_use]
    pub fn forward_fbank_raw(&self, fbank_t80: &[f32], num_frames: usize) -> Vec<f32> {
        if num_frames < MIN_FBANK_FRAMES || fbank_t80.len() != num_frames * self.config.feat_dim {
            return Vec::new();
        }

        let mut scratch = Vec::new();

        // 1. FCM 2D ResNet front-end: [T, 80] -> [C=1, H=80, W=T] -> [C=32, H=10, W=T] == [320, T]
        let fcm_cl = self.run_fcm(fbank_t80, num_frames, &mut scratch);

        // 2. Initial TDNN: Conv1d([320, T] -> [128, T_tdnn], k=5, s=2, p=2) + ReLU
        let fcm_out_ch = self.config.m_channels * (self.config.feat_dim / 8);
        let tdnn_p = Conv1dParams {
            in_channels: fcm_out_ch,
            out_channels: self.config.init_channels,
            in_len: num_frames,
            kernel_size: 5,
            stride: 2,
            padding: 2,
            dilation: 1,
            groups: 1,
        };
        let t_tdnn = tdnn_p.out_len();
        if t_tdnn == 0 {
            return Vec::new();
        }

        // Pre-allocate channels-first dense buffer [max_stage_ch, t_tdnn] so every dense
        // concatenation is a zero-copy append at offset `ch * t_tdnn`.
        let mut cur_cl = vec![0.0f32; self.max_stage_ch * t_tdnn];
        conv1d_f32_fused_with_scratch(
            &fcm_cl,
            &self.tdnn_w,
            Some(&self.tdnn_b),
            tdnn_p,
            EpilogueAct::Relu,
            &mut cur_cl[..self.config.init_channels * t_tdnn],
            &mut scratch,
        );

        let bn_ch = self.config.bn_channels;
        let growth = self.config.growth_rate;
        let reduced = bn_ch / 2;
        let seg_len = self.config.seg_len;

        let mut norm_cl = vec![0.0f32; self.max_stage_ch * t_tdnn];
        let mut norm_tc = vec![0.0f32; t_tdnn * self.max_stage_ch];
        let mut h_tc = vec![0.0f32; t_tdnn * bn_ch];
        let mut h_cl = vec![0.0f32; bn_ch * t_tdnn];
        let mut transit_tc = vec![0.0f32; t_tdnn * (self.max_stage_ch / 2)];
        let mut global_mean = vec![0.0f32; bn_ch];
        let mut ctx_vec = vec![0.0f32; bn_ch];
        let mut mid_vec = vec![0.0f32; reduced];
        let mut gate_vec = vec![0.0f32; growth];

        let mut ch = self.config.init_channels;
        for (layers, transit) in &self.stages {
            for layer in layers {
                debug_assert_eq!(layer.in_ch, ch);
                let active = ch * t_tdnn;

                // Pre-act BN + ReLU into norm_cl (preserving cur_cl for dense concatenation)
                norm_cl[..active].copy_from_slice(&cur_cl[..active]);
                batch_norm_infer_inplace(
                    &mut norm_cl[..active],
                    ch,
                    t_tdnn,
                    &self.bn_zeros[..ch],
                    &self.bn_ones[..ch],
                    Some(&layer.nonlinear1.scale),
                    Some(&layer.nonlinear1.shift),
                    0.0,
                );
                relu_inplace(&mut norm_cl[..active]);

                // Bottleneck 1x1 projection (folded nonlinear2 BN) + ReLU
                transpose_cl_to_tc(&norm_cl[..active], ch, t_tdnn, &mut norm_tc[..active]);
                layer.linear1_w.run_batch(
                    &norm_tc[..active],
                    t_tdnn,
                    ch,
                    bn_ch,
                    Some(&layer.linear1_b),
                    &mut h_tc[..t_tdnn * bn_ch],
                    &mut scratch,
                );
                relu_inplace(&mut h_tc[..t_tdnn * bn_ch]);
                transpose_tc_to_cl(
                    &h_tc[..t_tdnn * bn_ch],
                    t_tdnn,
                    bn_ch,
                    &mut h_cl[..bn_ch * t_tdnn],
                );

                // CAM local dilated Conv1d directly into the appended channel slice of cur_cl
                let pad = ((layer.cam.kernel_size - 1) / 2) * layer.cam.dilation;
                let local_p = Conv1dParams {
                    in_channels: bn_ch,
                    out_channels: growth,
                    in_len: t_tdnn,
                    kernel_size: layer.cam.kernel_size,
                    stride: 1,
                    padding: pad,
                    dilation: layer.cam.dilation,
                    groups: 1,
                };
                let dst_slice = &mut cur_cl[ch * t_tdnn..(ch + growth) * t_tdnn];
                conv1d_f32_fused_with_scratch(
                    &h_cl[..bn_ch * t_tdnn],
                    &layer.cam.linear_local_w,
                    None,
                    local_p,
                    EpilogueAct::None,
                    dst_slice,
                    &mut scratch,
                );

                // Global mean over T_tdnn frames per channel
                let inv_t = 1.0f32 / (t_tdnn as f32);
                for (c, g_slot) in global_mean.iter_mut().enumerate() {
                    let row = &h_cl[c * t_tdnn..(c + 1) * t_tdnn];
                    let mut sum = 0.0f32;
                    for &v in row {
                        sum += v;
                    }
                    *g_slot = sum * inv_t;
                }

                // Context-aware gating evaluated once per 100-frame segment (mathematically
                // identical to frame-wise AveragePool + repeat-interleave + 1x1 MLP)
                let mut seg_start = 0usize;
                while seg_start < t_tdnn {
                    let seg_end = (seg_start + seg_len).min(t_tdnn);
                    let inv_seg = 1.0f32 / ((seg_end - seg_start) as f32);
                    for c in 0..bn_ch {
                        let seg_slice = &h_cl[c * t_tdnn + seg_start..c * t_tdnn + seg_end];
                        let mut sum = 0.0f32;
                        for &v in seg_slice {
                            sum += v;
                        }
                        ctx_vec[c] = sum.mul_add(inv_seg, global_mean[c]);
                    }
                    linear_vec(
                        &ctx_vec,
                        bn_ch,
                        &layer.cam.linear1_w,
                        reduced,
                        &layer.cam.linear1_b,
                        &mut mid_vec,
                    );
                    relu_inplace(&mut mid_vec);
                    linear_vec(
                        &mid_vec,
                        reduced,
                        &layer.cam.linear2_w,
                        growth,
                        &layer.cam.linear2_b,
                        &mut gate_vec,
                    );
                    sigmoid_inplace(&mut gate_vec);

                    for (c, &g) in gate_vec.iter().enumerate() {
                        let out_seg = &mut dst_slice[c * t_tdnn + seg_start..c * t_tdnn + seg_end];
                        for v in out_seg.iter_mut() {
                            *v *= g;
                        }
                    }
                    seg_start = seg_end;
                }

                ch += growth;
            }

            // Transit layer: in-place Pre-act BN + ReLU -> 1x1 channel halving
            debug_assert_eq!(transit.in_ch, ch);
            let active = ch * t_tdnn;
            batch_norm_infer_inplace(
                &mut cur_cl[..active],
                ch,
                t_tdnn,
                &self.bn_zeros[..ch],
                &self.bn_ones[..ch],
                Some(&transit.nonlinear.scale),
                Some(&transit.nonlinear.shift),
                0.0,
            );
            relu_inplace(&mut cur_cl[..active]);
            transpose_cl_to_tc(&cur_cl[..active], ch, t_tdnn, &mut norm_tc[..active]);
            let out_elems = t_tdnn * transit.out_ch;
            transit.linear_w.run_batch(
                &norm_tc[..active],
                t_tdnn,
                ch,
                transit.out_ch,
                transit.linear_b.as_deref(),
                &mut transit_tc[..out_elems],
                &mut scratch,
            );
            if transit.apply_relu {
                relu_inplace(&mut transit_tc[..out_elems]);
            }
            transpose_tc_to_cl(
                &transit_tc[..out_elems],
                t_tdnn,
                transit.out_ch,
                &mut cur_cl[..out_elems],
            );
            ch = transit.out_ch;
        }

        if let Some(out_bn) = &self.out_bn {
            let active = ch * t_tdnn;
            batch_norm_infer_inplace(
                &mut cur_cl[..active],
                ch,
                t_tdnn,
                &self.bn_zeros[..ch],
                &self.bn_ones[..ch],
                Some(&out_bn.scale),
                Some(&out_bn.shift),
                0.0,
            );
            relu_inplace(&mut cur_cl[..active]);
        }

        // 4. Unbiased StatsPool (ddof=1, eps=1e-7) over [final_ch, t_tdnn] -> [2 * final_ch]
        let mut stats = vec![0.0f32; self.final_ch * 2];
        stats_pool_1d_f32(
            &cur_cl[..self.final_ch * t_tdnn],
            self.final_ch,
            t_tdnn,
            STATS_POOL_EPS,
            &mut stats,
        );

        // 5. Final folded dense projection -> [emb_dim]
        let mut emb = vec![0.0f32; self.config.emb_dim];
        linear_vec(
            &stats,
            self.final_ch * 2,
            &self.dense_w,
            self.config.emb_dim,
            &self.dense_b,
            &mut emb,
        );
        emb
    }

    fn run_fcm(&self, fbank_t80: &[f32], t_len: usize, scratch: &mut Vec<f32>) -> Vec<f32> {
        let feat_dim = self.config.feat_dim;
        let m = self.config.m_channels;

        // Transpose [T, 80] -> [C=1, H=80, W=T]
        let mut x_chw = vec![0.0f32; feat_dim * t_len];
        for t in 0..t_len {
            let row = &fbank_t80[t * feat_dim..(t + 1) * feat_dim];
            for (f, &v) in row.iter().enumerate() {
                x_chw[f * t_len + t] = v;
            }
        }

        let mut h = feat_dim;
        let mut cur = vec![0.0f32; m * h * t_len];
        conv2d_f32_fused(
            &x_chw,
            &self.head.conv1.weight,
            Some(&self.head.conv1.bias),
            Conv2dParams {
                in_channels: 1,
                out_channels: m,
                in_h: h,
                in_w: t_len,
                kernel_h: 3,
                kernel_w: 3,
                stride_h: 1,
                stride_w: 1,
                pad_h: 1,
                pad_w: 1,
                dilation_h: 1,
                dilation_w: 1,
                groups: 1,
            },
            EpilogueAct::Relu,
            &mut cur,
            scratch,
        );

        let mut mid = vec![0.0f32; m * h * t_len];
        let mut out = vec![0.0f32; m * h * t_len];
        let mut sc_buf = vec![0.0f32; m * h * t_len];

        for blk in &self.head.blocks {
            let p1 = Conv2dParams {
                in_channels: m,
                out_channels: m,
                in_h: h,
                in_w: t_len,
                kernel_h: 3,
                kernel_w: 3,
                stride_h: blk.stride_h,
                stride_w: 1,
                pad_h: 1,
                pad_w: 1,
                dilation_h: 1,
                dilation_w: 1,
                groups: 1,
            };
            let (h_next, _) = p1.out_hw();
            let next_len = m * h_next * t_len;
            conv2d_f32_fused(
                &cur[..m * h * t_len],
                &blk.conv1.weight,
                Some(&blk.conv1.bias),
                p1,
                EpilogueAct::Relu,
                &mut mid[..next_len],
                scratch,
            );
            conv2d_f32_fused(
                &mid[..next_len],
                &blk.conv2.weight,
                Some(&blk.conv2.bias),
                Conv2dParams {
                    in_channels: m,
                    out_channels: m,
                    in_h: h_next,
                    in_w: t_len,
                    kernel_h: 3,
                    kernel_w: 3,
                    stride_h: 1,
                    stride_w: 1,
                    pad_h: 1,
                    pad_w: 1,
                    dilation_h: 1,
                    dilation_w: 1,
                    groups: 1,
                },
                EpilogueAct::None,
                &mut out[..next_len],
                scratch,
            );

            if let Some(sc) = &blk.shortcut {
                conv2d_f32_fused(
                    &cur[..m * h * t_len],
                    &sc.weight,
                    Some(&sc.bias),
                    Conv2dParams {
                        in_channels: m,
                        out_channels: m,
                        in_h: h,
                        in_w: t_len,
                        kernel_h: 1,
                        kernel_w: 1,
                        stride_h: blk.stride_h,
                        stride_w: 1,
                        pad_h: 0,
                        pad_w: 0,
                        dilation_h: 1,
                        dilation_w: 1,
                        groups: 1,
                    },
                    EpilogueAct::None,
                    &mut sc_buf[..next_len],
                    scratch,
                );
                add_slice_f32(&mut out[..next_len], &sc_buf[..next_len]);
            } else {
                add_slice_f32(&mut out[..next_len], &cur[..next_len]);
            }
            relu_inplace(&mut out[..next_len]);
            cur[..next_len].copy_from_slice(&out[..next_len]);
            h = h_next;
        }

        let p_last = Conv2dParams {
            in_channels: m,
            out_channels: m,
            in_h: h,
            in_w: t_len,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 2,
            stride_w: 1,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let (h_final, _) = p_last.out_hw();
        let mut fcm_out = vec![0.0f32; m * h_final * t_len];
        conv2d_f32_fused(
            &cur[..m * h * t_len],
            &self.head.conv2.weight,
            Some(&self.head.conv2.bias),
            p_last,
            EpilogueAct::Relu,
            &mut fcm_out,
            scratch,
        );
        // [C=32, H=10, W=T] is already contiguous [320, T] in channels-first layout!
        fcm_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_voice(f0: f32, f1: f32, f2: f32, dur_sec: f32) -> Vec<f32> {
        let n = (dur_sec * 16_000.0) as usize;
        let mut pcm = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f32) / 16_000.0;
            let env = 0.35 + 0.65 * (0.5 + 0.5 * (2.0 * core::f32::consts::PI * 3.5 * t).sin());
            let sig = 0.45 * (2.0 * core::f32::consts::PI * f0 * t).sin()
                + 0.25 * (2.0 * core::f32::consts::PI * 2.0 * f0 * t).sin()
                + 0.20 * (2.0 * core::f32::consts::PI * f1 * t).sin()
                + 0.10 * (2.0 * core::f32::consts::PI * f2 * t).sin();
            pcm.push(sig * env * 0.4);
        }
        pcm
    }

    #[test]
    fn cosine_similarity_handles_unit_scaled_and_edge_cases() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
        assert!((cosine_similarity(&[3.0, 4.0], &[6.0, 8.0]) - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn rejects_corrupt_header_or_truncated_payload() {
        assert!(CamPlusPlusEngine::from_bytes(b"NOPE").is_err());
        let mut bad_ver = vec![0u8; 32];
        bad_ver[..4].copy_from_slice(CAMP_MAGIC);
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert!(CamPlusPlusEngine::from_bytes(&bad_ver).is_err());
    }

    #[test]
    fn real_checkpoint_extracts_unit_voiceprints_and_separates_speakers() {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/campplus_voxceleb_i8.camp");
        if !model_path.exists() {
            return;
        }
        let bytes = std::fs::read(&model_path).ok().unwrap_or_default();
        let engine = match CamPlusPlusEngine::from_bytes(&bytes) {
            Ok(e) => e,
            Err(e) => panic!("failed to parse campplus_voxceleb_i8.camp: {e}"),
        };
        assert_eq!(engine.embedding_dim(), 512);
        assert_eq!(
            engine.config().precision,
            CamPlusPlusPrecision::PerChannelI8
        );

        // Short audio cleanly returns empty
        assert!(engine.extract_embedding(&[0.0f32; 100]).is_empty());

        let spk_a1 = synthetic_voice(125.0, 520.0, 1450.0, 2.0);
        let spk_a2 = synthetic_voice(128.0, 530.0, 1460.0, 2.0);
        let spk_b = synthetic_voice(265.0, 920.0, 2650.0, 2.0);

        let emb_a1 = engine.extract_embedding(&spk_a1);
        let emb_a2 = engine.extract_embedding(&spk_a2);
        let emb_b = engine.extract_embedding(&spk_b);

        assert_eq!(emb_a1.len(), 512);
        assert_eq!(emb_a2.len(), 512);
        assert_eq!(emb_b.len(), 512);

        let norm_a1 = sum_sq(&emb_a1).sqrt();
        assert!((norm_a1 - 1.0).abs() < 1e-4, "norm={norm_a1}");
        let sim_self = cosine_similarity(&emb_a1, &emb_a1);
        let sim_same = cosine_similarity(&emb_a1, &emb_a2);
        let sim_diff = cosine_similarity(&emb_a1, &emb_b);
        assert!((sim_self - 1.0).abs() < 1e-5, "sim_self={sim_self}");
        assert!(
            sim_same > sim_diff,
            "expected same-like ({sim_same}) > distinct ({sim_diff})"
        );
    }
}
