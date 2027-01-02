//! Pure-Rust `#![forbid(unsafe_code)]` RTMPose-t 17-keypoint COCO human body pose estimation
//! engine (CSPNeXt-tiny backbone + SPP + ChannelAttention + RTMCCHead + Gated Attention Unit +
//! SimCC 1D coordinate decoding) built on `tensa-zoo-rt` / `tensa-cpu-kernels`.

use core::fmt::Write as _;

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{RopeMode, rope_inplace_f32};
use tensa_zoo_rt::conv::{
    Conv2dParams, conv2d_1x1_prepacked_fused, conv2d_f32_fused, conv2d_winograd_3x3_prepacked,
    prepack_conv2d_1x1_weight, prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
};
use tensa_zoo_rt::norm::rms_norm_inplace;
use tensa_zoo_rt::simd::{
    EpilogueAct, add_slice_f32, dot_f32, hard_sigmoid_inplace, linear_batch, linear_vec,
    packed_rhs_len, scale_slice_f32, silu_inplace, squared_relu_inplace,
};
use tensa_zoo_rt::vision::{
    ResizeMode, bilinear_resize_2d_f32, concat_channels_f32, global_avg_pool_2d_f32,
    max_pool_2d_f32, se_channel_scale_2d_f32, simcc_argmax_1d_f32,
};

pub use crate::keypoints::{COCO_KEYPOINTS, COCO_SKELETON, NUM_KEYPOINTS};

const MAGIC: &[u8; 4] = b"RPOS";
const FORMAT_VERSION: u16 = 1;
const FLAG_POS_ENC: u16 = 1 << 0;

/// Default RTMPose-t input width in pixels (`192`).
pub const INPUT_WIDTH: usize = 192;
/// Default RTMPose-t input height in pixels (`256`).
pub const INPUT_HEIGHT: usize = 256;

/// ImageNet RGB channel means matching MMPose `PoseDataPreprocessor(bgr_to_rgb=True)`.
const IMAGENET_MEAN: [f32; 3] = [123.675, 116.28, 103.53];
/// Inverse ImageNet RGB channel standard deviations (`1.0 / std`).
const IMAGENET_INV_STD: [f32; 3] = [1.0 / 58.395, 1.0 / 57.12, 1.0 / 57.375];

/// ScaleNorm epsilon squared (`(1e-5)^2 = 1e-10`) so `sqrt(mean_sq + eps_sq) == max(rms, 1e-5)`.
const SCALE_NORM_EPS_SQ: f32 = 1e-10;

/// Compact `.rpose` weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtmPosePrecision {
    /// Full IEEE-754 FP16 (`~6.36 MiB`).
    Fp16 = 1,
    /// Pure per-channel symmetric INT8 (`~3.22 MiB`).
    Int8 = 2,
    /// Hybrid INT8 (`stem + stage1 + stage2` FP16, `stage3 + stage4 + head` per-channel INT8,
    /// `~3.33 MiB`, `<= 1.0 px` parity error).
    HybridInt8 = 3,
}

/// Decoded 2D COCO body keypoint in original image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint {
    /// COCO keypoint index (`0..17`).
    pub index: usize,
    /// Human-readable COCO landmark name (e.g. `"nose"`, `"left_elbow"`).
    pub name: &'static str,
    /// Horizontal pixel coordinate in `[0, image_width]`.
    pub x: f32,
    /// Vertical pixel coordinate in `[0, image_height]`.
    pub y: f32,
    /// SimCC confidence score (`min(max_x_logit, max_y_logit)`).
    pub score: f32,
}

#[derive(Debug, Clone)]
enum ConvWeight {
    Unpacked(Vec<f32>),
    Pointwise1x1(Vec<f32>),
    Winograd3x3(Vec<f32>),
}

#[derive(Debug, Clone)]
struct ConvLayer {
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
    groups: usize,
    weight: ConvWeight,
    bias: Vec<f32>,
}

impl ConvLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: RtmPosePrecision,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
    ) -> Result<Self, &'static str> {
        let cols = (in_c / groups) * k * k;
        let raw = read_matrix(r, prec, out_c, cols)?;
        let bias = r.vec_f32(out_c)?;
        let weight = if groups == 1 && k == 1 && stride == 1 && pad == 0 {
            let mut packed = vec![0.0f32; packed_rhs_len(out_c, in_c)];
            prepack_conv2d_1x1_weight(&raw, out_c, in_c, &mut packed);
            ConvWeight::Pointwise1x1(packed)
        } else if groups == 1 && k == 3 && stride == 1 && pad == 1 && in_c >= 8 && out_c >= 8 {
            let mut packed = vec![0.0f32; winograd_3x3_packed_filter_len(out_c, in_c)];
            prepack_winograd_3x3_filter(&raw, out_c, in_c, &mut packed);
            ConvWeight::Winograd3x3(packed)
        } else {
            ConvWeight::Unpacked(raw)
        };
        Ok(Self {
            in_c,
            out_c,
            k,
            stride,
            pad,
            groups,
            weight,
            bias,
        })
    }

    fn params(&self, in_h: usize, in_w: usize) -> Conv2dParams {
        Conv2dParams {
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_h,
            in_w,
            kernel_h: self.k,
            kernel_w: self.k,
            stride_h: self.stride,
            stride_w: self.stride,
            pad_h: self.pad,
            pad_w: self.pad,
            dilation_h: 1,
            dilation_w: 1,
            groups: self.groups,
        }
    }

    fn forward_into(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        act: EpilogueAct,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        let p = self.params(in_h, in_w);
        let (oh, ow) = p.out_hw();
        let need = self.out_c * oh * ow;
        out.resize(need, 0.0);
        match &self.weight {
            ConvWeight::Pointwise1x1(pw) => {
                conv2d_1x1_prepacked_fused(
                    input,
                    pw,
                    Some(&self.bias),
                    self.in_c,
                    self.out_c,
                    oh * ow,
                    act,
                    &mut out[..need],
                    scratch,
                );
            }
            ConvWeight::Winograd3x3(pw) => {
                conv2d_winograd_3x3_prepacked(
                    input,
                    pw,
                    Some(&self.bias),
                    self.in_c,
                    self.out_c,
                    in_h,
                    in_w,
                    act,
                    &mut out[..need],
                    scratch,
                );
            }
            ConvWeight::Unpacked(w) => {
                conv2d_f32_fused(
                    input,
                    w,
                    Some(&self.bias),
                    p,
                    act,
                    &mut out[..need],
                    scratch,
                );
            }
        }
        (oh, ow)
    }

    fn forward_silu_into(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        self.forward_into(input, in_h, in_w, EpilogueAct::Silu, out, scratch)
    }

    fn forward_raw_into(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        self.forward_into(input, in_h, in_w, EpilogueAct::None, out, scratch)
    }
}

#[derive(Debug, Clone)]
struct LinearNoBias {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    zero_bias: Vec<f32>,
}

impl LinearNoBias {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: RtmPosePrecision,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, &'static str> {
        let weight = read_matrix(r, prec, out_dim, in_dim)?;
        Ok(Self {
            in_dim,
            out_dim,
            weight,
            zero_bias: vec![0.0; out_dim],
        })
    }

    fn forward_batch(&self, x: &[f32], t_len: usize, out: &mut Vec<f32>) {
        out.resize(t_len * self.out_dim, 0.0);
        linear_batch(
            x,
            self.in_dim,
            t_len,
            self.in_dim,
            &self.weight,
            self.out_dim,
            &self.zero_bias,
            out,
            false,
        );
    }
}

/// CSPNeXt Cross-Stage Partial layer with 5×5 depthwise-separable block & ChannelAttention.
#[derive(Debug, Clone)]
struct CspLayer {
    channels: usize,
    add_identity: bool,
    main_conv: ConvLayer,
    short_conv: ConvLayer,
    blk_conv1: ConvLayer,
    blk_dw: ConvLayer,
    blk_pw: ConvLayer,
    att_weight: Vec<f32>,
    att_bias: Vec<f32>,
    final_conv: ConvLayer,
}

impl CspLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: RtmPosePrecision,
        channels: usize,
        add_identity: bool,
    ) -> Result<Self, &'static str> {
        let mid = channels / 2;
        let main_conv = ConvLayer::from_reader(r, prec, mid, channels, 1, 1, 0, 1)?;
        let short_conv = ConvLayer::from_reader(r, prec, mid, channels, 1, 1, 0, 1)?;
        let blk_conv1 = ConvLayer::from_reader(r, prec, mid, mid, 3, 1, 1, 1)?;
        let blk_dw = ConvLayer::from_reader(r, prec, mid, mid, 5, 1, 2, mid)?;
        let blk_pw = ConvLayer::from_reader(r, prec, mid, mid, 1, 1, 0, 1)?;
        let att_weight = read_matrix(r, prec, channels, channels)?;
        let att_bias = r.vec_f32(channels)?;
        let final_conv = ConvLayer::from_reader(r, prec, channels, channels, 1, 1, 0, 1)?;
        Ok(Self {
            channels,
            add_identity,
            main_conv,
            short_conv,
            blk_conv1,
            blk_dw,
            blk_pw,
            att_weight,
            att_bias,
            final_conv,
        })
    }

    fn forward_into(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        let mut x_short = Vec::new();
        self.short_conv
            .forward_silu_into(input, h, w, &mut x_short, scratch);

        let mut x_main = Vec::new();
        self.main_conv
            .forward_silu_into(input, h, w, &mut x_main, scratch);

        let mut t1 = Vec::new();
        let mut t2 = Vec::new();
        self.blk_conv1
            .forward_silu_into(&x_main, h, w, &mut t1, scratch);
        self.blk_dw.forward_silu_into(&t1, h, w, &mut t2, scratch);
        self.blk_pw.forward_silu_into(&t2, h, w, &mut t1, scratch);
        if self.add_identity {
            add_slice_f32(&mut t1, &x_main);
        }

        let mut x_cat = concat_channels_f32(&[&t1, &x_short]);
        let hw = h * w;
        let mut gap = vec![0.0f32; self.channels];
        global_avg_pool_2d_f32(&x_cat, self.channels, hw, &mut gap);

        let mut se = vec![0.0f32; self.channels];
        linear_vec(
            &gap,
            self.channels,
            &self.att_weight,
            self.channels,
            &self.att_bias,
            &mut se,
        );
        hard_sigmoid_inplace(&mut se);
        se_channel_scale_2d_f32(&mut x_cat, &se, self.channels, hw);

        self.final_conv
            .forward_silu_into(&x_cat, h, w, out, scratch)
    }
}

/// Spatial Pyramid Pooling bottleneck (`k = 5, 9, 13`).
#[derive(Debug, Clone)]
struct SppBottleneck {
    conv1: ConvLayer,
    conv2: ConvLayer,
}

impl SppBottleneck {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: RtmPosePrecision,
        channels: usize,
    ) -> Result<Self, &'static str> {
        let mid = channels / 2;
        let conv1 = ConvLayer::from_reader(r, prec, mid, channels, 1, 1, 0, 1)?;
        let conv2 = ConvLayer::from_reader(r, prec, channels, mid * 4, 1, 1, 0, 1)?;
        Ok(Self { conv1, conv2 })
    }

    fn forward_into(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        let mut base = Vec::new();
        self.conv1
            .forward_silu_into(input, h, w, &mut base, scratch);
        let mid_c = self.conv1.out_c;
        let len = mid_c * h * w;

        let mut p5 = vec![0.0f32; len];
        let mut p9 = vec![0.0f32; len];
        let mut p13 = vec![0.0f32; len];
        max_pool_2d_f32(&base, mid_c, h, w, 5, 5, 1, 1, 2, 2, &mut p5);
        max_pool_2d_f32(&base, mid_c, h, w, 9, 9, 1, 1, 4, 4, &mut p9);
        max_pool_2d_f32(&base, mid_c, h, w, 13, 13, 1, 1, 6, 6, &mut p13);

        let cat = concat_channels_f32(&[&base, &p5, &p9, &p13]);
        self.conv2.forward_silu_into(&cat, h, w, out, scratch)
    }
}

/// Gated Attention Unit (`RTMCCBlock`) operating across `K` keypoint tokens.
#[derive(Debug, Clone)]
struct GauBlock {
    dim: usize,
    s: usize,
    e: usize,
    pos_enc: bool,
    ln_g: f32,
    uv: LinearNoBias,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    o: LinearNoBias,
    res_scale: Vec<f32>,
}

impl GauBlock {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: RtmPosePrecision,
        dim: usize,
        s: usize,
        expansion: usize,
        pos_enc: bool,
    ) -> Result<Self, &'static str> {
        let e = dim * expansion;
        let ln_g = r.f32()?;
        let uv = LinearNoBias::from_reader(r, prec, 2 * e + s, dim)?;
        let gamma = r.vec_f32(2 * s)?;
        let beta = r.vec_f32(2 * s)?;
        let o = LinearNoBias::from_reader(r, prec, dim, e)?;
        let res_scale = r.vec_f32(dim)?;
        Ok(Self {
            dim,
            s,
            e,
            pos_enc,
            ln_g,
            uv,
            gamma,
            beta,
            o,
            res_scale,
        })
    }

    fn forward(&self, x: &[f32], num_tokens: usize) -> Vec<f32> {
        let dim = self.dim;
        let e = self.e;
        let s = self.s;

        // 1. ScaleNorm per token
        let mut h = x.to_vec();
        apply_scale_norm(&mut h, num_tokens, dim, self.ln_g);

        // 2. uv = SiLU(Linear(h)) -> [K, 2*e + s]
        let uv_dim = 2 * e + s;
        let mut uv = Vec::new();
        self.uv.forward_batch(&h, num_tokens, &mut uv);
        silu_inplace(&mut uv);

        // 3. Split u, v, base and project q, k = base * gamma + beta (+ optional RoPE)
        let mut q = vec![0.0f32; num_tokens * s];
        let mut k = vec![0.0f32; num_tokens * s];
        let g0 = &self.gamma[..s];
        let g1 = &self.gamma[s..2 * s];
        let b0 = &self.beta[..s];
        let b1 = &self.beta[s..2 * s];

        for tok in 0..num_tokens {
            let base = &uv[tok * uv_dim + 2 * e..tok * uv_dim + 2 * e + s];
            let q_row = &mut q[tok * s..(tok + 1) * s];
            let k_row = &mut k[tok * s..(tok + 1) * s];
            for j in 0..s {
                q_row[j] = base[j].mul_add(g0[j], b0[j]);
                k_row[j] = base[j].mul_add(g1[j], b1[j]);
            }
            if self.pos_enc {
                rope_inplace_f32(q_row, s, tok, 10_000.0, RopeMode::HalfSplit);
                rope_inplace_f32(k_row, s, tok, 10_000.0, RopeMode::HalfSplit);
            }
        }

        // 4. Attention kernel = ReLU(Q K^T / sqrt(s))^2  -> [K, K]
        let inv_sqrt_s = 1.0 / (s as f32).sqrt();
        let mut kernel = vec![0.0f32; num_tokens * num_tokens];
        for i in 0..num_tokens {
            let qi = &q[i * s..(i + 1) * s];
            for j in 0..num_tokens {
                let kj = &k[j * s..(j + 1) * s];
                kernel[i * num_tokens + j] = dot_f32(qi, kj) * inv_sqrt_s;
            }
        }
        squared_relu_inplace(&mut kernel);

        // 5. gated[i, c] = u[i, c] * sum_j(kernel[i, j] * v[j, c])
        let mut gated = vec![0.0f32; num_tokens * e];
        for i in 0..num_tokens {
            let out_row = &mut gated[i * e..(i + 1) * e];
            let k_row = &kernel[i * num_tokens..(i + 1) * num_tokens];
            for (j, &w_ij) in k_row.iter().enumerate() {
                if w_ij != 0.0 {
                    let vj = &uv[j * uv_dim + e..j * uv_dim + 2 * e];
                    for c in 0..e {
                        out_row[c] = vj[c].mul_add(w_ij, out_row[c]);
                    }
                }
            }
            let ui = &uv[i * uv_dim..i * uv_dim + e];
            for c in 0..e {
                out_row[c] *= ui[c];
            }
        }

        // 6. Output projection + scaled residual
        let mut proj = Vec::new();
        self.o.forward_batch(&gated, num_tokens, &mut proj);
        for tok in 0..num_tokens {
            let x_row = &x[tok * dim..(tok + 1) * dim];
            let p_row = &mut proj[tok * dim..(tok + 1) * dim];
            for c in 0..dim {
                p_row[c] += x_row[c] * self.res_scale[c];
            }
        }
        proj
    }
}

/// Pure-Rust RTMPose-t 17-keypoint COCO human pose estimation engine.
#[derive(Debug, Clone)]
pub struct RtmPoseEngine {
    precision: RtmPosePrecision,
    input_width: usize,
    input_height: usize,
    num_keypoints: usize,
    simcc_split_ratio: f32,
    simcc_x_bins: usize,
    simcc_y_bins: usize,

    stem0: ConvLayer,
    stem1: ConvLayer,
    stem2: ConvLayer,

    stage1_down: ConvLayer,
    stage1_csp: CspLayer,
    stage2_down: ConvLayer,
    stage2_csp: CspLayer,
    stage3_down: ConvLayer,
    stage3_csp: CspLayer,
    stage4_down: ConvLayer,
    stage4_spp: SppBottleneck,
    stage4_csp: CspLayer,

    final_layer: ConvLayer,
    mlp_norm_g: f32,
    mlp_fc: LinearNoBias,
    gau: GauBlock,
    cls_x: LinearNoBias,
    cls_y: LinearNoBias,
}

impl RtmPoseEngine {
    /// Parses a compact `RPOS` v1 `.rpose` checkpoint from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        let magic = r.take(4)?;
        if magic != MAGIC {
            return Err("rtmpose: invalid magic (expected RPOS)");
        }
        let version = r.u16()?;
        if version != FORMAT_VERSION {
            return Err("rtmpose: unsupported RPOS format version");
        }
        let precision = match r.u16()? {
            1 => RtmPosePrecision::Fp16,
            2 => RtmPosePrecision::Int8,
            3 => RtmPosePrecision::HybridInt8,
            _ => return Err("rtmpose: unknown weight precision"),
        };
        let input_width = usize::from(r.u16()?);
        let input_height = usize::from(r.u16()?);
        let num_keypoints = usize::from(r.u16()?);
        let split_x10 = r.u16()?;
        let gau_hidden = usize::from(r.u16()?);
        let gau_s = usize::from(r.u16()?);
        let gau_exp = usize::from(r.u16()?);
        let flags = r.u16()?;

        if input_width == 0
            || input_height == 0
            || !input_width.is_multiple_of(32)
            || !input_height.is_multiple_of(32)
        {
            return Err("rtmpose: input dimensions must be positive multiples of 32");
        }
        if num_keypoints != NUM_KEYPOINTS {
            return Err("rtmpose: expected 17 COCO keypoints");
        }
        if split_x10 == 0 {
            return Err("rtmpose: invalid simcc_split_ratio");
        }

        let simcc_split_ratio = f32::from(split_x10) / 10.0;
        let simcc_x_bins = ((input_width as f32) * simcc_split_ratio).round() as usize;
        let simcc_y_bins = ((input_height as f32) * simcc_split_ratio).round() as usize;
        let feat_flat = (input_height / 32) * (input_width / 32);
        let pos_enc = (flags & FLAG_POS_ENC) != 0;

        let early_prec = match precision {
            RtmPosePrecision::Fp16 | RtmPosePrecision::HybridInt8 => RtmPosePrecision::Fp16,
            RtmPosePrecision::Int8 => RtmPosePrecision::Int8,
        };
        let late_prec = match precision {
            RtmPosePrecision::Fp16 => RtmPosePrecision::Fp16,
            RtmPosePrecision::Int8 | RtmPosePrecision::HybridInt8 => RtmPosePrecision::Int8,
        };

        let stem0 = ConvLayer::from_reader(&mut r, early_prec, 12, 3, 3, 2, 1, 1)?;
        let stem1 = ConvLayer::from_reader(&mut r, early_prec, 12, 12, 3, 1, 1, 1)?;
        let stem2 = ConvLayer::from_reader(&mut r, early_prec, 24, 12, 3, 1, 1, 1)?;

        let stage1_down = ConvLayer::from_reader(&mut r, early_prec, 48, 24, 3, 2, 1, 1)?;
        let stage1_csp = CspLayer::from_reader(&mut r, early_prec, 48, true)?;

        let stage2_down = ConvLayer::from_reader(&mut r, early_prec, 96, 48, 3, 2, 1, 1)?;
        let stage2_csp = CspLayer::from_reader(&mut r, early_prec, 96, true)?;

        let stage3_down = ConvLayer::from_reader(&mut r, late_prec, 192, 96, 3, 2, 1, 1)?;
        let stage3_csp = CspLayer::from_reader(&mut r, late_prec, 192, true)?;

        let stage4_down = ConvLayer::from_reader(&mut r, late_prec, 384, 192, 3, 2, 1, 1)?;
        let stage4_spp = SppBottleneck::from_reader(&mut r, late_prec, 384)?;
        let stage4_csp = CspLayer::from_reader(&mut r, late_prec, 384, false)?;

        let final_layer =
            ConvLayer::from_reader(&mut r, late_prec, num_keypoints, 384, 7, 1, 3, 1)?;
        let mlp_norm_g = r.f32()?;
        let mlp_fc = LinearNoBias::from_reader(&mut r, late_prec, gau_hidden, feat_flat)?;
        let gau = GauBlock::from_reader(&mut r, late_prec, gau_hidden, gau_s, gau_exp, pos_enc)?;
        let cls_x = LinearNoBias::from_reader(&mut r, late_prec, simcc_x_bins, gau_hidden)?;
        let cls_y = LinearNoBias::from_reader(&mut r, late_prec, simcc_y_bins, gau_hidden)?;

        Ok(Self {
            precision,
            input_width,
            input_height,
            num_keypoints,
            simcc_split_ratio,
            simcc_x_bins,
            simcc_y_bins,
            stem0,
            stem1,
            stem2,
            stage1_down,
            stage1_csp,
            stage2_down,
            stage2_csp,
            stage3_down,
            stage3_csp,
            stage4_down,
            stage4_spp,
            stage4_csp,
            final_layer,
            mlp_norm_g,
            mlp_fc,
            gau,
            cls_x,
            cls_y,
        })
    }

    /// Returns the weight precision of this loaded checkpoint.
    #[must_use]
    pub const fn precision(&self) -> RtmPosePrecision {
        self.precision
    }

    /// Returns the model's fixed input width (`192`).
    #[must_use]
    pub const fn input_width(&self) -> usize {
        self.input_width
    }

    /// Returns the model's fixed input height (`256`).
    #[must_use]
    pub const fn input_height(&self) -> usize {
        self.input_height
    }

    /// Runs RTMPose-t on an arbitrary RGBA `u8` buffer (`width × height × 4`) and returns all
    /// 17 decoded COCO body keypoints mapped back into `[0..width, 0..height]`.
    pub fn estimate_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<[Keypoint; NUM_KEYPOINTS], &'static str> {
        if width == 0 || height == 0 {
            return Err("rtmpose: image width and height must be positive");
        }
        let expected_len = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(4))
            .ok_or("rtmpose: image dimensions overflow")?;
        if rgba.len() != expected_len {
            return Err("rtmpose: rgba slice length does not match width * height * 4");
        }

        let input =
            preprocess_rgba_to_chw(rgba, width, height, self.input_width, self.input_height);
        let (simcc_x, simcc_y) = self.forward_chw(&input);
        Ok(self.decode_simcc(&simcc_x, &simcc_y, width, height))
    }

    /// Executes the CSPNeXt backbone + RTMCCHead + GAU forward pass on a normalized `[3, H, W]`
    /// RGB CHW input tensor, returning raw `(simcc_x [17, 384], simcc_y [17, 512])` logits.
    #[must_use]
    pub fn forward_chw(&self, input: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut scratch = Vec::new();
        let mut a = Vec::new();
        let mut b = Vec::new();

        // Stem (256x192 -> 128x96)
        let (h, w) = self.stem0.forward_silu_into(
            input,
            self.input_height,
            self.input_width,
            &mut a,
            &mut scratch,
        );
        let (h, w) = self.stem1.forward_silu_into(&a, h, w, &mut b, &mut scratch);
        let (h, w) = self.stem2.forward_silu_into(&b, h, w, &mut a, &mut scratch);

        // Stage 1 (64x48, C=48)
        let (h, w) = self
            .stage1_down
            .forward_silu_into(&a, h, w, &mut b, &mut scratch);
        let (h, w) = self.stage1_csp.forward_into(&b, h, w, &mut a, &mut scratch);

        // Stage 2 (32x24, C=96)
        let (h, w) = self
            .stage2_down
            .forward_silu_into(&a, h, w, &mut b, &mut scratch);
        let (h, w) = self.stage2_csp.forward_into(&b, h, w, &mut a, &mut scratch);

        // Stage 3 (16x12, C=192)
        let (h, w) = self
            .stage3_down
            .forward_silu_into(&a, h, w, &mut b, &mut scratch);
        let (h, w) = self.stage3_csp.forward_into(&b, h, w, &mut a, &mut scratch);

        // Stage 4 (8x6, C=384)
        let (h, w) = self
            .stage4_down
            .forward_silu_into(&a, h, w, &mut b, &mut scratch);
        let (h, w) = self.stage4_spp.forward_into(&b, h, w, &mut a, &mut scratch);
        let (h, w) = self.stage4_csp.forward_into(&a, h, w, &mut b, &mut scratch);

        // RTMCCHead: final 7x7 conv -> [17, 8, 6] flattened to [17, 48]
        let (fh, fw) = self
            .final_layer
            .forward_raw_into(&b, h, w, &mut a, &mut scratch);
        let feat_flat = fh * fw;

        // ScaleNorm + MLP -> [17, 256]
        apply_scale_norm(&mut a, self.num_keypoints, feat_flat, self.mlp_norm_g);
        let mut tokens = Vec::new();
        self.mlp_fc
            .forward_batch(&a, self.num_keypoints, &mut tokens);

        // Gated Attention Unit -> [17, 256]
        let tokens = self.gau.forward(&tokens, self.num_keypoints);

        // SimCC 1D coordinate heads -> [17, 384] and [17, 512]
        let mut simcc_x = Vec::new();
        let mut simcc_y = Vec::new();
        self.cls_x
            .forward_batch(&tokens, self.num_keypoints, &mut simcc_x);
        self.cls_y
            .forward_batch(&tokens, self.num_keypoints, &mut simcc_y);

        (simcc_x, simcc_y)
    }

    fn decode_simcc(
        &self,
        simcc_x: &[f32],
        simcc_y: &[f32],
        orig_w: usize,
        orig_h: usize,
    ) -> [Keypoint; NUM_KEYPOINTS] {
        let mut ix = [0usize; NUM_KEYPOINTS];
        let mut iy = [0usize; NUM_KEYPOINTS];
        let mut vx = [0.0f32; NUM_KEYPOINTS];
        let mut vy = [0.0f32; NUM_KEYPOINTS];

        simcc_argmax_1d_f32(simcc_x, NUM_KEYPOINTS, self.simcc_x_bins, &mut ix, &mut vx);
        simcc_argmax_1d_f32(simcc_y, NUM_KEYPOINTS, self.simcc_y_bins, &mut iy, &mut vy);

        let inv_split = 1.0 / self.simcc_split_ratio;
        let scale_x = (orig_w as f32) / (self.input_width as f32);
        let scale_y = (orig_h as f32) / (self.input_height as f32);

        core::array::from_fn(|k| {
            let x_in = (ix[k] as f32) * inv_split;
            let y_in = (iy[k] as f32) * inv_split;
            let score = vx[k].min(vy[k]);
            Keypoint {
                index: k,
                name: COCO_KEYPOINTS[k],
                x: (x_in * scale_x).clamp(0.0, orig_w as f32),
                y: (y_in * scale_y).clamp(0.0, orig_h as f32),
                score,
            }
        })
    }
}

/// Serializes 17 decoded COCO keypoints to a compact JSON array without pulling `serde`.
#[must_use]
pub fn keypoints_to_json(keypoints: &[Keypoint; NUM_KEYPOINTS]) -> String {
    let mut s = String::with_capacity(1024);
    s.push('[');
    for (i, kp) in keypoints.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"name\":\"{}\",\"x\":{:.2},\"y\":{:.2},\"score\":{:.4}}}",
            kp.name, kp.x, kp.y, kp.score
        );
    }
    s.push(']');
    s
}

/// Applies RTMPose `ScaleNorm(x) = g * x / max(rms(x), 1e-5)` per token row via
/// `tensa_zoo_rt::norm::rms_norm_inplace`.
#[inline]
fn apply_scale_norm(data: &mut [f32], num_tokens: usize, dim: usize, g: f32) {
    for tok in 0..num_tokens {
        let row = &mut data[tok * dim..(tok + 1) * dim];
        rms_norm_inplace(row, None, SCALE_NORM_EPS_SQ);
        scale_slice_f32(row, g);
    }
}

/// Converts an RGBA `[H, W, 4]` image into an ImageNet-normalized RGB `[3, dst_h, dst_w]` CHW
/// tensor via `tensa_zoo_rt::vision::bilinear_resize_2d_f32` (`ResizeMode::PytorchHalfPixel`).
fn preprocess_rgba_to_chw(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let src_hw = src_w * src_h;
    let dst_hw = dst_w * dst_h;

    let mut rgb_chw = vec![0.0f32; 3 * src_hw];
    for i in 0..src_hw {
        let p = i * 4;
        rgb_chw[i] = f32::from(rgba[p]);
        rgb_chw[src_hw + i] = f32::from(rgba[p + 1]);
        rgb_chw[2 * src_hw + i] = f32::from(rgba[p + 2]);
    }

    let mut resized = if src_w == dst_w && src_h == dst_h {
        rgb_chw
    } else {
        let mut dst = vec![0.0f32; 3 * dst_hw];
        bilinear_resize_2d_f32(
            &rgb_chw,
            3,
            src_h,
            src_w,
            dst_h,
            dst_w,
            ResizeMode::PytorchHalfPixel,
            &mut dst,
        );
        dst
    };

    for ch in 0..3 {
        let mean = IMAGENET_MEAN[ch];
        let inv_std = IMAGENET_INV_STD[ch];
        let plane = &mut resized[ch * dst_hw..(ch + 1) * dst_hw];
        for v in plane.iter_mut() {
            *v = (*v - mean) * inv_std;
        }
    }
    resized
}

fn read_matrix(
    r: &mut BinaryReader<'_>,
    prec: RtmPosePrecision,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = rows.checked_mul(cols).ok_or("rtmpose: matrix overflow")?;
    match prec {
        RtmPosePrecision::Fp16 => r.vec_f16_as_f32(total),
        RtmPosePrecision::Int8 | RtmPosePrecision::HybridInt8 => {
            let scales = r.vec_f32(rows)?;
            let raw = r.take(total)?;
            let mut out = Vec::with_capacity(total);
            for (row_idx, &sc) in scales.iter().enumerate() {
                let row = &raw[row_idx * cols..(row_idx + 1) * cols];
                for &b in row {
                    out.push(f32::from(b as i8) * sc);
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_rpos_headers() {
        assert!(RtmPoseEngine::from_bytes(b"NOPE").is_err());
        // Bad version
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(b"RPOS");
        bad_ver.extend_from_slice(&2u16.to_le_bytes());
        assert!(RtmPoseEngine::from_bytes(&bad_ver).is_err());

        // Bad precision
        let mut bad_prec = Vec::new();
        bad_prec.extend_from_slice(b"RPOS");
        bad_prec.extend_from_slice(&1u16.to_le_bytes());
        bad_prec.extend_from_slice(&99u16.to_le_bytes());
        assert!(RtmPoseEngine::from_bytes(&bad_prec).is_err());
    }

    #[test]
    fn scale_norm_matches_rms_definition() {
        let mut x = [3.0f32, 4.0, 0.0, 0.0];
        let g = 2.0f32;
        apply_scale_norm(&mut x, 1, 4, g);
        let rms = (25.0f32 / 4.0).sqrt();
        assert!((x[0] - 3.0 / rms * g).abs() < 1e-5);
        assert!((x[1] - 4.0 / rms * g).abs() < 1e-5);
    }

    #[test]
    fn gau_block_runs_with_and_without_rope() {
        let dim = 4;
        let s = 4;
        let e = 8;
        let make_gau = |pos_enc: bool| GauBlock {
            dim,
            s,
            e,
            pos_enc,
            ln_g: 1.0,
            uv: LinearNoBias {
                in_dim: dim,
                out_dim: 2 * e + s,
                weight: vec![0.1; (2 * e + s) * dim],
                zero_bias: vec![0.0; 2 * e + s],
            },
            gamma: vec![1.0; 2 * s],
            beta: vec![0.0; 2 * s],
            o: LinearNoBias {
                in_dim: e,
                out_dim: dim,
                weight: vec![0.05; dim * e],
                zero_bias: vec![0.0; dim],
            },
            res_scale: vec![1.0; dim],
        };
        let x = [1.0f32, 0.5, -0.5, 0.25, -1.0, 0.25, 0.75, 0.5];
        let y_no_rope = make_gau(false).forward(&x, 2);
        let y_rope = make_gau(true).forward(&x, 2);
        assert_eq!(y_no_rope.len(), 8);
        assert_eq!(y_rope.len(), 8);
        assert!(y_no_rope.iter().all(|v| v.is_finite()));
        assert!(y_rope.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn keypoints_json_has_all_17_entries() {
        let kpts: [Keypoint; NUM_KEYPOINTS] = core::array::from_fn(|k| Keypoint {
            index: k,
            name: COCO_KEYPOINTS[k],
            x: (k as f32) * 10.0,
            y: (k as f32) * 5.0,
            score: 0.75,
        });
        let json = keypoints_to_json(&kpts);
        assert!(json.starts_with('['));
        assert!(json.ends_with(']'));
        assert!(json.contains("\"name\":\"nose\""));
        assert!(json.contains("\"name\":\"right_ankle\""));
    }

    #[test]
    fn real_checkpoint_end_to_end_and_parity() {
        let ckpt_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/rtmpose_t_i8.rpose");
        if !ckpt_path.exists() {
            return;
        }
        let Ok(bytes) = std::fs::read(&ckpt_path) else {
            return;
        };
        let engine = match RtmPoseEngine::from_bytes(&bytes) {
            Ok(e) => e,
            Err(err) => panic!("failed to load rtmpose_t_i8.rpose: {err}"),
        };
        assert_eq!(engine.input_width(), INPUT_WIDTH);
        assert_eq!(engine.input_height(), INPUT_HEIGHT);
        assert_eq!(engine.precision(), RtmPosePrecision::HybridInt8);

        // Synthetic smoke test on 192x256 RGBA image
        let rgba = vec![128u8; INPUT_WIDTH * INPUT_HEIGHT * 4];
        let kpts = match engine.estimate_rgba(&rgba, INPUT_WIDTH, INPUT_HEIGHT) {
            Ok(k) => k,
            Err(err) => panic!("estimate_rgba failed: {err}"),
        };
        assert_eq!(kpts.len(), NUM_KEYPOINTS);
        for kp in kpts {
            assert!(kp.x.is_finite() && kp.x >= 0.0 && kp.x <= INPUT_WIDTH as f32);
            assert!(kp.y.is_finite() && kp.y >= 0.0 && kp.y <= INPUT_HEIGHT as f32);
            assert!(kp.score.is_finite());
        }
    }
}
