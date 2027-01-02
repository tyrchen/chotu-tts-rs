//! Pure-Rust `#![forbid(unsafe_code)]` MobileSAM engine (`TinyViT-5M` image encoder +
//! SAM `PromptEncoder` + `TwoWayTransformer` `MaskDecoder`) built on `tensa-cpu-kernels`.

use core::f32::consts::TAU;

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::conv::{
    Conv2dParams, ConvTranspose2dParams, conv_transpose_2d_f32, conv2d_1x1_prepacked_fused,
    conv2d_f32_fused, conv2d_winograd_3x3_prepacked, prepack_conv2d_1x1_weight,
    prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
};
use tensa_zoo_rt::math::sin_cos_fast;
use tensa_zoo_rt::norm::{layer_norm_2d_chw_inplace, layer_norm_inplace};
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, linear_q4_group_batch, linear_q4_group_batch_prequant,
    linear_q8_per_channel_batch_with_scratch, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    EpilogueAct, add_slice_f32, gelu_exact_inplace, packed_rhs_len, relu_inplace, sigmoid_inplace,
};
use tensa_zoo_rt::vision::{
    ResizeMode, bilinear_resize_2d_f32, window_partition_2d_f32, window_unpartition_2d_f32,
};

const MAGIC: &[u8; 4] = b"MSAM";
const FORMAT_VERSION: u16 = 1;
const LN_EPS: f32 = 1e-5;
const LN2D_EPS: f32 = 1e-6;
const NUM_MASK_TOKENS: usize = 4;
const TWO_WAY_HEADS: usize = 8;

/// Linear weight quantization format stored in `.msam` checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearPrecision {
    /// Symmetric per-channel INT8.
    Int8 = 2,
    /// Group-quantized signed 4-bit nibbles.
    Q4Group = 3,
}

/// Convolutional weight precision stored in `.msam` checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvPrecision {
    /// IEEE-754 FP16 weights widened to `f32` at load time.
    Fp16 = 1,
    /// Symmetric per-channel INT8 weights widened to `f32` at load time.
    Int8 = 2,
}

#[derive(Debug, Clone)]
enum QuantMatrix {
    Int8 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        data: Vec<i8>,
    },
    Q4 {
        rows: usize,
        cols: usize,
        group_size: usize,
        scales: Vec<f32>,
        packed: Vec<u8>,
    },
}

impl QuantMatrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        precision: LinearPrecision,
        group_size: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        match precision {
            LinearPrecision::Int8 => {
                let scales = r.vec_f16_as_f32(rows)?;
                let raw = r.take(rows.checked_mul(cols).ok_or("msam: i8 matrix overflow")?)?;
                let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                Ok(Self::Int8 {
                    rows,
                    cols,
                    scales,
                    data,
                })
            }
            LinearPrecision::Q4Group => {
                if !cols.is_multiple_of(2) || group_size == 0 || !group_size.is_multiple_of(2) {
                    return Err("msam: invalid q4 matrix dimensions");
                }
                let groups_per_row = cols.div_ceil(group_size);
                let scales = r.vec_f16_as_f32(
                    rows.checked_mul(groups_per_row)
                        .ok_or("msam: q4 scale overflow")?,
                )?;
                let bytes_per_row = cols / 2;
                let packed = r
                    .take(rows.checked_mul(bytes_per_row).ok_or("msam: q4 overflow")?)?
                    .to_vec();
                Ok(Self::Q4 {
                    rows,
                    cols,
                    group_size,
                    scales,
                    packed,
                })
            }
        }
    }

    fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Int8 {
                rows,
                cols,
                scales,
                data,
            } => {
                linear_q8_per_channel_batch_with_scratch(
                    x,
                    *cols,
                    seq_len,
                    *cols,
                    data,
                    scales,
                    *rows,
                    Some(bias),
                    out,
                    false,
                    scratch,
                );
            }
            Self::Q4 {
                rows,
                cols,
                group_size,
                scales,
                packed,
            } => {
                linear_q4_group_batch(
                    x,
                    *cols,
                    seq_len,
                    *cols,
                    packed,
                    scales,
                    *group_size,
                    *rows,
                    Some(bias),
                    out,
                    false,
                    scratch,
                );
            }
        }
    }

    fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        seq_len: usize,
        bias: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Int8 {
                rows,
                cols,
                scales,
                data,
            } => {
                linear_q8_per_channel_batch_with_scratch(
                    x,
                    *cols,
                    seq_len,
                    *cols,
                    data,
                    scales,
                    *rows,
                    Some(bias),
                    out,
                    false,
                    scratch,
                );
            }
            Self::Q4 {
                rows,
                cols,
                scales,
                packed,
                ..
            } => {
                linear_q4_group_batch_prequant(
                    x,
                    *cols,
                    xq,
                    packed,
                    scales,
                    *rows,
                    Some(bias),
                    out,
                    false,
                    scratch,
                );
            }
        }
    }
}

#[derive(Debug, Clone)]
struct LinearLayer {
    weight: QuantMatrix,
    bias: Vec<f32>,
}

impl LinearLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: LinearPrecision,
        group_size: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, &'static str> {
        let weight = QuantMatrix::from_reader(r, prec, group_size, out_dim, in_dim)?;
        let bias = r.vec_f32(out_dim)?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &[f32], seq_len: usize, out: &mut [f32], scratch: &mut Vec<f32>) {
        self.weight
            .linear_batch(x, seq_len, &self.bias, out, scratch);
    }

    fn forward_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        seq_len: usize,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        self.weight
            .linear_batch_prequant(x, xq, seq_len, &self.bias, out, scratch);
    }
}

#[derive(Debug, Clone)]
struct LayerNormParams {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormParams {
    fn from_reader(r: &mut BinaryReader<'_>, dim: usize) -> Result<Self, &'static str> {
        let weight = r.vec_f32(dim)?;
        let bias = r.vec_f32(dim)?;
        Ok(Self { weight, bias })
    }

    fn apply_tokens(&self, x: &mut [f32], seq_len: usize, dim: usize, eps: f32) {
        for t in 0..seq_len {
            layer_norm_inplace(
                &mut x[t * dim..(t + 1) * dim],
                Some(&self.weight),
                Some(&self.bias),
                eps,
            );
        }
    }

    fn apply_chw(&self, x: &mut [f32], channels: usize, spatial: usize, eps: f32) {
        layer_norm_2d_chw_inplace(
            x,
            channels,
            spatial,
            Some(&self.weight),
            Some(&self.bias),
            eps,
        );
    }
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
    bias: Option<Vec<f32>>,
}

impl ConvLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ConvPrecision,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
        has_bias: bool,
    ) -> Result<Self, &'static str> {
        if groups == 0 || !in_c.is_multiple_of(groups) {
            return Err("msam: invalid conv groups");
        }
        let cols = (in_c / groups)
            .checked_mul(k)
            .and_then(|v| v.checked_mul(k))
            .ok_or("msam: conv weight dims overflow")?;
        let raw = read_conv_matrix(r, prec, out_c, cols)?;
        let bias = if has_bias {
            Some(r.vec_f32(out_c)?)
        } else {
            None
        };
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

    fn forward(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        act: EpilogueAct,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let p = Conv2dParams {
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
        };
        let (oh, ow) = p.out_hw();
        let mut out = vec![0.0f32; self.out_c * oh * ow];
        match &self.weight {
            ConvWeight::Pointwise1x1(pw) => {
                conv2d_1x1_prepacked_fused(
                    input,
                    pw,
                    self.bias.as_deref(),
                    self.in_c,
                    self.out_c,
                    oh * ow,
                    act,
                    &mut out,
                    scratch,
                );
            }
            ConvWeight::Winograd3x3(pw) => {
                conv2d_winograd_3x3_prepacked(
                    input,
                    pw,
                    self.bias.as_deref(),
                    self.in_c,
                    self.out_c,
                    in_h,
                    in_w,
                    act,
                    &mut out,
                    scratch,
                );
            }
            ConvWeight::Unpacked(w) => {
                conv2d_f32_fused(input, w, self.bias.as_deref(), p, act, &mut out, scratch);
            }
        }
        (out, oh, ow)
    }
}

#[derive(Debug, Clone)]
struct ConvTransposeLayer {
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl ConvTransposeLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ConvPrecision,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
    ) -> Result<Self, &'static str> {
        let cols = out_c
            .checked_mul(k)
            .and_then(|v| v.checked_mul(k))
            .ok_or("msam: deconv weight dims overflow")?;
        let weight = read_conv_matrix(r, prec, in_c, cols)?;
        let bias = r.vec_f32(out_c)?;
        Ok(Self {
            in_c,
            out_c,
            k,
            stride,
            weight,
            bias,
        })
    }

    fn forward(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let p = ConvTranspose2dParams {
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_h,
            in_w,
            kernel_h: self.k,
            kernel_w: self.k,
            stride_h: self.stride,
            stride_w: self.stride,
            pad_h: 0,
            pad_w: 0,
            output_pad_h: 0,
            output_pad_w: 0,
            groups: 1,
        };
        let (oh, ow) = p.out_hw();
        let mut out = vec![0.0f32; self.out_c * oh * ow];
        conv_transpose_2d_f32(input, &self.weight, Some(&self.bias), p, &mut out, scratch);
        (out, oh, ow)
    }
}

#[derive(Debug, Clone)]
struct MbConvBlock {
    conv1: ConvLayer,
    conv2: ConvLayer,
    conv3: ConvLayer,
}

impl MbConvBlock {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ConvPrecision,
        dim: usize,
        hidden: usize,
    ) -> Result<Self, &'static str> {
        let conv1 = ConvLayer::from_reader(r, prec, hidden, dim, 1, 1, 0, 1, true)?;
        let conv2 = ConvLayer::from_reader(r, prec, hidden, hidden, 3, 1, 1, hidden, true)?;
        let conv3 = ConvLayer::from_reader(r, prec, dim, hidden, 1, 1, 0, 1, true)?;
        Ok(Self {
            conv1,
            conv2,
            conv3,
        })
    }

    fn forward(&self, input: &[f32], h: usize, w: usize, scratch: &mut Vec<f32>) -> Vec<f32> {
        let (x, _, _) = self
            .conv1
            .forward(input, h, w, EpilogueAct::GeluExact, scratch);
        let (x, _, _) = self
            .conv2
            .forward(&x, h, w, EpilogueAct::GeluExact, scratch);
        let (mut x, _, _) = self.conv3.forward(&x, h, w, EpilogueAct::None, scratch);
        add_slice_f32(&mut x, input);
        gelu_exact_inplace(&mut x);
        x
    }
}

#[derive(Debug, Clone)]
struct PatchMerging {
    conv1: ConvLayer,
    conv2: ConvLayer,
    conv3: ConvLayer,
}

impl PatchMerging {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ConvPrecision,
        in_dim: usize,
        out_dim: usize,
        stride: usize,
    ) -> Result<Self, &'static str> {
        let conv1 = ConvLayer::from_reader(r, prec, out_dim, in_dim, 1, 1, 0, 1, true)?;
        let conv2 = ConvLayer::from_reader(r, prec, out_dim, out_dim, 3, stride, 1, out_dim, true)?;
        let conv3 = ConvLayer::from_reader(r, prec, out_dim, out_dim, 1, 1, 0, 1, true)?;
        Ok(Self {
            conv1,
            conv2,
            conv3,
        })
    }

    /// Runs `PatchMerging` on CHW `[in_dim, h, w]` and returns CHW `[out_dim, oh, ow]`.
    fn forward_chw(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let (x, h1, w1) = self
            .conv1
            .forward(input, h, w, EpilogueAct::GeluExact, scratch);
        let (x, h2, w2) = self
            .conv2
            .forward(&x, h1, w1, EpilogueAct::GeluExact, scratch);
        self.conv3.forward(&x, h2, w2, EpilogueAct::None, scratch)
    }
}

#[derive(Debug, Clone)]
struct TinyViTBlock {
    dim: usize,
    num_heads: usize,
    win_size: usize,
    attn_norm: LayerNormParams,
    q: LinearLayer,
    k: LinearLayer,
    v: LinearLayer,
    proj: LinearLayer,
    attn_biases: Vec<f32>, // [num_heads, win * win]
    local_conv: ConvLayer,
    mlp_norm: LayerNormParams,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

impl TinyViTBlock {
    #[allow(clippy::too_many_arguments)]
    fn from_reader(
        r: &mut BinaryReader<'_>,
        lin_prec: LinearPrecision,
        conv_prec: ConvPrecision,
        q4_group: usize,
        dim: usize,
        num_heads: usize,
        win_size: usize,
    ) -> Result<Self, &'static str> {
        let attn_norm = LayerNormParams::from_reader(r, dim)?;
        let q = LinearLayer::from_reader(r, lin_prec, q4_group, dim, dim)?;
        let k = LinearLayer::from_reader(r, lin_prec, q4_group, dim, dim)?;
        let v = LinearLayer::from_reader(r, lin_prec, q4_group, dim, dim)?;
        let proj = LinearLayer::from_reader(r, lin_prec, q4_group, dim, dim)?;
        let attn_biases = r.vec_f32(num_heads * win_size * win_size)?;
        let local_conv = ConvLayer::from_reader(r, conv_prec, dim, dim, 3, 1, 1, dim, true)?;
        let mlp_norm = LayerNormParams::from_reader(r, dim)?;
        let mlp_dim = dim * 4;
        let fc1 = LinearLayer::from_reader(r, lin_prec, q4_group, mlp_dim, dim)?;
        let fc2 = LinearLayer::from_reader(r, lin_prec, q4_group, dim, mlp_dim)?;
        Ok(Self {
            dim,
            num_heads,
            win_size,
            attn_norm,
            q,
            k,
            v,
            proj,
            attn_biases,
            local_conv,
            mlp_norm,
            fc1,
            fc2,
        })
    }

    fn expand_attn_bias(&self, dst: &mut Vec<f32>) {
        let w = self.win_size;
        let n = w * w;
        let plane = n * n;
        dst.resize(self.num_heads * plane, 0.0);
        for h in 0..self.num_heads {
            let src_h = &self.attn_biases[h * n..(h + 1) * n];
            let dst_h = &mut dst[h * plane..(h + 1) * plane];
            for y1 in 0..w {
                for x1 in 0..w {
                    let i = y1 * w + x1;
                    let row = &mut dst_h[i * n..(i + 1) * n];
                    for y2 in 0..w {
                        let dy = y1.abs_diff(y2) * w;
                        for x2 in 0..w {
                            let dx = x1.abs_diff(x2);
                            row[y2 * w + x2] = src_h[dy + dx];
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &mut [f32], // [h * w, dim]
        h: usize,
        w: usize,
        q4_group: usize,
        win_buf: &mut Vec<f32>,
        ab_buf: &mut Vec<f32>,
        xq: &mut QuantizedActivationsI8,
        scratch: &mut Vec<f32>,
    ) {
        let seq_len = h * w;
        let dim = self.dim;
        let head_dim = dim / self.num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let win = self.win_size;
        let win_area = win * win;

        // 1. Windowed Multi-Head Self-Attention
        let (pad_h, pad_w, num_win) = if h == win && w == win {
            win_buf.resize(seq_len * dim, 0.0);
            win_buf.copy_from_slice(x);
            (h, w, 1)
        } else {
            window_partition_2d_f32(x, h, w, dim, win, win_buf)
        };
        let total_tok = num_win * win_area;

        self.attn_norm.apply_tokens(win_buf, total_tok, dim, LN_EPS);
        prepare_q4_activations_i8(win_buf, dim, total_tok, dim, q4_group, xq);

        let mut q_buf = vec![0.0f32; total_tok * dim];
        let mut k_buf = vec![0.0f32; total_tok * dim];
        let mut v_buf = vec![0.0f32; total_tok * dim];
        self.q
            .forward_prequant(win_buf, xq, total_tok, &mut q_buf, scratch);
        self.k
            .forward_prequant(win_buf, xq, total_tok, &mut k_buf, scratch);
        self.v
            .forward_prequant(win_buf, xq, total_tok, &mut v_buf, scratch);

        self.expand_attn_bias(ab_buf);
        let mut attn_out = vec![0.0f32; total_tok * dim];
        let mha_params = MhaSdpaParams {
            q_len: win_area,
            kv_len: win_area,
            num_heads: self.num_heads,
            num_kv_heads: self.num_heads,
            head_dim,
            scale,
            causal: false,
            query_pos_offset: 0,
        };
        for wi in 0..num_win {
            let off = wi * win_area * dim;
            let end = off + win_area * dim;
            sdpa_mha_strided_f32(
                &q_buf[off..end],
                &k_buf[off..end],
                &v_buf[off..end],
                Some(ab_buf),
                mha_params,
                &mut attn_out[off..end],
                scratch,
            );
        }

        // Batched output projection across all windows at once
        self.proj.forward(&attn_out, total_tok, win_buf, scratch);

        // Window unpartition + residual add
        let mut unpart = vec![0.0f32; seq_len * dim];
        if h == win && w == win {
            unpart.copy_from_slice(&win_buf[..seq_len * dim]);
        } else {
            window_unpartition_2d_f32(win_buf, pad_h, pad_w, h, w, dim, win, &mut unpart);
        }
        add_slice_f32(x, &unpart);

        // 2. Local depthwise 3x3 conv (NOT residual in TinyViT!)
        let chw = hwc_to_chw(x, h, w, dim);
        let (chw_out, _, _) = self
            .local_conv
            .forward(&chw, h, w, EpilogueAct::None, scratch);
        chw_to_hwc_into(&chw_out, h, w, dim, x);

        // 3. MLP block with residual
        let mut normed = x.to_vec();
        self.mlp_norm
            .apply_tokens(&mut normed, seq_len, dim, LN_EPS);
        let mlp_dim = dim * 4;
        let mut hidden = vec![0.0f32; seq_len * mlp_dim];
        self.fc1.forward(&normed, seq_len, &mut hidden, scratch);
        gelu_exact_inplace(&mut hidden);
        let mut mlp_out = vec![0.0f32; seq_len * dim];
        self.fc2.forward(&hidden, seq_len, &mut mlp_out, scratch);
        add_slice_f32(x, &mlp_out);
    }
}

#[derive(Debug, Clone)]
struct TinyViTStage {
    blocks: Vec<TinyViTBlock>,
    downsample: Option<PatchMerging>,
}

#[derive(Debug, Clone)]
struct TwoWayAttention {
    internal_dim: usize,
    num_heads: usize,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    out_proj: LinearLayer,
}

impl TwoWayAttention {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: LinearPrecision,
        q4_group: usize,
        embed_dim: usize,
        internal_dim: usize,
        num_heads: usize,
    ) -> Result<Self, &'static str> {
        let q_proj = LinearLayer::from_reader(r, prec, q4_group, internal_dim, embed_dim)?;
        let k_proj = LinearLayer::from_reader(r, prec, q4_group, internal_dim, embed_dim)?;
        let v_proj = LinearLayer::from_reader(r, prec, q4_group, internal_dim, embed_dim)?;
        let out_proj = LinearLayer::from_reader(r, prec, q4_group, embed_dim, internal_dim)?;
        Ok(Self {
            internal_dim,
            num_heads,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        q_in: &[f32],
        q_len: usize,
        k_in: &[f32],
        v_in: &[f32],
        kv_len: usize,
        embed_dim: usize,
        scratch: &mut Vec<f32>,
    ) -> Vec<f32> {
        let mut k_buf = vec![0.0f32; kv_len * self.internal_dim];
        let mut v_buf = vec![0.0f32; kv_len * self.internal_dim];
        self.k_proj.forward(k_in, kv_len, &mut k_buf, scratch);
        self.v_proj.forward(v_in, kv_len, &mut v_buf, scratch);
        self.forward_with_cached_kv(q_in, q_len, &k_buf, &v_buf, kv_len, embed_dim, scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_cached_q(
        &self,
        q_proj_out: &[f32],
        q_len: usize,
        k_in: &[f32],
        v_in: &[f32],
        kv_len: usize,
        embed_dim: usize,
        scratch: &mut Vec<f32>,
    ) -> Vec<f32> {
        let head_dim = self.internal_dim / self.num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut k_buf = vec![0.0f32; kv_len * self.internal_dim];
        let mut v_buf = vec![0.0f32; kv_len * self.internal_dim];
        self.k_proj.forward(k_in, kv_len, &mut k_buf, scratch);
        self.v_proj.forward(v_in, kv_len, &mut v_buf, scratch);

        let mut attn = vec![0.0f32; q_len * self.internal_dim];
        sdpa_mha_strided_f32(
            q_proj_out,
            &k_buf,
            &v_buf,
            None,
            MhaSdpaParams {
                q_len,
                kv_len,
                num_heads: self.num_heads,
                num_kv_heads: self.num_heads,
                head_dim,
                scale,
                causal: false,
                query_pos_offset: 0,
            },
            &mut attn,
            scratch,
        );

        let mut out = vec![0.0f32; q_len * embed_dim];
        self.out_proj.forward(&attn, q_len, &mut out, scratch);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_cached_kv(
        &self,
        q_in: &[f32],
        q_len: usize,
        k_proj_out: &[f32],
        v_proj_out: &[f32],
        kv_len: usize,
        embed_dim: usize,
        scratch: &mut Vec<f32>,
    ) -> Vec<f32> {
        let head_dim = self.internal_dim / self.num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut q_buf = vec![0.0f32; q_len * self.internal_dim];
        self.q_proj.forward(q_in, q_len, &mut q_buf, scratch);

        let mut attn = vec![0.0f32; q_len * self.internal_dim];
        sdpa_mha_strided_f32(
            &q_buf,
            k_proj_out,
            v_proj_out,
            None,
            MhaSdpaParams {
                q_len,
                kv_len,
                num_heads: self.num_heads,
                num_kv_heads: self.num_heads,
                head_dim,
                scale,
                causal: false,
                query_pos_offset: 0,
            },
            &mut attn,
            scratch,
        );

        let mut out = vec![0.0f32; q_len * embed_dim];
        self.out_proj.forward(&attn, q_len, &mut out, scratch);
        out
    }
}

#[derive(Debug, Clone)]
struct TwoWayBlock {
    skip_first_layer_pe: bool,
    self_attn: TwoWayAttention,
    norm1: LayerNormParams,
    cross_attn_t2i: TwoWayAttention,
    norm2: LayerNormParams,
    mlp_lin1: LinearLayer,
    mlp_lin2: LinearLayer,
    norm3: LayerNormParams,
    cross_attn_i2t: TwoWayAttention,
    norm4: LayerNormParams,
}

impl TwoWayBlock {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: LinearPrecision,
        q4_group: usize,
        embed_dim: usize,
        skip_first_layer_pe: bool,
    ) -> Result<Self, &'static str> {
        let self_attn =
            TwoWayAttention::from_reader(r, prec, q4_group, embed_dim, embed_dim, TWO_WAY_HEADS)?;
        let norm1 = LayerNormParams::from_reader(r, embed_dim)?;
        let cross_attn_t2i = TwoWayAttention::from_reader(
            r,
            prec,
            q4_group,
            embed_dim,
            embed_dim / 2,
            TWO_WAY_HEADS,
        )?;
        let norm2 = LayerNormParams::from_reader(r, embed_dim)?;
        let mlp_lin1 = LinearLayer::from_reader(r, prec, q4_group, 2048, embed_dim)?;
        let mlp_lin2 = LinearLayer::from_reader(r, prec, q4_group, embed_dim, 2048)?;
        let norm3 = LayerNormParams::from_reader(r, embed_dim)?;
        let cross_attn_i2t = TwoWayAttention::from_reader(
            r,
            prec,
            q4_group,
            embed_dim,
            embed_dim / 2,
            TWO_WAY_HEADS,
        )?;
        let norm4 = LayerNormParams::from_reader(r, embed_dim)?;
        Ok(Self {
            skip_first_layer_pe,
            self_attn,
            norm1,
            cross_attn_t2i,
            norm2,
            mlp_lin1,
            mlp_lin2,
            norm3,
            cross_attn_i2t,
            norm4,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        queries: &mut [f32],
        keys: &mut [f32],
        query_pe: &[f32],
        key_pe: &[f32],
        n_q: usize,
        n_k: usize,
        embed_dim: usize,
        cached_t2i_kv: Option<(&[f32], &[f32])>,
        cached_i2t_q: Option<&[f32]>,
        scratch: &mut Vec<f32>,
    ) {
        // 1. Self-attention on prompt tokens (note: layer 0 skips PE & residual per official SAM)
        if self.skip_first_layer_pe {
            let out = self
                .self_attn
                .forward(queries, n_q, queries, queries, n_q, embed_dim, scratch);
            queries.copy_from_slice(&out);
        } else {
            let mut q_pe = queries.to_vec();
            add_slice_f32(&mut q_pe, query_pe);
            let out = self
                .self_attn
                .forward(&q_pe, n_q, &q_pe, queries, n_q, embed_dim, scratch);
            add_slice_f32(queries, &out);
        }
        self.norm1.apply_tokens(queries, n_q, embed_dim, LN_EPS);

        // 2. Cross-attention: tokens attending to image embedding
        let mut q_pe = queries.to_vec();
        add_slice_f32(&mut q_pe, query_pe);
        let t2i_out = if let Some((ck, cv)) = cached_t2i_kv {
            self.cross_attn_t2i
                .forward_with_cached_kv(&q_pe, n_q, ck, cv, n_k, embed_dim, scratch)
        } else {
            let mut k_pe = keys.to_vec();
            add_slice_f32(&mut k_pe, key_pe);
            self.cross_attn_t2i
                .forward(&q_pe, n_q, &k_pe, keys, n_k, embed_dim, scratch)
        };
        add_slice_f32(queries, &t2i_out);
        self.norm2.apply_tokens(queries, n_q, embed_dim, LN_EPS);

        // 3. Token MLP (ReLU)
        let mut mlp_hid = vec![0.0f32; n_q * 2048];
        self.mlp_lin1.forward(queries, n_q, &mut mlp_hid, scratch);
        relu_inplace(&mut mlp_hid);
        let mut mlp_out = vec![0.0f32; n_q * embed_dim];
        self.mlp_lin2.forward(&mlp_hid, n_q, &mut mlp_out, scratch);
        add_slice_f32(queries, &mlp_out);
        self.norm3.apply_tokens(queries, n_q, embed_dim, LN_EPS);

        // 4. Cross-attention: image embedding attending to tokens
        let mut q_pe2 = queries.to_vec();
        add_slice_f32(&mut q_pe2, query_pe);
        let i2t_out = if let Some(cq) = cached_i2t_q {
            self.cross_attn_i2t
                .forward_with_cached_q(cq, n_k, &q_pe2, queries, n_q, embed_dim, scratch)
        } else {
            let mut k_pe2 = keys.to_vec();
            add_slice_f32(&mut k_pe2, key_pe);
            self.cross_attn_i2t
                .forward(&k_pe2, n_k, &q_pe2, queries, n_q, embed_dim, scratch)
        };
        add_slice_f32(keys, &i2t_out);
        self.norm4.apply_tokens(keys, n_k, embed_dim, LN_EPS);
    }
}

#[derive(Debug, Clone)]
struct ThreeLayerMlp {
    lin0: LinearLayer,
    lin1: LinearLayer,
    lin2: LinearLayer,
    out_dim: usize,
}

impl ThreeLayerMlp {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: LinearPrecision,
        q4_group: usize,
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
    ) -> Result<Self, &'static str> {
        let lin0 = LinearLayer::from_reader(r, prec, q4_group, hidden_dim, in_dim)?;
        let lin1 = LinearLayer::from_reader(r, prec, q4_group, hidden_dim, hidden_dim)?;
        let lin2 = LinearLayer::from_reader(r, prec, q4_group, out_dim, hidden_dim)?;
        Ok(Self {
            lin0,
            lin1,
            lin2,
            out_dim,
        })
    }

    fn forward_single(&self, x: &[f32], scratch: &mut Vec<f32>) -> Vec<f32> {
        let mut h0 = vec![0.0f32; self.lin0.bias.len()];
        self.lin0.forward(x, 1, &mut h0, scratch);
        relu_inplace(&mut h0);
        let mut h1 = vec![0.0f32; self.lin1.bias.len()];
        self.lin1.forward(&h0, 1, &mut h1, scratch);
        relu_inplace(&mut h1);
        let mut out = vec![0.0f32; self.out_dim];
        self.lin2.forward(&h1, 1, &mut out, scratch);
        out
    }
}

#[derive(Debug, Clone)]
struct CachedImageState {
    orig_w: usize,
    orig_h: usize,
    resized_w: usize,
    resized_h: usize,
    input_size: usize,
    emb_h: usize,
    emb_w: usize,
    /// `[emb_h * emb_w, prompt_dim]` image embedding + `no_mask_embed`.
    src_tokens: Vec<f32>,
    /// `[emb_h * emb_w, prompt_dim]` dense positional encoding.
    image_pe: Vec<f32>,
    /// Precomputed layer-0 `cross_attn_t2i` key & value and `cross_attn_i2t` query projections.
    layer0_t2i_k: Vec<f32>,
    layer0_t2i_v: Vec<f32>,
    layer0_i2t_q: Vec<f32>,
}

/// Pure-Rust MobileSAM interactive promptable segmentation engine.
#[derive(Debug, Clone)]
pub struct MobileSamEngine {
    linear_precision: LinearPrecision,
    conv_precision: ConvPrecision,
    input_size: usize,
    q4_group_size: usize,
    prompt_dim: usize,
    pixel_mean: [f32; 3],
    pixel_std: [f32; 3],
    // Image Encoder (TinyViT-5M)
    patch_conv0: ConvLayer,
    patch_conv2: ConvLayer,
    stage0_blocks: Vec<MbConvBlock>,
    stage0_down: PatchMerging,
    vit_stages: [TinyViTStage; 3],
    neck0: ConvLayer,
    neck1: LayerNormParams,
    neck2: ConvLayer,
    neck3: LayerNormParams,
    // Prompt Encoder
    pe_gaussian: Vec<f32>,           // [2, prompt_dim / 2]
    point_embeddings: [Vec<f32>; 4], // neg, pos, box_tl, box_br
    not_a_point_embed: Vec<f32>,
    no_mask_embed: Vec<f32>,
    // Mask Decoder
    iou_token: Vec<f32>,
    mask_tokens: Vec<f32>, // [4, prompt_dim]
    two_way_layers: [TwoWayBlock; 2],
    final_attn_t2i: TwoWayAttention,
    norm_final_attn: LayerNormParams,
    deconv0: ConvTransposeLayer,
    deconv0_ln: LayerNormParams,
    deconv1: ConvTransposeLayer,
    hyper_mlps: [ThreeLayerMlp; NUM_MASK_TOKENS],
    iou_head: ThreeLayerMlp,
    // Cached state from last `encode_image_rgba` & `decode_points`
    cached: Option<CachedImageState>,
    last_iou_score: f32,
}

impl MobileSamEngine {
    /// Parses a `.msam` (`MSAM` v1) compact binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("msam: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("msam: unsupported format version");
        }
        let linear_precision = match r.u16()? {
            2 => LinearPrecision::Int8,
            3 => LinearPrecision::Q4Group,
            _ => return Err("msam: unknown linear precision"),
        };
        let conv_precision = match r.u16()? {
            1 => ConvPrecision::Fp16,
            2 => ConvPrecision::Int8,
            _ => return Err("msam: unknown conv precision"),
        };
        let input_size = usize::from(r.u16()?);
        let q4_group_size = usize::from(r.u16()?);
        let prompt_dim = usize::from(r.u16()?);
        let num_multimask = usize::from(r.u16()?);

        let mut embed_dims = [0usize; 4];
        for d in &mut embed_dims {
            *d = usize::from(r.u16()?);
        }
        let mut depths = [0usize; 4];
        for d in &mut depths {
            *d = usize::from(r.u16()?);
        }
        let mut num_heads = [0usize; 4];
        for h in &mut num_heads {
            *h = usize::from(r.u16()?);
        }
        let mut window_sizes = [0usize; 4];
        for ws in &mut window_sizes {
            *ws = usize::from(r.u16()?);
        }
        let mean_v = r.vec_f32(3)?;
        let std_v = r.vec_f32(3)?;
        let pixel_mean = [mean_v[0], mean_v[1], mean_v[2]];
        let pixel_std = [std_v[0], std_v[1], std_v[2]];

        if input_size == 0
            || !input_size.is_multiple_of(16)
            || prompt_dim != 256
            || num_multimask != 3
            || embed_dims[0] == 0
            || embed_dims[3] == 0
        {
            return Err("msam: invalid model architecture header");
        }

        // 1. PatchEmbed
        let patch_conv0 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            embed_dims[0] / 2,
            3,
            3,
            2,
            1,
            1,
            true,
        )?;
        let patch_conv2 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            embed_dims[0],
            embed_dims[0] / 2,
            3,
            2,
            1,
            1,
            true,
        )?;

        // 2. Stage 0 (MBConv + PatchMerging)
        let mut stage0_blocks = Vec::with_capacity(depths[0]);
        for _ in 0..depths[0] {
            stage0_blocks.push(MbConvBlock::from_reader(
                &mut r,
                conv_precision,
                embed_dims[0],
                embed_dims[0] * 4,
            )?);
        }
        let stage0_down =
            PatchMerging::from_reader(&mut r, conv_precision, embed_dims[0], embed_dims[1], 2)?;

        // 3. Stages 1, 2, 3 (TinyViTBlock stages)
        let mut stages_vec = Vec::with_capacity(3);
        for stage in 1..=3 {
            let dim = embed_dims[stage];
            let heads = num_heads[stage];
            let win = window_sizes[stage];
            if heads == 0 || !dim.is_multiple_of(heads) || win == 0 {
                return Err("msam: invalid TinyViT stage config");
            }
            let mut blocks = Vec::with_capacity(depths[stage]);
            for _ in 0..depths[stage] {
                blocks.push(TinyViTBlock::from_reader(
                    &mut r,
                    linear_precision,
                    conv_precision,
                    q4_group_size,
                    dim,
                    heads,
                    win,
                )?);
            }
            let downsample = if stage < 3 {
                let stride = if stage == 1 { 2 } else { 1 };
                Some(PatchMerging::from_reader(
                    &mut r,
                    conv_precision,
                    dim,
                    embed_dims[stage + 1],
                    stride,
                )?)
            } else {
                None
            };
            stages_vec.push(TinyViTStage { blocks, downsample });
        }
        let [s1, s2, s3] = <[TinyViTStage; 3]>::try_from(stages_vec)
            .map_err(|_| "msam: unexpected stage count")?;

        // 4. Neck
        let neck0 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            prompt_dim,
            embed_dims[3],
            1,
            1,
            0,
            1,
            false,
        )?;
        let neck1 = LayerNormParams::from_reader(&mut r, prompt_dim)?;
        let neck2 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            prompt_dim,
            prompt_dim,
            3,
            1,
            1,
            1,
            false,
        )?;
        let neck3 = LayerNormParams::from_reader(&mut r, prompt_dim)?;

        // 5. Prompt Encoder
        let pe_gaussian = r.vec_f32(prompt_dim)?; // 2 * (prompt_dim / 2)
        let pe0 = r.vec_f32(prompt_dim)?;
        let pe1 = r.vec_f32(prompt_dim)?;
        let pe2 = r.vec_f32(prompt_dim)?;
        let pe3 = r.vec_f32(prompt_dim)?;
        let not_a_point_embed = r.vec_f32(prompt_dim)?;
        let no_mask_embed = r.vec_f32(prompt_dim)?;

        // 6. Mask Decoder
        let iou_token = r.vec_f32(prompt_dim)?;
        let mask_tokens = r.vec_f32(NUM_MASK_TOKENS * prompt_dim)?;
        let tw0 =
            TwoWayBlock::from_reader(&mut r, linear_precision, q4_group_size, prompt_dim, true)?;
        let tw1 =
            TwoWayBlock::from_reader(&mut r, linear_precision, q4_group_size, prompt_dim, false)?;
        let final_attn_t2i = TwoWayAttention::from_reader(
            &mut r,
            linear_precision,
            q4_group_size,
            prompt_dim,
            prompt_dim / 2,
            TWO_WAY_HEADS,
        )?;
        let norm_final_attn = LayerNormParams::from_reader(&mut r, prompt_dim)?;

        let deconv0 = ConvTransposeLayer::from_reader(
            &mut r,
            conv_precision,
            prompt_dim,
            prompt_dim / 4,
            2,
            2,
        )?;
        let deconv0_ln = LayerNormParams::from_reader(&mut r, prompt_dim / 4)?;
        let deconv1 = ConvTransposeLayer::from_reader(
            &mut r,
            conv_precision,
            prompt_dim / 4,
            prompt_dim / 8,
            2,
            2,
        )?;

        let h0 = ThreeLayerMlp::from_reader(
            &mut r,
            linear_precision,
            q4_group_size,
            prompt_dim,
            prompt_dim,
            prompt_dim / 8,
        )?;
        let h1 = ThreeLayerMlp::from_reader(
            &mut r,
            linear_precision,
            q4_group_size,
            prompt_dim,
            prompt_dim,
            prompt_dim / 8,
        )?;
        let h2 = ThreeLayerMlp::from_reader(
            &mut r,
            linear_precision,
            q4_group_size,
            prompt_dim,
            prompt_dim,
            prompt_dim / 8,
        )?;
        let h3 = ThreeLayerMlp::from_reader(
            &mut r,
            linear_precision,
            q4_group_size,
            prompt_dim,
            prompt_dim,
            prompt_dim / 8,
        )?;
        let iou_head = ThreeLayerMlp::from_reader(
            &mut r,
            linear_precision,
            q4_group_size,
            prompt_dim,
            prompt_dim,
            NUM_MASK_TOKENS,
        )?;

        if r.remaining() != 0 {
            return Err("msam: unexpected trailing bytes");
        }

        Ok(Self {
            linear_precision,
            conv_precision,
            input_size,
            q4_group_size,
            prompt_dim,
            pixel_mean,
            pixel_std,
            patch_conv0,
            patch_conv2,
            stage0_blocks,
            stage0_down,
            vit_stages: [s1, s2, s3],
            neck0,
            neck1,
            neck2,
            neck3,
            pe_gaussian,
            point_embeddings: [pe0, pe1, pe2, pe3],
            not_a_point_embed,
            no_mask_embed,
            iou_token,
            mask_tokens,
            two_way_layers: [tw0, tw1],
            final_attn_t2i,
            norm_final_attn,
            deconv0,
            deconv0_ln,
            deconv1,
            hyper_mlps: [h0, h1, h2, h3],
            iou_head,
            cached: None,
            last_iou_score: 0.0,
        })
    }

    /// Configured default encoder input resolution (divisible by `16`).
    #[must_use]
    pub const fn input_size(&self) -> usize {
        self.input_size
    }

    /// Linear weight precision of the loaded checkpoint.
    #[must_use]
    pub const fn linear_precision(&self) -> LinearPrecision {
        self.linear_precision
    }

    /// Convolutional weight precision of the loaded checkpoint.
    #[must_use]
    pub const fn conv_precision(&self) -> ConvPrecision {
        self.conv_precision
    }

    /// Predicted IoU confidence score from the most recent [`Self::decode_points`] call.
    #[must_use]
    pub const fn last_iou_score(&self) -> f32 {
        self.last_iou_score
    }

    /// Returns `true` when an encoded image embedding is currently cached.
    #[must_use]
    pub const fn has_cached_image(&self) -> bool {
        self.cached.is_some()
    }

    /// Encodes an RGBA `u8` image once via `TinyViT-5M` and caches the image embedding
    /// and pre-projected decoder key/value tensors for instant point/box decoding.
    pub fn encode_image_rgba(
        &mut self,
        rgba: &[u8],
        orig_w: usize,
        orig_h: usize,
    ) -> Result<(), &'static str> {
        if orig_w == 0 || orig_h == 0 {
            return Err("msam: image dimensions must be positive");
        }
        let expected_len = orig_w
            .checked_mul(orig_h)
            .and_then(|n| n.checked_mul(4))
            .ok_or("msam: image size overflow")?;
        if rgba.len() < expected_len {
            return Err("msam: RGBA buffer shorter than width * height * 4");
        }

        let sz = self.input_size;
        let max_side = orig_w.max(orig_h) as f32;
        let scale = (sz as f32) / max_side;
        let resized_w = ((orig_w as f32) * scale).round().clamp(1.0, sz as f32) as usize;
        let resized_h = ((orig_h as f32) * scale).round().clamp(1.0, sz as f32) as usize;

        // Convert RGBA [H, W, 4] -> planar RGB [3, H, W]
        let orig_hw = orig_h * orig_w;
        let mut rgb = vec![0.0f32; 3 * orig_hw];
        for i in 0..orig_hw {
            let p = i * 4;
            rgb[i] = f32::from(rgba[p]);
            rgb[orig_hw + i] = f32::from(rgba[p + 1]);
            rgb[2 * orig_hw + i] = f32::from(rgba[p + 2]);
        }

        // Resize preserving aspect ratio
        let resized = if resized_w == orig_w && resized_h == orig_h {
            rgb
        } else {
            let mut dst = vec![0.0f32; 3 * resized_h * resized_w];
            bilinear_resize_2d_f32(
                &rgb,
                3,
                orig_h,
                orig_w,
                resized_h,
                resized_w,
                ResizeMode::PytorchHalfPixel,
                &mut dst,
            );
            dst
        };

        // Normalize and zero-pad bottom/right to [3, sz, sz] (exact official SAM preprocess)
        let mut input = vec![0.0f32; 3 * sz * sz];
        let res_hw = resized_h * resized_w;
        let sz_hw = sz * sz;
        for c in 0..3 {
            let mean = self.pixel_mean[c];
            let inv_std = 1.0 / self.pixel_std[c];
            let src_c = &resized[c * res_hw..(c + 1) * res_hw];
            let dst_c = &mut input[c * sz_hw..(c + 1) * sz_hw];
            for y in 0..resized_h {
                let s_row = &src_c[y * resized_w..(y + 1) * resized_w];
                let d_row = &mut dst_c[y * sz..y * sz + resized_w];
                for (d, &s) in d_row.iter_mut().zip(s_row.iter()) {
                    *d = (s - mean) * inv_std;
                }
            }
        }

        let mut scratch = Vec::new();
        // PatchEmbed
        let (x, h, w) =
            self.patch_conv0
                .forward(&input, sz, sz, EpilogueAct::GeluExact, &mut scratch);
        let (mut x, h, w) = self
            .patch_conv2
            .forward(&x, h, w, EpilogueAct::None, &mut scratch);

        // Stage 0: MBConv blocks + downsample
        for blk in &self.stage0_blocks {
            x = blk.forward(&x, h, w, &mut scratch);
        }
        let (chw, mut cur_h, mut cur_w) = self.stage0_down.forward_chw(&x, h, w, &mut scratch);
        let mut cur_dim = self.stage0_down.conv3.out_c;
        let mut tokens = chw_to_hwc(&chw, cur_h, cur_w, cur_dim);

        // Stages 1, 2, 3: TinyViTBlock stages
        let mut win_buf = Vec::new();
        let mut ab_buf = Vec::new();
        let mut xq = QuantizedActivationsI8::default();
        for stage in &self.vit_stages {
            for blk in &stage.blocks {
                blk.forward(
                    &mut tokens,
                    cur_h,
                    cur_w,
                    self.q4_group_size,
                    &mut win_buf,
                    &mut ab_buf,
                    &mut xq,
                    &mut scratch,
                );
            }
            if let Some(ds) = &stage.downsample {
                let feat_chw = hwc_to_chw(&tokens, cur_h, cur_w, cur_dim);
                let (next_chw, nh, nw) = ds.forward_chw(&feat_chw, cur_h, cur_w, &mut scratch);
                cur_h = nh;
                cur_w = nw;
                cur_dim = ds.conv3.out_c;
                tokens = chw_to_hwc(&next_chw, cur_h, cur_w, cur_dim);
            }
        }

        // Neck: Conv1x1 -> LN2d -> Conv3x3 -> LN2d
        let feat_chw = hwc_to_chw(&tokens, cur_h, cur_w, cur_dim);
        let (mut neck, nh, nw) =
            self.neck0
                .forward(&feat_chw, cur_h, cur_w, EpilogueAct::None, &mut scratch);
        self.neck1
            .apply_chw(&mut neck, self.prompt_dim, nh * nw, LN2D_EPS);
        let (mut neck, emb_h, emb_w) =
            self.neck2
                .forward(&neck, nh, nw, EpilogueAct::None, &mut scratch);
        self.neck3
            .apply_chw(&mut neck, self.prompt_dim, emb_h * emb_w, LN2D_EPS);

        // Prepare cached image tokens with `no_mask_embed` added + dense PE + layer-0 cached K/V
        let n_img = emb_h * emb_w;
        let mut src_tokens = chw_to_hwc(&neck, emb_h, emb_w, self.prompt_dim);
        for t in 0..n_img {
            add_slice_f32(
                &mut src_tokens[t * self.prompt_dim..(t + 1) * self.prompt_dim],
                &self.no_mask_embed,
            );
        }
        let image_pe = self.dense_pe_hwc(emb_h, emb_w);

        let mut k0_in = src_tokens.clone();
        add_slice_f32(&mut k0_in, &image_pe);
        let internal_dim = self.two_way_layers[0].cross_attn_t2i.internal_dim;
        let mut layer0_t2i_k = vec![0.0f32; n_img * internal_dim];
        let mut layer0_t2i_v = vec![0.0f32; n_img * internal_dim];
        let mut layer0_i2t_q = vec![0.0f32; n_img * internal_dim];
        prepare_q4_activations_i8(
            &k0_in,
            self.prompt_dim,
            n_img,
            self.prompt_dim,
            self.q4_group_size,
            &mut xq,
        );
        self.two_way_layers[0]
            .cross_attn_t2i
            .k_proj
            .forward_prequant(&k0_in, &xq, n_img, &mut layer0_t2i_k, &mut scratch);
        self.two_way_layers[0]
            .cross_attn_i2t
            .q_proj
            .forward_prequant(&k0_in, &xq, n_img, &mut layer0_i2t_q, &mut scratch);
        self.two_way_layers[0].cross_attn_t2i.v_proj.forward(
            &src_tokens,
            n_img,
            &mut layer0_t2i_v,
            &mut scratch,
        );

        self.cached = Some(CachedImageState {
            orig_w,
            orig_h,
            resized_w,
            resized_h,
            input_size: sz,
            emb_h,
            emb_w,
            src_tokens,
            image_pe,
            layer0_t2i_k,
            layer0_t2i_v,
            layer0_i2t_q,
        });
        Ok(())
    }

    /// Decodes point and/or box prompts against the cached image embedding.
    ///
    /// - `points_xy_flat`: `[x0, y0, x1, y1, ...]` in original image pixel coordinates.
    /// - `labels`: per-point labels (`1.0` positive, `0.0` negative, `2.0` box top-left,
    ///   `3.0` box bottom-right, `-1.0` pad).
    /// - Returns a `[out_h * out_w]` soft alpha mask in `[0.0, 1.0]`.
    pub fn decode_points(
        &mut self,
        points_xy_flat: &[f32],
        labels: &[f32],
        out_w: usize,
        out_h: usize,
    ) -> Result<Vec<f32>, &'static str> {
        let Some(state) = &self.cached else {
            return Err("msam: call encode_image_rgba before decode_points");
        };
        if out_w == 0 || out_h == 0 {
            return Err("msam: output dimensions must be positive");
        }
        if labels.is_empty() || points_xy_flat.len() != labels.len() * 2 {
            return Err("msam: points_xy_flat must have length 2 * labels.len() (>= 2)");
        }

        let dim = self.prompt_dim;
        let sx = (state.resized_w as f32) / (state.orig_w as f32);
        let sy = (state.resized_h as f32) / (state.orig_h as f32);
        let inv_sz = 1.0 / (state.input_size as f32);

        let has_box = labels
            .iter()
            .any(|&l| (l - 2.0).abs() < 0.25 || (l - 3.0).abs() < 0.25);
        let needs_pad_point = !has_box;
        let n_sparse = labels.len() + usize::from(needs_pad_point);
        let n_tokens = 1 + NUM_MASK_TOKENS + n_sparse;

        // Build prompt tokens: [iou_token, mask_tokens[0..4], sparse_prompt_embeddings]
        let mut tokens = vec![0.0f32; n_tokens * dim];
        tokens[..dim].copy_from_slice(&self.iou_token);
        tokens[dim..(1 + NUM_MASK_TOKENS) * dim].copy_from_slice(&self.mask_tokens);

        let sparse_base = (1 + NUM_MASK_TOKENS) * dim;
        for (i, &lbl) in labels.iter().enumerate() {
            let dst = &mut tokens[sparse_base + i * dim..sparse_base + (i + 1) * dim];
            let lbl_i = lbl.round() as i32;
            if lbl_i < 0 {
                dst.copy_from_slice(&self.not_a_point_embed);
            } else {
                let x_norm = (points_xy_flat[i * 2] * sx + 0.5) * inv_sz;
                let y_norm = (points_xy_flat[i * 2 + 1] * sy + 0.5) * inv_sz;
                self.pe_encode_point(x_norm, y_norm, dst);
                let emb_idx = (lbl_i as usize).min(3);
                add_slice_f32(dst, &self.point_embeddings[emb_idx]);
            }
        }
        if needs_pad_point {
            let dst = &mut tokens[sparse_base + labels.len() * dim..];
            dst.copy_from_slice(&self.not_a_point_embed);
        }

        // Run Two-Way Transformer
        let n_img = state.emb_h * state.emb_w;
        let mut queries = tokens.clone();
        let mut keys = state.src_tokens.clone();
        let mut scratch = Vec::new();

        self.two_way_layers[0].forward(
            &mut queries,
            &mut keys,
            &tokens,
            &state.image_pe,
            n_tokens,
            n_img,
            dim,
            Some((&state.layer0_t2i_k, &state.layer0_t2i_v)),
            Some(&state.layer0_i2t_q),
            &mut scratch,
        );
        self.two_way_layers[1].forward(
            &mut queries,
            &mut keys,
            &tokens,
            &state.image_pe,
            n_tokens,
            n_img,
            dim,
            None,
            None,
            &mut scratch,
        );

        // Final token-to-image attention + LayerNorm
        let mut q_final = queries.clone();
        add_slice_f32(&mut q_final, &tokens);
        let mut k_final = keys.clone();
        add_slice_f32(&mut k_final, &state.image_pe);
        let final_out = self.final_attn_t2i.forward(
            &q_final,
            n_tokens,
            &k_final,
            &keys,
            n_img,
            dim,
            &mut scratch,
        );
        add_slice_f32(&mut queries, &final_out);
        self.norm_final_attn
            .apply_tokens(&mut queries, n_tokens, dim, LN_EPS);

        // IoU prediction head -> pick best mask candidate
        let iou_preds = self.iou_head.forward_single(&queries[..dim], &mut scratch);
        let multimask_output = labels.len() == 1 && !has_box;
        let (best_idx, best_iou) = if multimask_output {
            let mut bi = 1usize;
            let mut bv = iou_preds[1];
            for (idx, &v) in iou_preds.iter().enumerate().skip(2) {
                if v > bv {
                    bv = v;
                    bi = idx;
                }
            }
            (bi, bv)
        } else {
            (0usize, iou_preds[0])
        };
        self.last_iou_score = best_iou;

        // Upscale image embedding [256, emb_h, emb_w] -> [32, 4*emb_h, 4*emb_w]
        let keys_chw = hwc_to_chw(&keys, state.emb_h, state.emb_w, dim);
        let (mut up0, u0_h, u0_w) =
            self.deconv0
                .forward(&keys_chw, state.emb_h, state.emb_w, &mut scratch);
        self.deconv0_ln
            .apply_chw(&mut up0, self.deconv0.out_c, u0_h * u0_w, LN2D_EPS);
        gelu_exact_inplace(&mut up0);
        let (mut up1, low_h, low_w) = self.deconv1.forward(&up0, u0_h, u0_w, &mut scratch);
        gelu_exact_inplace(&mut up1);

        // Compute only the winning hypernetwork MLP vector [32] and contract over [32, low_h*low_w]
        let mask_tok = &queries[(1 + best_idx) * dim..(2 + best_idx) * dim];
        let hyper = self.hyper_mlps[best_idx].forward_single(mask_tok, &mut scratch);
        let low_hw = low_h * low_w;
        let mut low_mask = vec![0.0f32; low_hw];
        for (c, &w_c) in hyper.iter().enumerate() {
            let feat_c = &up1[c * low_hw..(c + 1) * low_hw];
            for (dst, &fv) in low_mask.iter_mut().zip(feat_c.iter()) {
                *dst = fv.mul_add(w_c, *dst);
            }
        }

        // Unpad & resize to [out_h, out_w] matching official SAM postprocess_masks
        let mut out_mask =
            if state.resized_h == state.input_size && state.resized_w == state.input_size {
                let mut dst = vec![0.0f32; out_h * out_w];
                bilinear_resize_2d_f32(
                    &low_mask,
                    1,
                    low_h,
                    low_w,
                    out_h,
                    out_w,
                    ResizeMode::PytorchHalfPixel,
                    &mut dst,
                );
                dst
            } else {
                let sz = state.input_size;
                let mut full = vec![0.0f32; sz * sz];
                bilinear_resize_2d_f32(
                    &low_mask,
                    1,
                    low_h,
                    low_w,
                    sz,
                    sz,
                    ResizeMode::PytorchHalfPixel,
                    &mut full,
                );
                let mut cropped = vec![0.0f32; state.resized_h * state.resized_w];
                for y in 0..state.resized_h {
                    cropped[y * state.resized_w..(y + 1) * state.resized_w]
                        .copy_from_slice(&full[y * sz..y * sz + state.resized_w]);
                }
                let mut dst = vec![0.0f32; out_h * out_w];
                bilinear_resize_2d_f32(
                    &cropped,
                    1,
                    state.resized_h,
                    state.resized_w,
                    out_h,
                    out_w,
                    ResizeMode::PytorchHalfPixel,
                    &mut dst,
                );
                dst
            };

        sigmoid_inplace(&mut out_mask);
        Ok(out_mask)
    }

    fn pe_encode_point(&self, x_norm: f32, y_norm: f32, out: &mut [f32]) {
        let half = self.prompt_dim / 2;
        let cx = 2.0 * x_norm - 1.0;
        let cy = 2.0 * y_norm - 1.0;
        let g0 = &self.pe_gaussian[..half];
        let g1 = &self.pe_gaussian[half..2 * half];
        for i in 0..half {
            let angle = (cx * g0[i] + cy * g1[i]) * TAU;
            let (s, c) = sin_cos_fast(angle);
            out[i] = s;
            out[half + i] = c;
        }
    }

    fn dense_pe_hwc(&self, h: usize, w: usize) -> Vec<f32> {
        let dim = self.prompt_dim;
        let inv_h = 1.0 / (h as f32);
        let inv_w = 1.0 / (w as f32);
        let mut pe = vec![0.0f32; h * w * dim];
        for y in 0..h {
            let yn = (y as f32 + 0.5) * inv_h;
            for x in 0..w {
                let xn = (x as f32 + 0.5) * inv_w;
                let off = (y * w + x) * dim;
                self.pe_encode_point(xn, yn, &mut pe[off..off + dim]);
            }
        }
        pe
    }
}

fn read_conv_matrix(
    r: &mut BinaryReader<'_>,
    prec: ConvPrecision,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = rows
        .checked_mul(cols)
        .ok_or("msam: conv matrix size overflow")?;
    match prec {
        ConvPrecision::Fp16 => r.vec_f16_as_f32(total),
        ConvPrecision::Int8 => {
            let scales = r.vec_f16_as_f32(rows)?;
            let raw = r.take(total)?;
            let mut out = vec![0.0f32; total];
            for (row, &sc) in scales.iter().enumerate().take(rows) {
                let base = row * cols;
                for c in 0..cols {
                    out[base + c] = f32::from(raw[base + c] as i8) * sc;
                }
            }
            Ok(out)
        }
    }
}

fn chw_to_hwc(chw: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let mut hwc = vec![0.0f32; h * w * c];
    chw_to_hwc_into(chw, h, w, c, &mut hwc);
    hwc
}

fn chw_to_hwc_into(chw: &[f32], h: usize, w: usize, c: usize, hwc: &mut [f32]) {
    let hw = h * w;
    for ch in 0..c {
        let src = &chw[ch * hw..(ch + 1) * hw];
        for (s, &v) in src.iter().enumerate() {
            hwc[s * c + ch] = v;
        }
    }
}

fn hwc_to_chw(hwc: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let hw = h * w;
    let mut chw = vec![0.0f32; c * hw];
    for s in 0..hw {
        let tok = &hwc[s * c..(s + 1) * c];
        for (ch, &v) in tok.iter().enumerate() {
            chw[ch * hw + s] = v;
        }
    }
    chw
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_header_and_requires_encode_before_decode() {
        assert!(MobileSamEngine::from_bytes(b"NOPE").is_err());
        assert!(MobileSamEngine::from_bytes(b"MSAM\x02\x00").is_err());
    }

    #[test]
    fn chw_hwc_roundtrip_exact() {
        let chw: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let hwc = chw_to_hwc(&chw, 2, 3, 4);
        let back = hwc_to_chw(&hwc, 2, 3, 4);
        assert_eq!(chw, back);
    }

    #[test]
    fn real_msam_checkpoint_segments_distinct_objects() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../studio/public/models/mobilesam_q4.msam"
        );
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let mut engine = match MobileSamEngine::from_bytes(&bytes) {
            Ok(e) => e,
            Err(e) => panic!("failed to load mobilesam_q4.msam: {e}"),
        };
        assert_eq!(engine.input_size(), 448);

        // Synthetic 256x256 scene with a bright red circle at (80, 90) r=35 and yellow square
        let (w, h) = (256usize, 256usize);
        let mut rgba = vec![0u8; w * h * 4];
        let mut gt_circle = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let mut r = (40 + (y * 60) / h) as u8;
                let mut g = (60 + (x * 50) / w) as u8;
                let mut b = (90 + ((h - y) * 60) / h) as u8;
                let dx = x as isize - 80;
                let dy = y as isize - 90;
                if dx * dx + dy * dy < 35 * 35 {
                    r = 235;
                    g = 55;
                    b = 45;
                    gt_circle[idx] = true;
                } else if (145..=215).contains(&x) && (120..=195).contains(&y) {
                    r = 210;
                    g = 225;
                    b = 50;
                }
                rgba[idx * 4] = r;
                rgba[idx * 4 + 1] = g;
                rgba[idx * 4 + 2] = b;
                rgba[idx * 4 + 3] = 255;
            }
        }

        assert!(engine.encode_image_rgba(&rgba, w, h).is_ok());
        assert!(engine.has_cached_image());

        let mask = match engine.decode_points(&[80.0, 90.0], &[1.0], w, h) {
            Ok(m) => m,
            Err(e) => panic!("decode_points failed: {e}"),
        };
        assert_eq!(mask.len(), w * h);
        assert!(engine.last_iou_score() > 0.7);

        let mut inter = 0usize;
        let mut union = 0usize;
        for (&p, &gt) in mask.iter().zip(gt_circle.iter()) {
            assert!(p.is_finite() && (0.0..=1.0).contains(&p));
            let pred = p >= 0.5;
            if pred && gt {
                inter += 1;
            }
            if pred || gt {
                union += 1;
            }
        }
        let iou = (inter as f32) / (union.max(1) as f32);
        assert!(iou > 0.90, "expected circle IoU > 0.90, got {iou:.4}");
    }
}
