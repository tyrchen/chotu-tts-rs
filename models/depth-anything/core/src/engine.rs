//! Pure-Rust `#![forbid(unsafe_code)]` Depth Anything V2 Small engine
//! (`depth-anything/Depth-Anything-V2-Small-hf`: 12-layer DINOv2 ViT-Small backbone +
//! multi-scale DPT neck & depth estimation head) built on `tensa-cpu-kernels`.

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::conv::{
    Conv2dParams, ConvTranspose2dParams, conv_transpose_2d_f32, conv2d_1x1_prepacked_fused,
    conv2d_f32_fused, conv2d_winograd_3x3_prepacked, prepack_conv2d_1x1_weight,
    prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
};
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, linear_q4_group_batch, linear_q4_group_batch_prequant,
    linear_q8_per_channel_batch_with_scratch, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    EpilogueAct, add_slice_f32, gelu_exact_inplace, layer_norm_inplace,
    layer_scale_add_residual_f32, packed_rhs_len, relu_inplace,
};
use tensa_zoo_rt::vision::{ResizeMode, bicubic_resize_2d_f32, bilinear_resize_2d_f32};

const MAGIC: &[u8; 4] = b"DPT2";
const FORMAT_VERSION: u16 = 1;
const LN_EPS: f32 = 1e-6;
const Q4_GROUP_SIZE: usize = 64;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];
const NECK_HIDDEN: [usize; 4] = [48, 96, 192, 384];
const OUT_LAYER_INDICES: [usize; 4] = [2, 5, 8, 11];

/// ViT linear weight quantization format stored in `.dpt` checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthPrecision {
    /// Symmetric per-channel INT8.
    Int8 = 2,
    /// Group-64 signed 4-bit nibbles.
    Q4Group64 = 3,
}

/// Convolutional weight precision stored in `.dpt` checkpoints.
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
        scales: Vec<f32>,
        packed: Vec<u8>,
    },
}

impl QuantMatrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        precision: DepthPrecision,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        match precision {
            DepthPrecision::Int8 => {
                let scales = r.vec_f16_as_f32(rows)?;
                let raw = r.take(rows.checked_mul(cols).ok_or("dpt: i8 matrix overflow")?)?;
                let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                Ok(Self::Int8 {
                    rows,
                    cols,
                    scales,
                    data,
                })
            }
            DepthPrecision::Q4Group64 => {
                if !cols.is_multiple_of(2) {
                    return Err("dpt: q4 matrix cols must be even");
                }
                let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
                let scales = r.vec_f16_as_f32(
                    rows.checked_mul(groups_per_row)
                        .ok_or("dpt: q4 scale overflow")?,
                )?;
                let bytes_per_row = cols / 2;
                let packed = r
                    .take(rows.checked_mul(bytes_per_row).ok_or("dpt: q4 overflow")?)?
                    .to_vec();
                Ok(Self::Q4 {
                    rows,
                    cols,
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
                    Q4_GROUP_SIZE,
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
        has_bias: bool,
    ) -> Result<Self, &'static str> {
        let cols = in_c
            .checked_mul(k)
            .and_then(|v| v.checked_mul(k))
            .ok_or("dpt: conv weight dims overflow")?;
        let raw = read_conv_matrix(r, prec, out_c, cols)?;
        let bias = if has_bias {
            Some(r.vec_f32(out_c)?)
        } else {
            None
        };
        let weight = if k == 1 && stride == 1 && pad == 0 {
            let mut packed = vec![0.0f32; packed_rhs_len(out_c, in_c)];
            prepack_conv2d_1x1_weight(&raw, out_c, in_c, &mut packed);
            ConvWeight::Pointwise1x1(packed)
        } else if k == 3 && stride == 1 && pad == 1 && in_c >= 8 && out_c >= 8 {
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
            weight,
            bias,
        })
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
            groups: 1,
        };
        let (oh, ow) = p.out_hw();
        let need = self.out_c * oh * ow;
        out.resize(need, 0.0);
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
                    &mut out[..need],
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
                    &mut out[..need],
                    scratch,
                );
            }
            ConvWeight::Unpacked(w) => {
                conv2d_f32_fused(
                    input,
                    w,
                    self.bias.as_deref(),
                    p,
                    act,
                    &mut out[..need],
                    scratch,
                );
            }
        }
        (oh, ow)
    }

    fn forward(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        act: EpilogueAct,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (oh, ow) = self.forward_into(input, in_h, in_w, act, &mut out, scratch);
        (out, oh, ow)
    }
}

#[derive(Debug, Clone)]
struct ConvTransposeLayer {
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl ConvTransposeLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ConvPrecision,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<Self, &'static str> {
        let cols = out_c
            .checked_mul(k)
            .and_then(|v| v.checked_mul(k))
            .ok_or("dpt: deconv weight dims overflow")?;
        let weight = read_conv_matrix(r, prec, in_c, cols)?;
        let bias = r.vec_f32(out_c)?;
        Ok(Self {
            in_c,
            out_c,
            k,
            stride,
            pad,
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
            pad_h: self.pad,
            pad_w: self.pad,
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
struct Dinov2Block {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    q_w: QuantMatrix,
    q_b: Vec<f32>,
    k_w: QuantMatrix,
    k_b: Vec<f32>,
    v_w: QuantMatrix,
    v_b: Vec<f32>,
    o_w: QuantMatrix,
    o_b: Vec<f32>,
    ls1: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    fc1_w: QuantMatrix,
    fc1_b: Vec<f32>,
    fc2_w: QuantMatrix,
    fc2_b: Vec<f32>,
    ls2: Vec<f32>,
}

#[derive(Debug, Clone)]
struct PreActResUnit {
    conv1: ConvLayer,
    conv2: ConvLayer,
}

impl PreActResUnit {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ConvPrecision,
        channels: usize,
    ) -> Result<Self, &'static str> {
        let conv1 = ConvLayer::from_reader(r, prec, channels, channels, 3, 1, 1, true)?;
        let conv2 = ConvLayer::from_reader(r, prec, channels, channels, 3, 1, 1, true)?;
        Ok(Self { conv1, conv2 })
    }

    fn forward(&self, input: &[f32], h: usize, w: usize, scratch: &mut Vec<f32>) -> Vec<f32> {
        let mut act1 = input.to_vec();
        relu_inplace(&mut act1);
        let (mid, _, _) = self.conv1.forward(&act1, h, w, EpilogueAct::Relu, scratch);
        let (mut out, _, _) = self.conv2.forward(&mid, h, w, EpilogueAct::None, scratch);
        add_slice_f32(&mut out, input);
        out
    }
}

#[derive(Debug, Clone)]
struct FusionLayer {
    res1: Option<PreActResUnit>,
    res2: PreActResUnit,
    projection: ConvLayer,
}

impl FusionLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ConvPrecision,
        channels: usize,
        has_res1: bool,
    ) -> Result<Self, &'static str> {
        let res1 = if has_res1 {
            Some(PreActResUnit::from_reader(r, prec, channels)?)
        } else {
            None
        };
        let res2 = PreActResUnit::from_reader(r, prec, channels)?;
        let projection = ConvLayer::from_reader(r, prec, channels, channels, 1, 1, 0, true)?;
        Ok(Self {
            res1,
            res2,
            projection,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        mut hidden: Vec<f32>,
        h: usize,
        w: usize,
        residual: Option<(&[f32], usize, usize)>,
        target_h: usize,
        target_w: usize,
        scratch: &mut Vec<f32>,
    ) -> Vec<f32> {
        let channels = self.projection.in_c;
        if let (Some(res1), Some((res, rh, rw))) = (&self.res1, residual) {
            let res_processed = if rh != h || rw != w {
                let aligned =
                    bilinear_resize_2d(res, channels, rh, rw, h, w, ResizeMode::PytorchHalfPixel);
                res1.forward(&aligned, h, w, scratch)
            } else {
                res1.forward(res, h, w, scratch)
            };
            add_slice_f32(&mut hidden, &res_processed);
        }

        let refined = self.res2.forward(&hidden, h, w, scratch);
        let upsampled = bilinear_resize_2d(
            &refined,
            channels,
            h,
            w,
            target_h,
            target_w,
            ResizeMode::AlignCorners,
        );
        let (projected, _, _) =
            self.projection
                .forward(&upsampled, target_h, target_w, EpilogueAct::None, scratch);
        projected
    }
}

/// Pure-Rust `Depth-Anything-V2-Small` monocular relative depth estimation engine.
#[derive(Debug, Clone)]
pub struct DepthAnythingEngine {
    vit_precision: DepthPrecision,
    conv_precision: ConvPrecision,
    hidden: usize,
    num_heads: usize,
    mlp_dim: usize,
    patch_size: usize,
    pos_grid: usize,
    // Backbone embeddings
    cls_token: Vec<f32>,     // [hidden]
    pos_cls: Vec<f32>,       // [hidden]
    pos_patch_chw: Vec<f32>, // [hidden, pos_grid, pos_grid]
    patch_proj: ConvLayer,   // Conv2d(3 -> hidden, k=14, s=14, p=0)
    // Backbone 12-layer DINOv2 encoder + final LayerNorm
    blocks: Vec<Dinov2Block>,
    backbone_ln_w: Vec<f32>,
    backbone_ln_b: Vec<f32>,
    // DPT Neck: reassemble
    reassemble_proj: [ConvLayer; 4],
    reassemble_deconv0: ConvTransposeLayer, // 48->48, k=4, s=4
    reassemble_deconv1: ConvTransposeLayer, // 96->96, k=2, s=2
    reassemble_down3: ConvLayer,            // 384->384, k=3, s=2, p=1
    // DPT Neck: scratch 3x3 convs (no bias)
    neck_convs: [ConvLayer; 4],
    // DPT Neck: 4-stage hierarchical feature fusion (layers[0] = deepest)
    fusion_layers: [FusionLayer; 4],
    // DPT Depth Estimation Head
    head_conv1: ConvLayer, // 64 -> 32, k=3, s=1, p=1
    head_conv2: ConvLayer, // 32 -> 32, k=3, s=1, p=1
    head_conv3: ConvLayer, // 32 -> 1,  k=1, s=1, p=0
}

impl DepthAnythingEngine {
    /// Parses a `.dpt` (`DPT2` v1) compact binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("dpt: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("dpt: unsupported format version");
        }
        let vit_precision = match r.u16()? {
            2 => DepthPrecision::Int8,
            3 => DepthPrecision::Q4Group64,
            _ => return Err("dpt: unknown ViT weight precision"),
        };
        let conv_precision = match r.u16()? {
            1 => ConvPrecision::Fp16,
            2 => ConvPrecision::Int8,
            _ => return Err("dpt: unknown conv weight precision"),
        };

        let hidden = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let mlp_dim = usize::from(r.u16()?);
        let patch_size = usize::from(r.u16()?);
        let pos_grid = usize::from(r.u16()?);
        let fusion_hidden = usize::from(r.u16()?);
        let head_hidden = usize::from(r.u16()?);
        let _reserved = r.u16()?;

        if hidden == 0
            || num_heads == 0
            || !hidden.is_multiple_of(num_heads)
            || num_layers != 12
            || patch_size == 0
            || pos_grid == 0
            || fusion_hidden == 0
            || head_hidden == 0
        {
            return Err("dpt: invalid model architecture header");
        }

        // Backbone embeddings
        let cls_token = r.vec_f32(hidden)?;
        let pos_tokens = pos_grid
            .checked_mul(pos_grid)
            .and_then(|n| n.checked_add(1))
            .ok_or("dpt: position embedding grid overflow")?;
        let pos_raw = r.vec_f16_as_f32(
            pos_tokens
                .checked_mul(hidden)
                .ok_or("dpt: position embedding length overflow")?,
        )?;
        let pos_cls = pos_raw[..hidden].to_vec();
        let pos_patches = pos_grid * pos_grid;
        let mut pos_patch_chw = vec![0.0f32; hidden * pos_patches];
        for p in 0..pos_patches {
            let tok = &pos_raw[(1 + p) * hidden..(2 + p) * hidden];
            for (c, &v) in tok.iter().enumerate() {
                pos_patch_chw[c * pos_patches + p] = v;
            }
        }
        let patch_proj = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            hidden,
            3,
            patch_size,
            patch_size,
            0,
            true,
        )?;

        // 12 DINOv2 encoder blocks
        let mut blocks = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let norm1_w = r.vec_f32(hidden)?;
            let norm1_b = r.vec_f32(hidden)?;
            let q_w = QuantMatrix::from_reader(&mut r, vit_precision, hidden, hidden)?;
            let q_b = r.vec_f32(hidden)?;
            let k_w = QuantMatrix::from_reader(&mut r, vit_precision, hidden, hidden)?;
            let k_b = r.vec_f32(hidden)?;
            let v_w = QuantMatrix::from_reader(&mut r, vit_precision, hidden, hidden)?;
            let v_b = r.vec_f32(hidden)?;
            let o_w = QuantMatrix::from_reader(&mut r, vit_precision, hidden, hidden)?;
            let o_b = r.vec_f32(hidden)?;
            let ls1 = r.vec_f32(hidden)?;
            let norm2_w = r.vec_f32(hidden)?;
            let norm2_b = r.vec_f32(hidden)?;
            let fc1_w = QuantMatrix::from_reader(&mut r, vit_precision, mlp_dim, hidden)?;
            let fc1_b = r.vec_f32(mlp_dim)?;
            let fc2_w = QuantMatrix::from_reader(&mut r, vit_precision, hidden, mlp_dim)?;
            let fc2_b = r.vec_f32(hidden)?;
            let ls2 = r.vec_f32(hidden)?;
            blocks.push(Dinov2Block {
                norm1_w,
                norm1_b,
                q_w,
                q_b,
                k_w,
                k_b,
                v_w,
                v_b,
                o_w,
                o_b,
                ls1,
                norm2_w,
                norm2_b,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
                ls2,
            });
        }

        let backbone_ln_w = r.vec_f32(hidden)?;
        let backbone_ln_b = r.vec_f32(hidden)?;

        // DPT Neck: Reassemble Stage
        let proj0 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            NECK_HIDDEN[0],
            hidden,
            1,
            1,
            0,
            true,
        )?;
        let reassemble_deconv0 = ConvTransposeLayer::from_reader(
            &mut r,
            conv_precision,
            NECK_HIDDEN[0],
            NECK_HIDDEN[0],
            4,
            4,
            0,
        )?;

        let proj1 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            NECK_HIDDEN[1],
            hidden,
            1,
            1,
            0,
            true,
        )?;
        let reassemble_deconv1 = ConvTransposeLayer::from_reader(
            &mut r,
            conv_precision,
            NECK_HIDDEN[1],
            NECK_HIDDEN[1],
            2,
            2,
            0,
        )?;

        let proj2 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            NECK_HIDDEN[2],
            hidden,
            1,
            1,
            0,
            true,
        )?;

        let proj3 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            NECK_HIDDEN[3],
            hidden,
            1,
            1,
            0,
            true,
        )?;
        let reassemble_down3 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            NECK_HIDDEN[3],
            NECK_HIDDEN[3],
            3,
            2,
            1,
            true,
        )?;

        // DPT Neck: Scratch Convs (no bias)
        let nc0 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            fusion_hidden,
            NECK_HIDDEN[0],
            3,
            1,
            1,
            false,
        )?;
        let nc1 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            fusion_hidden,
            NECK_HIDDEN[1],
            3,
            1,
            1,
            false,
        )?;
        let nc2 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            fusion_hidden,
            NECK_HIDDEN[2],
            3,
            1,
            1,
            false,
        )?;
        let nc3 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            fusion_hidden,
            NECK_HIDDEN[3],
            3,
            1,
            1,
            false,
        )?;

        // DPT Neck: Fusion Stage (layers[0] fuses deepest stage without residual_layer1)
        let fl0 = FusionLayer::from_reader(&mut r, conv_precision, fusion_hidden, false)?;
        let fl1 = FusionLayer::from_reader(&mut r, conv_precision, fusion_hidden, true)?;
        let fl2 = FusionLayer::from_reader(&mut r, conv_precision, fusion_hidden, true)?;
        let fl3 = FusionLayer::from_reader(&mut r, conv_precision, fusion_hidden, true)?;

        // DPT Depth Estimation Head
        let head_conv1 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            head_hidden,
            fusion_hidden,
            3,
            1,
            1,
            true,
        )?;
        let head_conv2 = ConvLayer::from_reader(
            &mut r,
            conv_precision,
            head_hidden,
            head_hidden,
            3,
            1,
            1,
            true,
        )?;
        let head_conv3 =
            ConvLayer::from_reader(&mut r, conv_precision, 1, head_hidden, 1, 1, 0, true)?;

        if r.remaining() != 0 {
            return Err("dpt: unexpected trailing bytes in checkpoint");
        }

        Ok(Self {
            vit_precision,
            conv_precision,
            hidden,
            num_heads,
            mlp_dim,
            patch_size,
            pos_grid,
            cls_token,
            pos_cls,
            pos_patch_chw,
            patch_proj,
            blocks,
            backbone_ln_w,
            backbone_ln_b,
            reassemble_proj: [proj0, proj1, proj2, proj3],
            reassemble_deconv0,
            reassemble_deconv1,
            reassemble_down3,
            neck_convs: [nc0, nc1, nc2, nc3],
            fusion_layers: [fl0, fl1, fl2, fl3],
            head_conv1,
            head_conv2,
            head_conv3,
        })
    }

    /// Vision Transformer patch size (`14`).
    #[must_use]
    pub const fn patch_size(&self) -> usize {
        self.patch_size
    }

    /// ViT backbone weight quantization precision.
    #[must_use]
    pub const fn vit_precision(&self) -> DepthPrecision {
        self.vit_precision
    }

    /// Neck and head convolution weight storage precision.
    #[must_use]
    pub const fn conv_precision(&self) -> ConvPrecision {
        self.conv_precision
    }

    /// Predicts a `[height * width]` relative inverse-depth map from an RGBA `u8` buffer.
    ///
    /// Higher values correspond to closer surfaces (standard Depth Anything V2 relative inverse
    /// depth). `width` and `height` must be positive multiples of `14` (e.g. `196`, `224`, `280`,
    /// `392`, `518`).
    pub fn predict_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(self.patch_size)
            || !height.is_multiple_of(self.patch_size)
        {
            return Err("dpt: width and height must be positive multiples of patch_size (14)");
        }
        let hw = width
            .checked_mul(height)
            .ok_or("dpt: image dimensions overflow")?;
        let needed = hw
            .checked_mul(4)
            .ok_or("dpt: rgba buffer length overflow")?;
        if rgba.len() < needed {
            return Err("dpt: rgba buffer shorter than width * height * 4");
        }

        // ImageNet RGB normalization into CHW layout
        let mut img = vec![0.0f32; 3 * hw];
        let (r_ch, gb) = img.split_at_mut(hw);
        let (g_ch, b_ch) = gb.split_at_mut(hw);
        const INV_255: f32 = 1.0 / 255.0;
        for (i, px) in rgba[..needed].as_chunks::<4>().0.iter().enumerate() {
            r_ch[i] = (f32::from(px[0]) * INV_255 - IMAGENET_MEAN[0]) * IMAGENET_INV_STD[0];
            g_ch[i] = (f32::from(px[1]) * INV_255 - IMAGENET_MEAN[1]) * IMAGENET_INV_STD[1];
            b_ch[i] = (f32::from(px[2]) * INV_255 - IMAGENET_MEAN[2]) * IMAGENET_INV_STD[2];
        }

        self.predict_chw(&img, width, height)
    }

    /// Predicts a `[height * width]` relative inverse-depth map from an ImageNet-normalized
    /// `[3, height, width]` CHW `f32` image tensor.
    pub fn predict_chw(
        &self,
        input: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(self.patch_size)
            || !height.is_multiple_of(self.patch_size)
        {
            return Err("dpt: width and height must be positive multiples of patch_size (14)");
        }
        let hw = width
            .checked_mul(height)
            .ok_or("dpt: image dimensions overflow")?;
        if input.len() < 3 * hw {
            return Err("dpt: chw buffer shorter than 3 * width * height");
        }

        let d = self.hidden;
        let heads = self.num_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut scratch = Vec::new();

        // 1. Patch embedding: Conv2d(3 -> 384, k=14, s=14) -> [384, ph, pw]
        let (patch_chw, ph, pw) =
            self.patch_proj
                .forward(input, height, width, EpilogueAct::None, &mut scratch);
        let n_patches = ph * pw;
        let seq_len = 1 + n_patches;

        // 2. Build token sequence [1 + ph*pw, 384] and add interpolated position embeddings
        let mut tokens = vec![0.0f32; seq_len * d];
        for (dst, (&c_tok, &p_tok)) in tokens[..d]
            .iter_mut()
            .zip(self.cls_token.iter().zip(self.pos_cls.iter()))
        {
            *dst = c_tok + p_tok;
        }

        if ph == self.pos_grid && pw == self.pos_grid {
            for p in 0..n_patches {
                let dst = &mut tokens[(1 + p) * d..(2 + p) * d];
                for (c, slot) in dst.iter_mut().enumerate() {
                    let idx = c * n_patches + p;
                    *slot = patch_chw[idx] + self.pos_patch_chw[idx];
                }
            }
        } else {
            let mut pos_resized = vec![0.0f32; d * n_patches];
            bicubic_resize_2d_f32(
                &self.pos_patch_chw,
                d,
                self.pos_grid,
                self.pos_grid,
                ph,
                pw,
                &mut pos_resized,
            );
            for p in 0..n_patches {
                let dst = &mut tokens[(1 + p) * d..(2 + p) * d];
                for (c, slot) in dst.iter_mut().enumerate() {
                    let idx = c * n_patches + p;
                    *slot = patch_chw[idx] + pos_resized[idx];
                }
            }
        }

        // 3. 12-layer DINOv2 ViT-Small encoder (Pre-LN + LayerScale), extracting stages [2, 5, 8, 11]
        let mut norm_buf = vec![0.0f32; seq_len * d];
        let mut q = vec![0.0f32; seq_len * d];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut mid = vec![0.0f32; seq_len * self.mlp_dim];
        let mut scores = vec![0.0f32; seq_len];
        let mut xq_buf = QuantizedActivationsI8::default();

        let mut stages: Vec<Vec<f32>> = Vec::with_capacity(4);
        let mut next_stage = 0usize;

        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            // Attention sub-block: Pre-LN -> QKV -> SDPA -> OutProj -> LayerScale -> Residual
            norm_buf.copy_from_slice(&tokens);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut norm_buf[t * d..(t + 1) * d],
                    &blk.norm1_w,
                    &blk.norm1_b,
                    LN_EPS,
                );
            }
            prepare_q4_activations_i8(&norm_buf, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            blk.q_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                seq_len,
                &blk.q_b,
                &mut q,
                &mut scratch,
            );
            blk.k_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                seq_len,
                &blk.k_b,
                &mut k,
                &mut scratch,
            );
            blk.v_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                seq_len,
                &blk.v_b,
                &mut v,
                &mut scratch,
            );

            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                None,
                MhaSdpaParams {
                    q_len: seq_len,
                    kv_len: seq_len,
                    num_heads: heads,
                    num_kv_heads: heads,
                    head_dim: hd,
                    scale,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut ctx,
                &mut scores,
            );

            blk.o_w
                .linear_batch(&ctx, seq_len, &blk.o_b, &mut proj, &mut scratch);
            layer_scale_add_residual_f32(&mut tokens, &proj, &blk.ls1, seq_len);

            // MLP sub-block: Pre-LN -> fc1 -> GELU(exact) -> fc2 -> LayerScale -> Residual
            norm_buf.copy_from_slice(&tokens);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut norm_buf[t * d..(t + 1) * d],
                    &blk.norm2_w,
                    &blk.norm2_b,
                    LN_EPS,
                );
            }
            blk.fc1_w
                .linear_batch(&norm_buf, seq_len, &blk.fc1_b, &mut mid, &mut scratch);
            gelu_exact_inplace(&mut mid);
            blk.fc2_w
                .linear_batch(&mid, seq_len, &blk.fc2_b, &mut proj, &mut scratch);
            layer_scale_add_residual_f32(&mut tokens, &proj, &blk.ls2, seq_len);

            // Extract stage feature map (drop CLS token, apply backbone.layernorm, transpose to CHW)
            if next_stage < OUT_LAYER_INDICES.len() && layer_idx == OUT_LAYER_INDICES[next_stage] {
                let mut chw = vec![0.0f32; d * n_patches];
                let mut tok_buf = vec![0.0f32; d];
                for p in 0..n_patches {
                    tok_buf.copy_from_slice(&tokens[(1 + p) * d..(2 + p) * d]);
                    layer_norm_inplace(
                        &mut tok_buf,
                        &self.backbone_ln_w,
                        &self.backbone_ln_b,
                        LN_EPS,
                    );
                    for (c, &v) in tok_buf.iter().enumerate() {
                        chw[c * n_patches + p] = v;
                    }
                }
                stages.push(chw);
                next_stage += 1;
            }
        }

        // Release ViT workspaces before running multi-scale DPT neck & head
        drop((norm_buf, q, k, v, ctx, proj, mid, scores, tokens));

        // 4. DPT Neck: Reassemble + 3x3 scratch convs (producing [c0, c1, c2, c3] at 4x, 2x, 1x, 0.5x)
        let (p0, _, _) =
            self.reassemble_proj[0].forward(&stages[0], ph, pw, EpilogueAct::None, &mut scratch);
        let (r0, h0, w0) = self.reassemble_deconv0.forward(&p0, ph, pw, &mut scratch);
        let (c0, _, _) = self.neck_convs[0].forward(&r0, h0, w0, EpilogueAct::None, &mut scratch);

        let (p1, _, _) =
            self.reassemble_proj[1].forward(&stages[1], ph, pw, EpilogueAct::None, &mut scratch);
        let (r1, h1, w1) = self.reassemble_deconv1.forward(&p1, ph, pw, &mut scratch);
        let (c1, _, _) = self.neck_convs[1].forward(&r1, h1, w1, EpilogueAct::None, &mut scratch);

        let (r2, h2, w2) =
            self.reassemble_proj[2].forward(&stages[2], ph, pw, EpilogueAct::None, &mut scratch);
        let (c2, _, _) = self.neck_convs[2].forward(&r2, h2, w2, EpilogueAct::None, &mut scratch);

        let (p3, _, _) =
            self.reassemble_proj[3].forward(&stages[3], ph, pw, EpilogueAct::None, &mut scratch);
        let (r3, h3, w3) =
            self.reassemble_down3
                .forward(&p3, ph, pw, EpilogueAct::None, &mut scratch);
        let (c3, _, _) = self.neck_convs[3].forward(&r3, h3, w3, EpilogueAct::None, &mut scratch);

        drop((stages, p0, r0, p1, r1, r2, p3, r3));

        // 5. DPT Neck: 4-stage hierarchical feature fusion (deepest c3 -> c2 -> c1 -> c0 -> 8x)
        let f0 = self.fusion_layers[0].forward(c3, h3, w3, None, h2, w2, &mut scratch);
        let f1 =
            self.fusion_layers[1].forward(f0, h2, w2, Some((&c2, h2, w2)), h1, w1, &mut scratch);
        let f2 =
            self.fusion_layers[2].forward(f1, h1, w1, Some((&c1, h1, w1)), h0, w0, &mut scratch);
        let (h8, w8) = (h0 * 2, w0 * 2);
        let f3 =
            self.fusion_layers[3].forward(f2, h0, w0, Some((&c0, h0, w0)), h8, w8, &mut scratch);
        drop((c0, c1, c2));

        // 6. DPT Depth Estimation Head: conv1 -> bilinear(align_corners) to full res -> conv2+ReLU -> conv3+ReLU
        let (head1, _, _) = self
            .head_conv1
            .forward(&f3, h8, w8, EpilogueAct::None, &mut scratch);
        let head1_up = bilinear_resize_2d(
            &head1,
            self.head_conv1.out_c,
            h8,
            w8,
            height,
            width,
            ResizeMode::AlignCorners,
        );
        let (head2, _, _) =
            self.head_conv2
                .forward(&head1_up, height, width, EpilogueAct::Relu, &mut scratch);
        let (depth, _, _) =
            self.head_conv3
                .forward(&head2, height, width, EpilogueAct::Relu, &mut scratch);
        Ok(depth)
    }
}

fn read_conv_matrix(
    r: &mut BinaryReader<'_>,
    prec: ConvPrecision,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = rows.checked_mul(cols).ok_or("dpt: conv matrix overflow")?;
    match prec {
        ConvPrecision::Fp16 => r.vec_f16_as_f32(total),
        ConvPrecision::Int8 => {
            let scales = r.vec_f16_as_f32(rows)?;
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

#[inline]
fn bilinear_resize_2d(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    mode: ResizeMode,
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * out_h * out_w];
    bilinear_resize_2d_f32(src, channels, in_h, in_w, out_h, out_w, mode, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_header() {
        assert!(DepthAnythingEngine::from_bytes(b"NOPE").is_err());
        assert!(DepthAnythingEngine::from_bytes(b"DPT2\x02\x00").is_err());
        assert!(DepthAnythingEngine::from_bytes(b"DPT2\x01\x00\x03\x00").is_err());
    }
}
