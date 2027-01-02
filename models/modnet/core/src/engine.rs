//! Pure-Rust `#![forbid(unsafe_code)]` MODNet portrait matting engine (MobileNetV2 backbone +
//! LRBranch + HRBranch + FusionBranch) built on `tensa-cpu-kernels` (`conv2d_f32`,
//! `depthwise_conv2d_f32`, `instance_norm_inplace`, `bilinear_resize_2d_f32`,
//! `global_avg_pool_2d_f32`, `linear_vec`, `relu_inplace`, `relu6_inplace`, `sigmoid_inplace`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::conv::{
    Conv2dParams, conv2d_1x1_prepacked_fused, conv2d_f32_fused, conv2d_winograd_3x3_prepacked,
    prepack_conv2d_1x1_weight, prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
};
use tensa_zoo_rt::norm::instance_norm_inplace;
use tensa_zoo_rt::simd::{
    EpilogueAct, add_slice_f32, linear_vec, packed_rhs_len, relu_inplace, sigmoid_inplace,
};
use tensa_zoo_rt::vision::{
    ResizeMode, bilinear_resize_2d_f32, concat_channels_f32, global_avg_pool_2d_f32,
};

const MAGIC: &[u8; 4] = b"MNET";
const FORMAT_VERSION: u16 = 1;
const IN_EPS: f32 = 1e-5;

/// Compact `.mnet` weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModnetPrecision {
    /// IEEE-754 FP16 (`~12.4 MiB`).
    Fp16 = 1,
    /// Per-channel symmetric INT8 (`~6.2 MiB`).
    Int8 = 2,
}

#[derive(Debug, Clone)]
enum PackedConvWeight {
    None,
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
    weight: Vec<f32>,
    packed: PackedConvWeight,
    bias: Vec<f32>,
}

impl ConvLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: ModnetPrecision,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
    ) -> Result<Self, &'static str> {
        let cols = (in_c / groups) * k * k;
        let weight = read_matrix(r, prec, out_c, cols)?;
        let bias = r.vec_f32(out_c)?;
        let packed = if groups == 1 && k == 1 && stride == 1 && pad == 0 {
            let mut p = vec![0.0f32; packed_rhs_len(out_c, in_c)];
            prepack_conv2d_1x1_weight(&weight, out_c, in_c, &mut p);
            PackedConvWeight::Pointwise1x1(p)
        } else if groups == 1 && k == 3 && stride == 1 && pad == 1 && in_c >= 8 && out_c >= 16 {
            let mut p = vec![0.0f32; winograd_3x3_packed_filter_len(out_c, in_c)];
            prepack_winograd_3x3_filter(&weight, out_c, in_c, &mut p);
            PackedConvWeight::Winograd3x3(p)
        } else {
            PackedConvWeight::None
        };
        Ok(Self {
            in_c,
            out_c,
            k,
            stride,
            pad,
            groups,
            weight,
            packed,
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
            groups: self.groups,
        };
        let (oh, ow) = p.out_hw();
        let need = self.out_c * oh * ow;
        out.resize(need, 0.0);
        match &self.packed {
            PackedConvWeight::Pointwise1x1(pw) => {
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
            PackedConvWeight::Winograd3x3(pw) if oh >= 4 && ow >= 4 => {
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
            _ => {
                conv2d_f32_fused(
                    input,
                    &self.weight,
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

    fn forward(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (oh, ow) = self.forward_into(input, in_h, in_w, EpilogueAct::None, &mut out, scratch);
        (out, oh, ow)
    }

    /// Runs Conv2d (with BN already pre-folded into channels `0..out_c/2`), applies InstanceNorm
    /// to channels `out_c/2..out_c`, then ReLU, reusing `out` without reallocating.
    fn forward_ibn_relu_into(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        let (oh, ow) = self.forward_into(input, in_h, in_w, EpilogueAct::None, out, scratch);
        let half = self.out_c / 2;
        let hw = oh * ow;
        let total = self.out_c * hw;
        // Channels `0..half` had BatchNorm pre-folded; channels `half..out_c` take InstanceNorm.
        instance_norm_inplace(&mut out[half * hw..total], half, hw, None, None, IN_EPS);
        relu_inplace(&mut out[..total]);
        (oh, ow)
    }

    /// Convenience allocating variant for branch tensors that persist across skip connections.
    fn forward_ibn_relu(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (oh, ow) = self.forward_ibn_relu_into(input, in_h, in_w, &mut out, scratch);
        (out, oh, ow)
    }
}

#[derive(Debug, Clone)]
struct InvertedResidual {
    expand: Option<ConvLayer>,
    dw: ConvLayer,
    project: ConvLayer,
    residual: bool,
}

impl InvertedResidual {
    #[allow(clippy::too_many_arguments)]
    fn forward_into(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        mid_a: &mut Vec<f32>,
        mid_b: &mut Vec<f32>,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        let (dh, dw) = if let Some(exp) = &self.expand {
            let (eh, ew) = exp.forward_into(input, in_h, in_w, EpilogueAct::Relu6, mid_a, scratch);
            self.dw
                .forward_into(mid_a, eh, ew, EpilogueAct::Relu6, mid_b, scratch)
        } else {
            self.dw
                .forward_into(input, in_h, in_w, EpilogueAct::Relu6, mid_b, scratch)
        };
        let (oh, ow) = self
            .project
            .forward_into(mid_b, dh, dw, EpilogueAct::None, out, scratch);
        if self.residual {
            let need = self.project.out_c * oh * ow;
            add_slice_f32(&mut out[..need], input);
        }
        (oh, ow)
    }
}

/// Pure-Rust MODNet portrait alpha-matting engine.
#[derive(Debug, Clone)]
pub struct ModnetEngine {
    precision: ModnetPrecision,
    // MobileNetV2 backbone (52 convolutions total: stem + 17 inverted residuals + head)
    stem: ConvLayer,
    blocks: Vec<InvertedResidual>,
    backbone_head: ConvLayer,
    // LRBranch SE-Block + 2 IBNorm convolutions
    se_w1: Vec<f32>, // [320, 1280]
    se_w2: Vec<f32>, // [1280, 320]
    conv_lr16x: ConvLayer,
    conv_lr8x: ConvLayer,
    // HRBranch (11 IBNorm convolutions)
    tohr_enc2x: ConvLayer,
    conv_enc2x: ConvLayer,
    tohr_enc4x: ConvLayer,
    conv_enc4x: ConvLayer,
    conv_hr4x_0: ConvLayer,
    conv_hr4x_1: ConvLayer,
    conv_hr4x_2: ConvLayer,
    conv_hr2x_0: ConvLayer,
    conv_hr2x_1: ConvLayer,
    conv_hr2x_2: ConvLayer,
    conv_hr2x_3: ConvLayer,
    // FusionBranch (3 IBNorm convolutions + 1x1 alpha head)
    conv_lr4x: ConvLayer,
    conv_f2x: ConvLayer,
    conv_f0: ConvLayer,
    conv_f1: ConvLayer,
}

/// MobileNetV2 inverted residual topology `(expand_ratio, out_c, stride, has_residual)` for blocks 0..17.
const MBV2_SPECS: [(usize, usize, usize, bool); 17] = [
    (1, 16, 1, false),
    (6, 24, 2, false),
    (6, 24, 1, true),
    (6, 32, 2, false),
    (6, 32, 1, true),
    (6, 32, 1, true),
    (6, 64, 2, false),
    (6, 64, 1, true),
    (6, 64, 1, true),
    (6, 64, 1, true),
    (6, 96, 1, false),
    (6, 96, 1, true),
    (6, 96, 1, true),
    (6, 160, 2, false),
    (6, 160, 1, true),
    (6, 160, 1, true),
    (6, 320, 1, false),
];

impl ModnetEngine {
    /// Loads a `.mnet` compact binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("mnet: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("mnet: unsupported format version");
        }
        let prec = match r.u16()? {
            1 => ModnetPrecision::Fp16,
            2 => ModnetPrecision::Int8,
            _ => return Err("mnet: unknown weight precision"),
        };

        let stem = ConvLayer::from_reader(&mut r, prec, 32, 3, 3, 2, 1, 1)?;
        let mut blocks = Vec::with_capacity(MBV2_SPECS.len());
        let mut in_c = 32usize;
        for &(t, out_c, stride, residual) in &MBV2_SPECS {
            let hidden = in_c * t;
            let expand = if t != 1 {
                Some(ConvLayer::from_reader(
                    &mut r, prec, hidden, in_c, 1, 1, 0, 1,
                )?)
            } else {
                None
            };
            let dw = ConvLayer::from_reader(&mut r, prec, hidden, hidden, 3, stride, 1, hidden)?;
            let project = ConvLayer::from_reader(&mut r, prec, out_c, hidden, 1, 1, 0, 1)?;
            blocks.push(InvertedResidual {
                expand,
                dw,
                project,
                residual,
            });
            in_c = out_c;
        }
        let backbone_head = ConvLayer::from_reader(&mut r, prec, 1280, 320, 1, 1, 0, 1)?;

        let se_w1 = read_matrix(&mut r, prec, 320, 1280)?;
        let se_w2 = read_matrix(&mut r, prec, 1280, 320)?;

        let conv_lr16x = ConvLayer::from_reader(&mut r, prec, 96, 1280, 5, 1, 2, 1)?;
        let conv_lr8x = ConvLayer::from_reader(&mut r, prec, 32, 96, 5, 1, 2, 1)?;

        let tohr_enc2x = ConvLayer::from_reader(&mut r, prec, 32, 16, 1, 1, 0, 1)?;
        let conv_enc2x = ConvLayer::from_reader(&mut r, prec, 32, 35, 3, 2, 1, 1)?;
        let tohr_enc4x = ConvLayer::from_reader(&mut r, prec, 32, 24, 1, 1, 0, 1)?;
        let conv_enc4x = ConvLayer::from_reader(&mut r, prec, 64, 64, 3, 1, 1, 1)?;
        let conv_hr4x_0 = ConvLayer::from_reader(&mut r, prec, 64, 99, 3, 1, 1, 1)?;
        let conv_hr4x_1 = ConvLayer::from_reader(&mut r, prec, 64, 64, 3, 1, 1, 1)?;
        let conv_hr4x_2 = ConvLayer::from_reader(&mut r, prec, 32, 64, 3, 1, 1, 1)?;
        let conv_hr2x_0 = ConvLayer::from_reader(&mut r, prec, 64, 64, 3, 1, 1, 1)?;
        let conv_hr2x_1 = ConvLayer::from_reader(&mut r, prec, 32, 64, 3, 1, 1, 1)?;
        let conv_hr2x_2 = ConvLayer::from_reader(&mut r, prec, 32, 32, 3, 1, 1, 1)?;
        let conv_hr2x_3 = ConvLayer::from_reader(&mut r, prec, 32, 32, 3, 1, 1, 1)?;

        let conv_lr4x = ConvLayer::from_reader(&mut r, prec, 32, 32, 5, 1, 2, 1)?;
        let conv_f2x = ConvLayer::from_reader(&mut r, prec, 32, 64, 3, 1, 1, 1)?;
        let conv_f0 = ConvLayer::from_reader(&mut r, prec, 16, 35, 3, 1, 1, 1)?;
        let conv_f1 = ConvLayer::from_reader(&mut r, prec, 1, 16, 1, 1, 0, 1)?;

        Ok(Self {
            precision: prec,
            stem,
            blocks,
            backbone_head,
            se_w1,
            se_w2,
            conv_lr16x,
            conv_lr8x,
            tohr_enc2x,
            conv_enc2x,
            tohr_enc4x,
            conv_enc4x,
            conv_hr4x_0,
            conv_hr4x_1,
            conv_hr4x_2,
            conv_hr2x_0,
            conv_hr2x_1,
            conv_hr2x_2,
            conv_hr2x_3,
            conv_lr4x,
            conv_f2x,
            conv_f0,
            conv_f1,
        })
    }

    /// Returns the loaded weight precision.
    #[must_use]
    pub const fn precision(&self) -> ModnetPrecision {
        self.precision
    }

    /// Runs portrait alpha matting on an RGBA `u8` image (`width × height × 4`), where `width`
    /// and `height` must be positive multiples of `32` (e.g. `256×256` or `384×384`).
    ///
    /// Returns a `[height * width]` matte in `[0.0, 1.0]`.
    pub fn predict_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if width == 0 || height == 0 || !width.is_multiple_of(32) || !height.is_multiple_of(32) {
            return Err("mnet: width and height must be positive multiples of 32");
        }
        let hw = width * height;
        if rgba.len() < hw * 4 {
            return Err("mnet: rgba buffer shorter than width * height * 4");
        }

        // Convert RGBA [0..255] -> CHW [-1.0..1.0]
        let mut input = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            input[i] = f32::from(rgba[i * 4]) * (2.0 / 255.0) - 1.0;
            input[hw + i] = f32::from(rgba[i * 4 + 1]) * (2.0 / 255.0) - 1.0;
            input[2 * hw + i] = f32::from(rgba[i * 4 + 2]) * (2.0 / 255.0) - 1.0;
        }
        Ok(self.forward_chw(&input, height, width))
    }

    /// Forward pass on a normalized CHW `[-1, 1]` image `[3, height, width]`.
    #[must_use]
    pub fn forward_chw(&self, input: &[f32], height: usize, width: usize) -> Vec<f32> {
        let mut scratch = Vec::new();
        // Ping-pong arena buffers eliminating ~60 per-layer heap allocations & zero-fills
        let mut ping = Vec::new();
        let mut pong = Vec::new();
        let mut mid_a = Vec::new();
        let mut mid_b = Vec::new();

        // 1. MobileNetV2 Backbone (fused ReLU6 epilogues + zero-alloc ping-pong)
        let (mut h, mut w) = self.stem.forward_into(
            input,
            height,
            width,
            EpilogueAct::Relu6,
            &mut ping,
            &mut scratch,
        );

        let mut enc2x = Vec::new();
        let mut enc4x = Vec::new();
        let (mut h2, mut w2) = (0usize, 0usize);
        let (mut h4, mut w4) = (0usize, 0usize);

        for (idx, blk) in self.blocks.iter().enumerate() {
            let (nh, nw) =
                blk.forward_into(&ping, h, w, &mut mid_a, &mut mid_b, &mut pong, &mut scratch);
            core::mem::swap(&mut ping, &mut pong);
            h = nh;
            w = nw;
            if idx == 0 {
                enc2x = ping.clone();
                h2 = h;
                w2 = w;
            } else if idx == 2 {
                enc4x = ping.clone();
                h4 = h;
                w4 = w;
            }
        }
        let mut enc32x = Vec::new();
        let (h32, w32) = self.backbone_head.forward_into(
            &ping,
            h,
            w,
            EpilogueAct::Relu6,
            &mut enc32x,
            &mut scratch,
        );

        // 2. LRBranch: SE-Block + 2 upsampling IBNorm stages
        let mut gap = vec![0.0f32; 1280];
        global_avg_pool_2d_f32(&enc32x, 1280, h32 * w32, &mut gap);
        let mut se_mid = vec![0.0f32; 320];
        let zero320 = [0.0f32; 320];
        linear_vec(&gap, 1280, &self.se_w1, 320, &zero320, &mut se_mid);
        relu_inplace(&mut se_mid);
        let mut se_gate = vec![0.0f32; 1280];
        let zero1280 = [0.0f32; 1280];
        linear_vec(&se_mid, 320, &self.se_w2, 1280, &zero1280, &mut se_gate);
        sigmoid_inplace(&mut se_gate);
        let hw32 = h32 * w32;
        for (c, &g) in se_gate.iter().enumerate() {
            for v in &mut enc32x[c * hw32..(c + 1) * hw32] {
                *v *= g;
            }
        }

        let (h16, w16) = (height / 16, width / 16);
        let (h8, w8) = (height / 8, width / 8);
        let lr16_in = bilinear_resize_2d(&enc32x, 1280, h32, w32, h16, w16);
        let (lr16, _, _) = self
            .conv_lr16x
            .forward_ibn_relu(&lr16_in, h16, w16, &mut scratch);
        let lr8_in = bilinear_resize_2d(&lr16, 96, h16, w16, h8, w8);
        let (lr8x, _, _) = self
            .conv_lr8x
            .forward_ibn_relu(&lr8_in, h8, w8, &mut scratch);

        // 3. HRBranch
        let img2x = bilinear_resize_2d(input, 3, height, width, h2, w2);
        let img4x = bilinear_resize_2d(input, 3, height, width, h4, w4);

        let (tohr2, _, _) = self
            .tohr_enc2x
            .forward_ibn_relu(&enc2x, h2, w2, &mut scratch);
        let hr2_in = concat_channels_f32(&[&img2x, &tohr2]);
        let (conv_e2, _, _) = self
            .conv_enc2x
            .forward_ibn_relu(&hr2_in, h2, w2, &mut scratch);

        let (tohr4, _, _) = self
            .tohr_enc4x
            .forward_ibn_relu(&enc4x, h4, w4, &mut scratch);
        let hr4_e_in = concat_channels_f32(&[&conv_e2, &tohr4]);
        let (conv_e4, _, _) = self
            .conv_enc4x
            .forward_ibn_relu(&hr4_e_in, h4, w4, &mut scratch);

        let lr4x_up = bilinear_resize_2d(&lr8x, 32, h8, w8, h4, w4);
        let hr4_in = concat_channels_f32(&[&conv_e4, &lr4x_up, &img4x]);
        self.conv_hr4x_0
            .forward_ibn_relu_into(&hr4_in, h4, w4, &mut ping, &mut scratch);
        self.conv_hr4x_1
            .forward_ibn_relu_into(&ping, h4, w4, &mut pong, &mut scratch);
        self.conv_hr4x_2
            .forward_ibn_relu_into(&pong, h4, w4, &mut ping, &mut scratch);

        let hr4_up = bilinear_resize_2d(&ping, 32, h4, w4, h2, w2);
        let hr2_cat = concat_channels_f32(&[&hr4_up, &tohr2]);
        self.conv_hr2x_0
            .forward_ibn_relu_into(&hr2_cat, h2, w2, &mut ping, &mut scratch);
        self.conv_hr2x_1
            .forward_ibn_relu_into(&ping, h2, w2, &mut pong, &mut scratch);
        self.conv_hr2x_2
            .forward_ibn_relu_into(&pong, h2, w2, &mut ping, &mut scratch);
        self.conv_hr2x_3
            .forward_ibn_relu_into(&ping, h2, w2, &mut pong, &mut scratch);
        let hr2 = &pong[..32 * h2 * w2];

        // 4. FusionBranch
        let (f_lr4, _, _) = self
            .conv_lr4x
            .forward_ibn_relu(&lr4x_up, h4, w4, &mut scratch);
        let f_lr2 = bilinear_resize_2d(&f_lr4, 32, h4, w4, h2, w2);
        let f2_cat = concat_channels_f32(&[&f_lr2, hr2]);
        self.conv_f2x
            .forward_ibn_relu_into(&f2_cat, h2, w2, &mut ping, &mut scratch);
        let f1_up = bilinear_resize_2d(&ping, 32, h2, w2, height, width);
        let f0_cat = concat_channels_f32(&[&f1_up, input]);
        self.conv_f0
            .forward_ibn_relu_into(&f0_cat, height, width, &mut ping, &mut scratch);
        let (mut alpha, _, _) = self.conv_f1.forward(&ping, height, width, &mut scratch);
        sigmoid_inplace(&mut alpha);
        alpha
    }
}

fn read_matrix(
    r: &mut BinaryReader<'_>,
    prec: ModnetPrecision,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = rows.checked_mul(cols).ok_or("mnet: matrix overflow")?;
    match prec {
        ModnetPrecision::Fp16 => r.vec_f16_as_f32(total),
        ModnetPrecision::Int8 => {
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
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * out_h * out_w];
    bilinear_resize_2d_f32(
        src,
        channels,
        in_h,
        in_w,
        out_h,
        out_w,
        ResizeMode::PytorchHalfPixel,
        &mut out,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_header_and_verifies_bilinear_resize() {
        assert!(ModnetEngine::from_bytes(b"NOPE").is_err());
        let src = [0.0f32, 1.0, 2.0, 3.0];
        let up = bilinear_resize_2d(&src, 1, 2, 2, 4, 4);
        assert_eq!(up.len(), 16);
        assert!((up[0] - 0.0).abs() < 1e-6);
        assert!((up[15] - 3.0).abs() < 1e-6);
    }
}
