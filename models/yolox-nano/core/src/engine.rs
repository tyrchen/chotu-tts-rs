//! Pure-Rust `#![forbid(unsafe_code)]` YOLOX-Nano 80-class COCO anchor-free object detection
//! engine (Focus 2×2 stem + depthwise-separable CSPDarknet + SPP + PAFPN + 3-scale decoupled
//! heads + anchor-free decoding + class-wise Greedy NMS) built on `tensa-cpu-kernels`.

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::conv::{
    Conv2dParams, conv2d_1x1_prepacked_fused, conv2d_f32_fused, conv2d_winograd_3x3_prepacked,
    prepack_conv2d_1x1_weight, prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
};
use tensa_zoo_rt::math::{exp_fast, sigmoid};
use tensa_zoo_rt::simd::{EpilogueAct, add_slice_f32, packed_rhs_len};
use tensa_zoo_rt::vision::{
    Box2d, concat_channels_f32, focus_2x2_f32, max_pool_2d_f32, nearest_resize_2d_f32, nms_boxes,
};

const MAGIC: &[u8; 4] = b"YLOX";
const FORMAT_VERSION: u16 = 1;

/// Fixed YOLOX-Nano square inference resolution (`416 × 416`).
pub const INPUT_SIZE: usize = 416;
/// Number of COCO object categories (`80`).
pub const NUM_CLASSES: usize = 80;
/// Detection feature-pyramid strides for the 3 decoupled heads (`52×52`, `26×26`, `13×13`).
const HEAD_STRIDES: [usize; 3] = [8, 16, 32];
/// Letterbox padding fill value (`114.0`) matching official YOLOX `preproc`.
const LETTERBOX_PAD: f32 = 114.0;

pub use crate::classes::COCO_CLASSES;

/// Compact `.yolox` weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YoloxPrecision {
    /// IEEE-754 FP16 (`~1.76 MiB`).
    Fp16 = 1,
    /// Per-channel symmetric INT8 (`~0.90 MiB`).
    Int8 = 2,
}

/// Decoded axis-aligned object detection box in original image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// Left coordinate in pixels (`>= 0`).
    pub x1: f32,
    /// Top coordinate in pixels (`>= 0`).
    pub y1: f32,
    /// Right coordinate in pixels (`<= width`).
    pub x2: f32,
    /// Bottom coordinate in pixels (`<= height`).
    pub y2: f32,
    /// Combined confidence score (`objectness * class_probability`) in `[0.0, 1.0]`.
    pub score: f32,
    /// COCO class index (`0..80`).
    pub class_id: usize,
}

impl Detection {
    /// Returns the human-readable COCO label for this detection's `class_id`.
    #[must_use]
    pub fn class_name(&self) -> &'static str {
        COCO_CLASSES
            .get(self.class_id)
            .copied()
            .unwrap_or("unknown")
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
    bias: Vec<f32>,
}

impl ConvLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YoloxPrecision,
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

    fn forward_silu(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (oh, ow) = self.forward_silu_into(input, in_h, in_w, &mut out, scratch);
        (out, oh, ow)
    }

    fn forward_raw(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (oh, ow) = self.forward_raw_into(input, in_h, in_w, &mut out, scratch);
        (out, oh, ow)
    }
}

/// Depthwise-separable convolution block (`DW 3×3 + SiLU` -> `PW 1×1 + SiLU`).
#[derive(Debug, Clone)]
struct DwConv {
    dw: ConvLayer,
    pw: ConvLayer,
}

impl DwConv {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YoloxPrecision,
        in_c: usize,
        out_c: usize,
        stride: usize,
    ) -> Result<Self, &'static str> {
        let dw = ConvLayer::from_reader(r, prec, in_c, in_c, 3, stride, 1, in_c)?;
        let pw = ConvLayer::from_reader(r, prec, out_c, in_c, 1, 1, 0, 1)?;
        Ok(Self { dw, pw })
    }

    fn forward_into(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        mid: &mut Vec<f32>,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        let (mh, mw) = self.dw.forward_silu_into(input, in_h, in_w, mid, scratch);
        self.pw.forward_silu_into(mid, mh, mw, out, scratch)
    }

    fn forward(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        mid: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (oh, ow) = self.forward_into(input, in_h, in_w, mid, &mut out, scratch);
        (out, oh, ow)
    }
}

/// YOLOX-Nano depthwise Bottleneck (`1×1 + SiLU` -> `DWConv 3×3` + optional residual).
#[derive(Debug, Clone)]
struct Bottleneck {
    conv1: ConvLayer,
    conv2: DwConv,
    shortcut: bool,
}

impl Bottleneck {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YoloxPrecision,
        channels: usize,
        shortcut: bool,
    ) -> Result<Self, &'static str> {
        let conv1 = ConvLayer::from_reader(r, prec, channels, channels, 1, 1, 0, 1)?;
        let conv2 = DwConv::from_reader(r, prec, channels, channels, 1)?;
        Ok(Self {
            conv1,
            conv2,
            shortcut,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_into(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        mid_a: &mut Vec<f32>,
        mid_b: &mut Vec<f32>,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) {
        self.conv1.forward_silu_into(input, h, w, mid_a, scratch);
        self.conv2.forward_into(mid_a, h, w, mid_b, out, scratch);
        if self.shortcut {
            let need = self.conv1.out_c * h * w;
            add_slice_f32(&mut out[..need], input);
        }
    }
}

/// Cross-Stage Partial layer (`conv1` -> `n × Bottleneck`, `conv2` skip, `Concat`, `conv3`).
#[derive(Debug, Clone)]
struct CspLayer {
    conv1: ConvLayer,
    conv2: ConvLayer,
    bottlenecks: Vec<Bottleneck>,
    conv3: ConvLayer,
}

impl CspLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YoloxPrecision,
        in_c: usize,
        out_c: usize,
        n: usize,
        shortcut: bool,
    ) -> Result<Self, &'static str> {
        let hidden = out_c / 2;
        let conv1 = ConvLayer::from_reader(r, prec, hidden, in_c, 1, 1, 0, 1)?;
        let conv2 = ConvLayer::from_reader(r, prec, hidden, in_c, 1, 1, 0, 1)?;
        let mut bottlenecks = Vec::with_capacity(n);
        for _ in 0..n {
            bottlenecks.push(Bottleneck::from_reader(r, prec, hidden, shortcut)?);
        }
        let conv3 = ConvLayer::from_reader(r, prec, out_c, out_c, 1, 1, 0, 1)?;
        Ok(Self {
            conv1,
            conv2,
            bottlenecks,
            conv3,
        })
    }

    fn forward(&self, input: &[f32], h: usize, w: usize, scratch: &mut Vec<f32>) -> Vec<f32> {
        let (mut cur, _, _) = self.conv1.forward_silu(input, h, w, scratch);
        let (skip, _, _) = self.conv2.forward_silu(input, h, w, scratch);

        let mut mid_a = Vec::new();
        let mut mid_b = Vec::new();
        let mut next = Vec::new();
        for bn in &self.bottlenecks {
            bn.forward_into(&cur, h, w, &mut mid_a, &mut mid_b, &mut next, scratch);
            core::mem::swap(&mut cur, &mut next);
        }

        let cat = concat_channels_f32(&[&cur, &skip]);
        let (out, _, _) = self.conv3.forward_silu(&cat, h, w, scratch);
        out
    }
}

/// Spatial Pyramid Pooling bottleneck (`1×1` -> parallel `MaxPool(5, 9, 13)` -> `Concat` -> `1×1`).
#[derive(Debug, Clone)]
struct SppBottleneck {
    conv1: ConvLayer,
    conv2: ConvLayer,
}

impl SppBottleneck {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YoloxPrecision,
        in_c: usize,
        out_c: usize,
    ) -> Result<Self, &'static str> {
        let hidden = in_c / 2;
        let conv1 = ConvLayer::from_reader(r, prec, hidden, in_c, 1, 1, 0, 1)?;
        let conv2 = ConvLayer::from_reader(r, prec, out_c, hidden * 4, 1, 1, 0, 1)?;
        Ok(Self { conv1, conv2 })
    }

    fn forward(&self, input: &[f32], h: usize, w: usize, scratch: &mut Vec<f32>) -> Vec<f32> {
        let (x, _, _) = self.conv1.forward_silu(input, h, w, scratch);
        let c = self.conv1.out_c;
        let len = c * h * w;
        let mut p5 = vec![0.0f32; len];
        let mut p9 = vec![0.0f32; len];
        let mut p13 = vec![0.0f32; len];
        max_pool_2d_f32(&x, c, h, w, 5, 5, 1, 1, 2, 2, &mut p5);
        max_pool_2d_f32(&x, c, h, w, 9, 9, 1, 1, 4, 4, &mut p9);
        max_pool_2d_f32(&x, c, h, w, 13, 13, 1, 1, 6, 6, &mut p13);
        let cat = concat_channels_f32(&[&x, &p5, &p9, &p13]);
        let (out, _, _) = self.conv2.forward_silu(&cat, h, w, scratch);
        out
    }
}

/// Decoupled classification / regression / objectness detection head for one FPN scale.
#[derive(Debug, Clone)]
struct ScaleHead {
    stem: ConvLayer,
    cls_conv0: DwConv,
    cls_conv1: DwConv,
    cls_pred: ConvLayer,
    reg_conv0: DwConv,
    reg_conv1: DwConv,
    reg_pred: ConvLayer,
    obj_pred: ConvLayer,
}

impl ScaleHead {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YoloxPrecision,
        in_c: usize,
    ) -> Result<Self, &'static str> {
        let stem = ConvLayer::from_reader(r, prec, 64, in_c, 1, 1, 0, 1)?;
        let cls_conv0 = DwConv::from_reader(r, prec, 64, 64, 1)?;
        let cls_conv1 = DwConv::from_reader(r, prec, 64, 64, 1)?;
        let cls_pred = ConvLayer::from_reader(r, prec, NUM_CLASSES, 64, 1, 1, 0, 1)?;
        let reg_conv0 = DwConv::from_reader(r, prec, 64, 64, 1)?;
        let reg_conv1 = DwConv::from_reader(r, prec, 64, 64, 1)?;
        let reg_pred = ConvLayer::from_reader(r, prec, 4, 64, 1, 1, 0, 1)?;
        let obj_pred = ConvLayer::from_reader(r, prec, 1, 64, 1, 1, 0, 1)?;
        Ok(Self {
            stem,
            cls_conv0,
            cls_conv1,
            cls_pred,
            reg_conv0,
            reg_conv1,
            reg_pred,
            obj_pred,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_and_decode(
        &self,
        feat: &[f32],
        gh: usize,
        gw: usize,
        stride: usize,
        conf_thresh: f32,
        inv_scale: f32,
        orig_w: f32,
        orig_h: f32,
        out_dets: &mut Vec<Detection>,
        scratch: &mut Vec<f32>,
    ) {
        let (x, _, _) = self.stem.forward_silu(feat, gh, gw, scratch);
        let mut mid = Vec::new();
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();

        // Classification branch
        self.cls_conv0
            .forward_into(&x, gh, gw, &mut mid, &mut buf_a, scratch);
        self.cls_conv1
            .forward_into(&buf_a, gh, gw, &mut mid, &mut buf_b, scratch);
        let (cls_logits, _, _) = self.cls_pred.forward_raw(&buf_b, gh, gw, scratch);

        // Regression + objectness branch
        self.reg_conv0
            .forward_into(&x, gh, gw, &mut mid, &mut buf_a, scratch);
        self.reg_conv1
            .forward_into(&buf_a, gh, gw, &mut mid, &mut buf_b, scratch);
        let (reg_raw, _, _) = self.reg_pred.forward_raw(&buf_b, gh, gw, scratch);
        let (obj_logits, _, _) = self.obj_pred.forward_raw(&buf_b, gh, gw, scratch);

        let hw = gh * gw;
        let stride_f = stride as f32;
        for gy in 0..gh {
            let row_off = gy * gw;
            for gx in 0..gw {
                let idx = row_off + gx;
                let obj = sigmoid(obj_logits[idx]);
                if obj < conf_thresh {
                    continue;
                }
                // `sigmoid` is strictly monotonic, so argmax over logits equals argmax over probs.
                let mut best_cls = 0usize;
                let mut best_logit = f32::NEG_INFINITY;
                for c in 0..NUM_CLASSES {
                    let v = cls_logits[c * hw + idx];
                    if v > best_logit {
                        best_logit = v;
                        best_cls = c;
                    }
                }
                let score = obj * sigmoid(best_logit);
                if score < conf_thresh {
                    continue;
                }

                let cx = (reg_raw[idx] + gx as f32) * stride_f;
                let cy = (reg_raw[hw + idx] + gy as f32) * stride_f;
                let bw = exp_fast(reg_raw[2 * hw + idx].clamp(-10.0, 10.0)) * stride_f;
                let bh = exp_fast(reg_raw[3 * hw + idx].clamp(-10.0, 10.0)) * stride_f;

                let x1 = ((cx - 0.5 * bw) * inv_scale).clamp(0.0, orig_w);
                let y1 = ((cy - 0.5 * bh) * inv_scale).clamp(0.0, orig_h);
                let x2 = ((cx + 0.5 * bw) * inv_scale).clamp(0.0, orig_w);
                let y2 = ((cy + 0.5 * bh) * inv_scale).clamp(0.0, orig_h);

                if x2 > x1 && y2 > y1 {
                    out_dets.push(Detection {
                        x1,
                        y1,
                        x2,
                        y2,
                        score,
                        class_id: best_cls,
                    });
                }
            }
        }
    }
}

/// Pure-Rust YOLOX-Nano 80-class COCO object detection engine.
#[derive(Debug, Clone)]
pub struct YoloxNanoEngine {
    precision: YoloxPrecision,
    // Stem + CSPDarknet backbone
    stem: ConvLayer,
    dark2_dw: DwConv,
    dark2_csp: CspLayer,
    dark3_dw: DwConv,
    dark3_csp: CspLayer,
    dark4_dw: DwConv,
    dark4_csp: CspLayer,
    dark5_dw: DwConv,
    dark5_spp: SppBottleneck,
    dark5_csp: CspLayer,
    // PAFPN neck
    lateral_conv0: ConvLayer,
    c3_p4: CspLayer,
    reduce_conv1: ConvLayer,
    c3_p3: CspLayer,
    bu_conv2: DwConv,
    c3_n3: CspLayer,
    bu_conv1: DwConv,
    c3_n4: CspLayer,
    // 3-scale decoupled heads (stride 8, 16, 32)
    heads: [ScaleHead; 3],
}

impl YoloxNanoEngine {
    /// Loads a `.yolox` compact binary checkpoint (`YLOX` v1, FP16 or per-channel INT8).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("yolox: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("yolox: unsupported format version");
        }
        let prec = match r.u16()? {
            1 => YoloxPrecision::Fp16,
            2 => YoloxPrecision::Int8,
            _ => return Err("yolox: unknown weight precision"),
        };

        // Stem + CSPDarknet backbone
        let stem = ConvLayer::from_reader(&mut r, prec, 16, 12, 3, 1, 1, 1)?;
        let dark2_dw = DwConv::from_reader(&mut r, prec, 16, 32, 2)?;
        let dark2_csp = CspLayer::from_reader(&mut r, prec, 32, 32, 1, true)?;
        let dark3_dw = DwConv::from_reader(&mut r, prec, 32, 64, 2)?;
        let dark3_csp = CspLayer::from_reader(&mut r, prec, 64, 64, 3, true)?;
        let dark4_dw = DwConv::from_reader(&mut r, prec, 64, 128, 2)?;
        let dark4_csp = CspLayer::from_reader(&mut r, prec, 128, 128, 3, true)?;
        let dark5_dw = DwConv::from_reader(&mut r, prec, 128, 256, 2)?;
        let dark5_spp = SppBottleneck::from_reader(&mut r, prec, 256, 256)?;
        let dark5_csp = CspLayer::from_reader(&mut r, prec, 256, 256, 1, false)?;

        // PAFPN neck
        let lateral_conv0 = ConvLayer::from_reader(&mut r, prec, 128, 256, 1, 1, 0, 1)?;
        let c3_p4 = CspLayer::from_reader(&mut r, prec, 256, 128, 1, false)?;
        let reduce_conv1 = ConvLayer::from_reader(&mut r, prec, 64, 128, 1, 1, 0, 1)?;
        let c3_p3 = CspLayer::from_reader(&mut r, prec, 128, 64, 1, false)?;
        let bu_conv2 = DwConv::from_reader(&mut r, prec, 64, 64, 2)?;
        let c3_n3 = CspLayer::from_reader(&mut r, prec, 128, 128, 1, false)?;
        let bu_conv1 = DwConv::from_reader(&mut r, prec, 128, 128, 2)?;
        let c3_n4 = CspLayer::from_reader(&mut r, prec, 256, 256, 1, false)?;

        // 3-scale decoupled heads (P3: 64, P4: 128, P5: 256)
        let head0 = ScaleHead::from_reader(&mut r, prec, 64)?;
        let head1 = ScaleHead::from_reader(&mut r, prec, 128)?;
        let head2 = ScaleHead::from_reader(&mut r, prec, 256)?;

        Ok(Self {
            precision: prec,
            stem,
            dark2_dw,
            dark2_csp,
            dark3_dw,
            dark3_csp,
            dark4_dw,
            dark4_csp,
            dark5_dw,
            dark5_spp,
            dark5_csp,
            lateral_conv0,
            c3_p4,
            reduce_conv1,
            c3_p3,
            bu_conv2,
            c3_n3,
            bu_conv1,
            c3_n4,
            heads: [head0, head1, head2],
        })
    }

    /// Returns the loaded weight precision.
    #[must_use]
    pub const fn precision(&self) -> YoloxPrecision {
        self.precision
    }

    /// Runs 80-class COCO object detection on an arbitrary-resolution RGBA `u8` buffer
    /// (`width × height × 4`).
    ///
    /// Performs top-left letterbox resize to `416 × 416` BGR `[0..255]` (padded with `114.0`),
    /// executes YOLOX-Nano forward + anchor-free decoding + class-wise Greedy NMS, and maps
    /// bounding boxes back to original pixel coordinates `[0..width, 0..height]`.
    pub fn detect_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        conf_thresh: f32,
        nms_thresh: f32,
    ) -> Result<Vec<Detection>, &'static str> {
        if width == 0 || height == 0 {
            return Err("yolox: width and height must be positive");
        }
        let expected = width
            .checked_mul(height)
            .and_then(|hw| hw.checked_mul(4))
            .ok_or("yolox: image dimension overflow")?;
        if rgba.len() < expected {
            return Err("yolox: rgba buffer shorter than width * height * 4");
        }
        let conf = conf_thresh.clamp(0.0, 1.0);
        let nms = nms_thresh.clamp(0.0, 1.0);

        let (input_bgr, scale) = letterbox_rgba_to_bgr416(rgba, width, height);
        Ok(self.forward_bgr_chw(
            &input_bgr,
            conf,
            nms,
            1.0 / scale,
            width as f32,
            height as f32,
        ))
    }

    /// Forward pass on a pre-formatted `[3, 416, 416]` BGR `[0..255]` CHW tensor.
    #[must_use]
    pub fn forward_bgr_chw(
        &self,
        input_bgr: &[f32],
        conf_thresh: f32,
        nms_thresh: f32,
        inv_scale: f32,
        orig_w: f32,
        orig_h: f32,
    ) -> Vec<Detection> {
        let mut scratch = Vec::new();
        let mut mid = Vec::new();

        // 1. Focus 2x2 slice: [3, 416, 416] -> [12, 208, 208]
        let mut focused = vec![0.0f32; 12 * (INPUT_SIZE / 2) * (INPUT_SIZE / 2)];
        focus_2x2_f32(input_bgr, 3, INPUT_SIZE, INPUT_SIZE, &mut focused);
        let (x, h, w) =
            self.stem
                .forward_silu(&focused, INPUT_SIZE / 2, INPUT_SIZE / 2, &mut scratch);

        // 2. CSPDarknet backbone
        let (x, h, w) = self.dark2_dw.forward(&x, h, w, &mut mid, &mut scratch);
        let x = self.dark2_csp.forward(&x, h, w, &mut scratch);

        let (x, h3, w3) = self.dark3_dw.forward(&x, h, w, &mut mid, &mut scratch);
        let c3 = self.dark3_csp.forward(&x, h3, w3, &mut scratch);

        let (x, h4, w4) = self.dark4_dw.forward(&c3, h3, w3, &mut mid, &mut scratch);
        let c4 = self.dark4_csp.forward(&x, h4, w4, &mut scratch);

        let (x, h5, w5) = self.dark5_dw.forward(&c4, h4, w4, &mut mid, &mut scratch);
        let x = self.dark5_spp.forward(&x, h5, w5, &mut scratch);
        let c5 = self.dark5_csp.forward(&x, h5, w5, &mut scratch);

        // 3. PAFPN top-down
        let (fpn_out0, _, _) = self.lateral_conv0.forward_silu(&c5, h5, w5, &mut scratch);
        let mut f_up0 = vec![0.0f32; 128 * h4 * w4];
        nearest_resize_2d_f32(&fpn_out0, 128, h5, w5, h4, w4, &mut f_up0);
        let f_cat0 = concat_channels_f32(&[&f_up0, &c4]);
        let f_out0 = self.c3_p4.forward(&f_cat0, h4, w4, &mut scratch);

        let (fpn_out1, _, _) = self
            .reduce_conv1
            .forward_silu(&f_out0, h4, w4, &mut scratch);
        let mut f_up1 = vec![0.0f32; 64 * h3 * w3];
        nearest_resize_2d_f32(&fpn_out1, 64, h4, w4, h3, w3, &mut f_up1);
        let f_cat1 = concat_channels_f32(&[&f_up1, &c3]);
        let pan_out2 = self.c3_p3.forward(&f_cat1, h3, w3, &mut scratch); // P3 (stride 8)

        // 4. PAFPN bottom-up
        let (p_down1, _, _) = self
            .bu_conv2
            .forward(&pan_out2, h3, w3, &mut mid, &mut scratch);
        let p_cat1 = concat_channels_f32(&[&p_down1, &fpn_out1]);
        let pan_out1 = self.c3_n3.forward(&p_cat1, h4, w4, &mut scratch); // P4 (stride 16)

        let (p_down0, _, _) = self
            .bu_conv1
            .forward(&pan_out1, h4, w4, &mut mid, &mut scratch);
        let p_cat0 = concat_channels_f32(&[&p_down0, &fpn_out0]);
        let pan_out0 = self.c3_n4.forward(&p_cat0, h5, w5, &mut scratch); // P5 (stride 32)

        // 5. 3-scale decoupled heads + anchor-free decode
        let mut candidates = Vec::new();
        let pyramid: [(&[f32], usize, usize); 3] = [
            (&pan_out2, h3, w3),
            (&pan_out1, h4, w4),
            (&pan_out0, h5, w5),
        ];
        for (idx, &(feat, gh, gw)) in pyramid.iter().enumerate() {
            self.heads[idx].forward_and_decode(
                feat,
                gh,
                gw,
                HEAD_STRIDES[idx],
                conf_thresh,
                inv_scale,
                orig_w,
                orig_h,
                &mut candidates,
                &mut scratch,
            );
        }

        class_wise_nms(candidates, nms_thresh)
    }
}

/// Applies class-wise Greedy Non-Maximum Suppression (NMS), returning detections sorted by
/// descending confidence score.
#[must_use]
pub fn class_wise_nms(dets: Vec<Detection>, iou_thresh: f32) -> Vec<Detection> {
    let boxes: Vec<Box2d> = dets
        .into_iter()
        .map(|d| Box2d {
            x1: d.x1,
            y1: d.y1,
            x2: d.x2,
            y2: d.y2,
            score: d.score,
            class_id: d.class_id as u32,
        })
        .collect();
    nms_boxes(&boxes, iou_thresh, true)
        .into_iter()
        .map(|b| Detection {
            x1: b.x1,
            y1: b.y1,
            x2: b.x2,
            y2: b.y2,
            score: b.score,
            class_id: b.class_id as usize,
        })
        .collect()
}

/// Letterbox-resizes an arbitrary RGBA `[H, W, 4]` image into a `[3, 416, 416]` BGR `[0..255]`
/// CHW tensor padded on the right/bottom with `114.0`, returning `(tensor, resize_scale)`.
fn letterbox_rgba_to_bgr416(rgba: &[u8], src_w: usize, src_h: usize) -> (Vec<f32>, f32) {
    let hw = INPUT_SIZE * INPUT_SIZE;
    let mut out = vec![LETTERBOX_PAD; 3 * hw];
    let scale = (INPUT_SIZE as f32 / src_w as f32).min(INPUT_SIZE as f32 / src_h as f32);
    let dst_w = ((src_w as f32 * scale) as usize).clamp(1, INPUT_SIZE);
    let dst_h = ((src_h as f32 * scale) as usize).clamp(1, INPUT_SIZE);

    if src_w == INPUT_SIZE && src_h == INPUT_SIZE {
        for i in 0..hw {
            let p = i * 4;
            out[i] = f32::from(rgba[p + 2]);
            out[hw + i] = f32::from(rgba[p + 1]);
            out[2 * hw + i] = f32::from(rgba[p]);
        }
        return (out, 1.0);
    }

    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;
    let sx_ratio = src_w as f32 / dst_w as f32;
    let sy_ratio = src_h as f32 / dst_h as f32;

    let mut x_coords = Vec::with_capacity(dst_w);
    for ox in 0..dst_w {
        let sx = ((ox as f32 + 0.5) * sx_ratio - 0.5).clamp(0.0, max_x);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        x_coords.push((x0, x1, sx - x0 as f32));
    }

    for oy in 0..dst_h {
        let sy = ((oy as f32 + 0.5) * sy_ratio - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - y0 as f32;
        let wy0 = 1.0 - wy;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let out_row = oy * INPUT_SIZE;

        for (ox, &(x0, x1, wx)) in x_coords.iter().enumerate() {
            let wx0 = 1.0 - wx;
            let p00 = (row0 + x0) * 4;
            let p01 = (row0 + x1) * 4;
            let p10 = (row1 + x0) * 4;
            let p11 = (row1 + x1) * 4;
            let dst_idx = out_row + ox;

            // Channel 0 = B (rgba + 2), Channel 1 = G (rgba + 1), Channel 2 = R (rgba + 0)
            for (ch, rgb_off) in [(0usize, 2usize), (1, 1), (2, 0)] {
                let top =
                    f32::from(rgba[p00 + rgb_off]) * wx0 + f32::from(rgba[p01 + rgb_off]) * wx;
                let bot =
                    f32::from(rgba[p10 + rgb_off]) * wx0 + f32::from(rgba[p11 + rgb_off]) * wx;
                out[ch * hw + dst_idx] = top * wy0 + bot * wy;
            }
        }
    }

    (out, scale)
}

fn read_matrix(
    r: &mut BinaryReader<'_>,
    prec: YoloxPrecision,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = rows.checked_mul(cols).ok_or("yolox: matrix overflow")?;
    match prec {
        YoloxPrecision::Fp16 => r.vec_f16_as_f32(total),
        YoloxPrecision::Int8 => {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_header_and_unknown_precision() {
        assert!(YoloxNanoEngine::from_bytes(b"NOPE").is_err());
        assert!(YoloxNanoEngine::from_bytes(b"YLOX\x02\x00\x02\x00").is_err());
        assert!(YoloxNanoEngine::from_bytes(b"YLOX\x01\x00\x09\x00").is_err());
    }

    #[test]
    fn nms_suppresses_same_class_overlap_and_preserves_other_classes() {
        let dets = vec![
            Detection {
                x1: 10.0,
                y1: 10.0,
                x2: 110.0,
                y2: 110.0,
                score: 0.90,
                class_id: 0,
            },
            // Heavy overlap with box 0, same class -> suppressed
            Detection {
                x1: 15.0,
                y1: 15.0,
                x2: 112.0,
                y2: 112.0,
                score: 0.75,
                class_id: 0,
            },
            // Identical box, different class -> preserved by class-wise NMS
            Detection {
                x1: 10.0,
                y1: 10.0,
                x2: 110.0,
                y2: 110.0,
                score: 0.80,
                class_id: 2,
            },
            // Disjoint box, same class -> preserved
            Detection {
                x1: 200.0,
                y1: 200.0,
                x2: 260.0,
                y2: 260.0,
                score: 0.60,
                class_id: 0,
            },
        ];

        let kept = class_wise_nms(dets, 0.45);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].class_id, 0);
        assert!((kept[0].score - 0.90).abs() < 1e-6);
        assert_eq!(kept[1].class_id, 2);
        assert!((kept[1].score - 0.80).abs() < 1e-6);
        assert_eq!(kept[2].class_id, 0);
        assert!((kept[2].score - 0.60).abs() < 1e-6);
    }

    #[test]
    fn focus_and_nearest_upsample_match_exact_indexing() {
        let src = [
            1.0f32, 2.0, 3.0, 4.0, // ch0: tl=1, tr=2, bl=3, br=4
            5.0, 6.0, 7.0, 8.0, // ch1
            9.0, 10.0, 11.0, 12.0, // ch2
        ];
        let mut focused = vec![0.0f32; 12];
        focus_2x2_f32(&src, 3, 2, 2, &mut focused);
        assert_eq!(
            focused,
            vec![
                1.0, 5.0, 9.0, 3.0, 7.0, 11.0, 2.0, 6.0, 10.0, 4.0, 8.0, 12.0
            ]
        );

        let mut up = vec![0.0f32; 16];
        nearest_resize_2d_f32(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, 4, 4, &mut up);
        assert_eq!(
            up,
            vec![
                1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0
            ]
        );
    }
}
