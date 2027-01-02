//! Pure-Rust `#![forbid(unsafe_code)]` OpenCV YuNet (`face_detection_yunet_2023mar`) real-time
//! face detection and 5-point facial landmark engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
//!
//! Architecture (53 Conv layers, 53,104 folded parameters):
//! - Backbone: `model0` (3×3 s2 stem + DP unit + MaxPool) -> `model1..2` (DP units + MaxPool) ->
//!   `model3` (C3, stride 8) -> `model4` (C4, stride 16) -> `model5` (C5, stride 32)
//! - Neck (TFPN): `P5 = lateral_2(C5)`, `P4 = lateral_1(C4 + nearest2x(P5))`,
//!   `P3 = lateral_0(C3 + nearest2x(P4))`
//! - Heads (3 scales, strides `8, 16, 32`): per-scale decoupled depthwise-pointwise `cls`, `obj`,
//!   `bbox` (`cx, cy, exp(w), exp(h)`), and `kps` (5 facial landmarks: right eye, left eye, nose,
//!   right mouth corner, left mouth corner).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::conv::{Conv2dParams, conv2d_f32_fused};
use tensa_zoo_rt::math::{exp_fast, sigmoid};
use tensa_zoo_rt::simd::{EpilogueAct, add_slice_f32};
use tensa_zoo_rt::vision::{
    Box2d, ResizeMode, bilinear_resize_2d_f32, max_pool_2d_f32, nearest_resize_2d_f32, nms_boxes,
};

const MAGIC: &[u8; 4] = b"YNET";
const FORMAT_VERSION: u16 = 1;

/// Default maximum input edge length (`320` px) used by [`YuNetEngine::detect_rgba`] to balance
/// real-time browser latency with high detection recall.
pub const DEFAULT_MAX_SIDE: usize = 320;
/// Feature-pyramid spatial divisor required by the 5 downsampling stages (`2^5 = 32`).
pub const PAD_DIVISOR: usize = 32;
/// Multi-scale detection head strides (`P3`, `P4`, `P5`).
pub const HEAD_STRIDES: [usize; 3] = [8, 16, 32];

/// Compact `.ynet` weight precision format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YuNetPrecision {
    /// IEEE-754 FP16 convolution weights + FP32 biases (`~107 KiB`).
    Fp16 = 1,
    /// Full IEEE-754 FP32 convolution weights + FP32 biases (`~207 KiB`).
    Fp32 = 2,
}

/// Decoded face bounding box and 5 facial landmarks in original image pixel coordinates.
///
/// Landmark order matches OpenCV `FaceDetectorYN`:
/// `[right_eye, left_eye, nose_tip, right_mouth_corner, left_mouth_corner]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceDetection {
    /// Left coordinate in pixels (`>= 0`).
    pub x1: f32,
    /// Top coordinate in pixels (`>= 0`).
    pub y1: f32,
    /// Right coordinate in pixels (`<= width`).
    pub x2: f32,
    /// Bottom coordinate in pixels (`<= height`).
    pub y2: f32,
    /// Combined face confidence `sqrt(clamp(cls) * clamp(obj))` in `[0.0, 1.0]`.
    pub score: f32,
    /// Five facial landmarks `[x, y]` in pixel coordinates:
    /// `[0]` right eye, `[1]` left eye, `[2]` nose, `[3]` right mouth, `[4]` left mouth.
    pub landmarks: [[f32; 2]; 5],
}

/// Raw 12 multi-scale head output tensors matching the exact ONNX graph output layout
/// (`[rows * cols * C]` row-major spatial-last format).
#[derive(Debug, Clone)]
pub struct RawHeadOutputs {
    /// Per-scale sigmoid classification scores (`cls_8`, `cls_16`, `cls_32`), each `[H*W]`.
    pub cls: [Vec<f32>; 3],
    /// Per-scale sigmoid objectness scores (`obj_8`, `obj_16`, `obj_32`), each `[H*W]`.
    pub obj: [Vec<f32>; 3],
    /// Per-scale raw bounding-box regressions (`bbox_8`, `bbox_16`, `bbox_32`), each `[H*W*4]`.
    pub bbox: [Vec<f32>; 3],
    /// Per-scale raw 5-landmark regressions (`kps_8`, `kps_16`, `kps_32`), each `[H*W*10]`.
    pub kps: [Vec<f32>; 3],
    /// Padded input height (multiple of 32).
    pub pad_h: usize,
    /// Padded input width (multiple of 32).
    pub pad_w: usize,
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
    bias: Vec<f32>,
}

impl ConvLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YuNetPrecision,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
    ) -> Result<Self, &'static str> {
        let total = out_c
            .checked_mul(in_c / groups)
            .and_then(|v| v.checked_mul(k * k))
            .ok_or("yunet: weight size overflow")?;
        let weight = match prec {
            YuNetPrecision::Fp16 => r.vec_f16_as_f32(total)?,
            YuNetPrecision::Fp32 => r.vec_f32(total)?,
        };
        let bias = r.vec_f32(out_c)?;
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
        conv2d_f32_fused(
            input,
            &self.weight,
            Some(&self.bias),
            p,
            act,
            &mut out[..need],
            scratch,
        );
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

    fn forward_relu_into(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        self.forward_into(input, in_h, in_w, EpilogueAct::Relu, out, scratch)
    }
}

/// YuNet depthwise-pointwise unit: linear `1×1` pointwise conv followed by `3×3` depthwise conv
/// (with optional fused ReLU).
#[derive(Debug, Clone)]
struct ConvDpUnit {
    pw: ConvLayer,
    dw: ConvLayer,
}

impl ConvDpUnit {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: YuNetPrecision,
        in_c: usize,
        out_c: usize,
    ) -> Result<Self, &'static str> {
        let pw = ConvLayer::from_reader(r, prec, out_c, in_c, 1, 1, 0, 1)?;
        let dw = ConvLayer::from_reader(r, prec, out_c, out_c, 3, 1, 1, out_c)?;
        Ok(Self { pw, dw })
    }

    fn forward_relu_into(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        mid: &mut Vec<f32>,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) {
        self.pw.forward_raw_into(input, h, w, mid, scratch);
        self.dw.forward_relu_into(mid, h, w, out, scratch);
    }

    fn forward_raw_into(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        mid: &mut Vec<f32>,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) {
        self.pw.forward_raw_into(input, h, w, mid, scratch);
        self.dw.forward_raw_into(mid, h, w, out, scratch);
    }
}

#[derive(Debug, Clone)]
struct ScaleHead {
    cls: ConvDpUnit,
    obj: ConvDpUnit,
    bbox: ConvDpUnit,
    kps: ConvDpUnit,
}

impl ScaleHead {
    fn from_reader(r: &mut BinaryReader<'_>, prec: YuNetPrecision) -> Result<Self, &'static str> {
        Ok(Self {
            cls: ConvDpUnit::from_reader(r, prec, 64, 1)?,
            obj: ConvDpUnit::from_reader(r, prec, 64, 1)?,
            bbox: ConvDpUnit::from_reader(r, prec, 64, 4)?,
            kps: ConvDpUnit::from_reader(r, prec, 64, 10)?,
        })
    }
}

/// Pure-Rust OpenCV YuNet face detection and 5-landmark engine.
#[derive(Debug, Clone)]
pub struct YuNetEngine {
    precision: YuNetPrecision,
    // Backbone
    stem_conv0: ConvLayer,
    stem_dp: ConvDpUnit,
    model1: [ConvDpUnit; 2],
    model2: [ConvDpUnit; 2],
    model3: [ConvDpUnit; 2],
    model4: [ConvDpUnit; 2],
    model5: [ConvDpUnit; 2],
    // TFPN Neck (top-down P5 -> P4 -> P3)
    neck_p5: ConvDpUnit,
    neck_p4: ConvDpUnit,
    neck_p3: ConvDpUnit,
    // 3-scale detection heads (stride 8, 16, 32)
    heads: [ScaleHead; 3],
}

impl YuNetEngine {
    /// Parses a compact `YNET` v1 binary checkpoint (`yunet_2023mar_fp16.ynet`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        let magic = r.take(4)?;
        if magic != MAGIC {
            return Err("yunet: invalid magic (expected YNET)");
        }
        let version = r.u16()?;
        if version != FORMAT_VERSION {
            return Err("yunet: unsupported YNET format version");
        }
        let prec = match r.u16()? {
            1 => YuNetPrecision::Fp16,
            2 => YuNetPrecision::Fp32,
            _ => return Err("yunet: unknown weight precision"),
        };

        let stem_conv0 = ConvLayer::from_reader(&mut r, prec, 16, 3, 3, 2, 1, 1)?;
        let stem_dp = ConvDpUnit::from_reader(&mut r, prec, 16, 16)?;
        let model1 = [
            ConvDpUnit::from_reader(&mut r, prec, 16, 16)?,
            ConvDpUnit::from_reader(&mut r, prec, 16, 32)?,
        ];
        let model2 = [
            ConvDpUnit::from_reader(&mut r, prec, 32, 32)?,
            ConvDpUnit::from_reader(&mut r, prec, 32, 64)?,
        ];
        let model3 = [
            ConvDpUnit::from_reader(&mut r, prec, 64, 64)?,
            ConvDpUnit::from_reader(&mut r, prec, 64, 64)?,
        ];
        let model4 = [
            ConvDpUnit::from_reader(&mut r, prec, 64, 64)?,
            ConvDpUnit::from_reader(&mut r, prec, 64, 64)?,
        ];
        let model5 = [
            ConvDpUnit::from_reader(&mut r, prec, 64, 64)?,
            ConvDpUnit::from_reader(&mut r, prec, 64, 64)?,
        ];

        let neck_p5 = ConvDpUnit::from_reader(&mut r, prec, 64, 64)?;
        let neck_p4 = ConvDpUnit::from_reader(&mut r, prec, 64, 64)?;
        let neck_p3 = ConvDpUnit::from_reader(&mut r, prec, 64, 64)?;

        let heads = [
            ScaleHead::from_reader(&mut r, prec)?,
            ScaleHead::from_reader(&mut r, prec)?,
            ScaleHead::from_reader(&mut r, prec)?,
        ];

        if r.remaining() != 0 {
            return Err("yunet: unexpected trailing bytes in YNET file");
        }

        Ok(Self {
            precision: prec,
            stem_conv0,
            stem_dp,
            model1,
            model2,
            model3,
            model4,
            model5,
            neck_p5,
            neck_p4,
            neck_p3,
            heads,
        })
    }

    /// Returns the weight precision of this loaded checkpoint.
    #[must_use]
    pub const fn precision(&self) -> YuNetPrecision {
        self.precision
    }

    /// Runs the full YuNet backbone + TFPN + 3-scale heads on a BGR `[0..255]` CHW tensor of
    /// dimensions `[3, pad_h, pad_w]` where both `pad_h` and `pad_w` are positive multiples of 32.
    pub fn forward_bgr_chw(
        &self,
        bgr_chw: &[f32],
        pad_h: usize,
        pad_w: usize,
    ) -> Result<RawHeadOutputs, &'static str> {
        if pad_h == 0
            || pad_w == 0
            || !pad_h.is_multiple_of(PAD_DIVISOR)
            || !pad_w.is_multiple_of(PAD_DIVISOR)
        {
            return Err("yunet: pad_h and pad_w must be positive multiples of 32");
        }
        let expected = 3usize
            .checked_mul(pad_h)
            .and_then(|v| v.checked_mul(pad_w))
            .ok_or("yunet: input dimensions overflow")?;
        if bgr_chw.len() != expected {
            return Err("yunet: BGR CHW buffer length mismatch");
        }

        let mut scratch = Vec::new();
        let mut mid = Vec::new();
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();

        // Stem (model0): stride 2 -> MaxPool -> stride 4
        let (h2, w2) =
            self.stem_conv0
                .forward_relu_into(bgr_chw, pad_h, pad_w, &mut buf_a, &mut scratch);
        self.stem_dp
            .forward_relu_into(&buf_a, h2, w2, &mut mid, &mut buf_b, &mut scratch);

        let (h4, w4) = (h2 / 2, w2 / 2);
        buf_a.resize(16 * h4 * w4, 0.0);
        max_pool_2d_f32(&buf_b, 16, h2, w2, 2, 2, 2, 2, 0, 0, &mut buf_a);

        // model1 (stride 4): 16 -> 16 -> 32
        self.model1[0].forward_relu_into(&buf_a, h4, w4, &mut mid, &mut buf_b, &mut scratch);
        self.model1[1].forward_relu_into(&buf_b, h4, w4, &mut mid, &mut buf_a, &mut scratch);

        // model2 (stride 4 -> MaxPool -> stride 8): 32 -> 32 -> 64
        self.model2[0].forward_relu_into(&buf_a, h4, w4, &mut mid, &mut buf_b, &mut scratch);
        self.model2[1].forward_relu_into(&buf_b, h4, w4, &mut mid, &mut buf_a, &mut scratch);

        let (h8, w8) = (h4 / 2, w4 / 2);
        buf_b.resize(64 * h8 * w8, 0.0);
        max_pool_2d_f32(&buf_a, 64, h4, w4, 2, 2, 2, 2, 0, 0, &mut buf_b);

        // model3 (stride 8 -> C3)
        self.model3[0].forward_relu_into(&buf_b, h8, w8, &mut mid, &mut buf_a, &mut scratch);
        let mut c3 = Vec::new();
        self.model3[1].forward_relu_into(&buf_a, h8, w8, &mut mid, &mut c3, &mut scratch);

        // MaxPool -> stride 16, model4 (-> C4)
        let (h16, w16) = (h8 / 2, w8 / 2);
        buf_a.resize(64 * h16 * w16, 0.0);
        max_pool_2d_f32(&c3, 64, h8, w8, 2, 2, 2, 2, 0, 0, &mut buf_a);
        self.model4[0].forward_relu_into(&buf_a, h16, w16, &mut mid, &mut buf_b, &mut scratch);
        let mut c4 = Vec::new();
        self.model4[1].forward_relu_into(&buf_b, h16, w16, &mut mid, &mut c4, &mut scratch);

        // MaxPool -> stride 32, model5 (-> C5)
        let (h32, w32) = (h16 / 2, w16 / 2);
        buf_a.resize(64 * h32 * w32, 0.0);
        max_pool_2d_f32(&c4, 64, h16, w16, 2, 2, 2, 2, 0, 0, &mut buf_a);
        self.model5[0].forward_relu_into(&buf_a, h32, w32, &mut mid, &mut buf_b, &mut scratch);
        let mut c5 = Vec::new();
        self.model5[1].forward_relu_into(&buf_b, h32, w32, &mut mid, &mut c5, &mut scratch);

        // TFPN Neck (top-down with 2x nearest upsampling + elementwise add)
        let mut p5 = Vec::new();
        self.neck_p5
            .forward_relu_into(&c5, h32, w32, &mut mid, &mut p5, &mut scratch);

        buf_a.resize(64 * h16 * w16, 0.0);
        nearest_resize_2d_f32(&p5, 64, h32, w32, h16, w16, &mut buf_a);
        add_slice_f32(&mut c4, &buf_a);
        let mut p4 = Vec::new();
        self.neck_p4
            .forward_relu_into(&c4, h16, w16, &mut mid, &mut p4, &mut scratch);

        buf_a.resize(64 * h8 * w8, 0.0);
        nearest_resize_2d_f32(&p4, 64, h16, w16, h8, w8, &mut buf_a);
        add_slice_f32(&mut c3, &buf_a);
        let mut p3 = Vec::new();
        self.neck_p3
            .forward_relu_into(&c3, h8, w8, &mut mid, &mut p3, &mut scratch);

        // 3-scale heads (stride 8 -> P3, stride 16 -> P4, stride 32 -> P5)
        let pyramid: [(&[f32], usize, usize); 3] =
            [(&p3, h8, w8), (&p4, h16, w16), (&p5, h32, w32)];
        let mut cls_out = [Vec::new(), Vec::new(), Vec::new()];
        let mut obj_out = [Vec::new(), Vec::new(), Vec::new()];
        let mut bbox_out = [Vec::new(), Vec::new(), Vec::new()];
        let mut kps_out = [Vec::new(), Vec::new(), Vec::new()];

        for (i, &(feat, gh, gw)) in pyramid.iter().enumerate() {
            let head = &self.heads[i];
            let spatial = gh * gw;

            head.cls
                .forward_raw_into(feat, gh, gw, &mut mid, &mut buf_a, &mut scratch);
            let mut cls_s = Vec::with_capacity(spatial);
            for &v in &buf_a[..spatial] {
                cls_s.push(sigmoid(v));
            }
            cls_out[i] = cls_s;

            head.obj
                .forward_raw_into(feat, gh, gw, &mut mid, &mut buf_a, &mut scratch);
            let mut obj_s = Vec::with_capacity(spatial);
            for &v in &buf_a[..spatial] {
                obj_s.push(sigmoid(v));
            }
            obj_out[i] = obj_s;

            head.bbox
                .forward_raw_into(feat, gh, gw, &mut mid, &mut buf_a, &mut scratch);
            bbox_out[i] = chw_to_hwc(&buf_a, 4, spatial);

            head.kps
                .forward_raw_into(feat, gh, gw, &mut mid, &mut buf_a, &mut scratch);
            kps_out[i] = chw_to_hwc(&buf_a, 10, spatial);
        }

        Ok(RawHeadOutputs {
            cls: cls_out,
            obj: obj_out,
            bbox: bbox_out,
            kps: kps_out,
            pad_h,
            pad_w,
        })
    }

    /// Detects faces and 5 facial landmarks on an arbitrary RGBA `u8` buffer (`width × height × 4`).
    ///
    /// Images with `max(width, height) <= 320` run at native pixel scale (zero-padded on the
    /// right/bottom to multiples of 32, matching OpenCV `FaceDetectorYN` bit-for-bit). Larger
    /// images are aspect-preservingly bilinear-resized so the longest edge equals `320` px before
    /// padding, and all boxes/landmarks are mapped back to original pixel coordinates.
    pub fn detect_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        score_thresh: f32,
        nms_thresh: f32,
    ) -> Result<Vec<FaceDetection>, &'static str> {
        self.detect_rgba_with_max_side(
            rgba,
            width,
            height,
            DEFAULT_MAX_SIDE,
            score_thresh,
            nms_thresh,
        )
    }

    /// Same as [`YuNetEngine::detect_rgba`], with configurable `max_side` (`0` disables downscaling
    /// and runs at exact native resolution padded to multiples of 32).
    pub fn detect_rgba_with_max_side(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        max_side: usize,
        score_thresh: f32,
        nms_thresh: f32,
    ) -> Result<Vec<FaceDetection>, &'static str> {
        if width == 0 || height == 0 {
            return Err("yunet: image dimensions must be positive");
        }
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(4))
            .ok_or("yunet: RGBA dimensions overflow")?;
        if rgba.len() != expected {
            return Err("yunet: RGBA buffer length mismatch");
        }

        let (bgr_chw, pad_h, pad_w, scale_x, scale_y) =
            preprocess_rgba_to_bgr_padded(rgba, width, height, max_side);
        let raw = self.forward_bgr_chw(&bgr_chw, pad_h, pad_w)?;
        Ok(decode_and_nms(
            &raw,
            score_thresh,
            nms_thresh,
            1.0 / scale_x,
            1.0 / scale_y,
            width as f32,
            height as f32,
        ))
    }
}

/// Converts a CHW buffer `[C, spatial]` into HWC `[spatial, C]` matching ONNX `Transpose(0,2,3,1)`.
#[inline]
fn chw_to_hwc(src: &[f32], channels: usize, spatial: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; channels * spatial];
    for c in 0..channels {
        let s_ch = &src[c * spatial..(c + 1) * spatial];
        for (i, &v) in s_ch.iter().enumerate() {
            dst[i * channels + c] = v;
        }
    }
    dst
}

/// Extracts RGBA `[H, W, 4]` into BGR `[0..255]` CHW, optionally downscaling via
/// [`bilinear_resize_2d_f32`] when `max_side > 0 && max(W, H) > max_side`, and zero-pads the
/// right/bottom edges to multiples of `32` (`BORDER_CONSTANT, 0`).
///
/// Returns `(padded_bgr_chw, pad_h, pad_w, scale_x, scale_y)`.
fn preprocess_rgba_to_bgr_padded(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    max_side: usize,
) -> (Vec<f32>, usize, usize, f32, f32) {
    let src_hw = src_w * src_h;
    let mut bgr_src = vec![0.0f32; 3 * src_hw];
    for i in 0..src_hw {
        let p = i * 4;
        bgr_src[i] = f32::from(rgba[p + 2]); // B
        bgr_src[src_hw + i] = f32::from(rgba[p + 1]); // G
        bgr_src[2 * src_hw + i] = f32::from(rgba[p]); // R
    }

    let (work, dst_w, dst_h, scale_x, scale_y) =
        if max_side > 0 && (src_w > max_side || src_h > max_side) {
            let scale = (max_side as f32) / (src_w.max(src_h) as f32);
            let dw = ((src_w as f32 * scale).round() as usize).clamp(1, max_side);
            let dh = ((src_h as f32 * scale).round() as usize).clamp(1, max_side);
            let mut resized = vec![0.0f32; 3 * dw * dh];
            bilinear_resize_2d_f32(
                &bgr_src,
                3,
                src_h,
                src_w,
                dh,
                dw,
                ResizeMode::HalfPixel,
                &mut resized,
            );
            (
                resized,
                dw,
                dh,
                dw as f32 / src_w as f32,
                dh as f32 / src_h as f32,
            )
        } else {
            (bgr_src, src_w, src_h, 1.0f32, 1.0f32)
        };

    let pad_w = dst_w.div_ceil(PAD_DIVISOR) * PAD_DIVISOR;
    let pad_h = dst_h.div_ceil(PAD_DIVISOR) * PAD_DIVISOR;
    if pad_w == dst_w && pad_h == dst_h {
        return (work, pad_h, pad_w, scale_x, scale_y);
    }

    let in_hw = dst_h * dst_w;
    let out_hw = pad_h * pad_w;
    let mut padded = vec![0.0f32; 3 * out_hw];
    for c in 0..3 {
        let s_ch = &work[c * in_hw..(c + 1) * in_hw];
        let d_ch = &mut padded[c * out_hw..(c + 1) * out_hw];
        for y in 0..dst_h {
            d_ch[y * pad_w..y * pad_w + dst_w].copy_from_slice(&s_ch[y * dst_w..(y + 1) * dst_w]);
        }
    }
    (padded, pad_h, pad_w, scale_x, scale_y)
}

/// Decodes OpenCV YuNet multi-scale head outputs and applies class-agnostic Greedy NMS via
/// [`tensa_zoo_rt::vision::nms_boxes`].
#[must_use]
pub fn decode_and_nms(
    raw: &RawHeadOutputs,
    score_thresh: f32,
    nms_thresh: f32,
    inv_scale_x: f32,
    inv_scale_y: f32,
    orig_w: f32,
    orig_h: f32,
) -> Vec<FaceDetection> {
    let mut candidates: Vec<FaceDetection> = Vec::new();

    for (scale_idx, &stride) in HEAD_STRIDES.iter().enumerate() {
        let rows = raw.pad_h / stride;
        let cols = raw.pad_w / stride;
        let stride_f = stride as f32;
        let cls_v = &raw.cls[scale_idx];
        let obj_v = &raw.obj[scale_idx];
        let bbox_v = &raw.bbox[scale_idx];
        let kps_v = &raw.kps[scale_idx];

        for r in 0..rows {
            let rf = r as f32;
            for c in 0..cols {
                let idx = r * cols + c;
                let cls_s = cls_v[idx].clamp(0.0, 1.0);
                let obj_s = obj_v[idx].clamp(0.0, 1.0);
                let score = (cls_s * obj_s).sqrt();
                if score < score_thresh {
                    continue;
                }

                let cf = c as f32;
                let b_off = idx * 4;
                let cx = (cf + bbox_v[b_off]) * stride_f;
                let cy = (rf + bbox_v[b_off + 1]) * stride_f;
                let bw = exp_fast(bbox_v[b_off + 2]) * stride_f;
                let bh = exp_fast(bbox_v[b_off + 3]) * stride_f;

                let x1 = ((cx - bw * 0.5) * inv_scale_x).clamp(0.0, orig_w);
                let y1 = ((cy - bh * 0.5) * inv_scale_y).clamp(0.0, orig_h);
                let x2 = ((cx + bw * 0.5) * inv_scale_x).clamp(0.0, orig_w);
                let y2 = ((cy + bh * 0.5) * inv_scale_y).clamp(0.0, orig_h);

                let k_off = idx * 10;
                let mut landmarks = [[0.0f32; 2]; 5];
                for (n, lm) in landmarks.iter_mut().enumerate() {
                    let lx =
                        ((kps_v[k_off + 2 * n] + cf) * stride_f * inv_scale_x).clamp(0.0, orig_w);
                    let ly = ((kps_v[k_off + 2 * n + 1] + rf) * stride_f * inv_scale_y)
                        .clamp(0.0, orig_h);
                    *lm = [lx, ly];
                }

                candidates.push(FaceDetection {
                    x1,
                    y1,
                    x2,
                    y2,
                    score,
                    landmarks,
                });
            }
        }
    }

    if candidates.len() <= 1 {
        return candidates;
    }

    // Carry candidate index in `Box2d::class_id` while running class-agnostic NMS.
    let boxes: Vec<Box2d> = candidates
        .iter()
        .enumerate()
        .map(|(idx, f)| Box2d {
            x1: f.x1,
            y1: f.y1,
            x2: f.x2,
            y2: f.y2,
            score: f.score,
            class_id: idx as u32,
        })
        .collect();

    nms_boxes(&boxes, nms_thresh, false)
        .into_iter()
        .filter_map(|b| candidates.get(b.class_id as usize).copied())
        .collect()
}

/// Zero-bloat JSON serializer for a slice of [`FaceDetection`]s without `serde` or `core::fmt`
/// float formatting machinery (keeps `wasm32` binary compact).
#[must_use]
pub fn detections_to_json(faces: &[FaceDetection]) -> String {
    let mut out = String::with_capacity(faces.len() * 160 + 2);
    out.push('[');
    for (idx, f) in faces.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"x1\":");
        push_fixed(&mut out, f.x1, 2);
        out.push_str(",\"y1\":");
        push_fixed(&mut out, f.y1, 2);
        out.push_str(",\"x2\":");
        push_fixed(&mut out, f.x2, 2);
        out.push_str(",\"y2\":");
        push_fixed(&mut out, f.y2, 2);
        out.push_str(",\"score\":");
        push_fixed(&mut out, f.score, 4);
        out.push_str(",\"landmarks\":[");
        for (li, lm) in f.landmarks.iter().enumerate() {
            if li > 0 {
                out.push(',');
            }
            out.push('[');
            push_fixed(&mut out, lm[0], 2);
            out.push(',');
            push_fixed(&mut out, lm[1], 2);
            out.push(']');
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

fn push_fixed(out: &mut String, val: f32, decimals: u32) {
    if !val.is_finite() {
        out.push('0');
        return;
    }
    let scale = match decimals {
        2 => 100.0f32,
        4 => 10_000.0f32,
        _ => 100.0f32,
    };
    let scale_i = scale as i64;
    let scaled = (f64::from(val) * f64::from(scale)).round() as i64;
    if scaled < 0 {
        out.push('-');
    }
    let abs_v = scaled.unsigned_abs();
    let int_part = abs_v / (scale_i as u64);
    let frac_part = abs_v % (scale_i as u64);
    push_u64(out, int_part);
    out.push('.');
    let mut div = (scale_i as u64) / 10;
    while div > 0 {
        let digit = ((frac_part / div) % 10) as u8;
        out.push((b'0' + digit) as char);
        div /= 10;
    }
}

fn push_u64(out: &mut String, mut v: u64) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut n = 0usize;
    while v > 0 {
        digits[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(digits[n] as char);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn rejects_invalid_header_and_unknown_precision() {
        assert!(YuNetEngine::from_bytes(b"NOPE").is_err());
        assert!(YuNetEngine::from_bytes(b"YNET\x02\x00\x01\x00").is_err());
        assert!(YuNetEngine::from_bytes(b"YNET\x01\x00\x09\x00").is_err());
    }

    #[test]
    fn json_serialization_formats_boxes_and_five_landmarks() {
        let dets = vec![FaceDetection {
            x1: 12.345,
            y1: 20.0,
            x2: 112.5,
            y2: 140.25,
            score: 0.8706,
            landmarks: [
                [40.1, 55.2],
                [80.3, 55.4],
                [60.0, 82.5],
                [45.6, 110.7],
                [75.8, 110.9],
            ],
        }];
        let json = detections_to_json(&dets);
        assert!(json.starts_with("[{\"x1\":12.35,\"y1\":20.00,\"x2\":112.50,\"y2\":140.25,\"score\":0.8706,\"landmarks\":[[40.10,55.20],[80.30,55.40],[60.00,82.50],[45.60,110.70],[75.80,110.90]]}]"));
    }

    #[test]
    fn preprocess_pads_non_multiple_of_32_and_scales_oversized() {
        // Small non-multiple-of-32 image: 50x40 -> pads to 64x64 with scale 1.0
        let rgba_small = vec![128u8; 50 * 40 * 4];
        let (buf, ph, pw, sx, sy) = preprocess_rgba_to_bgr_padded(&rgba_small, 50, 40, 320);
        assert_eq!((ph, pw), (64, 64));
        assert_eq!(buf.len(), 3 * 64 * 64);
        assert!((sx - 1.0).abs() < 1e-6);
        assert!((sy - 1.0).abs() < 1e-6);

        // Oversized 640x480 image -> resized to 320x240 -> padded to 320x256
        let rgba_big = vec![200u8; 640 * 480 * 4];
        let (buf2, ph2, pw2, sx2, sy2) = preprocess_rgba_to_bgr_padded(&rgba_big, 640, 480, 320);
        assert_eq!((ph2, pw2), (256, 320));
        assert_eq!(buf2.len(), 3 * 256 * 320);
        assert!((sx2 - 0.5).abs() < 1e-4);
        assert!((sy2 - 0.5).abs() < 1e-4);
    }

    #[test]
    fn onnx_parity_320x320_against_converted_ynet_checkpoint()
    -> Result<(), Box<dyn std::error::Error>> {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/yunet_2023mar_fp16.ynet");
        if !model_path.exists() {
            return Ok(());
        }
        let bytes = std::fs::read(&model_path)?;
        let engine = YuNetEngine::from_bytes(&bytes)?;
        assert_eq!(engine.precision(), YuNetPrecision::Fp16);

        // Smoke-test detection on a valid 320x320 RGBA frame
        let rgba_zero = vec![0u8; 320 * 320 * 4];
        let dets = engine.detect_rgba(&rgba_zero, 320, 320, 0.6, 0.3)?;
        assert!(dets.is_empty());

        // If an optional ORT parity fixture directory is configured, verify parity on all 12 outputs
        let Ok(parity_dir_str) = std::env::var("YUNET_PARITY_DIR") else {
            return Ok(());
        };
        let parity_dir = PathBuf::from(parity_dir_str);
        let rgba_path = parity_dir.join("test_320_rgba.bin");
        if !rgba_path.exists() {
            return Ok(());
        }
        let rgba = std::fs::read(&rgba_path)?;
        let (bgr, ph, pw, _, _) = preprocess_rgba_to_bgr_padded(&rgba, 320, 320, 320);
        let raw = engine.forward_bgr_chw(&bgr, ph, pw)?;

        let read_f32 = |name: &str| -> Result<Vec<f32>, std::io::Error> {
            let b = std::fs::read(parity_dir.join(format!("ort_320_{name}.f32")))?;
            Ok(b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        };

        let checks: [(&str, &[f32]); 12] = [
            ("cls_8", &raw.cls[0]),
            ("cls_16", &raw.cls[1]),
            ("cls_32", &raw.cls[2]),
            ("obj_8", &raw.obj[0]),
            ("obj_16", &raw.obj[1]),
            ("obj_32", &raw.obj[2]),
            ("bbox_8", &raw.bbox[0]),
            ("bbox_16", &raw.bbox[1]),
            ("bbox_32", &raw.bbox[2]),
            ("kps_8", &raw.kps[0]),
            ("kps_16", &raw.kps[1]),
            ("kps_32", &raw.kps[2]),
        ];

        let mut global_max_diff = 0.0f32;
        let mut report = String::new();
        for (name, got) in checks {
            let expected = read_f32(name)?;
            assert_eq!(got.len(), expected.len(), "length mismatch for {name}");
            let mut max_diff = 0.0f32;
            for (&a, &b) in got.iter().zip(expected.iter()) {
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            if max_diff > global_max_diff {
                global_max_diff = max_diff;
            }
            report.push_str(&format!("{name}: max_diff={max_diff:.6e}\n"));
            assert!(
                max_diff < 1e-2,
                "ORT parity failed on {name}: max_diff={max_diff}"
            );
        }

        let faces = engine.detect_rgba(&rgba, 320, 320, 0.6, 0.3)?;
        assert_eq!(
            faces.len(),
            1,
            "expected 1 face on Messi 320x320 test image"
        );
        let f = faces[0];
        assert!(
            (f.score - 0.8706).abs() < 5e-3,
            "score mismatch: got {} vs 0.8706",
            f.score
        );
        assert!((f.x1 - 129.5903).abs() < 0.2, "x1={}", f.x1);
        assert!((f.y1 - 89.9116).abs() < 0.2, "y1={}", f.y1);
        assert!((f.x2 - 152.5524).abs() < 0.2, "x2={}", f.x2);
        assert!((f.y2 - 120.4633).abs() < 0.2, "y2={}", f.y2);
        let ref_lms: [[f32; 2]; 5] = [
            [138.6709, 100.9938],
            [148.6965, 100.2957],
            [145.7901, 106.7913],
            [139.8068, 111.5904],
            [147.8215, 112.262],
        ];
        let mut max_lm_diff = 0.0f32;
        for (i, (&got, &exp)) in f.landmarks.iter().zip(ref_lms.iter()).enumerate() {
            let d = (got[0] - exp[0]).abs().max((got[1] - exp[1]).abs());
            if d > max_lm_diff {
                max_lm_diff = d;
            }
            assert!(d < 0.2, "landmark {i} mismatch: got={got:?} exp={exp:?}");
        }
        report.push_str(&format!(
            "global_max_diff={global_max_diff:.6e}\nface_score={:.6} box=[{:.4},{:.4},{:.4},{:.4}] max_lm_diff_px={max_lm_diff:.4}\n",
            f.score, f.x1, f.y1, f.x2, f.y2
        ));
        let _ = std::fs::write(parity_dir.join("rust_parity_report.txt"), report);
        assert!(global_max_diff < 1e-2, "global_max_diff={global_max_diff}");
        Ok(())
    }
}
