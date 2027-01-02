//! Shared `#![forbid(unsafe_code)]` RGBA8 -> normalized CHW `f32` vision preprocessing
//! (same-size conversion and single-pass fused bilinear resize + normalization with optional
//! right/bottom letterbox/padding stride).

/// Per-channel RGBA8 -> CHW `f32` normalization parameters.
///
/// For each source byte `p ∈ [0, 255]`, output channel `c ∈ {0, 1, 2}` computes:
/// `y = (p / 255.0 - mean[c]) * inv_std[c]`
/// (algebraically fused into `p * (inv_std[c] / 255.0) - mean[c] * inv_std[c]`).
/// When `bgr` is `true`, RGBA bytes are mapped to CHW planes in `(B, G, R)` order rather than
/// `(R, G, B)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbaNorm {
    /// Per-channel mean in `[0.0, 1.0]` pixel space (in output channel order).
    pub mean: [f32; 3],
    /// Per-channel inverse standard deviation in `[0.0, 1.0]` pixel space (in output channel order).
    pub inv_std: [f32; 3],
    /// If `true`, outputs `(B, G, R)` channel order; otherwise `(R, G, B)`.
    pub bgr: bool,
}

impl RgbaNorm {
    /// Standard ImageNet RGB normalization (`mean = [0.485, 0.456, 0.406]`,
    /// `std = [0.229, 0.224, 0.225]`).
    pub const IMAGENET: Self = Self {
        mean: [0.485, 0.456, 0.406],
        inv_std: [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225],
        bgr: false,
    };

    /// ImageNet normalization applied to `(B, G, R)` channel order (used by PaddleOCR Det).
    pub const IMAGENET_BGR: Self = Self {
        mean: [0.485, 0.456, 0.406],
        inv_std: [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225],
        bgr: true,
    };

    /// OpenAI CLIP / TinyCLIP RGB normalization.
    pub const CLIP: Self = Self {
        mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        inv_std: [1.0 / 0.268_629_54, 1.0 / 0.261_302_6, 1.0 / 0.275_777_1],
        bgr: false,
    };

    /// Unit `[0.0, 1.0]` RGB scaling (`p / 255.0`).
    pub const UNIT_01: Self = Self {
        mean: [0.0, 0.0, 0.0],
        inv_std: [1.0, 1.0, 1.0],
        bgr: false,
    };

    /// Symmetric `[-1.0, 1.0]` RGB scaling (`p * (2.0 / 255.0) - 1.0`).
    pub const MINUS1_1: Self = Self {
        mean: [0.5, 0.5, 0.5],
        inv_std: [2.0, 2.0, 2.0],
        bgr: false,
    };

    /// Raw `[0.0, 255.0]` BGR channel values (used by YOLOX / OpenCV YuNet).
    pub const BGR_255: Self = Self {
        mean: [0.0, 0.0, 0.0],
        inv_std: [255.0, 255.0, 255.0],
        bgr: true,
    };

    /// Builds an [`RgbaNorm`] from `[0.0, 255.0]`-space `mean_255` and `std_255` arrays
    /// (e.g. SAM / MMPose checkpoints storing `pixel_mean = [123.675, 116.28, 103.53]`).
    #[inline]
    #[must_use]
    pub const fn from_255(mean_255: [f32; 3], std_255: [f32; 3], bgr: bool) -> Self {
        Self {
            mean: [
                mean_255[0] / 255.0,
                mean_255[1] / 255.0,
                mean_255[2] / 255.0,
            ],
            inv_std: [255.0 / std_255[0], 255.0 / std_255[1], 255.0 / std_255[2]],
            bgr,
        }
    }

    #[inline(always)]
    const fn affine(&self) -> ([f32; 3], [f32; 3], [usize; 3]) {
        let scale = [
            self.inv_std[0] / 255.0,
            self.inv_std[1] / 255.0,
            self.inv_std[2] / 255.0,
        ];
        let offset = [
            -self.mean[0] * self.inv_std[0],
            -self.mean[1] * self.inv_std[1],
            -self.mean[2] * self.inv_std[2],
        ];
        let ch_idx = if self.bgr { [2, 1, 0] } else { [0, 1, 2] };
        (scale, offset, ch_idx)
    }
}

/// Converts a same-size packed RGBA8 buffer (`[height, width, 4]`) into a normalized CHW `f32`
/// tensor (`[3, height, width]`) in `out_chw`.
#[inline]
pub fn rgba_to_chw_norm(
    rgba: &[u8],
    width: usize,
    height: usize,
    norm: &RgbaNorm,
    out_chw: &mut [f32],
) {
    if width == 0 || height == 0 {
        return;
    }
    let hw = width * height;
    if rgba.len() < hw * 4 || out_chw.len() < 3 * hw {
        return;
    }
    let (scale, offset, ch_idx) = norm.affine();
    let (p0, rest) = out_chw[..3 * hw].split_at_mut(hw);
    let (p1, p2) = rest.split_at_mut(hw);
    for (((px, d0), d1), d2) in rgba[..hw * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(p0.iter_mut())
        .zip(p1.iter_mut())
        .zip(p2.iter_mut())
    {
        *d0 = f32::from(px[ch_idx[0]]).mul_add(scale[0], offset[0]);
        *d1 = f32::from(px[ch_idx[1]]).mul_add(scale[1], offset[1]);
        *d2 = f32::from(px[ch_idx[2]]).mul_add(scale[2], offset[2]);
    }
}

#[inline]
fn build_coords(
    src_len: usize,
    dst_len: usize,
    align_corners_half_pixel: bool,
) -> Vec<(usize, usize, f32)> {
    let max_i = (src_len - 1) as f32;
    let mut coords = Vec::with_capacity(dst_len);
    for o in 0..dst_len {
        let s = if align_corners_half_pixel {
            if dst_len > 1 {
                (((o as f32) + 0.5) * (src_len as f32) / (dst_len as f32) - 0.5).clamp(0.0, max_i)
            } else {
                0.0
            }
        } else if dst_len > 1 {
            ((o as f32) * max_i / ((dst_len - 1) as f32)).clamp(0.0, max_i)
        } else {
            0.0
        };
        let i0 = s.floor() as usize;
        let i1 = (i0 + 1).min(src_len - 1);
        coords.push((i0, i1, s - (i0 as f32)));
    }
    coords
}

/// Fused single-pass RGBA8 -> bilinear resize -> normalized CHW `f32` conversion into
/// `out_chw` (`[3, dst_h, dst_w]`), eliminating intermediate full-resolution planar buffers.
///
/// - When `align_corners_half_pixel` is `true`, uses PyTorch/ONNX half-pixel coordinate mapping
///   (`align_corners = false`: `(o + 0.5) * src / dst - 0.5`, clamped to `[0, src - 1]`).
/// - When `align_corners_half_pixel` is `false`, uses `align_corners = true`
///   (`o * (src - 1) / (dst - 1)`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rgba_to_chw_bilinear_norm(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    norm: &RgbaNorm,
    align_corners_half_pixel: bool,
    out_chw: &mut [f32],
) {
    rgba_to_chw_bilinear_norm_strided(
        rgba,
        src_w,
        src_h,
        dst_w,
        dst_h,
        dst_w,
        dst_h,
        norm,
        align_corners_half_pixel,
        out_chw,
    );
}

/// Fused single-pass RGBA8 -> bilinear resize -> normalized CHW `f32` written into the top-left
/// `[3, dst_h, dst_w]` sub-rectangle of an already-initialized `[3, out_h, out_w]` buffer
/// (ideal for right/bottom letterbox or multiple-of-32 padding without intermediate allocations).
///
/// Pixels outside `0..dst_h × 0..dst_w` in `out_chw` are left untouched so callers can pre-fill
/// `out_chw` with `0.0` or a letterbox constant (e.g. `114.0`).
#[allow(clippy::too_many_arguments)]
pub fn rgba_to_chw_bilinear_norm_strided(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    out_w: usize,
    out_h: usize,
    norm: &RgbaNorm,
    align_corners_half_pixel: bool,
    out_chw: &mut [f32],
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || out_w < dst_w || out_h < dst_h {
        return;
    }
    let src_hw = src_w * src_h;
    let out_hw = out_w * out_h;
    if rgba.len() < src_hw * 4 || out_chw.len() < 3 * out_hw {
        return;
    }

    if src_w == dst_w && src_h == dst_h && out_w == dst_w && out_h == dst_h {
        rgba_to_chw_norm(rgba, src_w, src_h, norm, out_chw);
        return;
    }

    let (scale, offset, ch_idx) = norm.affine();
    let (p0, rest) = out_chw[..3 * out_hw].split_at_mut(out_hw);
    let (p1, p2) = rest.split_at_mut(out_hw);

    if src_w == dst_w && src_h == dst_h {
        for y in 0..dst_h {
            let src_row = &rgba[y * src_w * 4..(y + 1) * src_w * 4];
            let d0_row = &mut p0[y * out_w..y * out_w + dst_w];
            let d1_row = &mut p1[y * out_w..y * out_w + dst_w];
            let d2_row = &mut p2[y * out_w..y * out_w + dst_w];
            for (((px, d0), d1), d2) in src_row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(d0_row.iter_mut())
                .zip(d1_row.iter_mut())
                .zip(d2_row.iter_mut())
            {
                *d0 = f32::from(px[ch_idx[0]]).mul_add(scale[0], offset[0]);
                *d1 = f32::from(px[ch_idx[1]]).mul_add(scale[1], offset[1]);
                *d2 = f32::from(px[ch_idx[2]]).mul_add(scale[2], offset[2]);
            }
        }
        return;
    }

    let x_coords = build_coords(src_w, dst_w, align_corners_half_pixel);
    let y_coords = build_coords(src_h, dst_h, align_corners_half_pixel);
    let (c0, c1, c2) = (ch_idx[0], ch_idx[1], ch_idx[2]);
    let (s0, s1, s2) = (scale[0], scale[1], scale[2]);
    let (b0, b1, b2) = (offset[0], offset[1], offset[2]);

    for (oy, &(y0, y1, wy)) in y_coords.iter().enumerate() {
        let wy0 = 1.0 - wy;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let out_row = oy * out_w;
        let d0_row = &mut p0[out_row..out_row + dst_w];
        let d1_row = &mut p1[out_row..out_row + dst_w];
        let d2_row = &mut p2[out_row..out_row + dst_w];

        for ((((x0, x1, wx), d0), d1), d2) in x_coords
            .iter()
            .copied()
            .zip(d0_row.iter_mut())
            .zip(d1_row.iter_mut())
            .zip(d2_row.iter_mut())
        {
            let p00 = (row0 + x0) * 4;
            let p01 = (row0 + x1) * 4;
            let p10 = (row1 + x0) * 4;
            let p11 = (row1 + x1) * 4;

            let a00 = f32::from(rgba[p00 + c0]);
            let a01 = f32::from(rgba[p01 + c0]);
            let a10 = f32::from(rgba[p10 + c0]);
            let a11 = f32::from(rgba[p11 + c0]);
            let top0 = a00 + (a01 - a00) * wx;
            let bot0 = a10 + (a11 - a10) * wx;
            *d0 = (top0 * wy0 + bot0 * wy).mul_add(s0, b0);

            let g00 = f32::from(rgba[p00 + c1]);
            let g01 = f32::from(rgba[p01 + c1]);
            let g10 = f32::from(rgba[p10 + c1]);
            let g11 = f32::from(rgba[p11 + c1]);
            let top1 = g00 + (g01 - g00) * wx;
            let bot1 = g10 + (g11 - g10) * wx;
            *d1 = (top1 * wy0 + bot1 * wy).mul_add(s1, b1);

            let r00 = f32::from(rgba[p00 + c2]);
            let r01 = f32::from(rgba[p01 + c2]);
            let r10 = f32::from(rgba[p10 + c2]);
            let r11 = f32::from(rgba[p11 + c2]);
            let top2 = r00 + (r01 - r00) * wx;
            let bot2 = r10 + (r11 - r10) * wx;
            *d2 = (top2 * wy0 + bot2 * wy).mul_add(s2, b2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::{ResizeMode, bilinear_resize_2d_f32};

    #[test]
    fn same_size_presets_match_formulas() {
        let rgba: [u8; 8] = [0, 128, 255, 200, 64, 192, 32, 255];
        let mut out = [0.0f32; 6];

        rgba_to_chw_norm(&rgba, 2, 1, &RgbaNorm::UNIT_01, &mut out);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[2] - 128.0 / 255.0).abs() < 1e-6);
        assert!((out[4] - 1.0).abs() < 1e-6);

        rgba_to_chw_norm(&rgba, 2, 1, &RgbaNorm::MINUS1_1, &mut out);
        assert!((out[0] - (-1.0)).abs() < 1e-6);
        assert!((out[4] - 1.0).abs() < 1e-6);

        rgba_to_chw_norm(&rgba, 2, 1, &RgbaNorm::BGR_255, &mut out);
        assert_eq!(out[0], 255.0);
        assert_eq!(out[1], 32.0);
        assert_eq!(out[2], 128.0);
        assert_eq!(out[3], 192.0);
        assert_eq!(out[4], 0.0);
        assert_eq!(out[5], 64.0);
    }

    #[test]
    fn fused_bilinear_matches_two_pass_resize_and_norm() {
        let (sw, sh) = (9usize, 7usize);
        let (dw, dh) = (13usize, 11usize);
        let mut rgba = vec![0u8; sw * sh * 4];
        for i in 0..sw * sh {
            rgba[i * 4] = ((i * 37 + 11) % 256) as u8;
            rgba[i * 4 + 1] = ((i * 53 + 29) % 256) as u8;
            rgba[i * 4 + 2] = ((i * 71 + 43) % 256) as u8;
            rgba[i * 4 + 3] = 255;
        }

        for norm in [
            RgbaNorm::IMAGENET,
            RgbaNorm::CLIP,
            RgbaNorm::BGR_255,
            RgbaNorm::IMAGENET_BGR,
            RgbaNorm::MINUS1_1,
        ] {
            let mut fused = vec![0.0f32; 3 * dw * dh];
            rgba_to_chw_bilinear_norm(&rgba, sw, sh, dw, dh, &norm, true, &mut fused);

            // Reference: unpack -> resize -> normalize
            let mut planar = vec![0.0f32; 3 * sw * sh];
            rgba_to_chw_norm(&rgba, sw, sh, &norm, &mut planar);
            let mut reference = vec![0.0f32; 3 * dw * dh];
            bilinear_resize_2d_f32(
                &planar,
                3,
                sh,
                sw,
                dh,
                dw,
                ResizeMode::PytorchHalfPixel,
                &mut reference,
            );
            for (a, b) in fused.iter().zip(&reference) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "mismatch for norm {norm:?}: fused={a} ref={b}"
                );
            }
        }
    }

    #[test]
    fn strided_letterbox_preserves_padding_region() {
        let rgba = [10u8, 20, 30, 255, 40, 50, 60, 255];
        let mut out = vec![114.0f32; 3 * 4 * 4];
        rgba_to_chw_bilinear_norm_strided(
            &rgba,
            2,
            1,
            2,
            1,
            4,
            4,
            &RgbaNorm::BGR_255,
            true,
            &mut out,
        );
        assert_eq!(out[0], 30.0);
        assert_eq!(out[1], 60.0);
        assert_eq!(out[2], 114.0);
        assert_eq!(out[4], 114.0);
        assert_eq!(out[16], 20.0);
        assert_eq!(out[32], 10.0);
    }
}
