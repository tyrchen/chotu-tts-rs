//! PP-OCRv5 Mobile text detector (PP-LCNetV3 + RSE-FPN neck + DBHead + pure-Rust
//! connected-component text-box extractor with unclip expansion and reading-order sorting).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::conv::{
    Conv2dParams, ConvTranspose2dParams, conv_transpose_2d_f32, conv2d_f32_fused,
};
use tensa_zoo_rt::simd::{EpilogueAct, add_slice_f32, relu_inplace, sigmoid_inplace};
use tensa_zoo_rt::vision::{
    ResizeMode, bilinear_resize_2d_f32, concat_channels_f32, nearest_resize_2d_f32,
};

use crate::backbone::{DET_STAGE_SPECS, PplcNetV3, SeModule};
use crate::engine::{OcrPrecision, read_matrix};

const DET_LIMIT_SIDE_LEN: usize = 960;
const DET_BIN_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.55;
const DET_UNCLIP_RATIO: f32 = 1.5;
const DET_MIN_SIDE: f32 = 3.0;
const DET_MAX_CANDIDATES: usize = 1000;

/// Axis-aligned detected text bounding box in original image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextBox {
    /// Left coordinate in pixels (`>= 0`).
    pub x1: f32,
    /// Top coordinate in pixels (`>= 0`).
    pub y1: f32,
    /// Right coordinate in pixels (`<= width`).
    pub x2: f32,
    /// Bottom coordinate in pixels (`<= height`).
    pub y2: f32,
    /// Mean DBNet probability inside the box.
    pub score: f32,
}

#[derive(Debug, Clone)]
struct ProjConv {
    in_c: usize,
    out_c: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl ProjConv {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
        in_c: usize,
        out_c: usize,
    ) -> Result<Self, &'static str> {
        let w = read_matrix(r, prec, out_c, in_c)?;
        let b = r.vec_f32(out_c)?;
        Ok(Self { in_c, out_c, w, b })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, input: &[f32], h: usize, w: usize, scratch: &mut Vec<f32>) -> Vec<f32> {
        let p = Conv2dParams {
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_h: h,
            in_w: w,
            kernel_h: 1,
            kernel_w: 1,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 0,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let mut out = vec![0.0f32; self.out_c * h * w];
        conv2d_f32_fused(
            input,
            &self.w,
            Some(&self.b),
            p,
            EpilogueAct::None,
            &mut out,
            scratch,
        );
        out
    }
}

/// Residual Squeeze-and-Excitation (`y = in_conv(x); y = y + y * se(y)`).
#[derive(Debug, Clone)]
struct RseLayer {
    in_c: usize,
    out_c: usize,
    k: usize,
    in_w: Vec<f32>,
    se: SeModule,
}

impl RseLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
        in_c: usize,
        out_c: usize,
        k: usize,
    ) -> Result<Self, &'static str> {
        let in_w = read_matrix(r, prec, out_c, in_c * k * k)?;
        let se = SeModule::from_reader(r, prec, out_c, 4)?;
        Ok(Self {
            in_c,
            out_c,
            k,
            in_w,
            se,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        scratch: &mut Vec<f32>,
        se_pool: &mut Vec<f32>,
        se_mid: &mut Vec<f32>,
        se_scales: &mut Vec<f32>,
    ) -> Vec<f32> {
        let pad = self.k / 2;
        let p = Conv2dParams {
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_h: h,
            in_w: w,
            kernel_h: self.k,
            kernel_w: self.k,
            stride_h: 1,
            stride_w: 1,
            pad_h: pad,
            pad_w: pad,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let spatial = h * w;
        let mut out = vec![0.0f32; self.out_c * spatial];
        conv2d_f32_fused(
            input,
            &self.in_w,
            None,
            p,
            EpilogueAct::None,
            &mut out,
            scratch,
        );
        // Residual SE: out = out + out * s = out * (1 + s)
        self.se
            .compute_scales(&out, spatial, se_pool, se_mid, se_scales);
        for c in 0..self.out_c {
            let mult = 1.0 + se_scales[c];
            let ch = &mut out[c * spatial..(c + 1) * spatial];
            for v in ch.iter_mut() {
                *v *= mult;
            }
        }
        out
    }
}

/// Complete PP-OCRv5 Mobile text detection network.
#[derive(Debug, Clone)]
pub(crate) struct DbDetModel {
    backbone: PplcNetV3,
    proj: [ProjConv; 4],
    insert_convs: [RseLayer; 4],
    input_convs: [RseLayer; 4],
    down_w: Vec<f32>,
    down_b: Vec<f32>,
    up_w: Vec<f32>,
    up_b: Vec<f32>,
    final_w: Vec<f32>,
    final_b: Vec<f32>,
}

impl DbDetModel {
    pub(crate) fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
    ) -> Result<Self, &'static str> {
        let backbone = PplcNetV3::from_reader(r, prec, DET_STAGE_SPECS)?;
        let proj = [
            ProjConv::from_reader(r, prec, 48, 12)?,
            ProjConv::from_reader(r, prec, 96, 18)?,
            ProjConv::from_reader(r, prec, 192, 42)?,
            ProjConv::from_reader(r, prec, 384, 360)?,
        ];
        let insert_convs = [
            RseLayer::from_reader(r, prec, 12, 96, 1)?,
            RseLayer::from_reader(r, prec, 18, 96, 1)?,
            RseLayer::from_reader(r, prec, 42, 96, 1)?,
            RseLayer::from_reader(r, prec, 360, 96, 1)?,
        ];
        let input_convs = [
            RseLayer::from_reader(r, prec, 96, 24, 3)?,
            RseLayer::from_reader(r, prec, 96, 24, 3)?,
            RseLayer::from_reader(r, prec, 96, 24, 3)?,
            RseLayer::from_reader(r, prec, 96, 24, 3)?,
        ];
        let down_w = read_matrix(r, prec, 24, 96 * 9)?;
        let down_b = r.vec_f32(24)?;
        let up_w = r.vec_f32(24 * 24 * 4)?;
        let up_b = r.vec_f32(24)?;
        let final_w = r.vec_f32(24 * 4)?;
        let final_b = r.vec_f32(1)?;
        Ok(Self {
            backbone,
            proj,
            insert_convs,
            input_convs,
            down_w,
            down_b,
            up_w,
            up_b,
            final_w,
            final_b,
        })
    }

    /// Runs DBNet detection on an RGBA image and returns sorted text bounding boxes.
    pub(crate) fn detect_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<TextBox>, &'static str> {
        let (chw, rh, rw) = preprocess_det_rgba(rgba, width, height)?;
        let prob = self.forward_prob_map(&chw, rh, rw);
        Ok(extract_boxes_from_prob_map(
            &prob,
            rh,
            rw,
            width,
            height,
            DET_BIN_THRESH,
            DET_BOX_THRESH,
            DET_UNCLIP_RATIO,
        ))
    }

    /// Runs the full Det network on normalized BGR CHW `[3, rh, rw]` (`rh, rw` multiples of 32)
    /// and returns the `[rh * rw]` text probability map in `[0, 1]`.
    pub(crate) fn forward_prob_map(&self, chw: &[f32], rh: usize, rw: usize) -> Vec<f32> {
        let mut scratch = Vec::new();
        let stages = self
            .backbone
            .forward_stages(chw, rh, rw, true, &mut scratch);

        let mut se_pool = Vec::new();
        let mut se_mid = Vec::new();
        let mut se_scales = Vec::new();

        // 1. Project & insert RSE
        let mut fused: [Vec<f32>; 4] = Default::default();
        let mut dims: [(usize, usize); 4] = [(0, 0); 4];
        for i in 0..4 {
            let (ref feat, fh, fw) = stages[i];
            dims[i] = (fh, fw);
            let p = self.proj[i].forward(feat, fh, fw, &mut scratch);
            fused[i] = self.insert_convs[i].forward(
                &p,
                fh,
                fw,
                &mut scratch,
                &mut se_pool,
                &mut se_mid,
                &mut se_scales,
            );
        }
        drop(stages);

        // 2. Top-down FPN addition with 2× nearest upsampling
        let mut up_buf = Vec::new();
        for i in (0..3).rev() {
            let (sh, sw) = dims[i + 1];
            let (dh, dw) = dims[i];
            up_buf.resize(96 * dh * dw, 0.0);
            nearest_resize_2d_f32(&fused[i + 1], 96, sh, sw, dh, dw, &mut up_buf);
            add_slice_f32(&mut fused[i], &up_buf);
        }

        // 3. Output RSE per level
        let mut level_outs: [Vec<f32>; 4] = Default::default();
        for i in 0..4 {
            let (fh, fw) = dims[i];
            level_outs[i] = self.input_convs[i].forward(
                &fused[i],
                fh,
                fw,
                &mut scratch,
                &mut se_pool,
                &mut se_mid,
                &mut se_scales,
            );
        }
        drop(fused);

        // 4. Upsample to stride-4 `(h0, w0)` and concat in reverse order `[p5, p4, p3, p2]`
        let (h0, w0) = dims[0];
        let mut p3_up = vec![0.0f32; 24 * h0 * w0];
        nearest_resize_2d_f32(&level_outs[1], 24, dims[1].0, dims[1].1, h0, w0, &mut p3_up);
        let mut p4_up = vec![0.0f32; 24 * h0 * w0];
        nearest_resize_2d_f32(&level_outs[2], 24, dims[2].0, dims[2].1, h0, w0, &mut p4_up);
        let mut p5_up = vec![0.0f32; 24 * h0 * w0];
        nearest_resize_2d_f32(&level_outs[3], 24, dims[3].0, dims[3].1, h0, w0, &mut p5_up);
        let neck_out = concat_channels_f32(&[&p5_up, &p4_up, &p3_up, &level_outs[0]]);

        // 5. DBHead: Conv2d(96->24, k=3, p=1) + ReLU -> ConvTranspose2d(24->24, k=2, s=2) + ReLU
        //    -> ConvTranspose2d(24->1, k=2, s=2) + Sigmoid
        let down_p = Conv2dParams {
            in_channels: 96,
            out_channels: 24,
            in_h: h0,
            in_w: w0,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let mut h_down = vec![0.0f32; 24 * h0 * w0];
        conv2d_f32_fused(
            &neck_out,
            &self.down_w,
            Some(&self.down_b),
            down_p,
            EpilogueAct::Relu,
            &mut h_down,
            &mut scratch,
        );

        let up_p = ConvTranspose2dParams {
            in_channels: 24,
            out_channels: 24,
            in_h: h0,
            in_w: w0,
            kernel_h: 2,
            kernel_w: 2,
            stride_h: 2,
            stride_w: 2,
            pad_h: 0,
            pad_w: 0,
            output_pad_h: 0,
            output_pad_w: 0,
            groups: 1,
        };
        let (h1, w1) = up_p.out_hw();
        let mut h_up = vec![0.0f32; 24 * h1 * w1];
        conv_transpose_2d_f32(
            &h_down,
            &self.up_w,
            Some(&self.up_b),
            up_p,
            &mut h_up,
            &mut scratch,
        );
        relu_inplace(&mut h_up);

        let final_p = ConvTranspose2dParams {
            in_channels: 24,
            out_channels: 1,
            in_h: h1,
            in_w: w1,
            kernel_h: 2,
            kernel_w: 2,
            stride_h: 2,
            stride_w: 2,
            pad_h: 0,
            pad_w: 0,
            output_pad_h: 0,
            output_pad_w: 0,
            groups: 1,
        };
        let (h2, w2) = final_p.out_hw();
        let mut prob = vec![0.0f32; h2 * w2];
        conv_transpose_2d_f32(
            &h_up,
            &self.final_w,
            Some(&self.final_b),
            final_p,
            &mut prob,
            &mut scratch,
        );
        sigmoid_inplace(&mut prob);
        prob
    }
}

/// Converts RGBA `u8` pixels into a resized (multiple-of-32, max side `960`), BGR-ordered,
/// ImageNet-normalized CHW tensor matching `PPOCRV5ServerDetImageProcessor`.
pub(crate) fn preprocess_det_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
) -> Result<(Vec<f32>, usize, usize), &'static str> {
    if width == 0 || height == 0 {
        return Err("pp-ocrv5: image dimensions must be non-zero");
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("pp-ocrv5: image dimension overflow")?;
    if rgba.len() < expected {
        return Err("pp-ocrv5: RGBA buffer smaller than width * height * 4");
    }

    let max_side = width.max(height);
    let ratio = if max_side > DET_LIMIT_SIDE_LEN {
        (DET_LIMIT_SIDE_LEN as f32) / (max_side as f32)
    } else {
        1.0
    };
    let rh = ((((height as f32) * ratio) / 32.0).round() as usize * 32).max(32);
    let rw = ((((width as f32) * ratio) / 32.0).round() as usize * 32).max(32);

    // First pack RGBA -> BGR [0, 1] CHW, then bilinear resize if needed, then normalize.
    let src_hw = width * height;
    let mut bgr_src = vec![0.0f32; 3 * src_hw];
    let inv255 = 1.0 / 255.0;
    for i in 0..src_hw {
        let base = i * 4;
        bgr_src[i] = f32::from(rgba[base + 2]) * inv255;
        bgr_src[src_hw + i] = f32::from(rgba[base + 1]) * inv255;
        bgr_src[2 * src_hw + i] = f32::from(rgba[base]) * inv255;
    }

    let mut chw = if rh == height && rw == width {
        bgr_src
    } else {
        let mut dst = vec![0.0f32; 3 * rh * rw];
        bilinear_resize_2d_f32(
            &bgr_src,
            3,
            height,
            width,
            rh,
            rw,
            ResizeMode::PytorchHalfPixel,
            &mut dst,
        );
        dst
    };

    // Official Det normalization after BGR ordering:
    // ch0 (B): (x - 0.485) / 0.229, ch1 (G): (x - 0.456) / 0.224, ch2 (R): (x - 0.406) / 0.225
    let means = [0.485f32, 0.456, 0.406];
    let inv_stds = [1.0 / 0.229f32, 1.0 / 0.224, 1.0 / 0.225];
    let dst_hw = rh * rw;
    for c in 0..3 {
        let m = means[c];
        let s = inv_stds[c];
        let plane = &mut chw[c * dst_hw..(c + 1) * dst_hw];
        for v in plane.iter_mut() {
            *v = (*v - m) * s;
        }
    }

    Ok((chw, rh, rw))
}

/// Pure-Rust DBNet post-processor:
/// 1. Thresholds `prob_map` at `bin_thresh` into a binary mask.
/// 2. Extracts 4-connected components via iterative BFS.
/// 3. Computes each component's mean score, filters by `box_thresh` and minimum size.
/// 4. Applies Vatti-style rectangular unclip expansion `offset = area * unclip_ratio / perimeter`.
/// 5. Scales boxes back to `(orig_w, orig_h)` and sorts in reading order (top-to-bottom,
///    left-to-right within horizontally aligned lines).
#[allow(clippy::too_many_arguments)]
pub fn extract_boxes_from_prob_map(
    prob: &[f32],
    prob_h: usize,
    prob_w: usize,
    orig_w: usize,
    orig_h: usize,
    bin_thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
) -> Vec<TextBox> {
    if prob_h == 0 || prob_w == 0 || prob.len() < prob_h * prob_w {
        return Vec::new();
    }
    let n = prob_h * prob_w;
    let mut visited = vec![0u8; n];
    let mut queue = Vec::new();
    let mut boxes = Vec::new();

    let sx = (orig_w as f32) / (prob_w as f32);
    let sy = (orig_h as f32) / (prob_h as f32);
    let max_x_f = orig_w as f32;
    let max_y_f = orig_h as f32;

    for y0 in 0..prob_h {
        let row_off = y0 * prob_w;
        for x0 in 0..prob_w {
            let idx0 = row_off + x0;
            if visited[idx0] != 0 || prob[idx0] <= bin_thresh {
                continue;
            }
            if boxes.len() >= DET_MAX_CANDIDATES {
                break;
            }

            visited[idx0] = 1;
            queue.clear();
            queue.push((x0, y0));
            let mut head = 0usize;

            let mut min_x = x0;
            let mut max_x = x0;
            let mut min_y = y0;
            let mut max_y = y0;
            let mut count = 0usize;

            while head < queue.len() {
                let (cx, cy) = queue[head];
                head += 1;
                count += 1;
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }

                if cx > 0 {
                    let ni = cy * prob_w + (cx - 1);
                    if visited[ni] == 0 && prob[ni] > bin_thresh {
                        visited[ni] = 1;
                        queue.push((cx - 1, cy));
                    }
                }
                if cx + 1 < prob_w {
                    let ni = cy * prob_w + (cx + 1);
                    if visited[ni] == 0 && prob[ni] > bin_thresh {
                        visited[ni] = 1;
                        queue.push((cx + 1, cy));
                    }
                }
                if cy > 0 {
                    let ni = (cy - 1) * prob_w + cx;
                    if visited[ni] == 0 && prob[ni] > bin_thresh {
                        visited[ni] = 1;
                        queue.push((cx, cy - 1));
                    }
                }
                if cy + 1 < prob_h {
                    let ni = (cy + 1) * prob_w + cx;
                    if visited[ni] == 0 && prob[ni] > bin_thresh {
                        visited[ni] = 1;
                        queue.push((cx, cy + 1));
                    }
                }
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            if bw.min(bh) < DET_MIN_SIDE || count < 6 {
                continue;
            }

            // Compute mean probability inside the axis-aligned bounding rectangle
            let mut sum = 0.0f32;
            for py in min_y..=max_y {
                let r = &prob[py * prob_w + min_x..=py * prob_w + max_x];
                for &v in r {
                    sum += v;
                }
            }
            let score = sum / (bw * bh);
            if score < box_thresh {
                continue;
            }

            // Rectangular unclip expansion matching DBNet's `area * unclip_ratio / perimeter`
            let area = bw * bh;
            let perimeter = 2.0 * (bw + bh);
            let offset = (area * unclip_ratio) / perimeter.max(1e-6);

            let ex1 = ((min_x as f32) - offset).clamp(0.0, prob_w as f32);
            let ey1 = ((min_y as f32) - offset).clamp(0.0, prob_h as f32);
            let ex2 = (((max_x + 1) as f32) + offset).clamp(0.0, prob_w as f32);
            let ey2 = (((max_y + 1) as f32) + offset).clamp(0.0, prob_h as f32);
            if (ex2 - ex1).min(ey2 - ey1) < DET_MIN_SIDE + 2.0 {
                continue;
            }

            let x1 = (ex1 * sx).round().clamp(0.0, max_x_f);
            let y1 = (ey1 * sy).round().clamp(0.0, max_y_f);
            let x2 = (ex2 * sx).round().clamp(0.0, max_x_f);
            let y2 = (ey2 * sy).round().clamp(0.0, max_y_f);
            if x2 > x1 + 1.0 && y2 > y1 + 1.0 {
                boxes.push(TextBox {
                    x1,
                    y1,
                    x2,
                    y2,
                    score,
                });
            }
        }
    }

    sort_reading_order(&mut boxes);
    boxes
}

/// Sorts boxes top-to-bottom, grouping boxes that lie on the same horizontal line (vertical
/// center delta smaller than half of the shorter box height) and ordering left-to-right.
fn sort_reading_order(boxes: &mut [TextBox]) {
    boxes.sort_by(|a, b| a.y1.total_cmp(&b.y1).then_with(|| a.x1.total_cmp(&b.x1)));
    let n = boxes.len();
    for i in 0..n {
        let mut j = i;
        while j > 0 {
            let prev = boxes[j - 1];
            let curr = boxes[j];
            let prev_cy = 0.5 * (prev.y1 + prev.y2);
            let curr_cy = 0.5 * (curr.y1 + curr.y2);
            let min_h = (prev.y2 - prev.y1).min(curr.y2 - curr.y1);
            if (curr_cy - prev_cy).abs() < 0.5 * min_h && curr.x1 < prev.x1 {
                boxes.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }
}
