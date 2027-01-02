//! PP-OCRv5 Mobile text line recognizer (PP-LCNetV3 + AvgPool2d(3,2) + 2-layer SVTR neck
//! with `sdpa_mha_strided_f32` + per-channel INT8 CTC head + `ctc_greedy_decode_f32`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::conv::{Conv2dParams, conv2d_f32_fused};
use tensa_zoo_rt::norm::layer_norm_inplace;
use tensa_zoo_rt::quant::linear_q8_per_channel_batch_with_scratch;
use tensa_zoo_rt::simd::{
    EpilogueAct, add_slice_f32, ctc_greedy_decode_f32, linear_batch, silu_inplace,
};
use tensa_zoo_rt::vision::{
    ResizeMode, avg_pool_2d_f32, bilinear_resize_2d_f32, concat_channels_f32,
};

use crate::backbone::{PplcNetV3, REC_STAGE_SPECS};
use crate::engine::{OcrPrecision, read_matrix};

/// Fixed input height for PP-OCRv5 Mobile text line recognition (`48` px).
pub const REC_INPUT_HEIGHT: usize = 48;
/// Minimum padded width for PP-OCRv5 Mobile recognition (`320` px).
const REC_MIN_PAD_WIDTH: usize = 320;
/// Maximum allowed resized width (`3200` px).
const REC_MAX_WIDTH: usize = 3200;

const SVTR_HIDDEN: usize = 120;
const SVTR_HEADS: usize = 8;
const SVTR_HEAD_DIM: usize = SVTR_HIDDEN / SVTR_HEADS; // 15
const SVTR_MLP_DIM: usize = 240;
const SVTR_LN_EPS: f32 = 1e-6;

#[derive(Debug, Clone)]
struct SvtrConv {
    in_c: usize,
    out_c: usize,
    kh: usize,
    kw: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl SvtrConv {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
        in_c: usize,
        out_c: usize,
        kh: usize,
        kw: usize,
    ) -> Result<Self, &'static str> {
        let w = read_matrix(r, prec, out_c, in_c * kh * kw)?;
        let b = r.vec_f32(out_c)?;
        Ok(Self {
            in_c,
            out_c,
            kh,
            kw,
            w,
            b,
        })
    }

    fn forward_silu(&self, input: &[f32], t_len: usize, scratch: &mut Vec<f32>) -> Vec<f32> {
        let p = Conv2dParams {
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_h: 1,
            in_w: t_len,
            kernel_h: self.kh,
            kernel_w: self.kw,
            stride_h: 1,
            stride_w: 1,
            pad_h: self.kh / 2,
            pad_w: self.kw / 2,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let mut out = vec![0.0f32; self.out_c * t_len];
        conv2d_f32_fused(
            input,
            &self.w,
            Some(&self.b),
            p,
            EpilogueAct::Silu,
            &mut out,
            scratch,
        );
        out
    }
}

#[derive(Debug, Clone)]
struct SvtrBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: Vec<f32>,
    qkv_b: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl SvtrBlock {
    fn from_reader(r: &mut BinaryReader<'_>, prec: OcrPrecision) -> Result<Self, &'static str> {
        let ln1_w = r.vec_f32(SVTR_HIDDEN)?;
        let ln1_b = r.vec_f32(SVTR_HIDDEN)?;
        let qkv_w = read_matrix(r, prec, 3 * SVTR_HIDDEN, SVTR_HIDDEN)?;
        let qkv_b = r.vec_f32(3 * SVTR_HIDDEN)?;
        let proj_w = read_matrix(r, prec, SVTR_HIDDEN, SVTR_HIDDEN)?;
        let proj_b = r.vec_f32(SVTR_HIDDEN)?;
        let ln2_w = r.vec_f32(SVTR_HIDDEN)?;
        let ln2_b = r.vec_f32(SVTR_HIDDEN)?;
        let fc1_w = read_matrix(r, prec, SVTR_MLP_DIM, SVTR_HIDDEN)?;
        let fc1_b = r.vec_f32(SVTR_MLP_DIM)?;
        let fc2_w = read_matrix(r, prec, SVTR_HIDDEN, SVTR_MLP_DIM)?;
        let fc2_b = r.vec_f32(SVTR_HIDDEN)?;
        Ok(Self {
            ln1_w,
            ln1_b,
            qkv_w,
            qkv_b,
            proj_w,
            proj_b,
            ln2_w,
            ln2_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inplace(
        &self,
        seq: &mut [f32],
        t_len: usize,
        norm_buf: &mut Vec<f32>,
        qkv_buf: &mut Vec<f32>,
        q_buf: &mut Vec<f32>,
        k_buf: &mut Vec<f32>,
        v_buf: &mut Vec<f32>,
        attn_out: &mut Vec<f32>,
        proj_out: &mut Vec<f32>,
        mlp_buf: &mut Vec<f32>,
        sdpa_scratch: &mut Vec<f32>,
    ) {
        let seq_len = t_len * SVTR_HIDDEN;

        // 1. Pre-LN1 + QKV projection
        norm_buf.resize(seq_len, 0.0);
        norm_buf[..seq_len].copy_from_slice(&seq[..seq_len]);
        for t in 0..t_len {
            layer_norm_inplace(
                &mut norm_buf[t * SVTR_HIDDEN..(t + 1) * SVTR_HIDDEN],
                Some(&self.ln1_w),
                Some(&self.ln1_b),
                SVTR_LN_EPS,
            );
        }

        qkv_buf.resize(t_len * 3 * SVTR_HIDDEN, 0.0);
        linear_batch(
            &norm_buf[..seq_len],
            SVTR_HIDDEN,
            t_len,
            SVTR_HIDDEN,
            &self.qkv_w,
            3 * SVTR_HIDDEN,
            &self.qkv_b,
            qkv_buf,
            false,
        );

        // Split interleaved [T, 3 * D] -> Q[T, D], K[T, D], V[T, D]
        q_buf.resize(seq_len, 0.0);
        k_buf.resize(seq_len, 0.0);
        v_buf.resize(seq_len, 0.0);
        for t in 0..t_len {
            let row = &qkv_buf[t * 3 * SVTR_HIDDEN..(t + 1) * 3 * SVTR_HIDDEN];
            let dst = t * SVTR_HIDDEN..(t + 1) * SVTR_HIDDEN;
            q_buf[dst.clone()].copy_from_slice(&row[..SVTR_HIDDEN]);
            k_buf[dst.clone()].copy_from_slice(&row[SVTR_HIDDEN..2 * SVTR_HIDDEN]);
            v_buf[dst].copy_from_slice(&row[2 * SVTR_HIDDEN..3 * SVTR_HIDDEN]);
        }

        attn_out.resize(seq_len, 0.0);
        let p = MhaSdpaParams {
            q_len: t_len,
            kv_len: t_len,
            num_heads: SVTR_HEADS,
            num_kv_heads: SVTR_HEADS,
            head_dim: SVTR_HEAD_DIM,
            scale: 1.0 / (SVTR_HEAD_DIM as f32).sqrt(),
            causal: false,
            query_pos_offset: 0,
        };
        sdpa_mha_strided_f32(
            &q_buf[..seq_len],
            &k_buf[..seq_len],
            &v_buf[..seq_len],
            None,
            p,
            &mut attn_out[..seq_len],
            sdpa_scratch,
        );

        proj_out.resize(seq_len, 0.0);
        linear_batch(
            &attn_out[..seq_len],
            SVTR_HIDDEN,
            t_len,
            SVTR_HIDDEN,
            &self.proj_w,
            SVTR_HIDDEN,
            &self.proj_b,
            &mut proj_out[..seq_len],
            false,
        );
        add_slice_f32(&mut seq[..seq_len], &proj_out[..seq_len]);

        // 2. Pre-LN2 + SiLU MLP
        norm_buf[..seq_len].copy_from_slice(&seq[..seq_len]);
        for t in 0..t_len {
            layer_norm_inplace(
                &mut norm_buf[t * SVTR_HIDDEN..(t + 1) * SVTR_HIDDEN],
                Some(&self.ln2_w),
                Some(&self.ln2_b),
                SVTR_LN_EPS,
            );
        }
        mlp_buf.resize(t_len * SVTR_MLP_DIM, 0.0);
        linear_batch(
            &norm_buf[..seq_len],
            SVTR_HIDDEN,
            t_len,
            SVTR_HIDDEN,
            &self.fc1_w,
            SVTR_MLP_DIM,
            &self.fc1_b,
            mlp_buf,
            false,
        );
        silu_inplace(mlp_buf);
        linear_batch(
            mlp_buf,
            SVTR_MLP_DIM,
            t_len,
            SVTR_MLP_DIM,
            &self.fc2_w,
            SVTR_HIDDEN,
            &self.fc2_b,
            &mut proj_out[..seq_len],
            false,
        );
        add_slice_f32(&mut seq[..seq_len], &proj_out[..seq_len]);
    }
}

#[derive(Debug, Clone)]
enum CtcHeadWeights {
    Int8 { q: Vec<i8>, scales: Vec<f32> },
    F32(Vec<f32>),
}

/// Complete PP-OCRv5 Mobile text line recognition network.
#[derive(Debug, Clone)]
pub(crate) struct SvtrRecModel {
    backbone: PplcNetV3,
    svtr_convs: [SvtrConv; 5],
    svtr_blocks: [SvtrBlock; 2],
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    vocab_size: usize,
    ctc_w: CtcHeadWeights,
    ctc_b: Vec<f32>,
}

impl SvtrRecModel {
    pub(crate) fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
        vocab_size: usize,
    ) -> Result<Self, &'static str> {
        let backbone = PplcNetV3::from_reader(r, prec, REC_STAGE_SPECS)?;
        let svtr_convs = [
            SvtrConv::from_reader(r, prec, 480, 60, 1, 3)?,
            SvtrConv::from_reader(r, prec, 60, 120, 1, 1)?,
            SvtrConv::from_reader(r, prec, 120, 480, 1, 1)?,
            SvtrConv::from_reader(r, prec, 960, 60, 1, 3)?,
            SvtrConv::from_reader(r, prec, 60, 120, 1, 1)?,
        ];
        let svtr_blocks = [
            SvtrBlock::from_reader(r, prec)?,
            SvtrBlock::from_reader(r, prec)?,
        ];
        let norm_w = r.vec_f32(SVTR_HIDDEN)?;
        let norm_b = r.vec_f32(SVTR_HIDDEN)?;

        // Keep massive `[18385, 120]` CTC head in per-channel INT8 at runtime for hardware SDOT
        // and ~6.6 MB lower WASM memory footprint.
        let ctc_w = match prec {
            OcrPrecision::Int8 => {
                let scales = r.vec_f32(vocab_size)?;
                let raw = r.take(vocab_size * SVTR_HIDDEN)?;
                let q = raw.iter().map(|&b| b as i8).collect();
                CtcHeadWeights::Int8 { q, scales }
            }
            OcrPrecision::Fp16 => CtcHeadWeights::F32(r.vec_f16_as_f32(vocab_size * SVTR_HIDDEN)?),
        };
        let ctc_b = r.vec_f32(vocab_size)?;

        Ok(Self {
            backbone,
            svtr_convs,
            svtr_blocks,
            norm_w,
            norm_b,
            vocab_size,
            ctc_w,
            ctc_b,
        })
    }

    /// Recognizes a single cropped RGBA text line and returns `(decoded_text, avg_confidence)`.
    pub(crate) fn recognize_line_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        vocab: &[String],
    ) -> Result<(String, f32), &'static str> {
        let (chw, pad_w) = preprocess_rec_rgba(rgba, width, height)?;
        Ok(self.forward_and_decode(&chw, pad_w, vocab))
    }

    /// Recognizes an already-cropped sub-rectangle from a full RGBA frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recognize_crop_from_rgba(
        &self,
        rgba: &[u8],
        img_w: usize,
        img_h: usize,
        x1: usize,
        y1: usize,
        x2: usize,
        y2: usize,
        vocab: &[String],
    ) -> Result<(String, f32), &'static str> {
        let cx1 = x1.min(img_w);
        let cy1 = y1.min(img_h);
        let cx2 = x2.min(img_w);
        let cy2 = y2.min(img_h);
        if cx2 <= cx1 || cy2 <= cy1 {
            return Ok((String::new(), 0.0));
        }
        let cw = cx2 - cx1;
        let ch = cy2 - cy1;
        let mut crop = vec![0u8; cw * ch * 4];
        for row in 0..ch {
            let src_off = ((cy1 + row) * img_w + cx1) * 4;
            let dst_off = row * cw * 4;
            crop[dst_off..dst_off + cw * 4].copy_from_slice(&rgba[src_off..src_off + cw * 4]);
        }
        self.recognize_line_rgba(&crop, cw, ch, vocab)
    }

    fn forward_and_decode(&self, chw: &[f32], pad_w: usize, vocab: &[String]) -> (String, f32) {
        let mut scratch = Vec::new();
        let stages =
            self.backbone
                .forward_stages(chw, REC_INPUT_HEIGHT, pad_w, false, &mut scratch);
        let (ref stage5, s5_h, s5_w) = stages[3];

        // AvgPool2d kernel=(3, 2), stride=(3, 2) -> [480, 1, T]
        let oh = s5_h / 3;
        let t_len = s5_w / 2;
        if oh == 0 || t_len == 0 {
            return (String::new(), 0.0);
        }
        let mut pooled = vec![0.0f32; 480 * oh * t_len];
        avg_pool_2d_f32(stage5, 480, s5_h, s5_w, 3, 2, 3, 2, 0, 0, true, &mut pooled);
        drop(stages);

        // SVTR Neck
        let h0 = self.svtr_convs[0].forward_silu(&pooled, t_len, &mut scratch);
        let h1 = self.svtr_convs[1].forward_silu(&h0, t_len, &mut scratch);

        // Transpose [120, T] -> [T, 120]
        let mut seq = vec![0.0f32; t_len * SVTR_HIDDEN];
        for c in 0..SVTR_HIDDEN {
            let ch = &h1[c * t_len..(c + 1) * t_len];
            for t in 0..t_len {
                seq[t * SVTR_HIDDEN + c] = ch[t];
            }
        }

        let mut norm_buf = Vec::new();
        let mut qkv_buf = Vec::new();
        let mut q_buf = Vec::new();
        let mut k_buf = Vec::new();
        let mut v_buf = Vec::new();
        let mut attn_out = Vec::new();
        let mut proj_out = Vec::new();
        let mut mlp_buf = Vec::new();
        let mut sdpa_scratch = Vec::new();

        for blk in &self.svtr_blocks {
            blk.forward_inplace(
                &mut seq,
                t_len,
                &mut norm_buf,
                &mut qkv_buf,
                &mut q_buf,
                &mut k_buf,
                &mut v_buf,
                &mut attn_out,
                &mut proj_out,
                &mut mlp_buf,
                &mut sdpa_scratch,
            );
        }

        for t in 0..t_len {
            layer_norm_inplace(
                &mut seq[t * SVTR_HIDDEN..(t + 1) * SVTR_HIDDEN],
                Some(&self.norm_w),
                Some(&self.norm_b),
                SVTR_LN_EPS,
            );
        }

        // Transpose [T, 120] -> [120, T]
        let mut back_chw = vec![0.0f32; SVTR_HIDDEN * t_len];
        for t in 0..t_len {
            let row = &seq[t * SVTR_HIDDEN..(t + 1) * SVTR_HIDDEN];
            for c in 0..SVTR_HIDDEN {
                back_chw[c * t_len + t] = row[c];
            }
        }

        let h2 = self.svtr_convs[2].forward_silu(&back_chw, t_len, &mut scratch);
        let cat = concat_channels_f32(&[&pooled, &h2]);
        let h3 = self.svtr_convs[3].forward_silu(&cat, t_len, &mut scratch);
        let h4 = self.svtr_convs[4].forward_silu(&h3, t_len, &mut scratch);

        // Final [120, T] -> [T, 120]
        let mut feat_t = vec![0.0f32; t_len * SVTR_HIDDEN];
        for c in 0..SVTR_HIDDEN {
            let ch = &h4[c * t_len..(c + 1) * t_len];
            for t in 0..t_len {
                feat_t[t * SVTR_HIDDEN + c] = ch[t];
            }
        }

        // CTC projection [T, 120] -> [T, 18385]
        let mut logits = vec![0.0f32; t_len * self.vocab_size];
        match &self.ctc_w {
            CtcHeadWeights::Int8 { q, scales } => {
                linear_q8_per_channel_batch_with_scratch(
                    &feat_t,
                    SVTR_HIDDEN,
                    t_len,
                    SVTR_HIDDEN,
                    q,
                    scales,
                    self.vocab_size,
                    Some(&self.ctc_b),
                    &mut logits,
                    false,
                    &mut scratch,
                );
            }
            CtcHeadWeights::F32(w) => {
                linear_batch(
                    &feat_t,
                    SVTR_HIDDEN,
                    t_len,
                    SVTR_HIDDEN,
                    w,
                    self.vocab_size,
                    &self.ctc_b,
                    &mut logits,
                    false,
                );
            }
        }

        let (ids, conf) = ctc_greedy_decode_f32(&logits, t_len, self.vocab_size, 0);
        let mut text = String::new();
        for id in ids {
            if let Some(tok) = vocab.get(id as usize) {
                text.push_str(tok);
            }
        }
        (text, conf)
    }
}

/// Resizes an RGBA text-line crop to height `48` preserving aspect ratio, normalizes RGB to
/// `[-1.0, 1.0]`, and right-pads with `0.0` to at least `320` pixels matching
/// `PPOCRV5ServerRecImageProcessor`.
pub(crate) fn preprocess_rec_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
) -> Result<(Vec<f32>, usize), &'static str> {
    if width == 0 || height == 0 {
        return Err("pp-ocrv5: crop dimensions must be non-zero");
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("pp-ocrv5: crop dimension overflow")?;
    if rgba.len() < expected {
        return Err("pp-ocrv5: crop RGBA buffer smaller than width * height * 4");
    }

    let ratio = (width as f32) / (height as f32);
    let resized_w = ((REC_INPUT_HEIGHT as f32) * ratio)
        .ceil()
        .clamp(8.0, REC_MAX_WIDTH as f32) as usize;
    let pad_w = resized_w.max(REC_MIN_PAD_WIDTH);

    // Pack RGBA -> RGB [-1, 1] CHW
    let src_hw = width * height;
    let mut rgb_src = vec![0.0f32; 3 * src_hw];
    let scale = 2.0 / 255.0;
    for i in 0..src_hw {
        let base = i * 4;
        rgb_src[i] = f32::from(rgba[base]) * scale - 1.0;
        rgb_src[src_hw + i] = f32::from(rgba[base + 1]) * scale - 1.0;
        rgb_src[2 * src_hw + i] = f32::from(rgba[base + 2]) * scale - 1.0;
    }

    let resized = if height == REC_INPUT_HEIGHT && width == resized_w {
        rgb_src
    } else {
        let mut dst = vec![0.0f32; 3 * REC_INPUT_HEIGHT * resized_w];
        bilinear_resize_2d_f32(
            &rgb_src,
            3,
            height,
            width,
            REC_INPUT_HEIGHT,
            resized_w,
            ResizeMode::PytorchHalfPixel,
            &mut dst,
        );
        dst
    };

    if resized_w == pad_w {
        return Ok((resized, pad_w));
    }

    // Right-pad with 0.0 (equivalent to neutral gray after [-1, 1] normalization)
    let mut padded = vec![0.0f32; 3 * REC_INPUT_HEIGHT * pad_w];
    let src_plane = REC_INPUT_HEIGHT * resized_w;
    let dst_plane = REC_INPUT_HEIGHT * pad_w;
    for c in 0..3 {
        let s = &resized[c * src_plane..(c + 1) * src_plane];
        let d = &mut padded[c * dst_plane..(c + 1) * dst_plane];
        for y in 0..REC_INPUT_HEIGHT {
            let s_row = &s[y * resized_w..(y + 1) * resized_w];
            let d_row = &mut d[y * pad_w..y * pad_w + resized_w];
            d_row.copy_from_slice(s_row);
        }
    }
    Ok((padded, pad_w))
}
