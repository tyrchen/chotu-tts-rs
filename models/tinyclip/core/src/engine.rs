//! Pure-Rust `#![forbid(unsafe_code)]` dual-encoder vision-language engine for
//! `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` built directly on `tensa-zoo-rt` /
//! `tensa-cpu-kernels` (`conv2d_f32`, `bilinear_resize_2d_f32`, `prepare_q4_activations_i8`,
//! `linear_q4_group_batch_prequant`, `sdpa_mha_strided_f32`, `layer_norm_inplace`,
//! `gelu_exact_inplace`, `quick_gelu_inplace`, `l2_normalize_inplace`, `dot_f32`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::conv::{Conv2dParams, conv2d_f32};
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, dequant_row_q4_group, linear_q4_group_batch,
    linear_q4_group_batch_prequant, linear_q8_per_channel_batch_with_scratch,
    prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    add_slice_f32, dot_f32, gelu_exact_inplace, l2_normalize_inplace, layer_norm_inplace,
    quick_gelu_inplace, softmax_inplace,
};
use tensa_zoo_rt::tokenizer::ClipBpeTokenizer;
use tensa_zoo_rt::vision::{ResizeMode, bilinear_resize_2d_f32};

const MAGIC: &[u8; 4] = b"TCLP";
const FORMAT_VERSION: u16 = 1;
const PRECISION_Q4_GROUP64: u16 = 3;
const PRECISION_Q4_HYBRID: u16 = 4;
const Q4_GROUP_SIZE: usize = 64;
const LN_EPS: f32 = 1e-5;

const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_INV_STD: [f32; 3] = [1.0 / 0.268_629_54, 1.0 / 0.261_302_6, 1.0 / 0.275_777_1];

/// Feed-forward activation function used inside CLIP Transformer blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipActivation {
    /// Exact Gaussian Error Linear Unit (`gelu`, used by TinyCLIP).
    Gelu = 0,
    /// OpenAI CLIP sigmoid approximation (`x * sigmoid(1.702 * x)`).
    QuickGelu = 1,
}

#[derive(Debug, Clone)]
struct Q4Matrix {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    packed: Vec<u8>,
}

impl Q4Matrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        if !cols.is_multiple_of(2) {
            return Err("tclip: q4 cols must be even");
        }
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let scale_len = rows
            .checked_mul(groups_per_row)
            .ok_or("tclip: q4 scale overflow")?;
        let scales = r.vec_f16_as_f32(scale_len)?;
        let byte_len = rows
            .checked_mul(cols / 2)
            .ok_or("tclip: q4 byte overflow")?;
        let packed = r.take(byte_len)?.to_vec();
        Ok(Self {
            rows,
            cols,
            scales,
            packed,
        })
    }

    fn dequant_row_into(&self, row: usize, dst: &mut [f32]) {
        let groups_per_row = self.cols.div_ceil(Q4_GROUP_SIZE);
        let half_cols = self.cols / 2;
        dequant_row_q4_group(
            &self.packed[row * half_cols..(row + 1) * half_cols],
            &self.scales[row * groups_per_row..(row + 1) * groups_per_row],
            self.cols,
            Q4_GROUP_SIZE,
            dst,
        );
    }

    fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        linear_q4_group_batch(
            x,
            self.cols,
            seq_len,
            self.cols,
            &self.packed,
            &self.scales,
            Q4_GROUP_SIZE,
            self.rows,
            Some(bias),
            out,
            false,
            scratch,
        );
    }

    fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        linear_q4_group_batch_prequant(
            x,
            self.cols,
            xq,
            &self.packed,
            &self.scales,
            self.rows,
            Some(bias),
            out,
            false,
            scratch,
        );
    }
}

/// Quantization precision layout stored in `.tclip` (`TCLP` v1) checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipPrecision {
    /// Group-64 signed 4-bit nibbles for all Transformer linear matrices and token embeddings.
    Q4Group64 = 3,
    /// Group-64 Q4 for token embeddings, all text layers, and vision Q/K/V/O attention +
    /// per-channel INT8 for vision MLP (`fc1`/`fc2`) for `>= 0.985` FP32 cosine parity.
    Q4Hybrid = 4,
}

#[derive(Debug, Clone)]
enum LinearMatrix {
    Q4(Q4Matrix),
    Int8 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        data: Vec<i8>,
    },
}

impl LinearMatrix {
    fn from_reader_q4(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        Ok(Self::Q4(Q4Matrix::from_reader(r, rows, cols)?))
    }

    fn from_reader_i8(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        let scales = r.vec_f16_as_f32(rows)?;
        let len = rows.checked_mul(cols).ok_or("tclip: i8 matrix overflow")?;
        let data: Vec<i8> = r.take(len)?.iter().map(|&b| b as i8).collect();
        Ok(Self::Int8 {
            rows,
            cols,
            scales,
            data,
        })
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
            Self::Q4(m) => m.linear_batch(x, seq_len, bias, out, scratch),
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
        }
    }
}

#[derive(Debug, Clone)]
struct ClipEncoderLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_w: Q4Matrix,
    q_b: Vec<f32>,
    k_w: Q4Matrix,
    k_b: Vec<f32>,
    v_w: Q4Matrix,
    v_b: Vec<f32>,
    o_w: Q4Matrix,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: LinearMatrix,
    fc1_b: Vec<f32>,
    fc2_w: LinearMatrix,
    fc2_b: Vec<f32>,
}

impl ClipEncoderLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        hidden: usize,
        intermediate: usize,
        mlp_i8: bool,
    ) -> Result<Self, &'static str> {
        let ln1_w = r.vec_f32(hidden)?;
        let ln1_b = r.vec_f32(hidden)?;
        let q_w = Q4Matrix::from_reader(r, hidden, hidden)?;
        let q_b = r.vec_f32(hidden)?;
        let k_w = Q4Matrix::from_reader(r, hidden, hidden)?;
        let k_b = r.vec_f32(hidden)?;
        let v_w = Q4Matrix::from_reader(r, hidden, hidden)?;
        let v_b = r.vec_f32(hidden)?;
        let o_w = Q4Matrix::from_reader(r, hidden, hidden)?;
        let o_b = r.vec_f32(hidden)?;
        let ln2_w = r.vec_f32(hidden)?;
        let ln2_b = r.vec_f32(hidden)?;
        let fc1_w = if mlp_i8 {
            LinearMatrix::from_reader_i8(r, intermediate, hidden)?
        } else {
            LinearMatrix::from_reader_q4(r, intermediate, hidden)?
        };
        let fc1_b = r.vec_f32(intermediate)?;
        let fc2_w = if mlp_i8 {
            LinearMatrix::from_reader_i8(r, hidden, intermediate)?
        } else {
            LinearMatrix::from_reader_q4(r, hidden, intermediate)?
        };
        let fc2_b = r.vec_f32(hidden)?;
        Ok(Self {
            ln1_w,
            ln1_b,
            q_w,
            q_b,
            k_w,
            k_b,
            v_w,
            v_b,
            o_w,
            o_b,
            ln2_w,
            ln2_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
        })
    }
}

/// Pure-Rust `TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` vision-language inference engine.
#[derive(Debug, Clone)]
pub struct TinyClipEngine {
    precision: ClipPrecision,
    vocab_size: usize,
    context_len: usize,
    image_size: usize,
    patch_size: usize,
    vision_hidden: usize,
    vision_heads: usize,
    vision_intermediate: usize,
    text_hidden: usize,
    text_heads: usize,
    text_intermediate: usize,
    projection_dim: usize,
    activation: ClipActivation,
    logit_scale_exp: f32,
    tokenizer: ClipBpeTokenizer,
    // Vision encoder weights
    vision_cls_emb: Vec<f32>,
    vision_pos_emb: Vec<f32>,
    vision_patch_w: Vec<f32>,
    vision_pre_ln_w: Vec<f32>,
    vision_pre_ln_b: Vec<f32>,
    vision_layers: Vec<ClipEncoderLayer>,
    vision_post_ln_w: Vec<f32>,
    vision_post_ln_b: Vec<f32>,
    visual_proj_w: Vec<f32>,
    // Text encoder weights
    text_token_emb: Q4Matrix,
    text_pos_emb: Vec<f32>,
    text_layers: Vec<ClipEncoderLayer>,
    text_final_ln_w: Vec<f32>,
    text_final_ln_b: Vec<f32>,
    text_proj_w: Vec<f32>,
}

impl TinyClipEngine {
    /// Parses a `.tclip` (`TCLP` v1) compact binary package (embedded CLIP BPE table + Q4 weights).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("tclip: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("tclip: unsupported format version");
        }
        let precision = match r.u16()? {
            PRECISION_Q4_GROUP64 => ClipPrecision::Q4Group64,
            PRECISION_Q4_HYBRID => ClipPrecision::Q4Hybrid,
            _ => return Err("tclip: unsupported quantization precision"),
        };

        let vocab_size = r.u32()? as usize;
        let context_len = usize::from(r.u16()?);
        let image_size = usize::from(r.u16()?);
        let patch_size = usize::from(r.u16()?);
        let vision_hidden = usize::from(r.u16()?);
        let vision_num_layers = usize::from(r.u16()?);
        let vision_heads = usize::from(r.u16()?);
        let vision_intermediate = usize::from(r.u16()?);
        let text_hidden = usize::from(r.u16()?);
        let text_num_layers = usize::from(r.u16()?);
        let text_heads = usize::from(r.u16()?);
        let text_intermediate = usize::from(r.u16()?);
        let projection_dim = usize::from(r.u16()?);
        let activation = match r.u16()? {
            0 => ClipActivation::Gelu,
            1 => ClipActivation::QuickGelu,
            _ => return Err("tclip: unknown activation kind"),
        };
        let logit_scale = r.f32()?;
        let logit_scale_exp = logit_scale.exp().min(100.0);

        if vocab_size == 0
            || context_len < 2
            || image_size == 0
            || patch_size == 0
            || !image_size.is_multiple_of(patch_size)
            || vision_hidden == 0
            || vision_heads == 0
            || !vision_hidden.is_multiple_of(vision_heads)
            || text_hidden == 0
            || text_heads == 0
            || !text_hidden.is_multiple_of(text_heads)
            || projection_dim == 0
        {
            return Err("tclip: invalid model config header");
        }

        let tokenizer = ClipBpeTokenizer::from_reader(&mut r)?;

        // Vision weights
        let grid = image_size / patch_size;
        let vis_tokens = grid
            .checked_mul(grid)
            .and_then(|n| n.checked_add(1))
            .ok_or("tclip: vision token overflow")?;
        let vision_cls_emb = r.vec_f32(vision_hidden)?;
        let vision_pos_emb = r.vec_f16_as_f32(
            vis_tokens
                .checked_mul(vision_hidden)
                .ok_or("tclip: vision pos overflow")?,
        )?;
        let patch_elems = vision_hidden
            .checked_mul(3)
            .and_then(|v| v.checked_mul(patch_size))
            .and_then(|v| v.checked_mul(patch_size))
            .ok_or("tclip: patch weight overflow")?;
        let vision_patch_w = r.vec_f16_as_f32(patch_elems)?;
        let vision_pre_ln_w = r.vec_f32(vision_hidden)?;
        let vision_pre_ln_b = r.vec_f32(vision_hidden)?;

        let vis_mlp_i8 = precision == ClipPrecision::Q4Hybrid;
        let mut vision_layers = Vec::with_capacity(vision_num_layers);
        for _ in 0..vision_num_layers {
            vision_layers.push(ClipEncoderLayer::from_reader(
                &mut r,
                vision_hidden,
                vision_intermediate,
                vis_mlp_i8,
            )?);
        }

        let vision_post_ln_w = r.vec_f32(vision_hidden)?;
        let vision_post_ln_b = r.vec_f32(vision_hidden)?;
        let visual_proj_w = r.vec_f16_as_f32(
            projection_dim
                .checked_mul(vision_hidden)
                .ok_or("tclip: visual proj overflow")?,
        )?;

        // Text weights
        let text_token_emb = Q4Matrix::from_reader(&mut r, vocab_size, text_hidden)?;
        let text_pos_emb = r.vec_f16_as_f32(
            context_len
                .checked_mul(text_hidden)
                .ok_or("tclip: text pos overflow")?,
        )?;

        let mut text_layers = Vec::with_capacity(text_num_layers);
        for _ in 0..text_num_layers {
            text_layers.push(ClipEncoderLayer::from_reader(
                &mut r,
                text_hidden,
                text_intermediate,
                false,
            )?);
        }

        let text_final_ln_w = r.vec_f32(text_hidden)?;
        let text_final_ln_b = r.vec_f32(text_hidden)?;
        let text_proj_w = r.vec_f16_as_f32(
            projection_dim
                .checked_mul(text_hidden)
                .ok_or("tclip: text proj overflow")?,
        )?;

        Ok(Self {
            precision,
            vocab_size,
            context_len,
            image_size,
            patch_size,
            vision_hidden,
            vision_heads,
            vision_intermediate,
            text_hidden,
            text_heads,
            text_intermediate,
            projection_dim,
            activation,
            logit_scale_exp,
            tokenizer,
            vision_cls_emb,
            vision_pos_emb,
            vision_patch_w,
            vision_pre_ln_w,
            vision_pre_ln_b,
            vision_layers,
            vision_post_ln_w,
            vision_post_ln_b,
            visual_proj_w,
            text_token_emb,
            text_pos_emb,
            text_layers,
            text_final_ln_w,
            text_final_ln_b,
            text_proj_w,
        })
    }

    /// Returns the checkpoint quantization precision layout.
    #[must_use]
    pub const fn precision(&self) -> ClipPrecision {
        self.precision
    }

    /// Returns joint embedding dimensionality (`512`).
    #[must_use]
    pub const fn embedding_dim(&self) -> usize {
        self.projection_dim
    }

    /// Returns vision encoder square input resolution (`224`).
    #[must_use]
    pub const fn image_size(&self) -> usize {
        self.image_size
    }

    /// Returns the learned logit temperature `exp(logit_scale)` clamped to `100.0`.
    #[must_use]
    pub const fn logit_scale_exp(&self) -> f32 {
        self.logit_scale_exp
    }

    /// Returns the Transformer feed-forward activation kind.
    #[must_use]
    pub const fn activation(&self) -> ClipActivation {
        self.activation
    }

    /// Tokenizes UTF-8 text into CLIP BPE token IDs (`[SOT] ... [EOT]`).
    #[must_use]
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text, self.context_len)
    }

    /// Encodes an RGBA `u8` image buffer (`width * height * 4` bytes) into a unit-L2-normalized
    /// joint visual embedding (`[projection_dim]`).
    ///
    /// Automatically resizes images whose dimensions differ from `image_size()` (`224×224`)
    /// via bilinear interpolation before CLIP channel normalization.
    pub fn encode_image_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if width == 0 || height == 0 {
            return Err("tclip: image dimensions must be positive");
        }
        let expected_bytes = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(4))
            .ok_or("tclip: image size overflow")?;
        if rgba.len() < expected_bytes {
            return Err("tclip: rgba buffer shorter than width * height * 4");
        }

        let target = self.image_size;
        let chw = preprocess_rgba_to_clip_chw(rgba, width, height, target);

        // 1. Patch embedding Conv2d(3 -> vision_hidden, k=patch_size, s=patch_size)
        let d = self.vision_hidden;
        let grid = target / self.patch_size;
        let n_patches = grid * grid;
        let conv_params = Conv2dParams {
            in_channels: 3,
            out_channels: d,
            in_h: target,
            in_w: target,
            kernel_h: self.patch_size,
            kernel_w: self.patch_size,
            stride_h: self.patch_size,
            stride_w: self.patch_size,
            pad_h: 0,
            pad_w: 0,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let mut patch_chw = vec![0.0f32; d * n_patches];
        let mut scratch = Vec::new();
        conv2d_f32(
            &chw,
            &self.vision_patch_w,
            None,
            conv_params,
            &mut patch_chw,
            &mut scratch,
        );

        // 2. Prepend CLS token + transpose patch_chw [d, n_patches] -> [1 + n_patches, d]
        let seq_len = 1 + n_patches;
        let mut tokens = vec![0.0f32; seq_len * d];
        tokens[..d].copy_from_slice(&self.vision_cls_emb);
        for p in 0..n_patches {
            let dst = &mut tokens[(1 + p) * d..(2 + p) * d];
            for (c, slot) in dst.iter_mut().enumerate() {
                *slot = patch_chw[c * n_patches + p];
            }
        }
        add_slice_f32(&mut tokens, &self.vision_pos_emb);

        // 3. Pre-LayerNorm
        for t in 0..seq_len {
            layer_norm_inplace(
                &mut tokens[t * d..(t + 1) * d],
                &self.vision_pre_ln_w,
                &self.vision_pre_ln_b,
                LN_EPS,
            );
        }

        // 4. Bidirectional Vision Transformer encoder layers
        run_transformer_layers(
            &mut tokens,
            seq_len,
            d,
            self.vision_heads,
            self.vision_intermediate,
            false,
            self.activation,
            &self.vision_layers,
            &mut scratch,
        );

        // 5. Post-LayerNorm on CLS token (index 0) + linear visual projection + L2 norm
        let mut pooled = tokens[..d].to_vec();
        layer_norm_inplace(
            &mut pooled,
            &self.vision_post_ln_w,
            &self.vision_post_ln_b,
            LN_EPS,
        );
        Ok(project_and_normalize(
            &pooled,
            &self.visual_proj_w,
            self.projection_dim,
            d,
        ))
    }

    /// Encodes UTF-8 text into a unit-L2-normalized joint text embedding (`[projection_dim]`).
    #[must_use]
    pub fn encode_text(&self, text: &str) -> Vec<f32> {
        let ids = self.tokenize(text);
        self.encode_text_ids(&ids)
    }

    /// Encodes pre-tokenized CLIP BPE token IDs (`[SOT, ..., EOT]`) into a unit-L2-normalized
    /// joint text embedding (`[projection_dim]`).
    #[must_use]
    pub fn encode_text_ids(&self, token_ids: &[u32]) -> Vec<f32> {
        let seq_len = token_ids.len().min(self.context_len);
        if seq_len == 0 {
            return vec![0.0; self.projection_dim];
        }
        let d = self.text_hidden;

        // 1. Token embedding (Q4 dequant) + positional embedding
        let mut tokens = vec![0.0f32; seq_len * d];
        let mut eot_idx = 0usize;
        let mut max_id = 0u32;
        for (t, &raw_id) in token_ids[..seq_len].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            if raw_id > max_id || t == 0 {
                max_id = raw_id;
                eot_idx = t;
            }
            let dst = &mut tokens[t * d..(t + 1) * d];
            self.text_token_emb.dequant_row_into(id, dst);
            add_slice_f32(dst, &self.text_pos_emb[t * d..(t + 1) * d]);
        }

        // 2. Causal Text Transformer encoder layers
        let mut scratch = Vec::new();
        run_transformer_layers(
            &mut tokens,
            seq_len,
            d,
            self.text_heads,
            self.text_intermediate,
            true,
            self.activation,
            &self.text_layers,
            &mut scratch,
        );

        // 3. Final LayerNorm on EOT token (`argmax(token_ids)`) + linear text projection + L2 norm
        let mut pooled = tokens[eot_idx * d..(eot_idx + 1) * d].to_vec();
        layer_norm_inplace(
            &mut pooled,
            &self.text_final_ln_w,
            &self.text_final_ln_b,
            LN_EPS,
        );
        project_and_normalize(&pooled, &self.text_proj_w, self.projection_dim, d)
    }

    /// Computes zero-shot classification softmax probabilities over newline-separated candidate labels.
    pub fn zero_shot_classify_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        labels_newline_sep: &str,
    ) -> Result<Vec<f32>, &'static str> {
        let img_emb = self.encode_image_rgba(rgba, width, height)?;
        Ok(self.zero_shot_from_embedding(&img_emb, labels_newline_sep))
    }

    /// Computes zero-shot classification softmax probabilities from a pre-computed L2-normalized
    /// image embedding and newline-separated candidate labels using `exp(logit_scale)`.
    #[must_use]
    pub fn zero_shot_from_embedding(
        &self,
        image_emb: &[f32],
        labels_newline_sep: &str,
    ) -> Vec<f32> {
        let mut logits = Vec::new();
        for raw_line in labels_newline_sep.lines() {
            let label = raw_line.trim();
            if label.is_empty() {
                continue;
            }
            let txt_emb = self.encode_text(label);
            let sim = Self::cosine_similarity(image_emb, &txt_emb);
            logits.push(sim * self.logit_scale_exp);
        }
        if !logits.is_empty() {
            softmax_inplace(&mut logits);
        }
        logits
    }

    /// Computes cosine similarity between two L2-normalized embeddings.
    #[inline]
    #[must_use]
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        dot_f32(&a[..n], &b[..n])
    }
}

fn preprocess_rgba_to_clip_chw(
    rgba: &[u8],
    width: usize,
    height: usize,
    target: usize,
) -> Vec<f32> {
    let inv255 = 1.0f32 / 255.0;
    if width == target && height == target {
        let plane = target * target;
        let mut chw = vec![0.0f32; 3 * plane];
        let (r_plane, gb) = chw.split_at_mut(plane);
        let (g_plane, b_plane) = gb.split_at_mut(plane);
        for i in 0..plane {
            let base = i * 4;
            r_plane[i] = (f32::from(rgba[base]) * inv255 - CLIP_MEAN[0]) * CLIP_INV_STD[0];
            g_plane[i] = (f32::from(rgba[base + 1]) * inv255 - CLIP_MEAN[1]) * CLIP_INV_STD[1];
            b_plane[i] = (f32::from(rgba[base + 2]) * inv255 - CLIP_MEAN[2]) * CLIP_INV_STD[2];
        }
        return chw;
    }

    let src_plane = width * height;
    let mut src_chw = vec![0.0f32; 3 * src_plane];
    {
        let (r_plane, gb) = src_chw.split_at_mut(src_plane);
        let (g_plane, b_plane) = gb.split_at_mut(src_plane);
        for i in 0..src_plane {
            let base = i * 4;
            r_plane[i] = f32::from(rgba[base]) * inv255;
            g_plane[i] = f32::from(rgba[base + 1]) * inv255;
            b_plane[i] = f32::from(rgba[base + 2]) * inv255;
        }
    }

    let dst_plane = target * target;
    let mut resized = vec![0.0f32; 3 * dst_plane];
    bilinear_resize_2d_f32(
        &src_chw,
        3,
        height,
        width,
        target,
        target,
        ResizeMode::PytorchHalfPixel,
        &mut resized,
    );

    for (c, plane) in resized.chunks_exact_mut(dst_plane).enumerate() {
        let mean = CLIP_MEAN[c];
        let inv_std = CLIP_INV_STD[c];
        for v in plane {
            *v = (*v - mean) * inv_std;
        }
    }
    resized
}

#[allow(clippy::too_many_arguments)]
fn run_transformer_layers(
    tokens: &mut [f32],
    seq_len: usize,
    hidden: usize,
    num_heads: usize,
    intermediate: usize,
    causal: bool,
    activation: ClipActivation,
    layers: &[ClipEncoderLayer],
    scratch: &mut Vec<f32>,
) {
    let head_dim = hidden / num_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut norm_buf = vec![0.0f32; seq_len * hidden];
    let mut q = vec![0.0f32; seq_len * hidden];
    let mut k = vec![0.0f32; seq_len * hidden];
    let mut v = vec![0.0f32; seq_len * hidden];
    let mut ctx = vec![0.0f32; seq_len * hidden];
    let mut proj = vec![0.0f32; seq_len * hidden];
    let mut mid = vec![0.0f32; seq_len * intermediate];
    let mut scores = vec![0.0f32; seq_len];
    let mut xq_buf = QuantizedActivationsI8::default();

    for layer in layers {
        // Pre-LN Attention block
        norm_buf.copy_from_slice(tokens);
        for t in 0..seq_len {
            layer_norm_inplace(
                &mut norm_buf[t * hidden..(t + 1) * hidden],
                &layer.ln1_w,
                &layer.ln1_b,
                LN_EPS,
            );
        }

        prepare_q4_activations_i8(
            &norm_buf,
            hidden,
            seq_len,
            hidden,
            Q4_GROUP_SIZE,
            &mut xq_buf,
        );
        layer
            .q_w
            .linear_batch_prequant(&norm_buf, &xq_buf, &layer.q_b, &mut q, scratch);
        layer
            .k_w
            .linear_batch_prequant(&norm_buf, &xq_buf, &layer.k_b, &mut k, scratch);
        layer
            .v_w
            .linear_batch_prequant(&norm_buf, &xq_buf, &layer.v_b, &mut v, scratch);

        sdpa_mha_strided_f32(
            &q,
            &k,
            &v,
            None,
            MhaSdpaParams {
                q_len: seq_len,
                kv_len: seq_len,
                num_heads,
                num_kv_heads: num_heads,
                head_dim,
                scale,
                causal,
                query_pos_offset: 0,
            },
            &mut ctx,
            &mut scores,
        );

        layer
            .o_w
            .linear_batch(&ctx, seq_len, &layer.o_b, &mut proj, scratch);
        add_slice_f32(tokens, &proj);

        // Pre-LN Feed-Forward block
        norm_buf.copy_from_slice(tokens);
        for t in 0..seq_len {
            layer_norm_inplace(
                &mut norm_buf[t * hidden..(t + 1) * hidden],
                &layer.ln2_w,
                &layer.ln2_b,
                LN_EPS,
            );
        }

        layer
            .fc1_w
            .linear_batch(&norm_buf, seq_len, &layer.fc1_b, &mut mid, scratch);
        match activation {
            ClipActivation::Gelu => gelu_exact_inplace(&mut mid),
            ClipActivation::QuickGelu => quick_gelu_inplace(&mut mid),
        }
        layer
            .fc2_w
            .linear_batch(&mid, seq_len, &layer.fc2_b, &mut proj, scratch);
        add_slice_f32(tokens, &proj);
    }
}

fn project_and_normalize(vec: &[f32], proj_w: &[f32], proj_dim: usize, hidden: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(proj_dim);
    for r in 0..proj_dim {
        let row = &proj_w[r * hidden..(r + 1) * hidden];
        out.push(dot_f32(row, vec));
    }
    l2_normalize_inplace(&mut out, 1e-12);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_header() {
        assert!(TinyClipEngine::from_bytes(b"NOPE").is_err());
        assert!(TinyClipEngine::from_bytes(b"TCLP\x02\x00").is_err());
        assert!(TinyClipEngine::from_bytes(b"TCLP\x01\x00\x09\x00").is_err());
    }

    #[test]
    fn real_checkpoint_encodes_and_classifies_synthetic_scenes() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/tinyclip_vit8m_q4.tclip");
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let engine = TinyClipEngine::from_bytes(&bytes);
        assert!(engine.is_ok(), "failed to parse .tclip: {:?}", engine.err());
        let Ok(engine) = engine else { return };

        assert_eq!(engine.embedding_dim(), 512);
        assert_eq!(engine.image_size(), 224);
        assert_eq!(engine.activation(), ClipActivation::Gelu);
        assert!(engine.logit_scale_exp() > 40.0);

        // Synthetic red apple on light background
        let mut apple = vec![0u8; 224 * 224 * 4];
        for y in 0..224usize {
            for x in 0..224usize {
                let i = (y * 224 + x) * 4;
                let (mut r, mut g, mut b) = (240u8, 240u8, 235u8);
                let dx = x as i32 - 112;
                let dy = y as i32 - 122;
                if dx * dx + dy * dy < 58 * 58 {
                    (r, g, b) = (205, 28, 28);
                }
                let ldx = (x as f32 - 128.0) / 22.0;
                let ldy = (y as f32 - 56.0) / 10.0;
                if ldx * ldx + ldy * ldy < 1.0 {
                    (r, g, b) = (45, 155, 55);
                }
                apple[i] = r;
                apple[i + 1] = g;
                apple[i + 2] = b;
                apple[i + 3] = 255;
            }
        }

        let img_emb = engine.encode_image_rgba(&apple, 224, 224);
        assert!(img_emb.is_ok());
        let Ok(img_emb) = img_emb else { return };
        assert_eq!(img_emb.len(), 512);
        let img_norm = dot_f32(&img_emb, &img_emb).sqrt();
        assert!((img_norm - 1.0).abs() < 1e-4, "img norm={img_norm}");

        // Also test bilinear resize path (112x112 -> 224x224)
        let small = vec![128u8; 112 * 112 * 4];
        let small_emb = engine.encode_image_rgba(&small, 112, 112);
        assert!(small_emb.is_ok());

        let txt_emb = engine.encode_text("a photo of a red apple");
        assert_eq!(txt_emb.len(), 512);
        let txt_norm = dot_f32(&txt_emb, &txt_emb).sqrt();
        assert!((txt_norm - 1.0).abs() < 1e-4, "txt norm={txt_norm}");

        let labels = "a photo of a sunset over the ocean\na photo of a red apple\na photo of a black cat\na photo of a snowy mountain";
        let probs = engine.zero_shot_from_embedding(&img_emb, labels);
        assert_eq!(probs.len(), 4);
        let sum_p: f32 = probs.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-4);
        assert!(
            probs[1] > probs[0] && probs[1] > probs[2] && probs[1] > probs[3],
            "expected red apple to rank #1, got probs={probs:?}"
        );
    }
}
