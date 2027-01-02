//! Pure-Rust `#![forbid(unsafe_code)]` 7-layer ModernBERT encoder engine
//! (`jhu-clsp/ettin-encoder-17m`, Apache-2.0) built directly on `tensa-zoo-rt` /
//! `tensa-cpu-kernels` (`dequant_row_q4_group`, `prepare_q4_activations_i8`,
//! `linear_q4_group_batch_prequant`, `linear_q4_group_vec`, `rope_inplace_f32`,
//! `sdpa_mha_windowed_f32`, `geglu_f32`, `layer_norm_inplace`, `gelu_exact_inplace`,
//! `l2_normalize_inplace`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, RopeMode, rope_inplace_f32, sdpa_mha_windowed_f32};
use tensa_zoo_rt::norm::layer_norm_inplace;
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, dequant_row_q4_group, dequant_row_q8, linear_q4_group_batch,
    linear_q4_group_batch_prequant, linear_q4_group_vec, linear_q8_per_channel_batch_with_scratch,
    prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    add_slice_f32, dot_f32, geglu_f32, gelu_exact_inplace, l2_normalize_inplace, softmax_inplace,
};
use tensa_zoo_rt::tokenizer::ByteBpeTokenizer;

const MAGIC: &[u8; 4] = b"ETIN";
const FORMAT_VERSION: u16 = 1;
const MATRIX_INT8: u8 = 2;
const MATRIX_Q4_GROUP64: u8 = 3;
const Q4_GROUP_SIZE: usize = 64;
const MASK_LITERAL: &str = "[MASK]";

/// A single Masked-LM fill-mask prediction returned by [`EttinEngine::fill_mask`].
#[derive(Debug, Clone, PartialEq)]
pub struct MaskPrediction {
    /// Vocabulary token ID.
    pub token_id: u32,
    /// Decoded UTF-8 token piece (e.g. `" Paris"`).
    pub token: String,
    /// Softmax probability in `[0.0, 1.0]`.
    pub score: f32,
    /// Input sentence with the first `[MASK]` replaced by this prediction.
    pub filled: String,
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
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        let tag = r.u8()?;
        match tag {
            MATRIX_INT8 => {
                let scales = r.vec_f16_as_f32(rows)?;
                let len = rows
                    .checked_mul(cols)
                    .ok_or("etin: int8 matrix length overflow")?;
                let raw = r.take(len)?;
                let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                Ok(Self::Int8 {
                    rows,
                    cols,
                    scales,
                    data,
                })
            }
            MATRIX_Q4_GROUP64 => {
                if cols == 0 || !cols.is_multiple_of(2) {
                    return Err("etin: q4 cols must be positive and even");
                }
                let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
                let scale_count = rows
                    .checked_mul(groups_per_row)
                    .ok_or("etin: q4 scale count overflow")?;
                let scales = r.vec_f16_as_f32(scale_count)?;
                let bytes_per_row = cols / 2;
                let packed_len = rows
                    .checked_mul(bytes_per_row)
                    .ok_or("etin: q4 packed length overflow")?;
                let packed = r.take(packed_len)?.to_vec();
                Ok(Self::Q4 {
                    rows,
                    cols,
                    scales,
                    packed,
                })
            }
            _ => Err("etin: unknown matrix quantization tag"),
        }
    }

    #[inline]
    const fn is_q4(&self) -> bool {
        matches!(self, Self::Q4 { .. })
    }

    #[inline]
    fn dequant_row_into(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Int8 {
                cols, scales, data, ..
            } => {
                dequant_row_q8(&data[row * *cols..(row + 1) * *cols], scales[row], dst);
            }
            Self::Q4 {
                cols,
                scales,
                packed,
                ..
            } => {
                let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
                let bytes_per_row = *cols / 2;
                dequant_row_q4_group(
                    &packed[row * bytes_per_row..(row + 1) * bytes_per_row],
                    &scales[row * groups_per_row..(row + 1) * groups_per_row],
                    *cols,
                    Q4_GROUP_SIZE,
                    dst,
                );
            }
        }
    }

    #[inline]
    fn linear_vec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32], scratch: &mut Vec<f32>) {
        match self {
            Self::Q4 {
                rows,
                cols,
                scales,
                packed,
            } => {
                linear_q4_group_vec(x, *cols, packed, scales, Q4_GROUP_SIZE, *rows, bias, out);
            }
            Self::Int8 {
                rows,
                cols,
                scales,
                data,
            } => {
                linear_q8_per_channel_batch_with_scratch(
                    x, *cols, 1, *cols, data, scales, *rows, bias, out, false, scratch,
                );
            }
        }
    }

    #[inline]
    fn linear_batch(&self, x: &[f32], seq_len: usize, out: &mut [f32], scratch: &mut Vec<f32>) {
        match self {
            Self::Int8 {
                rows,
                cols,
                scales,
                data,
            } => {
                linear_q8_per_channel_batch_with_scratch(
                    x, *cols, seq_len, *cols, data, scales, *rows, None, out, false, scratch,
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
                    None,
                    out,
                    false,
                    scratch,
                );
            }
        }
    }

    #[inline]
    fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        seq_len: usize,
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
                    x, *cols, seq_len, *cols, data, scales, *rows, None, out, false, scratch,
                );
            }
            Self::Q4 {
                rows,
                cols,
                scales,
                packed,
            } => {
                linear_q4_group_batch_prequant(
                    x, *cols, xq, packed, scales, *rows, None, out, false, scratch,
                );
            }
        }
    }
}

#[derive(Debug, Clone)]
struct ModernBertLayer {
    attn_norm_w: Option<Vec<f32>>,
    q_w: QuantMatrix,
    k_w: QuantMatrix,
    v_w: QuantMatrix,
    o_w: QuantMatrix,
    mlp_norm_w: Vec<f32>,
    mlp_gate_w: QuantMatrix,
    mlp_up_w: QuantMatrix,
    mlp_wo_w: QuantMatrix,
}

/// Pure-Rust `jhu-clsp/ettin-encoder-17m` (ModernBERT 7-layer bidirectional encoder) supporting
/// both Masked-LM fill-mask (`[MASK]`) and mean-pooled L2-normalized sentence embeddings.
#[derive(Debug, Clone)]
pub struct EttinEngine {
    vocab_size: usize,
    max_pos: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    global_attn_every_n: usize,
    local_attention: usize,
    cls_token_id: u32,
    sep_token_id: u32,
    mask_token_id: u32,
    pad_token_id: u32,
    global_rope_theta: f32,
    local_rope_theta: f32,
    norm_eps: f32,
    tokenizer: ByteBpeTokenizer,
    tok_embeddings: QuantMatrix,
    emb_norm_w: Vec<f32>,
    layers: Vec<ModernBertLayer>,
    final_norm_w: Vec<f32>,
    head_dense_w: QuantMatrix,
    head_norm_w: Vec<f32>,
    decoder_bias: Vec<f32>,
}

impl EttinEngine {
    /// Parses an `ETIN` v1 compact binary checkpoint (embedded `ByteBpeTokenizer` + quantized
    /// ModernBERT encoder & MLM prediction head weights).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("etin: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("etin: unsupported format version");
        }
        let _header_prec = r.u16()?;
        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let hidden_size = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let intermediate_size = usize::from(r.u16()?);
        let global_attn_every_n = usize::from(r.u16()?);
        let local_attention = usize::from(r.u16()?);
        let cls_token_id = r.u32()?;
        let sep_token_id = r.u32()?;
        let mask_token_id = r.u32()?;
        let pad_token_id = r.u32()?;
        let global_rope_theta = r.f32()?;
        let local_rope_theta = r.f32()?;
        let norm_eps = r.f32()?;

        if vocab_size == 0
            || hidden_size == 0
            || num_heads == 0
            || !hidden_size.is_multiple_of(num_heads)
            || intermediate_size == 0
        {
            return Err("etin: invalid model dimensions");
        }

        let tokenizer = ByteBpeTokenizer::from_reader(&mut r)?;
        let tok_embeddings = QuantMatrix::from_reader(&mut r, vocab_size, hidden_size)?;
        let emb_norm_w = r.vec_f32(hidden_size)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let has_attn_norm = r.u8()?;
            let attn_norm_w = if has_attn_norm != 0 {
                Some(r.vec_f32(hidden_size)?)
            } else {
                None
            };
            let q_w = QuantMatrix::from_reader(&mut r, hidden_size, hidden_size)?;
            let k_w = QuantMatrix::from_reader(&mut r, hidden_size, hidden_size)?;
            let v_w = QuantMatrix::from_reader(&mut r, hidden_size, hidden_size)?;
            let o_w = QuantMatrix::from_reader(&mut r, hidden_size, hidden_size)?;
            let mlp_norm_w = r.vec_f32(hidden_size)?;
            let mlp_gate_w = QuantMatrix::from_reader(&mut r, intermediate_size, hidden_size)?;
            let mlp_up_w = QuantMatrix::from_reader(&mut r, intermediate_size, hidden_size)?;
            let mlp_wo_w = QuantMatrix::from_reader(&mut r, hidden_size, intermediate_size)?;
            layers.push(ModernBertLayer {
                attn_norm_w,
                q_w,
                k_w,
                v_w,
                o_w,
                mlp_norm_w,
                mlp_gate_w,
                mlp_up_w,
                mlp_wo_w,
            });
        }

        let final_norm_w = r.vec_f32(hidden_size)?;
        let head_dense_w = QuantMatrix::from_reader(&mut r, hidden_size, hidden_size)?;
        let head_norm_w = r.vec_f32(hidden_size)?;
        let decoder_bias = r.vec_f16_as_f32(vocab_size)?;

        Ok(Self {
            vocab_size,
            max_pos,
            hidden_size,
            num_heads,
            intermediate_size,
            global_attn_every_n,
            local_attention,
            cls_token_id,
            sep_token_id,
            mask_token_id,
            pad_token_id,
            global_rope_theta,
            local_rope_theta,
            norm_eps,
            tokenizer,
            tok_embeddings,
            emb_norm_w,
            layers,
            final_norm_w,
            head_dense_w,
            head_norm_w,
            decoder_bias,
        })
    }

    /// Hidden dimension (`256` for `ettin-encoder-17m`).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Vocabulary size (`50368` for `ettin-encoder-17m`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of ModernBERT encoder layers (`7` for `ettin-encoder-17m`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// `[MASK]` special token ID (`50284`).
    #[must_use]
    pub const fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }

    /// `[PAD]` special token ID (`50283`).
    #[must_use]
    pub const fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Tokenizes UTF-8 text into `[CLS] ... [SEP]` Byte-BPE token IDs, handling `[MASK]`
    /// with ModernBERT's `lstrip: true` rule (strips spaces immediately preceding `[MASK]`).
    #[must_use]
    pub fn tokenize(&self, text: &str, max_len: usize) -> Vec<u32> {
        let limit = max_len.min(self.max_pos).max(2);
        let content_limit = limit - 2;
        let mut ids = Vec::with_capacity(limit.min(128));
        ids.push(self.cls_token_id);

        if text.contains(MASK_LITERAL) {
            let mut rest = text;
            while let Some(pos) = rest.find(MASK_LITERAL) {
                let left = rest[..pos].trim_end_matches(' ');
                if !left.is_empty() && ids.len() - 1 < content_limit {
                    let rem = content_limit - (ids.len() - 1);
                    ids.extend_from_slice(&self.tokenizer.encode(left, rem));
                }
                if ids.len() - 1 < content_limit {
                    ids.push(self.mask_token_id);
                }
                rest = &rest[pos + MASK_LITERAL.len()..];
            }
            if !rest.is_empty() && ids.len() - 1 < content_limit {
                let rem = content_limit - (ids.len() - 1);
                ids.extend_from_slice(&self.tokenizer.encode(rest, rem));
            }
        } else if !text.is_empty() && content_limit > 0 {
            ids.extend_from_slice(&self.tokenizer.encode(text, content_limit));
        }

        ids.push(self.sep_token_id);
        ids
    }

    /// Runs the 7-layer ModernBERT encoder backbone and returns `final_norm` hidden states
    /// with flat shape `[seq_len, hidden_size]`.
    #[must_use]
    pub fn encode_hidden(&self, token_ids: &[u32]) -> Vec<f32> {
        let seq_len = token_ids.len().min(self.max_pos);
        if seq_len == 0 {
            return Vec::new();
        }
        let d = self.hidden_size;
        let heads = self.num_heads;
        let hd = d / heads;
        let inter = self.intermediate_size;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Token embeddings -> bias-free LayerNorm
        let mut h = vec![0.0f32; seq_len * d];
        for (t, &raw_id) in token_ids[..seq_len].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            let dst = &mut h[t * d..(t + 1) * d];
            self.tok_embeddings.dequant_row_into(id, dst);
            layer_norm_inplace(dst, Some(&self.emb_norm_w), None, self.norm_eps);
        }

        // Reusable encoder workspaces
        let mut x_norm = vec![0.0f32; seq_len * d];
        let mut q = vec![0.0f32; seq_len * d];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut gate = vec![0.0f32; seq_len * inter];
        let mut up = vec![0.0f32; seq_len * inter];
        let mut mid = vec![0.0f32; seq_len * inter];
        let mut scores = vec![0.0f32; seq_len];
        let mut q_scratch = Vec::new();
        let mut xq_buf = QuantizedActivationsI8::default();

        // 2. ModernBERT alternating global (0, 3, 6) & local sliding-window (1, 2, 4, 5) layers
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let is_global =
                self.global_attn_every_n > 0 && layer_idx.is_multiple_of(self.global_attn_every_n);
            let theta = if is_global {
                self.global_rope_theta
            } else {
                self.local_rope_theta
            };
            let window = if is_global { 0 } else { self.local_attention };

            let attn_in: &[f32] = if let Some(ref norm_w) = layer.attn_norm_w {
                x_norm.copy_from_slice(&h);
                for t in 0..seq_len {
                    layer_norm_inplace(
                        &mut x_norm[t * d..(t + 1) * d],
                        Some(norm_w),
                        None,
                        self.norm_eps,
                    );
                }
                &x_norm
            } else {
                &h
            };

            if layer.q_w.is_q4() {
                prepare_q4_activations_i8(attn_in, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
                layer
                    .q_w
                    .linear_batch_prequant(attn_in, &xq_buf, seq_len, &mut q, &mut q_scratch);
                layer
                    .k_w
                    .linear_batch_prequant(attn_in, &xq_buf, seq_len, &mut k, &mut q_scratch);
                layer
                    .v_w
                    .linear_batch_prequant(attn_in, &xq_buf, seq_len, &mut v, &mut q_scratch);
            } else {
                layer
                    .q_w
                    .linear_batch(attn_in, seq_len, &mut q, &mut q_scratch);
                layer
                    .k_w
                    .linear_batch(attn_in, seq_len, &mut k, &mut q_scratch);
                layer
                    .v_w
                    .linear_batch(attn_in, seq_len, &mut v, &mut q_scratch);
            }

            // Half-split RoPE per head
            for t in 0..seq_len {
                let row_off = t * d;
                for head in 0..heads {
                    let off = row_off + head * hd;
                    rope_inplace_f32(&mut q[off..off + hd], hd, t, theta, RopeMode::HalfSplit);
                    rope_inplace_f32(&mut k[off..off + hd], hd, t, theta, RopeMode::HalfSplit);
                }
            }

            sdpa_mha_windowed_f32(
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
                window,
                &mut ctx,
                &mut scores,
            );

            layer
                .o_w
                .linear_batch(&ctx, seq_len, &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);

            // GeGLU FFN block: mlp_norm -> Wi -> geglu_f32(gate, up) -> Wo -> residual
            x_norm.copy_from_slice(&h);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut x_norm[t * d..(t + 1) * d],
                    Some(&layer.mlp_norm_w),
                    None,
                    self.norm_eps,
                );
            }

            if layer.mlp_gate_w.is_q4() {
                prepare_q4_activations_i8(&x_norm, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
                layer.mlp_gate_w.linear_batch_prequant(
                    &x_norm,
                    &xq_buf,
                    seq_len,
                    &mut gate,
                    &mut q_scratch,
                );
                layer.mlp_up_w.linear_batch_prequant(
                    &x_norm,
                    &xq_buf,
                    seq_len,
                    &mut up,
                    &mut q_scratch,
                );
            } else {
                layer
                    .mlp_gate_w
                    .linear_batch(&x_norm, seq_len, &mut gate, &mut q_scratch);
                layer
                    .mlp_up_w
                    .linear_batch(&x_norm, seq_len, &mut up, &mut q_scratch);
            }

            geglu_f32(&gate, &up, &mut mid);
            layer
                .mlp_wo_w
                .linear_batch(&mid, seq_len, &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);
        }

        // 3. Final bias-free LayerNorm
        for t in 0..seq_len {
            layer_norm_inplace(
                &mut h[t * d..(t + 1) * d],
                Some(&self.final_norm_w),
                None,
                self.norm_eps,
            );
        }
        h
    }

    /// Computes a mean-pooled, L2-normalized sentence embedding vector (`[hidden_size]`).
    #[must_use]
    pub fn embed(&self, text: &str, max_len: usize) -> Vec<f32> {
        let ids = self.tokenize(text, max_len);
        self.embed_ids(&ids)
    }

    /// Computes a mean-pooled, L2-normalized sentence embedding from pre-tokenized IDs.
    #[must_use]
    pub fn embed_ids(&self, token_ids: &[u32]) -> Vec<f32> {
        let seq_len = token_ids.len().min(self.max_pos);
        if seq_len == 0 {
            return vec![0.0; self.hidden_size];
        }
        let d = self.hidden_size;
        let h = self.encode_hidden(&token_ids[..seq_len]);
        let mut pooled = vec![0.0f32; d];
        for t in 0..seq_len {
            add_slice_f32(&mut pooled, &h[t * d..(t + 1) * d]);
        }
        let inv_t = 1.0 / (seq_len as f32);
        for v in &mut pooled {
            *v *= inv_t;
        }
        l2_normalize_inplace(&mut pooled, 1e-12);
        pooled
    }

    /// Runs Masked-LM fill-mask on the first `[MASK]` token in `text_with_mask` and returns
    /// the top-`top_k` candidate predictions sorted by descending probability.
    #[must_use]
    pub fn fill_mask(&self, text_with_mask: &str, top_k: usize) -> Vec<MaskPrediction> {
        if top_k == 0 {
            return Vec::new();
        }
        let ids = self.tokenize(text_with_mask, self.max_pos.min(512));
        let Some(mask_pos) = ids.iter().position(|&id| id == self.mask_token_id) else {
            return Vec::new();
        };

        let d = self.hidden_size;
        let h = self.encode_hidden(&ids);
        let h_mask = &h[mask_pos * d..(mask_pos + 1) * d];

        // MLM prediction head: dense -> gelu -> bias-free LayerNorm
        let mut mlm_h = vec![0.0f32; d];
        let mut scratch = Vec::new();
        self.head_dense_w
            .linear_vec(h_mask, None, &mut mlm_h, &mut scratch);
        gelu_exact_inplace(&mut mlm_h);
        layer_norm_inplace(&mut mlm_h, Some(&self.head_norm_w), None, self.norm_eps);

        // Tied 50368x256 Q4 decoder + bias (hits 4-row SDOT MatVec)
        let mut logits = vec![0.0f32; self.vocab_size];
        self.tok_embeddings
            .linear_vec(&mlm_h, Some(&self.decoder_bias), &mut logits, &mut scratch);
        softmax_inplace(&mut logits);

        let k = top_k.min(self.vocab_size);
        let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
        for (idx, &prob) in logits.iter().enumerate() {
            if best.len() < k || prob > best[best.len() - 1].1 {
                let pos = best.partition_point(|&(_, s)| s >= prob);
                best.insert(pos, (idx, prob));
                if best.len() > k {
                    best.pop();
                }
            }
        }

        let mask_byte_pos = text_with_mask.find(MASK_LITERAL);
        best.into_iter()
            .map(|(idx, score)| {
                let token_id = idx as u32;
                let token = self.tokenizer.decode(&[token_id]);
                let filled = build_filled_sentence(text_with_mask, mask_byte_pos, &token);
                MaskPrediction {
                    token_id,
                    token,
                    score,
                    filled,
                }
            })
            .collect()
    }

    /// Runs Masked-LM fill-mask and serializes the top-`top_k` results as a compact JSON array
    /// of `{"token":...,"score":...,"filled":...}` objects (zero `serde` bloat).
    #[must_use]
    pub fn fill_mask_json(&self, text_with_mask: &str, top_k: usize) -> String {
        let preds = self.fill_mask(text_with_mask, top_k);
        let mut out = String::with_capacity(preds.len() * 80 + 2);
        out.push('[');
        for (i, p) in preds.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"token\":\"");
            push_json_escaped(&mut out, &p.token);
            out.push_str("\",\"score\":");
            push_f32_compact(&mut out, p.score);
            out.push_str(",\"filled\":\"");
            push_json_escaped(&mut out, &p.filled);
            out.push_str("\"}");
        }
        out.push(']');
        out
    }

    /// Computes cosine similarity between two L2-normalized embeddings.
    #[inline]
    #[must_use]
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        dot_f32(a, b)
    }
}

fn build_filled_sentence(text: &str, mask_byte_pos: Option<usize>, token: &str) -> String {
    let Some(pos) = mask_byte_pos else {
        return text.to_owned();
    };
    let prefix = text[..pos].trim_end_matches(' ');
    let suffix = &text[pos + MASK_LITERAL.len()..];
    let piece = if prefix.is_empty() {
        token.trim_start_matches(' ')
    } else {
        token
    };
    let mut out = String::with_capacity(prefix.len() + piece.len() + suffix.len());
    out.push_str(prefix);
    out.push_str(piece);
    out.push_str(suffix);
    out
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let code = c as usize;
                out.push_str("\\u00");
                out.push(HEX[(code >> 4) & 0xF] as char);
                out.push(HEX[code & 0xF] as char);
            }
            c => out.push(c),
        }
    }
}

fn push_f32_compact(out: &mut String, val: f32) {
    if !val.is_finite() {
        out.push_str("0.0");
        return;
    }
    let clamped = val.clamp(0.0, 1.0);
    let scaled = (clamped * 1_000_000.0 + 0.5) as u64;
    let whole = scaled / 1_000_000;
    let frac = scaled % 1_000_000;
    if whole >= 1 {
        out.push_str("1.0");
        return;
    }
    out.push_str("0.");
    let mut div = 100_000u64;
    for _ in 0..6 {
        let digit = ((frac / div) % 10) as u8;
        out.push((b'0' + digit) as char);
        div /= 10;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_magic() {
        assert!(EttinEngine::from_bytes(b"NOPE").is_err());
    }

    #[test]
    fn builds_filled_sentence_with_lstrip_mask() {
        let filled = build_filled_sentence("The capital of France is [MASK].", Some(25), " Paris");
        assert_eq!(filled, "The capital of France is Paris.");

        let start = build_filled_sentence("[MASK] is a language.", Some(0), " Rust");
        assert_eq!(start, "Rust is a language.");
    }

    #[test]
    fn escapes_json_strings_and_formats_scores() {
        let mut s = String::new();
        push_json_escaped(&mut s, "a\"b\\c\n");
        assert_eq!(s, "a\\\"b\\\\c\\n");

        let mut num = String::new();
        push_f32_compact(&mut num, 0.40215);
        assert_eq!(num, "0.402150");
    }

    #[test]
    fn real_checkpoint_fill_mask_and_embeddings_work() {
        let ckpt_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/ettin_encoder_17m_q4.ettin");
        let Ok(bytes) = std::fs::read(&ckpt_path) else {
            return;
        };
        let engine = match EttinEngine::from_bytes(&bytes) {
            Ok(e) => e,
            Err(err) => panic!("failed to load ettin checkpoint: {err}"),
        };
        assert_eq!(engine.hidden_size(), 256);
        assert_eq!(engine.vocab_size(), 50_368);
        assert_eq!(engine.num_layers(), 7);

        let ids = engine.tokenize("The capital of France is [MASK].", 128);
        assert_eq!(
            ids,
            vec![50281, 510, 5347, 273, 6181, 310, 50284, 15, 50282]
        );

        let preds = engine.fill_mask("The capital of France is [MASK].", 5);
        assert_eq!(preds.len(), 5);
        assert_eq!(preds[0].token.trim(), "Paris");
        assert_eq!(preds[0].filled, "The capital of France is Paris.");
        assert!(preds[0].score > 0.30);

        let json = engine.fill_mask_json("The capital of France is [MASK].", 3);
        assert!(json.starts_with('[') && json.ends_with(']'));
        assert!(json.contains("\"Paris\"") || json.contains("\" Paris\""));

        let e_rust1 = engine.embed(
            "Rust compiles to compact WebAssembly modules for fast local browser inference.",
            128,
        );
        let e_rust2 = engine.embed(
            "Running neural networks directly in the browser with WebAssembly and Rust.",
            128,
        );
        let e_food = engine.embed(
            "Fresh tomatoes, basil, and mozzarella make a classic Italian caprese salad.",
            128,
        );
        assert_eq!(e_rust1.len(), 256);
        let sim_related = EttinEngine::cosine_similarity(&e_rust1, &e_rust2);
        let sim_unrelated = EttinEngine::cosine_similarity(&e_rust1, &e_food);
        assert!(
            sim_related > sim_unrelated,
            "expected related ({sim_related}) > unrelated ({sim_unrelated})"
        );
    }
}
