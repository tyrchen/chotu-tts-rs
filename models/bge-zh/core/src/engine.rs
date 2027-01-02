//! Pure-Rust `#![forbid(unsafe_code)]` 4-layer BERT embedding engine (`BAAI/bge-small-zh-v1.5`)
//! built directly on `tensa-cpu-kernels` (`sdpa_mha_strided_f32`, `layer_norm_inplace`,
//! `gelu_exact_inplace`, `l2_normalize_inplace`, `linear_q8_per_channel_batch_with_scratch`,
//! `linear_q4_group_batch`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, dequant_row_q4_group, dequant_row_q8, linear_q4_group_batch,
    linear_q4_group_batch_prequant, linear_q8_per_channel_batch_with_scratch,
    prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    add_slice_f32, dot_f32, gelu_exact_inplace, l2_normalize_inplace, layer_norm_inplace,
};

use crate::tokenizer::WordPieceTokenizer;

const MAGIC: &[u8; 4] = b"BGE1";
const FORMAT_VERSION: u16 = 1;
const LN_EPS: f32 = 1e-12;
const Q4_GROUP_SIZE: usize = 64;

/// Compact `.bge` weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BgePrecision {
    /// Symmetric per-channel INT8 (`~23.8 MB` for `bge-small-zh-v1.5`).
    Int8 = 2,
    /// Group-64 signed 4-bit nibbles (`~12.8 MB` for `bge-small-zh-v1.5`).
    Q4Group64 = 3,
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
        precision: BgePrecision,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        match precision {
            BgePrecision::Int8 => {
                let scales = r.vec_f16_as_f32(rows)?;
                let raw = r.take(rows.checked_mul(cols).ok_or("bge: matrix overflow")?)?;
                let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                Ok(Self::Int8 {
                    rows,
                    cols,
                    scales,
                    data,
                })
            }
            BgePrecision::Q4Group64 => {
                let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
                let scales = r.vec_f16_as_f32(
                    rows.checked_mul(groups_per_row)
                        .ok_or("bge: scale overflow")?,
                )?;
                let bytes_per_row = cols / 2;
                let packed = r
                    .take(rows.checked_mul(bytes_per_row).ok_or("bge: q4 overflow")?)?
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
                dequant_row_q4_group(
                    &packed[row * (*cols / 2)..(row + 1) * (*cols / 2)],
                    &scales[row * groups_per_row..(row + 1) * groups_per_row],
                    *cols,
                    Q4_GROUP_SIZE,
                    dst,
                );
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
struct BertLayer {
    q_w: QuantMatrix,
    q_b: Vec<f32>,
    k_w: QuantMatrix,
    k_b: Vec<f32>,
    v_w: QuantMatrix,
    v_b: Vec<f32>,
    o_w: QuantMatrix,
    o_b: Vec<f32>,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    ffn_up_w: QuantMatrix,
    ffn_up_b: Vec<f32>,
    ffn_down_w: QuantMatrix,
    ffn_down_b: Vec<f32>,
    ffn_ln_w: Vec<f32>,
    ffn_ln_b: Vec<f32>,
}

/// Pure-Rust `bge-small-zh-v1.5` semantic embedding engine (512-dim L2-normalized CLS embeddings).
#[derive(Debug, Clone)]
pub struct BgeZhEngine {
    precision: BgePrecision,
    vocab_size: usize,
    max_pos: usize,
    hidden: usize,
    num_heads: usize,
    intermediate: usize,
    tokenizer: WordPieceTokenizer,
    word_emb: QuantMatrix,
    pos_emb: Vec<f32>,    // [max_pos, hidden]
    type_emb_0: Vec<f32>, // [hidden]
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    layers: Vec<BertLayer>,
}

impl BgeZhEngine {
    /// Parses a `.bge` compact binary package (embedded vocab + quantized BERT weights).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("bge: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("bge: unsupported format version");
        }
        let precision = match r.u16()? {
            2 => BgePrecision::Int8,
            3 => BgePrecision::Q4Group64,
            _ => return Err("bge: unknown weight precision"),
        };
        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let hidden = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let intermediate = usize::from(r.u16()?);
        let _reserved = r.u16()?;

        if hidden == 0 || num_heads == 0 || !hidden.is_multiple_of(num_heads) {
            return Err("bge: invalid hidden/head config");
        }

        let vocab_byte_len = r.u32()? as usize;
        let vocab_bytes = r.take(vocab_byte_len)?;
        let vocab_str = core::str::from_utf8(vocab_bytes).map_err(|_| "bge: invalid vocab utf8")?;
        let tokenizer = WordPieceTokenizer::from_vocab_str(vocab_str);

        let word_emb = QuantMatrix::from_reader(&mut r, precision, vocab_size, hidden)?;
        let pos_emb = r.vec_f16_as_f32(max_pos * hidden)?;
        let type_emb_0 = r.vec_f32(hidden)?;
        let emb_ln_w = r.vec_f32(hidden)?;
        let emb_ln_b = r.vec_f32(hidden)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let q_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let q_b = r.vec_f32(hidden)?;
            let k_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let k_b = r.vec_f32(hidden)?;
            let v_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let v_b = r.vec_f32(hidden)?;
            let o_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let o_b = r.vec_f32(hidden)?;
            let attn_ln_w = r.vec_f32(hidden)?;
            let attn_ln_b = r.vec_f32(hidden)?;
            let ffn_up_w = QuantMatrix::from_reader(&mut r, precision, intermediate, hidden)?;
            let ffn_up_b = r.vec_f32(intermediate)?;
            let ffn_down_w = QuantMatrix::from_reader(&mut r, precision, hidden, intermediate)?;
            let ffn_down_b = r.vec_f32(hidden)?;
            let ffn_ln_w = r.vec_f32(hidden)?;
            let ffn_ln_b = r.vec_f32(hidden)?;
            layers.push(BertLayer {
                q_w,
                q_b,
                k_w,
                k_b,
                v_w,
                v_b,
                o_w,
                o_b,
                attn_ln_w,
                attn_ln_b,
                ffn_up_w,
                ffn_up_b,
                ffn_down_w,
                ffn_down_b,
                ffn_ln_w,
                ffn_ln_b,
            });
        }

        Ok(Self {
            precision,
            vocab_size,
            max_pos,
            hidden,
            num_heads,
            intermediate,
            tokenizer,
            word_emb,
            pos_emb,
            type_emb_0,
            emb_ln_w,
            emb_ln_b,
            layers,
        })
    }

    /// Returns embedding output dimensionality (`512` for `bge-small-zh-v1.5`).
    #[must_use]
    pub const fn embedding_dim(&self) -> usize {
        self.hidden
    }

    /// Returns quantization precision.
    #[must_use]
    pub const fn precision(&self) -> BgePrecision {
        self.precision
    }

    /// Tokenizes UTF-8 text into WordPiece token IDs (`[CLS] ... [SEP]`).
    #[must_use]
    pub fn tokenize(&self, text: &str, max_len: usize) -> Vec<u32> {
        self.tokenizer.encode(text, max_len.min(self.max_pos))
    }

    /// Encodes UTF-8 text into a unit-L2-normalized CLS embedding vector (`[hidden]`).
    #[must_use]
    pub fn embed(&self, text: &str, max_len: usize) -> Vec<f32> {
        let ids = self.tokenize(text, max_len);
        self.embed_ids(&ids)
    }

    /// Encodes pre-tokenized BERT token IDs into a unit-L2-normalized CLS embedding vector.
    #[must_use]
    pub fn embed_ids(&self, token_ids: &[u32]) -> Vec<f32> {
        let seq_len = token_ids.len().min(self.max_pos);
        if seq_len == 0 {
            return vec![0.0; self.hidden];
        }
        let d = self.hidden;
        let heads = self.num_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Embeddings: word + pos + token_type[0] -> LayerNorm
        let mut h = vec![0.0f32; seq_len * d];
        for (t, &raw_id) in token_ids[..seq_len].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            let dst = &mut h[t * d..(t + 1) * d];
            self.word_emb.dequant_row_into(id, dst);
            add_slice_f32(dst, &self.pos_emb[t * d..(t + 1) * d]);
            add_slice_f32(dst, &self.type_emb_0);
            layer_norm_inplace(dst, &self.emb_ln_w, &self.emb_ln_b, LN_EPS);
        }

        // Reusable layer workspaces (zero per-head transpose buffers)
        let mut q = vec![0.0f32; seq_len * d];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut scores = vec![0.0f32; seq_len];
        let mut mid = vec![0.0f32; seq_len * self.intermediate];
        let mut q_scratch = Vec::new();
        let mut xq_buf = QuantizedActivationsI8::default();

        // 2. Transformer encoder blocks
        for layer in &self.layers {
            prepare_q4_activations_i8(&h, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            layer.q_w.linear_batch_prequant(
                &h,
                &xq_buf,
                seq_len,
                &layer.q_b,
                &mut q,
                &mut q_scratch,
            );
            layer.k_w.linear_batch_prequant(
                &h,
                &xq_buf,
                seq_len,
                &layer.k_b,
                &mut k,
                &mut q_scratch,
            );
            layer.v_w.linear_batch_prequant(
                &h,
                &xq_buf,
                seq_len,
                &layer.v_b,
                &mut v,
                &mut q_scratch,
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

            layer
                .o_w
                .linear_batch(&ctx, seq_len, &layer.o_b, &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut h[t * d..(t + 1) * d],
                    &layer.attn_ln_w,
                    &layer.attn_ln_b,
                    LN_EPS,
                );
            }

            layer
                .ffn_up_w
                .linear_batch(&h, seq_len, &layer.ffn_up_b, &mut mid, &mut q_scratch);
            gelu_exact_inplace(&mut mid);
            layer.ffn_down_w.linear_batch(
                &mid,
                seq_len,
                &layer.ffn_down_b,
                &mut proj,
                &mut q_scratch,
            );
            add_slice_f32(&mut h, &proj);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut h[t * d..(t + 1) * d],
                    &layer.ffn_ln_w,
                    &layer.ffn_ln_b,
                    LN_EPS,
                );
            }
        }

        // 3. CLS pooling (token 0) + L2 normalization
        let mut cls = h[..d].to_vec();
        l2_normalize_inplace(&mut cls, 1e-12);
        cls
    }

    /// Computes cosine similarity between two L2-normalized embeddings.
    #[inline]
    #[must_use]
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        dot_f32(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_magic() {
        assert!(BgeZhEngine::from_bytes(b"NOPE").is_err());
    }
}
