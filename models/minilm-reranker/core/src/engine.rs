//! Pure-Rust `#![forbid(unsafe_code)]` 6-layer BERT cross-encoder reranker
//! (`cross-encoder/ms-marco-MiniLM-L-6-v2`) built directly on `tensa-zoo-rt` /
//! `tensa-cpu-kernels` (`WordPieceTokenizer::encode_pair`, `prepare_q4_activations_i8`,
//! `linear_q4_group_batch_prequant`, `sdpa_mha_strided_f32`, `layer_norm_inplace`,
//! `gelu_exact_inplace`, `tanh_fast`, `linear_vec`, `sigmoid`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::math::{sigmoid, tanh_fast};
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, dequant_row_q4_group, linear_q4_group_batch_prequant,
    prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{add_slice_f32, gelu_exact_inplace, layer_norm_inplace, linear_vec};
use tensa_zoo_rt::tokenizer::WordPieceTokenizer;

const MAGIC: &[u8; 4] = b"RRK1";
const FORMAT_VERSION: u16 = 1;
const LN_EPS: f32 = 1e-12;
const Q4_GROUP_SIZE: usize = 64;

/// Compact `.rerank` (`RRK1` v1) weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniLmPrecision {
    /// Group-64 signed 4-bit nibbles (`~12.3 MiB` for `ms-marco-MiniLM-L-6-v2`).
    Q4Group64 = 3,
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
            return Err("rerank: q4 matrix cols must be even");
        }
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let scale_count = rows
            .checked_mul(groups_per_row)
            .ok_or("rerank: scale overflow")?;
        let scales = r.vec_f16_as_f32(scale_count)?;
        let bytes_per_row = cols / 2;
        let packed_len = rows
            .checked_mul(bytes_per_row)
            .ok_or("rerank: q4 packed overflow")?;
        let packed = r.take(packed_len)?.to_vec();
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

#[derive(Debug, Clone)]
struct BertLayer {
    q_w: Q4Matrix,
    q_b: Vec<f32>,
    k_w: Q4Matrix,
    k_b: Vec<f32>,
    v_w: Q4Matrix,
    v_b: Vec<f32>,
    o_w: Q4Matrix,
    o_b: Vec<f32>,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    ffn_up_w: Q4Matrix,
    ffn_up_b: Vec<f32>,
    ffn_down_w: Q4Matrix,
    ffn_down_b: Vec<f32>,
    ffn_ln_w: Vec<f32>,
    ffn_ln_b: Vec<f32>,
}

/// Reusable scratch buffers across passages in a batch rerank pass.
#[derive(Debug, Default)]
struct RerankWorkspace {
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    scores: Vec<f32>,
    mid: Vec<f32>,
    pooled: Vec<f32>,
    q_scratch: Vec<f32>,
    xq_buf: QuantizedActivationsI8,
}

impl RerankWorkspace {
    fn ensure(&mut self, seq_len: usize, hidden: usize, intermediate: usize) {
        let sd = seq_len * hidden;
        let si = seq_len * intermediate;
        if self.h.len() < sd {
            self.h.resize(sd, 0.0);
        }
        if self.q.len() < sd {
            self.q.resize(sd, 0.0);
        }
        if self.k.len() < sd {
            self.k.resize(sd, 0.0);
        }
        if self.v.len() < sd {
            self.v.resize(sd, 0.0);
        }
        if self.ctx.len() < sd {
            self.ctx.resize(sd, 0.0);
        }
        if self.proj.len() < sd {
            self.proj.resize(sd, 0.0);
        }
        if self.scores.len() < seq_len {
            self.scores.resize(seq_len, 0.0);
        }
        if self.mid.len() < si {
            self.mid.resize(si, 0.0);
        }
        if self.pooled.len() != hidden {
            self.pooled.resize(hidden, 0.0);
        }
    }
}

/// Pure-Rust `cross-encoder/ms-marco-MiniLM-L-6-v2` semantic query-document reranker engine.
#[derive(Debug, Clone)]
pub struct MiniLmRerankerEngine {
    precision: MiniLmPrecision,
    vocab_size: usize,
    max_pos: usize,
    hidden: usize,
    num_heads: usize,
    intermediate: usize,
    tokenizer: WordPieceTokenizer,
    word_emb: Q4Matrix,
    pos_emb: Vec<f32>,    // [max_pos, hidden]
    type_emb_0: Vec<f32>, // [hidden] for query segment (token_type_id == 0)
    type_emb_1: Vec<f32>, // [hidden] for passage segment (token_type_id == 1)
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    layers: Vec<BertLayer>,
    pooler_w: Vec<f32>,     // [hidden, hidden]
    pooler_b: Vec<f32>,     // [hidden]
    classifier_w: Vec<f32>, // [1, hidden]
    classifier_b: [f32; 1],
}

impl MiniLmRerankerEngine {
    /// Parses a `.rerank` (`RRK1` v1) compact binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("rerank: invalid magic header (expected RRK1)");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("rerank: unsupported format version");
        }
        let precision = match r.u16()? {
            3 => MiniLmPrecision::Q4Group64,
            _ => return Err("rerank: unsupported weight precision"),
        };
        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let hidden = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let intermediate = usize::from(r.u16()?);
        let _reserved = r.u16()?;

        if vocab_size == 0
            || max_pos == 0
            || hidden == 0
            || num_heads == 0
            || intermediate == 0
            || !hidden.is_multiple_of(num_heads)
        {
            return Err("rerank: invalid model dimensions");
        }

        let vocab_byte_len = r.u32()? as usize;
        let vocab_bytes = r.take(vocab_byte_len)?;
        let vocab_str =
            core::str::from_utf8(vocab_bytes).map_err(|_| "rerank: invalid vocab utf8")?;
        let tokenizer = WordPieceTokenizer::from_vocab_str(vocab_str);

        let word_emb = Q4Matrix::from_reader(&mut r, vocab_size, hidden)?;
        let pos_len = max_pos
            .checked_mul(hidden)
            .ok_or("rerank: pos_emb overflow")?;
        let pos_emb = r.vec_f16_as_f32(pos_len)?;
        let type_emb_0 = r.vec_f32(hidden)?;
        let type_emb_1 = r.vec_f32(hidden)?;
        let emb_ln_w = r.vec_f32(hidden)?;
        let emb_ln_b = r.vec_f32(hidden)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let q_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let q_b = r.vec_f32(hidden)?;
            let k_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let k_b = r.vec_f32(hidden)?;
            let v_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let v_b = r.vec_f32(hidden)?;
            let o_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let o_b = r.vec_f32(hidden)?;
            let attn_ln_w = r.vec_f32(hidden)?;
            let attn_ln_b = r.vec_f32(hidden)?;
            let ffn_up_w = Q4Matrix::from_reader(&mut r, intermediate, hidden)?;
            let ffn_up_b = r.vec_f32(intermediate)?;
            let ffn_down_w = Q4Matrix::from_reader(&mut r, hidden, intermediate)?;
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

        let pooler_len = hidden
            .checked_mul(hidden)
            .ok_or("rerank: pooler overflow")?;
        let pooler_w = r.vec_f16_as_f32(pooler_len)?;
        let pooler_b = r.vec_f32(hidden)?;
        let classifier_w = r.vec_f32(hidden)?;
        let classifier_b = [r.f32()?];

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
            type_emb_1,
            emb_ln_w,
            emb_ln_b,
            layers,
            pooler_w,
            pooler_b,
            classifier_w,
            classifier_b,
        })
    }

    /// Returns hidden dimensionality (`384` for `ms-marco-MiniLM-L-6-v2`).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// Returns transformer layer count (`6` for `ms-marco-MiniLM-L-6-v2`).
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns maximum supported token sequence length (`512`).
    #[must_use]
    pub const fn max_pos(&self) -> usize {
        self.max_pos
    }

    /// Returns quantization precision.
    #[must_use]
    pub const fn precision(&self) -> MiniLmPrecision {
        self.precision
    }

    /// Converts a raw relevance logit into a `(0, 1)` relevance probability.
    #[inline]
    #[must_use]
    pub fn sigmoid(logit: f32) -> f32 {
        sigmoid(logit)
    }

    /// Encodes a `(query, doc)` pair into `[CLS] query [SEP] doc [SEP]` token IDs and
    /// matching segment `token_type_ids` (`0` for query, `1` for doc).
    #[must_use]
    pub fn tokenize_pair(&self, query: &str, doc: &str, max_len: usize) -> (Vec<u32>, Vec<u8>) {
        self.tokenizer
            .encode_pair(query, doc, max_len.min(self.max_pos))
    }

    /// Scores a single `(query, doc)` pair and returns the raw cross-encoder relevance logit.
    #[must_use]
    pub fn score(&self, query: &str, doc: &str, max_len: usize) -> f32 {
        let mut ws = RerankWorkspace::default();
        self.score_with_workspace(query, doc, max_len, &mut ws)
    }

    /// Scores a batch of candidate passages against `query`, reusing scratch buffers across
    /// all passages and returning raw logits in input order.
    #[must_use]
    pub fn rerank_slices<S: AsRef<str>>(
        &self,
        query: &str,
        docs: &[S],
        max_len: usize,
    ) -> Vec<f32> {
        let mut ws = RerankWorkspace::default();
        docs.iter()
            .map(|doc| self.score_with_workspace(query, doc.as_ref(), max_len, &mut ws))
            .collect()
    }

    /// Scores newline-separated candidate passages against `query`, returning raw logits
    /// in input order.
    #[must_use]
    pub fn rerank_newline_sep(
        &self,
        query: &str,
        docs_newline_sep: &str,
        max_len: usize,
    ) -> Vec<f32> {
        if docs_newline_sep.is_empty() {
            return Vec::new();
        }
        let mut ws = RerankWorkspace::default();
        docs_newline_sep
            .split('\n')
            .map(|doc| self.score_with_workspace(query, doc, max_len, &mut ws))
            .collect()
    }

    /// Scores pre-tokenized `(input_ids, token_type_ids)` and returns the raw relevance logit.
    #[must_use]
    pub fn score_ids(&self, token_ids: &[u32], token_type_ids: &[u8]) -> f32 {
        let mut ws = RerankWorkspace::default();
        self.score_ids_with_workspace(token_ids, token_type_ids, &mut ws)
    }

    fn score_with_workspace(
        &self,
        query: &str,
        doc: &str,
        max_len: usize,
        ws: &mut RerankWorkspace,
    ) -> f32 {
        let (ids, types) = self.tokenize_pair(query, doc, max_len);
        self.score_ids_with_workspace(&ids, &types, ws)
    }

    fn score_ids_with_workspace(
        &self,
        token_ids: &[u32],
        token_type_ids: &[u8],
        ws: &mut RerankWorkspace,
    ) -> f32 {
        let seq_len = token_ids.len().min(token_type_ids.len()).min(self.max_pos);
        if seq_len == 0 {
            return self.classifier_b[0];
        }

        let d = self.hidden;
        let inter = self.intermediate;
        let heads = self.num_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let sd = seq_len * d;
        let si = seq_len * inter;

        ws.ensure(seq_len, d, inter);

        // 1. Embeddings: word_emb + pos_emb + token_type_emb[0|1] -> LayerNorm
        for t in 0..seq_len {
            let id = (token_ids[t] as usize).min(self.vocab_size - 1);
            let type_emb = if token_type_ids[t] == 0 {
                &self.type_emb_0
            } else {
                &self.type_emb_1
            };
            let dst = &mut ws.h[t * d..(t + 1) * d];
            self.word_emb.dequant_row_into(id, dst);
            add_slice_f32(dst, &self.pos_emb[t * d..(t + 1) * d]);
            add_slice_f32(dst, type_emb);
            layer_norm_inplace(dst, &self.emb_ln_w, &self.emb_ln_b, LN_EPS);
        }

        // 2. 6-layer BERT Transformer Encoder
        for layer in &self.layers {
            prepare_q4_activations_i8(&ws.h[..sd], d, seq_len, d, Q4_GROUP_SIZE, &mut ws.xq_buf);
            layer.q_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                &layer.q_b,
                &mut ws.q[..sd],
                &mut ws.q_scratch,
            );
            layer.k_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                &layer.k_b,
                &mut ws.k[..sd],
                &mut ws.q_scratch,
            );
            layer.v_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                &layer.v_b,
                &mut ws.v[..sd],
                &mut ws.q_scratch,
            );

            sdpa_mha_strided_f32(
                &ws.q[..sd],
                &ws.k[..sd],
                &ws.v[..sd],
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
                &mut ws.ctx[..sd],
                &mut ws.scores,
            );

            prepare_q4_activations_i8(&ws.ctx[..sd], d, seq_len, d, Q4_GROUP_SIZE, &mut ws.xq_buf);
            layer.o_w.linear_batch_prequant(
                &ws.ctx[..sd],
                &ws.xq_buf,
                &layer.o_b,
                &mut ws.proj[..sd],
                &mut ws.q_scratch,
            );
            add_slice_f32(&mut ws.h[..sd], &ws.proj[..sd]);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut ws.h[t * d..(t + 1) * d],
                    &layer.attn_ln_w,
                    &layer.attn_ln_b,
                    LN_EPS,
                );
            }

            prepare_q4_activations_i8(&ws.h[..sd], d, seq_len, d, Q4_GROUP_SIZE, &mut ws.xq_buf);
            layer.ffn_up_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                &layer.ffn_up_b,
                &mut ws.mid[..si],
                &mut ws.q_scratch,
            );
            gelu_exact_inplace(&mut ws.mid[..si]);

            prepare_q4_activations_i8(
                &ws.mid[..si],
                inter,
                seq_len,
                inter,
                Q4_GROUP_SIZE,
                &mut ws.xq_buf,
            );
            layer.ffn_down_w.linear_batch_prequant(
                &ws.mid[..si],
                &ws.xq_buf,
                &layer.ffn_down_b,
                &mut ws.proj[..sd],
                &mut ws.q_scratch,
            );
            add_slice_f32(&mut ws.h[..sd], &ws.proj[..sd]);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut ws.h[t * d..(t + 1) * d],
                    &layer.ffn_ln_w,
                    &layer.ffn_ln_b,
                    LN_EPS,
                );
            }
        }

        // 3. CLS Pooler: tanh(W_pool * h[0] + b_pool)
        linear_vec(
            &ws.h[..d],
            d,
            &self.pooler_w,
            d,
            &self.pooler_b,
            &mut ws.pooled,
        );
        for v in &mut ws.pooled {
            *v = tanh_fast(*v);
        }

        // 4. Classifier head: W_cls * pooled + b_cls -> scalar relevance logit
        let mut logit_out = [0.0f32; 1];
        linear_vec(
            &ws.pooled,
            d,
            &self.classifier_w,
            1,
            &self.classifier_b,
            &mut logit_out,
        );
        logit_out[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_rrk1(classifier_bias: f32) -> Vec<u8> {
        let vocab_lines = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "rust", "wasm"];
        let vocab_bytes = vocab_lines.join("\n").into_bytes();
        let vocab_size = vocab_lines.len() as u32;
        let max_pos: u16 = 16;
        let hidden: u16 = 64;
        let num_layers: u16 = 1;
        let num_heads: u16 = 4;
        let intermediate: u16 = 64;

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(MiniLmPrecision::Q4Group64 as u16).to_le_bytes());
        out.extend_from_slice(&vocab_size.to_le_bytes());
        out.extend_from_slice(&max_pos.to_le_bytes());
        out.extend_from_slice(&hidden.to_le_bytes());
        out.extend_from_slice(&num_layers.to_le_bytes());
        out.extend_from_slice(&num_heads.to_le_bytes());
        out.extend_from_slice(&intermediate.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());

        out.extend_from_slice(&(vocab_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&vocab_bytes);

        let push_zero_q4 = |buf: &mut Vec<u8>, rows: usize, cols: usize| {
            let groups = cols.div_ceil(Q4_GROUP_SIZE);
            buf.resize(buf.len() + rows * groups * 2, 0);
            // Offset +8 nibble = 0x88 represents signed 0
            buf.resize(buf.len() + rows * (cols / 2), 0x88);
        };
        let push_f32_fill = |buf: &mut Vec<u8>, n: usize, val: f32| {
            for _ in 0..n {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        };

        let h = usize::from(hidden);
        let inter = usize::from(intermediate);
        // word_emb
        push_zero_q4(&mut out, vocab_size as usize, h);
        // pos_emb (f16 zeros)
        out.resize(out.len() + usize::from(max_pos) * h * 2, 0);
        // type_emb_0, type_emb_1
        push_f32_fill(&mut out, h, 0.0);
        push_f32_fill(&mut out, h, 0.25);
        // emb_ln_w, emb_ln_b
        push_f32_fill(&mut out, h, 1.0);
        push_f32_fill(&mut out, h, 0.0);

        // 1 layer
        for _ in 0..4 {
            push_zero_q4(&mut out, h, h);
            push_f32_fill(&mut out, h, 0.0);
        }
        push_f32_fill(&mut out, h, 1.0);
        push_f32_fill(&mut out, h, 0.0);
        push_zero_q4(&mut out, inter, h);
        push_f32_fill(&mut out, inter, 0.0);
        push_zero_q4(&mut out, h, inter);
        push_f32_fill(&mut out, h, 0.0);
        push_f32_fill(&mut out, h, 1.0);
        push_f32_fill(&mut out, h, 0.0);

        // pooler_w (f16 zeros), pooler_b (f32 zeros)
        out.resize(out.len() + h * h * 2, 0);
        push_f32_fill(&mut out, h, 0.0);
        // classifier_w (f32 zeros), classifier_b
        push_f32_fill(&mut out, h, 0.0);
        out.extend_from_slice(&classifier_bias.to_le_bytes());

        out
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(MiniLmRerankerEngine::from_bytes(b"NOPE").is_err());
        assert!(MiniLmRerankerEngine::from_bytes(b"RRK1\x02\x00").is_err());
    }

    #[test]
    fn synthetic_roundtrip_and_batch_consistency() {
        let blob = build_synthetic_rrk1(1.25);
        let parsed = MiniLmRerankerEngine::from_bytes(&blob);
        assert!(parsed.is_ok());
        if let Ok(eng) = parsed {
            assert_eq!(eng.hidden_size(), 64);
            assert_eq!(eng.num_layers(), 1);
            let (ids, types) = eng.tokenize_pair("rust", "wasm", 16);
            assert_eq!(ids, vec![2, 4, 3, 5, 3]);
            assert_eq!(types, vec![0, 0, 0, 1, 1]);
            let single = eng.score("rust", "wasm", 16);
            assert!((single - 1.25).abs() < 1e-5);
            let batch = eng.rerank_newline_sep("rust", "wasm\nrust", 16);
            assert_eq!(batch.len(), 2);
            assert!((batch[0] - single).abs() < 1e-5);
            assert!((MiniLmRerankerEngine::sigmoid(0.0) - 0.5).abs() < 1e-5);
        }
    }

    #[test]
    fn real_checkpoint_ranks_relevant_passage_first() {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/minilm_l6_reranker_q4.rerank");
        let Ok(bytes) = std::fs::read(&model_path) else {
            return;
        };
        let eng = match MiniLmRerankerEngine::from_bytes(&bytes) {
            Ok(e) => e,
            Err(e) => panic!("failed to load real .rerank checkpoint: {e}"),
        };
        let query = "How does WebAssembly SIMD accelerate browser AI inference?";
        let docs = [
            "WebAssembly SIMD128 and Relaxed-SIMD vectorize 4-wide float32 and 16-wide int8 dot products directly in the browser, accelerating neural network matrix multiplications without plugins.",
            "Running machine learning models locally in browsers using Rust compiled to WebAssembly avoids server round-trips and keeps user data private.",
            "WebAssembly is a portable binary instruction format for a stack-based virtual machine designed as a compilation target for programming languages.",
            "To make fluffy scrambled eggs, whisk the eggs with a pinch of salt and cook slowly over low heat in a buttered non-stick skillet.",
            "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, extending from the Arctic Ocean in the north to the Southern Ocean in the south.",
        ];
        // PyTorch FP32 reference logits from `convert_minilm.py`
        let fp32_ref: [f32; 5] = [3.5619, -4.9218, -2.9035, -11.4202, -11.4624];
        let logits = eng.rerank_slices(query, &docs, 256);
        assert_eq!(logits.len(), 5);
        // Relevant passage (index 0) must clearly win with huge logit margin
        assert!(
            logits[0] > 2.5,
            "expected strong positive logit for relevant passage, got {}",
            logits[0]
        );
        assert!(
            logits[0] > logits[3] + 10.0 && logits[0] > logits[4] + 10.0,
            "expected >10 logit margin over distractors: {:?}",
            logits
        );
        // Verify Pearson correlation >= 0.99 against PyTorch FP32 reference
        let mean_x = fp32_ref.iter().sum::<f32>() / 5.0;
        let mean_y = logits.iter().sum::<f32>() / 5.0;
        let mut num = 0.0f32;
        let mut dx2 = 0.0f32;
        let mut dy2 = 0.0f32;
        for (&x, &y) in fp32_ref.iter().zip(logits.iter()) {
            num += (x - mean_x) * (y - mean_y);
            dx2 += (x - mean_x) * (x - mean_x);
            dy2 += (y - mean_y) * (y - mean_y);
        }
        let corr = num / (dx2 * dy2).sqrt();
        assert!(
            corr >= 0.99,
            "expected Rust Q4 vs PyTorch FP32 Pearson corr >= 0.99, got {corr:.6} (logits={logits:?})"
        );
        // Verify exact ranking matches PyTorch FP32: [0, 2, 1, 3, 4]
        let mut order: Vec<usize> = (0..5).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        assert_eq!(order, vec![0, 2, 1, 3, 4]);

        // Verify batch vs single & newline-separated parity
        let single = eng.score(query, docs[0], 256);
        assert!(
            (single - logits[0]).abs() < 1e-5,
            "batch vs single mismatch: {single} vs {}",
            logits[0]
        );
        let nl = eng.rerank_newline_sep(query, &docs.join("\n"), 256);
        assert_eq!(nl.len(), 5);
        for (a, b) in nl.iter().zip(logits.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
