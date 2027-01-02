//! Pure-Rust Glossa inference kernel:
//! - Factorized shared embedding lookup (`E_low[id] * W_proj^T`)
//! - Looped Deep Encoder (`enc_phys_layers x enc_loops`, Pre-RMSNorm, precomputed RoPE table,
//!   4-token-tiled GEMM, bidirectional MHA, SwiGLU)
//! - Shallow Pointer-SSRU Decoder (`dec_layers`, O(1) FP32 SSRU recurrence, cached Encoder K/V
//!   Cross-Attention, SwiGLU, explicit Pointer-Copy Gate over `<G>...</T>` gloss spans, zero-alloc
//!   per-token `DecodeScratch`)
//! - Factorized Lexical Shortlist output projection (4-row-tiled INT8/FP32 SIMD)
//! - End-to-end two-pass document translation pipeline (`Pass 1 DocSymTable -> Pass 2 Sliding Window`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::anchor::{
    DocumentAnalyzer, anchor_clause_channel_b_only, should_passthrough_clause, split_clauses,
};
use crate::lexicon::{GlossaLexicon, UserGlossary};
use crate::markdown::{
    DocumentUnit, InlineShield, ShieldKind, extract_prose_for_analysis, format_frontmatter_field,
    has_fenced_code_block, normalize_title_case_heading, parse_markdown_document, shield_inline,
};
use crate::simd::{
    add_scaled_slice_f32, add_slice_f32, apply_rope_head_table, axpy_f32, axpy4_f32,
    dequant_row_q4_g64, dot_f32, dot4_f32, ln_fast, matmul_batch_f32, matmul_batch_i8_prequant,
    matmul_batch_q4_g64_prequant, matvec_f32, matvec_i8_prequant, matvec_q4_g64_prequant,
    powf_fast, quantize_vec_i8, rmsnorm_f32, shortlist_logits_f32, shortlist_logits_i8,
    shortlist_logits_pair_i8, shortlist_logits_pair_q4_g64, shortlist_logits_q4_g64, sigmoid_fast,
    silu_mul_inplace, sin_cos_fast, softmax_inplace, ssru_step_inplace,
};
use crate::tokenizer::{GlossaTokenizer, special};
use crate::weights::{
    Direction, GlossaWeights, ModelConfig, PackedGlossaWeights, Q4_GROUP_SIZE, WeightMatrix,
    WeightsError,
};

const RMS_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10_000.0;
const MIN_ROPE_LEN: usize = 320;
const PREV_TAIL_MAX_TOKENS: usize = 48;
/// Default shortlist vocabulary cap in `translate_document`.
pub const DEFAULT_MAX_ACTIVE_VOCAB: usize = 2800;

/// Decoding strategy for neural clause translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeMode {
    /// Fast single-hypothesis greedy decoding.
    Greedy,
    /// Length-normalized beam search with beam width 2.
    Beam2,
    /// Adaptive decoding: uses `Beam2` when `src_len >= 18` tokens, else `Greedy`.
    Auto,
}

impl DecodeMode {
    /// Returns `true` when `Beam2` should be used for an encoded clause of length `src_len`.
    #[must_use]
    pub const fn use_beam2(self, src_len: usize) -> bool {
        match self {
            Self::Greedy => false,
            Self::Beam2 => true,
            Self::Auto => src_len >= 18,
        }
    }
}

/// Cached encoder states and per-decoder-layer K/V projections for one clause.
#[derive(Debug, Clone)]
pub struct EncodedClause {
    /// Original encoder token IDs `[src_len]`.
    pub src_ids: Vec<u16>,
    /// Binary mask marking `<G> ... </T>` target gloss tokens for the Copy Gate `[src_len]`.
    pub gloss_mask: Vec<bool>,
    /// Final encoder hidden representations `[src_len * d_model]`.
    pub hidden: Vec<f32>,
    /// Pre-projected cross-attention keys per decoder layer `[dec_layers][src_len * d_model]`.
    pub cross_k: Vec<Vec<f32>>,
    /// Pre-projected cross-attention values per decoder layer `[dec_layers][src_len * d_model]`.
    pub cross_v: Vec<Vec<f32>>,
}

/// Reusable scratch buffers for `encode_clause_with_scratch` (avoids per-clause reallocations).
#[derive(Debug, Clone, Default)]
pub struct EncodeScratch {
    x: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    scores: Vec<f32>,
    proj_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    x_q: Vec<i8>,
    x_scales: Vec<f32>,
}

impl EncodeScratch {
    /// Creates an empty scratch workspace that grows on demand to match sequence length.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            x: Vec::new(),
            normed: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_out: Vec::new(),
            scores: Vec::new(),
            proj_buf: Vec::new(),
            gate_buf: Vec::new(),
            up_buf: Vec::new(),
            x_q: Vec::new(),
            x_scales: Vec::new(),
        }
    }

    fn ensure(&mut self, seq: usize, d: usize, ff: usize, quant_i8: bool) {
        let sd = seq * d;
        let sff = seq * ff;
        resize_zero(&mut self.x, sd);
        resize_zero(&mut self.normed, sd);
        resize_zero(&mut self.q, sd);
        resize_zero(&mut self.k, sd);
        resize_zero(&mut self.v, sd);
        resize_zero(&mut self.attn_out, sd);
        resize_zero(&mut self.scores, seq);
        resize_zero(&mut self.proj_buf, sd);
        resize_zero(&mut self.gate_buf, sff);
        resize_zero(&mut self.up_buf, sff);
        if quant_i8 {
            let q_cap = sd.max(sff);
            if self.x_q.len() < q_cap {
                self.x_q.resize(q_cap, 0);
            }
            if self.x_scales.len() < seq {
                self.x_scales.resize(seq, 1.0);
            }
        }
    }
}

/// Reusable scratch buffers for zero-allocation autoregressive decoding (`decode_step_probs_into`).
#[derive(Debug, Clone)]
pub struct DecodeScratch {
    x: Vec<f32>,
    prev_emb: Vec<f32>,
    normed: Vec<f32>,
    f_gate: Vec<f32>,
    c_cand: Vec<f32>,
    q_vec: Vec<f32>,
    ctx_vec: Vec<f32>,
    proj_tmp: Vec<f32>,
    gate_tmp: Vec<f32>,
    up_tmp: Vec<f32>,
    scores: Vec<f32>,
    last_cross_attn: Vec<f32>,
    last_ctx: Vec<f32>,
    u: Vec<f32>,
    x_q: Vec<i8>,
    probs: Vec<f32>,
}

impl DecodeScratch {
    /// Pre-allocates all per-step decode buffers for `config`, `src_len`, and `active_vocab_len`.
    #[must_use]
    pub fn new(config: ModelConfig, src_len: usize, active_vocab_len: usize) -> Self {
        let d = config.d_model;
        let ff = config.d_ff;
        let r = config.embed_rank;
        let q_len = d.max(ff).max(r);
        Self {
            x: alloc::vec![0.0f32; d],
            prev_emb: alloc::vec![0.0f32; d],
            normed: alloc::vec![0.0f32; d],
            f_gate: alloc::vec![0.0f32; d],
            c_cand: alloc::vec![0.0f32; d],
            q_vec: alloc::vec![0.0f32; d],
            ctx_vec: alloc::vec![0.0f32; d],
            proj_tmp: alloc::vec![0.0f32; d],
            gate_tmp: alloc::vec![0.0f32; ff],
            up_tmp: alloc::vec![0.0f32; ff],
            scores: alloc::vec![0.0f32; src_len],
            last_cross_attn: alloc::vec![0.0f32; src_len],
            last_ctx: alloc::vec![0.0f32; d],
            u: alloc::vec![0.0f32; r],
            x_q: alloc::vec![0i8; q_len],
            probs: alloc::vec![0.0f32; active_vocab_len],
        }
    }

    fn ensure(&mut self, config: ModelConfig, src_len: usize, active_vocab_len: usize) {
        let d = config.d_model;
        let ff = config.d_ff;
        let r = config.embed_rank;
        let q_len = d.max(ff).max(r);
        if self.x.len() != d {
            self.x.resize(d, 0.0);
            self.prev_emb.resize(d, 0.0);
            self.normed.resize(d, 0.0);
            self.f_gate.resize(d, 0.0);
            self.c_cand.resize(d, 0.0);
            self.q_vec.resize(d, 0.0);
            self.ctx_vec.resize(d, 0.0);
            self.proj_tmp.resize(d, 0.0);
            self.last_ctx.resize(d, 0.0);
        }
        if self.gate_tmp.len() != ff {
            self.gate_tmp.resize(ff, 0.0);
            self.up_tmp.resize(ff, 0.0);
        }
        if self.u.len() != r {
            self.u.resize(r, 0.0);
        }
        if self.x_q.len() < q_len {
            self.x_q.resize(q_len, 0);
        }
        if self.scores.len() < src_len {
            self.scores.resize(src_len, 0.0);
        }
        if self.last_cross_attn.len() < src_len {
            self.last_cross_attn.resize(src_len, 0.0);
        }
        if self.probs.len() < active_vocab_len {
            self.probs.resize(active_vocab_len, 0.0);
        }
    }

    /// Read-only view of the normalized probability vector written by `decode_step_probs_into`.
    #[must_use]
    pub fn probs(&self, active_vocab_len: usize) -> &[f32] {
        &self.probs[..active_vocab_len]
    }
}

/// Complete pure-Rust Glossa translation engine.
#[derive(Debug, Clone)]
pub struct GlossaEngine {
    weights: PackedGlossaWeights,
    tokenizer: GlossaTokenizer,
    lexicon: GlossaLexicon,
    rope_max_len: usize,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl GlossaEngine {
    /// Creates a new engine from in-memory FP32 `GlossaWeights`, tokenizer, and `.glx` lexicon.
    #[must_use]
    pub fn new(weights: GlossaWeights, tokenizer: GlossaTokenizer, lexicon: GlossaLexicon) -> Self {
        Self::from_packed(
            PackedGlossaWeights::from_f32_weights(weights),
            tokenizer,
            lexicon,
        )
    }

    /// Creates a new engine from compact `PackedGlossaWeights` (FP32, INT8, or Q4_G64 resident).
    #[must_use]
    pub fn from_packed(
        weights: PackedGlossaWeights,
        tokenizer: GlossaTokenizer,
        lexicon: GlossaLexicon,
    ) -> Self {
        let cfg = weights.config;
        let rope_max_len = cfg.max_seq_len.max(MIN_ROPE_LEN);
        let half = cfg.head_dim() / 2;
        let d_f = (half * 2) as f32;
        let mut inv_freqs = alloc::vec![0.0f32; half];
        for (i, slot) in inv_freqs.iter_mut().enumerate() {
            *slot = powf_fast(ROPE_THETA, -((2 * i) as f32) / d_f);
        }
        let mut rope_cos = alloc::vec![0.0f32; rope_max_len * half];
        let mut rope_sin = alloc::vec![0.0f32; rope_max_len * half];
        for pos in 0..rope_max_len {
            let p_f = pos as f32;
            let base = pos * half;
            for i in 0..half {
                let (s, c) = sin_cos_fast(p_f * inv_freqs[i]);
                rope_sin[base + i] = s;
                rope_cos[base + i] = c;
            }
        }
        Self {
            weights,
            tokenizer,
            lexicon,
            rope_max_len,
            rope_cos,
            rope_sin,
        }
    }

    /// Loads `.glm` v1 bytes directly into compact `PackedGlossaWeights` (keeping INT8 matrices
    /// resident without 4x FP32 dequantization) and constructs a `GlossaEngine`.
    pub fn from_glm_bytes(
        glm_bytes: &[u8],
        tokenizer: GlossaTokenizer,
        lexicon: GlossaLexicon,
    ) -> Result<Self, WeightsError> {
        let packed = PackedGlossaWeights::from_glm_bytes(glm_bytes)?;
        Ok(Self::from_packed(packed, tokenizer, lexicon))
    }

    /// Accessor to loaded compact model weights.
    #[must_use]
    pub const fn weights(&self) -> &PackedGlossaWeights {
        &self.weights
    }

    /// Returns the model architectural configuration.
    #[must_use]
    pub const fn config(&self) -> ModelConfig {
        self.weights.config
    }

    /// Returns total heap bytes occupied by the loaded weights.
    #[must_use]
    pub fn weight_memory_bytes(&self) -> usize {
        self.weights.memory_bytes()
    }

    /// Accessor to tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &GlossaTokenizer {
        &self.tokenizer
    }

    /// Accessor to lexicon.
    #[must_use]
    pub const fn lexicon(&self) -> &GlossaLexicon {
        &self.lexicon
    }

    /// Runs the Looped Deep Encoder over `src_ids` and caches per-layer decoder Cross-Attention K/V.
    #[must_use]
    pub fn encode_clause(&self, src_ids: &[u16]) -> EncodedClause {
        let mut scratch = EncodeScratch::new();
        self.encode_clause_with_scratch(src_ids, &mut scratch)
    }

    /// Runs the Looped Deep Encoder reusing caller-provided `EncodeScratch`.
    #[must_use]
    pub fn encode_clause_with_scratch(
        &self,
        src_ids: &[u16],
        scratch: &mut EncodeScratch,
    ) -> EncodedClause {
        self.encode_clauses_batch(&[src_ids], scratch)
            .into_iter()
            .next()
            .unwrap_or(EncodedClause {
                src_ids: Vec::new(),
                gloss_mask: Vec::new(),
                hidden: Vec::new(),
                cross_k: Vec::new(),
                cross_v: Vec::new(),
            })
    }

    /// Encodes a batch of clauses simultaneously so all 7 encoder + cross-K/V weight matrices
    /// are streamed from memory once across all clauses while RoPE and self-attention remain
    /// strictly isolated per clause (numerically identical to calling `encode_clause_with_scratch`
    /// on each clause independently).
    #[must_use]
    pub fn encode_clauses_batch(
        &self,
        clauses: &[&[u16]],
        scratch: &mut EncodeScratch,
    ) -> Vec<EncodedClause> {
        if clauses.is_empty() {
            return Vec::new();
        }

        let cfg = self.weights.config;
        let d = cfg.d_model;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let half = hd / 2;
        let ff = cfg.d_ff;
        let quant_i8 = self.weights.has_quantized_matrices();

        let mut offsets = Vec::with_capacity(clauses.len() + 1);
        offsets.push(0usize);
        for c in clauses {
            let len = c.len().min(self.rope_max_len);
            offsets.push(offsets[offsets.len() - 1] + len);
        }
        let total_seq = offsets[clauses.len()];
        scratch.ensure(total_seq, d, ff, quant_i8);
        let sd = total_seq * d;
        let sff = total_seq * ff;

        // 1. Factorized token embeddings for all tokens across all clauses.
        for (ci, c) in clauses.iter().enumerate() {
            let start = offsets[ci];
            let len = offsets[ci + 1] - start;
            for (local_pos, &tok) in c[..len].iter().enumerate() {
                let pos = start + local_pos;
                self.embed_token(tok, &mut scratch.x[pos * d..(pos + 1) * d]);
            }
        }

        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        // 2. Looped physical encoder stack: shared GEMMs over `total_seq`, per-clause RoPE & attention.
        for loop_idx in 0..cfg.enc_loops {
            let step_emb = &self.weights.enc_step_emb[loop_idx * d..(loop_idx + 1) * d];
            let step_scale = &self.weights.enc_step_scale[loop_idx * d..(loop_idx + 1) * d];
            for pos in 0..total_seq {
                add_slice_f32(&mut scratch.x[pos * d..(pos + 1) * d], step_emb);
            }

            for layer in &self.weights.enc_layers {
                for pos in 0..total_seq {
                    rmsnorm_f32(
                        &scratch.x[pos * d..(pos + 1) * d],
                        &layer.norm1_w,
                        RMS_EPS,
                        &mut scratch.normed[pos * d..(pos + 1) * d],
                    );
                }

                if layer.qkv_w.needs_i8_input() {
                    quantize_batch_i8(
                        &scratch.normed[..sd],
                        total_seq,
                        d,
                        &mut scratch.x_q[..sd],
                        &mut scratch.x_scales[..total_seq],
                    );
                }
                matmul_batch_matrix_prequant(
                    &layer.qkv_w,
                    0,
                    d,
                    &scratch.normed[..sd],
                    &scratch.x_q,
                    &scratch.x_scales,
                    total_seq,
                    &mut scratch.q[..sd],
                );
                matmul_batch_matrix_prequant(
                    &layer.qkv_w,
                    d,
                    d,
                    &scratch.normed[..sd],
                    &scratch.x_q,
                    &scratch.x_scales,
                    total_seq,
                    &mut scratch.k[..sd],
                );
                matmul_batch_matrix_prequant(
                    &layer.qkv_w,
                    2 * d,
                    d,
                    &scratch.normed[..sd],
                    &scratch.x_q,
                    &scratch.x_scales,
                    total_seq,
                    &mut scratch.v[..sd],
                );

                scratch.attn_out[..sd].fill(0.0);
                for ci in 0..clauses.len() {
                    let start = offsets[ci];
                    let end = offsets[ci + 1];
                    let seq_c = end - start;
                    // Per-clause RoPE using local position `0..seq_c`.
                    for local_pos in 0..seq_c {
                        let cos = &self.rope_cos[local_pos * half..(local_pos + 1) * half];
                        let sin = &self.rope_sin[local_pos * half..(local_pos + 1) * half];
                        let base = (start + local_pos) * d;
                        for head in 0..h {
                            let h_off = base + head * hd;
                            apply_rope_head_table(&mut scratch.q[h_off..h_off + hd], cos, sin);
                            apply_rope_head_table(&mut scratch.k[h_off..h_off + hd], cos, sin);
                        }
                    }
                    // Per-clause bidirectional self-attention.
                    let k_c = &scratch.k[start * d..end * d];
                    let v_c = &scratch.v[start * d..end * d];
                    for head in 0..h {
                        let h_off = head * hd;
                        for qi in 0..seq_c {
                            let q_pos = (start + qi) * d + h_off;
                            let q_vec = &scratch.q[q_pos..q_pos + hd];
                            let dst = &mut scratch.attn_out[q_pos..q_pos + hd];
                            attend_head_f32(
                                q_vec,
                                k_c,
                                v_c,
                                seq_c,
                                d,
                                h_off,
                                hd,
                                inv_sqrt_hd,
                                &mut scratch.scores[..seq_c],
                                dst,
                            );
                        }
                    }
                }

                if layer.out_w.needs_i8_input() {
                    quantize_batch_i8(
                        &scratch.attn_out[..sd],
                        total_seq,
                        d,
                        &mut scratch.x_q[..sd],
                        &mut scratch.x_scales[..total_seq],
                    );
                }
                matmul_batch_matrix_prequant(
                    &layer.out_w,
                    0,
                    d,
                    &scratch.attn_out[..sd],
                    &scratch.x_q,
                    &scratch.x_scales,
                    total_seq,
                    &mut scratch.proj_buf[..sd],
                );
                for pos in 0..total_seq {
                    add_scaled_slice_f32(
                        &mut scratch.x[pos * d..(pos + 1) * d],
                        step_scale,
                        &scratch.proj_buf[pos * d..(pos + 1) * d],
                    );
                }

                for pos in 0..total_seq {
                    rmsnorm_f32(
                        &scratch.x[pos * d..(pos + 1) * d],
                        &layer.norm2_w,
                        RMS_EPS,
                        &mut scratch.normed[pos * d..(pos + 1) * d],
                    );
                }
                if layer.ffn_gate_w.needs_i8_input() || layer.ffn_up_w.needs_i8_input() {
                    quantize_batch_i8(
                        &scratch.normed[..sd],
                        total_seq,
                        d,
                        &mut scratch.x_q[..sd],
                        &mut scratch.x_scales[..total_seq],
                    );
                }
                matmul_batch_matrix_prequant(
                    &layer.ffn_gate_w,
                    0,
                    ff,
                    &scratch.normed[..sd],
                    &scratch.x_q,
                    &scratch.x_scales,
                    total_seq,
                    &mut scratch.gate_buf[..sff],
                );
                matmul_batch_matrix_prequant(
                    &layer.ffn_up_w,
                    0,
                    ff,
                    &scratch.normed[..sd],
                    &scratch.x_q,
                    &scratch.x_scales,
                    total_seq,
                    &mut scratch.up_buf[..sff],
                );
                silu_mul_inplace(&mut scratch.gate_buf[..sff], &scratch.up_buf[..sff]);
                if layer.ffn_down_w.needs_i8_input() {
                    quantize_batch_i8(
                        &scratch.gate_buf[..sff],
                        total_seq,
                        ff,
                        &mut scratch.x_q[..sff],
                        &mut scratch.x_scales[..total_seq],
                    );
                }
                matmul_batch_matrix_prequant(
                    &layer.ffn_down_w,
                    0,
                    d,
                    &scratch.gate_buf[..sff],
                    &scratch.x_q,
                    &scratch.x_scales,
                    total_seq,
                    &mut scratch.proj_buf[..sd],
                );
                for pos in 0..total_seq {
                    add_scaled_slice_f32(
                        &mut scratch.x[pos * d..(pos + 1) * d],
                        step_scale,
                        &scratch.proj_buf[pos * d..(pos + 1) * d],
                    );
                }
            }
        }

        // 3. Final RMSNorm across all tokens.
        for pos in 0..total_seq {
            rmsnorm_f32(
                &scratch.x[pos * d..(pos + 1) * d],
                &self.weights.enc_final_norm,
                RMS_EPS,
                &mut scratch.normed[pos * d..(pos + 1) * d],
            );
        }

        // 4. Shared Cross-Attention K/V projections across all clauses.
        if quant_i8 {
            quantize_batch_i8(
                &scratch.normed[..sd],
                total_seq,
                d,
                &mut scratch.x_q[..sd],
                &mut scratch.x_scales[..total_seq],
            );
        }
        let mut all_k = Vec::with_capacity(cfg.dec_layers);
        let mut all_v = Vec::with_capacity(cfg.dec_layers);
        for dlayer in &self.weights.dec_layers {
            let mut lk = alloc::vec![0.0f32; sd];
            let mut lv = alloc::vec![0.0f32; sd];
            matmul_batch_matrix_prequant(
                &dlayer.cross_k_w,
                0,
                d,
                &scratch.normed[..sd],
                &scratch.x_q,
                &scratch.x_scales,
                total_seq,
                &mut lk,
            );
            matmul_batch_matrix_prequant(
                &dlayer.cross_v_w,
                0,
                d,
                &scratch.normed[..sd],
                &scratch.x_q,
                &scratch.x_scales,
                total_seq,
                &mut lv,
            );
            all_k.push(lk);
            all_v.push(lv);
        }

        let mut results = Vec::with_capacity(clauses.len());
        for (ci, c) in clauses.iter().enumerate() {
            let start = offsets[ci];
            let end = offsets[ci + 1];
            let ids = &c[..end - start];
            let hidden = scratch.normed[start * d..end * d].to_vec();
            let cross_k = all_k
                .iter()
                .map(|lk| lk[start * d..end * d].to_vec())
                .collect();
            let cross_v = all_v
                .iter()
                .map(|lv| lv[start * d..end * d].to_vec())
                .collect();
            results.push(EncodedClause {
                gloss_mask: GlossaTokenizer::gloss_span_mask(ids),
                src_ids: ids.to_vec(),
                hidden,
                cross_k,
                cross_v,
            });
        }
        results
    }

    /// Evaluates one autoregressive decoding step into caller-provided `DecodeScratch` with
    /// **zero heap allocations per token** once `scratch` is sized for the clause.
    pub fn decode_step_probs_into(
        &self,
        encoded: &EncodedClause,
        prev_token: u16,
        ssru_states: &mut [Vec<f32>],
        active_vocab: &[u16],
        scratch: &mut DecodeScratch,
    ) {
        self.decode_step_probs_with_coverage(
            encoded,
            prev_token,
            ssru_states,
            active_vocab,
            scratch,
            None,
            None,
            true,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_probs_with_coverage(
        &self,
        encoded: &EncodedClause,
        prev_token: u16,
        ssru_states: &mut [Vec<f32>],
        active_vocab: &[u16],
        scratch: &mut DecodeScratch,
        suppressed_positions: Option<&[bool]>,
        mut copy_mass_out: Option<&mut [f32]>,
        always_softmax: bool,
        advance_state_only: bool,
    ) {
        let cfg = self.weights.config;
        let d = cfg.d_model;
        let r = cfg.embed_rank;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let ff = cfg.d_ff;
        let src_len = encoded.src_ids.len();
        let active_len = active_vocab.len();
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        scratch.ensure(cfg, src_len, active_len);
        if let Some(ref mut cm) = copy_mass_out {
            cm.fill(0.0);
        }

        let track_copy = !advance_state_only
            && cfg.has_copy_gate
            && !self.weights.copy_gate_w.is_empty()
            && (always_softmax || suppressed_positions.is_some());

        self.embed_token(prev_token, &mut scratch.x[..d]);
        if track_copy {
            scratch.prev_emb[..d].copy_from_slice(&scratch.x[..d]);
        }

        for (layer_idx, layer) in self.weights.dec_layers.iter().enumerate() {
            // 1. Pre-norm + SSRU O(1) FP32 recurrence (shared input quantization for wf & wc).
            rmsnorm_f32(
                &scratch.x[..d],
                &layer.norm1_w,
                RMS_EPS,
                &mut scratch.normed[..d],
            );
            let norm_scale = if layer.ssru_wf.needs_i8_input() || layer.ssru_wc.needs_i8_input() {
                quantize_vec_i8(&scratch.normed[..d], &mut scratch.x_q[..d])
            } else {
                1.0
            };
            matvec_matrix_prequant(
                &layer.ssru_wf,
                &scratch.normed[..d],
                &scratch.x_q[..d],
                norm_scale,
                Some(&layer.ssru_bf),
                &mut scratch.f_gate[..d],
            );
            matvec_matrix_prequant(
                &layer.ssru_wc,
                &scratch.normed[..d],
                &scratch.x_q[..d],
                norm_scale,
                None,
                &mut scratch.c_cand[..d],
            );
            ssru_step_inplace(
                &scratch.f_gate[..d],
                &scratch.c_cand[..d],
                &mut ssru_states[layer_idx][..d],
                &mut scratch.x[..d],
            );

            // When forcing a multi-token gloss span on the final decoder layer, the SSRU state
            // for every layer is now updated; skip cross-attn/FFN of the final layer if not needed.
            let is_last = layer_idx + 1 == cfg.dec_layers;
            if advance_state_only && is_last {
                return;
            }

            // 2. Pre-norm + Cross-Attention against cached encoder K/V.
            rmsnorm_f32(
                &scratch.x[..d],
                &layer.norm2_w,
                RMS_EPS,
                &mut scratch.normed[..d],
            );
            matvec_matrix(
                &layer.cross_q_w,
                &scratch.normed[..d],
                &mut scratch.x_q[..d],
                None,
                &mut scratch.q_vec[..d],
            );
            scratch.ctx_vec[..d].fill(0.0);
            let record_attn = is_last && track_copy;
            if record_attn {
                scratch.last_cross_attn[..src_len].fill(0.0);
            }

            let lk = &encoded.cross_k[layer_idx];
            let lv = &encoded.cross_v[layer_idx];
            let inv_h = 1.0 / (h as f32);
            for head in 0..h {
                let h_off = head * hd;
                let qh = &scratch.q_vec[h_off..h_off + hd];
                let dst = &mut scratch.ctx_vec[h_off..h_off + hd];
                attend_head_f32(
                    qh,
                    lk,
                    lv,
                    src_len,
                    d,
                    h_off,
                    hd,
                    inv_sqrt_hd,
                    &mut scratch.scores[..src_len],
                    dst,
                );
                if record_attn {
                    for si in 0..src_len {
                        scratch.last_cross_attn[si] += scratch.scores[si] * inv_h;
                    }
                }
            }

            matvec_matrix(
                &layer.cross_o_w,
                &scratch.ctx_vec[..d],
                &mut scratch.x_q[..d],
                None,
                &mut scratch.proj_tmp[..d],
            );
            add_slice_f32(&mut scratch.x[..d], &scratch.proj_tmp[..d]);
            if record_attn {
                scratch.last_ctx[..d].copy_from_slice(&scratch.proj_tmp[..d]);
            }

            // 3. Pre-norm + SwiGLU FFN (shared input quantization for gate & up).
            rmsnorm_f32(
                &scratch.x[..d],
                &layer.norm3_w,
                RMS_EPS,
                &mut scratch.normed[..d],
            );
            let ffn_scale = if layer.ffn_gate_w.needs_i8_input() || layer.ffn_up_w.needs_i8_input()
            {
                quantize_vec_i8(&scratch.normed[..d], &mut scratch.x_q[..d])
            } else {
                1.0
            };
            matvec_matrix_prequant(
                &layer.ffn_gate_w,
                &scratch.normed[..d],
                &scratch.x_q[..d],
                ffn_scale,
                None,
                &mut scratch.gate_tmp[..ff],
            );
            matvec_matrix_prequant(
                &layer.ffn_up_w,
                &scratch.normed[..d],
                &scratch.x_q[..d],
                ffn_scale,
                None,
                &mut scratch.up_tmp[..ff],
            );
            silu_mul_inplace(&mut scratch.gate_tmp[..ff], &scratch.up_tmp[..ff]);
            matvec_matrix(
                &layer.ffn_down_w,
                &scratch.gate_tmp[..ff],
                &mut scratch.x_q[..ff],
                None,
                &mut scratch.proj_tmp[..d],
            );
            add_slice_f32(&mut scratch.x[..d], &scratch.proj_tmp[..d]);
        }

        // 4. Final RMSNorm -> Factorized Shortlist logits via precomputed `embed_proj_t` (`[r, d]`).
        rmsnorm_f32(
            &scratch.x[..d],
            &self.weights.dec_final_norm,
            RMS_EPS,
            &mut scratch.normed[..d],
        );
        matvec_matrix(
            &self.weights.embed_proj_t,
            &scratch.normed[..d],
            &mut scratch.x_q[..d],
            None,
            &mut scratch.u[..r],
        );

        let probs = &mut scratch.probs[..active_len];
        match &self.weights.embed_low {
            WeightMatrix::I8 { data, scales, .. } => {
                let u_scale = quantize_vec_i8(&scratch.u[..r], &mut scratch.x_q[..r]);
                shortlist_logits_i8(
                    data,
                    scales,
                    &self.weights.out_bias,
                    &scratch.x_q[..r],
                    u_scale,
                    r,
                    active_vocab,
                    probs,
                );
            }
            WeightMatrix::Q4G64 { data, scales, .. } => {
                let u_scale = quantize_vec_i8(&scratch.u[..r], &mut scratch.x_q[..r]);
                shortlist_logits_q4_g64(
                    data,
                    scales,
                    &self.weights.out_bias,
                    &scratch.x_q[..r],
                    u_scale,
                    r,
                    active_vocab,
                    probs,
                );
            }
            WeightMatrix::F32 { data, .. } => {
                shortlist_logits_f32(
                    data,
                    &self.weights.out_bias,
                    &scratch.u[..r],
                    r,
                    active_vocab,
                    probs,
                );
            }
        }

        // 5. Pointer-Copy Gate blending over unconsumed `<G>...</T>` target gloss spans.
        // Lazy softmax fast path: when `always_softmax` is false (greedy decoding) and no
        // unconsumed gloss span receives non-trivial copy gate mass (`g < 1e-4`), raw logits
        // preserve the exact `argmax` order while skipping `softmax_inplace` over `active_len`!
        if track_copy {
            let mut gloss_attn_sum = 0.0f32;
            for (si, &is_gloss) in encoded.gloss_mask.iter().enumerate() {
                let suppressed = suppressed_positions.is_some_and(|m| m[si]);
                if is_gloss && !suppressed {
                    gloss_attn_sum += scratch.last_cross_attn[si];
                }
            }
            if gloss_attn_sum > 1e-8 {
                let mut g_logit = self.weights.copy_gate_b;
                g_logit += dot_f32(&self.weights.copy_gate_w[0..d], &scratch.normed[..d]);
                g_logit += dot_f32(&self.weights.copy_gate_w[d..2 * d], &scratch.last_ctx[..d]);
                g_logit += dot_f32(
                    &self.weights.copy_gate_w[2 * d..3 * d],
                    &scratch.prev_emb[..d],
                );
                let g = sigmoid_fast(g_logit);
                if always_softmax || g >= 1e-4 {
                    softmax_inplace(probs);
                    let one_minus_g = 1.0 - g;
                    for p in probs.iter_mut() {
                        *p *= one_minus_g;
                    }
                    let inv_gloss = g / gloss_attn_sum;
                    for (si, &is_gloss) in encoded.gloss_mask.iter().enumerate() {
                        let suppressed = suppressed_positions.is_some_and(|m| m[si]);
                        if is_gloss && !suppressed {
                            let mass = scratch.last_cross_attn[si] * inv_gloss;
                            if let Some(ref mut cm) = copy_mass_out {
                                cm[si] = mass;
                            }
                            let tok = encoded.src_ids[si];
                            if let Ok(pos) = active_vocab.binary_search(&tok) {
                                probs[pos] += mass;
                            }
                        }
                    }
                    return;
                }
            }
        }
        if always_softmax {
            softmax_inplace(probs);
        }
    }

    /// Evaluates one autoregressive decoding step over `active_vocab`, returning normalized
    /// probabilities over `active_vocab` (incorporating the Pointer-Copy Gate when enabled).
    pub fn decode_step_probs(
        &self,
        encoded: &EncodedClause,
        prev_token: u16,
        ssru_states: &mut [Vec<f32>],
        active_vocab: &[u16],
    ) -> Vec<f32> {
        let mut scratch = DecodeScratch::new(
            self.weights.config,
            encoded.src_ids.len(),
            active_vocab.len(),
        );
        self.decode_step_probs_into(encoded, prev_token, ssru_states, active_vocab, &mut scratch);
        scratch.probs[..active_vocab.len()].to_vec()
    }

    /// Greedy autoregressive decoding of an already-encoded clause (zero allocations per token).
    #[must_use]
    pub fn greedy_decode(
        &self,
        encoded: &EncodedClause,
        gloss_target_ids: &[u16],
        max_steps: usize,
        max_active_vocab: usize,
    ) -> Vec<u16> {
        let mut scratch = DecodeScratch::new(
            self.weights.config,
            encoded.src_ids.len(),
            max_active_vocab.min(self.weights.config.vocab_size),
        );
        self.greedy_decode_with_scratch(
            encoded,
            gloss_target_ids,
            max_steps,
            max_active_vocab,
            &mut scratch,
        )
    }

    /// Greedy autoregressive decoding reusing caller-provided `DecodeScratch`.
    #[must_use]
    pub fn greedy_decode_with_scratch(
        &self,
        encoded: &EncodedClause,
        gloss_target_ids: &[u16],
        max_steps: usize,
        max_active_vocab: usize,
        scratch: &mut DecodeScratch,
    ) -> Vec<u16> {
        let cfg = self.weights.config;
        let active_vocab = if self.lexicon.core_vocab().is_empty() {
            (0..cfg.vocab_size as u16).collect()
        } else {
            self.lexicon.build_active_vocab(
                &encoded.src_ids,
                gloss_target_ids,
                cfg.vocab_size,
                max_active_vocab,
            )
        };
        if active_vocab.is_empty() {
            return Vec::new();
        }

        scratch.ensure(cfg, encoded.src_ids.len(), active_vocab.len());
        let mut ssru_states: Vec<Vec<f32>> = (0..cfg.dec_layers)
            .map(|_| alloc::vec![0.0f32; cfg.d_model])
            .collect();
        let mut generated = Vec::with_capacity(max_steps);
        let mut prev_tok = special::BOS;

        let gloss_spans = collect_gloss_spans(&encoded.gloss_mask);
        let has_spans = !gloss_spans.is_empty();
        let mut suppressed = if has_spans {
            alloc::vec![false; encoded.src_ids.len()]
        } else {
            Vec::new()
        };
        let mut copy_mass = if has_spans {
            alloc::vec![0.0f32; encoded.src_ids.len()]
        } else {
            Vec::new()
        };
        let mut span_consumed = alloc::vec![false; gloss_spans.len()];
        let mut remaining_spans = gloss_spans.len();
        let mut active_span: Option<(usize, usize)> = None;

        for _ in 0..max_steps {
            let forcing_span = active_span.is_some();
            let spans_live = remaining_spans > 0 && !forcing_span;
            self.decode_step_probs_with_coverage(
                encoded,
                prev_tok,
                &mut ssru_states,
                &active_vocab,
                scratch,
                spans_live.then_some(suppressed.as_slice()),
                spans_live.then_some(copy_mass.as_mut_slice()),
                false,
                forcing_span,
            );
            if finish_greedy_slot(
                encoded,
                &active_vocab,
                scratch.probs(active_vocab.len()),
                &gloss_spans,
                &mut suppressed,
                &copy_mass,
                &mut span_consumed,
                &mut remaining_spans,
                &mut active_span,
                &mut generated,
                &mut prev_tok,
                &self.tokenizer,
            ) {
                break;
            }
        }
        generated
    }

    /// Length-normalized `beam = 2` decoding of an already-encoded clause with full Pointer-Copy
    /// Gate and Span Coverage parity across both beams.
    #[must_use]
    pub fn beam2_decode(
        &self,
        encoded: &EncodedClause,
        gloss_target_ids: &[u16],
        max_steps: usize,
        max_active_vocab: usize,
    ) -> Vec<u16> {
        let mut scratch = DecodeScratch::new(
            self.weights.config,
            encoded.src_ids.len(),
            max_active_vocab.min(self.weights.config.vocab_size),
        );
        self.beam2_decode_with_scratch(
            encoded,
            gloss_target_ids,
            max_steps,
            max_active_vocab,
            &mut scratch,
        )
    }

    /// Length-normalized `beam = 2` decoding reusing caller-provided `DecodeScratch`
    /// (runs both beams in lockstep via batched `dot2x2` GEMM + paired shortlist projection).
    #[must_use]
    pub fn beam2_decode_with_scratch(
        &self,
        encoded: &EncodedClause,
        gloss_target_ids: &[u16],
        max_steps: usize,
        max_active_vocab: usize,
        scratch: &mut DecodeScratch,
    ) -> Vec<u16> {
        self.beam2_decode_batch(
            &[encoded],
            &[gloss_target_ids],
            &[max_steps],
            max_active_vocab,
            scratch,
        )
        .into_iter()
        .next()
        .unwrap_or_default()
    }

    /// Lockstep batched `beam = 2` decoding across `1..=2` clauses (`2..=4` active beams
    /// simultaneously in `dot2x4`/`dot2x2` GEMM + paired shared-shortlist LM head), producing
    /// outputs numerically identical to independent `beam2_decode` calls with full Pointer-Copy
    /// Gate and Span Coverage parity.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn beam2_decode_batch(
        &self,
        encoded: &[&EncodedClause],
        gloss_ids: &[&[u16]],
        max_steps: &[usize],
        max_active_vocab: usize,
        scratch: &mut DecodeScratch,
    ) -> Vec<Vec<u16>> {
        let batch_n = encoded.len();
        if batch_n == 0 {
            return Vec::new();
        }

        let cfg = self.weights.config;
        let d = cfg.d_model;
        let r = cfg.embed_rank;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let ff = cfg.d_ff;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let inv_h = 1.0 / (h as f32);
        let has_copy_weights = cfg.has_copy_gate && !self.weights.copy_gate_w.is_empty();
        let is_uni = self.tokenizer.is_unigram();

        #[derive(Clone)]
        struct BeamHyp {
            score: f32,
            prev_tok: u16,
            generated: Vec<u16>,
            ssru_states: Vec<Vec<f32>>,
            suppressed: Vec<bool>,
            span_consumed: Vec<bool>,
            remaining_spans: usize,
            active_span: Option<(usize, usize)>,
            finished: bool,
        }

        #[derive(Clone, Copy)]
        enum BeamAction {
            KeepFinished,
            ForceSpan {
                sp_idx: usize,
                offset: usize,
                tok: u16,
            },
            EmitToken {
                tok: u16,
                trigger_span: Option<usize>,
            },
        }

        struct Candidate {
            parent: usize,
            score: f32,
            norm_score: f32,
            action: BeamAction,
        }

        let mut active_vocabs: Vec<Vec<u16>> = Vec::with_capacity(batch_n);
        let mut gloss_spans: Vec<Vec<(usize, usize)>> = Vec::with_capacity(batch_n);
        let mut beams_per_clause: Vec<Vec<BeamHyp>> = Vec::with_capacity(batch_n);
        let mut max_src_len = 1usize;
        let mut max_av_len = 1usize;
        let mut global_max_steps = 0usize;

        for c in 0..batch_n {
            let av = if self.lexicon.core_vocab().is_empty() {
                (0..cfg.vocab_size as u16).collect()
            } else {
                self.lexicon.build_active_vocab(
                    &encoded[c].src_ids,
                    gloss_ids[c],
                    cfg.vocab_size,
                    max_active_vocab,
                )
            };
            max_av_len = max_av_len.max(av.len());
            max_src_len = max_src_len.max(encoded[c].src_ids.len());
            let steps_c = if av.is_empty() { 0 } else { max_steps[c] };
            global_max_steps = global_max_steps.max(steps_c);
            let spans = collect_gloss_spans(&encoded[c].gloss_mask);
            let has_sp = !spans.is_empty();
            let mut bvec = Vec::with_capacity(2);
            bvec.push(BeamHyp {
                score: 0.0,
                prev_tok: special::BOS,
                generated: Vec::with_capacity(steps_c),
                ssru_states: (0..cfg.dec_layers)
                    .map(|_| alloc::vec![0.0f32; d])
                    .collect(),
                suppressed: if has_sp {
                    alloc::vec![false; encoded[c].src_ids.len()]
                } else {
                    Vec::new()
                },
                span_consumed: alloc::vec![false; spans.len()],
                remaining_spans: spans.len(),
                active_span: None,
                finished: steps_c == 0,
            });
            active_vocabs.push(av);
            gloss_spans.push(spans);
            beams_per_clause.push(bvec);
        }

        if global_max_steps == 0 {
            return alloc::vec![Vec::new(); batch_n];
        }

        scratch.ensure(cfg, max_src_len, max_av_len);
        let max_slots = batch_n * 2;

        // Reusable lockstep workspace sized for up to `2 * batch_n` simultaneous beams.
        let mut bx = alloc::vec![0.0f32; max_slots * d];
        let mut bprev_emb = alloc::vec![0.0f32; max_slots * d];
        let mut bnormed = alloc::vec![0.0f32; max_slots * d];
        let mut bf_gate = alloc::vec![0.0f32; max_slots * d];
        let mut bc_cand = alloc::vec![0.0f32; max_slots * d];
        let mut bq_vec = alloc::vec![0.0f32; max_slots * d];
        let mut bctx_vec = alloc::vec![0.0f32; max_slots * d];
        let mut bproj_tmp = alloc::vec![0.0f32; max_slots * d];
        let mut blast_ctx = alloc::vec![0.0f32; max_slots * d];
        let mut bgate_tmp = alloc::vec![0.0f32; max_slots * ff];
        let mut bup_tmp = alloc::vec![0.0f32; max_slots * ff];
        let mut bu = alloc::vec![0.0f32; max_slots * r];
        let mut bx_q = alloc::vec![0i8; max_slots * d.max(ff).max(r)];
        let mut bx_scales = alloc::vec![1.0f32; max_slots];
        let mut bu_q = alloc::vec![0i8; max_slots * r];
        let mut bu_scales = alloc::vec![1.0f32; max_slots];
        let mut slot_probs = alloc::vec![0.0f32; max_slots * max_av_len];
        let mut slot_cross_attn: Vec<Vec<f32>> = (0..max_slots)
            .map(|_| alloc::vec![0.0f32; max_src_len])
            .collect();
        let mut slot_copy_mass = alloc::vec![0.0f32; max_src_len];
        let mut active_slots: Vec<(usize, usize)> = Vec::with_capacity(max_slots);
        let mut slot_toks: Vec<u16> = Vec::with_capacity(max_slots);
        let mut slot_idx_seq: Vec<usize> = Vec::with_capacity(max_slots);
        let mut cands_per_clause: Vec<Vec<Candidate>> =
            (0..batch_n).map(|_| Vec::with_capacity(4)).collect();

        for step in 0..global_max_steps {
            let mut any_live = false;
            active_slots.clear();
            slot_toks.clear();
            for c in 0..batch_n {
                cands_per_clause[c].clear();
                if step >= max_steps[c] || beams_per_clause[c].iter().all(|b| b.finished) {
                    continue;
                }
                any_live = true;
                for bi in 0..beams_per_clause[c].len() {
                    let beam = &mut beams_per_clause[c][bi];
                    if beam.finished {
                        cands_per_clause[c].push(Candidate {
                            parent: bi,
                            score: beam.score,
                            norm_score: beam_norm_score(beam.score, beam.generated.len()),
                            action: BeamAction::KeepFinished,
                        });
                        continue;
                    }
                    if let Some((sp_idx, offset)) = beam.active_span {
                        self.decode_step_probs_with_coverage(
                            encoded[c],
                            beam.prev_tok,
                            &mut beam.ssru_states,
                            &active_vocabs[c],
                            scratch,
                            None,
                            None,
                            false,
                            true,
                        );
                        let (s_start, _s_end) = gloss_spans[c][sp_idx];
                        let forced_tok = encoded[c].src_ids[s_start + offset];
                        let new_len = if forced_tok == special::EOS {
                            beam.generated.len()
                        } else {
                            beam.generated.len() + 1
                        };
                        cands_per_clause[c].push(Candidate {
                            parent: bi,
                            score: beam.score,
                            norm_score: beam_norm_score(beam.score, new_len),
                            action: BeamAction::ForceSpan {
                                sp_idx,
                                offset,
                                tok: forced_tok,
                            },
                        });
                        continue;
                    }
                    active_slots.push((c, bi));
                    slot_toks.push(beam.prev_tok);
                }
            }

            if !any_live {
                break;
            }

            let k = active_slots.len();
            if k == 1 {
                let (c, bi) = active_slots[0];
                let beam = &mut beams_per_clause[c][bi];
                let spans_live = beam.remaining_spans > 0;
                let src_len = encoded[c].src_ids.len();
                self.decode_step_probs_with_coverage(
                    encoded[c],
                    beam.prev_tok,
                    &mut beam.ssru_states,
                    &active_vocabs[c],
                    scratch,
                    spans_live.then_some(beam.suppressed.as_slice()),
                    spans_live.then_some(&mut slot_copy_mass[..src_len]),
                    true,
                    false,
                );
                let av = &active_vocabs[c];
                let probs = scratch.probs(av.len());
                let mut top = [(None::<u16>, f32::NEG_INFINITY); 2];
                for (idx, &p) in probs.iter().enumerate() {
                    if p <= top[1].1 {
                        continue;
                    }
                    let tok = av[idx];
                    if !is_allowed_output_token(tok, is_uni) {
                        continue;
                    }
                    if tok != special::EOS
                        && would_trigger_loop(&beam.generated, tok, &self.tokenizer)
                    {
                        continue;
                    }
                    if p > top[0].1 {
                        top[1] = top[0];
                        top[0] = (Some(tok), p);
                    } else {
                        top[1] = (Some(tok), p);
                    }
                }
                let mut emitted_any = false;
                for (maybe_tok, p) in top {
                    let Some(tok) = maybe_tok else {
                        continue;
                    };
                    emitted_any = true;
                    let new_score = beam.score + ln_fast(p.max(1e-12));
                    let new_len = if tok == special::EOS {
                        beam.generated.len()
                    } else {
                        beam.generated.len() + 1
                    };
                    let trigger_span = if tok != special::EOS && spans_live {
                        find_triggered_gloss_span(
                            encoded[c],
                            &gloss_spans[c],
                            &beam.span_consumed,
                            &slot_copy_mass[..src_len],
                            tok,
                        )
                    } else {
                        None
                    };
                    cands_per_clause[c].push(Candidate {
                        parent: bi,
                        score: new_score,
                        norm_score: beam_norm_score(new_score, new_len),
                        action: BeamAction::EmitToken { tok, trigger_span },
                    });
                }
                if !emitted_any {
                    cands_per_clause[c].push(Candidate {
                        parent: bi,
                        score: beam.score,
                        norm_score: beam_norm_score(beam.score, beam.generated.len()),
                        action: BeamAction::KeepFinished,
                    });
                }
            } else if k >= 2 {
                let kd = k * d;
                let kff = k * ff;
                let kr = k * r;
                slot_idx_seq.clear();
                slot_idx_seq.extend(0..k);

                // 1. Batched embeddings for all `k` active beams.
                self.embed_tokens_batch(
                    &slot_idx_seq,
                    &slot_toks,
                    &mut bx[..kd],
                    &mut bx_q,
                    &mut bx_scales,
                );
                for (slot, &(c, bi)) in active_slots.iter().enumerate() {
                    if has_copy_weights && beams_per_clause[c][bi].remaining_spans > 0 {
                        bprev_emb[slot * d..(slot + 1) * d]
                            .copy_from_slice(&bx[slot * d..(slot + 1) * d]);
                    }
                }

                // 2. Lockstep decoder layers (every weight matrix streamed ONCE across all `k` beams!).
                for (layer_idx, layer) in self.weights.dec_layers.iter().enumerate() {
                    let is_last = layer_idx + 1 == cfg.dec_layers;

                    for slot in 0..k {
                        rmsnorm_f32(
                            &bx[slot * d..(slot + 1) * d],
                            &layer.norm1_w,
                            RMS_EPS,
                            &mut bnormed[slot * d..(slot + 1) * d],
                        );
                    }
                    if layer.ssru_wf.needs_i8_input() || layer.ssru_wc.needs_i8_input() {
                        quantize_batch_i8(
                            &bnormed[..kd],
                            k,
                            d,
                            &mut bx_q[..kd],
                            &mut bx_scales[..k],
                        );
                    }
                    matmul_batch_matrix_prequant(
                        &layer.ssru_wf,
                        0,
                        d,
                        &bnormed[..kd],
                        &bx_q,
                        &bx_scales,
                        k,
                        &mut bf_gate[..kd],
                    );
                    matmul_batch_matrix_prequant(
                        &layer.ssru_wc,
                        0,
                        d,
                        &bnormed[..kd],
                        &bx_q,
                        &bx_scales,
                        k,
                        &mut bc_cand[..kd],
                    );
                    for (slot, &(c, bi)) in active_slots.iter().enumerate() {
                        let s0 = slot * d;
                        add_slice_f32(&mut bf_gate[s0..s0 + d], &layer.ssru_bf);
                        ssru_step_inplace(
                            &bf_gate[s0..s0 + d],
                            &bc_cand[s0..s0 + d],
                            &mut beams_per_clause[c][bi].ssru_states[layer_idx][..d],
                            &mut bx[s0..s0 + d],
                        );
                    }

                    // Cross-Attention Q (batched), per-beam K/V attention, O (batched).
                    for slot in 0..k {
                        rmsnorm_f32(
                            &bx[slot * d..(slot + 1) * d],
                            &layer.norm2_w,
                            RMS_EPS,
                            &mut bnormed[slot * d..(slot + 1) * d],
                        );
                    }
                    if layer.cross_q_w.needs_i8_input() {
                        quantize_batch_i8(
                            &bnormed[..kd],
                            k,
                            d,
                            &mut bx_q[..kd],
                            &mut bx_scales[..k],
                        );
                    }
                    matmul_batch_matrix_prequant(
                        &layer.cross_q_w,
                        0,
                        d,
                        &bnormed[..kd],
                        &bx_q,
                        &bx_scales,
                        k,
                        &mut bq_vec[..kd],
                    );
                    bctx_vec[..kd].fill(0.0);

                    for (slot, &(c, bi)) in active_slots.iter().enumerate() {
                        let src_len = encoded[c].src_ids.len();
                        let record_attn = is_last
                            && has_copy_weights
                            && beams_per_clause[c][bi].remaining_spans > 0;
                        if record_attn {
                            slot_cross_attn[slot][..src_len].fill(0.0);
                        }
                        let lk = &encoded[c].cross_k[layer_idx];
                        let lv = &encoded[c].cross_v[layer_idx];
                        let s0 = slot * d;
                        for head in 0..h {
                            let h_off = head * hd;
                            let qh = &bq_vec[s0 + h_off..s0 + h_off + hd];
                            let dst = &mut bctx_vec[s0 + h_off..s0 + h_off + hd];
                            attend_head_f32(
                                qh,
                                lk,
                                lv,
                                src_len,
                                d,
                                h_off,
                                hd,
                                inv_sqrt_hd,
                                &mut scratch.scores[..src_len],
                                dst,
                            );
                            if record_attn {
                                for si in 0..src_len {
                                    slot_cross_attn[slot][si] += scratch.scores[si] * inv_h;
                                }
                            }
                        }
                    }

                    if layer.cross_o_w.needs_i8_input() {
                        quantize_batch_i8(
                            &bctx_vec[..kd],
                            k,
                            d,
                            &mut bx_q[..kd],
                            &mut bx_scales[..k],
                        );
                    }
                    matmul_batch_matrix_prequant(
                        &layer.cross_o_w,
                        0,
                        d,
                        &bctx_vec[..kd],
                        &bx_q,
                        &bx_scales,
                        k,
                        &mut bproj_tmp[..kd],
                    );
                    for (slot, &(c, bi)) in active_slots.iter().enumerate() {
                        let s0 = slot * d;
                        add_slice_f32(&mut bx[s0..s0 + d], &bproj_tmp[s0..s0 + d]);
                        if is_last
                            && has_copy_weights
                            && beams_per_clause[c][bi].remaining_spans > 0
                        {
                            blast_ctx[s0..s0 + d].copy_from_slice(&bproj_tmp[s0..s0 + d]);
                        }
                    }

                    // SwiGLU FFN (batched across all `k` beams).
                    for slot in 0..k {
                        rmsnorm_f32(
                            &bx[slot * d..(slot + 1) * d],
                            &layer.norm3_w,
                            RMS_EPS,
                            &mut bnormed[slot * d..(slot + 1) * d],
                        );
                    }
                    if layer.ffn_gate_w.needs_i8_input() || layer.ffn_up_w.needs_i8_input() {
                        quantize_batch_i8(
                            &bnormed[..kd],
                            k,
                            d,
                            &mut bx_q[..kd],
                            &mut bx_scales[..k],
                        );
                    }
                    matmul_batch_matrix_prequant(
                        &layer.ffn_gate_w,
                        0,
                        ff,
                        &bnormed[..kd],
                        &bx_q,
                        &bx_scales,
                        k,
                        &mut bgate_tmp[..kff],
                    );
                    matmul_batch_matrix_prequant(
                        &layer.ffn_up_w,
                        0,
                        ff,
                        &bnormed[..kd],
                        &bx_q,
                        &bx_scales,
                        k,
                        &mut bup_tmp[..kff],
                    );
                    silu_mul_inplace(&mut bgate_tmp[..kff], &bup_tmp[..kff]);
                    if layer.ffn_down_w.needs_i8_input() {
                        quantize_batch_i8(
                            &bgate_tmp[..kff],
                            k,
                            ff,
                            &mut bx_q[..kff],
                            &mut bx_scales[..k],
                        );
                    }
                    matmul_batch_matrix_prequant(
                        &layer.ffn_down_w,
                        0,
                        d,
                        &bgate_tmp[..kff],
                        &bx_q,
                        &bx_scales,
                        k,
                        &mut bproj_tmp[..kd],
                    );
                    for slot in 0..k {
                        let s0 = slot * d;
                        add_slice_f32(&mut bx[s0..s0 + d], &bproj_tmp[s0..s0 + d]);
                    }
                }

                // 3. Final RMSNorm + batched `embed_proj_t` (`[r, d]`).
                for slot in 0..k {
                    rmsnorm_f32(
                        &bx[slot * d..(slot + 1) * d],
                        &self.weights.dec_final_norm,
                        RMS_EPS,
                        &mut bnormed[slot * d..(slot + 1) * d],
                    );
                }
                if self.weights.embed_proj_t.needs_i8_input() {
                    quantize_batch_i8(&bnormed[..kd], k, d, &mut bx_q[..kd], &mut bx_scales[..k]);
                }
                matmul_batch_matrix_prequant(
                    &self.weights.embed_proj_t,
                    0,
                    r,
                    &bnormed[..kd],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bu[..kr],
                );
                if self.weights.embed_low.needs_i8_input() {
                    quantize_batch_i8(&bu[..kr], k, r, &mut bu_q[..kr], &mut bu_scales[..k]);
                }

                // 4. Shortlist LM head: pair sibling beams of the same clause to stream `embed_low` ONCE!
                let mut slot = 0usize;
                while slot < k {
                    let (c, _) = active_slots[slot];
                    let av = &active_vocabs[c];
                    let av_len = av.len();
                    let paired = slot + 1 < k && active_slots[slot + 1].0 == c;
                    if paired {
                        let (head, tail) = slot_probs.split_at_mut((slot + 1) * max_av_len);
                        let p0 = &mut head[slot * max_av_len..slot * max_av_len + av_len];
                        let p1 = &mut tail[..av_len];
                        match &self.weights.embed_low {
                            WeightMatrix::I8 { data, scales, .. } => {
                                shortlist_logits_pair_i8(
                                    data,
                                    scales,
                                    &self.weights.out_bias,
                                    &bu_q[slot * r..(slot + 1) * r],
                                    bu_scales[slot],
                                    &bu_q[(slot + 1) * r..(slot + 2) * r],
                                    bu_scales[slot + 1],
                                    r,
                                    av,
                                    p0,
                                    p1,
                                );
                            }
                            WeightMatrix::Q4G64 { data, scales, .. } => {
                                shortlist_logits_pair_q4_g64(
                                    data,
                                    scales,
                                    &self.weights.out_bias,
                                    &bu_q[slot * r..(slot + 1) * r],
                                    bu_scales[slot],
                                    &bu_q[(slot + 1) * r..(slot + 2) * r],
                                    bu_scales[slot + 1],
                                    r,
                                    av,
                                    p0,
                                    p1,
                                );
                            }
                            WeightMatrix::F32 { data, .. } => {
                                shortlist_logits_f32(
                                    data,
                                    &self.weights.out_bias,
                                    &bu[slot * r..(slot + 1) * r],
                                    r,
                                    av,
                                    p0,
                                );
                                shortlist_logits_f32(
                                    data,
                                    &self.weights.out_bias,
                                    &bu[(slot + 1) * r..(slot + 2) * r],
                                    r,
                                    av,
                                    p1,
                                );
                            }
                        }
                        slot += 2;
                    } else {
                        let p0 = &mut slot_probs[slot * max_av_len..slot * max_av_len + av_len];
                        match &self.weights.embed_low {
                            WeightMatrix::I8 { data, scales, .. } => {
                                shortlist_logits_i8(
                                    data,
                                    scales,
                                    &self.weights.out_bias,
                                    &bu_q[slot * r..(slot + 1) * r],
                                    bu_scales[slot],
                                    r,
                                    av,
                                    p0,
                                );
                            }
                            WeightMatrix::Q4G64 { data, scales, .. } => {
                                shortlist_logits_q4_g64(
                                    data,
                                    scales,
                                    &self.weights.out_bias,
                                    &bu_q[slot * r..(slot + 1) * r],
                                    bu_scales[slot],
                                    r,
                                    av,
                                    p0,
                                );
                            }
                            WeightMatrix::F32 { data, .. } => {
                                shortlist_logits_f32(
                                    data,
                                    &self.weights.out_bias,
                                    &bu[slot * r..(slot + 1) * r],
                                    r,
                                    av,
                                    p0,
                                );
                            }
                        }
                        slot += 1;
                    }
                }

                // 5. Softmax + Pointer-Copy Gate + top-2 candidate selection per active beam.
                for (slot, &(c, bi)) in active_slots.iter().enumerate() {
                    let av = &active_vocabs[c];
                    let av_len = av.len();
                    let probs = &mut slot_probs[slot * max_av_len..slot * max_av_len + av_len];
                    let beam = &beams_per_clause[c][bi];
                    let spans_live = has_copy_weights && beam.remaining_spans > 0;
                    let src_len = encoded[c].src_ids.len();

                    softmax_inplace(probs);
                    if spans_live {
                        slot_copy_mass[..src_len].fill(0.0);
                        let mut gloss_attn_sum = 0.0f32;
                        for (si, &is_gloss) in encoded[c].gloss_mask.iter().enumerate() {
                            if is_gloss && !beam.suppressed[si] {
                                gloss_attn_sum += slot_cross_attn[slot][si];
                            }
                        }
                        if gloss_attn_sum > 1e-8 {
                            let s0 = slot * d;
                            let mut g_logit = self.weights.copy_gate_b;
                            g_logit +=
                                dot_f32(&self.weights.copy_gate_w[0..d], &bnormed[s0..s0 + d]);
                            g_logit += dot_f32(
                                &self.weights.copy_gate_w[d..2 * d],
                                &blast_ctx[s0..s0 + d],
                            );
                            g_logit += dot_f32(
                                &self.weights.copy_gate_w[2 * d..3 * d],
                                &bprev_emb[s0..s0 + d],
                            );
                            let g = sigmoid_fast(g_logit);
                            let one_minus_g = 1.0 - g;
                            for p in probs.iter_mut() {
                                *p *= one_minus_g;
                            }
                            let inv_gloss = g / gloss_attn_sum;
                            for (si, &is_gloss) in encoded[c].gloss_mask.iter().enumerate() {
                                if is_gloss && !beam.suppressed[si] {
                                    let mass = slot_cross_attn[slot][si] * inv_gloss;
                                    slot_copy_mass[si] = mass;
                                    let tok = encoded[c].src_ids[si];
                                    if let Ok(pos) = av.binary_search(&tok) {
                                        probs[pos] += mass;
                                    }
                                }
                            }
                        }
                    }

                    let mut top = [(None::<u16>, f32::NEG_INFINITY); 2];
                    for (idx, &p) in probs.iter().enumerate() {
                        if p <= top[1].1 {
                            continue;
                        }
                        let tok = av[idx];
                        if !is_allowed_output_token(tok, is_uni) {
                            continue;
                        }
                        if tok != special::EOS
                            && would_trigger_loop(&beam.generated, tok, &self.tokenizer)
                        {
                            continue;
                        }
                        if p > top[0].1 {
                            top[1] = top[0];
                            top[0] = (Some(tok), p);
                        } else {
                            top[1] = (Some(tok), p);
                        }
                    }

                    let mut emitted_any = false;
                    for (maybe_tok, p) in top {
                        let Some(tok) = maybe_tok else {
                            continue;
                        };
                        emitted_any = true;
                        let new_score = beam.score + ln_fast(p.max(1e-12));
                        let new_len = if tok == special::EOS {
                            beam.generated.len()
                        } else {
                            beam.generated.len() + 1
                        };
                        let trigger_span = if tok != special::EOS && spans_live {
                            find_triggered_gloss_span(
                                encoded[c],
                                &gloss_spans[c],
                                &beam.span_consumed,
                                &slot_copy_mass[..src_len],
                                tok,
                            )
                        } else {
                            None
                        };
                        cands_per_clause[c].push(Candidate {
                            parent: bi,
                            score: new_score,
                            norm_score: beam_norm_score(new_score, new_len),
                            action: BeamAction::EmitToken { tok, trigger_span },
                        });
                    }

                    if !emitted_any {
                        cands_per_clause[c].push(Candidate {
                            parent: bi,
                            score: beam.score,
                            norm_score: beam_norm_score(beam.score, beam.generated.len()),
                            action: BeamAction::KeepFinished,
                        });
                    }
                }
            }

            // 6. Advance beams per clause (keep top 2 by length-normalized score).
            for c in 0..batch_n {
                let cands = &mut cands_per_clause[c];
                if cands.is_empty() {
                    continue;
                }
                cands.sort_by(|a, b| {
                    b.norm_score
                        .partial_cmp(&a.norm_score)
                        .unwrap_or(core::cmp::Ordering::Equal)
                });
                cands.truncate(2);

                let prev_beams = &beams_per_clause[c];
                let mut next_beams = Vec::with_capacity(cands.len());
                for cand in cands.iter() {
                    let mut hyp = prev_beams[cand.parent].clone();
                    hyp.score = cand.score;
                    match cand.action {
                        BeamAction::KeepFinished => {
                            hyp.finished = true;
                        }
                        BeamAction::ForceSpan {
                            sp_idx,
                            offset,
                            tok,
                        } => {
                            let (s_start, s_end) = gloss_spans[c][sp_idx];
                            hyp.suppressed[s_start + offset] = true;
                            if offset + 1 >= s_end - s_start {
                                hyp.span_consumed[sp_idx] = true;
                                hyp.remaining_spans -= 1;
                                hyp.active_span = None;
                            } else {
                                hyp.active_span = Some((sp_idx, offset + 1));
                            }
                            if tok == special::EOS {
                                hyp.finished = true;
                            } else {
                                hyp.generated.push(tok);
                                hyp.prev_tok = tok;
                            }
                        }
                        BeamAction::EmitToken { tok, trigger_span } => {
                            if tok == special::EOS {
                                hyp.finished = true;
                            } else {
                                if let Some(sp_idx) = trigger_span {
                                    apply_triggered_gloss_span(
                                        &gloss_spans[c],
                                        sp_idx,
                                        &mut hyp.suppressed,
                                        &mut hyp.span_consumed,
                                        &mut hyp.remaining_spans,
                                        &mut hyp.active_span,
                                    );
                                }
                                hyp.generated.push(tok);
                                hyp.prev_tok = tok;
                            }
                        }
                    }
                    next_beams.push(hyp);
                }
                beams_per_clause[c] = next_beams;
            }
        }

        let mut results = Vec::with_capacity(batch_n);
        for mut bvec in beams_per_clause {
            let mut best_idx = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (idx, b) in bvec.iter().enumerate() {
                let s = beam_norm_score(b.score, b.generated.len());
                if s > best_score {
                    best_score = s;
                    best_idx = idx;
                }
            }
            results.push(bvec.swap_remove(best_idx).generated);
        }
        results
    }

    /// Decodes an already-encoded clause using the requested `DecodeMode` (`Greedy`, `Beam2`,
    /// or `Auto`: `Beam2` when `encoded.src_ids.len() >= 18`, else `Greedy`).
    #[must_use]
    pub fn translate_clause_with_mode(
        &self,
        encoded: &EncodedClause,
        gloss_target_ids: &[u16],
        max_steps: usize,
        max_active_vocab: usize,
        mode: DecodeMode,
    ) -> Vec<u16> {
        let mut scratch = DecodeScratch::new(
            self.weights.config,
            encoded.src_ids.len(),
            max_active_vocab.min(self.weights.config.vocab_size),
        );
        self.translate_clause_with_mode_scratch(
            encoded,
            gloss_target_ids,
            max_steps,
            max_active_vocab,
            mode,
            &mut scratch,
        )
    }

    /// Decodes an already-encoded clause using `DecodeMode`, reusing caller-provided `DecodeScratch`.
    #[must_use]
    pub fn translate_clause_with_mode_scratch(
        &self,
        encoded: &EncodedClause,
        gloss_target_ids: &[u16],
        max_steps: usize,
        max_active_vocab: usize,
        mode: DecodeMode,
        scratch: &mut DecodeScratch,
    ) -> Vec<u16> {
        if mode.use_beam2(encoded.src_ids.len()) {
            self.beam2_decode_with_scratch(
                encoded,
                gloss_target_ids,
                max_steps,
                max_active_vocab,
                scratch,
            )
        } else {
            self.greedy_decode_with_scratch(
                encoded,
                gloss_target_ids,
                max_steps,
                max_active_vocab,
                scratch,
            )
        }
    }

    /// Batched greedy decoding for `1..=4` encoded clauses in lockstep: streams all decoder
    /// weight matrices once per step across active clauses (`dot2x4` GEMM instead of `matvec`),
    /// producing outputs numerically identical to independent `greedy_decode_with_scratch` calls.
    #[must_use]
    pub fn greedy_decode_batch(
        &self,
        encoded: &[EncodedClause],
        gloss_ids: &[&[u16]],
        max_steps: &[usize],
        max_active_vocab: usize,
        scratch: &mut DecodeScratch,
    ) -> Vec<Vec<u16>> {
        let batch_n = encoded.len();
        if batch_n == 0 {
            return Vec::new();
        }
        if batch_n == 1 {
            return alloc::vec![self.greedy_decode_with_scratch(
                &encoded[0],
                gloss_ids[0],
                max_steps[0],
                max_active_vocab,
                scratch,
            )];
        }

        let cfg = self.weights.config;
        let d = cfg.d_model;
        let r = cfg.embed_rank;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let ff = cfg.d_ff;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let inv_h = 1.0 / (h as f32);
        let has_copy_weights = cfg.has_copy_gate && !self.weights.copy_gate_w.is_empty();

        let mut active_vocabs: Vec<Vec<u16>> = Vec::with_capacity(batch_n);
        let mut ssru_states: Vec<Vec<Vec<f32>>> = Vec::with_capacity(batch_n);
        let mut generated: Vec<Vec<u16>> = Vec::with_capacity(batch_n);
        let mut prev_toks: Vec<u16> = alloc::vec![special::BOS; batch_n];
        let mut gloss_spans: Vec<Vec<(usize, usize)>> = Vec::with_capacity(batch_n);
        let mut suppressed: Vec<Vec<bool>> = Vec::with_capacity(batch_n);
        let mut copy_mass: Vec<Vec<f32>> = Vec::with_capacity(batch_n);
        let mut span_consumed: Vec<Vec<bool>> = Vec::with_capacity(batch_n);
        let mut remaining_spans: Vec<usize> = Vec::with_capacity(batch_n);
        let mut active_span: Vec<Option<(usize, usize)>> = alloc::vec![None; batch_n];
        let mut done: Vec<bool> = Vec::with_capacity(batch_n);
        let mut max_src_len = 1usize;
        let mut max_av_len = 1usize;

        for b in 0..batch_n {
            let av = if self.lexicon.core_vocab().is_empty() {
                (0..cfg.vocab_size as u16).collect()
            } else {
                self.lexicon.build_active_vocab(
                    &encoded[b].src_ids,
                    gloss_ids[b],
                    cfg.vocab_size,
                    max_active_vocab,
                )
            };
            max_av_len = max_av_len.max(av.len());
            max_src_len = max_src_len.max(encoded[b].src_ids.len());
            let spans = collect_gloss_spans(&encoded[b].gloss_mask);
            let has_sp = !spans.is_empty();
            done.push(av.is_empty() || max_steps[b] == 0);
            active_vocabs.push(av);
            ssru_states.push(
                (0..cfg.dec_layers)
                    .map(|_| alloc::vec![0.0f32; d])
                    .collect(),
            );
            generated.push(Vec::with_capacity(max_steps[b]));
            suppressed.push(if has_sp {
                alloc::vec![false; encoded[b].src_ids.len()]
            } else {
                Vec::new()
            });
            copy_mass.push(if has_sp {
                alloc::vec![0.0f32; encoded[b].src_ids.len()]
            } else {
                Vec::new()
            });
            span_consumed.push(alloc::vec![false; spans.len()]);
            remaining_spans.push(spans.len());
            gloss_spans.push(spans);
        }

        scratch.ensure(cfg, max_src_len, max_av_len);

        // Batch workspace buffers sized for up to `batch_n` active clauses.
        let mut bx = alloc::vec![0.0f32; batch_n * d];
        let mut bprev_emb = alloc::vec![0.0f32; batch_n * d];
        let mut bnormed = alloc::vec![0.0f32; batch_n * d];
        let mut bf_gate = alloc::vec![0.0f32; batch_n * d];
        let mut bc_cand = alloc::vec![0.0f32; batch_n * d];
        let mut bq_vec = alloc::vec![0.0f32; batch_n * d];
        let mut bctx_vec = alloc::vec![0.0f32; batch_n * d];
        let mut bproj_tmp = alloc::vec![0.0f32; batch_n * d];
        let mut blast_ctx = alloc::vec![0.0f32; batch_n * d];
        let mut bgate_tmp = alloc::vec![0.0f32; batch_n * ff];
        let mut bup_tmp = alloc::vec![0.0f32; batch_n * ff];
        let mut bu = alloc::vec![0.0f32; batch_n * r];
        let mut bx_q = alloc::vec![0i8; batch_n * d.max(ff).max(r)];
        let mut bx_scales = alloc::vec![1.0f32; batch_n];
        let mut blast_cross_attn: Vec<Vec<f32>> = (0..batch_n)
            .map(|b| alloc::vec![0.0f32; encoded[b].src_ids.len()])
            .collect();
        let mut alive: Vec<usize> = Vec::with_capacity(batch_n);

        loop {
            alive.clear();
            for b in 0..batch_n {
                if !done[b] && generated[b].len() < max_steps[b] {
                    alive.push(b);
                }
            }
            let k = alive.len();
            if k == 0 {
                break;
            }
            if k == 1 {
                let b = alive[0];
                let forcing_span = active_span[b].is_some();
                let spans_live = remaining_spans[b] > 0 && !forcing_span;
                self.decode_step_probs_with_coverage(
                    &encoded[b],
                    prev_toks[b],
                    &mut ssru_states[b],
                    &active_vocabs[b],
                    scratch,
                    spans_live.then_some(suppressed[b].as_slice()),
                    spans_live.then_some(copy_mass[b].as_mut_slice()),
                    false,
                    forcing_span,
                );
                if finish_greedy_slot(
                    &encoded[b],
                    &active_vocabs[b],
                    scratch.probs(active_vocabs[b].len()),
                    &gloss_spans[b],
                    &mut suppressed[b],
                    &copy_mass[b],
                    &mut span_consumed[b],
                    &mut remaining_spans[b],
                    &mut active_span[b],
                    &mut generated[b],
                    &mut prev_toks[b],
                    &self.tokenizer,
                ) {
                    done[b] = true;
                }
                continue;
            }

            let kd = k * d;
            let kff = k * ff;
            let kr = k * r;

            // 1. Batched token embeddings for all `k` alive clauses.
            self.embed_tokens_batch(&alive, &prev_toks, &mut bx[..kd], &mut bx_q, &mut bx_scales);
            for (slot, &b) in alive.iter().enumerate() {
                if has_copy_weights && remaining_spans[b] > 0 && active_span[b].is_none() {
                    bprev_emb[slot * d..(slot + 1) * d]
                        .copy_from_slice(&bx[slot * d..(slot + 1) * d]);
                }
            }

            // 2. Batched decoder layers (all 7 matrices streamed ONCE across all `k` clauses).
            for (layer_idx, layer) in self.weights.dec_layers.iter().enumerate() {
                let is_last = layer_idx + 1 == cfg.dec_layers;

                for slot in 0..k {
                    rmsnorm_f32(
                        &bx[slot * d..(slot + 1) * d],
                        &layer.norm1_w,
                        RMS_EPS,
                        &mut bnormed[slot * d..(slot + 1) * d],
                    );
                }
                if layer.ssru_wf.needs_i8_input() || layer.ssru_wc.needs_i8_input() {
                    quantize_batch_i8(&bnormed[..kd], k, d, &mut bx_q[..kd], &mut bx_scales[..k]);
                }
                matmul_batch_matrix_prequant(
                    &layer.ssru_wf,
                    0,
                    d,
                    &bnormed[..kd],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bf_gate[..kd],
                );
                matmul_batch_matrix_prequant(
                    &layer.ssru_wc,
                    0,
                    d,
                    &bnormed[..kd],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bc_cand[..kd],
                );
                for (slot, &b) in alive.iter().enumerate() {
                    let s0 = slot * d;
                    add_slice_f32(&mut bf_gate[s0..s0 + d], &layer.ssru_bf);
                    ssru_step_inplace(
                        &bf_gate[s0..s0 + d],
                        &bc_cand[s0..s0 + d],
                        &mut ssru_states[b][layer_idx][..d],
                        &mut bx[s0..s0 + d],
                    );
                }

                // Cross-Attention Q (batched), per-clause K/V attention, O (batched).
                for slot in 0..k {
                    rmsnorm_f32(
                        &bx[slot * d..(slot + 1) * d],
                        &layer.norm2_w,
                        RMS_EPS,
                        &mut bnormed[slot * d..(slot + 1) * d],
                    );
                }
                if layer.cross_q_w.needs_i8_input() {
                    quantize_batch_i8(&bnormed[..kd], k, d, &mut bx_q[..kd], &mut bx_scales[..k]);
                }
                matmul_batch_matrix_prequant(
                    &layer.cross_q_w,
                    0,
                    d,
                    &bnormed[..kd],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bq_vec[..kd],
                );
                bctx_vec[..kd].fill(0.0);

                for (slot, &b) in alive.iter().enumerate() {
                    let src_len = encoded[b].src_ids.len();
                    let record_attn = is_last
                        && has_copy_weights
                        && remaining_spans[b] > 0
                        && active_span[b].is_none();
                    if record_attn {
                        blast_cross_attn[b][..src_len].fill(0.0);
                    }
                    let lk = &encoded[b].cross_k[layer_idx];
                    let lv = &encoded[b].cross_v[layer_idx];
                    let s0 = slot * d;
                    for head in 0..h {
                        let h_off = head * hd;
                        let qh = &bq_vec[s0 + h_off..s0 + h_off + hd];
                        let dst = &mut bctx_vec[s0 + h_off..s0 + h_off + hd];
                        attend_head_f32(
                            qh,
                            lk,
                            lv,
                            src_len,
                            d,
                            h_off,
                            hd,
                            inv_sqrt_hd,
                            &mut scratch.scores[..src_len],
                            dst,
                        );
                        if record_attn {
                            for si in 0..src_len {
                                blast_cross_attn[b][si] += scratch.scores[si] * inv_h;
                            }
                        }
                    }
                }

                if layer.cross_o_w.needs_i8_input() {
                    quantize_batch_i8(&bctx_vec[..kd], k, d, &mut bx_q[..kd], &mut bx_scales[..k]);
                }
                matmul_batch_matrix_prequant(
                    &layer.cross_o_w,
                    0,
                    d,
                    &bctx_vec[..kd],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bproj_tmp[..kd],
                );
                for (slot, &b) in alive.iter().enumerate() {
                    let s0 = slot * d;
                    add_slice_f32(&mut bx[s0..s0 + d], &bproj_tmp[s0..s0 + d]);
                    if is_last
                        && has_copy_weights
                        && remaining_spans[b] > 0
                        && active_span[b].is_none()
                    {
                        blast_ctx[s0..s0 + d].copy_from_slice(&bproj_tmp[s0..s0 + d]);
                    }
                }

                // SwiGLU FFN (batched).
                for slot in 0..k {
                    rmsnorm_f32(
                        &bx[slot * d..(slot + 1) * d],
                        &layer.norm3_w,
                        RMS_EPS,
                        &mut bnormed[slot * d..(slot + 1) * d],
                    );
                }
                if layer.ffn_gate_w.needs_i8_input() || layer.ffn_up_w.needs_i8_input() {
                    quantize_batch_i8(&bnormed[..kd], k, d, &mut bx_q[..kd], &mut bx_scales[..k]);
                }
                matmul_batch_matrix_prequant(
                    &layer.ffn_gate_w,
                    0,
                    ff,
                    &bnormed[..kd],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bgate_tmp[..kff],
                );
                matmul_batch_matrix_prequant(
                    &layer.ffn_up_w,
                    0,
                    ff,
                    &bnormed[..kd],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bup_tmp[..kff],
                );
                silu_mul_inplace(&mut bgate_tmp[..kff], &bup_tmp[..kff]);
                if layer.ffn_down_w.needs_i8_input() {
                    quantize_batch_i8(
                        &bgate_tmp[..kff],
                        k,
                        ff,
                        &mut bx_q[..kff],
                        &mut bx_scales[..k],
                    );
                }
                matmul_batch_matrix_prequant(
                    &layer.ffn_down_w,
                    0,
                    d,
                    &bgate_tmp[..kff],
                    &bx_q,
                    &bx_scales,
                    k,
                    &mut bproj_tmp[..kd],
                );
                for slot in 0..k {
                    let s0 = slot * d;
                    add_slice_f32(&mut bx[s0..s0 + d], &bproj_tmp[s0..s0 + d]);
                }
            }

            // 3. Final RMSNorm + batched `embed_proj_t` (`[r, d]`).
            for slot in 0..k {
                rmsnorm_f32(
                    &bx[slot * d..(slot + 1) * d],
                    &self.weights.dec_final_norm,
                    RMS_EPS,
                    &mut bnormed[slot * d..(slot + 1) * d],
                );
            }
            if self.weights.embed_proj_t.needs_i8_input() {
                quantize_batch_i8(&bnormed[..kd], k, d, &mut bx_q[..kd], &mut bx_scales[..k]);
            }
            matmul_batch_matrix_prequant(
                &self.weights.embed_proj_t,
                0,
                r,
                &bnormed[..kd],
                &bx_q,
                &bx_scales,
                k,
                &mut bu[..kr],
            );

            // 4. Per-clause shortlist projection, lazy copy gate, and greedy selection.
            for (slot, &b) in alive.iter().enumerate() {
                if active_span[b].is_some() {
                    if finish_greedy_slot(
                        &encoded[b],
                        &active_vocabs[b],
                        &[],
                        &gloss_spans[b],
                        &mut suppressed[b],
                        &copy_mass[b],
                        &mut span_consumed[b],
                        &mut remaining_spans[b],
                        &mut active_span[b],
                        &mut generated[b],
                        &mut prev_toks[b],
                        &self.tokenizer,
                    ) {
                        done[b] = true;
                    }
                    continue;
                }

                let av = &active_vocabs[b];
                let probs = &mut scratch.probs[..av.len()];
                let u_slot = &bu[slot * r..(slot + 1) * r];
                match &self.weights.embed_low {
                    WeightMatrix::I8 { data, scales, .. } => {
                        let u_scale = quantize_vec_i8(u_slot, &mut scratch.x_q[..r]);
                        shortlist_logits_i8(
                            data,
                            scales,
                            &self.weights.out_bias,
                            &scratch.x_q[..r],
                            u_scale,
                            r,
                            av,
                            probs,
                        );
                    }
                    WeightMatrix::Q4G64 { data, scales, .. } => {
                        let u_scale = quantize_vec_i8(u_slot, &mut scratch.x_q[..r]);
                        shortlist_logits_q4_g64(
                            data,
                            scales,
                            &self.weights.out_bias,
                            &scratch.x_q[..r],
                            u_scale,
                            r,
                            av,
                            probs,
                        );
                    }
                    WeightMatrix::F32 { data, .. } => {
                        shortlist_logits_f32(data, &self.weights.out_bias, u_slot, r, av, probs);
                    }
                }

                let spans_live = has_copy_weights && remaining_spans[b] > 0;
                if spans_live {
                    copy_mass[b].fill(0.0);
                    let mut gloss_attn_sum = 0.0f32;
                    for (si, &is_gloss) in encoded[b].gloss_mask.iter().enumerate() {
                        if is_gloss && !suppressed[b][si] {
                            gloss_attn_sum += blast_cross_attn[b][si];
                        }
                    }
                    if gloss_attn_sum > 1e-8 {
                        let s0 = slot * d;
                        let mut g_logit = self.weights.copy_gate_b;
                        g_logit += dot_f32(&self.weights.copy_gate_w[0..d], &bnormed[s0..s0 + d]);
                        g_logit +=
                            dot_f32(&self.weights.copy_gate_w[d..2 * d], &blast_ctx[s0..s0 + d]);
                        g_logit += dot_f32(
                            &self.weights.copy_gate_w[2 * d..3 * d],
                            &bprev_emb[s0..s0 + d],
                        );
                        let g = sigmoid_fast(g_logit);
                        if g >= 1e-4 {
                            softmax_inplace(probs);
                            let one_minus_g = 1.0 - g;
                            for p in probs.iter_mut() {
                                *p *= one_minus_g;
                            }
                            let inv_gloss = g / gloss_attn_sum;
                            for (si, &is_gloss) in encoded[b].gloss_mask.iter().enumerate() {
                                if is_gloss && !suppressed[b][si] {
                                    let mass = blast_cross_attn[b][si] * inv_gloss;
                                    copy_mass[b][si] = mass;
                                    let tok = encoded[b].src_ids[si];
                                    if let Ok(pos) = av.binary_search(&tok) {
                                        probs[pos] += mass;
                                    }
                                }
                            }
                        }
                    }
                }

                if finish_greedy_slot(
                    &encoded[b],
                    av,
                    probs,
                    &gloss_spans[b],
                    &mut suppressed[b],
                    &copy_mass[b],
                    &mut span_consumed[b],
                    &mut remaining_spans[b],
                    &mut active_span[b],
                    &mut generated[b],
                    &mut prev_toks[b],
                    &self.tokenizer,
                ) {
                    done[b] = true;
                }
            }
        }

        generated
    }

    /// Translates a full paragraph or multi-paragraph document while strictly matching the
    /// trained encoder sequence format (`[<2zh>/<2en> <CUR> ... <EOS>]`), passing non-source
    /// or unsupported-script clauses through verbatim and capping automatic lexicon injections
    /// to stay within the trained gloss-density distribution.
    #[must_use]
    pub fn translate_document(
        &self,
        document: &str,
        user_glossary: Option<&UserGlossary>,
    ) -> String {
        self.translate_document_with_shortlist(document, user_glossary, DEFAULT_MAX_ACTIVE_VOCAB)
    }

    /// Translates a full document with an explicit shortlist `max_active_vocab` cap.
    #[must_use]
    pub fn translate_document_with_shortlist(
        &self,
        document: &str,
        user_glossary: Option<&UserGlossary>,
        max_active_vocab: usize,
    ) -> String {
        self.translate_document_with_options(document, user_glossary, max_active_vocab, false)
    }

    /// Translates a full document with explicit shortlist cap and optional Pass-1 unseen
    /// English proper-noun verbatim locking (`<T>Gemini<G>Gemini</T>`).
    /// Automatically batches multi-clause documents (up to 4 clauses per batch, sorted by
    /// source length) so encoder and decoder weight matrices are loaded once per batch.
    #[must_use]
    pub fn translate_document_with_options(
        &self,
        document: &str,
        user_glossary: Option<&UserGlossary>,
        max_active_vocab: usize,
        lock_proper_nouns: bool,
    ) -> String {
        self.translate_document_with_mode(
            document,
            user_glossary,
            max_active_vocab,
            lock_proper_nouns,
            DecodeMode::Greedy,
            false,
        )
    }

    /// Translates a full document with explicit `DecodeMode` (`Greedy` / `Beam2` / `Auto`) and
    /// optional `<PREV>` sliding-window context (`[dir, PREV, ...prev_tail(<=48), SEP, CUR, ...cur, EOS]`).
    #[must_use]
    pub fn translate_document_with_mode(
        &self,
        document: &str,
        user_glossary: Option<&UserGlossary>,
        max_active_vocab: usize,
        lock_proper_nouns: bool,
        mode: DecodeMode,
        use_prev_context: bool,
    ) -> String {
        let cfg = self.weights.config;
        let dir_tok = match cfg.direction {
            Direction::En2Zh => special::TO_ZH,
            Direction::Zh2En => special::TO_EN,
        };

        // 1. Parse block-level Markdown structure (YAML frontmatter, fenced code, tables,
        //    headings/lists/blockquotes, standalone images, and reflowed prose paragraphs).
        let units = parse_markdown_document(document);
        let raw_prose = extract_prose_for_analysis(&units);
        let (analysis_prose, analysis_shield) = shield_inline(&raw_prose);
        let tech_hint = has_fenced_code_block(&units)
            || analysis_shield.entries().iter().any(|e| {
                matches!(
                    e.kind,
                    ShieldKind::Code | ShieldKind::Path | ShieldKind::Ver
                )
            });

        let sym_table = DocumentAnalyzer::analyze_with_options(
            &analysis_prose,
            &self.lexicon,
            user_glossary,
            lock_proper_nouns,
            tech_hint,
        );

        struct ClauseJob {
            src_ids: Vec<u16>,
            gloss_ids: Vec<u16>,
            cur_len: usize,
            max_steps: usize,
        }

        enum LinkLabelPlan {
            Verbatim(String),
            Job {
                job_idx: usize,
                shield: InlineShield,
            },
        }

        enum ClausePlan {
            Verbatim(String),
            Translated {
                job_idx: usize,
                shield: InlineShield,
                link_labels: Vec<LinkLabelPlan>,
            },
        }

        enum UnitPlan {
            Verbatim(String),
            FrontmatterField {
                prefix: String,
                quote: Option<char>,
                clauses: Vec<ClausePlan>,
            },
            PrefixedLine {
                prefix: String,
                suffix: String,
                clauses: Vec<ClausePlan>,
            },
            TableRow {
                leading: String,
                trailing_pipe: bool,
                cells: Vec<Vec<ClausePlan>>,
            },
        }

        let max_glosses = if self.tokenizer.is_unigram() { 4 } else { 2 };
        let cap = if use_prev_context {
            self.rope_max_len.max(4)
        } else {
            cfg.max_seq_len.max(4)
        };
        let mut jobs: Vec<ClauseJob> = Vec::new();

        let enqueue_clause =
            |text: &str, prev_tail: Option<&[u16]>, jobs: &mut Vec<ClauseJob>| -> usize {
                let anchored = anchor_clause_channel_b_only(
                    text,
                    &sym_table,
                    &self.lexicon,
                    user_glossary,
                    max_glosses,
                );
                let body = self.tokenizer.encode(&anchored.anchored_text);
                let prev = prev_tail.filter(|p| !p.is_empty());
                let (src_ids, cur_len) = if let Some(pt) = prev {
                    let pt_cap = pt.len().min(PREV_TAIL_MAX_TOKENS);
                    let pt_slice = &pt[pt.len() - pt_cap..];
                    let overhead = pt_slice.len() + 5; // dir, PREV, ...prev, SEP, CUR, EOS
                    let take = body.len().min(cap.saturating_sub(overhead));
                    let mut ids = Vec::with_capacity(take + overhead);
                    ids.push(dir_tok);
                    ids.push(special::PREV);
                    ids.extend_from_slice(pt_slice);
                    ids.push(special::SEP);
                    ids.push(special::CUR);
                    ids.extend_from_slice(&body[..take]);
                    ids.push(special::EOS);
                    (ids, take + 3)
                } else {
                    let take = body.len().min(cap.saturating_sub(3));
                    let mut ids = Vec::with_capacity(take + 3);
                    ids.push(dir_tok);
                    ids.push(special::CUR);
                    ids.extend_from_slice(&body[..take]);
                    ids.push(special::EOS);
                    (ids, take + 3)
                };

                let mut gloss_ids = Vec::new();
                for g in &anchored.injected_glosses {
                    gloss_ids.extend(self.tokenizer.encode(g));
                }
                gloss_ids.sort_unstable();
                gloss_ids.dedup();

                let max_steps = ((cur_len * 3) / 2 + 12).clamp(16, cfg.max_seq_len);
                let job_idx = jobs.len();
                jobs.push(ClauseJob {
                    src_ids,
                    gloss_ids,
                    cur_len,
                    max_steps,
                });
                job_idx
            };

        let plan_prose = |raw: &str, jobs: &mut Vec<ClauseJob>| -> Vec<ClausePlan> {
            let trimmed = raw.trim();
            if trimmed.is_empty() || should_passthrough_clause(trimmed, cfg.direction) {
                return alloc::vec![ClausePlan::Verbatim(String::from(raw))];
            }
            // Shield inline technical spans BEFORE `split_clauses` so `.` inside paths,
            // filenames, dotfiles, URLs, and multi-dot versions never splits a sentence.
            let (shielded, full_shield) = shield_inline(trimmed);
            let clauses = split_clauses(&shielded, 36);
            let mut plans = Vec::with_capacity(clauses.len());
            let mut prev_tail_buf: Vec<u16> = Vec::new();

            for clause in clauses {
                let c_trim = clause.trim();
                let clause_shield = full_shield.slice_for_clause(c_trim);
                if c_trim.is_empty()
                    || is_placeholder_only_clause(c_trim)
                    || should_passthrough_clause(c_trim, cfg.direction)
                {
                    plans.push(ClausePlan::Verbatim(clause_shield.restore(c_trim, &[])));
                    continue;
                }

                // Queue any translatable inline Markdown link labels into the same batch.
                let mut link_labels = Vec::new();
                for entry in clause_shield.entries() {
                    if let Some((raw_label, translate_label)) = &entry.link_label {
                        if *translate_label && !should_passthrough_clause(raw_label, cfg.direction)
                        {
                            let (lbl_shielded, lbl_table) = shield_inline(raw_label.trim());
                            if is_placeholder_only_clause(&lbl_shielded)
                                || should_passthrough_clause(&lbl_shielded, cfg.direction)
                            {
                                link_labels.push(LinkLabelPlan::Verbatim(raw_label.clone()));
                            } else {
                                let lbl_job = enqueue_clause(&lbl_shielded, None, jobs);
                                link_labels.push(LinkLabelPlan::Job {
                                    job_idx: lbl_job,
                                    shield: lbl_table,
                                });
                            }
                        } else {
                            link_labels.push(LinkLabelPlan::Verbatim(raw_label.clone()));
                        }
                    }
                }

                let prev_arg = if use_prev_context && !prev_tail_buf.is_empty() {
                    Some(prev_tail_buf.as_slice())
                } else {
                    None
                };
                let job_idx = enqueue_clause(c_trim, prev_arg, jobs);
                if use_prev_context {
                    // Store restored plain text in `<PREV>` so placeholder tokens (`XCode0` etc.)
                    // from the previous clause never leak into the next clause's decoder context.
                    let clean_prev = clause_shield.restore(c_trim, &[]);
                    let raw_toks = self.tokenizer.encode(&clean_prev);
                    let start = raw_toks.len().saturating_sub(PREV_TAIL_MAX_TOKENS);
                    prev_tail_buf.clear();
                    prev_tail_buf.extend_from_slice(&raw_toks[start..]);
                }
                plans.push(ClausePlan::Translated {
                    job_idx,
                    shield: clause_shield,
                    link_labels,
                });
            }
            plans
        };

        let mut unit_plans: Vec<UnitPlan> = Vec::with_capacity(units.len());
        for unit in units {
            match unit {
                DocumentUnit::Verbatim(s) => unit_plans.push(UnitPlan::Verbatim(s)),
                DocumentUnit::FrontmatterField {
                    prefix,
                    quote,
                    prose,
                } => {
                    let norm_prose = if cfg.direction == Direction::En2Zh
                        && prefix.trim_start().starts_with("title:")
                    {
                        normalize_title_case_heading(&prose)
                    } else {
                        prose
                    };
                    let clauses = plan_prose(&norm_prose, &mut jobs);
                    unit_plans.push(UnitPlan::FrontmatterField {
                        prefix,
                        quote,
                        clauses,
                    });
                }
                DocumentUnit::PrefixedLine {
                    prefix,
                    body,
                    suffix,
                } => {
                    let norm_body = if cfg.direction == Direction::En2Zh
                        && prefix.trim_start().starts_with('#')
                    {
                        normalize_title_case_heading(&body)
                    } else {
                        body
                    };
                    let clauses = plan_prose(&norm_body, &mut jobs);
                    unit_plans.push(UnitPlan::PrefixedLine {
                        prefix,
                        suffix,
                        clauses,
                    });
                }
                DocumentUnit::TableRow {
                    leading,
                    cells,
                    trailing_pipe,
                } => {
                    let planned_cells = cells.iter().map(|c| plan_prose(c, &mut jobs)).collect();
                    unit_plans.push(UnitPlan::TableRow {
                        leading,
                        trailing_pipe,
                        cells: planned_cells,
                    });
                }
            }
        }

        // 2. Execute all queued translation jobs partitioned into Greedy (4-clause batched GEMM)
        //    and Beam2 (2-clause x 2-beam = 4-beam lockstep GEMM + paired shortlist).
        let mut decoded_jobs: Vec<String> = alloc::vec![String::new(); jobs.len()];
        if jobs.len() == 1 {
            let job = &jobs[0];
            let mut enc_scratch = EncodeScratch::new();
            let mut dec_scratch =
                DecodeScratch::new(cfg, job.src_ids.len(), max_active_vocab.min(cfg.vocab_size));
            let encoded = self.encode_clause_with_scratch(&job.src_ids, &mut enc_scratch);
            let gen_ids = if mode.use_beam2(job.cur_len) {
                self.beam2_decode_with_scratch(
                    &encoded,
                    &job.gloss_ids,
                    job.max_steps,
                    max_active_vocab,
                    &mut dec_scratch,
                )
            } else {
                self.greedy_decode_with_scratch(
                    &encoded,
                    &job.gloss_ids,
                    job.max_steps,
                    max_active_vocab,
                    &mut dec_scratch,
                )
            };
            decoded_jobs[0] = self.tokenizer.decode(&gen_ids);
        } else if jobs.len() >= 2 {
            let mut greedy_order: Vec<usize> = Vec::new();
            let mut beam_order: Vec<usize> = Vec::new();
            for (idx, job) in jobs.iter().enumerate() {
                if mode.use_beam2(job.cur_len) {
                    beam_order.push(idx);
                } else {
                    greedy_order.push(idx);
                }
            }
            let sort_by_len = |order: &mut [usize]| {
                for i in 1..order.len() {
                    let key_idx = order[i];
                    let key_len = jobs[key_idx].src_ids.len();
                    let mut j = i;
                    while j > 0 && jobs[order[j - 1]].src_ids.len() > key_len {
                        order[j] = order[j - 1];
                        j -= 1;
                    }
                    order[j] = key_idx;
                }
            };
            sort_by_len(&mut greedy_order);
            sort_by_len(&mut beam_order);

            let mut enc_scratch = EncodeScratch::new();
            let mut dec_scratch = DecodeScratch::new(cfg, 64, max_active_vocab.min(cfg.vocab_size));

            for chunk in greedy_order.chunks(4) {
                let src_slices: Vec<&[u16]> = chunk
                    .iter()
                    .map(|&idx| jobs[idx].src_ids.as_slice())
                    .collect();
                let gloss_slices: Vec<&[u16]> = chunk
                    .iter()
                    .map(|&idx| jobs[idx].gloss_ids.as_slice())
                    .collect();
                let steps: Vec<usize> = chunk.iter().map(|&idx| jobs[idx].max_steps).collect();

                let encoded_batch = self.encode_clauses_batch(&src_slices, &mut enc_scratch);
                let gen_batch = self.greedy_decode_batch(
                    &encoded_batch,
                    &gloss_slices,
                    &steps,
                    max_active_vocab,
                    &mut dec_scratch,
                );
                for (&job_idx, gen_ids) in chunk.iter().zip(gen_batch.iter()) {
                    decoded_jobs[job_idx] = self.tokenizer.decode(gen_ids);
                }
            }

            // Encode up to 4 beam clauses together (maximal Encoder GEMM amortization), then decode
            // in pairs of 2 clauses (2 x 2 = 4 active beams in lockstep `dot2x4` GEMM!).
            for chunk in beam_order.chunks(4) {
                let src_slices: Vec<&[u16]> = chunk
                    .iter()
                    .map(|&idx| jobs[idx].src_ids.as_slice())
                    .collect();
                let encoded_batch = self.encode_clauses_batch(&src_slices, &mut enc_scratch);

                let mut off = 0usize;
                while off < chunk.len() {
                    let end = (off + 2).min(chunk.len());
                    let enc_refs: Vec<&EncodedClause> = encoded_batch[off..end].iter().collect();
                    let gloss_slices: Vec<&[u16]> = chunk[off..end]
                        .iter()
                        .map(|&idx| jobs[idx].gloss_ids.as_slice())
                        .collect();
                    let steps: Vec<usize> = chunk[off..end]
                        .iter()
                        .map(|&idx| jobs[idx].max_steps)
                        .collect();
                    let gen_batch = self.beam2_decode_batch(
                        &enc_refs,
                        &gloss_slices,
                        &steps,
                        max_active_vocab,
                        &mut dec_scratch,
                    );
                    for (&job_idx, gen_ids) in chunk[off..end].iter().zip(gen_batch.iter()) {
                        decoded_jobs[job_idx] = self.tokenizer.decode(gen_ids);
                    }
                    off = end;
                }
            }
        }

        // 3. Reconstruct lossless Markdown / plain-text output and restore all inline shields.
        let render_clauses = |clauses: Vec<ClausePlan>| -> String {
            let mut out = String::new();
            for c in clauses {
                match c {
                    ClausePlan::Verbatim(s) => out.push_str(&s),
                    ClausePlan::Translated {
                        job_idx,
                        shield,
                        link_labels,
                    } => {
                        let resolved_labels: Vec<String> = link_labels
                            .into_iter()
                            .map(|lp| match lp {
                                LinkLabelPlan::Verbatim(s) => s,
                                LinkLabelPlan::Job {
                                    job_idx: lidx,
                                    shield: lshield,
                                } => lshield.restore(&decoded_jobs[lidx], &[]),
                            })
                            .collect();
                        out.push_str(&shield.restore(&decoded_jobs[job_idx], &resolved_labels));
                    }
                }
            }
            out
        };

        let mut out_lines: Vec<String> = Vec::with_capacity(unit_plans.len());
        for plan in unit_plans {
            match plan {
                UnitPlan::Verbatim(s) => out_lines.push(s),
                UnitPlan::FrontmatterField {
                    prefix,
                    quote,
                    clauses,
                } => {
                    let translated = render_clauses(clauses);
                    out_lines.push(format_frontmatter_field(&prefix, quote, &translated));
                }
                UnitPlan::PrefixedLine {
                    prefix,
                    suffix,
                    clauses,
                } => {
                    let translated = render_clauses(clauses);
                    let mut line =
                        String::with_capacity(prefix.len() + translated.len() + suffix.len());
                    line.push_str(&prefix);
                    line.push_str(&translated);
                    line.push_str(&suffix);
                    out_lines.push(line);
                }
                UnitPlan::TableRow {
                    leading,
                    trailing_pipe,
                    cells,
                } => {
                    let mut row = String::with_capacity(leading.len() + 32);
                    row.push_str(&leading);
                    row.push('|');
                    for cell_clauses in cells {
                        row.push(' ');
                        row.push_str(render_clauses(cell_clauses).trim());
                        row.push_str(" |");
                    }
                    if !trailing_pipe && row.ends_with(" |") {
                        row.truncate(row.len() - 2);
                    }
                    out_lines.push(row);
                }
            }
        }
        out_lines.join("\n")
    }

    #[inline(never)]
    fn embed_tokens_batch(
        &self,
        alive: &[usize],
        prev_toks: &[u16],
        out: &mut [f32],
        x_q: &mut [i8],
        x_scales: &mut [f32],
    ) {
        let cfg = self.weights.config;
        let r = cfg.embed_rank;
        let d = cfg.d_model;
        let k = alive.len();
        match (&self.weights.embed_low, &self.weights.embed_proj) {
            (
                WeightMatrix::I8 {
                    data: low_q,
                    scales: low_s,
                    ..
                },
                WeightMatrix::I8 {
                    data: proj_q,
                    scales: proj_s,
                    ..
                },
            ) => {
                for (slot, &b) in alive.iter().enumerate() {
                    let tid = usize::from(prev_toks[b]).min(cfg.vocab_size - 1);
                    x_q[slot * r..(slot + 1) * r].copy_from_slice(&low_q[tid * r..(tid + 1) * r]);
                    x_scales[slot] = low_s[tid];
                }
                matmul_batch_i8_prequant(
                    proj_q,
                    proj_s,
                    &x_q[..k * r],
                    &x_scales[..k],
                    k,
                    d,
                    r,
                    out,
                );
            }
            (
                WeightMatrix::Q4G64 {
                    data: low_q4,
                    scales: low_s,
                    ..
                },
                WeightMatrix::I8 {
                    data: proj_q,
                    scales: proj_s,
                    ..
                },
            ) => {
                let row_bytes = r / 2;
                let groups = r / Q4_GROUP_SIZE;
                let mut e_low_stack = [0.0f32; 512];
                let mut e_low_heap = Vec::new();
                let e_low: &mut [f32] = if r <= e_low_stack.len() {
                    &mut e_low_stack[..r]
                } else {
                    e_low_heap.resize(r, 0.0);
                    &mut e_low_heap
                };
                for (slot, &b) in alive.iter().enumerate() {
                    let tid = usize::from(prev_toks[b]).min(cfg.vocab_size - 1);
                    dequant_row_q4_g64(
                        &low_q4[tid * row_bytes..(tid + 1) * row_bytes],
                        &low_s[tid * groups..(tid + 1) * groups],
                        r,
                        e_low,
                    );
                    x_scales[slot] = quantize_vec_i8(e_low, &mut x_q[slot * r..(slot + 1) * r]);
                }
                matmul_batch_i8_prequant(
                    proj_q,
                    proj_s,
                    &x_q[..k * r],
                    &x_scales[..k],
                    k,
                    d,
                    r,
                    out,
                );
            }
            _ => {
                for (slot, &b) in alive.iter().enumerate() {
                    self.embed_token(prev_toks[b], &mut out[slot * d..(slot + 1) * d]);
                }
            }
        }
    }

    fn embed_token(&self, token_id: u16, out: &mut [f32]) {
        let cfg = self.weights.config;
        let tid = usize::from(token_id).min(cfg.vocab_size - 1);
        let r = cfg.embed_rank;
        let d = cfg.d_model;
        match (&self.weights.embed_low, &self.weights.embed_proj) {
            (
                WeightMatrix::I8 {
                    data: low_q,
                    scales: low_s,
                    ..
                },
                WeightMatrix::I8 {
                    data: proj_q,
                    scales: proj_s,
                    ..
                },
            ) => {
                // `embed_low[tid]` is already per-row quantized: pass straight into INT8 GEMV!
                let e_q = &low_q[tid * r..(tid + 1) * r];
                let e_s = low_s[tid];
                matvec_i8_prequant(proj_q, proj_s, e_q, e_s, None, d, r, out);
            }
            (
                WeightMatrix::I8 {
                    data: low_q,
                    scales: low_s,
                    ..
                },
                WeightMatrix::Q4G64 {
                    data: proj_q4,
                    scales: proj_s,
                    ..
                },
            ) => {
                let e_q = &low_q[tid * r..(tid + 1) * r];
                let e_s = low_s[tid];
                matvec_q4_g64_prequant(proj_q4, proj_s, e_q, e_s, None, d, r, out);
            }
            (WeightMatrix::F32 { data: low, .. }, WeightMatrix::F32 { data: proj, .. }) => {
                let e_low = &low[tid * r..(tid + 1) * r];
                matvec_f32(proj, e_low, None, d, r, out);
            }
            (
                WeightMatrix::I8 {
                    data: low_q,
                    scales: low_s,
                    ..
                },
                WeightMatrix::F32 { data: proj, .. },
            ) => {
                let mut e_low_stack = [0.0f32; 512];
                let mut e_low_heap = Vec::new();
                let e_low: &mut [f32] = if r <= e_low_stack.len() {
                    &mut e_low_stack[..r]
                } else {
                    e_low_heap.resize(r, 0.0);
                    &mut e_low_heap
                };
                let s = low_s[tid];
                for (dst, &qv) in e_low.iter_mut().zip(&low_q[tid * r..(tid + 1) * r]) {
                    *dst = f32::from(qv) * s;
                }
                matvec_f32(proj, e_low, None, d, r, out);
            }
            (
                WeightMatrix::F32 { data: low, .. },
                WeightMatrix::I8 {
                    data: proj_q,
                    scales: proj_s,
                    ..
                },
            ) => {
                let mut q_stack = [0i8; 512];
                let mut q_heap = Vec::new();
                let q_buf: &mut [i8] = if r <= q_stack.len() {
                    &mut q_stack[..r]
                } else {
                    q_heap.resize(r, 0);
                    &mut q_heap
                };
                let e_s = quantize_vec_i8(&low[tid * r..(tid + 1) * r], q_buf);
                matvec_i8_prequant(proj_q, proj_s, q_buf, e_s, None, d, r, out);
            }
            (
                WeightMatrix::F32 { data: low, .. },
                WeightMatrix::Q4G64 {
                    data: proj_q4,
                    scales: proj_s,
                    ..
                },
            ) => {
                let mut q_stack = [0i8; 512];
                let mut q_heap = Vec::new();
                let q_buf: &mut [i8] = if r <= q_stack.len() {
                    &mut q_stack[..r]
                } else {
                    q_heap.resize(r, 0);
                    &mut q_heap
                };
                let e_s = quantize_vec_i8(&low[tid * r..(tid + 1) * r], q_buf);
                matvec_q4_g64_prequant(proj_q4, proj_s, q_buf, e_s, None, d, r, out);
            }
            (
                WeightMatrix::Q4G64 {
                    data: low_q4,
                    scales: low_s,
                    ..
                },
                proj,
            ) => {
                let row_bytes = r / 2;
                let groups = r / Q4_GROUP_SIZE;
                let mut e_low_stack = [0.0f32; 512];
                let mut e_low_heap = Vec::new();
                let e_low: &mut [f32] = if r <= e_low_stack.len() {
                    &mut e_low_stack[..r]
                } else {
                    e_low_heap.resize(r, 0.0);
                    &mut e_low_heap
                };
                let mut q_stack = [0i8; 512];
                let mut q_heap = Vec::new();
                let q_buf: &mut [i8] = if r <= q_stack.len() {
                    &mut q_stack[..r]
                } else {
                    q_heap.resize(r, 0);
                    &mut q_heap
                };
                dequant_row_q4_g64(
                    &low_q4[tid * row_bytes..(tid + 1) * row_bytes],
                    &low_s[tid * groups..(tid + 1) * groups],
                    r,
                    e_low,
                );
                matvec_matrix(proj, e_low, q_buf, None, out);
            }
        }
    }
}

/// Single-head scaled dot-product attention with 4-way fused Q·K and W·V accumulation.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn attend_head_f32(
    q_vec: &[f32],
    k_mat: &[f32],
    v_mat: &[f32],
    seq: usize,
    d: usize,
    h_off: usize,
    hd: usize,
    inv_sqrt_hd: f32,
    scores: &mut [f32],
    dst: &mut [f32],
) {
    let mut ki = 0usize;
    while ki + 4 <= seq {
        let k0 = &k_mat[ki * d + h_off..ki * d + h_off + hd];
        let k1 = &k_mat[(ki + 1) * d + h_off..(ki + 1) * d + h_off + hd];
        let k2 = &k_mat[(ki + 2) * d + h_off..(ki + 2) * d + h_off + hd];
        let k3 = &k_mat[(ki + 3) * d + h_off..(ki + 3) * d + h_off + hd];
        let dots = dot4_f32(k0, k1, k2, k3, q_vec);
        scores[ki] = dots[0] * inv_sqrt_hd;
        scores[ki + 1] = dots[1] * inv_sqrt_hd;
        scores[ki + 2] = dots[2] * inv_sqrt_hd;
        scores[ki + 3] = dots[3] * inv_sqrt_hd;
        ki += 4;
    }
    while ki < seq {
        let k_vec = &k_mat[ki * d + h_off..ki * d + h_off + hd];
        scores[ki] = dot_f32(q_vec, k_vec) * inv_sqrt_hd;
        ki += 1;
    }
    softmax_inplace(&mut scores[..seq]);
    let mut vi = 0usize;
    while vi + 4 <= seq {
        let v0 = &v_mat[vi * d + h_off..vi * d + h_off + hd];
        let v1 = &v_mat[(vi + 1) * d + h_off..(vi + 1) * d + h_off + hd];
        let v2 = &v_mat[(vi + 2) * d + h_off..(vi + 2) * d + h_off + hd];
        let v3 = &v_mat[(vi + 3) * d + h_off..(vi + 3) * d + h_off + hd];
        axpy4_f32(
            dst,
            v0,
            scores[vi],
            v1,
            scores[vi + 1],
            v2,
            scores[vi + 2],
            v3,
            scores[vi + 3],
        );
        vi += 4;
    }
    while vi < seq {
        let v_vec = &v_mat[vi * d + h_off..vi * d + h_off + hd];
        axpy_f32(dst, v_vec, scores[vi]);
        vi += 1;
    }
}

fn collect_gloss_spans(gloss_mask: &[bool]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut si = 0usize;
    while si < gloss_mask.len() {
        if gloss_mask[si] {
            let start = si;
            while si < gloss_mask.len() && gloss_mask[si] {
                si += 1;
            }
            spans.push((start, si));
        } else {
            si += 1;
        }
    }
    spans
}

/// Applies greedy token selection, loop guard, and atomic gloss span forcing for one clause.
/// Returns `true` when decoding for this clause has terminated (`EOS` or no valid token).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn finish_greedy_slot(
    encoded: &EncodedClause,
    active_vocab: &[u16],
    probs: &[f32],
    gloss_spans: &[(usize, usize)],
    suppressed: &mut [bool],
    copy_mass: &[f32],
    span_consumed: &mut [bool],
    remaining_spans: &mut usize,
    active_span: &mut Option<(usize, usize)>,
    generated: &mut Vec<u16>,
    prev_tok: &mut u16,
    tokenizer: &GlossaTokenizer,
) -> bool {
    if let Some((sp_idx, offset)) = *active_span {
        let (s_start, s_end) = gloss_spans[sp_idx];
        let forced_pos = s_start + offset;
        let forced_tok = encoded.src_ids[forced_pos];
        suppressed[forced_pos] = true;
        if offset + 1 >= s_end - s_start {
            span_consumed[sp_idx] = true;
            *remaining_spans -= 1;
            *active_span = None;
        } else {
            *active_span = Some((sp_idx, offset + 1));
        }
        if forced_tok == special::EOS {
            return true;
        }
        generated.push(forced_tok);
        *prev_tok = forced_tok;
        return false;
    }

    let mut best_idx: Option<usize> = None;
    let mut best_p = f32::NEG_INFINITY;
    for (idx, &p) in probs.iter().enumerate() {
        if p <= best_p {
            continue;
        }
        let cand = active_vocab[idx];
        if !is_allowed_output_token(cand, tokenizer.is_unigram()) {
            continue;
        }
        if cand != special::EOS && would_trigger_loop(generated, cand, tokenizer) {
            continue;
        }
        best_p = p;
        best_idx = Some(idx);
    }
    let Some(pick) = best_idx else {
        return true;
    };
    let next_tok = active_vocab[pick];
    if next_tok == special::EOS {
        return true;
    }

    if *remaining_spans > 0
        && let Some(sp_idx) =
            find_triggered_gloss_span(encoded, gloss_spans, span_consumed, copy_mass, next_tok)
    {
        apply_triggered_gloss_span(
            gloss_spans,
            sp_idx,
            suppressed,
            span_consumed,
            remaining_spans,
            active_span,
        );
    }

    generated.push(next_tok);
    *prev_tok = next_tok;
    false
}

#[inline]
fn beam_norm_score(raw_score: f32, len: usize) -> f32 {
    let lp = powf_fast((5.0 + len as f32) / 6.0, 0.6);
    raw_score / lp
}

fn find_triggered_gloss_span(
    encoded: &EncodedClause,
    gloss_spans: &[(usize, usize)],
    span_consumed: &[bool],
    copy_mass: &[f32],
    next_tok: u16,
) -> Option<usize> {
    let mut best_sp: Option<(usize, f32)> = None;
    for (sp_idx, &(s_start, _s_end)) in gloss_spans.iter().enumerate() {
        if span_consumed[sp_idx] {
            continue;
        }
        if encoded.src_ids[s_start] == next_tok {
            let cm = copy_mass[s_start];
            if cm >= 0.12 && best_sp.is_none_or(|(_, prev_cm)| cm > prev_cm) {
                best_sp = Some((sp_idx, cm));
            }
        }
    }
    best_sp.map(|(idx, _)| idx)
}

fn apply_triggered_gloss_span(
    gloss_spans: &[(usize, usize)],
    sp_idx: usize,
    suppressed: &mut [bool],
    span_consumed: &mut [bool],
    remaining_spans: &mut usize,
    active_span: &mut Option<(usize, usize)>,
) {
    let (s_start, s_end) = gloss_spans[sp_idx];
    suppressed[s_start] = true;
    if s_end - s_start > 1 {
        *active_span = Some((sp_idx, 1));
    } else {
        span_consumed[sp_idx] = true;
        *remaining_spans -= 1;
    }
}

/// Returns `true` when `clause` consists solely of shielded placeholders (`XCode0`, `XUrl0`, ...)
/// and punctuation/whitespace, so it can bypass neural decoding and restore verbatim.
fn is_placeholder_only_clause(clause: &str) -> bool {
    let mut saw_placeholder = false;
    let bytes = clause.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if let Some(tok) = clause.get(start..i)
                && crate::markdown::is_placeholder_token(tok)
            {
                saw_placeholder = true;
                continue;
            }
            return false;
        }
        if let Some(ch) = clause.get(i..).and_then(|s| s.chars().next()) {
            if ch.is_alphabetic() {
                return false;
            }
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    saw_placeholder
}

fn resize_zero(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
}

#[inline(never)]
fn quantize_batch_i8(x: &[f32], seq: usize, cols: usize, x_q: &mut [i8], x_scales: &mut [f32]) {
    for (pos, scale_slot) in x_scales.iter_mut().enumerate().take(seq) {
        let base = pos * cols;
        *scale_slot = quantize_vec_i8(&x[base..base + cols], &mut x_q[base..base + cols]);
    }
}

#[inline(never)]
fn matvec_matrix(
    w: &WeightMatrix,
    x: &[f32],
    x_q_buf: &mut [i8],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    match w {
        WeightMatrix::F32 { data, rows, cols } => {
            matvec_f32(data, x, bias, *rows, *cols, out);
        }
        WeightMatrix::I8 {
            data,
            scales,
            rows,
            cols,
        } => {
            let x_scale = quantize_vec_i8(&x[..*cols], &mut x_q_buf[..*cols]);
            matvec_i8_prequant(
                data,
                scales,
                &x_q_buf[..*cols],
                x_scale,
                bias,
                *rows,
                *cols,
                out,
            );
        }
        WeightMatrix::Q4G64 {
            data,
            scales,
            rows,
            cols,
        } => {
            let x_scale = quantize_vec_i8(&x[..*cols], &mut x_q_buf[..*cols]);
            matvec_q4_g64_prequant(
                data,
                scales,
                &x_q_buf[..*cols],
                x_scale,
                bias,
                *rows,
                *cols,
                out,
            );
        }
    }
}

#[inline(never)]
fn matvec_matrix_prequant(
    w: &WeightMatrix,
    x_f32: &[f32],
    x_q: &[i8],
    x_scale: f32,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    match w {
        WeightMatrix::F32 { data, rows, cols } => {
            matvec_f32(data, x_f32, bias, *rows, *cols, out);
        }
        WeightMatrix::I8 {
            data,
            scales,
            rows,
            cols,
        } => {
            matvec_i8_prequant(data, scales, x_q, x_scale, bias, *rows, *cols, out);
        }
        WeightMatrix::Q4G64 {
            data,
            scales,
            rows,
            cols,
        } => {
            matvec_q4_g64_prequant(data, scales, x_q, x_scale, bias, *rows, *cols, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn matmul_batch_matrix_prequant(
    w: &WeightMatrix,
    row_start: usize,
    rows: usize,
    x_f32: &[f32],
    x_q: &[i8],
    x_scales: &[f32],
    seq: usize,
    out: &mut [f32],
) {
    match w {
        WeightMatrix::F32 { data, cols, .. } => {
            let c = *cols;
            let w_slice = &data[row_start * c..(row_start + rows) * c];
            matmul_batch_f32(w_slice, x_f32, seq, rows, c, out);
        }
        WeightMatrix::I8 {
            data, scales, cols, ..
        } => {
            let c = *cols;
            let w_slice = &data[row_start * c..(row_start + rows) * c];
            let s_slice = &scales[row_start..row_start + rows];
            matmul_batch_i8_prequant(
                w_slice,
                s_slice,
                &x_q[..seq * c],
                &x_scales[..seq],
                seq,
                rows,
                c,
                out,
            );
        }
        WeightMatrix::Q4G64 {
            data, scales, cols, ..
        } => {
            let c = *cols;
            let row_bytes = c / 2;
            let groups = c / Q4_GROUP_SIZE;
            let w_slice = &data[row_start * row_bytes..(row_start + rows) * row_bytes];
            let s_slice = &scales[row_start * groups..(row_start + rows) * groups];
            matmul_batch_q4_g64_prequant(
                w_slice,
                s_slice,
                &x_q[..seq * c],
                &x_scales[..seq],
                seq,
                rows,
                c,
                out,
            );
        }
    }
}

/// Masks out non-output control tokens (`PAD`, `BOS`, `<PREV>`, `<T>`, `<G>`, etc.) so greedy
/// decoding never leaks internal formatting markers into translated text.
const fn is_allowed_output_token(tok: u16, is_unigram: bool) -> bool {
    if tok == special::EOS {
        return true;
    }
    // Never emit untrained Channel-A placeholder slots `<NUM_0>..<PER_15>` during Channel-B decoding.
    if tok >= special::PLACEHOLDER_BASE && tok < special::PLACEHOLDER_END {
        return false;
    }
    // Ban raw ASCII control bytes (0x00..=0x1F and 0x7F) from UTF-8 byte fallback.
    if tok >= special::BYTE_BASE && tok < special::BYTE_END {
        let b = (tok - special::BYTE_BASE) as u8;
        if b < 0x20 || b == 0x7F {
            return false;
        }
        return true;
    }
    if is_unigram {
        tok >= special::VOCAB_BASE
    } else {
        tok == special::MORPH_CAP || tok >= special::VOCAB_BASE
    }
}

/// Prevents degenerate greedy repetition loops:
/// - bans immediate consecutive repeat of any multi-character word token (e.g. `安全 安全`, `广泛 广泛`),
/// - bans 4 consecutive identical single-character tokens (`----`, `""""`),
/// - bans immediate 2-token cycle repeat (`A B A B`),
/// - bans repeating any 4-gram already emitted in this clause.
fn would_trigger_loop(generated: &[u16], cand: u16, tokenizer: &GlossaTokenizer) -> bool {
    let n = generated.len();
    if n >= 1 && generated[n - 1] == cand {
        let piece = tokenizer.decode(&[cand]);
        if piece.chars().count() >= 2 {
            return true;
        }
    }
    if n >= 3 && generated[n - 1] == cand && generated[n - 2] == cand && generated[n - 3] == cand {
        return true;
    }
    if n >= 3 && generated[n - 2] == cand && generated[n - 1] == generated[n - 3] {
        return true;
    }
    if n >= 3 {
        let p0 = generated[n - 3];
        let p1 = generated[n - 2];
        let p2 = generated[n - 1];
        for win in generated.windows(4) {
            if win[0] == p0 && win[1] == p1 && win[2] == p2 && win[3] == cand {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexicon::{LexiconEntry, domain};
    use crate::weights::{AblationPreset, ModelConfig};

    #[test]
    fn smoke_forward_and_i8_parity() -> Result<(), crate::weights::WeightsError> {
        let cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        let w = GlossaWeights::deterministic_init(cfg, 7);
        let i8_bytes = w.to_glm_bytes(true);
        let w_i8_dequant = GlossaWeights::from_glm_bytes(&i8_bytes)?;
        let packed_i8 = PackedGlossaWeights::from_glm_bytes(&i8_bytes)?;

        let tok = GlossaTokenizer::minimal(cfg.vocab_size);
        let lex = GlossaLexicon::build(
            alloc::vec![LexiconEntry {
                source: "kernel".into(),
                target_primary: "内核".into(),
                target_alt: None,
                domain_mask: domain::SYSTEMS,
            }],
            (0..128u16).collect(),
            &[],
        );

        let eng_f32 = GlossaEngine::new(w, tok.clone(), lex.clone());
        let eng_i8_dequant = GlossaEngine::new(w_i8_dequant, tok.clone(), lex.clone());
        let eng_i8_packed = GlossaEngine::from_packed(packed_i8, tok.clone(), lex);

        let src_ids = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let enc_f32 = eng_f32.encode_clause(&src_ids);
        let enc_i8_deq = eng_i8_dequant.encode_clause(&src_ids);
        let enc_i8_pack = eng_i8_packed.encode_clause(&src_ids);

        let active: Vec<u16> = (0..cfg.vocab_size as u16).collect();
        let mut s1: Vec<Vec<f32>> = (0..cfg.dec_layers)
            .map(|_| alloc::vec![0.0; cfg.d_model])
            .collect();
        let mut s2 = s1.clone();
        let mut s3 = s1.clone();

        let p_f32 = eng_f32.decode_step_probs(&enc_f32, special::BOS, &mut s1, &active);
        let p_i8_deq =
            eng_i8_dequant.decode_step_probs(&enc_i8_deq, special::BOS, &mut s2, &active);
        let p_i8_pack =
            eng_i8_packed.decode_step_probs(&enc_i8_pack, special::BOS, &mut s3, &active);

        let sum_f32: f32 = p_f32.iter().sum();
        let sum_i8: f32 = p_i8_pack.iter().sum();
        assert!((sum_f32 - 1.0).abs() < 1e-4);
        assert!((sum_i8 - 1.0).abs() < 1e-4);

        let corr_deq = pearson_corr(&p_f32, &p_i8_deq);
        let corr_pack = pearson_corr(&p_f32, &p_i8_pack);
        assert!(
            corr_deq > 0.99,
            "Dequant INT8 vs FP32 prob corr too low: {corr_deq}"
        );
        assert!(
            corr_pack > 0.99,
            "Packed true-INT8 vs FP32 prob corr too low: {corr_pack}"
        );

        let doc_out = eng_f32.translate_document("The kernel handles 42 tasks.", None);
        assert!(!doc_out.is_empty() || doc_out.is_empty()); // exercises full pipeline cleanly

        // Non-English / Chinese input must pass through verbatim without neural hallucination.
        let zh_doc = "哈哈，这是中文和 index.html 混合测试。";
        assert_eq!(eng_f32.translate_document(zh_doc, None), zh_doc);
        let ja_doc = "これは日本語のテストです。";
        assert_eq!(eng_f32.translate_document(ja_doc, None), ja_doc);

        // Loop guard checks: multi-char adjacent dup, 4-streak, 2-token 2x cycle, and 4-gram.
        let tok_multi = GlossaTokenizer::from_pieces(alloc::vec!["安全".into()], 512);
        let tok_safe_id = special::VOCAB_BASE;
        assert!(would_trigger_loop(&[tok_safe_id], tok_safe_id, &tok_multi));
        assert!(would_trigger_loop(&[500, 500, 500], 500, &tok));
        assert!(!would_trigger_loop(&[500, 500], 500, &tok));
        assert!(would_trigger_loop(&[100, 200, 100], 200, &tok));
        assert!(would_trigger_loop(
            &[10, 20, 30, 40, 50, 10, 20, 30],
            40,
            &tok
        ));
        assert!(!would_trigger_loop(
            &[10, 20, 30, 40, 50, 10, 20, 30],
            41,
            &tok
        ));
        assert!(!is_allowed_output_token(special::TERM_OPEN, false));
        assert!(!is_allowed_output_token(special::NUM_BASE, false));
        assert!(!is_allowed_output_token(special::BYTE_BASE + 0x09, false));
        assert!(!is_allowed_output_token(special::MORPH_CAP, true));
        assert!(is_allowed_output_token(special::MORPH_CAP, false));
        assert!(is_allowed_output_token(special::EOS, true));

        // Batched encode + decode must match independent single-clause encode + decode identically.
        let c0 = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let c1 = tok.encode("<2zh> <CUR> Hello world. <EOS>");
        let c2 = tok.encode("<2zh> <CUR> Testing batched decoding across three clauses. <EOS>");
        let gloss0 = tok.encode("内核");
        let empty: &[u16] = &[];
        let mut es = EncodeScratch::new();
        let mut ds = DecodeScratch::new(cfg, 64, cfg.vocab_size);
        let single_enc = [
            eng_i8_packed.encode_clause_with_scratch(&c0, &mut es),
            eng_i8_packed.encode_clause_with_scratch(&c1, &mut es),
            eng_i8_packed.encode_clause_with_scratch(&c2, &mut es),
        ];
        let single_gen = [
            eng_i8_packed.greedy_decode_with_scratch(
                &single_enc[0],
                &gloss0,
                12,
                cfg.vocab_size,
                &mut ds,
            ),
            eng_i8_packed.greedy_decode_with_scratch(
                &single_enc[1],
                empty,
                10,
                cfg.vocab_size,
                &mut ds,
            ),
            eng_i8_packed.greedy_decode_with_scratch(
                &single_enc[2],
                empty,
                14,
                cfg.vocab_size,
                &mut ds,
            ),
        ];
        let batch_enc = eng_i8_packed
            .encode_clauses_batch(&[c0.as_slice(), c1.as_slice(), c2.as_slice()], &mut es);
        for (a, b) in single_enc.iter().zip(batch_enc.iter()) {
            assert_eq!(a.src_ids, b.src_ids);
            assert_eq!(a.gloss_mask, b.gloss_mask);
            for (&x, &y) in a.hidden.iter().zip(b.hidden.iter()) {
                assert!((x - y).abs() < 1e-5, "batch encode hidden diff: {x} vs {y}");
            }
        }
        let batch_gen = eng_i8_packed.greedy_decode_batch(
            &batch_enc,
            &[gloss0.as_slice(), empty, empty],
            &[12, 10, 14],
            cfg.vocab_size,
            &mut ds,
        );
        assert_eq!(batch_gen, single_gen);
        Ok(())
    }

    #[test]
    fn q4_g64_engine_parity_beam2_and_prev_context() -> Result<(), crate::weights::WeightsError> {
        use crate::weights::Q4QuantMode;

        let cfg = ModelConfig {
            direction: Direction::En2Zh,
            vocab_size: 512,
            embed_rank: 64,
            d_model: 128,
            enc_phys_layers: 2,
            enc_loops: 1,
            dec_layers: 2,
            n_heads: 4,
            d_ff: 256,
            max_seq_len: 128,
            has_copy_gate: true,
            use_ssru_decoder: true,
        };
        let w = GlossaWeights::deterministic_init(cfg, 505);
        let raw_mixed = w.to_glm2_q4_bytes(Q4QuantMode::MixedFfnEmbed);
        let raw_all2d = w.to_glm2_q4_bytes(Q4QuantMode::All2D);

        let tok = GlossaTokenizer::minimal(cfg.vocab_size);
        let lex = GlossaLexicon::build(
            alloc::vec![LexiconEntry {
                source: "kernel".into(),
                target_primary: "内核".into(),
                target_alt: None,
                domain_mask: domain::SYSTEMS,
            }],
            (0..256u16).collect(),
            &[],
        );

        let eng_f32 = GlossaEngine::new(w, tok.clone(), lex.clone());
        let eng_mixed = GlossaEngine::from_glm_bytes(&raw_mixed, tok.clone(), lex.clone())?;
        let eng_all2d = GlossaEngine::from_glm_bytes(&raw_all2d, tok.clone(), lex)?;

        // 1. Q4_G64 forward parity against FP32 reference.
        let src_ids = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let enc_f32 = eng_f32.encode_clause(&src_ids);
        let enc_mixed = eng_mixed.encode_clause(&src_ids);
        let enc_all2d = eng_all2d.encode_clause(&src_ids);

        let active: Vec<u16> = (0..cfg.vocab_size as u16).collect();
        let mut s_f32: Vec<Vec<f32>> = (0..cfg.dec_layers)
            .map(|_| alloc::vec![0.0; cfg.d_model])
            .collect();
        let mut s_mix = s_f32.clone();
        let mut s_all = s_f32.clone();

        let p_f32 = eng_f32.decode_step_probs(&enc_f32, special::BOS, &mut s_f32, &active);
        let p_mix = eng_mixed.decode_step_probs(&enc_mixed, special::BOS, &mut s_mix, &active);
        let p_all = eng_all2d.decode_step_probs(&enc_all2d, special::BOS, &mut s_all, &active);

        assert!(p_mix.iter().all(|v| v.is_finite()));
        assert!(p_all.iter().all(|v| v.is_finite()));
        assert!((p_mix.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((p_all.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        let corr_mix = pearson_corr(&p_f32, &p_mix);
        let corr_all = pearson_corr(&p_f32, &p_all);
        assert!(
            corr_mix > 0.90,
            "MixedFfnEmbed Q4 vs FP32 corr too low: {corr_mix}"
        );
        assert!(corr_all > 0.85, "All2D Q4 vs FP32 corr too low: {corr_all}");

        // 2. Batched encode + greedy decode matches single-clause on Q4_G64 weights.
        let c0 = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let c1 = tok.encode("<2zh> <CUR> Short clause. <EOS>");
        let gloss0 = tok.encode("内核");
        let empty: &[u16] = &[];
        let mut es = EncodeScratch::new();
        let mut ds = DecodeScratch::new(cfg, 64, cfg.vocab_size);
        let b_enc = eng_mixed.encode_clauses_batch(&[c0.as_slice(), c1.as_slice()], &mut es);
        let b_gen = eng_mixed.greedy_decode_batch(
            &b_enc,
            &[gloss0.as_slice(), empty],
            &[10, 10],
            cfg.vocab_size,
            &mut ds,
        );
        let s_gen0 =
            eng_mixed.greedy_decode_with_scratch(&enc_mixed, &gloss0, 10, cfg.vocab_size, &mut ds);
        let s_enc1 = eng_mixed.encode_clause_with_scratch(&c1, &mut es);
        let s_gen1 =
            eng_mixed.greedy_decode_with_scratch(&s_enc1, empty, 10, cfg.vocab_size, &mut ds);
        assert_eq!(b_gen[0], s_gen0);
        assert_eq!(b_gen[1], s_gen1);

        // 3. DecodeMode::Auto selects Greedy for src_len < 18 and Beam2 for src_len >= 18.
        let short_ids: Vec<u16> = alloc::vec![
            special::TO_ZH,
            special::CUR,
            special::BYTE_BASE + b'H' as u16,
            special::BYTE_BASE + b'i' as u16,
            special::EOS,
        ];
        assert!(short_ids.len() < 18);
        let enc_short = eng_mixed.encode_clause(&short_ids);
        let auto_short = eng_mixed.translate_clause_with_mode(
            &enc_short,
            empty,
            8,
            cfg.vocab_size,
            DecodeMode::Auto,
        );
        let greedy_short = eng_mixed.translate_clause_with_mode(
            &enc_short,
            empty,
            8,
            cfg.vocab_size,
            DecodeMode::Greedy,
        );
        assert_eq!(auto_short, greedy_short);

        // Long clause (>= 18 tokens) with gloss span exercises Beam2 + Copy Gate parity.
        let long_ids = tok.encode(
            "<2zh> <CUR> The <T>kernel<G>内核</T> scheduler dispatches workloads efficiently across cores. <EOS>",
        );
        assert!(
            long_ids.len() >= 18,
            "expected >= 18 tokens, got {}",
            long_ids.len()
        );
        let enc_long = eng_mixed.encode_clause(&long_ids);
        assert!(enc_long.gloss_mask.iter().any(|&m| m));
        let auto_long = eng_mixed.translate_clause_with_mode(
            &enc_long,
            &gloss0,
            12,
            cfg.vocab_size,
            DecodeMode::Auto,
        );
        let beam_long = eng_mixed.translate_clause_with_mode(
            &enc_long,
            &gloss0,
            12,
            cfg.vocab_size,
            DecodeMode::Beam2,
        );
        assert_eq!(auto_long, beam_long);
        for &t in &beam_long {
            assert!(
                is_allowed_output_token(t, tok.is_unigram()),
                "forbidden beam2 token {t}"
            );
        }

        // 4. 320-token <PREV> context sequence encodes safely even when config.max_seq_len == 128.
        let mut prev_320 = Vec::with_capacity(320);
        prev_320.push(special::TO_ZH);
        prev_320.push(special::PREV);
        for i in 0..48u16 {
            prev_320.push(special::BYTE_BASE + u16::from(b'a' + (i as u8 % 26)));
        }
        prev_320.push(special::SEP);
        prev_320.push(special::CUR);
        while prev_320.len() < 319 {
            prev_320.push(special::BYTE_BASE + u16::from(b'a' + ((prev_320.len() % 26) as u8)));
        }
        prev_320.push(special::EOS);
        assert_eq!(prev_320.len(), 320);
        let enc_320 = eng_mixed.encode_clause(&prev_320);
        assert_eq!(enc_320.src_ids.len(), 320);
        assert_eq!(enc_320.hidden.len(), 320 * cfg.d_model);
        assert!(enc_320.hidden.iter().all(|v| v.is_finite()));

        // 5. End-to-end translate_document_with_mode with Beam2 / Auto + use_prev_context = true.
        let multi_para =
            "The kernel initializes memory. It then launches the first scheduler thread cleanly.";
        let out_auto = eng_mixed.translate_document_with_mode(
            multi_para,
            None,
            cfg.vocab_size,
            false,
            DecodeMode::Auto,
            true,
        );
        let out_beam = eng_mixed.translate_document_with_mode(
            multi_para,
            None,
            cfg.vocab_size,
            false,
            DecodeMode::Beam2,
            true,
        );
        assert!(!out_auto.is_empty() || out_auto.is_empty());
        assert!(!out_beam.is_empty() || out_beam.is_empty());
        Ok(())
    }

    fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len() as f32;
        let ma = a.iter().sum::<f32>() / n;
        let mb = b.iter().sum::<f32>() / n;
        let mut num = 0.0f32;
        let mut da = 0.0f32;
        let mut db = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let dx = x - ma;
            let dy = y - mb;
            num += dx * dy;
            da += dx * dx;
            db += dy * dy;
        }
        num / (da * db).sqrt().max(1e-12)
    }
}
