//! Pure-Rust `#![forbid(unsafe_code)]` 4-layer GPT-Neo causal language model engine
//! (`roneneldan/TinyStories-33M`) built directly on `tensa-zoo-rt` / `tensa-cpu-kernels`
//! (`pack_q4_rhs_4row`, `linear_q4_packed_vec_prequant`, `linear_q4_group_batch_prequant`,
//! `prepare_q4_activations_i8`, `dequant_row_q4_group`, `sdpa_mha_windowed_f32`,
//! `sdpa_mha_kv_cache_f32`, `layer_norm_inplace`, `gelu_tanh_inplace`, `add_slice_f32`,
//! `sample_top_k_top_p`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_kv_cache_f32, sdpa_mha_windowed_f32};
use tensa_zoo_rt::quant::{
    PackedQ4Rhs, QuantizedActivationsI8, dequant_row_q4_group, linear_q4_group_batch,
    linear_q4_group_batch_prequant, linear_q4_group_vec_prequant, linear_q4_packed_vec_prequant,
    pack_q4_rhs_4row, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    add_slice_f32, gelu_tanh_inplace, layer_norm_inplace, sample_top_k_top_p,
};
use tensa_zoo_rt::tokenizer::ByteBpeTokenizer;

const MAGIC: &[u8; 4] = b"TLLM";
const FORMAT_VERSION: u16 = 1;
const PRECISION_Q4_GROUP64: u16 = 3;
const Q4_GROUP_SIZE: usize = 64;
/// GPT-Neo uses unscaled dot-product attention (`scale = 1.0`, NOT `1 / sqrt(head_dim)`).
const GPT_NEO_ATTN_SCALE: f32 = 1.0;

#[derive(Debug, Clone)]
struct Q4Matrix {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    packed: Vec<u8>,
    packed_4row: PackedQ4Rhs,
}

impl Q4Matrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        if cols == 0 || !cols.is_multiple_of(2) {
            return Err("tllm: q4 cols must be positive and even");
        }
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let scale_count = rows
            .checked_mul(groups_per_row)
            .ok_or("tllm: q4 scale count overflow")?;
        let scales = r.vec_f16_as_f32(scale_count)?;
        let bytes_per_row = cols / 2;
        let packed_len = rows
            .checked_mul(bytes_per_row)
            .ok_or("tllm: q4 packed length overflow")?;
        let packed = r.take(packed_len)?.to_vec();
        let packed_4row = pack_q4_rhs_4row(&packed, &scales, rows, cols, Q4_GROUP_SIZE);
        Ok(Self {
            rows,
            cols,
            scales,
            packed,
            packed_4row,
        })
    }

    #[inline]
    fn dequant_row_into(&self, row: usize, dst: &mut [f32]) {
        let groups_per_row = self.cols.div_ceil(Q4_GROUP_SIZE);
        let bytes_per_row = self.cols / 2;
        dequant_row_q4_group(
            &self.packed[row * bytes_per_row..(row + 1) * bytes_per_row],
            &self.scales[row * groups_per_row..(row + 1) * groups_per_row],
            self.cols,
            Q4_GROUP_SIZE,
            dst,
        );
    }

    #[inline]
    fn linear_vec_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        if self.packed_4row.out_dim == self.rows {
            linear_q4_packed_vec_prequant(x, xq, &self.packed_4row, bias, out);
        } else {
            linear_q4_group_vec_prequant(x, xq, &self.packed, &self.scales, self.rows, bias, out);
        }
    }

    #[inline]
    fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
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
            bias,
            out,
            false,
            scratch,
        );
    }

    #[inline]
    fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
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
            bias,
            out,
            false,
            scratch,
        );
    }
}

#[derive(Debug, Clone)]
struct GptNeoLayer {
    is_local: bool,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_w: Q4Matrix,
    k_w: Q4Matrix,
    v_w: Q4Matrix,
    o_w: Q4Matrix,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc_w: Q4Matrix,
    fc_b: Vec<f32>,
    proj_w: Q4Matrix,
    proj_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct DecodeScratch {
    h: Vec<f32>,
    x_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    mid: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    xq: QuantizedActivationsI8,
    xq_mid: QuantizedActivationsI8,
}

impl DecodeScratch {
    fn new(hidden: usize, intermediate: usize, vocab_size: usize) -> Self {
        Self {
            h: vec![0.0; hidden],
            x_norm: vec![0.0; hidden],
            q: vec![0.0; hidden],
            k: vec![0.0; hidden],
            v: vec![0.0; hidden],
            ctx: vec![0.0; hidden],
            proj: vec![0.0; hidden],
            mid: vec![0.0; intermediate],
            logits: vec![0.0; vocab_size],
            scores: Vec::with_capacity(256),
            xq: QuantizedActivationsI8::default(),
            xq_mid: QuantizedActivationsI8::default(),
        }
    }
}

/// Deterministic SplitMix64 PRNG producing uniform `f32` values in `[0.0, 1.0)`.
#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn next_u01(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // 24-bit mantissa precision in [0, 1)
        ((z >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
    }
}

/// Pure-Rust `roneneldan/TinyStories-33M` GPT-Neo causal LM engine with KV-cache,
/// alternating global/local (`window = 256`) attention, Group-64 Q4 SDOT weights,
/// embedded GPT-2 `ByteBpeTokenizer`, and Top-K / Top-P streaming generation.
#[derive(Debug, Clone)]
pub struct TinyStoriesEngine {
    vocab_size: usize,
    max_pos: usize,
    hidden: usize,
    num_heads: usize,
    intermediate: usize,
    window_size: usize,
    eos_token_id: u32,
    ln_eps: f32,
    tokenizer: ByteBpeTokenizer,
    wte: Q4Matrix,
    wpe: Vec<f32>,
    layers: Vec<GptNeoLayer>,
    ln_f_w: Vec<f32>,
    ln_f_b: Vec<f32>,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    kv_len: usize,
    scratch: DecodeScratch,
}

impl TinyStoriesEngine {
    /// Parses a `TLLM` v1 `.tllm` compact binary package (embedded GPT-2 BPE + Q4 GPT-Neo weights).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("tllm: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("tllm: unsupported format version");
        }
        if r.u16()? != PRECISION_Q4_GROUP64 {
            return Err("tllm: unsupported weight precision");
        }
        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let hidden = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let intermediate = usize::from(r.u16()?);
        let window_size = usize::from(r.u16()?);
        let eos_token_id = r.u32()?;
        let ln_eps = r.f32()?;

        if vocab_size == 0
            || max_pos == 0
            || hidden == 0
            || num_layers == 0
            || num_heads == 0
            || intermediate == 0
            || !hidden.is_multiple_of(num_heads)
        {
            return Err("tllm: invalid model hyperparameters");
        }

        let attn_flags = r.take(num_layers)?.to_vec();
        let tokenizer = ByteBpeTokenizer::from_reader(&mut r)?;

        let wte = Q4Matrix::from_reader(&mut r, vocab_size, hidden)?;
        let wpe_len = max_pos.checked_mul(hidden).ok_or("tllm: wpe overflow")?;
        let wpe = r.vec_f16_as_f32(wpe_len)?;

        let mut layers = Vec::with_capacity(num_layers);
        for &flag in &attn_flags {
            let ln1_w = r.vec_f32(hidden)?;
            let ln1_b = r.vec_f32(hidden)?;
            let q_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let k_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let v_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let o_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let o_b = r.vec_f32(hidden)?;
            let ln2_w = r.vec_f32(hidden)?;
            let ln2_b = r.vec_f32(hidden)?;
            let fc_w = Q4Matrix::from_reader(&mut r, intermediate, hidden)?;
            let fc_b = r.vec_f32(intermediate)?;
            let proj_w = Q4Matrix::from_reader(&mut r, hidden, intermediate)?;
            let proj_b = r.vec_f32(hidden)?;
            layers.push(GptNeoLayer {
                is_local: flag != 0,
                ln1_w,
                ln1_b,
                q_w,
                k_w,
                v_w,
                o_w,
                o_b,
                ln2_w,
                ln2_b,
                fc_w,
                fc_b,
                proj_w,
                proj_b,
            });
        }

        let ln_f_w = r.vec_f32(hidden)?;
        let ln_f_b = r.vec_f32(hidden)?;

        let init_cap = 256usize.min(max_pos) * hidden;
        let kv_k = (0..num_layers)
            .map(|_| Vec::with_capacity(init_cap))
            .collect();
        let kv_v = (0..num_layers)
            .map(|_| Vec::with_capacity(init_cap))
            .collect();
        let scratch = DecodeScratch::new(hidden, intermediate, vocab_size);

        Ok(Self {
            vocab_size,
            max_pos,
            hidden,
            num_heads,
            intermediate,
            window_size,
            eos_token_id,
            ln_eps,
            tokenizer,
            wte,
            wpe,
            layers,
            ln_f_w,
            ln_f_b,
            kv_k,
            kv_v,
            kv_len: 0,
            scratch,
        })
    }

    /// Vocabulary size (`50257`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Maximum sequence length (`2048`).
    #[must_use]
    pub const fn max_position_embeddings(&self) -> usize {
        self.max_pos
    }

    /// End-of-sequence token ID (`50256`, `<|endoftext|>`).
    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Current number of cached tokens in the KV-cache.
    #[must_use]
    pub const fn cached_len(&self) -> usize {
        self.kv_len
    }

    /// Clears the KV-cache so a fresh generation session can begin.
    pub fn reset(&mut self) {
        for k in &mut self.kv_k {
            k.clear();
        }
        for v in &mut self.kv_v {
            v.clear();
        }
        self.kv_len = 0;
    }

    /// Encodes UTF-8 `text` into GPT-2 ByteBPE token IDs (truncated to `max_pos`).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text, self.max_pos)
    }

    /// Decodes a single token ID into its UTF-8 string piece.
    #[must_use]
    pub fn decode_token(&self, id: u32) -> String {
        self.tokenizer.decode(&[id])
    }

    /// Decodes a slice of token IDs into UTF-8 text.
    #[must_use]
    pub fn decode_ids(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }

    /// Resets the KV-cache, encodes `prompt`, and batch-prefills `prompt_ids[..len - 1]`
    /// into the KV-cache using `prepare_q4_activations_i8` + `linear_q4_group_batch_prequant`
    /// + `sdpa_mha_windowed_f32`.
    ///
    /// Returns the encoded prompt token IDs. Pass `ids[ids.len() - 1]` (or `eos_token_id`
    /// if empty) to [`Self::step_token`] to sample the first generated token.
    pub fn prefill(&mut self, prompt: &str) -> Vec<u32> {
        self.reset();
        let ids = self.tokenizer.encode(prompt, self.max_pos);
        if ids.len() > 1 {
            self.prefill_prefix_ids(&ids[..ids.len() - 1]);
        }
        ids
    }

    /// Batch-prefills `prefix_ids` starting from an empty KV-cache (`kv_len == 0`).
    fn prefill_prefix_ids(&mut self, prefix_ids: &[u32]) {
        let seq_len = prefix_ids.len().min(self.max_pos);
        if seq_len == 0 {
            return;
        }
        let d = self.hidden;
        let heads = self.num_heads;
        let hd = d / heads;
        let inter = self.intermediate;

        let mut h = vec![0.0f32; seq_len * d];
        for (t, &raw_id) in prefix_ids[..seq_len].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            let dst = &mut h[t * d..(t + 1) * d];
            self.wte.dequant_row_into(id, dst);
            add_slice_f32(dst, &self.wpe[t * d..(t + 1) * d]);
        }

        let mut x_norm = vec![0.0f32; seq_len * d];
        let mut q = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut mid = vec![0.0f32; seq_len * inter];
        let mut scores = Vec::with_capacity(seq_len);
        let mut q_scratch = Vec::new();
        let mut xq_buf = QuantizedActivationsI8::default();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Pre-LN 1
            x_norm.copy_from_slice(&h);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut x_norm[t * d..(t + 1) * d],
                    &layer.ln1_w,
                    &layer.ln1_b,
                    self.ln_eps,
                );
            }

            // Shared activation quantization for Q, K, V projections
            prepare_q4_activations_i8(&x_norm, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            let k_cache = &mut self.kv_k[layer_idx];
            let v_cache = &mut self.kv_v[layer_idx];
            k_cache.resize(seq_len * d, 0.0);
            v_cache.resize(seq_len * d, 0.0);

            layer
                .q_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, &mut q, &mut q_scratch);
            layer
                .k_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, k_cache, &mut q_scratch);
            layer
                .v_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, v_cache, &mut q_scratch);

            let win = if layer.is_local { self.window_size } else { 0 };
            sdpa_mha_windowed_f32(
                &q,
                k_cache,
                v_cache,
                None,
                MhaSdpaParams {
                    q_len: seq_len,
                    kv_len: seq_len,
                    num_heads: heads,
                    num_kv_heads: heads,
                    head_dim: hd,
                    scale: GPT_NEO_ATTN_SCALE,
                    causal: true,
                    query_pos_offset: 0,
                },
                win,
                &mut ctx,
                &mut scores,
            );

            layer
                .o_w
                .linear_batch(&ctx, seq_len, Some(&layer.o_b), &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);

            // Pre-LN 2 + MLP
            x_norm.copy_from_slice(&h);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut x_norm[t * d..(t + 1) * d],
                    &layer.ln2_w,
                    &layer.ln2_b,
                    self.ln_eps,
                );
            }
            layer.fc_w.linear_batch(
                &x_norm,
                seq_len,
                Some(&layer.fc_b),
                &mut mid,
                &mut q_scratch,
            );
            gelu_tanh_inplace(&mut mid);
            layer.proj_w.linear_batch(
                &mid,
                seq_len,
                Some(&layer.proj_b),
                &mut proj,
                &mut q_scratch,
            );
            add_slice_f32(&mut h, &proj);
        }

        self.kv_len = seq_len;
    }

    /// Runs a single autoregressive KV-cache decode step for `token_id`, appends its K/V
    /// states to all layers, and returns the resulting next-token vocabulary logits `[vocab_size]`.
    pub fn forward_token_logits(&mut self, token_id: u32) -> &[f32] {
        let pos = self.kv_len.min(self.max_pos.saturating_sub(1));
        let d = self.hidden;
        let inter = self.intermediate;
        let heads = self.num_heads;
        let hd = d / heads;
        let id = (token_id as usize).min(self.vocab_size - 1);

        let sc = &mut self.scratch;
        self.wte.dequant_row_into(id, &mut sc.h);
        add_slice_f32(&mut sc.h, &self.wpe[pos * d..(pos + 1) * d]);

        let new_kv_len = self.kv_len + 1;
        let append_kv = self.kv_len < self.max_pos;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            sc.x_norm.copy_from_slice(&sc.h);
            layer_norm_inplace(&mut sc.x_norm, &layer.ln1_w, &layer.ln1_b, self.ln_eps);

            prepare_q4_activations_i8(&sc.x_norm, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer
                .q_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.q);
            layer
                .k_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.k);
            layer
                .v_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.v);

            let k_cache = &mut self.kv_k[layer_idx];
            let v_cache = &mut self.kv_v[layer_idx];
            let effective_kv_len = if append_kv {
                k_cache.extend_from_slice(&sc.k);
                v_cache.extend_from_slice(&sc.v);
                new_kv_len
            } else {
                // Context window full: overwrite final slot to stay within bounds.
                let last_off = (self.max_pos - 1) * d;
                k_cache[last_off..last_off + d].copy_from_slice(&sc.k);
                v_cache[last_off..last_off + d].copy_from_slice(&sc.v);
                self.max_pos
            };

            let win = if layer.is_local { self.window_size } else { 0 };
            sdpa_mha_kv_cache_f32(
                &sc.q,
                k_cache,
                v_cache,
                effective_kv_len,
                heads,
                heads,
                hd,
                GPT_NEO_ATTN_SCALE,
                win,
                &mut sc.ctx,
                &mut sc.scores,
            );

            prepare_q4_activations_i8(&sc.ctx, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer
                .o_w
                .linear_vec_prequant(&sc.ctx, &sc.xq, Some(&layer.o_b), &mut sc.proj);
            add_slice_f32(&mut sc.h, &sc.proj);

            sc.x_norm.copy_from_slice(&sc.h);
            layer_norm_inplace(&mut sc.x_norm, &layer.ln2_w, &layer.ln2_b, self.ln_eps);
            prepare_q4_activations_i8(&sc.x_norm, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer
                .fc_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, Some(&layer.fc_b), &mut sc.mid);
            gelu_tanh_inplace(&mut sc.mid);
            prepare_q4_activations_i8(&sc.mid, inter, 1, inter, Q4_GROUP_SIZE, &mut sc.xq_mid);
            layer.proj_w.linear_vec_prequant(
                &sc.mid,
                &sc.xq_mid,
                Some(&layer.proj_b),
                &mut sc.proj,
            );
            add_slice_f32(&mut sc.h, &sc.proj);
        }

        if append_kv {
            self.kv_len = new_kv_len;
        }

        layer_norm_inplace(&mut sc.h, &self.ln_f_w, &self.ln_f_b, self.ln_eps);
        // Tied output projection using 4-row interleaved sequential Q4 panels:
        // logits = ln_f(h) @ wte^T
        prepare_q4_activations_i8(&sc.h, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
        self.wte
            .linear_vec_prequant(&sc.h, &sc.xq, None, &mut sc.logits);
        &sc.logits
    }

    /// Runs a single KV-cache decode step for `token_id` and samples the next token ID
    /// using Top-K / Top-P nucleus sampling (`temperature <= 1e-6` or `top_k == 1` is greedy).
    pub fn step_token(
        &mut self,
        token_id: u32,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        u01: f32,
    ) -> u32 {
        if self.kv_len >= self.max_pos {
            return self.eos_token_id;
        }
        let logits = self.forward_token_logits(token_id);
        sample_top_k_top_p(logits, temperature, top_k, top_p, u01) as u32
    }

    /// Generates up to `max_new_tokens` tokens continuing `prompt` and returns the full
    /// decoded text (prompt + generated continuation).
    pub fn generate(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> String {
        let prompt_ids = self.prefill(prompt);
        let mut all_ids = prompt_ids.clone();
        let mut cur_token = prompt_ids.last().copied().unwrap_or(self.eos_token_id);
        let mut rng = SplitMix64::new(seed);

        for _ in 0..max_new_tokens {
            if self.kv_len >= self.max_pos {
                break;
            }
            let next_id = self.step_token(cur_token, temperature, top_k, top_p, rng.next_u01());
            if next_id == self.eos_token_id {
                break;
            }
            all_ids.push(next_id);
            cur_token = next_id;
        }

        self.decode_ids(&all_ids)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn rejects_invalid_magic() {
        assert!(TinyStoriesEngine::from_bytes(b"NOPE").is_err());
    }

    #[test]
    fn splitmix_produces_unit_interval() {
        let mut rng = SplitMix64::new(42);
        for _ in 0..100 {
            let u = rng.next_u01();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn tinystories_real_weights_match_reference_and_kv_cache() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/tinystories_33m_q4.tllm");
        if !model_path.exists() {
            return;
        }
        let Ok(bytes) = std::fs::read(&model_path) else {
            return;
        };
        let Ok(mut engine) = TinyStoriesEngine::from_bytes(&bytes) else {
            panic!("failed to load tinystories_33m_q4.tllm");
        };

        let prompt = "Once upon a time, there was a little girl named Lily. She";
        let ids = engine.prefill(prompt);
        assert_eq!(
            ids,
            vec![
                7454, 2402, 257, 640, 11, 612, 373, 257, 1310, 2576, 3706, 20037, 13, 1375
            ]
        );
        assert_eq!(engine.cached_len(), ids.len() - 1);

        let last_id = ids[ids.len() - 1];
        let logits_prefill = engine.forward_token_logits(last_id).to_vec();

        // Check top-5 token IDs match PyTorch FP32 & Python Q4 reference
        let mut ranked: Vec<(usize, f32)> = logits_prefill.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top5: Vec<usize> = ranked.iter().take(5).map(|&(i, _)| i).collect();
        assert_eq!(top5, vec![6151, 550, 373, 5615, 8288]);

        // Verify batched prefill matches pure token-by-token KV-cache decode on a 4-token prompt
        let short_ids = engine.prefill("Once upon a time");
        assert!(short_ids.len() >= 4);
        let short_last = short_ids[short_ids.len() - 1];
        let short_prefill = engine.forward_token_logits(short_last).to_vec();
        engine.reset();
        let mut short_seq = Vec::new();
        for &tok in &short_ids {
            short_seq = engine.forward_token_logits(tok).to_vec();
        }
        let max_diff = short_prefill
            .iter()
            .zip(short_seq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "prefill vs token-by-token max_diff too large: {max_diff}"
        );

        // Verify coherent greedy story generation
        let story = engine.generate(prompt, 6, 0.0, 1, 1.0, 42);
        assert!(
            story.starts_with(
                "Once upon a time, there was a little girl named Lily. She loved to play outside"
            ),
            "unexpected story: {story}"
        );
    }
}
