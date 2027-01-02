//! Pure-Rust `#![forbid(unsafe_code)]` 30-layer Llama GQA causal instruction LLM engine
//! (`HuggingFaceTB/SmolLM2-135M-Instruct`, Apache-2.0) built directly on `tensa-zoo-rt` /
//! `tensa-cpu-kernels` (`rms_norm_inplace`, `rms_norm_into`, `rope_apply_cos_sin_half_split_f32`,
//! `pack_q4_rhs_4row`, `linear_q4_packed_vec_prequant`, `linear_q4_group_batch_prequant`,
//! `prepare_q4_activations_i8`, `dequant_row_q4_group`, `sdpa_mha_strided_f32`,
//! `sdpa_mha_kv_cache_f32`, `swiglu_f32`, `add_slice_f32`, `sample_top_k_top_p`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{
    MhaSdpaParams, rope_apply_cos_sin_half_split_f32, sdpa_mha_kv_cache_f32, sdpa_mha_strided_f32,
};
use tensa_zoo_rt::math::{powf_fast, sin_cos_fast};
use tensa_zoo_rt::norm::{rms_norm_inplace, rms_norm_into};
use tensa_zoo_rt::quant::{
    PackedQ4Rhs, QuantizedActivationsI8, dequant_row_q4_group, linear_q4_group_batch,
    linear_q4_group_batch_prequant, linear_q4_group_vec_prequant, linear_q4_packed_vec_prequant,
    pack_q4_rhs_4row, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{add_slice_f32, sample_top_k_top_p, swiglu_f32};
use tensa_zoo_rt::tokenizer::ByteBpeTokenizer;

const MAGIC: &[u8; 4] = b"SLLM";
const FORMAT_VERSION: u16 = 1;
const PRECISION_Q4_GROUP64: u16 = 3;
const Q4_GROUP_SIZE: usize = 64;

/// Default ChatML system prompt matching `HuggingFaceTB/SmolLM2-135M-Instruct`.
pub const DEFAULT_SYSTEM_PROMPT: &str =
    "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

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
            return Err("sllm: q4 cols must be positive and even");
        }
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let scale_count = rows
            .checked_mul(groups_per_row)
            .ok_or("sllm: q4 scale count overflow")?;
        let scales = r.vec_f16_as_f32(scale_count)?;
        let bytes_per_row = cols / 2;
        let packed_len = rows
            .checked_mul(bytes_per_row)
            .ok_or("sllm: q4 packed length overflow")?;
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
    fn linear_vec_prequant(&self, x: &[f32], xq: &QuantizedActivationsI8, out: &mut [f32]) {
        if self.packed_4row.out_dim == self.rows {
            linear_q4_packed_vec_prequant(x, xq, &self.packed_4row, None, out);
        } else {
            linear_q4_group_vec_prequant(x, xq, &self.packed, &self.scales, self.rows, None, out);
        }
    }

    #[inline]
    fn linear_batch(&self, x: &[f32], seq_len: usize, out: &mut [f32], scratch: &mut Vec<f32>) {
        linear_q4_group_batch(
            x,
            self.cols,
            seq_len,
            self.cols,
            &self.packed,
            &self.scales,
            Q4_GROUP_SIZE,
            self.rows,
            None,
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
            None,
            out,
            false,
            scratch,
        );
    }
}

#[derive(Debug, Clone)]
struct LlamaLayer {
    in_norm_w: Vec<f32>,
    q_w: Q4Matrix,
    k_w: Q4Matrix,
    v_w: Q4Matrix,
    o_w: Q4Matrix,
    post_norm_w: Vec<f32>,
    gate_w: Q4Matrix,
    up_w: Q4Matrix,
    down_w: Q4Matrix,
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
    gate: Vec<f32>,
    up: Vec<f32>,
    mid: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    xq: QuantizedActivationsI8,
    xq_mid: QuantizedActivationsI8,
}

impl DecodeScratch {
    fn new(hidden: usize, kv_dim: usize, intermediate: usize, vocab_size: usize) -> Self {
        Self {
            h: vec![0.0; hidden],
            x_norm: vec![0.0; hidden],
            q: vec![0.0; hidden],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            ctx: vec![0.0; hidden],
            proj: vec![0.0; hidden],
            gate: vec![0.0; intermediate],
            up: vec![0.0; intermediate],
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
        ((z >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
    }
}

/// Pure-Rust `HuggingFaceTB/SmolLM2-135M-Instruct` 30-layer Llama GQA causal instruction LM
/// with RoPE, RMSNorm, SwiGLU, KV-cache, Group-64 Q4 4-row packed SDOT, and ChatML formatting.
#[derive(Debug, Clone)]
pub struct SmolLm2Engine {
    vocab_size: usize,
    max_pos: usize,
    hidden: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    intermediate: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    eot_token_id: u32,
    rms_norm_eps: f32,
    attn_scale: f32,
    inv_freqs: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    rope_len: usize,
    tokenizer: ByteBpeTokenizer,
    embed_tokens: Q4Matrix,
    layers: Vec<LlamaLayer>,
    final_norm_w: Vec<f32>,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    kv_len: usize,
    pending_token: Option<u32>,
    scratch: DecodeScratch,
}

impl SmolLm2Engine {
    /// Parses an `SLLM` v1 `.sllm` compact binary package (embedded ByteBPE + Q4 Llama weights).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("sllm: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("sllm: unsupported format version");
        }
        if r.u16()? != PRECISION_Q4_GROUP64 {
            return Err("sllm: unsupported weight precision");
        }
        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let hidden = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let num_kv_heads = usize::from(r.u16()?);
        let intermediate = usize::from(r.u16()?);
        let bos_token_id = r.u32()?;
        let eos_token_id = r.u32()?;
        let eot_token_id = r.u32()?;
        let rope_theta = r.f32()?;
        let rms_norm_eps = r.f32()?;

        if vocab_size == 0
            || max_pos == 0
            || hidden == 0
            || num_layers == 0
            || num_heads == 0
            || num_kv_heads == 0
            || intermediate == 0
            || !hidden.is_multiple_of(num_heads)
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err("sllm: invalid model hyperparameters");
        }

        let head_dim = hidden / num_heads;
        if !head_dim.is_multiple_of(2) {
            return Err("sllm: head_dim must be even");
        }
        let kv_dim = num_kv_heads * head_dim;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        let tokenizer = ByteBpeTokenizer::from_reader(&mut r)?;
        let embed_tokens = Q4Matrix::from_reader(&mut r, vocab_size, hidden)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let in_norm_w = r.vec_f32(hidden)?;
            let q_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let k_w = Q4Matrix::from_reader(&mut r, kv_dim, hidden)?;
            let v_w = Q4Matrix::from_reader(&mut r, kv_dim, hidden)?;
            let o_w = Q4Matrix::from_reader(&mut r, hidden, hidden)?;
            let post_norm_w = r.vec_f32(hidden)?;
            let gate_w = Q4Matrix::from_reader(&mut r, intermediate, hidden)?;
            let up_w = Q4Matrix::from_reader(&mut r, intermediate, hidden)?;
            let down_w = Q4Matrix::from_reader(&mut r, hidden, intermediate)?;
            layers.push(LlamaLayer {
                in_norm_w,
                q_w,
                k_w,
                v_w,
                o_w,
                post_norm_w,
                gate_w,
                up_w,
                down_w,
            });
        }

        let final_norm_w = r.vec_f32(hidden)?;

        let half = head_dim / 2;
        let inv_dim = 1.0 / (head_dim as f32);
        let inv_freqs: Vec<f32> = (0..half)
            .map(|i| 1.0 / powf_fast(rope_theta, (2 * i) as f32 * inv_dim))
            .collect();

        let init_cap = 256usize.min(max_pos) * kv_dim;
        let kv_k = (0..num_layers)
            .map(|_| Vec::with_capacity(init_cap))
            .collect();
        let kv_v = (0..num_layers)
            .map(|_| Vec::with_capacity(init_cap))
            .collect();
        let scratch = DecodeScratch::new(hidden, kv_dim, intermediate, vocab_size);

        let mut engine = Self {
            vocab_size,
            max_pos,
            hidden,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            intermediate,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            rms_norm_eps,
            attn_scale,
            inv_freqs,
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            rope_len: 0,
            tokenizer,
            embed_tokens,
            layers,
            final_norm_w,
            kv_k,
            kv_v,
            kv_len: 0,
            pending_token: None,
            scratch,
        };
        engine.ensure_rope_table(512.min(max_pos));
        Ok(engine)
    }

    fn ensure_rope_table(&mut self, needed_len: usize) {
        let target = needed_len.min(self.max_pos);
        if target <= self.rope_len {
            return;
        }
        let half = self.head_dim / 2;
        self.rope_cos.reserve((target - self.rope_len) * half);
        self.rope_sin.reserve((target - self.rope_len) * half);
        for pos in self.rope_len..target {
            let pos_f = pos as f32;
            for &freq in &self.inv_freqs {
                let (s, c) = sin_cos_fast(pos_f * freq);
                self.rope_cos.push(c);
                self.rope_sin.push(s);
            }
        }
        self.rope_len = target;
    }

    /// Vocabulary size (`49152`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Maximum sequence length (`8192`).
    #[must_use]
    pub const fn max_position_embeddings(&self) -> usize {
        self.max_pos
    }

    /// ChatML `<|im_start|>` BOS token ID (`1`).
    #[must_use]
    pub const fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    /// ChatML `<|im_end|>` EOS token ID (`2`).
    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// `<|endoftext|>` stop token ID (`0`).
    #[must_use]
    pub const fn eot_token_id(&self) -> u32 {
        self.eot_token_id
    }

    /// Current number of cached tokens in the KV-cache.
    #[must_use]
    pub const fn cached_len(&self) -> usize {
        self.kv_len
    }

    /// Clears the KV-cache and pending token to start a fresh chat session.
    pub fn reset(&mut self) {
        for k in &mut self.kv_k {
            k.clear();
        }
        for v in &mut self.kv_v {
            v.clear();
        }
        self.kv_len = 0;
        self.pending_token = None;
    }

    /// Encodes UTF-8 `text` into SmolLM2 token IDs, respecting ChatML special tokens
    /// (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) and SmolLM2's individual-digit
    /// pre-tokenization rule.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len().min(self.max_pos));
        let specials = [
            ("<|im_start|>", self.bos_token_id),
            ("<|im_end|>", self.eos_token_id),
            ("<|endoftext|>", self.eot_token_id),
        ];

        let mut rest = text;
        while !rest.is_empty() && out.len() < self.max_pos {
            let mut next_match: Option<(usize, usize, u32)> = None;
            for &(lit, id) in &specials {
                if let Some(pos) = rest.find(lit) {
                    let take = match next_match {
                        Some((best_pos, _, _)) => pos < best_pos,
                        None => true,
                    };
                    if take {
                        next_match = Some((pos, lit.len(), id));
                    }
                }
            }
            if let Some((pos, lit_len, id)) = next_match {
                if pos > 0 {
                    self.encode_regular_into(&rest[..pos], &mut out);
                }
                if out.len() < self.max_pos {
                    out.push(id);
                }
                rest = &rest[pos + lit_len..];
            } else {
                self.encode_regular_into(rest, &mut out);
                break;
            }
        }
        out
    }

    /// Splits ASCII digits individually (matching SmolLM2 `Digits { individual_digits: true }`
    /// before `ByteLevel` BPE) and appends token IDs into `out`.
    fn encode_regular_into(&self, text: &str, out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() && out.len() < self.max_pos {
            if bytes[i].is_ascii_digit() {
                if i > start {
                    let rem = self.max_pos - out.len();
                    out.extend_from_slice(&self.tokenizer.encode(&text[start..i], rem));
                }
                if out.len() < self.max_pos {
                    let digit_str = &text[i..i + 1];
                    if let Some(id) = self.tokenizer.token_id(digit_str) {
                        out.push(id);
                    }
                }
                i += 1;
                start = i;
            } else {
                i += 1;
            }
        }
        if start < bytes.len() && out.len() < self.max_pos {
            let rem = self.max_pos - out.len();
            out.extend_from_slice(&self.tokenizer.encode(&text[start..], rem));
        }
    }

    /// Decodes a single token ID into its UTF-8 string piece.
    #[must_use]
    pub fn decode_token(&self, id: u32) -> String {
        if id == self.bos_token_id || id == self.eos_token_id || id == self.eot_token_id {
            return String::new();
        }
        self.tokenizer.decode(&[id])
    }

    /// Decodes a slice of token IDs into UTF-8 text (omitting ChatML control tokens).
    #[must_use]
    pub fn decode_ids(&self, ids: &[u32]) -> String {
        let filtered: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| {
                id != self.bos_token_id && id != self.eos_token_id && id != self.eot_token_id
            })
            .collect();
        self.tokenizer.decode(&filtered)
    }

    /// Builds exact ChatML token IDs for a system + first user message turn.
    #[must_use]
    pub fn build_chat_turn_ids(&self, system: &str, user: &str) -> Vec<u32> {
        let sys = if system.trim().is_empty() {
            DEFAULT_SYSTEM_PROMPT
        } else {
            system.trim()
        };
        let mut prompt = String::with_capacity(sys.len() + user.len() + 96);
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(sys);
        prompt.push_str("<|im_end|>\n<|im_start|>user\n");
        prompt.push_str(user);
        prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");
        self.encode(&prompt)
    }

    /// Resets KV-cache, formats a ChatML system+user turn, batch-prefills `ids[..len - 1]`,
    /// and stages `ids[len - 1]` for [`Self::generate_next_token`].
    pub fn chat_start(&mut self, system: &str, user: &str) -> Vec<u32> {
        self.reset();
        let ids = self.build_chat_turn_ids(system, user);
        if ids.len() > 1 {
            self.prefill_append_ids(&ids[..ids.len() - 1]);
        }
        self.pending_token = ids.last().copied();
        ids
    }

    /// Appends a subsequent ChatML user turn onto the active conversation's KV-cache
    /// (closing the prior assistant turn with `<|im_end|>\n`) and stages the assistant header.
    pub fn chat_continue(&mut self, user: &str) -> Vec<u32> {
        let mut chunk = String::with_capacity(user.len() + 64);
        chunk.push_str("<|im_end|>\n<|im_start|>user\n");
        chunk.push_str(user);
        chunk.push_str("<|im_end|>\n<|im_start|>assistant\n");
        let ids = self.encode(&chunk);
        if ids.len() > 1 {
            self.prefill_append_ids(&ids[..ids.len() - 1]);
        }
        self.pending_token = ids.last().copied();
        ids
    }

    /// Resets the KV-cache, encodes `prompt`, and batch-prefills `ids[..len - 1]`.
    pub fn prefill(&mut self, prompt: &str) -> Vec<u32> {
        self.reset();
        let ids = self.encode(prompt);
        if ids.len() > 1 {
            self.prefill_append_ids(&ids[..ids.len() - 1]);
        }
        self.pending_token = ids.last().copied();
        ids
    }

    /// Resets KV-cache, prefills `prompt`, and immediately samples the first generated token.
    pub fn prefill_and_sample(
        &mut self,
        prompt: &str,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        u01: f32,
    ) -> u32 {
        let _ = self.prefill(prompt);
        self.generate_next_token(temperature, top_k, top_p, u01)
    }

    /// Batch-prefills `new_ids` starting at `self.kv_len` and appends them to the KV-cache.
    fn prefill_append_ids(&mut self, new_ids: &[u32]) {
        let avail = self.max_pos.saturating_sub(self.kv_len);
        let seq_len = new_ids.len().min(avail);
        if seq_len == 0 {
            return;
        }
        let pos_offset = self.kv_len;
        let total_kv = pos_offset + seq_len;
        self.ensure_rope_table(total_kv);

        let d = self.hidden;
        let kv_d = self.kv_dim;
        let heads = self.num_heads;
        let kv_heads = self.num_kv_heads;
        let hd = self.head_dim;
        let half = hd / 2;
        let inter = self.intermediate;

        let mut h = vec![0.0f32; seq_len * d];
        for (t, &raw_id) in new_ids[..seq_len].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            self.embed_tokens
                .dequant_row_into(id, &mut h[t * d..(t + 1) * d]);
        }

        let mut x_norm = vec![0.0f32; seq_len * d];
        let mut q = vec![0.0f32; seq_len * d];
        let mut k_new = vec![0.0f32; seq_len * kv_d];
        let mut v_new = vec![0.0f32; seq_len * kv_d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut gate = vec![0.0f32; seq_len * inter];
        let mut up = vec![0.0f32; seq_len * inter];
        let mut mid = vec![0.0f32; seq_len * inter];
        let mut scores = Vec::with_capacity(total_kv);
        let mut q_scratch = Vec::new();
        let mut xq_buf = QuantizedActivationsI8::default();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Pre-RMSNorm 1
            for t in 0..seq_len {
                rms_norm_into(
                    &h[t * d..(t + 1) * d],
                    &mut x_norm[t * d..(t + 1) * d],
                    Some(&layer.in_norm_w),
                    self.rms_norm_eps,
                );
            }

            prepare_q4_activations_i8(&x_norm, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            layer
                .q_w
                .linear_batch_prequant(&x_norm, &xq_buf, &mut q, &mut q_scratch);
            layer
                .k_w
                .linear_batch_prequant(&x_norm, &xq_buf, &mut k_new, &mut q_scratch);
            layer
                .v_w
                .linear_batch_prequant(&x_norm, &xq_buf, &mut v_new, &mut q_scratch);

            // Half-split RoPE on Q (9 heads) and K (3 KV heads)
            for t in 0..seq_len {
                let pos = pos_offset + t;
                let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                let q_row = t * d;
                for head in 0..heads {
                    let off = q_row + head * hd;
                    rope_apply_cos_sin_half_split_f32(&mut q[off..off + hd], cos, sin, false);
                }
                let k_row = t * kv_d;
                for kv_h in 0..kv_heads {
                    let off = k_row + kv_h * hd;
                    rope_apply_cos_sin_half_split_f32(&mut k_new[off..off + hd], cos, sin, false);
                }
            }

            let k_cache = &mut self.kv_k[layer_idx];
            let v_cache = &mut self.kv_v[layer_idx];
            k_cache.extend_from_slice(&k_new);
            v_cache.extend_from_slice(&v_new);

            sdpa_mha_strided_f32(
                &q,
                k_cache,
                v_cache,
                None,
                MhaSdpaParams {
                    q_len: seq_len,
                    kv_len: total_kv,
                    num_heads: heads,
                    num_kv_heads: kv_heads,
                    head_dim: hd,
                    scale: self.attn_scale,
                    causal: true,
                    query_pos_offset: pos_offset,
                },
                &mut ctx,
                &mut scores,
            );

            layer
                .o_w
                .linear_batch(&ctx, seq_len, &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);

            // Pre-RMSNorm 2 + SwiGLU MLP
            for t in 0..seq_len {
                rms_norm_into(
                    &h[t * d..(t + 1) * d],
                    &mut x_norm[t * d..(t + 1) * d],
                    Some(&layer.post_norm_w),
                    self.rms_norm_eps,
                );
            }
            prepare_q4_activations_i8(&x_norm, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            layer
                .gate_w
                .linear_batch_prequant(&x_norm, &xq_buf, &mut gate, &mut q_scratch);
            layer
                .up_w
                .linear_batch_prequant(&x_norm, &xq_buf, &mut up, &mut q_scratch);
            swiglu_f32(&gate, &up, &mut mid);
            layer
                .down_w
                .linear_batch(&mid, seq_len, &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);
        }

        self.kv_len = total_kv;
    }

    /// Runs a single autoregressive KV-cache decode step for `token_id`, appends its K/V
    /// states to all 30 layers, and returns the resulting vocabulary logits `[vocab_size]`.
    pub fn forward_token_logits(&mut self, token_id: u32) -> &[f32] {
        let pos = self.kv_len.min(self.max_pos.saturating_sub(1));
        self.ensure_rope_table(pos + 1);

        let d = self.hidden;
        let kv_d = self.kv_dim;
        let inter = self.intermediate;
        let heads = self.num_heads;
        let kv_heads = self.num_kv_heads;
        let hd = self.head_dim;
        let half = hd / 2;
        let id = (token_id as usize).min(self.vocab_size - 1);

        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];

        let sc = &mut self.scratch;
        self.embed_tokens.dequant_row_into(id, &mut sc.h);

        let new_kv_len = self.kv_len + 1;
        let append_kv = self.kv_len < self.max_pos;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rms_norm_into(
                &sc.h,
                &mut sc.x_norm,
                Some(&layer.in_norm_w),
                self.rms_norm_eps,
            );

            prepare_q4_activations_i8(&sc.x_norm, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer.q_w.linear_vec_prequant(&sc.x_norm, &sc.xq, &mut sc.q);
            layer.k_w.linear_vec_prequant(&sc.x_norm, &sc.xq, &mut sc.k);
            layer.v_w.linear_vec_prequant(&sc.x_norm, &sc.xq, &mut sc.v);

            for head in 0..heads {
                let off = head * hd;
                rope_apply_cos_sin_half_split_f32(&mut sc.q[off..off + hd], cos, sin, false);
            }
            for kv_h in 0..kv_heads {
                let off = kv_h * hd;
                rope_apply_cos_sin_half_split_f32(&mut sc.k[off..off + hd], cos, sin, false);
            }

            let k_cache = &mut self.kv_k[layer_idx];
            let v_cache = &mut self.kv_v[layer_idx];
            let effective_kv_len = if append_kv {
                k_cache.extend_from_slice(&sc.k);
                v_cache.extend_from_slice(&sc.v);
                new_kv_len
            } else {
                let last_off = (self.max_pos - 1) * kv_d;
                k_cache[last_off..last_off + kv_d].copy_from_slice(&sc.k);
                v_cache[last_off..last_off + kv_d].copy_from_slice(&sc.v);
                self.max_pos
            };

            sdpa_mha_kv_cache_f32(
                &sc.q,
                k_cache,
                v_cache,
                effective_kv_len,
                heads,
                kv_heads,
                hd,
                self.attn_scale,
                0,
                &mut sc.ctx,
                &mut sc.scores,
            );

            prepare_q4_activations_i8(&sc.ctx, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer.o_w.linear_vec_prequant(&sc.ctx, &sc.xq, &mut sc.proj);
            add_slice_f32(&mut sc.h, &sc.proj);

            // SwiGLU FFN
            rms_norm_into(
                &sc.h,
                &mut sc.x_norm,
                Some(&layer.post_norm_w),
                self.rms_norm_eps,
            );
            prepare_q4_activations_i8(&sc.x_norm, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer
                .gate_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, &mut sc.gate);
            layer
                .up_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, &mut sc.up);
            swiglu_f32(&sc.gate, &sc.up, &mut sc.mid);
            prepare_q4_activations_i8(&sc.mid, inter, 1, inter, Q4_GROUP_SIZE, &mut sc.xq_mid);
            layer
                .down_w
                .linear_vec_prequant(&sc.mid, &sc.xq_mid, &mut sc.proj);
            add_slice_f32(&mut sc.h, &sc.proj);
        }

        if append_kv {
            self.kv_len = new_kv_len;
        }

        rms_norm_inplace(&mut sc.h, Some(&self.final_norm_w), self.rms_norm_eps);
        prepare_q4_activations_i8(&sc.h, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
        self.embed_tokens
            .linear_vec_prequant(&sc.h, &sc.xq, &mut sc.logits);
        &sc.logits
    }

    /// Consumes the pending token staged by `chat_start`/`chat_continue`/`prefill` (or the
    /// previous decode step), samples the next token ID, and stages it for the following step.
    pub fn generate_next_token(
        &mut self,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        u01: f32,
    ) -> u32 {
        let cur = self.pending_token.unwrap_or(self.bos_token_id);
        let next = self.step_token(cur, temperature, top_k, top_p, u01);
        self.pending_token = Some(next);
        next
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

    /// Runs a complete single-turn ChatML instruction prompt and returns the decoded assistant reply.
    #[allow(clippy::too_many_arguments)]
    pub fn chat(
        &mut self,
        system: &str,
        user: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> String {
        let _ = self.chat_start(system, user);
        let mut gen_ids = Vec::with_capacity(max_new_tokens.min(256));
        let mut rng = SplitMix64::new(seed);

        for _ in 0..max_new_tokens {
            if self.kv_len >= self.max_pos {
                break;
            }
            let next_id = self.generate_next_token(temperature, top_k, top_p, rng.next_u01());
            if next_id == self.eos_token_id || next_id == self.eot_token_id {
                break;
            }
            gen_ids.push(next_id);
        }
        self.decode_ids(&gen_ids)
    }

    /// Generates up to `max_new_tokens` tokens continuing raw `prompt` and returns the
    /// decoded continuation.
    pub fn generate(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> String {
        let _ = self.prefill(prompt);
        let mut gen_ids = Vec::with_capacity(max_new_tokens.min(256));
        let mut rng = SplitMix64::new(seed);

        for _ in 0..max_new_tokens {
            if self.kv_len >= self.max_pos {
                break;
            }
            let next_id = self.generate_next_token(temperature, top_k, top_p, rng.next_u01());
            if next_id == self.eos_token_id || next_id == self.eot_token_id {
                break;
            }
            gen_ids.push(next_id);
        }
        self.decode_ids(&gen_ids)
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn find_model_path() -> Option<PathBuf> {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest_dir.join("../../../studio/public/models/smollm2_135m_instruct_q4.sllm"),
            manifest_dir
                .join("../../../../tensa-zoo/studio/public/models/smollm2_135m_instruct_q4.sllm"),
        ];
        candidates.into_iter().find(|p| p.exists())
    }

    #[test]
    fn rejects_invalid_magic() {
        assert!(SmolLm2Engine::from_bytes(b"NOPE").is_err());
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
    fn smollm2_real_weights_answer_instructions_and_match_prefill() {
        if cfg!(debug_assertions) {
            return;
        }
        let Some(model_path) = find_model_path() else {
            return;
        };
        let Ok(bytes) = std::fs::read(&model_path) else {
            return;
        };
        let Ok(mut engine) = SmolLm2Engine::from_bytes(&bytes) else {
            panic!("failed to load smollm2_135m_instruct_q4.sllm");
        };

        assert_eq!(engine.vocab_size(), 49_152);
        assert_eq!(engine.bos_token_id(), 1);
        assert_eq!(engine.eos_token_id(), 2);

        // 1. Verify batched prefill matches pure token-by-token KV-cache decode
        let short_ids = engine.prefill("<|im_start|>user\nHi<|im_end|>\n");
        assert!(short_ids.len() >= 5);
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
            max_diff < 2e-3,
            "prefill vs token-by-token max_diff too large: {max_diff}"
        );

        // 2. Real instruction Q&A: capital of France
        let ans_france = engine.chat(
            DEFAULT_SYSTEM_PROMPT,
            "What is the capital of France?",
            48,
            0.0,
            1,
            1.0,
            42,
        );
        assert!(
            ans_france.contains("Paris"),
            "expected 'Paris' in answer, got: {ans_france}"
        );

        // 3. Real instruction Q&A: Rust in one sentence
        let ans_rust = engine.chat(
            DEFAULT_SYSTEM_PROMPT,
            "Explain what Rust is in one sentence.",
            64,
            0.0,
            1,
            1.0,
            42,
        );
        assert!(
            ans_rust.len() > 20,
            "expected coherent Rust explanation, got: {ans_rust}"
        );
    }
}
