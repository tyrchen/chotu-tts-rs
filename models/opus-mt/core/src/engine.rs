//! Pure-Rust `#![forbid(unsafe_code)]` 6+6 MarianMT encoder-decoder translation engine
//! (`Helsinki-NLP/opus-mt-en-zh`, Apache-2.0) built directly on `tensa-zoo-rt` /
//! `tensa-cpu-kernels` (`pack_q4_rhs_4row`, `linear_q4_packed_vec_prequant`,
//! `linear_q4_group_batch_prequant`, `prepare_q4_activations_i8`, `dequant_row_q4_group`,
//! `sdpa_mha_strided_f32`, `sdpa_mha_kv_cache_f32`, `layer_norm_inplace`, `silu_inplace`,
//! `gelu_exact_inplace`, `add_slice_f32`, `scale_slice_f32`, `log_sum_exp`).

use std::collections::HashMap;

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_kv_cache_f32, sdpa_mha_strided_f32};
use tensa_zoo_rt::quant::{
    PackedQ4Rhs, QuantizedActivationsI8, dequant_row_q4_group, linear_q4_group_batch,
    linear_q4_group_batch_prequant, linear_q4_group_vec_prequant, linear_q4_packed_vec_prequant,
    pack_q4_rhs_4row, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    add_slice_f32, gelu_exact_inplace, layer_norm_inplace, log_sum_exp, scale_slice_f32,
    silu_inplace,
};

const MAGIC: &[u8; 4] = b"OMT1";
const FORMAT_VERSION: u16 = 1;
const PRECISION_Q4_GROUP64: u16 = 3;
const Q4_GROUP_SIZE: usize = 64;
const SPM_SPACE: char = '\u{2581}';

/// Result of an OPUS-MT EN->ZH translation run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationOutput {
    /// Translated target text (Chinese).
    pub text: String,
    /// Encoded English source SentencePiece token IDs.
    pub source_token_ids: Vec<u32>,
    /// Generated target token IDs (excluding `</s>`).
    pub target_token_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
struct Q4Matrix {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    packed: Vec<u8>,
    packed_4row: Option<PackedQ4Rhs>,
}

impl Q4Matrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
        prepack_4row: bool,
    ) -> Result<Self, &'static str> {
        if cols == 0 || !cols.is_multiple_of(2) {
            return Err("omt1: q4 cols must be positive and even");
        }
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let scale_count = rows
            .checked_mul(groups_per_row)
            .ok_or("omt1: q4 scale count overflow")?;
        let scales = r.vec_f16_as_f32(scale_count)?;
        let bytes_per_row = cols / 2;
        let packed_len = rows
            .checked_mul(bytes_per_row)
            .ok_or("omt1: q4 packed length overflow")?;
        let packed = r.take(packed_len)?.to_vec();
        let packed_4row = if prepack_4row {
            let p = pack_q4_rhs_4row(&packed, &scales, rows, cols, Q4_GROUP_SIZE);
            (p.out_dim == rows).then_some(p)
        } else {
            None
        };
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
        if let Some(ref p4) = self.packed_4row {
            linear_q4_packed_vec_prequant(x, xq, p4, bias, out);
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
struct MarianLinear {
    w: Q4Matrix,
    b: Vec<f32>,
}

impl MarianLinear {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
        prepack_4row: bool,
    ) -> Result<Self, &'static str> {
        let w = Q4Matrix::from_reader(r, rows, cols, prepack_4row)?;
        let b = r.vec_f32(rows)?;
        Ok(Self { w, b })
    }
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    q: MarianLinear,
    k: MarianLinear,
    v: MarianLinear,
    o: MarianLinear,
    self_ln_w: Vec<f32>,
    self_ln_b: Vec<f32>,
    fc1: MarianLinear,
    fc2: MarianLinear,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    self_q: MarianLinear,
    self_k: MarianLinear,
    self_v: MarianLinear,
    self_o: MarianLinear,
    self_ln_w: Vec<f32>,
    self_ln_b: Vec<f32>,
    cross_q: MarianLinear,
    cross_k: MarianLinear,
    cross_v: MarianLinear,
    cross_o: MarianLinear,
    cross_ln_w: Vec<f32>,
    cross_ln_b: Vec<f32>,
    fc1: MarianLinear,
    fc2: MarianLinear,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
}

/// Pure-Rust SentencePiece Unigram (Viterbi) encoder + Marian target detokenizer.
#[derive(Debug, Clone)]
struct MarianSpmTokenizer {
    src_pieces: HashMap<String, (f32, u32)>,
    max_piece_chars: usize,
    id_to_piece: Vec<String>,
    special_tags: HashMap<String, u32>,
    eos_id: u32,
    unk_id: u32,
    pad_id: u32,
}

impl MarianSpmTokenizer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        eos_id: u32,
        unk_id: u32,
        pad_id: u32,
    ) -> Result<Self, &'static str> {
        let src_count = r.u32()? as usize;
        let mut src_pieces = HashMap::with_capacity(src_count);
        let mut max_piece_chars = 1usize;
        for _ in 0..src_count {
            let blen = usize::from(r.u16()?);
            let raw = r.take(blen)?;
            let s = core::str::from_utf8(raw).map_err(|_| "omt1: invalid utf8 src piece")?;
            let score = r.f32()?;
            let id = r.u32()?;
            let clen = s.chars().count();
            if clen > max_piece_chars {
                max_piece_chars = clen;
            }
            src_pieces.insert(s.to_owned(), (score, id));
        }

        let vocab_len = r.u32()? as usize;
        let mut id_to_piece = Vec::with_capacity(vocab_len);
        let mut special_tags = HashMap::new();
        for id in 0..vocab_len {
            let blen = usize::from(r.u16()?);
            let raw = r.take(blen)?;
            let s = core::str::from_utf8(raw).map_err(|_| "omt1: invalid utf8 vocab piece")?;
            if s.starts_with(">>") && s.ends_with("<<") {
                special_tags.insert(s.to_owned(), id as u32);
            }
            id_to_piece.push(s.to_owned());
        }

        Ok(Self {
            src_pieces,
            max_piece_chars,
            id_to_piece,
            special_tags,
            eos_id,
            unk_id,
            pad_id,
        })
    }

    fn normalize_source(text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 8);
        let mut prev_space = true;
        for ch in text.chars() {
            let mapped = match ch {
                '\u{00a0}' | '\t' | '\n' | '\r' => ' ',
                '\u{2018}' | '\u{2019}' => '\'',
                '\u{201c}' | '\u{201d}' => '"',
                '\u{2013}' | '\u{2014}' => '-',
                other => other,
            };
            if mapped == ' ' {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            } else {
                out.push(mapped);
                prev_space = false;
            }
        }
        while out.ends_with(' ') {
            out.pop();
        }
        out
    }

    fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let limit = max_len.max(1);
        let norm = Self::normalize_source(text);
        if norm.is_empty() {
            return vec![self.eos_id];
        }

        let mut ids = Vec::with_capacity(norm.len().min(limit));
        let mut body: &str = &norm;

        // Optional leading Marian language tag (e.g. `>>cmn_Hans<<`)
        if body.starts_with(">>")
            && let Some(end_tag) = body.find("<<")
        {
            let tag = &body[..end_tag + 2];
            if let Some(&tag_id) = self.special_tags.get(tag) {
                ids.push(tag_id);
                body = body[end_tag + 2..].trim_start();
            }
        }

        if !body.is_empty() {
            let mut spm_str = String::with_capacity(body.len() + 4);
            spm_str.push(SPM_SPACE);
            for ch in body.chars() {
                if ch == ' ' {
                    spm_str.push(SPM_SPACE);
                } else {
                    spm_str.push(ch);
                }
            }

            let mut char_offsets: Vec<usize> = spm_str.char_indices().map(|(o, _)| o).collect();
            char_offsets.push(spm_str.len());
            let n = char_offsets.len() - 1;

            let mut best_score = vec![f32::NEG_INFINITY; n + 1];
            let mut best_prev = vec![0usize; n + 1];
            let mut best_id = vec![self.unk_id; n + 1];
            best_score[0] = 0.0;

            for i in 0..n {
                let base_sc = best_score[i];
                if !base_sc.is_finite() {
                    continue;
                }
                let max_j = (i + self.max_piece_chars).min(n);
                let mut matched = false;
                for j in (i + 1)..=max_j {
                    let sub = &spm_str[char_offsets[i]..char_offsets[j]];
                    if let Some(&(sc, id)) = self.src_pieces.get(sub) {
                        matched = true;
                        let cand = base_sc + sc;
                        if cand > best_score[j] {
                            best_score[j] = cand;
                            best_prev[j] = i;
                            best_id[j] = id;
                        }
                    }
                }
                // Fallback <unk> single-character transition
                let unk_sc = base_sc - if matched { 100.0 } else { 20.0 };
                if unk_sc > best_score[i + 1] {
                    best_score[i + 1] = unk_sc;
                    best_prev[i + 1] = i;
                    best_id[i + 1] = self.unk_id;
                }
            }

            let mut rev_ids = Vec::with_capacity(n);
            let mut cur = n;
            while cur > 0 {
                rev_ids.push(best_id[cur]);
                cur = best_prev[cur];
            }
            rev_ids.reverse();

            // Merge consecutive <unk> tokens (SentencePiece convention)
            let content_limit = limit.saturating_sub(1);
            let mut prev_unk = false;
            for id in rev_ids {
                if ids.len() >= content_limit {
                    break;
                }
                if id == self.unk_id {
                    if !prev_unk {
                        ids.push(id);
                        prev_unk = true;
                    }
                } else {
                    ids.push(id);
                    prev_unk = false;
                }
            }
        }

        ids.push(self.eos_id);
        ids
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut raw = String::with_capacity(ids.len() * 4);
        for &id in ids {
            if id == self.eos_id || id == self.pad_id || id == self.unk_id {
                continue;
            }
            if let Some(piece) = self.id_to_piece.get(id as usize) {
                if piece.starts_with(">>") && piece.ends_with("<<") {
                    continue;
                }
                raw.push_str(piece);
            }
        }
        raw.replace(SPM_SPACE, " ").trim().to_owned()
    }
}

#[derive(Debug, Clone)]
struct BeamState {
    tokens: Vec<u32>,
    score: f32,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
}

/// Pure-Rust `Helsinki-NLP/opus-mt-en-zh` MarianMT 6+6 encoder-decoder engine with
/// embedded Viterbi Unigram SentencePiece tokenizer, precomputed cross-attention KV-cache,
/// Group-64 Q4 4-row packed SDOT decoder, and greedy / beam-search translation.
#[derive(Debug, Clone)]
pub struct OpusMtEngine {
    vocab_size: usize,
    max_pos: usize,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    ffn_dim: usize,
    eos_token_id: u32,
    pad_token_id: u32,
    decoder_start_token_id: u32,
    emb_scale: f32,
    use_swish: bool,
    ln_eps: f32,
    attn_scale: f32,
    tokenizer: MarianSpmTokenizer,
    shared: Q4Matrix,
    embed_positions: Vec<f32>,
    final_logits_bias: Vec<f32>,
    enc_layers: Vec<EncoderLayer>,
    dec_layers: Vec<DecoderLayer>,
}

impl OpusMtEngine {
    /// Parses an `OMT1` v1 `.omt` compact binary package.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("omt1: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("omt1: unsupported format version");
        }
        if r.u16()? != PRECISION_Q4_GROUP64 {
            return Err("omt1: unsupported weight precision");
        }
        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let d_model = usize::from(r.u16()?);
        let num_enc = usize::from(r.u16()?);
        let num_dec = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let ffn_dim = usize::from(r.u16()?);
        let eos_token_id = r.u32()?;
        let unk_token_id = r.u32()?;
        let pad_token_id = r.u32()?;
        let decoder_start_token_id = r.u32()?;
        let flags = r.u16()?;
        let _reserved = r.u16()?;
        let ln_eps = r.f32()?;

        if vocab_size == 0
            || max_pos == 0
            || d_model == 0
            || num_enc == 0
            || num_dec == 0
            || num_heads == 0
            || ffn_dim == 0
            || !d_model.is_multiple_of(num_heads)
        {
            return Err("omt1: invalid model hyperparameters");
        }

        let head_dim = d_model / num_heads;
        let scale_emb = (flags & 1) != 0;
        let use_swish = (flags & 2) != 0;
        let emb_scale = if scale_emb {
            (d_model as f32).sqrt()
        } else {
            1.0
        };
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        let tokenizer =
            MarianSpmTokenizer::from_reader(&mut r, eos_token_id, unk_token_id, pad_token_id)?;

        // Pre-pack shared embedding for fast lm_head decode MatVec
        let shared = Q4Matrix::from_reader(&mut r, vocab_size, d_model, true)?;
        let pos_len = max_pos
            .checked_mul(d_model)
            .ok_or("omt1: embed_positions overflow")?;
        let embed_positions = r.vec_f16_as_f32(pos_len)?;
        let final_logits_bias = r.vec_f16_as_f32(vocab_size)?;

        // Encoder layers only execute batch GEMM once per sentence (no 4-row decode packing needed)
        let mut enc_layers = Vec::with_capacity(num_enc);
        for _ in 0..num_enc {
            let q = MarianLinear::from_reader(&mut r, d_model, d_model, false)?;
            let k = MarianLinear::from_reader(&mut r, d_model, d_model, false)?;
            let v = MarianLinear::from_reader(&mut r, d_model, d_model, false)?;
            let o = MarianLinear::from_reader(&mut r, d_model, d_model, false)?;
            let self_ln_w = r.vec_f32(d_model)?;
            let self_ln_b = r.vec_f32(d_model)?;
            let fc1 = MarianLinear::from_reader(&mut r, ffn_dim, d_model, false)?;
            let fc2 = MarianLinear::from_reader(&mut r, d_model, ffn_dim, false)?;
            let final_ln_w = r.vec_f32(d_model)?;
            let final_ln_b = r.vec_f32(d_model)?;
            enc_layers.push(EncoderLayer {
                q,
                k,
                v,
                o,
                self_ln_w,
                self_ln_b,
                fc1,
                fc2,
                final_ln_w,
                final_ln_b,
            });
        }

        // Decoder single-token projections pre-packed with 4-row Q4 panels (except cross_k/cross_v
        // which are computed once per source sentence via batch GEMM)
        let mut dec_layers = Vec::with_capacity(num_dec);
        for _ in 0..num_dec {
            let self_q = MarianLinear::from_reader(&mut r, d_model, d_model, true)?;
            let self_k = MarianLinear::from_reader(&mut r, d_model, d_model, true)?;
            let self_v = MarianLinear::from_reader(&mut r, d_model, d_model, true)?;
            let self_o = MarianLinear::from_reader(&mut r, d_model, d_model, true)?;
            let self_ln_w = r.vec_f32(d_model)?;
            let self_ln_b = r.vec_f32(d_model)?;
            let cross_q = MarianLinear::from_reader(&mut r, d_model, d_model, true)?;
            let cross_k = MarianLinear::from_reader(&mut r, d_model, d_model, false)?;
            let cross_v = MarianLinear::from_reader(&mut r, d_model, d_model, false)?;
            let cross_o = MarianLinear::from_reader(&mut r, d_model, d_model, true)?;
            let cross_ln_w = r.vec_f32(d_model)?;
            let cross_ln_b = r.vec_f32(d_model)?;
            let fc1 = MarianLinear::from_reader(&mut r, ffn_dim, d_model, true)?;
            let fc2 = MarianLinear::from_reader(&mut r, d_model, ffn_dim, true)?;
            let final_ln_w = r.vec_f32(d_model)?;
            let final_ln_b = r.vec_f32(d_model)?;
            dec_layers.push(DecoderLayer {
                self_q,
                self_k,
                self_v,
                self_o,
                self_ln_w,
                self_ln_b,
                cross_q,
                cross_k,
                cross_v,
                cross_o,
                cross_ln_w,
                cross_ln_b,
                fc1,
                fc2,
                final_ln_w,
                final_ln_b,
            });
        }

        Ok(Self {
            vocab_size,
            max_pos,
            d_model,
            num_heads,
            head_dim,
            ffn_dim,
            eos_token_id,
            pad_token_id,
            decoder_start_token_id,
            emb_scale,
            use_swish,
            ln_eps,
            attn_scale,
            tokenizer,
            shared,
            embed_positions,
            final_logits_bias,
            enc_layers,
            dec_layers,
        })
    }

    /// Shared vocabulary size (`65001`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Maximum sequence length (`512`).
    #[must_use]
    pub const fn max_position_embeddings(&self) -> usize {
        self.max_pos
    }

    /// Encodes English source text into MarianMT SentencePiece token IDs (ending with `</s>`).
    #[must_use]
    pub fn encode_source(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text, self.max_pos)
    }

    /// Decodes target token IDs into Chinese UTF-8 text.
    #[must_use]
    pub fn decode_target(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }

    /// Runs the 6-layer Post-LN MarianMT encoder over `src_ids` and returns `[src_len, d_model]`.
    fn encode_hidden(&self, src_ids: &[u32]) -> Vec<f32> {
        let seq_len = src_ids.len().min(self.max_pos);
        let d = self.d_model;
        let ffn = self.ffn_dim;

        let mut h = vec![0.0f32; seq_len * d];
        for (t, &raw_id) in src_ids[..seq_len].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            let dst = &mut h[t * d..(t + 1) * d];
            self.shared.dequant_row_into(id, dst);
            if self.emb_scale != 1.0 {
                scale_slice_f32(dst, self.emb_scale);
            }
            add_slice_f32(dst, &self.embed_positions[t * d..(t + 1) * d]);
        }

        let mut q = vec![0.0f32; seq_len * d];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut mid = vec![0.0f32; seq_len * ffn];
        let mut scores = Vec::with_capacity(seq_len);
        let mut q_scratch = Vec::new();
        let mut xq = QuantizedActivationsI8::default();

        for layer in &self.enc_layers {
            prepare_q4_activations_i8(&h, d, seq_len, d, Q4_GROUP_SIZE, &mut xq);
            layer
                .q
                .w
                .linear_batch_prequant(&h, &xq, Some(&layer.q.b), &mut q, &mut q_scratch);
            layer
                .k
                .w
                .linear_batch_prequant(&h, &xq, Some(&layer.k.b), &mut k, &mut q_scratch);
            layer
                .v
                .w
                .linear_batch_prequant(&h, &xq, Some(&layer.v.b), &mut v, &mut q_scratch);

            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                None,
                MhaSdpaParams {
                    q_len: seq_len,
                    kv_len: seq_len,
                    num_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim: self.head_dim,
                    scale: self.attn_scale,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut ctx,
                &mut scores,
            );

            layer
                .o
                .w
                .linear_batch(&ctx, seq_len, Some(&layer.o.b), &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut h[t * d..(t + 1) * d],
                    &layer.self_ln_w,
                    &layer.self_ln_b,
                    self.ln_eps,
                );
            }

            layer
                .fc1
                .w
                .linear_batch(&h, seq_len, Some(&layer.fc1.b), &mut mid, &mut q_scratch);
            if self.use_swish {
                silu_inplace(&mut mid);
            } else {
                gelu_exact_inplace(&mut mid);
            }
            layer
                .fc2
                .w
                .linear_batch(&mid, seq_len, Some(&layer.fc2.b), &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut h[t * d..(t + 1) * d],
                    &layer.final_ln_w,
                    &layer.final_ln_b,
                    self.ln_eps,
                );
            }
        }

        h
    }

    /// Precomputes cross-attention K and V projections `[num_dec][src_len * d_model]` once per
    /// encoded source sentence.
    fn precompute_cross_kv(
        &self,
        enc_hidden: &[f32],
        src_len: usize,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let d = self.d_model;
        let mut cross_k = Vec::with_capacity(self.dec_layers.len());
        let mut cross_v = Vec::with_capacity(self.dec_layers.len());
        let mut xq = QuantizedActivationsI8::default();
        let mut scratch = Vec::new();
        prepare_q4_activations_i8(enc_hidden, d, src_len, d, Q4_GROUP_SIZE, &mut xq);

        for layer in &self.dec_layers {
            let mut ck = vec![0.0f32; src_len * d];
            let mut cv = vec![0.0f32; src_len * d];
            layer.cross_k.w.linear_batch_prequant(
                enc_hidden,
                &xq,
                Some(&layer.cross_k.b),
                &mut ck,
                &mut scratch,
            );
            layer.cross_v.w.linear_batch_prequant(
                enc_hidden,
                &xq,
                Some(&layer.cross_v.b),
                &mut cv,
                &mut scratch,
            );
            cross_k.push(ck);
            cross_v.push(cv);
        }
        (cross_k, cross_v)
    }

    /// Runs a single autoregressive decoder step at position `pos` with token `tok_id`,
    /// appending to `self_kv_k`/`self_kv_v` and filling `logits[vocab_size]`.
    #[allow(clippy::too_many_arguments)]
    fn decode_step(
        &self,
        tok_id: u32,
        pos: usize,
        src_len: usize,
        cross_k: &[Vec<f32>],
        cross_v: &[Vec<f32>],
        self_kv_k: &mut [Vec<f32>],
        self_kv_v: &mut [Vec<f32>],
        logits: &mut [f32],
    ) {
        let d = self.d_model;
        let ffn = self.ffn_dim;
        let p = pos.min(self.max_pos.saturating_sub(1));
        let id = (tok_id as usize).min(self.vocab_size - 1);

        let mut h = vec![0.0f32; d];
        self.shared.dequant_row_into(id, &mut h);
        if self.emb_scale != 1.0 {
            scale_slice_f32(&mut h, self.emb_scale);
        }
        add_slice_f32(&mut h, &self.embed_positions[p * d..(p + 1) * d]);

        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; d];
        let mut v = vec![0.0f32; d];
        let mut ctx = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut mid = vec![0.0f32; ffn];
        let mut scores = Vec::with_capacity(src_len.max(pos + 1));
        let mut xq = QuantizedActivationsI8::default();
        let mut xq_mid = QuantizedActivationsI8::default();

        for (l, layer) in self.dec_layers.iter().enumerate() {
            // 1. Causal Self-Attention (Post-LN)
            prepare_q4_activations_i8(&h, d, 1, d, Q4_GROUP_SIZE, &mut xq);
            layer
                .self_q
                .w
                .linear_vec_prequant(&h, &xq, Some(&layer.self_q.b), &mut q);
            layer
                .self_k
                .w
                .linear_vec_prequant(&h, &xq, Some(&layer.self_k.b), &mut k);
            layer
                .self_v
                .w
                .linear_vec_prequant(&h, &xq, Some(&layer.self_v.b), &mut v);

            self_kv_k[l].extend_from_slice(&k);
            self_kv_v[l].extend_from_slice(&v);
            let cur_len = self_kv_k[l].len() / d;

            sdpa_mha_kv_cache_f32(
                &q,
                &self_kv_k[l],
                &self_kv_v[l],
                cur_len,
                self.num_heads,
                self.num_heads,
                self.head_dim,
                self.attn_scale,
                0,
                &mut ctx,
                &mut scores,
            );

            prepare_q4_activations_i8(&ctx, d, 1, d, Q4_GROUP_SIZE, &mut xq);
            layer
                .self_o
                .w
                .linear_vec_prequant(&ctx, &xq, Some(&layer.self_o.b), &mut proj);
            add_slice_f32(&mut h, &proj);
            layer_norm_inplace(&mut h, &layer.self_ln_w, &layer.self_ln_b, self.ln_eps);

            // 2. Encoder-Decoder Cross-Attention (Post-LN)
            prepare_q4_activations_i8(&h, d, 1, d, Q4_GROUP_SIZE, &mut xq);
            layer
                .cross_q
                .w
                .linear_vec_prequant(&h, &xq, Some(&layer.cross_q.b), &mut q);

            sdpa_mha_strided_f32(
                &q,
                &cross_k[l],
                &cross_v[l],
                None,
                MhaSdpaParams {
                    q_len: 1,
                    kv_len: src_len,
                    num_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim: self.head_dim,
                    scale: self.attn_scale,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut ctx,
                &mut scores,
            );

            prepare_q4_activations_i8(&ctx, d, 1, d, Q4_GROUP_SIZE, &mut xq);
            layer
                .cross_o
                .w
                .linear_vec_prequant(&ctx, &xq, Some(&layer.cross_o.b), &mut proj);
            add_slice_f32(&mut h, &proj);
            layer_norm_inplace(&mut h, &layer.cross_ln_w, &layer.cross_ln_b, self.ln_eps);

            // 3. FFN (Post-LN, Swish/SiLU)
            prepare_q4_activations_i8(&h, d, 1, d, Q4_GROUP_SIZE, &mut xq);
            layer
                .fc1
                .w
                .linear_vec_prequant(&h, &xq, Some(&layer.fc1.b), &mut mid);
            if self.use_swish {
                silu_inplace(&mut mid);
            } else {
                gelu_exact_inplace(&mut mid);
            }
            prepare_q4_activations_i8(&mid, ffn, 1, ffn, Q4_GROUP_SIZE, &mut xq_mid);
            layer
                .fc2
                .w
                .linear_vec_prequant(&mid, &xq_mid, Some(&layer.fc2.b), &mut proj);
            add_slice_f32(&mut h, &proj);
            layer_norm_inplace(&mut h, &layer.final_ln_w, &layer.final_ln_b, self.ln_eps);
        }

        // Tied output projection: logits = h @ shared^T + final_logits_bias
        prepare_q4_activations_i8(&h, d, 1, d, Q4_GROUP_SIZE, &mut xq);
        self.shared
            .linear_vec_prequant(&h, &xq, Some(&self.final_logits_bias), logits);
        // Suppress <pad> token (bad_words_ids = [[65000]])
        if (self.pad_token_id as usize) < logits.len() {
            logits[self.pad_token_id as usize] = f32::NEG_INFINITY;
        }
    }

    /// Translates English `text` into Chinese with default settings (`max_new_tokens = 128`,
    /// greedy decoding).
    #[must_use]
    pub fn translate(&self, text: &str) -> String {
        self.translate_with_options(text, 128, 1).text
    }

    /// Translates English `text` into Chinese with configurable `max_new_tokens` and `num_beams`
    /// (`1` = fast greedy decoding, `2..=4` = beam search).
    #[must_use]
    pub fn translate_with_options(
        &self,
        text: &str,
        max_new_tokens: usize,
        num_beams: usize,
    ) -> TranslationOutput {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return TranslationOutput {
                text: String::new(),
                source_token_ids: Vec::new(),
                target_token_ids: Vec::new(),
            };
        }

        let src_ids = self.encode_source(trimmed);
        let src_len = src_ids.len();
        let enc_hidden = self.encode_hidden(&src_ids);
        let (cross_k, cross_v) = self.precompute_cross_kv(&enc_hidden, src_len);

        let max_steps = max_new_tokens.clamp(1, self.max_pos.saturating_sub(1));
        let beams = num_beams.clamp(1, 4);
        let target_ids = if beams <= 1 {
            self.decode_greedy(src_len, &cross_k, &cross_v, max_steps)
        } else {
            self.decode_beam(src_len, &cross_k, &cross_v, max_steps, beams)
        };
        let out_text = self.decode_target(&target_ids);
        TranslationOutput {
            text: out_text,
            source_token_ids: src_ids,
            target_token_ids: target_ids,
        }
    }

    fn decode_greedy(
        &self,
        src_len: usize,
        cross_k: &[Vec<f32>],
        cross_v: &[Vec<f32>],
        max_steps: usize,
    ) -> Vec<u32> {
        let n_dec = self.dec_layers.len();
        let mut self_kv_k: Vec<Vec<f32>> = (0..n_dec)
            .map(|_| Vec::with_capacity(64 * self.d_model))
            .collect();
        let mut self_kv_v: Vec<Vec<f32>> = (0..n_dec)
            .map(|_| Vec::with_capacity(64 * self.d_model))
            .collect();
        let mut logits = vec![0.0f32; self.vocab_size];
        let mut generated = Vec::with_capacity(max_steps.min(64));
        let mut cur_tok = self.decoder_start_token_id;

        for pos in 0..max_steps {
            self.decode_step(
                cur_tok,
                pos,
                src_len,
                cross_k,
                cross_v,
                &mut self_kv_k,
                &mut self_kv_v,
                &mut logits,
            );
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            let next_id = best_idx as u32;
            if next_id == self.eos_token_id {
                break;
            }
            generated.push(next_id);
            cur_tok = next_id;
        }
        generated
    }

    fn decode_beam(
        &self,
        src_len: usize,
        cross_k: &[Vec<f32>],
        cross_v: &[Vec<f32>],
        max_steps: usize,
        num_beams: usize,
    ) -> Vec<u32> {
        let n_dec = self.dec_layers.len();
        let init_beam = BeamState {
            tokens: Vec::new(),
            score: 0.0,
            kv_k: (0..n_dec)
                .map(|_| Vec::with_capacity(32 * self.d_model))
                .collect(),
            kv_v: (0..n_dec)
                .map(|_| Vec::with_capacity(32 * self.d_model))
                .collect(),
        };
        let mut active = vec![init_beam];
        let mut finished: Vec<BeamState> = Vec::new();
        let mut logits = vec![0.0f32; self.vocab_size];

        for pos in 0..max_steps {
            let mut candidates: Vec<(f32, usize, u32)> =
                Vec::with_capacity(active.len() * num_beams);
            for (b_idx, beam) in active.iter_mut().enumerate() {
                let tok = beam
                    .tokens
                    .last()
                    .copied()
                    .unwrap_or(self.decoder_start_token_id);
                self.decode_step(
                    tok,
                    pos,
                    src_len,
                    cross_k,
                    cross_v,
                    &mut beam.kv_k,
                    &mut beam.kv_v,
                    &mut logits,
                );
                let max_logit = logits
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f32::NEG_INFINITY, f32::max);
                let lse = log_sum_exp(&logits, max_logit);
                let mut top: Vec<(usize, f32)> = Vec::with_capacity(num_beams + 1);
                for (v_idx, &lv) in logits.iter().enumerate() {
                    if !lv.is_finite() {
                        continue;
                    }
                    if top.len() < num_beams || lv > top[top.len() - 1].1 {
                        let ins = top.partition_point(|&(_, s)| s >= lv);
                        top.insert(ins, (v_idx, lv));
                        if top.len() > num_beams {
                            top.pop();
                        }
                    }
                }
                for (v_idx, lv) in top {
                    candidates.push((beam.score + (lv - lse), b_idx, v_idx as u32));
                }
            }

            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut next_active = Vec::with_capacity(num_beams);
            for (new_score, parent_idx, tok_id) in candidates {
                if next_active.len() >= num_beams {
                    break;
                }
                let parent = &active[parent_idx];
                if tok_id == self.eos_token_id {
                    finished.push(BeamState {
                        tokens: parent.tokens.clone(),
                        score: new_score,
                        kv_k: Vec::new(),
                        kv_v: Vec::new(),
                    });
                } else {
                    let mut child_tokens = parent.tokens.clone();
                    child_tokens.push(tok_id);
                    next_active.push(BeamState {
                        tokens: child_tokens,
                        score: new_score,
                        kv_k: parent.kv_k.clone(),
                        kv_v: parent.kv_v.clone(),
                    });
                }
            }
            active = next_active;
            if active.is_empty() || finished.len() >= num_beams {
                break;
            }
        }

        let norm_score = |b: &BeamState| -> f32 {
            let len = (b.tokens.len().max(1)) as f32;
            b.score / len
        };
        let best = finished
            .iter()
            .chain(active.iter())
            .max_by(|a, b| norm_score(a).total_cmp(&norm_score(b)));
        best.map(|b| b.tokens.clone()).unwrap_or_default()
    }

    /// Translates `text` and serializes `{"text":...,"sourceTokens":...,"targetTokens":...}`.
    #[must_use]
    pub fn translate_with_stats_json(
        &self,
        text: &str,
        max_new_tokens: usize,
        num_beams: usize,
    ) -> String {
        let res = self.translate_with_options(text, max_new_tokens, num_beams);
        let mut out = String::with_capacity(res.text.len() + 96);
        out.push_str("{\"text\":\"");
        push_json_escaped(&mut out, &res.text);
        out.push_str("\",\"sourceTokens\":");
        out.push_str(&res.source_token_ids.len().to_string());
        out.push_str(",\"targetTokens\":");
        out.push_str(&res.target_token_ids.len().to_string());
        out.push('}');
        out
    }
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

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn find_model_path() -> Option<PathBuf> {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest_dir.join("../../../studio/public/models/opus_mt_en_zh_q4.omt"),
            manifest_dir.join("../../../../tensa-zoo/studio/public/models/opus_mt_en_zh_q4.omt"),
        ];
        candidates.into_iter().find(|p| p.exists())
    }

    #[test]
    fn rejects_invalid_magic() {
        assert!(OpusMtEngine::from_bytes(b"NOPE").is_err());
    }

    #[test]
    fn opus_mt_real_weights_translate_en_to_zh() {
        if cfg!(debug_assertions) {
            return;
        }
        let Some(model_path) = find_model_path() else {
            return;
        };
        let Ok(bytes) = std::fs::read(&model_path) else {
            return;
        };
        let Ok(engine) = OpusMtEngine::from_bytes(&bytes) else {
            panic!("failed to load opus_mt_en_zh_q4.omt");
        };

        assert_eq!(engine.vocab_size(), 65_001);
        assert_eq!(engine.max_position_embeddings(), 512);

        let zh1 = engine.translate("Hello, how are you?");
        let zh2 = engine.translate("The weather is very nice today.");
        let zh3 = engine.translate("Machine learning runs directly in your browser.");

        let has_cjk = |s: &str| s.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
        assert!(has_cjk(&zh1), "expected Chinese for hello, got: {zh1}");
        assert!(has_cjk(&zh2), "expected Chinese for weather, got: {zh2}");
        assert!(has_cjk(&zh3), "expected Chinese for ML, got: {zh3}");
    }
}
