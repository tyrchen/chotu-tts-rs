//! Pure-Rust `#![forbid(unsafe_code)]` 12-layer BERT token-classification engine for
//! `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1` (Apache-2.0, 54 PII entity classes) built
//! directly on `tensa-zoo-rt` / `tensa-cpu-kernels`.

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::nn::{QuantLinear, push_json_escaped};
use tensa_zoo_rt::quant::QuantizedActivationsI8;
use tensa_zoo_rt::simd::{
    add_slice_f32, gelu_exact_inplace, layer_norm_inplace, linear_batch, softmax_inplace,
};
use tensa_zoo_rt::tokenizer::{WordPieceToken, WordPieceTokenizer};

const MAGIC: &[u8; 4] = b"PII1";
const FORMAT_VERSION: u16 = 1;
const Q4_GROUP_SIZE: usize = 64;
const FLAG_DO_LOWER_CASE: u16 = 1 << 0;
const WINDOW_OVERLAP: usize = 32;

/// Compact `.pii` (`PII1` v1) weight quantization precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenMedPiiPrecision {
    /// Symmetric per-channel signed 8-bit weights (`~33 MiB`).
    Int8 = 2,
    /// Group-64 signed 4-bit nibbles (`~18 MiB` for `OpenMed-PII-ClinicalE5-Small-33M-v1`).
    Q4Group64 = 3,
}

/// Redaction masking style applied to detected PII entity spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RedactStyle {
    /// Replaces each detected span with an uppercase bracketed entity tag (e.g. `[EMAIL]`, `[SSN]`).
    LabelTag,
    /// Replaces each detected span with fixed asterisks (`***`).
    Asterisks,
}

impl RedactStyle {
    /// Parses a string mask style selector (`"asterisks"` / `"mask"` -> [`Self::Asterisks`],
    /// otherwise [`Self::LabelTag`]).
    #[must_use]
    pub fn parse(style: &str) -> Self {
        if style.eq_ignore_ascii_case("asterisks") || style.eq_ignore_ascii_case("mask") {
            Self::Asterisks
        } else {
            Self::LabelTag
        }
    }
}

/// A single detected PII entity span mapped back to the original UTF-8 input string.
#[derive(Debug, Clone, PartialEq)]
pub struct PiiSpan {
    /// Inclusive character (Unicode scalar) start offset in `text`.
    pub start: usize,
    /// Exclusive character (Unicode scalar) end offset in `text`.
    pub end: usize,
    /// Inclusive UTF-8 byte start offset in `text` (`&text[byte_start..byte_end] == text`).
    pub byte_start: usize,
    /// Exclusive UTF-8 byte end offset in `text`.
    pub byte_end: usize,
    /// Normalized PII entity class label without `B-`/`I-` prefix (e.g. `"email"`, `"ssn"`).
    pub label: String,
    /// Exact original substring from the input text.
    pub text: String,
    /// Mean softmax probability across the span's constituent tokens in `(0.0, 1.0]`.
    pub score: f32,
}

/// Result of [`OpenMedPiiEngine::redact`].
#[derive(Debug, Clone, PartialEq)]
pub struct RedactResult {
    /// Input text with every detected PII span replaced according to [`RedactStyle`].
    pub redacted: String,
    /// Detected PII spans in ascending source order.
    pub spans: Vec<PiiSpan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BioKind {
    O,
    B,
    I,
}

#[derive(Debug, Clone)]
struct LabelSpec {
    kind: BioKind,
    entity: String,
}

impl LabelSpec {
    fn parse(raw: &str) -> Self {
        if let Some(rest) = raw.strip_prefix("B-") {
            Self {
                kind: BioKind::B,
                entity: rest.to_owned(),
            }
        } else if let Some(rest) = raw.strip_prefix("I-") {
            Self {
                kind: BioKind::I,
                entity: rest.to_owned(),
            }
        } else {
            Self {
                kind: BioKind::O,
                entity: String::new(),
            }
        }
    }
}

#[derive(Debug, Clone)]
struct BertLayer {
    q_w: QuantLinear,
    q_b: Vec<f32>,
    k_w: QuantLinear,
    k_b: Vec<f32>,
    v_w: QuantLinear,
    v_b: Vec<f32>,
    o_w: QuantLinear,
    o_b: Vec<f32>,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    ffn_up_w: QuantLinear,
    ffn_up_b: Vec<f32>,
    ffn_down_w: QuantLinear,
    ffn_down_b: Vec<f32>,
    ffn_ln_w: Vec<f32>,
    ffn_ln_b: Vec<f32>,
}

#[derive(Debug, Default)]
struct PiiWorkspace {
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    scores: Vec<f32>,
    mid: Vec<f32>,
    logits: Vec<f32>,
    q_scratch: Vec<f32>,
    xq_buf: QuantizedActivationsI8,
}

impl PiiWorkspace {
    fn ensure(&mut self, seq_len: usize, hidden: usize, intermediate: usize, num_labels: usize) {
        let sd = seq_len * hidden;
        let si = seq_len * intermediate;
        let sl = seq_len * num_labels;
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
        if self.logits.len() < sl {
            self.logits.resize(sl, 0.0);
        }
    }
}

fn read_quant_linear(
    r: &mut BinaryReader<'_>,
    precision: OpenMedPiiPrecision,
    rows: usize,
    cols: usize,
) -> Result<QuantLinear, &'static str> {
    match precision {
        OpenMedPiiPrecision::Int8 => QuantLinear::from_reader_q8_f16(r, rows, cols),
        OpenMedPiiPrecision::Q4Group64 => {
            QuantLinear::from_reader_q4(r, rows, cols, Q4_GROUP_SIZE, false)
        }
    }
}

/// Pure-Rust `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1` privacy redaction and NER engine.
#[derive(Debug, Clone)]
pub struct OpenMedPiiEngine {
    precision: OpenMedPiiPrecision,
    vocab_size: usize,
    max_pos: usize,
    hidden: usize,
    num_heads: usize,
    intermediate: usize,
    num_labels: usize,
    do_lower_case: bool,
    ln_eps: f32,
    raw_labels: Vec<String>,
    label_specs: Vec<LabelSpec>,
    entity_labels: Vec<String>,
    tokenizer: WordPieceTokenizer,
    word_emb: QuantLinear,
    pos_emb: Vec<f32>,
    type_emb_0: Vec<f32>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    layers: Vec<BertLayer>,
    classifier_w: Vec<f32>,
    classifier_b: Vec<f32>,
}

impl OpenMedPiiEngine {
    /// Parses a `.pii` (`PII1` v1) compact binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("pii: invalid magic header (expected PII1)");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("pii: unsupported format version");
        }
        let precision = match r.u16()? {
            2 => OpenMedPiiPrecision::Int8,
            3 => OpenMedPiiPrecision::Q4Group64,
            _ => return Err("pii: unsupported weight precision"),
        };
        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let hidden = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let intermediate = usize::from(r.u16()?);
        let num_labels = usize::from(r.u16()?);
        let flags = r.u16()?;
        let _reserved = r.u16()?;
        let ln_eps = r.f32()?;

        if vocab_size == 0
            || max_pos < 3
            || hidden == 0
            || num_heads == 0
            || intermediate == 0
            || num_labels == 0
            || !hidden.is_multiple_of(num_heads)
            || !ln_eps.is_finite()
            || ln_eps <= 0.0
        {
            return Err("pii: invalid model dimensions");
        }

        let do_lower_case = (flags & FLAG_DO_LOWER_CASE) != 0;

        let mut raw_labels = Vec::with_capacity(num_labels);
        let mut label_specs = Vec::with_capacity(num_labels);
        let mut entity_labels = Vec::with_capacity(num_labels / 2);
        for _ in 0..num_labels {
            let label = r.string_u16()?;
            let spec = LabelSpec::parse(&label);
            if spec.kind != BioKind::O && !spec.entity.is_empty() {
                entity_labels.push(spec.entity.clone());
            }
            raw_labels.push(label);
            label_specs.push(spec);
        }
        entity_labels.sort();
        entity_labels.dedup();

        let vocab_byte_len = r.u32()? as usize;
        let vocab_bytes = r.take(vocab_byte_len)?;
        let vocab_str = core::str::from_utf8(vocab_bytes).map_err(|_| "pii: invalid vocab utf8")?;
        let tokenizer = WordPieceTokenizer::from_vocab_str(vocab_str);

        let word_emb = read_quant_linear(&mut r, precision, vocab_size, hidden)?;
        let pos_len = max_pos.checked_mul(hidden).ok_or("pii: pos_emb overflow")?;
        let pos_emb = r.vec_f16_as_f32(pos_len)?;
        let type_emb_0 = r.vec_f32(hidden)?;
        let emb_ln_w = r.vec_f32(hidden)?;
        let emb_ln_b = r.vec_f32(hidden)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let q_w = read_quant_linear(&mut r, precision, hidden, hidden)?;
            let q_b = r.vec_f32(hidden)?;
            let k_w = read_quant_linear(&mut r, precision, hidden, hidden)?;
            let k_b = r.vec_f32(hidden)?;
            let v_w = read_quant_linear(&mut r, precision, hidden, hidden)?;
            let v_b = r.vec_f32(hidden)?;
            let o_w = read_quant_linear(&mut r, precision, hidden, hidden)?;
            let o_b = r.vec_f32(hidden)?;
            let attn_ln_w = r.vec_f32(hidden)?;
            let attn_ln_b = r.vec_f32(hidden)?;
            let ffn_up_w = read_quant_linear(&mut r, precision, intermediate, hidden)?;
            let ffn_up_b = r.vec_f32(intermediate)?;
            let ffn_down_w = read_quant_linear(&mut r, precision, hidden, intermediate)?;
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

        let cls_len = num_labels
            .checked_mul(hidden)
            .ok_or("pii: classifier overflow")?;
        let classifier_w = r.vec_f32(cls_len)?;
        let classifier_b = r.vec_f32(num_labels)?;

        Ok(Self {
            precision,
            vocab_size,
            max_pos,
            hidden,
            num_heads,
            intermediate,
            num_labels,
            do_lower_case,
            ln_eps,
            raw_labels,
            label_specs,
            entity_labels,
            tokenizer,
            word_emb,
            pos_emb,
            type_emb_0,
            emb_ln_w,
            emb_ln_b,
            layers,
            classifier_w,
            classifier_b,
        })
    }

    /// Returns hidden dimensionality (`384`).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// Returns transformer layer count (`12`).
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns maximum sequence length (`512`).
    #[must_use]
    pub const fn max_pos(&self) -> usize {
        self.max_pos
    }

    /// Returns total BIO classification head label count (`106`).
    #[must_use]
    pub const fn num_labels(&self) -> usize {
        self.num_labels
    }

    /// Returns quantization precision.
    #[must_use]
    pub const fn precision(&self) -> OpenMedPiiPrecision {
        self.precision
    }

    /// Returns the raw BIO label table indexed by class ID (`"O"`, `"B-..."`, `"I-..."`).
    #[must_use]
    pub fn raw_labels(&self) -> &[String] {
        &self.raw_labels
    }

    /// Returns sorted unique PII entity class names (54 classes for OpenMed-PII).
    #[must_use]
    pub fn entity_labels(&self) -> &[String] {
        &self.entity_labels
    }

    /// Returns [`Self::entity_labels`] serialized as a compact JSON string array.
    #[must_use]
    pub fn labels_json(&self) -> String {
        let mut out = String::with_capacity(self.entity_labels.len() * 18 + 2);
        out.push('[');
        for (i, label) in self.entity_labels.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_string(&mut out, label);
        }
        out.push(']');
        out
    }

    /// Tokenizes `text` into content WordPiece tokens with exact UTF-8 byte spans.
    #[must_use]
    pub fn tokenize(&self, text: &str) -> Vec<WordPieceToken> {
        self.tokenizer
            .tokenize_with_offsets(text, self.do_lower_case)
    }

    /// Detects PII entity spans in `text` whose aggregated confidence is `>= min_score`.
    ///
    /// Automatically chunks inputs longer than `max_pos - 2` (`510`) WordPiece tokens using
    /// overlapping windows so long documents are scanned end-to-end without silent truncation.
    #[must_use]
    pub fn detect(&self, text: &str, min_score: f32) -> Vec<PiiSpan> {
        if text.is_empty() {
            return Vec::new();
        }
        let tokens = self.tokenize(text);
        if tokens.is_empty() {
            return Vec::new();
        }

        let preds = self.predict_token_labels(&tokens);
        self.decode_bio_spans(text, &tokens, &preds, min_score)
    }

    /// Redacts every detected PII span in `text` (confidence `>= min_score`) using `mask_style`.
    #[must_use]
    pub fn redact(&self, text: &str, min_score: f32, mask_style: RedactStyle) -> RedactResult {
        let spans = self.detect(text, min_score);
        let redacted = apply_redaction(text, &spans, mask_style);
        RedactResult { redacted, spans }
    }

    /// Detects PII spans and returns a JSON array with UTF-16 `start`/`end` offsets (matching
    /// JavaScript `String.prototype.slice`) alongside UTF-8 `byteStart`/`byteEnd`, `label`,
    /// `text`, and `score`.
    #[must_use]
    pub fn detect_json(&self, text: &str, min_score: f32) -> String {
        let spans = self.detect(text, min_score);
        let mut out = String::with_capacity(spans.len() * 96 + 2);
        push_spans_json(&mut out, text, &spans);
        out
    }

    /// Redacts PII spans and returns a JSON object `{"redacted":"...","spans":[...]}`.
    #[must_use]
    pub fn redact_json(&self, text: &str, min_score: f32, mask_style: RedactStyle) -> String {
        let res = self.redact(text, min_score, mask_style);
        let mut out = String::with_capacity(res.redacted.len() + res.spans.len() * 96 + 32);
        out.push_str("{\"redacted\":");
        push_json_string(&mut out, &res.redacted);
        out.push_str(",\"spans\":");
        push_spans_json(&mut out, text, &res.spans);
        out.push('}');
        out
    }

    fn predict_token_labels(&self, tokens: &[WordPieceToken]) -> Vec<(usize, f32)> {
        let max_content = self.max_pos.saturating_sub(2).max(1);
        let mut ws = PiiWorkspace::default();
        let mut window_ids = Vec::with_capacity(self.max_pos);

        if tokens.len() <= max_content {
            window_ids.push(self.tokenizer.cls_id());
            for tok in tokens {
                window_ids.push(tok.id);
            }
            window_ids.push(self.tokenizer.sep_id());
            let mut preds = Vec::with_capacity(tokens.len());
            self.forward_window(&window_ids, &mut ws);
            for i in 0..tokens.len() {
                preds.push(argmax_softmax_row(
                    &mut ws.logits[(i + 1) * self.num_labels..(i + 2) * self.num_labels],
                ));
            }
            return preds;
        }

        let mut preds = vec![(0usize, 1.0f32); tokens.len()];
        let overlap = WINDOW_OVERLAP.min(max_content / 4);
        let step = max_content.saturating_sub(overlap * 2).max(1);
        let mut start = 0usize;

        while start < tokens.len() {
            let end = (start + max_content).min(tokens.len());
            window_ids.clear();
            window_ids.push(self.tokenizer.cls_id());
            for tok in &tokens[start..end] {
                window_ids.push(tok.id);
            }
            window_ids.push(self.tokenizer.sep_id());

            self.forward_window(&window_ids, &mut ws);

            let local_len = end - start;
            let keep_from = if start == 0 { 0 } else { overlap };
            let keep_to = if end == tokens.len() {
                local_len
            } else {
                local_len.saturating_sub(overlap)
            };

            for local_idx in keep_from..keep_to {
                let row_start = (local_idx + 1) * self.num_labels;
                let row_end = row_start + self.num_labels;
                preds[start + local_idx] = argmax_softmax_row(&mut ws.logits[row_start..row_end]);
            }

            if end == tokens.len() {
                break;
            }
            start += step;
        }
        preds
    }

    fn forward_window(&self, token_ids: &[u32], ws: &mut PiiWorkspace) {
        let seq_len = token_ids.len().min(self.max_pos);
        if seq_len == 0 {
            return;
        }

        let d = self.hidden;
        let inter = self.intermediate;
        let heads = self.num_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let sd = seq_len * d;
        let si = seq_len * inter;
        let sl = seq_len * self.num_labels;

        ws.ensure(seq_len, d, inter, self.num_labels);

        // 1. Embeddings: word_emb + pos_emb + type_emb_0 -> LayerNorm
        for (t, &raw_id) in token_ids[..seq_len].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            let dst = &mut ws.h[t * d..(t + 1) * d];
            self.word_emb.dequant_row(id, dst);
            add_slice_f32(dst, &self.pos_emb[t * d..(t + 1) * d]);
            add_slice_f32(dst, &self.type_emb_0);
            layer_norm_inplace(dst, &self.emb_ln_w, &self.emb_ln_b, self.ln_eps);
        }

        // 2. 12-layer BERT Transformer Encoder
        for layer in &self.layers {
            layer
                .q_w
                .prepare_batch_activations_i8(&ws.h[..sd], seq_len, &mut ws.xq_buf);
            layer.q_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                Some(&layer.q_b),
                &mut ws.q[..sd],
                &mut ws.q_scratch,
            );
            layer.k_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                Some(&layer.k_b),
                &mut ws.k[..sd],
                &mut ws.q_scratch,
            );
            layer.v_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                Some(&layer.v_b),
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

            layer
                .o_w
                .prepare_batch_activations_i8(&ws.ctx[..sd], seq_len, &mut ws.xq_buf);
            layer.o_w.linear_batch_prequant(
                &ws.ctx[..sd],
                &ws.xq_buf,
                Some(&layer.o_b),
                &mut ws.proj[..sd],
                &mut ws.q_scratch,
            );
            add_slice_f32(&mut ws.h[..sd], &ws.proj[..sd]);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut ws.h[t * d..(t + 1) * d],
                    &layer.attn_ln_w,
                    &layer.attn_ln_b,
                    self.ln_eps,
                );
            }

            layer
                .ffn_up_w
                .prepare_batch_activations_i8(&ws.h[..sd], seq_len, &mut ws.xq_buf);
            layer.ffn_up_w.linear_batch_prequant(
                &ws.h[..sd],
                &ws.xq_buf,
                Some(&layer.ffn_up_b),
                &mut ws.mid[..si],
                &mut ws.q_scratch,
            );
            gelu_exact_inplace(&mut ws.mid[..si]);

            layer
                .ffn_down_w
                .prepare_batch_activations_i8(&ws.mid[..si], seq_len, &mut ws.xq_buf);
            layer.ffn_down_w.linear_batch_prequant(
                &ws.mid[..si],
                &ws.xq_buf,
                Some(&layer.ffn_down_b),
                &mut ws.proj[..sd],
                &mut ws.q_scratch,
            );
            add_slice_f32(&mut ws.h[..sd], &ws.proj[..sd]);
            for t in 0..seq_len {
                layer_norm_inplace(
                    &mut ws.h[t * d..(t + 1) * d],
                    &layer.ffn_ln_w,
                    &layer.ffn_ln_b,
                    self.ln_eps,
                );
            }
        }

        // 3. Token Classification Head: [seq_len, hidden] x [num_labels, hidden]^T + bias
        linear_batch(
            &ws.h[..sd],
            d,
            seq_len,
            d,
            &self.classifier_w,
            self.num_labels,
            &self.classifier_b,
            &mut ws.logits[..sl],
            false,
        );
    }

    fn decode_bio_spans(
        &self,
        text: &str,
        tokens: &[WordPieceToken],
        preds: &[(usize, f32)],
        min_score: f32,
    ) -> Vec<PiiSpan> {
        struct ActiveSpan {
            label: String,
            byte_start: usize,
            byte_end: usize,
            score_sum: f32,
            token_count: usize,
        }

        let mut raw_spans: Vec<(usize, usize, String, f32)> = Vec::new();
        let mut active: Option<ActiveSpan> = None;

        let flush = |active: &mut Option<ActiveSpan>,
                     out: &mut Vec<(usize, usize, String, f32)>| {
            if let Some(span) = active.take()
                && span.byte_start < span.byte_end
                && span.token_count > 0
            {
                let score = span.score_sum / (span.token_count as f32);
                if score >= min_score {
                    out.push((span.byte_start, span.byte_end, span.label, score));
                }
            }
        };

        for (tok, &(label_idx, prob)) in tokens.iter().zip(preds.iter()) {
            if tok.is_special || tok.byte_start >= tok.byte_end || tok.byte_end > text.len() {
                flush(&mut active, &mut raw_spans);
                continue;
            }
            let Some(spec) = self.label_specs.get(label_idx) else {
                flush(&mut active, &mut raw_spans);
                continue;
            };

            match spec.kind {
                BioKind::O => {
                    // Preserve continuation subwords of an active word entity when BERT
                    // tags only the first piece (standard HF simple/first subword grouping).
                    if tok.is_continuation
                        && let Some(cur) = active.as_mut()
                        && tok.byte_start == cur.byte_end
                    {
                        cur.byte_end = tok.byte_end;
                    } else {
                        flush(&mut active, &mut raw_spans);
                    }
                }
                BioKind::B => {
                    let merge_contiguous = active.as_ref().is_some_and(|cur| {
                        cur.label == spec.entity
                            && (tok.is_continuation || tok.byte_start == cur.byte_end)
                    });
                    if merge_contiguous {
                        if let Some(cur) = active.as_mut() {
                            cur.byte_end = tok.byte_end;
                            cur.score_sum += prob;
                            cur.token_count += 1;
                        }
                    } else {
                        flush(&mut active, &mut raw_spans);
                        active = Some(ActiveSpan {
                            label: spec.entity.clone(),
                            byte_start: tok.byte_start,
                            byte_end: tok.byte_end,
                            score_sum: prob,
                            token_count: 1,
                        });
                    }
                }
                BioKind::I => {
                    if let Some(cur) = active.as_mut()
                        && (cur.label == spec.entity
                            || (tok.is_continuation && tok.byte_start == cur.byte_end))
                    {
                        cur.byte_end = tok.byte_end;
                        cur.score_sum += prob;
                        cur.token_count += 1;
                    } else {
                        flush(&mut active, &mut raw_spans);
                        active = Some(ActiveSpan {
                            label: spec.entity.clone(),
                            byte_start: tok.byte_start,
                            byte_end: tok.byte_end,
                            score_sum: prob,
                            token_count: 1,
                        });
                    }
                }
            }
        }
        flush(&mut active, &mut raw_spans);

        if raw_spans.is_empty() {
            return Vec::new();
        }

        // Convert UTF-8 byte offsets to exact Unicode scalar character offsets in a single pass.
        let mut byte_to_char = vec![0usize; text.len() + 1];
        let mut char_idx = 0usize;
        for (b_idx, ch) in text.char_indices() {
            byte_to_char[b_idx] = char_idx;
            char_idx += 1;
            let next_b = b_idx + ch.len_utf8();
            if next_b == text.len() {
                byte_to_char[next_b] = char_idx;
            }
        }
        byte_to_char[text.len()] = char_idx;

        let mut spans = Vec::with_capacity(raw_spans.len());
        for (byte_start, byte_end, label, score) in raw_spans {
            if let Some(slice) = text.get(byte_start..byte_end) {
                spans.push(PiiSpan {
                    start: byte_to_char[byte_start],
                    end: byte_to_char[byte_end],
                    byte_start,
                    byte_end,
                    label,
                    text: slice.to_owned(),
                    score,
                });
            }
        }
        spans
    }
}

fn argmax_softmax_row(row: &mut [f32]) -> (usize, f32) {
    if row.is_empty() {
        return (0, 0.0);
    }
    softmax_inplace(row);
    let mut best_idx = 0usize;
    let mut best_val = row[0];
    for (idx, &val) in row.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    (best_idx, best_val)
}

fn apply_redaction(text: &str, spans: &[PiiSpan], style: RedactStyle) -> String {
    if spans.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + spans.len() * 8);
    let mut cursor = 0usize;
    for span in spans {
        if span.byte_start < cursor || span.byte_end > text.len() || span.byte_start > span.byte_end
        {
            continue;
        }
        if let Some(prefix) = text.get(cursor..span.byte_start) {
            out.push_str(prefix);
        }
        match style {
            RedactStyle::LabelTag => {
                out.push('[');
                for ch in span.label.chars() {
                    out.push(ch.to_ascii_uppercase());
                }
                out.push(']');
            }
            RedactStyle::Asterisks => {
                out.push_str("***");
            }
        }
        cursor = span.byte_end;
    }
    if let Some(tail) = text.get(cursor..) {
        out.push_str(tail);
    }
    out
}

fn push_usize(out: &mut String, mut n: usize) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut len = 0usize;
    while n > 0 {
        buf[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    for &b in buf[..len].iter().rev() {
        out.push(b as char);
    }
}

/// Formats a probability in `[0.0, 1.0]` with 4 decimal places without pulling `core::fmt::float`.
fn push_prob_4dp(out: &mut String, score: f32) {
    let clamped = if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let scaled = (clamped * 10_000.0 + 0.5) as u32;
    let whole = scaled / 10_000;
    let frac = scaled % 10_000;
    out.push((b'0' + whole as u8) as char);
    out.push('.');
    out.push((b'0' + ((frac / 1_000) % 10) as u8) as char);
    out.push((b'0' + ((frac / 100) % 10) as u8) as char);
    out.push((b'0' + ((frac / 10) % 10) as u8) as char);
    out.push((b'0' + (frac % 10) as u8) as char);
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    push_json_escaped(out, s);
    out.push('"');
}

fn push_spans_json(out: &mut String, text: &str, spans: &[PiiSpan]) {
    let mut byte_to_utf16 = vec![0usize; text.len() + 1];
    let mut utf16_idx = 0usize;
    for (b_idx, ch) in text.char_indices() {
        byte_to_utf16[b_idx] = utf16_idx;
        utf16_idx += ch.len_utf16();
    }
    byte_to_utf16[text.len()] = utf16_idx;

    out.push('[');
    for (i, span) in spans.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let u16_start = byte_to_utf16.get(span.byte_start).copied().unwrap_or(0);
        let u16_end = byte_to_utf16
            .get(span.byte_end)
            .copied()
            .unwrap_or(u16_start);
        out.push_str("{\"start\":");
        push_usize(out, u16_start);
        out.push_str(",\"end\":");
        push_usize(out, u16_end);
        out.push_str(",\"byteStart\":");
        push_usize(out, span.byte_start);
        out.push_str(",\"byteEnd\":");
        push_usize(out, span.byte_end);
        out.push_str(",\"label\":");
        push_json_string(out, &span.label);
        out.push_str(",\"text\":");
        push_json_string(out, &span.text);
        out.push_str(",\"score\":");
        push_prob_4dp(out, span.score);
        out.push('}');
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_pii1(precision: OpenMedPiiPrecision) -> Vec<u8> {
        let labels = ["O", "B-email", "I-email", "B-first_name"];
        let vocab_lines = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "john", "doe", "@", "acme", ".", "com",
        ];
        let vocab_bytes = vocab_lines.join("\n").into_bytes();
        let vocab_size = vocab_lines.len() as u32;
        let max_pos: u16 = 16;
        let hidden: u16 = 64;
        let num_layers: u16 = 1;
        let num_heads: u16 = 4;
        let intermediate: u16 = 64;
        let num_labels = labels.len() as u16;

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(precision as u16).to_le_bytes());
        out.extend_from_slice(&vocab_size.to_le_bytes());
        out.extend_from_slice(&max_pos.to_le_bytes());
        out.extend_from_slice(&hidden.to_le_bytes());
        out.extend_from_slice(&num_layers.to_le_bytes());
        out.extend_from_slice(&num_heads.to_le_bytes());
        out.extend_from_slice(&intermediate.to_le_bytes());
        out.extend_from_slice(&num_labels.to_le_bytes());
        out.extend_from_slice(&FLAG_DO_LOWER_CASE.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1e-12f32.to_le_bytes());

        for label in labels {
            let b = label.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }

        out.extend_from_slice(&(vocab_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&vocab_bytes);

        let push_zero_quant = |buf: &mut Vec<u8>, rows: usize, cols: usize| match precision {
            OpenMedPiiPrecision::Q4Group64 => {
                let groups = cols.div_ceil(Q4_GROUP_SIZE);
                buf.resize(buf.len() + rows * groups * 2, 0);
                buf.resize(buf.len() + rows * (cols / 2), 0x88);
            }
            OpenMedPiiPrecision::Int8 => {
                buf.resize(buf.len() + rows * 2, 0);
                buf.resize(buf.len() + rows * cols, 0);
            }
        };
        let push_f32_fill = |buf: &mut Vec<u8>, n: usize, val: f32| {
            for _ in 0..n {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        };

        let h = usize::from(hidden);
        let inter = usize::from(intermediate);
        push_zero_quant(&mut out, vocab_size as usize, h);
        out.resize(out.len() + usize::from(max_pos) * h * 2, 0);
        push_f32_fill(&mut out, h, 0.0);
        push_f32_fill(&mut out, h, 1.0);
        push_f32_fill(&mut out, h, 0.0);

        for _ in 0..4 {
            push_zero_quant(&mut out, h, h);
            push_f32_fill(&mut out, h, 0.0);
        }
        push_f32_fill(&mut out, h, 1.0);
        push_f32_fill(&mut out, h, 0.0);
        push_zero_quant(&mut out, inter, h);
        push_f32_fill(&mut out, inter, 0.0);
        push_zero_quant(&mut out, h, inter);
        push_f32_fill(&mut out, h, 0.0);
        push_f32_fill(&mut out, h, 1.0);
        push_f32_fill(&mut out, h, 0.0);

        // Classifier favors B-first_name (index 3) via bias
        push_f32_fill(&mut out, usize::from(num_labels) * h, 0.0);
        for b in [0.0f32, 0.0, 0.0, 4.0] {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(OpenMedPiiEngine::from_bytes(b"NOPE").is_err());
        assert!(OpenMedPiiEngine::from_bytes(b"PII1\x02\x00").is_err());
    }

    #[test]
    fn synthetic_roundtrip_detect_redact_and_json() -> Result<(), &'static str> {
        for prec in [OpenMedPiiPrecision::Q4Group64, OpenMedPiiPrecision::Int8] {
            let blob = build_synthetic_pii1(prec);
            let eng = OpenMedPiiEngine::from_bytes(&blob)?;
            assert_eq!(eng.hidden_size(), 64);
            assert_eq!(eng.num_layers(), 1);
            assert_eq!(eng.num_labels(), 4);
            assert_eq!(eng.entity_labels(), &["email", "first_name"]);
            assert_eq!(eng.labels_json(), "[\"email\",\"first_name\"]");

            let text = "患者 John";
            let spans = eng.detect(text, 0.5);
            assert!(!spans.is_empty());
            let john = spans.iter().find(|s| s.text == "John");
            assert!(john.is_some());
            if let Some(s) = john {
                assert_eq!(&text[s.byte_start..s.byte_end], "John");
                assert_eq!(s.start, 3);
                assert_eq!(s.end, 7);
                assert_eq!(s.label, "first_name");
                assert!(s.score > 0.9);
            }

            let red_tag = eng.redact(text, 0.5, RedactStyle::LabelTag);
            assert!(red_tag.redacted.contains("[FIRST_NAME]"));
            let red_mask = eng.redact(text, 0.5, RedactStyle::Asterisks);
            assert!(red_mask.redacted.contains("***"));

            let json = eng.redact_json(text, 0.5, RedactStyle::LabelTag);
            assert!(json.starts_with("{\"redacted\":"));
            assert!(json.contains("\"label\":\"first_name\""));
        }
        Ok(())
    }

    #[test]
    fn real_openmed_pii_detects_and_redacts_entities() -> Result<(), &'static str> {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest_dir.join("../../../studio/public/models/openmed_pii_33m_q4.pii"),
            manifest_dir.join("../../../../tensa-zoo/studio/public/models/openmed_pii_33m_q4.pii"),
        ];
        let Some(bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) else {
            return Ok(());
        };

        let eng = OpenMedPiiEngine::from_bytes(&bytes)?;
        assert_eq!(eng.num_layers(), 12);
        assert_eq!(eng.hidden_size(), 384);
        assert_eq!(eng.num_labels(), 106);
        assert_eq!(eng.entity_labels().len(), 54);

        let sample = "Patient Maria Gonzalez (DOB 04/18/1986, SSN 123-45-6789) lives at 742 Evergreen Terrace, Springfield. Contact maria.gonzalez@example.com or (415) 555-0199.";
        let res = eng.redact(sample, 0.5, RedactStyle::LabelTag);
        assert!(
            res.spans.len() >= 5,
            "expected at least 5 PII spans, got {:?}",
            res.spans
        );

        let has_label = |lbl: &str, needle: &str| {
            res.spans
                .iter()
                .any(|s| s.label == lbl && s.text.contains(needle))
        };
        assert!(
            has_label("first_name", "Maria"),
            "missing first_name in {:?}",
            res.spans
        );
        assert!(
            has_label("last_name", "Gonzalez"),
            "missing last_name in {:?}",
            res.spans
        );
        assert!(
            has_label("email", "maria.gonzalez@example.com"),
            "missing email in {:?}",
            res.spans
        );
        assert!(
            has_label("ssn", "123-45-6789"),
            "missing ssn in {:?}",
            res.spans
        );
        assert!(
            has_label("phone_number", "555-0199"),
            "missing phone_number in {:?}",
            res.spans
        );

        // Exact UTF-8 slice integrity for every detected span
        for span in &res.spans {
            assert_eq!(&sample[span.byte_start..span.byte_end], span.text);
        }

        // Redacted output must strip raw sensitive values and insert tags
        assert!(!res.redacted.contains("maria.gonzalez@example.com"));
        assert!(!res.redacted.contains("123-45-6789"));
        assert!(res.redacted.contains("[EMAIL]"));
        assert!(res.redacted.contains("[SSN]"));

        // Asterisk masking mode
        let masked = eng.redact(sample, 0.5, RedactStyle::Asterisks);
        assert!(!masked.redacted.contains("123-45-6789"));
        assert!(masked.redacted.contains("***"));
        Ok(())
    }
}
