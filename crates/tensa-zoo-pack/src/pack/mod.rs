//! Pure-Rust Safetensors-to-Tensa-Zoo binary checkpoint packers matching exact engine layouts:
//! - `realesrgan`: `ESRG` v1 (`SRVGGNetCompact`, FP16 / INT8 per-channel / INT8 group-36)
//! - `bge-zh`: `BGE1` v1 (4-layer BERT embedding model, Q4Group64 / INT8 + WordPiece vocab)
//! - `minilm-reranker`: `RRK1` v1 (6-layer BERT cross-encoder reranker, Q4Group64 + WordPiece vocab)
//! - `smollm2`: `SLLM` v1 (Llama GQA causal LM, Q4Group64 + ByteBPE tokenizer)
//! - `ettin`: `ETIN` v1 (ModernBERT bidirectional encoder, Q4Group64 / INT8 / Q4Hybrid + ByteBPE)
//! - `tinyclip`: `TCLP` v1 (TinyCLIP dual vision-text encoder, Q4Group64 / Q4Hybrid + CLIP BPE)
//! - `opus-mt`: `OMT1` v1 (MarianMT encoder-decoder, Q4Group64 + SentencePiece Unigram)
//! - `depth-anything`: `DPT2` v1 (DINOv2 ViT + DPT depth head, Q4Group64 / INT8)

mod depth_anything;
mod ettin;
mod legacy;
mod opus_mt;
mod smollm2;
mod tinyclip;

use std::collections::BTreeMap;

use crate::error::PackError;
use crate::json::{JsonValue, parse_json};
use crate::quant::{f32_to_f16_bits, quantize_group_q4, quantize_per_channel_i8_f16_scales};
use crate::safetensors::SafetensorsFile;

pub use depth_anything::{DepthConvPackPrecision, DepthPackPrecision, pack_depth_anything};
pub use ettin::{EttinPackPrecision, pack_ettin};
pub use legacy::{
    BgePackPrecision, EsrganPackPrecision, pack_bge_zh, pack_minilm_reranker, pack_realesrgan_esr,
};
pub use opus_mt::pack_opus_mt;
pub use smollm2::pack_smollm2;
pub use tinyclip::{TinyClipActivation, TinyClipPackPrecision, pack_tinyclip};

pub(crate) const Q4_GROUP_SIZE: usize = 64;

pub(crate) fn push_u16(out: &mut Vec<u8>, v: usize, label: &str) -> Result<(), PackError> {
    let raw = u16::try_from(v)
        .map_err(|_| PackError::Format(format!("{label} value {v} exceeds u16::MAX")))?;
    out.extend_from_slice(&raw.to_le_bytes());
    Ok(())
}

pub(crate) fn push_u32(out: &mut Vec<u8>, v: usize, label: &str) -> Result<(), PackError> {
    let raw = u32::try_from(v)
        .map_err(|_| PackError::Format(format!("{label} value {v} exceeds u32::MAX")))?;
    out.extend_from_slice(&raw.to_le_bytes());
    Ok(())
}

pub(crate) fn push_u32_raw(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn push_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub(crate) fn push_f16_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

pub(crate) fn push_u16_slice(out: &mut Vec<u8>, vals: &[u16]) {
    out.reserve(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub(crate) fn push_i8_slice(out: &mut Vec<u8>, vals: &[i8]) {
    out.reserve(vals.len());
    for &v in vals {
        out.push(v as u8);
    }
}

pub(crate) fn push_string_u16(out: &mut Vec<u8>, s: &str, label: &str) -> Result<(), PackError> {
    push_u16(out, s.len(), label)?;
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

pub(crate) fn push_q4_group64(
    out: &mut Vec<u8>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    ctx: &str,
) -> Result<(), PackError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| PackError::Quant(format!("{ctx}: matrix element overflow")))?;
    if weights.len() != expected {
        return Err(PackError::Quant(format!(
            "{ctx}: expected {expected} weights ({rows}x{cols}), got {}",
            weights.len()
        )));
    }
    if cols == 0 || !cols.is_multiple_of(2) {
        return Err(PackError::Quant(format!(
            "{ctx}: Q4 matrix cols ({cols}) must be positive and even"
        )));
    }
    let (scales, packed) = quantize_group_q4(weights, rows, cols, Q4_GROUP_SIZE);
    push_u16_slice(out, &scales);
    out.extend_from_slice(&packed);
    Ok(())
}

pub(crate) fn push_per_channel_i8_f16(
    out: &mut Vec<u8>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    ctx: &str,
) -> Result<(), PackError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| PackError::Quant(format!("{ctx}: matrix element overflow")))?;
    if weights.len() != expected {
        return Err(PackError::Quant(format!(
            "{ctx}: expected {expected} weights ({rows}x{cols}), got {}",
            weights.len()
        )));
    }
    let (scales, q) = quantize_per_channel_i8_f16_scales(weights, rows, cols);
    push_u16_slice(out, &scales);
    push_i8_slice(out, &q);
    Ok(())
}

pub(crate) fn detect_prefix<'a>(
    st: &SafetensorsFile<'_>,
    candidates: &[&'a str],
    probe: &str,
) -> &'a str {
    for &prefix in candidates {
        let key = format!("{prefix}{probe}");
        if st.contains(&key) {
            return prefix;
        }
    }
    ""
}

pub(crate) fn tensor_f32_checked(
    st: &SafetensorsFile<'_>,
    key: &str,
    expected_len: usize,
    ctx: &str,
) -> Result<Vec<f32>, PackError> {
    let vals = st.tensor_f32(key)?;
    if vals.len() != expected_len {
        return Err(PackError::Quant(format!(
            "{ctx}: tensor '{key}' expected {expected_len} elements, got {}",
            vals.len()
        )));
    }
    Ok(vals)
}

pub(crate) fn get_ln_pair(
    st: &SafetensorsFile<'_>,
    base: &str,
    expected_len: usize,
) -> Result<(Vec<f32>, Vec<f32>), PackError> {
    let w_key = format!("{base}.weight");
    let b_key = format!("{base}.bias");
    let (w, b) = if st.contains(&w_key) && st.contains(&b_key) {
        (st.tensor_f32(&w_key)?, st.tensor_f32(&b_key)?)
    } else {
        (
            st.tensor_f32(&format!("{base}.gamma"))?,
            st.tensor_f32(&format!("{base}.beta"))?,
        )
    };
    if w.len() != expected_len || b.len() != expected_len {
        return Err(PackError::Quant(format!(
            "LayerNorm '{base}' length mismatch: expected {expected_len}, got ({}, {})",
            w.len(),
            b.len()
        )));
    }
    Ok((w, b))
}

pub(crate) fn parse_json_object(
    bytes: &[u8],
    label: &str,
) -> Result<BTreeMap<String, JsonValue>, PackError> {
    let text = core::str::from_utf8(bytes)
        .map_err(|_| PackError::Format(format!("{label} is not valid UTF-8")))?;
    let root = parse_json(text)?;
    match root {
        JsonValue::Object(map) => Ok(map),
        _ => Err(PackError::Format(format!(
            "{label} root must be a JSON object"
        ))),
    }
}

pub(crate) fn json_req_usize(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<usize, PackError> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| PackError::Format(format!("{ctx}: config missing integer '{key}'")))
}

pub(crate) fn json_opt_usize(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: usize,
) -> usize {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .unwrap_or(default)
}

pub(crate) fn json_opt_u32(obj: &BTreeMap<String, JsonValue>, key: &str, default: u32) -> u32 {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(default)
}

pub(crate) fn json_opt_f32(obj: &BTreeMap<String, JsonValue>, key: &str, default: f32) -> f32 {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .map_or(default, |v| v as f32)
}

pub(crate) fn json_opt_bool(obj: &BTreeMap<String, JsonValue>, key: &str, default: bool) -> bool {
    obj.get(key).and_then(JsonValue::as_bool).unwrap_or(default)
}

pub(crate) fn infer_num_heads(hidden: usize, default_head_dim: usize) -> usize {
    if default_head_dim > 0 && hidden >= default_head_dim && hidden.is_multiple_of(default_head_dim)
    {
        return hidden / default_head_dim;
    }
    for hd in [64usize, 32, 16, 8] {
        if hidden >= hd && hidden.is_multiple_of(hd) {
            return hidden / hd;
        }
    }
    1
}

/// Parsed Hugging Face `tokenizer.json` BPE vocabulary and merge table shared across
/// SmolLM2, Ettin (ModernBERT), and TinyCLIP packers.
#[derive(Debug)]
pub(crate) struct ParsedBpeTokenizer {
    pub(crate) id_to_piece: Vec<String>,
    pub(crate) piece_to_id: BTreeMap<String, u32>,
    pub(crate) merges: Vec<(u32, u32, u32)>,
}

/// Parses a Hugging Face `tokenizer.json` (`model.vocab`, `model.merges`, optional `added_tokens`)
/// into the compact ID-indexed table expected by `tensa_zoo_rt::tokenizer::ByteBpeTokenizer` and
/// `ClipBpeTokenizer`.
pub(crate) fn parse_hf_bpe_tokenizer(
    tokenizer_json_bytes: &[u8],
    vocab_size: usize,
    ctx: &str,
) -> Result<ParsedBpeTokenizer, PackError> {
    let root = parse_json_object(tokenizer_json_bytes, &format!("{ctx}: tokenizer.json"))?;
    let model = root
        .get("model")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| {
            PackError::Format(format!("{ctx}: tokenizer.json missing 'model' object"))
        })?;
    let vocab = model
        .get("vocab")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| {
            PackError::Format(format!(
                "{ctx}: tokenizer.json missing 'model.vocab' object"
            ))
        })?;

    let mut id_to_piece = vec![String::new(); vocab_size];
    let mut piece_to_id = BTreeMap::new();

    for (piece, val) in vocab {
        if let Some(id) = val.as_usize()
            && id < vocab_size
        {
            id_to_piece[id] = piece.clone();
            piece_to_id.insert(piece.clone(), id as u32);
        }
    }

    if let Some(added) = root.get("added_tokens").and_then(JsonValue::as_array) {
        for item in added {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let Some(id) = obj.get("id").and_then(JsonValue::as_usize) else {
                continue;
            };
            let Some(content) = obj.get("content").and_then(JsonValue::as_str) else {
                continue;
            };
            if id < vocab_size {
                id_to_piece[id] = content.to_owned();
                piece_to_id.insert(content.to_owned(), id as u32);
            }
        }
    }

    let mut merges = Vec::new();
    if let Some(raw_merges) = model.get("merges").and_then(JsonValue::as_array) {
        merges.reserve(raw_merges.len());
        let mut concat = String::new();
        for item in raw_merges {
            let pair: Option<(&str, &str)> = match item {
                JsonValue::String(s) => s.split_once(' '),
                JsonValue::Array(arr) if arr.len() == 2 => {
                    match (arr[0].as_str(), arr[1].as_str()) {
                        (Some(l), Some(r)) => Some((l, r)),
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((left, right)) = pair else {
                continue;
            };
            concat.clear();
            concat.push_str(left);
            concat.push_str(right);
            if let (Some(&a), Some(&b), Some(&merged)) = (
                piece_to_id.get(left),
                piece_to_id.get(right),
                piece_to_id.get(&concat),
            ) {
                merges.push((a, b, merged));
            }
        }
    }

    Ok(ParsedBpeTokenizer {
        id_to_piece,
        piece_to_id,
        merges,
    })
}

pub(crate) fn write_byte_bpe_table(
    out: &mut Vec<u8>,
    tok: &ParsedBpeTokenizer,
) -> Result<(), PackError> {
    push_u32(out, tok.id_to_piece.len(), "bpe_vocab_len")?;
    for piece in &tok.id_to_piece {
        push_string_u16(out, piece, "bpe_piece")?;
    }
    push_u32(out, tok.merges.len(), "bpe_merge_len")?;
    for &(a, b, c) in &tok.merges {
        push_u32_raw(out, a);
        push_u32_raw(out, b);
        push_u32_raw(out, c);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            (((i.wrapping_mul(37) + seed.wrapping_mul(13)) % 251) as f32 / 125.0 - 1.0) * scale
        })
        .collect()
}
