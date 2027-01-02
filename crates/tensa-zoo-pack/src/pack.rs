//! Pure-Rust Safetensors-to-Tensa-Zoo binary checkpoint packers matching exact engine layouts:
//! - `realesrgan`: `ESRG` v1 (`SRVGGNetCompact`, FP16 / INT8 per-channel / INT8 group-36)
//! - `bge-zh`: `BGE1` v1 (4-layer BERT embedding model, Q4Group64 / INT8 + WordPiece vocab)
//! - `minilm-reranker`: `RRK1` v1 (6-layer BERT cross-encoder reranker, Q4Group64 + WordPiece vocab)

use crate::error::PackError;
use crate::quant::{
    f32_to_f16_bits, quantize_group_i8, quantize_group_q4, quantize_per_channel_i8,
    quantize_per_channel_i8_f16_scales,
};
use crate::safetensors::SafetensorsFile;

const Q4_GROUP_SIZE: usize = 64;

/// Precision mode for [`pack_realesrgan_esr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EsrganPackPrecision {
    /// IEEE-754 FP16 weights (`prec = 1`).
    Fp16,
    /// Per-output-channel symmetric INT8 with FP32 scales (`prec = 2`).
    Int8PerChannel,
    /// Per-group symmetric INT8 with FP16 scales (`prec = 3`, default `group_size = 36`).
    Int8Group {
        /// Number of elements per quantization group (must be `> 0`, default `36`).
        group_size: usize,
    },
}

impl Default for EsrganPackPrecision {
    fn default() -> Self {
        Self::Int8Group { group_size: 36 }
    }
}

/// Precision mode for [`pack_bge_zh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BgePackPrecision {
    /// Symmetric per-channel INT8 with FP16 scales (`prec = 2`).
    Int8,
    /// Group-64 signed 4-bit nibbles with FP16 scales (`prec = 3`).
    #[default]
    Q4Group64,
}

fn push_u16(out: &mut Vec<u8>, v: usize, label: &str) -> Result<(), PackError> {
    let raw = u16::try_from(v)
        .map_err(|_| PackError::Format(format!("{label} value {v} exceeds u16::MAX")))?;
    out.extend_from_slice(&raw.to_le_bytes());
    Ok(())
}

fn push_u32(out: &mut Vec<u8>, v: usize, label: &str) -> Result<(), PackError> {
    let raw = u32::try_from(v)
        .map_err(|_| PackError::Format(format!("{label} value {v} exceeds u32::MAX")))?;
    out.extend_from_slice(&raw.to_le_bytes());
    Ok(())
}

fn push_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_f16_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

fn push_u16_slice(out: &mut Vec<u8>, vals: &[u16]) {
    out.reserve(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_i8_slice(out: &mut Vec<u8>, vals: &[i8]) {
    out.reserve(vals.len());
    for &v in vals {
        out.push(v as u8);
    }
}

fn push_esrg_matrix(
    out: &mut Vec<u8>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    precision: EsrganPackPrecision,
) -> Result<(), PackError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| PackError::Quant("esrg: matrix element overflow".into()))?;
    if weights.len() != expected {
        return Err(PackError::Quant(format!(
            "esrg: expected {expected} weights ({rows}x{cols}), got {}",
            weights.len()
        )));
    }
    match precision {
        EsrganPackPrecision::Fp16 => {
            push_f16_slice(out, weights);
        }
        EsrganPackPrecision::Int8PerChannel => {
            let (scales, q) = quantize_per_channel_i8(weights, rows, cols);
            push_f32_slice(out, &scales);
            push_i8_slice(out, &q);
        }
        EsrganPackPrecision::Int8Group { group_size } => {
            if group_size == 0 {
                return Err(PackError::Quant(
                    "esrg: group_size must be positive for Int8Group".into(),
                ));
            }
            let (scales, q) = quantize_group_i8(weights, rows, cols, group_size);
            push_u16_slice(out, &scales);
            push_i8_slice(out, &q);
        }
    }
    Ok(())
}

fn push_bge_matrix(
    out: &mut Vec<u8>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    precision: BgePackPrecision,
) -> Result<(), PackError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| PackError::Quant("bert: matrix element overflow".into()))?;
    if weights.len() != expected {
        return Err(PackError::Quant(format!(
            "bert: expected {expected} weights ({rows}x{cols}), got {}",
            weights.len()
        )));
    }
    match precision {
        BgePackPrecision::Int8 => {
            let (scales, q) = quantize_per_channel_i8_f16_scales(weights, rows, cols);
            push_u16_slice(out, &scales);
            push_i8_slice(out, &q);
        }
        BgePackPrecision::Q4Group64 => {
            if !cols.is_multiple_of(2) {
                return Err(PackError::Quant(format!(
                    "bert: Q4 matrix cols ({cols}) must be even"
                )));
            }
            let (scales, packed) = quantize_group_q4(weights, rows, cols, Q4_GROUP_SIZE);
            push_u16_slice(out, &scales);
            out.extend_from_slice(&packed);
        }
    }
    Ok(())
}

fn detect_prefix<'a>(st: &SafetensorsFile<'_>, candidates: &[&'a str], probe: &str) -> &'a str {
    for &prefix in candidates {
        let key = format!("{prefix}{probe}");
        if st.contains(&key) {
            return prefix;
        }
    }
    ""
}

fn get_ln_pair(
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

fn infer_bert_num_heads(hidden: usize, override_heads: Option<usize>) -> Result<usize, PackError> {
    if let Some(h) = override_heads {
        if h == 0 || !hidden.is_multiple_of(h) {
            return Err(PackError::Quant(format!(
                "invalid num_heads {h} for hidden size {hidden}"
            )));
        }
        return Ok(h);
    }
    if hidden == 384 {
        return Ok(12);
    }
    if hidden >= 64 && hidden.is_multiple_of(64) {
        return Ok(hidden / 64);
    }
    if hidden >= 32 && hidden.is_multiple_of(32) {
        return Ok(hidden / 32);
    }
    if hidden >= 16 && hidden.is_multiple_of(16) {
        return Ok(hidden / 16);
    }
    Ok(1)
}

/// Packs a `SRVGGNetCompact` (Real-ESRGAN General x4v3) Safetensors archive into an `ESRG` v1
/// binary checkpoint matching `models/realesrgan/core/src/engine.rs`.
///
/// Expects standard SRVGGNetCompact `body.<idx>.{weight,bias}` tensor keys (with optional
/// `"params."` or `"model."` prefix):
/// - `body.0.{weight,bias}`: first conv (`[num_feat, 3, 3, 3]`)
/// - `body.1.weight`: first PReLU (`[num_feat]`)
/// - `body.{2 + 2*i}.{weight,bias}` + `body.{3 + 2*i}.weight`: `num_conv` middle conv + PReLU blocks
/// - `body.{2 + 2*num_conv}.{weight,bias}`: final conv (`[3 * upscale^2, num_feat, 3, 3]`)
pub fn pack_realesrgan_esr(
    safetensors_bytes: &[u8],
    precision: EsrganPackPrecision,
) -> Result<Vec<u8>, PackError> {
    let st = SafetensorsFile::parse(safetensors_bytes)?;
    let prefix = detect_prefix(&st, &["", "params.", "model."], "body.0.weight");

    let first_info = st
        .tensor_info(&format!("{prefix}body.0.weight"))
        .ok_or_else(|| {
            PackError::Safetensors("realesrgan: missing 'body.0.weight' tensor".into())
        })?;
    if first_info.shape.len() != 4
        || first_info.shape[1] != 3
        || first_info.shape[2] != 3
        || first_info.shape[3] != 3
    {
        return Err(PackError::Quant(format!(
            "realesrgan: body.0.weight expected shape [num_feat, 3, 3, 3], got {:?}",
            first_info.shape
        )));
    }
    let num_feat = first_info.shape[0];

    let mut num_conv = 0usize;
    while st.contains(&format!("{prefix}body.{}.weight", 3 + 2 * num_conv)) {
        num_conv += 1;
    }

    let last_idx = 2 + 2 * num_conv;
    let last_info = st
        .tensor_info(&format!("{prefix}body.{last_idx}.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(format!(
                "realesrgan: missing final conv 'body.{last_idx}.weight'"
            ))
        })?;
    if last_info.shape.len() != 4
        || last_info.shape[1] != num_feat
        || last_info.shape[2] != 3
        || last_info.shape[3] != 3
    {
        return Err(PackError::Quant(format!(
            "realesrgan: final conv expected shape [3*r^2, {num_feat}, 3, 3], got {:?}",
            last_info.shape
        )));
    }
    let last_out_c = last_info.shape[0];
    if last_out_c == 0 || !last_out_c.is_multiple_of(3) {
        return Err(PackError::Quant(format!(
            "realesrgan: final conv out_channels ({last_out_c}) is not a multiple of 3"
        )));
    }
    let r_sq = last_out_c / 3;
    let upscale = (r_sq as f64).sqrt().round() as usize;
    if upscale == 0 || upscale * upscale != r_sq || upscale > 8 {
        return Err(PackError::Quant(format!(
            "realesrgan: invalid upscale derived from final out_channels={last_out_c}"
        )));
    }

    let (prec_code, group_size) = match precision {
        EsrganPackPrecision::Fp16 => (1usize, 0usize),
        EsrganPackPrecision::Int8PerChannel => (2usize, 0usize),
        EsrganPackPrecision::Int8Group { group_size } => {
            if group_size == 0 {
                return Err(PackError::Quant(
                    "realesrgan: group_size must be positive for Int8Group".into(),
                ));
            }
            (3usize, group_size)
        }
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"ESRG");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, prec_code, "precision")?;
    push_u16(&mut out, upscale, "upscale")?;
    push_u16(&mut out, num_feat, "num_feat")?;
    push_u16(&mut out, num_conv, "num_conv")?;
    push_u16(&mut out, group_size, "group_size")?;

    // First conv + PReLU
    let w0 = st.tensor_f32(&format!("{prefix}body.0.weight"))?;
    let b0 = st.tensor_f32(&format!("{prefix}body.0.bias"))?;
    let p0 = st.tensor_f32(&format!("{prefix}body.1.weight"))?;
    if b0.len() != num_feat || p0.len() != num_feat {
        return Err(PackError::Quant(
            "realesrgan: body.0.bias or body.1.weight length mismatch".into(),
        ));
    }
    push_esrg_matrix(&mut out, &w0, num_feat, 3 * 9, precision)?;
    push_f32_slice(&mut out, &b0);
    push_f32_slice(&mut out, &p0);

    // Middle convs + PReLUs
    for i in 0..num_conv {
        let conv_idx = 2 + 2 * i;
        let prelu_idx = conv_idx + 1;
        let wi = st.tensor_f32(&format!("{prefix}body.{conv_idx}.weight"))?;
        let bi = st.tensor_f32(&format!("{prefix}body.{conv_idx}.bias"))?;
        let pi = st.tensor_f32(&format!("{prefix}body.{prelu_idx}.weight"))?;
        if bi.len() != num_feat || pi.len() != num_feat {
            return Err(PackError::Quant(format!(
                "realesrgan: body.{conv_idx} bias/prelu length mismatch"
            )));
        }
        push_esrg_matrix(&mut out, &wi, num_feat, num_feat * 9, precision)?;
        push_f32_slice(&mut out, &bi);
        push_f32_slice(&mut out, &pi);
    }

    // Final conv (no PReLU)
    let wl = st.tensor_f32(&format!("{prefix}body.{last_idx}.weight"))?;
    let bl = st.tensor_f32(&format!("{prefix}body.{last_idx}.bias"))?;
    if bl.len() != last_out_c {
        return Err(PackError::Quant(
            "realesrgan: final conv bias length mismatch".into(),
        ));
    }
    push_esrg_matrix(&mut out, &wl, last_out_c, num_feat * 9, precision)?;
    push_f32_slice(&mut out, &bl);

    Ok(out)
}

/// Packs a BERT embedding Safetensors archive + UTF-8 `vocab.txt` into a `BGE1` v1 binary
/// checkpoint matching `models/bge-zh/core/src/engine.rs`.
pub fn pack_bge_zh(
    safetensors_bytes: &[u8],
    vocab_bytes: &[u8],
    precision: BgePackPrecision,
    num_heads: Option<usize>,
) -> Result<Vec<u8>, PackError> {
    let _ = core::str::from_utf8(vocab_bytes)
        .map_err(|_| PackError::Format("bge-zh: vocab.txt must be valid UTF-8".into()))?;
    let st = SafetensorsFile::parse(safetensors_bytes)?;
    let prefix = detect_prefix(&st, &["", "bert."], "embeddings.word_embeddings.weight");

    let word_info = st
        .tensor_info(&format!("{prefix}embeddings.word_embeddings.weight"))
        .ok_or_else(|| {
            PackError::Safetensors("bge-zh: missing embeddings.word_embeddings.weight".into())
        })?;
    if word_info.shape.len() != 2 {
        return Err(PackError::Quant(
            "bge-zh: word_embeddings.weight must be 2D".into(),
        ));
    }
    let vocab_size = word_info.shape[0];
    let hidden = word_info.shape[1];

    let pos_info = st
        .tensor_info(&format!("{prefix}embeddings.position_embeddings.weight"))
        .ok_or_else(|| {
            PackError::Safetensors("bge-zh: missing embeddings.position_embeddings.weight".into())
        })?;
    if pos_info.shape.len() != 2 || pos_info.shape[1] != hidden {
        return Err(PackError::Quant(
            "bge-zh: position_embeddings.weight shape mismatch".into(),
        ));
    }
    let max_pos = pos_info.shape[0];

    let mut num_layers = 0usize;
    while st.contains(&format!(
        "{prefix}encoder.layer.{num_layers}.attention.self.query.weight"
    )) {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Err(PackError::Safetensors(
            "bge-zh: found 0 transformer encoder layers".into(),
        ));
    }

    let inter_info = st
        .tensor_info(&format!(
            "{prefix}encoder.layer.0.intermediate.dense.weight"
        ))
        .ok_or_else(|| {
            PackError::Safetensors(
                "bge-zh: missing encoder.layer.0.intermediate.dense.weight".into(),
            )
        })?;
    if inter_info.shape.len() != 2 || inter_info.shape[1] != hidden {
        return Err(PackError::Quant(
            "bge-zh: intermediate.dense.weight shape mismatch".into(),
        ));
    }
    let intermediate = inter_info.shape[0];
    let heads = infer_bert_num_heads(hidden, num_heads)?;

    let prec_code = match precision {
        BgePackPrecision::Int8 => 2usize,
        BgePackPrecision::Q4Group64 => 3usize,
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"BGE1");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, prec_code, "precision")?;
    push_u32(&mut out, vocab_size, "vocab_size")?;
    push_u16(&mut out, max_pos, "max_pos")?;
    push_u16(&mut out, hidden, "hidden")?;
    push_u16(&mut out, num_layers, "num_layers")?;
    push_u16(&mut out, heads, "num_heads")?;
    push_u16(&mut out, intermediate, "intermediate")?;
    push_u16(&mut out, 0, "reserved")?;

    push_u32(&mut out, vocab_bytes.len(), "vocab_byte_len")?;
    out.extend_from_slice(vocab_bytes);

    let word_w = st.tensor_f32(&format!("{prefix}embeddings.word_embeddings.weight"))?;
    push_bge_matrix(&mut out, &word_w, vocab_size, hidden, precision)?;

    let pos_w = st.tensor_f32(&format!("{prefix}embeddings.position_embeddings.weight"))?;
    push_f16_slice(&mut out, &pos_w);

    let type_w = st.tensor_f32(&format!("{prefix}embeddings.token_type_embeddings.weight"))?;
    if type_w.len() < hidden {
        return Err(PackError::Quant(
            "bge-zh: token_type_embeddings.weight shorter than hidden".into(),
        ));
    }
    push_f32_slice(&mut out, &type_w[..hidden]);

    let (emb_ln_w, emb_ln_b) = get_ln_pair(&st, &format!("{prefix}embeddings.LayerNorm"), hidden)?;
    push_f32_slice(&mut out, &emb_ln_w);
    push_f32_slice(&mut out, &emb_ln_b);

    for l in 0..num_layers {
        let p = format!("{prefix}encoder.layer.{l}");
        for proj in [
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
        ] {
            let w = st.tensor_f32(&format!("{p}.{proj}.weight"))?;
            let b = st.tensor_f32(&format!("{p}.{proj}.bias"))?;
            push_bge_matrix(&mut out, &w, hidden, hidden, precision)?;
            push_f32_slice(&mut out, &b);
        }
        let (aln_w, aln_b) = get_ln_pair(&st, &format!("{p}.attention.output.LayerNorm"), hidden)?;
        push_f32_slice(&mut out, &aln_w);
        push_f32_slice(&mut out, &aln_b);

        let up_w = st.tensor_f32(&format!("{p}.intermediate.dense.weight"))?;
        let up_b = st.tensor_f32(&format!("{p}.intermediate.dense.bias"))?;
        push_bge_matrix(&mut out, &up_w, intermediate, hidden, precision)?;
        push_f32_slice(&mut out, &up_b);

        let dn_w = st.tensor_f32(&format!("{p}.output.dense.weight"))?;
        let dn_b = st.tensor_f32(&format!("{p}.output.dense.bias"))?;
        push_bge_matrix(&mut out, &dn_w, hidden, intermediate, precision)?;
        push_f32_slice(&mut out, &dn_b);

        let (fln_w, fln_b) = get_ln_pair(&st, &format!("{p}.output.LayerNorm"), hidden)?;
        push_f32_slice(&mut out, &fln_w);
        push_f32_slice(&mut out, &fln_b);
    }

    Ok(out)
}

/// Packs a BERT sequence-classification cross-encoder (`ms-marco-MiniLM-L-6-v2`) Safetensors
/// archive + UTF-8 `vocab.txt` into an `RRK1` v1 Q4Group64 binary checkpoint matching
/// `models/minilm-reranker/core/src/engine.rs`.
pub fn pack_minilm_reranker(
    safetensors_bytes: &[u8],
    vocab_bytes: &[u8],
    num_heads: Option<usize>,
) -> Result<Vec<u8>, PackError> {
    let _ = core::str::from_utf8(vocab_bytes)
        .map_err(|_| PackError::Format("minilm-reranker: vocab.txt must be valid UTF-8".into()))?;
    let st = SafetensorsFile::parse(safetensors_bytes)?;
    let prefix = detect_prefix(&st, &["bert.", ""], "embeddings.word_embeddings.weight");

    let word_info = st
        .tensor_info(&format!("{prefix}embeddings.word_embeddings.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "minilm-reranker: missing embeddings.word_embeddings.weight".into(),
            )
        })?;
    if word_info.shape.len() != 2 {
        return Err(PackError::Quant(
            "minilm-reranker: word_embeddings.weight must be 2D".into(),
        ));
    }
    let vocab_size = word_info.shape[0];
    let hidden = word_info.shape[1];

    let pos_info = st
        .tensor_info(&format!("{prefix}embeddings.position_embeddings.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "minilm-reranker: missing embeddings.position_embeddings.weight".into(),
            )
        })?;
    if pos_info.shape.len() != 2 || pos_info.shape[1] != hidden {
        return Err(PackError::Quant(
            "minilm-reranker: position_embeddings.weight shape mismatch".into(),
        ));
    }
    let max_pos = pos_info.shape[0];

    let mut num_layers = 0usize;
    while st.contains(&format!(
        "{prefix}encoder.layer.{num_layers}.attention.self.query.weight"
    )) {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Err(PackError::Safetensors(
            "minilm-reranker: found 0 transformer encoder layers".into(),
        ));
    }

    let inter_info = st
        .tensor_info(&format!(
            "{prefix}encoder.layer.0.intermediate.dense.weight"
        ))
        .ok_or_else(|| {
            PackError::Safetensors(
                "minilm-reranker: missing encoder.layer.0.intermediate.dense.weight".into(),
            )
        })?;
    if inter_info.shape.len() != 2 || inter_info.shape[1] != hidden {
        return Err(PackError::Quant(
            "minilm-reranker: intermediate.dense.weight shape mismatch".into(),
        ));
    }
    let intermediate = inter_info.shape[0];
    let heads = infer_bert_num_heads(hidden, num_heads)?;

    let mut out = Vec::new();
    out.extend_from_slice(b"RRK1");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, 3, "precision")?; // Q4Group64
    push_u32(&mut out, vocab_size, "vocab_size")?;
    push_u16(&mut out, max_pos, "max_pos")?;
    push_u16(&mut out, hidden, "hidden")?;
    push_u16(&mut out, num_layers, "num_layers")?;
    push_u16(&mut out, heads, "num_heads")?;
    push_u16(&mut out, intermediate, "intermediate")?;
    push_u16(&mut out, 0, "reserved")?;

    push_u32(&mut out, vocab_bytes.len(), "vocab_byte_len")?;
    out.extend_from_slice(vocab_bytes);

    let word_w = st.tensor_f32(&format!("{prefix}embeddings.word_embeddings.weight"))?;
    push_bge_matrix(
        &mut out,
        &word_w,
        vocab_size,
        hidden,
        BgePackPrecision::Q4Group64,
    )?;

    let pos_w = st.tensor_f32(&format!("{prefix}embeddings.position_embeddings.weight"))?;
    push_f16_slice(&mut out, &pos_w);

    let type_w = st.tensor_f32(&format!("{prefix}embeddings.token_type_embeddings.weight"))?;
    if type_w.len() < 2 * hidden {
        return Err(PackError::Quant(
            "minilm-reranker: token_type_embeddings.weight must have at least 2 segment rows"
                .into(),
        ));
    }
    push_f32_slice(&mut out, &type_w[..hidden]);
    push_f32_slice(&mut out, &type_w[hidden..2 * hidden]);

    let (emb_ln_w, emb_ln_b) = get_ln_pair(&st, &format!("{prefix}embeddings.LayerNorm"), hidden)?;
    push_f32_slice(&mut out, &emb_ln_w);
    push_f32_slice(&mut out, &emb_ln_b);

    for l in 0..num_layers {
        let p = format!("{prefix}encoder.layer.{l}");
        for proj in [
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
        ] {
            let w = st.tensor_f32(&format!("{p}.{proj}.weight"))?;
            let b = st.tensor_f32(&format!("{p}.{proj}.bias"))?;
            push_bge_matrix(&mut out, &w, hidden, hidden, BgePackPrecision::Q4Group64)?;
            push_f32_slice(&mut out, &b);
        }
        let (aln_w, aln_b) = get_ln_pair(&st, &format!("{p}.attention.output.LayerNorm"), hidden)?;
        push_f32_slice(&mut out, &aln_w);
        push_f32_slice(&mut out, &aln_b);

        let up_w = st.tensor_f32(&format!("{p}.intermediate.dense.weight"))?;
        let up_b = st.tensor_f32(&format!("{p}.intermediate.dense.bias"))?;
        push_bge_matrix(
            &mut out,
            &up_w,
            intermediate,
            hidden,
            BgePackPrecision::Q4Group64,
        )?;
        push_f32_slice(&mut out, &up_b);

        let dn_w = st.tensor_f32(&format!("{p}.output.dense.weight"))?;
        let dn_b = st.tensor_f32(&format!("{p}.output.dense.bias"))?;
        push_bge_matrix(
            &mut out,
            &dn_w,
            hidden,
            intermediate,
            BgePackPrecision::Q4Group64,
        )?;
        push_f32_slice(&mut out, &dn_b);

        let (fln_w, fln_b) = get_ln_pair(&st, &format!("{p}.output.LayerNorm"), hidden)?;
        push_f32_slice(&mut out, &fln_w);
        push_f32_slice(&mut out, &fln_b);
    }

    let pooler_w = st.tensor_f32(&format!("{prefix}pooler.dense.weight"))?;
    let pooler_b = st.tensor_f32(&format!("{prefix}pooler.dense.bias"))?;
    if pooler_w.len() != hidden * hidden || pooler_b.len() != hidden {
        return Err(PackError::Quant(
            "minilm-reranker: pooler.dense shape mismatch".into(),
        ));
    }
    push_f16_slice(&mut out, &pooler_w);
    push_f32_slice(&mut out, &pooler_b);

    let cls_w = st.tensor_f32("classifier.weight")?;
    let cls_b = st.tensor_f32("classifier.bias")?;
    if cls_w.len() != hidden || cls_b.is_empty() {
        return Err(PackError::Quant(
            "minilm-reranker: classifier weight/bias shape mismatch".into(),
        ));
    }
    push_f32_slice(&mut out, &cls_w);
    out.extend_from_slice(&cls_b[0].to_le_bytes());

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::inspect_bytes;
    use crate::safetensors::write_safetensors_f32;
    use bge_zh_core::{BgePrecision, BgeZhEngine};
    use minilm_reranker_core::{MiniLmPrecision, MiniLmRerankerEngine};
    use realesrgan_core::{RealEsrganEngine, RealEsrganPrecision};

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                (((i.wrapping_mul(37) + seed.wrapping_mul(13)) % 251) as f32 / 125.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn end_to_end_realesrgan_safetensors_to_engine_upscale()
    -> Result<(), Box<dyn std::error::Error>> {
        let num_feat = 16usize;
        let num_conv = 2usize;
        let upscale = 4usize;
        let last_out_c = 3 * upscale * upscale;

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "body.0.weight".into(),
                vec![num_feat, 3, 3, 3],
                vec![0.0; num_feat * 27],
            ),
            ("body.0.bias".into(), vec![num_feat], vec![0.0; num_feat]),
            ("body.1.weight".into(), vec![num_feat], vec![0.25; num_feat]),
        ];
        for i in 0..num_conv {
            owned.push((
                format!("body.{}.weight", 2 + 2 * i),
                vec![num_feat, num_feat, 3, 3],
                det_vec(num_feat * num_feat * 9, i + 1, 0.01),
            ));
            owned.push((
                format!("body.{}.bias", 2 + 2 * i),
                vec![num_feat],
                vec![0.0; num_feat],
            ));
            owned.push((
                format!("body.{}.weight", 3 + 2 * i),
                vec![num_feat],
                vec![0.25; num_feat],
            ));
        }
        let last_idx = 2 + 2 * num_conv;
        owned.push((
            format!("body.{last_idx}.weight"),
            vec![last_out_c, num_feat, 3, 3],
            vec![0.0; last_out_c * num_feat * 9],
        ));
        owned.push((
            format!("body.{last_idx}.bias"),
            vec![last_out_c],
            vec![0.1; last_out_c],
        ));

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        let esr_bytes =
            pack_realesrgan_esr(&st_bytes, EsrganPackPrecision::Int8Group { group_size: 36 })?;
        let info = inspect_bytes(&esr_bytes)?;
        assert_eq!(info.format, "ESRG");
        assert_eq!(info.precision, "Int8Group");
        assert_eq!(
            info.fields.get("group_size").map(String::as_str),
            Some("36")
        );

        let engine = RealEsrganEngine::from_bytes(&esr_bytes)?;
        assert_eq!(engine.precision(), RealEsrganPrecision::Int8Group);
        assert_eq!(engine.upscale_factor(), 4);
        assert_eq!(engine.num_feat(), num_feat);
        assert_eq!(engine.num_conv(), num_conv);

        let rgba = vec![
            100u8, 150, 200, 255, 50, 60, 70, 255, 20, 40, 80, 255, 240, 10, 0, 255,
        ];
        let upscaled = engine.upscale_rgba(&rgba, 2, 2)?;
        assert_eq!(upscaled.len(), 8 * 8 * 4);
        // Nearest-neighbor residual + 0.1 constant bias -> ~126, ~176, ~226
        assert!((i32::from(upscaled[0]) - 126).abs() <= 1);
        assert!((i32::from(upscaled[1]) - 176).abs() <= 1);
        assert!((i32::from(upscaled[2]) - 226).abs() <= 1);
        assert_eq!(upscaled[3], 255);
        Ok(())
    }

    #[test]
    fn end_to_end_bge_zh_safetensors_to_engine_embed() -> Result<(), Box<dyn std::error::Error>> {
        let vocab_lines = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "人", "工", "智", "能"];
        let vocab_bytes = vocab_lines.join("\n").into_bytes();
        let vocab_size = vocab_lines.len();
        let max_pos = 16usize;
        let hidden = 64usize;
        let inter = 128usize;
        let num_layers = 1usize;

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "embeddings.word_embeddings.weight".into(),
                vec![vocab_size, hidden],
                det_vec(vocab_size * hidden, 1, 0.2),
            ),
            (
                "embeddings.position_embeddings.weight".into(),
                vec![max_pos, hidden],
                det_vec(max_pos * hidden, 2, 0.05),
            ),
            (
                "embeddings.token_type_embeddings.weight".into(),
                vec![2, hidden],
                vec![0.0; 2 * hidden],
            ),
            (
                "embeddings.LayerNorm.weight".into(),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                "embeddings.LayerNorm.bias".into(),
                vec![hidden],
                vec![0.0; hidden],
            ),
        ];

        for l in 0..num_layers {
            let p = format!("encoder.layer.{l}");
            for (idx, proj) in [
                "attention.self.query",
                "attention.self.key",
                "attention.self.value",
                "attention.output.dense",
            ]
            .iter()
            .enumerate()
            {
                owned.push((
                    format!("{p}.{proj}.weight"),
                    vec![hidden, hidden],
                    det_vec(hidden * hidden, 10 + idx, 0.1),
                ));
                owned.push((format!("{p}.{proj}.bias"), vec![hidden], vec![0.0; hidden]));
            }
            owned.push((
                format!("{p}.attention.output.LayerNorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            owned.push((
                format!("{p}.attention.output.LayerNorm.bias"),
                vec![hidden],
                vec![0.0; hidden],
            ));
            owned.push((
                format!("{p}.intermediate.dense.weight"),
                vec![inter, hidden],
                det_vec(inter * hidden, 20, 0.1),
            ));
            owned.push((
                format!("{p}.intermediate.dense.bias"),
                vec![inter],
                vec![0.0; inter],
            ));
            owned.push((
                format!("{p}.output.dense.weight"),
                vec![hidden, inter],
                det_vec(hidden * inter, 21, 0.1),
            ));
            owned.push((
                format!("{p}.output.dense.bias"),
                vec![hidden],
                vec![0.0; hidden],
            ));
            owned.push((
                format!("{p}.output.LayerNorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            owned.push((
                format!("{p}.output.LayerNorm.bias"),
                vec![hidden],
                vec![0.0; hidden],
            ));
        }

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        for (pack_prec, expected_prec) in [
            (BgePackPrecision::Q4Group64, BgePrecision::Q4Group64),
            (BgePackPrecision::Int8, BgePrecision::Int8),
        ] {
            let bge_bytes = pack_bge_zh(&st_bytes, &vocab_bytes, pack_prec, Some(4))?;
            let info = inspect_bytes(&bge_bytes)?;
            assert_eq!(info.format, "BGE1");
            assert_eq!(info.fields.get("hidden").map(String::as_str), Some("64"));

            let eng = BgeZhEngine::from_bytes(&bge_bytes)?;
            assert_eq!(eng.precision(), expected_prec);
            assert_eq!(eng.embedding_dim(), hidden);

            let emb = eng.embed("人工智能", 16);
            assert_eq!(emb.len(), hidden);
            let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
            let sim_self = BgeZhEngine::cosine_similarity(&emb, &emb);
            assert!((sim_self - 1.0).abs() < 1e-4);
        }
        Ok(())
    }

    #[test]
    fn end_to_end_minilm_reranker_safetensors_to_engine_score()
    -> Result<(), Box<dyn std::error::Error>> {
        let vocab_lines = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "rust", "wasm"];
        let vocab_bytes = vocab_lines.join("\n").into_bytes();
        let vocab_size = vocab_lines.len();
        let max_pos = 16usize;
        let hidden = 64usize;
        let inter = 128usize;
        let num_layers = 1usize;

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "bert.embeddings.word_embeddings.weight".into(),
                vec![vocab_size, hidden],
                det_vec(vocab_size * hidden, 1, 0.2),
            ),
            (
                "bert.embeddings.position_embeddings.weight".into(),
                vec![max_pos, hidden],
                det_vec(max_pos * hidden, 2, 0.05),
            ),
            (
                "bert.embeddings.token_type_embeddings.weight".into(),
                vec![2, hidden],
                det_vec(2 * hidden, 3, 0.1),
            ),
            (
                "bert.embeddings.LayerNorm.weight".into(),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                "bert.embeddings.LayerNorm.bias".into(),
                vec![hidden],
                vec![0.0; hidden],
            ),
        ];

        for l in 0..num_layers {
            let p = format!("bert.encoder.layer.{l}");
            for (idx, proj) in [
                "attention.self.query",
                "attention.self.key",
                "attention.self.value",
                "attention.output.dense",
            ]
            .iter()
            .enumerate()
            {
                owned.push((
                    format!("{p}.{proj}.weight"),
                    vec![hidden, hidden],
                    det_vec(hidden * hidden, 30 + idx, 0.1),
                ));
                owned.push((format!("{p}.{proj}.bias"), vec![hidden], vec![0.0; hidden]));
            }
            owned.push((
                format!("{p}.attention.output.LayerNorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            owned.push((
                format!("{p}.attention.output.LayerNorm.bias"),
                vec![hidden],
                vec![0.0; hidden],
            ));
            owned.push((
                format!("{p}.intermediate.dense.weight"),
                vec![inter, hidden],
                det_vec(inter * hidden, 40, 0.1),
            ));
            owned.push((
                format!("{p}.intermediate.dense.bias"),
                vec![inter],
                vec![0.0; inter],
            ));
            owned.push((
                format!("{p}.output.dense.weight"),
                vec![hidden, inter],
                det_vec(hidden * inter, 41, 0.1),
            ));
            owned.push((
                format!("{p}.output.dense.bias"),
                vec![hidden],
                vec![0.0; hidden],
            ));
            owned.push((
                format!("{p}.output.LayerNorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            owned.push((
                format!("{p}.output.LayerNorm.bias"),
                vec![hidden],
                vec![0.0; hidden],
            ));
        }

        owned.push((
            "bert.pooler.dense.weight".into(),
            vec![hidden, hidden],
            det_vec(hidden * hidden, 50, 0.05),
        ));
        owned.push((
            "bert.pooler.dense.bias".into(),
            vec![hidden],
            vec![0.0; hidden],
        ));
        owned.push((
            "classifier.weight".into(),
            vec![1, hidden],
            det_vec(hidden, 51, 0.2),
        ));
        owned.push(("classifier.bias".into(), vec![1], vec![0.75]));

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        let rrk_bytes = pack_minilm_reranker(&st_bytes, &vocab_bytes, Some(4))?;
        let info = inspect_bytes(&rrk_bytes)?;
        assert_eq!(info.format, "RRK1");
        assert_eq!(info.model, "minilm-reranker");

        let eng = MiniLmRerankerEngine::from_bytes(&rrk_bytes)?;
        assert_eq!(eng.precision(), MiniLmPrecision::Q4Group64);
        assert_eq!(eng.hidden_size(), hidden);
        assert_eq!(eng.num_layers(), num_layers);

        let logit = eng.score("rust", "wasm", 16);
        assert!(logit.is_finite(), "expected finite score, got {logit}");
        let prob = MiniLmRerankerEngine::sigmoid(logit);
        assert!((0.0..=1.0).contains(&prob));
        Ok(())
    }
}
