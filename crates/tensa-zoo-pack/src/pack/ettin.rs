//! Pure-Rust Safetensors + `tokenizer.json` + `config.json` -> `.ettin` (`ETIN` v1)
//! packer matching `models/ettin/core/src/engine.rs` (ModernBERT 7-layer encoder).

use crate::error::PackError;
use crate::pack::{
    detect_prefix, infer_num_heads, json_opt_f32, json_opt_u32, json_opt_usize,
    parse_hf_bpe_tokenizer, parse_json_object, push_f16_slice, push_f32, push_f32_slice,
    push_per_channel_i8_f16, push_q4_group64, push_u16, push_u32, push_u32_raw, tensor_f32_checked,
    write_byte_bpe_table,
};
use crate::safetensors::SafetensorsFile;

const MATRIX_TAG_INT8: u8 = 2;
const MATRIX_TAG_Q4_GROUP64: u8 = 3;

/// Precision mode for [`pack_ettin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EttinPackPrecision {
    /// Symmetric per-channel INT8 with FP16 scales for all matrices (`header_prec = 2`).
    Int8,
    /// Group-64 signed 4-bit nibbles for all matrices (`header_prec = 3`).
    #[default]
    Q4Group64,
    /// Group-64 Q4 for token embeddings and per-channel INT8 for encoder & head projections
    /// (`header_prec = 4`).
    Q4Hybrid,
}

fn push_tagged_matrix(
    out: &mut Vec<u8>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    use_i8: bool,
) -> Result<(), PackError> {
    if use_i8 {
        out.push(MATRIX_TAG_INT8);
        push_per_channel_i8_f16(out, weights, rows, cols, "ettin")
    } else {
        out.push(MATRIX_TAG_Q4_GROUP64);
        push_q4_group64(out, weights, rows, cols, "ettin")
    }
}

/// Packs a Hugging Face ModernBERT (`jhu-clsp/ettin-encoder-17m`) Safetensors archive,
/// `tokenizer.json`, and `config.json` into an `ETIN` v1 binary checkpoint matching
/// `models/ettin/core/src/engine.rs`.
pub fn pack_ettin(
    safetensors_bytes: &[u8],
    tokenizer_json_bytes: &[u8],
    config_json_bytes: &[u8],
    precision: EttinPackPrecision,
) -> Result<Vec<u8>, PackError> {
    let cfg = parse_json_object(config_json_bytes, "ettin: config.json")?;
    let st = SafetensorsFile::parse(safetensors_bytes)?;
    let prefix = detect_prefix(&st, &["model.", ""], "embeddings.tok_embeddings.weight");

    let emb_info = st
        .tensor_info(&format!("{prefix}embeddings.tok_embeddings.weight"))
        .ok_or_else(|| {
            PackError::Safetensors("ettin: missing embeddings.tok_embeddings.weight".into())
        })?;
    if emb_info.shape.len() != 2 {
        return Err(PackError::Quant(
            "ettin: embeddings.tok_embeddings.weight must be 2D".into(),
        ));
    }

    let vocab_size = json_opt_usize(&cfg, "vocab_size", emb_info.shape[0]);
    let hidden = json_opt_usize(&cfg, "hidden_size", emb_info.shape[1]);
    let max_pos = json_opt_usize(&cfg, "max_position_embeddings", 8192);

    let mut detected_layers = 0usize;
    while st.contains(&format!("{prefix}layers.{detected_layers}.attn.Wo.weight")) {
        detected_layers += 1;
    }
    let num_layers = json_opt_usize(&cfg, "num_hidden_layers", detected_layers);
    if num_layers == 0 {
        return Err(PackError::Safetensors(
            "ettin: found 0 ModernBERT encoder layers".into(),
        ));
    }

    let wo0_info = st
        .tensor_info(&format!("{prefix}layers.0.mlp.Wo.weight"))
        .ok_or_else(|| PackError::Safetensors("ettin: missing layers.0.mlp.Wo.weight".into()))?;
    if wo0_info.shape.len() != 2 || wo0_info.shape[0] != hidden {
        return Err(PackError::Quant(
            "ettin: layers.0.mlp.Wo.weight shape mismatch".into(),
        ));
    }
    let intermediate = json_opt_usize(&cfg, "intermediate_size", wo0_info.shape[1]);
    let num_heads = json_opt_usize(&cfg, "num_attention_heads", infer_num_heads(hidden, 64));
    let global_attn_every_n = json_opt_usize(&cfg, "global_attn_every_n_layers", 3);
    let local_attention = json_opt_usize(&cfg, "local_attention", 128);
    let global_rope_theta = json_opt_f32(&cfg, "global_rope_theta", 160_000.0);
    let local_rope_theta = json_opt_f32(&cfg, "local_rope_theta", global_rope_theta);
    let norm_eps = json_opt_f32(&cfg, "norm_eps", 1e-5);

    if vocab_size == 0
        || max_pos == 0
        || hidden == 0
        || num_heads == 0
        || !hidden.is_multiple_of(num_heads)
        || intermediate == 0
    {
        return Err(PackError::Quant("ettin: invalid model dimensions".into()));
    }

    let tok = parse_hf_bpe_tokenizer(tokenizer_json_bytes, vocab_size, "ettin")?;
    let default_cls = tok.piece_to_id.get("[CLS]").copied().unwrap_or(50_281);
    let default_sep = tok.piece_to_id.get("[SEP]").copied().unwrap_or(50_282);
    let default_pad = tok.piece_to_id.get("[PAD]").copied().unwrap_or(50_283);
    let default_mask = tok.piece_to_id.get("[MASK]").copied().unwrap_or(50_284);

    let cls_id = json_opt_u32(&cfg, "cls_token_id", default_cls);
    let sep_id = json_opt_u32(&cfg, "sep_token_id", default_sep);
    let mask_id = json_opt_u32(&cfg, "mask_token_id", default_mask);
    let pad_id = json_opt_u32(&cfg, "pad_token_id", default_pad);

    let (header_prec, emb_i8, proj_i8) = match precision {
        EttinPackPrecision::Int8 => (2usize, true, true),
        EttinPackPrecision::Q4Group64 => (3usize, false, false),
        EttinPackPrecision::Q4Hybrid => (4usize, false, true),
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"ETIN");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, header_prec, "precision")?;
    push_u32(&mut out, vocab_size, "vocab_size")?;
    push_u16(&mut out, max_pos, "max_pos")?;
    push_u16(&mut out, hidden, "hidden_size")?;
    push_u16(&mut out, num_layers, "num_layers")?;
    push_u16(&mut out, num_heads, "num_heads")?;
    push_u16(&mut out, intermediate, "intermediate_size")?;
    push_u16(&mut out, global_attn_every_n, "global_attn_every_n")?;
    push_u16(&mut out, local_attention, "local_attention")?;
    push_u32_raw(&mut out, cls_id);
    push_u32_raw(&mut out, sep_id);
    push_u32_raw(&mut out, mask_id);
    push_u32_raw(&mut out, pad_id);
    push_f32(&mut out, global_rope_theta);
    push_f32(&mut out, local_rope_theta);
    push_f32(&mut out, norm_eps);

    // Embedded ByteBpeTokenizer table
    write_byte_bpe_table(&mut out, &tok)?;

    // Token embeddings + embedding LayerNorm
    let emb_w = st.tensor_f32(&format!("{prefix}embeddings.tok_embeddings.weight"))?;
    push_tagged_matrix(&mut out, &emb_w, vocab_size, hidden, emb_i8)?;
    let emb_norm = tensor_f32_checked(
        &st,
        &format!("{prefix}embeddings.norm.weight"),
        hidden,
        "ettin",
    )?;
    push_f32_slice(&mut out, &emb_norm);

    // ModernBERT encoder layers
    for l in 0..num_layers {
        let p = format!("{prefix}layers.{l}");
        let attn_norm_key = format!("{p}.attn_norm.weight");
        if st.contains(&attn_norm_key) {
            let attn_norm = tensor_f32_checked(&st, &attn_norm_key, hidden, "ettin")?;
            out.push(1);
            push_f32_slice(&mut out, &attn_norm);
        } else {
            out.push(0);
        }

        // Fused Wqkv ([3*hidden, hidden]) or separate q/k/v projections
        let wqkv_key = format!("{p}.attn.Wqkv.weight");
        if st.contains(&wqkv_key) {
            let wqkv = tensor_f32_checked(&st, &wqkv_key, 3 * hidden * hidden, "ettin")?;
            let block = hidden * hidden;
            push_tagged_matrix(&mut out, &wqkv[..block], hidden, hidden, proj_i8)?;
            push_tagged_matrix(&mut out, &wqkv[block..2 * block], hidden, hidden, proj_i8)?;
            push_tagged_matrix(&mut out, &wqkv[2 * block..], hidden, hidden, proj_i8)?;
        } else {
            for proj in ["q_proj", "k_proj", "v_proj"] {
                let w = st.tensor_f32(&format!("{p}.attn.{proj}.weight"))?;
                push_tagged_matrix(&mut out, &w, hidden, hidden, proj_i8)?;
            }
        }

        let o_w = st.tensor_f32(&format!("{p}.attn.Wo.weight"))?;
        push_tagged_matrix(&mut out, &o_w, hidden, hidden, proj_i8)?;

        let mlp_norm = tensor_f32_checked(&st, &format!("{p}.mlp_norm.weight"), hidden, "ettin")?;
        push_f32_slice(&mut out, &mlp_norm);

        // Fused GeGLU Wi ([2*intermediate, hidden]) or separate gate/up
        let wi_key = format!("{p}.mlp.Wi.weight");
        if st.contains(&wi_key) {
            let wi = tensor_f32_checked(&st, &wi_key, 2 * intermediate * hidden, "ettin")?;
            let half = intermediate * hidden;
            push_tagged_matrix(&mut out, &wi[..half], intermediate, hidden, proj_i8)?;
            push_tagged_matrix(&mut out, &wi[half..], intermediate, hidden, proj_i8)?;
        } else {
            let gate_w = st.tensor_f32(&format!("{p}.mlp.gate.weight"))?;
            let up_w = st.tensor_f32(&format!("{p}.mlp.up.weight"))?;
            push_tagged_matrix(&mut out, &gate_w, intermediate, hidden, proj_i8)?;
            push_tagged_matrix(&mut out, &up_w, intermediate, hidden, proj_i8)?;
        }

        let wo_w = st.tensor_f32(&format!("{p}.mlp.Wo.weight"))?;
        push_tagged_matrix(&mut out, &wo_w, hidden, intermediate, proj_i8)?;
    }

    // Final norm + MLM prediction head + decoder bias
    let final_norm =
        tensor_f32_checked(&st, &format!("{prefix}final_norm.weight"), hidden, "ettin")?;
    push_f32_slice(&mut out, &final_norm);

    let head_dense_key = if st.contains("head.dense.weight") {
        "head.dense.weight".to_owned()
    } else {
        format!("{prefix}head.dense.weight")
    };
    let head_dense = st.tensor_f32(&head_dense_key)?;
    push_tagged_matrix(&mut out, &head_dense, hidden, hidden, proj_i8)?;

    let head_norm_key = if st.contains("head.norm.weight") {
        "head.norm.weight".to_owned()
    } else {
        format!("{prefix}head.norm.weight")
    };
    let head_norm = tensor_f32_checked(&st, &head_norm_key, hidden, "ettin")?;
    push_f32_slice(&mut out, &head_norm);

    let decoder_bias = if st.contains("decoder.bias") {
        tensor_f32_checked(&st, "decoder.bias", vocab_size, "ettin")?
    } else {
        vec![0.0f32; vocab_size]
    };
    push_f16_slice(&mut out, &decoder_bias);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::inspect_bytes;
    use crate::pack::det_vec;
    use crate::safetensors::write_safetensors_f32;
    use ettin_core::EttinEngine;

    #[test]
    fn end_to_end_ettin_safetensors_to_engine_embed_and_fill_mask()
    -> Result<(), Box<dyn std::error::Error>> {
        let vocab_size = 16usize;
        let max_pos = 64usize;
        let hidden = 64usize;
        let num_layers = 2usize;
        let num_heads = 2usize;
        let inter = 128usize;

        let config_json = format!(
            r#"{{
              "vocab_size": {vocab_size},
              "max_position_embeddings": {max_pos},
              "hidden_size": {hidden},
              "num_hidden_layers": {num_layers},
              "num_attention_heads": {num_heads},
              "intermediate_size": {inter},
              "global_attn_every_n_layers": 3,
              "local_attention": 16,
              "cls_token_id": 1,
              "sep_token_id": 2,
              "pad_token_id": 0,
              "mask_token_id": 3,
              "global_rope_theta": 160000.0,
              "local_rope_theta": 10000.0,
              "norm_eps": 1e-5
            }}"#
        );

        let tokenizer_json = r#"{
          "model": {
            "vocab": {
              "[PAD]": 0,
              "[CLS]": 1,
              "[SEP]": 2,
              "[MASK]": 3,
              "r": 4,
              "u": 5,
              "s": 6,
              "t": 7,
              "ru": 8,
              "st": 9,
              "rust": 10,
              "\u0120": 11,
              "i": 12,
              "is": 13,
              "\u0120is": 14,
              ".": 15
            },
            "merges": ["r u", "s t", "ru st", "i s", "\u0120 is"]
          }
        }"#;

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "model.embeddings.tok_embeddings.weight".into(),
                vec![vocab_size, hidden],
                det_vec(vocab_size * hidden, 1, 0.2),
            ),
            (
                "model.embeddings.norm.weight".into(),
                vec![hidden],
                vec![1.0; hidden],
            ),
        ];

        for l in 0..num_layers {
            let p = format!("model.layers.{l}");
            // Layer 0 intentionally omits attn_norm (ModernBERT convention)
            if l > 0 {
                owned.push((
                    format!("{p}.attn_norm.weight"),
                    vec![hidden],
                    vec![1.0; hidden],
                ));
            }
            owned.push((
                format!("{p}.attn.Wqkv.weight"),
                vec![3 * hidden, hidden],
                det_vec(3 * hidden * hidden, 10 + l, 0.1),
            ));
            owned.push((
                format!("{p}.attn.Wo.weight"),
                vec![hidden, hidden],
                det_vec(hidden * hidden, 20 + l, 0.1),
            ));
            owned.push((
                format!("{p}.mlp_norm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            owned.push((
                format!("{p}.mlp.Wi.weight"),
                vec![2 * inter, hidden],
                det_vec(2 * inter * hidden, 30 + l, 0.1),
            ));
            owned.push((
                format!("{p}.mlp.Wo.weight"),
                vec![hidden, inter],
                det_vec(hidden * inter, 40 + l, 0.1),
            ));
        }

        owned.push((
            "model.final_norm.weight".into(),
            vec![hidden],
            vec![1.0; hidden],
        ));
        owned.push((
            "head.dense.weight".into(),
            vec![hidden, hidden],
            det_vec(hidden * hidden, 50, 0.1),
        ));
        owned.push(("head.norm.weight".into(), vec![hidden], vec![1.0; hidden]));
        owned.push((
            "decoder.bias".into(),
            vec![vocab_size],
            vec![0.0; vocab_size],
        ));

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        for (prec, expected_label) in [
            (EttinPackPrecision::Q4Group64, "Q4Group64"),
            (EttinPackPrecision::Int8, "INT8"),
            (EttinPackPrecision::Q4Hybrid, "Q4Hybrid"),
        ] {
            let blob = pack_ettin(
                &st_bytes,
                tokenizer_json.as_bytes(),
                config_json.as_bytes(),
                prec,
            )?;
            let info = inspect_bytes(&blob)?;
            assert_eq!(info.format, "ETIN");
            assert_eq!(info.model, "ettin");
            assert_eq!(info.precision, expected_label);

            let eng = EttinEngine::from_bytes(&blob)?;
            assert_eq!(eng.hidden_size(), hidden);
            assert_eq!(eng.vocab_size(), vocab_size);
            assert_eq!(eng.num_layers(), num_layers);

            let emb = eng.embed("rust is.", 32);
            assert_eq!(emb.len(), hidden);
            let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

            let preds = eng.fill_mask("rust is [MASK].", 3);
            assert_eq!(preds.len(), 3);
            assert!(preds.iter().all(|p| p.score.is_finite() && p.score >= 0.0));
        }
        Ok(())
    }
}
