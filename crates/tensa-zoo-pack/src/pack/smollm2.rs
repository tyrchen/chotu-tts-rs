//! Pure-Rust Safetensors + `tokenizer.json` + `config.json` -> `.sllm` (`SLLM` v1 Q4Group64)
//! packer matching `models/smollm2/core/src/engine.rs` and
//! `models/smollm2/web/scripts/convert-safetensors.ts`.

use crate::error::PackError;
use crate::pack::{
    detect_prefix, json_opt_f32, json_opt_u32, json_opt_usize, json_req_usize,
    parse_hf_bpe_tokenizer, parse_json_object, push_f32, push_f32_slice, push_q4_group64, push_u16,
    push_u32, push_u32_raw, tensor_f32_checked, write_byte_bpe_table,
};
use crate::safetensors::SafetensorsFile;

/// Packs a Hugging Face Llama GQA causal LM (`SmolLM2-135M-Instruct`) Safetensors archive,
/// `tokenizer.json`, and `config.json` into an `SLLM` v1 Q4Group64 binary checkpoint matching
/// `models/smollm2/core/src/engine.rs`.
pub fn pack_smollm2(
    safetensors_bytes: &[u8],
    tokenizer_json_bytes: &[u8],
    config_json_bytes: &[u8],
) -> Result<Vec<u8>, PackError> {
    let cfg = parse_json_object(config_json_bytes, "smollm2: config.json")?;
    let vocab_size = json_req_usize(&cfg, "vocab_size", "smollm2")?;
    let max_pos = json_req_usize(&cfg, "max_position_embeddings", "smollm2")?;
    let hidden = json_req_usize(&cfg, "hidden_size", "smollm2")?;
    let num_layers = json_req_usize(&cfg, "num_hidden_layers", "smollm2")?;
    let num_heads = json_req_usize(&cfg, "num_attention_heads", "smollm2")?;
    let num_kv_heads = json_opt_usize(&cfg, "num_key_value_heads", num_heads);
    let intermediate = json_req_usize(&cfg, "intermediate_size", "smollm2")?;
    let cfg_bos = json_opt_u32(&cfg, "bos_token_id", 1);
    let cfg_eos = json_opt_u32(&cfg, "eos_token_id", 2);
    let rope_theta = json_opt_f32(&cfg, "rope_theta", 100_000.0);
    let rms_norm_eps = json_opt_f32(&cfg, "rms_norm_eps", 1e-5);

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
        return Err(PackError::Quant(
            "smollm2: invalid model hyperparameters in config.json".into(),
        ));
    }

    let head_dim = hidden / num_heads;
    if !head_dim.is_multiple_of(2) {
        return Err(PackError::Quant(format!(
            "smollm2: head_dim ({head_dim}) must be even for RoPE"
        )));
    }
    let kv_dim = num_kv_heads * head_dim;

    let tok = parse_hf_bpe_tokenizer(tokenizer_json_bytes, vocab_size, "smollm2")?;
    let eot_id = tok.piece_to_id.get("<|endoftext|>").copied().unwrap_or(0);
    let bos_id = tok
        .piece_to_id
        .get("<|im_start|>")
        .copied()
        .unwrap_or(cfg_bos);
    let eos_id = tok
        .piece_to_id
        .get("<|im_end|>")
        .copied()
        .unwrap_or(cfg_eos);

    let st = SafetensorsFile::parse(safetensors_bytes)?;
    let prefix = detect_prefix(&st, &["model.", ""], "embed_tokens.weight");

    let mut out = Vec::new();
    // Header (40 bytes)
    out.extend_from_slice(b"SLLM");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, 3, "precision")?; // Q4Group64
    push_u32(&mut out, vocab_size, "vocab_size")?;
    push_u16(&mut out, max_pos, "max_pos")?;
    push_u16(&mut out, hidden, "hidden")?;
    push_u16(&mut out, num_layers, "num_layers")?;
    push_u16(&mut out, num_heads, "num_heads")?;
    push_u16(&mut out, num_kv_heads, "num_kv_heads")?;
    push_u16(&mut out, intermediate, "intermediate")?;
    push_u32_raw(&mut out, bos_id);
    push_u32_raw(&mut out, eos_id);
    push_u32_raw(&mut out, eot_id);
    push_f32(&mut out, rope_theta);
    push_f32(&mut out, rms_norm_eps);

    // Embedded ByteBpeTokenizer table
    write_byte_bpe_table(&mut out, &tok)?;

    // Tied token embeddings / lm_head
    let emb_w = st.tensor_f32(&format!("{prefix}embed_tokens.weight"))?;
    push_q4_group64(&mut out, &emb_w, vocab_size, hidden, "smollm2")?;

    // Llama GQA transformer layers
    for l in 0..num_layers {
        let p = format!("{prefix}layers.{l}");
        let in_ln = tensor_f32_checked(
            &st,
            &format!("{p}.input_layernorm.weight"),
            hidden,
            "smollm2",
        )?;
        push_f32_slice(&mut out, &in_ln);

        let q_w = st.tensor_f32(&format!("{p}.self_attn.q_proj.weight"))?;
        push_q4_group64(&mut out, &q_w, hidden, hidden, "smollm2")?;
        let k_w = st.tensor_f32(&format!("{p}.self_attn.k_proj.weight"))?;
        push_q4_group64(&mut out, &k_w, kv_dim, hidden, "smollm2")?;
        let v_w = st.tensor_f32(&format!("{p}.self_attn.v_proj.weight"))?;
        push_q4_group64(&mut out, &v_w, kv_dim, hidden, "smollm2")?;
        let o_w = st.tensor_f32(&format!("{p}.self_attn.o_proj.weight"))?;
        push_q4_group64(&mut out, &o_w, hidden, hidden, "smollm2")?;

        let post_ln = tensor_f32_checked(
            &st,
            &format!("{p}.post_attention_layernorm.weight"),
            hidden,
            "smollm2",
        )?;
        push_f32_slice(&mut out, &post_ln);

        let gate_w = st.tensor_f32(&format!("{p}.mlp.gate_proj.weight"))?;
        push_q4_group64(&mut out, &gate_w, intermediate, hidden, "smollm2")?;
        let up_w = st.tensor_f32(&format!("{p}.mlp.up_proj.weight"))?;
        push_q4_group64(&mut out, &up_w, intermediate, hidden, "smollm2")?;
        let down_w = st.tensor_f32(&format!("{p}.mlp.down_proj.weight"))?;
        push_q4_group64(&mut out, &down_w, hidden, intermediate, "smollm2")?;
    }

    // Final RMSNorm
    let final_norm = tensor_f32_checked(&st, &format!("{prefix}norm.weight"), hidden, "smollm2")?;
    push_f32_slice(&mut out, &final_norm);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::inspect_bytes;
    use crate::pack::det_vec;
    use crate::safetensors::write_safetensors_f32;
    use smollm2_core::SmolLm2Engine;

    #[test]
    fn end_to_end_smollm2_safetensors_to_engine_forward() -> Result<(), Box<dyn std::error::Error>>
    {
        let vocab_size = 16usize;
        let max_pos = 32usize;
        let hidden = 64usize;
        let num_layers = 2usize;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let kv_dim = (hidden / num_heads) * num_kv_heads;
        let inter = 128usize;

        let config_json = format!(
            r#"{{
              "vocab_size": {vocab_size},
              "max_position_embeddings": {max_pos},
              "hidden_size": {hidden},
              "num_hidden_layers": {num_layers},
              "num_attention_heads": {num_heads},
              "num_key_value_heads": {num_kv_heads},
              "intermediate_size": {inter},
              "bos_token_id": 1,
              "eos_token_id": 2,
              "rope_theta": 100000.0,
              "rms_norm_eps": 1e-5
            }}"#
        );

        let tokenizer_json = r#"{
          "model": {
            "vocab": {
              "<|endoftext|>": 0,
              "<|im_start|>": 1,
              "<|im_end|>": 2,
              "h": 3,
              "i": 4,
              "hi": 5,
              "r": 6,
              "u": 7,
              "s": 8,
              "t": 9,
              "ru": 10,
              "st": 11,
              "rust": 12,
              "\u0120": 13,
              "a": 14,
              "b": 15
            },
            "merges": ["h i", ["r", "u"], "s t", "ru st"]
          },
          "added_tokens": [
            { "id": 0, "content": "<|endoftext|>" },
            { "id": 1, "content": "<|im_start|>" },
            { "id": 2, "content": "<|im_end|>" }
          ]
        }"#;

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![(
            "model.embed_tokens.weight".into(),
            vec![vocab_size, hidden],
            det_vec(vocab_size * hidden, 1, 0.2),
        )];
        for l in 0..num_layers {
            let p = format!("model.layers.{l}");
            owned.push((
                format!("{p}.input_layernorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            owned.push((
                format!("{p}.self_attn.q_proj.weight"),
                vec![hidden, hidden],
                det_vec(hidden * hidden, 10 + l, 0.1),
            ));
            owned.push((
                format!("{p}.self_attn.k_proj.weight"),
                vec![kv_dim, hidden],
                det_vec(kv_dim * hidden, 20 + l, 0.1),
            ));
            owned.push((
                format!("{p}.self_attn.v_proj.weight"),
                vec![kv_dim, hidden],
                det_vec(kv_dim * hidden, 30 + l, 0.1),
            ));
            owned.push((
                format!("{p}.self_attn.o_proj.weight"),
                vec![hidden, hidden],
                det_vec(hidden * hidden, 40 + l, 0.1),
            ));
            owned.push((
                format!("{p}.post_attention_layernorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            owned.push((
                format!("{p}.mlp.gate_proj.weight"),
                vec![inter, hidden],
                det_vec(inter * hidden, 50 + l, 0.1),
            ));
            owned.push((
                format!("{p}.mlp.up_proj.weight"),
                vec![inter, hidden],
                det_vec(inter * hidden, 60 + l, 0.1),
            ));
            owned.push((
                format!("{p}.mlp.down_proj.weight"),
                vec![hidden, inter],
                det_vec(hidden * inter, 70 + l, 0.1),
            ));
        }
        owned.push(("model.norm.weight".into(), vec![hidden], vec![1.0; hidden]));

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        let sllm_bytes =
            pack_smollm2(&st_bytes, tokenizer_json.as_bytes(), config_json.as_bytes())?;
        let info = inspect_bytes(&sllm_bytes)?;
        assert_eq!(info.format, "SLLM");
        assert_eq!(info.model, "smollm2");
        assert_eq!(info.precision, "Q4Group64");
        assert_eq!(
            info.fields.get("num_kv_heads").map(String::as_str),
            Some("2")
        );

        let mut engine = SmolLm2Engine::from_bytes(&sllm_bytes)?;
        assert_eq!(engine.vocab_size(), vocab_size);
        assert_eq!(engine.bos_token_id(), 1);
        assert_eq!(engine.eos_token_id(), 2);
        assert_eq!(engine.eot_token_id(), 0);

        let encoded = engine.encode("<|im_start|>hi rust");
        assert!(encoded.contains(&1));
        assert!(encoded.contains(&5));
        let logits = engine.forward_token_logits(5);
        assert_eq!(logits.len(), vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
        let next = engine.prefill_and_sample("hi rust", 0.0, 4, 0.9, 0.5);
        assert!((next as usize) < vocab_size);
        Ok(())
    }
}
