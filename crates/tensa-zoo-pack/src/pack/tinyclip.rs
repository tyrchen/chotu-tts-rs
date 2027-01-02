//! Pure-Rust Safetensors + `tokenizer.json` -> `.tclip` (`TCLP` v1) packer matching
//! `models/tinyclip/core/src/engine.rs` (`wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`).

use crate::error::PackError;
use crate::pack::{
    detect_prefix, get_ln_pair, infer_num_heads, parse_hf_bpe_tokenizer, push_f16_slice, push_f32,
    push_f32_slice, push_per_channel_i8_f16, push_q4_group64, push_u16, push_u32,
    tensor_f32_checked, write_byte_bpe_table,
};
use crate::safetensors::SafetensorsFile;

/// Quantization layout for [`pack_tinyclip`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TinyClipPackPrecision {
    /// Group-64 signed 4-bit nibbles for all vision & text Transformer linear matrices and
    /// text token embeddings (`prec = 3`).
    #[default]
    Q4Group64,
    /// Group-64 Q4 for text encoder, token embeddings, and vision Q/K/V/O attention +
    /// per-channel INT8 (`f16` scales) for vision MLP (`fc1`/`fc2`) (`prec = 4`).
    Q4Hybrid,
}

/// Feed-forward activation stored in the `TCLP` v1 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TinyClipActivation {
    /// Exact GELU (`0`, used by TinyCLIP).
    #[default]
    Gelu,
    /// OpenAI CLIP QuickGELU (`1`, `x * sigmoid(1.702 * x)`).
    QuickGelu,
}

fn push_clip_encoder_layers(
    out: &mut Vec<u8>,
    st: &SafetensorsFile<'_>,
    base_prefix: &str,
    num_layers: usize,
    hidden: usize,
    inter: usize,
    mlp_i8: bool,
) -> Result<(), PackError> {
    for l in 0..num_layers {
        let p = format!("{base_prefix}encoder.layers.{l}");
        let (ln1_w, ln1_b) = get_ln_pair(st, &format!("{p}.layer_norm1"), hidden)?;
        push_f32_slice(out, &ln1_w);
        push_f32_slice(out, &ln1_b);

        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            let w = st.tensor_f32(&format!("{p}.self_attn.{proj}.weight"))?;
            let b = tensor_f32_checked(
                st,
                &format!("{p}.self_attn.{proj}.bias"),
                hidden,
                "tinyclip",
            )?;
            push_q4_group64(out, &w, hidden, hidden, "tinyclip")?;
            push_f32_slice(out, &b);
        }

        let (ln2_w, ln2_b) = get_ln_pair(st, &format!("{p}.layer_norm2"), hidden)?;
        push_f32_slice(out, &ln2_w);
        push_f32_slice(out, &ln2_b);

        let fc1_w = st.tensor_f32(&format!("{p}.mlp.fc1.weight"))?;
        let fc1_b = tensor_f32_checked(st, &format!("{p}.mlp.fc1.bias"), inter, "tinyclip")?;
        if mlp_i8 {
            push_per_channel_i8_f16(out, &fc1_w, inter, hidden, "tinyclip")?;
        } else {
            push_q4_group64(out, &fc1_w, inter, hidden, "tinyclip")?;
        }
        push_f32_slice(out, &fc1_b);

        let fc2_w = st.tensor_f32(&format!("{p}.mlp.fc2.weight"))?;
        let fc2_b = tensor_f32_checked(st, &format!("{p}.mlp.fc2.bias"), hidden, "tinyclip")?;
        if mlp_i8 {
            push_per_channel_i8_f16(out, &fc2_w, hidden, inter, "tinyclip")?;
        } else {
            push_q4_group64(out, &fc2_w, hidden, inter, "tinyclip")?;
        }
        push_f32_slice(out, &fc2_b);
    }
    Ok(())
}

/// Packs a Hugging Face `CLIPModel` (`TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`) Safetensors archive
/// and `tokenizer.json` into a `.tclip` (`TCLP` v1) binary checkpoint matching
/// `models/tinyclip/core/src/engine.rs`.
///
/// Architecture dimensions (`vocab_size`, `context_len`, `image_size`, `patch_size`, vision &
/// text widths/depths/MLPs, `projection_dim`, `logit_scale`) are inferred directly from the
/// Safetensors tensor shapes.
pub fn pack_tinyclip(
    safetensors_bytes: &[u8],
    tokenizer_json_bytes: &[u8],
    precision: TinyClipPackPrecision,
    activation: TinyClipActivation,
) -> Result<Vec<u8>, PackError> {
    let st = SafetensorsFile::parse(safetensors_bytes)?;
    let prefix = detect_prefix(
        &st,
        &["", "clip."],
        "vision_model.embeddings.class_embedding",
    );
    let vis_p = format!("{prefix}vision_model.");
    let txt_p = format!("{prefix}text_model.");

    // Infer vision dimensions
    let cls_info = st
        .tensor_info(&format!("{vis_p}embeddings.class_embedding"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "tinyclip: missing vision_model.embeddings.class_embedding".into(),
            )
        })?;
    let vision_hidden = cls_info.numel();

    let vpos_info = st
        .tensor_info(&format!("{vis_p}embeddings.position_embedding.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "tinyclip: missing vision_model.embeddings.position_embedding.weight".into(),
            )
        })?;
    if vpos_info.shape.len() != 2 || vpos_info.shape[1] != vision_hidden || vpos_info.shape[0] < 2 {
        return Err(PackError::Quant(
            "tinyclip: vision position_embedding.weight shape mismatch".into(),
        ));
    }
    let vis_tokens = vpos_info.shape[0];
    let n_patches = vis_tokens - 1;
    let grid = (n_patches as f64).sqrt().round() as usize;
    if grid == 0 || grid * grid != n_patches {
        return Err(PackError::Quant(format!(
            "tinyclip: vision patch count {n_patches} is not a perfect square"
        )));
    }

    let patch_info = st
        .tensor_info(&format!("{vis_p}embeddings.patch_embedding.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "tinyclip: missing vision_model.embeddings.patch_embedding.weight".into(),
            )
        })?;
    if patch_info.shape.len() != 4
        || patch_info.shape[0] != vision_hidden
        || patch_info.shape[1] != 3
        || patch_info.shape[2] != patch_info.shape[3]
    {
        return Err(PackError::Quant(format!(
            "tinyclip: patch_embedding.weight shape mismatch {:?}",
            patch_info.shape
        )));
    }
    let patch_size = patch_info.shape[2];
    let image_size = grid
        .checked_mul(patch_size)
        .ok_or_else(|| PackError::Quant("tinyclip: image_size overflow".into()))?;

    let mut vision_layers = 0usize;
    while st.contains(&format!(
        "{vis_p}encoder.layers.{vision_layers}.self_attn.q_proj.weight"
    )) {
        vision_layers += 1;
    }
    if vision_layers == 0 {
        return Err(PackError::Safetensors(
            "tinyclip: found 0 vision encoder layers".into(),
        ));
    }
    let vfc1_info = st
        .tensor_info(&format!("{vis_p}encoder.layers.0.mlp.fc1.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "tinyclip: missing vision encoder.layers.0.mlp.fc1.weight".into(),
            )
        })?;
    if vfc1_info.shape.len() != 2 || vfc1_info.shape[1] != vision_hidden {
        return Err(PackError::Quant(
            "tinyclip: vision mlp.fc1.weight shape mismatch".into(),
        ));
    }
    let vision_inter = vfc1_info.shape[0];
    let vision_heads = infer_num_heads(vision_hidden, 64);

    let vproj_info = st
        .tensor_info(&format!("{prefix}visual_projection.weight"))
        .ok_or_else(|| {
            PackError::Safetensors("tinyclip: missing visual_projection.weight".into())
        })?;
    if vproj_info.shape.len() != 2 || vproj_info.shape[1] != vision_hidden {
        return Err(PackError::Quant(
            "tinyclip: visual_projection.weight shape mismatch".into(),
        ));
    }
    let projection_dim = vproj_info.shape[0];

    // Infer text dimensions
    let tok_emb_info = st
        .tensor_info(&format!("{txt_p}embeddings.token_embedding.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "tinyclip: missing text_model.embeddings.token_embedding.weight".into(),
            )
        })?;
    if tok_emb_info.shape.len() != 2 {
        return Err(PackError::Quant(
            "tinyclip: text token_embedding.weight must be 2D".into(),
        ));
    }
    let vocab_size = tok_emb_info.shape[0];
    let text_hidden = tok_emb_info.shape[1];

    let tpos_info = st
        .tensor_info(&format!("{txt_p}embeddings.position_embedding.weight"))
        .ok_or_else(|| {
            PackError::Safetensors(
                "tinyclip: missing text_model.embeddings.position_embedding.weight".into(),
            )
        })?;
    if tpos_info.shape.len() != 2 || tpos_info.shape[1] != text_hidden || tpos_info.shape[0] < 2 {
        return Err(PackError::Quant(
            "tinyclip: text position_embedding.weight shape mismatch".into(),
        ));
    }
    let context_len = tpos_info.shape[0];

    let mut text_layers = 0usize;
    while st.contains(&format!(
        "{txt_p}encoder.layers.{text_layers}.self_attn.q_proj.weight"
    )) {
        text_layers += 1;
    }
    if text_layers == 0 {
        return Err(PackError::Safetensors(
            "tinyclip: found 0 text encoder layers".into(),
        ));
    }
    let tfc1_info = st
        .tensor_info(&format!("{txt_p}encoder.layers.0.mlp.fc1.weight"))
        .ok_or_else(|| {
            PackError::Safetensors("tinyclip: missing text encoder.layers.0.mlp.fc1.weight".into())
        })?;
    if tfc1_info.shape.len() != 2 || tfc1_info.shape[1] != text_hidden {
        return Err(PackError::Quant(
            "tinyclip: text mlp.fc1.weight shape mismatch".into(),
        ));
    }
    let text_inter = tfc1_info.shape[0];
    let text_heads = infer_num_heads(text_hidden, 64);

    let logit_scale_vals = st.tensor_f32(&format!("{prefix}logit_scale"))?;
    let logit_scale = logit_scale_vals
        .first()
        .copied()
        .ok_or_else(|| PackError::Quant("tinyclip: logit_scale tensor is empty".into()))?;

    let tok = parse_hf_bpe_tokenizer(tokenizer_json_bytes, vocab_size, "tinyclip")?;

    let (prec_code, vis_mlp_i8) = match precision {
        TinyClipPackPrecision::Q4Group64 => (3usize, false),
        TinyClipPackPrecision::Q4Hybrid => (4usize, true),
    };
    let act_code = match activation {
        TinyClipActivation::Gelu => 0usize,
        TinyClipActivation::QuickGelu => 1usize,
    };

    let mut out = Vec::new();
    // Header
    out.extend_from_slice(b"TCLP");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, prec_code, "precision")?;
    push_u32(&mut out, vocab_size, "vocab_size")?;
    push_u16(&mut out, context_len, "context_len")?;
    push_u16(&mut out, image_size, "image_size")?;
    push_u16(&mut out, patch_size, "patch_size")?;
    push_u16(&mut out, vision_hidden, "vision_hidden")?;
    push_u16(&mut out, vision_layers, "vision_layers")?;
    push_u16(&mut out, vision_heads, "vision_heads")?;
    push_u16(&mut out, vision_inter, "vision_inter")?;
    push_u16(&mut out, text_hidden, "text_hidden")?;
    push_u16(&mut out, text_layers, "text_layers")?;
    push_u16(&mut out, text_heads, "text_heads")?;
    push_u16(&mut out, text_inter, "text_inter")?;
    push_u16(&mut out, projection_dim, "projection_dim")?;
    push_u16(&mut out, act_code, "activation")?;
    push_f32(&mut out, logit_scale);

    // Embedded CLIP BPE tokenizer table
    write_byte_bpe_table(&mut out, &tok)?;

    // Vision encoder weights
    let cls_emb = tensor_f32_checked(
        &st,
        &format!("{vis_p}embeddings.class_embedding"),
        vision_hidden,
        "tinyclip",
    )?;
    push_f32_slice(&mut out, &cls_emb);

    let vpos_emb = tensor_f32_checked(
        &st,
        &format!("{vis_p}embeddings.position_embedding.weight"),
        vis_tokens * vision_hidden,
        "tinyclip",
    )?;
    push_f16_slice(&mut out, &vpos_emb);

    let patch_w = tensor_f32_checked(
        &st,
        &format!("{vis_p}embeddings.patch_embedding.weight"),
        vision_hidden * 3 * patch_size * patch_size,
        "tinyclip",
    )?;
    push_f16_slice(&mut out, &patch_w);

    // Hugging Face CLIP uses `pre_layrnorm` (sic); accept both spellings.
    let pre_ln_base = if st.contains(&format!("{vis_p}pre_layrnorm.weight")) {
        format!("{vis_p}pre_layrnorm")
    } else {
        format!("{vis_p}pre_layernorm")
    };
    let (pre_ln_w, pre_ln_b) = get_ln_pair(&st, &pre_ln_base, vision_hidden)?;
    push_f32_slice(&mut out, &pre_ln_w);
    push_f32_slice(&mut out, &pre_ln_b);

    push_clip_encoder_layers(
        &mut out,
        &st,
        &vis_p,
        vision_layers,
        vision_hidden,
        vision_inter,
        vis_mlp_i8,
    )?;

    let (post_ln_w, post_ln_b) =
        get_ln_pair(&st, &format!("{vis_p}post_layernorm"), vision_hidden)?;
    push_f32_slice(&mut out, &post_ln_w);
    push_f32_slice(&mut out, &post_ln_b);

    let vproj_w = tensor_f32_checked(
        &st,
        &format!("{prefix}visual_projection.weight"),
        projection_dim * vision_hidden,
        "tinyclip",
    )?;
    push_f16_slice(&mut out, &vproj_w);

    // Text encoder weights
    let tok_emb = st.tensor_f32(&format!("{txt_p}embeddings.token_embedding.weight"))?;
    push_q4_group64(&mut out, &tok_emb, vocab_size, text_hidden, "tinyclip")?;

    let tpos_emb = tensor_f32_checked(
        &st,
        &format!("{txt_p}embeddings.position_embedding.weight"),
        context_len * text_hidden,
        "tinyclip",
    )?;
    push_f16_slice(&mut out, &tpos_emb);

    push_clip_encoder_layers(
        &mut out,
        &st,
        &txt_p,
        text_layers,
        text_hidden,
        text_inter,
        false,
    )?;

    let (tln_w, tln_b) = get_ln_pair(&st, &format!("{txt_p}final_layer_norm"), text_hidden)?;
    push_f32_slice(&mut out, &tln_w);
    push_f32_slice(&mut out, &tln_b);

    let tproj_w = tensor_f32_checked(
        &st,
        &format!("{prefix}text_projection.weight"),
        projection_dim * text_hidden,
        "tinyclip",
    )?;
    push_f16_slice(&mut out, &tproj_w);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::inspect_bytes;
    use crate::pack::det_vec;
    use crate::safetensors::write_safetensors_f32;
    use tinyclip_core::{ClipPrecision, TinyClipEngine};

    #[test]
    fn end_to_end_tinyclip_safetensors_to_engine_vision_and_text()
    -> Result<(), Box<dyn std::error::Error>> {
        let vocab_size = 16usize;
        let context_len = 8usize;
        let patch_size = 4usize;
        let grid = 2usize;
        let image_size = grid * patch_size; // 8x8
        let vis_tokens = 1 + grid * grid;
        let vis_d = 64usize;
        let vis_inter = 128usize;
        let vis_layers = 1usize;
        let txt_d = 64usize;
        let txt_inter = 128usize;
        let txt_layers = 1usize;
        let proj_dim = 32usize;

        let tokenizer_json = r#"{
          "model": {
            "vocab": {
              "a": 0,
              "p": 1,
              "l": 2,
              "e</w>": 3,
              "ap": 4,
              "c": 5,
              "t</w>": 6,
              "ca": 7,
              "cat</w>": 8,
              "d": 9,
              "o": 10,
              "g</w>": 11,
              "do": 12,
              "dog</w>": 13,
              "<|startoftext|>": 14,
              "<|endoftext|>": 15
            },
            "merges": ["c a", "ca t</w>", "d o", "do g</w>"]
          }
        }"#;

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("logit_scale".into(), vec![1], vec![3.912_023]),
            (
                "vision_model.embeddings.class_embedding".into(),
                vec![vis_d],
                det_vec(vis_d, 1, 0.2),
            ),
            (
                "vision_model.embeddings.position_embedding.weight".into(),
                vec![vis_tokens, vis_d],
                det_vec(vis_tokens * vis_d, 2, 0.05),
            ),
            (
                "vision_model.embeddings.patch_embedding.weight".into(),
                vec![vis_d, 3, patch_size, patch_size],
                det_vec(vis_d * 3 * patch_size * patch_size, 3, 0.1),
            ),
            (
                "vision_model.pre_layrnorm.weight".into(),
                vec![vis_d],
                vec![1.0; vis_d],
            ),
            (
                "vision_model.pre_layrnorm.bias".into(),
                vec![vis_d],
                vec![0.0; vis_d],
            ),
            (
                "vision_model.post_layernorm.weight".into(),
                vec![vis_d],
                vec![1.0; vis_d],
            ),
            (
                "vision_model.post_layernorm.bias".into(),
                vec![vis_d],
                vec![0.0; vis_d],
            ),
            (
                "visual_projection.weight".into(),
                vec![proj_dim, vis_d],
                det_vec(proj_dim * vis_d, 4, 0.15),
            ),
            (
                "text_model.embeddings.token_embedding.weight".into(),
                vec![vocab_size, txt_d],
                det_vec(vocab_size * txt_d, 5, 0.2),
            ),
            (
                "text_model.embeddings.position_embedding.weight".into(),
                vec![context_len, txt_d],
                det_vec(context_len * txt_d, 6, 0.05),
            ),
            (
                "text_model.final_layer_norm.weight".into(),
                vec![txt_d],
                vec![1.0; txt_d],
            ),
            (
                "text_model.final_layer_norm.bias".into(),
                vec![txt_d],
                vec![0.0; txt_d],
            ),
            (
                "text_projection.weight".into(),
                vec![proj_dim, txt_d],
                det_vec(proj_dim * txt_d, 7, 0.15),
            ),
        ];

        for (prefix, layers, d, inter, seed_base) in [
            ("vision_model", vis_layers, vis_d, vis_inter, 100usize),
            ("text_model", txt_layers, txt_d, txt_inter, 200usize),
        ] {
            for l in 0..layers {
                let p = format!("{prefix}.encoder.layers.{l}");
                owned.push((format!("{p}.layer_norm1.weight"), vec![d], vec![1.0; d]));
                owned.push((format!("{p}.layer_norm1.bias"), vec![d], vec![0.0; d]));
                for (idx, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
                    .iter()
                    .enumerate()
                {
                    owned.push((
                        format!("{p}.self_attn.{proj}.weight"),
                        vec![d, d],
                        det_vec(d * d, seed_base + idx, 0.1),
                    ));
                    owned.push((format!("{p}.self_attn.{proj}.bias"), vec![d], vec![0.0; d]));
                }
                owned.push((format!("{p}.layer_norm2.weight"), vec![d], vec![1.0; d]));
                owned.push((format!("{p}.layer_norm2.bias"), vec![d], vec![0.0; d]));
                owned.push((
                    format!("{p}.mlp.fc1.weight"),
                    vec![inter, d],
                    det_vec(inter * d, seed_base + 10, 0.1),
                ));
                owned.push((format!("{p}.mlp.fc1.bias"), vec![inter], vec![0.0; inter]));
                owned.push((
                    format!("{p}.mlp.fc2.weight"),
                    vec![d, inter],
                    det_vec(d * inter, seed_base + 11, 0.1),
                ));
                owned.push((format!("{p}.mlp.fc2.bias"), vec![d], vec![0.0; d]));
            }
        }

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        let rgba = vec![180u8; image_size * image_size * 4];
        for (pack_prec, engine_prec, label) in [
            (
                TinyClipPackPrecision::Q4Group64,
                ClipPrecision::Q4Group64,
                "Q4Group64",
            ),
            (
                TinyClipPackPrecision::Q4Hybrid,
                ClipPrecision::Q4Hybrid,
                "Q4Hybrid",
            ),
        ] {
            let blob = pack_tinyclip(
                &st_bytes,
                tokenizer_json.as_bytes(),
                pack_prec,
                TinyClipActivation::Gelu,
            )?;
            let info = inspect_bytes(&blob)?;
            assert_eq!(info.format, "TCLP");
            assert_eq!(info.model, "tinyclip");
            assert_eq!(info.precision, label);

            let eng = TinyClipEngine::from_bytes(&blob)?;
            assert_eq!(eng.precision(), engine_prec);
            assert_eq!(eng.embedding_dim(), proj_dim);
            assert_eq!(eng.image_size(), image_size);

            let img_emb = eng.encode_image_rgba(&rgba, image_size, image_size)?;
            assert_eq!(img_emb.len(), proj_dim);
            assert!(img_emb.iter().all(|v| v.is_finite()));

            let txt_emb = eng.encode_text("cat");
            assert_eq!(txt_emb.len(), proj_dim);
            assert!(txt_emb.iter().all(|v| v.is_finite()));

            let probs = eng.zero_shot_from_embedding(&img_emb, "cat\ndog");
            assert_eq!(probs.len(), 2);
            let sum: f32 = probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "expected prob sum ~1, got {sum}");
        }
        Ok(())
    }
}
