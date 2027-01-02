//! Pure-Rust Safetensors -> `.dpt` (`DPT2` v1) packer matching
//! `models/depth-anything/core/src/engine.rs` and
//! `models/depth-anything/web/scripts/convert-safetensors.ts`
//! (`depth-anything/Depth-Anything-V2-Small-hf`).

use crate::error::PackError;
use crate::pack::{
    get_ln_pair, infer_num_heads, push_f16_slice, push_f32_slice, push_per_channel_i8_f16,
    push_q4_group64, push_u16, tensor_f32_checked,
};
use crate::safetensors::SafetensorsFile;

const NECK_HIDDEN: [usize; 4] = [48, 96, 192, 384];
const REQUIRED_LAYERS: usize = 12;

/// ViT linear weight precision for [`pack_depth_anything`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DepthPackPrecision {
    /// Symmetric per-channel INT8 with FP16 scales (`vit_prec = 2`).
    Int8,
    /// Group-64 signed 4-bit nibbles with FP16 scales (`vit_prec = 3`).
    #[default]
    Q4Group64,
}

/// Convolutional weight precision for [`pack_depth_anything`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DepthConvPackPrecision {
    /// IEEE-754 FP16 weights (`conv_prec = 1`).
    Fp16,
    /// Symmetric per-channel INT8 with FP16 scales (`conv_prec = 2`).
    #[default]
    Int8,
}

fn push_vit_matrix(
    out: &mut Vec<u8>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    precision: DepthPackPrecision,
) -> Result<(), PackError> {
    match precision {
        DepthPackPrecision::Int8 => push_per_channel_i8_f16(out, weights, rows, cols, "dpt2-vit"),
        DepthPackPrecision::Q4Group64 => {
            if !cols.is_multiple_of(64) {
                return Err(PackError::Quant(format!(
                    "dpt2: Q4 Group-64 ViT cols ({cols}) must be divisible by 64"
                )));
            }
            push_q4_group64(out, weights, rows, cols, "dpt2-vit")
        }
    }
}

fn push_conv_matrix(
    out: &mut Vec<u8>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    precision: DepthConvPackPrecision,
) -> Result<(), PackError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| PackError::Quant("dpt2: conv matrix element overflow".into()))?;
    if weights.len() != expected {
        return Err(PackError::Quant(format!(
            "dpt2: conv matrix expected {expected} weights ({rows}x{cols}), got {}",
            weights.len()
        )));
    }
    match precision {
        DepthConvPackPrecision::Fp16 => {
            push_f16_slice(out, weights);
            Ok(())
        }
        DepthConvPackPrecision::Int8 => {
            push_per_channel_i8_f16(out, weights, rows, cols, "dpt2-conv")
        }
    }
}

/// Packs a Hugging Face `Depth-Anything-V2-Small-hf` (12-layer DINOv2 ViT + DPT neck & depth
/// head) Safetensors archive into a `.dpt` (`DPT2` v1) binary checkpoint matching
/// `models/depth-anything/core/src/engine.rs`.
pub fn pack_depth_anything(
    safetensors_bytes: &[u8],
    vit_precision: DepthPackPrecision,
    conv_precision: DepthConvPackPrecision,
) -> Result<Vec<u8>, PackError> {
    let st = SafetensorsFile::parse(safetensors_bytes)?;

    let cls_info = st
        .tensor_info("backbone.embeddings.cls_token")
        .ok_or_else(|| {
            PackError::Safetensors("dpt2: missing backbone.embeddings.cls_token".into())
        })?;
    let hidden = cls_info.numel();
    if hidden == 0 {
        return Err(PackError::Quant("dpt2: cls_token must be non-empty".into()));
    }

    let pos_info = st
        .tensor_info("backbone.embeddings.position_embeddings")
        .ok_or_else(|| {
            PackError::Safetensors("dpt2: missing backbone.embeddings.position_embeddings".into())
        })?;
    if !pos_info.numel().is_multiple_of(hidden) {
        return Err(PackError::Quant(
            "dpt2: position_embeddings numel not divisible by hidden".into(),
        ));
    }
    let pos_tokens = pos_info.numel() / hidden;
    if pos_tokens < 2 {
        return Err(PackError::Quant(
            "dpt2: position_embeddings must have at least 2 tokens".into(),
        ));
    }
    let pos_patches = pos_tokens - 1;
    let pos_grid = (pos_patches as f64).sqrt().round() as usize;
    if pos_grid == 0 || pos_grid * pos_grid != pos_patches {
        return Err(PackError::Quant(format!(
            "dpt2: position patch count {pos_patches} is not a perfect square"
        )));
    }

    let patch_info = st
        .tensor_info("backbone.embeddings.patch_embeddings.projection.weight")
        .ok_or_else(|| {
            PackError::Safetensors(
                "dpt2: missing backbone.embeddings.patch_embeddings.projection.weight".into(),
            )
        })?;
    if patch_info.shape.len() != 4
        || patch_info.shape[0] != hidden
        || patch_info.shape[1] != 3
        || patch_info.shape[2] != patch_info.shape[3]
    {
        return Err(PackError::Quant(format!(
            "dpt2: patch_embeddings.projection.weight shape mismatch {:?}",
            patch_info.shape
        )));
    }
    let patch_size = patch_info.shape[2];

    let mut num_layers = 0usize;
    while st.contains(&format!("backbone.encoder.layer.{num_layers}.norm1.weight")) {
        num_layers += 1;
    }
    if num_layers != REQUIRED_LAYERS {
        return Err(PackError::Quant(format!(
            "dpt2: expected {REQUIRED_LAYERS} DINOv2 layers, found {num_layers}"
        )));
    }

    let fc1_info = st
        .tensor_info("backbone.encoder.layer.0.mlp.fc1.weight")
        .ok_or_else(|| {
            PackError::Safetensors("dpt2: missing backbone.encoder.layer.0.mlp.fc1.weight".into())
        })?;
    if fc1_info.shape.len() != 2 || fc1_info.shape[1] != hidden {
        return Err(PackError::Quant(
            "dpt2: backbone.encoder.layer.0.mlp.fc1.weight shape mismatch".into(),
        ));
    }
    let mlp_dim = fc1_info.shape[0];
    let num_heads = infer_num_heads(hidden, 64);

    let nc0_info = st
        .tensor_info("neck.convs.0.weight")
        .ok_or_else(|| PackError::Safetensors("dpt2: missing neck.convs.0.weight".into()))?;
    if nc0_info.shape.len() != 4 || nc0_info.shape[1] != NECK_HIDDEN[0] {
        return Err(PackError::Quant(format!(
            "dpt2: neck.convs.0.weight shape mismatch {:?}",
            nc0_info.shape
        )));
    }
    let fusion_hidden = nc0_info.shape[0];

    let h1_info = st
        .tensor_info("head.conv1.weight")
        .ok_or_else(|| PackError::Safetensors("dpt2: missing head.conv1.weight".into()))?;
    if h1_info.shape.len() != 4 || h1_info.shape[1] != fusion_hidden {
        return Err(PackError::Quant(format!(
            "dpt2: head.conv1.weight shape mismatch {:?}",
            h1_info.shape
        )));
    }
    let head_hidden = h1_info.shape[0];

    let vit_code = match vit_precision {
        DepthPackPrecision::Int8 => 2usize,
        DepthPackPrecision::Q4Group64 => 3usize,
    };
    let conv_code = match conv_precision {
        DepthConvPackPrecision::Fp16 => 1usize,
        DepthConvPackPrecision::Int8 => 2usize,
    };

    let mut out = Vec::new();
    // 1. Header (28 bytes)
    out.extend_from_slice(b"DPT2");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, vit_code, "vit_precision")?;
    push_u16(&mut out, conv_code, "conv_precision")?;
    push_u16(&mut out, hidden, "hidden")?;
    push_u16(&mut out, num_layers, "num_layers")?;
    push_u16(&mut out, num_heads, "num_heads")?;
    push_u16(&mut out, mlp_dim, "mlp_dim")?;
    push_u16(&mut out, patch_size, "patch_size")?;
    push_u16(&mut out, pos_grid, "pos_grid")?;
    push_u16(&mut out, fusion_hidden, "fusion_hidden")?;
    push_u16(&mut out, head_hidden, "head_hidden")?;
    push_u16(&mut out, 0, "reserved")?;

    // 2. Backbone embeddings
    let cls_tok = tensor_f32_checked(&st, "backbone.embeddings.cls_token", hidden, "dpt2")?;
    push_f32_slice(&mut out, &cls_tok);
    let pos_emb = tensor_f32_checked(
        &st,
        "backbone.embeddings.position_embeddings",
        pos_tokens * hidden,
        "dpt2",
    )?;
    push_f16_slice(&mut out, &pos_emb);
    let patch_w = st.tensor_f32("backbone.embeddings.patch_embeddings.projection.weight")?;
    push_conv_matrix(
        &mut out,
        &patch_w,
        hidden,
        3 * patch_size * patch_size,
        conv_precision,
    )?;
    let patch_b = tensor_f32_checked(
        &st,
        "backbone.embeddings.patch_embeddings.projection.bias",
        hidden,
        "dpt2",
    )?;
    push_f32_slice(&mut out, &patch_b);

    // 3. Backbone 12-layer DINOv2 encoder
    for l in 0..num_layers {
        let p = format!("backbone.encoder.layer.{l}");
        let (n1_w, n1_b) = get_ln_pair(&st, &format!("{p}.norm1"), hidden)?;
        push_f32_slice(&mut out, &n1_w);
        push_f32_slice(&mut out, &n1_b);

        for proj in [
            "attention.attention.query",
            "attention.attention.key",
            "attention.attention.value",
            "attention.output.dense",
        ] {
            let w = st.tensor_f32(&format!("{p}.{proj}.weight"))?;
            let b = tensor_f32_checked(&st, &format!("{p}.{proj}.bias"), hidden, "dpt2")?;
            push_vit_matrix(&mut out, &w, hidden, hidden, vit_precision)?;
            push_f32_slice(&mut out, &b);
        }
        let ls1 = tensor_f32_checked(&st, &format!("{p}.layer_scale1.lambda1"), hidden, "dpt2")?;
        push_f32_slice(&mut out, &ls1);

        let (n2_w, n2_b) = get_ln_pair(&st, &format!("{p}.norm2"), hidden)?;
        push_f32_slice(&mut out, &n2_w);
        push_f32_slice(&mut out, &n2_b);

        let fc1_w = st.tensor_f32(&format!("{p}.mlp.fc1.weight"))?;
        let fc1_b = tensor_f32_checked(&st, &format!("{p}.mlp.fc1.bias"), mlp_dim, "dpt2")?;
        push_vit_matrix(&mut out, &fc1_w, mlp_dim, hidden, vit_precision)?;
        push_f32_slice(&mut out, &fc1_b);

        let fc2_w = st.tensor_f32(&format!("{p}.mlp.fc2.weight"))?;
        let fc2_b = tensor_f32_checked(&st, &format!("{p}.mlp.fc2.bias"), hidden, "dpt2")?;
        push_vit_matrix(&mut out, &fc2_w, hidden, mlp_dim, vit_precision)?;
        push_f32_slice(&mut out, &fc2_b);

        let ls2 = tensor_f32_checked(&st, &format!("{p}.layer_scale2.lambda1"), hidden, "dpt2")?;
        push_f32_slice(&mut out, &ls2);
    }

    // 4. Backbone final LayerNorm
    let (bln_w, bln_b) = get_ln_pair(&st, "backbone.layernorm", hidden)?;
    push_f32_slice(&mut out, &bln_w);
    push_f32_slice(&mut out, &bln_b);

    // 5. DPT Neck: Reassemble Stage (layers 0..3)
    for (stage_idx, &ch) in NECK_HIDDEN.iter().enumerate() {
        let p = format!("neck.reassemble_stage.layers.{stage_idx}");
        let pw = st.tensor_f32(&format!("{p}.projection.weight"))?;
        let pb = tensor_f32_checked(&st, &format!("{p}.projection.bias"), ch, "dpt2")?;
        push_conv_matrix(&mut out, &pw, ch, hidden, conv_precision)?;
        push_f32_slice(&mut out, &pb);

        match stage_idx {
            0 => {
                let rw = st.tensor_f32(&format!("{p}.resize.weight"))?;
                let rb = tensor_f32_checked(&st, &format!("{p}.resize.bias"), ch, "dpt2")?;
                push_conv_matrix(&mut out, &rw, ch, ch * 16, conv_precision)?;
                push_f32_slice(&mut out, &rb);
            }
            1 => {
                let rw = st.tensor_f32(&format!("{p}.resize.weight"))?;
                let rb = tensor_f32_checked(&st, &format!("{p}.resize.bias"), ch, "dpt2")?;
                push_conv_matrix(&mut out, &rw, ch, ch * 4, conv_precision)?;
                push_f32_slice(&mut out, &rb);
            }
            2 => {} // identity resize
            3 => {
                let rw = st.tensor_f32(&format!("{p}.resize.weight"))?;
                let rb = tensor_f32_checked(&st, &format!("{p}.resize.bias"), ch, "dpt2")?;
                push_conv_matrix(&mut out, &rw, ch, ch * 9, conv_precision)?;
                push_f32_slice(&mut out, &rb);
            }
            _ => unreachable!(),
        }
    }

    // 6. DPT Neck: Scratch Convs (k=3, s=1, p=1, no bias)
    for (i, &ch) in NECK_HIDDEN.iter().enumerate() {
        let w = st.tensor_f32(&format!("neck.convs.{i}.weight"))?;
        push_conv_matrix(&mut out, &w, fusion_hidden, ch * 9, conv_precision)?;
    }

    // 7. DPT Neck: Fusion Stage (layers 0..3; layer 0 omits residual_layer1)
    for i in 0..4 {
        let p = format!("neck.fusion_stage.layers.{i}");
        if i > 0 {
            for conv in ["convolution1", "convolution2"] {
                let w = st.tensor_f32(&format!("{p}.residual_layer1.{conv}.weight"))?;
                let b = tensor_f32_checked(
                    &st,
                    &format!("{p}.residual_layer1.{conv}.bias"),
                    fusion_hidden,
                    "dpt2",
                )?;
                push_conv_matrix(
                    &mut out,
                    &w,
                    fusion_hidden,
                    fusion_hidden * 9,
                    conv_precision,
                )?;
                push_f32_slice(&mut out, &b);
            }
        }
        for conv in ["convolution1", "convolution2"] {
            let w = st.tensor_f32(&format!("{p}.residual_layer2.{conv}.weight"))?;
            let b = tensor_f32_checked(
                &st,
                &format!("{p}.residual_layer2.{conv}.bias"),
                fusion_hidden,
                "dpt2",
            )?;
            push_conv_matrix(
                &mut out,
                &w,
                fusion_hidden,
                fusion_hidden * 9,
                conv_precision,
            )?;
            push_f32_slice(&mut out, &b);
        }
        let pw = st.tensor_f32(&format!("{p}.projection.weight"))?;
        let pb = tensor_f32_checked(&st, &format!("{p}.projection.bias"), fusion_hidden, "dpt2")?;
        push_conv_matrix(&mut out, &pw, fusion_hidden, fusion_hidden, conv_precision)?;
        push_f32_slice(&mut out, &pb);
    }

    // 8. DPT Depth Estimation Head
    let h1_w = st.tensor_f32("head.conv1.weight")?;
    let h1_b = tensor_f32_checked(&st, "head.conv1.bias", head_hidden, "dpt2")?;
    push_conv_matrix(
        &mut out,
        &h1_w,
        head_hidden,
        fusion_hidden * 9,
        conv_precision,
    )?;
    push_f32_slice(&mut out, &h1_b);

    let h2_w = st.tensor_f32("head.conv2.weight")?;
    let h2_b = tensor_f32_checked(&st, "head.conv2.bias", head_hidden, "dpt2")?;
    push_conv_matrix(
        &mut out,
        &h2_w,
        head_hidden,
        head_hidden * 9,
        conv_precision,
    )?;
    push_f32_slice(&mut out, &h2_b);

    let h3_w = st.tensor_f32("head.conv3.weight")?;
    let h3_b = tensor_f32_checked(&st, "head.conv3.bias", 1, "dpt2")?;
    push_conv_matrix(&mut out, &h3_w, 1, head_hidden, conv_precision)?;
    push_f32_slice(&mut out, &h3_b);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::inspect_bytes;
    use crate::pack::det_vec;
    use crate::safetensors::write_safetensors_f32;
    use depth_anything_core::{ConvPrecision, DepthAnythingEngine, DepthPrecision};

    #[test]
    fn end_to_end_depth_anything_safetensors_to_engine_predict()
    -> Result<(), Box<dyn std::error::Error>> {
        let hidden = 64usize;
        let mlp_dim = 64usize;
        let patch_size = 2usize;
        let pos_grid = 2usize;
        let fusion_hidden = 4usize;
        let head_hidden = 4usize;

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "backbone.embeddings.cls_token".into(),
                vec![1, 1, hidden],
                det_vec(hidden, 1, 0.1),
            ),
            (
                "backbone.embeddings.position_embeddings".into(),
                vec![1, 1 + pos_grid * pos_grid, hidden],
                det_vec((1 + pos_grid * pos_grid) * hidden, 2, 0.05),
            ),
            (
                "backbone.embeddings.patch_embeddings.projection.weight".into(),
                vec![hidden, 3, patch_size, patch_size],
                det_vec(hidden * 3 * patch_size * patch_size, 3, 0.05),
            ),
            (
                "backbone.embeddings.patch_embeddings.projection.bias".into(),
                vec![hidden],
                vec![0.0; hidden],
            ),
            (
                "backbone.layernorm.weight".into(),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                "backbone.layernorm.bias".into(),
                vec![hidden],
                vec![0.0; hidden],
            ),
        ];

        for l in 0..REQUIRED_LAYERS {
            let p = format!("backbone.encoder.layer.{l}");
            owned.push((format!("{p}.norm1.weight"), vec![hidden], vec![1.0; hidden]));
            owned.push((format!("{p}.norm1.bias"), vec![hidden], vec![0.0; hidden]));
            for (idx, proj) in [
                "attention.attention.query",
                "attention.attention.key",
                "attention.attention.value",
                "attention.output.dense",
            ]
            .iter()
            .enumerate()
            {
                owned.push((
                    format!("{p}.{proj}.weight"),
                    vec![hidden, hidden],
                    det_vec(hidden * hidden, 10 + l * 4 + idx, 0.05),
                ));
                owned.push((format!("{p}.{proj}.bias"), vec![hidden], vec![0.0; hidden]));
            }
            owned.push((
                format!("{p}.layer_scale1.lambda1"),
                vec![hidden],
                vec![0.1; hidden],
            ));
            owned.push((format!("{p}.norm2.weight"), vec![hidden], vec![1.0; hidden]));
            owned.push((format!("{p}.norm2.bias"), vec![hidden], vec![0.0; hidden]));
            owned.push((
                format!("{p}.mlp.fc1.weight"),
                vec![mlp_dim, hidden],
                det_vec(mlp_dim * hidden, 100 + l, 0.05),
            ));
            owned.push((
                format!("{p}.mlp.fc1.bias"),
                vec![mlp_dim],
                vec![0.0; mlp_dim],
            ));
            owned.push((
                format!("{p}.mlp.fc2.weight"),
                vec![hidden, mlp_dim],
                det_vec(hidden * mlp_dim, 120 + l, 0.05),
            ));
            owned.push((format!("{p}.mlp.fc2.bias"), vec![hidden], vec![0.0; hidden]));
            owned.push((
                format!("{p}.layer_scale2.lambda1"),
                vec![hidden],
                vec![0.1; hidden],
            ));
        }

        // Reassemble stage
        for (i, &ch) in NECK_HIDDEN.iter().enumerate() {
            let p = format!("neck.reassemble_stage.layers.{i}");
            owned.push((
                format!("{p}.projection.weight"),
                vec![ch, hidden, 1, 1],
                det_vec(ch * hidden, 200 + i, 0.02),
            ));
            owned.push((format!("{p}.projection.bias"), vec![ch], vec![0.0; ch]));
            match i {
                0 => {
                    owned.push((
                        format!("{p}.resize.weight"),
                        vec![ch, ch, 4, 4],
                        det_vec(ch * ch * 16, 210, 0.01),
                    ));
                    owned.push((format!("{p}.resize.bias"), vec![ch], vec![0.0; ch]));
                }
                1 => {
                    owned.push((
                        format!("{p}.resize.weight"),
                        vec![ch, ch, 2, 2],
                        det_vec(ch * ch * 4, 211, 0.01),
                    ));
                    owned.push((format!("{p}.resize.bias"), vec![ch], vec![0.0; ch]));
                }
                2 => {}
                3 => {
                    owned.push((
                        format!("{p}.resize.weight"),
                        vec![ch, ch, 3, 3],
                        det_vec(ch * ch * 9, 213, 0.01),
                    ));
                    owned.push((format!("{p}.resize.bias"), vec![ch], vec![0.0; ch]));
                }
                _ => {}
            }
            owned.push((
                format!("neck.convs.{i}.weight"),
                vec![fusion_hidden, ch, 3, 3],
                det_vec(fusion_hidden * ch * 9, 220 + i, 0.01),
            ));
        }

        // Fusion stage
        for i in 0..4 {
            let p = format!("neck.fusion_stage.layers.{i}");
            if i > 0 {
                for conv in ["convolution1", "convolution2"] {
                    owned.push((
                        format!("{p}.residual_layer1.{conv}.weight"),
                        vec![fusion_hidden, fusion_hidden, 3, 3],
                        det_vec(fusion_hidden * fusion_hidden * 9, 240 + i, 0.02),
                    ));
                    owned.push((
                        format!("{p}.residual_layer1.{conv}.bias"),
                        vec![fusion_hidden],
                        vec![0.0; fusion_hidden],
                    ));
                }
            }
            for conv in ["convolution1", "convolution2"] {
                owned.push((
                    format!("{p}.residual_layer2.{conv}.weight"),
                    vec![fusion_hidden, fusion_hidden, 3, 3],
                    det_vec(fusion_hidden * fusion_hidden * 9, 250 + i, 0.02),
                ));
                owned.push((
                    format!("{p}.residual_layer2.{conv}.bias"),
                    vec![fusion_hidden],
                    vec![0.0; fusion_hidden],
                ));
            }
            owned.push((
                format!("{p}.projection.weight"),
                vec![fusion_hidden, fusion_hidden, 1, 1],
                det_vec(fusion_hidden * fusion_hidden, 260 + i, 0.02),
            ));
            owned.push((
                format!("{p}.projection.bias"),
                vec![fusion_hidden],
                vec![0.0; fusion_hidden],
            ));
        }

        // Depth head
        owned.push((
            "head.conv1.weight".into(),
            vec![head_hidden, fusion_hidden, 3, 3],
            det_vec(head_hidden * fusion_hidden * 9, 270, 0.05),
        ));
        owned.push((
            "head.conv1.bias".into(),
            vec![head_hidden],
            vec![0.0; head_hidden],
        ));
        owned.push((
            "head.conv2.weight".into(),
            vec![head_hidden, head_hidden, 3, 3],
            det_vec(head_hidden * head_hidden * 9, 271, 0.05),
        ));
        owned.push((
            "head.conv2.bias".into(),
            vec![head_hidden],
            vec![0.0; head_hidden],
        ));
        owned.push((
            "head.conv3.weight".into(),
            vec![1, head_hidden, 1, 1],
            det_vec(head_hidden, 272, 0.1),
        ));
        owned.push(("head.conv3.bias".into(), vec![1], vec![0.5]));

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        let rgba = vec![128u8; 8 * 8 * 4];
        for (vit_p, conv_p, exp_vit, exp_conv) in [
            (
                DepthPackPrecision::Q4Group64,
                DepthConvPackPrecision::Int8,
                DepthPrecision::Q4Group64,
                ConvPrecision::Int8,
            ),
            (
                DepthPackPrecision::Int8,
                DepthConvPackPrecision::Fp16,
                DepthPrecision::Int8,
                ConvPrecision::Fp16,
            ),
        ] {
            let dpt_bytes = pack_depth_anything(&st_bytes, vit_p, conv_p)?;
            let info = inspect_bytes(&dpt_bytes)?;
            assert_eq!(info.format, "DPT2");
            assert_eq!(info.model, "depth-anything");

            let eng = DepthAnythingEngine::from_bytes(&dpt_bytes)?;
            assert_eq!(eng.vit_precision(), exp_vit);
            assert_eq!(eng.conv_precision(), exp_conv);
            assert_eq!(eng.patch_size(), patch_size);

            let depth = eng.predict_rgba(&rgba, 8, 8)?;
            assert_eq!(depth.len(), 64);
            assert!(depth.iter().all(|v| v.is_finite() && *v >= 0.0));
        }
        Ok(())
    }
}
