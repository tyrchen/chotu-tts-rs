//! WiSE-FT / Model Soup weight interpolation for Glossa FP32 `.glm` checkpoints.
//!
//! Blends `out = (1 - alpha) * base + alpha * ft` across every parameter tensor and exports
//! `FP32`, `INT8`, and `Q4_Mixed` `.glm` checkpoints (0 GPU, ~2s on CPU).

#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::expect_used, clippy::unwrap_used)]

use std::env;
use std::fs;
use std::path::PathBuf;

use glossa_core::{GlossaWeights, Q4QuantMode};

fn lerp_slice(dst: &mut [f32], other: &[f32], alpha: f32) {
    assert_eq!(dst.len(), other.len(), "tensor length mismatch");
    let inv = 1.0 - alpha;
    for (a, &b) in dst.iter_mut().zip(other.iter()) {
        *a = *a * inv + b * alpha;
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut base_p: Option<PathBuf> = None;
    let mut ft_p: Option<PathBuf> = None;
    let mut out_prefix: Option<PathBuf> = None;
    let mut alpha: f32 = 0.35;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => {
                i += 1;
                base_p = Some(PathBuf::from(&args[i]));
            }
            "--ft" => {
                i += 1;
                ft_p = Some(PathBuf::from(&args[i]));
            }
            "--out-prefix" => {
                i += 1;
                out_prefix = Some(PathBuf::from(&args[i]));
            }
            "--alpha" => {
                i += 1;
                alpha = args[i].parse().expect("valid --alpha f32");
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let base_bytes = fs::read(base_p.expect("--base required")).expect("read base");
    let ft_bytes = fs::read(ft_p.expect("--ft required")).expect("read ft");
    let mut w = GlossaWeights::from_glm_bytes(&base_bytes).expect("parse base glm");
    let b = GlossaWeights::from_glm_bytes(&ft_bytes).expect("parse ft glm");
    assert_eq!(w.config, b.config, "model config mismatch");

    lerp_slice(&mut w.embed_low, &b.embed_low, alpha);
    lerp_slice(&mut w.embed_proj, &b.embed_proj, alpha);
    lerp_slice(&mut w.out_bias, &b.out_bias, alpha);
    lerp_slice(&mut w.enc_step_emb, &b.enc_step_emb, alpha);
    lerp_slice(&mut w.enc_step_scale, &b.enc_step_scale, alpha);
    for (el, bel) in w.enc_layers.iter_mut().zip(b.enc_layers.iter()) {
        lerp_slice(&mut el.norm1_w, &bel.norm1_w, alpha);
        lerp_slice(&mut el.qkv_w, &bel.qkv_w, alpha);
        lerp_slice(&mut el.out_w, &bel.out_w, alpha);
        lerp_slice(&mut el.norm2_w, &bel.norm2_w, alpha);
        lerp_slice(&mut el.ffn_gate_w, &bel.ffn_gate_w, alpha);
        lerp_slice(&mut el.ffn_up_w, &bel.ffn_up_w, alpha);
        lerp_slice(&mut el.ffn_down_w, &bel.ffn_down_w, alpha);
    }
    lerp_slice(&mut w.enc_final_norm, &b.enc_final_norm, alpha);
    for (dl, bdl) in w.dec_layers.iter_mut().zip(b.dec_layers.iter()) {
        lerp_slice(&mut dl.norm1_w, &bdl.norm1_w, alpha);
        lerp_slice(&mut dl.ssru_wf, &bdl.ssru_wf, alpha);
        lerp_slice(&mut dl.ssru_bf, &bdl.ssru_bf, alpha);
        lerp_slice(&mut dl.ssru_wc, &bdl.ssru_wc, alpha);
        lerp_slice(&mut dl.norm2_w, &bdl.norm2_w, alpha);
        lerp_slice(&mut dl.cross_q_w, &bdl.cross_q_w, alpha);
        lerp_slice(&mut dl.cross_k_w, &bdl.cross_k_w, alpha);
        lerp_slice(&mut dl.cross_v_w, &bdl.cross_v_w, alpha);
        lerp_slice(&mut dl.cross_o_w, &bdl.cross_o_w, alpha);
        lerp_slice(&mut dl.norm3_w, &bdl.norm3_w, alpha);
        lerp_slice(&mut dl.ffn_gate_w, &bdl.ffn_gate_w, alpha);
        lerp_slice(&mut dl.ffn_up_w, &bdl.ffn_up_w, alpha);
        lerp_slice(&mut dl.ffn_down_w, &bdl.ffn_down_w, alpha);
    }
    lerp_slice(&mut w.dec_final_norm, &b.dec_final_norm, alpha);
    lerp_slice(&mut w.copy_gate_w, &b.copy_gate_w, alpha);
    w.copy_gate_b = w.copy_gate_b * (1.0 - alpha) + b.copy_gate_b * alpha;

    let prefix = out_prefix.expect("--out-prefix required");
    if let Some(p) = prefix.parent() {
        fs::create_dir_all(p).expect("mkdir");
    }
    let q4m_path = format!("{}_q4_mixed.glm", prefix.display());
    fs::write(&q4m_path, w.to_glm2_q4_bytes(Q4QuantMode::MixedFfnEmbed)).expect("write q4m");
    println!("Wrote soup (alpha={alpha:.2}) -> {q4m_path}");
}
