//! Utility to export a `.glm` FP32/INT8 checkpoint into `GLM2` `Q4_G64` mixed (`MixedFfnEmbed`)
//! and full (`All2D`) compact binaries and report exact sizes.

#![forbid(unsafe_code)]
#![allow(clippy::print_stdout)]

use std::path::PathBuf;

use glossa_core::weights::{GlossaWeights, Q4QuantMode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: export_q4 <in_fp32.glm> <out_q4_mixed.glm> <out_q4_all2d.glm>".into());
    }
    let in_path = PathBuf::from(&args[1]);
    let mixed_path = PathBuf::from(&args[2]);
    let all2d_path = PathBuf::from(&args[3]);

    let raw = std::fs::read(&in_path)?;
    let w = GlossaWeights::from_glm_bytes(&raw).map_err(|e| format!("{e}"))?;
    let mixed = w.to_glm2_q4_bytes(Q4QuantMode::MixedFfnEmbed);
    let all2d = w.to_glm2_q4_bytes(Q4QuantMode::All2D);

    std::fs::write(&mixed_path, &mixed)?;
    std::fs::write(&all2d_path, &all2d)?;
    println!(
        "Exported GLM2 Q4_G64:\n  MixedFfnEmbed: {} bytes ({:.2} MB) -> {}\n  All2D        : {} bytes ({:.2} MB) -> {}",
        mixed.len(),
        mixed.len() as f64 / (1024.0 * 1024.0),
        mixed_path.display(),
        all2d.len(),
        all2d.len() as f64 / (1024.0 * 1024.0),
        all2d_path.display(),
    );
    Ok(())
}
