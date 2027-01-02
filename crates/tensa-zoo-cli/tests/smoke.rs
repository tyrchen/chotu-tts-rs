//! End-to-end live smoke tests for `tz` (`tensa-zoo-cli`).
//!
//! Automatically discovers checkpoints from `TENSA_ZOO_MODELS_DIR`, `./studio/public/models`,
//! or sibling `../tensa-zoo/studio/public/models`, and gracefully skips individual model tests
//! when checkpoints are absent (e.g. in fresh CI environments without downloaded weights).

#![forbid(unsafe_code)]

use std::io::Cursor;
use std::path::{Path, PathBuf};

fn locate_models_dir() -> Option<PathBuf> {
    if let Ok(env) = std::env::var("TENSA_ZOO_MODELS_DIR") {
        let p = PathBuf::from(env);
        if p.is_dir() {
            return Some(p);
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../studio/public/models"),
        manifest.join("../../../tensa-zoo/studio/public/models"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

fn locate_sample_wav(name: &str) -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../studio/public/samples").join(name),
        manifest
            .join("../../../tensa-zoo/studio/public/samples")
            .join(name),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn run_tz(args: &[&str], stdin_data: &str) -> Result<(String, String), String> {
    let mut stdin = Cursor::new(stdin_data.as_bytes());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    tensa_zoo_cli::run(args.iter().copied(), &mut stdin, &mut stdout, &mut stderr)?;
    let out = String::from_utf8(stdout).map_err(|e| format!("stdout utf8: {e}"))?;
    let err = String::from_utf8(stderr).map_err(|e| format!("stderr utf8: {e}"))?;
    Ok((out, err))
}

#[test]
fn help_and_models_subcommands_run_cleanly() -> Result<(), String> {
    let (help, _) = run_tz(&["--help"], "")?;
    assert!(help.contains("tz — Unified pure-Rust edge AI CLI"));
    assert!(help.contains("pii"));
    assert!(help.contains("translate"));
    assert!(help.contains("chat"));

    let (models, _) = run_tz(&["models"], "")?;
    assert!(models.contains("moonshine_tiny_q4.mshn"));
    assert!(models.contains("openmed_pii_33m_q4.pii"));
    assert!(models.contains("smollm2_135m_instruct_q4.sllm"));
    Ok(())
}

#[test]
fn smoke_pii_redact_and_pipe() -> Result<(), String> {
    let Some(dir) = locate_models_dir() else {
        return Ok(());
    };
    if !dir.join("openmed_pii_33m_q4.pii").is_file() {
        return Ok(());
    }
    let dir_str = dir.to_string_lossy();
    let (out, err) = run_tz(
        &[
            "pii",
            "--models-dir",
            &dir_str,
            "--redact",
            "Email john.doe@example.com or call 415-555-0199",
        ],
        "",
    )?;
    assert!(
        !out.contains("john.doe@example.com"),
        "email not redacted: {out}"
    );
    assert!(!out.contains("415-555-0199"), "phone not redacted: {out}");
    assert!(err.contains("[pii]"));

    // Verify stdin pipe works without explicit '-'.
    let (piped, _) = run_tz(
        &[
            "pii",
            "--models-dir",
            &dir_str,
            "--redact",
            "--style",
            "mask",
        ],
        "Contact john.doe@example.com today.",
    )?;
    assert!(piped.contains("***"), "expected mask redaction: {piped}");
    Ok(())
}

#[test]
fn smoke_translate_glossa() -> Result<(), String> {
    let Some(dir) = locate_models_dir() else {
        return Ok(());
    };
    let has_glm = dir.join("glossa_en2zh_v5_q4_mixed.glm").is_file()
        || dir.join("glossa_en2zh_v6_q4_mixed.glm").is_file();
    if !has_glm || !dir.join("glossa_vocab_32k.json").is_file() {
        return Ok(());
    }
    let dir_str = dir.to_string_lossy();
    let (out, err) = run_tz(
        &[
            "translate",
            "--models-dir",
            &dir_str,
            "Rust runs safely in the browser.",
        ],
        "",
    )?;
    assert!(
        out.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
        "expected Chinese translation output, got: {out}"
    );
    assert!(err.contains("[translate]"));
    Ok(())
}

#[test]
fn smoke_embed_cosine_similarity() -> Result<(), String> {
    let Some(dir) = locate_models_dir() else {
        return Ok(());
    };
    if !dir.join("bge_small_zh_v15_q4.bge").is_file() {
        return Ok(());
    }
    let dir_str = dir.to_string_lossy();
    let (out, err) = run_tz(
        &[
            "embed",
            "--models-dir",
            &dir_str,
            "Rust WebAssembly",
            "--compare",
            "WASM browser inference",
        ],
        "",
    )?;
    let sim: f32 = out
        .trim()
        .parse()
        .map_err(|e| format!("expected float similarity, got '{out}': {e}"))?;
    assert!(
        (0.3..=1.0).contains(&sim),
        "unexpected cosine similarity {sim}"
    );
    assert!(err.contains("dim=512"));
    Ok(())
}

#[test]
fn smoke_asr_moonshine_english() -> Result<(), String> {
    let Some(dir) = locate_models_dir() else {
        return Ok(());
    };
    if !dir.join("moonshine_tiny_q4.mshn").is_file() {
        return Ok(());
    }
    let Some(wav) = locate_sample_wav("en_demo.wav") else {
        return Ok(());
    };
    let dir_str = dir.to_string_lossy();
    let wav_str = wav.to_string_lossy();
    let (out, err) = run_tz(
        &["asr", "--models-dir", &dir_str, &wav_str, "--lang", "en"],
        "",
    )?;
    assert!(
        !out.trim().is_empty(),
        "expected non-empty English transcript"
    );
    assert!(err.contains("rtf="));
    Ok(())
}

#[test]
fn smoke_chat_smollm2_streaming() -> Result<(), String> {
    let Some(dir) = locate_models_dir() else {
        return Ok(());
    };
    if !dir.join("smollm2_135m_instruct_q4.sllm").is_file() {
        return Ok(());
    }
    let dir_str = dir.to_string_lossy();
    let (out, err) = run_tz(
        &[
            "chat",
            "--models-dir",
            &dir_str,
            "What is the capital of France?",
            "--max-tokens",
            "24",
            "--temp",
            "0",
        ],
        "",
    )?;
    assert!(
        out.contains("Paris"),
        "expected SmolLM2 answer to mention Paris, got: {out}"
    );
    assert!(err.contains("tok/s"));
    Ok(())
}
