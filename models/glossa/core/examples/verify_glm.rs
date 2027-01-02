//! Zero-dependency pure-Rust `glossa-core` clean-room verification & CPU latency benchmark
//! for A100-trained `.glm` v1 INT8 weights + `.glx` v1 lexicon/shortlist.

#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;
use std::time::Instant;

use glossa_core::engine::GlossaEngine;
use glossa_core::lexicon::{GlossaLexicon, UserGlossary, domain};
use glossa_core::tokenizer::{GlossaTokenizer, special};
use glossa_core::weights::PackedGlossaWeights;

fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f32;
    let ma = a.iter().sum::<f32>() / n;
    let mb = b.iter().sum::<f32>() / n;
    let (mut num, mut da, mut db) = (0.0f32, 0.0f32, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    num / (da * db).sqrt().max(1e-12)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let base = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        PathBuf::from("work/colt_p0_train_out/hf_phase0/phase0_run1")
    };

    let vocab_str = std::fs::read_to_string(base.join("vocab_16k.json"))?;
    let glx_path = [
        "glossa_en2zh_v1.glx",
        "glossa_en2zh_v2.glx",
        "glossa_en2zh.glx",
    ]
    .iter()
    .map(|f| base.join(f))
    .find(|p| p.exists())
    .ok_or("no .glx lexicon found in directory")?;
    let fp32_path = [
        "glossa_en2zh_v1_fp32.glm",
        "ablation/glossa-full/glossa-full_fp32.glm",
    ]
    .iter()
    .map(|f| base.join(f))
    .find(|p| p.exists())
    .ok_or("no FP32 .glm found in directory")?;
    let i8_path = [
        "glossa_en2zh_v1_i8.glm",
        "ablation/glossa-full/glossa-full_i8.glm",
    ]
    .iter()
    .map(|f| base.join(f))
    .find(|p| p.exists())
    .ok_or("no INT8 .glm found in directory")?;
    let glx_bytes = std::fs::read(&glx_path)?;
    let fp32_bytes = std::fs::read(&fp32_path)?;
    let i8_bytes = std::fs::read(&i8_path)?;

    let t_load = Instant::now();
    let w_fp32 = PackedGlossaWeights::from_glm_bytes(&fp32_bytes).map_err(|e| format!("{e}"))?;
    let w_i8 = PackedGlossaWeights::from_glm_bytes(&i8_bytes).map_err(|e| format!("{e}"))?;
    let lex_v2 = GlossaLexicon::from_bytes(&glx_bytes).map_err(|e| format!("{e}"))?;
    let tok = GlossaTokenizer::from_vocab_json(&vocab_str, w_i8.config.vocab_size)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    println!(
        "LOADED pure-Rust glossa-core OK in {:.1} ms | vocab={} | glx_entries={} | core_vocab={} | glm_fp32={:.2} MB (RAM {:.2} MB) | glm_i8={:.2} MB (RAM {:.2} MB) | glx={:.1} KB",
        load_ms,
        tok.vocab_size(),
        lex_v2.len(),
        lex_v2.core_vocab().len(),
        fp32_bytes.len() as f64 / 1_048_576.0,
        w_fp32.memory_bytes() as f64 / 1_048_576.0,
        i8_bytes.len() as f64 / 1_048_576.0,
        w_i8.memory_bytes() as f64 / 1_048_576.0,
        glx_bytes.len() as f64 / 1024.0,
    );

    let lex_no_shortlist = GlossaLexicon::build(
        vec![
            glossa_core::lexicon::LexiconEntry {
                source: "simulation".into(),
                target_primary: "模拟".into(),
                target_alt: None,
                domain_mask: domain::AI_ML,
            },
            glossa_core::lexicon::LexiconEntry {
                source: "kernel".into(),
                target_primary: "内核".into(),
                target_alt: None,
                domain_mask: domain::SYSTEMS,
            },
        ],
        Vec::new(),
        &[],
    );
    let eng_fp32 = GlossaEngine::from_packed(w_fp32, tok.clone(), lex_no_shortlist.clone());
    let eng_i8_full = GlossaEngine::from_packed(w_i8.clone(), tok.clone(), lex_no_shortlist);
    let eng_i8_sl = GlossaEngine::from_packed(w_i8, tok.clone(), lex_v2);

    // 1. FP32 vs INT8 probability parity check
    let mut probe_ids = vec![special::TO_ZH, special::CUR];
    probe_ids.extend(
        tok.encode("The <T>kernel<G>内核</T> schedules memory allocations at compile time."),
    );
    probe_ids.push(special::EOS);
    let enc_f32 = eng_fp32.encode_clause(&probe_ids);
    let enc_i8 = eng_i8_full.encode_clause(&probe_ids);
    let active: Vec<u16> = (0..eng_i8_full.weights().config.vocab_size as u16).collect();
    let mut s_f32: Vec<Vec<f32>> = (0..eng_i8_full.weights().config.dec_layers)
        .map(|_| vec![0.0; eng_i8_full.weights().config.d_model])
        .collect();
    let mut s_i8 = s_f32.clone();
    let p_f32 = eng_fp32.decode_step_probs(&enc_f32, special::BOS, &mut s_f32, &active);
    let p_i8 = eng_i8_full.decode_step_probs(&enc_i8, special::BOS, &mut s_i8, &active);
    let corr = pearson_corr(&p_f32, &p_i8);
    println!("PARITY FP32 vs INT8 first-step prob Pearson r = {corr:.6}");

    // 2. Real translations via pure-Rust GlossaEngine (INT8): Full-Vocab vs `.glx` Shortlist!
    let samples = [
        (
            "Normal tech",
            "The simulation results show that the proposed solution significantly outperforms existing state-of-the-art scheduling solutions.",
            None,
        ),
        (
            "Counterfactual glossary (kernel -> 霜月内核)",
            "The kernel schedules memory allocations at compile time.",
            Some(("kernel", "霜月内核")),
        ),
        (
            "Counterfactual glossary (transformer -> 蓝鲸协议)",
            "The transformer achieved lower perplexity on the benchmark.",
            Some(("transformer", "蓝鲸协议")),
        ),
        (
            "Systems engineering",
            "Rust's borrow checker validates lifetimes at compile time without requiring a garbage collector.",
            None,
        ),
        (
            "News / Policy",
            "Global renewable energy capacity grew at a record pace last year as solar and battery costs continued to decline.",
            None,
        ),
        (
            "Long multi-clause",
            "Although large language models achieve impressive results on general translation benchmarks, running them directly inside a web browser remains impractical due to memory bandwidth and download size constraints.",
            None,
        ),
    ];

    println!("\n=== PURE-RUST glossa-core INT8: FULL VOCAB vs .glx v2 SHORTLIST ===");
    let (mut full_ms, mut full_toks) = (0.0f64, 0usize);
    let (mut sl_ms, mut sl_toks) = (0.0f64, 0usize);
    for (label, text, override_pair) in samples {
        let mut ug = UserGlossary::new();
        let ug_ref = if let Some((k, v)) = override_pair {
            ug.insert(k, v, domain::GENERAL);
            Some(&ug)
        } else {
            None
        };
        let t0 = Instant::now();
        let out_full = eng_i8_full.translate_document(text, ug_ref);
        let dt_full = t0.elapsed().as_secs_f64() * 1000.0;
        let tf = tok.encode(&out_full).len().max(1);
        full_ms += dt_full;
        full_toks += tf;

        let t1 = Instant::now();
        let out_sl = eng_i8_sl.translate_document(text, ug_ref);
        let dt_sl = t1.elapsed().as_secs_f64() * 1000.0;
        let ts = tok.encode(&out_sl).len().max(1);
        sl_ms += dt_sl;
        sl_toks += ts;

        println!(
            "[{label}]\n  SRC : {text}\n  FULL: {out_full}  ({dt_full:.1} ms, {:.1} tok/s)\n  SL  : {out_sl}  ({dt_sl:.1} ms, {:.1} tok/s)  [exact={}]",
            tf as f64 / (dt_full / 1000.0),
            ts as f64 / (dt_sl / 1000.0),
            out_full == out_sl,
        );
    }
    println!(
        "\nSUMMARY: FULL {:.1} ms/sent ({:.1} tok/s) -> SHORTLIST {:.1} ms/sent ({:.1} tok/s) | speedup = {:.2}x",
        full_ms / samples.len() as f64,
        full_toks as f64 / (full_ms / 1000.0),
        sl_ms / samples.len() as f64,
        sl_toks as f64 / (sl_ms / 1000.0),
        full_ms / sl_ms.max(1e-6),
    );
    Ok(())
}
