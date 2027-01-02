//! Pure-Rust `glossa-core` inference benchmark & numerical parity harness:
//! compares FP32 (`WeightMatrix::F32`) vs True-INT8 SIMD (`WeightMatrix::I8`) across:
//! - Phase-1 v1 (`GlossaFull`, 9.79M) real trained `.glm` weights (if present)
//! - `GlossaV2` (13.92M, 2x4 looped encoder + 4-layer Pointer-SSRU decoder)
//! - Shortlist cap sensitivity (`2800` vs `2200` vs `1400` vs full `16000`)

#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;
use std::time::Instant;

use glossa_core::lexicon::{GlossaLexicon, UserGlossary, domain};
use glossa_core::tokenizer::{GlossaTokenizer, special};
use glossa_core::weights::{
    AblationPreset, Direction, GlossaWeights, ModelConfig, PackedGlossaWeights,
};
use glossa_core::{DecodeScratch, EncodeScratch, GlossaEngine};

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn bench_engine(
    label: &str,
    eng: &GlossaEngine,
    src_ids: &[u16],
    decode_steps: usize,
    active_vocab: &[u16],
    iters: usize,
) -> (f64, f64, f64, Vec<f32>, Vec<u16>) {
    let cfg = eng.config();
    let mut enc_scratch = EncodeScratch::new();
    let mut dec_scratch = DecodeScratch::new(cfg, src_ids.len(), active_vocab.len());

    // Warmup
    let warm_enc = eng.encode_clause_with_scratch(src_ids, &mut enc_scratch);
    let mut warm_states: Vec<Vec<f32>> = (0..cfg.dec_layers)
        .map(|_| vec![0.0f32; cfg.d_model])
        .collect();
    eng.decode_step_probs_into(
        &warm_enc,
        special::BOS,
        &mut warm_states,
        active_vocab,
        &mut dec_scratch,
    );
    let step0_probs = dec_scratch.probs(active_vocab.len()).to_vec();

    // Measure encode
    let t_enc = Instant::now();
    let mut last_enc = warm_enc;
    for _ in 0..iters {
        last_enc = eng.encode_clause_with_scratch(src_ids, &mut enc_scratch);
    }
    let enc_ms = (t_enc.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // Measure decode (fixed `decode_steps` autoregressive steps with zero-alloc scratch)
    let mut gen_ids = Vec::with_capacity(decode_steps);
    let t_dec = Instant::now();
    for iter in 0..iters {
        let mut states: Vec<Vec<f32>> = (0..cfg.dec_layers)
            .map(|_| vec![0.0f32; cfg.d_model])
            .collect();
        let mut prev = special::BOS;
        if iter == 0 {
            gen_ids.clear();
        }
        for _ in 0..decode_steps {
            eng.decode_step_probs_into(
                &last_enc,
                prev,
                &mut states,
                active_vocab,
                &mut dec_scratch,
            );
            let probs = dec_scratch.probs(active_vocab.len());
            let mut best_i = 0usize;
            let mut best_p = f32::NEG_INFINITY;
            for (i, &p) in probs.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_i = i;
                }
            }
            prev = active_vocab[best_i];
            if iter == 0 {
                gen_ids.push(prev);
            }
        }
    }
    let dec_ms = (t_dec.elapsed().as_secs_f64() * 1000.0) / iters as f64;
    let dec_tok_s = decode_steps as f64 / (dec_ms / 1000.0);
    let total_ms = enc_ms + dec_ms;
    let total_tok_s = decode_steps as f64 / (total_ms / 1000.0);

    println!(
        "  {label:<26} | RAM={:5.2} MB | enc={:6.2} ms | dec={:6.2} ms ({:6.1} tok/s) | total={:6.2} ms ({:6.1} tok/s)",
        eng.weight_memory_bytes() as f64 / 1_048_576.0,
        enc_ms,
        dec_ms,
        dec_tok_s,
        total_ms,
        total_tok_s,
    );
    (enc_ms, dec_tok_s, total_tok_s, step0_probs, gen_ids)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let p1_dir = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        PathBuf::from("work/local_p1/out")
    };

    type TestCase<'a> = (&'a str, &'a str, Option<(&'a str, &'a str)>);
    let test_sentences: [TestCase<'_>; 6] = [
        (
            "Normal tech",
            "The simulation results show that the proposed solution significantly outperforms existing state-of-the-art scheduling solutions.",
            None,
        ),
        (
            "Glossary kernel",
            "The kernel schedules memory allocations at compile time.",
            Some(("kernel", "霜月内核")),
        ),
        (
            "Glossary transformer",
            "The transformer achieved lower perplexity on the benchmark.",
            Some(("transformer", "蓝鲸协议")),
        ),
        (
            "Systems",
            "Rust's borrow checker validates lifetimes at compile time without requiring a garbage collector.",
            None,
        ),
        (
            "News",
            "Global renewable energy capacity grew at a record pace last year as solar and battery costs continued to decline.",
            None,
        ),
        (
            "Long multi-clause",
            "Although large language models achieve impressive results on general translation benchmarks, running them directly inside a web browser remains impractical due to memory bandwidth and download size constraints.",
            None,
        ),
    ];

    // 1. Real Phase-1 v1 (9.79M) benchmark + parity + shortlist sensitivity
    let fp32_path = p1_dir.join("glossa_en2zh_v1_fp32.glm");
    let i8_path = p1_dir.join("glossa_en2zh_v1_i8.glm");
    let glx_path = p1_dir.join("glossa_en2zh_v1.glx");
    let vocab_path = p1_dir.join("vocab_16k.json");

    if fp32_path.exists() && i8_path.exists() && glx_path.exists() && vocab_path.exists() {
        println!("=== 1. Phase-1 v1 (GlossaFull 9.79M) Real Trained Weights ===");
        let t_load_f32 = Instant::now();
        let fp32_bytes = std::fs::read(&fp32_path)?;
        let packed_f32 =
            PackedGlossaWeights::from_glm_bytes(&fp32_bytes).map_err(|e| format!("{e}"))?;
        let load_f32_ms = t_load_f32.elapsed().as_secs_f64() * 1000.0;

        let t_load_i8 = Instant::now();
        let i8_bytes = std::fs::read(&i8_path)?;
        let packed_i8 =
            PackedGlossaWeights::from_glm_bytes(&i8_bytes).map_err(|e| format!("{e}"))?;
        let load_i8_ms = t_load_i8.elapsed().as_secs_f64() * 1000.0;

        let glx_bytes = std::fs::read(&glx_path)?;
        let vocab_json = std::fs::read_to_string(&vocab_path)?;
        let lex = GlossaLexicon::from_bytes(&glx_bytes).map_err(|e| format!("{e}"))?;
        let tok = GlossaTokenizer::from_vocab_json(&vocab_json, packed_i8.config.vocab_size)?;

        println!(
            "Load time: FP32={load_f32_ms:.1} ms ({:.2} MB RAM) | True-INT8={load_i8_ms:.1} ms ({:.2} MB RAM, {:.2}x lower RAM)",
            packed_f32.memory_bytes() as f64 / 1_048_576.0,
            packed_i8.memory_bytes() as f64 / 1_048_576.0,
            packed_f32.memory_bytes() as f64 / packed_i8.memory_bytes() as f64,
        );

        let eng_f32 = GlossaEngine::from_packed(packed_f32, tok.clone(), lex.clone());
        let eng_i8 = GlossaEngine::from_packed(packed_i8, tok.clone(), lex.clone());

        let mut probe_ids = vec![special::TO_ZH, special::CUR];
        probe_ids.extend(tok.encode(
            "The simulation results show that the proposed solution significantly outperforms existing state-of-the-art scheduling solutions.",
        ));
        probe_ids.push(special::EOS);
        let active_full: Vec<u16> = (0..eng_i8.config().vocab_size as u16).collect();
        let active_sl = lex.build_active_vocab(&probe_ids, &[], eng_i8.config().vocab_size, 2800);
        println!(
            "Probe src_len={} | full_vocab={} | shortlist_vocab={}",
            probe_ids.len(),
            active_full.len(),
            active_sl.len()
        );

        let (f32_enc, f32_dec, f32_tot, p_f32_full, g_f32_full) =
            bench_engine("FP32 (shortlist)", &eng_f32, &probe_ids, 24, &active_sl, 5);
        let (i8_enc, i8_dec, i8_tot, p_i8_full, g_i8_full) = bench_engine(
            "True-INT8 SIMD (shortlist)",
            &eng_i8,
            &probe_ids,
            24,
            &active_sl,
            5,
        );

        // Full-vocab step-0 parity check
        let enc_f32 = eng_f32.encode_clause(&probe_ids);
        let enc_i8 = eng_i8.encode_clause(&probe_ids);
        let mut s1: Vec<Vec<f32>> = (0..eng_f32.config().dec_layers)
            .map(|_| vec![0.0; eng_f32.config().d_model])
            .collect();
        let mut s2 = s1.clone();
        let pf = eng_f32.decode_step_probs(&enc_f32, special::BOS, &mut s1, &active_full);
        let pi = eng_i8.decode_step_probs(&enc_i8, special::BOS, &mut s2, &active_full);

        let corr_full = pearson_corr(&pf, &pi);
        let mdiff_full = max_abs_diff(&pf, &pi);
        let corr_sl = pearson_corr(&p_f32_full, &p_i8_full);
        let greedy_agree = g_f32_full
            .iter()
            .zip(g_i8_full.iter())
            .filter(|(a, b)| a == b)
            .count();

        println!(
            "  PARITY (Real Phase-1 v1): full-vocab prob Pearson r = {corr_full:.6} (max_diff={mdiff_full:.5}) | shortlist r = {corr_sl:.6} | 24-step greedy agree = {greedy_agree}/{}",
            g_f32_full.len(),
        );
        println!(
            "  SPEEDUP (True-INT8 vs FP32): enc={:.2}x | dec={:.2}x | total={:.2}x",
            f32_enc / i8_enc,
            i8_dec / f32_dec,
            i8_tot / f32_tot,
        );

        // End-to-end sentence comparison: FP32 vs True-INT8 AND shortlist 2800 vs 2200 vs 1400
        println!(
            "\n=== 2. End-to-End Sentences: FP32(2800) vs INT8(2800) vs INT8(2200) vs INT8(1400) ==="
        );
        let (mut ms_f32, mut toks_f32) = (0.0f64, 0usize);
        let (mut ms_i8_2800, mut toks_i8_2800) = (0.0f64, 0usize);
        let (mut ms_i8_2200, mut toks_i8_2200) = (0.0f64, 0usize);
        let (mut ms_i8_1400, mut toks_i8_1400) = (0.0f64, 0usize);
        let (mut exact_i8_vs_f32, mut exact_2200_vs_2800, mut exact_1400_vs_2800) =
            (0usize, 0usize, 0usize);

        for (name, text, ov) in test_sentences {
            let mut ug = UserGlossary::new();
            let ug_ref = if let Some((k, v)) = ov {
                ug.insert(k, v, domain::GENERAL);
                Some(&ug)
            } else {
                None
            };
            let t0 = Instant::now();
            let o_f32 = eng_f32.translate_document_with_shortlist(text, ug_ref, 2800);
            ms_f32 += t0.elapsed().as_secs_f64() * 1000.0;
            toks_f32 += tok.encode(&o_f32).len().max(1);

            let t1 = Instant::now();
            let o_2800 = eng_i8.translate_document_with_shortlist(text, ug_ref, 2800);
            ms_i8_2800 += t1.elapsed().as_secs_f64() * 1000.0;
            toks_i8_2800 += tok.encode(&o_2800).len().max(1);

            let t2 = Instant::now();
            let o_2200 = eng_i8.translate_document_with_shortlist(text, ug_ref, 2200);
            ms_i8_2200 += t2.elapsed().as_secs_f64() * 1000.0;
            toks_i8_2200 += tok.encode(&o_2200).len().max(1);

            let t3 = Instant::now();
            let o_1400 = eng_i8.translate_document_with_shortlist(text, ug_ref, 1400);
            ms_i8_1400 += t3.elapsed().as_secs_f64() * 1000.0;
            toks_i8_1400 += tok.encode(&o_1400).len().max(1);

            if o_f32 == o_2800 {
                exact_i8_vs_f32 += 1;
            }
            if o_2200 == o_2800 {
                exact_2200_vs_2800 += 1;
            }
            if o_1400 == o_2800 {
                exact_1400_vs_2800 += 1;
            }
            println!("[{name}]");
            println!("  FP32(2800): {o_f32}");
            println!("  INT8(2800): {o_2800}  [eq_fp32={}]", o_f32 == o_2800);
            if o_2200 != o_2800 {
                println!("  INT8(2200): {o_2200}");
            }
            if o_1400 != o_2800 {
                println!("  INT8(1400): {o_1400}");
            }
        }
        println!(
            "  E2E FP32(2800) : {:6.1} ms/sent ({:6.1} tok/s)",
            ms_f32 / 6.0,
            toks_f32 as f64 / (ms_f32 / 1000.0),
        );
        println!(
            "  E2E INT8(2800) : {:6.1} ms/sent ({:6.1} tok/s) | exact_vs_fp32={exact_i8_vs_f32}/6 | speedup={:.2}x",
            ms_i8_2800 / 6.0,
            toks_i8_2800 as f64 / (ms_i8_2800 / 1000.0),
            ms_f32 / ms_i8_2800,
        );
        println!(
            "  E2E INT8(2200) : {:6.1} ms/sent ({:6.1} tok/s) | exact_vs_2800={exact_2200_vs_2800}/6",
            ms_i8_2200 / 6.0,
            toks_i8_2200 as f64 / (ms_i8_2200 / 1000.0),
        );
        println!(
            "  E2E INT8(1400) : {:6.1} ms/sent ({:6.1} tok/s) | exact_vs_2800={exact_1400_vs_2800}/6",
            ms_i8_1400 / 6.0,
            toks_i8_1400 as f64 / (ms_i8_1400 / 1000.0),
        );
    }

    // 3. GlossaV2 (13.92M) synthetic benchmark + parity
    println!("\n=== 3. GlossaV2 (13.92M, 2x4 Looped Enc + 4-layer Pointer-SSRU Dec) ===");
    let v2_cfg = ModelConfig::from_preset(AblationPreset::GlossaV2, Direction::En2Zh);
    let v2_w = GlossaWeights::deterministic_init(v2_cfg, 2026);
    let v2_i8_bytes = v2_w.to_glm_bytes(true);
    let v2_packed_i8 =
        PackedGlossaWeights::from_glm_bytes(&v2_i8_bytes).map_err(|e| format!("{e}"))?;
    let v2_packed_f32 = PackedGlossaWeights::from_f32_weights(v2_w);
    let v2_tok = GlossaTokenizer::minimal(v2_cfg.vocab_size);
    let v2_lex = GlossaLexicon::build(Vec::new(), (0..1400u16).collect(), &[]);

    println!(
        "  Params = {:.2}M | FP32 RAM = {:.2} MB | True-INT8 RAM = {:.2} MB ({:.2}x lower RAM)",
        v2_cfg.exact_param_count() as f64 / 1_000_000.0,
        v2_packed_f32.memory_bytes() as f64 / 1_048_576.0,
        v2_packed_i8.memory_bytes() as f64 / 1_048_576.0,
        v2_packed_f32.memory_bytes() as f64 / v2_packed_i8.memory_bytes() as f64,
    );

    let v2_eng_f32 = GlossaEngine::from_packed(v2_packed_f32, v2_tok.clone(), v2_lex.clone());
    let v2_eng_i8 = GlossaEngine::from_packed(v2_packed_i8, v2_tok.clone(), v2_lex);
    let v2_src: Vec<u16> = (0..28u16).map(|i| 32 + i * 7).collect();
    let v2_active: Vec<u16> = (0..1400u16).collect();

    let (v2_f32_enc, v2_f32_dec, v2_f32_tot, v2_p_f32, v2_g_f32) = bench_engine(
        "V2 FP32 (shortlist 1400)",
        &v2_eng_f32,
        &v2_src,
        24,
        &v2_active,
        3,
    );
    let (v2_i8_enc, v2_i8_dec, v2_i8_tot, v2_p_i8, v2_g_i8) = bench_engine(
        "V2 True-INT8 (1400)",
        &v2_eng_i8,
        &v2_src,
        24,
        &v2_active,
        3,
    );

    let v2_corr = pearson_corr(&v2_p_f32, &v2_p_i8);
    let v2_mdiff = max_abs_diff(&v2_p_f32, &v2_p_i8);
    let v2_agree = v2_g_f32
        .iter()
        .zip(v2_g_i8.iter())
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "  PARITY (GlossaV2): prob Pearson r = {v2_corr:.6} (max_diff={v2_mdiff:.5}) | 24-step greedy agree = {v2_agree}/{}",
        v2_g_f32.len(),
    );
    println!(
        "  SPEEDUP (V2 True-INT8 vs FP32): enc={:.2}x | dec={:.2}x | total={:.2}x",
        v2_f32_enc / v2_i8_enc,
        v2_i8_dec / v2_f32_dec,
        v2_i8_tot / v2_f32_tot,
    );
    Ok(())
}
