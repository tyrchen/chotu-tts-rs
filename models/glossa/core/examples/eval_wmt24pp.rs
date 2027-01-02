//! Pure-Rust clean-room WMT24++ (`en-zh_CN`) chrF, Google Security Notice,
//! Counterfactual Glossary (CF-CSR), and FP32/INT8 parity evaluator for Glossa V1 vs V2.

#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::expect_used, clippy::unwrap_used)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glossa_core::engine::{DEFAULT_MAX_ACTIVE_VOCAB, GlossaEngine};
use glossa_core::lexicon::{GlossaLexicon, UserGlossary, domain};
use glossa_core::tokenizer::{GlossaTokenizer, special};
use glossa_core::weights::PackedGlossaWeights;

const GOOGLE_NOTICE_SENTS: [&str; 11] = [
    "On December 24 and 25, 2026, Google experienced a cyber intrusion into a standalone cloud testing environment hosting Gemini models.",
    "The attacker exploited a vulnerability involving an employee credential to obtain copies of code from versions of two widely available AI models — Gemini 4 Hydrogen and Gemini 4 Carbon.",
    "Our security teams blocked the attacker's access to the testing environment.",
    "There are no signs of model tampering, insider involvement, or unauthorized access to customer, user, or training data.",
    "We have seen no indication that the perpetrator accessed our other models — including our unreleased, next-generation offerings.",
    "Our products and operations continue to operate normally.",
    "We are working with law enforcement to investigate the incident and identify the attacker.",
    "More broadly, we have seen a number of attempts to access, distill, or exfiltrate code of AI models from Google and other AI companies.",
    "To counter these attack campaigns, we combine automated detection, anti-distillation sampling, and rapid account enforcement with the layered controls of Google's Secure AI Framework (SAIF).",
    "Countering fast-moving adversaries targeting leading AI companies requires collective defense.",
    "We'll keep doing our part by sharing threat intelligence, coordinating with partners, restricting misuse, strengthening our defenses, and helping to raise the bar across the industry.",
];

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

fn chrf_corpus(hyps: &[String], refs: &[String]) -> f64 {
    let mut prec_sum = 0.0f64;
    let mut rec_sum = 0.0f64;
    let mut used = 0usize;
    for n in 1..=6 {
        let mut matched = 0usize;
        let mut h_tot = 0usize;
        let mut r_tot = 0usize;
        for (h, r) in hyps.iter().zip(refs.iter()) {
            let hc: Vec<char> = h.chars().filter(|c| !c.is_whitespace()).collect();
            let rc: Vec<char> = r.chars().filter(|c| !c.is_whitespace()).collect();
            if hc.len() < n || rc.len() < n {
                continue;
            }
            let mut h_ng: HashMap<&[char], usize> = HashMap::new();
            for w in hc.windows(n) {
                *h_ng.entry(w).or_insert(0) += 1;
            }
            let mut r_ng: HashMap<&[char], usize> = HashMap::new();
            for w in rc.windows(n) {
                *r_ng.entry(w).or_insert(0) += 1;
            }
            for (k, v) in h_ng {
                if let Some(&rv) = r_ng.get(k) {
                    matched += v.min(rv);
                }
            }
            h_tot += hc.len() - n + 1;
            r_tot += rc.len() - n + 1;
        }
        if h_tot > 0 && r_tot > 0 {
            prec_sum += matched as f64 / h_tot as f64;
            rec_sum += matched as f64 / r_tot as f64;
            used += 1;
        }
    }
    if used == 0 {
        return 0.0;
    }
    let p = prec_sum / used as f64;
    let r = rec_sum / used as f64;
    if p + r == 0.0 {
        return 0.0;
    }
    let b2 = 4.0f64; // beta = 2.0
    100.0 * (1.0 + b2) * p * r / (b2 * p + r)
}

fn load_model_dir(
    dir: &Path,
) -> Result<(GlossaEngine, Option<GlossaEngine>, usize), Box<dyn std::error::Error>> {
    let vocab_path = ["vocab_32k.json", "vocab_24k.json", "vocab_16k.json"]
        .iter()
        .map(|f| dir.join(f))
        .find(|p| p.exists())
        .ok_or("no vocab json found")?;
    let vocab_str = std::fs::read_to_string(&vocab_path)?;
    let glx_path = [
        "glossa_en2zh_v4_1.glx",
        "glossa_en2zh_v4.glx",
        "glossa_en2zh_v3.glx",
        "glossa_en2zh_v2.glx",
        "glossa_en2zh_v1.glx",
    ]
    .iter()
    .map(|f| dir.join(f))
    .find(|p| p.exists())
    .ok_or("no .glx found")?;
    let i8_path = [
        "glossa_en2zh_v4_1_i8.glm",
        "glossa_en2zh_v4_i8.glm",
        "glossa_en2zh_i8.glm",
        "glossa_en2zh_v1_i8.glm",
    ]
    .iter()
    .map(|f| dir.join(f))
    .find(|p| p.exists())
    .ok_or("no i8 .glm found")?;
    let fp32_path = [
        "glossa_en2zh_v4_1_fp32.glm",
        "glossa_en2zh_v4_fp32.glm",
        "glossa_en2zh_fp32.glm",
        "glossa_en2zh_v1_fp32.glm",
    ]
    .iter()
    .map(|f| dir.join(f))
    .find(|p| p.exists());

    let glx_bytes = std::fs::read(&glx_path)?;
    let i8_bytes = std::fs::read(&i8_path)?;
    let w_i8 = PackedGlossaWeights::from_glm_bytes(&i8_bytes).map_err(|e| format!("{e}"))?;
    let lex = GlossaLexicon::from_bytes(&glx_bytes).map_err(|e| format!("{e}"))?;
    let tok = GlossaTokenizer::from_vocab_json(&vocab_str, w_i8.config.vocab_size)?;
    let eng_i8 = GlossaEngine::from_packed(w_i8, tok.clone(), lex.clone());

    let eng_fp32 = if let Some(fp) = fp32_path {
        let b = std::fs::read(&fp)?;
        let w = PackedGlossaWeights::from_glm_bytes(&b).map_err(|e| format!("{e}"))?;
        Some(GlossaEngine::from_packed(w, tok, lex))
    } else {
        None
    };
    Ok((eng_i8, eng_fp32, i8_bytes.len()))
}

fn eval_suite(
    label: &str,
    dir: &Path,
    wmt: &[(String, String)],
    use_proper_nouns: bool,
    max_active_vocab: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let (eng_i8, eng_fp32, i8_bytes) = load_model_dir(dir)?;
    println!(
        "\n======================================================================\n\
         MODEL: {label} | i8={:.2} MB | RAM={:.2} MB | enc={}x{} dec={} d={} | shortlist={} | proper_nouns={}\n\
         ======================================================================",
        i8_bytes as f64 / 1_048_576.0,
        eng_i8.weight_memory_bytes() as f64 / 1_048_576.0,
        eng_i8.config().enc_phys_layers,
        eng_i8.config().enc_loops,
        eng_i8.config().dec_layers,
        eng_i8.config().d_model,
        max_active_vocab,
        use_proper_nouns,
    );

    if let Some(ref fp32) = eng_fp32 {
        let mut probe_ids = vec![special::TO_ZH, special::CUR];
        probe_ids.extend(
            eng_i8
                .tokenizer()
                .encode("The <T>kernel<G>内核</T> schedules memory allocations at compile time."),
        );
        probe_ids.push(special::EOS);
        let ef = fp32.encode_clause(&probe_ids);
        let ei = eng_i8.encode_clause(&probe_ids);
        let active: Vec<u16> = (0..eng_i8.config().vocab_size as u16).collect();
        let mut sf: Vec<Vec<f32>> = (0..eng_i8.config().dec_layers)
            .map(|_| vec![0.0; eng_i8.config().d_model])
            .collect();
        let mut si = sf.clone();
        let pf = fp32.decode_step_probs(&ef, special::BOS, &mut sf, &active);
        let pi = eng_i8.decode_step_probs(&ei, special::BOS, &mut si, &active);
        println!(
            "  FP32 vs INT8 first-step Pearson r = {:.6}",
            pearson_corr(&pf, &pi)
        );
    }

    // 1. WMT24++ n=200 (and n=80 slice matching teacher_shootout_mlx.json)
    let n200 = wmt.len().min(200);
    let mut hyps = Vec::with_capacity(n200);
    let mut refs = Vec::with_capacity(n200);
    let mut total_toks = 0usize;
    let t0 = Instant::now();
    for (src, tgt) in wmt.iter().take(n200) {
        let h =
            eng_i8.translate_document_with_options(src, None, max_active_vocab, use_proper_nouns);
        total_toks += eng_i8.tokenizer().encode(&h).len().max(1);
        hyps.push(h);
        refs.push(tgt.clone());
    }
    let dt = t0.elapsed().as_secs_f64();
    let chrf80 = chrf_corpus(&hyps[..80.min(n200)], &refs[..80.min(n200)]);
    let chrf200 = chrf_corpus(&hyps, &refs);
    let h_chars: usize = hyps.iter().map(|s| s.chars().count()).sum();
    let r_chars: usize = refs.iter().map(|s| s.chars().count()).sum();
    println!(
        "  WMT24++ en-zh_CN: chrF(n=80) = {:.2} | chrF(n={n200}) = {:.2} | len_ratio = {:.3} | {:.1} sent/s ({:.0} tok/s)",
        chrf80,
        chrf200,
        h_chars as f64 / r_chars.max(1) as f64,
        n200 as f64 / dt,
        total_toks as f64 / dt,
    );

    // Print 5 sample WMT24++ translations
    println!("\n  --- Sample WMT24++ (first 5) ---");
    for i in 0..5.min(n200) {
        println!("  [WMT-{:02}] SRC: {}", i + 1, wmt[i].0);
        println!("           HYP: {}", hyps[i]);
        println!("           REF: {}", refs[i]);
    }

    // 2. Counterfactual Glossary Stress Test (CF-CSR)
    let cf_cases = [
        (
            "The kernel schedules memory allocations at compile time.",
            "kernel",
            "霜月内核",
        ),
        (
            "The transformer achieved lower perplexity on the benchmark.",
            "transformer",
            "蓝鲸协议",
        ),
        (
            "The borrow checker validates lifetimes without a garbage collector.",
            "borrow checker",
            "星纹矩阵",
        ),
        (
            "The gradient vanished during early training steps.",
            "gradient",
            "星尘流",
        ),
        (
            "The checkpoint was saved to cloud storage.",
            "checkpoint",
            "琥珀印记",
        ),
    ];
    let mut cf_hits = 0usize;
    println!("\n  --- Counterfactual Glossary (CF-CSR) ---");
    for (src, k, v) in cf_cases {
        let mut ug = UserGlossary::new();
        ug.insert(k, v, domain::GENERAL);
        let out = eng_i8.translate_document_with_options(
            src,
            Some(&ug),
            max_active_vocab,
            use_proper_nouns,
        );
        let hit = out.contains(v);
        if hit {
            cf_hits += 1;
        }
        println!("  [{}] {k}->{v} | {out}", if hit { "PASS" } else { "MISS" });
    }
    println!(
        "  CF-CSR = {cf_hits}/{} ({:.1}%)",
        cf_cases.len(),
        100.0 * cf_hits as f64 / cf_cases.len() as f64
    );

    // 3. Google Gemini Security Notice (11 sentences)
    println!("\n  --- Google Gemini Security Notice (11 sentences) ---");
    let t_gn = Instant::now();
    let mut gn_toks = 0usize;
    let mut gemini_verbatim = 0usize;
    for (idx, sent) in GOOGLE_NOTICE_SENTS.iter().enumerate() {
        let out =
            eng_i8.translate_document_with_options(sent, None, max_active_vocab, use_proper_nouns);
        gn_toks += eng_i8.tokenizer().encode(&out).len().max(1);
        if sent.contains("Gemini") && out.contains("Gemini") {
            gemini_verbatim += 1;
        }
        println!("  [{:02}] {out}", idx + 1);
    }
    let dt_gn = t_gn.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  Google Notice latency: {dt_gn:.1} ms ({:.0} tok/s) | Gemini verbatim: {gemini_verbatim}/2",
        gn_toks as f64 / (dt_gn / 1000.0),
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wmt_text = std::fs::read_to_string("work/wmt24pp_en_zh_clean.tsv")?;
    let wmt: Vec<(String, String)> = wmt_text
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    println!("Loaded {} clean WMT24++ en-zh_CN pairs", wmt.len());

    let args: Vec<String> = std::env::args().collect();
    let v3_dir = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        PathBuf::from("work/v3_release")
    };
    if v3_dir.exists() {
        eval_suite(
            &format!(
                "Glossa V3 ({}, shortlist=3200, proper_nouns=ON)",
                v3_dir.display()
            ),
            &v3_dir,
            &wmt,
            true,
            3200,
        )?;
        eval_suite(
            &format!(
                "Glossa V3 ({}, shortlist=3200, proper_nouns=OFF)",
                v3_dir.display()
            ),
            &v3_dir,
            &wmt,
            false,
            3200,
        )?;
        return Ok(());
    }

    let p1_dir = PathBuf::from("work/local_p1/out");
    let v2_dir = PathBuf::from("work/v2_release");

    if p1_dir.exists() {
        eval_suite(
            "Phase-1 v1 (9.79M / 9.54MB INT8)",
            &p1_dir,
            &wmt,
            false,
            DEFAULT_MAX_ACTIVE_VOCAB,
        )?;
    }
    eval_suite(
        "Glossa V2 (13.92M / 13.52MB INT8, default)",
        &v2_dir,
        &wmt,
        false,
        DEFAULT_MAX_ACTIVE_VOCAB,
    )?;
    eval_suite(
        "Glossa V2 (13.92M / 13.52MB INT8, proper_nouns=ON)",
        &v2_dir,
        &wmt,
        true,
        DEFAULT_MAX_ACTIVE_VOCAB,
    )?;
    eval_suite(
        "Glossa V2 (13.92M / 13.52MB INT8, full vocab 16K)",
        &v2_dir,
        &wmt,
        true,
        16000,
    )?;
    Ok(())
}
