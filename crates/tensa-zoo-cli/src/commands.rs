//! Subcommand implementations for `tz`: `models`, `fetch`, `asr`, `pii`, `translate`, `ocr`,
//! `embed`, and `chat`.

use std::fs;
use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

use bge_zh_core::BgeZhEngine;
use glossa_core::{DecodeMode, GlossaEngine, GlossaLexicon, GlossaTokenizer, PackedGlossaWeights};
use moonshine_tiny_core::MoonshineEngine;
use openmed_pii_core::OpenMedPiiEngine;
use opus_mt_core::OpusMtEngine;
use pp_ocrv5_core::{PpOcrEngine, lines_to_json};
use smollm2_core::{DEFAULT_SYSTEM_PROMPT, SmolLm2Engine};
use tinyasr_core::{AsrDecodeOptions, TinyAsrEngine};

use crate::args::{
    AsrArgs, AsrLang, ChatArgs, EmbedArgs, FetchArgs, ModelsArgs, OcrArgs, PiiArgs, TranslateArgs,
    TranslateEngine,
};
use crate::image::decode_image_rgba;
use crate::wav::decode_wav_mono_16khz;
use crate::weights::{
    MODEL_CATALOG, default_search_dirs, fetch_target, find_in_search_dirs, find_optional_file,
    read_checkpoint_bytes, resolve_cache_dir, resolve_model_file,
};

/// Executes `tz models`.
pub fn cmd_models(args: &ModelsArgs, stdout: &mut impl Write) -> Result<(), String> {
    let search_dirs = default_search_dirs(args.models_dir.as_deref());
    writeln!(
        stdout,
        "{:<24} {:<30} {:<9} {:>9}  PATH",
        "TASK", "MODEL FILE", "STATUS", "SIZE"
    )
    .map_err(io_err)?;
    writeln!(stdout, "{}", "-".repeat(92)).map_err(io_err)?;

    for spec in MODEL_CATALOG {
        let mut names = Vec::with_capacity(1 + spec.fallback_files.len());
        names.push(spec.primary_file);
        names.extend_from_slice(spec.fallback_files);
        if let Some(path) = find_in_search_dirs(&names, &search_dirs) {
            let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let shown_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(spec.primary_file);
            writeln!(
                stdout,
                "{:<24} {:<30} {:<9} {:>9}  {}",
                spec.task,
                shown_name,
                "cached",
                format_size(bytes),
                path.display()
            )
            .map_err(io_err)?;
        } else {
            writeln!(
                stdout,
                "{:<24} {:<30} {:<9} {:>9}  (run `tz fetch {}`)",
                spec.task, spec.primary_file, "missing", "-", spec.alias
            )
            .map_err(io_err)?;
        }
    }
    Ok(())
}

/// Executes `tz fetch`.
pub fn cmd_fetch(args: &FetchArgs, stdout: &mut impl Write) -> Result<(), String> {
    let dest_dir = resolve_cache_dir(args.models_dir.as_deref())?;
    writeln!(stdout, "Target dir: {}", dest_dir.display()).map_err(io_err)?;
    let _ = fetch_target(
        &args.target,
        &dest_dir,
        args.base_url.as_deref(),
        args.dry_run,
        stdout,
    )?;
    Ok(())
}

/// Executes `tz asr`.
pub fn cmd_asr(
    args: &AsrArgs,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), String> {
    let wav_bytes = fs::read(&args.audio_path).map_err(|e| {
        format!(
            "failed to read audio file '{}': {e}",
            args.audio_path.display()
        )
    })?;
    let wav = decode_wav_mono_16khz(&wav_bytes)?;
    let audio_sec = wav.duration_sec();

    match args.lang {
        AsrLang::En => {
            let t_load = Instant::now();
            let path = resolve_model_file(
                &["moonshine_tiny_q4.mshn"],
                "moonshine",
                &args.models,
                None,
                stderr,
            )?;
            let model_bytes = read_checkpoint_bytes(&path)?;
            let engine = MoonshineEngine::from_bytes(&model_bytes).map_err(|e| {
                format!(
                    "failed to load Moonshine checkpoint '{}': {e}",
                    path.display()
                )
            })?;
            let load_ms = t_load.elapsed().as_millis();

            let t_infer = Instant::now();
            if args.json {
                let json = engine.transcribe_json(&wav.samples, 0);
                let infer_s = t_infer.elapsed().as_secs_f64();
                writeln!(stdout, "{json}").map_err(io_err)?;
                write_asr_stats(stderr, "moonshine-tiny", audio_sec, infer_s, load_ms)?;
            } else {
                let out = engine.transcribe_detailed(&wav.samples, 0);
                let infer_s = t_infer.elapsed().as_secs_f64();
                write_text_line(stdout, &out.text)?;
                write_asr_stats(stderr, "moonshine-tiny", audio_sec, infer_s, load_ms)?;
            }
        }
        AsrLang::Zh => {
            let t_load = Instant::now();
            let path = resolve_model_file(
                &["tinyasr_zh_rvq3b.tzf", "tinyasr_zh_rvq3b.tzf.gz"],
                "tinyasr",
                &args.models,
                None,
                stderr,
            )?;
            let model_bytes = read_checkpoint_bytes(&path)?;
            let engine = TinyAsrEngine::from_bytes(&model_bytes).map_err(|e| {
                format!(
                    "failed to load TinyASR checkpoint '{}': {e}",
                    path.display()
                )
            })?;
            let load_ms = t_load.elapsed().as_millis();

            let lang_idx = engine
                .languages()
                .iter()
                .position(|l| l.eq_ignore_ascii_case("zh"))
                .unwrap_or(0);
            let opts = AsrDecodeOptions {
                language: lang_idx,
                ..Default::default()
            };

            let t_infer = Instant::now();
            let res = engine.transcribe(&wav.samples, &opts);
            let infer_s = t_infer.elapsed().as_secs_f64();
            if args.json {
                let mut json = String::with_capacity(res.text.len() + 96);
                json.push_str("{\"text\":\"");
                push_json_escaped(&mut json, &res.text);
                use core::fmt::Write as _;
                let _ = write!(
                    json,
                    "\",\"tokenCount\":{},\"encoderFrames\":{},\"audioSec\":{:.3}}}",
                    res.tokens.len(),
                    res.num_encoder_frames,
                    res.audio_sec
                );
                writeln!(stdout, "{json}").map_err(io_err)?;
            } else {
                write_text_line(stdout, &res.text)?;
            }
            write_asr_stats(stderr, "tinyasr", audio_sec, infer_s, load_ms)?;
        }
    }
    Ok(())
}

/// Executes `tz pii`.
pub fn cmd_pii(
    args: &PiiArgs,
    stdin: &mut impl BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), String> {
    let text = read_text_input(args.input.as_deref(), stdin)?;

    let t_load = Instant::now();
    let path = resolve_model_file(
        &["openmed_pii_33m_q4.pii"],
        "pii",
        &args.models,
        None,
        stderr,
    )?;
    let bytes = read_checkpoint_bytes(&path)?;
    let engine = OpenMedPiiEngine::from_bytes(&bytes).map_err(|e| {
        format!(
            "failed to load OpenMed-PII checkpoint '{}': {e}",
            path.display()
        )
    })?;
    let load_ms = t_load.elapsed().as_millis();

    let t_infer = Instant::now();
    if args.redact && args.json {
        let json = engine.redact_json(&text, args.min_score, args.style);
        let infer_ms = t_infer.elapsed().as_millis();
        writeln!(stdout, "{json}").map_err(io_err)?;
        writeln!(
            stderr,
            "[pii] mode=redact-json infer={infer_ms}ms load={load_ms}ms"
        )
        .map_err(io_err)?;
    } else if args.redact {
        let res = engine.redact(&text, args.min_score, args.style);
        let infer_ms = t_infer.elapsed().as_millis();
        write_text_line(stdout, &res.redacted)?;
        writeln!(
            stderr,
            "[pii] spans={} infer={infer_ms}ms load={load_ms}ms",
            res.spans.len()
        )
        .map_err(io_err)?;
    } else if args.json {
        let json = engine.detect_json(&text, args.min_score);
        let infer_ms = t_infer.elapsed().as_millis();
        writeln!(stdout, "{json}").map_err(io_err)?;
        writeln!(
            stderr,
            "[pii] mode=detect-json infer={infer_ms}ms load={load_ms}ms"
        )
        .map_err(io_err)?;
    } else {
        let spans = engine.detect(&text, args.min_score);
        let infer_ms = t_infer.elapsed().as_millis();
        for span in &spans {
            writeln!(
                stdout,
                "[{}] {:?} (score={:.3}, chars={}..{})",
                span.label.to_ascii_uppercase(),
                span.text,
                span.score,
                span.start,
                span.end
            )
            .map_err(io_err)?;
        }
        writeln!(
            stderr,
            "[pii] spans={} infer={infer_ms}ms load={load_ms}ms",
            spans.len()
        )
        .map_err(io_err)?;
    }

    Ok(())
}

/// Executes `tz translate`.
pub fn cmd_translate(
    args: &TranslateArgs,
    stdin: &mut impl BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), String> {
    let text = read_text_input(args.input.as_deref(), stdin)?;

    match args.engine {
        TranslateEngine::Glossa => {
            let t_load = Instant::now();
            let model_path = resolve_model_file(
                &[
                    "glossa_en2zh_v5_q4_mixed.glm",
                    "glossa_en2zh_v6_q4_mixed.glm",
                ],
                "glossa",
                &args.models,
                None,
                stderr,
            )?;
            let sibling_dir = model_path.parent();
            let mut aux_flags = args.models.clone();
            aux_flags.model_path = None;

            let vocab_path = resolve_model_file(
                &["glossa_vocab_32k.json"],
                "glossa",
                &aux_flags,
                sibling_dir,
                stderr,
            )?;
            let lexicon_path = find_optional_file(
                &["glossa_en2zh_v5_6.glx", "glossa_en2zh_v5_5.glx"],
                &aux_flags,
                sibling_dir,
            );

            let glm_bytes = read_checkpoint_bytes(&model_path)?;
            let mut weights = PackedGlossaWeights::from_glm_bytes(&glm_bytes).map_err(|e| {
                format!(
                    "failed to load Glossa weights '{}': {e}",
                    model_path.display()
                )
            })?;
            if weights.is_quantized_q4() {
                weights.unpack_q4_to_i8();
            }
            let vocab_json = fs::read_to_string(&vocab_path).map_err(|e| {
                format!(
                    "failed to read Glossa vocab '{}': {e}",
                    vocab_path.display()
                )
            })?;
            let tokenizer =
                GlossaTokenizer::from_vocab_json(&vocab_json, weights.config.vocab_size)
                    .map_err(|e| format!("invalid Glossa vocab '{}': {e}", vocab_path.display()))?;
            let lexicon = match lexicon_path {
                Some(ref p) => {
                    let glx_bytes = read_checkpoint_bytes(p)?;
                    GlossaLexicon::from_bytes(&glx_bytes)
                        .map_err(|e| format!("invalid Glossa lexicon '{}': {e}", p.display()))?
                }
                None => GlossaLexicon::default(),
            };
            let engine = GlossaEngine::from_packed(weights, tokenizer, lexicon);
            let load_ms = t_load.elapsed().as_millis();

            let t_infer = Instant::now();
            let is_uni = engine.tokenizer().is_unigram();
            let max_active = if is_uni {
                3200
            } else {
                glossa_core::engine::DEFAULT_MAX_ACTIVE_VOCAB
            };
            let translated = engine.translate_document_with_mode(
                &text,
                None,
                max_active,
                is_uni,
                DecodeMode::Greedy,
                false,
            );
            let infer_ms = t_infer.elapsed().as_millis();

            write_text_line(stdout, &translated)?;
            writeln!(
                stderr,
                "[translate] engine=glossa lex={} infer={infer_ms}ms load={load_ms}ms",
                if lexicon_path.is_some() { "on" } else { "off" }
            )
            .map_err(io_err)?;
        }
        TranslateEngine::OpusMt => {
            let t_load = Instant::now();
            let path = resolve_model_file(
                &["opus_mt_en_zh_q4.omt"],
                "opus-mt",
                &args.models,
                None,
                stderr,
            )?;
            let bytes = read_checkpoint_bytes(&path)?;
            let engine = OpusMtEngine::from_bytes(&bytes).map_err(|e| {
                format!(
                    "failed to load OPUS-MT checkpoint '{}': {e}",
                    path.display()
                )
            })?;
            let load_ms = t_load.elapsed().as_millis();

            let t_infer = Instant::now();
            let translated = translate_multiline_opus(&engine, &text);
            let infer_ms = t_infer.elapsed().as_millis();

            write_text_line(stdout, &translated)?;
            writeln!(
                stderr,
                "[translate] engine=opus-mt infer={infer_ms}ms load={load_ms}ms"
            )
            .map_err(io_err)?;
        }
    }

    Ok(())
}

fn translate_multiline_opus(engine: &OpusMtEngine, text: &str) -> String {
    if !text.contains('\n') {
        return engine.translate(text.trim());
    }
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            out.push(String::new());
        } else {
            out.push(engine.translate(trimmed));
        }
    }
    out.join("\n")
}

/// Executes `tz ocr`.
pub fn cmd_ocr(
    args: &OcrArgs,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), String> {
    let img_bytes = fs::read(&args.image_path).map_err(|e| {
        format!(
            "failed to read image file '{}': {e}",
            args.image_path.display()
        )
    })?;
    let img = decode_image_rgba(&img_bytes)?;

    let t_load = Instant::now();
    let path = resolve_model_file(
        &["pp_ocrv5_mobile_i8.pocr"],
        "ocr",
        &args.models,
        None,
        stderr,
    )?;
    let bytes = read_checkpoint_bytes(&path)?;
    let engine = PpOcrEngine::from_bytes(&bytes).map_err(|e| {
        format!(
            "failed to load PP-OCRv5 checkpoint '{}': {e}",
            path.display()
        )
    })?;
    let load_ms = t_load.elapsed().as_millis();

    let t_infer = Instant::now();
    let lines = engine
        .recognize_rgba(&img.rgba, img.width as usize, img.height as usize)
        .map_err(|e| format!("ocr inference failed: {e}"))?;
    let infer_ms = t_infer.elapsed().as_millis();

    if args.json {
        writeln!(stdout, "{}", lines_to_json(&lines)).map_err(io_err)?;
    } else {
        for line in &lines {
            writeln!(stdout, "{}", line.text).map_err(io_err)?;
        }
    }

    writeln!(
        stderr,
        "[ocr] image={}x{} lines={} infer={infer_ms}ms load={load_ms}ms",
        img.width,
        img.height,
        lines.len()
    )
    .map_err(io_err)?;
    Ok(())
}

/// Executes `tz embed`.
pub fn cmd_embed(
    args: &EmbedArgs,
    stdin: &mut impl BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), String> {
    let text1 = read_text_input(args.input.as_deref(), stdin)?;
    let text2 = match args.compare.as_deref() {
        Some(spec) => Some(read_inline_or_file(spec)?),
        None => None,
    };

    let t_load = Instant::now();
    let path = resolve_model_file(
        &["bge_small_zh_v15_q4.bge"],
        "embed",
        &args.models,
        None,
        stderr,
    )?;
    let bytes = read_checkpoint_bytes(&path)?;
    let engine = BgeZhEngine::from_bytes(&bytes)
        .map_err(|e| format!("failed to load BGE-zh checkpoint '{}': {e}", path.display()))?;
    let load_ms = t_load.elapsed().as_millis();

    let t_infer = Instant::now();
    let emb1 = engine.embed(&text1, args.max_len);
    if let Some(other) = text2 {
        let emb2 = engine.embed(&other, args.max_len);
        let sim = BgeZhEngine::cosine_similarity(&emb1, &emb2);
        let infer_ms = t_infer.elapsed().as_millis();
        if args.json {
            writeln!(stdout, "{{\"similarity\":{sim:.6},\"dim\":{}}}", emb1.len())
                .map_err(io_err)?;
        } else {
            writeln!(stdout, "{sim:.6}").map_err(io_err)?;
        }
        writeln!(
            stderr,
            "[embed] dim={} cosine_similarity={sim:.6} infer={infer_ms}ms load={load_ms}ms",
            emb1.len()
        )
        .map_err(io_err)?;
    } else {
        let infer_ms = t_infer.elapsed().as_millis();
        write!(stdout, "[").map_err(io_err)?;
        for (i, &v) in emb1.iter().enumerate() {
            if i > 0 {
                write!(stdout, ",").map_err(io_err)?;
            }
            write!(stdout, "{v:.6}").map_err(io_err)?;
        }
        writeln!(stdout, "]").map_err(io_err)?;
        writeln!(
            stderr,
            "[embed] dim={} infer={infer_ms}ms load={load_ms}ms",
            emb1.len()
        )
        .map_err(io_err)?;
    }

    Ok(())
}

/// Executes `tz chat` in streaming one-shot or interactive REPL mode.
pub fn cmd_chat(
    args: &ChatArgs,
    stdin: &mut impl BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), String> {
    let t_load = Instant::now();
    let path = resolve_model_file(
        &["smollm2_135m_instruct_q4.sllm"],
        "chat",
        &args.models,
        None,
        stderr,
    )?;
    let bytes = read_checkpoint_bytes(&path)?;
    let mut engine = SmolLm2Engine::from_bytes(&bytes).map_err(|e| {
        format!(
            "failed to load SmolLM2 checkpoint '{}': {e}",
            path.display()
        )
    })?;
    let load_ms = t_load.elapsed().as_millis();

    let system = args.system.as_deref().unwrap_or(DEFAULT_SYSTEM_PROMPT);
    let mut rng = SplitMix64::new(args.seed);

    if let Some(prompt) = args.prompt.as_deref() {
        let _ = engine.chat_start(system, prompt);
        let (toks, infer_s) = stream_assistant_turn(
            &mut engine,
            args.max_tokens,
            args.temp,
            args.top_k,
            args.top_p,
            &mut rng,
            stdout,
        )?;
        writeln!(stdout).map_err(io_err)?;
        let tok_s = if infer_s > 0.0 {
            toks as f64 / infer_s
        } else {
            0.0
        };
        writeln!(
            stderr,
            "[chat] tokens={toks} infer={:.0}ms ({tok_s:.1} tok/s) load={load_ms}ms",
            infer_s * 1000.0
        )
        .map_err(io_err)?;
        return Ok(());
    }

    writeln!(
        stderr,
        "SmolLM2-135M interactive chat (load={load_ms}ms). Type 'exit', 'quit', or '/reset'."
    )
    .map_err(io_err)?;

    let mut line = String::new();
    let mut first_turn = true;
    loop {
        write!(stderr, "> ").map_err(io_err)?;
        stderr.flush().map_err(io_err)?;
        line.clear();
        let n = stdin
            .read_line(&mut line)
            .map_err(|e| format!("failed reading chat input: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("exit") || trimmed.eq_ignore_ascii_case("quit") {
            break;
        }
        if trimmed == "/reset" {
            engine.reset();
            first_turn = true;
            writeln!(stderr, "[chat] conversation reset").map_err(io_err)?;
            continue;
        }

        if first_turn {
            let _ = engine.chat_start(system, trimmed);
            first_turn = false;
        } else {
            let _ = engine.chat_continue(trimmed);
        }

        let (toks, infer_s) = stream_assistant_turn(
            &mut engine,
            args.max_tokens,
            args.temp,
            args.top_k,
            args.top_p,
            &mut rng,
            stdout,
        )?;
        writeln!(stdout).map_err(io_err)?;
        stdout.flush().map_err(io_err)?;
        let tok_s = if infer_s > 0.0 {
            toks as f64 / infer_s
        } else {
            0.0
        };
        writeln!(
            stderr,
            "[chat] tokens={toks} infer={:.0}ms ({tok_s:.1} tok/s) kv={}",
            infer_s * 1000.0,
            engine.cached_len()
        )
        .map_err(io_err)?;
    }

    Ok(())
}

fn stream_assistant_turn(
    engine: &mut SmolLm2Engine,
    max_tokens: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
    stdout: &mut impl Write,
) -> Result<(usize, f64), String> {
    let eos = engine.eos_token_id();
    let eot = engine.eot_token_id();
    let max_pos = engine.max_position_embeddings();

    let mut gen_ids = Vec::with_capacity(max_tokens.min(256));
    let mut printed_bytes = 0usize;
    let t0 = Instant::now();

    for _ in 0..max_tokens {
        if engine.cached_len() >= max_pos {
            break;
        }
        let u01 = rng.next_f32_unit();
        let next_id = engine.generate_next_token(temp, top_k, top_p, u01);
        if next_id == eos || next_id == eot {
            break;
        }
        gen_ids.push(next_id);

        let decoded = engine.decode_ids(&gen_ids);
        // Hold back incomplete trailing multi-byte UTF-8 replacement sequences until the next byte arrives.
        if !decoded.ends_with('\u{FFFD}') && decoded.len() > printed_bytes {
            stdout
                .write_all(&decoded.as_bytes()[printed_bytes..])
                .map_err(io_err)?;
            stdout.flush().map_err(io_err)?;
            printed_bytes = decoded.len();
        }
    }

    let final_decoded = engine.decode_ids(&gen_ids);
    if final_decoded.len() > printed_bytes {
        stdout
            .write_all(&final_decoded.as_bytes()[printed_bytes..])
            .map_err(io_err)?;
        stdout.flush().map_err(io_err)?;
    }

    Ok((gen_ids.len(), t0.elapsed().as_secs_f64()))
}

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32_unit(&mut self) -> f32 {
        // Uniform in [0.0, 1.0) using top 24 bits.
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

fn read_text_input(spec: Option<&str>, stdin: &mut impl BufRead) -> Result<String, String> {
    match spec {
        None | Some("-") => {
            let mut buf = String::new();
            stdin
                .read_to_string(&mut buf)
                .map_err(|e| format!("failed to read stdin: {e}"))?;
            Ok(buf)
        }
        Some(other) => read_inline_or_file(other),
    }
}

fn read_inline_or_file(spec: &str) -> Result<String, String> {
    let path = Path::new(spec);
    if path.is_file() {
        fs::read_to_string(path).map_err(|e| format!("failed to read file '{spec}': {e}"))
    } else {
        Ok(spec.to_owned())
    }
}

fn write_text_line(stdout: &mut impl Write, text: &str) -> Result<(), String> {
    stdout.write_all(text.as_bytes()).map_err(io_err)?;
    if !text.ends_with('\n') {
        stdout.write_all(b"\n").map_err(io_err)?;
    }
    Ok(())
}

fn write_asr_stats(
    stderr: &mut impl Write,
    engine: &str,
    audio_sec: f32,
    infer_s: f64,
    load_ms: u128,
) -> Result<(), String> {
    let rtf = if audio_sec > 1e-6 {
        infer_s / f64::from(audio_sec)
    } else {
        0.0
    };
    writeln!(
        stderr,
        "[asr] engine={engine} audio={audio_sec:.2}s infer={:.0}ms rtf={rtf:.3}x load={load_ms}ms",
        infer_s * 1000.0
    )
    .map_err(io_err)
}

fn format_size(bytes: u64) -> String {
    if bytes >= 1_048_576 {
        format!("{:.2} MiB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let b = c as usize;
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) & 0xf] as char);
                out.push(HEX[b & 0xf] as char);
            }
            c => out.push(c),
        }
    }
}

fn io_err(e: std::io::Error) -> String {
    format!("I/O error: {e}")
}
