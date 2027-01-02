//! Pure-Rust `glossa` CLI — Markdown translator, `.glx` lexicon extender, and `chrF` evaluator.
//!
//! Zero third-party dependencies beyond `glossa-core`. Supports single-file, stdin/stdout, and
//! multi-threaded recursive directory Markdown translation sharing one immutable `GlossaEngine`
//! across worker threads via `std::thread::scope`.

#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::print_stderr)]

mod args;
mod chrf;
mod glx;
mod models;
mod translate;

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use args::{Command, EvalChrfArgs, LexiconInspectArgs, TranslateArgs, help_text, parse_args};
use chrf::{evaluate_corpus, parse_eval_tsv};
use glx::{extend_glx_file, format_domain_mask, unpack_glx};
use models::{load_engine, load_optional_glossary, resolve_model_paths};
use translate::{count_output_chars, translate_directory, translate_document_parallel};

fn main() -> ExitCode {
    match run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run<I, S>(iter: I) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    match parse_args(iter)? {
        Command::Help(topic) => {
            println!("{}", help_text(topic));
            Ok(())
        }
        Command::Version => {
            println!("glossa {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Translate(t) => cmd_translate(&t),
        Command::LexiconExtend(ext) => {
            let stats = extend_glx_file(&ext.base_glx, &ext.terms_tsv, &ext.output)?;
            eprintln!(
                "Extended {} -> {} ({} bytes): base={}, added={}, updated={}, total={}, core_vocab={}, shortlist_rows={}",
                ext.base_glx.display(),
                ext.output.display(),
                stats.output_bytes,
                stats.base_entries,
                stats.added_entries,
                stats.updated_entries,
                stats.total_entries,
                stats.core_vocab_len,
                stats.shortlist_rows_len,
            );
            Ok(())
        }
        Command::LexiconInspect(insp) => cmd_lexicon_inspect(&insp),
        Command::EvalChrf(ev) => cmd_eval_chrf(&ev),
    }
}

fn cmd_translate(args: &TranslateArgs) -> Result<(), String> {
    let t_load = Instant::now();
    let paths = resolve_model_paths(&args.models)?;
    let engine = load_engine(&paths)?;
    let glossary = load_optional_glossary(args.models.glossary.as_deref())?;
    let load_ms = t_load.elapsed().as_millis();

    if args.input == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        let t0 = Instant::now();
        let translated = translate_document_parallel(
            &engine,
            &buf,
            glossary.as_ref(),
            args.mode,
            args.prev_context,
            args.jobs,
        );
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        write_output_text(args.output.as_deref(), &translated)?;
        if args.output.is_some() {
            let (_, cjk) = count_output_chars(&translated);
            eprintln!(
                "Translated stdin in {:.2}s (load {load_ms}ms, {cjk} zh-chars, {:.0} zh-chars/s, jobs={})",
                elapsed,
                cjk as f64 / elapsed,
                args.jobs
            );
        }
        return Ok(());
    }

    let in_path = Path::new(&args.input);
    if !in_path.exists() {
        return Err(format!(
            "input path does not exist: '{}'",
            in_path.display()
        ));
    }

    if in_path.is_dir() {
        if !args.in_place && args.output.is_none() {
            return Err("directory input requires either `-o <OUT_DIR>` or `--in-place`".into());
        }
        let t0 = Instant::now();
        let stats = translate_directory(
            &engine,
            in_path,
            args.output.as_deref(),
            glossary.as_ref(),
            args.mode,
            args.prev_context,
            args.jobs,
        )?;
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        eprintln!(
            "Translated {} file(s) in {:.2}s (load {load_ms}ms, {} zh-chars, {:.0} zh-chars/s, jobs={})",
            stats.files,
            elapsed,
            stats.cjk_chars,
            stats.cjk_chars as f64 / elapsed,
            args.jobs
        );
        return Ok(());
    }

    let input_text = fs::read_to_string(in_path)
        .map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;
    let t0 = Instant::now();
    let translated = translate_document_parallel(
        &engine,
        &input_text,
        glossary.as_ref(),
        args.mode,
        args.prev_context,
        args.jobs,
    );
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let target = if args.in_place {
        Some(in_path)
    } else {
        args.output.as_deref()
    };
    write_output_text(target, &translated)?;
    if let Some(dst) = target {
        let (_, cjk) = count_output_chars(&translated);
        eprintln!(
            "Translated {} -> {} in {:.2}s (load {load_ms}ms, {cjk} zh-chars, {:.0} zh-chars/s, jobs={})",
            in_path.display(),
            dst.display(),
            elapsed,
            cjk as f64 / elapsed,
            args.jobs
        );
    }
    Ok(())
}

fn cmd_lexicon_inspect(args: &LexiconInspectArgs) -> Result<(), String> {
    let bytes = fs::read(&args.glx_path)
        .map_err(|e| format!("failed to read '{}': {e}", args.glx_path.display()))?;
    let raw = unpack_glx(&bytes)?;
    eprintln!(
        "{}: {} bytes, entries={}, core_vocab={}, shortlist_rows={}",
        args.glx_path.display(),
        bytes.len(),
        raw.entries.len(),
        raw.core_vocab.len(),
        raw.shortlist_rows.len()
    );
    if args.dump_entries {
        let mut stdout = io::stdout().lock();
        for e in &raw.entries {
            let alt = e.target_alt.as_deref().unwrap_or("");
            let mask = format_domain_mask(e.domain_mask);
            writeln!(
                stdout,
                "{}\t{}\t{}\t{}",
                e.source, e.target_primary, alt, mask
            )
            .map_err(|err| format!("failed writing stdout: {err}"))?;
        }
    }
    Ok(())
}

fn cmd_eval_chrf(args: &EvalChrfArgs) -> Result<(), String> {
    let t_load = Instant::now();
    let paths = resolve_model_paths(&args.models)?;
    let engine = load_engine(&paths)?;
    let glossary = load_optional_glossary(args.models.glossary.as_deref())?;
    let load_ms = t_load.elapsed().as_millis();

    let tsv = fs::read_to_string(&args.tsv_path)
        .map_err(|e| format!("failed to read TSV '{}': {e}", args.tsv_path.display()))?;
    let samples = parse_eval_tsv(&tsv, args.max_samples)?;
    if samples.is_empty() {
        return Err(format!(
            "no valid `en\\tzh` rows found in '{}'",
            args.tsv_path.display()
        ));
    }

    let t0 = Instant::now();
    let (report, _hyps) = evaluate_corpus(
        &engine,
        &samples,
        glossary.as_ref(),
        args.mode,
        args.prev_context,
        args.jobs,
    );
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);

    println!(
        "samples={} mode={:?} corpus_chrF={:.2} mean_sent_chrF={:.2} chars={} elapsed={:.2}s speed={:.1} chars/s ({:.2} samples/s) load={}ms jobs={}",
        report.samples,
        args.mode,
        report.corpus_chrf,
        report.mean_sentence_chrf,
        report.total_hyp_chars,
        elapsed,
        report.total_hyp_chars as f64 / elapsed,
        report.samples as f64 / elapsed,
        load_ms,
        args.jobs,
    );
    Ok(())
}

fn write_output_text(dest: Option<&Path>, text: &str) -> Result<(), String> {
    match dest {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed to create directory '{}': {e}", parent.display())
                })?;
            }
            fs::write(path, text).map_err(|e| format!("failed to write '{}': {e}", path.display()))
        }
        None => {
            let mut stdout = io::stdout().lock();
            stdout
                .write_all(text.as_bytes())
                .map_err(|e| format!("failed to write stdout: {e}"))?;
            if !text.ends_with('\n') {
                stdout
                    .write_all(b"\n")
                    .map_err(|e| format!("failed to write newline: {e}"))?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossa_core::lexicon::domain;
    use glossa_core::{
        AblationPreset, DecodeMode, Direction, GlossaEngine, GlossaLexicon, GlossaTokenizer,
        GlossaWeights, LexiconEntry, ModelConfig,
    };
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    // Compile-time guarantee: GlossaEngine can be shared across std::thread::scope without cloning.
    const _: fn() = || {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GlossaEngine>();
    };

    fn tiny_smoke_engine() -> GlossaEngine {
        let cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        let weights = GlossaWeights::deterministic_init(cfg, 42);
        let tokenizer = GlossaTokenizer::minimal(cfg.vocab_size);
        let lexicon = GlossaLexicon::build(
            vec![LexiconEntry {
                source: "borrow checker".into(),
                target_primary: "借用检查器".into(),
                target_alt: None,
                domain_mask: domain::SYSTEMS | domain::GENERAL,
            }],
            vec![0, 1, 2, 100, 101],
            &[vec![10, 11], vec![20, 21]],
        );
        GlossaEngine::new(weights, tokenizer, lexicon)
    }

    fn temp_dir(label: &str) -> Result<PathBuf, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| format!("clock error: {e}"))?
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "glossa_cli_test_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).map_err(|e| format!("mkdir failed: {e}"))?;
        Ok(dir)
    }

    #[test]
    fn parse_args_translate_lexicon_and_eval() -> Result<(), String> {
        let cmd = parse_args([
            "translate",
            "docs/guide.md",
            "-o",
            "out/guide.zh.md",
            "--mode",
            "beam2",
            "--jobs",
            "3",
            "--glossary",
            "terms.tsv",
        ])?;
        match cmd {
            Command::Translate(t) => {
                assert_eq!(t.input, "docs/guide.md");
                assert_eq!(t.output, Some(PathBuf::from("out/guide.zh.md")));
                assert_eq!(t.mode, DecodeMode::Beam2);
                assert_eq!(t.jobs, 3);
                assert_eq!(t.models.glossary, Some(PathBuf::from("terms.tsv")));
                assert!(!t.in_place);
            }
            other => return Err(format!("unexpected command: {other:?}")),
        }

        let ext = parse_args([
            "lexicon",
            "extend",
            "base.glx",
            "--terms",
            "extra.tsv",
            "-o",
            "out.glx",
        ])?;
        match ext {
            Command::LexiconExtend(e) => {
                assert_eq!(e.base_glx, PathBuf::from("base.glx"));
                assert_eq!(e.terms_tsv, PathBuf::from("extra.tsv"));
                assert_eq!(e.output, PathBuf::from("out.glx"));
            }
            other => return Err(format!("unexpected command: {other:?}")),
        }

        let ev = parse_args([
            "eval-chrf",
            "wmt24pp.tsv",
            "--max-samples=50",
            "--mode=auto",
            "-j",
            "2",
        ])?;
        match ev {
            Command::EvalChrf(e) => {
                assert_eq!(e.tsv_path, PathBuf::from("wmt24pp.tsv"));
                assert_eq!(e.max_samples, Some(50));
                assert_eq!(e.mode, DecodeMode::Auto);
                assert_eq!(e.jobs, 2);
            }
            other => return Err(format!("unexpected command: {other:?}")),
        }

        // Error cases
        assert!(parse_args(["translate", "-", "--in-place"]).is_err());
        assert!(parse_args(["translate", "a.md", "-o", "b.md", "--in-place"]).is_err());
        assert!(parse_args(["translate", "a.md", "--mode", "invalid"]).is_err());
        assert!(parse_args(["translate", "a.md", "--jobs", "0"]).is_err());
        Ok(())
    }

    #[test]
    fn tsv_glossary_loading_ignores_comments_and_blanks() -> Result<(), String> {
        let tsv = "\
# Project glossary
  
work-stealing\t工作窃取
borrow checker\t借用检查器\tSYSTEMS|AI_ML
";
        let g = models::parse_user_glossary_tsv(tsv)?;
        assert_eq!(g.len(), 2);
        let e1 = g
            .get("work-stealing")
            .ok_or_else(|| String::from("missing work-stealing"))?;
        assert_eq!(e1.target_primary, "工作窃取");
        assert_eq!(e1.domain_mask, domain::GENERAL);

        let e2 = g
            .get("borrow checker")
            .ok_or_else(|| String::from("missing borrow checker"))?;
        assert_eq!(e2.target_primary, "借用检查器");
        assert_eq!(e2.domain_mask, domain::SYSTEMS | domain::AI_ML);
        Ok(())
    }

    #[test]
    fn glx_extend_preserves_shortlist_and_merges_terms() -> Result<(), String> {
        let base = GlossaLexicon::build(
            vec![
                LexiconEntry {
                    source: "kernel".into(),
                    target_primary: "内核".into(),
                    target_alt: Some("核函数".into()),
                    domain_mask: domain::SYSTEMS | domain::AI_ML,
                },
                LexiconEntry {
                    source: "worktree".into(),
                    target_primary: "工作树".into(),
                    target_alt: None,
                    domain_mask: domain::SYSTEMS,
                },
            ],
            vec![0, 1, 2, 500, 1200],
            &[vec![10, 11, 12], vec![20, 21], vec![30]],
        );
        let base_bytes = base.to_bytes();

        let terms_tsv = "\
# v5.6 extra idioms
deliberate practice\t刻意练习\t\tSYSTEMS|AI_ML|CLOUD_WEB|GENERAL
worktree\t工作区树\t\tTECH
tail latency\t尾延迟\t\tSYSTEMS|CLOUD_WEB
";
        let extra = glx::parse_terms_tsv(terms_tsv)?;
        let (out_bytes, stats) = glx::extend_glx_bytes(&base_bytes, extra)?;
        assert_eq!(stats.base_entries, 2);
        assert_eq!(stats.added_entries, 2);
        assert_eq!(stats.updated_entries, 1);
        assert_eq!(stats.total_entries, 4);
        assert_eq!(stats.core_vocab_len, 5);
        assert_eq!(stats.shortlist_rows_len, 3);

        let reloaded =
            GlossaLexicon::from_bytes(&out_bytes).map_err(|e| format!("reload failed: {e}"))?;
        assert_eq!(reloaded.len(), 4);
        assert_eq!(reloaded.core_vocab(), &[0, 1, 2, 500, 1200]);
        assert_eq!(reloaded.shortlist_for(0), &[10, 11, 12]);
        assert_eq!(reloaded.shortlist_for(1), &[20, 21]);
        assert_eq!(reloaded.shortlist_for(2), &[30]);
        assert_eq!(
            reloaded
                .get("deliberate practice")
                .map(|e| e.target_primary.as_str()),
            Some("刻意练习")
        );
        assert_eq!(
            reloaded.get("worktree").map(|e| e.target_primary.as_str()),
            Some("工作区树")
        );
        assert_eq!(
            reloaded.get("kernel").and_then(|e| e.target_alt.as_deref()),
            Some("核函数")
        );
        Ok(())
    }

    #[test]
    fn chrf_calculation_matches_exact_partial_and_corpus() {
        let exact = chrf::sentence_chrf("内核调度任务。", "内核调度任务。");
        assert!((exact - 100.0).abs() < 1e-6);

        let ws_ignored = chrf::sentence_chrf("内核 调度 任务。", "内核调度任务。");
        assert!((ws_ignored - 100.0).abs() < 1e-6);

        let partial = chrf::sentence_chrf("内核任务。", "内核调度任务。");
        assert!(partial > 20.0 && partial < 90.0);

        let zero = chrf::sentence_chrf("", "内核调度任务。");
        assert!((zero - 0.0).abs() < 1e-6);

        let report = chrf::compute_chrf_report(
            &[String::from("内核调度任务。"), String::from("内存安全")],
            &[String::from("内核调度任务。"), String::from("内存安全")],
        );
        assert_eq!(report.samples, 2);
        assert!((report.corpus_chrf - 100.0).abs() < 1e-6);
        assert!((report.mean_sentence_chrf - 100.0).abs() < 1e-6);
    }

    #[test]
    fn markdown_section_split_is_lossless_and_respects_fences() {
        let doc = "\
---
title: Hello
---

Intro line.

## Section One

```markdown
## Not a real heading inside fence
```

Body one.

## Section Two

Body two.
";
        let parts = translate::split_markdown_sections(doc);
        assert_eq!(parts.len(), 3);
        let reconstructed: String = parts.iter().map(|(b, s)| format!("{b}{s}")).collect();
        assert_eq!(reconstructed, doc);
        assert!(parts[0].0.starts_with("---\ntitle: Hello\n---"));
        assert!(parts[1].0.contains("## Not a real heading inside fence"));
    }

    #[test]
    fn tiny_smoke_translates_markdown_file_and_directory_structure() -> Result<(), String> {
        let engine = tiny_smoke_engine();
        let src_doc = "\
---
slug: smoke-test
title: Smoke Test
---

# Heading

```rust
fn main() { let x = 42; }
```

Simple sentence with `inline_code`.
";
        let out_single =
            translate_document_parallel(&engine, src_doc, None, DecodeMode::Greedy, false, 2);
        assert!(out_single.contains("slug: smoke-test"));
        assert!(out_single.contains("fn main() { let x = 42; }"));
        assert!(out_single.contains("`inline_code`"));

        let root = temp_dir("dir_tree")?;
        let in_dir = root.join("in");
        let sub_dir = in_dir.join("nested");
        let out_dir = root.join("out");
        fs::create_dir_all(&sub_dir).map_err(|e| format!("mkdir: {e}"))?;
        fs::write(in_dir.join("a.md"), src_doc).map_err(|e| format!("write a: {e}"))?;
        fs::write(sub_dir.join("b.md"), src_doc).map_err(|e| format!("write b: {e}"))?;
        fs::write(sub_dir.join("ignore.txt"), "plain").map_err(|e| format!("write txt: {e}"))?;

        let stats = translate_directory(
            &engine,
            &in_dir,
            Some(&out_dir),
            None,
            DecodeMode::Greedy,
            false,
            2,
        )?;
        assert_eq!(stats.files, 2);
        assert!(out_dir.join("a.md").is_file());
        assert!(out_dir.join("nested").join("b.md").is_file());
        assert!(!out_dir.join("nested").join("ignore.txt").exists());

        let b_out = fs::read_to_string(out_dir.join("nested").join("b.md"))
            .map_err(|e| format!("read b_out: {e}"))?;
        assert!(b_out.contains("fn main() { let x = 42; }"));

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }
}
