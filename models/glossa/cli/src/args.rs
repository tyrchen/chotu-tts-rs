//! Pure-Rust, zero-dependency CLI argument parser for `glossa`.

use std::path::PathBuf;

use glossa_core::DecodeMode;

/// Top-level parsed CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Translate a single Markdown/text file, stdin (`-`), or a directory of `.md` files.
    Translate(TranslateArgs),
    /// Translate text from the macOS clipboard (`pbpaste`), optionally writing back via `pbcopy`.
    Clip(ClipArgs),
    /// Extend an existing `.glx` v1 lexicon with extra TSV entries while preserving its CSR shortlist.
    LexiconExtend(LexiconExtendArgs),
    /// Print summary metadata (and optional entries) from an existing `.glx` file.
    LexiconInspect(LexiconInspectArgs),
    /// Evaluate corpus-level and sentence-level chrF (`n=1..=6`, `beta=2`) on an `en\tzh` TSV file.
    EvalChrf(EvalChrfArgs),
    /// Display top-level or subcommand help text.
    Help(HelpTopic),
    /// Display CLI version.
    Version,
}

/// Help topic requested by `--help` / `-h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpTopic {
    /// Top-level usage overview.
    Root,
    /// `glossa translate` usage.
    Translate,
    /// `glossa clip` usage.
    Clip,
    /// `glossa lexicon` usage.
    Lexicon,
    /// `glossa eval-chrf` usage.
    EvalChrf,
}

/// Shared model loading flags for inference subcommands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelFlags {
    /// Optional explicit path to `.glm` weights file.
    pub model: Option<PathBuf>,
    /// Optional explicit path to `.glx` lexicon file.
    pub lexicon: Option<PathBuf>,
    /// Optional explicit path to `vocab*.json` file.
    pub vocab: Option<PathBuf>,
    /// Optional per-project TSV glossary (`source\ttarget` lines).
    pub glossary: Option<PathBuf>,
}

/// Arguments for `glossa translate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslateArgs {
    /// Input file path, directory path, or `-` for stdin.
    pub input: String,
    /// Optional output file or directory path.
    pub output: Option<PathBuf>,
    /// Overwrite input file(s) in place.
    pub in_place: bool,
    /// Model / lexicon / vocab / glossary overrides.
    pub models: ModelFlags,
    /// Decoding mode (`auto`, `greedy`, `beam2`).
    pub mode: DecodeMode,
    /// Worker thread count (`1..=N`).
    pub jobs: usize,
    /// Enable `<PREV>` sliding-window context across consecutive clauses.
    pub prev_context: bool,
    /// Suppress stderr timing and progress stats.
    pub quiet: bool,
}

/// Arguments for `glossa clip`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipArgs {
    /// Model / lexicon / vocab / glossary overrides.
    pub models: ModelFlags,
    /// Decoding mode (`auto`, `greedy`, `beam2`).
    pub mode: DecodeMode,
    /// Write translated text back to the macOS clipboard via `pbcopy`.
    pub copy: bool,
    /// Suppress stderr timing and progress stats.
    pub quiet: bool,
    /// Worker thread count (`1..=N`).
    pub jobs: usize,
    /// Enable `<PREV>` sliding-window context across consecutive clauses.
    pub prev_context: bool,
}

/// Arguments for `glossa lexicon extend`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexiconExtendArgs {
    /// Base `.glx` v1 file whose CSR shortlist and `core_vocab` are preserved verbatim.
    pub base_glx: PathBuf,
    /// TSV file of extra/override terms (`source\tprimary[\talt[\tdomain_mask]]`).
    pub terms_tsv: PathBuf,
    /// Destination `.glx` v1 output path.
    pub output: PathBuf,
}

/// Arguments for `glossa lexicon inspect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexiconInspectArgs {
    /// Path to `.glx` v1 file to inspect.
    pub glx_path: PathBuf,
    /// When `true`, print every entry in TSV format to stdout.
    pub dump_entries: bool,
}

/// Arguments for `glossa eval-chrf`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalChrfArgs {
    /// Path to `en\tzh` evaluation TSV file.
    pub tsv_path: PathBuf,
    /// Model / lexicon / vocab / glossary overrides.
    pub models: ModelFlags,
    /// Optional cap on number of TSV rows evaluated.
    pub max_samples: Option<usize>,
    /// Decoding mode (`auto`, `greedy`, `beam2`).
    pub mode: DecodeMode,
    /// Worker thread count (`1..=N`).
    pub jobs: usize,
    /// Enable `<PREV>` sliding-window context.
    pub prev_context: bool,
}

/// Returns the default parallelism: `min(4, available_parallelism)`.
#[must_use]
pub fn default_jobs() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, 4)
}

/// Parses raw CLI arguments (excluding `argv[0]`).
pub fn parse_args<I, S>(iter: I) -> Result<Command, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args: Vec<String> = iter.into_iter().map(Into::into).collect();
    let Some(first) = args.first().map(String::as_str) else {
        return Ok(Command::Help(HelpTopic::Root));
    };

    match first {
        "-h" | "--help" | "help" => {
            let topic = match args.get(1).map(String::as_str) {
                Some("translate") => HelpTopic::Translate,
                Some("clip") => HelpTopic::Clip,
                Some("lexicon") => HelpTopic::Lexicon,
                Some("eval-chrf") => HelpTopic::EvalChrf,
                _ => HelpTopic::Root,
            };
            Ok(Command::Help(topic))
        }
        "-V" | "--version" => Ok(Command::Version),
        "translate" => parse_translate(&args[1..]),
        "clip" => parse_clip(&args[1..]),
        "lexicon" => parse_lexicon(&args[1..]),
        "eval-chrf" => parse_eval_chrf(&args[1..]),
        other => Err(format!(
            "unknown subcommand '{other}'. Run `glossa --help` for usage."
        )),
    }
}

/// Renders help text for the requested topic.
#[must_use]
pub fn help_text(topic: HelpTopic) -> &'static str {
    match topic {
        HelpTopic::Root => {
            "\
glossa - Pure-Rust EN->ZH Markdown Translator, Lexicon Tool & chrF Evaluator

USAGE:
    glossa <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    translate   Translate a Markdown/text file, stdin (-), or directory recursively
    clip        Translate macOS clipboard text (pbpaste -> stdout, optional --copy via pbcopy)
    lexicon     Extend or inspect binary .glx v1 lexicon & shortlist packs
    eval-chrf   Evaluate corpus & sentence chrF (n=1..=6, beta=2) on an en\\tzh TSV
    help        Print this message or help for a specific subcommand

OPTIONS:
    -h, --help      Print help information
    -V, --version   Print version information

Run `glossa <SUBCOMMAND> --help` for detailed options."
        }
        HelpTopic::Translate => {
            "\
USAGE:
    glossa translate <INPUT> [OPTIONS]

ARGS:
    <INPUT>                 Single .md/.txt file, '-' for stdin, or a directory (recursive .md)

OPTIONS:
    -o, --output <PATH>     Output file or directory (defaults to stdout for single file / stdin)
    -i, --in-place          Overwrite input file(s) in place
    --model <GLM>           Path to .glm weights (auto-discovered if omitted)
    --lexicon <GLX>         Path to .glx lexicon (auto-discovered if omitted)
    --vocab <JSON>          Path to vocab JSON (auto-discovered if omitted)
    --glossary <TSV>        Per-project deterministic TSV glossary (source\\ttarget)
    --mode <MODE>           Decoding mode: auto | greedy | beam2 [default: greedy]
    -j, --jobs <N>          Parallel worker threads [default: min(4, CPUs)]
    --prev-context          Enable <PREV> sliding-window context across clauses
    -q, --quiet             Suppress stderr timing and progress stats
    -h, --help              Print help information"
        }
        HelpTopic::Clip => {
            "\
USAGE:
    glossa clip [OPTIONS]

DESCRIPTION:
    Reads text from the macOS clipboard via `pbpaste`, translates offline EN->ZH,
    prints the Chinese translation to stdout, and with `--copy` writes it back
    to the clipboard via `pbcopy`.

OPTIONS:
    -c, --copy              Write translated output back to clipboard via `pbcopy`
    --model <GLM>           Path to .glm weights (auto-discovered if omitted)
    --lexicon <GLX>         Path to .glx lexicon (auto-discovered if omitted)
    --vocab <JSON>          Path to vocab JSON (auto-discovered if omitted)
    --glossary <TSV>        Per-project deterministic TSV glossary (source\\ttarget)
    --mode <MODE>           Decoding mode: auto | greedy | beam2 [default: greedy]
    -j, --jobs <N>          Parallel worker threads [default: min(4, CPUs)]
    --prev-context          Enable <PREV> sliding-window context across clauses
    -q, --quiet             Suppress stderr timing and progress stats
    -h, --help              Print help information"
        }
        HelpTopic::Lexicon => {
            "\
USAGE:
    glossa lexicon extend <BASE_GLX> --terms <TERMS_TSV> -o <OUT_GLX>
    glossa lexicon inspect <GLX> [--dump]

SUBCOMMANDS:
    extend                  Merge TSV terms into a base .glx while preserving its CSR shortlist
    inspect                 Show header stats and optionally dump all entries as TSV

TERMS TSV FORMAT:
    source\\tprimary[\\talt[\\tdomain_mask]]
    Lines starting with '#' and blank lines are ignored.
    domain_mask accepts pipe-joined names: GENERAL, SYSTEMS, AI_ML, CLOUD_WEB,
    FINANCE, SCIENCE, TECH (= SYSTEMS|AI_ML|CLOUD_WEB), or integer/hex."
        }
        HelpTopic::EvalChrf => {
            "\
USAGE:
    glossa eval-chrf <TSV> [OPTIONS]

ARGS:
    <TSV>                   Tab-separated en\\tzh evaluation file

OPTIONS:
    --model <GLM>           Path to .glm weights (auto-discovered if omitted)
    --lexicon <GLX>         Path to .glx lexicon (auto-discovered if omitted)
    --vocab <JSON>          Path to vocab JSON (auto-discovered if omitted)
    --glossary <TSV>        Optional TSV glossary overlay
    --max-samples <N>       Evaluate at most N rows from the TSV
    --mode <MODE>           Decoding mode: auto | greedy | beam2 [default: greedy]
    -j, --jobs <N>          Parallel worker threads [default: min(4, CPUs)]
    --prev-context          Enable <PREV> sliding-window context
    -h, --help              Print help information"
        }
    }
}

fn parse_translate(args: &[String]) -> Result<Command, String> {
    let mut input: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut in_place = false;
    let mut models = ModelFlags::default();
    let mut mode = DecodeMode::Greedy;
    let mut jobs = default_jobs();
    let mut prev_context = false;
    let mut quiet = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Translate)),
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_value(args, &mut i, arg)?));
            }
            "-i" | "--in-place" => in_place = true,
            "-q" | "--quiet" => quiet = true,
            "--model" => models.model = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--lexicon" => models.lexicon = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--vocab" => models.vocab = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--glossary" => models.glossary = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--mode" => mode = parse_decode_mode(next_value(args, &mut i, arg)?)?,
            "-j" | "--jobs" => {
                let raw = next_value(args, &mut i, arg)?;
                jobs = parse_positive_usize(raw, arg)?;
            }
            "--prev-context" => prev_context = true,
            "-" => {
                if input.is_some() {
                    return Err("unexpected extra positional argument '-'".into());
                }
                input = Some(String::from("-"));
            }
            s if s.starts_with("--") => {
                if let Some((flag, val)) = s.split_once('=') {
                    apply_eq_flag_translate(
                        flag,
                        val,
                        &mut output,
                        &mut models,
                        &mut mode,
                        &mut jobs,
                    )?;
                } else {
                    return Err(format!("unknown option '{s}' for `glossa translate`"));
                }
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown flag '{s}' for `glossa translate`"));
            }
            pos => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument '{pos}'"));
                }
                input = Some(String::from(pos));
            }
        }
        i += 1;
    }

    let Some(input) = input else {
        return Err("missing required <INPUT> for `glossa translate`".into());
    };
    if in_place && output.is_some() {
        return Err("cannot specify both `--in-place` and `--output`".into());
    }
    if in_place && input == "-" {
        return Err("cannot use `--in-place` with stdin (`-`)".into());
    }

    Ok(Command::Translate(TranslateArgs {
        input,
        output,
        in_place,
        models,
        mode,
        jobs,
        prev_context,
        quiet,
    }))
}

fn parse_clip(args: &[String]) -> Result<Command, String> {
    let mut models = ModelFlags::default();
    let mut mode = DecodeMode::Greedy;
    let mut copy = false;
    let mut quiet = false;
    let mut jobs = default_jobs();
    let mut prev_context = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Clip)),
            "-c" | "--copy" => copy = true,
            "-q" | "--quiet" => quiet = true,
            "--model" => models.model = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--lexicon" => models.lexicon = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--vocab" => models.vocab = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--glossary" => models.glossary = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--mode" => mode = parse_decode_mode(next_value(args, &mut i, arg)?)?,
            "-j" | "--jobs" => {
                let raw = next_value(args, &mut i, arg)?;
                jobs = parse_positive_usize(raw, arg)?;
            }
            "--prev-context" => prev_context = true,
            s if s.starts_with("--") => {
                if let Some((flag, val)) = s.split_once('=') {
                    match flag {
                        "--model" => models.model = Some(PathBuf::from(val)),
                        "--lexicon" => models.lexicon = Some(PathBuf::from(val)),
                        "--vocab" => models.vocab = Some(PathBuf::from(val)),
                        "--glossary" => models.glossary = Some(PathBuf::from(val)),
                        "--mode" => mode = parse_decode_mode(val)?,
                        "--jobs" => jobs = parse_positive_usize(val, "--jobs")?,
                        other => {
                            return Err(format!("unknown option '{other}' for `glossa clip`"));
                        }
                    }
                } else {
                    return Err(format!("unknown option '{s}' for `glossa clip`"));
                }
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown flag '{s}' for `glossa clip`"));
            }
            pos => {
                return Err(format!(
                    "unexpected positional argument '{pos}' for `glossa clip`"
                ));
            }
        }
        i += 1;
    }

    Ok(Command::Clip(ClipArgs {
        models,
        mode,
        copy,
        quiet,
        jobs,
        prev_context,
    }))
}

fn apply_eq_flag_translate(
    flag: &str,
    val: &str,
    output: &mut Option<PathBuf>,
    models: &mut ModelFlags,
    mode: &mut DecodeMode,
    jobs: &mut usize,
) -> Result<(), String> {
    match flag {
        "--output" => *output = Some(PathBuf::from(val)),
        "--model" => models.model = Some(PathBuf::from(val)),
        "--lexicon" => models.lexicon = Some(PathBuf::from(val)),
        "--vocab" => models.vocab = Some(PathBuf::from(val)),
        "--glossary" => models.glossary = Some(PathBuf::from(val)),
        "--mode" => *mode = parse_decode_mode(val)?,
        "--jobs" => *jobs = parse_positive_usize(val, "--jobs")?,
        other => {
            return Err(format!("unknown option '{other}' for `glossa translate`"));
        }
    }
    Ok(())
}

fn parse_lexicon(args: &[String]) -> Result<Command, String> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Ok(Command::Help(HelpTopic::Lexicon));
    };
    match sub {
        "-h" | "--help" => Ok(Command::Help(HelpTopic::Lexicon)),
        "extend" => parse_lexicon_extend(&args[1..]),
        "inspect" => parse_lexicon_inspect(&args[1..]),
        other => Err(format!(
            "unknown `glossa lexicon` subcommand '{other}' (expected `extend` or `inspect`)"
        )),
    }
}

fn parse_lexicon_extend(args: &[String]) -> Result<Command, String> {
    let mut base_glx: Option<PathBuf> = None;
    let mut terms_tsv: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Lexicon)),
            "--terms" => terms_tsv = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "-o" | "--output" => output = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            s if s.starts_with("--") => {
                if let Some((flag, val)) = s.split_once('=') {
                    match flag {
                        "--terms" => terms_tsv = Some(PathBuf::from(val)),
                        "--output" => output = Some(PathBuf::from(val)),
                        other => {
                            return Err(format!(
                                "unknown option '{other}' for `glossa lexicon extend`"
                            ));
                        }
                    }
                } else {
                    return Err(format!("unknown option '{s}' for `glossa lexicon extend`"));
                }
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown flag '{s}' for `glossa lexicon extend`"));
            }
            pos => {
                if base_glx.is_some() {
                    return Err(format!("unexpected extra positional argument '{pos}'"));
                }
                base_glx = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let base_glx = base_glx.ok_or_else(|| String::from("missing required <BASE_GLX> argument"))?;
    let terms_tsv =
        terms_tsv.ok_or_else(|| String::from("missing required `--terms <TERMS_TSV>` option"))?;
    let output = output.ok_or_else(|| String::from("missing required `-o <OUT_GLX>` option"))?;

    Ok(Command::LexiconExtend(LexiconExtendArgs {
        base_glx,
        terms_tsv,
        output,
    }))
}

fn parse_lexicon_inspect(args: &[String]) -> Result<Command, String> {
    let mut glx_path: Option<PathBuf> = None;
    let mut dump_entries = false;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Lexicon)),
            "--dump" => dump_entries = true,
            s if s.starts_with('-') => {
                return Err(format!("unknown flag '{s}' for `glossa lexicon inspect`"));
            }
            pos => {
                if glx_path.is_some() {
                    return Err(format!("unexpected extra positional argument '{pos}'"));
                }
                glx_path = Some(PathBuf::from(pos));
            }
        }
    }
    let glx_path = glx_path.ok_or_else(|| String::from("missing required <GLX> path"))?;
    Ok(Command::LexiconInspect(LexiconInspectArgs {
        glx_path,
        dump_entries,
    }))
}

fn parse_eval_chrf(args: &[String]) -> Result<Command, String> {
    let mut tsv_path: Option<PathBuf> = None;
    let mut models = ModelFlags::default();
    let mut max_samples: Option<usize> = None;
    let mut mode = DecodeMode::Greedy;
    let mut jobs = default_jobs();
    let mut prev_context = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::EvalChrf)),
            "--model" => models.model = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--lexicon" => models.lexicon = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--vocab" => models.vocab = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--glossary" => models.glossary = Some(PathBuf::from(next_value(args, &mut i, arg)?)),
            "--max-samples" => {
                let raw = next_value(args, &mut i, arg)?;
                max_samples = Some(parse_positive_usize(raw, arg)?);
            }
            "--mode" => mode = parse_decode_mode(next_value(args, &mut i, arg)?)?,
            "-j" | "--jobs" => {
                let raw = next_value(args, &mut i, arg)?;
                jobs = parse_positive_usize(raw, arg)?;
            }
            "--prev-context" => prev_context = true,
            s if s.starts_with("--") => {
                if let Some((flag, val)) = s.split_once('=') {
                    match flag {
                        "--model" => models.model = Some(PathBuf::from(val)),
                        "--lexicon" => models.lexicon = Some(PathBuf::from(val)),
                        "--vocab" => models.vocab = Some(PathBuf::from(val)),
                        "--glossary" => models.glossary = Some(PathBuf::from(val)),
                        "--max-samples" => {
                            max_samples = Some(parse_positive_usize(val, "--max-samples")?);
                        }
                        "--mode" => mode = parse_decode_mode(val)?,
                        "--jobs" => jobs = parse_positive_usize(val, "--jobs")?,
                        other => {
                            return Err(format!("unknown option '{other}' for `glossa eval-chrf`"));
                        }
                    }
                } else {
                    return Err(format!("unknown option '{s}' for `glossa eval-chrf`"));
                }
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown flag '{s}' for `glossa eval-chrf`"));
            }
            pos => {
                if tsv_path.is_some() {
                    return Err(format!("unexpected extra positional argument '{pos}'"));
                }
                tsv_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let tsv_path = tsv_path
        .ok_or_else(|| String::from("missing required <TSV> argument for `glossa eval-chrf`"))?;

    Ok(Command::EvalChrf(EvalChrfArgs {
        tsv_path,
        models,
        max_samples,
        mode,
        jobs,
        prev_context,
    }))
}

fn next_value<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    let next = *idx + 1;
    let Some(val) = args.get(next) else {
        return Err(format!("option '{flag}' requires a value"));
    };
    *idx = next;
    Ok(val.as_str())
}

fn parse_decode_mode(raw: &str) -> Result<DecodeMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "greedy" => Ok(DecodeMode::Greedy),
        "beam2" => Ok(DecodeMode::Beam2),
        "auto" => Ok(DecodeMode::Auto),
        other => Err(format!(
            "invalid `--mode` value '{other}' (expected `auto`, `greedy`, or `beam2`)"
        )),
    }
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("invalid integer for '{flag}': '{raw}'"))?;
    if parsed == 0 {
        return Err(format!("'{flag}' must be >= 1"));
    }
    Ok(parsed)
}
