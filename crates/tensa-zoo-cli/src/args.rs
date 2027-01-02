//! Pure-Rust, zero-dependency CLI argument parser and help text for `tz`.

use std::path::PathBuf;

use openmed_pii_core::RedactStyle;

/// Shared model discovery and auto-fetch flags accepted by inference subcommands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelResolveFlags {
    /// Explicit path to a single model checkpoint file (`--model-path <file>`).
    pub model_path: Option<PathBuf>,
    /// Directory searched before `TENSA_ZOO_MODELS_DIR` and default cache paths (`--models-dir <dir>`).
    pub models_dir: Option<PathBuf>,
    /// Automatically fetch missing checkpoints from Hugging Face Hub with SHA-256 verification.
    pub auto_fetch: bool,
    /// Optional base URL override for `--auto-fetch` (`--base-url <url>`).
    pub base_url: Option<String>,
}

/// Top-level parsed CLI command.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Display top-level or subcommand usage help.
    Help(HelpTopic),
    /// Display `tz` version.
    Version,
    /// List supported CLI tasks, model filenames, cache status, and sizes.
    Models(ModelsArgs),
    /// Download and SHA-256 verify one or more models from Hugging Face Hub.
    Fetch(FetchArgs),
    /// Transcribe a WAV audio file to text (`moonshine-tiny` for EN, `tinyasr` for ZH).
    Asr(AsrArgs),
    /// Detect or redact 54-class PII entities (`openmed-pii-core`).
    Pii(PiiArgs),
    /// Translate English text to Chinese (`glossa-core` or `opus-mt-core`).
    Translate(TranslateArgs),
    /// Run bilingual OCR on a local BMP, P6 PPM, or P5 PGM image (`pp-ocrv5-core`).
    Ocr(OcrArgs),
    /// Compute 512-dim embeddings or pairwise cosine similarity (`bge-zh-core`).
    Embed(EmbedArgs),
    /// Run streaming one-shot or interactive REPL chat (`smollm2-core`).
    Chat(ChatArgs),
}

/// Help topic selector for `--help` / `help <topic>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpTopic {
    /// Top-level `tz` overview.
    Root,
    /// `tz models` usage.
    Models,
    /// `tz fetch` usage.
    Fetch,
    /// `tz asr` usage.
    Asr,
    /// `tz pii` usage.
    Pii,
    /// `tz translate` usage.
    Translate,
    /// `tz ocr` usage.
    Ocr,
    /// `tz embed` usage.
    Embed,
    /// `tz chat` usage.
    Chat,
}

/// Arguments for `tz models`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelsArgs {
    /// Optional models directory override (`--models-dir <dir>`).
    pub models_dir: Option<PathBuf>,
}

/// Arguments for `tz fetch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchArgs {
    /// Target task alias, model alias, exact filename, or `"all"`.
    pub target: String,
    /// Optional destination directory override (`--models-dir <dir>`).
    pub models_dir: Option<PathBuf>,
    /// Optional remote CDN base URL override (`--base-url <url>`).
    pub base_url: Option<String>,
    /// Print fetch plan without downloading bytes.
    pub dry_run: bool,
}

/// Speech recognition language selector for `tz asr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrLang {
    /// English via `moonshine-tiny-core`.
    En,
    /// Chinese / bilingual via `tinyasr-core`.
    Zh,
}

/// Arguments for `tz asr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsrArgs {
    /// Path to input RIFF WAV file.
    pub audio_path: PathBuf,
    /// Target speech language (`en` or `zh`, default `en`).
    pub lang: AsrLang,
    /// Emit structured JSON output on stdout.
    pub json: bool,
    /// Model resolution flags.
    pub models: ModelResolveFlags,
}

/// Arguments for `tz pii`.
#[derive(Debug, Clone, PartialEq)]
pub struct PiiArgs {
    /// Optional inline text, file path, or `"-"` for stdin (omitted reads stdin).
    pub input: Option<String>,
    /// Redact detected PII spans instead of listing detections.
    pub redact: bool,
    /// Emit structured JSON on stdout.
    pub json: bool,
    /// Redaction style (`label` or `mask`).
    pub style: RedactStyle,
    /// Minimum entity confidence score in `[0.0, 1.0]` (default `0.5`).
    pub min_score: f32,
    /// Model resolution flags.
    pub models: ModelResolveFlags,
}

/// Translation engine selector for `tz translate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranslateEngine {
    /// `glossa-core` (`glossa_en2zh_v5_q4_mixed.glm` + optional `.glx`).
    Glossa,
    /// `opus-mt-core` (`opus_mt_en_zh_q4.omt`).
    OpusMt,
}

/// Arguments for `tz translate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslateArgs {
    /// Optional inline text, file path, or `"-"` for stdin (omitted reads stdin).
    pub input: Option<String>,
    /// Translation engine (`glossa` or `opus-mt`, default `glossa`).
    pub engine: TranslateEngine,
    /// Model resolution flags.
    pub models: ModelResolveFlags,
}

/// Arguments for `tz ocr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrArgs {
    /// Path to input BMP, P6 PPM, or P5 PGM image file.
    pub image_path: PathBuf,
    /// Emit structured JSON array on stdout.
    pub json: bool,
    /// Model resolution flags.
    pub models: ModelResolveFlags,
}

/// Arguments for `tz embed`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedArgs {
    /// Optional primary inline text, file path, or `"-"` for stdin (omitted reads stdin).
    pub input: Option<String>,
    /// Optional second text (or file path) for pairwise cosine similarity.
    pub compare: Option<String>,
    /// Emit JSON output for `--compare` mode.
    pub json: bool,
    /// Maximum WordPiece sequence length (`1..=512`, default `512`).
    pub max_len: usize,
    /// Model resolution flags.
    pub models: ModelResolveFlags,
}

/// Arguments for `tz chat`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatArgs {
    /// Optional single-turn prompt; omitted starts an interactive multi-turn REPL.
    pub prompt: Option<String>,
    /// Optional system prompt override.
    pub system: Option<String>,
    /// Maximum newly generated tokens per turn (default `128`).
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy, default `0.7`).
    pub temp: f32,
    /// Top-K sampling cutoff (default `40`).
    pub top_k: usize,
    /// Top-P nucleus probability threshold (default `0.9`).
    pub top_p: f32,
    /// Deterministic PRNG seed (default `42`).
    pub seed: u64,
    /// Model resolution flags.
    pub models: ModelResolveFlags,
}

/// Parses CLI arguments (excluding `argv[0]`).
pub fn parse_args<I, S>(iter: I) -> Result<Command, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let raw: Vec<String> = iter.into_iter().map(Into::into).collect();
    if raw.is_empty() {
        return Ok(Command::Help(HelpTopic::Root));
    }

    // Consume leading global flags before the subcommand so both
    // `tz --models-dir dir pii ...` and `tz pii --models-dir dir ...` work.
    let mut global = ModelResolveFlags::default();
    let mut idx = 0usize;
    while idx < raw.len() {
        let arg = raw[idx].as_str();
        if try_parse_model_flag(&raw, &mut idx, &mut global)? {
            continue;
        }
        match arg {
            "-h" | "--help" | "help" => {
                let topic = raw
                    .get(idx + 1)
                    .map(String::as_str)
                    .map_or(HelpTopic::Root, parse_help_topic);
                return Ok(Command::Help(topic));
            }
            "-V" | "--version" | "version" => return Ok(Command::Version),
            _ => break,
        }
    }

    let Some(sub) = raw.get(idx).map(String::as_str) else {
        return Ok(Command::Help(HelpTopic::Root));
    };
    let rest = &raw[idx + 1..];

    match sub {
        "models" => parse_models(rest, global),
        "fetch" => parse_fetch(rest, global),
        "asr" => parse_asr(rest, global),
        "pii" => parse_pii(rest, global),
        "translate" => parse_translate(rest, global),
        "ocr" => parse_ocr(rest, global),
        "embed" => parse_embed(rest, global),
        "chat" => parse_chat(rest, global),
        other => Err(format!(
            "unknown subcommand '{other}' (run `tz --help` for available commands)"
        )),
    }
}

fn parse_help_topic(name: &str) -> HelpTopic {
    match name {
        "models" => HelpTopic::Models,
        "fetch" => HelpTopic::Fetch,
        "asr" => HelpTopic::Asr,
        "pii" => HelpTopic::Pii,
        "translate" => HelpTopic::Translate,
        "ocr" => HelpTopic::Ocr,
        "embed" => HelpTopic::Embed,
        "chat" => HelpTopic::Chat,
        _ => HelpTopic::Root,
    }
}

fn parse_models(args: &[String], global: ModelResolveFlags) -> Result<Command, String> {
    let mut models_dir = global.models_dir;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Models)),
            "--models-dir" => {
                models_dir = Some(PathBuf::from(take_value(args, &mut i, "--models-dir")?));
            }
            s if s.starts_with("--models-dir=") => {
                let val = s.trim_start_matches("--models-dir=");
                if val.is_empty() {
                    return Err("--models-dir requires a non-empty path".into());
                }
                models_dir = Some(PathBuf::from(val));
            }
            other => return Err(format!("models: unexpected argument '{other}'")),
        }
        i += 1;
    }
    Ok(Command::Models(ModelsArgs { models_dir }))
}

fn parse_fetch(args: &[String], global: ModelResolveFlags) -> Result<Command, String> {
    let mut target: Option<String> = None;
    let mut models_dir = global.models_dir;
    let mut base_url = global.base_url;
    let mut dry_run = false;
    let mut i = 0usize;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Fetch)),
            "--dry-run" => dry_run = true,
            "--models-dir" => {
                models_dir = Some(PathBuf::from(take_value(args, &mut i, "--models-dir")?));
            }
            s if s.starts_with("--models-dir=") => {
                let val = s.trim_start_matches("--models-dir=");
                if val.is_empty() {
                    return Err("--models-dir requires a non-empty path".into());
                }
                models_dir = Some(PathBuf::from(val));
            }
            "--base-url" => {
                base_url = Some(take_value(args, &mut i, "--base-url")?);
            }
            s if s.starts_with("--base-url=") => {
                let val = s.trim_start_matches("--base-url=");
                if val.is_empty() {
                    return Err("--base-url requires a non-empty URL".into());
                }
                base_url = Some(val.to_owned());
            }
            s if s.starts_with('-') => return Err(format!("fetch: unknown flag '{s}'")),
            pos => {
                if target.is_some() {
                    return Err(format!(
                        "fetch: unexpected extra positional argument '{pos}'"
                    ));
                }
                target = Some(pos.to_owned());
            }
        }
        i += 1;
    }

    let target = target.ok_or_else(|| {
        String::from(
            "fetch: missing <model> argument (e.g. `tz fetch pii`, `tz fetch asr`, `tz fetch all`, or a filename)",
        )
    })?;

    Ok(Command::Fetch(FetchArgs {
        target,
        models_dir,
        base_url,
        dry_run,
    }))
}

fn parse_asr(args: &[String], mut models: ModelResolveFlags) -> Result<Command, String> {
    let mut audio_path: Option<PathBuf> = None;
    let mut lang = AsrLang::En;
    let mut json = false;
    let mut i = 0usize;

    while i < args.len() {
        if try_parse_model_flag(args, &mut i, &mut models)? {
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Asr)),
            "--json" => json = true,
            "--lang" => {
                let val = take_value(args, &mut i, "--lang")?;
                lang = parse_asr_lang(&val)?;
            }
            s if s.starts_with("--lang=") => {
                lang = parse_asr_lang(s.trim_start_matches("--lang="))?;
            }
            s if s.starts_with('-') => return Err(format!("asr: unknown flag '{s}'")),
            pos => {
                if audio_path.is_some() {
                    return Err(format!("asr: unexpected extra argument '{pos}'"));
                }
                audio_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let audio_path =
        audio_path.ok_or_else(|| String::from("asr: missing required <audio.wav> path"))?;

    Ok(Command::Asr(AsrArgs {
        audio_path,
        lang,
        json,
        models,
    }))
}

fn parse_asr_lang(val: &str) -> Result<AsrLang, String> {
    match val.to_ascii_lowercase().as_str() {
        "en" | "english" => Ok(AsrLang::En),
        "zh" | "chinese" | "cmn" => Ok(AsrLang::Zh),
        other => Err(format!(
            "asr: unsupported --lang '{other}' (expected 'en' or 'zh')"
        )),
    }
}

fn parse_pii(args: &[String], mut models: ModelResolveFlags) -> Result<Command, String> {
    let mut input: Option<String> = None;
    let mut redact = false;
    let mut json = false;
    let mut style = RedactStyle::LabelTag;
    let mut min_score = 0.5f32;
    let mut i = 0usize;

    while i < args.len() {
        if try_parse_model_flag(args, &mut i, &mut models)? {
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Pii)),
            "--redact" => redact = true,
            "--json" => json = true,
            "--style" => {
                let val = take_value(args, &mut i, "--style")?;
                style = parse_redact_style(&val)?;
            }
            s if s.starts_with("--style=") => {
                style = parse_redact_style(s.trim_start_matches("--style="))?;
            }
            "--min-score" => {
                let val = take_value(args, &mut i, "--min-score")?;
                min_score = parse_unit_f32(&val, "--min-score")?;
            }
            s if s.starts_with("--min-score=") => {
                min_score = parse_unit_f32(s.trim_start_matches("--min-score="), "--min-score")?;
            }
            "-" => {
                if input.is_some() {
                    return Err("pii: unexpected extra argument '-'".into());
                }
                input = Some("-".to_owned());
            }
            s if s.starts_with('-') => return Err(format!("pii: unknown flag '{s}'")),
            pos => {
                if input.is_some() {
                    return Err(format!("pii: unexpected extra argument '{pos}'"));
                }
                input = Some(pos.to_owned());
            }
        }
        i += 1;
    }

    Ok(Command::Pii(PiiArgs {
        input,
        redact,
        json,
        style,
        min_score,
        models,
    }))
}

fn parse_redact_style(val: &str) -> Result<RedactStyle, String> {
    match val.to_ascii_lowercase().as_str() {
        "label" | "label_tag" => Ok(RedactStyle::LabelTag),
        "mask" | "asterisks" => Ok(RedactStyle::Asterisks),
        other => Err(format!(
            "pii: unsupported --style '{other}' (expected 'label' or 'mask')"
        )),
    }
}

fn parse_translate(args: &[String], mut models: ModelResolveFlags) -> Result<Command, String> {
    let mut input: Option<String> = None;
    let mut engine = TranslateEngine::Glossa;
    let mut i = 0usize;

    while i < args.len() {
        if try_parse_model_flag(args, &mut i, &mut models)? {
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Translate)),
            "--engine" => {
                let val = take_value(args, &mut i, "--engine")?;
                engine = parse_translate_engine(&val)?;
            }
            s if s.starts_with("--engine=") => {
                engine = parse_translate_engine(s.trim_start_matches("--engine="))?;
            }
            "-" => {
                if input.is_some() {
                    return Err("translate: unexpected extra argument '-'".into());
                }
                input = Some("-".to_owned());
            }
            s if s.starts_with('-') => return Err(format!("translate: unknown flag '{s}'")),
            pos => {
                if input.is_some() {
                    return Err(format!("translate: unexpected extra argument '{pos}'"));
                }
                input = Some(pos.to_owned());
            }
        }
        i += 1;
    }

    Ok(Command::Translate(TranslateArgs {
        input,
        engine,
        models,
    }))
}

fn parse_translate_engine(val: &str) -> Result<TranslateEngine, String> {
    match val.to_ascii_lowercase().as_str() {
        "glossa" => Ok(TranslateEngine::Glossa),
        "opus-mt" | "opus_mt" | "opus" => Ok(TranslateEngine::OpusMt),
        other => Err(format!(
            "translate: unsupported --engine '{other}' (expected 'glossa' or 'opus-mt')"
        )),
    }
}

fn parse_ocr(args: &[String], mut models: ModelResolveFlags) -> Result<Command, String> {
    let mut image_path: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0usize;

    while i < args.len() {
        if try_parse_model_flag(args, &mut i, &mut models)? {
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Ocr)),
            "--json" => json = true,
            s if s.starts_with('-') => return Err(format!("ocr: unknown flag '{s}'")),
            pos => {
                if image_path.is_some() {
                    return Err(format!("ocr: unexpected extra argument '{pos}'"));
                }
                image_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let image_path =
        image_path.ok_or_else(|| String::from("ocr: missing required <image.bmp|ppm|pgm> path"))?;

    Ok(Command::Ocr(OcrArgs {
        image_path,
        json,
        models,
    }))
}

fn parse_embed(args: &[String], mut models: ModelResolveFlags) -> Result<Command, String> {
    let mut input: Option<String> = None;
    let mut compare: Option<String> = None;
    let mut json = false;
    let mut max_len = 512usize;
    let mut i = 0usize;

    while i < args.len() {
        if try_parse_model_flag(args, &mut i, &mut models)? {
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Embed)),
            "--json" => json = true,
            "--compare" => {
                compare = Some(take_value(args, &mut i, "--compare")?);
            }
            s if s.starts_with("--compare=") => {
                compare = Some(s.trim_start_matches("--compare=").to_owned());
            }
            "--max-len" => {
                let val = take_value(args, &mut i, "--max-len")?;
                max_len = parse_positive_usize(&val, "--max-len")?;
            }
            s if s.starts_with("--max-len=") => {
                max_len = parse_positive_usize(s.trim_start_matches("--max-len="), "--max-len")?;
            }
            "-" => {
                if input.is_some() {
                    return Err("embed: unexpected extra argument '-'".into());
                }
                input = Some("-".to_owned());
            }
            s if s.starts_with('-') => return Err(format!("embed: unknown flag '{s}'")),
            pos => {
                if input.is_some() {
                    return Err(format!("embed: unexpected extra argument '{pos}'"));
                }
                input = Some(pos.to_owned());
            }
        }
        i += 1;
    }

    Ok(Command::Embed(EmbedArgs {
        input,
        compare,
        json,
        max_len,
        models,
    }))
}

fn parse_chat(args: &[String], mut models: ModelResolveFlags) -> Result<Command, String> {
    let mut prompt: Option<String> = None;
    let mut system: Option<String> = None;
    let mut max_tokens = 128usize;
    let mut temp = 0.7f32;
    let mut top_k = 40usize;
    let mut top_p = 0.9f32;
    let mut seed = 42u64;
    let mut i = 0usize;

    while i < args.len() {
        if try_parse_model_flag(args, &mut i, &mut models)? {
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help(HelpTopic::Chat)),
            "--system" => {
                system = Some(take_value(args, &mut i, "--system")?);
            }
            s if s.starts_with("--system=") => {
                system = Some(s.trim_start_matches("--system=").to_owned());
            }
            "--max-tokens" => {
                let val = take_value(args, &mut i, "--max-tokens")?;
                max_tokens = parse_positive_usize(&val, "--max-tokens")?;
            }
            s if s.starts_with("--max-tokens=") => {
                max_tokens =
                    parse_positive_usize(s.trim_start_matches("--max-tokens="), "--max-tokens")?;
            }
            "--temp" => {
                let val = take_value(args, &mut i, "--temp")?;
                temp = parse_nonneg_f32(&val, "--temp")?;
            }
            s if s.starts_with("--temp=") => {
                temp = parse_nonneg_f32(s.trim_start_matches("--temp="), "--temp")?;
            }
            "--top-k" => {
                let val = take_value(args, &mut i, "--top-k")?;
                top_k = parse_positive_usize(&val, "--top-k")?;
            }
            s if s.starts_with("--top-k=") => {
                top_k = parse_positive_usize(s.trim_start_matches("--top-k="), "--top-k")?;
            }
            "--top-p" => {
                let val = take_value(args, &mut i, "--top-p")?;
                top_p = parse_unit_f32(&val, "--top-p")?;
            }
            s if s.starts_with("--top-p=") => {
                top_p = parse_unit_f32(s.trim_start_matches("--top-p="), "--top-p")?;
            }
            "--seed" => {
                let val = take_value(args, &mut i, "--seed")?;
                seed = val
                    .parse::<u64>()
                    .map_err(|_| format!("--seed must be a non-negative integer (got '{val}')"))?;
            }
            s if s.starts_with("--seed=") => {
                let val = s.trim_start_matches("--seed=");
                seed = val
                    .parse::<u64>()
                    .map_err(|_| format!("--seed must be a non-negative integer (got '{val}')"))?;
            }
            s if s.starts_with('-') => return Err(format!("chat: unknown flag '{s}'")),
            pos => {
                if prompt.is_some() {
                    return Err(format!("chat: unexpected extra argument '{pos}'"));
                }
                prompt = Some(pos.to_owned());
            }
        }
        i += 1;
    }

    Ok(Command::Chat(ChatArgs {
        prompt,
        system,
        max_tokens,
        temp,
        top_k,
        top_p,
        seed,
        models,
    }))
}

/// Attempts to parse a shared model flag at `args[*idx]`, advancing `*idx` past all consumed
/// tokens when matched.
fn try_parse_model_flag(
    args: &[String],
    idx: &mut usize,
    flags: &mut ModelResolveFlags,
) -> Result<bool, String> {
    let cur = args[*idx].as_str();
    match cur {
        "--model-path" => {
            let val = take_value(args, idx, "--model-path")?;
            flags.model_path = Some(PathBuf::from(val));
            *idx += 1;
            Ok(true)
        }
        s if s.starts_with("--model-path=") => {
            let val = s.trim_start_matches("--model-path=");
            if val.is_empty() {
                return Err("--model-path requires a non-empty file path".into());
            }
            flags.model_path = Some(PathBuf::from(val));
            *idx += 1;
            Ok(true)
        }
        "--models-dir" => {
            let val = take_value(args, idx, "--models-dir")?;
            flags.models_dir = Some(PathBuf::from(val));
            *idx += 1;
            Ok(true)
        }
        s if s.starts_with("--models-dir=") => {
            let val = s.trim_start_matches("--models-dir=");
            if val.is_empty() {
                return Err("--models-dir requires a non-empty directory path".into());
            }
            flags.models_dir = Some(PathBuf::from(val));
            *idx += 1;
            Ok(true)
        }
        "--auto-fetch" => {
            flags.auto_fetch = true;
            *idx += 1;
            Ok(true)
        }
        "--base-url" => {
            let val = take_value(args, idx, "--base-url")?;
            flags.base_url = Some(val);
            *idx += 1;
            Ok(true)
        }
        s if s.starts_with("--base-url=") => {
            let val = s.trim_start_matches("--base-url=");
            if val.is_empty() {
                return Err("--base-url requires a non-empty URL".into());
            }
            flags.base_url = Some(val.to_owned());
            *idx += 1;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn take_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    let next = *idx + 1;
    let Some(val) = args.get(next) else {
        return Err(format!("{flag} requires a value"));
    };
    *idx = next;
    Ok(val.clone())
}

fn parse_positive_usize(val: &str, flag: &str) -> Result<usize, String> {
    let parsed = val
        .parse::<usize>()
        .map_err(|_| format!("{flag} must be a positive integer (got '{val}')"))?;
    if parsed == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(parsed)
}

fn parse_nonneg_f32(val: &str, flag: &str) -> Result<f32, String> {
    let parsed = val
        .parse::<f32>()
        .map_err(|_| format!("{flag} must be a valid number (got '{val}')"))?;
    if !parsed.is_finite() || parsed < 0.0 {
        return Err(format!(
            "{flag} must be a finite number >= 0.0 (got '{val}')"
        ));
    }
    Ok(parsed)
}

fn parse_unit_f32(val: &str, flag: &str) -> Result<f32, String> {
    let parsed = val
        .parse::<f32>()
        .map_err(|_| format!("{flag} must be a valid number in 0.0..=1.0 (got '{val}')"))?;
    if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
        return Err(format!("{flag} must be in 0.0..=1.0 (got '{val}')"));
    }
    Ok(parsed)
}

/// Returns concise usage text for top-level `tz` or a specific subcommand.
#[must_use]
pub fn help_text(topic: HelpTopic) -> &'static str {
    match topic {
        HelpTopic::Root => "\
tz — Unified pure-Rust edge AI CLI (zero Python, zero third-party Rust crates)

USAGE:
  tz [GLOBAL_OPTIONS] <COMMAND> [OPTIONS]

COMMANDS:
  models                      List supported tasks, model files, cache status, and sizes
  fetch <model>               Download & SHA-256 verify model weights from Hugging Face Hub
  asr <audio.wav>             Speech-to-text (English via Moonshine-Tiny, Chinese via TinyASR)
  pii [text-or-file]          Detect or redact 54-class PII entities (OpenMed-PII-33M)
  translate [text-or-file]    Translate English to Chinese (Glossa or OPUS-MT)
  ocr <image.bmp|ppm|pgm>     Bilingual text detection & recognition (PP-OCRv5 Mobile)
  embed [text-or-file]        512-dim embeddings or cosine similarity (BGE-small-zh-v1.5)
  chat [prompt]               Streaming local LLM chat or interactive REPL (SmolLM2-135M)

GLOBAL OPTIONS:
  --models-dir <dir>          Model search/cache directory (overrides TENSA_ZOO_MODELS_DIR)
  --model-path <file>         Explicit path to a model weight file
  --auto-fetch                Download missing checkpoints automatically with SHA-256 check
  -h, --help                  Show help (or `tz help <command>`)
  -V, --version               Print version

MODEL SEARCH ORDER:
  1. --model-path <file>
  2. --models-dir <dir>
  3. $TENSA_ZOO_MODELS_DIR
  4. ./studio/public/models/<file>
  5. $HOME/.cache/tensa-zoo/models/<file>

EXAMPLES:
  tz models
  tz pii --redact \"Email john.doe@example.com or call 415-555-0199\"
  cat note.txt | tz pii --redact | tz translate
  tz asr en_demo.wav --lang en
  tz embed \"Rust WebAssembly\" --compare \"WASM browser inference\"
  tz chat \"What is the capital of France?\" --max-tokens 24 --temp 0",

        HelpTopic::Models => "\
tz models — List supported CLI tasks, model filenames, cache status, and sizes

USAGE:
  tz models [--models-dir <dir>]",

        HelpTopic::Fetch => "\
tz fetch — Download and SHA-256 verify checkpoints against manifest.json

USAGE:
  tz fetch <model> [--models-dir <dir>] [--base-url <url>] [--dry-run]

TARGETS:
  asr | moonshine | tinyasr | pii | translate | glossa | opus-mt | ocr | embed | chat | all
  or an exact checkpoint filename (e.g. moonshine_tiny_q4.mshn)",

        HelpTopic::Asr => "\
tz asr — Transcribe WAV audio (PCM16 / Float32, mono/stereo, auto-resampled to 16 kHz)

USAGE:
  tz asr <audio.wav> [--lang en|zh] [--json] [--model-path <file>] [--models-dir <dir>] [--auto-fetch]",

        HelpTopic::Pii => "\
tz pii — Detect or redact 54-class PII entities (reads stdin when input is omitted or '-')

USAGE:
  tz pii [text-or-file] [--redact] [--json] [--style label|mask] [--min-score 0.5]
         [--model-path <file>] [--models-dir <dir>] [--auto-fetch]",

        HelpTopic::Translate => "\
tz translate — English-to-Chinese translation (reads stdin when input is omitted or '-')

USAGE:
  tz translate [text-or-file] [--engine glossa|opus-mt]
               [--model-path <file>] [--models-dir <dir>] [--auto-fetch]",

        HelpTopic::Ocr => "\
tz ocr — Bilingual text detection & recognition on uncompressed BMP, P6 PPM, or P5 PGM images

USAGE:
  tz ocr <image.bmp|ppm|pgm> [--json] [--model-path <file>] [--models-dir <dir>] [--auto-fetch]",

        HelpTopic::Embed => "\
tz embed — Compute 512-dim embeddings or pairwise cosine similarity (BGE-small-zh-v1.5)

USAGE:
  tz embed [text-or-file] [--compare <text2>] [--json] [--max-len 512]
           [--model-path <file>] [--models-dir <dir>] [--auto-fetch]",

        HelpTopic::Chat => "\
tz chat — Local SmolLM2-135M-Instruct streaming chat (one-shot prompt or interactive REPL)

USAGE:
  tz chat [prompt] [--system <str>] [--max-tokens 128] [--temp 0.7]
          [--top-k 40] [--top-p 0.9] [--seed 42]
          [--model-path <file>] [--models-dir <dir>] [--auto-fetch]",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_subcommands_and_global_flags() -> Result<(), String> {
        let pii = parse_args([
            "--models-dir",
            "/tmp/models",
            "pii",
            "--redact",
            "--style",
            "mask",
            "--min-score=0.75",
            "hello",
        ])?;
        assert_eq!(
            pii,
            Command::Pii(PiiArgs {
                input: Some("hello".into()),
                redact: true,
                json: false,
                style: RedactStyle::Asterisks,
                min_score: 0.75,
                models: ModelResolveFlags {
                    models_dir: Some(PathBuf::from("/tmp/models")),
                    ..Default::default()
                },
            })
        );

        let asr = parse_args(["asr", "clip.wav", "--lang", "zh", "--auto-fetch"])?;
        assert_eq!(
            asr,
            Command::Asr(AsrArgs {
                audio_path: PathBuf::from("clip.wav"),
                lang: AsrLang::Zh,
                json: false,
                models: ModelResolveFlags {
                    auto_fetch: true,
                    ..Default::default()
                },
            })
        );

        let tr = parse_args(["translate", "--engine=opus-mt", "-"])?;
        assert_eq!(
            tr,
            Command::Translate(TranslateArgs {
                input: Some("-".into()),
                engine: TranslateEngine::OpusMt,
                models: ModelResolveFlags::default(),
            })
        );

        let ocr = parse_args(["ocr", "page.bmp", "--json"])?;
        assert_eq!(
            ocr,
            Command::Ocr(OcrArgs {
                image_path: PathBuf::from("page.bmp"),
                json: true,
                models: ModelResolveFlags::default(),
            })
        );

        let emb = parse_args(["embed", "Rust", "--compare", "WASM"])?;
        assert_eq!(
            emb,
            Command::Embed(EmbedArgs {
                input: Some("Rust".into()),
                compare: Some("WASM".into()),
                json: false,
                max_len: 512,
                models: ModelResolveFlags::default(),
            })
        );

        let chat = parse_args([
            "chat",
            "What is Rust?",
            "--max-tokens",
            "24",
            "--temp",
            "0",
            "--system",
            "Be brief.",
        ])?;
        assert_eq!(
            chat,
            Command::Chat(ChatArgs {
                prompt: Some("What is Rust?".into()),
                system: Some("Be brief.".into()),
                max_tokens: 24,
                temp: 0.0,
                top_k: 40,
                top_p: 0.9,
                seed: 42,
                models: ModelResolveFlags::default(),
            })
        );

        // Pipe mode: omitted input defaults to None (reads stdin).
        let piped = parse_args(["pii", "--redact"])?;
        assert!(matches!(
            piped,
            Command::Pii(PiiArgs {
                input: None,
                redact: true,
                ..
            })
        ));

        // Help & version
        assert_eq!(parse_args(["--help"])?, Command::Help(HelpTopic::Root));
        assert_eq!(
            parse_args(["help", "chat"])?,
            Command::Help(HelpTopic::Chat)
        );
        assert_eq!(parse_args(["--version"])?, Command::Version);
        Ok(())
    }

    #[test]
    fn rejects_invalid_flags_and_ranges() {
        assert!(parse_args(["unknown-cmd"]).is_err());
        assert!(parse_args(["asr"]).is_err());
        assert!(parse_args(["asr", "a.wav", "--lang", "fr"]).is_err());
        assert!(parse_args(["pii", "--min-score", "1.5"]).is_err());
        assert!(parse_args(["pii", "--style", "invalid"]).is_err());
        assert!(parse_args(["translate", "--engine", "other"]).is_err());
        assert!(parse_args(["ocr"]).is_err());
        assert!(parse_args(["chat", "--max-tokens", "0"]).is_err());
        assert!(parse_args(["chat", "--temp", "-1"]).is_err());
        assert!(parse_args(["fetch"]).is_err());
    }

    #[test]
    fn help_text_mentions_all_subcommands() {
        let root = help_text(HelpTopic::Root);
        for cmd in [
            "models",
            "fetch",
            "asr",
            "pii",
            "translate",
            "ocr",
            "embed",
            "chat",
        ] {
            assert!(root.contains(cmd), "root help missing '{cmd}'");
        }
    }
}
