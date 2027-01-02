//! Model asset auto-discovery, loading, and TSV user-glossary parsing.

use std::fs;
use std::path::{Path, PathBuf};

use glossa_core::lexicon::domain;
use glossa_core::{
    GlossaEngine, GlossaLexicon, GlossaTokenizer, PackedGlossaWeights, UserGlossary,
};

use crate::args::ModelFlags;
use crate::glx::parse_domain_mask;

/// Default `.glm` weights filename.
pub const DEFAULT_MODEL_FILE: &str = "glossa_en2zh_v6_q4_mixed.glm";
/// Alternate V5 `.glm` weights filename checked if V6 is absent.
pub const ALT_MODEL_FILE: &str = "glossa_en2zh_v5_q4_mixed.glm";
/// Default `.glx` lexicon filename.
pub const DEFAULT_LEXICON_FILE: &str = "glossa_en2zh_v5_6.glx";
/// Alternate `.glx` v5.5 lexicon filename checked if v5.6 is absent.
pub const ALT_LEXICON_FILE: &str = "glossa_en2zh_v5_5.glx";
/// Default Unigram vocabulary filename.
pub const DEFAULT_VOCAB_FILE: &str = "glossa_vocab_32k.json";

/// Resolved filesystem paths for a complete Glossa model bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModelPaths {
    /// Path to `.glm` weights binary.
    pub model: PathBuf,
    /// Path to `.glx` lexicon + CSR shortlist binary.
    pub lexicon: PathBuf,
    /// Path to `glossa_vocab_32k.json`.
    pub vocab: PathBuf,
}

/// Resolves `.glm`, `.glx`, and `vocab*.json` paths from explicit flags or default search dirs.
pub fn resolve_model_paths(flags: &ModelFlags) -> Result<ResolvedModelPaths, String> {
    let search_dirs = default_model_search_dirs();

    let model = resolve_one(
        flags.model.as_deref(),
        &[DEFAULT_MODEL_FILE, ALT_MODEL_FILE],
        "model (.glm)",
        &search_dirs,
    )?;
    let lexicon = resolve_one(
        flags.lexicon.as_deref(),
        &[DEFAULT_LEXICON_FILE, ALT_LEXICON_FILE],
        "lexicon (.glx)",
        &search_dirs,
    )?;
    let vocab = resolve_one(
        flags.vocab.as_deref(),
        &[DEFAULT_VOCAB_FILE],
        "vocabulary (.json)",
        &search_dirs,
    )?;

    Ok(ResolvedModelPaths {
        model,
        lexicon,
        vocab,
    })
}

/// Loads a `GlossaEngine` from resolved model paths, unpacking Q4_G64 matrices into aligned
/// `i8` once on startup for peak native throughput.
pub fn load_engine(paths: &ResolvedModelPaths) -> Result<GlossaEngine, String> {
    let glm_bytes = fs::read(&paths.model).map_err(|e| {
        format!(
            "failed to read model weights '{}': {e}",
            paths.model.display()
        )
    })?;
    let glx_bytes = fs::read(&paths.lexicon)
        .map_err(|e| format!("failed to read lexicon '{}': {e}", paths.lexicon.display()))?;
    let vocab_json = fs::read_to_string(&paths.vocab)
        .map_err(|e| format!("failed to read vocab '{}': {e}", paths.vocab.display()))?;

    let mut weights = PackedGlossaWeights::from_glm_bytes(&glm_bytes)
        .map_err(|e| format!("invalid .glm weights '{}': {e}", paths.model.display()))?;
    if weights.is_quantized_q4() {
        weights.unpack_q4_to_i8();
    }
    let lexicon = GlossaLexicon::from_bytes(&glx_bytes)
        .map_err(|e| format!("invalid .glx lexicon '{}': {e}", paths.lexicon.display()))?;
    let tokenizer = GlossaTokenizer::from_vocab_json(&vocab_json, weights.config.vocab_size)
        .map_err(|e| format!("invalid vocab json '{}': {e}", paths.vocab.display()))?;

    Ok(GlossaEngine::from_packed(weights, tokenizer, lexicon))
}

/// Parses a TSV user glossary (`source\ttarget[\tdomain_mask]`, ignoring `#` comments and blanks).
pub fn parse_user_glossary_tsv(tsv: &str) -> Result<UserGlossary, String> {
    let mut glossary = UserGlossary::new();
    for (idx, raw_line) in tsv.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = line.split('\t');
        let source = cols.next().map(str::trim).unwrap_or("");
        let target = cols.next().map(str::trim).unwrap_or("");
        if source.is_empty() || target.is_empty() {
            return Err(format!(
                "glossary line {line_no}: expected `source\\ttarget` (got '{line}')"
            ));
        }
        let mask = match cols.next().map(str::trim).filter(|s| !s.is_empty()) {
            Some(spec) => {
                parse_domain_mask(spec).map_err(|e| format!("glossary line {line_no}: {e}"))?
            }
            None => domain::GENERAL,
        };
        glossary.insert(source, target, mask);
    }
    Ok(glossary)
}

/// Loads an optional TSV glossary file from disk.
pub fn load_optional_glossary(path: Option<&Path>) -> Result<Option<UserGlossary>, String> {
    let Some(p) = path else {
        return Ok(None);
    };
    let text = fs::read_to_string(p)
        .map_err(|e| format!("failed to read glossary '{}': {e}", p.display()))?;
    let g = parse_user_glossary_tsv(&text)?;
    Ok(if g.is_empty() { None } else { Some(g) })
}

fn default_model_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("GLOSSA_MODEL_DIR")
        && !env_dir.trim().is_empty()
    {
        dirs.push(PathBuf::from(env_dir));
    }

    // Current directory and ancestor `studio/public/models` (supports invoking inside subdirs).
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors().take(6) {
            let candidate = anc.join("studio").join("public").join("models");
            if !dirs.contains(&candidate) {
                dirs.push(candidate);
            }
        }
    }

    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        let p = PathBuf::from(xdg).join("tensa-zoo").join("models");
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let p = PathBuf::from(home)
            .join(".cache")
            .join("tensa-zoo")
            .join("models");
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }

    dirs
}

fn resolve_one(
    explicit: Option<&Path>,
    filenames: &[&str],
    label: &str,
    search_dirs: &[PathBuf],
) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "explicit {label} path not found: '{}'",
            p.display()
        ));
    }

    for dir in search_dirs {
        for name in filenames {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    let searched: Vec<String> = search_dirs
        .iter()
        .map(|d| format!("  - {}", d.display()))
        .collect();
    let expected = filenames.first().copied().unwrap_or("");
    Err(format!(
        "could not locate {label} ('{expected}').\n\
Searched directories:\n{}\n\n\
To install `glossa` and populate `~/.cache/tensa-zoo/models/`, run:\n\
  make install-glossa\n\
Or fetch directly into `~/.cache/tensa-zoo/models/`:\n\
  mkdir -p ~/.cache/tensa-zoo/models && curl -fsSL \\\n\
    https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/{expected} \\\n\
    -o ~/.cache/tensa-zoo/models/{expected}\n\
Or set `GLOSSA_MODEL_DIR=/path/to/models` or pass `--model` / `--lexicon` / `--vocab`.",
        searched.join("\n")
    ))
}
