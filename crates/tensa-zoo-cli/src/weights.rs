//! Smart model weight resolution, catalog metadata, SHA-256 verified Hugging Face Hub fetching
//! via `tensa-zoo-pack`, and transparent gzip decompression for `.tzf.gz` archives.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use tensa_zoo_pack::fetch::{DEFAULT_BASE_URL, verify_and_commit_download};
use tensa_zoo_pack::inspect::{ManifestEntry, parse_manifest};
use tensa_zoo_pack::sha256::sha256_bytes;

use crate::args::ModelResolveFlags;

/// Environment variable overriding the default model search directory.
pub const ENV_MODELS_DIR: &str = "TENSA_ZOO_MODELS_DIR";
/// Manifest filename on Hugging Face Hub (`mlpupil/tensa-zoo-models`).
pub const MANIFEST_FILENAME: &str = "manifest.json";

/// Descriptor for a CLI-supported model asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    /// Short CLI task label (e.g. `"asr (en)"`).
    pub task: &'static str,
    /// Fetch alias accepted by `tz fetch <alias>`.
    pub alias: &'static str,
    /// Primary canonical filename.
    pub primary_file: &'static str,
    /// Alternate filenames checked locally if `primary_file` is absent.
    pub fallback_files: &'static [&'static str],
    /// Short engine description.
    pub engine: &'static str,
}

/// Complete catalog of models supported by `tz`.
pub const MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        task: "asr (en)",
        alias: "moonshine",
        primary_file: "moonshine_tiny_q4.mshn",
        fallback_files: &[],
        engine: "moonshine-tiny-core",
    },
    ModelSpec {
        task: "asr (zh)",
        alias: "tinyasr",
        primary_file: "tinyasr_zh_rvq3b.tzf.gz",
        fallback_files: &["tinyasr_zh_rvq3b.tzf"],
        engine: "tinyasr-core",
    },
    ModelSpec {
        task: "pii",
        alias: "pii",
        primary_file: "openmed_pii_33m_q4.pii",
        fallback_files: &[],
        engine: "openmed-pii-core",
    },
    ModelSpec {
        task: "translate (glossa)",
        alias: "glossa",
        primary_file: "glossa_en2zh_v5_q4_mixed.glm",
        fallback_files: &["glossa_en2zh_v6_q4_mixed.glm"],
        engine: "glossa-core",
    },
    ModelSpec {
        task: "translate (glossa lex)",
        alias: "glossa",
        primary_file: "glossa_en2zh_v5_6.glx",
        fallback_files: &["glossa_en2zh_v5_5.glx"],
        engine: "glossa-core (optional)",
    },
    ModelSpec {
        task: "translate (glossa vocab)",
        alias: "glossa",
        primary_file: "glossa_vocab_32k.json",
        fallback_files: &[],
        engine: "glossa-core",
    },
    ModelSpec {
        task: "translate (opus-mt)",
        alias: "opus-mt",
        primary_file: "opus_mt_en_zh_q4.omt",
        fallback_files: &[],
        engine: "opus-mt-core",
    },
    ModelSpec {
        task: "ocr",
        alias: "ocr",
        primary_file: "pp_ocrv5_mobile_i8.pocr",
        fallback_files: &[],
        engine: "pp-ocrv5-core",
    },
    ModelSpec {
        task: "embed",
        alias: "embed",
        primary_file: "bge_small_zh_v15_q4.bge",
        fallback_files: &[],
        engine: "bge-zh-core",
    },
    ModelSpec {
        task: "chat",
        alias: "chat",
        primary_file: "smollm2_135m_instruct_q4.sllm",
        fallback_files: &[],
        engine: "smollm2-core",
    },
];

/// Builds the ordered list of model search directories:
/// 1. `--models-dir <dir>`
/// 2. `TENSA_ZOO_MODELS_DIR` env
/// 3. `./studio/public/models` (plus ancestor repo root fallback when invoked inside a subdir)
/// 4. `$HOME/.cache/tensa-zoo/models`
#[must_use]
pub fn build_search_dirs(
    models_dir: Option<&Path>,
    env_dir: Option<&Path>,
    cwd: Option<&Path>,
    home: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };

    if let Some(d) = models_dir {
        push_unique(d.to_path_buf());
    }
    if let Some(d) = env_dir {
        push_unique(d.to_path_buf());
    }
    if let Some(cur) = cwd {
        push_unique(cur.join("studio").join("public").join("models"));
        for anc in cur.ancestors().skip(1).take(4) {
            let candidate = anc.join("studio").join("public").join("models");
            if candidate.is_dir() {
                push_unique(candidate);
            }
        }
    }
    if let Some(h) = home {
        push_unique(h.join(".cache").join("tensa-zoo").join("models"));
    }
    dirs
}

/// Computes search directories from the live process environment and optional `--models-dir`.
#[must_use]
pub fn default_search_dirs(models_dir: Option<&Path>) -> Vec<PathBuf> {
    let env_dir = std::env::var(ENV_MODELS_DIR)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let cwd = std::env::current_dir().ok();
    let home = std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    build_search_dirs(
        models_dir,
        env_dir.as_deref(),
        cwd.as_deref(),
        home.as_deref(),
    )
}

/// Resolves the target cache directory used for downloads (`--models-dir` -> `TENSA_ZOO_MODELS_DIR`
/// -> `$HOME/.cache/tensa-zoo/models`).
pub fn resolve_cache_dir(models_dir: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(d) = models_dir {
        return Ok(d.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var(ENV_MODELS_DIR)
        && !env_dir.trim().is_empty()
    {
        return Ok(PathBuf::from(env_dir));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Ok(PathBuf::from(home)
            .join(".cache")
            .join("tensa-zoo")
            .join("models"));
    }
    Err(
        "cannot determine cache directory: pass --models-dir or set HOME / TENSA_ZOO_MODELS_DIR"
            .into(),
    )
}

/// Searches `search_dirs` for the first existing file matching any candidate name in `filenames`.
#[must_use]
pub fn find_in_search_dirs(filenames: &[&str], search_dirs: &[PathBuf]) -> Option<PathBuf> {
    for dir in search_dirs {
        for name in filenames {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Resolves a model file using explicit `--model-path`, search directories, and optional
/// `--auto-fetch` with manifest SHA-256 verification.
pub fn resolve_model_file(
    filenames: &[&str],
    fetch_alias: &str,
    flags: &ModelResolveFlags,
    extra_first_dir: Option<&Path>,
    stderr: &mut impl Write,
) -> Result<PathBuf, String> {
    if let Some(explicit) = flags.model_path.as_deref() {
        if explicit.is_file() {
            return Ok(explicit.to_path_buf());
        }
        return Err(format!(
            "explicit --model-path does not exist: '{}'",
            explicit.display()
        ));
    }

    let mut search_dirs = Vec::new();
    if let Some(dir) = extra_first_dir {
        search_dirs.push(dir.to_path_buf());
    }
    for d in default_search_dirs(flags.models_dir.as_deref()) {
        if !search_dirs.contains(&d) {
            search_dirs.push(d);
        }
    }

    if let Some(found) = find_in_search_dirs(filenames, &search_dirs) {
        return Ok(found);
    }

    let primary = filenames.first().copied().unwrap_or(fetch_alias);
    if flags.auto_fetch {
        let cache_dir = resolve_cache_dir(flags.models_dir.as_deref())?;
        let fetched = fetch_files_with_manifest(
            filenames,
            &cache_dir,
            flags.base_url.as_deref(),
            false,
            stderr,
        )?;
        if let Some(path) = fetched.into_iter().next() {
            return Ok(path);
        }
    }

    let searched: Vec<String> = search_dirs
        .iter()
        .map(|d| format!("  - {}", d.display()))
        .collect();
    Err(format!(
        "could not locate model '{primary}'.\n\
Searched directories:\n{}\n\
Fix: run `tz fetch {fetch_alias}`, re-run with `--auto-fetch`, set `{ENV_MODELS_DIR}`, or pass `--model-path <file>`.",
        searched.join("\n")
    ))
}

/// Resolves an optional auxiliary asset (such as `glossa_en2zh_v5_6.glx`) without failing when
/// absent.
#[must_use]
pub fn find_optional_file(
    filenames: &[&str],
    flags: &ModelResolveFlags,
    extra_first_dir: Option<&Path>,
) -> Option<PathBuf> {
    let mut search_dirs = Vec::new();
    if let Some(dir) = extra_first_dir {
        search_dirs.push(dir.to_path_buf());
    }
    for d in default_search_dirs(flags.models_dir.as_deref()) {
        if !search_dirs.contains(&d) {
            search_dirs.push(d);
        }
    }
    find_in_search_dirs(filenames, &search_dirs)
}

/// Expands a `tz fetch <target>` alias into the list of checkpoint candidate filename sets to fetch.
pub fn expand_fetch_target(target: &str) -> Vec<Vec<String>> {
    let lower = target.to_ascii_lowercase();
    match lower.as_str() {
        "all" => MODEL_CATALOG
            .iter()
            .map(|m| {
                let mut names = vec![m.primary_file.to_owned()];
                names.extend(m.fallback_files.iter().map(|s| (*s).to_owned()));
                names
            })
            .collect(),
        "asr" => vec![
            vec!["moonshine_tiny_q4.mshn".into()],
            vec!["tinyasr_zh_rvq3b.tzf.gz".into()],
        ],
        "moonshine" | "asr-en" => vec![vec!["moonshine_tiny_q4.mshn".into()]],
        "tinyasr" | "asr-zh" => vec![vec!["tinyasr_zh_rvq3b.tzf.gz".into()]],
        "pii" | "openmed" | "openmed-pii" => vec![vec!["openmed_pii_33m_q4.pii".into()]],
        "translate" | "glossa" => vec![
            vec![
                "glossa_en2zh_v6_q4_mixed.glm".into(),
                "glossa_en2zh_v5_q4_mixed.glm".into(),
            ],
            vec![
                "glossa_en2zh_v5_6.glx".into(),
                "glossa_en2zh_v5_5.glx".into(),
            ],
            vec!["glossa_vocab_32k.json".into()],
        ],
        "opus-mt" | "opus_mt" | "opus" => vec![vec!["opus_mt_en_zh_q4.omt".into()]],
        "ocr" | "pp-ocrv5" | "ppocr" => vec![vec!["pp_ocrv5_mobile_i8.pocr".into()]],
        "embed" | "bge" | "bge-zh" => vec![vec!["bge_small_zh_v15_q4.bge".into()]],
        "chat" | "smollm2" | "llm" => vec![vec!["smollm2_135m_instruct_q4.sllm".into()]],
        _ => vec![vec![target.to_owned()]],
    }
}

/// Fetches a target alias or exact filename into `dest_dir`, verifying byte size and SHA-256
/// against the cached or remote `manifest.json`.
pub fn fetch_target(
    target: &str,
    dest_dir: &Path,
    base_url: Option<&str>,
    dry_run: bool,
    out: &mut impl Write,
) -> Result<Vec<PathBuf>, String> {
    let groups = expand_fetch_target(target);
    let mut resolved = Vec::new();
    for group in groups {
        let refs: Vec<&str> = group.iter().map(String::as_str).collect();
        let paths = fetch_files_with_manifest(&refs, dest_dir, base_url, dry_run, out)?;
        resolved.extend(paths);
    }
    Ok(resolved)
}

fn fetch_files_with_manifest(
    candidate_names: &[&str],
    dest_dir: &Path,
    base_url_override: Option<&str>,
    dry_run: bool,
    out: &mut impl Write,
) -> Result<Vec<PathBuf>, String> {
    let base_url = base_url_override
        .unwrap_or(DEFAULT_BASE_URL)
        .trim_end_matches('/');
    let manifest_bytes = load_or_fetch_manifest(dest_dir, base_url)?;
    let parsed = parse_manifest(&manifest_bytes)
        .map_err(|e| format!("failed to parse {MANIFEST_FILENAME}: {e}"))?;

    let effective_base = if let Some(u) = base_url_override {
        u.trim_end_matches('/').to_owned()
    } else if let Some(repo) = parsed.repo.as_deref() {
        format!(
            "https://huggingface.co/{}/resolve/main",
            repo.trim_matches('/')
        )
    } else {
        DEFAULT_BASE_URL.to_owned()
    };

    let entry = find_manifest_entry(&parsed.entries, candidate_names).ok_or_else(|| {
        format!(
            "none of [{}] found in {MANIFEST_FILENAME} (refusing unverified download)",
            candidate_names.join(", ")
        )
    })?;

    let dest_path = dest_dir.join(&entry.filename);
    let url = format!("{effective_base}/{}", entry.filename);

    if is_verified_local_file(&dest_path, entry.expected_bytes, &entry.expected_sha256)? {
        let _ = writeln!(
            out,
            "  [cached]   {} ({:.2} MiB)",
            entry.filename,
            entry.expected_bytes as f64 / 1_048_576.0
        );
        return Ok(vec![dest_path]);
    }

    if dry_run {
        let _ = writeln!(
            out,
            "  [download] {} ({:.2} MiB) <- {url}",
            entry.filename,
            entry.expected_bytes as f64 / 1_048_576.0
        );
        return Ok(vec![dest_path]);
    }

    fs::create_dir_all(dest_dir).map_err(|e| {
        format!(
            "failed to create cache directory '{}': {e}",
            dest_dir.display()
        )
    })?;
    let tmp_path = tmp_path_for(&dest_path);
    let _ = writeln!(
        out,
        "  [fetching] {} ({:.2} MiB) <- {url}",
        entry.filename,
        entry.expected_bytes as f64 / 1_048_576.0
    );
    curl_download(&url, &tmp_path)?;
    verify_and_commit_download(
        &tmp_path,
        &dest_path,
        entry.expected_bytes,
        &entry.expected_sha256,
    )
    .map_err(|e| format!("checksum verification failed for '{}': {e}", entry.filename))?;
    let _ = writeln!(
        out,
        "  [verified] {} -> {} (sha256={}...)",
        entry.filename,
        dest_path.display(),
        &entry.expected_sha256[..entry.expected_sha256.len().min(12)]
    );

    Ok(vec![dest_path])
}

fn find_manifest_entry<'a>(
    entries: &'a [ManifestEntry],
    candidate_names: &[&str],
) -> Option<&'a ManifestEntry> {
    for &name in candidate_names {
        if let Some(found) = entries.iter().find(|e| e.filename == name) {
            return Some(found);
        }
    }
    None
}

fn load_or_fetch_manifest(cache_dir: &Path, base_url: &str) -> Result<Vec<u8>, String> {
    let cached = cache_dir.join(MANIFEST_FILENAME);
    if cached.is_file() {
        return fs::read(&cached)
            .map_err(|e| format!("failed to read cached manifest '{}': {e}", cached.display()));
    }

    fs::create_dir_all(cache_dir).map_err(|e| {
        format!(
            "failed to create cache directory '{}': {e}",
            cache_dir.display()
        )
    })?;
    let url = format!("{base_url}/{MANIFEST_FILENAME}");
    let tmp = tmp_path_for(&cached);
    curl_download(&url, &tmp)?;
    let bytes = fs::read(&tmp).map_err(|e| {
        format!(
            "failed to read downloaded manifest '{}': {e}",
            tmp.display()
        )
    })?;
    // Validate JSON structure before atomically committing to cache.
    if let Err(err) = parse_manifest(&bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("downloaded {MANIFEST_FILENAME} is invalid: {err}"));
    }
    fs::rename(&tmp, &cached).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!(
            "failed to commit cached manifest '{}': {e}",
            cached.display()
        )
    })?;
    Ok(bytes)
}

fn is_verified_local_file(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<bool, String> {
    if !path.is_file() {
        return Ok(false);
    }
    let meta =
        fs::metadata(path).map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
    if meta.len() != expected_bytes {
        return Ok(false);
    }
    let bytes = fs::read(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let digest = sha256_bytes(&bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use core::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex == expected_sha256.to_ascii_lowercase())
}

fn tmp_path_for(dest_path: &Path) -> PathBuf {
    let mut os = dest_path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn curl_download(url: &str, tmp_path: &Path) -> Result<(), String> {
    let status = Command::new("curl")
        .args(["-fsSL", "--retry", "3", "-o"])
        .arg(tmp_path)
        .arg(url)
        .status()
        .map_err(|e| format!("failed to invoke `curl` to download {url}: {e}"))?;
    if !status.success() {
        let _ = fs::remove_file(tmp_path);
        return Err(format!("`curl -fsSL` failed with {status} for {url}"));
    }
    Ok(())
}

/// Reads a checkpoint file from disk, transparently decompressing RFC 1952 gzip streams
/// (such as `tinyasr_zh_rvq3b.tzf.gz`) via the system `gzip -dc` tool.
pub fn read_checkpoint_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let raw = fs::read(path)
        .map_err(|e| format!("failed to read checkpoint '{}': {e}", path.display()))?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let output = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .output()
            .map_err(|e| {
                format!(
                    "failed to invoke `gzip -dc` to decompress '{}': {e}",
                    path.display()
                )
            })?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "`gzip -dc` failed on '{}' ({}): {}",
                path.display(),
                output.status,
                err.trim()
            ));
        }
        return Ok(output.stdout);
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensa_zoo_pack::sha256::sha256_hex;

    fn make_temp_dir(label: &str) -> Result<PathBuf, String> {
        let dir = std::env::temp_dir().join(format!(
            "tensa_zoo_cli_weights_{label}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("mkdir failed: {e}"))?;
        Ok(dir)
    }

    #[test]
    fn search_dir_priority_matches_spec() -> Result<(), String> {
        let root = make_temp_dir("priority")?;
        let cli_dir = root.join("cli");
        let env_dir = root.join("env");
        let repo_cwd = root.join("repo");
        let studio_dir = repo_cwd.join("studio").join("public").join("models");
        let home_dir = root.join("home");
        let cache_dir = home_dir.join(".cache").join("tensa-zoo").join("models");

        for d in [&cli_dir, &env_dir, &studio_dir, &cache_dir] {
            fs::create_dir_all(d).map_err(|e| format!("mkdir failed: {e}"))?;
        }

        let dirs = build_search_dirs(
            Some(&cli_dir),
            Some(&env_dir),
            Some(&repo_cwd),
            Some(&home_dir),
        );
        assert_eq!(dirs[0], cli_dir);
        assert_eq!(dirs[1], env_dir);
        assert_eq!(dirs[2], studio_dir);
        assert_eq!(dirs[3], cache_dir);

        // Place file only in cache_dir -> found in cache_dir.
        fs::write(cache_dir.join("test.bin"), b"cache").map_err(|e| format!("write: {e}"))?;
        assert_eq!(
            find_in_search_dirs(&["test.bin"], &dirs),
            Some(cache_dir.join("test.bin"))
        );

        // Place file in studio_dir -> studio_dir wins over cache_dir.
        fs::write(studio_dir.join("test.bin"), b"studio").map_err(|e| format!("write: {e}"))?;
        assert_eq!(
            find_in_search_dirs(&["test.bin"], &dirs),
            Some(studio_dir.join("test.bin"))
        );

        // Place file in env_dir -> env_dir wins over studio_dir.
        fs::write(env_dir.join("test.bin"), b"env").map_err(|e| format!("write: {e}"))?;
        assert_eq!(
            find_in_search_dirs(&["test.bin"], &dirs),
            Some(env_dir.join("test.bin"))
        );

        // Place file in cli_dir -> cli_dir wins over all.
        fs::write(cli_dir.join("test.bin"), b"cli").map_err(|e| format!("write: {e}"))?;
        assert_eq!(
            find_in_search_dirs(&["test.bin"], &dirs),
            Some(cli_dir.join("test.bin"))
        );

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn dry_run_and_cached_fetch_verify_against_local_manifest() -> Result<(), String> {
        let dir = make_temp_dir("manifest_fetch")?;
        let payload = b"synthetic verified checkpoint";
        let digest = sha256_hex(payload);
        let manifest = format!(
            r#"{{
              "version": 1,
              "repo": "mlpupil/tensa-zoo-models",
              "files": {{
                "openmed_pii_33m_q4.pii": {{
                  "modelId": "openmed-pii",
                  "format": "PII1",
                  "bytes": {},
                  "sha256": "{digest}"
                }}
              }}
            }}"#,
            payload.len()
        );
        fs::write(dir.join(MANIFEST_FILENAME), manifest).map_err(|e| format!("write: {e}"))?;

        // Dry run before file exists reports [download].
        let mut dry_log = Vec::new();
        let _ = fetch_target("pii", &dir, None, true, &mut dry_log)?;
        let dry_str = String::from_utf8_lossy(&dry_log);
        assert!(dry_str.contains("[download] openmed_pii_33m_q4.pii"));

        // Write verified file -> live fetch reports [cached] without network I/O.
        fs::write(dir.join("openmed_pii_33m_q4.pii"), payload)
            .map_err(|e| format!("write: {e}"))?;
        let mut cached_log = Vec::new();
        let paths = fetch_target("pii", &dir, None, false, &mut cached_log)?;
        assert_eq!(paths, vec![dir.join("openmed_pii_33m_q4.pii")]);
        let cached_str = String::from_utf8_lossy(&cached_log);
        assert!(cached_str.contains("[cached]   openmed_pii_33m_q4.pii"));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
