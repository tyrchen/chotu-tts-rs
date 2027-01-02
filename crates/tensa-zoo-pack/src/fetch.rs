//! Pure-Rust manifest-driven model checkpoint fetcher with local SHA-256 cache reuse,
//! `--dry-run` planning, atomic temporary-file staging, and strict byte-length + FIPS 180-4
//! SHA-256 verification.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use crate::error::PackError;
use crate::inspect::{ManifestEntry, parse_manifest};
use crate::sha256::sha256_reader_hex;

/// Default Hugging Face Hub CDN base URL when neither `--base-url` nor `manifest.repo` is set.
pub const DEFAULT_BASE_URL: &str = "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main";

/// Options controlling [`plan_fetch`] and [`fetch_manifest`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FetchOptions {
    /// Optional case-insensitive substring filter matched against `filename` or `modelId`.
    pub model_filter: Option<String>,
    /// Optional base URL override (defaults to `https://huggingface.co/<repo>/resolve/main`).
    pub base_url: Option<String>,
    /// When `true`, inspects local cache and reports the fetch plan without any network I/O.
    pub dry_run: bool,
}

/// Planned action for a single manifest entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchEntryAction {
    /// File already exists in `out_dir` with matching byte size and SHA-256 digest.
    Cached,
    /// File is missing or fails integrity verification and must be downloaded.
    Download,
}

/// Planned fetch entry returned by [`plan_fetch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchEntryPlan {
    /// Relative filename from `manifest.json`.
    pub filename: String,
    /// Optional `modelId` from `manifest.json`.
    pub model_id: Option<String>,
    /// Full remote download URL.
    pub url: String,
    /// Destination path on disk.
    pub dest_path: PathBuf,
    /// Expected byte length from `manifest.json`.
    pub expected_bytes: u64,
    /// Expected lowercase hex SHA-256 digest from `manifest.json`.
    pub expected_sha256: String,
    /// Whether this entry is already cached or needs to be downloaded.
    pub action: FetchEntryAction,
}

/// Aggregated fetch plan computed by [`plan_fetch`] without performing network I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchPlan {
    /// Manifest schema version.
    pub version: u64,
    /// Resolved remote base URL (no trailing slash).
    pub base_url: String,
    /// Matched entries in deterministic filename order.
    pub entries: Vec<FetchEntryPlan>,
    /// Number of matched entries already cached with valid size and SHA-256.
    pub cached_count: usize,
    /// Total bytes already cached locally.
    pub cached_bytes: u64,
    /// Number of matched entries requiring download.
    pub download_count: usize,
    /// Total bytes to download over the network.
    pub download_bytes: u64,
}

/// Result summary returned by [`fetch_manifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchSummary {
    /// Number of entries skipped because they already matched size and SHA-256 locally.
    pub cached_count: usize,
    /// Number of entries newly downloaded and verified (`0` in `dry_run` mode).
    pub downloaded_count: usize,
    /// Number of entries planned for download (equals `downloaded_count` in live mode).
    pub planned_download_count: usize,
    /// Total bytes newly downloaded (`0` in `dry_run` mode).
    pub downloaded_bytes: u64,
    /// Total bytes planned for download.
    pub planned_download_bytes: u64,
}

fn validate_relative_filename(filename: &str) -> Result<(), PackError> {
    if filename.is_empty() {
        return Err(PackError::Manifest(
            "manifest entry has empty filename".into(),
        ));
    }
    let path = Path::new(filename);
    if path.is_absolute() {
        return Err(PackError::Manifest(format!(
            "manifest filename '{filename}' must be relative"
        )));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir
            | Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return Err(PackError::Manifest(format!(
                    "manifest filename '{filename}' contains forbidden path component"
                )));
            }
        }
    }
    Ok(())
}

fn resolve_base_url(repo: Option<&str>, override_url: Option<&str>) -> String {
    let raw = if let Some(url) = override_url {
        url.to_owned()
    } else if let Some(r) = repo {
        format!(
            "https://huggingface.co/{}/resolve/main",
            r.trim_matches('/')
        )
    } else {
        DEFAULT_BASE_URL.to_owned()
    };
    raw.trim_end_matches('/').to_owned()
}

fn matches_model_filter(entry: &ManifestEntry, filter_lower: Option<&str>) -> bool {
    let Some(needle) = filter_lower else {
        return true;
    };
    if entry.filename.to_ascii_lowercase().contains(needle) {
        return true;
    }
    entry
        .model_id
        .as_deref()
        .is_some_and(|id| id.to_ascii_lowercase().contains(needle))
}

fn is_valid_cached_file(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<bool, PackError> {
    if !path.is_file() {
        return Ok(false);
    }
    let meta = fs::metadata(path)?;
    if meta.len() != expected_bytes {
        return Ok(false);
    }
    let mut f = File::open(path)?;
    let (actual_bytes, actual_sha256) = sha256_reader_hex(&mut f)?;
    Ok(actual_bytes == expected_bytes && actual_sha256 == expected_sha256)
}

/// Computes a deterministic fetch plan for `manifest_bytes` into `out_dir` without performing any
/// network I/O or creating files.
pub fn plan_fetch(
    manifest_bytes: &[u8],
    out_dir: &Path,
    options: &FetchOptions,
) -> Result<FetchPlan, PackError> {
    let parsed = parse_manifest(manifest_bytes)?;
    let base_url = resolve_base_url(parsed.repo.as_deref(), options.base_url.as_deref());
    let filter_lower = options.model_filter.as_deref().map(str::to_ascii_lowercase);

    let mut entries = Vec::new();
    let mut cached_count = 0usize;
    let mut cached_bytes = 0u64;
    let mut download_count = 0usize;
    let mut download_bytes = 0u64;

    for item in parsed.entries {
        if !matches_model_filter(&item, filter_lower.as_deref()) {
            continue;
        }
        validate_relative_filename(&item.filename)?;
        let dest_path = out_dir.join(&item.filename);
        let action =
            if is_valid_cached_file(&dest_path, item.expected_bytes, &item.expected_sha256)? {
                cached_count += 1;
                cached_bytes = cached_bytes.saturating_add(item.expected_bytes);
                FetchEntryAction::Cached
            } else {
                download_count += 1;
                download_bytes = download_bytes.saturating_add(item.expected_bytes);
                FetchEntryAction::Download
            };

        let url = format!("{base_url}/{}", item.filename);
        entries.push(FetchEntryPlan {
            filename: item.filename,
            model_id: item.model_id,
            url,
            dest_path,
            expected_bytes: item.expected_bytes,
            expected_sha256: item.expected_sha256,
            action,
        });
    }

    Ok(FetchPlan {
        version: parsed.version,
        base_url,
        entries,
        cached_count,
        cached_bytes,
        download_count,
        download_bytes,
    })
}

/// Verifies a staged temporary download file (`tmp_path`) against `expected_bytes` and
/// `expected_sha256`, atomically renaming it to `dest_path` on match or deleting `tmp_path` and
/// returning [`PackError::Fetch`] on any mismatch.
pub fn verify_and_commit_download(
    tmp_path: &Path,
    dest_path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<(), PackError> {
    let expected_lower = expected_sha256.to_ascii_lowercase();
    let check_result = (|| -> Result<(), PackError> {
        let mut f = File::open(tmp_path)?;
        let (actual_bytes, actual_sha256) = sha256_reader_hex(&mut f)?;
        if actual_bytes != expected_bytes {
            return Err(PackError::Fetch(format!(
                "size mismatch for {}: expected {expected_bytes} bytes, got {actual_bytes}",
                dest_path.display()
            )));
        }
        if actual_sha256 != expected_lower {
            return Err(PackError::Fetch(format!(
                "sha256 mismatch for {}: expected {expected_lower}, got {actual_sha256}",
                dest_path.display()
            )));
        }
        Ok(())
    })();

    if let Err(err) = check_result {
        let _ = fs::remove_file(tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(tmp_path, dest_path) {
        let _ = fs::remove_file(tmp_path);
        return Err(PackError::Io(err));
    }
    Ok(())
}

fn tmp_path_for(dest_path: &Path) -> PathBuf {
    let mut os = dest_path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn curl_download(url: &str, tmp_path: &Path) -> Result<(), PackError> {
    let status = Command::new("curl")
        .args(["-fsSL", "--retry", "3", "-o"])
        .arg(tmp_path)
        .arg(url)
        .status()
        .map_err(|err| PackError::Fetch(format!("failed to spawn curl for {url}: {err}")))?;
    if !status.success() {
        let _ = fs::remove_file(tmp_path);
        return Err(PackError::Fetch(format!(
            "curl failed with status {status} downloading {url}"
        )));
    }
    Ok(())
}

/// Fetches all manifest entries matching `options` into `out_dir`, printing progress to `out`.
///
/// - Skips files that already exist with exact size & SHA-256 (`[cached]`).
/// - In `dry_run` mode, prints the exact fetch plan without network I/O.
/// - Otherwise downloads via `curl -fsSL --retry 3` into `<path>.tmp`, verifies byte length and
///   SHA-256, and atomically renames to `<path>` (removing `.tmp` on error).
pub fn fetch_manifest<W: Write>(
    manifest_bytes: &[u8],
    out_dir: &Path,
    options: &FetchOptions,
    out: &mut W,
) -> Result<FetchSummary, PackError> {
    let plan = plan_fetch(manifest_bytes, out_dir, options)?;

    writeln!(
        out,
        "Manifest:  v{} (base: {})",
        plan.version, plan.base_url
    )?;

    if options.dry_run {
        for entry in &plan.entries {
            match entry.action {
                FetchEntryAction::Cached => {
                    writeln!(
                        out,
                        "  [cached]   {} ({} bytes)",
                        entry.filename, entry.expected_bytes
                    )?;
                }
                FetchEntryAction::Download => {
                    writeln!(
                        out,
                        "  [download] {} ({} bytes) <- {}",
                        entry.filename, entry.expected_bytes, entry.url
                    )?;
                }
            }
        }
        writeln!(
            out,
            "Dry-run:   {} files ({} cached, {} to download, {} bytes / {:.2} MiB)",
            plan.entries.len(),
            plan.cached_count,
            plan.download_count,
            plan.download_bytes,
            plan.download_bytes as f64 / 1_048_576.0
        )?;
        return Ok(FetchSummary {
            cached_count: plan.cached_count,
            downloaded_count: 0,
            planned_download_count: plan.download_count,
            downloaded_bytes: 0,
            planned_download_bytes: plan.download_bytes,
        });
    }

    fs::create_dir_all(out_dir)?;

    let mut downloaded_count = 0usize;
    let mut downloaded_bytes = 0u64;

    for entry in &plan.entries {
        if entry.action == FetchEntryAction::Cached {
            writeln!(
                out,
                "  [cached]   {} ({} bytes)",
                entry.filename, entry.expected_bytes
            )?;
            continue;
        }

        if let Some(parent) = entry.dest_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = tmp_path_for(&entry.dest_path);
        curl_download(&entry.url, &tmp_path)?;
        verify_and_commit_download(
            &tmp_path,
            &entry.dest_path,
            entry.expected_bytes,
            &entry.expected_sha256,
        )?;
        downloaded_count += 1;
        downloaded_bytes = downloaded_bytes.saturating_add(entry.expected_bytes);
        writeln!(
            out,
            "  [fetched]  {} ({} bytes, sha256={})",
            entry.filename, entry.expected_bytes, entry.expected_sha256
        )?;
    }

    writeln!(
        out,
        "Summary:   {} cached, {} downloaded ({} bytes / {:.2} MiB)",
        plan.cached_count,
        downloaded_count,
        downloaded_bytes,
        downloaded_bytes as f64 / 1_048_576.0
    )?;

    Ok(FetchSummary {
        cached_count: plan.cached_count,
        downloaded_count,
        planned_download_count: plan.download_count,
        downloaded_bytes,
        planned_download_bytes: plan.download_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256_hex;

    fn make_temp_dir(label: &str) -> Result<PathBuf, std::io::Error> {
        let dir = std::env::temp_dir().join(format!(
            "tensa_zoo_pack_fetch_{label}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn dry_run_plans_cached_filtered_and_missing_entries() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = make_temp_dir("dry_run")?;
        let cached_bytes = b"valid smollm2 checkpoint bytes";
        let cached_hash = sha256_hex(cached_bytes);
        let missing_hash = sha256_hex(b"ettin checkpoint bytes");
        let corrupt_expected = b"tinyclip checkpoint bytes";
        let corrupt_hash = sha256_hex(corrupt_expected);

        fs::write(dir.join("smollm2_q4.sllm"), cached_bytes)?;
        // Same byte length as corrupt_expected, wrong content -> must be redownloaded
        fs::write(
            dir.join("tinyclip_q4.tclip"),
            vec![b'x'; corrupt_expected.len()],
        )?;

        let manifest = format!(
            r#"{{
              "version": 1,
              "repo": "mlpupil/tensa-zoo-models",
              "files": {{
                "smollm2_q4.sllm": {{ "modelId": "smollm2", "format": "SLLM", "bytes": {}, "sha256": "{}" }},
                "ettin_q4.ettin": {{ "modelId": "ettin", "format": "ETIN", "bytes": 22, "sha256": "{}" }},
                "tinyclip_q4.tclip": {{ "modelId": "tinyclip", "format": "TCLP", "bytes": {}, "sha256": "{}" }}
              }}
            }}"#,
            cached_bytes.len(),
            cached_hash,
            missing_hash,
            corrupt_expected.len(),
            corrupt_hash
        );

        let mut log = Vec::new();
        let summary = fetch_manifest(
            manifest.as_bytes(),
            &dir,
            &FetchOptions {
                model_filter: None,
                base_url: Some("https://cdn.example.test/models/".into()),
                dry_run: true,
            },
            &mut log,
        )?;
        assert_eq!(summary.cached_count, 1);
        assert_eq!(summary.downloaded_count, 0);
        assert_eq!(summary.planned_download_count, 2);
        assert_eq!(
            summary.planned_download_bytes,
            22 + corrupt_expected.len() as u64
        );
        let text = String::from_utf8(log)?;
        assert!(text.contains("[cached]   smollm2_q4.sllm"));
        assert!(text.contains("[download] ettin_q4.ettin"));
        assert!(text.contains("[download] tinyclip_q4.tclip"));
        assert!(text.contains("https://cdn.example.test/models/ettin_q4.ettin"));
        assert!(!dir.join("ettin_q4.ettin").exists());

        // Filter by --model substring (case-insensitive)
        let filtered = plan_fetch(
            manifest.as_bytes(),
            &dir,
            &FetchOptions {
                model_filter: Some("SMOLLM".into()),
                base_url: None,
                dry_run: true,
            },
        )?;
        assert_eq!(filtered.entries.len(), 1);
        assert_eq!(filtered.cached_count, 1);
        assert_eq!(filtered.download_count, 0);
        assert_eq!(filtered.base_url, DEFAULT_BASE_URL);

        // Live fetch on already-cached filtered entry performs zero network calls
        let mut live_log = Vec::new();
        let live_summary = fetch_manifest(
            manifest.as_bytes(),
            &dir,
            &FetchOptions {
                model_filter: Some("smollm2".into()),
                base_url: None,
                dry_run: false,
            },
            &mut live_log,
        )?;
        assert_eq!(live_summary.cached_count, 1);
        assert_eq!(live_summary.downloaded_count, 0);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn verify_and_commit_handles_ok_size_mismatch_and_hash_mismatch()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = make_temp_dir("commit")?;
        let payload = b"verified model checkpoint";
        let good_hash = sha256_hex(payload);

        // 1. Success path: atomic rename removes .tmp and writes dest
        let dest = dir.join("model.bin");
        let tmp = tmp_path_for(&dest);
        fs::write(&tmp, payload)?;
        verify_and_commit_download(&tmp, &dest, payload.len() as u64, &good_hash)?;
        assert!(!tmp.exists());
        assert_eq!(fs::read(&dest)?, payload);

        // 2. Size mismatch removes .tmp and errors
        let bad_size_dest = dir.join("bad_size.bin");
        let bad_size_tmp = tmp_path_for(&bad_size_dest);
        fs::write(&bad_size_tmp, b"short")?;
        let err = match verify_and_commit_download(&bad_size_tmp, &bad_size_dest, 999, &good_hash) {
            Ok(()) => return Err("expected size mismatch error".into()),
            Err(e) => e,
        };
        assert!(err.to_string().contains("size mismatch"));
        assert!(!bad_size_tmp.exists());
        assert!(!bad_size_dest.exists());

        // 3. Hash mismatch removes .tmp and errors
        let bad_hash_dest = dir.join("bad_hash.bin");
        let bad_hash_tmp = tmp_path_for(&bad_hash_dest);
        fs::write(&bad_hash_tmp, vec![0xABu8; payload.len()])?;
        let err = match verify_and_commit_download(
            &bad_hash_tmp,
            &bad_hash_dest,
            payload.len() as u64,
            &good_hash,
        ) {
            Ok(()) => return Err("expected sha256 mismatch error".into()),
            Err(e) => e,
        };
        assert!(err.to_string().contains("sha256 mismatch"));
        assert!(!bad_hash_tmp.exists());
        assert!(!bad_hash_dest.exists());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rejects_path_traversal_in_manifest_filename() -> Result<(), Box<dyn std::error::Error>> {
        let dir = make_temp_dir("traversal")?;
        let hash = sha256_hex(b"abc");
        let manifest = format!(
            r#"{{ "version": 1, "files": {{ "../escape.bin": {{ "bytes": 3, "sha256": "{hash}" }} }} }}"#
        );
        let res = plan_fetch(manifest.as_bytes(), &dir, &FetchOptions::default());
        assert!(res.is_err());
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
