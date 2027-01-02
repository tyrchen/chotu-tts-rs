//! Single-file, stdin/stdout, and multi-threaded directory Markdown translation driver.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use glossa_core::{DecodeMode, GlossaEngine, UserGlossary};

/// Summary metrics for a translation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranslateStats {
    /// Number of files translated (1 for single file or stdin).
    pub files: usize,
    /// Number of output characters (excluding whitespace) generated.
    pub output_chars: usize,
    /// Number of CJK ideographs generated.
    pub cjk_chars: usize,
}

/// Translates an entire document directly via `GlossaEngine::translate_document_with_mode`.
#[must_use]
pub fn translate_whole_document(
    engine: &GlossaEngine,
    text: &str,
    glossary: Option<&UserGlossary>,
    mode: DecodeMode,
    prev_context: bool,
) -> String {
    let is_uni = engine.tokenizer().is_unigram();
    let max_active = if is_uni {
        3200
    } else {
        glossa_core::engine::DEFAULT_MAX_ACTIVE_VOCAB
    };
    engine.translate_document_with_mode(text, glossary, max_active, is_uni, mode, prev_context)
}

/// Translates one Markdown/text document, splitting along top-level `## ` sections (keeping
/// YAML frontmatter atomic in chunk 0 and never splitting fenced code blocks) when `jobs > 1`.
#[must_use]
pub fn translate_document_parallel(
    engine: &GlossaEngine,
    text: &str,
    glossary: Option<&UserGlossary>,
    mode: DecodeMode,
    prev_context: bool,
    jobs: usize,
) -> String {
    if jobs <= 1 {
        return translate_whole_document(engine, text, glossary, mode, prev_context);
    }

    let chunks = split_markdown_sections(text);
    if chunks.len() <= 1 {
        return translate_whole_document(engine, text, glossary, mode, prev_context);
    }

    let workers = jobs.min(chunks.len());
    let next_idx = AtomicUsize::new(0);
    let mut worker_buckets: Vec<Vec<(usize, String)>> = vec![Vec::new(); workers];

    std::thread::scope(|scope| {
        for bucket in &mut worker_buckets {
            let next_ref = &next_idx;
            let chunks_ref = &chunks;
            scope.spawn(move || {
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= chunks_ref.len() {
                        break;
                    }
                    let (body, sep) = &chunks_ref[i];
                    let translated =
                        translate_whole_document(engine, body, glossary, mode, prev_context);
                    let mut combined = String::with_capacity(translated.len() + sep.len());
                    combined.push_str(&translated);
                    combined.push_str(sep);
                    bucket.push((i, combined));
                }
            });
        }
    });

    let mut ordered = vec![String::new(); chunks.len()];
    for bucket in worker_buckets {
        for (idx, piece) in bucket {
            ordered[idx] = piece;
        }
    }
    ordered.concat()
}

/// Recursively collects all `.md` files under `root`, sorted deterministically by path.
pub fn collect_markdown_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    collect_markdown_recursive(root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_markdown_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory '{}': {e}", dir.display()))?;
    for entry in entries {
        let entry =
            entry.map_err(|e| format!("failed to read entry in '{}': {e}", dir.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
        if file_type.is_dir() {
            collect_markdown_recursive(&path, out)?;
        } else if file_type.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Translates all `.md` files under `in_dir` in parallel across `jobs` threads sharing one
/// immutable `&GlossaEngine`, writing either to `out_dir` (preserving relative directory layout)
/// or overwriting files in place when `out_dir` is `None`.
pub fn translate_directory(
    engine: &GlossaEngine,
    in_dir: &Path,
    out_dir: Option<&Path>,
    glossary: Option<&UserGlossary>,
    mode: DecodeMode,
    prev_context: bool,
    jobs: usize,
) -> Result<TranslateStats, String> {
    let files = collect_markdown_files(in_dir)?;
    if files.is_empty() {
        return Ok(TranslateStats {
            files: 0,
            output_chars: 0,
            cjk_chars: 0,
        });
    }

    let workers = jobs.max(1).min(files.len());
    let next_idx = AtomicUsize::new(0);
    let mut worker_results: Vec<Result<(usize, usize), String>> =
        (0..workers).map(|_| Ok((0, 0))).collect();

    std::thread::scope(|scope| {
        for slot in &mut worker_results {
            let next_ref = &next_idx;
            let files_ref = &files;
            scope.spawn(move || {
                let mut total_chars = 0usize;
                let mut total_cjk = 0usize;
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= files_ref.len() {
                        break;
                    }
                    let src_path = &files_ref[i];
                    let dst_path = match out_dir {
                        Some(base_out) => match src_path.strip_prefix(in_dir) {
                            Ok(rel) => base_out.join(rel),
                            Err(e) => {
                                *slot = Err(format!(
                                    "failed to compute relative path for '{}': {e}",
                                    src_path.display()
                                ));
                                return;
                            }
                        },
                        None => src_path.clone(),
                    };

                    let content = match fs::read_to_string(src_path) {
                        Ok(c) => c,
                        Err(e) => {
                            *slot = Err(format!("failed to read '{}': {e}", src_path.display()));
                            return;
                        }
                    };
                    let translated =
                        translate_whole_document(engine, &content, glossary, mode, prev_context);
                    if let Some(parent) = dst_path.parent()
                        && !parent.as_os_str().is_empty()
                        && let Err(e) = fs::create_dir_all(parent)
                    {
                        *slot = Err(format!(
                            "failed to create directory '{}': {e}",
                            parent.display()
                        ));
                        return;
                    }
                    if let Err(e) = fs::write(&dst_path, &translated) {
                        *slot = Err(format!("failed to write '{}': {e}", dst_path.display()));
                        return;
                    }
                    let (chars, cjk) = count_output_chars(&translated);
                    total_chars += chars;
                    total_cjk += cjk;
                }
                *slot = Ok((total_chars, total_cjk));
            });
        }
    });

    let mut output_chars = 0usize;
    let mut cjk_chars = 0usize;
    for res in worker_results {
        let (chars, cjk) = res?;
        output_chars += chars;
        cjk_chars += cjk;
    }

    Ok(TranslateStats {
        files: files.len(),
        output_chars,
        cjk_chars,
    })
}

/// Counts `(non_whitespace_chars, cjk_ideographs)` in `text`.
#[must_use]
pub fn count_output_chars(text: &str) -> (usize, usize) {
    let mut non_ws = 0usize;
    let mut cjk = 0usize;
    for ch in text.chars() {
        if !ch.is_whitespace() {
            non_ws += 1;
        }
        if is_cjk(ch) {
            cjk += 1;
        }
    }
    (non_ws, cjk)
}

const fn is_cjk(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
    )
}

/// Splits a Markdown document into lossless `(section_body, trailing_separator)` pairs on
/// top-level `## ` headings (outside YAML frontmatter and fenced code blocks).
///
/// Guarantees:
/// - Reconcatenating every `(body, sep)` reproduces `text` byte-for-byte.
/// - YAML frontmatter (`---\n...\n---`) always stays at the start of chunk 0.
/// - Fenced code blocks (` ``` ` / ` ~~~ `) are never split across chunks.
#[must_use]
pub fn split_markdown_sections(text: &str) -> Vec<(String, String)> {
    let mut split_points: Vec<usize> = Vec::new();
    let mut offset = 0usize;
    let mut in_frontmatter = false;
    let mut line_idx = 0usize;
    let mut fence: Option<(u8, usize)> = None;

    for raw_line in text.split_inclusive('\n') {
        let trimmed = raw_line.trim_end_matches(['\r', '\n']);

        if line_idx == 0 && trimmed == "---" {
            in_frontmatter = true;
            offset += raw_line.len();
            line_idx += 1;
            continue;
        }
        if in_frontmatter {
            if trimmed == "---" {
                in_frontmatter = false;
            }
            offset += raw_line.len();
            line_idx += 1;
            continue;
        }

        if let Some((f_ch, f_len)) = fence {
            let t = trimmed.trim();
            if t.len() >= f_len && t.bytes().all(|b| b == f_ch) {
                fence = None;
            }
        } else if let Some(opened) = detect_fence_open(trimmed) {
            fence = Some(opened);
        } else if offset > 0 && trimmed.starts_with("## ") {
            split_points.push(offset);
        }

        offset += raw_line.len();
        line_idx += 1;
    }

    if split_points.is_empty() {
        return vec![(text.to_owned(), String::new())];
    }

    let mut sections = Vec::with_capacity(split_points.len() + 1);
    let mut start = 0usize;
    for end in split_points {
        let slice = &text[start..end];
        let trimmed_end = slice.trim_end_matches(['\r', '\n']);
        let sep = &slice[trimmed_end.len()..];
        sections.push((trimmed_end.to_owned(), sep.to_owned()));
        start = end;
    }
    let tail = &text[start..];
    let trimmed_tail = tail.trim_end_matches(['\r', '\n']);
    let tail_sep = &tail[trimmed_tail.len()..];
    sections.push((trimmed_tail.to_owned(), tail_sep.to_owned()));
    sections
}

fn detect_fence_open(line: &str) -> Option<(u8, usize)> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let first = *trimmed.as_bytes().first()?;
    if first != b'`' && first != b'~' {
        return None;
    }
    let run = trimmed.bytes().take_while(|&b| b == first).count();
    if run < 3 {
        return None;
    }
    if first == b'`' && trimmed[run..].contains('`') {
        return None;
    }
    Some((first, run))
}
