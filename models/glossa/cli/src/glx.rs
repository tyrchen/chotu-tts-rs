//! Pure-Rust `.glx` v1 binary lexicon reader, TSV term merger, and pack writer.
//!
//! Replaces offline Python `.glx` packing scripts: loads any existing `.glx` v1 file,
//! preserves its `core_vocab` and exact CSR lexical shortlist rows verbatim, merges new or
//! updated TSV entries, and validates the serialized output round-trip through
//! `glossa_core::GlossaLexicon::from_bytes`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use glossa_core::lexicon::{GLX_MAGIC, GLX_VERSION, domain, normalize_key};
use glossa_core::{GlossaLexicon, LexiconEntry};

/// Unpacked components of a `.glx` v1 binary container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawGlx {
    /// Sorted glossary entries (`source`, `target_primary`, `target_alt`, `domain_mask`).
    pub entries: Vec<LexiconEntry>,
    /// Core target vocabulary IDs (`V_core`).
    pub core_vocab: Vec<u16>,
    /// Per-source CSR lexical shortlist rows (`src_token_id -> Vec<tgt_token_id>`).
    pub shortlist_rows: Vec<Vec<u16>>,
}

/// Summary statistics returned by [`extend_glx_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtendStats {
    /// Entry count in the base `.glx`.
    pub base_entries: usize,
    /// Number of brand-new normalized keys added from TSV.
    pub added_entries: usize,
    /// Number of existing normalized keys overridden from TSV.
    pub updated_entries: usize,
    /// Total entries in the extended `.glx`.
    pub total_entries: usize,
    /// Core target vocabulary size preserved from base `.glx`.
    pub core_vocab_len: usize,
    /// Number of CSR shortlist rows preserved from base `.glx`.
    pub shortlist_rows_len: usize,
    /// Total serialized byte length of the extended `.glx`.
    pub output_bytes: usize,
}

/// Parses a `.glx` v1 binary buffer into its raw entries, `core_vocab`, and CSR shortlist rows.
pub fn unpack_glx(bytes: &[u8]) -> Result<RawGlx, String> {
    let mut pos = 0usize;
    let magic = read_bytes(bytes, &mut pos, 4)?;
    if magic != GLX_MAGIC {
        return Err("invalid .glx magic header (expected GLX1)".into());
    }
    let version = read_u32(bytes, &mut pos)?;
    if version != GLX_VERSION {
        return Err(format!(
            "unsupported .glx version {version} (expected {GLX_VERSION})"
        ));
    }
    let entry_count = read_u32(bytes, &mut pos)? as usize;
    let src_count = read_u32(bytes, &mut pos)? as usize;
    let core_count = read_u32(bytes, &mut pos)? as usize;
    let targets_count = read_u32(bytes, &mut pos)? as usize;
    let _reserved = read_bytes(bytes, &mut pos, 8)?;

    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let slen = usize::from(read_u16(bytes, &mut pos)?);
        let plen = usize::from(read_u16(bytes, &mut pos)?);
        let alen = usize::from(read_u16(bytes, &mut pos)?);
        let domain_mask = read_u16(bytes, &mut pos)?;

        let source = std::str::from_utf8(read_bytes(bytes, &mut pos, slen)?)
            .map_err(|_| String::from("invalid UTF-8 in .glx entry source"))?
            .to_owned();
        let target_primary = std::str::from_utf8(read_bytes(bytes, &mut pos, plen)?)
            .map_err(|_| String::from("invalid UTF-8 in .glx entry target_primary"))?
            .to_owned();
        let target_alt = if alen > 0 {
            let s = std::str::from_utf8(read_bytes(bytes, &mut pos, alen)?)
                .map_err(|_| String::from("invalid UTF-8 in .glx entry target_alt"))?
                .to_owned();
            Some(s)
        } else {
            None
        };
        entries.push(LexiconEntry {
            source,
            target_primary,
            target_alt,
            domain_mask,
        });
    }

    let core_bytes = read_bytes(
        bytes,
        &mut pos,
        core_count
            .checked_mul(2)
            .ok_or_else(|| String::from("core_vocab size overflow"))?,
    )?;
    let core_vocab: Vec<u16> = core_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();

    let offsets_len = if src_count > 0 { src_count + 1 } else { 1 };
    let offsets: Vec<u32> = if pos < bytes.len() {
        let off_bytes = read_bytes(
            bytes,
            &mut pos,
            offsets_len
                .checked_mul(4)
                .ok_or_else(|| String::from("shortlist offsets size overflow"))?,
        )?;
        off_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    } else {
        vec![0]
    };

    let tgt_bytes = read_bytes(
        bytes,
        &mut pos,
        targets_count
            .checked_mul(2)
            .ok_or_else(|| String::from("shortlist targets size overflow"))?,
    )?;
    let targets: Vec<u16> = tgt_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();

    if let Some(&last) = offsets.last()
        && (last as usize) != targets.len()
    {
        return Err(format!(
            "corrupted .glx CSR layout: final offset {last} != targets len {}",
            targets.len()
        ));
    }

    let mut shortlist_rows = Vec::with_capacity(src_count);
    for idx in 0..src_count {
        let start = offsets[idx] as usize;
        let end = offsets[idx + 1] as usize;
        let row = targets
            .get(start..end)
            .ok_or_else(|| format!("corrupted .glx CSR row {idx} ({start}..{end})"))?;
        shortlist_rows.push(row.to_vec());
    }

    Ok(RawGlx {
        entries,
        core_vocab,
        shortlist_rows,
    })
}

/// Parses a pipe-separated domain mask specification such as `SYSTEMS|AI_ML|CLOUD_WEB`,
/// `TECH|GENERAL`, `GENERAL`, or a numeric mask (`0x000e` / `14`).
pub fn parse_domain_mask(spec: &str) -> Result<u16, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(domain::SYSTEMS | domain::AI_ML | domain::CLOUD_WEB);
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return u16::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid hex domain mask '{trimmed}'"));
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return trimmed
            .parse::<u16>()
            .map_err(|_| format!("invalid integer domain mask '{trimmed}'"));
    }

    let mut mask = 0u16;
    for part in trimmed.split('|') {
        let token = part.trim().to_ascii_uppercase();
        if token.is_empty() {
            continue;
        }
        let bit = match token.as_str() {
            "GENERAL" => domain::GENERAL,
            "SYSTEMS" => domain::SYSTEMS,
            "AI_ML" | "AIML" => domain::AI_ML,
            "CLOUD_WEB" | "CLOUD" | "WEB" => domain::CLOUD_WEB,
            "FINANCE" => domain::FINANCE,
            "SCIENCE" => domain::SCIENCE,
            "TECH" => domain::SYSTEMS | domain::AI_ML | domain::CLOUD_WEB,
            other => {
                return Err(format!(
                    "unknown domain mask token '{other}' (expected GENERAL, SYSTEMS, AI_ML, CLOUD_WEB, FINANCE, SCIENCE, or TECH)"
                ));
            }
        };
        mask |= bit;
    }
    if mask == 0 {
        return Err(format!("empty domain mask '{trimmed}'"));
    }
    Ok(mask)
}

/// Formats a 16-bit domain bitmask back into pipe-separated symbolic names.
#[must_use]
pub fn format_domain_mask(mask: u16) -> String {
    let mut parts = Vec::new();
    if (mask & domain::GENERAL) != 0 {
        parts.push("GENERAL");
    }
    if (mask & domain::SYSTEMS) != 0 {
        parts.push("SYSTEMS");
    }
    if (mask & domain::AI_ML) != 0 {
        parts.push("AI_ML");
    }
    if (mask & domain::CLOUD_WEB) != 0 {
        parts.push("CLOUD_WEB");
    }
    if (mask & domain::FINANCE) != 0 {
        parts.push("FINANCE");
    }
    if (mask & domain::SCIENCE) != 0 {
        parts.push("SCIENCE");
    }
    if parts.is_empty() {
        format!("0x{mask:04x}")
    } else {
        parts.join("|")
    }
}

/// Parses a TSV terms file (`source\tprimary[\talt[\tdomain_mask]]`) into [`LexiconEntry`] rows.
pub fn parse_terms_tsv(tsv: &str) -> Result<Vec<LexiconEntry>, String> {
    let mut out = Vec::new();
    for (idx, raw_line) in tsv.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 2 || cols.len() > 4 {
            return Err(format!(
                "terms TSV line {line_no}: expected 2..=4 tab-separated columns, got {}",
                cols.len()
            ));
        }
        let source = normalize_key(cols[0]);
        let target_primary = cols[1].trim().to_owned();
        if source.is_empty() || target_primary.is_empty() {
            return Err(format!(
                "terms TSV line {line_no}: empty source or primary target"
            ));
        }
        let target_alt = cols
            .get(2)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let domain_mask = match cols.get(3).map(|s| s.trim()) {
            Some(spec) if !spec.is_empty() => {
                parse_domain_mask(spec).map_err(|e| format!("terms TSV line {line_no}: {e}"))?
            }
            _ => domain::SYSTEMS | domain::AI_ML | domain::CLOUD_WEB,
        };
        out.push(LexiconEntry {
            source,
            target_primary,
            target_alt,
            domain_mask,
        });
    }
    Ok(out)
}

/// Merges `extra_entries` into `base_bytes`, preserving `core_vocab` and CSR shortlist verbatim.
pub fn extend_glx_bytes(
    base_bytes: &[u8],
    extra_entries: Vec<LexiconEntry>,
) -> Result<(Vec<u8>, ExtendStats), String> {
    let raw = unpack_glx(base_bytes)?;
    let base_entries = raw.entries.len();

    let mut merged: BTreeMap<String, LexiconEntry> = BTreeMap::new();
    for entry in raw.entries {
        let key = normalize_key(&entry.source);
        if !key.is_empty() && !entry.target_primary.is_empty() {
            merged.insert(
                key.clone(),
                LexiconEntry {
                    source: key,
                    target_primary: entry.target_primary,
                    target_alt: entry.target_alt,
                    domain_mask: entry.domain_mask,
                },
            );
        }
    }

    let mut added_entries = 0usize;
    let mut updated_entries = 0usize;
    for entry in extra_entries {
        let key = normalize_key(&entry.source);
        if key.is_empty() || entry.target_primary.is_empty() {
            continue;
        }
        let normalized = LexiconEntry {
            source: key.clone(),
            target_primary: entry.target_primary,
            target_alt: entry.target_alt,
            domain_mask: entry.domain_mask,
        };
        if merged.insert(key, normalized).is_some() {
            updated_entries += 1;
        } else {
            added_entries += 1;
        }
    }

    let core_vocab_len = raw.core_vocab.len();
    let shortlist_rows_len = raw.shortlist_rows.len();
    let entries_vec: Vec<LexiconEntry> = merged.into_values().collect();
    let lex = GlossaLexicon::build(entries_vec, raw.core_vocab, &raw.shortlist_rows);
    let total_entries = lex.len();
    let out_bytes = lex.to_bytes();

    // Verify binary round-trip integrity before writing to disk.
    let verified = GlossaLexicon::from_bytes(&out_bytes)
        .map_err(|e| format!("serialized .glx failed verification: {e}"))?;
    if verified.len() != total_entries || verified.core_vocab().len() != core_vocab_len {
        return Err("serialized .glx verification count mismatch".into());
    }

    let stats = ExtendStats {
        base_entries,
        added_entries,
        updated_entries,
        total_entries,
        core_vocab_len,
        shortlist_rows_len,
        output_bytes: out_bytes.len(),
    };
    Ok((out_bytes, stats))
}

/// Extends `base_glx` with `terms_tsv` on disk and writes the verified output to `out_glx`.
pub fn extend_glx_file(
    base_glx: &Path,
    terms_tsv: &Path,
    out_glx: &Path,
) -> Result<ExtendStats, String> {
    let base_bytes = fs::read(base_glx)
        .map_err(|e| format!("failed to read base .glx '{}': {e}", base_glx.display()))?;
    let tsv_text = fs::read_to_string(terms_tsv)
        .map_err(|e| format!("failed to read terms TSV '{}': {e}", terms_tsv.display()))?;
    let extra = parse_terms_tsv(&tsv_text)?;
    let (out_bytes, stats) = extend_glx_bytes(&base_bytes, extra)?;

    if let Some(parent) = out_glx.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
    }
    fs::write(out_glx, &out_bytes)
        .map_err(|e| format!("failed to write output .glx '{}': {e}", out_glx.display()))?;
    Ok(stats)
}

fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], String> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| String::from(".glx offset overflow"))?;
    let slice = buf
        .get(*pos..end)
        .ok_or_else(|| format!(".glx buffer truncated at byte {}", *pos))?;
    *pos = end;
    Ok(slice)
}

fn read_u16(buf: &[u8], pos: &mut usize) -> Result<u16, String> {
    let b = read_bytes(buf, pos, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32, String> {
    let b = read_bytes(buf, pos, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}
