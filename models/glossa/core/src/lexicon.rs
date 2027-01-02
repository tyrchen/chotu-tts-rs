//! `.glx` v1 deterministic bilingual glossary + static lexical shortlist container.
//!
//! Designed for zero-dependency pure-Rust lookup (WASM & Native):
//! - Sorted UTF-8 source entries supporting word-boundary longest-prefix matching (`O(log N)`).
//! - Each entry stores a primary target, optional alternate target (for polysemous terms),
//!   and a 16-bit domain bitmask used by Pass-1 document disambiguation.
//! - Static CSR Lexical Shortlist (`src_token_id -> &[tgt_token_id]`) plus core target vocab
//!   (`V_core`), cutting decoder output projection by >90%.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Magic bytes identifying a `.glx` v1 binary lexicon + shortlist file.
pub const GLX_MAGIC: [u8; 4] = *b"GLX1";
/// Supported `.glx` format version.
pub const GLX_VERSION: u32 = 1;

/// Domain bitmask constants for Pass-1 document disambiguation.
pub mod domain {
    /// General / cross-domain term.
    pub const GENERAL: u16 = 1 << 0;
    /// Systems / OS / hardware / Rust / compiler.
    pub const SYSTEMS: u16 = 1 << 1;
    /// AI / ML / deep learning / mathematics.
    pub const AI_ML: u16 = 1 << 2;
    /// Web / cloud / networking / security.
    pub const CLOUD_WEB: u16 = 1 << 3;
    /// Finance / business / legal.
    pub const FINANCE: u16 = 1 << 4;
    /// Science / biology / medicine.
    pub const SCIENCE: u16 = 1 << 5;
}

/// Error returned when decoding a `.glx` binary blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LexiconError {
    /// Input buffer shorter than required header or section slice.
    Truncated,
    /// Magic header does not match `GLX1`.
    BadMagic,
    /// Unsupported format version.
    UnsupportedVersion(u32),
    /// Malformed UTF-8 payload inside entry table.
    InvalidUtf8,
    /// Corrupted CSR offsets or out-of-range section bounds.
    CorruptedLayout,
}

impl fmt::Display for LexiconError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "glx buffer truncated"),
            Self::BadMagic => write!(f, "invalid glx magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported glx version {v}"),
            Self::InvalidUtf8 => write!(f, "invalid utf-8 inside glx entry"),
            Self::CorruptedLayout => write!(f, "corrupted glx section offsets"),
        }
    }
}

/// Single deterministic bilingual lexicon entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexiconEntry {
    /// Normalized lowercase source phrase (ASCII lowercased, trimmed).
    pub source: String,
    /// Primary target gloss.
    pub target_primary: String,
    /// Optional alternate target gloss for polysemous terms.
    pub target_alt: Option<String>,
    /// 16-bit domain mask for Pass-1 document-level disambiguation.
    pub domain_mask: u16,
}

/// Runtime hot-swappable user glossary overlay (takes precedence over `.glx` base lexicon).
#[derive(Debug, Clone, Default)]
pub struct UserGlossary {
    entries: Vec<LexiconEntry>,
}

impl UserGlossary {
    /// Creates an empty user glossary.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Inserts or overrides a deterministic glossary mapping (`source -> target`).
    pub fn insert(&mut self, source: &str, target: &str, domain_mask: u16) {
        let norm = normalize_key(source);
        if norm.is_empty() || target.trim().is_empty() {
            return;
        }
        if let Some(existing) = self.entries.iter_mut().find(|e| e.source == norm) {
            existing.target_primary = target.trim().into();
            existing.target_alt = None;
            existing.domain_mask = domain_mask;
            return;
        }
        let pos = self
            .entries
            .partition_point(|e| e.source.as_str() < norm.as_str());
        self.entries.insert(
            pos,
            LexiconEntry {
                source: norm,
                target_primary: target.trim().into(),
                target_alt: None,
                domain_mask,
            },
        );
    }

    /// Looks up an exact normalized source key.
    #[must_use]
    pub fn get(&self, normalized_key: &str) -> Option<&LexiconEntry> {
        self.entries
            .binary_search_by(|e| e.source.as_str().cmp(normalized_key))
            .ok()
            .and_then(|idx| self.entries.get(idx))
    }

    /// Returns whether any user entry starts with `prefix`.
    #[must_use]
    pub fn has_prefix(&self, prefix: &str) -> bool {
        let idx = self.entries.partition_point(|e| e.source.as_str() < prefix);
        self.entries
            .get(idx)
            .is_some_and(|e| e.source.starts_with(prefix))
    }

    /// Number of entries in the user overlay.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no user entries are configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Complete `.glx` v1 deterministic lexicon and static lexical shortlist pack.
#[derive(Debug, Clone, Default)]
pub struct GlossaLexicon {
    /// Sorted glossary entries (`source` ascending).
    entries: Vec<LexiconEntry>,
    /// Core target vocabulary IDs always included in `V_active`.
    core_vocab: Vec<u16>,
    /// CSR row offsets of length `shortlist_src_count + 1`.
    shortlist_offsets: Vec<u32>,
    /// Flattened target token IDs referenced by `shortlist_offsets`.
    shortlist_targets: Vec<u16>,
}

impl GlossaLexicon {
    /// Builds a new in-memory lexicon from entries, core target tokens, and per-source shortlists.
    #[must_use]
    pub fn build(
        mut entries: Vec<LexiconEntry>,
        mut core_vocab: Vec<u16>,
        shortlist_rows: &[Vec<u16>],
    ) -> Self {
        for e in &mut entries {
            e.source = normalize_key(&e.source);
        }
        entries.retain(|e| !e.source.is_empty() && !e.target_primary.is_empty());
        entries.sort_by(|a, b| a.source.cmp(&b.source));
        entries.dedup_by(|a, b| a.source == b.source);

        core_vocab.sort_unstable();
        core_vocab.dedup();

        let mut offsets = Vec::with_capacity(shortlist_rows.len() + 1);
        let mut targets = Vec::new();
        offsets.push(0);
        for row in shortlist_rows {
            targets.extend_from_slice(row);
            offsets.push(targets.len() as u32);
        }

        Self {
            entries,
            core_vocab,
            shortlist_offsets: offsets,
            shortlist_targets: targets,
        }
    }

    /// Looks up an exact normalized source key.
    #[must_use]
    pub fn get(&self, normalized_key: &str) -> Option<&LexiconEntry> {
        self.entries
            .binary_search_by(|e| e.source.as_str().cmp(normalized_key))
            .ok()
            .and_then(|idx| self.entries.get(idx))
    }

    /// Returns `true` if any dictionary entry starts with `prefix`.
    #[must_use]
    pub fn has_prefix(&self, prefix: &str) -> bool {
        let idx = self.entries.partition_point(|e| e.source.as_str() < prefix);
        self.entries
            .get(idx)
            .is_some_and(|e| e.source.starts_with(prefix))
    }

    /// Returns the number of glossary entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the glossary has zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the core target vocabulary IDs (`V_core`).
    #[must_use]
    pub fn core_vocab(&self) -> &[u16] {
        &self.core_vocab
    }

    /// Returns the static shortlist target token IDs for a given source token ID.
    #[must_use]
    pub fn shortlist_for(&self, src_token_id: u16) -> &[u16] {
        let idx = usize::from(src_token_id);
        if idx + 1 >= self.shortlist_offsets.len() {
            return &[];
        }
        let start = self.shortlist_offsets[idx] as usize;
        let end = self.shortlist_offsets[idx + 1] as usize;
        self.shortlist_targets.get(start..end).unwrap_or(&[])
    }

    /// Constructs the deduplicated sorted active target vocabulary `V_active`:
    /// `gloss_target_ids ∪ V_core ∪ V_shortlist(src_ids)`.
    ///
    /// Tier-1 tokens (`gloss_target_ids` and `V_core`) are never truncated regardless of ID range.
    /// Tier-2 shortlist candidates are interleaved by rank across all `src_ids` so top translations
    /// of every source token are admitted before tail candidates, up to `max_active.max(tier1)`.
    #[must_use]
    pub fn build_active_vocab(
        &self,
        src_ids: &[u16],
        gloss_target_ids: &[u16],
        vocab_size: usize,
        max_active: usize,
    ) -> Vec<u16> {
        if vocab_size == 0 {
            return Vec::new();
        }
        let mut included = alloc::vec![false; vocab_size];
        let mut active = Vec::with_capacity(max_active.min(vocab_size));

        // Tier 1 (protected): injected glossary target tokens and core target vocabulary.
        for &id in gloss_target_ids.iter().chain(self.core_vocab.iter()) {
            let idx = usize::from(id);
            if idx < vocab_size && !included[idx] {
                included[idx] = true;
                active.push(id);
            }
        }

        // Tier 2 (rank-interleaved): admit rank-0 candidates across all source tokens before rank-1, etc.
        let cap = max_active.max(active.len()).min(vocab_size);
        let mut max_row_len = 0usize;
        for &src_id in src_ids {
            let row = self.shortlist_for(src_id);
            if row.len() > max_row_len {
                max_row_len = row.len();
            }
        }
        'rank: for rank in 0..max_row_len {
            for &src_id in src_ids {
                let row = self.shortlist_for(src_id);
                if let Some(&tgt_id) = row.get(rank) {
                    let idx = usize::from(tgt_id);
                    if idx < vocab_size && !included[idx] {
                        included[idx] = true;
                        active.push(tgt_id);
                        if active.len() >= cap {
                            break 'rank;
                        }
                    }
                }
            }
        }

        active.sort_unstable();
        active
    }

    /// Serializes this lexicon + shortlist pack into compact `.glx` v1 binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GLX_MAGIC);
        out.extend_from_slice(&GLX_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        let src_count = self.shortlist_offsets.len().saturating_sub(1) as u32;
        out.extend_from_slice(&src_count.to_le_bytes());
        out.extend_from_slice(&(self.core_vocab.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.shortlist_targets.len() as u32).to_le_bytes());
        // Reserved 8 bytes for future flags/crc (32-byte header total).
        out.extend_from_slice(&0u64.to_le_bytes());

        // Section 1: Sorted entries.
        for e in &self.entries {
            let sb = e.source.as_bytes();
            let pb = e.target_primary.as_bytes();
            let ab = e.target_alt.as_deref().unwrap_or("").as_bytes();
            out.extend_from_slice(&(sb.len() as u16).to_le_bytes());
            out.extend_from_slice(&(pb.len() as u16).to_le_bytes());
            out.extend_from_slice(&(ab.len() as u16).to_le_bytes());
            out.extend_from_slice(&e.domain_mask.to_le_bytes());
            out.extend_from_slice(sb);
            out.extend_from_slice(pb);
            out.extend_from_slice(ab);
        }

        // Section 2: Core vocab IDs.
        for &id in &self.core_vocab {
            out.extend_from_slice(&id.to_le_bytes());
        }

        // Section 3: CSR shortlist offsets + targets.
        for &off in &self.shortlist_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for &tgt in &self.shortlist_targets {
            out.extend_from_slice(&tgt.to_le_bytes());
        }
        out
    }

    /// Parses a `.glx` v1 binary buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LexiconError> {
        if bytes.len() < 32 {
            return Err(LexiconError::Truncated);
        }
        if bytes[0..4] != GLX_MAGIC {
            return Err(LexiconError::BadMagic);
        }
        let version = read_u32(bytes, 4)?;
        if version != GLX_VERSION {
            return Err(LexiconError::UnsupportedVersion(version));
        }
        let entry_count = read_u32(bytes, 8)? as usize;
        let src_count = read_u32(bytes, 12)? as usize;
        let core_count = read_u32(bytes, 16)? as usize;
        let targets_count = read_u32(bytes, 20)? as usize;

        let mut cursor = 32usize;
        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let slen = usize::from(read_u16(bytes, cursor)?);
            let plen = usize::from(read_u16(bytes, cursor + 2)?);
            let alen = usize::from(read_u16(bytes, cursor + 4)?);
            let domain_mask = read_u16(bytes, cursor + 6)?;
            cursor += 8;

            let total = slen + plen + alen;
            if cursor + total > bytes.len() {
                return Err(LexiconError::Truncated);
            }
            let source = core::str::from_utf8(&bytes[cursor..cursor + slen])
                .map_err(|_| LexiconError::InvalidUtf8)?
                .into();
            cursor += slen;
            let target_primary = core::str::from_utf8(&bytes[cursor..cursor + plen])
                .map_err(|_| LexiconError::InvalidUtf8)?
                .into();
            cursor += plen;
            let target_alt = if alen > 0 {
                let s: String = core::str::from_utf8(&bytes[cursor..cursor + alen])
                    .map_err(|_| LexiconError::InvalidUtf8)?
                    .into();
                cursor += alen;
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

        let core_bytes = core_count.checked_mul(2).ok_or(LexiconError::Truncated)?;
        let core_slice = bytes
            .get(cursor..cursor + core_bytes)
            .ok_or(LexiconError::Truncated)?;
        cursor += core_bytes;
        let (core_chunks, _) = core_slice.as_chunks::<2>();
        let mut core_vocab = Vec::with_capacity(core_count);
        core_vocab.extend(core_chunks.iter().map(|&c| u16::from_le_bytes(c)));

        let offsets_len = if src_count > 0 { src_count + 1 } else { 1 };
        let mut shortlist_offsets = Vec::with_capacity(offsets_len);
        if cursor < bytes.len() {
            let off_bytes = offsets_len.checked_mul(4).ok_or(LexiconError::Truncated)?;
            let off_slice = bytes
                .get(cursor..cursor + off_bytes)
                .ok_or(LexiconError::Truncated)?;
            cursor += off_bytes;
            let (off_chunks, _) = off_slice.as_chunks::<4>();
            shortlist_offsets.extend(off_chunks.iter().map(|&c| u32::from_le_bytes(c)));
        } else {
            shortlist_offsets.push(0);
        }

        let tgt_bytes = targets_count
            .checked_mul(2)
            .ok_or(LexiconError::Truncated)?;
        let tgt_slice = bytes
            .get(cursor..cursor + tgt_bytes)
            .ok_or(LexiconError::Truncated)?;
        let (tgt_chunks, _) = tgt_slice.as_chunks::<2>();
        let mut shortlist_targets = Vec::with_capacity(targets_count);
        shortlist_targets.extend(tgt_chunks.iter().map(|&c| u16::from_le_bytes(c)));

        if let Some(&last) = shortlist_offsets.last()
            && (last as usize) != shortlist_targets.len()
        {
            return Err(LexiconError::CorruptedLayout);
        }

        Ok(Self {
            entries,
            core_vocab,
            shortlist_offsets,
            shortlist_targets,
        })
    }
}

/// Normalizes a glossary lookup key (ASCII lowercase + collapsed single spaces).
#[must_use]
pub fn normalize_key(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16, LexiconError> {
    let slice = bytes.get(off..off + 2).ok_or(LexiconError::Truncated)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, LexiconError> {
    let slice = bytes.get(off..off + 4).ok_or(LexiconError::Truncated)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glx_roundtrip_and_lookup() -> Result<(), LexiconError> {
        let lex = GlossaLexicon::build(
            alloc::vec![
                LexiconEntry {
                    source: "Borrow Checker".into(),
                    target_primary: "借用检查器".into(),
                    target_alt: None,
                    domain_mask: domain::SYSTEMS,
                },
                LexiconEntry {
                    source: "kernel".into(),
                    target_primary: "内核".into(),
                    target_alt: Some("核函数".into()),
                    domain_mask: domain::SYSTEMS | domain::AI_ML,
                },
            ],
            alloc::vec![0, 1, 2, 100, 101],
            &[alloc::vec![10, 11], alloc::vec![20, 21, 22]],
        );

        let raw = lex.to_bytes();
        let loaded = GlossaLexicon::from_bytes(&raw)?;
        assert_eq!(loaded.len(), 2);
        assert_eq!(
            loaded
                .get("borrow checker")
                .map(|e| e.target_primary.as_str()),
            Some("借用检查器")
        );
        assert!(loaded.has_prefix("borrow"));
        assert_eq!(loaded.shortlist_for(1), &[20, 21, 22]);

        let active = loaded.build_active_vocab(&[0, 1], &[999], 2000, 16);
        assert!(active.contains(&999));
        assert!(active.contains(&22));
        assert!(active.contains(&100));
        Ok(())
    }

    #[test]
    fn active_vocab_preserves_high_id_core_and_top_shortlist_ranks() {
        // Regression test: high token IDs (e.g. Chinese bigrams at ID 12000+) in core_vocab
        // and rank-0 shortlist entries must never be dropped when max_active is tight.
        let lex = GlossaLexicon::build(
            Vec::new(),
            alloc::vec![0, 1, 2, 12_000, 15_500],
            &[
                alloc::vec![11_000, 500, 501, 502],
                alloc::vec![14_000, 600, 601, 602],
            ],
        );
        let active = lex.build_active_vocab(&[0, 1], &[15_999], 16_000, 8);
        assert_eq!(active.len(), 8);
        // All Tier-1 core + gloss IDs survive
        for &must in &[0, 1, 2, 12_000, 15_500, 15_999] {
            assert!(active.binary_search(&must).is_ok(), "missing tier-1 {must}");
        }
        // Rank-0 shortlist entries from both source tokens survive before lower-ID tail entries
        assert!(active.binary_search(&11_000).is_ok());
        assert!(active.binary_search(&14_000).is_ok());
    }
}
