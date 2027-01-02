//! Dual-channel glossary anchoring and two-pass document state machine.
//!
//! - **Pass 1 (`DocumentAnalyzer`)**: Scans a whole paragraph/document to resolve polysemous
//!   glossary entries via domain voting and produces an immutable `DocSymTable`.
//! - **Channel A (Typed Hard Placeholders)**: Replaces atomic verbatim entities (URLs, inline
//!   `` `code` ``, numbers/versions) with typed slots (`<URL_k>`, `<CODE_k>`, `<NUM_k>`), preserving
//!   exact fidelity while keeping grammatical class cues for articles/quantifiers.
//! - **Channel B (Inline Gloss)**: Annotates matched terms inline (`<T>term<G>译名</T>`) so the
//!   tiny neural core can copy via Pointer-Copy Gate while retaining full contextual disambiguation.
//! - **Pass 2 (`SlidingWindowChunker`)**: Splits text into bounded clauses with fixed lookback and
//!   lookahead windows (`<= 256` tokens) for constant `O(1)` memory paragraph translation.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::lexicon::{GlossaLexicon, UserGlossary, normalize_key};
use crate::markdown::{in_wordlist, is_placeholder_token};
use crate::tokenizer::{GlossaTokenizer, PlaceholderKind, special};
use crate::weights::Direction;

/// Returns `true` when `clause` should be passed through verbatim instead of being fed to the
/// neural decoder (e.g., empty/symbol-only text, bare URLs/paths, text already in the target
/// language, or scripts unsupported by `direction`).
#[must_use]
pub fn should_passthrough_clause(clause: &str, direction: Direction) -> bool {
    let trimmed = clause.trim();
    if trimmed.is_empty() {
        return true;
    }

    // Bare URL, file path, or snake_case identifier without spaces -> keep verbatim.
    let has_ws = trimmed.chars().any(is_ws);
    if !has_ws
        && (trimmed.contains("://")
            || trimmed.contains('/')
            || trimmed.contains('\\')
            || trimmed.contains('_'))
    {
        return true;
    }

    let mut latin = 0usize;
    let mut cjk = 0usize;
    let mut other_alpha = 0usize;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphabetic() {
            latin += 1;
        } else if is_cjk_ideograph(ch) {
            cjk += 1;
        } else if is_non_ascii_letter(ch) {
            other_alpha += 1;
        }
    }

    match direction {
        Direction::En2Zh => {
            // No English letters, already predominantly Chinese (including Chinese with inline
            // English product/code names), or unsupported script (Japanese/Korean/Cyrillic/etc.).
            latin == 0 || cjk.saturating_mul(2) >= latin || other_alpha > latin
        }
        Direction::Zh2En => cjk == 0,
    }
}

pub(crate) const fn is_ws(ch: char) -> bool {
    ch.is_ascii_whitespace() || matches!(ch, '\u{00A0}' | '\u{3000}')
}

pub(crate) const fn is_cjk_ideograph(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
    )
}

/// Zero-table script range check for non-ASCII, non-CJK letters (Latin Extended, Greek,
/// Cyrillic, Hebrew, Arabic, Indic, Thai, Hiragana/Katakana, Hangul) so `wasm32` avoids
/// pulling in `core::unicode::unicode_data::alphabetic` (~15 KB `.rodata`).
pub(crate) const fn is_non_ascii_letter(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x00C0..=0x024F
            | 0x0370..=0x052F
            | 0x0590..=0x06FF
            | 0x0900..=0x0DFF
            | 0x0E00..=0x0E7F
            | 0x1100..=0x11FF
            | 0x1E00..=0x1FFF
            | 0x3040..=0x30FF
            | 0xAC00..=0xD7AF
    )
}

/// Immutable document-level symbol table produced by Pass 1.
#[derive(Debug, Clone, Default)]
pub struct DocSymTable {
    /// Dominant 16-bit domain mask inferred across the document.
    pub dominant_domain: u16,
    /// Locked canonical gloss per normalized lowercase source term (`source -> target`).
    pub locked_terms: BTreeMap<String, String>,
}

/// Clause-local Channel-A slot table mapping `(PlaceholderKind, slot)` back to original text.
#[derive(Debug, Clone, Default)]
pub struct SlotTable {
    slots: Vec<(PlaceholderKind, u8, String)>,
    next_num: u8,
    next_code: u8,
    next_url: u8,
    next_per: u8,
}

impl SlotTable {
    /// Allocates a slot for `kind` and returns its textual tag (e.g., `<NUM_0>`).
    pub fn alloc(&mut self, kind: PlaceholderKind, raw: String) -> String {
        let counter = match kind {
            PlaceholderKind::Num => &mut self.next_num,
            PlaceholderKind::Code => &mut self.next_code,
            PlaceholderKind::Url => &mut self.next_url,
            PlaceholderKind::Per => &mut self.next_per,
        };
        let slot = *counter % (special::SLOTS_PER_KIND as u8);
        *counter = counter.wrapping_add(1);
        self.slots.push((kind, slot, raw));

        let mut tag = String::with_capacity(10);
        tag.push('<');
        tag.push_str(kind.tag_prefix());
        tag.push('_');
        if slot >= 10 {
            tag.push((b'0' + (slot / 10)) as char);
        }
        tag.push((b'0' + (slot % 10)) as char);
        tag.push('>');
        tag
    }

    /// Restores all allocated Channel-A placeholder tags in a decoded output string.
    #[must_use]
    pub fn restore(&self, decoded: &str) -> String {
        let mut out = String::from(decoded);
        for (kind, slot, raw) in &self.slots {
            let mut tag = String::with_capacity(10);
            tag.push('<');
            tag.push_str(kind.tag_prefix());
            tag.push('_');
            if *slot >= 10 {
                tag.push((b'0' + (*slot / 10)) as char);
            }
            tag.push((b'0' + (*slot % 10)) as char);
            tag.push('>');
            if out.contains(tag.as_str()) {
                out = out.replace(tag.as_str(), raw.as_str());
            }
        }
        out
    }

    /// Number of allocated placeholders in this clause.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` when no placeholders were allocated.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Anchored clause ready for tokenization and neural inference.
#[derive(Debug, Clone)]
pub struct AnchoredClause {
    /// Original unanchored clause text.
    pub raw_source: String,
    /// Clause with Channel-A placeholders and Channel-B `<T>src<G>tgt</T>` inline glosses.
    pub anchored_text: String,
    /// Clause-local Channel-A restoration table.
    pub slots: SlotTable,
    /// Unique target gloss strings injected into this clause (used to force-include in `V_active`).
    pub injected_glosses: Vec<String>,
}

/// Pass-1 document analyzer that resolves document domain and locks consistent glosses.
#[derive(Debug, Clone, Copy, Default)]
pub struct DocumentAnalyzer;

impl DocumentAnalyzer {
    /// Scans `document` against `lexicon` and `user_glossary`, returning a locked `DocSymTable`.
    #[must_use]
    pub fn analyze(
        document: &str,
        lexicon: &GlossaLexicon,
        user_glossary: Option<&UserGlossary>,
    ) -> DocSymTable {
        Self::analyze_internal(document, lexicon, user_glossary, false)
    }

    /// Runs [`Self::analyze`] and additionally auto-locks unseen mid-sentence proper nouns /
    /// technical brands / ALL-CAPS acronyms verbatim (`X -> X`), for models trained with English
    /// verbatim `<G>` copy supervision (Glossa V2+).
    #[must_use]
    pub fn analyze_with_proper_nouns(
        document: &str,
        lexicon: &GlossaLexicon,
        user_glossary: Option<&UserGlossary>,
    ) -> DocSymTable {
        Self::analyze_with_options(document, lexicon, user_glossary, true, false)
    }

    /// Full Pass-1 analyzer with explicit proper-noun locking and optional `tech_hint`
    /// (set when the document contains fenced code blocks or technical Markdown spans).
    #[must_use]
    pub fn analyze_with_options(
        document: &str,
        lexicon: &GlossaLexicon,
        user_glossary: Option<&UserGlossary>,
        lock_proper_nouns: bool,
        tech_hint: bool,
    ) -> DocSymTable {
        let mut sym = Self::analyze_internal(document, lexicon, user_glossary, tech_hint);
        if lock_proper_nouns && !should_passthrough_clause(document, Direction::En2Zh) {
            let is_tech_domain =
                sym.dominant_domain != crate::lexicon::domain::GENERAL || tech_hint;
            for (key, surface) in
                detect_unseen_proper_nouns(document, lexicon, user_glossary, is_tech_domain)
            {
                sym.locked_terms.entry(key).or_insert(surface);
            }
        }
        sym
    }

    #[cold]
    #[inline(never)]
    fn analyze_internal(
        document: &str,
        lexicon: &GlossaLexicon,
        user_glossary: Option<&UserGlossary>,
        tech_hint: bool,
    ) -> DocSymTable {
        if should_passthrough_clause(document, Direction::En2Zh) {
            return DocSymTable::default();
        }
        let words = split_ascii_words(document);
        let mut domain_votes = [0u32; 16];
        if tech_hint {
            domain_votes[1] += 2;
        }
        let mut matched_keys: Vec<(String, String)> = Vec::new();

        let mut i = 0usize;
        while i < words.len() {
            let max_span = (words.len() - i).min(4);
            let mut matched = false;
            for span in (1..=max_span).rev() {
                let phrase = join_words(&words[i..i + span]);
                let key = normalize_key(&phrase);
                if let Some(entry) = user_glossary
                    .and_then(|u| u.get(&key))
                    .or_else(|| lexicon.get(&key))
                    && is_case_compatible(
                        &phrase,
                        &entry.target_primary,
                        user_glossary.and_then(|u| u.get(&key)).is_some(),
                    )
                {
                    // Unambiguous terms tagged with GENERAL+TECH (e.g. `browser`, `OpenAI`,
                    // `virtual machine`) contribute 2 votes; polysemous domain-only terms
                    // (`traffic`, `bug`, `build`, `diff`) contribute 1 vote so a single
                    // polysemous word in general prose cannot flip the document to TECH.
                    let is_general = (entry.domain_mask & crate::lexicon::domain::GENERAL) != 0;
                    let weight = if is_general { 2u32 } else { 1u32 };
                    for (bit, vote) in domain_votes.iter_mut().enumerate() {
                        if (entry.domain_mask & (1u16 << bit)) != 0 {
                            *vote += weight;
                        }
                    }
                    matched_keys.push((key, phrase));
                    i += span;
                    matched = true;
                    break;
                }
            }
            if !matched {
                i += 1;
            }
        }

        // Select dominant non-general domain bit only when evidence >= 2 votes.
        let mut best_bit = 0usize;
        let mut best_votes = 0u32;
        for (bit, &votes) in domain_votes.iter().enumerate().skip(1) {
            if votes > best_votes {
                best_votes = votes;
                best_bit = bit;
            }
        }
        let dominant_domain = if best_votes >= 2 {
            1u16 << best_bit
        } else {
            crate::lexicon::domain::GENERAL
        };

        let mut locked_terms = BTreeMap::new();
        for (key, _raw) in matched_keys {
            if locked_terms.contains_key(&key) {
                continue;
            }
            if let Some(u) = user_glossary.and_then(|g| g.get(&key)) {
                locked_terms.insert(key, u.target_primary.clone());
            } else if !is_generic_high_freq_word(&key)
                && let Some(entry) = lexicon.get(&key)
            {
                // Domain-scoped gating: domain-specific entries (not tagged GENERAL) only lock
                // when the document's dominant domain matches the entry's domain_mask.
                let is_general = (entry.domain_mask & crate::lexicon::domain::GENERAL) != 0;
                if !is_general && (entry.domain_mask & dominant_domain) == 0 {
                    continue;
                }
                // If an AI/ML alternate target exists (e.g. `kernel -> 核函数`), prefer it when
                // the dominant domain is AI_ML; otherwise lock `target_primary`.
                let chosen = match &entry.target_alt {
                    Some(alt) if dominant_domain == crate::lexicon::domain::AI_ML => alt.clone(),
                    _ => entry.target_primary.clone(),
                };
                locked_terms.insert(key, chosen);
            }
        }

        DocSymTable {
            dominant_domain,
            locked_terms,
        }
    }
}

/// Applies Channel-A typed placeholder extraction and Channel-B inline gloss injection to one clause.
#[must_use]
pub fn anchor_clause(
    clause: &str,
    sym_table: &DocSymTable,
    lexicon: &GlossaLexicon,
    user_glossary: Option<&UserGlossary>,
) -> AnchoredClause {
    let mut slots = SlotTable::default();
    let ch_a = apply_channel_a(clause, &mut slots);
    let (anchored_text, injected_glosses) =
        apply_channel_b(&ch_a, sym_table, lexicon, user_glossary, usize::MAX);

    AnchoredClause {
        raw_source: String::from(clause),
        anchored_text,
        slots,
        injected_glosses,
    }
}

/// Applies Channel-B inline gloss injection ONLY (preserving numbers, dates, URLs, and code as
/// raw text without emitting Channel-A `<NUM_k>` / `<URL_k>` placeholders) and caps automatic
/// base-lexicon injections at `max_lexicon_glosses` while always honoring `user_glossary`.
#[must_use]
pub fn anchor_clause_channel_b_only(
    clause: &str,
    sym_table: &DocSymTable,
    lexicon: &GlossaLexicon,
    user_glossary: Option<&UserGlossary>,
    max_lexicon_glosses: usize,
) -> AnchoredClause {
    let (anchored_text, injected_glosses) = apply_channel_b(
        clause,
        sym_table,
        lexicon,
        user_glossary,
        max_lexicon_glosses,
    );
    AnchoredClause {
        raw_source: String::from(clause),
        anchored_text,
        slots: SlotTable::default(),
        injected_glosses,
    }
}

/// Reflows hard-wrapped plain-text paragraphs (such as 72-column email/mailing-list posts or
/// wrapped technical docs) by joining mid-sentence single `\n` breaks with `' '`, while strictly
/// preserving blank lines (`\n\n`), headings, list items, and sentence-terminated line breaks.
#[must_use]
pub fn reflow_hard_wrapped_lines(document: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();

    for raw in document.split('\n') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            if !cur.is_empty() {
                out.push(core::mem::take(&mut cur));
            }
            out.push(String::new());
            continue;
        }
        if cur.is_empty() {
            cur.push_str(trimmed);
            continue;
        }
        if should_join_wrapped_line(&cur, trimmed) {
            cur.push(' ');
            cur.push_str(trimmed);
        } else {
            out.push(core::mem::take(&mut cur));
            cur.push_str(trimmed);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn should_join_wrapped_line(prev: &str, next: &str) -> bool {
    // Never merge into headings/lists/quotes.
    if next.starts_with("- ")
        || next.starts_with("* ")
        || next.starts_with("• ")
        || next.starts_with('#')
        || next.starts_with('>')
    {
        return false;
    }
    // Check numbered list prefix like `1. ` or `2) `.
    let nb = next.as_bytes();
    if nb.len() >= 3 && nb[0].is_ascii_digit() && (nb[1] == b'.' || nb[1] == b')') && nb[2] == b' '
    {
        return false;
    }
    // Short previous line (< 52 chars) without trailing comma is likely a title/heading
    // (whereas 72-column email wraps are typically 58-78 chars).
    if prev.len() < 52 && !prev.ends_with(',') && !prev.ends_with('，') {
        return false;
    }
    // If previous line ended cleanly with sentence-final punctuation (and not an abbreviation),
    // keep the explicit line break.
    let ends_sentence = match prev.chars().last() {
        Some('!' | '?' | ':' | '。' | '！' | '？' | '：') => true,
        Some('.') => !ends_with_abbreviation(prev),
        _ => false,
    };
    !ends_sentence
}

/// Splits a clause around inline `http://` / `https://` URLs (including optional enclosing
/// parentheses `(https://...)`) into `(segment, is_verbatim_url)` slices so URLs are never
/// fed into neural translation.
#[must_use]
pub fn split_inline_urls(clause: &str) -> Vec<(&str, bool)> {
    let mut parts = Vec::new();
    let mut rest = clause;
    while !rest.is_empty() {
        let http_pos = rest.find("http://");
        let https_pos = rest.find("https://");
        let next_pos = match (http_pos, https_pos) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let Some(pos) = next_pos else {
            parts.push((rest, false));
            break;
        };
        // Include opening `(` directly before `https://` if matched with a closing `)`.
        let wrapped_paren = pos > 0 && rest.as_bytes()[pos - 1] == b'(';
        let url_start = if wrapped_paren { pos - 1 } else { pos };
        if url_start > 0
            && let Some(before) = rest.get(..url_start)
        {
            parts.push((before, false));
        }
        let Some(after_scheme) = rest.get(pos..) else {
            break;
        };
        let mut url_len = after_scheme.len();
        for (idx, ch) in after_scheme.char_indices() {
            if is_ws(ch) || matches!(ch, '"' | '\'' | '<' | '>' | ']' | '}') {
                url_len = idx;
                break;
            }
            if ch == ')' {
                url_len = if wrapped_paren { idx + 1 } else { idx };
                break;
            }
        }
        // Trim trailing sentence punctuation `.` / `,` / `;` outside parentheses.
        if !wrapped_paren {
            while url_len > 0 {
                let last = after_scheme.as_bytes()[url_len - 1];
                if matches!(last, b'.' | b',' | b';' | b':') {
                    url_len -= 1;
                } else {
                    break;
                }
            }
        }
        let url_end = pos + url_len;
        if let Some(url_seg) = rest.get(url_start..url_end) {
            parts.push((url_seg, true));
        }
        rest = rest.get(url_end..).unwrap_or("");
    }
    parts
}

/// Splits a paragraph/document into bounded clauses suitable for Pass-2 sliding-window decoding,
/// respecting abbreviations (`U.S.`, `Dr.`, `Jan.`, `e.g.`), decimals (`3.14`), versions (`v1.2`),
/// domains (`example.org`), and thousands separators (`1,000`, `12:30`).
#[must_use]
#[cold]
#[inline(never)]
pub fn split_clauses(text: &str, max_words_per_clause: usize) -> Vec<String> {
    let max_w = max_words_per_clause.max(8);
    let mut clauses = Vec::new();
    let mut current = String::new();
    let mut word_count = 0usize;
    let mut in_word = false;

    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut paren_depth = 0usize;
    for idx in 0..chars.len() {
        let (_, ch) = chars[idx];
        let next_ch = chars.get(idx + 1).map(|&(_, c)| c);
        current.push(ch);
        match ch {
            '(' | '[' | '（' | '【' => paren_depth += 1,
            ')' | ']' | '）' | '】' => paren_depth = paren_depth.saturating_sub(1),
            _ => {}
        }
        if is_ws(ch) {
            in_word = false;
        } else if !in_word {
            in_word = true;
            word_count += 1;
        }

        let followed_by_space_or_end = next_ch.is_none_or(|c| {
            is_ws(c) || matches!(c, '"' | '\'' | ')' | ']' | '”' | '’' | '）' | '》')
        });

        let hard_break = match ch {
            '\n' | '。' | '！' | '？' => true,
            '!' | '?' => followed_by_space_or_end && paren_depth == 0,
            '.' => {
                followed_by_space_or_end && paren_depth == 0 && !ends_with_abbreviation(&current)
            }
            _ => false,
        };
        let soft_break = paren_depth == 0
            && match ch {
                '；' | '，' => word_count >= max_w / 2,
                ';' | ':' | ',' => followed_by_space_or_end && word_count >= max_w / 2,
                _ => false,
            };

        if hard_break || soft_break || (paren_depth == 0 && word_count >= max_w && is_ws(ch)) {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                clauses.push(String::from(trimmed));
            }
            current.clear();
            word_count = 0;
            in_word = false;
        }
    }

    let trimmed = current.trim();
    if !trimmed.is_empty() {
        clauses.push(String::from(trimmed));
    }
    clauses
}

/// Returns `true` if `s` (ending with `'.'`) ends with a common English abbreviation or
/// single-letter initial (`U.S.`, `Dr.`, `Jan.`, `e.g.`, `i.e.`, `Fig.`, `No.`) that
/// must not trigger a sentence split.
fn ends_with_abbreviation(s: &str) -> bool {
    const ABBREVS: &str = " mr. mrs. ms. dr. prof. sr. jr. st. vs. etc. e.g. i.e. inc. ltd. \
corp. co. no. fig. vol. jan. feb. mar. apr. aug. sept. oct. nov. dec. u.s. u.k. ";

    let trimmed = s.trim_end();
    let last_tok = trimmed
        .rsplit(is_ws)
        .next()
        .unwrap_or("")
        .trim_start_matches(['"', '\'', '(', '[']);
    if last_tok.is_empty() {
        return false;
    }
    if last_tok.len() == 2 && last_tok.as_bytes()[0].is_ascii_alphabetic() {
        return true;
    }
    if last_tok.bytes().filter(|&b| b == b'.').count() >= 2
        && last_tok
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b'.')
    {
        return true;
    }
    let lb = last_tok.as_bytes();
    if lb.len() > 8 {
        return false;
    }
    let mut low = [0u8; 8];
    for (dst, &b) in low.iter_mut().zip(lb.iter()) {
        *dst = b.to_ascii_lowercase();
    }
    core::str::from_utf8(&low[..lb.len()]).is_ok_and(|w| in_wordlist(ABBREVS, w))
}

/// Builds a bounded (`<= max_window_tokens`) Pass-2 encoder token sequence with Lookback + Lookahead.
#[must_use]
pub fn build_sliding_window_ids(
    tokenizer: &GlossaTokenizer,
    direction_token: u16,
    prev_src: Option<&str>,
    prev_tgt: Option<&str>,
    cur_anchored: &str,
    next_src: Option<&str>,
    max_window_tokens: usize,
) -> Vec<u16> {
    let cap = max_window_tokens.max(32);
    let mut ids = Vec::with_capacity(cap);
    ids.push(direction_token);

    if prev_src.is_some() || prev_tgt.is_some() {
        ids.push(special::PREV);
        if let Some(ps) = prev_src {
            let mut ps_ids = tokenizer.encode(ps);
            if ps_ids.len() > 24 {
                let start = ps_ids.len() - 24;
                ps_ids.drain(..start);
            }
            ids.extend_from_slice(&ps_ids);
        }
        ids.push(special::SEP);
        if let Some(pt) = prev_tgt {
            let mut pt_ids = tokenizer.encode(pt);
            if pt_ids.len() > 32 {
                let start = pt_ids.len() - 32;
                pt_ids.drain(..start);
            }
            ids.extend_from_slice(&pt_ids);
        }
    }

    ids.push(special::CUR);
    let cur_ids = tokenizer.encode(cur_anchored);
    let reserved_tail = 16usize; // room for <NEXT> + lookahead + <EOS>
    let cur_budget = cap.saturating_sub(ids.len() + reserved_tail);
    let take_cur = cur_ids.len().min(cur_budget);
    ids.extend_from_slice(&cur_ids[..take_cur]);

    if let Some(ns) = next_src {
        let next_ids = tokenizer.encode(ns);
        let rem = cap.saturating_sub(ids.len() + 2);
        if rem > 0 && !next_ids.is_empty() {
            ids.push(special::NEXT);
            let take_next = next_ids.len().min(12).min(rem);
            ids.extend_from_slice(&next_ids[..take_next]);
        }
    }

    if ids.len() >= cap {
        ids.truncate(cap - 1);
    }
    ids.push(special::EOS);
    ids
}

/// Replaces atomic URLs, inline backtick code spans, and numeric literals with Channel-A tags.
fn apply_channel_a(text: &str, slots: &mut SlotTable) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        // 1. Backtick inline code span: `...`
        if bytes[i] == b'`'
            && let Some(rel_end) = text.get(i + 1..).and_then(|s| s.find('`'))
            && rel_end > 0
            && rel_end <= 96
            && let Some(full) = text.get(i..i + 1 + rel_end + 1)
        {
            let tag = slots.alloc(PlaceholderKind::Code, String::from(full));
            out.push_str(&tag);
            i += rel_end + 2;
            continue;
        }

        // 2. HTTP(S) URL token
        if text
            .get(i..)
            .is_some_and(|s| s.starts_with("https://") || s.starts_with("http://"))
            && (i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b'(')
        {
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b')' | b']' | b',' | b';')
            {
                i += 1;
            }
            while i > start && matches!(bytes[i - 1], b'.' | b'!' | b'?' | b':') {
                i -= 1;
            }
            if let Some(raw) = text.get(start..i) {
                let tag = slots.alloc(PlaceholderKind::Url, String::from(raw));
                out.push_str(&tag);
            }
            continue;
        }

        // 3. Standalone numeric / version literal (e.g., 42, 3.14, 0.17.1, 100%)
        if bytes[i].is_ascii_digit()
            && (i == 0
                || bytes[i - 1].is_ascii_whitespace()
                || matches!(bytes[i - 1], b'(' | b'[' | b'$' | b'v'))
        {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_digit() || matches!(bytes[i], b'.' | b',' | b'%' | b'-'))
            {
                i += 1;
            }
            // Trim trailing sentence punctuation (e.g. "42.")
            while i > start && matches!(bytes[i - 1], b'.' | b',' | b'-') {
                i -= 1;
            }
            if let Some(raw) = text.get(start..i)
                && !raw.is_empty()
            {
                let tag = slots.alloc(PlaceholderKind::Num, String::from(raw));
                out.push_str(&tag);
                continue;
            }
        }

        let ch_len = text
            .get(i..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        if let Some(ch_s) = text.get(i..i + ch_len) {
            out.push_str(ch_s);
        }
        i += ch_len;
    }
    out
}

/// Annotates longest-prefix matched phrases with Channel-B `<T>src<G>tgt</T>` inline glosses,
/// force-anchoring `XCodeN`/`XPathN`/`XUrlN`/`XVerN` placeholders outside the `max_lexicon_glosses`
/// cap and skipping words glued to filename/path/identifier punctuation (e.g., `index.html`).
#[cold]
#[inline(never)]
fn apply_channel_b(
    text: &str,
    sym_table: &DocSymTable,
    lexicon: &GlossaLexicon,
    user_glossary: Option<&UserGlossary>,
    max_lexicon_glosses: usize,
) -> (String, Vec<String>) {
    // Tokenize into alternating word and separator spans so formatting is preserved losslessly.
    let mut parts: Vec<(&str, bool)> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Keep Channel-A tags `<NUM_0>` intact as non-matchable separators.
        if bytes[i] == b'<'
            && let Some(end) = text.get(i..).and_then(|s| s.find('>'))
            && end <= 10
            && let Some(tag) = text.get(i..i + end + 1)
        {
            parts.push((tag, false));
            i += end + 1;
            continue;
        }
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-') {
                i += 1;
            }
            // Trim trailing hyphens (e.g., `foo-` before punctuation).
            while i > start && bytes[i - 1] == b'-' {
                i -= 1;
            }
            let eligible = !is_identifier_glued(bytes, start, i);
            if let Some(w) = text.get(start..i) {
                parts.push((w, eligible));
            }
        } else {
            let start = i;
            let ch_len = text
                .get(i..)
                .and_then(|s| s.chars().next())
                .map_or(1, char::len_utf8);
            i += ch_len;
            if let Some(seg) = text.get(start..i) {
                parts.push((seg, false));
            }
        }
    }

    let mut out = String::with_capacity(text.len() + 64);
    let mut glosses = Vec::new();
    let mut lex_injected = 0usize;
    let mut idx = 0usize;

    while idx < parts.len() {
        if !parts[idx].1 {
            out.push_str(parts[idx].0);
            idx += 1;
            continue;
        }

        // Forced Pointer-Copy anchor for shielded technical placeholders (`XCode0`, `XPath0`,
        // `XUrl0`, `XVer0`): NEVER counted against `max_lexicon_glosses` and ALWAYS added to
        // `glosses` so their tokens remain in Tier-1 `V_active`.
        let head = parts[idx].0;
        if is_placeholder_token(head) {
            out.push_str("<T>");
            out.push_str(head);
            out.push_str("<G>");
            out.push_str(head);
            out.push_str("</T>");
            let g = String::from(head);
            if !glosses.contains(&g) {
                glosses.push(g);
            }
            idx += 1;
            continue;
        }

        // Attempt longest word-phrase match up to 4 words separated by single spaces.
        let mut best_match: Option<(usize, String, String, bool)> = None;
        let mut phrase_buf = String::new();
        let mut raw_buf = String::new();
        let mut scan = idx;
        let mut words_seen = 0usize;

        while scan < parts.len() && words_seen < 4 {
            if !parts[scan].1 || is_placeholder_token(parts[scan].0) {
                break;
            }
            if words_seen > 0 {
                phrase_buf.push(' ');
                raw_buf.push(' ');
            }
            phrase_buf.push_str(parts[scan].0);
            raw_buf.push_str(parts[scan].0);
            words_seen += 1;

            let key = normalize_key(&phrase_buf);
            let from_user = user_glossary.is_some_and(|u| u.get(&key).is_some());
            let target_opt = if from_user {
                user_glossary
                    .and_then(|u| u.get(&key))
                    .map(|e| e.target_primary.clone())
            } else if lex_injected < max_lexicon_glosses {
                sym_table.locked_terms.get(&key).cloned().or_else(|| {
                    if is_generic_high_freq_word(&key) {
                        return None;
                    }
                    let entry = lexicon.get(&key)?;
                    let is_general = (entry.domain_mask & crate::lexicon::domain::GENERAL) != 0;
                    if !is_general && (entry.domain_mask & sym_table.dominant_domain) == 0 {
                        return None;
                    }
                    Some(entry.target_primary.clone())
                })
            } else {
                None
            };

            let end_idx = scan + 1;
            if let Some(tgt) = target_opt
                && is_case_compatible(&raw_buf, &tgt, from_user)
            {
                best_match = Some((end_idx, raw_buf.clone(), tgt, from_user));
            }

            // Advance across single space if another word follows.
            if scan + 2 < parts.len()
                && parts[scan + 1].0 == " "
                && parts[scan + 2].1
                && !is_placeholder_token(parts[scan + 2].0)
            {
                scan += 2;
            } else {
                break;
            }
        }

        if let Some((next_idx, raw_phrase, target, from_user)) = best_match {
            out.push_str("<T>");
            out.push_str(&raw_phrase);
            out.push_str("<G>");
            out.push_str(&target);
            out.push_str("</T>");
            if !from_user {
                lex_injected += 1;
            }
            if !glosses.contains(&target) {
                glosses.push(target);
            }
            idx = next_idx;
        } else {
            out.push_str(parts[idx].0);
            idx += 1;
        }
    }

    (out, glosses)
}

/// Ensures case-sensitive ASCII verbatim locks (`POST`, `GET`, `Rust`, `Windows`, `Electron`)
/// never hijack lowercase common English words (`post`, `get`, `rust`, `windows`, `electron`).
fn is_case_compatible(raw_phrase: &str, target: &str, from_user: bool) -> bool {
    if from_user {
        return true;
    }
    if !target.is_ascii() {
        return true;
    }
    let tgt_has_upper = target.bytes().any(|b| b.is_ascii_uppercase());
    if !tgt_has_upper {
        return true;
    }
    let tgt_all_upper = target
        .bytes()
        .all(|b| !b.is_ascii_alphabetic() || b.is_ascii_uppercase());
    if tgt_all_upper {
        // ALL-CAPS acronyms/verbs (`POST`, `GET`, `HTTP`, `API`, `SDK`, `SAIF`): require raw
        // phrase to be ALL-CAPS so lowercase `post`/`get`/`api` in prose is never hijacked.
        return raw_phrase
            .bytes()
            .all(|b| !b.is_ascii_alphabetic() || b.is_ascii_uppercase());
    }
    // TitleCase/CamelCase brand verbatim locks (`Rust`, `Windows`, `Electron`, `Python`, `Git`):
    // require at least one uppercase letter in `raw_phrase`.
    raw_phrase.bytes().any(|b| b.is_ascii_uppercase())
}

fn is_identifier_glued(bytes: &[u8], start: usize, end: usize) -> bool {
    let glued_before =
        start > 0 && matches!(bytes[start - 1], b'.' | b'_' | b'/' | b'@' | b':' | b'\\');
    let glued_after = end < bytes.len()
        && (matches!(bytes[end], b'_' | b'/' | b'@' | b'\\')
            || (bytes[end] == b'.'
                && end + 1 < bytes.len()
                && bytes[end + 1].is_ascii_alphanumeric()));
    glued_before || glued_after
}

fn split_ascii_words(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-') {
                i += 1;
            }
            while i > start && bytes[i - 1] == b'-' {
                i -= 1;
            }
            if !is_identifier_glued(bytes, start, i)
                && let Some(w) = text.get(start..i)
            {
                words.push(w);
            }
        } else {
            i += 1;
        }
    }
    words
}

const GENERIC_HIGH_FREQ_WORDS: &str = " access agent analysis block budget challenge city client \
cloud code companies company control cost country culture data day development engine error \
evidence experience feature field file food framework friend friends function future global graph \
growth history human impact index information input language law layer local media memory method \
model models network news node online operation operations opportunity output partner partners \
people policy power price private process product products program project public quality query \
report reports rights risk room rule search security server service services staff state study \
system systems table task team test testing time tool type update user value version video water \
work world year years ";

const TRANSLATABLE_CAP_WORDS: &str = " america american apple april army association august \
australia australian author autumn avenue bank beijing board bridge britain british california \
canada canadian center central centre chairman chief china chinese city cloud college commission \
committee companies company council county court december department director district doctor \
earth east editor english europe european executive february federal florida foundation founder \
framework france french friday gallery general german germany global google government governor \
group hospital india indian institute international internet island israel israeli january japan \
japanese july june junior king korea korean lake league library london manager march may mayor \
melbourne microsoft minister model models monday mountain museum nation national nations navy \
north november ocean october officer organisation organization paris park party planning police \
pool president professor province queen region river road royal russia russian saturday school \
sea secure security senator senior september shanghai south special spring square state states \
street summer sunday swimming sydney taiwan texas thursday tokyo tuesday ukraine ukrainian union \
united university washington web wednesday west winter world ";

const TRANSLATABLE_ACRONYMS: &str = " aids all always and are asap aud aware bad bbc best big \
breaking cad can cdc ceo cfo cia cio cmo cnn cny coo covid cto difficult diy dna etf etp eu eur \
even every faa faq fbi fcc fda fifa for free from ftc ftse full fyi gbp gdp gnp good gop have \
high hiv hkd icu imf imo important ioc ipo itv jpy just last live lol low max may mlb more most \
mri nasa nato nba never new next nfl nhl nhs not note now nsa nsw nyt old omg one only open out \
please real rmb rna say sec see set snp still that the this top two uk un update us usa usd use \
very vip warning well who will with wsj wtf wto you ";

/// High-frequency general English words that should NOT be auto-anchored by the base `.glx`
/// lexicon (explicit user overrides still take priority), avoiding redundant Copy-Gate lures
/// on words the neural core already translates naturally in context.
fn is_generic_high_freq_word(key: &str) -> bool {
    in_wordlist(GENERIC_HIGH_FREQ_WORDS, key)
}

/// Common capitalized words that have well-established Chinese translations (months, weekdays,
/// major countries/cities/institutions/titles/adjectives) and therefore should NOT be auto-locked.
fn is_translatable_capitalized_word(key: &str) -> bool {
    in_wordlist(TRANSLATABLE_CAP_WORDS, key)
}

/// Well-known translatable acronyms, regions, agencies, currencies, and shouted common English
/// words that must NOT be auto-locked verbatim by `detect_unseen_proper_nouns`.
fn is_translatable_acronym_or_upper(key: &str) -> bool {
    in_wordlist(TRANSLATABLE_ACRONYMS, key)
}

/// Detects unseen proper nouns / brand names (e.g., `Ladybird`, `Gemini`, `ChatGPT`, `OpenAI`,
/// `Direct3D`, `macOS`, `WebAssembly`, `GitHub`, `WeChat`, `ChatGPT Desktop`, `Claude Code`),
/// and technical ALL-CAPS acronyms (`SAIF`, `POST`, `GET`, `WASM`) while excluding translatable
/// acronyms/regions (`CEO`, `NSW`, `GDP`, `NASA`, `EU`) and ordinary capitalized words inside
/// quotes (`"People Swimming"`).
#[cold]
#[inline(never)]
fn detect_unseen_proper_nouns(
    document: &str,
    lexicon: &GlossaLexicon,
    user_glossary: Option<&UserGlossary>,
    is_tech_domain: bool,
) -> Vec<(String, String)> {
    const PRODUCT_NOUNS: &str =
        " Actions Client Cloud Code Core Desktop Max Mini OS Pro Server Studio ";
    const MULTI_WORD_BRANDS: [(&str, &str); 5] = [
        ("ChatGPT Desktop", "ChatGPT Desktop"),
        ("Claude Code", "Claude Code"),
        ("Hacker News", "Hacker News"),
        ("Product Hunt", "Product Hunt"),
        ("WeChat Official Account", "微信公众号"),
    ];

    let bytes = document.as_bytes();
    let mut counts: BTreeMap<String, (String, usize, bool)> = BTreeMap::new();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    let mut at_sentence_start = true;
    let mut in_double_quotes = false;
    let mut prev_camel_brand: Option<(&str, usize)> = None;

    for &(src, tgt) in &MULTI_WORD_BRANDS {
        let key = normalize_key(src);
        if lexicon.get(&key).is_none()
            && user_glossary.is_none_or(|u| u.get(&key).is_none())
            && document.contains(src)
        {
            out.push((key, String::from(tgt)));
        }
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let Some(word) = document.get(start..i) else {
                continue;
            };
            let glued = is_identifier_glued(bytes, start, i);
            let is_mid_sentence = !at_sentence_start;
            at_sentence_start = false;

            if glued || word.len() < 3 || is_placeholder_token(word) {
                prev_camel_brand = None;
                continue;
            }

            let wb = word.as_bytes();
            let first_upper = wb[0].is_ascii_uppercase();
            let all_upper = wb
                .iter()
                .all(|c| !c.is_ascii_alphabetic() || c.is_ascii_uppercase())
                && wb.iter().any(u8::is_ascii_uppercase);
            let has_lower = wb.iter().any(u8::is_ascii_lowercase);
            let has_upper_after_first = wb.iter().skip(1).any(u8::is_ascii_uppercase);
            let is_camel = has_lower && has_upper_after_first;

            if let Some((prev_surf, prev_end)) = prev_camel_brand
                && start == prev_end + 1
                && bytes.get(prev_end) == Some(&b' ')
                && first_upper
                && in_wordlist(PRODUCT_NOUNS, word)
            {
                let mut combined = String::with_capacity(prev_surf.len() + 1 + word.len());
                combined.push_str(prev_surf);
                combined.push(' ');
                combined.push_str(word);
                let ck = normalize_key(&combined);
                if lexicon.get(&ck).is_none()
                    && user_glossary.is_none_or(|u| u.get(&ck).is_none())
                    && !out.iter().any(|(k, _)| k == &ck)
                {
                    out.push((ck, combined));
                }
            }
            prev_camel_brand = if is_camel { Some((word, i)) } else { None };

            if !(first_upper || is_camel) || !(all_upper || has_lower) {
                continue;
            }
            if in_double_quotes && !is_camel && !all_upper {
                continue;
            }

            let key = normalize_key(word);
            if is_generic_high_freq_word(&key)
                || is_translatable_capitalized_word(&key)
                || (all_upper && is_translatable_acronym_or_upper(&key))
                || lexicon.get(&key).is_some()
                || user_glossary.is_some_and(|u| u.get(&key).is_some())
            {
                continue;
            }
            if all_upper && matches!(key.as_str(), "post" | "get") && !is_tech_domain {
                continue;
            }

            let entry = counts
                .entry(key)
                .or_insert_with(|| (String::from(word), 0, false));
            entry.1 += 1;
            if is_mid_sentence || is_camel || all_upper {
                entry.2 = true;
            }
        } else {
            prev_camel_brand = None;
            let ch = document
                .get(i..)
                .and_then(|s| s.chars().next())
                .unwrap_or(' ');
            match ch {
                '"' => in_double_quotes = !in_double_quotes,
                '“' => in_double_quotes = true,
                '”' => in_double_quotes = false,
                '.' | '!' | '?' | '\n' => at_sentence_start = true,
                c if !is_ws(c) && !matches!(c, '\'' | '(' | '[') => {
                    at_sentence_start = false;
                }
                _ => {}
            }
            i += ch.len_utf8();
        }
    }

    let title_min_cnt = if is_tech_domain { 2 } else { 3 };
    for (key, (surface, cnt, qualified)) in counts {
        let sb = surface.as_bytes();
        let is_all_upper = sb
            .iter()
            .all(|c| !c.is_ascii_alphabetic() || c.is_ascii_uppercase());
        let is_camel =
            sb.iter().any(u8::is_ascii_lowercase) && sb.iter().skip(1).any(u8::is_ascii_uppercase);
        if qualified && (is_camel || is_all_upper || cnt >= title_min_cnt) {
            out.push((key, surface));
        }
    }
    out
}

fn join_words(words: &[&str]) -> String {
    let mut s = String::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 {
            s.push(' ');
        }
        s.push_str(w);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexicon::{LexiconEntry, domain};

    #[test]
    fn dual_channel_anchoring_and_doc_disambiguation() {
        let lex = GlossaLexicon::build(
            alloc::vec![
                LexiconEntry {
                    source: "borrow checker".into(),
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
                LexiconEntry {
                    source: "tensor".into(),
                    target_primary: "张量".into(),
                    target_alt: None,
                    domain_mask: domain::AI_ML,
                },
            ],
            alloc::vec![0, 1, 2],
            &[],
        );

        let doc = "The tensor kernel runs 42 ops via `gemm_i8` at https://glossa.dev.";
        let sym = DocumentAnalyzer::analyze(doc, &lex, None);
        // AI_ML wins due to `tensor` + `kernel` overlap -> selects alternate gloss `核函数`.
        assert_eq!(
            sym.locked_terms.get("kernel").map(String::as_str),
            Some("核函数")
        );

        let anchored = anchor_clause(doc, &sym, &lex, None);
        assert!(anchored.anchored_text.contains("<NUM_0>"));
        assert!(anchored.anchored_text.contains("<CODE_0>"));
        assert!(anchored.anchored_text.contains("<URL_0>"));
        assert!(anchored.anchored_text.contains("<T>kernel<G>核函数</T>"));

        let restored = anchored
            .slots
            .restore("测试 <NUM_0> 次 `x` <CODE_0> 地址 <URL_0>");
        assert!(restored.contains("42"));
        assert!(restored.contains("`gemm_i8`"));
        assert!(restored.contains("https://glossa.dev"));
    }

    #[test]
    fn sliding_window_respects_hard_token_cap() {
        let tok = GlossaTokenizer::minimal(512);
        let long_cur = "This is a moderately long clause ".repeat(15);
        let ids = build_sliding_window_ids(
            &tok,
            special::TO_ZH,
            Some("Previous source sentence."),
            Some("上一句中文译文。"),
            &long_cur,
            Some("Next lookahead words."),
            128,
        );
        assert!(ids.len() <= 128);
        assert_eq!(ids[0], special::TO_ZH);
        assert_eq!(ids[ids.len() - 1], special::EOS);
    }

    #[test]
    fn passthrough_guard_and_identifier_boundary() {
        assert!(should_passthrough_clause(
            "哈哈，那个 python3 serve.py 只是个本地静态文件服务器，吐 index.html 和 102 KB WASM。",
            Direction::En2Zh
        ));
        assert!(should_passthrough_clause(
            "日本語のテキストです。",
            Direction::En2Zh
        ));
        assert!(should_passthrough_clause(
            "https://example.com/index.html",
            Direction::En2Zh
        ));
        assert!(!should_passthrough_clause(
            "On December 24, 2026, Google blocked the intrusion.",
            Direction::En2Zh
        ));

        let lex = GlossaLexicon::build(
            alloc::vec![LexiconEntry {
                source: "index".into(),
                target_primary: "索引".into(),
                target_alt: None,
                domain_mask: domain::GENERAL,
            }],
            alloc::vec![0],
            &[],
        );
        let sym = DocumentAnalyzer::analyze("Open index.html to view the page.", &lex, None);
        assert!(
            sym.locked_terms.is_empty(),
            "must not match `index` inside `index.html`"
        );
        let anc = anchor_clause_channel_b_only(
            "Open index.html on December 24, 2026.",
            &sym,
            &lex,
            None,
            2,
        );
        assert_eq!(anc.anchored_text, "Open index.html on December 24, 2026.");

        // Unseen repeated proper nouns (`Gemini`) and ALL-CAPS acronyms (`SAIF`) auto-lock verbatim,
        // while `Google`, `December`, and generic `model`/`framework` are not forced verbatim.
        let doc = "On December 24, Google hosted Gemini models including Gemini 4 and Gemini Ultra under SAIF.";
        let sym2 = DocumentAnalyzer::analyze_with_proper_nouns(doc, &lex, None);
        assert_eq!(
            sym2.locked_terms.get("gemini").map(String::as_str),
            Some("Gemini")
        );
        assert_eq!(
            sym2.locked_terms.get("saif").map(String::as_str),
            Some("SAIF")
        );
        assert!(!sym2.locked_terms.contains_key("google"));
        assert!(!sym2.locked_terms.contains_key("december"));

        // Translatable acronyms (`CEO`, `NSW`, `GDP`, `NASA`) and quoted titles (`"People Swimming"`)
        // must NOT be falsely locked, while tech brands (`macOS`, `Direct3D`, `ChatGPT Desktop`,
        // `Claude Code`, `GitHub`, `WeChat`) lock cleanly.
        let news = "\"People Swimming in the Swimming Pool\" was praised by the NSW CEO of NASA.";
        let sym_news = DocumentAnalyzer::analyze_with_proper_nouns(news, &lex, None);
        assert!(!sym_news.locked_terms.contains_key("ceo"));
        assert!(!sym_news.locked_terms.contains_key("nsw"));
        assert!(!sym_news.locked_terms.contains_key("nasa"));
        assert!(!sym_news.locked_terms.contains_key("swimming"));

        let tech =
            "We tested ChatGPT Desktop on macOS with Direct3D, GitHub, WeChat, and Claude Code.";
        let sym_tech = DocumentAnalyzer::analyze_with_proper_nouns(tech, &lex, None);
        assert_eq!(
            sym_tech
                .locked_terms
                .get("chatgpt desktop")
                .map(String::as_str),
            Some("ChatGPT Desktop")
        );
        assert_eq!(
            sym_tech.locked_terms.get("claude code").map(String::as_str),
            Some("Claude Code")
        );
        assert_eq!(
            sym_tech.locked_terms.get("macos").map(String::as_str),
            Some("macOS")
        );
        assert_eq!(
            sym_tech.locked_terms.get("direct3d").map(String::as_str),
            Some("Direct3D")
        );
        assert_eq!(
            sym_tech.locked_terms.get("github").map(String::as_str),
            Some("GitHub")
        );
        assert_eq!(
            sym_tech.locked_terms.get("wechat").map(String::as_str),
            Some("WeChat")
        );

        // Forced placeholder anchoring bypasses `max_lexicon_glosses = 0`.
        let ph_anc = anchor_clause_channel_b_only(
            "Write XCode0 in XPath0 to POST XUrl0 on XVer0.",
            &DocSymTable::default(),
            &lex,
            None,
            0,
        );
        assert!(ph_anc.anchored_text.contains("<T>XCode0<G>XCode0</T>"));
        assert!(ph_anc.anchored_text.contains("<T>XPath0<G>XPath0</T>"));
        assert!(ph_anc.anchored_text.contains("<T>XUrl0<G>XUrl0</T>"));
        assert!(ph_anc.anchored_text.contains("<T>XVer0<G>XVer0</T>"));
        assert_eq!(ph_anc.injected_glosses.len(), 4);
        assert!(is_translatable_acronym_or_upper("ceo"));
        assert!(is_translatable_acronym_or_upper("nsw"));
        assert!(!is_translatable_acronym_or_upper("saif"));
    }

    #[test]
    fn split_clauses_preserves_abbreviations_urls_and_numbers() {
        let s = "Advances recently disclosed by U.S. frontier AI labs affect algorithms. Visit tierradelsolgallery.org on Jan. 13 for v1.2.3.";
        let cs = split_clauses(s, 48);
        assert_eq!(cs.len(), 2, "unexpected splits: {cs:?}");
        assert!(cs[0].contains("U.S. frontier AI labs"));
        assert!(cs[1].contains("tierradelsolgallery.org on Jan. 13 for v1.2.3."));

        // Never soft-break on commas inside parenthetical lists.
        let p = "The terminal on the right confirms local analytics are disabled and lists three synthetic files in XCode0 (XPath0, XPath1, and XPath2).";
        let pcs = split_clauses(p, 36);
        assert_eq!(pcs.len(), 1, "must not split inside parens: {pcs:?}");
    }

    #[test]
    fn reflow_and_inline_url_shield_preserve_paragraphs_and_links() {
        let doc = "Title Line\n\nThis morning I got a notification of data breaches, six today,\nwith 164 total in the last week\n(https://example.com/a.pdf) or another threat.\n\nAfter Dec 31, 2027: deprecated.\nAfter Dec 31, 2028: disallowed.";
        let lines = reflow_hard_wrapped_lines(doc);
        assert_eq!(lines[0], "Title Line");
        assert_eq!(lines[1], "");
        assert!(lines[2].contains("six today, with 164 total in the last week (https://example.com/a.pdf) or another threat."));
        assert_eq!(lines[3], "");
        assert_eq!(lines[4], "After Dec 31, 2027: deprecated.");
        assert_eq!(lines[5], "After Dec 31, 2028: disallowed.");

        let segs = split_inline_urls(
            "See (https://www.cs.auckland.ac.nz/~pgut001/pubs/bollocks.pdf) or a different threat.",
        );
        assert_eq!(segs.len(), 3);
        assert_eq!(
            segs[1],
            (
                "(https://www.cs.auckland.ac.nz/~pgut001/pubs/bollocks.pdf)",
                true
            )
        );
    }
}
