//! Morphology-aware compact bilingual tokenizer (`en↔zh`) with compile-time pinned
//! special token IDs, deterministic English inflection splitting, Chinese single-char
//! + high-frequency bigram tokens, and lossless UTF-8 byte fallback (`0%` OOV).

use alloc::string::String;
use alloc::vec::Vec;

/// Compile-time pinned special token IDs shared across `glossa-core` and `glossa-train`.
pub mod special {
    /// Padding token.
    pub const PAD: u16 = 0;
    /// Beginning of sequence.
    pub const BOS: u16 = 1;
    /// End of sequence.
    pub const EOS: u16 = 2;
    /// Unknown sentinel (never emitted thanks to byte fallback).
    pub const UNK: u16 = 3;
    /// Translation direction: English -> Chinese.
    pub const TO_ZH: u16 = 4;
    /// Translation direction: Chinese -> English.
    pub const TO_EN: u16 = 5;
    /// Sliding-window previous context marker.
    pub const PREV: u16 = 6;
    /// Separator between previous source and previous target.
    pub const SEP: u16 = 7;
    /// Current clause start marker.
    pub const CUR: u16 = 8;
    /// Lookahead next-clause marker.
    pub const NEXT: u16 = 9;
    /// Inline gloss term open `<T>`.
    pub const TERM_OPEN: u16 = 10;
    /// Inline gloss target separator `<G>`.
    pub const GLOSS_SEP: u16 = 11;
    /// Inline gloss close `</T>`.
    pub const TERM_CLOSE: u16 = 12;
    /// Alternate gloss candidate separator `<OR>`.
    pub const GLOSS_OR: u16 = 13;
    /// English past tense morphology tag (`-ed`).
    pub const MORPH_PAST: u16 = 14;
    /// English plural morphology tag (`-s` / `-es`).
    pub const MORPH_PLURAL: u16 = 15;
    /// English progressive morphology tag (`-ing`).
    pub const MORPH_PROG: u16 = 16;
    /// English comparative morphology tag (`-er`).
    pub const MORPH_COMP: u16 = 17;
    /// English superlative morphology tag (`-est`).
    pub const MORPH_SUPER: u16 = 18;
    /// English adverb morphology tag (`-ly`).
    pub const MORPH_ADV: u16 = 19;
    /// English negation prefix tag (`un-`).
    pub const MORPH_NEG: u16 = 20;
    /// English nominalization suffix tag (`-tion` / `-ment`).
    pub const MORPH_NOM: u16 = 21;
    /// English adjective suffix tag (`-able` / `-ive`).
    pub const MORPH_ADJ: u16 = 22;
    /// Capitalization marker `<CAP>`.
    pub const MORPH_CAP: u16 = 23;

    /// First typed placeholder slot (`<NUM_0>`).
    pub const PLACEHOLDER_BASE: u16 = 24;
    /// Placeholder slot base for numeric entities (`<NUM_0..15>`).
    pub const NUM_BASE: u16 = 24;
    /// Placeholder slot base for code identifiers (`<CODE_0..15>`).
    pub const CODE_BASE: u16 = 40;
    /// Placeholder slot base for URLs/emails (`<URL_0..15>`).
    pub const URL_BASE: u16 = 56;
    /// Placeholder slot base for opaque proper entities (`<PER_0..15>`).
    pub const PER_BASE: u16 = 72;
    /// Number of slots per placeholder class.
    pub const SLOTS_PER_KIND: u16 = 16;
    /// Exclusive end of typed placeholder IDs (`88`).
    pub const PLACEHOLDER_END: u16 = 88;

    /// First UTF-8 byte fallback token ID (`88 + byte`).
    pub const BYTE_BASE: u16 = 88;
    /// Exclusive end of UTF-8 byte fallback IDs (`88 + 256 = 344`).
    pub const BYTE_END: u16 = 344;
    /// First learned subword / CJK vocabulary token ID.
    pub const VOCAB_BASE: u16 = 344;
}

/// Placeholder entity category for Channel-A typed hard placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaceholderKind {
    /// Numeric literal, date, version, or currency (`<NUM_k>`).
    Num,
    /// Inline code identifier or technical symbol (`<CODE_k>`).
    Code,
    /// URL or email address (`<URL_k>`).
    Url,
    /// Opaque proper name / forced verbatim entity (`<PER_k>`).
    Per,
}

impl PlaceholderKind {
    /// Returns the token ID for `(self, slot % 16)`.
    #[must_use]
    pub const fn token_id(self, slot: u8) -> u16 {
        let base = match self {
            Self::Num => special::NUM_BASE,
            Self::Code => special::CODE_BASE,
            Self::Url => special::URL_BASE,
            Self::Per => special::PER_BASE,
        };
        base + (slot as u16 % special::SLOTS_PER_KIND)
    }

    /// Decodes a placeholder token ID back into `(PlaceholderKind, slot)`.
    #[must_use]
    pub const fn from_token_id(id: u16) -> Option<(Self, u8)> {
        if id < special::PLACEHOLDER_BASE || id >= special::PLACEHOLDER_END {
            return None;
        }
        let rel = id - special::PLACEHOLDER_BASE;
        let slot = (rel % special::SLOTS_PER_KIND) as u8;
        let kind = match rel / special::SLOTS_PER_KIND {
            0 => Self::Num,
            1 => Self::Code,
            2 => Self::Url,
            _ => Self::Per,
        };
        Some((kind, slot))
    }

    /// Textual tag prefix used in serialized anchor strings.
    #[must_use]
    pub const fn tag_prefix(self) -> &'static str {
        match self {
            Self::Num => "NUM",
            Self::Code => "CODE",
            Self::Url => "URL",
            Self::Per => "PER",
        }
    }
}

/// Tokenization algorithm selected by the loaded vocabulary file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerMode {
    /// V1/V2 deterministic English morphology stripping + greedy longest-match pieces.
    LegacyMorph,
    /// V3 script-isolated exact Viterbi Unigram subword segmentation (case-preserving,
    /// zero-OOV UTF-8 byte fallback, exact Pointer-Copy Gate token parity).
    Unigram,
}

/// Compact bilingual tokenizer supporting both legacy V1/V2 morphology pieces and V3 Unigram.
#[derive(Debug, Clone)]
pub struct GlossaTokenizer {
    /// Active tokenization algorithm.
    mode: TokenizerMode,
    /// Learned vocabulary pieces for IDs `VOCAB_BASE..vocab_size`.
    pieces: Vec<String>,
    /// Sorted index `(piece_idx, token_id, log_prob)` referencing `pieces` (zero String clones!).
    sorted_index: Vec<(u16, u16, f32)>,
    /// Maximum UTF-8 byte length of any vocabulary piece.
    max_piece_bytes: usize,
    /// Total vocabulary size including specials & byte fallback.
    vocab_size: usize,
}

impl GlossaTokenizer {
    /// Builds a legacy V1/V2 morphology-aware tokenizer from learned pieces
    /// (mapped starting at `special::VOCAB_BASE`).
    #[must_use]
    pub fn from_pieces(pieces: Vec<String>, vocab_size: usize) -> Self {
        Self::build_with_mode(TokenizerMode::LegacyMorph, pieces, None, vocab_size)
    }

    /// Builds a V3 script-isolated Viterbi Unigram tokenizer from parallel `(pieces, scores)`
    /// arrays (mapped starting at `special::VOCAB_BASE`).
    #[must_use]
    pub fn from_unigram(pieces: Vec<String>, scores: Vec<f32>, vocab_size: usize) -> Self {
        Self::build_with_mode(TokenizerMode::Unigram, pieces, Some(scores), vocab_size)
    }

    fn build_with_mode(
        mode: TokenizerMode,
        pieces: Vec<String>,
        scores: Option<Vec<f32>>,
        vocab_size: usize,
    ) -> Self {
        let max_pieces = vocab_size.saturating_sub(usize::from(special::VOCAB_BASE));
        let mut trimmed = pieces;
        trimmed.truncate(max_pieces);

        let mut sorted_index = Vec::with_capacity(trimmed.len());
        let mut max_piece_bytes = 1usize;
        for (i, p) in trimmed.iter().enumerate() {
            if !p.is_empty() {
                let sc = match &scores {
                    Some(v) => {
                        let s = v.get(i).copied().unwrap_or(-12.0);
                        if s.is_finite() { s } else { -12.0 }
                    }
                    None => -1.0,
                };
                max_piece_bytes = max_piece_bytes.max(p.len());
                sorted_index.push((i as u16, special::VOCAB_BASE + i as u16, sc));
            }
        }
        heapsort_piece_index(&mut sorted_index, &trimmed);

        Self {
            mode,
            pieces: trimmed,
            sorted_index,
            max_piece_bytes,
            vocab_size: vocab_size.max(usize::from(special::VOCAB_BASE)),
        }
    }

    /// Parses a zero-dependency `vocab_16k.json` (legacy V1/V2) or `vocab_32k.json` (V3 Unigram
    /// with `"scores": [...]`) payload and constructs a [`GlossaTokenizer`].
    ///
    /// # Errors
    /// Returns a static error message if the JSON is missing `"pieces"`, has malformed array
    /// syntax, or contains an unterminated or invalidly escaped string literal.
    #[cold]
    #[inline(never)]
    pub fn from_vocab_json(json: &str, vocab_size: usize) -> Result<Self, &'static str> {
        let cap = vocab_size.saturating_sub(usize::from(special::VOCAB_BASE));
        let pieces = parse_vocab_pieces_json(json, cap)?;
        if let Some(scores) = parse_vocab_scores_json(json, pieces.len())? {
            Ok(Self::from_unigram(pieces, scores, vocab_size))
        } else {
            #[cfg(target_arch = "wasm32")]
            {
                Ok(Self::from_unigram(pieces, Vec::new(), vocab_size))
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                Ok(Self::from_pieces(pieces, vocab_size))
            }
        }
    }

    /// Returns the active tokenization mode (`LegacyMorph` for V1/V2, `Unigram` for V3).
    #[must_use]
    pub const fn mode(&self) -> TokenizerMode {
        self.mode
    }

    /// Returns `true` if this tokenizer runs V3 script-isolated Unigram segmentation.
    #[must_use]
    pub const fn is_unigram(&self) -> bool {
        matches!(self.mode, TokenizerMode::Unigram)
    }

    /// Creates a minimal byte-fallback-only tokenizer (useful for unit tests and smoke runs).
    #[must_use]
    pub fn minimal(vocab_size: usize) -> Self {
        Self::from_pieces(Vec::new(), vocab_size)
    }

    /// Returns total vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Encodes a plain text segment (which may contain control tags such as `<T>`, `<G>`, `</T>`,
    /// `<NUM_0>`, `<PREV>`, etc.) into token IDs.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u16> {
        #[cfg(target_arch = "wasm32")]
        {
            self.encode_unigram(text)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.is_unigram() {
                return self.encode_unigram(text);
            }
            self.encode_legacy_morph(text)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn encode_legacy_morph(&self, text: &str) -> Vec<u16> {
        let mut ids = Vec::with_capacity(text.len() / 2 + 8);
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            // Check inline special control tags like `<T>`, `<G>`, `</T>`, `<NUM_0>`, etc.
            if bytes[i] == b'<'
                && let Some(rem) = text.get(i..)
                && let Some((tok, consumed)) = parse_special_tag(rem)
            {
                ids.push(tok);
                i += consumed;
                continue;
            }

            // ASCII alphabetic word: apply deterministic English morphology decomposition.
            if bytes[i].is_ascii_alphabetic() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                if let Some(word) = text.get(start..i) {
                    self.encode_english_word(word, &mut ids);
                }
                continue;
            }

            // Non-ASCII or punctuation/whitespace: greedy longest piece match, else UTF-8 bytes.
            let Some(rem) = text.get(i..) else {
                break;
            };
            if let Some((tok, consumed)) = self.longest_piece_match(rem) {
                ids.push(tok);
                i += consumed;
            } else {
                // Emit one UTF-8 character's bytes via byte fallback.
                let ch_len = rem.chars().next().map_or(1, char::len_utf8);
                for &b in &bytes[i..i + ch_len] {
                    ids.push(special::BYTE_BASE + u16::from(b));
                }
                i += ch_len;
            }
        }
        ids
    }

    fn encode_unigram(&self, text: &str) -> Vec<u16> {
        let mut ids = Vec::with_capacity(text.len() / 2 + 8);
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let Some(rem) = text.get(i..) else {
                break;
            };
            if bytes[i] == b'<'
                && let Some((tok, consumed)) = parse_special_tag(rem)
            {
                ids.push(tok);
                i += consumed;
                continue;
            }

            let Some(ch) = rem.chars().next() else {
                break;
            };
            if ch.is_ascii_alphabetic() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                if let Some(span) = text.get(start..i) {
                    self.encode_unigram_span(span, &mut ids);
                }
            } else if ch.is_ascii_digit() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if let Some(span) = text.get(start..i) {
                    self.encode_unigram_span(span, &mut ids);
                }
            } else if is_cjk_han(ch) {
                let start = i;
                let mut end = i;
                for c in rem.chars() {
                    if !is_cjk_han(c) {
                        break;
                    }
                    end += c.len_utf8();
                }
                i = end;
                if let Some(span) = text.get(start..end) {
                    self.encode_unigram_span(span, &mut ids);
                }
            } else {
                let ch_len = ch.len_utf8();
                if let Some(single) = text.get(i..i + ch_len)
                    && let Some((tok, _)) = self.lookup_piece(single)
                {
                    ids.push(tok);
                } else {
                    for &b in &bytes[i..i + ch_len] {
                        ids.push(special::BYTE_BASE + u16::from(b));
                    }
                }
                i += ch_len;
            }
        }
        ids
    }

    fn encode_unigram_span(&self, span: &str, out: &mut Vec<u16>) {
        if span.is_empty() {
            return;
        }
        // Fast path: whole span is directly in vocabulary (common words, acronyms, CJK bigrams).
        if span.len() <= self.max_piece_bytes
            && let Some((tok, _)) = self.lookup_piece(span)
        {
            out.push(tok);
            return;
        }

        // Exact UTF-8 char-boundary Viterbi DP (never slices mid-character).
        let mut offsets: Vec<usize> = span.char_indices().map(|(o, _)| o).collect();
        offsets.push(span.len());
        let n = offsets.len() - 1;

        const BYTE_FALLBACK_PENALTY_PER_BYTE: f32 = -24.0;
        let mut best_score = alloc::vec![f32::NEG_INFINITY; n + 1];
        let mut best_prev = alloc::vec![0usize; n + 1];
        let mut best_tok: Vec<Option<u16>> = alloc::vec![None; n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            let base = best_score[i];
            if !base.is_finite() {
                continue;
            }
            let start_b = offsets[i];
            // Single-character UTF-8 byte fallback transition (guarantees 0% OOV).
            let next_b = offsets[i + 1];
            let fb_score = base + BYTE_FALLBACK_PENALTY_PER_BYTE * ((next_b - start_b) as f32);
            if fb_score > best_score[i + 1] {
                best_score[i + 1] = fb_score;
                best_prev[i + 1] = i;
                best_tok[i + 1] = None;
            }

            // Vocabulary subword transitions up to `max_piece_bytes`.
            for j in (i + 1)..=n {
                let end_b = offsets[j];
                if end_b - start_b > self.max_piece_bytes {
                    break;
                }
                if let Some(sub) = span.get(start_b..end_b)
                    && let Some((tok, sc)) = self.lookup_piece(sub)
                {
                    let cand = base + sc;
                    if cand > best_score[j] {
                        best_score[j] = cand;
                        best_prev[j] = i;
                        best_tok[j] = Some(tok);
                    }
                }
            }
        }

        // Backtrack optimal path and emit tokens in forward order.
        let mut steps: Vec<(usize, usize, Option<u16>)> = Vec::with_capacity(n);
        let mut cur = n;
        while cur > 0 {
            let prev = best_prev[cur];
            steps.push((offsets[prev], offsets[cur], best_tok[cur]));
            cur = prev;
        }
        let span_bytes = span.as_bytes();
        for (start_b, end_b, tok) in steps.into_iter().rev() {
            if let Some(id) = tok {
                out.push(id);
            } else if let Some(raw) = span_bytes.get(start_b..end_b) {
                for &b in raw {
                    out.push(special::BYTE_BASE + u16::from(b));
                }
            }
        }
    }

    fn lookup_piece(&self, s: &str) -> Option<(u16, f32)> {
        self.sorted_index
            .binary_search_by(|&(pi, _, _)| self.pieces[usize::from(pi)].as_str().cmp(s))
            .ok()
            .map(|idx| (self.sorted_index[idx].1, self.sorted_index[idx].2))
    }

    /// Decodes token IDs back into a UTF-8 string (reversing morphology tags and byte fallback).
    #[must_use]
    pub fn decode(&self, ids: &[u16]) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut pending_cap = false;

        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            let mut slice = buf.as_slice();
            while !slice.is_empty() {
                match core::str::from_utf8(slice) {
                    Ok(valid) => {
                        dst.push_str(valid);
                        break;
                    }
                    Err(err) => {
                        let valid_len = err.valid_up_to();
                        if valid_len > 0
                            && let Ok(valid) = core::str::from_utf8(&slice[..valid_len])
                        {
                            dst.push_str(valid);
                        }
                        match err.error_len() {
                            Some(bad_len) => slice = &slice[valid_len + bad_len..],
                            None => break,
                        }
                    }
                }
            }
            buf.clear();
        };

        for &id in ids {
            match id {
                special::PAD
                | special::BOS
                | special::EOS
                | special::UNK
                | special::TO_ZH
                | special::TO_EN
                | special::PREV
                | special::SEP
                | special::CUR
                | special::NEXT => {
                    flush_bytes(&mut byte_buf, &mut out);
                }
                special::TERM_OPEN => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("<T>");
                }
                special::GLOSS_SEP => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("<G>");
                }
                special::TERM_CLOSE => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("</T>");
                }
                special::GLOSS_OR => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push('|');
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_CAP => {
                    flush_bytes(&mut byte_buf, &mut out);
                    pending_cap = true;
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_PAST => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("ed");
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_PLURAL => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push('s');
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_PROG => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("ing");
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_COMP => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("er");
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_SUPER => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("est");
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_ADV => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("ly");
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_NEG => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("un");
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_NOM => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("tion");
                }
                #[cfg(not(target_arch = "wasm32"))]
                special::MORPH_ADJ => {
                    flush_bytes(&mut byte_buf, &mut out);
                    out.push_str("able");
                }
                #[cfg(target_arch = "wasm32")]
                special::MORPH_PAST..=special::MORPH_CAP => {
                    flush_bytes(&mut byte_buf, &mut out);
                }
                x if (special::PLACEHOLDER_BASE..special::PLACEHOLDER_END).contains(&x) => {
                    flush_bytes(&mut byte_buf, &mut out);
                    if let Some((kind, slot)) = PlaceholderKind::from_token_id(x) {
                        out.push('<');
                        out.push_str(kind.tag_prefix());
                        out.push('_');
                        push_u8(&mut out, slot);
                        out.push('>');
                    }
                }
                x if (special::BYTE_BASE..special::BYTE_END).contains(&x) => {
                    let b = (x - special::BYTE_BASE) as u8;
                    if pending_cap && b.is_ascii_lowercase() {
                        byte_buf.push(b.to_ascii_uppercase());
                        pending_cap = false;
                    } else {
                        byte_buf.push(b);
                        pending_cap = false;
                    }
                }
                x => {
                    flush_bytes(&mut byte_buf, &mut out);
                    let idx = usize::from(x - special::VOCAB_BASE);
                    if let Some(piece) = self.pieces.get(idx) {
                        if pending_cap {
                            let mut chars = piece.chars();
                            if let Some(first) = chars.next() {
                                out.push(first.to_ascii_uppercase());
                                out.push_str(chars.as_str());
                            }
                            pending_cap = false;
                        } else {
                            out.push_str(piece);
                        }
                    }
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        out
    }

    /// Computes a binary mask (`1.0` inside `<G> ... </T>` target gloss spans, `0.0` elsewhere)
    /// used by the Pointer-Copy Gate.
    #[must_use]
    pub fn gloss_span_mask(src_ids: &[u16]) -> Vec<bool> {
        let mut mask = alloc::vec![false; src_ids.len()];
        let mut in_gloss = false;
        for (idx, &id) in src_ids.iter().enumerate() {
            if id == special::GLOSS_SEP {
                in_gloss = true;
            } else if id == special::TERM_CLOSE {
                in_gloss = false;
            } else if in_gloss && id != special::GLOSS_OR {
                mask[idx] = true;
            }
        }
        mask
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn encode_english_word(&self, word: &str, out: &mut Vec<u16>) {
        let first_upper = word.as_bytes().first().is_some_and(u8::is_ascii_uppercase);
        let rest_lower = word.as_bytes().iter().skip(1).all(u8::is_ascii_lowercase);
        let lower = word.to_ascii_lowercase();

        if first_upper && rest_lower && word.len() > 1 {
            out.push(special::MORPH_CAP);
        }

        // Deterministic English morphological decomposition for words >= 5 chars.
        let mut stem = lower.as_str();
        let mut suffix_tag: Option<u16> = None;
        if stem.len() >= 5 {
            if let Some(stripped) = stem.strip_prefix("un")
                && stripped.len() >= 4
            {
                out.push(special::MORPH_NEG);
                stem = stripped;
            }
            if let Some(s) = stem.strip_suffix("tion")
                && s.len() >= 3
            {
                stem = s;
                suffix_tag = Some(special::MORPH_NOM);
            } else if let Some(s) = stem.strip_suffix("able")
                && s.len() >= 3
            {
                stem = s;
                suffix_tag = Some(special::MORPH_ADJ);
            } else if let Some(s) = stem.strip_suffix("ing")
                && s.len() >= 3
            {
                stem = s;
                suffix_tag = Some(special::MORPH_PROG);
            } else if let Some(s) = stem.strip_suffix("est")
                && s.len() >= 3
            {
                stem = s;
                suffix_tag = Some(special::MORPH_SUPER);
            } else if let Some(s) = stem.strip_suffix("ed")
                && s.len() >= 3
            {
                stem = s;
                suffix_tag = Some(special::MORPH_PAST);
            } else if let Some(s) = stem.strip_suffix("ly")
                && s.len() >= 3
            {
                stem = s;
                suffix_tag = Some(special::MORPH_ADV);
            } else if let Some(s) = stem.strip_suffix('s')
                && !s.ends_with('s')
                && s.len() >= 3
            {
                stem = s;
                suffix_tag = Some(special::MORPH_PLURAL);
            }
        }

        let target_str = if first_upper && !rest_lower {
            word
        } else {
            stem
        };
        let mut pos = 0usize;
        while pos < target_str.len() {
            let Some(sub) = target_str.get(pos..) else {
                break;
            };
            if let Some((tok, consumed)) = self.longest_piece_match(sub) {
                out.push(tok);
                pos += consumed;
            } else {
                let b = target_str.as_bytes()[pos];
                out.push(special::BYTE_BASE + u16::from(b));
                pos += 1;
            }
        }

        if let Some(tag) = suffix_tag {
            out.push(tag);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn longest_piece_match(&self, text: &str) -> Option<(u16, usize)> {
        if self.sorted_index.is_empty() || text.is_empty() {
            return None;
        }
        let max_len = text.len().min(self.max_piece_bytes);
        // Iterate UTF-8 character boundaries from longest down to shortest.
        let mut end = max_len;
        while end > 0 {
            while end > 0 && !text.is_char_boundary(end) {
                end -= 1;
            }
            if end == 0 {
                break;
            }
            if let Some(cand) = text.get(..end)
                && let Ok(idx) = self
                    .sorted_index
                    .binary_search_by(|&(pi, _, _)| self.pieces[usize::from(pi)].as_str().cmp(cand))
            {
                return Some((self.sorted_index[idx].1, end));
            }
            end -= 1;
        }
        None
    }
}

/// Compact O(N log N) heapsort for the one-time vocabulary index table (avoids ~16 KB of
/// unrolled sorting-network codegen in WASM builds while keeping startup < 2 ms).
fn heapsort_piece_index(arr: &mut [(u16, u16, f32)], pieces: &[String]) {
    let n = arr.len();
    if n <= 1 {
        return;
    }
    let sift_down = |a: &mut [(u16, u16, f32)], mut root: usize, end: usize| {
        loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let mut swap = root;
            if pieces[usize::from(a[swap].0)] < pieces[usize::from(a[child].0)] {
                swap = child;
            }
            if child + 1 < end
                && pieces[usize::from(a[swap].0)] < pieces[usize::from(a[child + 1].0)]
            {
                swap = child + 1;
            }
            if swap == root {
                break;
            }
            a.swap(root, swap);
            root = swap;
        }
    };
    for start in (0..n / 2).rev() {
        sift_down(arr, start, n);
    }
    for end in (1..n).rev() {
        arr.swap(0, end);
        sift_down(arr, 0, end);
    }
}

fn parse_special_tag(s: &str) -> Option<(u16, usize)> {
    const FIXED: [(&str, u16); 14] = [
        ("<PAD>", special::PAD),
        ("<BOS>", special::BOS),
        ("<EOS>", special::EOS),
        ("<2zh>", special::TO_ZH),
        ("<2en>", special::TO_EN),
        ("<PREV>", special::PREV),
        ("<SEP>", special::SEP),
        ("<CUR>", special::CUR),
        ("<NEXT>", special::NEXT),
        ("<T>", special::TERM_OPEN),
        ("<G>", special::GLOSS_SEP),
        ("</T>", special::TERM_CLOSE),
        ("<OR>", special::GLOSS_OR),
        ("<CAP>", special::MORPH_CAP),
    ];
    for &(tag, id) in &FIXED {
        if s.starts_with(tag) {
            return Some((id, tag.len()));
        }
    }
    // Check typed placeholder tags `<NUM_0>`..`<PER_15>`.
    let close = s.find('>')?;
    if close > 10 {
        return None;
    }
    let inner = s.get(1..close)?;
    let (prefix, num_str) = inner.split_once('_')?;
    let slot: u8 = num_str.parse().ok()?;
    if u16::from(slot) >= special::SLOTS_PER_KIND {
        return None;
    }
    let kind = match prefix {
        "NUM" => PlaceholderKind::Num,
        "CODE" => PlaceholderKind::Code,
        "URL" => PlaceholderKind::Url,
        "PER" => PlaceholderKind::Per,
        _ => return None,
    };
    Some((kind.token_id(slot), close + 1))
}

fn is_cjk_han(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF
    )
}

/// Locates the `[` byte index of a JSON array value for `key` (e.g. `"pieces"` or `"scores"`),
/// skipping occurrences of the same literal string inside other string arrays (such as the English
/// word `"scores"` or `"pieces"` appearing as a vocabulary token!).
fn find_json_array_start(json: &str, key: &str) -> Result<Option<usize>, &'static str> {
    let bytes = json.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = json.get(search_from..).and_then(|s| s.find(key)) {
        let after = search_from + rel + key.len();
        let mut i = after;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) == Some(&b':') {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if bytes.get(i) != Some(&b'[') {
                return Err("expected '[' after json array key");
            }
            return Ok(Some(i + 1));
        }
        search_from = after;
    }
    Ok(None)
}

/// Optional zero-dependency JSON float-array extractor for `"scores": [...]` in V3 Unigram vocabs.
fn parse_vocab_scores_json(json: &str, cap_hint: usize) -> Result<Option<Vec<f32>>, &'static str> {
    let Some(start_arr) = find_json_array_start(json, "\"scores\"")? else {
        return Ok(None);
    };
    let rest = json
        .get(start_arr..)
        .ok_or("unterminated \"scores\" array in vocab json")?;
    let bytes = rest.as_bytes();
    let mut i = 0usize;

    let mut scores = Vec::with_capacity(cap_hint);
    let mut closed = false;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b']' {
            closed = true;
            break;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b','
            && bytes[i] != b']'
        {
            i += 1;
        }
        let num_str = rest
            .get(start..i)
            .ok_or("invalid float token in \"scores\" array")?;
        let v = parse_ascii_f32(num_str).ok_or("invalid number in \"scores\" array")?;
        scores.push(v);

        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        match bytes.get(i) {
            Some(&b',') => i += 1,
            Some(&b']') => {
                closed = true;
                break;
            }
            _ => return Err("expected ',' or ']' after number in \"scores\" array"),
        }
    }
    if !closed {
        return Err("unterminated \"scores\" array in vocab json");
    }
    Ok(Some(scores))
}

/// Compact zero-table ASCII decimal float parser for Unigram log-prob JSON numbers
/// (avoids pulling `core::num::dec2flt` + ~12 KB `POWERS_OF_FIVE_128` tables into WASM).
fn parse_ascii_f32(s: &str) -> Option<f32> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return None;
    }
    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i += 1;
            true
        }
        b'+' => {
            i += 1;
            false
        }
        _ => false,
    };
    let mut mantissa = 0u64;
    let mut digits = 0usize;
    let mut frac_digits = 0i32;
    let mut seen_dot = false;
    while i < len {
        let b = bytes[i];
        if b.is_ascii_digit() {
            digits += 1;
            if mantissa < (u64::MAX / 10) {
                mantissa = mantissa * 10 + u64::from(b - b'0');
                if seen_dot {
                    frac_digits += 1;
                }
            } else if !seen_dot {
                frac_digits -= 1;
            }
            i += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if digits == 0 {
        return None;
    }
    let mut exp10 = -frac_digits;
    if i < len && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i >= len {
            return None;
        }
        let exp_neg = match bytes[i] {
            b'-' => {
                i += 1;
                true
            }
            b'+' => {
                i += 1;
                false
            }
            _ => false,
        };
        let mut exp_val = 0i32;
        let mut exp_digits = 0usize;
        while i < len && bytes[i].is_ascii_digit() {
            exp_digits += 1;
            exp_val = exp_val
                .saturating_mul(10)
                .saturating_add(i32::from(bytes[i] - b'0'));
            i += 1;
        }
        if exp_digits == 0 {
            return None;
        }
        exp10 += if exp_neg { -exp_val } else { exp_val };
    }
    if i != len {
        return None;
    }
    let mut val = mantissa as f64;
    if exp10 > 0 {
        for _ in 0..exp10.min(308) {
            val *= 10.0;
        }
    } else if exp10 < 0 {
        for _ in 0..(-exp10).min(325) {
            val *= 0.1;
        }
    }
    let out = if neg { -(val as f32) } else { val as f32 };
    out.is_finite().then_some(out)
}

fn push_u8(out: &mut String, v: u8) {
    if v >= 10 {
        out.push((b'0' + (v / 10)) as char);
    }
    out.push((b'0' + (v % 10)) as char);
}

/// Zero-dependency JSON string-array extractor for `"pieces": [...]` in `vocab_16k.json`.
fn parse_vocab_pieces_json(json: &str, cap_hint: usize) -> Result<Vec<String>, &'static str> {
    let start_arr =
        find_json_array_start(json, "\"pieces\"")?.ok_or("missing \"pieces\" key in vocab json")?;
    let rest = json
        .get(start_arr..)
        .ok_or("unterminated \"pieces\" array in vocab json")?;
    let bytes = rest.as_bytes();
    let mut i = 0usize;

    let mut pieces = Vec::with_capacity(cap_hint);
    let mut closed = false;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b']' {
            closed = true;
            break;
        }
        if bytes[i] != b'"' {
            return Err("expected string literal in \"pieces\" array");
        }
        i += 1;

        // Fast path: scan directly to closing `"` if no escape backslash is encountered.
        let lit_start = i;
        while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\\' {
            i += 1;
        }
        let s = if bytes.get(i) == Some(&b'"') {
            let unescaped = rest
                .get(lit_start..i)
                .ok_or("truncated utf-8 in vocab json")?;
            i += 1;
            String::from(unescaped)
        } else {
            let mut buf = String::from(
                rest.get(lit_start..i)
                    .ok_or("truncated utf-8 in vocab json")?,
            );
            let mut terminated = false;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    i += 1;
                    terminated = true;
                    break;
                }
                if bytes[i] == b'\\' {
                    i += 1;
                    let esc = *bytes
                        .get(i)
                        .ok_or("truncated escape sequence in vocab json")?;
                    match esc {
                        b'"' => buf.push('"'),
                        b'\\' => buf.push('\\'),
                        b'/' => buf.push('/'),
                        b'b' => buf.push('\u{0008}'),
                        b'f' => buf.push('\u{000C}'),
                        b'n' => buf.push('\n'),
                        b'r' => buf.push('\r'),
                        b't' => buf.push('\t'),
                        b'u' => {
                            let hex = rest
                                .get(i + 1..i + 5)
                                .ok_or("truncated \\uXXXX escape in vocab json")?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in \\uXXXX escape")?;
                            i += 4;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 high surrogate: expect trailing low surrogate `\uXXXX`.
                                if bytes.get(i + 1) == Some(&b'\\')
                                    && bytes.get(i + 2) == Some(&b'u')
                                {
                                    let low_hex = rest
                                        .get(i + 3..i + 7)
                                        .ok_or("truncated low surrogate escape in vocab json")?;
                                    let low = u32::from_str_radix(low_hex, 16)
                                        .map_err(|_| "invalid hex in low surrogate escape")?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err("invalid low surrogate code unit");
                                    }
                                    let combined =
                                        0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                    let ch = char::from_u32(combined)
                                        .ok_or("invalid unicode scalar from surrogate pair")?;
                                    buf.push(ch);
                                    i += 6;
                                } else {
                                    return Err("unpaired high surrogate in vocab json");
                                }
                            } else {
                                let ch = char::from_u32(code)
                                    .ok_or("invalid unicode scalar in \\uXXXX escape")?;
                                buf.push(ch);
                            }
                        }
                        _ => return Err("unsupported escape sequence in vocab json"),
                    }
                    i += 1;
                } else {
                    let seg_start = i;
                    while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\\' {
                        i += 1;
                    }
                    buf.push_str(
                        rest.get(seg_start..i)
                            .ok_or("truncated utf-8 in vocab json")?,
                    );
                }
            }
            if !terminated {
                return Err("unterminated string literal in vocab json");
            }
            buf
        };
        pieces.push(s);

        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        match bytes.get(i) {
            Some(&b',') => i += 1,
            Some(&b']') => {
                closed = true;
                break;
            }
            _ => return Err("expected ',' or ']' after string in \"pieces\" array"),
        }
    }

    if !closed {
        return Err("unterminated \"pieces\" array in vocab json");
    }
    Ok(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morphology_and_gloss_span_roundtrip() {
        let tok = GlossaTokenizer::from_pieces(
            alloc::vec!["validat".into(), "system".into(), "借".into(), "用".into()],
            512,
        );
        let ids = tok.encode("<2zh> Systems validated <T>kernel<G>内核</T> <NUM_0>");
        assert_eq!(ids[0], special::TO_ZH);
        assert!(ids.contains(&special::MORPH_PLURAL));
        assert!(ids.contains(&special::MORPH_PAST));
        assert!(ids.contains(&PlaceholderKind::Num.token_id(0)));

        let mask = GlossaTokenizer::gloss_span_mask(&ids);
        let gloss_count = mask.iter().filter(|&&m| m).count();
        assert!(
            gloss_count >= 2,
            "expected Chinese gloss bytes/tokens masked"
        );

        let decoded = tok.decode(&ids);
        assert!(decoded.contains("内核"));
        assert!(decoded.contains("<NUM_0>"));
    }

    #[test]
    fn from_vocab_json_parses_pieces_escapes_and_cjk() {
        let json = r#"{
            "vocab_size": 512,
            "vocab_base": 344,
            "pieces": ["kernel", "scores", "pieces", "模拟", "\u4e2d\u6587", "a\"b\\c", "\uD83D\uDE00"]
        }"#;
        let tok = GlossaTokenizer::from_vocab_json(json, 512)
            .unwrap_or_else(|e| panic!("failed to parse valid vocab json: {e}"));
        assert_eq!(tok.vocab_size(), 512);
        assert!(!tok.is_unigram());

        let ids = tok.encode("kernel 模拟 中文");
        assert_eq!(ids[0], special::VOCAB_BASE);
        assert!(ids.contains(&(special::VOCAB_BASE + 3)));
        assert!(ids.contains(&(special::VOCAB_BASE + 4)));
        assert_eq!(tok.decode(&ids), "kernel 模拟 中文");

        let decoded_escaped = tok.decode(&[special::VOCAB_BASE + 5, special::VOCAB_BASE + 6]);
        assert_eq!(decoded_escaped, "a\"b\\c😀");
    }

    #[test]
    fn from_vocab_json_rejects_malformed_inputs() {
        assert!(GlossaTokenizer::from_vocab_json("{}", 512).is_err());
        assert!(GlossaTokenizer::from_vocab_json(r#"{"pieces": ["ok""#, 512).is_err());
        assert!(GlossaTokenizer::from_vocab_json(r#"{"pieces": ["bad\x"]}"#, 512).is_err());
        assert!(GlossaTokenizer::from_vocab_json(r#"{"pieces": ["\u12"]}"#, 512).is_err());
        assert!(GlossaTokenizer::from_vocab_json(r#"{"pieces": [123]}"#, 512).is_err());
        assert!(
            GlossaTokenizer::from_vocab_json(r#"{"pieces": ["ok"], "scores": ["bad"]}"#, 512)
                .is_err()
        );
    }

    #[test]
    fn unigram_v3_viterbi_case_preserving_and_copy_gate_parity() {
        let json = r#"{
            "version": 2,
            "mode": "unigram",
            "vocab_size": 512,
            "vocab_base": 344,
            "pieces": ["Gem", "ini", "AI", "Swim", "ming", "Hydro", "gen", "安全", "框架", "模型", "托管", "霜月", "内核"],
            "scores": [-2.0, -2.5, -1.5, -2.2, -2.1, -2.3, -2.4, -1.2, -1.4, -1.1, -1.8, -3.0, -1.9]
        }"#;
        let tok = GlossaTokenizer::from_vocab_json(json, 512)
            .unwrap_or_else(|e| panic!("failed to parse unigram vocab: {e}"));
        assert!(tok.is_unigram());

        // Exact case-preserving subword split (zero byte spelling for Gemini / AI / Swimming / Hydrogen!)
        let s = "Google hosting <T>Gemini<G>Gemini</T> 4 Hydrogen AI Swimming 安全框架 😀";
        let ids = tok.encode(s);
        assert!(!ids.contains(&special::MORPH_CAP));
        assert!(!ids.contains(&special::MORPH_PROG));
        assert_eq!(tok.decode(&ids), s);

        // Exact Pointer-Copy Gate token parity between `<G>Gemini</T>` and target `"托管 Gemini 模型"`.
        let gloss_ids = tok.encode("Gemini");
        let tgt_ids = tok.encode("托管 Gemini 模型");
        assert_eq!(
            gloss_ids,
            alloc::vec![special::VOCAB_BASE, special::VOCAB_BASE + 1]
        );
        assert!(
            tgt_ids
                .windows(gloss_ids.len())
                .any(|w| w == gloss_ids.as_slice())
        );

        // Exact CJK gloss parity.
        let zh_gloss = tok.encode("霜月内核");
        let zh_tgt = tok.encode("该霜月内核在编译时运行。");
        assert_eq!(
            zh_gloss,
            alloc::vec![special::VOCAB_BASE + 11, special::VOCAB_BASE + 12]
        );
        assert!(
            zh_tgt
                .windows(zh_gloss.len())
                .any(|w| w == zh_gloss.as_slice())
        );
    }
}
