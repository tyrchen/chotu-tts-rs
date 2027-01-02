//! Zero-dependency pure-Rust tokenizers shared across `tensa-zoo` text and multimodal engines:
//! - [`WordPieceTokenizer`]: BERT / BGE / MiniLM single-sequence and `(query, doc)` pair encoding
//! - [`ByteBpeTokenizer`]: GPT-2 / TinyStories / Ettin (ModernBERT) byte-level BPE encoding &
//!   UTF-8 decoding
//! - [`ClipBpeTokenizer`]: OpenAI CLIP / TinyCLIP `</w>` word-level BPE encoding

use std::collections::HashMap;

/// Standard BERT `[PAD]` token ID.
pub const BERT_PAD_ID: u32 = 0;
/// Standard BERT `[UNK]` token ID.
pub const BERT_UNK_ID: u32 = 100;
/// Standard BERT `[CLS]` token ID.
pub const BERT_CLS_ID: u32 = 101;
/// Standard BERT `[SEP]` token ID.
pub const BERT_SEP_ID: u32 = 102;

/// A single WordPiece token mapped back to its exact UTF-8 byte span in the source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordPieceToken {
    /// Vocabulary token ID.
    pub id: u32,
    /// Inclusive UTF-8 byte start offset in the original input (`0` for special tokens).
    pub byte_start: usize,
    /// Exclusive UTF-8 byte end offset in the original input (`0` for special tokens).
    pub byte_end: usize,
    /// `true` for continuation subwords (`##...`) within a multi-piece word.
    pub is_continuation: bool,
    /// `true` for special framing tokens (`[CLS]`, `[SEP]`).
    pub is_special: bool,
}

/// Compact BERT WordPiece tokenizer initialized from newline-delimited `vocab.txt`.
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
    unk_id: u32,
    cls_id: u32,
    sep_id: u32,
}

impl WordPieceTokenizer {
    /// Parses a newline-delimited UTF-8 vocabulary table.
    #[must_use]
    pub fn from_vocab_str(vocab_text: &str) -> Self {
        let mut vocab = HashMap::with_capacity(24_000);
        for (idx, line) in vocab_text.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            if !tok.is_empty() {
                vocab.insert(tok.to_owned(), idx as u32);
            }
        }
        let unk_id = vocab.get("[UNK]").copied().unwrap_or(BERT_UNK_ID);
        let cls_id = vocab.get("[CLS]").copied().unwrap_or(BERT_CLS_ID);
        let sep_id = vocab.get("[SEP]").copied().unwrap_or(BERT_SEP_ID);
        Self {
            vocab,
            unk_id,
            cls_id,
            sep_id,
        }
    }

    /// Returns the vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns the `[CLS]` token ID.
    #[must_use]
    pub const fn cls_id(&self) -> u32 {
        self.cls_id
    }

    /// Returns the `[SEP]` token ID.
    #[must_use]
    pub const fn sep_id(&self) -> u32 {
        self.sep_id
    }

    /// Returns the `[UNK]` token ID.
    #[must_use]
    pub const fn unk_id(&self) -> u32 {
        self.unk_id
    }

    /// Tokenizes `text` into content WordPiece tokens (without `[CLS]` / `[SEP]`) along with
    /// exact UTF-8 byte spans `(byte_start, byte_end)` in `text`.
    ///
    /// Matches Hugging Face `BertNormalizer(clean_text=true, handle_chinese_chars=true,
    /// lowercase=do_lower_case, strip_accents=do_lower_case)` + `BertPreTokenizer` + `WordPiece`.
    #[must_use]
    pub fn tokenize_with_offsets(&self, text: &str, do_lower_case: bool) -> Vec<WordPieceToken> {
        let mut out = Vec::with_capacity((text.len() / 3).max(8));
        for basic in basic_tokenize_with_offsets(text, do_lower_case) {
            self.wordpiece_with_offsets_into(&basic, &mut out);
        }
        out
    }

    /// Encodes `text` into `[CLS] ... [SEP]` [`WordPieceToken`] items truncated to `max_len`,
    /// preserving exact UTF-8 byte spans for every content token.
    #[must_use]
    pub fn encode_with_offsets(
        &self,
        text: &str,
        max_len: usize,
        do_lower_case: bool,
    ) -> Vec<WordPieceToken> {
        let limit = max_len.max(2);
        let content_limit = limit - 2;
        let mut content = self.tokenize_with_offsets(text, do_lower_case);
        content.truncate(content_limit);
        let mut out = Vec::with_capacity(content.len() + 2);
        out.push(WordPieceToken {
            id: self.cls_id,
            byte_start: 0,
            byte_end: 0,
            is_continuation: false,
            is_special: true,
        });
        out.extend_from_slice(&content);
        out.push(WordPieceToken {
            id: self.sep_id,
            byte_start: 0,
            byte_end: 0,
            is_continuation: false,
            is_special: true,
        });
        out
    }

    /// Encodes a single text into `[CLS] ... [SEP]` token IDs truncated to `max_len`.
    #[must_use]
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let limit = max_len.max(2);
        let mut ids = Vec::with_capacity(limit.min(128));
        ids.push(self.cls_id);
        let content_limit = limit - 1;
        for word in basic_tokenize(text) {
            if ids.len() >= content_limit {
                break;
            }
            self.wordpiece_into(&word, &mut ids, content_limit);
        }
        ids.push(self.sep_id);
        ids
    }

    /// Encodes a `(text_a, text_b)` pair into `[CLS] A [SEP] B [SEP]` with matching
    /// `token_type_ids` (`0` for `[CLS] A [SEP]`, `1` for `B [SEP]`).
    #[must_use]
    pub fn encode_pair(&self, text_a: &str, text_b: &str, max_len: usize) -> (Vec<u32>, Vec<u8>) {
        let limit = max_len.max(3);
        let mut a_ids = Vec::new();
        for word in basic_tokenize(text_a) {
            self.wordpiece_into(&word, &mut a_ids, limit);
        }
        let mut b_ids = Vec::new();
        for word in basic_tokenize(text_b) {
            self.wordpiece_into(&word, &mut b_ids, limit);
        }
        // Truncate longest sequence first (matching HuggingFace `longest_first`)
        let max_content = limit - 3;
        while a_ids.len() + b_ids.len() > max_content {
            if a_ids.len() >= b_ids.len() {
                a_ids.pop();
            } else {
                b_ids.pop();
            }
        }
        let total = a_ids.len() + b_ids.len() + 3;
        let mut ids = Vec::with_capacity(total);
        let mut types = Vec::with_capacity(total);
        ids.push(self.cls_id);
        types.push(0);
        ids.extend_from_slice(&a_ids);
        types.resize(ids.len(), 0);
        ids.push(self.sep_id);
        types.push(0);
        ids.extend_from_slice(&b_ids);
        types.resize(ids.len(), 1);
        ids.push(self.sep_id);
        types.push(1);
        (ids, types)
    }

    fn wordpiece_into(&self, token: &str, out: &mut Vec<u32>, limit: usize) {
        if let Some(&id) = self.vocab.get(token) {
            if out.len() < limit {
                out.push(id);
            }
            return;
        }
        let chars: Vec<char> = token.chars().collect();
        if chars.len() > 100 {
            if out.len() < limit {
                out.push(self.unk_id);
            }
            return;
        }
        let mut sub_ids = Vec::new();
        let mut start = 0usize;
        let mut buf = String::with_capacity(token.len() + 2);
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                buf.clear();
                if start > 0 {
                    buf.push_str("##");
                }
                for &ch in &chars[start..end] {
                    buf.push(ch);
                }
                if let Some(&id) = self.vocab.get(buf.as_str()) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            let Some(id) = found else {
                if out.len() < limit {
                    out.push(self.unk_id);
                }
                return;
            };
            sub_ids.push(id);
            start = end;
        }
        for id in sub_ids {
            if out.len() >= limit {
                break;
            }
            out.push(id);
        }
    }

    fn wordpiece_with_offsets_into(
        &self,
        basic: &[(char, usize, usize)],
        out: &mut Vec<WordPieceToken>,
    ) {
        if basic.is_empty() {
            return;
        }
        let full_start = basic[0].1;
        let full_end = basic[basic.len() - 1].2;
        if basic.len() > 100 {
            out.push(WordPieceToken {
                id: self.unk_id,
                byte_start: full_start,
                byte_end: full_end,
                is_continuation: false,
                is_special: false,
            });
            return;
        }

        let mut buf = String::with_capacity(basic.len() * 2 + 2);
        for &(ch, _, _) in basic {
            buf.push(ch);
        }
        if let Some(&id) = self.vocab.get(buf.as_str()) {
            out.push(WordPieceToken {
                id,
                byte_start: full_start,
                byte_end: full_end,
                is_continuation: false,
                is_special: false,
            });
            return;
        }

        let mut sub_tokens: Vec<WordPieceToken> = Vec::new();
        let mut start = 0usize;
        while start < basic.len() {
            let mut end = basic.len();
            let mut found = None;
            while start < end {
                buf.clear();
                if start > 0 {
                    buf.push_str("##");
                }
                for &(ch, _, _) in &basic[start..end] {
                    buf.push(ch);
                }
                if let Some(&id) = self.vocab.get(buf.as_str()) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            let Some(id) = found else {
                out.push(WordPieceToken {
                    id: self.unk_id,
                    byte_start: full_start,
                    byte_end: full_end,
                    is_continuation: false,
                    is_special: false,
                });
                return;
            };
            sub_tokens.push(WordPieceToken {
                id,
                byte_start: basic[start].1,
                byte_end: basic[end - 1].2,
                is_continuation: start > 0,
                is_special: false,
            });
            start = end;
        }
        out.extend_from_slice(&sub_tokens);
    }
}

/// Builds the GPT-2 reversible byte-to-unicode mapping (`0..256` -> `char`).
#[must_use]
pub fn gpt2_byte_to_char() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xa1u8..=0xacu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xaeu8..=0xffu8 {
        is_direct[b as usize] = true;
    }
    let mut table = ['\0'; 256];
    let mut next_cp = 256u32;
    for b in 0usize..256 {
        if is_direct[b] {
            table[b] = char::from(b as u8);
        } else {
            table[b] = char::from_u32(next_cp).unwrap_or('?');
            next_cp += 1;
        }
    }
    table
}

/// Zero-dependency pure-Rust byte-level BPE tokenizer (GPT-2 / TinyStories / ModernBERT / Ettin).
///
/// Initialized from a compact binary stream:
/// `[u32 vocab_len]`, followed by `vocab_len` `(u16 byte_len, utf8_bytes)` entries (indexed by ID),
/// `[u32 merge_len]`, followed by `merge_len` `(u32 left_id, u32 right_id, u32 merged_id)` triples
/// in ascending merge-rank order.
#[derive(Debug, Clone)]
pub struct ByteBpeTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (a, b) -> (rank, merged_id)
    byte_to_ch: [char; 256],
    ch_to_byte: HashMap<char, u8>,
}

impl ByteBpeTokenizer {
    /// Parses the compact binary BPE table from a [`crate::BinaryReader`].
    pub fn from_reader(r: &mut crate::BinaryReader<'_>) -> Result<Self, &'static str> {
        let vocab_len = r.u32()? as usize;
        let mut id_to_piece = Vec::with_capacity(vocab_len);
        let mut piece_to_id = HashMap::with_capacity(vocab_len);
        for id in 0..vocab_len {
            let blen = usize::from(r.u16()?);
            let raw = r.take(blen)?;
            let s = core::str::from_utf8(raw).map_err(|_| "bpe: invalid utf8 piece")?;
            let owned = s.to_owned();
            piece_to_id.insert(owned.clone(), id as u32);
            id_to_piece.push(owned);
        }
        let merge_len = r.u32()? as usize;
        let mut merges = HashMap::with_capacity(merge_len);
        for rank in 0..merge_len {
            let a = r.u32()?;
            let b = r.u32()?;
            let merged = r.u32()?;
            merges.insert((a, b), (rank as u32, merged));
        }
        let byte_to_ch = gpt2_byte_to_char();
        let mut ch_to_byte = HashMap::with_capacity(256);
        for (b, &ch) in byte_to_ch.iter().enumerate() {
            ch_to_byte.insert(ch, b as u8);
        }
        Ok(Self {
            id_to_piece,
            piece_to_id,
            merges,
            byte_to_ch,
            ch_to_byte,
        })
    }

    /// Returns the vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    /// Looks up a literal token string (e.g. `"<|endoftext|>"`, `"[CLS]"`, `"[SEP]"`).
    #[must_use]
    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.piece_to_id.get(piece).copied()
    }

    /// Encodes UTF-8 `text` into byte-level BPE token IDs (truncated to `max_len`).
    #[must_use]
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        if text.is_empty() || max_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len().min(max_len));
        for chunk in gpt2_pretokenize(text) {
            if out.len() >= max_len {
                break;
            }
            let mut syms: Vec<u32> = Vec::with_capacity(chunk.len());
            let mut ch_buf = [0u8; 4];
            for &b in chunk.as_bytes() {
                let mapped = self.byte_to_ch[usize::from(b)];
                let s = mapped.encode_utf8(&mut ch_buf);
                if let Some(&id) = self.piece_to_id.get(s) {
                    syms.push(id);
                }
            }
            self.apply_bpe_merges(&mut syms);
            let take = (max_len - out.len()).min(syms.len());
            out.extend_from_slice(&syms[..take]);
        }
        out
    }

    /// Decodes a sequence of byte-level BPE token IDs back into UTF-8 text.
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(piece) = self.id_to_piece.get(id as usize) {
                for ch in piece.chars() {
                    if let Some(&b) = self.ch_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn apply_bpe_merges(&self, syms: &mut Vec<u32>) {
        while syms.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;
            for w in syms.windows(2) {
                if let Some(&(rank, merged)) = self.merges.get(&(w[0], w[1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = (w[0], w[1]);
                    best_merged = merged;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let mut i = 0usize;
            let mut write = 0usize;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == best_pair.0 && syms[i + 1] == best_pair.1 {
                    syms[write] = best_merged;
                    write += 1;
                    i += 2;
                } else {
                    syms[write] = syms[i];
                    write += 1;
                    i += 1;
                }
            }
            syms.truncate(write);
        }
    }
}

/// Zero-dependency OpenAI CLIP / TinyCLIP word-level `</w>` BPE tokenizer.
#[derive(Debug, Clone)]
pub struct ClipBpeTokenizer {
    inner: ByteBpeTokenizer,
    sot_id: u32,
    eot_id: u32,
}

impl ClipBpeTokenizer {
    /// Parses the compact binary CLIP BPE table from a [`crate::BinaryReader`].
    pub fn from_reader(r: &mut crate::BinaryReader<'_>) -> Result<Self, &'static str> {
        let inner = ByteBpeTokenizer::from_reader(r)?;
        let sot_id = inner
            .token_id("<|startoftext|>")
            .or_else(|| inner.token_id("<s>"))
            .unwrap_or(49_406);
        let eot_id = inner
            .token_id("<|endoftext|>")
            .or_else(|| inner.token_id("</s>"))
            .unwrap_or(49_407);
        Ok(Self {
            inner,
            sot_id,
            eot_id,
        })
    }

    /// Encodes `text` into `[SOT] ... [EOT]` token IDs padded/truncated to `context_len` (`77`).
    #[must_use]
    pub fn encode(&self, text: &str, context_len: usize) -> Vec<u32> {
        let limit = context_len.max(2);
        let mut ids = Vec::with_capacity(limit);
        ids.push(self.sot_id);
        let content_limit = limit - 1;
        let cleaned = text.to_lowercase();
        let mut ch_buf = [0u8; 4];

        for word in clip_pretokenize(&cleaned) {
            if ids.len() >= content_limit {
                break;
            }
            let bytes = word.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let mut syms: Vec<u32> = Vec::with_capacity(bytes.len());
            for (i, &b) in bytes.iter().enumerate() {
                let mapped = self.inner.byte_to_ch[usize::from(b)];
                if i + 1 == bytes.len() {
                    let mut end_s = String::with_capacity(6);
                    end_s.push(mapped);
                    end_s.push_str("</w>");
                    if let Some(&id) = self.inner.piece_to_id.get(&end_s) {
                        syms.push(id);
                    }
                } else {
                    let s = mapped.encode_utf8(&mut ch_buf);
                    if let Some(&id) = self.inner.piece_to_id.get(s) {
                        syms.push(id);
                    }
                }
            }
            self.inner.apply_bpe_merges(&mut syms);
            let take = (content_limit - ids.len()).min(syms.len());
            ids.extend_from_slice(&syms[..take]);
        }
        ids.push(self.eot_id);
        ids
    }
}

/// Lightweight GPT-2 style pre-tokenizer (splits words with optional leading space, digits,
/// punctuation, and whitespace runs without requiring the `regex` crate).
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        let mut it = text[i..].char_indices();
        let Some((_, first)) = it.next() else {
            break;
        };
        if first == ' ' {
            if let Some((next_off, second)) = it.next() {
                if second.is_alphabetic() {
                    i += next_off;
                    for (off, ch) in text[i..].char_indices() {
                        if !ch.is_alphabetic() {
                            i += off;
                            out.push(&text[start..i]);
                            break;
                        }
                        if i + off + ch.len_utf8() == text.len() {
                            i = text.len();
                            out.push(&text[start..i]);
                            break;
                        }
                    }
                    continue;
                } else if second.is_ascii_digit() {
                    i += next_off;
                    for (count, (off, ch)) in text[i..].char_indices().enumerate() {
                        if !ch.is_ascii_digit() || count >= 3 {
                            i += off;
                            out.push(&text[start..i]);
                            break;
                        }
                        if i + off + ch.len_utf8() == text.len() {
                            i = text.len();
                            out.push(&text[start..i]);
                            break;
                        }
                    }
                    continue;
                } else if !second.is_whitespace() {
                    i += next_off + second.len_utf8();
                    out.push(&text[start..i]);
                    continue;
                }
            }
            i += 1;
            out.push(&text[start..i]);
        } else if first.is_alphabetic() {
            for (off, ch) in text[i..].char_indices() {
                if !ch.is_alphabetic() {
                    i += off;
                    out.push(&text[start..i]);
                    break;
                }
                if i + off + ch.len_utf8() == text.len() {
                    i = text.len();
                    out.push(&text[start..i]);
                    break;
                }
            }
        } else if first.is_ascii_digit() {
            for (count, (off, ch)) in text[i..].char_indices().enumerate() {
                if !ch.is_ascii_digit() || count >= 3 {
                    i += off;
                    out.push(&text[start..i]);
                    break;
                }
                if i + off + ch.len_utf8() == text.len() {
                    i = text.len();
                    out.push(&text[start..i]);
                    break;
                }
            }
        } else {
            i += first.len_utf8();
            out.push(&text[start..i]);
        }
    }
    out
}

fn clip_pretokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let mut cur = String::new();
        for ch in raw.chars() {
            if ch.is_alphabetic() {
                cur.push(ch);
            } else {
                if !cur.is_empty() {
                    out.push(core::mem::take(&mut cur));
                }
                out.push(ch.to_string());
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    out
}

fn basic_tokenize_with_offsets(text: &str, do_lower_case: bool) -> Vec<Vec<(char, usize, usize)>> {
    let mut tokens: Vec<Vec<(char, usize, usize)>> = Vec::new();
    let mut cur: Vec<(char, usize, usize)> = Vec::new();

    for (byte_start, ch) in text.char_indices() {
        let cp = ch as u32;
        let byte_end = byte_start + ch.len_utf8();
        if cp == 0 || cp == 0xfffd || is_control(ch) {
            continue;
        }
        if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(core::mem::take(&mut cur));
            }
            continue;
        }
        if is_cjk_char(cp) {
            if !cur.is_empty() {
                tokens.push(core::mem::take(&mut cur));
            }
            tokens.push(vec![(ch, byte_start, byte_end)]);
            continue;
        }
        if do_lower_case && is_combining_mark(cp) {
            // Attach combining mark's byte span to preceding char in the same word if present.
            if let Some(last) = cur.last_mut() {
                last.2 = byte_end;
            }
            continue;
        }
        if is_punctuation(ch) {
            if !cur.is_empty() {
                tokens.push(core::mem::take(&mut cur));
            }
            tokens.push(vec![(ch, byte_start, byte_end)]);
            continue;
        }
        if do_lower_case {
            for lc in ch.to_lowercase() {
                let stripped = strip_latin_accent(lc);
                if !is_combining_mark(stripped as u32) {
                    cur.push((stripped, byte_start, byte_end));
                }
            }
        } else {
            cur.push((ch, byte_start, byte_end));
        }
    }

    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

#[inline]
fn is_combining_mark(cp: u32) -> bool {
    matches!(cp, 0x0300..=0x036f | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0xfe20..=0xfe2f)
}

#[inline]
fn strip_latin_accent(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'ç' => 'c',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ñ' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'ý' | 'ÿ' => 'y',
        _ => ch,
    }
}

fn basic_tokenize(text: &str) -> Vec<String> {
    let mut spaced = String::with_capacity(text.len() + 16);
    for ch in text.chars() {
        let cp = ch as u32;
        if cp == 0 || cp == 0xfffd || is_control(ch) {
            continue;
        }
        if ch.is_whitespace() {
            spaced.push(' ');
        } else if is_cjk_char(cp) {
            spaced.push(' ');
            spaced.push(ch);
            spaced.push(' ');
        } else {
            for lc in ch.to_lowercase() {
                spaced.push(lc);
            }
        }
    }

    let mut tokens = Vec::new();
    for raw in spaced.split_whitespace() {
        let mut cur = String::new();
        for ch in raw.chars() {
            if is_punctuation(ch) {
                if !cur.is_empty() {
                    tokens.push(core::mem::take(&mut cur));
                }
                tokens.push(ch.to_string());
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            tokens.push(cur);
        }
    }
    tokens
}

#[inline]
fn is_control(ch: char) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    ch.is_control()
}

#[inline]
fn is_punctuation(ch: char) -> bool {
    let cp = ch as u32;
    (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
        || matches!(
            cp,
            0x2000..=0x206f | 0x3000..=0x303f | 0xff01..=0xff0f | 0xff1a..=0xff20 | 0xff3b..=0xff40 | 0xff5b..=0xff65
        )
}

#[inline]
fn is_cjk_char(cp: u32) -> bool {
    matches!(
        cp,
        0x4e00..=0x9fff
            | 0x3400..=0x4dbf
            | 0x20000..=0x2a6df
            | 0x2a700..=0x2b73f
            | 0x2b740..=0x2b81f
            | 0x2b820..=0x2ceaf
            | 0xf900..=0xfaff
            | 0x2f800..=0x2fa1f
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordpiece_single_and_pair_work() {
        let mut lines = vec!["[PAD]"; 200];
        lines[100] = "[UNK]";
        lines[101] = "[CLS]";
        lines[102] = "[SEP]";
        lines[103] = "rust";
        lines[104] = "wa";
        lines[105] = "##sm";
        let tok = WordPieceTokenizer::from_vocab_str(&lines.join("\n"));
        assert_eq!(tok.encode("Rust wasm", 16), vec![101, 103, 104, 105, 102]);
        let (ids, types) = tok.encode_pair("rust", "wasm", 16);
        assert_eq!(ids, vec![101, 103, 102, 104, 105, 102]);
        assert_eq!(types, vec![0, 0, 0, 1, 1, 1]);

        let text = "José: Rust wasm!";
        let toks = tok.encode_with_offsets(text, 16, true);
        assert!(toks[0].is_special && toks[0].id == 101);
        assert!(toks[toks.len() - 1].is_special && toks[toks.len() - 1].id == 102);
        let content: Vec<&str> = toks[1..toks.len() - 1]
            .iter()
            .map(|t| &text[t.byte_start..t.byte_end])
            .collect();
        assert_eq!(content, vec!["José", ":", "Rust", "wa", "sm", "!"]);
        assert!(toks[5].is_continuation);
        assert!(!toks[4].is_continuation);
    }

    #[test]
    fn byte_bpe_roundtrips_and_merges() {
        let mut blob = Vec::new();
        let pieces = ["a", "b", "ab", "\u{0120}"];
        blob.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
        for p in pieces {
            blob.extend_from_slice(&(p.len() as u16).to_le_bytes());
            blob.extend_from_slice(p.as_bytes());
        }
        blob.extend_from_slice(&1u32.to_le_bytes()); // 1 merge: a + b -> ab
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&2u32.to_le_bytes());
        let mut r = crate::BinaryReader::new(&blob);
        let parsed = ByteBpeTokenizer::from_reader(&mut r);
        assert!(parsed.is_ok());
        if let Ok(tok) = parsed {
            let ids = tok.encode("ab", 16);
            assert_eq!(ids, vec![2]);
            assert_eq!(tok.decode(&ids), "ab");
        }
    }
}
