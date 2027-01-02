//! Zero-dependency pure-Rust BERT WordPiece tokenizer tailored for Chinese-English `bge-small-zh-v1.5`.

use std::collections::HashMap;

/// Standard BERT special token IDs in `BAAI/bge-small-zh-v1.5`.
pub const PAD_ID: u32 = 0;
/// Unknown token ID (`[UNK]`).
pub const UNK_ID: u32 = 100;
/// Classification token ID (`[CLS]`).
pub const CLS_ID: u32 = 101;
/// Separator token ID (`[SEP]`).
pub const SEP_ID: u32 = 102;

/// Compact WordPiece tokenizer initialized from newline-delimited `vocab.txt` bytes.
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
}

impl WordPieceTokenizer {
    /// Parses a newline-delimited UTF-8 vocabulary table.
    pub fn from_vocab_str(vocab_text: &str) -> Self {
        let mut vocab = HashMap::with_capacity(22_000);
        for (idx, line) in vocab_text.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            if !tok.is_empty() {
                vocab.insert(tok.to_owned(), idx as u32);
            }
        }
        Self { vocab }
    }

    /// Returns the vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encodes `text` into `[CLS] ... [SEP]` token IDs truncated to `max_len`.
    #[must_use]
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let limit = max_len.max(2);
        let mut ids = Vec::with_capacity(limit.min(128));
        ids.push(CLS_ID);
        let content_limit = limit - 1;

        for word in basic_tokenize(text) {
            if ids.len() >= content_limit {
                break;
            }
            self.wordpiece_into(&word, &mut ids, content_limit);
        }
        ids.push(SEP_ID);
        ids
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
                out.push(UNK_ID);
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
                    out.push(UNK_ID);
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
    fn tokenizes_bilingual_cjk_and_wordpiece() {
        let mut lines = vec!["[PAD]"; 200];
        lines[100] = "[UNK]";
        lines[101] = "[CLS]";
        lines[102] = "[SEP]";
        lines[103] = "中";
        lines[104] = "文";
        lines[105] = "rust";
        lines[106] = "wa";
        lines[107] = "##sm";
        let tok = WordPieceTokenizer::from_vocab_str(&lines.join("\n"));
        let ids = tok.encode("中文 Rust WASM!", 16);
        assert_eq!(ids, vec![101, 103, 104, 105, 106, 107, 100, 102]);
    }
}
