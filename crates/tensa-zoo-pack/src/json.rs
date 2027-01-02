//! Strict, zero-dependency pure-Rust RFC 8259 JSON parser for Safetensors headers and manifests.

use std::collections::BTreeMap;

use crate::error::PackError;

const MAX_NESTING_DEPTH: usize = 128;

/// Owned JSON value tree.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` or `false`).
    Bool(bool),
    /// JSON number stored as IEEE-754 `f64` (exact for integers up to `2^53`).
    Number(f64),
    /// Decoded UTF-8 JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Sorted JSON object map.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Returns this value as an object map if it is [`JsonValue::Object`].
    #[must_use]
    pub const fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Returns this value as a slice if it is [`JsonValue::Array`].
    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Returns this value as a string slice if it is [`JsonValue::String`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Returns this value as `bool` if it is [`JsonValue::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns this value as `f64` if it is [`JsonValue::Number`].
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns this value as a non-negative integer `u64` when it is an exact integral number.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        let n = self.as_f64()?;
        if n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n <= (1u64 << 53) as f64 {
            Some(n as u64)
        } else {
            None
        }
    }

    /// Returns this value as `usize` when it is a non-negative integral number fitting in `usize`.
    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        usize::try_from(self.as_u64()?).ok()
    }

    /// Looks up a field in a [`JsonValue::Object`].
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }
}

/// Parses a UTF-8 JSON document strictly according to RFC 8259.
pub fn parse_json(input: &str) -> Result<JsonValue, PackError> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(PackError::Json(format!(
            "unexpected trailing byte at offset {}",
            parser.pos
        )));
    }
    Ok(val)
}

/// Serializes a string slice as a double-quoted, RFC 8259 escaped JSON string literal.
#[must_use]
pub fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8, PackError> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| PackError::Json(format!("unexpected EOF at offset {}", self.pos)))?;
        self.pos += 1;
        Ok(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), PackError> {
        let end = self.pos.saturating_add(expected.len());
        if self.bytes.get(self.pos..end) == Some(expected) {
            self.pos = end;
            Ok(())
        } else {
            Err(PackError::Json(format!(
                "unexpected token at offset {}",
                self.pos
            )))
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, PackError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| PackError::Json(format!("expected value at offset {}", self.pos)))?;
        match b {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(PackError::Json(format!(
                "unexpected byte 0x{b:02x} at offset {}",
                self.pos
            ))),
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, PackError> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return Err(PackError::Json(
                "maximum JSON nesting depth exceeded".into(),
            ));
        }
        let _ = self.next()?; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b']' => break,
                other => {
                    return Err(PackError::Json(format!(
                        "expected ',' or ']' in array, found 0x{other:02x} at offset {}",
                        self.pos - 1
                    )));
                }
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Array(items))
    }

    fn parse_object(&mut self) -> Result<JsonValue, PackError> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return Err(PackError::Json(
                "maximum JSON nesting depth exceeded".into(),
            ));
        }
        let _ = self.next()?; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(PackError::Json(format!(
                    "expected object string key at offset {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next()? != b':' {
                return Err(PackError::Json(format!(
                    "expected ':' after key at offset {}",
                    self.pos - 1
                )));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b'}' => break,
                other => {
                    return Err(PackError::Json(format!(
                        "expected ',' or '}}' in object, found 0x{other:02x} at offset {}",
                        self.pos - 1
                    )));
                }
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Object(map))
    }

    fn parse_string(&mut self) -> Result<String, PackError> {
        if self.next()? != b'"' {
            return Err(PackError::Json(format!(
                "expected '\"' at offset {}",
                self.pos - 1
            )));
        }
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                    .map_err(|_| PackError::Json("invalid UTF-8 inside string".into()))?;
                out.push_str(s);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                    .map_err(|_| PackError::Json("invalid UTF-8 inside string".into()))?;
                out.push_str(s);
                self.pos += 1;
                let esc = self.next()?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate must be followed by \uXXXX low surrogate.
                            self.expect_bytes(b"\\u")?;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(PackError::Json(
                                    "invalid UTF-16 low surrogate in \\u escape".into(),
                                ));
                            }
                            let cp = 0x1_0000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(cp).ok_or_else(|| {
                                PackError::Json("invalid surrogate code point".into())
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(PackError::Json(
                                "unpaired UTF-16 low surrogate in \\u escape".into(),
                            ));
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                PackError::Json("invalid unicode scalar in \\u escape".into())
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(PackError::Json(format!(
                            "invalid escape '\\{}' at offset {}",
                            char::from(other),
                            self.pos - 1
                        )));
                    }
                }
                chunk_start = self.pos;
                continue;
            }
            if b < 0x20 {
                return Err(PackError::Json(format!(
                    "unescaped control byte 0x{b:02x} at offset {}",
                    self.pos
                )));
            }
            self.pos += 1;
        }
        Err(PackError::Json("unterminated JSON string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16, PackError> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.next()?;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(PackError::Json(format!(
                        "invalid hex digit 0x{b:02x} in \\u escape"
                    )));
                }
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, PackError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(PackError::Json(format!("invalid number at offset {start}")));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(PackError::Json(format!(
                    "expected fractional digit at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(PackError::Json(format!(
                    "expected exponent digit at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| PackError::Json("invalid UTF-8 in number".into()))?;
        let n = slice
            .parse::<f64>()
            .map_err(|_| PackError::Json(format!("failed to parse number '{slice}'")))?;
        if !n.is_finite() {
            return Err(PackError::Json(format!("non-finite number '{slice}'")));
        }
        Ok(JsonValue::Number(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_objects_arrays_escapes_and_numbers() -> Result<(), PackError> {
        let src = r#"{
            "null": null,
            "bools": [true, false],
            "nums": [0, -42, 3.14159, 1.5e-3, -2E+4],
            "str": "hello \"world\"\n\t\\\/\u4e2d\u6587\uD83D\uDE80",
            "nested": { "a": [1, {"b": "ok"}] }
        }"#;
        let val = parse_json(src)?;
        assert_eq!(val.get("null"), Some(&JsonValue::Null));
        let bools = val
            .get("bools")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| PackError::Json("missing bools".into()))?;
        assert_eq!(bools, &[JsonValue::Bool(true), JsonValue::Bool(false)]);

        let s = val
            .get("str")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| PackError::Json("missing str".into()))?;
        assert_eq!(s, "hello \"world\"\n\t\\/中文🚀");

        let nums = val
            .get("nums")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| PackError::Json("missing nums".into()))?;
        assert_eq!(nums[0].as_u64(), Some(0));
        assert_eq!(nums[1].as_f64(), Some(-42.0));
        assert_eq!(nums[1].as_u64(), None);
        assert_eq!(nums[4].as_f64(), Some(-20000.0));
        Ok(())
    }

    #[test]
    fn rejects_malformed_json() {
        for bad in [
            "",
            "{",
            "[1,]",
            "{\"a\": 1,}",
            "01",
            "-",
            "1.",
            "1e",
            "\"unterminated",
            "\"bad\ncontrol\"",
            "{\"a\": 1} trailing",
            "\"\\uD800\"",
        ] {
            assert!(parse_json(bad).is_err(), "expected error for {bad:?}");
        }
    }
}
