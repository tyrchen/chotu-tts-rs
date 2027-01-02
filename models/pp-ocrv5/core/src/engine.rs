//! End-to-end pure-Rust `#![forbid(unsafe_code)]` PP-OCRv5 Mobile engine (`POCR` v1 loader +
//! DBNet text detection + SVTR-CTC text recognition + dependency-free JSON serialization).

use core::fmt::Write as _;

use tensa_zoo_rt::BinaryReader;

use crate::det::{DbDetModel, TextBox};
use crate::rec::SvtrRecModel;

const MAGIC: &[u8; 4] = b"POCR";
const FORMAT_VERSION: u16 = 1;

/// Compact `.pocr` weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrPrecision {
    /// IEEE-754 FP16 weights.
    Fp16 = 1,
    /// Per-channel symmetric INT8 weights (`~5.70 MiB` total Det + Rec + 18,385-char dict).
    Int8 = 2,
}

/// A single recognized text line with pixel bounding box and CTC confidence.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    /// Left pixel coordinate (`>= 0`).
    pub x1: f32,
    /// Top pixel coordinate (`>= 0`).
    pub y1: f32,
    /// Right pixel coordinate (`<= width`).
    pub x2: f32,
    /// Bottom pixel coordinate (`<= height`).
    pub y2: f32,
    /// Recognized UTF-8 text (Chinese + English + Digits + Symbols).
    pub text: String,
    /// Average CTC peak probability in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// End-to-end PP-OCRv5 Mobile text detection and recognition engine.
#[derive(Debug, Clone)]
pub struct PpOcrEngine {
    precision: OcrPrecision,
    vocab: Vec<String>,
    det: DbDetModel,
    rec: SvtrRecModel,
}

impl PpOcrEngine {
    /// Loads a packed `POCR` v1 binary containing Det weights, Rec weights, and UTF-8 dictionary.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        let magic = r.take(4)?;
        if magic != MAGIC {
            return Err("pp-ocrv5: invalid POCR magic");
        }
        let version = r.u16()?;
        if version != FORMAT_VERSION {
            return Err("pp-ocrv5: unsupported POCR version");
        }
        let prec = match r.u16()? {
            1 => OcrPrecision::Fp16,
            2 => OcrPrecision::Int8,
            _ => return Err("pp-ocrv5: unsupported precision tag"),
        };
        let vocab_size = r.u32()? as usize;
        let _flags = r.u32()?;
        if vocab_size < 2 {
            return Err("pp-ocrv5: invalid vocabulary size");
        }

        // Read UTF-8 character dictionary (`u32 total_bytes` + `vocab_size` length-prefixed entries)
        let dict_byte_len = r.u32()? as usize;
        let dict_slice = r.take(dict_byte_len)?;
        let mut dr = BinaryReader::new(dict_slice);
        let mut vocab = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            let tok_len = usize::from(dr.u8()?);
            let tok_bytes = dr.take(tok_len)?;
            let tok = core::str::from_utf8(tok_bytes)
                .map_err(|_| "pp-ocrv5: invalid UTF-8 dictionary entry")?;
            vocab.push(tok.to_owned());
        }
        r.align4()?;

        let det = DbDetModel::from_reader(&mut r, prec)?;
        let rec = SvtrRecModel::from_reader(&mut r, prec, vocab_size)?;
        if r.remaining() != 0 {
            return Err("pp-ocrv5: trailing bytes after POCR payload");
        }

        Ok(Self {
            precision: prec,
            vocab,
            det,
            rec,
        })
    }

    /// Returns the weight precision of the loaded checkpoint.
    #[must_use]
    pub const fn precision(&self) -> OcrPrecision {
        self.precision
    }

    /// Returns the number of CTC vocabulary entries (including index 0 = `blank`).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Runs text detection only on an RGBA buffer and returns axis-aligned boxes in reading order.
    pub fn detect_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<TextBox>, &'static str> {
        self.det.detect_rgba(rgba, width, height)
    }

    /// Runs text recognition directly on a pre-cropped single text line RGBA buffer.
    pub fn recognize_line_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(String, f32), &'static str> {
        self.rec
            .recognize_line_rgba(rgba, width, height, &self.vocab)
    }

    /// Runs full end-to-end text detection + line recognition on an RGBA image buffer.
    pub fn recognize_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<OcrLine>, &'static str> {
        let boxes = self.det.detect_rgba(rgba, width, height)?;
        let mut results = Vec::with_capacity(boxes.len());
        for b in boxes {
            let x1 = b.x1.max(0.0) as usize;
            let y1 = b.y1.max(0.0) as usize;
            let x2 = (b.x2.ceil() as usize).min(width);
            let y2 = (b.y2.ceil() as usize).min(height);
            let (text, confidence) = self.rec.recognize_crop_from_rgba(
                rgba,
                width,
                height,
                x1,
                y1,
                x2,
                y2,
                &self.vocab,
            )?;
            if !text.is_empty() {
                results.push(OcrLine {
                    x1: b.x1,
                    y1: b.y1,
                    x2: b.x2,
                    y2: b.y2,
                    text,
                    confidence,
                });
            }
        }
        Ok(results)
    }
}

/// Reads a `rows × cols` matrix from `r` in FP16 or per-channel symmetric INT8 and dequantizes
/// into contiguous row-major `Vec<f32>`.
pub(crate) fn read_matrix(
    r: &mut BinaryReader<'_>,
    prec: OcrPrecision,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let total = rows
        .checked_mul(cols)
        .ok_or("pp-ocrv5: matrix size overflow")?;
    match prec {
        OcrPrecision::Fp16 => r.vec_f16_as_f32(total),
        OcrPrecision::Int8 => {
            let scales = r.vec_f32(rows)?;
            let raw = r.take(total)?;
            let mut out = Vec::with_capacity(total);
            for (row_idx, &sc) in scales.iter().enumerate() {
                let row = &raw[row_idx * cols..(row_idx + 1) * cols];
                for &q in row {
                    out.push(f32::from(q as i8) * sc);
                }
            }
            Ok(out)
        }
    }
}

/// Serializes detected text boxes to a JSON array without requiring `serde`.
#[must_use]
pub fn boxes_to_json(boxes: &[TextBox]) -> String {
    let mut out = String::with_capacity(boxes.len() * 48 + 2);
    out.push('[');
    for (idx, b) in boxes.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"x1\":{:.2},\"y1\":{:.2},\"x2\":{:.2},\"y2\":{:.2},\"score\":{:.4}}}",
            b.x1, b.y1, b.x2, b.y2, b.score
        );
    }
    out.push(']');
    out
}

/// Serializes OCR line results to a JSON array without requiring `serde`.
#[must_use]
pub fn lines_to_json(lines: &[OcrLine]) -> String {
    let mut out = String::with_capacity(lines.len() * 64 + 2);
    out.push('[');
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"x1\":{:.2},\"y1\":{:.2},\"x2\":{:.2},\"y2\":{:.2},\"text\":",
            line.x1, line.y1, line.x2, line.y2
        );
        push_json_string(&mut out, &line.text);
        let _ = write!(out, ",\"confidence\":{:.4}}}", line.confidence);
    }
    out.push(']');
    out
}

/// Serializes a single text-line recognition result to a JSON object without `serde`.
#[must_use]
pub fn single_line_to_json(text: &str, confidence: f32) -> String {
    let mut out = String::with_capacity(text.len() + 48);
    out.push_str("{\"text\":");
    push_json_string(&mut out, text);
    let _ = write!(out, ",\"confidence\":{:.4}}}", confidence);
    out
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::det::extract_boxes_from_prob_map;

    #[test]
    fn json_serialization_escapes_special_chars() {
        let lines = vec![OcrLine {
            x1: 10.0,
            y1: 20.0,
            x2: 200.0,
            y2: 50.0,
            text: "Hello \"端侧\" \\ 2027".to_owned(),
            confidence: 0.9512,
        }];
        let json = lines_to_json(&lines);
        assert!(json.contains("\"Hello \\\"端侧\\\" \\\\ 2027\""));
        assert!(json.contains("\"confidence\":0.9512"));
    }

    #[test]
    fn dbnet_connected_components_extracts_and_sorts_two_lines() {
        let w = 160;
        let h = 100;
        let mut prob = vec![0.0f32; w * h];
        // Line 2 (lower)
        for y in 65..80 {
            for x in 20..120 {
                prob[y * w + x] = 0.92;
            }
        }
        // Line 1 right column
        for y in 15..30 {
            for x in 90..145 {
                prob[y * w + x] = 0.88;
            }
        }
        // Line 1 left column
        for y in 16..31 {
            for x in 10..70 {
                prob[y * w + x] = 0.90;
            }
        }
        let boxes = extract_boxes_from_prob_map(&prob, h, w, 320, 200, 0.3, 0.55, 1.5);
        assert_eq!(boxes.len(), 3);
        // Reading order: Line 1 left, Line 1 right, Line 2
        assert!(boxes[0].x1 < boxes[1].x1);
        assert!(boxes[1].y1 < boxes[2].y1);
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(PpOcrEngine::from_bytes(b"NOPE0000").is_err());
    }

    #[test]
    fn loads_real_pocr_checkpoint() {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/pp_ocrv5_mobile_i8.pocr");
        let Ok(model_bytes) = std::fs::read(&model_path) else {
            return;
        };
        let engine = match PpOcrEngine::from_bytes(&model_bytes) {
            Ok(e) => e,
            Err(e) => panic!("failed to load pocr: {e}"),
        };
        assert_eq!(engine.vocab_size(), 18_385);
        assert_eq!(engine.precision(), OcrPrecision::Int8);
    }
}
