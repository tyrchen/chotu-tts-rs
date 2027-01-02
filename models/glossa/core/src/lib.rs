//! **Glossa Core** — Zero-dependency pure-Rust neural machine translation engine
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero `libm`, `< 100 KB` `wasm32+simd128`).
//!
//! Implements the Glossa architecture (`clade:RFC-168`, `clade:DES-568`):
//! - Dual-channel glossary anchoring (`anchor`) + two-pass document state machine
//! - `.glx` v1 deterministic bilingual lexicon & static lexical shortlist (`lexicon`)
//! - 16K morphology-aware bilingual tokenizer with 0% OOV byte fallback (`tokenizer`)
//! - `.glm` v1 compact binary weights with per-row symmetric INT8 parity (`weights`)
//! - Looped Deep Encoder + Shallow Pointer-SSRU Decoder + Factorized Shortlist Softmax (`engine`)

#![forbid(unsafe_code)]

extern crate alloc;

pub mod anchor;
pub mod engine;
pub mod lexicon;
pub mod markdown;
pub mod simd;
pub mod tokenizer;
pub mod weights;

pub use anchor::{AnchoredClause, DocSymTable, DocumentAnalyzer, SlotTable, anchor_clause};
pub use engine::{DecodeMode, DecodeScratch, EncodeScratch, EncodedClause, GlossaEngine};
pub use lexicon::{GlossaLexicon, LexiconEntry, LexiconError, UserGlossary};
pub use markdown::{DocumentUnit, InlineShield, ShieldEntry, ShieldKind};
pub use tokenizer::{GlossaTokenizer, PlaceholderKind, special};
#[cfg(not(target_arch = "wasm32"))]
pub use weights::GlossaWeights;
pub use weights::{
    AblationPreset, Direction, ModelConfig, PackedGlossaWeights, Q4QuantMode, WeightMatrix,
    WeightsError,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use alloc::string::String;
    use wasm_bindgen::prelude::*;

    use crate::{
        DecodeMode, DocumentAnalyzer, GlossaEngine, GlossaLexicon, GlossaTokenizer,
        PackedGlossaWeights, UserGlossary,
    };

    /// Browser WASM wrapper exposing zero-backend Glossa translation.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmGlossa {
        engine: GlossaEngine,
        user_glossary: UserGlossary,
    }

    #[wasm_bindgen]
    impl WasmGlossa {
        /// Instantiates a Glossa translator from raw `.glm` weights, `.glx` lexicon bytes,
        /// and `vocab_16k.json` text (keeps INT8 `.glm` matrices resident as compact `i8` + scales).
        #[wasm_bindgen(constructor)]
        pub fn new(glm_bytes: &[u8], glx_bytes: &[u8], vocab_json: &str) -> Result<Self, JsValue> {
            let weights = PackedGlossaWeights::from_glm_bytes(glm_bytes)
                .map_err(|e| JsValue::from_str(weights_err_str(&e)))?;
            let lexicon = GlossaLexicon::from_bytes(glx_bytes)
                .map_err(|e| JsValue::from_str(lexicon_err_str(&e)))?;
            let tokenizer = GlossaTokenizer::from_vocab_json(vocab_json, weights.config.vocab_size)
                .map_err(JsValue::from_str)?;
            Ok(Self {
                engine: GlossaEngine::from_packed(weights, tokenizer, lexicon),
                user_glossary: UserGlossary::new(),
            })
        }

        /// Returns runtime SIMD/Relaxed-SIMD capabilities JSON via `tensa_zoo_rt::wasm`.
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Returns the heap bytes occupied by the loaded model weights (compact INT8 or FP32).
        #[must_use]
        pub fn weight_memory_bytes(&self) -> usize {
            self.engine.weight_memory_bytes()
        }

        /// Registers or overrides a hot-swappable runtime glossary term (`source -> target`).
        pub fn set_term(&mut self, source: &str, target: &str) {
            self.user_glossary
                .insert(source, target, crate::lexicon::domain::GENERAL);
        }

        /// Clears all runtime hot-swappable user glossary overrides.
        pub fn clear_terms(&mut self) {
            self.user_glossary = UserGlossary::new();
        }

        /// Returns the loaded vocabulary size (including special and byte-fallback tokens).
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.engine.tokenizer().vocab_size()
        }

        /// Returns the number of entries in the loaded `.glx` base lexicon.
        #[must_use]
        pub fn lexicon_entries(&self) -> usize {
            self.engine.lexicon().len()
        }

        /// Returns `true` if this WASM binary was compiled with `simd128` acceleration enabled.
        #[must_use]
        pub fn is_simd_enabled() -> bool {
            crate::simd::is_wasm_simd_enabled()
        }

        /// Returns the number of tokenizer pieces/tokens produced for `text` (for `tok/s` metrics).
        #[must_use]
        pub fn token_count(&self, text: &str) -> usize {
            self.engine.tokenizer().encode(text).len()
        }

        /// Runs Pass-1 `DocumentAnalyzer` and returns locked glossary terms as a JSON array of
        /// `{"source": "...", "target": "...", "origin": "user"|"lexicon"|"entity"}` objects.
        #[must_use]
        pub fn inspect_terms(&self, text: &str) -> String {
            let ug = if self.user_glossary.is_empty() {
                None
            } else {
                Some(&self.user_glossary)
            };
            let units = crate::markdown::parse_markdown_document(text);
            let raw_prose = crate::markdown::extract_prose_for_analysis(&units);
            let (shielded_prose, shield) = crate::markdown::shield_inline(&raw_prose);
            let tech_hint = crate::markdown::has_fenced_code_block(&units) || !shield.is_empty();
            let sym = DocumentAnalyzer::analyze_with_options(
                &shielded_prose,
                self.engine.lexicon(),
                ug,
                self.engine.tokenizer().is_unigram(),
                tech_hint,
            );
            let mut out = String::from("[");
            for (idx, (source, target)) in sym.locked_terms.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let origin = if ug.is_some_and(|u| u.get(source).is_some()) {
                    "user"
                } else if self.engine.lexicon().get(source).is_some() {
                    "lexicon"
                } else {
                    "entity"
                };
                out.push_str("{\"source\":\"");
                push_json_escaped(&mut out, source);
                out.push_str("\",\"target\":\"");
                push_json_escaped(&mut out, target);
                out.push_str("\",\"origin\":\"");
                out.push_str(origin);
                out.push_str("\"}");
            }
            out.push(']');
            out
        }

        /// Translates a full paragraph/document using Pass-1 term locking + Pass-2 sliding window.
        /// Automatically enables unseen English proper-noun verbatim locking (`<T>Gemini<G>Gemini</T>`)
        /// when running with a V3 Unigram vocabulary.
        #[must_use]
        pub fn translate(&self, text: &str) -> String {
            self.translate_with_mode(text, "greedy", false)
        }

        /// Translates a full paragraph/document with explicit `mode` (`"greedy"`, `"beam2"`, or
        /// `"auto"`) and optional `<PREV>` sliding-window context.
        #[must_use]
        pub fn translate_with_mode(
            &self,
            text: &str,
            mode: &str,
            use_prev_context: bool,
        ) -> String {
            let ug = if self.user_glossary.is_empty() {
                None
            } else {
                Some(&self.user_glossary)
            };
            let is_uni = self.engine.tokenizer().is_unigram();
            let max_active = if is_uni {
                3200
            } else {
                crate::engine::DEFAULT_MAX_ACTIVE_VOCAB
            };
            let decode_mode = match mode {
                "beam2" => DecodeMode::Beam2,
                "auto" => DecodeMode::Auto,
                _ => DecodeMode::Greedy,
            };
            self.engine.translate_document_with_mode(
                text,
                ug,
                max_active,
                is_uni,
                decode_mode,
                use_prev_context,
            )
        }
    }

    fn weights_err_str(e: &crate::WeightsError) -> &'static str {
        match e {
            crate::WeightsError::Truncated => "glm buffer truncated",
            crate::WeightsError::BadMagic => "invalid glm magic header",
            crate::WeightsError::UnsupportedVersion(_) => "unsupported glm version",
            crate::WeightsError::InvalidHeader(msg) => msg,
            crate::WeightsError::ChecksumMismatch => "glm payload crc32 mismatch",
            crate::WeightsError::ShapeMismatch(_) => "glm shape mismatch",
        }
    }

    fn lexicon_err_str(e: &crate::LexiconError) -> &'static str {
        match e {
            crate::LexiconError::Truncated => "glx buffer truncated",
            crate::LexiconError::BadMagic => "invalid glx magic header",
            crate::LexiconError::UnsupportedVersion(_) => "unsupported glx version",
            crate::LexiconError::InvalidUtf8 => "invalid utf-8 inside glx entry",
            crate::LexiconError::CorruptedLayout => "corrupted glx section offsets",
        }
    }

    fn push_json_escaped(out: &mut String, s: &str) {
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let b = c as u8;
                    const HEX: &[u8; 16] = b"0123456789abcdef";
                    out.push_str("\\u00");
                    out.push(HEX[(b >> 4) as usize] as char);
                    out.push(HEX[(b & 0x0f) as usize] as char);
                }
                c => out.push(c),
            }
        }
    }
}
