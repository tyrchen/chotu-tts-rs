//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1` (Apache-2.0) privacy redaction and
//! 54-class PII named-entity recognition engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{OpenMedPiiEngine, OpenMedPiiPrecision, PiiSpan, RedactResult, RedactStyle};
pub use tensa_zoo_rt::tokenizer::{WordPieceToken, WordPieceTokenizer};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{OpenMedPiiEngine, RedactStyle};

    /// WebAssembly handle for `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1`
    /// (12-layer BERT token classifier for 54 PII entity classes).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmOpenMedPii {
        inner: OpenMedPiiEngine,
    }

    #[wasm_bindgen]
    impl WasmOpenMedPii {
        /// Instantiates an OpenMed-PII engine from a `.pii` (`PII1` v1) binary checkpoint.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                OpenMedPiiEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Detects PII entity spans in `text` with score `>= min_score` and returns a JSON array.
        #[wasm_bindgen]
        #[must_use]
        pub fn detect_json(&self, text: &str, min_score: f32) -> String {
            self.inner.detect_json(text, min_score)
        }

        /// Redacts detected PII entity spans in `text` and returns `{redacted, spans}` JSON.
        ///
        /// `mask_style` accepts `"label"` / `"label_tag"` (default, e.g. `[EMAIL]`) or
        /// `"asterisks"` / `"mask"` (`***`).
        #[wasm_bindgen]
        #[must_use]
        pub fn redact_json(&self, text: &str, min_score: f32, mask_style: &str) -> String {
            let style = RedactStyle::parse(mask_style);
            self.inner.redact_json(text, min_score, style)
        }

        /// Returns the sorted unique PII entity class names as a JSON string array.
        #[wasm_bindgen]
        #[must_use]
        pub fn labels_json(&self) -> String {
            self.inner.labels_json()
        }

        /// Returns transformer layer count (`12` for `OpenMed-PII-ClinicalE5-Small-33M-v1`).
        #[wasm_bindgen]
        #[must_use]
        pub fn num_layers(&self) -> usize {
            self.inner.num_layers()
        }

        /// Returns hidden dimensionality (`384` for `OpenMed-PII-ClinicalE5-Small-33M-v1`).
        #[wasm_bindgen]
        #[must_use]
        pub fn hidden_size(&self) -> usize {
            self.inner.hidden_size()
        }
    }
}
