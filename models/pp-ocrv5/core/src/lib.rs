//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` PP-OCRv5 Mobile
//! bilingual (Chinese + English + Digits) text detection & recognition engine built on
//! `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

mod backbone;
pub mod det;
pub mod engine;
pub mod rec;

pub use det::{TextBox, extract_boxes_from_prob_map};
pub use engine::{
    OcrLine, OcrPrecision, PpOcrEngine, boxes_to_json, lines_to_json, single_line_to_json,
};
pub use rec::REC_INPUT_HEIGHT;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{PpOcrEngine, lines_to_json, single_line_to_json};

    /// WebAssembly handle for PP-OCRv5 Mobile end-to-end text detection & recognition.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmPpOcr {
        inner: PpOcrEngine,
    }

    #[wasm_bindgen]
    impl WasmPpOcr {
        /// Instantiates a PP-OCRv5 Mobile engine from a packed `.pocr` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(pocr_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                PpOcrEngine::from_bytes(pocr_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Returns the CTC vocabulary size (including index 0 = `blank`).
        #[wasm_bindgen]
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        /// Runs text detection only on an RGBA `u8` buffer (`width × height × 4`).
        ///
        /// Returns a JSON array of `{ x1, y1, x2, y2, score }` boxes sorted in reading order.
        #[wasm_bindgen]
        pub fn detect_rgba(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
        ) -> Result<String, JsValue> {
            let boxes = self
                .inner
                .detect_rgba(rgba, width, height)
                .map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(crate::engine::boxes_to_json(&boxes))
        }

        /// Runs end-to-end text detection + recognition on an RGBA `u8` buffer
        /// (`width × height × 4`).
        ///
        /// Returns a JSON array of `{ x1, y1, x2, y2, text, confidence }` objects sorted in
        /// natural reading order.
        #[wasm_bindgen]
        pub fn recognize_rgba(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
        ) -> Result<String, JsValue> {
            let lines = self
                .inner
                .recognize_rgba(rgba, width, height)
                .map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(lines_to_json(&lines))
        }

        /// Runs text recognition directly on a single cropped text-line RGBA `u8` buffer.
        ///
        /// Returns a JSON object `{ text, confidence }`.
        #[wasm_bindgen]
        pub fn recognize_line_rgba(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
        ) -> Result<String, JsValue> {
            let (text, confidence) = self
                .inner
                .recognize_line_rgba(rgba, width, height)
                .map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(single_line_to_json(&text, confidence))
        }
    }
}
