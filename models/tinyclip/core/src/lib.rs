//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` vision-language zero-shot classification
//! and text-image retrieval engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{ClipActivation, ClipPrecision, TinyClipEngine};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::TinyClipEngine;

    /// WebAssembly handle for `TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` (512-dim joint image-text embeddings).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmTinyClip {
        inner: TinyClipEngine,
    }

    #[wasm_bindgen]
    impl WasmTinyClip {
        /// Instantiates a TinyCLIP engine from a `.tclip` (`TCLP` v1) binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner = TinyClipEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Output joint embedding dimension (`512`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn embedding_dim(&self) -> usize {
            self.inner.embedding_dim()
        }

        /// Vision encoder input square resolution (`224`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn image_size(&self) -> usize {
            self.inner.image_size()
        }

        /// Learned logit temperature `exp(logit_scale)` (`~50.0`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn logit_scale(&self) -> f32 {
            self.inner.logit_scale_exp()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Tokenizes UTF-8 text into CLIP BPE token IDs (`[SOT] ... [EOT]`).
        #[wasm_bindgen]
        #[must_use]
        pub fn tokenize(&self, text: &str) -> Vec<u32> {
            self.inner.tokenize(text)
        }

        /// Encodes an RGBA image buffer (`w * h * 4` bytes) into a 512-dim L2-normalized embedding.
        #[wasm_bindgen]
        pub fn encode_image_rgba(
            &self,
            rgba: &[u8],
            w: usize,
            h: usize,
        ) -> Result<Vec<f32>, JsValue> {
            self.inner
                .encode_image_rgba(rgba, w, h)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Encodes UTF-8 text into a 512-dim L2-normalized joint embedding.
        #[wasm_bindgen]
        #[must_use]
        pub fn encode_text(&self, text: &str) -> Vec<f32> {
            self.inner.encode_text(text)
        }

        /// Computes zero-shot classification softmax probabilities for newline-separated candidate labels.
        #[wasm_bindgen]
        pub fn zero_shot_classify_rgba(
            &self,
            rgba: &[u8],
            w: usize,
            h: usize,
            labels_newline_sep: &str,
        ) -> Result<Vec<f32>, JsValue> {
            self.inner
                .zero_shot_classify_rgba(rgba, w, h, labels_newline_sep)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Computes zero-shot classification softmax probabilities from a pre-computed image embedding.
        #[wasm_bindgen]
        #[must_use]
        pub fn zero_shot_from_embedding(
            &self,
            image_emb: &[f32],
            labels_newline_sep: &str,
        ) -> Vec<f32> {
            self.inner
                .zero_shot_from_embedding(image_emb, labels_newline_sep)
        }

        /// Computes cosine similarity between two L2-normalized embeddings.
        #[wasm_bindgen]
        #[must_use]
        pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
            TinyClipEngine::cosine_similarity(a, b)
        }
    }
}
