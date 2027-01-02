//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `jhu-clsp/ettin-encoder-17m` (7-layer ModernBERT with dual-theta RoPE, alternating
//! global/local `window = 128` attention, GeGLU FFN, Masked-LM fill-mask, and mean-pooled
//! 256-dim sentence embeddings) built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{EttinEngine, MaskPrediction};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::EttinEngine;

    /// WebAssembly handle for `jhu-clsp/ettin-encoder-17m` (7-layer ModernBERT encoder).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmEttin {
        inner: EttinEngine,
    }

    #[wasm_bindgen]
    impl WasmEttin {
        /// Instantiates an Ettin-Encoder-17M engine from an `ETIN` v1 `.ettin` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner = EttinEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Output hidden / embedding dimension (`256`).
        #[wasm_bindgen]
        #[must_use]
        pub fn hidden_size(&self) -> usize {
            self.inner.hidden_size()
        }

        /// Vocabulary size (`50368`).
        #[wasm_bindgen]
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        /// Number of ModernBERT encoder layers (`7`).
        #[wasm_bindgen]
        #[must_use]
        pub fn num_layers(&self) -> usize {
            self.inner.num_layers()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Tokenizes UTF-8 text into ModernBERT Byte-BPE IDs (`[CLS] ... [SEP]`).
        #[wasm_bindgen]
        #[must_use]
        pub fn tokenize(&self, text: &str, max_len: usize) -> Vec<u32> {
            self.inner.tokenize(text, max_len)
        }

        /// Runs Masked-LM fill-mask on the first `[MASK]` token and returns a JSON array
        /// of `{"token":...,"score":...,"filled":...}` objects.
        #[wasm_bindgen]
        #[must_use]
        pub fn fill_mask(&self, text_with_mask: &str, top_k: usize) -> String {
            self.inner.fill_mask_json(text_with_mask, top_k)
        }

        /// Computes a mean-pooled L2-normalized 256-dim sentence embedding (`Float32Array`).
        #[wasm_bindgen]
        #[must_use]
        pub fn embed(&self, text: &str, max_len: usize) -> Vec<f32> {
            self.inner.embed(text, max_len)
        }

        /// Computes cosine similarity between two L2-normalized embeddings.
        #[wasm_bindgen]
        #[must_use]
        pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
            EttinEngine::cosine_similarity(a, b)
        }
    }
}
