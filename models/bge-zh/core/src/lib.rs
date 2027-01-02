//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `BAAI/bge-small-zh-v1.5` semantic embedding engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;
pub mod tokenizer;

pub use engine::{BgePrecision, BgeZhEngine};
pub use tokenizer::WordPieceTokenizer;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::BgeZhEngine;

    /// WebAssembly handle for `BAAI/bge-small-zh-v1.5` (512-dim Chinese-English embeddings).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmBgeZh {
        inner: BgeZhEngine,
    }

    #[wasm_bindgen]
    impl WasmBgeZh {
        /// Instantiates a BGE-small-zh engine from a `.bge` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bge_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                BgeZhEngine::from_bytes(bge_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Output embedding dimension (`512`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn embedding_dim(&self) -> usize {
            self.inner.embedding_dim()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Tokenizes UTF-8 text into BERT WordPiece IDs (`[CLS] ... [SEP]`).
        #[wasm_bindgen]
        #[must_use]
        pub fn tokenize(&self, text: &str, max_len: usize) -> Vec<u32> {
            self.inner.tokenize(text, max_len)
        }

        /// Computes a 512-dim L2-normalized semantic embedding vector (`Float32Array`).
        #[wasm_bindgen]
        #[must_use]
        pub fn embed(&self, text: &str, max_len: usize) -> Vec<f32> {
            self.inner.embed(text, max_len)
        }

        /// Computes cosine similarity between two L2-normalized embeddings.
        #[wasm_bindgen]
        #[must_use]
        pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
            BgeZhEngine::cosine_similarity(a, b)
        }
    }
}
