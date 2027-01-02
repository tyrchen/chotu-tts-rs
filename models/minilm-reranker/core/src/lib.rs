//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `cross-encoder/ms-marco-MiniLM-L-6-v2` semantic query-document reranker built on
//! `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{MiniLmPrecision, MiniLmRerankerEngine};
pub use tensa_zoo_rt::tokenizer::WordPieceTokenizer;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::MiniLmRerankerEngine;

    /// WebAssembly handle for `cross-encoder/ms-marco-MiniLM-L-6-v2` (6-layer BERT cross-encoder reranker).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmMiniLmReranker {
        inner: MiniLmRerankerEngine,
    }

    #[wasm_bindgen]
    impl WasmMiniLmReranker {
        /// Instantiates a MiniLM cross-encoder reranker from a `.rerank` (`RRK1` v1) binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                MiniLmRerankerEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Converts a raw relevance logit to a `(0, 1)` probability via logistic sigmoid.
        #[wasm_bindgen]
        #[must_use]
        pub fn sigmoid(logit: f32) -> f32 {
            MiniLmRerankerEngine::sigmoid(logit)
        }

        /// Tokenizes a `(query, doc)` pair into `[CLS] query [SEP] doc [SEP]` WordPiece IDs.
        #[wasm_bindgen]
        #[must_use]
        pub fn tokenize_pair(&self, query: &str, doc: &str, max_len: usize) -> Vec<u32> {
            self.inner.tokenize_pair(query, doc, max_len).0
        }

        /// Scores a single `(query, doc)` pair and returns the raw MS-MARCO relevance logit.
        #[wasm_bindgen]
        #[must_use]
        pub fn score(&self, query: &str, doc: &str, max_len: usize) -> f32 {
            self.inner.score(query, doc, max_len)
        }

        /// Scores a newline-separated list of candidate passages against `query`, returning
        /// raw relevance logits in input order.
        #[wasm_bindgen]
        #[must_use]
        pub fn rerank(&self, query: &str, docs_newline_sep: &str, max_len: usize) -> Vec<f32> {
            self.inner
                .rerank_newline_sep(query, docs_newline_sep, max_len)
        }
    }
}
