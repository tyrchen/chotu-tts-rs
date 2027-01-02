//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `roneneldan/TinyStories-33M` (4-layer GPT-Neo Causal LM with KV-Cache, alternating
//! global/local `window = 256` attention, Group-64 Q4 SDOT, and streaming Top-K/Top-P
//! generation) built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::TinyStoriesEngine;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::TinyStoriesEngine;

    /// WebAssembly handle for `roneneldan/TinyStories-33M` GPT-Neo causal language model.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmTinyStories {
        inner: TinyStoriesEngine,
    }

    #[wasm_bindgen]
    impl WasmTinyStories {
        /// Instantiates a TinyStories-33M engine from a `TLLM` v1 `.tllm` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                TinyStoriesEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Vocabulary size (`50257`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        /// Maximum sequence length (`2048`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn max_pos(&self) -> usize {
            self.inner.max_position_embeddings()
        }

        /// End-of-sequence token ID (`50256`, `<|endoftext|>`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn eos_token_id(&self) -> u32 {
            self.inner.eos_token_id()
        }

        /// Current number of tokens cached in the KV-cache.
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn cached_len(&self) -> usize {
            self.inner.cached_len()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Clears the KV-cache to start a fresh story generation session.
        #[wasm_bindgen]
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// Resets the KV-cache, tokenizes `prompt`, and batch-prefills `ids[..len - 1]`.
        /// Returns the encoded prompt token IDs.
        #[wasm_bindgen]
        #[must_use]
        pub fn prefill(&mut self, prompt: &str) -> Vec<u32> {
            self.inner.prefill(prompt)
        }

        /// Advances the KV-cache by one token (`token_id`) and samples the next token ID
        /// using Top-K / Top-P nucleus sampling (`u01` in `[0, 1)`).
        #[wasm_bindgen]
        #[must_use]
        pub fn step_token(
            &mut self,
            token_id: u32,
            temp: f32,
            top_k: usize,
            top_p: f32,
            u01: f32,
        ) -> u32 {
            self.inner.step_token(token_id, temp, top_k, top_p, u01)
        }

        /// Decodes a single token ID into its UTF-8 string piece.
        #[wasm_bindgen]
        #[must_use]
        pub fn decode_token(&self, id: u32) -> String {
            self.inner.decode_token(id)
        }

        /// Decodes a sequence of token IDs into UTF-8 text.
        #[wasm_bindgen]
        #[must_use]
        pub fn decode_ids(&self, ids: &[u32]) -> String {
            self.inner.decode_ids(ids)
        }

        /// Runs complete prompt prefill + autoregressive Top-K/Top-P generation and returns
        /// the decoded text (prompt + continuation).
        #[wasm_bindgen]
        #[must_use]
        pub fn generate(
            &mut self,
            prompt: &str,
            max_new_tokens: usize,
            temp: f32,
            top_k: usize,
            top_p: f32,
            seed: u32,
        ) -> String {
            self.inner
                .generate(prompt, max_new_tokens, temp, top_k, top_p, u64::from(seed))
        }
    }
}
