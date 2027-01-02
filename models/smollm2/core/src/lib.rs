//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `HuggingFaceTB/SmolLM2-135M-Instruct` (30-layer Llama GQA causal instruction LLM
//! with RoPE, RMSNorm, SwiGLU, KV-Cache, Group-64 Q4 4-row packed SDOT, and ChatML
//! multi-turn streaming generation) built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{DEFAULT_SYSTEM_PROMPT, SmolLm2Engine};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::SmolLm2Engine;

    /// WebAssembly handle for `HuggingFaceTB/SmolLM2-135M-Instruct` Llama GQA chat LLM.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmSmolLm2 {
        inner: SmolLm2Engine,
    }

    #[wasm_bindgen]
    impl WasmSmolLm2 {
        /// Instantiates a SmolLM2-135M-Instruct engine from an `SLLM` v1 `.sllm` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner = SmolLm2Engine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Vocabulary size (`49152`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        /// Maximum sequence length (`8192`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn max_pos(&self) -> usize {
            self.inner.max_position_embeddings()
        }

        /// ChatML `<|im_start|>` BOS token ID (`1`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn bos_token_id(&self) -> u32 {
            self.inner.bos_token_id()
        }

        /// ChatML `<|im_end|>` EOS token ID (`2`).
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

        /// Clears the KV-cache to start a fresh chat conversation.
        #[wasm_bindgen]
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// Resets the KV-cache, formats a ChatML system+user turn, and batch-prefills all
        /// prefix tokens up to the last token. Call `generate_next_token` in a loop to stream.
        #[wasm_bindgen]
        #[must_use]
        pub fn chat_start(&mut self, system: &str, user: &str) -> Vec<u32> {
            self.inner.chat_start(system, user)
        }

        /// Appends a follow-up user turn onto the active ChatML KV-cache conversation and
        /// prefills its prefix tokens. Call `generate_next_token` to stream the reply.
        #[wasm_bindgen]
        #[must_use]
        pub fn chat_continue(&mut self, user: &str) -> Vec<u32> {
            self.inner.chat_continue(user)
        }

        /// Resets the KV-cache, encodes raw/ChatML `prompt`, and batch-prefills `ids[..len - 1]`.
        #[wasm_bindgen]
        #[must_use]
        pub fn prefill(&mut self, prompt: &str) -> Vec<u32> {
            self.inner.prefill(prompt)
        }

        /// Prefills `prompt` and immediately samples the first next token ID.
        #[wasm_bindgen]
        #[must_use]
        pub fn prefill_and_sample(
            &mut self,
            prompt: &str,
            temp: f32,
            top_k: usize,
            top_p: f32,
            u01: f32,
        ) -> u32 {
            self.inner
                .prefill_and_sample(prompt, temp, top_k, top_p, u01)
        }

        /// Advances the KV-cache by the pending token from `chat_start`/`chat_continue`/`prefill`
        /// (or the previous generated token) and samples the next token ID.
        #[wasm_bindgen]
        #[must_use]
        pub fn generate_next_token(
            &mut self,
            temp: f32,
            top_k: usize,
            top_p: f32,
            u01: f32,
        ) -> u32 {
            self.inner.generate_next_token(temp, top_k, top_p, u01)
        }

        /// Explicitly advances the KV-cache by `token_id` and samples the next token ID.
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

        /// Runs a complete single-turn ChatML instruction prompt and returns the assistant reply.
        #[wasm_bindgen]
        #[must_use]
        #[allow(clippy::too_many_arguments)]
        pub fn chat(
            &mut self,
            system: &str,
            user: &str,
            max_new_tokens: usize,
            temp: f32,
            top_k: usize,
            top_p: f32,
            seed: u32,
        ) -> String {
            self.inner.chat(
                system,
                user,
                max_new_tokens,
                temp,
                top_k,
                top_p,
                u64::from(seed),
            )
        }

        /// Runs raw prompt prefill + autoregressive Top-K/Top-P generation and returns the
        /// generated continuation.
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

    /// Chunked streaming loader for `WasmSmolLm2` that avoids single-call JS->WASM full-model
    /// copies and `Vec` reallocation spikes for large `.sllm` checkpoints.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmSmolLm2Loader {
        buf: tensa_zoo_rt::wasm::ChunkedModelBuffer,
    }

    #[wasm_bindgen]
    impl WasmSmolLm2Loader {
        /// Creates a loader pre-reserved to receive exactly `total_bytes` of `.sllm` data.
        #[wasm_bindgen(constructor)]
        #[must_use]
        pub fn new(total_bytes: usize) -> Self {
            Self {
                buf: tensa_zoo_rt::wasm::ChunkedModelBuffer::with_capacity(total_bytes),
            }
        }

        /// Number of bytes received so far.
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn received_bytes(&self) -> usize {
            self.buf.received_bytes()
        }

        /// Total number of bytes declared at construction time.
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn total_bytes(&self) -> usize {
            self.buf.total_bytes()
        }

        /// Appends a chunk of `.sllm` bytes and returns the cumulative byte count received.
        #[wasm_bindgen]
        pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<usize, JsValue> {
            self.buf
                .push_chunk(chunk)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Alias for [`push_chunk`](Self::push_chunk) matching the streaming loader interface.
        #[wasm_bindgen]
        pub fn append_chunk(&mut self, chunk: &[u8]) -> Result<usize, JsValue> {
            self.push_chunk(chunk)
        }

        /// Finalizes the stream, parses the `.sllm` checkpoint into a [`WasmSmolLm2`] instance,
        /// and immediately drops the staging byte buffer.
        #[wasm_bindgen]
        pub fn build(self) -> Result<WasmSmolLm2, JsValue> {
            let bytes = self.buf.finish().map_err(tensa_zoo_rt::wasm::to_js_err)?;
            let inner = SmolLm2Engine::from_bytes(&bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            drop(bytes);
            Ok(WasmSmolLm2 { inner })
        }

        /// Alias for [`build`](Self::build) matching the streaming loader interface.
        #[wasm_bindgen]
        pub fn finish(self) -> Result<WasmSmolLm2, JsValue> {
            self.build()
        }
    }
}
