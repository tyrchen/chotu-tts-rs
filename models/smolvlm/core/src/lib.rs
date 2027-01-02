//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `HuggingFaceTB/SmolVLM-256M-Instruct` (`Idefics3ForConditionalGeneration`) edge VQA
//! vision-language engine (12-layer SigLIP-512 ViT + 4×4 Pixel-Shuffle connector +
//! 30-layer Llama-GQA causal decoder with Q4 Group-64 4-row packed SDOT) built on
//! `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::SmolVlmEngine;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::SmolVlmEngine;

    /// WebAssembly handle for `HuggingFaceTB/SmolVLM-256M-Instruct` multimodal VQA engine.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmSmolVlm {
        inner: SmolVlmEngine,
    }

    #[wasm_bindgen]
    impl WasmSmolVlm {
        /// Instantiates a SmolVLM-256M-Instruct engine from an `SVLM` v1 `.svlm` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner = SmolVlmEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Vocabulary size (`49280`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        /// Maximum text context length (`8192`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn max_pos(&self) -> usize {
            self.inner.max_position_embeddings()
        }

        /// Square vision input resolution (`512`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn image_size(&self) -> usize {
            self.inner.image_size()
        }

        /// Number of projected visual tokens per global image (`64`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn visual_tokens(&self) -> usize {
            self.inner.visual_token_count()
        }

        /// Text hidden dimensionality (`576`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn text_hidden(&self) -> usize {
            self.inner.text_hidden()
        }

        /// `<|im_start|>` BOS token ID (`1`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn bos_token_id(&self) -> u32 {
            self.inner.bos_token_id()
        }

        /// `<end_of_utterance>` primary EOS token ID (`49279`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn eos_token_id(&self) -> u32 {
            self.inner.eos_token_id()
        }

        /// `<image>` visual placeholder token ID (`49190`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn image_token_id(&self) -> u32 {
            self.inner.image_token_id()
        }

        /// Current number of tokens cached in the text KV-cache.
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

        /// Returns `true` if `token_id` is a generation stop token.
        #[wasm_bindgen]
        #[must_use]
        pub fn is_stop_token(&self, token_id: u32) -> bool {
            self.inner.is_stop_token(token_id)
        }

        /// Clears the KV-cache to start a fresh VQA conversation.
        #[wasm_bindgen]
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// Encodes an RGBA8 image into `[64 * 576]` projected visual token embeddings.
        #[wasm_bindgen]
        pub fn encode_image_rgba(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
        ) -> Result<Vec<f32>, JsValue> {
            self.inner
                .encode_image_rgba(rgba, width, height)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Resets KV-cache, encodes an RGBA8 image, and prefills the multimodal VQA prompt.
        /// Call `generate_next_token` in a loop to stream the answer.
        #[wasm_bindgen]
        pub fn prefill_with_image(
            &mut self,
            rgba: &[u8],
            width: usize,
            height: usize,
            question: &str,
        ) -> Result<Vec<u32>, JsValue> {
            self.inner
                .prefill_with_image(rgba, width, height, question)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Resets KV-cache and prefills a VQA prompt reusing cached `[64 * 576]` visual tokens.
        #[wasm_bindgen]
        pub fn prefill_with_visual_tokens(
            &mut self,
            visual_tokens: &[f32],
            question: &str,
        ) -> Result<Vec<u32>, JsValue> {
            self.inner
                .prefill_with_visual_tokens(visual_tokens, question)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Appends a follow-up question onto the active VQA KV-cache conversation.
        #[wasm_bindgen]
        #[must_use]
        pub fn ask_followup(&mut self, question: &str) -> Vec<u32> {
            self.inner.ask_followup(question)
        }

        /// Advances the KV-cache by the pending token and samples the next token ID.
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

        /// Runs complete end-to-end VQA on an RGBA8 image and returns the decoded answer.
        #[wasm_bindgen]
        #[allow(clippy::too_many_arguments)]
        pub fn ask_image(
            &mut self,
            rgba: &[u8],
            width: usize,
            height: usize,
            question: &str,
            max_tokens: usize,
            temp: f32,
            top_k: usize,
            top_p: f32,
            seed: u32,
        ) -> Result<String, JsValue> {
            self.inner
                .ask_image_with_sampling(
                    rgba,
                    width,
                    height,
                    question,
                    max_tokens,
                    temp,
                    top_k,
                    top_p,
                    u64::from(seed),
                )
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }
    }

    /// Chunked streaming loader for `WasmSmolVlm` backed by `ChunkedModelBuffer` so the
    /// ~134 MiB `.svlm` checkpoint streams in 4 MiB chunks with zero peak memory spike.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmSmolVlmLoader {
        buf: tensa_zoo_rt::wasm::ChunkedModelBuffer,
    }

    #[wasm_bindgen]
    impl WasmSmolVlmLoader {
        /// Creates a loader pre-reserved to receive `total_bytes` of `.svlm` data.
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

        /// Appends a chunk of `.svlm` bytes and returns the cumulative byte count received.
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

        /// Finalizes the stream, parses the `.svlm` checkpoint into a [`WasmSmolVlm`] instance,
        /// and immediately drops the staging byte buffer.
        #[wasm_bindgen]
        pub fn build(self) -> Result<WasmSmolVlm, JsValue> {
            let bytes = self.buf.finish().map_err(tensa_zoo_rt::wasm::to_js_err)?;
            let inner = SmolVlmEngine::from_bytes(&bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            drop(bytes);
            Ok(WasmSmolVlm { inner })
        }

        /// Alias for [`build`](Self::build) matching the streaming loader interface.
        #[wasm_bindgen]
        pub fn finish(self) -> Result<WasmSmolVlm, JsValue> {
            self.build()
        }
    }
}
