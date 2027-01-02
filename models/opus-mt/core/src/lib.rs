//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `Helsinki-NLP/opus-mt-en-zh` (6+6 MarianMT Post-LN encoder-decoder translator with
//! pure-Rust Viterbi Unigram SentencePiece tokenizer, precomputed cross-attention KV-cache,
//! Group-64 Q4 4-row packed SDOT decoder, and greedy/beam search decoding) built on
//! `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{OpusMtEngine, TranslationOutput};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::OpusMtEngine;

    /// WebAssembly handle for `Helsinki-NLP/opus-mt-en-zh` MarianMT English-to-Chinese translator.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmOpusMt {
        inner: OpusMtEngine,
    }

    #[wasm_bindgen]
    impl WasmOpusMt {
        /// Instantiates an OPUS-MT EN->ZH engine from an `OMT1` v1 `.omt` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner = OpusMtEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Shared vocabulary size (`65001`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        /// Maximum sequence length (`512`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn max_pos(&self) -> usize {
            self.inner.max_position_embeddings()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Encodes English source text into MarianMT SentencePiece token IDs (including `</s>`).
        #[wasm_bindgen]
        #[must_use]
        pub fn encode_source(&self, text: &str) -> Vec<u32> {
            self.inner.encode_source(text)
        }

        /// Translates English `text` into Simplified Chinese using default settings
        /// (`max_new_tokens = 128`, greedy decoding).
        #[wasm_bindgen]
        #[must_use]
        pub fn translate(&self, text: &str) -> String {
            self.inner.translate(text)
        }

        /// Translates English `text` into Chinese with configurable `max_new_tokens` and
        /// `num_beams` (`1` = fast greedy, `2..=4` = beam search).
        #[wasm_bindgen]
        #[must_use]
        pub fn translate_with_options(
            &self,
            text: &str,
            max_new_tokens: usize,
            num_beams: usize,
        ) -> String {
            self.inner
                .translate_with_options(text, max_new_tokens, num_beams)
                .text
        }

        /// Translates English `text` and returns a compact JSON object
        /// `{"text":...,"sourceTokens":...,"targetTokens":...}`.
        #[wasm_bindgen]
        #[must_use]
        pub fn translate_with_stats(
            &self,
            text: &str,
            max_new_tokens: usize,
            num_beams: usize,
        ) -> String {
            self.inner
                .translate_with_stats_json(text, max_new_tokens, num_beams)
        }
    }

    /// Chunked streaming loader for `WasmOpusMt` that avoids single-call JS->WASM full-model
    /// copies and `Vec` reallocation spikes for large `.omt` checkpoints.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmOpusMtLoader {
        buf: tensa_zoo_rt::wasm::ChunkedModelBuffer,
    }

    #[wasm_bindgen]
    impl WasmOpusMtLoader {
        /// Creates a loader pre-reserved to receive exactly `total_bytes` of `.omt` data.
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

        /// Appends a chunk of `.omt` bytes and returns the cumulative byte count received.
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

        /// Finalizes the stream, parses the `.omt` checkpoint into a [`WasmOpusMt`] instance,
        /// and immediately drops the staging byte buffer.
        #[wasm_bindgen]
        pub fn build(self) -> Result<WasmOpusMt, JsValue> {
            let bytes = self.buf.finish().map_err(tensa_zoo_rt::wasm::to_js_err)?;
            let inner = OpusMtEngine::from_bytes(&bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            drop(bytes);
            Ok(WasmOpusMt { inner })
        }

        /// Alias for [`build`](Self::build) matching the streaming loader interface.
        #[wasm_bindgen]
        pub fn finish(self) -> Result<WasmOpusMt, JsValue> {
            self.build()
        }
    }
}
