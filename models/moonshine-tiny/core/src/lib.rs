//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `UsefulSensors/moonshine-tiny` (27.1M parameter English ASR: 3-layer Conv1d + GroupNorm
//! raw-waveform frontend, 6-layer interleaved partial-RoPE Transformer encoder, 6-layer causal +
//! cross-attention SwiGLU KV-cache decoder, tied Q4 Group-32 4-row packed SDOT LM head, and
//! SentencePiece byte-fallback detokenizer) built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{MoonshineEngine, TranscriptOutput};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::MoonshineEngine;

    /// WebAssembly handle for `UsefulSensors/moonshine-tiny` 27.1M English ASR engine.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmMoonshine {
        inner: MoonshineEngine,
    }

    #[wasm_bindgen]
    impl WasmMoonshine {
        /// Instantiates a Moonshine-Tiny ASR engine from an `MSHN` v1 `.mshn` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                MoonshineEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Expected input audio sample rate (`16000` Hz).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn sample_rate(&self) -> u32 {
            self.inner.sample_rate()
        }

        /// Decoder vocabulary size (`32768`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        /// Maximum decoder sequence length (`194`).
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

        /// Transcribes mono 16 kHz `f32` PCM (`[-1.0, 1.0]`) into English text using the
        /// duration-adaptive default token cap (`ceil(audio_sec * 6.5)`).
        #[wasm_bindgen]
        #[must_use]
        pub fn transcribe(&self, pcm_16khz: &[f32]) -> String {
            self.inner.transcribe_16khz(pcm_16khz, 0)
        }

        /// Transcribes mono 16 kHz `f32` PCM with an explicit maximum token budget
        /// (`0` selects the duration-adaptive default).
        #[wasm_bindgen]
        #[must_use]
        pub fn transcribe_with_max_tokens(&self, pcm_16khz: &[f32], max_tokens: usize) -> String {
            self.inner.transcribe_16khz(pcm_16khz, max_tokens)
        }

        /// Transcribes mono 16 kHz `f32` PCM and returns a compact JSON object
        /// `{"text":...,"tokenIds":[...],"tokenCount":...,"encoderFrames":...,"audioSec":...}`.
        #[wasm_bindgen]
        #[must_use]
        pub fn transcribe_json(&self, pcm_16khz: &[f32], max_tokens: usize) -> String {
            self.inner.transcribe_json(pcm_16khz, max_tokens)
        }
    }

    /// Chunked streaming loader for `WasmMoonshine` that avoids single-call JS->WASM full-model
    /// copies and `Vec` reallocation spikes for `.mshn` checkpoints.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmMoonshineLoader {
        buf: tensa_zoo_rt::wasm::ChunkedModelBuffer,
    }

    #[wasm_bindgen]
    impl WasmMoonshineLoader {
        /// Creates a loader pre-reserved to receive exactly `total_bytes` of `.mshn` data.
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

        /// Appends a chunk of `.mshn` bytes and returns the cumulative byte count received.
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

        /// Finalizes the stream, parses the `.mshn` checkpoint into a [`WasmMoonshine`]
        /// instance, and immediately drops the staging byte buffer.
        #[wasm_bindgen]
        pub fn build(self) -> Result<WasmMoonshine, JsValue> {
            let bytes = self.buf.finish().map_err(tensa_zoo_rt::wasm::to_js_err)?;
            let inner =
                MoonshineEngine::from_bytes(&bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            drop(bytes);
            Ok(WasmMoonshine { inner })
        }

        /// Alias for [`build`](Self::build) matching the streaming loader interface.
        #[wasm_bindgen]
        pub fn finish(self) -> Result<WasmMoonshine, JsValue> {
            self.build()
        }
    }
}
