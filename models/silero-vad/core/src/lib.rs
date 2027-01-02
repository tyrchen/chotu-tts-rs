//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` streaming
//! Silero VAD v5 engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{
    CHUNK_SAMPLES, CONTEXT_SAMPLES, SAMPLE_RATE, SileroVadEngine, SileroVadWeights, SpeechSegment,
    WeightPrecision, collect_segments,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{CHUNK_SAMPLES, SAMPLE_RATE, SileroVadEngine};

    /// WebAssembly handle for streaming Silero VAD v5 (16 kHz, 32 ms chunks).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmSileroVad {
        inner: SileroVadEngine,
    }

    #[wasm_bindgen]
    impl WasmSileroVad {
        /// Instantiates a Silero VAD engine from a `.svad` binary buffer.
        #[wasm_bindgen(constructor)]
        pub fn new(svad_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                SileroVadEngine::from_bytes(svad_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Expected input sample rate (`16000`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn sample_rate(&self) -> u32 {
            SAMPLE_RATE
        }

        /// Streaming chunk size in samples (`512` = 32 ms at 16 kHz).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn chunk_samples(&self) -> usize {
            CHUNK_SAMPLES
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Resets LSTM hidden state and 64-sample lookback context.
        #[wasm_bindgen]
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// Processes a single 512-sample 16 kHz chunk and returns speech probability `[0, 1]`.
        #[wasm_bindgen]
        pub fn process_chunk(&mut self, pcm_chunk: &[f32]) -> f32 {
            self.inner.process_chunk(pcm_chunk)
        }

        /// Processes an arbitrary 16 kHz mono buffer in 512-sample steps and returns per-chunk
        /// speech probabilities (`Float32Array`).
        #[wasm_bindgen]
        pub fn process_buffer(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
            self.inner.reset();
            let mut out = Vec::with_capacity(pcm_16k.len().div_ceil(CHUNK_SAMPLES));
            for chunk in pcm_16k.chunks(CHUNK_SAMPLES) {
                out.push(self.inner.process_chunk(chunk));
            }
            out
        }
    }
}
