//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` streaming
//! GTCRN (16 kHz speech enhancement / noise suppression) engine built on `tensa-zoo-rt` /
//! `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{
    GtcrnEngine, GtcrnWeights, HOP_SAMPLES, N_FFT_SAMPLES, SAMPLE_RATE, WeightPrecision,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{GtcrnEngine, HOP_SAMPLES, SAMPLE_RATE};

    /// WebAssembly handle for streaming GTCRN 16 kHz speech enhancement (16 ms hop).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmGtcrn {
        inner: GtcrnEngine,
    }

    #[wasm_bindgen]
    impl WasmGtcrn {
        /// Instantiates a GTCRN streaming denoiser from a `.gtcrn` binary buffer.
        #[wasm_bindgen(constructor)]
        pub fn new(gtcrn_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                GtcrnEngine::from_bytes(gtcrn_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Expected input sample rate (`16000`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn sample_rate(&self) -> u32 {
            SAMPLE_RATE
        }

        /// Streaming hop size in samples (`256` = 16 ms at 16 kHz).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn hop_samples(&self) -> usize {
            HOP_SAMPLES
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Resets all streaming STFT overlap buffers, conv caches, TRA states, and DPGRNN states.
        #[wasm_bindgen]
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// Processes a single 256-sample (16 ms @ 16 kHz) frame and returns 256 denoised samples.
        #[wasm_bindgen]
        pub fn process_frame(&mut self, frame_256: &[f32]) -> Vec<f32> {
            self.inner.process_frame(frame_256)
        }

        /// Denoises an arbitrary 16 kHz mono PCM buffer (aligned to the input length with zero lag).
        #[wasm_bindgen]
        pub fn denoise_pcm(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
            self.inner.denoise_pcm(pcm_16k)
        }
    }
}
