//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! Smart Turn v3 (`pipecat-ai/smart-turn-v3`, BSD-2-Clause) conversational end-of-turn
//! endpointing engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{SmartTurnEngine, SmartTurnPrecision};
pub use tensa_zoo_rt::audio::{
    WHISPER_HOP_LENGTH, WHISPER_N_BINS, WHISPER_N_FFT, WHISPER_N_MELS, WHISPER_SAMPLE_RATE,
    WhisperLogMel80,
};

/// Smart Turn v3 trailing 8-second Whisper Log-Mel window (`800` frames).
pub const WHISPER_MAX_FRAMES: usize = 800;
/// Smart Turn v3 trailing 8-second audio window in samples (`800 × 160 = 128_000`).
pub const WHISPER_MAX_SAMPLES: usize = WHISPER_MAX_FRAMES * WHISPER_HOP_LENGTH;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::SmartTurnEngine;
    use crate::{WHISPER_MAX_SAMPLES, WHISPER_SAMPLE_RATE};

    /// WebAssembly handle for `pipecat-ai/smart-turn-v3` (conversational end-of-turn detector).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmSmartTurn {
        inner: SmartTurnEngine,
    }

    #[wasm_bindgen]
    impl WasmSmartTurn {
        /// Instantiates a Smart Turn v3 engine from a `.sturn` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(sturn_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                SmartTurnEngine::from_bytes(sturn_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Expected input audio sample rate (`16000` Hz).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn sample_rate(&self) -> u32 {
            WHISPER_SAMPLE_RATE
        }

        /// Trailing 8-second audio window length in samples (`128000`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn max_samples(&self) -> usize {
            WHISPER_MAX_SAMPLES
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Extracts the `[80, 800]` Whisper Log-Mel spectrogram (`Float32Array`, 64000 values)
        /// from 16 kHz mono PCM (left-padded with zeros / truncated to trailing 8 s).
        #[wasm_bindgen]
        #[must_use]
        pub fn extract_mel(&self, pcm_16k: &[f32]) -> Vec<f32> {
            self.inner.extract_mel(pcm_16k)
        }

        /// Predicts turn-completion probability in `[0.0, 1.0]` directly from 16 kHz mono PCM.
        #[wasm_bindgen]
        #[must_use]
        pub fn predict_pcm(&self, pcm_16k: &[f32]) -> f32 {
            self.inner.predict_pcm(pcm_16k)
        }

        /// Predicts turn-completion probability in `[0.0, 1.0]` from a precomputed `[80, 800]`
        /// Whisper Log-Mel spectrogram.
        #[wasm_bindgen]
        #[must_use]
        pub fn predict_mel(&self, mel_80x800: &[f32]) -> f32 {
            self.inner.predict_mel(mel_80x800)
        }
    }
}
