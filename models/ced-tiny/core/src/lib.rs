//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! **CED-Tiny** (`mispeech/ced-tiny`, Apache-2.0, `5.5M` params) 527-class AudioSet general
//! audio event tagging engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{
    CED_MAGIC, CED_N_MELS, CED_NUM_CLASSES, CED_SAMPLE_RATE, CED_VERSION, CedPrecision,
    CedPrediction, CedTinyEngine, predictions_to_json,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::CedTinyEngine;

    /// WebAssembly handle for **CED-Tiny** 527-class AudioSet audio event tagging.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmCedTiny {
        inner: CedTinyEngine,
    }

    #[wasm_bindgen]
    impl WasmCedTiny {
        /// Instantiates a CED-Tiny audio event tagger from a `CED1` v1 binary checkpoint.
        #[wasm_bindgen(constructor)]
        pub fn new(ced_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                CedTinyEngine::from_bytes(ced_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Expected input audio sample rate (`16000` Hz).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn sample_rate(&self) -> u32 {
            self.inner.sample_rate()
        }

        /// Number of AudioSet classes (`527`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn num_classes(&self) -> usize {
            self.inner.num_classes()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Classifies 16 kHz mono PCM and returns a JSON array of the top-`top_k` AudioSet
        /// events (`[{"id":number,"label":string,"score":number},...]`).
        #[wasm_bindgen]
        #[must_use]
        pub fn classify_pcm(&self, pcm_16k: &[f32], top_k: usize) -> String {
            self.inner.classify_pcm_json(pcm_16k, top_k)
        }

        /// Returns all `527` AudioSet Sigmoid probabilities in class-ID order for 16 kHz mono PCM.
        #[wasm_bindgen]
        #[must_use]
        pub fn predict_probs(&self, pcm_16k: &[f32]) -> Vec<f32> {
            self.inner.predict_probs(pcm_16k)
        }

        /// Extracts the `[64, n_frames]` dB Log-Mel spectrogram (`channels-first`) from 16 kHz
        /// mono PCM for spectrogram visualization or debugging.
        #[wasm_bindgen]
        #[must_use]
        pub fn extract_mel(&self, pcm_16k: &[f32]) -> Vec<f32> {
            self.inner.extract_mel(pcm_16k).0
        }

        /// Returns the AudioSet label string for `class_id`, or an empty string if out of range.
        #[wasm_bindgen]
        #[must_use]
        pub fn label(&self, class_id: usize) -> String {
            self.inner.label(class_id).unwrap_or_default().to_owned()
        }
    }
}
