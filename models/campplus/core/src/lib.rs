//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! **CAM++** (`Wespeaker/wespeaker-voxceleb-campplus`, Apache-2.0) speaker verification and
//! diarization voiceprint embedding engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{
    CAMP_MAGIC, CAMP_VERSION, CamPlusPlusConfig, CamPlusPlusEngine, CamPlusPlusPrecision,
    cosine_similarity,
};
pub use tensa_zoo_rt::audio::{
    KALDI_FRAME_LEN, KALDI_FRAME_SHIFT, KALDI_NUM_MELS, KALDI_SAMPLE_RATE, KaldiFbank80,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::KALDI_SAMPLE_RATE;
    use crate::engine::{CamPlusPlusEngine, cosine_similarity};

    /// WebAssembly handle for **CAM++** speaker voiceprint extraction and verification.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmCamPlusPlus {
        inner: CamPlusPlusEngine,
    }

    #[wasm_bindgen]
    impl WasmCamPlusPlus {
        /// Instantiates a CAM++ speaker encoder from a `CAMP` v1 binary checkpoint.
        #[wasm_bindgen(constructor)]
        pub fn new(camp_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                CamPlusPlusEngine::from_bytes(camp_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Expected input audio sample rate (`16000` Hz).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn sample_rate(&self) -> u32 {
            KALDI_SAMPLE_RATE
        }

        /// Output voiceprint embedding dimension (e.g. `512` for WeSpeaker VoxCeleb CAM++,
        /// `192` for 3D-Speaker checkpoints).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn embedding_dim(&self) -> usize {
            self.inner.embedding_dim()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Extracts a unit L2-normalized voiceprint embedding directly from 16 kHz mono PCM.
        ///
        /// Returns an empty `Float32Array` if `pcm_16k` is shorter than 4 frames (880 samples /
        /// 55 ms) or contains non-finite values.
        #[wasm_bindgen]
        #[must_use]
        pub fn extract_embedding(&self, pcm_16k: &[f32]) -> Vec<f32> {
            self.inner.extract_embedding(pcm_16k)
        }

        /// Extracts a unit L2-normalized voiceprint embedding from precomputed `[num_frames, 80]`
        /// utterance-CMN Kaldi Povey log-Mel filterbank features.
        #[wasm_bindgen]
        #[must_use]
        pub fn extract_embedding_from_fbank(
            &self,
            fbank_t80: &[f32],
            num_frames: usize,
        ) -> Vec<f32> {
            self.inner
                .extract_embedding_from_fbank(fbank_t80, num_frames)
        }

        /// Computes cosine similarity in `[-1.0, 1.0]` between two equal-length voiceprint vectors.
        #[wasm_bindgen]
        #[must_use]
        pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
            cosine_similarity(a, b)
        }
    }
}
