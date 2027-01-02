//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! **SNAC 24kHz** (`hubertsiuzdak/snac_24khz`, MIT) multi-scale neural audio codec engine
//! built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{
    CODEBOOK_DIM, CODEBOOK_SIZE, HOP_LENGTH, PAD_MULTIPLE, SAMPLE_RATE, SnacConfig, SnacEngine,
    SnacWeights, VQ_STRIDES, WeightPrecision, pack_codes, unpack_codes,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{SAMPLE_RATE, SnacEngine};

    /// WebAssembly handle for **SNAC 24kHz** 0.98 kbps multi-scale neural audio codec.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmSnac {
        inner: SnacEngine,
    }

    #[wasm_bindgen]
    impl WasmSnac {
        /// Instantiates a SNAC 24kHz codec engine from a `.snac` v1 binary checkpoint.
        #[wasm_bindgen(constructor)]
        pub fn new(snac_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                SnacEngine::from_bytes(snac_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Codec sample rate in Hz (`24000`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn sample_rate(&self) -> u32 {
            SAMPLE_RATE
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Encodes 24 kHz mono PCM into packed 3-level multi-scale RVQ tokens:
        /// `[n0, c0_0..c0_{n0-1}, n1, c1_0..c1_{n1-1}, n2, c2_0..c2_{n2-1}]`.
        #[wasm_bindgen]
        pub fn encode_pcm(&mut self, pcm_24k: &[f32]) -> Vec<u32> {
            self.inner.encode_pcm(pcm_24k)
        }

        /// Decodes packed 3-level multi-scale RVQ tokens back into 24 kHz mono PCM.
        #[wasm_bindgen]
        pub fn decode_codes(&mut self, packed_codes: &[u32]) -> Vec<f32> {
            self.inner.decode_codes(packed_codes)
        }

        /// Runs full encode -> multi-scale RVQ -> decode roundtrip on 24 kHz mono PCM,
        /// trimmed to the original input length.
        #[wasm_bindgen]
        pub fn roundtrip_pcm(&mut self, pcm_24k: &[f32]) -> Vec<f32> {
            self.inner.roundtrip_pcm(pcm_24k)
        }
    }
}
