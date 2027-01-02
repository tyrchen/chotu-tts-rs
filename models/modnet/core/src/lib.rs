//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` MODNet
//! portrait matting engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{ModnetEngine, ModnetPrecision};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::ModnetEngine;

    /// WebAssembly handle for MODNet portrait alpha matting.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmModnet {
        inner: ModnetEngine,
    }

    #[wasm_bindgen]
    impl WasmModnet {
        /// Instantiates a MODNet engine from a `.mnet` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(mnet_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                ModnetEngine::from_bytes(mnet_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Predicts a `[height * width]` alpha matte in `[0.0, 1.0]` from an RGBA `u8` buffer.
        /// `width` and `height` must be positive multiples of `32` (e.g. `256` or `384`).
        #[wasm_bindgen]
        pub fn predict_rgba(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
        ) -> Result<Vec<f32>, JsValue> {
            self.inner
                .predict_rgba(rgba, width, height)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }
    }
}
