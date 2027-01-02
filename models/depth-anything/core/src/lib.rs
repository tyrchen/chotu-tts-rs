//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `depth-anything/Depth-Anything-V2-Small-hf` (DINOv2 ViT-Small + DPT) monocular
//! depth estimation engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{ConvPrecision, DepthAnythingEngine, DepthPrecision};
pub use tensa_zoo_rt::conv::{ConvTranspose2dParams, conv_transpose_2d_f32};
pub use tensa_zoo_rt::simd::layer_scale_inplace;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::DepthAnythingEngine;

    /// WebAssembly handle for `Depth-Anything-V2-Small` monocular relative depth estimation.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmDepthAnything {
        inner: DepthAnythingEngine,
    }

    #[wasm_bindgen]
    impl WasmDepthAnything {
        /// Instantiates a Depth Anything V2 Small engine from a `.dpt` (`DPT2` v1) binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(dpt_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner = DepthAnythingEngine::from_bytes(dpt_bytes)
                .map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Vision Transformer patch size (`14`); input width and height must be positive multiples.
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn patch_size(&self) -> usize {
            self.inner.patch_size()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Predicts a `[height * width]` relative inverse-depth map from an RGBA `u8` buffer.
        ///
        /// `width` and `height` must be positive multiples of `14` (e.g. `196`, `224`, `280`, `518`).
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
