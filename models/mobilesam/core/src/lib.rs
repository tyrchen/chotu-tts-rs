//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! MobileSAM (`TinyViT-5M` image encoder + SAM prompt encoder + Two-Way Transformer
//! mask decoder) interactive promptable segmentation engine built on
//! `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{ConvPrecision, LinearPrecision, MobileSamEngine};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::MobileSamEngine;

    /// WebAssembly handle for MobileSAM interactive promptable segmentation.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmMobileSam {
        inner: MobileSamEngine,
    }

    #[wasm_bindgen]
    impl WasmMobileSam {
        /// Instantiates a MobileSAM engine from a `.msam` (`MSAM` v1) binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(msam_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                MobileSamEngine::from_bytes(msam_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Default square encoder input size (e.g. `448`), divisible by `16`.
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn input_size(&self) -> usize {
            self.inner.input_size()
        }

        /// Predicted IoU confidence score for the most recently decoded mask.
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn last_iou_score(&self) -> f32 {
            self.inner.last_iou_score()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Encodes an RGBA `u8` image (`[h * w * 4]`) once through `TinyViT-5M` and caches
        /// the image embedding for subsequent fast interactive `decode_points` calls.
        #[wasm_bindgen]
        pub fn encode_image_rgba(
            &mut self,
            rgba: &[u8],
            w: usize,
            h: usize,
        ) -> Result<(), JsValue> {
            self.inner
                .encode_image_rgba(rgba, w, h)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Decodes an interactive point/box prompt against the cached image embedding.
        ///
        /// - `points_xy_flat`: flattened `[x0, y0, x1, y1, ...]` in original image pixel coords.
        /// - `labels`: per-point label (`1.0` = foreground, `0.0` = background,
        ///   `2.0` = box top-left, `3.0` = box bottom-right, `-1.0` = pad).
        /// - Returns a `[out_h * out_w]` soft alpha mask in `[0.0, 1.0]`.
        #[wasm_bindgen]
        pub fn decode_points(
            &mut self,
            points_xy_flat: &[f32],
            labels: &[f32],
            out_w: usize,
            out_h: usize,
        ) -> Result<Vec<f32>, JsValue> {
            self.inner
                .decode_points(points_xy_flat, labels, out_w, out_h)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }
    }
}
