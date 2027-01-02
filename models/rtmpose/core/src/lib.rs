//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` RTMPose-t
//! 17-keypoint COCO human body pose estimation engine built on `tensa-zoo-rt` /
//! `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;
pub mod keypoints;

pub use engine::{
    COCO_KEYPOINTS, COCO_SKELETON, INPUT_HEIGHT, INPUT_WIDTH, Keypoint, NUM_KEYPOINTS,
    RtmPoseEngine, RtmPosePrecision, keypoints_to_json,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{RtmPoseEngine, keypoints_to_json};

    /// WebAssembly handle for RTMPose-t 17-keypoint COCO human body pose estimation.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmRtmPose {
        inner: RtmPoseEngine,
    }

    #[wasm_bindgen]
    impl WasmRtmPose {
        /// Instantiates an RTMPose-t engine from a compact `RPOS` v1 `.rpose` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(rpose_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                RtmPoseEngine::from_bytes(rpose_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Returns the model's fixed input width (`192`).
        #[wasm_bindgen]
        #[must_use]
        pub fn input_width(&self) -> usize {
            self.inner.input_width()
        }

        /// Returns the model's fixed input height (`256`).
        #[wasm_bindgen]
        #[must_use]
        pub fn input_height(&self) -> usize {
            self.inner.input_height()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Runs 17-keypoint COCO pose estimation on an RGBA `u8` buffer (`w × h × 4`).
        ///
        /// Returns a JSON array of 17 `{ "name", "x", "y", "score" }` objects mapped back to
        /// original image pixel coordinates `[0..w, 0..h]`.
        #[wasm_bindgen]
        pub fn estimate_rgba(&self, rgba: &[u8], w: usize, h: usize) -> Result<String, JsValue> {
            let kpts = self
                .inner
                .estimate_rgba(rgba, w, h)
                .map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(keypoints_to_json(&kpts))
        }
    }
}
