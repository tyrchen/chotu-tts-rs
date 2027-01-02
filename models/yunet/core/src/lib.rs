//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` OpenCV YuNet
//! real-time face detection and 5-landmark engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{
    DEFAULT_MAX_SIDE, FaceDetection, HEAD_STRIDES, PAD_DIVISOR, RawHeadOutputs, YuNetEngine,
    YuNetPrecision, decode_and_nms, detections_to_json,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{YuNetEngine, detections_to_json};

    /// WebAssembly handle for YuNet real-time face detection and 5-landmark localization.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmYuNet {
        inner: YuNetEngine,
    }

    #[wasm_bindgen]
    impl WasmYuNet {
        /// Instantiates a YuNet engine from a `.ynet` compact binary checkpoint.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner = YuNetEngine::from_bytes(bytes).map_err(JsValue::from_str)?;
            Ok(Self { inner })
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Runs face detection on an RGBA `u8` buffer (`w × h × 4`).
        ///
        /// Returns a JSON array of objects:
        /// `[{ "x1": f32, "y1": f32, "x2": f32, "y2": f32, "score": f32, "landmarks": [[x,y]; 5] }]`
        /// in original image pixel coordinates.
        #[wasm_bindgen]
        pub fn detect_rgba(
            &self,
            rgba: &[u8],
            w: usize,
            h: usize,
            score_thresh: f32,
            nms_thresh: f32,
        ) -> Result<String, JsValue> {
            let dets = self
                .inner
                .detect_rgba(rgba, w, h, score_thresh, nms_thresh)
                .map_err(JsValue::from_str)?;
            Ok(detections_to_json(&dets))
        }
    }
}
