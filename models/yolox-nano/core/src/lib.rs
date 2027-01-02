//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` YOLOX-Nano
//! 80-class COCO anchor-free object detection engine built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod classes;
pub mod engine;

pub use engine::{
    COCO_CLASSES, Detection, INPUT_SIZE, NUM_CLASSES, YoloxNanoEngine, YoloxPrecision,
    class_wise_nms,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::{COCO_CLASSES, YoloxNanoEngine};

    /// WebAssembly handle for YOLOX-Nano 80-class COCO object detection.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmYoloxNano {
        inner: YoloxNanoEngine,
    }

    #[wasm_bindgen]
    impl WasmYoloxNano {
        /// Instantiates a YOLOX-Nano engine from a `.yolox` compact binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(yolox_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                YoloxNanoEngine::from_bytes(yolox_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Returns the COCO class name for `class_id` (`0..80`), or `"unknown"` if out of range.
        #[wasm_bindgen]
        #[must_use]
        pub fn class_name(class_id: usize) -> String {
            COCO_CLASSES
                .get(class_id)
                .copied()
                .unwrap_or("unknown")
                .to_owned()
        }

        /// Runs object detection on an RGBA `u8` buffer (`width × height × 4`).
        ///
        /// Returns a flat `Float32Array` packed as `[x1, y1, x2, y2, score, class_id, ...]`
        /// in original image pixel coordinates.
        #[wasm_bindgen]
        pub fn detect_rgba(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
            conf_thresh: f32,
            nms_thresh: f32,
        ) -> Result<Vec<f32>, JsValue> {
            let dets = self
                .inner
                .detect_rgba(rgba, width, height, conf_thresh, nms_thresh)
                .map_err(tensa_zoo_rt::wasm::to_js_err)?;
            let mut flat = Vec::with_capacity(dets.len() * 6);
            for d in dets {
                flat.push(d.x1);
                flat.push(d.y1);
                flat.push(d.x2);
                flat.push(d.y2);
                flat.push(d.score);
                flat.push(d.class_id as f32);
            }
            Ok(flat)
        }
    }
}
