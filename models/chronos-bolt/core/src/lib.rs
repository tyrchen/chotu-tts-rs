//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128`
//! `amazon/chronos-bolt-tiny` zero-shot probabilistic time-series forecasting engine
//! built on `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::ChronosBoltEngine;

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::ChronosBoltEngine;

    /// WebAssembly handle for `amazon/chronos-bolt-tiny` (9-quantile × 64-step forecasting).
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmChronosBolt {
        inner: ChronosBoltEngine,
    }

    #[wasm_bindgen]
    impl WasmChronosBolt {
        /// Instantiates a Chronos-Bolt engine from a `CBLT` v1 `.cbolt` binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                ChronosBoltEngine::from_bytes(bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Forecast horizon length (`64`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn prediction_length(&self) -> usize {
            self.inner.prediction_length()
        }

        /// Number of predicted quantile levels (`9`: P10..P90).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn num_quantiles(&self) -> usize {
            self.inner.num_quantiles()
        }

        /// Maximum input context length (`2048`).
        #[wasm_bindgen(getter)]
        #[must_use]
        pub fn context_length(&self) -> usize {
            self.inner.context_length()
        }

        /// Predicted quantile levels (e.g. `[0.1, 0.2, ..., 0.9]`).
        #[wasm_bindgen]
        #[must_use]
        pub fn quantiles(&self) -> Vec<f32> {
            self.inner.quantiles().to_vec()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Forecasts `num_quantiles × prediction_length` (`[9 * 64]`) future values
        /// in row-major `[quantile_idx * prediction_length + step]` layout.
        #[wasm_bindgen]
        #[must_use]
        pub fn forecast(&self, series: &[f32]) -> Vec<f32> {
            self.inner.forecast(series)
        }
    }
}
