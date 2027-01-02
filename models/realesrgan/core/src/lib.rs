//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` Real-ESRGAN
//! General x4v3 (`SRVGGNetCompact`, 1.21M params, 4× super-resolution) engine built on
//! `tensa-zoo-rt` / `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

pub use engine::{
    DEFAULT_TILE_PAD, DEFAULT_TILE_SIZE, RealEsrganEngine, RealEsrganPrecision,
    compute_winograd_shard_ranges, conv2d_3x3_prepacked_sharded,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::engine::RealEsrganEngine;

    /// WebAssembly handle for Real-ESRGAN General x4v3 4× image super-resolution.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmRealEsrgan {
        inner: RealEsrganEngine,
    }

    #[wasm_bindgen]
    impl WasmRealEsrgan {
        /// Instantiates a Real-ESRGAN engine from a `.esr` (`ESRG` v1) compact binary blob.
        #[wasm_bindgen(constructor)]
        pub fn new(esr_bytes: &[u8]) -> Result<Self, JsValue> {
            let inner =
                RealEsrganEngine::from_bytes(esr_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
            Ok(Self { inner })
        }

        /// Returns the spatial upscaling factor (`4` for Real-ESRGAN General x4v3).
        #[wasm_bindgen]
        #[must_use]
        pub fn upscale_factor(&self) -> usize {
            self.inner.upscale_factor()
        }

        /// Returns runtime SIMD capability metadata as JSON.
        #[wasm_bindgen]
        #[must_use]
        pub fn capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Upscales an RGBA8 image (`width × height × 4`) by `upscale_factor()` (`4×`) using
        /// tiled inference (`tile_size = 64`, `tile_pad = 8`) with clean bilinear alpha upscaling.
        ///
        /// Returns a `[width * 4 * height * 4 * 4]` RGBA8 byte vector.
        #[wasm_bindgen]
        pub fn upscale_rgba(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
        ) -> Result<Vec<u8>, JsValue> {
            self.inner
                .upscale_rgba(rgba, width, height)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Upscales an RGBA8 image with caller-selected `tile_size` and `tile_pad`.
        /// Passing `tile_size = 0` disables tiling and runs a single full-frame pass.
        #[wasm_bindgen]
        pub fn upscale_rgba_tiled(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
            tile_size: usize,
            tile_pad: usize,
        ) -> Result<Vec<u8>, JsValue> {
            self.inner
                .upscale_rgba_tiled(rgba, width, height, tile_size, tile_pad)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }

        /// Upscales an RGBA8 image using lock-free Winograd tile-range partitioning across
        /// `num_shards` disjoint slices (bit-identical to `upscale_rgba`).
        #[wasm_bindgen]
        pub fn upscale_rgba_sharded(
            &self,
            rgba: &[u8],
            width: usize,
            height: usize,
            num_shards: usize,
        ) -> Result<Vec<u8>, JsValue> {
            self.inner
                .upscale_rgba_sharded(rgba, width, height, num_shards)
                .map_err(tensa_zoo_rt::wasm::to_js_err)
        }
    }
}
