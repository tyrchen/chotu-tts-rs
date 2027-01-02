//! Zero-bloat, zero-`libm`, `#![forbid(unsafe_code)]` pure-Rust `wasm32+simd128` streaming
//! multi-wake-word OpenWakeWord keyword spotting (KWS) engine built on `tensa-zoo-rt` /
//! `tensa-cpu-kernels`.
#![forbid(unsafe_code)]

pub mod engine;

#[cfg(feature = "wasm")]
pub mod wasm;

pub use engine::{
    CHUNK_MS, CHUNK_SAMPLES, CLASSIFIER_FRAMES, EMBED_DIM, EMBED_STEP_FRAMES, EMBED_WINDOW_FRAMES,
    MEL_BINS, OpenWakeWordEngine, OpenWakeWordWeights, SAMPLE_RATE, WeightPrecision,
};

#[cfg(feature = "wasm")]
pub use wasm::WasmOpenWakeWord;
