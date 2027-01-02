//! Shared zero-dependency, zero-`libm`, `#![forbid(unsafe_code)]` Rust & WebAssembly SIMD128
//! runtime foundation for all `tensa-zoo` edge models, backed by [`tensa_cpu_kernels`]
//! (`clade:DES-605`).
#![forbid(unsafe_code)]

pub use tensa_cpu_kernels::{attn, audio, binary, conv, math, norm, quant, rnn, vision};

pub mod nn;
pub mod simd;
pub mod tokenizer;
pub mod vision_io;
#[cfg(feature = "wasm")]
pub mod wasm;

/// `tensa-zoo-rt` crate version.
pub const RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");

pub use audio::{Fft512, N_BINS, N_FFT, apply_auto_gain, trim_silence};
pub use binary::BinaryReader;
pub use simd::{is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled};
