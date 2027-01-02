//! Pure-Rust, zero-third-party-dependency, `#![forbid(unsafe_code)]` checkpoint inspector,
//! manifest verifier, and Safetensors-to-Tensa-Zoo weight packer.
#![forbid(unsafe_code)]

pub mod error;
pub mod inspect;
pub mod json;
pub mod pack;
pub mod quant;
pub mod safetensors;
pub mod sha256;

pub use error::PackError;
pub use inspect::{
    CheckpointInfo, ManifestFileReport, ManifestFileStatus, ManifestReport, inspect_bytes,
    verify_manifest,
};
pub use json::{JsonValue, parse_json};
pub use pack::{
    BgePackPrecision, EsrganPackPrecision, pack_bge_zh, pack_minilm_reranker, pack_realesrgan_esr,
};
pub use quant::{
    f32_to_f16_bits, fuse_conv_bn, quantize_group_i8, quantize_group_q4, quantize_per_channel_i8,
};
pub use safetensors::{
    Dtype, SafetensorsFile, TensorInfo, TensorInput, write_safetensors, write_safetensors_f32,
};
pub use sha256::{Sha256, sha256_bytes, sha256_hex};
