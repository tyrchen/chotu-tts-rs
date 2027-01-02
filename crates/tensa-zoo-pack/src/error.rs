//! Error types for `tensa-zoo-pack`.

use std::fmt;

/// Unified error type returned by `tensa-zoo-pack` operations.
#[derive(Debug)]
pub enum PackError {
    /// Filesystem or stream I/O failure.
    Io(std::io::Error),
    /// Strict JSON parsing failure.
    Json(String),
    /// Safetensors parsing, validation, or serialization failure.
    Safetensors(String),
    /// Binary checkpoint header or format error.
    Format(String),
    /// Quantization or tensor shape/dimension mismatch error.
    Quant(String),
    /// Manifest parsing or verification error.
    Manifest(String),
    /// Remote checkpoint download or integrity verification error.
    Fetch(String),
    /// Command-line argument usage error.
    Cli(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::Json(msg) => write!(f, "json error: {msg}"),
            Self::Safetensors(msg) => write!(f, "safetensors error: {msg}"),
            Self::Format(msg) => write!(f, "format error: {msg}"),
            Self::Quant(msg) => write!(f, "quantization error: {msg}"),
            Self::Manifest(msg) => write!(f, "manifest error: {msg}"),
            Self::Fetch(msg) => write!(f, "fetch error: {msg}"),
            Self::Cli(msg) => write!(f, "cli error: {msg}"),
        }
    }
}

impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for PackError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<&'static str> for PackError {
    fn from(msg: &'static str) -> Self {
        Self::Format(msg.to_owned())
    }
}
