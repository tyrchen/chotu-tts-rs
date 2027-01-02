//! Common `wasm-bindgen` runtime helpers shared by all `tensa-zoo` browser model engines.

use wasm_bindgen::JsValue;

use crate::{RUNTIME_VERSION, is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled};

/// Converts any displayable Rust error into a JS string exception without pulling `serde`.
#[inline]
#[must_use]
pub fn to_js_err(err: impl core::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

/// Returns a compact JSON object describing this WASM binary's SIMD & runtime capabilities
/// (zero `core::fmt` overhead to keep dedicated WASM binaries ultra-compact).
#[must_use]
pub fn runtime_capabilities_json() -> String {
    let mut s = String::with_capacity(96);
    s.push_str("{\"runtime\":\"tensa-zoo-rt\",\"version\":\"");
    s.push_str(RUNTIME_VERSION);
    s.push_str("\",\"simd128\":");
    s.push_str(if is_wasm_simd_enabled() {
        "true"
    } else {
        "false"
    });
    s.push_str(",\"relaxedSimd\":");
    s.push_str(if is_wasm_relaxed_simd_enabled() {
        "true"
    } else {
        "false"
    });
    s.push('}');
    s
}

/// Exact-capacity (or dynamically growing) chunked accumulator for streaming large binary
/// model checkpoints (`> 25 MiB`, such as SmolLM2-135M, OPUS-MT, or TinyStories-33M) across
/// the JS-to-WASM boundary without single-call double copies or `Vec` doubling spikes.
///
/// - When `total_bytes > 0`, pre-reserves the exact capacity up front via [`Vec::with_capacity`],
///   rejects any chunk that would overflow the declared size, and verifies exact byte
///   completeness in [`finish`](Self::finish).
/// - When `total_bytes == 0` (unknown `Content-Length`), grows dynamically as chunks arrive
///   and returns all accumulated bytes in [`finish`](Self::finish).
#[derive(Debug, Clone)]
pub struct ChunkedModelBuffer {
    buf: Vec<u8>,
    expected_bytes: usize,
}

impl ChunkedModelBuffer {
    /// Creates a new buffer pre-allocated for `total_bytes` bytes with zero intermediate
    /// reallocation spikes when `total_bytes > 0`, or dynamically growing when `total_bytes == 0`.
    #[must_use]
    pub fn with_capacity(total_bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(total_bytes),
            expected_bytes: total_bytes,
        }
    }

    /// Appends `chunk` to the buffer and returns the cumulative number of bytes received.
    ///
    /// # Errors
    /// Returns an error if `total_bytes > 0` and appending `chunk` would exceed
    /// [`total_bytes`](Self::total_bytes), or if total length overflows `usize`.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<usize, &'static str> {
        let next_len = self
            .buf
            .len()
            .checked_add(chunk.len())
            .ok_or("chunked model buffer: chunk size overflow")?;
        if self.expected_bytes > 0 && next_len > self.expected_bytes {
            return Err("chunked model buffer: chunk exceeds declared total_bytes");
        }
        self.buf.extend_from_slice(chunk);
        Ok(self.buf.len())
    }

    /// Number of bytes received so far.
    #[must_use]
    pub fn received_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Total number of bytes declared when this buffer was created (`0` when dynamic).
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.expected_bytes
    }

    /// Consumes the buffer and returns the assembled payload once all declared bytes
    /// have been pushed.
    ///
    /// # Errors
    /// Returns an error if `total_bytes > 0` and fewer than [`total_bytes`](Self::total_bytes)
    /// have been received.
    pub fn finish(self) -> Result<Vec<u8>, &'static str> {
        if self.expected_bytes > 0 && self.buf.len() != self.expected_bytes {
            return Err("chunked model buffer: incomplete model payload");
        }
        Ok(self.buf)
    }
}

#[cfg(test)]
mod tests {
    use super::ChunkedModelBuffer;

    #[test]
    fn exact_capacity_and_multi_chunk_assembly() -> Result<(), &'static str> {
        let expected = b"tensa-zoo-chunked-model-payload-1234567890";
        let mut acc = ChunkedModelBuffer::with_capacity(expected.len());
        assert_eq!(acc.total_bytes(), expected.len());
        assert_eq!(acc.received_bytes(), 0);
        assert_eq!(acc.buf.capacity(), expected.len());

        let initial_ptr = acc.buf.as_ptr();
        let mut offset = 0;
        for chunk_len in [0, 5, 11, 7, expected.len() - 23] {
            let chunk = &expected[offset..offset + chunk_len];
            let received = acc.push_chunk(chunk)?;
            offset += chunk_len;
            assert_eq!(received, offset);
            assert_eq!(acc.received_bytes(), offset);
            // Exact-capacity pre-reservation guarantees zero reallocations.
            assert_eq!(acc.buf.as_ptr(), initial_ptr);
            assert_eq!(acc.buf.capacity(), expected.len());
        }

        let assembled = acc.finish()?;
        assert_eq!(assembled.as_slice(), expected);
        assert_eq!(assembled.capacity(), expected.len());
        Ok(())
    }

    #[test]
    fn rejects_overflow_without_mutating_state() -> Result<(), &'static str> {
        let mut acc = ChunkedModelBuffer::with_capacity(8);
        assert_eq!(acc.push_chunk(&[1, 2, 3, 4, 5])?, 5);
        assert!(acc.push_chunk(&[6, 7, 8, 9]).is_err());
        // Buffer state remains clean after rejected overflow.
        assert_eq!(acc.received_bytes(), 5);
        assert_eq!(acc.push_chunk(&[6, 7, 8])?, 8);
        assert!(acc.push_chunk(&[9]).is_err());
        let assembled = acc.finish()?;
        assert_eq!(assembled, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        Ok(())
    }

    #[test]
    fn rejects_underflow_on_finish() -> Result<(), &'static str> {
        let mut acc = ChunkedModelBuffer::with_capacity(16);
        assert_eq!(acc.push_chunk(&[0xAB; 10])?, 10);
        assert!(acc.finish().is_err());

        let empty_non_zero = ChunkedModelBuffer::with_capacity(4);
        assert!(empty_non_zero.finish().is_err());

        let zero_len = ChunkedModelBuffer::with_capacity(0);
        assert_eq!(zero_len.finish()?, Vec::<u8>::new());
        Ok(())
    }

    #[test]
    fn grows_dynamically_when_total_bytes_unknown() -> Result<(), &'static str> {
        let mut acc = ChunkedModelBuffer::with_capacity(0);
        assert_eq!(acc.total_bytes(), 0);
        assert_eq!(acc.push_chunk(b"hello ")?, 6);
        assert_eq!(acc.push_chunk(b"streaming ")?, 16);
        assert_eq!(acc.push_chunk(b"wasm")?, 20);
        assert_eq!(acc.received_bytes(), 20);
        let assembled = acc.finish()?;
        assert_eq!(assembled.as_slice(), b"hello streaming wasm");
        Ok(())
    }
}
