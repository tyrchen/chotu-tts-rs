//! Vision & OCR FFI entrypoints:
//! - YuNet Face Detection (`tz_yunet_*`)
//! - Real-ESRGAN General x4v3 Super-Resolution (`tz_esrgan_*`)
//! - PP-OCRv5 Mobile Bilingual OCR (`tz_ppocr_*`)

use std::ffi::c_char;

use pp_ocrv5_core::{PpOcrEngine, lines_to_json};
use realesrgan_core::RealEsrganEngine;
use yunet_core::YuNetEngine;

use crate::ffi::{
    TzStatus, catch_ffi, ffi_usize, handle_create_from_bytes, handle_free, precheck_out_buf,
    ref_from_raw, rgba_slice_from_raw, slice_from_raw_mut, write_opt, write_utf8_out,
};

/// Decoded face bounding box and 5 facial landmarks in original image pixel coordinates.
///
/// Landmark layout (flat 10 floats = 5 × `[x, y]`):
/// - `[0, 1]` right eye
/// - `[2, 3]` left eye
/// - `[4, 5]` nose tip
/// - `[6, 7]` right mouth corner
/// - `[8, 9]` left mouth corner
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TzFaceBox {
    /// Left bounding-box coordinate in pixels.
    pub x1: f32,
    /// Top bounding-box coordinate in pixels.
    pub y1: f32,
    /// Right bounding-box coordinate in pixels.
    pub x2: f32,
    /// Bottom bounding-box coordinate in pixels.
    pub y2: f32,
    /// Combined detection confidence in `[0.0, 1.0]`.
    pub score: f32,
    /// Flat 5-point facial landmarks `[x0, y0, x1, y1, ..., x4, y4]`.
    pub landmarks: [f32; 10],
}

/// Opaque FFI handle wrapping [`YuNetEngine`].
#[derive(Debug)]
pub struct TzYuNet {
    inner: YuNetEngine,
}

/// Opaque FFI handle wrapping [`RealEsrganEngine`].
#[derive(Debug)]
pub struct TzRealEsrgan {
    inner: RealEsrganEngine,
}

/// Opaque FFI handle wrapping [`PpOcrEngine`].
#[derive(Debug)]
pub struct TzPpOcr {
    inner: PpOcrEngine,
}

// ============================================================================
// 6. YuNet Face Detection (yunet-core)
// ============================================================================

/// Creates a YuNet face detector handle from an in-memory `.ynet` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_yunet_create(model_bytes: *const u8, model_len: usize) -> *mut TzYuNet {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "yunet", |bytes| {
            YuNetEngine::from_bytes(bytes).map(|inner| TzYuNet { inner })
        })
    }
}

/// Frees a [`TzYuNet`] handle created by [`tz_yunet_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_yunet_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_yunet_free(handle: *mut TzYuNet) {
    handle_free(handle);
}

/// Detects faces and 5 facial landmarks on an RGBA8 image buffer (`width * height * 4` bytes).
///
/// Always writes the total detected face count to `*out_count`. If `total > out_cap`, returns
/// [`TzStatus::ErrBufferTooSmall`] without writing past `out_boxes`.
///
/// # Safety
/// `handle` must be valid, `rgba` readable for `rgba_len` bytes, `out_count` non-null and
/// writable, and `out_boxes` writable for `out_cap` elements when `out_cap > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_yunet_detect_rgba(
    handle: *const TzYuNet,
    rgba: *const u8,
    rgba_len: usize,
    width: usize,
    height: usize,
    score_thresh: f32,
    nms_thresh: f32,
    out_boxes: *mut TzFaceBox,
    out_cap: usize,
    out_count: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzYuNet`.
        let yunet = unsafe { ref_from_raw(handle, "handle")? };
        if out_count.is_null() {
            return Err((
                TzStatus::ErrNullPtr,
                "out_count must not be null".to_owned(),
            ));
        }
        if !score_thresh.is_finite() || !nms_thresh.is_finite() {
            return Err((
                TzStatus::ErrInvalidArg,
                "yunet score_thresh and nms_thresh must be finite".to_owned(),
            ));
        }
        // SAFETY: Caller guarantees `rgba` is readable for `rgba_len` bytes.
        let rgba_slice = unsafe { rgba_slice_from_raw(rgba, rgba_len, width, height, "yunet")? };
        let dets = yunet
            .inner
            .detect_rgba(rgba_slice, width, height, score_thresh, nms_thresh)
            .map_err(|e| (TzStatus::ErrInference, format!("yunet: {e}")))?;

        // SAFETY: Non-null checked above; caller guarantees `out_count` is writable.
        unsafe { write_opt(out_count, dets.len(), "out_count")? };
        if dets.is_empty() {
            return Ok(());
        }
        if out_cap < dets.len() {
            return Err((
                TzStatus::ErrBufferTooSmall,
                format!(
                    "yunet out_boxes buffer too small: need {}, got {out_cap}",
                    dets.len()
                ),
            ));
        }
        // SAFETY: `out_cap >= dets.len() > 0`; caller guarantees `out_boxes` is writable.
        let dst = unsafe { slice_from_raw_mut(out_boxes, dets.len(), "out_boxes")? };
        for (slot, det) in dst.iter_mut().zip(&dets) {
            *slot = TzFaceBox {
                x1: det.x1,
                y1: det.y1,
                x2: det.x2,
                y2: det.y2,
                score: det.score,
                landmarks: [
                    det.landmarks[0][0],
                    det.landmarks[0][1],
                    det.landmarks[1][0],
                    det.landmarks[1][1],
                    det.landmarks[2][0],
                    det.landmarks[2][1],
                    det.landmarks[3][0],
                    det.landmarks[3][1],
                    det.landmarks[4][0],
                    det.landmarks[4][1],
                ],
            };
        }
        Ok(())
    })
}

// ============================================================================
// 7. Real-ESRGAN General x4v3 (realesrgan-core)
// ============================================================================

/// Creates a Real-ESRGAN handle from an in-memory `.esr` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_esrgan_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzRealEsrgan {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "realesrgan", |bytes| {
            RealEsrganEngine::from_bytes(bytes).map(|inner| TzRealEsrgan { inner })
        })
    }
}

/// Frees a [`TzRealEsrgan`] handle created by [`tz_esrgan_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_esrgan_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_esrgan_free(handle: *mut TzRealEsrgan) {
    handle_free(handle);
}

/// Returns the spatial upscale factor (e.g. `4`), or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`tz_esrgan_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_esrgan_scale(handle: *const TzRealEsrgan) -> usize {
    ffi_usize(|| {
        // SAFETY: Caller guarantees `handle` is valid when non-null.
        let esr = unsafe { ref_from_raw(handle, "handle") }.map_err(|(_, msg)| msg)?;
        Ok(esr.inner.upscale_factor())
    })
}

/// Upscales an RGBA8 image (`width * height * 4` bytes) by `tz_esrgan_scale()`.
///
/// If `out_cap` is smaller than `(width * scale) * (height * scale) * 4`, writes the required
/// byte count to `*out_written` (if non-null) and returns [`TzStatus::ErrBufferTooSmall`] before
/// running inference.
///
/// # Safety
/// `handle` must be valid, `rgba` readable for `rgba_len` bytes, `out_rgba` writable for
/// `out_cap` bytes when `out_cap > 0`, and `out_written` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_esrgan_upscale_rgba(
    handle: *const TzRealEsrgan,
    rgba: *const u8,
    rgba_len: usize,
    width: usize,
    height: usize,
    out_rgba: *mut u8,
    out_cap: usize,
    out_written: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzRealEsrgan`.
        let esr = unsafe { ref_from_raw(handle, "handle")? };
        // SAFETY: Caller guarantees `rgba` is readable for `rgba_len` bytes.
        let in_slice = unsafe { rgba_slice_from_raw(rgba, rgba_len, width, height, "realesrgan")? };

        let scale = esr.inner.upscale_factor();
        let expected_out = width
            .checked_mul(scale)
            .and_then(|ow| height.checked_mul(scale).and_then(|oh| ow.checked_mul(oh)))
            .and_then(|ohw| ohw.checked_mul(4))
            .ok_or_else(|| {
                (
                    TzStatus::ErrInvalidArg,
                    "realesrgan output image byte size overflow".to_owned(),
                )
            })?;

        // SAFETY: Caller guarantees `out_written` is writable if non-null.
        unsafe { write_opt(out_written, expected_out, "out_written")? };
        if out_cap < expected_out {
            return Err((
                TzStatus::ErrBufferTooSmall,
                format!(
                    "realesrgan output buffer too small: need {expected_out} bytes, got {out_cap}"
                ),
            ));
        }
        // SAFETY: `out_cap >= expected_out > 0`; caller guarantees `out_rgba` is writable.
        let out_slice = unsafe { slice_from_raw_mut(out_rgba, expected_out, "out_rgba")? };
        let upscaled = esr
            .inner
            .upscale_rgba(in_slice, width, height)
            .map_err(|e| (TzStatus::ErrInference, format!("realesrgan: {e}")))?;
        if upscaled.len() != expected_out {
            return Err((
                TzStatus::ErrInference,
                format!(
                    "realesrgan returned unexpected buffer length {} (expected {expected_out})",
                    upscaled.len()
                ),
            ));
        }
        out_slice.copy_from_slice(&upscaled);
        Ok(())
    })
}

// ============================================================================
// 8. PP-OCRv5 Mobile Bilingual OCR (pp-ocrv5-core)
// ============================================================================

/// Creates a PP-OCRv5 Mobile handle from an in-memory `.pocr` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_ppocr_create(model_bytes: *const u8, model_len: usize) -> *mut TzPpOcr {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "pp-ocrv5", |bytes| {
            PpOcrEngine::from_bytes(bytes).map(|inner| TzPpOcr { inner })
        })
    }
}

/// Frees a [`TzPpOcr`] handle created by [`tz_ppocr_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_ppocr_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_ppocr_free(handle: *mut TzPpOcr) {
    handle_free(handle);
}

/// Runs end-to-end text detection + line recognition on an RGBA8 image (`width * height * 4`
/// bytes) and writes a NUL-terminated UTF-8 JSON array of
/// `{"x1":..,"y1":..,"x2":..,"y2":..,"text":"..","confidence":..}` objects into `out_json_buf`.
///
/// # Safety
/// `handle` must be valid, `rgba` readable for `rgba_len` bytes, `out_json_buf` writable for
/// `out_cap` bytes when `out_cap > 0`, and `out_len` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_ppocr_recognize_rgba(
    handle: *const TzPpOcr,
    rgba: *const u8,
    rgba_len: usize,
    width: usize,
    height: usize,
    out_json_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzPpOcr`.
        let ocr = unsafe { ref_from_raw(handle, "handle")? };
        precheck_out_buf(out_json_buf, out_cap)?;
        // SAFETY: Caller guarantees `rgba` is readable for `rgba_len` bytes.
        let rgba_slice = unsafe { rgba_slice_from_raw(rgba, rgba_len, width, height, "pp-ocrv5")? };
        let lines = ocr
            .inner
            .recognize_rgba(rgba_slice, width, height)
            .map_err(|e| (TzStatus::ErrInference, format!("pp-ocrv5: {e}")))?;
        let json = lines_to_json(&lines);
        // SAFETY: Caller upholds `out_json_buf` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&json, out_json_buf, out_cap, out_len) }
    })
}
