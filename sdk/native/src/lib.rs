//! Cross-platform C / Swift / Kotlin Native FFI SDK for pure-Rust `tensa-zoo` edge AI engines.
//!
//! This crate intentionally lives outside the root Cargo workspace (`exclude = ["sdk/native"]`)
//! so that all core model crates and `tensa-zoo-rt` remain 100% `#![forbid(unsafe_code)]`, while
//! this thin FFI boundary enforces `#![deny(clippy::undocumented_unsafe_blocks)]`, wraps every
//! `extern "C"` entrypoint in [`std::panic::catch_unwind`], validates all raw pointers and buffer
//! bounds, and exposes thread-local error messages via [`tz_last_error`].

#![deny(clippy::undocumented_unsafe_blocks)]

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use bge_zh_core::BgeZhEngine;
use gtcrn_core::GtcrnEngine;
use openwakeword_core::OpenWakeWordEngine;
use realesrgan_core::RealEsrganEngine;
use silero_vad_core::SileroVadEngine;
use tinystories_core::TinyStoriesEngine;
use yunet_core::YuNetEngine;

/// Static NUL-terminated crate version string.
const VERSION_CSTR: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(s) => s,
        Err(_) => c"0.0.0",
    };

/// Static empty NUL-terminated string used when no error is recorded.
const EMPTY_CSTR: &CStr = c"";

/// Default maximum token length for BGE-small-zh when caller passes `max_len == 0`.
const BGE_DEFAULT_MAX_LEN: usize = 512;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Status codes returned by `tensa-zoo` FFI functions.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TzStatus {
    /// Operation completed successfully.
    Ok = 0,
    /// A required pointer argument was null or misaligned.
    ErrNullPtr = 1,
    /// One or more scalar or dimension arguments were invalid.
    ErrInvalidArg = 2,
    /// Caller-supplied output buffer was too small for the result.
    ErrBufferTooSmall = 3,
    /// Failed to parse or validate model checkpoint weights.
    ErrModelLoad = 4,
    /// Inference failed at runtime.
    ErrInference = 5,
    /// A C string argument was not valid UTF-8.
    ErrUtf8 = 6,
    /// An unexpected Rust panic was caught at the FFI boundary.
    ErrPanic = 7,
}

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

/// Opaque FFI handle wrapping [`SileroVadEngine`].
#[derive(Debug)]
pub struct TzSileroVad {
    inner: SileroVadEngine,
}

/// Opaque FFI handle wrapping [`GtcrnEngine`].
#[derive(Debug)]
pub struct TzGtcrn {
    inner: GtcrnEngine,
}

/// Opaque FFI handle wrapping [`OpenWakeWordEngine`].
#[derive(Debug)]
pub struct TzOpenWakeWord {
    inner: OpenWakeWordEngine,
}

/// Opaque FFI handle wrapping [`BgeZhEngine`].
#[derive(Debug)]
pub struct TzBgeZh {
    inner: BgeZhEngine,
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

/// Opaque FFI handle wrapping [`TinyStoriesEngine`].
#[derive(Debug)]
pub struct TzTinyStories {
    inner: TinyStoriesEngine,
}

type FfiError = (TzStatus, String);
type FfiResult<T = ()> = Result<T, FfiError>;

fn set_last_error(msg: impl AsRef<str>) {
    let sanitized: String = msg
        .as_ref()
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .collect();
    let cstr = CString::new(sanitized).unwrap_or_default();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = cstr;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::default();
    });
}

fn panic_payload_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("panic across FFI boundary: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("panic across FFI boundary: {s}")
    } else {
        "unknown panic across FFI boundary".to_owned()
    }
}

fn ffi_status<F: FnOnce() -> FfiResult<()>>(f: F) -> TzStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            TzStatus::Ok
        }
        Ok(Err((code, msg))) => {
            set_last_error(msg);
            code
        }
        Err(payload) => {
            set_last_error(panic_payload_message(payload.as_ref()));
            TzStatus::ErrPanic
        }
    }
}

fn ffi_create<T, F: FnOnce() -> Result<T, String>>(f: F) -> *mut T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => {
            clear_last_error();
            Box::into_raw(Box::new(value))
        }
        Ok(Err(msg)) => {
            set_last_error(msg);
            ptr::null_mut()
        }
        Err(payload) => {
            set_last_error(panic_payload_message(payload.as_ref()));
            ptr::null_mut()
        }
    }
}

fn ffi_usize<F: FnOnce() -> Result<usize, String>>(f: F) -> usize {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => {
            clear_last_error();
            value
        }
        Ok(Err(msg)) => {
            set_last_error(msg);
            0
        }
        Err(payload) => {
            set_last_error(panic_payload_message(payload.as_ref()));
            0
        }
    }
}

fn ffi_free<T>(ptr: *mut T) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated by `Box::into_raw` in the matching `tz_*_create`
            // function and is non-null; the caller guarantees it is freed at most once.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }));
}

/// Validates and borrows an immutable handle reference from a raw FFI pointer.
///
/// # Safety
/// If `ptr` is non-null, it must point to a live, properly aligned `T` valid for `'a`.
unsafe fn ref_from_raw<'a, T>(ptr: *const T, name: &str) -> FfiResult<&'a T> {
    if ptr.is_null() {
        return Err((TzStatus::ErrNullPtr, format!("{name} must not be null")));
    }
    if !ptr.is_aligned() {
        return Err((
            TzStatus::ErrNullPtr,
            format!("{name} pointer is misaligned"),
        ));
    }
    // SAFETY: Caller guarantees `ptr` points to a valid live `T` for `'a`; non-null and
    // alignment were checked above.
    Ok(unsafe { &*ptr })
}

/// Validates and borrows a mutable handle reference from a raw FFI pointer.
///
/// # Safety
/// If `ptr` is non-null, it must point to a live, exclusively owned, properly aligned `T`
/// valid for `'a`.
unsafe fn mut_from_raw<'a, T>(ptr: *mut T, name: &str) -> FfiResult<&'a mut T> {
    if ptr.is_null() {
        return Err((TzStatus::ErrNullPtr, format!("{name} must not be null")));
    }
    if !ptr.is_aligned() {
        return Err((
            TzStatus::ErrNullPtr,
            format!("{name} pointer is misaligned"),
        ));
    }
    // SAFETY: Caller guarantees exclusive mutable access to a live `T` for `'a`; non-null
    // and alignment were checked above.
    Ok(unsafe { &mut *ptr })
}

/// Validates and constructs an immutable slice from a raw FFI pointer + element count.
///
/// # Safety
/// When `len > 0`, `ptr` must point to `len` initialized contiguous `T` elements valid for `'a`.
unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize, name: &str) -> FfiResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err((
            TzStatus::ErrNullPtr,
            format!("{name} must not be null when length > 0"),
        ));
    }
    if !ptr.is_aligned() {
        return Err((
            TzStatus::ErrNullPtr,
            format!("{name} pointer is misaligned"),
        ));
    }
    let byte_len = len.checked_mul(size_of::<T>()).ok_or_else(|| {
        (
            TzStatus::ErrInvalidArg,
            format!("{name} byte length overflow"),
        )
    })?;
    if byte_len > isize::MAX as usize {
        return Err((
            TzStatus::ErrInvalidArg,
            format!("{name} exceeds maximum addressable slice size"),
        ));
    }
    // SAFETY: Non-null, alignment, and `isize::MAX` byte-length invariants were verified above;
    // caller guarantees `len` initialized contiguous elements for `'a`.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Validates and constructs a mutable slice from a raw FFI pointer + element count.
///
/// # Safety
/// When `len > 0`, `ptr` must point to `len` writable, exclusively owned contiguous `T`
/// elements valid for `'a`.
unsafe fn slice_from_raw_mut<'a, T>(ptr: *mut T, len: usize, name: &str) -> FfiResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err((
            TzStatus::ErrNullPtr,
            format!("{name} must not be null when capacity > 0"),
        ));
    }
    if !ptr.is_aligned() {
        return Err((
            TzStatus::ErrNullPtr,
            format!("{name} pointer is misaligned"),
        ));
    }
    let byte_len = len.checked_mul(size_of::<T>()).ok_or_else(|| {
        (
            TzStatus::ErrInvalidArg,
            format!("{name} byte length overflow"),
        )
    })?;
    if byte_len > isize::MAX as usize {
        return Err((
            TzStatus::ErrInvalidArg,
            format!("{name} exceeds maximum addressable slice size"),
        ));
    }
    // SAFETY: Non-null, alignment, and `isize::MAX` byte-length invariants were verified above;
    // caller guarantees exclusive access to `len` contiguous writable elements for `'a`.
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

/// Validates a NUL-terminated C string pointer and decodes it as UTF-8.
///
/// # Safety
/// If `ptr` is non-null, it must point to a valid NUL-terminated C string readable for `'a`.
unsafe fn cstr_from_raw<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    if ptr.is_null() {
        return Err((TzStatus::ErrNullPtr, format!("{name} must not be null")));
    }
    // SAFETY: Non-null was checked above; caller guarantees `ptr` is a valid NUL-terminated
    // C string for `'a`.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str()
        .map_err(|e| (TzStatus::ErrUtf8, format!("{name} is not valid UTF-8: {e}")))
}

/// Writes `value` into an optional output pointer if non-null.
///
/// # Safety
/// If `out` is non-null, it must be aligned and writable for one `T`.
unsafe fn write_opt<T>(out: *mut T, value: T, name: &str) -> FfiResult<()> {
    if out.is_null() {
        return Ok(());
    }
    if !out.is_aligned() {
        return Err((
            TzStatus::ErrNullPtr,
            format!("{name} pointer is misaligned"),
        ));
    }
    // SAFETY: Non-null and alignment were checked above; caller guarantees `out` is writable.
    unsafe {
        out.write(value);
    }
    Ok(())
}

/// Copies a UTF-8 string into a caller-supplied C buffer with trailing NUL byte.
///
/// Writes `text.len()` (UTF-8 byte count excluding NUL) to `out_len` if non-null.
///
/// # Safety
/// If `out_cap > 0`, `out_buf` must be writable for `out_cap` bytes; if `out_len` is non-null,
/// it must be aligned and writable.
unsafe fn write_c_string_buf(
    text: &str,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes: Vec<u8> = text
        .as_bytes()
        .iter()
        .map(|&b| if b == 0 { b' ' } else { b })
        .collect();
    let needed = bytes.len();
    // SAFETY: Caller upholds `out_len` writability when non-null.
    unsafe { write_opt(out_len, needed, "out_len")? };

    let required_with_nul = needed.checked_add(1).ok_or_else(|| {
        (
            TzStatus::ErrInvalidArg,
            "output string size overflow".to_owned(),
        )
    })?;
    if out_cap < required_with_nul {
        return Err((
            TzStatus::ErrBufferTooSmall,
            format!(
                "output buffer too small: need {required_with_nul} bytes (including NUL), got {out_cap}"
            ),
        ));
    }
    if out_buf.is_null() {
        return Err((TzStatus::ErrNullPtr, "out_buf must not be null".to_owned()));
    }
    // SAFETY: `out_buf` is non-null and caller guarantees `out_cap >= needed + 1` writable bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf.cast::<u8>(), required_with_nul) };
    dst[..needed].copy_from_slice(&bytes);
    dst[needed] = 0;
    Ok(())
}

/// Validates checkpoint input bytes for `tz_*_create` constructors.
///
/// # Safety
/// When `model_len > 0`, `model_bytes` must point to `model_len` readable bytes.
unsafe fn model_bytes_from_raw<'a>(
    model_bytes: *const u8,
    model_len: usize,
) -> Result<&'a [u8], String> {
    if model_bytes.is_null() {
        return Err("model_bytes must not be null".to_owned());
    }
    if model_len == 0 {
        return Err("model_len must be > 0".to_owned());
    }
    // SAFETY: Non-null and `model_len > 0` checked above; caller guarantees readable buffer.
    unsafe { slice_from_raw(model_bytes, model_len, "model_bytes") }.map_err(|(_, msg)| msg)
}

// ============================================================================
// Common Diagnostics
// ============================================================================

/// Returns a static NUL-terminated library version string (e.g. `"0.2.0"`).
#[unsafe(no_mangle)]
pub extern "C" fn tz_version() -> *const c_char {
    VERSION_CSTR.as_ptr()
}

/// Returns the thread-local NUL-terminated UTF-8 error message from the last failed `tz_*` call,
/// or an empty string `""` if no error is active on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn tz_last_error() -> *const c_char {
    catch_unwind(|| LAST_ERROR.with(|slot| slot.borrow().as_ptr())).unwrap_or(EMPTY_CSTR.as_ptr())
}

// ============================================================================
// 1. Silero VAD v5 (silero-vad-core)
// ============================================================================

/// Creates a Silero VAD v5 handle from an in-memory `.svad` checkpoint buffer.
///
/// Returns null on failure; inspect [`tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_vad_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzSileroVad {
    ffi_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        let inner = SileroVadEngine::from_bytes(bytes).map_err(|e| format!("silero-vad: {e}"))?;
        Ok(TzSileroVad { inner })
    })
}

/// Frees a [`TzSileroVad`] handle created by [`tz_vad_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_vad_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_vad_free(handle: *mut TzSileroVad) {
    ffi_free(handle);
}

/// Resets internal LSTM state and 64-sample lookback context on a [`TzSileroVad`] handle.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_vad_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_vad_reset(handle: *mut TzSileroVad) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzSileroVad`.
        let vad = unsafe { mut_from_raw(handle, "handle")? };
        vad.inner.reset();
        Ok(())
    })
}

/// Processes a single 16 kHz mono PCM chunk (up to 512 samples) and writes the speech
/// probability in `[0.0, 1.0]` to `out_prob`.
///
/// # Safety
/// `handle` must be valid, `out_prob` must be writable, and `pcm` must be readable for `pcm_len`
/// floats whenever `pcm_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_vad_process_chunk(
    handle: *mut TzSileroVad,
    pcm: *const f32,
    pcm_len: usize,
    out_prob: *mut f32,
) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees valid mutable handle, readable `pcm`, writable `out_prob`.
        let vad = unsafe { mut_from_raw(handle, "handle")? };
        if out_prob.is_null() {
            return Err((TzStatus::ErrNullPtr, "out_prob must not be null".to_owned()));
        }
        // SAFETY: Caller guarantees `pcm` is readable for `pcm_len` floats when `pcm_len > 0`.
        let samples = unsafe { slice_from_raw(pcm, pcm_len, "pcm")? };
        let prob = vad.inner.process_chunk(samples);
        // SAFETY: Non-null checked above; caller guarantees `out_prob` is writable.
        unsafe { write_opt(out_prob, prob, "out_prob")? };
        Ok(())
    })
}

// ============================================================================
// 2. GTCRN Speech Enhancement (gtcrn-core)
// ============================================================================

/// Creates a GTCRN 16 kHz denoiser handle from an in-memory `.gtcrn` checkpoint buffer.
///
/// Returns null on failure; inspect [`tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_gtcrn_create(model_bytes: *const u8, model_len: usize) -> *mut TzGtcrn {
    ffi_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        let inner = GtcrnEngine::from_bytes(bytes).map_err(|e| format!("gtcrn: {e}"))?;
        Ok(TzGtcrn { inner })
    })
}

/// Frees a [`TzGtcrn`] handle created by [`tz_gtcrn_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_gtcrn_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_gtcrn_free(handle: *mut TzGtcrn) {
    ffi_free(handle);
}

/// Resets all streaming STFT overlap buffers and recurrent network caches.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_gtcrn_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_gtcrn_reset(handle: *mut TzGtcrn) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzGtcrn`.
        let gtcrn = unsafe { mut_from_raw(handle, "handle")? };
        gtcrn.inner.reset();
        Ok(())
    })
}

/// Denoises a 16 kHz mono PCM buffer (sample-aligned to input length).
///
/// # Safety
/// `handle` must be valid, `pcm_in` readable for `pcm_len` floats when `pcm_len > 0`,
/// `pcm_out` writable for `out_cap` floats when `out_cap > 0`, and `out_written` writable
/// when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_gtcrn_denoise_pcm(
    handle: *mut TzGtcrn,
    pcm_in: *const f32,
    pcm_len: usize,
    pcm_out: *mut f32,
    out_cap: usize,
    out_written: *mut usize,
) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees valid mutable handle.
        let gtcrn = unsafe { mut_from_raw(handle, "handle")? };
        // SAFETY: Caller guarantees `out_written` is writable if non-null.
        unsafe { write_opt(out_written, pcm_len, "out_written")? };
        if pcm_len == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `pcm_in` is readable for `pcm_len` floats.
        let input = unsafe { slice_from_raw(pcm_in, pcm_len, "pcm_in")? };
        if out_cap < pcm_len {
            return Err((
                TzStatus::ErrBufferTooSmall,
                format!("gtcrn output buffer too small: need {pcm_len} floats, got {out_cap}"),
            ));
        }
        // SAFETY: `out_cap >= pcm_len > 0`; caller guarantees `pcm_out` is writable for `pcm_len`.
        let output = unsafe { slice_from_raw_mut(pcm_out, pcm_len, "pcm_out")? };
        let denoised = gtcrn.inner.denoise_pcm(input);
        output.copy_from_slice(&denoised);
        Ok(())
    })
}

// ============================================================================
// 3. OpenWakeWord KWS (openwakeword-core)
// ============================================================================

/// Creates an OpenWakeWord handle from an in-memory `.oww` checkpoint buffer.
///
/// Returns null on failure; inspect [`tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzOpenWakeWord {
    ffi_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        let inner =
            OpenWakeWordEngine::from_bytes(bytes).map_err(|e| format!("openwakeword: {e}"))?;
        Ok(TzOpenWakeWord { inner })
    })
}

/// Frees a [`TzOpenWakeWord`] handle created by [`tz_oww_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_oww_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_free(handle: *mut TzOpenWakeWord) {
    ffi_free(handle);
}

/// Resets the streaming PCM ring, Mel window, and embedding history buffers.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_oww_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_reset(handle: *mut TzOpenWakeWord) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzOpenWakeWord`.
        let oww = unsafe { mut_from_raw(handle, "handle")? };
        oww.inner.reset();
        Ok(())
    })
}

/// Returns the number of bundled wake-word models, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`tz_oww_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_wake_word_count(handle: *const TzOpenWakeWord) -> usize {
    ffi_usize(|| {
        // SAFETY: Caller guarantees `handle` is valid when non-null.
        let oww = unsafe { ref_from_raw(handle, "handle") }.map_err(|(_, msg)| msg)?;
        Ok(oww.inner.wake_word_count())
    })
}

/// Copies the NUL-terminated UTF-8 name of the wake word at `index` into `out_buf`.
///
/// # Safety
/// `handle` must be valid, `out_buf` writable for `out_cap` bytes when `out_cap > 0`, and
/// `out_len` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_wake_word_name(
    handle: *const TzOpenWakeWord,
    index: usize,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzOpenWakeWord`.
        let oww = unsafe { ref_from_raw(handle, "handle")? };
        let names = oww.inner.wake_word_names();
        let name = names.get(index).copied().ok_or_else(|| {
            (
                TzStatus::ErrInvalidArg,
                format!(
                    "wake word index {index} out of range (count = {})",
                    names.len()
                ),
            )
        })?;
        // SAFETY: Caller upholds `out_buf` and `out_len` pointer preconditions.
        unsafe { write_c_string_buf(name, out_buf, out_cap, out_len) }
    })
}

/// Processes 16 kHz mono PCM through the streaming wake-word pipeline and writes peak
/// probabilities per wake word into `scores_out`.
///
/// # Safety
/// `handle` must be valid, `pcm_in` readable for `pcm_len` floats when `pcm_len > 0`,
/// `scores_out` writable for `scores_cap` floats when `scores_cap > 0`, and `out_count`
/// writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_process_pcm(
    handle: *mut TzOpenWakeWord,
    pcm_in: *const f32,
    pcm_len: usize,
    scores_out: *mut f32,
    scores_cap: usize,
    out_count: *mut usize,
) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzOpenWakeWord`.
        let oww = unsafe { mut_from_raw(handle, "handle")? };
        let n_words = oww.inner.wake_word_count();
        // SAFETY: Caller guarantees `out_count` is writable if non-null.
        unsafe { write_opt(out_count, n_words, "out_count")? };
        if scores_cap < n_words {
            return Err((
                TzStatus::ErrBufferTooSmall,
                format!(
                    "openwakeword scores buffer too small: need {n_words} floats, got {scores_cap}"
                ),
            ));
        }
        // SAFETY: Caller guarantees `pcm_in` is readable for `pcm_len` floats when `pcm_len > 0`.
        let samples = unsafe { slice_from_raw(pcm_in, pcm_len, "pcm_in")? };
        // SAFETY: `scores_cap >= n_words`; caller guarantees `scores_out` is writable.
        let out_slice = unsafe { slice_from_raw_mut(scores_out, n_words, "scores_out")? };
        let scores = oww.inner.process_pcm(samples);
        out_slice.copy_from_slice(&scores);
        Ok(())
    })
}

// ============================================================================
// 4. BGE-small-zh-v1.5 Text Embeddings (bge-zh-core)
// ============================================================================

/// Creates a BGE-small-zh-v1.5 handle from an in-memory `.bge` checkpoint buffer.
///
/// Returns null on failure; inspect [`tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_bge_create(model_bytes: *const u8, model_len: usize) -> *mut TzBgeZh {
    ffi_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        let inner = BgeZhEngine::from_bytes(bytes).map_err(|e| format!("bge-zh: {e}"))?;
        Ok(TzBgeZh { inner })
    })
}

/// Frees a [`TzBgeZh`] handle created by [`tz_bge_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_bge_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_bge_free(handle: *mut TzBgeZh) {
    ffi_free(handle);
}

/// Returns the embedding dimension (e.g. `512`), or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`tz_bge_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_bge_dim(handle: *const TzBgeZh) -> usize {
    ffi_usize(|| {
        // SAFETY: Caller guarantees `handle` is valid when non-null.
        let bge = unsafe { ref_from_raw(handle, "handle") }.map_err(|(_, msg)| msg)?;
        Ok(bge.inner.embedding_dim())
    })
}

/// Encodes NUL-terminated UTF-8 text into a unit-L2-normalized embedding vector.
///
/// Passing `max_len == 0` uses the default limit (`512` tokens).
///
/// # Safety
/// `handle` must be valid, `text_utf8` a NUL-terminated string, `out_vec` writable for `out_cap`
/// floats, and `out_dim` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_bge_embed_text(
    handle: *const TzBgeZh,
    text_utf8: *const c_char,
    max_len: usize,
    out_vec: *mut f32,
    out_cap: usize,
    out_dim: *mut usize,
) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzBgeZh`.
        let bge = unsafe { ref_from_raw(handle, "handle")? };
        let dim = bge.inner.embedding_dim();
        // SAFETY: Caller guarantees `out_dim` is writable if non-null.
        unsafe { write_opt(out_dim, dim, "out_dim")? };
        // SAFETY: Caller guarantees `text_utf8` is a valid NUL-terminated C string.
        let text = unsafe { cstr_from_raw(text_utf8, "text_utf8")? };
        if out_cap < dim {
            return Err((
                TzStatus::ErrBufferTooSmall,
                format!("bge-zh output buffer too small: need {dim} floats, got {out_cap}"),
            ));
        }
        // SAFETY: `out_cap >= dim`; caller guarantees `out_vec` is writable.
        let dst = unsafe { slice_from_raw_mut(out_vec, dim, "out_vec")? };
        let effective_max_len = if max_len == 0 {
            BGE_DEFAULT_MAX_LEN
        } else {
            max_len
        };
        let vec = bge.inner.embed(text, effective_max_len);
        if vec.len() != dim {
            return Err((
                TzStatus::ErrInference,
                format!(
                    "bge-zh returned unexpected vector length {} (expected {dim})",
                    vec.len()
                ),
            ));
        }
        dst.copy_from_slice(&vec);
        Ok(())
    })
}

// ============================================================================
// 5. YuNet Face Detection (yunet-core)
// ============================================================================

/// Creates a YuNet face detector handle from an in-memory `.ynet` checkpoint buffer.
///
/// Returns null on failure; inspect [`tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_yunet_create(model_bytes: *const u8, model_len: usize) -> *mut TzYuNet {
    ffi_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        let inner = YuNetEngine::from_bytes(bytes).map_err(|e| format!("yunet: {e}"))?;
        Ok(TzYuNet { inner })
    })
}

/// Frees a [`TzYuNet`] handle created by [`tz_yunet_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_yunet_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_yunet_free(handle: *mut TzYuNet) {
    ffi_free(handle);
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
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzYuNet`.
        let yunet = unsafe { ref_from_raw(handle, "handle")? };
        if out_count.is_null() {
            return Err((
                TzStatus::ErrNullPtr,
                "out_count must not be null".to_owned(),
            ));
        }
        if width == 0 || height == 0 {
            return Err((
                TzStatus::ErrInvalidArg,
                "yunet image width and height must be positive".to_owned(),
            ));
        }
        if !score_thresh.is_finite() || !nms_thresh.is_finite() {
            return Err((
                TzStatus::ErrInvalidArg,
                "yunet score_thresh and nms_thresh must be finite".to_owned(),
            ));
        }
        let expected_len = width
            .checked_mul(height)
            .and_then(|hw| hw.checked_mul(4))
            .ok_or_else(|| {
                (
                    TzStatus::ErrInvalidArg,
                    "yunet image byte size overflow".to_owned(),
                )
            })?;
        if rgba_len < expected_len {
            return Err((
                TzStatus::ErrInvalidArg,
                format!("yunet rgba buffer too short: need {expected_len} bytes, got {rgba_len}"),
            ));
        }
        // SAFETY: `rgba_len >= expected_len > 0`; caller guarantees `rgba` readable for `rgba_len`.
        let rgba_slice = unsafe { slice_from_raw(rgba, expected_len, "rgba")? };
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
// 6. Real-ESRGAN General x4v3 (realesrgan-core)
// ============================================================================

/// Creates a Real-ESRGAN handle from an in-memory `.esr` checkpoint buffer.
///
/// Returns null on failure; inspect [`tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_esrgan_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzRealEsrgan {
    ffi_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        let inner = RealEsrganEngine::from_bytes(bytes).map_err(|e| format!("realesrgan: {e}"))?;
        Ok(TzRealEsrgan { inner })
    })
}

/// Frees a [`TzRealEsrgan`] handle created by [`tz_esrgan_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_esrgan_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_esrgan_free(handle: *mut TzRealEsrgan) {
    ffi_free(handle);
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
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzRealEsrgan`.
        let esr = unsafe { ref_from_raw(handle, "handle")? };
        if width == 0 || height == 0 {
            return Err((
                TzStatus::ErrInvalidArg,
                "realesrgan image width and height must be positive".to_owned(),
            ));
        }
        let expected_in = width
            .checked_mul(height)
            .and_then(|hw| hw.checked_mul(4))
            .ok_or_else(|| {
                (
                    TzStatus::ErrInvalidArg,
                    "realesrgan input image byte size overflow".to_owned(),
                )
            })?;
        if rgba_len < expected_in {
            return Err((
                TzStatus::ErrInvalidArg,
                format!(
                    "realesrgan rgba buffer too short: need {expected_in} bytes, got {rgba_len}"
                ),
            ));
        }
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
        // SAFETY: `rgba_len >= expected_in > 0`; caller guarantees `rgba` is readable.
        let in_slice = unsafe { slice_from_raw(rgba, expected_in, "rgba")? };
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
// 7. TinyStories-33M Causal LM (tinystories-core)
// ============================================================================

/// Creates a TinyStories-33M handle from an in-memory `.tllm` checkpoint buffer.
///
/// Returns null on failure; inspect [`tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinystories_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzTinyStories {
    ffi_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        let inner =
            TinyStoriesEngine::from_bytes(bytes).map_err(|e| format!("tinystories: {e}"))?;
        Ok(TzTinyStories { inner })
    })
}

/// Frees a [`TzTinyStories`] handle created by [`tz_tinystories_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_tinystories_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinystories_free(handle: *mut TzTinyStories) {
    ffi_free(handle);
}

/// Runs prompt prefill + autoregressive Top-K / Top-P generation and writes the NUL-terminated
/// UTF-8 result (prompt + continuation) into `out_buf`.
///
/// If `out_len` is non-null, receives the UTF-8 byte length excluding NUL.
///
/// # Safety
/// `handle` must be valid, `prompt_utf8` a valid NUL-terminated C string, `out_buf` writable for
/// `out_cap` bytes when `out_cap > 0`, and `out_len` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinystories_generate(
    handle: *mut TzTinyStories,
    prompt_utf8: *const c_char,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    ffi_status(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzTinyStories`.
        let lm = unsafe { mut_from_raw(handle, "handle")? };
        // SAFETY: Caller guarantees `prompt_utf8` is a valid NUL-terminated C string.
        let prompt = unsafe { cstr_from_raw(prompt_utf8, "prompt_utf8")? };
        if !temperature.is_finite() || temperature < 0.0 {
            return Err((
                TzStatus::ErrInvalidArg,
                "tinystories temperature must be finite and >= 0".to_owned(),
            ));
        }
        if !top_p.is_finite() || top_p < 0.0 || top_p > 1.0 {
            return Err((
                TzStatus::ErrInvalidArg,
                "tinystories top_p must be finite and in [0.0, 1.0]".to_owned(),
            ));
        }
        let generated = lm
            .inner
            .generate(prompt, max_new_tokens, temperature, top_k, top_p, seed);
        // SAFETY: Caller upholds `out_buf` and `out_len` pointer preconditions.
        unsafe { write_c_string_buf(&generated, out_buf, out_cap, out_len) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn last_error_str() -> String {
        let ptr = tz_last_error();
        assert!(!ptr.is_null());
        // SAFETY: `tz_last_error` always returns a valid NUL-terminated UTF-8 string.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn version_is_non_empty() {
        let ptr = tz_version();
        assert!(!ptr.is_null());
        // SAFETY: `tz_version` returns a static NUL-terminated string.
        let ver = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("");
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn null_and_invalid_headers_set_last_error() {
        let bad = b"BADMAGIC1234";

        // SAFETY: Null and small stack slices are valid arguments for negative tests.
        unsafe {
            assert!(tz_vad_create(ptr::null(), 16).is_null());
            assert!(last_error_str().contains("null"));

            assert!(tz_vad_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("silero-vad"));

            assert!(tz_gtcrn_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("gtcrn"));

            assert!(tz_oww_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("openwakeword"));

            assert!(tz_bge_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("bge-zh"));

            assert!(tz_yunet_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("yunet"));

            assert!(tz_esrgan_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("realesrgan"));

            assert!(tz_tinystories_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("tinystories"));

            // Freeing null pointers must be safe no-ops.
            tz_vad_free(ptr::null_mut());
            tz_gtcrn_free(ptr::null_mut());
            tz_oww_free(ptr::null_mut());
            tz_bge_free(ptr::null_mut());
            tz_yunet_free(ptr::null_mut());
            tz_esrgan_free(ptr::null_mut());
            tz_tinystories_free(ptr::null_mut());
        }
    }

    #[test]
    fn null_handle_operations_fail_cleanly() {
        let mut prob = 0.0f32;
        let mut count = 0usize;
        let mut written = 0usize;
        let mut out_f32 = [0.0f32; 4];
        let mut out_u8 = [0u8; 16];
        let mut out_box = [TzFaceBox {
            x1: 0.0,
            y1: 0.0,
            x2: 0.0,
            y2: 0.0,
            score: 0.0,
            landmarks: [0.0; 10],
        }];
        let mut out_text = [0 as c_char; 32];

        // SAFETY: Passing null handles specifically exercises FFI null checks.
        unsafe {
            assert_eq!(tz_vad_reset(ptr::null_mut()), TzStatus::ErrNullPtr);
            assert_eq!(
                tz_vad_process_chunk(ptr::null_mut(), out_f32.as_ptr(), 4, &mut prob),
                TzStatus::ErrNullPtr
            );
            assert_eq!(tz_gtcrn_reset(ptr::null_mut()), TzStatus::ErrNullPtr);
            assert_eq!(
                tz_gtcrn_denoise_pcm(
                    ptr::null_mut(),
                    out_f32.as_ptr(),
                    4,
                    out_f32.as_mut_ptr(),
                    4,
                    &mut written
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(tz_oww_wake_word_count(ptr::null()), 0);
            assert_eq!(tz_oww_reset(ptr::null_mut()), TzStatus::ErrNullPtr);
            assert_eq!(
                tz_oww_process_pcm(
                    ptr::null_mut(),
                    out_f32.as_ptr(),
                    4,
                    out_f32.as_mut_ptr(),
                    4,
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(tz_bge_dim(ptr::null()), 0);
            assert_eq!(
                tz_bge_embed_text(
                    ptr::null(),
                    c"hello".as_ptr(),
                    64,
                    out_f32.as_mut_ptr(),
                    4,
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_yunet_detect_rgba(
                    ptr::null(),
                    out_u8.as_ptr(),
                    16,
                    2,
                    2,
                    0.6,
                    0.3,
                    out_box.as_mut_ptr(),
                    1,
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(tz_esrgan_scale(ptr::null()), 0);
            assert_eq!(
                tz_esrgan_upscale_rgba(
                    ptr::null(),
                    out_u8.as_ptr(),
                    16,
                    2,
                    2,
                    out_u8.as_mut_ptr(),
                    16,
                    &mut written
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_tinystories_generate(
                    ptr::null_mut(),
                    c"Once".as_ptr(),
                    8,
                    0.8,
                    40,
                    0.9,
                    42,
                    out_text.as_mut_ptr(),
                    out_text.len(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
        }
    }

    #[test]
    fn panic_is_caught_at_ffi_boundary() {
        let status = ffi_status(|| -> FfiResult<()> {
            panic!("synthetic panic check");
        });
        assert_eq!(status, TzStatus::ErrPanic);
        assert!(last_error_str().contains("synthetic panic check"));
    }
}
