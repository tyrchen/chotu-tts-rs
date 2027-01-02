//! Shared FFI boundary helpers: panic isolation, thread-local errors, raw pointer & slice
//! validation, RGBA buffer checks, and UTF-8 / handle lifecycle primitives.

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

/// Static NUL-terminated crate version string.
pub(crate) const VERSION_CSTR: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(s) => s,
        Err(_) => c"0.0.0",
    };

/// Static empty NUL-terminated string used when no error is recorded.
pub(crate) const EMPTY_CSTR: &CStr = c"";

thread_local! {
    pub(crate) static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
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

/// Internal FFI error tuple (`TzStatus`, human-readable message).
pub(crate) type FfiError = (TzStatus, String);

/// Internal FFI result alias.
pub(crate) type FfiResult<T = ()> = Result<T, FfiError>;

/// Deterministic SplitMix64 PRNG matching `tensa-zoo-rt::nn::SplitMix64`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn next_u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

pub(crate) fn set_last_error(msg: impl AsRef<str>) {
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

pub(crate) fn clear_last_error() {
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

/// Runs an FFI operation returning [`FfiResult`], converting panics to [`TzStatus::ErrPanic`]
/// and updating the thread-local error slot.
pub(crate) fn catch_ffi<F: FnOnce() -> FfiResult<()>>(f: F) -> TzStatus {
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

/// Allocates a boxed opaque FFI handle on success, or records `LAST_ERROR` and returns null.
pub(crate) fn handle_create<T, F: FnOnce() -> Result<T, String>>(f: F) -> *mut T {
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

/// Convenience constructor for single-buffer model handles (`T::from_bytes(bytes)`).
///
/// # Safety
/// When `model_len > 0`, `model_bytes` must point to `model_len` readable bytes.
pub(crate) unsafe fn handle_create_from_bytes<T, E, F>(
    model_bytes: *const u8,
    model_len: usize,
    model_label: &str,
    ctor: F,
) -> *mut T
where
    E: std::fmt::Display,
    F: FnOnce(&[u8]) -> Result<T, E>,
{
    handle_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let bytes = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        ctor(bytes).map_err(|e| format!("{model_label}: {e}"))
    })
}

/// Convenience constructor for single-buffer model handles returning [`TzStatus`] and writing
/// the allocated handle to `*out` (guaranteed null on error whenever `out` is valid).
///
/// # Safety
/// When `len > 0`, `bytes` must point to `len` readable bytes. When `out` is non-null, it must
/// be aligned and writable for one `*mut T`.
pub(crate) unsafe fn handle_create_out_from_bytes<T, E, F>(
    bytes: *const u8,
    len: usize,
    out: *mut *mut T,
    model_label: &str,
    ctor: F,
) -> TzStatus
where
    E: std::fmt::Display,
    F: FnOnce(&[u8]) -> Result<T, E>,
{
    catch_ffi(|| {
        if out.is_null() {
            return Err((TzStatus::ErrNullPtr, "out must not be null".to_owned()));
        }
        if !out.is_aligned() {
            return Err((TzStatus::ErrNullPtr, "out pointer is misaligned".to_owned()));
        }
        // SAFETY: `out` is non-null and aligned; initialize to null before fallible work so
        // callers never observe an uninitialized pointer on failure.
        unsafe {
            out.write(ptr::null_mut());
        }
        if bytes.is_null() {
            return Err((TzStatus::ErrNullPtr, "bytes must not be null".to_owned()));
        }
        if len == 0 {
            return Err((TzStatus::ErrInvalidArg, "len must be > 0".to_owned()));
        }
        // SAFETY: Non-null and `len > 0` checked above; caller guarantees readable buffer.
        let slice = unsafe { slice_from_raw(bytes, len, "bytes")? };
        let value =
            ctor(slice).map_err(|e| (TzStatus::ErrModelLoad, format!("{model_label}: {e}")))?;
        // SAFETY: `out` was verified non-null and aligned above.
        unsafe {
            out.write(Box::into_raw(Box::new(value)));
        }
        Ok(())
    })
}

/// Frees a boxed opaque FFI handle created by [`handle_create`]. Null is a safe no-op.
pub(crate) fn handle_free<T>(ptr: *mut T) {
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

/// Runs a metadata query returning `usize`, or `0` on error / panic (updating `LAST_ERROR`).
pub(crate) fn ffi_usize<F: FnOnce() -> Result<usize, String>>(f: F) -> usize {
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

/// Runs a metadata query returning `u32`, or `0` on error / panic (updating `LAST_ERROR`).
pub(crate) fn ffi_u32<F: FnOnce() -> Result<u32, String>>(f: F) -> u32 {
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

/// Validates and borrows an immutable handle reference from a raw FFI pointer.
///
/// # Safety
/// If `ptr` is non-null, it must point to a live, properly aligned `T` valid for `'a`.
pub(crate) unsafe fn ref_from_raw<'a, T>(ptr: *const T, name: &str) -> FfiResult<&'a T> {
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
pub(crate) unsafe fn mut_from_raw<'a, T>(ptr: *mut T, name: &str) -> FfiResult<&'a mut T> {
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
pub(crate) unsafe fn slice_from_raw<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
) -> FfiResult<&'a [T]> {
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
pub(crate) unsafe fn slice_from_raw_mut<'a, T>(
    ptr: *mut T,
    len: usize,
    name: &str,
) -> FfiResult<&'a mut [T]> {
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
pub(crate) unsafe fn cstr_from_raw<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    if ptr.is_null() {
        return Err((TzStatus::ErrNullPtr, format!("{name} must not be null")));
    }
    // SAFETY: Non-null was checked above; caller guarantees `ptr` is a valid NUL-terminated
    // C string for `'a`.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str()
        .map_err(|e| (TzStatus::ErrUtf8, format!("{name} is not valid UTF-8: {e}")))
}

/// Validates an optional NUL-terminated C string pointer (`NULL` -> `Ok(None)`).
///
/// # Safety
/// If `ptr` is non-null, it must point to a valid NUL-terminated C string readable for `'a`.
pub(crate) unsafe fn opt_cstr_from_raw<'a>(
    ptr: *const c_char,
    name: &str,
) -> FfiResult<Option<&'a str>> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Non-null checked above; caller guarantees valid NUL-terminated C string for `'a`.
    unsafe { cstr_from_raw(ptr, name) }.map(Some)
}

/// Writes `value` into an optional output pointer if non-null.
///
/// # Safety
/// If `out` is non-null, it must be aligned and writable for one `T`.
pub(crate) unsafe fn write_opt<T>(out: *mut T, value: T, name: &str) -> FfiResult<()> {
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

/// Pre-validates an output UTF-8 buffer before running expensive inference.
pub(crate) fn precheck_out_buf(out_buf: *mut c_char, out_cap: usize) -> FfiResult<()> {
    if out_cap > 0 && out_buf.is_null() {
        return Err((
            TzStatus::ErrNullPtr,
            "out_buf must not be null when out_cap > 0".to_owned(),
        ));
    }
    Ok(())
}

/// Copies a UTF-8 string into a caller-supplied C buffer with trailing NUL byte.
///
/// Embedded NUL bytes (if any) are sanitized to ASCII space so the output is always a valid
/// C string. Writes the UTF-8 byte count (excluding NUL) to `out_len` if non-null.
///
/// # Safety
/// If `out_cap > 0`, `out_buf` must be writable for `out_cap` bytes; if `out_len` is non-null,
/// it must be aligned and writable.
pub(crate) unsafe fn write_utf8_out(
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
pub(crate) unsafe fn model_bytes_from_raw<'a>(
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

/// Validates an RGBA8 image buffer (`width > 0`, `height > 0`, `rgba_len >= width * height * 4`).
///
/// # Safety
/// `rgba` must point to `rgba_len` readable bytes whenever `rgba_len > 0`.
pub(crate) unsafe fn rgba_slice_from_raw<'a>(
    rgba: *const u8,
    rgba_len: usize,
    width: usize,
    height: usize,
    label: &str,
) -> FfiResult<&'a [u8]> {
    if width == 0 || height == 0 {
        return Err((
            TzStatus::ErrInvalidArg,
            format!("{label} image width and height must be positive"),
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|hw| hw.checked_mul(4))
        .ok_or_else(|| {
            (
                TzStatus::ErrInvalidArg,
                format!("{label} image byte size overflow"),
            )
        })?;
    if rgba_len < expected {
        return Err((
            TzStatus::ErrInvalidArg,
            format!("{label} rgba buffer too short: need {expected} bytes, got {rgba_len}"),
        ));
    }
    // SAFETY: `rgba_len >= expected > 0`; caller guarantees `rgba` is readable for `rgba_len`.
    unsafe { slice_from_raw(rgba, expected, "rgba") }
}

/// Validates LM sampling parameters (`temperature >= 0`, `top_p in [0, 1]`).
pub(crate) fn validate_sampling_params(label: &str, temperature: f32, top_p: f32) -> FfiResult<()> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err((
            TzStatus::ErrInvalidArg,
            format!("{label} temperature must be finite and >= 0"),
        ));
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err((
            TzStatus::ErrInvalidArg,
            format!("{label} top_p must be finite and in [0.0, 1.0]"),
        ));
    }
    Ok(())
}
