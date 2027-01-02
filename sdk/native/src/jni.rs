//! Zero-dependency C-ABI Android / JVM JNI bridge (`--features jni`).
//!
//! Exposes `Java_io_tensazoo_nativeffi_TensaZooJni_*` symbols matching the `@JvmStatic external fun`
//! declarations in `sdk/native/kotlin/TensaZoo.kt`, built directly on the standard JNI 1.2+
//! `JNINativeInterface_` function pointer table with zero third-party JNI crates.
//!
//! Every JNI entrypoint:
//! - Wraps execution in [`std::panic::catch_unwind`] so Rust panics never unwind across JVM frames.
//! - Records errors in `LAST_ERROR` and throws `java/lang/RuntimeException` back into Java/Kotlin.
//! - Uses `GetByteArrayRegion` / `GetFloatArrayRegion` and an RAII UTF-8 string guard so JNI
//!   references and buffers are never leaked on error or unwind.

use std::any::Any;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use bge_zh_core::BgeZhEngine;
use glossa_core::{GlossaEngine, GlossaLexicon, GlossaTokenizer, PackedGlossaWeights};
use minilm_reranker_core::MiniLmRerankerEngine;
use moonshine_tiny_core::MoonshineEngine;
use openmed_pii_core::OpenMedPiiEngine;
use silero_vad_core::SileroVadEngine;
use smollm2_core::SmolLm2Engine;

use crate::audio::{TzMoonshineHandle, TzSileroVad};
use crate::ffi::{
    clear_last_error, handle_free, mut_from_raw, ref_from_raw, set_last_error,
    validate_sampling_params,
};
use crate::nlp::{
    TzBgeZh, TzGlossa, TzMiniLmReranker, TzPiiHandle, TzSmolLm2, glossa_translate_inner,
    parse_pii_mask_style, smollm2_run_turn, validate_pii_min_score,
};

/// JNI `jboolean` (`uint8_t`).
pub type JBoolean = u8;
/// JNI `jbyte` (`int8_t`).
pub type JByte = i8;
/// JNI `jint` (`int32_t`).
pub type JInt = i32;
/// JNI `jlong` (`int64_t`).
pub type JLong = i64;
/// JNI `jfloat` (`float`).
pub type JFloat = f32;
/// JNI `jsize` (`int32_t`).
pub type JSize = i32;
/// Opaque JNI object reference (`jobject`).
pub type JObject = *mut c_void;
/// Opaque JNI class reference (`jclass`).
pub type JClass = JObject;
/// Opaque JNI string reference (`jstring`).
pub type JString = JObject;
/// Opaque JNI array reference (`jarray`).
pub type JArray = JObject;
/// Opaque JNI `byte[]` reference (`jbyteArray`).
pub type JByteArray = JArray;
/// Opaque JNI `float[]` reference (`jfloatArray`).
pub type JFloatArray = JArray;
/// JNI `JNIEnv` (`const struct JNINativeInterface_ *`).
pub type JniEnv = *const JniNativeInterface;

const JNI_FALSE: JBoolean = 0;

/// Partial `JNINativeInterface_` function pointer table per the JNI 1.2–21+ specification.
///
/// Exact slot indices (verified against OpenJDK `jni.h` and unit tests):
/// - `6`: `FindClass`
/// - `14`: `ThrowNew`
/// - `23`: `DeleteLocalRef`
/// - `167`: `NewStringUTF`
/// - `168`: `GetStringUTFLength`
/// - `169`: `GetStringUTFChars`
/// - `170`: `ReleaseStringUTFChars`
/// - `171`: `GetArrayLength`
/// - `181`: `NewFloatArray`
/// - `200`: `GetByteArrayRegion`
/// - `205`: `GetFloatArrayRegion`
/// - `213`: `SetFloatArrayRegion`
/// - `228`: `ExceptionCheck`
#[repr(C)]
#[derive(Debug)]
pub struct JniNativeInterface {
    _pad0: [*const c_void; 6],
    /// Slot 6: `jclass FindClass(JNIEnv *env, const char *name)`
    pub find_class: Option<unsafe extern "system" fn(*mut JniEnv, *const c_char) -> JClass>,
    _pad1: [*const c_void; 7],
    /// Slot 14: `jint ThrowNew(JNIEnv *env, jclass clazz, const char *msg)`
    pub throw_new: Option<unsafe extern "system" fn(*mut JniEnv, JClass, *const c_char) -> JInt>,
    _pad2: [*const c_void; 8],
    /// Slot 23: `void DeleteLocalRef(JNIEnv *env, jobject obj)`
    pub delete_local_ref: Option<unsafe extern "system" fn(*mut JniEnv, JObject)>,
    _pad3: [*const c_void; 143],
    /// Slot 167: `jstring NewStringUTF(JNIEnv *env, const char *utf)`
    pub new_string_utf: Option<unsafe extern "system" fn(*mut JniEnv, *const c_char) -> JString>,
    /// Slot 168: `jsize GetStringUTFLength(JNIEnv *env, jstring str)`
    pub get_string_utf_length: Option<unsafe extern "system" fn(*mut JniEnv, JString) -> JSize>,
    /// Slot 169: `const char *GetStringUTFChars(JNIEnv *env, jstring str, jboolean *isCopy)`
    pub get_string_utf_chars:
        Option<unsafe extern "system" fn(*mut JniEnv, JString, *mut JBoolean) -> *const c_char>,
    /// Slot 170: `void ReleaseStringUTFChars(JNIEnv *env, jstring str, const char *chars)`
    pub release_string_utf_chars:
        Option<unsafe extern "system" fn(*mut JniEnv, JString, *const c_char)>,
    /// Slot 171: `jsize GetArrayLength(JNIEnv *env, jarray array)`
    pub get_array_length: Option<unsafe extern "system" fn(*mut JniEnv, JArray) -> JSize>,
    _pad4: [*const c_void; 9],
    /// Slot 181: `jfloatArray NewFloatArray(JNIEnv *env, jsize len)`
    pub new_float_array: Option<unsafe extern "system" fn(*mut JniEnv, JSize) -> JFloatArray>,
    _pad5: [*const c_void; 18],
    /// Slot 200: `void GetByteArrayRegion(JNIEnv *env, jbyteArray array, jsize start, jsize len, jbyte *buf)`
    pub get_byte_array_region:
        Option<unsafe extern "system" fn(*mut JniEnv, JByteArray, JSize, JSize, *mut JByte)>,
    _pad6: [*const c_void; 4],
    /// Slot 205: `void GetFloatArrayRegion(JNIEnv *env, jfloatArray array, jsize start, jsize len, jfloat *buf)`
    pub get_float_array_region:
        Option<unsafe extern "system" fn(*mut JniEnv, JFloatArray, JSize, JSize, *mut JFloat)>,
    _pad7: [*const c_void; 7],
    /// Slot 213: `void SetFloatArrayRegion(JNIEnv *env, jfloatArray array, jsize start, jsize len, const jfloat *buf)`
    pub set_float_array_region:
        Option<unsafe extern "system" fn(*mut JniEnv, JFloatArray, JSize, JSize, *const JFloat)>,
    _pad8: [*const c_void; 14],
    /// Slot 228: `jboolean ExceptionCheck(JNIEnv *env)`
    pub exception_check: Option<unsafe extern "system" fn(*mut JniEnv) -> JBoolean>,
}

/// Validates and dereferences `JNIEnv *` to its function pointer table.
///
/// # Safety
/// If `env` is non-null, `*env` must point to a valid [`JniNativeInterface`] table for the
/// duration of the JNI call.
unsafe fn jni_vtable<'a>(env: *mut JniEnv) -> Result<&'a JniNativeInterface, String> {
    if env.is_null() {
        return Err("JNIEnv pointer is null".to_owned());
    }
    // SAFETY: Caller guarantees `env` is a valid `JNIEnv*`; non-null checked above.
    let vtable_ptr = unsafe { *env };
    if vtable_ptr.is_null() {
        return Err("JNIEnv function table pointer is null".to_owned());
    }
    // SAFETY: Caller guarantees `*env` points to a live `JniNativeInterface`.
    Ok(unsafe { &*vtable_ptr })
}

fn sanitize_cstring(msg: &str) -> CString {
    let clean: String = msg
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .collect();
    CString::new(clean).unwrap_or_default()
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("panic across JNI boundary: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("panic across JNI boundary: {s}")
    } else {
        "unknown panic across JNI boundary".to_owned()
    }
}

/// Throws `java/lang/RuntimeException` on the JVM if no exception is already pending.
///
/// # Safety
/// `env` must be null or a valid `JNIEnv*`.
unsafe fn throw_runtime_exception(env: *mut JniEnv, msg: &str) {
    // SAFETY: Caller guarantees `env` is null or a valid `JNIEnv*`.
    let Ok(vtable) = (unsafe { jni_vtable(env) }) else {
        return;
    };
    if let Some(exc_check) = vtable.exception_check {
        // SAFETY: `env` and `ExceptionCheck` were validated above.
        if unsafe { exc_check(env) } != JNI_FALSE {
            return;
        }
    }
    let (Some(find_class), Some(throw_new)) = (vtable.find_class, vtable.throw_new) else {
        return;
    };
    let c_msg = sanitize_cstring(msg);
    // SAFETY: `env` is valid and the class name is a static NUL-terminated ASCII literal.
    let cls = unsafe { find_class(env, c"java/lang/RuntimeException".as_ptr()) };
    if !cls.is_null() {
        // SAFETY: `env`, `cls`, and `c_msg` are valid for this synchronous JNI call.
        let _ = unsafe { throw_new(env, cls, c_msg.as_ptr()) };
        if let Some(del_ref) = vtable.delete_local_ref {
            // SAFETY: `cls` is a non-null local reference returned by `FindClass`.
            unsafe { del_ref(env, cls) };
        }
    }
}

/// Runs a fallible JNI entrypoint with panic isolation, thread-local `LAST_ERROR` updates,
/// and JVM `RuntimeException` propagation on failure.
///
/// # Safety
/// `env` must be null or a valid `JNIEnv*`.
unsafe fn catch_jni<T, F>(env: *mut JniEnv, fallback: T, f: F) -> T
where
    F: FnOnce(&JniNativeInterface) -> Result<T, String>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `env` is null or a valid `JNIEnv*`.
        let vtable = unsafe { jni_vtable(env)? };
        f(vtable)
    })) {
        Ok(Ok(val)) => {
            clear_last_error();
            val
        }
        Ok(Err(msg)) => {
            set_last_error(&msg);
            // SAFETY: Caller guarantees `env` is null or a valid `JNIEnv*`.
            unsafe { throw_runtime_exception(env, &msg) };
            fallback
        }
        Err(payload) => {
            let msg = panic_message(payload.as_ref());
            set_last_error(&msg);
            // SAFETY: Caller guarantees `env` is null or a valid `JNIEnv*`.
            unsafe { throw_runtime_exception(env, &msg) };
            fallback
        }
    }
}

/// RAII guard ensuring `ReleaseStringUTFChars` is always called on drop.
struct JniUtfCharsGuard {
    env: *mut JniEnv,
    jstr: JString,
    chars: *const c_char,
    release: unsafe extern "system" fn(*mut JniEnv, JString, *const c_char),
}

impl Drop for JniUtfCharsGuard {
    fn drop(&mut self) {
        // SAFETY: `chars` was returned by `GetStringUTFChars(env, jstr, ...)` and has not been
        // released yet; `env` and `jstr` remain valid for the duration of this JNI call.
        unsafe { (self.release)(self.env, self.jstr, self.chars) };
    }
}

/// Copies a non-null `jstring` into a Rust `String`.
///
/// Note: JNI `GetStringUTFChars` returns Modified UTF-8, which is identical to standard UTF-8
/// for ASCII and BMP Unicode text (including CJK).
///
/// # Safety
/// `env` must be valid for `vtable`, and `jstr` must be null or a valid JNI `jstring`.
unsafe fn jstring_to_string(
    env: *mut JniEnv,
    vtable: &JniNativeInterface,
    jstr: JString,
    name: &str,
) -> Result<String, String> {
    if jstr.is_null() {
        return Err(format!("{name} must not be null"));
    }
    let get_chars = vtable
        .get_string_utf_chars
        .ok_or_else(|| "JNI GetStringUTFChars unavailable".to_owned())?;
    let release_chars = vtable
        .release_string_utf_chars
        .ok_or_else(|| "JNI ReleaseStringUTFChars unavailable".to_owned())?;
    // SAFETY: `env` and `jstr` are valid non-null JNI pointers.
    let chars = unsafe { get_chars(env, jstr, ptr::null_mut()) };
    if chars.is_null() {
        return Err(format!("JNI GetStringUTFChars failed for {name}"));
    }
    let _guard = JniUtfCharsGuard {
        env,
        jstr,
        chars,
        release: release_chars,
    };
    // SAFETY: `chars` is a valid NUL-terminated string alive until `_guard` drops.
    let cstr = unsafe { CStr::from_ptr(chars) };
    cstr.to_str()
        .map(str::to_owned)
        .map_err(|e| format!("{name} is not valid UTF-8: {e}"))
}

/// Copies an optional `jstring` (`null` -> `Ok(None)`).
///
/// # Safety
/// `env` must be valid for `vtable`, and `jstr` must be null or a valid JNI `jstring`.
unsafe fn opt_jstring_to_string(
    env: *mut JniEnv,
    vtable: &JniNativeInterface,
    jstr: JString,
    name: &str,
) -> Result<Option<String>, String> {
    if jstr.is_null() {
        return Ok(None);
    }
    // SAFETY: Non-null checked above; caller guarantees valid `env` and `jstr`.
    unsafe { jstring_to_string(env, vtable, jstr, name) }.map(Some)
}

/// Allocates a Java `String` (`jstring`) from a Rust UTF-8 string slice.
///
/// # Safety
/// `env` must be valid for `vtable`.
unsafe fn string_to_jstring(
    env: *mut JniEnv,
    vtable: &JniNativeInterface,
    text: &str,
) -> Result<JString, String> {
    let new_utf = vtable
        .new_string_utf
        .ok_or_else(|| "JNI NewStringUTF unavailable".to_owned())?;
    let cstr = sanitize_cstring(text);
    // SAFETY: `env` is valid and `cstr` is NUL-terminated for the duration of this call.
    let out = unsafe { new_utf(env, cstr.as_ptr()) };
    if out.is_null() {
        return Err("JNI NewStringUTF returned null".to_owned());
    }
    Ok(out)
}

/// Copies a Java `byte[]` into an owned `Vec<u8>` via `GetByteArrayRegion`.
///
/// # Safety
/// `env` must be valid for `vtable`, and `arr` must be null or a valid JNI `jbyteArray`.
unsafe fn jbyte_array_to_vec(
    env: *mut JniEnv,
    vtable: &JniNativeInterface,
    arr: JByteArray,
    name: &str,
) -> Result<Vec<u8>, String> {
    if arr.is_null() {
        return Err(format!("{name} must not be null"));
    }
    let get_len = vtable
        .get_array_length
        .ok_or_else(|| "JNI GetArrayLength unavailable".to_owned())?;
    let get_region = vtable
        .get_byte_array_region
        .ok_or_else(|| "JNI GetByteArrayRegion unavailable".to_owned())?;
    // SAFETY: `env` and `arr` are valid non-null JNI pointers.
    let len = unsafe { get_len(env, arr) };
    if len <= 0 {
        return Err(format!("{name} length must be > 0, got {len}"));
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` has `len` writable bytes and `jbyte` (`i8`) has identical layout to `u8`.
    unsafe { get_region(env, arr, 0, len, buf.as_mut_ptr().cast::<JByte>()) };
    if let Some(exc_check) = vtable.exception_check {
        // SAFETY: `env` is valid.
        if unsafe { exc_check(env) } != JNI_FALSE {
            return Err(format!(
                "JNI exception during GetByteArrayRegion for {name}"
            ));
        }
    }
    Ok(buf)
}

/// Copies a Java `float[]` into an owned `Vec<f32>` via `GetFloatArrayRegion`.
///
/// # Safety
/// `env` must be valid for `vtable`, and `arr` must be null or a valid JNI `jfloatArray`.
unsafe fn jfloat_array_to_vec(
    env: *mut JniEnv,
    vtable: &JniNativeInterface,
    arr: JFloatArray,
    name: &str,
) -> Result<Vec<f32>, String> {
    if arr.is_null() {
        return Err(format!("{name} must not be null"));
    }
    let get_len = vtable
        .get_array_length
        .ok_or_else(|| "JNI GetArrayLength unavailable".to_owned())?;
    let get_region = vtable
        .get_float_array_region
        .ok_or_else(|| "JNI GetFloatArrayRegion unavailable".to_owned())?;
    // SAFETY: `env` and `arr` are valid non-null JNI pointers.
    let len = unsafe { get_len(env, arr) };
    if len < 0 {
        return Err(format!("{name} length must be >= 0, got {len}"));
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0.0f32; len as usize];
    // SAFETY: `buf` has `len` writable `f32` elements.
    unsafe { get_region(env, arr, 0, len, buf.as_mut_ptr()) };
    if let Some(exc_check) = vtable.exception_check {
        // SAFETY: `env` is valid.
        if unsafe { exc_check(env) } != JNI_FALSE {
            return Err(format!(
                "JNI exception during GetFloatArrayRegion for {name}"
            ));
        }
    }
    Ok(buf)
}

/// Allocates a Java `float[]` populated from a Rust `&[f32]` slice.
///
/// # Safety
/// `env` must be valid for `vtable`.
unsafe fn slice_to_jfloat_array(
    env: *mut JniEnv,
    vtable: &JniNativeInterface,
    values: &[f32],
) -> Result<JFloatArray, String> {
    let new_arr = vtable
        .new_float_array
        .ok_or_else(|| "JNI NewFloatArray unavailable".to_owned())?;
    let set_region = vtable
        .set_float_array_region
        .ok_or_else(|| "JNI SetFloatArrayRegion unavailable".to_owned())?;
    let len = JSize::try_from(values.len())
        .map_err(|_| format!("float array length {} exceeds jsize::MAX", values.len()))?;
    // SAFETY: `env` is valid and `len >= 0`.
    let out = unsafe { new_arr(env, len) };
    if out.is_null() {
        return Err("JNI NewFloatArray returned null".to_owned());
    }
    if len > 0 {
        // SAFETY: `out` has capacity `len` and `values` has `len` readable floats.
        unsafe { set_region(env, out, 0, len, values.as_ptr()) };
        if let Some(exc_check) = vtable.exception_check {
            // SAFETY: `env` is valid.
            if unsafe { exc_check(env) } != JNI_FALSE {
                return Err("JNI exception during SetFloatArrayRegion".to_owned());
            }
        }
    }
    Ok(out)
}

fn handle_to_jlong<T>(value: T) -> JLong {
    Box::into_raw(Box::new(value)) as usize as JLong
}

/// Converts a non-zero JNI `jlong` handle into a borrowed immutable `&T`.
///
/// # Safety
/// If `handle != 0`, it must be a live pointer previously created by the matching `*Create` call.
unsafe fn jlong_to_ref<'a, T>(handle: JLong, name: &str) -> Result<&'a T, String> {
    if handle == 0 {
        return Err(format!("{name} handle must not be 0 (closed or null)"));
    }
    let ptr = handle as usize as *const T;
    // SAFETY: Non-zero checked above; caller guarantees live handle of type `T`.
    unsafe { ref_from_raw(ptr, name) }.map_err(|(_, msg)| msg)
}

/// Converts a non-zero JNI `jlong` handle into a borrowed mutable `&mut T`.
///
/// # Safety
/// If `handle != 0`, it must be a live exclusively-owned pointer created by the matching `*Create`.
unsafe fn jlong_to_mut<'a, T>(handle: JLong, name: &str) -> Result<&'a mut T, String> {
    if handle == 0 {
        return Err(format!("{name} handle must not be 0 (closed or null)"));
    }
    let ptr = handle as usize as *mut T;
    // SAFETY: Non-zero checked above; caller guarantees exclusive live handle of type `T`.
    unsafe { mut_from_raw(ptr, name) }.map_err(|(_, msg)| msg)
}

/// Frees a handle encoded as a JNI `jlong`. Passing `0` is a safe no-op.
///
/// # Safety
/// `handle` must be `0` or a live handle created by the matching `*Create` not yet freed.
unsafe fn free_jlong_handle<T>(handle: JLong) {
    if handle != 0 {
        handle_free(handle as usize as *mut T);
    }
}

// ============================================================================
// Common Diagnostics (`version`, `lastError`)
// ============================================================================

/// JNI binding for `io.tensazoo.nativeffi.TensaZooJni.version(): String`.
///
/// # Safety
/// `env` must be a valid `JNIEnv*` passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_version(
    env: *mut JniEnv,
    _cls: JClass,
) -> JString {
    // SAFETY: Caller (JVM) guarantees `env` is a valid `JNIEnv*`.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            let ver = crate::ffi::VERSION_CSTR.to_str().unwrap_or("0.0.0");
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            string_to_jstring(env, vt, ver)
        })
    }
}

/// JNI binding for `io.tensazoo.nativeffi.TensaZooJni.lastError(): String`.
///
/// # Safety
/// `env` must be a valid `JNIEnv*` passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_lastError(
    env: *mut JniEnv,
    _cls: JClass,
) -> JString {
    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller (JVM) guarantees `env` is a valid `JNIEnv*`.
        let vt = unsafe { jni_vtable(env)? };
        let err = crate::ffi::LAST_ERROR.with(|slot| slot.borrow().to_string_lossy().into_owned());
        // SAFETY: `env` and `vt` are valid for this call.
        unsafe { string_to_jstring(env, vt, &err) }
    })) {
        Ok(Ok(jstr)) => jstr,
        Ok(Err(_)) | Err(_) => ptr::null_mut(),
    }
}

// ============================================================================
// 1. Silero VAD v5 (`vadCreate`, `vadFree`, `vadReset`, `vadProcessChunk`)
// ============================================================================

/// JNI binding for `TensaZooJni.vadCreate(modelBytes: ByteArray): Long`.
///
/// # Safety
/// `env` and `model_bytes` must be valid JNI arguments passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_vadCreate(
    env: *mut JniEnv,
    _cls: JClass,
    model_bytes: JByteArray,
) -> JLong {
    // SAFETY: Caller (JVM) passes valid JNI pointers.
    unsafe {
        catch_jni(env, 0, |vt| {
            // SAFETY: `env`, `vt`, and `model_bytes` are valid JNI arguments.
            let bytes = jbyte_array_to_vec(env, vt, model_bytes, "modelBytes")?;
            let inner =
                SileroVadEngine::from_bytes(&bytes).map_err(|e| format!("silero-vad: {e}"))?;
            Ok(handle_to_jlong(TzSileroVad { inner }))
        })
    }
}

/// JNI binding for `TensaZooJni.vadFree(handle: Long)`.
///
/// # Safety
/// `handle` must be `0` or a live handle returned by `vadCreate` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_vadFree(
    _env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller upholds handle ownership preconditions.
    unsafe { free_jlong_handle::<TzSileroVad>(handle) };
}

/// JNI binding for `TensaZooJni.vadReset(handle: Long)`.
///
/// # Safety
/// `env` must be valid and `handle` must be a live handle returned by `vadCreate`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_vadReset(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller (JVM) passes valid `env` and live `handle`.
    unsafe {
        catch_jni(env, (), |_vt| {
            // SAFETY: Caller guarantees exclusive live `TzSileroVad` handle.
            let vad = jlong_to_mut::<TzSileroVad>(handle, "vad")?;
            vad.inner.reset();
            Ok(())
        });
    }
}

/// JNI binding for `TensaZooJni.vadProcessChunk(handle: Long, pcm: FloatArray): Float`.
///
/// # Safety
/// `env` and `pcm` must be valid JNI arguments and `handle` a live `vadCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_vadProcessChunk(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    pcm: JFloatArray,
) -> JFloat {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, 0.0, |vt| {
            // SAFETY: Caller guarantees exclusive live `TzSileroVad` handle.
            let vad = jlong_to_mut::<TzSileroVad>(handle, "vad")?;
            // SAFETY: `env`, `vt`, and `pcm` are valid JNI arguments.
            let samples = jfloat_array_to_vec(env, vt, pcm, "pcm")?;
            Ok(vad.inner.process_chunk(&samples))
        })
    }
}

// ============================================================================
// 2. BGE-small-zh-v1.5 (`bgeCreate`, `bgeFree`, `bgeDim`, `bgeEmbedText`)
// ============================================================================

/// JNI binding for `TensaZooJni.bgeCreate(modelBytes: ByteArray): Long`.
///
/// # Safety
/// `env` and `model_bytes` must be valid JNI arguments passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_bgeCreate(
    env: *mut JniEnv,
    _cls: JClass,
    model_bytes: JByteArray,
) -> JLong {
    // SAFETY: Caller (JVM) passes valid JNI pointers.
    unsafe {
        catch_jni(env, 0, |vt| {
            // SAFETY: `env`, `vt`, and `model_bytes` are valid JNI arguments.
            let bytes = jbyte_array_to_vec(env, vt, model_bytes, "modelBytes")?;
            let inner = BgeZhEngine::from_bytes(&bytes).map_err(|e| format!("bge-zh: {e}"))?;
            Ok(handle_to_jlong(TzBgeZh { inner }))
        })
    }
}

/// JNI binding for `TensaZooJni.bgeFree(handle: Long)`.
///
/// # Safety
/// `handle` must be `0` or a live handle returned by `bgeCreate` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_bgeFree(
    _env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller upholds handle ownership preconditions.
    unsafe { free_jlong_handle::<TzBgeZh>(handle) };
}

/// JNI binding for `TensaZooJni.bgeDim(handle: Long): Int`.
///
/// # Safety
/// `env` must be valid and `handle` must be a live `bgeCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_bgeDim(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) -> JInt {
    // SAFETY: Caller (JVM) passes valid `env` and live handle.
    unsafe {
        catch_jni(env, 0, |_vt| {
            // SAFETY: Caller guarantees live `TzBgeZh` handle.
            let bge = jlong_to_ref::<TzBgeZh>(handle, "bge")?;
            JInt::try_from(bge.inner.embedding_dim())
                .map_err(|_| "bge embedding_dim overflow".to_owned())
        })
    }
}

/// JNI binding for `TensaZooJni.bgeEmbedText(handle: Long, text: String, maxLen: Int): FloatArray?`.
///
/// # Safety
/// `env` and `text` must be valid JNI arguments and `handle` a live `bgeCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_bgeEmbedText(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    text: JString,
    max_len: JInt,
) -> JFloatArray {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            // SAFETY: Caller guarantees live `TzBgeZh` handle.
            let bge = jlong_to_ref::<TzBgeZh>(handle, "bge")?;
            // SAFETY: `env`, `vt`, and `text` are valid JNI arguments.
            let input = jstring_to_string(env, vt, text, "text")?;
            if max_len < 0 {
                return Err(format!("bge maxLen must be >= 0, got {max_len}"));
            }
            let effective_max = if max_len == 0 { 512 } else { max_len as usize };
            let vec = bge.inner.embed(&input, effective_max);
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            slice_to_jfloat_array(env, vt, &vec)
        })
    }
}

// ============================================================================
// 3. MiniLM-L6-v2 Reranker (`rerankerCreate`, `rerankerFree`, `rerankerScore`)
// ============================================================================

/// JNI binding for `TensaZooJni.rerankerCreate(modelBytes: ByteArray): Long`.
///
/// # Safety
/// `env` and `model_bytes` must be valid JNI arguments passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_rerankerCreate(
    env: *mut JniEnv,
    _cls: JClass,
    model_bytes: JByteArray,
) -> JLong {
    // SAFETY: Caller (JVM) passes valid JNI pointers.
    unsafe {
        catch_jni(env, 0, |vt| {
            // SAFETY: `env`, `vt`, and `model_bytes` are valid JNI arguments.
            let bytes = jbyte_array_to_vec(env, vt, model_bytes, "modelBytes")?;
            let inner = MiniLmRerankerEngine::from_bytes(&bytes)
                .map_err(|e| format!("minilm-reranker: {e}"))?;
            Ok(handle_to_jlong(TzMiniLmReranker { inner }))
        })
    }
}

/// JNI binding for `TensaZooJni.rerankerFree(handle: Long)`.
///
/// # Safety
/// `handle` must be `0` or a live handle returned by `rerankerCreate` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_rerankerFree(
    _env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller upholds handle ownership preconditions.
    unsafe { free_jlong_handle::<TzMiniLmReranker>(handle) };
}

/// JNI binding for `TensaZooJni.rerankerScore(handle: Long, query: String, passage: String, maxLen: Int): FloatArray?`.
///
/// Returns a 2-element `FloatArray` `[logit, sigmoidScore]`.
///
/// # Safety
/// `env`, `query`, and `passage` must be valid JNI arguments and `handle` a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_rerankerScore(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    query: JString,
    passage: JString,
    max_len: JInt,
) -> JFloatArray {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            // SAFETY: Caller guarantees live `TzMiniLmReranker` handle.
            let rr = jlong_to_ref::<TzMiniLmReranker>(handle, "reranker")?;
            // SAFETY: `env`, `vt`, `query`, and `passage` are valid JNI arguments.
            let q = jstring_to_string(env, vt, query, "query")?;
            // SAFETY: `env`, `vt`, and `passage` are valid JNI arguments.
            let p = jstring_to_string(env, vt, passage, "passage")?;
            if max_len < 0 {
                return Err(format!("reranker maxLen must be >= 0, got {max_len}"));
            }
            let effective_max = if max_len == 0 {
                rr.inner.max_pos()
            } else {
                max_len as usize
            };
            let logit = rr.inner.score(&q, &p, effective_max);
            let score = MiniLmRerankerEngine::sigmoid(logit);
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            slice_to_jfloat_array(env, vt, &[logit, score])
        })
    }
}

// ============================================================================
// 4. OpenMed-PII 33M (`piiCreate`, `piiFree`, `piiDetectJson`, `piiRedactJson`)
// ============================================================================

/// JNI binding for `TensaZooJni.piiCreate(modelBytes: ByteArray): Long`.
///
/// # Safety
/// `env` and `model_bytes` must be valid JNI arguments passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_piiCreate(
    env: *mut JniEnv,
    _cls: JClass,
    model_bytes: JByteArray,
) -> JLong {
    // SAFETY: Caller (JVM) passes valid JNI pointers.
    unsafe {
        catch_jni(env, 0, |vt| {
            // SAFETY: `env`, `vt`, and `model_bytes` are valid JNI arguments.
            let bytes = jbyte_array_to_vec(env, vt, model_bytes, "modelBytes")?;
            let inner =
                OpenMedPiiEngine::from_bytes(&bytes).map_err(|e| format!("openmed-pii: {e}"))?;
            Ok(handle_to_jlong(TzPiiHandle { inner }))
        })
    }
}

/// JNI binding for `TensaZooJni.piiFree(handle: Long)`.
///
/// # Safety
/// `handle` must be `0` or a live handle returned by `piiCreate` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_piiFree(
    _env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller upholds handle ownership preconditions.
    unsafe { free_jlong_handle::<TzPiiHandle>(handle) };
}

/// JNI binding for `TensaZooJni.piiDetectJson(handle: Long, text: String, minScore: Float): String?`.
///
/// # Safety
/// `env` and `text` must be valid JNI arguments and `handle` a live `piiCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_piiDetectJson(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    text: JString,
    min_score: JFloat,
) -> JString {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            // SAFETY: Caller guarantees live `TzPiiHandle`.
            let pii = jlong_to_ref::<TzPiiHandle>(handle, "pii")?;
            // SAFETY: `env`, `vt`, and `text` are valid JNI arguments.
            let input = jstring_to_string(env, vt, text, "text")?;
            validate_pii_min_score(min_score).map_err(|(_, msg)| msg)?;
            let json = pii.inner.detect_json(&input, min_score);
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            string_to_jstring(env, vt, &json)
        })
    }
}

/// JNI binding for `TensaZooJni.piiRedactJson(handle: Long, text: String, minScore: Float, maskStyle: Int): String?`.
///
/// # Safety
/// `env` and `text` must be valid JNI arguments and `handle` a live `piiCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_piiRedactJson(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    text: JString,
    min_score: JFloat,
    mask_style: JInt,
) -> JString {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            // SAFETY: Caller guarantees live `TzPiiHandle`.
            let pii = jlong_to_ref::<TzPiiHandle>(handle, "pii")?;
            // SAFETY: `env`, `vt`, and `text` are valid JNI arguments.
            let input = jstring_to_string(env, vt, text, "text")?;
            validate_pii_min_score(min_score).map_err(|(_, msg)| msg)?;
            let style = parse_pii_mask_style(mask_style).map_err(|(_, msg)| msg)?;
            let json = pii.inner.redact_json(&input, min_score, style);
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            string_to_jstring(env, vt, &json)
        })
    }
}

// ============================================================================
// 5. Moonshine-Tiny 27M (`moonshineCreate`, `moonshineFree`, `moonshineTranscribe`)
// ============================================================================

/// JNI binding for `TensaZooJni.moonshineCreate(modelBytes: ByteArray): Long`.
///
/// # Safety
/// `env` and `model_bytes` must be valid JNI arguments passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_moonshineCreate(
    env: *mut JniEnv,
    _cls: JClass,
    model_bytes: JByteArray,
) -> JLong {
    // SAFETY: Caller (JVM) passes valid JNI pointers.
    unsafe {
        catch_jni(env, 0, |vt| {
            // SAFETY: `env`, `vt`, and `model_bytes` are valid JNI arguments.
            let bytes = jbyte_array_to_vec(env, vt, model_bytes, "modelBytes")?;
            let inner =
                MoonshineEngine::from_bytes(&bytes).map_err(|e| format!("moonshine-tiny: {e}"))?;
            Ok(handle_to_jlong(TzMoonshineHandle { inner }))
        })
    }
}

/// JNI binding for `TensaZooJni.moonshineFree(handle: Long)`.
///
/// # Safety
/// `handle` must be `0` or a live handle returned by `moonshineCreate` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_moonshineFree(
    _env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller upholds handle ownership preconditions.
    unsafe { free_jlong_handle::<TzMoonshineHandle>(handle) };
}

/// JNI binding for `TensaZooJni.moonshineTranscribe(handle: Long, pcm16khz: FloatArray, maxTokens: Int): String?`.
///
/// # Safety
/// `env` and `pcm_16khz` must be valid JNI arguments and `handle` a live `moonshineCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_moonshineTranscribe(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    pcm_16khz: JFloatArray,
    max_tokens: JInt,
) -> JString {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            // SAFETY: Caller guarantees live `TzMoonshineHandle`.
            let asr = jlong_to_ref::<TzMoonshineHandle>(handle, "moonshine")?;
            // SAFETY: `env`, `vt`, and `pcm_16khz` are valid JNI arguments.
            let pcm = jfloat_array_to_vec(env, vt, pcm_16khz, "pcm16khz")?;
            if max_tokens < 0 {
                return Err(format!(
                    "moonshine maxTokens must be >= 0, got {max_tokens}"
                ));
            }
            let text = asr.inner.transcribe_16khz(&pcm, max_tokens as usize);
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            string_to_jstring(env, vt, &text)
        })
    }
}

// ============================================================================
// 6. SmolLM2-135M-Instruct (`smollm2Create`, `smollm2Free`, `smollm2Reset`, `smollm2Chat`)
// ============================================================================

/// JNI binding for `TensaZooJni.smollm2Create(modelBytes: ByteArray): Long`.
///
/// # Safety
/// `env` and `model_bytes` must be valid JNI arguments passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_smollm2Create(
    env: *mut JniEnv,
    _cls: JClass,
    model_bytes: JByteArray,
) -> JLong {
    // SAFETY: Caller (JVM) passes valid JNI pointers.
    unsafe {
        catch_jni(env, 0, |vt| {
            // SAFETY: `env`, `vt`, and `model_bytes` are valid JNI arguments.
            let bytes = jbyte_array_to_vec(env, vt, model_bytes, "modelBytes")?;
            let inner = SmolLm2Engine::from_bytes(&bytes).map_err(|e| format!("smollm2: {e}"))?;
            Ok(handle_to_jlong(TzSmolLm2 { inner }))
        })
    }
}

/// JNI binding for `TensaZooJni.smollm2Free(handle: Long)`.
///
/// # Safety
/// `handle` must be `0` or a live handle returned by `smollm2Create` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_smollm2Free(
    _env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller upholds handle ownership preconditions.
    unsafe { free_jlong_handle::<TzSmolLm2>(handle) };
}

/// JNI binding for `TensaZooJni.smollm2Reset(handle: Long)`.
///
/// # Safety
/// `env` must be valid and `handle` must be a live `smollm2Create` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_smollm2Reset(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller (JVM) passes valid `env` and live handle.
    unsafe {
        catch_jni(env, (), |_vt| {
            // SAFETY: Caller guarantees exclusive live `TzSmolLm2` handle.
            let smol = jlong_to_mut::<TzSmolLm2>(handle, "smollm2")?;
            smol.inner.reset();
            Ok(())
        });
    }
}

/// JNI binding for `TensaZooJni.smollm2Chat(handle, systemPrompt, userPrompt, maxNewTokens, temperature, topK, topP, seed): String?`.
///
/// # Safety
/// `env`, `system_prompt` (nullable), and `user_prompt` must be valid JNI arguments and `handle`
/// a live exclusively-owned `smollm2Create` handle.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_smollm2Chat(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    system_prompt: JString,
    user_prompt: JString,
    max_new_tokens: JInt,
    temperature: JFloat,
    top_k: JInt,
    top_p: JFloat,
    seed: JLong,
) -> JString {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            // SAFETY: Caller guarantees exclusive live `TzSmolLm2` handle.
            let smol = jlong_to_mut::<TzSmolLm2>(handle, "smollm2")?;
            // SAFETY: `env`, `vt`, and `system_prompt` are valid JNI arguments.
            let system = opt_jstring_to_string(env, vt, system_prompt, "systemPrompt")?;
            // SAFETY: `env`, `vt`, and `user_prompt` are valid JNI arguments.
            let user = jstring_to_string(env, vt, user_prompt, "userPrompt")?;
            if max_new_tokens < 0 {
                return Err(format!(
                    "smollm2 maxNewTokens must be >= 0, got {max_new_tokens}"
                ));
            }
            if top_k < 0 {
                return Err(format!("smollm2 topK must be >= 0, got {top_k}"));
            }
            validate_sampling_params("smollm2", temperature, top_p).map_err(|(_, msg)| msg)?;
            let (reply, _) = smollm2_run_turn(
                &mut smol.inner,
                system.as_deref(),
                &user,
                max_new_tokens as usize,
                temperature,
                top_k as usize,
                top_p,
                seed as u64,
                |_| true,
            );
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            string_to_jstring(env, vt, &reply)
        })
    }
}

// ============================================================================
// 7. Glossa EN->ZH (`glossaCreate`, `glossaFree`, `glossaLoadLexicon`, `glossaTranslate`)
// ============================================================================

/// JNI binding for `TensaZooJni.glossaCreate(modelBytes: ByteArray, vocabJsonBytes: ByteArray): Long`.
///
/// # Safety
/// `env`, `model_bytes`, and `vocab_json_bytes` must be valid JNI arguments passed by the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_glossaCreate(
    env: *mut JniEnv,
    _cls: JClass,
    model_bytes: JByteArray,
    vocab_json_bytes: JByteArray,
) -> JLong {
    // SAFETY: Caller (JVM) passes valid JNI pointers.
    unsafe {
        catch_jni(env, 0, |vt| {
            // SAFETY: `env`, `vt`, and `model_bytes` are valid JNI arguments.
            let glm = jbyte_array_to_vec(env, vt, model_bytes, "modelBytes")?;
            // SAFETY: `env`, `vt`, and `vocab_json_bytes` are valid JNI arguments.
            let vocab_bytes = jbyte_array_to_vec(env, vt, vocab_json_bytes, "vocabJsonBytes")?;
            let vocab_json = std::str::from_utf8(&vocab_bytes)
                .map_err(|e| format!("glossa: vocabJsonBytes is not valid UTF-8: {e}"))?;
            let weights = PackedGlossaWeights::from_glm_bytes(&glm)
                .map_err(|e| format!("glossa: failed to load .glm weights: {e}"))?;
            let tokenizer = GlossaTokenizer::from_vocab_json(vocab_json, weights.config.vocab_size)
                .map_err(|e| format!("glossa: failed to parse vocab json: {e}"))?;
            let inner = GlossaEngine::from_packed(weights, tokenizer, GlossaLexicon::default());
            Ok(handle_to_jlong(TzGlossa { inner }))
        })
    }
}

/// JNI binding for `TensaZooJni.glossaFree(handle: Long)`.
///
/// # Safety
/// `handle` must be `0` or a live handle returned by `glossaCreate` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_glossaFree(
    _env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
) {
    // SAFETY: Caller upholds handle ownership preconditions.
    unsafe { free_jlong_handle::<TzGlossa>(handle) };
}

/// JNI binding for `TensaZooJni.glossaLoadLexicon(handle: Long, lexiconBytes: ByteArray)`.
///
/// # Safety
/// `env` and `lexicon_bytes` must be valid JNI arguments and `handle` a live `glossaCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_glossaLoadLexicon(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    lexicon_bytes: JByteArray,
) {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, (), |vt| {
            // SAFETY: Caller guarantees exclusive live `TzGlossa` handle.
            let glossa = jlong_to_mut::<TzGlossa>(handle, "glossa")?;
            // SAFETY: `env`, `vt`, and `lexicon_bytes` are valid JNI arguments.
            let glx = jbyte_array_to_vec(env, vt, lexicon_bytes, "lexiconBytes")?;
            let lexicon =
                GlossaLexicon::from_bytes(&glx).map_err(|e| format!("glossa lexicon: {e}"))?;
            let weights = glossa.inner.weights().clone();
            let tokenizer = glossa.inner.tokenizer().clone();
            glossa.inner = GlossaEngine::from_packed(weights, tokenizer, lexicon);
            Ok(())
        });
    }
}

/// JNI binding for `TensaZooJni.glossaTranslate(handle: Long, text: String): String?`.
///
/// # Safety
/// `env` and `text` must be valid JNI arguments and `handle` a live `glossaCreate` handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_tensazoo_nativeffi_TensaZooJni_glossaTranslate(
    env: *mut JniEnv,
    _cls: JClass,
    handle: JLong,
    text: JString,
) -> JString {
    // SAFETY: Caller (JVM) passes valid JNI pointers and live handle.
    unsafe {
        catch_jni(env, ptr::null_mut(), |vt| {
            // SAFETY: Caller guarantees live `TzGlossa` handle.
            let glossa = jlong_to_ref::<TzGlossa>(handle, "glossa")?;
            // SAFETY: `env`, `vt`, and `text` are valid JNI arguments.
            let input = jstring_to_string(env, vt, text, "text")?;
            let translated = glossa_translate_inner(&glossa.inner, &input);
            // SAFETY: `env` and `vt` are validated by `catch_jni`.
            string_to_jstring(env, vt, &translated)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::mem::{offset_of, size_of};

    use super::*;

    thread_local! {
        static MOCK_EXCEPTION: RefCell<Option<String>> = const { RefCell::new(None) };
    }

    fn take_mock_exception() -> Option<String> {
        MOCK_EXCEPTION.with(|slot| slot.borrow_mut().take())
    }

    fn clear_mock_exception() {
        let _ = take_mock_exception();
    }

    unsafe extern "system" fn mock_find_class(_env: *mut JniEnv, _name: *const c_char) -> JClass {
        std::ptr::dangling_mut::<c_void>()
    }

    unsafe extern "system" fn mock_throw_new(
        _env: *mut JniEnv,
        _cls: JClass,
        msg: *const c_char,
    ) -> JInt {
        // SAFETY: `msg` is a valid NUL-terminated C string passed by `throw_runtime_exception`.
        let text = unsafe { CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned();
        MOCK_EXCEPTION.with(|slot| {
            *slot.borrow_mut() = Some(text);
        });
        0
    }

    unsafe extern "system" fn mock_delete_local_ref(_env: *mut JniEnv, _obj: JObject) {}

    unsafe extern "system" fn mock_new_string_utf(
        _env: *mut JniEnv,
        utf: *const c_char,
    ) -> JString {
        // SAFETY: `utf` is a valid NUL-terminated C string.
        let s = unsafe { CStr::from_ptr(utf) }
            .to_string_lossy()
            .into_owned();
        Box::into_raw(Box::new(s)).cast::<c_void>()
    }

    unsafe extern "system" fn mock_get_array_length(_env: *mut JniEnv, arr: JArray) -> JSize {
        if arr.is_null() {
            return 0;
        }
        // SAFETY: Test passes `Box<Vec<u8>>` pointers as mock `JByteArray`.
        let vec = unsafe { &*(arr.cast::<Vec<u8>>()) };
        vec.len() as JSize
    }

    unsafe extern "system" fn mock_get_byte_array_region(
        _env: *mut JniEnv,
        arr: JByteArray,
        start: JSize,
        len: JSize,
        buf: *mut JByte,
    ) {
        // SAFETY: Test passes valid `Vec<u8>` and writable `buf` of `len` bytes.
        let vec = unsafe { &*(arr.cast::<Vec<u8>>()) };
        let src = &vec[start as usize..(start + len) as usize];
        // SAFETY: `buf` is writable for `len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), buf.cast::<u8>(), len as usize);
        }
    }

    unsafe extern "system" fn mock_exception_check(_env: *mut JniEnv) -> JBoolean {
        MOCK_EXCEPTION.with(|slot| u8::from(slot.borrow().is_some()))
    }

    fn build_mock_vtable() -> JniNativeInterface {
        JniNativeInterface {
            _pad0: [ptr::null(); 6],
            find_class: Some(mock_find_class),
            _pad1: [ptr::null(); 7],
            throw_new: Some(mock_throw_new),
            _pad2: [ptr::null(); 8],
            delete_local_ref: Some(mock_delete_local_ref),
            _pad3: [ptr::null(); 143],
            new_string_utf: Some(mock_new_string_utf),
            get_string_utf_length: None,
            get_string_utf_chars: None,
            release_string_utf_chars: None,
            get_array_length: Some(mock_get_array_length),
            _pad4: [ptr::null(); 9],
            new_float_array: None,
            _pad5: [ptr::null(); 18],
            get_byte_array_region: Some(mock_get_byte_array_region),
            _pad6: [ptr::null(); 4],
            get_float_array_region: None,
            _pad7: [ptr::null(); 7],
            set_float_array_region: None,
            _pad8: [ptr::null(); 14],
            exception_check: Some(mock_exception_check),
        }
    }

    #[test]
    fn jni_vtable_offsets_match_spec() {
        let ptr_sz = size_of::<*const c_void>();
        assert_eq!(offset_of!(JniNativeInterface, find_class), 6 * ptr_sz);
        assert_eq!(offset_of!(JniNativeInterface, throw_new), 14 * ptr_sz);
        assert_eq!(
            offset_of!(JniNativeInterface, delete_local_ref),
            23 * ptr_sz
        );
        assert_eq!(offset_of!(JniNativeInterface, new_string_utf), 167 * ptr_sz);
        assert_eq!(
            offset_of!(JniNativeInterface, get_string_utf_length),
            168 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, get_string_utf_chars),
            169 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, release_string_utf_chars),
            170 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, get_array_length),
            171 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, new_float_array),
            181 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, get_byte_array_region),
            200 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, get_float_array_region),
            205 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, set_float_array_region),
            213 * ptr_sz
        );
        assert_eq!(
            offset_of!(JniNativeInterface, exception_check),
            228 * ptr_sz
        );
    }

    #[test]
    fn jni_version_and_error_handling_work_via_mock_env() {
        clear_mock_exception();
        let vtable = build_mock_vtable();
        let mut env: JniEnv = &raw const vtable;
        let env_ptr: *mut JniEnv = &raw mut env;

        // SAFETY: `env_ptr` points to a valid mock `JniNativeInterface`.
        let ver_obj =
            unsafe { Java_io_tensazoo_nativeffi_TensaZooJni_version(env_ptr, ptr::null_mut()) };
        assert!(!ver_obj.is_null());
        // SAFETY: `mock_new_string_utf` allocates `Box<String>`.
        let ver = unsafe { *Box::from_raw(ver_obj.cast::<String>()) };
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));
        assert!(take_mock_exception().is_none());

        // Invalid magic bytes through JNI must return 0 and throw a Java RuntimeException.
        let mut bad = b"BADMAGIC1234".to_vec();
        let bad_ptr = (&raw mut bad).cast::<c_void>();

        // SAFETY: `env_ptr` and `bad_ptr` satisfy mock JNI preconditions.
        unsafe {
            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_vadCreate(env_ptr, ptr::null_mut(), bad_ptr),
                0
            );
            assert!(
                take_mock_exception()
                    .unwrap_or_default()
                    .contains("silero-vad")
            );

            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_bgeCreate(env_ptr, ptr::null_mut(), bad_ptr),
                0
            );
            assert!(take_mock_exception().unwrap_or_default().contains("bge-zh"));

            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_rerankerCreate(
                    env_ptr,
                    ptr::null_mut(),
                    bad_ptr
                ),
                0
            );
            assert!(
                take_mock_exception()
                    .unwrap_or_default()
                    .contains("minilm-reranker")
            );

            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_piiCreate(env_ptr, ptr::null_mut(), bad_ptr),
                0
            );
            assert!(
                take_mock_exception()
                    .unwrap_or_default()
                    .contains("openmed-pii")
            );

            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_moonshineCreate(
                    env_ptr,
                    ptr::null_mut(),
                    bad_ptr
                ),
                0
            );
            assert!(
                take_mock_exception()
                    .unwrap_or_default()
                    .contains("moonshine-tiny")
            );

            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_smollm2Create(
                    env_ptr,
                    ptr::null_mut(),
                    bad_ptr
                ),
                0
            );
            assert!(
                take_mock_exception()
                    .unwrap_or_default()
                    .contains("smollm2")
            );

            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_glossaCreate(
                    env_ptr,
                    ptr::null_mut(),
                    bad_ptr,
                    bad_ptr
                ),
                0
            );
            assert!(take_mock_exception().unwrap_or_default().contains("glossa"));

            // Freeing 0 handles must be safe no-ops across all JNI models.
            Java_io_tensazoo_nativeffi_TensaZooJni_vadFree(env_ptr, ptr::null_mut(), 0);
            Java_io_tensazoo_nativeffi_TensaZooJni_bgeFree(env_ptr, ptr::null_mut(), 0);
            Java_io_tensazoo_nativeffi_TensaZooJni_rerankerFree(env_ptr, ptr::null_mut(), 0);
            Java_io_tensazoo_nativeffi_TensaZooJni_piiFree(env_ptr, ptr::null_mut(), 0);
            Java_io_tensazoo_nativeffi_TensaZooJni_moonshineFree(env_ptr, ptr::null_mut(), 0);
            Java_io_tensazoo_nativeffi_TensaZooJni_smollm2Free(env_ptr, ptr::null_mut(), 0);
            Java_io_tensazoo_nativeffi_TensaZooJni_glossaFree(env_ptr, ptr::null_mut(), 0);

            // Null/zero handle calls throw RuntimeException cleanly.
            assert_eq!(
                Java_io_tensazoo_nativeffi_TensaZooJni_bgeDim(env_ptr, ptr::null_mut(), 0),
                0
            );
            assert!(take_mock_exception().unwrap_or_default().contains("handle"));

            // lastError reflects the recorded error string.
            let err_obj =
                Java_io_tensazoo_nativeffi_TensaZooJni_lastError(env_ptr, ptr::null_mut());
            assert!(!err_obj.is_null());
            let err_str = *Box::from_raw(err_obj.cast::<String>());
            assert!(err_str.contains("handle"));
        }
    }
}
