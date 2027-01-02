//! Cross-platform C / Swift / Kotlin Native FFI SDK for pure-Rust `tensa-zoo` edge AI engines.
//!
//! This crate intentionally lives outside the root Cargo workspace (`exclude = ["sdk/native"]`)
//! so that all core model crates and `tensa-zoo-rt` remain 100% `#![forbid(unsafe_code)]`, while
//! this thin FFI boundary enforces `#![deny(clippy::undocumented_unsafe_blocks)]`, wraps every
//! `extern "C"` entrypoint in [`std::panic::catch_unwind`], validates all raw pointers and buffer
//! bounds, and exposes thread-local error messages via [`tz_last_error`].
//!
//! Exposes 15 pure-Rust edge AI engines:
//! 1. Silero VAD v5 (`tz_vad_*`)
//! 2. GTCRN Speech Enhancement (`tz_gtcrn_*`)
//! 3. OpenWakeWord KWS (`tz_oww_*`)
//! 4. BGE-small-zh-v1.5 Embeddings (`tz_bge_*`)
//! 5. YuNet Face Detection (`tz_yunet_*`)
//! 6. Real-ESRGAN General x4v3 (`tz_esrgan_*`)
//! 7. TinyStories-33M Causal LM (`tz_tinystories_*`)
//! 8. SmolLM2-135M-Instruct Chat LLM (`tz_smollm2_*`)
//! 9. Glossa EN->ZH Markdown Translator (`tz_glossa_*`)
//! 10. PP-OCRv5 Mobile Bilingual OCR (`tz_ppocr_*`)
//! 11. TinyASR Bilingual ASR (`tz_tinyasr_*`)
//! 12. Chotu-TTS Streaming Speech Synthesis (`tz_chotu_tts_*`)
//! 13. MiniLM-L6-v2 Cross-Encoder Reranker (`tz_reranker_*`)
//! 14. Moonshine-Tiny 27M English ASR (`tz_moonshine_*`)
//! 15. OpenMed-PII 33M 54-Class Privacy Redaction (`tz_pii_*`)

#![deny(clippy::undocumented_unsafe_blocks)]

mod audio;
mod ffi;
#[cfg(feature = "jni")]
pub mod jni;
mod nlp;
mod vision;

use std::ffi::c_char;
use std::panic::catch_unwind;

pub use audio::{
    TzChotuTts, TzGtcrn, TzMoonshineHandle, TzOpenWakeWord, TzSileroVad, TzTinyAsr,
    tz_chotu_tts_create, tz_chotu_tts_free, tz_chotu_tts_reset, tz_chotu_tts_sample_rate,
    tz_chotu_tts_synthesize, tz_gtcrn_create, tz_gtcrn_denoise_pcm, tz_gtcrn_free, tz_gtcrn_reset,
    tz_moonshine_create, tz_moonshine_free, tz_moonshine_transcribe, tz_oww_create, tz_oww_free,
    tz_oww_process_pcm, tz_oww_reset, tz_oww_wake_word_count, tz_oww_wake_word_name,
    tz_tinyasr_create, tz_tinyasr_free, tz_tinyasr_transcribe, tz_vad_create, tz_vad_free,
    tz_vad_process_chunk, tz_vad_reset,
};
pub use ffi::TzStatus;
pub use nlp::{
    TzBgeZh, TzGlossa, TzMiniLmReranker, TzPiiHandle, TzSmolLm2, TzTinyStories, TzTokenCallback,
    tz_bge_create, tz_bge_dim, tz_bge_embed_text, tz_bge_free, tz_glossa_create, tz_glossa_free,
    tz_glossa_load_lexicon, tz_glossa_translate, tz_pii_create, tz_pii_detect_json, tz_pii_free,
    tz_pii_redact_json, tz_reranker_create, tz_reranker_free, tz_reranker_score, tz_smollm2_chat,
    tz_smollm2_chat_stream, tz_smollm2_create, tz_smollm2_free, tz_smollm2_reset,
    tz_tinystories_create, tz_tinystories_free, tz_tinystories_generate,
};
pub use vision::{
    TzFaceBox, TzPpOcr, TzRealEsrgan, TzYuNet, tz_esrgan_create, tz_esrgan_free, tz_esrgan_scale,
    tz_esrgan_upscale_rgba, tz_ppocr_create, tz_ppocr_free, tz_ppocr_recognize_rgba,
    tz_yunet_create, tz_yunet_detect_rgba, tz_yunet_free,
};

// ============================================================================
// Common Diagnostics
// ============================================================================

/// Returns a static NUL-terminated library version string (e.g. `"0.4.0"`).
#[unsafe(no_mangle)]
pub extern "C" fn tz_version() -> *const c_char {
    ffi::VERSION_CSTR.as_ptr()
}

/// Returns the thread-local NUL-terminated UTF-8 error message from the last failed `tz_*` call,
/// or an empty string `""` if no error is active on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn tz_last_error() -> *const c_char {
    catch_unwind(|| ffi::LAST_ERROR.with(|slot| slot.borrow().as_ptr()))
        .unwrap_or(ffi::EMPTY_CSTR.as_ptr())
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, c_int, c_void};
    use std::ptr;

    use super::*;
    use crate::ffi::{FfiResult, SplitMix64, catch_ffi};

    fn last_error_str() -> String {
        let ptr = tz_last_error();
        assert!(!ptr.is_null());
        // SAFETY: `tz_last_error` always returns a valid NUL-terminated UTF-8 string.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    unsafe extern "C" fn dummy_token_cb(
        _token_utf8: *const c_char,
        _token_len: usize,
        _user_data: *mut c_void,
    ) -> c_int {
        1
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
    fn splitmix64_stays_in_unit_interval() {
        let mut rng = SplitMix64::new(42);
        for _ in 0..128 {
            let u = rng.next_u01();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn null_and_invalid_headers_set_last_error_for_all_15_models() {
        let bad = b"BADMAGIC1234";
        let dummy_vocab = b"{}";
        let mut moonshine_out: *mut TzMoonshineHandle = ptr::null_mut();
        let mut pii_out: *mut TzPiiHandle = ptr::null_mut();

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

            assert!(tz_smollm2_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("smollm2"));

            assert!(tz_glossa_create(ptr::null(), 8, dummy_vocab.as_ptr(), 2).is_null());
            assert!(last_error_str().contains("null"));

            assert!(
                tz_glossa_create(
                    bad.as_ptr(),
                    bad.len(),
                    dummy_vocab.as_ptr(),
                    dummy_vocab.len()
                )
                .is_null()
            );
            assert!(last_error_str().contains("glossa"));

            assert!(tz_ppocr_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("pp-ocrv5"));

            assert!(tz_tinyasr_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("tinyasr"));

            assert!(tz_chotu_tts_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("chotu-tts"));

            assert!(tz_reranker_create(bad.as_ptr(), bad.len()).is_null());
            assert!(last_error_str().contains("minilm-reranker"));

            assert_eq!(
                tz_moonshine_create(bad.as_ptr(), bad.len(), ptr::null_mut()),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_moonshine_create(ptr::null(), 16, &mut moonshine_out),
                TzStatus::ErrNullPtr
            );
            assert!(moonshine_out.is_null());
            assert_eq!(
                tz_moonshine_create(bad.as_ptr(), bad.len(), &mut moonshine_out),
                TzStatus::ErrModelLoad
            );
            assert!(moonshine_out.is_null());
            assert!(last_error_str().contains("moonshine-tiny"));

            assert_eq!(
                tz_pii_create(bad.as_ptr(), bad.len(), ptr::null_mut()),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_pii_create(ptr::null(), 16, &mut pii_out),
                TzStatus::ErrNullPtr
            );
            assert!(pii_out.is_null());
            assert_eq!(
                tz_pii_create(bad.as_ptr(), bad.len(), &mut pii_out),
                TzStatus::ErrModelLoad
            );
            assert!(pii_out.is_null());
            assert!(last_error_str().contains("openmed-pii"));

            // Freeing null pointers must be safe no-ops for all 15 handles.
            tz_vad_free(ptr::null_mut());
            tz_gtcrn_free(ptr::null_mut());
            tz_oww_free(ptr::null_mut());
            tz_bge_free(ptr::null_mut());
            tz_yunet_free(ptr::null_mut());
            tz_esrgan_free(ptr::null_mut());
            tz_tinystories_free(ptr::null_mut());
            tz_smollm2_free(ptr::null_mut());
            tz_glossa_free(ptr::null_mut());
            tz_ppocr_free(ptr::null_mut());
            tz_tinyasr_free(ptr::null_mut());
            tz_chotu_tts_free(ptr::null_mut());
            tz_reranker_free(ptr::null_mut());
            tz_moonshine_free(ptr::null_mut());
            tz_pii_free(ptr::null_mut());
        }
    }

    #[test]
    fn null_handle_operations_fail_cleanly_for_all_15_models() {
        let mut prob = 0.0f32;
        let mut logit = 0.0f32;
        let mut score = 0.0f32;
        let mut count = 0usize;
        let mut written = 0usize;
        let mut out_f32 = [0.0f32; 4];
        let mut out_u8 = [0u8; 16];
        let phonemes = [50u32, 83, 54, 31];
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
            assert_eq!(tz_smollm2_reset(ptr::null_mut()), TzStatus::ErrNullPtr);
            assert_eq!(
                tz_smollm2_chat(
                    ptr::null_mut(),
                    ptr::null(),
                    c"Hello".as_ptr(),
                    8,
                    0.0,
                    1,
                    1.0,
                    42,
                    out_text.as_mut_ptr(),
                    out_text.len(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_smollm2_chat_stream(
                    ptr::null_mut(),
                    ptr::null(),
                    c"Hello".as_ptr(),
                    8,
                    0.0,
                    1,
                    1.0,
                    42,
                    Some(dummy_token_cb),
                    ptr::null_mut(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_glossa_load_lexicon(ptr::null_mut(), out_u8.as_ptr(), 4),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_glossa_translate(
                    ptr::null(),
                    c"Hello world.".as_ptr(),
                    out_text.as_mut_ptr(),
                    out_text.len(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_ppocr_recognize_rgba(
                    ptr::null(),
                    out_u8.as_ptr(),
                    16,
                    2,
                    2,
                    out_text.as_mut_ptr(),
                    out_text.len(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_tinyasr_transcribe(
                    ptr::null(),
                    out_f32.as_ptr(),
                    4,
                    0,
                    1,
                    out_text.as_mut_ptr(),
                    out_text.len(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(tz_chotu_tts_sample_rate(ptr::null()), 0);
            assert_eq!(tz_chotu_tts_reset(ptr::null_mut()), TzStatus::ErrNullPtr);
            assert_eq!(
                tz_chotu_tts_synthesize(
                    ptr::null_mut(),
                    phonemes.as_ptr(),
                    phonemes.len(),
                    ptr::null(),
                    0,
                    0,
                    out_f32.as_mut_ptr(),
                    out_f32.len(),
                    &mut written
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_reranker_score(
                    ptr::null(),
                    c"rust".as_ptr(),
                    c"wasm".as_ptr(),
                    128,
                    &mut logit,
                    &mut score
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_moonshine_transcribe(
                    ptr::null(),
                    out_f32.as_ptr(),
                    out_f32.len(),
                    0,
                    out_text.as_mut_ptr(),
                    out_text.len(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_pii_detect_json(
                    ptr::null(),
                    c"john@example.com".as_ptr(),
                    0.5,
                    out_text.as_mut_ptr(),
                    out_text.len(),
                    &mut count
                ),
                TzStatus::ErrNullPtr
            );
            assert_eq!(
                tz_pii_redact_json(
                    ptr::null(),
                    c"john@example.com".as_ptr(),
                    0.5,
                    0,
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
        let status = catch_ffi(|| -> FfiResult<()> {
            panic!("synthetic panic check");
        });
        assert_eq!(status, TzStatus::ErrPanic);
        assert!(last_error_str().contains("synthetic panic check"));
    }
}
