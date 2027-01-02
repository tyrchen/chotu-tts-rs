//! Audio & speech FFI entrypoints:
//! - Silero VAD v5 (`tz_vad_*`)
//! - GTCRN Speech Enhancement (`tz_gtcrn_*`)
//! - OpenWakeWord KWS (`tz_oww_*`)
//! - TinyASR Bilingual ASR (`tz_tinyasr_*`)
//! - Chotu-TTS Streaming Speech Synthesis (`tz_chotu_tts_*`)
//! - Moonshine-Tiny 27M English ASR (`tz_moonshine_*`)

use std::ffi::c_char;

use chotu_tts_core::{ChotuStreamEngine, VOICE_DIM, weights::FS as CHOTU_SAMPLE_RATE};
use gtcrn_core::GtcrnEngine;
use moonshine_tiny_core::MoonshineEngine;
use openwakeword_core::OpenWakeWordEngine;
use silero_vad_core::SileroVadEngine;
use tinyasr_core::{AsrDecodeOptions, TinyAsrEngine};

use crate::ffi::{
    TzStatus, catch_ffi, ffi_u32, ffi_usize, handle_create_from_bytes,
    handle_create_out_from_bytes, handle_free, mut_from_raw, precheck_out_buf, ref_from_raw,
    slice_from_raw, slice_from_raw_mut, write_opt, write_utf8_out,
};

/// Opaque FFI handle wrapping [`SileroVadEngine`].
#[derive(Debug)]
pub struct TzSileroVad {
    pub(crate) inner: SileroVadEngine,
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

/// Opaque FFI handle wrapping [`TinyAsrEngine`].
#[derive(Debug)]
pub struct TzTinyAsr {
    inner: TinyAsrEngine,
}

/// Opaque FFI handle wrapping [`ChotuStreamEngine`].
#[derive(Debug)]
pub struct TzChotuTts {
    inner: ChotuStreamEngine,
}

/// Opaque FFI handle wrapping [`MoonshineEngine`].
#[derive(Debug)]
pub struct TzMoonshineHandle {
    pub(crate) inner: MoonshineEngine,
}

// ============================================================================
// 1. Silero VAD v5 (silero-vad-core)
// ============================================================================

/// Creates a Silero VAD v5 handle from an in-memory `.svad` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_vad_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzSileroVad {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "silero-vad", |bytes| {
            SileroVadEngine::from_bytes(bytes).map(|inner| TzSileroVad { inner })
        })
    }
}

/// Frees a [`TzSileroVad`] handle created by [`tz_vad_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_vad_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_vad_free(handle: *mut TzSileroVad) {
    handle_free(handle);
}

/// Resets internal LSTM state and 64-sample lookback context on a [`TzSileroVad`] handle.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_vad_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_vad_reset(handle: *mut TzSileroVad) -> TzStatus {
    catch_ffi(|| {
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
    catch_ffi(|| {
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
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_gtcrn_create(model_bytes: *const u8, model_len: usize) -> *mut TzGtcrn {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "gtcrn", |bytes| {
            GtcrnEngine::from_bytes(bytes).map(|inner| TzGtcrn { inner })
        })
    }
}

/// Frees a [`TzGtcrn`] handle created by [`tz_gtcrn_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_gtcrn_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_gtcrn_free(handle: *mut TzGtcrn) {
    handle_free(handle);
}

/// Resets all streaming STFT overlap buffers and recurrent network caches.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_gtcrn_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_gtcrn_reset(handle: *mut TzGtcrn) -> TzStatus {
    catch_ffi(|| {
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
    catch_ffi(|| {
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
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzOpenWakeWord {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "openwakeword", |bytes| {
            OpenWakeWordEngine::from_bytes(bytes).map(|inner| TzOpenWakeWord { inner })
        })
    }
}

/// Frees a [`TzOpenWakeWord`] handle created by [`tz_oww_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_oww_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_free(handle: *mut TzOpenWakeWord) {
    handle_free(handle);
}

/// Resets the streaming PCM ring, Mel window, and embedding history buffers.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_oww_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_oww_reset(handle: *mut TzOpenWakeWord) -> TzStatus {
    catch_ffi(|| {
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
    catch_ffi(|| {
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
        unsafe { write_utf8_out(name, out_buf, out_cap, out_len) }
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
    catch_ffi(|| {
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
// 4. TinyASR Bilingual ASR (tinyasr-core)
// ============================================================================

/// Creates a TinyASR handle from an in-memory `.tzf` (`TZF3`–`TZF8`) checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinyasr_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzTinyAsr {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "tinyasr", |bytes| {
            TinyAsrEngine::from_bytes(bytes).map(|inner| TzTinyAsr { inner })
        })
    }
}

/// Frees a [`TzTinyAsr`] handle created by [`tz_tinyasr_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_tinyasr_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinyasr_free(handle: *mut TzTinyAsr) {
    handle_free(handle);
}

/// Transcribes a 16 kHz mono `f32` PCM buffer and writes the NUL-terminated UTF-8 transcript
/// into `out_buf`.
///
/// Passing `beam_size == 0` selects greedy decoding (`beam_size = 1`). `lang_idx` indexes into
/// the model's supported language table (`0` = default).
///
/// # Safety
/// `handle` must be valid, `pcm_16k` readable for `pcm_len` floats when `pcm_len > 0`,
/// `out_buf` writable for `out_cap` bytes when `out_cap > 0`, and `out_len` writable when
/// non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinyasr_transcribe(
    handle: *const TzTinyAsr,
    pcm_16k: *const f32,
    pcm_len: usize,
    lang_idx: usize,
    beam_size: usize,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzTinyAsr`.
        let asr = unsafe { ref_from_raw(handle, "handle")? };
        precheck_out_buf(out_buf, out_cap)?;
        // SAFETY: Caller guarantees `pcm_16k` is readable for `pcm_len` floats when `pcm_len > 0`.
        let samples = unsafe { slice_from_raw(pcm_16k, pcm_len, "pcm_16k")? };
        let opts = AsrDecodeOptions {
            language: lang_idx,
            beam_size: beam_size.max(1),
            ..AsrDecodeOptions::default()
        };
        let res = asr.inner.transcribe(samples, &opts);
        // SAFETY: Caller upholds `out_buf` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&res.text, out_buf, out_cap, out_len) }
    })
}

// ============================================================================
// 5. Chotu-TTS Streaming Speech Synthesis (chotu-tts-core)
// ============================================================================

/// Creates a Chotu-TTS v0.3 streaming handle from an in-memory `.ctts` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_chotu_tts_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzChotuTts {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "chotu-tts", |bytes| {
            ChotuStreamEngine::from_bytes(bytes).map(|inner| TzChotuTts { inner })
        })
    }
}

/// Frees a [`TzChotuTts`] handle created by [`tz_chotu_tts_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_chotu_tts_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_chotu_tts_free(handle: *mut TzChotuTts) {
    handle_free(handle);
}

/// Resets all streaming encoder/decoder KV caches, conv buffers, and overlap-add state.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_chotu_tts_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_chotu_tts_reset(handle: *mut TzChotuTts) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzChotuTts`.
        let tts = unsafe { mut_from_raw(handle, "handle")? };
        tts.inner.reset();
        Ok(())
    })
}

/// Returns the output PCM sample rate in Hz (`24000`), or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by [`tz_chotu_tts_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_chotu_tts_sample_rate(handle: *const TzChotuTts) -> u32 {
    ffi_u32(|| {
        // SAFETY: Caller guarantees `handle` is valid when non-null.
        let _tts = unsafe { ref_from_raw(handle, "handle") }.map_err(|(_, msg)| msg)?;
        Ok(CHOTU_SAMPLE_RATE as u32)
    })
}

/// Synthesizes 24 kHz mono `f32` PCM samples from a phoneme ID chunk and optional 224-float
/// speaker voice embedding (`voice_vec == NULL && voice_len == 0` uses a neutral zero vector).
///
/// Passing `commit_len == 0` commits all `phoneme_len` tokens. Writes the produced sample count
/// to `*out_written` (if non-null) and returns [`TzStatus::ErrBufferTooSmall`] if `out_cap` is
/// smaller than the synthesized PCM length.
///
/// # Safety
/// `handle` must be valid, `phoneme_ids` readable for `phoneme_len` `u32` elements,
/// `voice_vec` readable for `voice_len` floats when non-null, `pcm_out` writable for `out_cap`
/// floats when `out_cap > 0`, and `out_written` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_chotu_tts_synthesize(
    handle: *mut TzChotuTts,
    phoneme_ids: *const u32,
    phoneme_len: usize,
    voice_vec: *const f32,
    voice_len: usize,
    commit_len: usize,
    pcm_out: *mut f32,
    out_cap: usize,
    out_written: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzChotuTts`.
        let tts = unsafe { mut_from_raw(handle, "handle")? };
        if phoneme_len == 0 {
            return Err((
                TzStatus::ErrInvalidArg,
                "chotu-tts phoneme_len must be > 0".to_owned(),
            ));
        }
        // SAFETY: `phoneme_len > 0`; caller guarantees `phoneme_ids` is readable.
        let phonemes = unsafe { slice_from_raw(phoneme_ids, phoneme_len, "phoneme_ids")? };
        let effective_commit = if commit_len == 0 {
            phoneme_len
        } else {
            commit_len
        };
        if effective_commit > phoneme_len {
            return Err((
                TzStatus::ErrInvalidArg,
                format!(
                    "chotu-tts commit_len ({effective_commit}) exceeds phoneme_len ({phoneme_len})"
                ),
            ));
        }

        let zero_voice = [0.0f32; VOICE_DIM];
        let voice: &[f32] = if voice_vec.is_null() && voice_len == 0 {
            &zero_voice
        } else {
            if voice_len != VOICE_DIM {
                return Err((
                    TzStatus::ErrInvalidArg,
                    format!(
                        "chotu-tts voice_len must be {VOICE_DIM} (or 0 with NULL), got {voice_len}"
                    ),
                ));
            }
            // SAFETY: `voice_len == VOICE_DIM > 0`; caller guarantees `voice_vec` is readable.
            unsafe { slice_from_raw(voice_vec, voice_len, "voice_vec")? }
        };

        if out_cap > 0 && pcm_out.is_null() {
            return Err((
                TzStatus::ErrNullPtr,
                "pcm_out must not be null when out_cap > 0".to_owned(),
            ));
        }

        let pcm = tts
            .inner
            .step(phonemes, voice, effective_commit)
            .map_err(|e| (TzStatus::ErrInference, format!("chotu-tts: {e}")))?;

        // SAFETY: Caller guarantees `out_written` is writable if non-null.
        unsafe { write_opt(out_written, pcm.len(), "out_written")? };
        if out_cap < pcm.len() {
            return Err((
                TzStatus::ErrBufferTooSmall,
                format!(
                    "chotu-tts output buffer too small: need {} floats, got {out_cap}",
                    pcm.len()
                ),
            ));
        }
        // SAFETY: `out_cap >= pcm.len()`; caller guarantees `pcm_out` is writable.
        let dst = unsafe { slice_from_raw_mut(pcm_out, pcm.len(), "pcm_out")? };
        dst.copy_from_slice(&pcm);
        Ok(())
    })
}

// ============================================================================
// 14. Moonshine-Tiny 27M English ASR (moonshine-tiny-core)
// ============================================================================

/// Creates a Moonshine-Tiny 27M English ASR handle from an in-memory `.mshn` checkpoint buffer.
///
/// Writes the newly allocated handle to `*out` on [`TzStatus::Ok`], or writes null to `*out`
/// (if non-null) and records diagnostic details in [`crate::tz_last_error`] on failure.
///
/// # Safety
/// `bytes` must point to `len` readable bytes when `len > 0`, and `out` must be aligned and
/// writable for one `*mut TzMoonshineHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_moonshine_create(
    bytes: *const u8,
    len: usize,
    out: *mut *mut TzMoonshineHandle,
) -> TzStatus {
    // SAFETY: Caller upholds `bytes`/`len` readability and `out` writability preconditions.
    unsafe {
        handle_create_out_from_bytes(bytes, len, out, "moonshine-tiny", |slice| {
            MoonshineEngine::from_bytes(slice).map(|inner| TzMoonshineHandle { inner })
        })
    }
}

/// Frees a [`TzMoonshineHandle`] created by [`tz_moonshine_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_moonshine_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_moonshine_free(handle: *mut TzMoonshineHandle) {
    handle_free(handle);
}

/// Transcribes mono 16 kHz `f32` PCM (`[-1.0, 1.0]`) into English UTF-8 text and writes the
/// NUL-terminated transcript into `out_utf8`.
///
/// Passing `max_tokens == 0` selects Moonshine's duration-adaptive token budget
/// (`ceil(audio_sec * 6.5)` clamped to `[16, max_pos]`). If `out_len` is non-null, receives the
/// UTF-8 byte length excluding NUL.
///
/// # Safety
/// `handle` must be valid, `pcm_16khz` readable for `num_samples` floats when `num_samples > 0`,
/// `out_utf8` writable for `out_cap` bytes when `out_cap > 0`, and `out_len` writable when
/// non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_moonshine_transcribe(
    handle: *const TzMoonshineHandle,
    pcm_16khz: *const f32,
    num_samples: usize,
    max_tokens: usize,
    out_utf8: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzMoonshineHandle`.
        let asr = unsafe { ref_from_raw(handle, "handle")? };
        precheck_out_buf(out_utf8, out_cap)?;
        // SAFETY: Caller guarantees `pcm_16khz` is readable for `num_samples` floats.
        let samples = unsafe { slice_from_raw(pcm_16khz, num_samples, "pcm_16khz")? };
        let text = asr.inner.transcribe_16khz(samples, max_tokens);
        // SAFETY: Caller upholds `out_utf8` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&text, out_utf8, out_cap, out_len) }
    })
}
