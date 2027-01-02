//! Text, embedding, reranking, translation, privacy redaction, and causal LLM FFI entrypoints:
//! - BGE-small-zh-v1.5 Embeddings (`tz_bge_*`)
//! - TinyStories-33M Causal LM (`tz_tinystories_*`)
//! - SmolLM2-135M-Instruct Chat LLM with streaming (`tz_smollm2_*`)
//! - Glossa EN->ZH Markdown Translator (`tz_glossa_*`)
//! - MiniLM-L6-v2 Cross-Encoder Reranker (`tz_reranker_*`)
//! - OpenMed-PII 33M 54-Class Privacy Redaction (`tz_pii_*`)

use std::ffi::{c_char, c_int, c_void};

use bge_zh_core::BgeZhEngine;
use glossa_core::{
    DecodeMode, GlossaEngine, GlossaLexicon, GlossaTokenizer, PackedGlossaWeights,
    engine::DEFAULT_MAX_ACTIVE_VOCAB,
};
use minilm_reranker_core::MiniLmRerankerEngine;
use openmed_pii_core::{OpenMedPiiEngine, RedactStyle};
use smollm2_core::{DEFAULT_SYSTEM_PROMPT, SmolLm2Engine};
use tinystories_core::TinyStoriesEngine;

use crate::ffi::{
    SplitMix64, TzStatus, catch_ffi, cstr_from_raw, ffi_usize, handle_create,
    handle_create_from_bytes, handle_create_out_from_bytes, handle_free, model_bytes_from_raw,
    mut_from_raw, opt_cstr_from_raw, precheck_out_buf, ref_from_raw, slice_from_raw,
    slice_from_raw_mut, validate_sampling_params, write_opt, write_utf8_out,
};

/// Default maximum token length for BGE-small-zh when caller passes `max_len == 0`.
const BGE_DEFAULT_MAX_LEN: usize = 512;

/// Callback invoked for each streamed UTF-8 token piece from [`tz_smollm2_chat_stream`].
///
/// Returning `0` stops generation early; returning any non-zero value continues.
pub type TzTokenCallback = Option<
    unsafe extern "C" fn(
        token_utf8: *const c_char,
        token_len: usize,
        user_data: *mut c_void,
    ) -> c_int,
>;

/// Opaque FFI handle wrapping [`BgeZhEngine`].
#[derive(Debug)]
pub struct TzBgeZh {
    pub(crate) inner: BgeZhEngine,
}

/// Opaque FFI handle wrapping [`TinyStoriesEngine`].
#[derive(Debug)]
pub struct TzTinyStories {
    inner: TinyStoriesEngine,
}

/// Opaque FFI handle wrapping [`SmolLm2Engine`].
#[derive(Debug)]
pub struct TzSmolLm2 {
    pub(crate) inner: SmolLm2Engine,
}

/// Opaque FFI handle wrapping [`GlossaEngine`].
#[derive(Debug)]
pub struct TzGlossa {
    pub(crate) inner: GlossaEngine,
}

/// Opaque FFI handle wrapping [`MiniLmRerankerEngine`].
#[derive(Debug)]
pub struct TzMiniLmReranker {
    pub(crate) inner: MiniLmRerankerEngine,
}

/// Opaque FFI handle wrapping [`OpenMedPiiEngine`].
#[derive(Debug)]
pub struct TzPiiHandle {
    pub(crate) inner: OpenMedPiiEngine,
}

// ============================================================================
// 9. BGE-small-zh-v1.5 Text Embeddings (bge-zh-core)
// ============================================================================

/// Creates a BGE-small-zh-v1.5 handle from an in-memory `.bge` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_bge_create(model_bytes: *const u8, model_len: usize) -> *mut TzBgeZh {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "bge-zh", |bytes| {
            BgeZhEngine::from_bytes(bytes).map(|inner| TzBgeZh { inner })
        })
    }
}

/// Frees a [`TzBgeZh`] handle created by [`tz_bge_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_bge_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_bge_free(handle: *mut TzBgeZh) {
    handle_free(handle);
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
    catch_ffi(|| {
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
// 10. TinyStories-33M Causal LM (tinystories-core)
// ============================================================================

/// Creates a TinyStories-33M handle from an in-memory `.tllm` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinystories_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzTinyStories {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "tinystories", |bytes| {
            TinyStoriesEngine::from_bytes(bytes).map(|inner| TzTinyStories { inner })
        })
    }
}

/// Frees a [`TzTinyStories`] handle created by [`tz_tinystories_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_tinystories_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_tinystories_free(handle: *mut TzTinyStories) {
    handle_free(handle);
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
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzTinyStories`.
        let lm = unsafe { mut_from_raw(handle, "handle")? };
        precheck_out_buf(out_buf, out_cap)?;
        // SAFETY: Caller guarantees `prompt_utf8` is a valid NUL-terminated C string.
        let prompt = unsafe { cstr_from_raw(prompt_utf8, "prompt_utf8")? };
        validate_sampling_params("tinystories", temperature, top_p)?;
        let generated = lm
            .inner
            .generate(prompt, max_new_tokens, temperature, top_k, top_p, seed);
        // SAFETY: Caller upholds `out_buf` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&generated, out_buf, out_cap, out_len) }
    })
}

// ============================================================================
// 11. SmolLM2-135M-Instruct Chat LLM (smollm2-core)
// ============================================================================

/// Creates a SmolLM2-135M-Instruct handle from an in-memory `.sllm` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_smollm2_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzSmolLm2 {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "smollm2", |bytes| {
            SmolLm2Engine::from_bytes(bytes).map(|inner| TzSmolLm2 { inner })
        })
    }
}

/// Frees a [`TzSmolLm2`] handle created by [`tz_smollm2_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_smollm2_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_smollm2_free(handle: *mut TzSmolLm2) {
    handle_free(handle);
}

/// Clears the KV-cache and pending token to begin a fresh chat conversation.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_smollm2_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_smollm2_reset(handle: *mut TzSmolLm2) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzSmolLm2`.
        let smol = unsafe { mut_from_raw(handle, "handle")? };
        smol.inner.reset();
        Ok(())
    })
}

/// Stages either a fresh ChatML conversation (`cached_len() == 0`) or a follow-up user turn
/// onto the active KV-cache, then decodes up to `max_new_tokens` tokens, invoking `on_chunk`
/// with each clean UTF-8 incremental piece (`false` stops generation early).
#[allow(clippy::too_many_arguments)]
pub(crate) fn smollm2_run_turn<F>(
    engine: &mut SmolLm2Engine,
    system: Option<&str>,
    user: &str,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    mut on_chunk: F,
) -> (String, usize)
where
    F: FnMut(&str) -> bool,
{
    if engine.cached_len() == 0 {
        let sys = system
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_SYSTEM_PROMPT);
        let _ = engine.chat_start(sys, user);
    } else {
        let _ = engine.chat_continue(user);
    }

    let eos = engine.eos_token_id();
    let eot = engine.eot_token_id();
    let max_pos = engine.max_position_embeddings();
    let mut rng = SplitMix64::new(seed);
    let mut gen_ids = Vec::with_capacity(max_new_tokens.min(256));
    let mut emitted_bytes = 0usize;
    let mut stopped_early = false;

    for _ in 0..max_new_tokens {
        if engine.cached_len() >= max_pos {
            break;
        }
        let next_id = engine.generate_next_token(temperature, top_k, top_p, rng.next_u01());
        if next_id == eos || next_id == eot {
            break;
        }
        gen_ids.push(next_id);

        let decoded = engine.decode_ids(&gen_ids);
        if decoded.len() > emitted_bytes {
            let tail = &decoded[emitted_bytes..];
            // Defer trailing U+FFFD replacement chars that appear while a multi-byte UTF-8
            // sequence spans consecutive byte-level BPE tokens.
            let flush_slice = tail.trim_end_matches('\u{FFFD}');
            if !flush_slice.is_empty() {
                emitted_bytes += flush_slice.len();
                if !on_chunk(flush_slice) {
                    stopped_early = true;
                    break;
                }
            }
        }
    }

    let final_text = engine.decode_ids(&gen_ids);
    if !stopped_early && final_text.len() > emitted_bytes {
        let _ = on_chunk(&final_text[emitted_bytes..]);
    }
    (final_text, gen_ids.len())
}

/// Runs a ChatML assistant turn (starting a new conversation when the KV-cache is empty, or
/// continuing the active conversation until [`tz_smollm2_reset`] is called) and writes the
/// NUL-terminated UTF-8 reply into `out_buf`.
///
/// Passing `system_utf8 == NULL` or `""` uses SmolLM2's default system prompt.
///
/// # Safety
/// `handle` must be valid, `system_utf8` null or a valid NUL-terminated C string, `user_utf8` a
/// valid NUL-terminated C string, `out_buf` writable for `out_cap` bytes when `out_cap > 0`, and
/// `out_len` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_smollm2_chat(
    handle: *mut TzSmolLm2,
    system_utf8: *const c_char,
    user_utf8: *const c_char,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzSmolLm2`.
        let smol = unsafe { mut_from_raw(handle, "handle")? };
        precheck_out_buf(out_buf, out_cap)?;
        // SAFETY: Caller guarantees `system_utf8` is null or a valid NUL-terminated C string.
        let system = unsafe { opt_cstr_from_raw(system_utf8, "system_utf8")? };
        // SAFETY: Caller guarantees `user_utf8` is a valid NUL-terminated C string.
        let user = unsafe { cstr_from_raw(user_utf8, "user_utf8")? };
        validate_sampling_params("smollm2", temperature, top_p)?;

        let (reply, _) = smollm2_run_turn(
            &mut smol.inner,
            system,
            user,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed,
            |_| true,
        );
        // SAFETY: Caller upholds `out_buf` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&reply, out_buf, out_cap, out_len) }
    })
}

/// Streams a ChatML assistant turn token-by-token through `callback(token_utf8, token_len, user_data)`.
///
/// Returning `0` from `callback` stops generation early and returns [`TzStatus::Ok`]; returning
/// any non-zero value continues decoding. If `out_tokens_generated` is non-null, it receives the
/// number of generated tokens.
///
/// # Safety
/// `handle` must be valid, `system_utf8` null or a valid NUL-terminated C string, `user_utf8` a
/// valid NUL-terminated C string, `callback` a valid C function pointer safe to invoke
/// synchronously with `user_data`, and `out_tokens_generated` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_smollm2_chat_stream(
    handle: *mut TzSmolLm2,
    system_utf8: *const c_char,
    user_utf8: *const c_char,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    callback: TzTokenCallback,
    user_data: *mut c_void,
    out_tokens_generated: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzSmolLm2`.
        let smol = unsafe { mut_from_raw(handle, "handle")? };
        let Some(cb) = callback else {
            return Err((TzStatus::ErrNullPtr, "callback must not be null".to_owned()));
        };
        // SAFETY: Caller guarantees `system_utf8` is null or a valid NUL-terminated C string.
        let system = unsafe { opt_cstr_from_raw(system_utf8, "system_utf8")? };
        // SAFETY: Caller guarantees `user_utf8` is a valid NUL-terminated C string.
        let user = unsafe { cstr_from_raw(user_utf8, "user_utf8")? };
        validate_sampling_params("smollm2", temperature, top_p)?;

        let mut nul_scratch: Vec<u8> = Vec::with_capacity(64);
        let (_, generated) = smollm2_run_turn(
            &mut smol.inner,
            system,
            user,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed,
            |piece| {
                nul_scratch.clear();
                nul_scratch.extend(
                    piece
                        .as_bytes()
                        .iter()
                        .map(|&b| if b == 0 { b' ' } else { b }),
                );
                let len = nul_scratch.len();
                nul_scratch.push(0);
                // SAFETY: `cb` is non-null, `nul_scratch` is NUL-terminated with `len` valid
                // UTF-8 bytes alive for the duration of the synchronous call, and the caller
                // guarantees `cb` and `user_data` are valid.
                let cont = unsafe { cb(nul_scratch.as_ptr().cast::<c_char>(), len, user_data) };
                cont != 0
            },
        );
        // SAFETY: Caller guarantees `out_tokens_generated` is writable if non-null.
        unsafe { write_opt(out_tokens_generated, generated, "out_tokens_generated")? };
        Ok(())
    })
}

// ============================================================================
// 12. Glossa EN->ZH Markdown Translator (glossa-core)
// ============================================================================

/// Creates a Glossa translator handle from in-memory `.glm` model weights and UTF-8
/// `vocab.json` bytes (initialized with an empty lexicon; optionally call
/// [`tz_glossa_load_lexicon`] to attach a `.glx` bilingual glossary + lexical shortlist).
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes and `vocab_json_bytes` must point to
/// `vocab_json_len` readable UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_glossa_create(
    model_bytes: *const u8,
    model_len: usize,
    vocab_json_bytes: *const u8,
    vocab_json_len: usize,
) -> *mut TzGlossa {
    handle_create(|| {
        // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
        let glm = unsafe { model_bytes_from_raw(model_bytes, model_len)? };
        if vocab_json_bytes.is_null() {
            return Err("glossa: vocab_json_bytes must not be null".to_owned());
        }
        if vocab_json_len == 0 {
            return Err("glossa: vocab_json_len must be > 0".to_owned());
        }
        // SAFETY: Non-null and non-zero checked above; caller guarantees readable buffer.
        let vocab_slice = unsafe {
            slice_from_raw(vocab_json_bytes, vocab_json_len, "vocab_json_bytes")
                .map_err(|(_, msg)| msg)?
        };
        let vocab_json = std::str::from_utf8(vocab_slice)
            .map_err(|e| format!("glossa: vocab_json is not valid UTF-8: {e}"))?;

        let weights = PackedGlossaWeights::from_glm_bytes(glm)
            .map_err(|e| format!("glossa: failed to load .glm weights: {e}"))?;
        let tokenizer = GlossaTokenizer::from_vocab_json(vocab_json, weights.config.vocab_size)
            .map_err(|e| format!("glossa: failed to parse vocab json: {e}"))?;
        let inner = GlossaEngine::from_packed(weights, tokenizer, GlossaLexicon::default());
        Ok(TzGlossa { inner })
    })
}

/// Frees a [`TzGlossa`] handle created by [`tz_glossa_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_glossa_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_glossa_free(handle: *mut TzGlossa) {
    handle_free(handle);
}

/// Loads or replaces the `.glx` deterministic bilingual lexicon + lexical shortlist pack on a
/// [`TzGlossa`] handle.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tz_glossa_create`], and `lexicon_bytes` must
/// point to `lexicon_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_glossa_load_lexicon(
    handle: *mut TzGlossa,
    lexicon_bytes: *const u8,
    lexicon_len: usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is an exclusively owned live `TzGlossa`.
        let glossa = unsafe { mut_from_raw(handle, "handle")? };
        if lexicon_bytes.is_null() {
            return Err((
                TzStatus::ErrNullPtr,
                "lexicon_bytes must not be null".to_owned(),
            ));
        }
        if lexicon_len == 0 {
            return Err((
                TzStatus::ErrInvalidArg,
                "lexicon_len must be > 0".to_owned(),
            ));
        }
        // SAFETY: Non-null and `lexicon_len > 0` checked above; caller guarantees readable bytes.
        let glx = unsafe { slice_from_raw(lexicon_bytes, lexicon_len, "lexicon_bytes")? };
        let lexicon = GlossaLexicon::from_bytes(glx)
            .map_err(|e| (TzStatus::ErrModelLoad, format!("glossa lexicon: {e}")))?;
        let weights = glossa.inner.weights().clone();
        let tokenizer = glossa.inner.tokenizer().clone();
        glossa.inner = GlossaEngine::from_packed(weights, tokenizer, lexicon);
        Ok(())
    })
}

/// Translates UTF-8 English Markdown or plain text using Glossa's active tokenizer settings.
pub(crate) fn glossa_translate_inner(engine: &GlossaEngine, text: &str) -> String {
    let is_uni = engine.tokenizer().is_unigram();
    let max_active = if is_uni {
        3200
    } else {
        DEFAULT_MAX_ACTIVE_VOCAB
    };
    engine.translate_document_with_mode(text, None, max_active, is_uni, DecodeMode::Greedy, false)
}

/// Translates UTF-8 English Markdown or plain text into Chinese and writes the NUL-terminated
/// UTF-8 translation into `out_buf`.
///
/// # Safety
/// `handle` must be valid, `text_utf8` a valid NUL-terminated C string, `out_buf` writable for
/// `out_cap` bytes when `out_cap > 0`, and `out_len` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_glossa_translate(
    handle: *const TzGlossa,
    text_utf8: *const c_char,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzGlossa`.
        let glossa = unsafe { ref_from_raw(handle, "handle")? };
        precheck_out_buf(out_buf, out_cap)?;
        // SAFETY: Caller guarantees `text_utf8` is a valid NUL-terminated C string.
        let text = unsafe { cstr_from_raw(text_utf8, "text_utf8")? };
        let translated = glossa_translate_inner(&glossa.inner, text);
        // SAFETY: Caller upholds `out_buf` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&translated, out_buf, out_cap, out_len) }
    })
}

// ============================================================================
// 13. MiniLM-L6-v2 Cross-Encoder Reranker (minilm-reranker-core)
// ============================================================================

/// Creates a MiniLM-L6-v2 reranker handle from an in-memory `.rerank` checkpoint buffer.
///
/// Returns null on failure; inspect [`crate::tz_last_error`] for details.
///
/// # Safety
/// `model_bytes` must point to `model_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_reranker_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut TzMiniLmReranker {
    // SAFETY: Caller guarantees `model_bytes` points to `model_len` readable bytes.
    unsafe {
        handle_create_from_bytes(model_bytes, model_len, "minilm-reranker", |bytes| {
            MiniLmRerankerEngine::from_bytes(bytes).map(|inner| TzMiniLmReranker { inner })
        })
    }
}

/// Frees a [`TzMiniLmReranker`] handle created by [`tz_reranker_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_reranker_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_reranker_free(handle: *mut TzMiniLmReranker) {
    handle_free(handle);
}

/// Scores a UTF-8 `(query, passage)` pair and writes the raw relevance logit to `*out_logit`
/// (if non-null) and/or the sigmoid probability in `(0.0, 1.0)` to `*out_score` (if non-null).
///
/// At least one of `out_logit` or `out_score` must be non-null. Passing `max_len == 0` uses the
/// model's maximum sequence length (`512`).
///
/// # Safety
/// `handle` must be valid, `query_utf8` and `passage_utf8` valid NUL-terminated C strings, and
/// `out_logit` / `out_score` writable whenever non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_reranker_score(
    handle: *const TzMiniLmReranker,
    query_utf8: *const c_char,
    passage_utf8: *const c_char,
    max_len: usize,
    out_logit: *mut f32,
    out_score: *mut f32,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzMiniLmReranker`.
        let reranker = unsafe { ref_from_raw(handle, "handle")? };
        if out_logit.is_null() && out_score.is_null() {
            return Err((
                TzStatus::ErrNullPtr,
                "at least one of out_logit or out_score must be non-null".to_owned(),
            ));
        }
        // SAFETY: Caller guarantees `query_utf8` is a valid NUL-terminated C string.
        let query = unsafe { cstr_from_raw(query_utf8, "query_utf8")? };
        // SAFETY: Caller guarantees `passage_utf8` is a valid NUL-terminated C string.
        let passage = unsafe { cstr_from_raw(passage_utf8, "passage_utf8")? };
        let effective_max_len = if max_len == 0 {
            reranker.inner.max_pos()
        } else {
            max_len
        };
        let logit = reranker.inner.score(query, passage, effective_max_len);
        let score = MiniLmRerankerEngine::sigmoid(logit);
        // SAFETY: Caller guarantees `out_logit` is writable when non-null.
        unsafe { write_opt(out_logit, logit, "out_logit")? };
        // SAFETY: Caller guarantees `out_score` is writable when non-null.
        unsafe { write_opt(out_score, score, "out_score")? };
        Ok(())
    })
}

// ============================================================================
// 15. OpenMed-PII 33M 54-Class Privacy Redaction (openmed-pii-core)
// ============================================================================

/// Validates `min_score` for OpenMed-PII FFI calls.
pub(crate) fn validate_pii_min_score(min_score: f32) -> crate::ffi::FfiResult<()> {
    if !min_score.is_finite() || !(0.0..=1.0).contains(&min_score) {
        return Err((
            TzStatus::ErrInvalidArg,
            format!("openmed-pii min_score must be finite and in [0.0, 1.0], got {min_score}"),
        ));
    }
    Ok(())
}

/// Converts a C/JNI integer mask style (`0 = label`, `1 = asterisks`) into [`RedactStyle`].
pub(crate) fn parse_pii_mask_style(mask_style: i32) -> crate::ffi::FfiResult<RedactStyle> {
    match mask_style {
        0 => Ok(RedactStyle::LabelTag),
        1 => Ok(RedactStyle::Asterisks),
        _ => Err((
            TzStatus::ErrInvalidArg,
            format!("openmed-pii mask_style must be 0 (label) or 1 (asterisks), got {mask_style}"),
        )),
    }
}

/// Creates an OpenMed-PII 33M privacy redaction handle from an in-memory `.pii` checkpoint buffer.
///
/// Writes the newly allocated handle to `*out` on [`TzStatus::Ok`], or writes null to `*out`
/// (if non-null) and records diagnostic details in [`crate::tz_last_error`] on failure.
///
/// # Safety
/// `bytes` must point to `len` readable bytes when `len > 0`, and `out` must be aligned and
/// writable for one `*mut TzPiiHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_pii_create(
    bytes: *const u8,
    len: usize,
    out: *mut *mut TzPiiHandle,
) -> TzStatus {
    // SAFETY: Caller upholds `bytes`/`len` readability and `out` writability preconditions.
    unsafe {
        handle_create_out_from_bytes(bytes, len, out, "openmed-pii", |slice| {
            OpenMedPiiEngine::from_bytes(slice).map(|inner| TzPiiHandle { inner })
        })
    }
}

/// Frees a [`TzPiiHandle`] created by [`tz_pii_create`]. Passing null is a no-op.
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tz_pii_create`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_pii_free(handle: *mut TzPiiHandle) {
    handle_free(handle);
}

/// Detects PII entity spans in UTF-8 `text_utf8` with confidence `>= min_score` and writes a
/// NUL-terminated JSON array into `out_json`.
///
/// # Safety
/// `handle` must be valid, `text_utf8` a valid NUL-terminated C string, `out_json` writable for
/// `out_cap` bytes when `out_cap > 0`, and `out_len` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_pii_detect_json(
    handle: *const TzPiiHandle,
    text_utf8: *const c_char,
    min_score: f32,
    out_json: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzPiiHandle`.
        let pii = unsafe { ref_from_raw(handle, "handle")? };
        precheck_out_buf(out_json, out_cap)?;
        // SAFETY: Caller guarantees `text_utf8` is a valid NUL-terminated C string.
        let text = unsafe { cstr_from_raw(text_utf8, "text_utf8")? };
        validate_pii_min_score(min_score)?;
        let json = pii.inner.detect_json(text, min_score);
        // SAFETY: Caller upholds `out_json` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&json, out_json, out_cap, out_len) }
    })
}

/// Redacts detected PII spans in UTF-8 `text_utf8` with confidence `>= min_score` and writes a
/// NUL-terminated JSON object `{"redacted":"...","spans":[...]}` into `out_json`.
///
/// `mask_style`: `0` = bracketed entity label tag (e.g. `[EMAIL]`, `[SSN]`), `1` = asterisks
/// (`***`).
///
/// # Safety
/// `handle` must be valid, `text_utf8` a valid NUL-terminated C string, `out_json` writable for
/// `out_cap` bytes when `out_cap > 0`, and `out_len` writable when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tz_pii_redact_json(
    handle: *const TzPiiHandle,
    text_utf8: *const c_char,
    min_score: f32,
    mask_style: i32,
    out_json: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> TzStatus {
    catch_ffi(|| {
        // SAFETY: Caller guarantees `handle` is a valid `TzPiiHandle`.
        let pii = unsafe { ref_from_raw(handle, "handle")? };
        precheck_out_buf(out_json, out_cap)?;
        // SAFETY: Caller guarantees `text_utf8` is a valid NUL-terminated C string.
        let text = unsafe { cstr_from_raw(text_utf8, "text_utf8")? };
        validate_pii_min_score(min_score)?;
        let style = parse_pii_mask_style(mask_style)?;
        let json = pii.inner.redact_json(text, min_score, style);
        // SAFETY: Caller upholds `out_json` and `out_len` pointer preconditions.
        unsafe { write_utf8_out(&json, out_json, out_cap, out_len) }
    })
}
