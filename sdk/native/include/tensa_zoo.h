/*
 * tensa_zoo.h — Unified C99/C++ FFI header for tensa-zoo native edge AI engines.
 *
 * Exposes 15 pure-Rust inference engines compiled into libtensa_zoo_ffi:
 *    1. Silero VAD v5          (tz_vad_*)
 *    2. GTCRN Speech Denoise   (tz_gtcrn_*)
 *    3. OpenWakeWord KWS       (tz_oww_*)
 *    4. BGE-small-zh-v1.5      (tz_bge_*)
 *    5. YuNet Face Detection   (tz_yunet_*)
 *    6. Real-ESRGAN x4v3       (tz_esrgan_*)
 *    7. TinyStories-33M LM     (tz_tinystories_*)
 *    8. SmolLM2-135M-Instruct  (tz_smollm2_*)
 *    9. Glossa EN->ZH NMT      (tz_glossa_*)
 *   10. PP-OCRv5 Mobile OCR    (tz_ppocr_*)
 *   11. TinyASR Bilingual ASR  (tz_tinyasr_*)
 *   12. Chotu-TTS v0.3 Speech  (tz_chotu_tts_*)
 *   13. MiniLM-L6-v2 Reranker  (tz_reranker_*)
 *   14. Moonshine-Tiny 27M ASR (tz_moonshine_*)
 *   15. OpenMed-PII 33M NER    (tz_pii_*)
 *
 * Thread safety:
 *   - Error strings returned by tz_last_error() are thread-local and remain
 *     valid until the next tz_* call on the same thread.
 *   - Mutable handles (SileroVad, Gtcrn, OpenWakeWord, TinyStories, SmolLm2,
 *     ChotuTts; and Glossa during tz_glossa_load_lexicon) must not be mutated
 *     concurrently from multiple threads without external locking.
 *   - Immutable handles (BgeZh, YuNet, RealEsrgan, PpOcr, TinyAsr,
 *     MiniLmReranker, MoonshineHandle, PiiHandle, and Glossa during
 *     tz_glossa_translate) are safe for concurrent read-only inference calls
 *     across threads.
 *   - Calling any tz_*_free(NULL) is a safe no-op.
 */

#ifndef TENSA_ZOO_H
#define TENSA_ZOO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Common Types & Diagnostics                                                */
/* ========================================================================= */

/** Status codes returned by tensa-zoo FFI functions. */
typedef enum TzStatus {
    TZ_OK = 0,
    TZ_ERR_NULL_PTR = 1,
    TZ_ERR_INVALID_ARG = 2,
    TZ_ERR_BUFFER_TOO_SMALL = 3,
    TZ_ERR_MODEL_LOAD = 4,
    TZ_ERR_INFERENCE = 5,
    TZ_ERR_UTF8 = 6,
    TZ_ERR_PANIC = 7
} TzStatus;

/**
 * Decoded face bounding box and 5 facial landmarks in original image pixel
 * coordinates.
 *
 * Landmark layout (flat 10 floats = 5 x [x, y]):
 *   [0, 1] right eye
 *   [2, 3] left eye
 *   [4, 5] nose tip
 *   [6, 7] right mouth corner
 *   [8, 9] left mouth corner
 */
typedef struct TzFaceBox {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    float landmarks[10];
} TzFaceBox;

/**
 * Token streaming callback invoked synchronously by tz_smollm2_chat_stream().
 *
 * token_utf8 is a valid NUL-terminated UTF-8 chunk of length token_len bytes
 * valid only for the duration of the callback invocation.
 *
 * Return 0 to stop generation early, or any non-zero value to continue.
 */
typedef int (*tz_token_callback)(
    const char *token_utf8,
    size_t token_len,
    void *user_data
);

/** Opaque handle for streaming Silero VAD v5 (16 kHz, 512-sample chunks). */
typedef struct TzSileroVad TzSileroVad;

/** Opaque handle for streaming GTCRN 16 kHz speech enhancement. */
typedef struct TzGtcrn TzGtcrn;

/** Opaque handle for streaming OpenWakeWord multi-wake-word KWS. */
typedef struct TzOpenWakeWord TzOpenWakeWord;

/** Opaque handle for BGE-small-zh-v1.5 512-dim text embeddings. */
typedef struct TzBgeZh TzBgeZh;

/** Opaque handle for YuNet real-time face and 5-landmark detection. */
typedef struct TzYuNet TzYuNet;

/** Opaque handle for Real-ESRGAN General x4v3 4x super-resolution. */
typedef struct TzRealEsrgan TzRealEsrgan;

/** Opaque handle for TinyStories-33M GPT-Neo causal language model. */
typedef struct TzTinyStories TzTinyStories;

/** Opaque handle for SmolLM2-135M-Instruct ChatML GQA language model. */
typedef struct TzSmolLm2 TzSmolLm2;

/** Opaque handle for Glossa EN->ZH Markdown neural machine translator. */
typedef struct TzGlossa TzGlossa;

/** Opaque handle for PP-OCRv5 Mobile bilingual text detection & recognition. */
typedef struct TzPpOcr TzPpOcr;

/** Opaque handle for TinyASR bilingual Zapformer/Zipformer + TDT ASR. */
typedef struct TzTinyAsr TzTinyAsr;

/** Opaque handle for Chotu-TTS v0.3 streaming 24 kHz speech synthesizer. */
typedef struct TzChotuTts TzChotuTts;

/** Opaque handle for MiniLM-L6-v2 cross-encoder semantic reranker. */
typedef struct TzMiniLmReranker TzMiniLmReranker;

/** Opaque handle for Moonshine-Tiny 27M English ASR encoder-decoder. */
typedef struct TzMoonshineHandle TzMoonshineHandle;

/** Opaque handle for OpenMed-PII 33M 54-class privacy redaction and NER. */
typedef struct TzPiiHandle TzPiiHandle;

/**
 * Returns the null-terminated library version string (e.g. "0.4.0").
 * The returned pointer has static lifetime and is never NULL.
 */
const char *tz_version(void);

/**
 * Returns the null-terminated UTF-8 error message for the most recent failed
 * tz_* call on the current thread, or an empty string "" if no error occurred.
 *
 * The returned pointer is never NULL and remains valid until the next tz_*
 * call on the same thread (excluding tz_last_error and tz_version).
 */
const char *tz_last_error(void);

/* ========================================================================= */
/* 1. Silero VAD v5 (silero-vad-core)                                        */
/* ========================================================================= */

/**
 * Creates a Silero VAD v5 engine from an in-memory .svad checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzSileroVad *tz_vad_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a Silero VAD handle. Passing NULL is a safe no-op. */
void tz_vad_free(TzSileroVad *handle);

/** Resets internal LSTM state and 64-sample lookback context. */
TzStatus tz_vad_reset(TzSileroVad *handle);

/**
 * Processes a single 16 kHz mono PCM chunk (up to 512 samples; shorter slices
 * are zero-padded) and writes the speech probability in [0.0, 1.0] to out_prob.
 */
TzStatus tz_vad_process_chunk(
    TzSileroVad *handle,
    const float *pcm,
    size_t pcm_len,
    float *out_prob
);

/* ========================================================================= */
/* 2. GTCRN Speech Enhancement (gtcrn-core)                                  */
/* ========================================================================= */

/**
 * Creates a GTCRN 16 kHz denoiser from an in-memory .gtcrn checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzGtcrn *tz_gtcrn_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a GTCRN handle. Passing NULL is a safe no-op. */
void tz_gtcrn_free(TzGtcrn *handle);

/** Resets all streaming STFT overlap buffers and recurrent network caches. */
TzStatus tz_gtcrn_reset(TzGtcrn *handle);

/**
 * Denoises a 16 kHz mono PCM buffer (sample-aligned to the input length).
 *
 * out_cap must be at least pcm_len. If out_written is non-NULL, receives the
 * number of samples written (or required when TZ_ERR_BUFFER_TOO_SMALL).
 */
TzStatus tz_gtcrn_denoise_pcm(
    TzGtcrn *handle,
    const float *pcm_in,
    size_t pcm_len,
    float *pcm_out,
    size_t out_cap,
    size_t *out_written
);

/* ========================================================================= */
/* 3. OpenWakeWord KWS (openwakeword-core)                                   */
/* ========================================================================= */

/**
 * Creates an OpenWakeWord engine from an in-memory .oww checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzOpenWakeWord *tz_oww_create(const uint8_t *model_bytes, size_t model_len);

/** Frees an OpenWakeWord handle. Passing NULL is a safe no-op. */
void tz_oww_free(TzOpenWakeWord *handle);

/** Resets the streaming PCM ring, Mel window, and embedding history buffers. */
TzStatus tz_oww_reset(TzOpenWakeWord *handle);

/**
 * Returns the number of bundled wake-word models, or 0 if handle is NULL.
 */
size_t tz_oww_wake_word_count(const TzOpenWakeWord *handle);

/**
 * Copies the NUL-terminated UTF-8 name of the wake word at index into out_buf.
 *
 * If out_len is non-NULL, receives the UTF-8 byte length excluding NUL.
 * Returns TZ_ERR_BUFFER_TOO_SMALL if out_cap < name_len + 1.
 */
TzStatus tz_oww_wake_word_name(
    const TzOpenWakeWord *handle,
    size_t index,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

/**
 * Processes arbitrary 16 kHz mono PCM samples through the streaming pipeline
 * and writes peak probabilities per wake word into scores_out.
 *
 * scores_cap must be at least tz_oww_wake_word_count(handle). If out_count is
 * non-NULL, receives the number of scores written (or required on
 * TZ_ERR_BUFFER_TOO_SMALL).
 */
TzStatus tz_oww_process_pcm(
    TzOpenWakeWord *handle,
    const float *pcm_in,
    size_t pcm_len,
    float *scores_out,
    size_t scores_cap,
    size_t *out_count
);

/* ========================================================================= */
/* 4. BGE-small-zh-v1.5 Text Embeddings (bge-zh-core)                        */
/* ========================================================================= */

/**
 * Creates a BGE-small-zh-v1.5 engine from an in-memory .bge checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzBgeZh *tz_bge_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a BGE-small-zh handle. Passing NULL is a safe no-op. */
void tz_bge_free(TzBgeZh *handle);

/** Returns the output embedding dimension (e.g. 512), or 0 if handle is NULL. */
size_t tz_bge_dim(const TzBgeZh *handle);

/**
 * Encodes NUL-terminated UTF-8 text into a unit-L2-normalized embedding vector.
 *
 * Passing max_len == 0 uses the default maximum token length (512).
 * out_cap must be at least tz_bge_dim(handle). If out_dim is non-NULL,
 * receives the embedding dimension.
 */
TzStatus tz_bge_embed_text(
    const TzBgeZh *handle,
    const char *text_utf8,
    size_t max_len,
    float *out_vec,
    size_t out_cap,
    size_t *out_dim
);

/* ========================================================================= */
/* 5. YuNet Face Detection (yunet-core)                                      */
/* ========================================================================= */

/**
 * Creates a YuNet face detector from an in-memory .ynet checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzYuNet *tz_yunet_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a YuNet handle. Passing NULL is a safe no-op. */
void tz_yunet_free(TzYuNet *handle);

/**
 * Runs face and 5-landmark detection on an RGBA8 image buffer
 * (rgba_len >= width * height * 4).
 *
 * Always writes the total number of detected faces to *out_count.
 * If total > out_cap, returns TZ_ERR_BUFFER_TOO_SMALL without overflowing
 * out_boxes so the caller can resize to *out_count and retry.
 */
TzStatus tz_yunet_detect_rgba(
    const TzYuNet *handle,
    const uint8_t *rgba,
    size_t rgba_len,
    size_t width,
    size_t height,
    float score_thresh,
    float nms_thresh,
    TzFaceBox *out_boxes,
    size_t out_cap,
    size_t *out_count
);

/* ========================================================================= */
/* 6. Real-ESRGAN General x4v3 (realesrgan-core)                             */
/* ========================================================================= */

/**
 * Creates a Real-ESRGAN engine from an in-memory .esr checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzRealEsrgan *tz_esrgan_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a Real-ESRGAN handle. Passing NULL is a safe no-op. */
void tz_esrgan_free(TzRealEsrgan *handle);

/** Returns the spatial upscale factor (e.g. 4), or 0 if handle is NULL. */
size_t tz_esrgan_scale(const TzRealEsrgan *handle);

/**
 * Upscales an RGBA8 image (width * height * 4 bytes) by tz_esrgan_scale().
 *
 * Required output buffer size is (width * scale) * (height * scale) * 4 bytes.
 * If out_cap is too small, writes the required byte count to *out_written (if
 * non-NULL) and returns TZ_ERR_BUFFER_TOO_SMALL before running inference.
 */
TzStatus tz_esrgan_upscale_rgba(
    const TzRealEsrgan *handle,
    const uint8_t *rgba,
    size_t rgba_len,
    size_t width,
    size_t height,
    uint8_t *out_rgba,
    size_t out_cap,
    size_t *out_written
);

/* ========================================================================= */
/* 7. TinyStories-33M Causal LM (tinystories-core)                           */
/* ========================================================================= */

/**
 * Creates a TinyStories-33M engine from an in-memory .tllm checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzTinyStories *tz_tinystories_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a TinyStories handle. Passing NULL is a safe no-op. */
void tz_tinystories_free(TzTinyStories *handle);

/**
 * Generates up to max_new_tokens tokens continuing prompt_utf8 using
 * Top-K / Top-P nucleus sampling and writes the NUL-terminated UTF-8 result
 * (prompt + continuation) into out_buf.
 *
 * If out_len is non-NULL, receives the UTF-8 byte length excluding NUL.
 * If out_cap < generated_len + 1, sets *out_len = generated_len and returns
 * TZ_ERR_BUFFER_TOO_SMALL.
 */
TzStatus tz_tinystories_generate(
    TzTinyStories *handle,
    const char *prompt_utf8,
    size_t max_new_tokens,
    float temperature,
    size_t top_k,
    float top_p,
    uint64_t seed,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

/* ========================================================================= */
/* 8. SmolLM2-135M-Instruct Chat LLM (smollm2-core)                          */
/* ========================================================================= */

/**
 * Creates a SmolLM2-135M-Instruct engine from an in-memory .sllm checkpoint.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzSmolLm2 *tz_smollm2_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a SmolLM2 handle. Passing NULL is a safe no-op. */
void tz_smollm2_free(TzSmolLm2 *handle);

/** Clears the KV-cache to start a fresh chat conversation. */
TzStatus tz_smollm2_reset(TzSmolLm2 *handle);

/**
 * Runs a ChatML assistant turn and writes the NUL-terminated UTF-8 reply into
 * out_buf. Starts a new conversation when the KV-cache is empty or appends a
 * follow-up user turn onto the active conversation until tz_smollm2_reset().
 *
 * Passing system_utf8 == NULL or "" uses SmolLM2's default system prompt.
 * If out_len is non-NULL, receives the UTF-8 byte length excluding NUL.
 */
TzStatus tz_smollm2_chat(
    TzSmolLm2 *handle,
    const char *system_utf8,
    const char *user_utf8,
    size_t max_new_tokens,
    float temperature,
    size_t top_k,
    float top_p,
    uint64_t seed,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

/**
 * Streams a ChatML assistant turn token-by-token via callback.
 *
 * Returning 0 from callback stops generation early (returns TZ_OK); returning
 * any non-zero value continues. If out_tokens_generated is non-NULL, receives
 * the number of tokens generated.
 */
TzStatus tz_smollm2_chat_stream(
    TzSmolLm2 *handle,
    const char *system_utf8,
    const char *user_utf8,
    size_t max_new_tokens,
    float temperature,
    size_t top_k,
    float top_p,
    uint64_t seed,
    tz_token_callback callback,
    void *user_data,
    size_t *out_tokens_generated
);

/* ========================================================================= */
/* 9. Glossa EN->ZH Markdown Translator (glossa-core)                        */
/* ========================================================================= */

/**
 * Creates a Glossa translator from in-memory .glm weights and UTF-8 vocab JSON
 * bytes (with an empty lexicon; optionally call tz_glossa_load_lexicon()).
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzGlossa *tz_glossa_create(
    const uint8_t *model_bytes,
    size_t model_len,
    const uint8_t *vocab_json_bytes,
    size_t vocab_json_len
);

/** Frees a Glossa handle. Passing NULL is a safe no-op. */
void tz_glossa_free(TzGlossa *handle);

/**
 * Loads or replaces the optional .glx bilingual lexicon + lexical shortlist
 * pack on an existing Glossa handle.
 */
TzStatus tz_glossa_load_lexicon(
    TzGlossa *handle,
    const uint8_t *lexicon_bytes,
    size_t lexicon_len
);

/**
 * Translates NUL-terminated UTF-8 English Markdown or plain text into Chinese
 * and writes the NUL-terminated UTF-8 result into out_buf.
 *
 * If out_len is non-NULL, receives the UTF-8 byte length excluding NUL.
 */
TzStatus tz_glossa_translate(
    const TzGlossa *handle,
    const char *text_utf8,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

/* ========================================================================= */
/* 10. PP-OCRv5 Mobile Bilingual OCR (pp-ocrv5-core)                         */
/* ========================================================================= */

/**
 * Creates a PP-OCRv5 Mobile OCR engine from an in-memory .pocr checkpoint.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzPpOcr *tz_ppocr_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a PP-OCRv5 handle. Passing NULL is a safe no-op. */
void tz_ppocr_free(TzPpOcr *handle);

/**
 * Runs end-to-end text detection + line recognition on an RGBA8 image buffer
 * (rgba_len >= width * height * 4) and writes a NUL-terminated UTF-8 JSON
 * array of {"x1":..,"y1":..,"x2":..,"y2":..,"text":"..","confidence":..}
 * objects into out_json_buf.
 */
TzStatus tz_ppocr_recognize_rgba(
    const TzPpOcr *handle,
    const uint8_t *rgba,
    size_t rgba_len,
    size_t width,
    size_t height,
    char *out_json_buf,
    size_t out_cap,
    size_t *out_len
);

/* ========================================================================= */
/* 11. TinyASR Bilingual ASR (tinyasr-core)                                  */
/* ========================================================================= */

/**
 * Creates a TinyASR engine from an in-memory .tzf (TZF3-TZF8) checkpoint.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzTinyAsr *tz_tinyasr_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a TinyASR handle. Passing NULL is a safe no-op. */
void tz_tinyasr_free(TzTinyAsr *handle);

/**
 * Transcribes 16 kHz mono f32 PCM samples and writes the NUL-terminated UTF-8
 * transcript into out_buf.
 *
 * Passing beam_size == 0 selects greedy decoding (beam_size = 1). lang_idx
 * selects the target language slot (0 = default).
 */
TzStatus tz_tinyasr_transcribe(
    const TzTinyAsr *handle,
    const float *pcm_16k,
    size_t pcm_len,
    size_t lang_idx,
    size_t beam_size,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

/* ========================================================================= */
/* 12. Chotu-TTS v0.3 Streaming Speech Synthesis (chotu-tts-core)            */
/* ========================================================================= */

/**
 * Creates a Chotu-TTS v0.3 streaming engine from an in-memory .ctts buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzChotuTts *tz_chotu_tts_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a Chotu-TTS handle. Passing NULL is a safe no-op. */
void tz_chotu_tts_free(TzChotuTts *handle);

/** Resets streaming KV caches, conv buffers, phase, and overlap-add tail. */
TzStatus tz_chotu_tts_reset(TzChotuTts *handle);

/** Returns the output sample rate in Hz (24000), or 0 if handle is NULL. */
uint32_t tz_chotu_tts_sample_rate(const TzChotuTts *handle);

/**
 * Synthesizes 24 kHz mono f32 PCM from phoneme IDs and an optional 224-float
 * speaker voice embedding (pass voice_vec == NULL and voice_len == 0 for a
 * neutral zero voice vector).
 *
 * Passing commit_len == 0 commits all phoneme_len tokens. If out_written is
 * non-NULL, receives the number of PCM samples synthesized (or required when
 * TZ_ERR_BUFFER_TOO_SMALL).
 */
TzStatus tz_chotu_tts_synthesize(
    TzChotuTts *handle,
    const uint32_t *phoneme_ids,
    size_t phoneme_len,
    const float *voice_vec,
    size_t voice_len,
    size_t commit_len,
    float *pcm_out,
    size_t out_cap,
    size_t *out_written
);

/* ========================================================================= */
/* 13. MiniLM-L6-v2 Cross-Encoder Reranker (minilm-reranker-core)            */
/* ========================================================================= */

/**
 * Creates a MiniLM-L6-v2 reranker from an in-memory .rerank checkpoint buffer.
 * Returns NULL on failure (inspect tz_last_error()).
 */
TzMiniLmReranker *tz_reranker_create(const uint8_t *model_bytes, size_t model_len);

/** Frees a MiniLM-Reranker handle. Passing NULL is a safe no-op. */
void tz_reranker_free(TzMiniLmReranker *handle);

/**
 * Scores a NUL-terminated UTF-8 (query, passage) pair.
 *
 * Writes the raw relevance logit to *out_logit (if non-NULL) and the sigmoid
 * probability in (0.0, 1.0) to *out_score (if non-NULL). At least one of
 * out_logit or out_score must be non-NULL. Passing max_len == 0 uses the
 * model's maximum sequence length (512).
 */
TzStatus tz_reranker_score(
    const TzMiniLmReranker *handle,
    const char *query_utf8,
    const char *passage_utf8,
    size_t max_len,
    float *out_logit,
    float *out_score
);

/* ========================================================================= */
/* 14. Moonshine-Tiny 27M English ASR (moonshine-tiny-core)                  */
/* ========================================================================= */

/**
 * Creates a Moonshine-Tiny English ASR engine from an in-memory .mshn buffer.
 * Writes the new handle to *out on TZ_OK, or sets *out = NULL on failure.
 */
TzStatus tz_moonshine_create(
    const uint8_t *bytes,
    size_t len,
    TzMoonshineHandle **out
);

/** Frees a Moonshine-Tiny handle. Passing NULL is a safe no-op. */
void tz_moonshine_free(TzMoonshineHandle *handle);

/**
 * Transcribes mono 16 kHz f32 PCM samples ([-1.0, 1.0]) into UTF-8 English
 * text and writes the NUL-terminated transcript into out_utf8.
 *
 * Passing max_tokens == 0 selects Moonshine's duration-adaptive token cap.
 * If out_len is non-NULL, receives the UTF-8 byte length excluding NUL.
 */
TzStatus tz_moonshine_transcribe(
    const TzMoonshineHandle *handle,
    const float *pcm_16khz,
    size_t num_samples,
    size_t max_tokens,
    char *out_utf8,
    size_t out_cap,
    size_t *out_len
);

/* ========================================================================= */
/* 15. OpenMed-PII 33M 54-Class Privacy Redaction (openmed-pii-core)         */
/* ========================================================================= */

/**
 * Creates an OpenMed-PII 33M engine from an in-memory .pii checkpoint buffer.
 * Writes the new handle to *out on TZ_OK, or sets *out = NULL on failure.
 */
TzStatus tz_pii_create(
    const uint8_t *bytes,
    size_t len,
    TzPiiHandle **out
);

/** Frees an OpenMed-PII handle. Passing NULL is a safe no-op. */
void tz_pii_free(TzPiiHandle *handle);

/**
 * Detects PII entity spans in NUL-terminated UTF-8 text_utf8 with confidence
 * >= min_score and writes a NUL-terminated JSON array into out_json.
 *
 * If out_len is non-NULL, receives the UTF-8 byte length excluding NUL.
 */
TzStatus tz_pii_detect_json(
    const TzPiiHandle *handle,
    const char *text_utf8,
    float min_score,
    char *out_json,
    size_t out_cap,
    size_t *out_len
);

/**
 * Redacts detected PII spans in NUL-terminated UTF-8 text_utf8 with confidence
 * >= min_score and writes a NUL-terminated JSON object
 * {"redacted":"...","spans":[...]} into out_json.
 *
 * mask_style: 0 = bracketed entity label tag (e.g. [EMAIL], [SSN]),
 *             1 = fixed asterisks (***).
 * If out_len is non-NULL, receives the UTF-8 byte length excluding NUL.
 */
TzStatus tz_pii_redact_json(
    const TzPiiHandle *handle,
    const char *text_utf8,
    float min_score,
    int32_t mask_style,
    char *out_json,
    size_t out_cap,
    size_t *out_len
);

#ifdef __cplusplus
}
#endif

#endif /* TENSA_ZOO_H */
