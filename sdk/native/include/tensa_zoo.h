/*
 * tensa_zoo.h — Unified C99/C++ FFI header for tensa-zoo native edge AI engines.
 *
 * Exposes 7 pure-Rust inference engines compiled into libtensa_zoo_ffi:
 *   1. Silero VAD v5        (tz_vad_*)
 *   2. GTCRN Speech Denoise (tz_gtcrn_*)
 *   3. OpenWakeWord KWS     (tz_oww_*)
 *   4. BGE-small-zh-v1.5    (tz_bge_*)
 *   5. YuNet Face Detection (tz_yunet_*)
 *   6. Real-ESRGAN x4v3     (tz_esrgan_*)
 *   7. TinyStories-33M LM   (tz_tinystories_*)
 *
 * Thread safety:
 *   - Error strings returned by tz_last_error() are thread-local and remain
 *     valid until the next tz_* call on the same thread.
 *   - Mutable handles (SileroVad, Gtcrn, OpenWakeWord, TinyStories) must not
 *     be mutated concurrently from multiple threads without external locking.
 *   - Immutable handles (BgeZh, YuNet, RealEsrgan) are safe for concurrent
 *     read-only inference calls across threads.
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

/**
 * Returns the null-terminated library version string (e.g. "0.2.0").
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

#ifdef __cplusplus
}
#endif

#endif /* TENSA_ZOO_H */
