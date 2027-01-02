#include "tensa_zoo.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s (last_error='%s')\n",            \
                    __FILE__, __LINE__, (msg), tz_last_error());               \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint8_t *read_file_bytes(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, len, f) != len) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = len;
    return buf;
}

static int build_path(char *dst, size_t cap, const char *dir, const char *file) {
    int n = snprintf(dst, cap, "%s/%s", dir, file);
    return n > 0 && (size_t)n < cap;
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

/* Parses a 16-bit PCM mono 16 kHz RIFF/WAVE file into normalized [-1.0, 1.0] f32 samples. */
static float *read_wav_pcm16_mono(const char *path, size_t *out_samples) {
    size_t len = 0;
    uint8_t *raw = read_file_bytes(path, &len);
    if (!raw || len < 44) {
        free(raw);
        return NULL;
    }
    if (memcmp(raw, "RIFF", 4) != 0 || memcmp(raw + 8, "WAVE", 4) != 0) {
        free(raw);
        return NULL;
    }
    size_t pos = 12;
    uint16_t audio_fmt = 0;
    uint16_t channels = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t *data_ptr = NULL;
    size_t data_len = 0;

    while (pos + 8 <= len) {
        uint32_t chunk_sz = read_u32_le(raw + pos + 4);
        if (pos + 8 + (size_t)chunk_sz > len) {
            break;
        }
        if (memcmp(raw + pos, "fmt ", 4) == 0 && chunk_sz >= 16) {
            audio_fmt = read_u16_le(raw + pos + 8);
            channels = read_u16_le(raw + pos + 10);
            bits_per_sample = read_u16_le(raw + pos + 22);
        } else if (memcmp(raw + pos, "data", 4) == 0) {
            data_ptr = raw + pos + 8;
            data_len = (size_t)chunk_sz;
            break;
        }
        pos += 8 + (size_t)chunk_sz + (chunk_sz & 1U);
    }

    if (audio_fmt != 1 || channels != 1 || bits_per_sample != 16 || !data_ptr || data_len < 2) {
        free(raw);
        return NULL;
    }
    size_t n = data_len / 2;
    float *pcm = (float *)malloc(n * sizeof(float));
    if (!pcm) {
        free(raw);
        return NULL;
    }
    for (size_t i = 0; i < n; ++i) {
        uint16_t u = read_u16_le(data_ptr + i * 2);
        int16_t s = (int16_t)u;
        pcm[i] = (float)s / 32768.0f;
    }
    free(raw);
    *out_samples = n;
    return pcm;
}

static int test_error_and_null_guards(void) {
    const char *ver = tz_version();
    CHECK(ver != NULL && strlen(ver) > 0, "tz_version must be non-empty");
    printf("[C-API] tensa-zoo version: %s\n", ver);

    const uint8_t bad_header[8] = {'N', 'O', 'P', 'E', 1, 2, 3, 4};
    const uint8_t dummy_vocab[2] = {'{', '}'};

    CHECK(tz_vad_create(NULL, 16) == NULL, "tz_vad_create(NULL) must fail");
    CHECK(strlen(tz_last_error()) > 0, "tz_last_error must be populated");
    CHECK(tz_vad_create(bad_header, sizeof(bad_header)) == NULL, "bad svad must fail");
    CHECK(strlen(tz_last_error()) > 0, "bad svad error message");

    CHECK(tz_gtcrn_create(bad_header, sizeof(bad_header)) == NULL, "bad gtcrn must fail");
    CHECK(tz_oww_create(bad_header, sizeof(bad_header)) == NULL, "bad oww must fail");
    CHECK(tz_bge_create(bad_header, sizeof(bad_header)) == NULL, "bad bge must fail");
    CHECK(tz_yunet_create(bad_header, sizeof(bad_header)) == NULL, "bad yunet must fail");
    CHECK(tz_esrgan_create(bad_header, sizeof(bad_header)) == NULL, "bad esrgan must fail");
    CHECK(tz_tinystories_create(bad_header, sizeof(bad_header)) == NULL, "bad tllm must fail");
    CHECK(tz_smollm2_create(bad_header, sizeof(bad_header)) == NULL, "bad sllm must fail");
    CHECK(tz_glossa_create(bad_header, sizeof(bad_header), dummy_vocab, sizeof(dummy_vocab)) == NULL,
          "bad glossa must fail");
    CHECK(tz_ppocr_create(bad_header, sizeof(bad_header)) == NULL, "bad pocr must fail");
    CHECK(tz_tinyasr_create(bad_header, sizeof(bad_header)) == NULL, "bad tinyasr must fail");
    CHECK(tz_chotu_tts_create(bad_header, sizeof(bad_header)) == NULL, "bad ctts must fail");
    CHECK(tz_reranker_create(bad_header, sizeof(bad_header)) == NULL, "bad rerank must fail");

    TzMoonshineHandle *moonshine_out = NULL;
    CHECK(tz_moonshine_create(bad_header, sizeof(bad_header), NULL) == TZ_ERR_NULL_PTR,
          "moonshine create NULL out must fail");
    CHECK(tz_moonshine_create(NULL, 16, &moonshine_out) == TZ_ERR_NULL_PTR,
          "moonshine create NULL bytes must fail");
    CHECK(tz_moonshine_create(bad_header, sizeof(bad_header), &moonshine_out) == TZ_ERR_MODEL_LOAD,
          "bad mshn must fail");
    CHECK(moonshine_out == NULL, "bad mshn must leave out NULL");

    TzPiiHandle *pii_out = NULL;
    CHECK(tz_pii_create(bad_header, sizeof(bad_header), NULL) == TZ_ERR_NULL_PTR,
          "pii create NULL out must fail");
    CHECK(tz_pii_create(NULL, 16, &pii_out) == TZ_ERR_NULL_PTR,
          "pii create NULL bytes must fail");
    CHECK(tz_pii_create(bad_header, sizeof(bad_header), &pii_out) == TZ_ERR_MODEL_LOAD,
          "bad pii must fail");
    CHECK(pii_out == NULL, "bad pii must leave out NULL");

    float prob = -1.0f;
    char tmp_buf[16];
    size_t tmp_len = 0;
    CHECK(tz_vad_reset(NULL) == TZ_ERR_NULL_PTR, "tz_vad_reset(NULL)");
    CHECK(tz_vad_process_chunk(NULL, NULL, 0, &prob) == TZ_ERR_NULL_PTR, "tz_vad_process_chunk(NULL)");
    CHECK(tz_gtcrn_reset(NULL) == TZ_ERR_NULL_PTR, "tz_gtcrn_reset(NULL)");
    CHECK(tz_oww_wake_word_count(NULL) == 0, "tz_oww_wake_word_count(NULL)");
    CHECK(tz_bge_dim(NULL) == 0, "tz_bge_dim(NULL)");
    CHECK(tz_esrgan_scale(NULL) == 0, "tz_esrgan_scale(NULL)");
    CHECK(tz_smollm2_reset(NULL) == TZ_ERR_NULL_PTR, "tz_smollm2_reset(NULL)");
    CHECK(tz_glossa_load_lexicon(NULL, bad_header, sizeof(bad_header)) == TZ_ERR_NULL_PTR,
          "tz_glossa_load_lexicon(NULL)");
    CHECK(tz_chotu_tts_sample_rate(NULL) == 0, "tz_chotu_tts_sample_rate(NULL)");
    CHECK(tz_chotu_tts_reset(NULL) == TZ_ERR_NULL_PTR, "tz_chotu_tts_reset(NULL)");
    CHECK(tz_moonshine_transcribe(NULL, &prob, 1, 0, tmp_buf, sizeof(tmp_buf), &tmp_len) == TZ_ERR_NULL_PTR,
          "tz_moonshine_transcribe(NULL)");
    CHECK(tz_pii_detect_json(NULL, "hello", 0.5f, tmp_buf, sizeof(tmp_buf), &tmp_len) == TZ_ERR_NULL_PTR,
          "tz_pii_detect_json(NULL)");
    CHECK(tz_pii_redact_json(NULL, "hello", 0.5f, 0, tmp_buf, sizeof(tmp_buf), &tmp_len) == TZ_ERR_NULL_PTR,
          "tz_pii_redact_json(NULL)");

    /* Freeing NULL pointers must be safe no-ops for all 15 handles. */
    tz_vad_free(NULL);
    tz_gtcrn_free(NULL);
    tz_oww_free(NULL);
    tz_bge_free(NULL);
    tz_yunet_free(NULL);
    tz_esrgan_free(NULL);
    tz_tinystories_free(NULL);
    tz_smollm2_free(NULL);
    tz_glossa_free(NULL);
    tz_ppocr_free(NULL);
    tz_tinyasr_free(NULL);
    tz_chotu_tts_free(NULL);
    tz_reranker_free(NULL);
    tz_moonshine_free(NULL);
    tz_pii_free(NULL);

    printf("[C-API] null/invalid-header guards (15 models): PASS\n");
    return 0;
}

static int test_silero_vad(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "silero_vad_v5_fp16.svad")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzSileroVad *vad = tz_vad_create(bytes, len);
    free(bytes);
    CHECK(vad != NULL, "tz_vad_create failed");

    float silence[512];
    memset(silence, 0, sizeof(silence));
    float prob_sil = -1.0f;
    CHECK(tz_vad_process_chunk(vad, silence, 512, &prob_sil) == TZ_OK, "vad silence failed");
    CHECK(isfinite(prob_sil) && prob_sil >= 0.0f && prob_sil <= 1.0f, "vad silence prob range");

    float tone[512];
    for (size_t i = 0; i < 512; ++i) {
        tone[i] = 0.25f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / 16000.0f);
    }
    float prob_tone = -1.0f;
    CHECK(tz_vad_process_chunk(vad, tone, 512, &prob_tone) == TZ_OK, "vad tone failed");
    CHECK(isfinite(prob_tone) && prob_tone >= 0.0f && prob_tone <= 1.0f, "vad tone prob range");
    CHECK(tz_vad_reset(vad) == TZ_OK, "tz_vad_reset failed");

    printf("[C-API] 1/15 SileroVAD: silence=%.4f tone=%.4f (PASS)\n", prob_sil, prob_tone);
    tz_vad_free(vad);
    return 0;
}

static int test_gtcrn(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "gtcrn_fp16.gtcrn")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzGtcrn *gtcrn = tz_gtcrn_create(bytes, len);
    free(bytes);
    CHECK(gtcrn != NULL, "tz_gtcrn_create failed");

    float in_pcm[1600];
    float out_pcm[1600];
    for (size_t i = 0; i < 1600; ++i) {
        float s = 0.3f * sinf(2.0f * 3.14159265f * 300.0f * (float)i / 16000.0f);
        float noise = 0.05f * sinf(2.0f * 3.14159265f * 4123.0f * (float)i / 16000.0f);
        in_pcm[i] = s + noise;
    }

    size_t written = 0;
    CHECK(tz_gtcrn_denoise_pcm(gtcrn, in_pcm, 1600, out_pcm, 100, &written) == TZ_ERR_BUFFER_TOO_SMALL,
          "gtcrn small buffer check");
    CHECK(written == 1600, "gtcrn reported required length");

    CHECK(tz_gtcrn_denoise_pcm(gtcrn, in_pcm, 1600, out_pcm, 1600, &written) == TZ_OK,
          "gtcrn denoise failed");
    CHECK(written == 1600, "gtcrn written == 1600");

    double rms_in = 0.0;
    double rms_out = 0.0;
    for (size_t i = 0; i < 1600; ++i) {
        CHECK(isfinite(out_pcm[i]), "gtcrn output must be finite");
        rms_in += (double)in_pcm[i] * (double)in_pcm[i];
        rms_out += (double)out_pcm[i] * (double)out_pcm[i];
    }
    rms_in = sqrt(rms_in / 1600.0);
    rms_out = sqrt(rms_out / 1600.0);
    CHECK(tz_gtcrn_reset(gtcrn) == TZ_OK, "tz_gtcrn_reset failed");

    printf("[C-API] 2/15 GTCRN: 1600 samples rms_in=%.4f rms_out=%.4f (PASS)\n", rms_in, rms_out);
    tz_gtcrn_free(gtcrn);
    return 0;
}

static int test_openwakeword(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "openwakeword_v01_i8.oww")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzOpenWakeWord *oww = tz_oww_create(bytes, len);
    free(bytes);
    CHECK(oww != NULL, "tz_oww_create failed");

    size_t n_words = tz_oww_wake_word_count(oww);
    CHECK(n_words > 0 && n_words <= 32, "oww wake word count > 0");

    float *pcm = (float *)calloc(16000, sizeof(float));
    float *scores = (float *)calloc(n_words, sizeof(float));
    CHECK(pcm != NULL && scores != NULL, "alloc oww buffers");

    size_t out_count = 0;
    CHECK(tz_oww_process_pcm(oww, pcm, 16000, scores, 0, &out_count) == TZ_ERR_BUFFER_TOO_SMALL,
          "oww small buffer check");
    CHECK(out_count == n_words, "oww out_count matches wake_word_count");

    CHECK(tz_oww_process_pcm(oww, pcm, 16000, scores, n_words, &out_count) == TZ_OK,
          "oww process_pcm failed");
    CHECK(out_count == n_words, "oww out_count");

    printf("[C-API] 3/15 OpenWakeWord (%zu heads):", n_words);
    for (size_t i = 0; i < n_words; ++i) {
        char name[128];
        size_t name_len = 0;
        CHECK(tz_oww_wake_word_name(oww, i, name, sizeof(name), &name_len) == TZ_OK,
              "oww wake word name");
        CHECK(isfinite(scores[i]) && scores[i] >= 0.0f && scores[i] <= 1.0f, "oww score range");
        printf(" %s=%.4f", name, scores[i]);
    }
    printf(" (PASS)\n");

    CHECK(tz_oww_reset(oww) == TZ_OK, "tz_oww_reset failed");
    free(scores);
    free(pcm);
    tz_oww_free(oww);
    return 0;
}

static float dot_product(const float *a, const float *b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
}

static int test_bge_zh(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "bge_small_zh_v15_q4.bge")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzBgeZh *bge = tz_bge_create(bytes, len);
    free(bytes);
    CHECK(bge != NULL, "tz_bge_create failed");

    size_t dim = tz_bge_dim(bge);
    CHECK(dim == 512, "bge dim must be 512");

    float *v1 = (float *)calloc(dim, sizeof(float));
    float *v2 = (float *)calloc(dim, sizeof(float));
    float *v3 = (float *)calloc(dim, sizeof(float));
    CHECK(v1 && v2 && v3, "alloc bge vectors");

    size_t out_dim = 0;
    CHECK(tz_bge_embed_text(bge, "人工智能正在改变世界", 128, v1, 16, &out_dim) == TZ_ERR_BUFFER_TOO_SMALL,
          "bge small buffer check");
    CHECK(out_dim == dim, "bge reported required dim");

    CHECK(tz_bge_embed_text(bge, "人工智能正在改变世界", 128, v1, dim, &out_dim) == TZ_OK, "bge embed 1");
    CHECK(tz_bge_embed_text(bge, "AI技术正在深刻改变我们的生活", 128, v2, dim, &out_dim) == TZ_OK, "bge embed 2");
    CHECK(tz_bge_embed_text(bge, "今天晚上吃西红柿炒鸡蛋", 128, v3, dim, &out_dim) == TZ_OK, "bge embed 3");

    float norm1 = sqrtf(dot_product(v1, v1, dim));
    float sim_close = dot_product(v1, v2, dim);
    float sim_far = dot_product(v1, v3, dim);
    CHECK(fabsf(norm1 - 1.0f) < 1e-2f, "bge embedding must be unit L2-normalized");
    CHECK(sim_close > sim_far, "semantic similarity ordering failed");

    printf("[C-API] 4/15 BGE-zh (dim=%zu): norm=%.4f sim_close=%.4f > sim_far=%.4f (PASS)\n",
           dim, norm1, sim_close, sim_far);

    free(v3);
    free(v2);
    free(v1);
    tz_bge_free(bge);
    return 0;
}

static int test_yunet(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "yunet_2023mar_fp16.ynet")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzYuNet *yunet = tz_yunet_create(bytes, len);
    free(bytes);
    CHECK(yunet != NULL, "tz_yunet_create failed");

    const size_t w = 64;
    const size_t h = 64;
    uint8_t *rgba = (uint8_t *)calloc(w * h * 4, 1);
    CHECK(rgba != NULL, "alloc yunet rgba");
    for (size_t i = 0; i < w * h; ++i) {
        rgba[i * 4 + 0] = 120;
        rgba[i * 4 + 1] = 110;
        rgba[i * 4 + 2] = 100;
        rgba[i * 4 + 3] = 255;
    }

    TzFaceBox boxes[16];
    size_t count = 999;
    CHECK(tz_yunet_detect_rgba(yunet, rgba, w * h * 4, 0, h, 0.6f, 0.3f, boxes, 16, &count) == TZ_ERR_INVALID_ARG,
          "yunet zero width check");
    CHECK(tz_yunet_detect_rgba(yunet, rgba, w * h * 4, w, h, 0.6f, 0.3f, boxes, 16, &count) == TZ_OK,
          "yunet detect_rgba failed");

    printf("[C-API] 5/15 YuNet: 64x64 flat image detections=%zu (PASS)\n", count);
    free(rgba);
    tz_yunet_free(yunet);
    return 0;
}

static int test_realesrgan(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "realesrgan_general_x4v3_i8.esr")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzRealEsrgan *esr = tz_esrgan_create(bytes, len);
    free(bytes);
    CHECK(esr != NULL, "tz_esrgan_create failed");

    size_t scale = tz_esrgan_scale(esr);
    CHECK(scale == 4, "esrgan scale must be 4");

    const size_t w = 8;
    const size_t h = 8;
    const size_t in_bytes = w * h * 4;
    const size_t out_bytes = (w * scale) * (h * scale) * 4;
    uint8_t *in_rgba = (uint8_t *)malloc(in_bytes);
    uint8_t *out_rgba = (uint8_t *)malloc(out_bytes);
    CHECK(in_rgba && out_rgba, "alloc esrgan buffers");

    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            size_t idx = (y * w + x) * 4;
            in_rgba[idx + 0] = (uint8_t)(x * 32);
            in_rgba[idx + 1] = (uint8_t)(y * 32);
            in_rgba[idx + 2] = 128;
            in_rgba[idx + 3] = 255;
        }
    }

    size_t written = 0;
    CHECK(tz_esrgan_upscale_rgba(esr, in_rgba, in_bytes, w, h, out_rgba, 64, &written) == TZ_ERR_BUFFER_TOO_SMALL,
          "esrgan small buffer check");
    CHECK(written == out_bytes, "esrgan required output size == 4096");

    CHECK(tz_esrgan_upscale_rgba(esr, in_rgba, in_bytes, w, h, out_rgba, out_bytes, &written) == TZ_OK,
          "esrgan upscale_rgba failed");
    CHECK(written == out_bytes, "esrgan written == 4096");
    CHECK(out_rgba[3] == 255, "esrgan opaque alpha preserved");

    printf("[C-API] 6/15 Real-ESRGAN: %zux%zu -> %zux%zu (%zu bytes) pixel0=(%u,%u,%u,%u) (PASS)\n",
           w, h, w * scale, h * scale, written,
           (unsigned)out_rgba[0], (unsigned)out_rgba[1],
           (unsigned)out_rgba[2], (unsigned)out_rgba[3]);

    free(out_rgba);
    free(in_rgba);
    tz_esrgan_free(esr);
    return 0;
}

static int test_tinystories(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "tinystories_33m_q4.tllm")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzTinyStories *lm = tz_tinystories_create(bytes, len);
    free(bytes);
    CHECK(lm != NULL, "tz_tinystories_create failed");

    char out_buf[1024];
    size_t out_len = 0;
    const char *prompt = "Once upon a time";
    CHECK(tz_tinystories_generate(lm, prompt, 12, 0.0f, 1, 1.0f, 42, out_buf, sizeof(out_buf), &out_len) == TZ_OK,
          "tinystories generate failed");
    CHECK(out_len > strlen(prompt), "tinystories generated continuation");
    CHECK(strncmp(out_buf, prompt, strlen(prompt)) == 0, "tinystories preserves prompt prefix");

    printf("[C-API] 7/15 TinyStories (%zu bytes): \"%s\" (PASS)\n", out_len, out_buf);
    tz_tinystories_free(lm);
    return 0;
}

typedef struct StreamCollector {
    char buf[512];
    size_t len;
    size_t chunks;
    size_t stop_after;
} StreamCollector;

static int smollm2_collect_cb(const char *token_utf8, size_t token_len, void *user_data) {
    StreamCollector *c = (StreamCollector *)user_data;
    if (token_utf8 != NULL && token_len > 0 && c->len + token_len + 1 < sizeof(c->buf)) {
        memcpy(c->buf + c->len, token_utf8, token_len);
        c->len += token_len;
        c->buf[c->len] = '\0';
    }
    c->chunks += 1;
    if (c->stop_after > 0 && c->chunks >= c->stop_after) {
        return 0;
    }
    return 1;
}

static int test_smollm2(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "smollm2_135m_instruct_q4.sllm")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzSmolLm2 *smol = tz_smollm2_create(bytes, len);
    free(bytes);
    CHECK(smol != NULL, "tz_smollm2_create failed");

    char out_buf[1024];
    size_t out_len = 0;
    CHECK(tz_smollm2_chat(smol, NULL, "What is the capital of France?", 24, 0.0f, 1, 1.0f, 42,
                          out_buf, sizeof(out_buf), &out_len) == TZ_OK,
          "smollm2 chat failed");
    CHECK(out_len > 0 && strstr(out_buf, "Paris") != NULL, "smollm2 answer must mention Paris");

    /* Reset and verify streaming callback with early stop (stop after 3 chunks). */
    CHECK(tz_smollm2_reset(smol) == TZ_OK, "tz_smollm2_reset failed");
    StreamCollector col;
    memset(&col, 0, sizeof(col));
    col.stop_after = 3;
    size_t gen_tokens = 0;
    CHECK(tz_smollm2_chat_stream(smol, NULL, "Count from 1 to 10.", 32, 0.0f, 1, 1.0f, 42,
                                 smollm2_collect_cb, &col, &gen_tokens) == TZ_OK,
          "smollm2 chat_stream failed");
    CHECK(col.chunks == 3, "smollm2 stream callback must stop early at 3 chunks");
    CHECK(gen_tokens <= 6 && col.len > 0, "smollm2 early-stop token count");
    CHECK(tz_smollm2_chat_stream(smol, NULL, "Hi", 4, 0.0f, 1, 1.0f, 42, NULL, NULL, NULL) == TZ_ERR_NULL_PTR,
          "smollm2 stream NULL callback check");

    printf("[C-API] 8/15 SmolLM2: chat=\"%s\" | stream(early-stop@3)=\"%s\" (PASS)\n",
           out_buf, col.buf);
    tz_smollm2_free(smol);
    return 0;
}

static int test_glossa(const char *dir) {
    char glm_path[1024];
    char vocab_path[1024];
    char glx_path[1024];
    if (!build_path(glm_path, sizeof(glm_path), dir, "glossa_en2zh_v6_q4_mixed.glm") ||
        !build_path(vocab_path, sizeof(vocab_path), dir, "glossa_vocab_32k.json") ||
        !build_path(glx_path, sizeof(glx_path), dir, "glossa_en2zh_v5_6.glx")) {
        return 1;
    }
    size_t glm_len = 0;
    size_t vocab_len = 0;
    uint8_t *glm = read_file_bytes(glm_path, &glm_len);
    uint8_t *vocab = read_file_bytes(vocab_path, &vocab_len);
    if (!glm || !vocab) {
        free(glm);
        free(vocab);
        return 0;
    }

    TzGlossa *glossa = tz_glossa_create(glm, glm_len, vocab, vocab_len);
    free(glm);
    free(vocab);
    CHECK(glossa != NULL, "tz_glossa_create failed");

    size_t glx_len = 0;
    uint8_t *glx = read_file_bytes(glx_path, &glx_len);
    if (glx != NULL) {
        CHECK(tz_glossa_load_lexicon(glossa, glx, glx_len) == TZ_OK,
              "tz_glossa_load_lexicon failed");
        free(glx);
    }

    char out_buf[1024];
    size_t out_len = 0;
    const char *src = "Rust runs safely in the browser.";
    CHECK(tz_glossa_translate(glossa, src, out_buf, 4, &out_len) == TZ_ERR_BUFFER_TOO_SMALL,
          "glossa small buffer check");
    CHECK(out_len > 0, "glossa reported required length");
    CHECK(tz_glossa_translate(glossa, src, out_buf, sizeof(out_buf), &out_len) == TZ_OK,
          "glossa translate failed");
    CHECK(out_len > 0, "glossa translation must be non-empty");

    printf("[C-API] 9/15 Glossa (%zu bytes): \"%s\" -> \"%s\" (PASS)\n", out_len, src, out_buf);
    tz_glossa_free(glossa);
    return 0;
}

static int test_ppocr(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "pp_ocrv5_mobile_i8.pocr")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzPpOcr *ocr = tz_ppocr_create(bytes, len);
    free(bytes);
    CHECK(ocr != NULL, "tz_ppocr_create failed");

    const size_t w = 64;
    const size_t h = 32;
    uint8_t *rgba = (uint8_t *)malloc(w * h * 4);
    CHECK(rgba != NULL, "alloc ppocr rgba");
    memset(rgba, 255, w * h * 4);

    char out_json[1024];
    size_t out_len = 0;
    CHECK(tz_ppocr_recognize_rgba(ocr, rgba, w * h * 4, 0, h, out_json, sizeof(out_json), &out_len) == TZ_ERR_INVALID_ARG,
          "ppocr zero width check");
    CHECK(tz_ppocr_recognize_rgba(ocr, rgba, w * h * 4, w, h, out_json, sizeof(out_json), &out_len) == TZ_OK,
          "ppocr recognize_rgba failed");
    CHECK(out_len >= 2 && out_json[0] == '[' && out_json[out_len - 1] == ']',
          "ppocr output must be a JSON array");

    printf("[C-API] 10/15 PP-OCRv5: 64x32 blank canvas -> %s (PASS)\n", out_json);
    free(rgba);
    tz_ppocr_free(ocr);
    return 0;
}

static int test_tinyasr(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "tinyasr_zh_mixed23b.tzf")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        if (!build_path(path, sizeof(path), dir, "tinyasr_zh_rvq3b.tzf")) {
            return 1;
        }
        bytes = read_file_bytes(path, &len);
    }
    if (!bytes) {
        return 0;
    }

    TzTinyAsr *asr = tz_tinyasr_create(bytes, len);
    free(bytes);
    CHECK(asr != NULL, "tz_tinyasr_create failed");

    float *pcm = (float *)calloc(16000, sizeof(float));
    CHECK(pcm != NULL, "alloc tinyasr pcm");

    char out_buf[512];
    size_t out_len = 0;
    CHECK(tz_tinyasr_transcribe(asr, pcm, 16000, 0, 1, out_buf, sizeof(out_buf), &out_len) == TZ_OK,
          "tinyasr transcribe failed");

    printf("[C-API] 11/15 TinyASR: 1.0s silence -> \"%s\" (%zu bytes) (PASS)\n", out_buf, out_len);
    free(pcm);
    tz_tinyasr_free(asr);
    return 0;
}

static int test_chotu_tts(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "chotu_v0_3_stream_i8.ctts")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzChotuTts *tts = tz_chotu_tts_create(bytes, len);
    free(bytes);
    CHECK(tts != NULL, "tz_chotu_tts_create failed");

    uint32_t sr = tz_chotu_tts_sample_rate(tts);
    CHECK(sr == 24000, "chotu-tts sample rate must be 24000");

    /* Optional real speaker embedding from studio/public/models/voices/af_bella.bin (224 floats). */
    float voice[224];
    const float *voice_ptr = NULL;
    size_t voice_len = 0;
    char voice_path[1024];
    if (build_path(voice_path, sizeof(voice_path), dir, "voices/af_bella.bin")) {
        size_t vbytes_len = 0;
        uint8_t *vbytes = read_file_bytes(voice_path, &vbytes_len);
        if (vbytes != NULL && vbytes_len == sizeof(voice)) {
            memcpy(voice, vbytes, sizeof(voice));
            voice_ptr = voice;
            voice_len = 224;
        }
        free(vbytes);
    }

    /* IPA phoneme IDs for "hello." from studio/public/models/vocab.json. */
    const uint32_t phonemes[5] = {50, 83, 54, 31, 4};
    const size_t cap = 48000;
    float *pcm_out = (float *)calloc(cap, sizeof(float));
    CHECK(pcm_out != NULL, "alloc chotu pcm_out");

    size_t written = 0;
    CHECK(tz_chotu_tts_synthesize(tts, phonemes, 5, voice_ptr, voice_len, 0, pcm_out, cap, &written) == TZ_OK,
          "chotu-tts synthesize failed");
    CHECK(written > 0 && written <= cap, "chotu-tts produced non-empty PCM");

    double rms = 0.0;
    for (size_t i = 0; i < written; ++i) {
        CHECK(isfinite(pcm_out[i]), "chotu-tts PCM sample must be finite");
        rms += (double)pcm_out[i] * (double)pcm_out[i];
    }
    rms = sqrt(rms / (double)written);
    CHECK(tz_chotu_tts_reset(tts) == TZ_OK, "tz_chotu_tts_reset failed");

    printf("[C-API] 12/15 Chotu-TTS (%u Hz): 5 phonemes -> %zu samples (%.2fs) rms=%.4f (PASS)\n",
           (unsigned)sr, written, (double)written / (double)sr, rms);
    free(pcm_out);
    tz_chotu_tts_free(tts);
    return 0;
}

static int test_reranker(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "minilm_l6_reranker_q4.rerank")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzMiniLmReranker *rr = tz_reranker_create(bytes, len);
    free(bytes);
    CHECK(rr != NULL, "tz_reranker_create failed");

    const char *query = "How does WebAssembly SIMD accelerate browser AI?";
    const char *rel = "WebAssembly SIMD128 vectorizes float32 and int8 dot products directly in the browser for fast neural network inference.";
    const char *irr = "Whisk eggs with salt and cook slowly in a buttered skillet.";

    float logit_rel = 0.0f;
    float score_rel = 0.0f;
    float logit_irr = 0.0f;
    float score_irr = 0.0f;
    CHECK(tz_reranker_score(rr, query, rel, 256, NULL, NULL) == TZ_ERR_NULL_PTR,
          "reranker both outputs NULL check");
    CHECK(tz_reranker_score(rr, query, rel, 256, &logit_rel, &score_rel) == TZ_OK,
          "reranker relevant score failed");
    CHECK(tz_reranker_score(rr, query, irr, 256, &logit_irr, &score_irr) == TZ_OK,
          "reranker irrelevant score failed");
    CHECK(isfinite(logit_rel) && isfinite(logit_irr), "reranker logits must be finite");
    CHECK(score_rel > 0.5f && score_rel <= 1.0f, "relevant sigmoid score > 0.5");
    CHECK(score_irr >= 0.0f && score_irr < 0.5f, "irrelevant sigmoid score < 0.5");
    CHECK(logit_rel > logit_irr + 5.0f, "relevant logit must strongly beat irrelevant passage");

    printf("[C-API] 13/15 MiniLM-Reranker: rel=(logit=%.2f, p=%.4f) > irr=(logit=%.2f, p=%.4f) (PASS)\n",
           logit_rel, score_rel, logit_irr, score_irr);
    tz_reranker_free(rr);
    return 0;
}

static int test_moonshine(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "moonshine_tiny_q4.mshn")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzMoonshineHandle *ms = NULL;
    CHECK(tz_moonshine_create(bytes, len, &ms) == TZ_OK && ms != NULL,
          "tz_moonshine_create failed");
    free(bytes);

    /* Prefer real 16 kHz English demo WAV if present next to models dir; fallback to 1s PCM. */
    char wav_path[1024];
    size_t num_samples = 0;
    float *pcm = NULL;
    const char *audio_src = "1.0s silence";
    if (build_path(wav_path, sizeof(wav_path), dir, "../samples/en_demo.wav")) {
        pcm = read_wav_pcm16_mono(wav_path, &num_samples);
        if (pcm != NULL && num_samples > 0) {
            audio_src = "en_demo.wav";
        }
    }
    if (!pcm) {
        num_samples = 16000;
        pcm = (float *)calloc(num_samples, sizeof(float));
        CHECK(pcm != NULL, "alloc moonshine fallback pcm");
    }

    char out_buf[1024];
    size_t out_len = 0;
    CHECK(tz_moonshine_transcribe(ms, pcm, num_samples, 0, out_buf, sizeof(out_buf), &out_len) == TZ_OK,
          "tz_moonshine_transcribe failed");
    if (strcmp(audio_src, "en_demo.wav") == 0) {
        CHECK(out_len > 0, "moonshine must produce non-empty transcript for en_demo.wav");
        char tiny_buf[4];
        size_t req_len = 0;
        CHECK(tz_moonshine_transcribe(ms, pcm, num_samples, 0, tiny_buf, sizeof(tiny_buf), &req_len) == TZ_ERR_BUFFER_TOO_SMALL,
              "moonshine small buffer check");
        CHECK(req_len == out_len, "moonshine reported required length");
    }

    printf("[C-API] 14/15 Moonshine-Tiny (%s, %zu samples): \"%s\" (%zu bytes) (PASS)\n",
           audio_src, num_samples, out_buf, out_len);
    free(pcm);
    tz_moonshine_free(ms);
    return 0;
}

static int test_openmed_pii(const char *dir) {
    char path[1024];
    if (!build_path(path, sizeof(path), dir, "openmed_pii_33m_q4.pii")) {
        return 1;
    }
    size_t len = 0;
    uint8_t *bytes = read_file_bytes(path, &len);
    if (!bytes) {
        return 0;
    }

    TzPiiHandle *pii = NULL;
    CHECK(tz_pii_create(bytes, len, &pii) == TZ_OK && pii != NULL,
          "tz_pii_create failed");
    free(bytes);

    const char *sample = "Email john.doe@example.com, SSN 123-45-6789";
    char detect_buf[2048];
    char redact_label_buf[2048];
    char redact_mask_buf[2048];
    size_t detect_len = 0;
    size_t label_len = 0;
    size_t mask_len = 0;

    CHECK(tz_pii_detect_json(pii, sample, 1.5f, detect_buf, sizeof(detect_buf), &detect_len) == TZ_ERR_INVALID_ARG,
          "pii invalid min_score check");
    CHECK(tz_pii_redact_json(pii, sample, 0.5f, 99, redact_label_buf, sizeof(redact_label_buf), &label_len) == TZ_ERR_INVALID_ARG,
          "pii invalid mask_style check");

    CHECK(tz_pii_detect_json(pii, sample, 0.5f, detect_buf, sizeof(detect_buf), &detect_len) == TZ_OK,
          "tz_pii_detect_json failed");
    CHECK(detect_len >= 2 && detect_buf[0] == '[' && detect_buf[detect_len - 1] == ']',
          "pii detect output must be JSON array");

    char tiny_buf[8];
    size_t req_len = 0;
    CHECK(tz_pii_redact_json(pii, sample, 0.5f, 0, tiny_buf, sizeof(tiny_buf), &req_len) == TZ_ERR_BUFFER_TOO_SMALL,
          "pii small buffer check");
    CHECK(req_len > sizeof(tiny_buf), "pii reported required length");

    CHECK(tz_pii_redact_json(pii, sample, 0.5f, 0, redact_label_buf, sizeof(redact_label_buf), &label_len) == TZ_OK,
          "tz_pii_redact_json(label) failed");
    CHECK(strstr(redact_label_buf, "[EMAIL]") != NULL, "pii label redaction must contain [EMAIL]");
    CHECK(strstr(redact_label_buf, "[SSN]") != NULL, "pii label redaction must contain [SSN]");

    CHECK(tz_pii_redact_json(pii, sample, 0.5f, 1, redact_mask_buf, sizeof(redact_mask_buf), &mask_len) == TZ_OK,
          "tz_pii_redact_json(asterisks) failed");
    CHECK(strstr(redact_mask_buf, "***") != NULL, "pii asterisks redaction must contain ***");

    printf("[C-API] 15/15 OpenMed-PII: label=%s | asterisks=%s (PASS)\n",
           redact_label_buf, redact_mask_buf);
    tz_pii_free(pii);
    return 0;
}

int main(int argc, char **argv) {
    if (test_error_and_null_guards() != 0) {
        return 1;
    }

    const char *models_dir = NULL;
    if (argc > 1 && argv[1][0] != '\0') {
        models_dir = argv[1];
    } else {
        models_dir = getenv("TENSA_ZOO_MODELS_DIR");
    }

    if (models_dir != NULL && models_dir[0] != '\0') {
        printf("[C-API] Running live checkpoint tests from: %s\n", models_dir);
        if (test_silero_vad(models_dir) != 0) return 1;
        if (test_gtcrn(models_dir) != 0) return 1;
        if (test_openwakeword(models_dir) != 0) return 1;
        if (test_bge_zh(models_dir) != 0) return 1;
        if (test_yunet(models_dir) != 0) return 1;
        if (test_realesrgan(models_dir) != 0) return 1;
        if (test_tinystories(models_dir) != 0) return 1;
        if (test_smollm2(models_dir) != 0) return 1;
        if (test_glossa(models_dir) != 0) return 1;
        if (test_ppocr(models_dir) != 0) return 1;
        if (test_tinyasr(models_dir) != 0) return 1;
        if (test_chotu_tts(models_dir) != 0) return 1;
        if (test_reranker(models_dir) != 0) return 1;
        if (test_moonshine(models_dir) != 0) return 1;
        if (test_openmed_pii(models_dir) != 0) return 1;
    } else {
        printf("[C-API] No models dir provided; skipped live checkpoint tests.\n");
    }

    printf("[C-API] ALL SMOKE TESTS PASSED\n");
    return 0;
}
