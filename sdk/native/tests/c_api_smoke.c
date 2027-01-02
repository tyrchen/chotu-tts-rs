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

static int test_error_and_null_guards(void) {
    const char *ver = tz_version();
    CHECK(ver != NULL && strlen(ver) > 0, "tz_version must be non-empty");
    printf("[C-API] tensa-zoo version: %s\n", ver);

    const uint8_t bad_header[8] = {'N', 'O', 'P', 'E', 1, 2, 3, 4};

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

    float prob = -1.0f;
    CHECK(tz_vad_reset(NULL) == TZ_ERR_NULL_PTR, "tz_vad_reset(NULL)");
    CHECK(tz_vad_process_chunk(NULL, NULL, 0, &prob) == TZ_ERR_NULL_PTR, "tz_vad_process_chunk(NULL)");
    CHECK(tz_gtcrn_reset(NULL) == TZ_ERR_NULL_PTR, "tz_gtcrn_reset(NULL)");
    CHECK(tz_oww_wake_word_count(NULL) == 0, "tz_oww_wake_word_count(NULL)");
    CHECK(tz_bge_dim(NULL) == 0, "tz_bge_dim(NULL)");
    CHECK(tz_esrgan_scale(NULL) == 0, "tz_esrgan_scale(NULL)");

    /* Freeing NULL pointers must be safe no-ops. */
    tz_vad_free(NULL);
    tz_gtcrn_free(NULL);
    tz_oww_free(NULL);
    tz_bge_free(NULL);
    tz_yunet_free(NULL);
    tz_esrgan_free(NULL);
    tz_tinystories_free(NULL);

    printf("[C-API] null/invalid-header guards: PASS\n");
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

    printf("[C-API] SileroVAD: silence=%.4f tone=%.4f (PASS)\n", prob_sil, prob_tone);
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

    printf("[C-API] GTCRN: 1600 samples rms_in=%.4f rms_out=%.4f (PASS)\n", rms_in, rms_out);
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

    printf("[C-API] OpenWakeWord (%zu heads):", n_words);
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

    printf("[C-API] BGE-zh (dim=%zu): norm=%.4f sim_close=%.4f > sim_far=%.4f (PASS)\n",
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

    printf("[C-API] YuNet: 64x64 flat image detections=%zu (PASS)\n", count);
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

    printf("[C-API] Real-ESRGAN: %zux%zu -> %zux%zu (%zu bytes) pixel0=(%u,%u,%u,%u) (PASS)\n",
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

    printf("[C-API] TinyStories (%zu bytes): \"%s\" (PASS)\n", out_len, out_buf);
    tz_tinystories_free(lm);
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
    } else {
        printf("[C-API] No models dir provided; skipped live checkpoint tests.\n");
    }

    printf("[C-API] ALL SMOKE TESTS PASSED\n");
    return 0;
}
