# Tensa-Zoo Native FFI SDK — C99, Swift & Kotlin

`sdk/native` compiles **13 pure-Rust `tensa-zoo` edge AI engines** into a single C ABI library (`libtensa_zoo_ffi.a` / `.so` / `.dylib`) with zero Python or C++ runtime dependencies, strict `#![deny(clippy::undocumented_unsafe_blocks)]`, panic isolation (`std::panic::catch_unwind`) on every entrypoint, and thread-local diagnostics via `tz_last_error()`.

## Supported Models (13)

| # | Model | C Prefix | Swift Wrapper | Kotlin Wrapper |
|---|-------|----------|---------------|----------------|
| 1 | Silero VAD v5 | `tz_vad_*` | `SileroVad` | `SileroVad` |
| 2 | GTCRN Speech Denoise | `tz_gtcrn_*` | `GtcrnDenoiser` | `GtcrnDenoiser` |
| 3 | OpenWakeWord KWS | `tz_oww_*` | `OpenWakeWord` | `OpenWakeWord` |
| 4 | BGE-small-zh-v1.5 | `tz_bge_*` | `BgeZhEmbedder` | `BgeZhEmbedder` |
| 5 | YuNet Face Detection | `tz_yunet_*` | `YuNetDetector` | `YuNetDetector` |
| 6 | Real-ESRGAN x4v3 | `tz_esrgan_*` | `RealEsrganUpscaler` | `RealEsrganUpscaler` |
| 7 | TinyStories-33M LM | `tz_tinystories_*` | `TinyStoriesLm` | `TinyStoriesLm` |
| 8 | SmolLM2-135M-Instruct | `tz_smollm2_*` | `SmolLM2` | `SmolLm2` |
| 9 | Glossa EN→ZH NMT | `tz_glossa_*` | `GlossaTranslator` | `GlossaTranslator` |
| 10 | PP-OCRv5 Mobile OCR | `tz_ppocr_*` | `PpOcrRecognizer` | `PpOcrRecognizer` |
| 11 | TinyASR Bilingual ASR | `tz_tinyasr_*` | `TinyAsrTranscriber` | `TinyAsrTranscriber` |
| 12 | Chotu-TTS v0.3 Speech | `tz_chotu_tts_*` | `ChotuTtsSynthesizer` | `ChotuTtsSynthesizer` |
| 13 | MiniLM-L6-v2 Reranker | `tz_reranker_*` | `MiniLmReranker` | `MiniLmReranker` |

## Apple XCFramework Build

Install the desired Apple Rust targets (`aarch64-apple-darwin`, `aarch64-apple-ios`, `aarch64-apple-ios-sim`), then run:

```bash
sdk/native/scripts/build-xcframework.sh
```

Options:
- `--output <path>`: Custom output path (default: `<target_dir>/TensaZoo.xcframework`).
- `--targets <csv>`: Subset of targets (e.g. `--targets aarch64-apple-darwin`).
- `--skip-build`: Package already-built `libtensa_zoo_ffi.a` archives without re-running `cargo build`.

## Verification

```bash
make check-native-ffi STUDIO_MODELS=studio/public/models
```

See [kotlin/README.md](kotlin/README.md) for Android `cargo-ndk` / JNA and Desktop JVM setup.
