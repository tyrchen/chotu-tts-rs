# Tensa-Zoo Native FFI SDK — C99, Swift & Kotlin (JNA + Direct JNI)

`sdk/native` compiles **15 pure-Rust `tensa-zoo` edge AI engines** into a single C ABI library (`libtensa_zoo_ffi.a` / `.so` / `.dylib`) with zero Python or C++ runtime dependencies, strict `#![deny(clippy::undocumented_unsafe_blocks)]`, panic isolation (`std::panic::catch_unwind`) on every entrypoint, and thread-local diagnostics via `tz_last_error()`.

## Supported Models (15)

| # | Model | C Prefix | Swift Wrapper | Kotlin Wrapper | Direct JNI (`--features jni`) |
|---|-------|----------|---------------|----------------|-------------------------------|
| 1 | Silero VAD v5 | `tz_vad_*` | `SileroVad` | `SileroVad` | `vadCreate` / `vadFree` / `vadReset` / `vadProcessChunk` |
| 2 | GTCRN Speech Denoise | `tz_gtcrn_*` | `GtcrnDenoiser` | `GtcrnDenoiser` | — |
| 3 | OpenWakeWord KWS | `tz_oww_*` | `OpenWakeWord` | `OpenWakeWord` | — |
| 4 | BGE-small-zh-v1.5 | `tz_bge_*` | `BgeZhEmbedder` | `BgeZhEmbedder` | `bgeCreate` / `bgeFree` / `bgeDim` / `bgeEmbedText` |
| 5 | YuNet Face Detection | `tz_yunet_*` | `YuNetDetector` | `YuNetDetector` | — |
| 6 | Real-ESRGAN x4v3 | `tz_esrgan_*` | `RealEsrganUpscaler` | `RealEsrganUpscaler` | — |
| 7 | TinyStories-33M LM | `tz_tinystories_*` | `TinyStoriesLm` | `TinyStoriesLm` | — |
| 8 | SmolLM2-135M-Instruct | `tz_smollm2_*` | `SmolLM2` | `SmolLm2` | `smollm2Create` / `smollm2Free` / `smollm2Reset` / `smollm2Chat` |
| 9 | Glossa EN→ZH NMT | `tz_glossa_*` | `GlossaTranslator` | `GlossaTranslator` | `glossaCreate` / `glossaFree` / `glossaLoadLexicon` / `glossaTranslate` |
| 10 | PP-OCRv5 Mobile OCR | `tz_ppocr_*` | `PpOcrRecognizer` | `PpOcrRecognizer` | — |
| 11 | TinyASR Bilingual ASR | `tz_tinyasr_*` | `TinyAsrTranscriber` | `TinyAsrTranscriber` | — |
| 12 | Chotu-TTS v0.3 Speech | `tz_chotu_tts_*` | `ChotuTtsSynthesizer` | `ChotuTtsSynthesizer` | — |
| 13 | MiniLM-L6-v2 Reranker | `tz_reranker_*` | `MiniLmReranker` | `MiniLmReranker` | `rerankerCreate` / `rerankerFree` / `rerankerScore` |
| 14 | Moonshine-Tiny 27M ASR | `tz_moonshine_*` | `MoonshineTranscriber` | `MoonshineTranscriber` | `moonshineCreate` / `moonshineFree` / `moonshineTranscribe` |
| 15 | OpenMed-PII 33M NER | `tz_pii_*` | `OpenMedPii` | `OpenMedPii` | `piiCreate` / `piiFree` / `piiDetectJson` / `piiRedactJson` |

## Android Zero-Dependency JNI Build (`--features jni`)

To build Android shared libraries with direct `Java_io_tensazoo_nativeffi_TensaZooJni_*` JNI symbols (no external JNI crate in Rust and no JNA AAR required on Android):

```bash
cargo ndk \
  -t arm64-v8a \
  -t x86_64 \
  -o app/src/main/jniLibs \
  build --release --features jni --manifest-path sdk/native/Cargo.toml
```

Verify the JNI bridge locally on host:

```bash
cargo clippy --manifest-path sdk/native/Cargo.toml --features jni --all-targets -- -D warnings
cargo test --manifest-path sdk/native/Cargo.toml --features jni
```

## Apple XCFramework Build

Install the desired Apple Rust targets (`aarch64-apple-darwin`, `aarch64-apple-ios`, `aarch64-apple-ios-sim`), then run:

```bash
sdk/native/scripts/build-xcframework.sh
```

Options:
- `--output <path>`: Custom `.xcframework` output path or parent directory (directory paths without `.xcframework` suffix become `<path>/TensaZoo.xcframework`).
- `--targets <csv>`: Subset of targets or aliases (`macos`, `macos-arm64`, `macos-x64`, `ios`, `ios-sim`, or full Rust triples like `aarch64-apple-darwin`).
- `--skip-build`: Package already-built `libtensa_zoo_ffi.a` archives without re-running `cargo build`.

Quick macOS-only verification:

```bash
sdk/native/scripts/build-xcframework.sh --targets macos --output /tmp/tensa_zoo_xcf_test
ls -la /tmp/tensa_zoo_xcf_test/TensaZoo.xcframework
rm -rf /tmp/tensa_zoo_xcf_test
```

## Verification (C99 + Live Linked macOS Swift Smoke)

Run the 15-model C99 smoke suite and Swift typecheck:

```bash
make check-native-ffi STUDIO_MODELS=studio/public/models
```

Compile and run the live linked macOS Swift smoke executable (`TensaZoo.version`, `OpenMedPii`, `GlossaTranslator`, `MiniLmReranker`):

```bash
FFI_TARGET=$(cargo metadata --manifest-path sdk/native/Cargo.toml --format-version 1 --no-deps | bun -e 'console.log(JSON.parse(await Bun.stdin.text()).target_directory)')
swiftc -O -warnings-as-errors \
  -I sdk/native/swift/Sources/CTensaZoo \
  sdk/native/swift/Sources/TensaZoo/TensaZoo.swift \
  sdk/native/tests/swift_smoke.swift \
  "$FFI_TARGET/release/libtensa_zoo_ffi.a" \
  -o /tmp/tensa_zoo_swift_smoke
/tmp/tensa_zoo_swift_smoke studio/public/models
rm -f /tmp/tensa_zoo_swift_smoke
```

See [kotlin/README.md](kotlin/README.md) for Android `cargo-ndk`, Direct JNI (`TensaZooJni`), JNA, and Desktop JVM setup.
