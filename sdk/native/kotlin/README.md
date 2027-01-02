# Tensa-Zoo Native FFI SDK — Kotlin / Android / JVM & Apple Build Guide

`sdk/native` compiles 15 pure-Rust `tensa-zoo` engines (`Silero VAD v5`, `GTCRN`, `OpenWakeWord`, `BGE-small-zh-v1.5`, `YuNet`, `Real-ESRGAN x4v3`, `TinyStories-33M`, `SmolLM2-135M-Instruct`, `Glossa EN->ZH`, `PP-OCRv5 Mobile`, `TinyASR`, `Chotu-TTS v0.3`, `MiniLM-L6-v2 Reranker`, `Moonshine-Tiny 27M`, and `OpenMed-PII 33M`) into a single C ABI library (`libtensa_zoo_ffi.a` / `libtensa_zoo_ffi.so` / `libtensa_zoo_ffi.dylib`) with zero Python or C++ runtime dependencies.

## 1. Android (`aarch64-linux-android` & `x86_64-linux-android`)

Install Android Rust targets and `cargo-ndk`:

```bash
rustup target add aarch64-linux-android x86_64-linux-android
cargo install cargo-ndk
```

Build shared libraries directly into your Android app's `jniLibs/` directory (add `--features jni` to enable direct `TensaZooJni` zero-dependency JNI bindings without JNA):

```bash
cargo ndk \
  -t arm64-v8a \
  -t x86_64 \
  -o app/src/main/jniLibs \
  build --release --features jni --manifest-path sdk/native/Cargo.toml
```

Add JNA to your Android `build.gradle.kts`:

```kotlin
dependencies {
    implementation("net.java.dev.jna:jna:5.15.0@aar")
}
```

Copy `sdk/native/kotlin/TensaZoo.kt` into `app/src/main/kotlin/io/tensazoo/nativeffi/TensaZoo.kt` and call any engine with automatic resource cleanup:

```kotlin
import io.tensazoo.nativeffi.BgeZhEmbedder
import io.tensazoo.nativeffi.SileroVad
import java.io.File

SileroVad(File("silero_vad_v5_fp16.svad")).use { vad ->
    val prob = vad.processChunk(FloatArray(512))
    println("Speech probability: $prob")
}

BgeZhEmbedder(File("bge_small_zh_v15_q4.bge")).use { bge ->
    val embedding = bge.embed("边缘侧纯 Rust 推理引擎")
    println("Embedding dim=${embedding.size}")
}
```

## 2. Desktop JVM (macOS / Linux)

Build the native dynamic library for the host platform:

```bash
cargo build --release --manifest-path sdk/native/Cargo.toml
```

Add JNA (`net.java.dev.jna:jna:5.15.0`) and pass the library directory via `-Djna.library.path=<target_dir>/release` (resolved with `cargo metadata --manifest-path sdk/native/Cargo.toml --format-version 1 --no-deps`).

## 3. Apple Platforms (`aarch64-apple-darwin`, `aarch64-apple-ios`, `aarch64-apple-ios-sim`)

Install Apple targets:

```bash
rustup target add aarch64-apple-darwin aarch64-apple-ios aarch64-apple-ios-sim
```

Build static libraries for macOS, iOS device, and iOS Simulator:

```bash
cargo build --release --target aarch64-apple-darwin --manifest-path sdk/native/Cargo.toml
cargo build --release --target aarch64-apple-ios --manifest-path sdk/native/Cargo.toml
cargo build --release --target aarch64-apple-ios-sim --manifest-path sdk/native/Cargo.toml
```

Package an `XCFramework` from the static libraries and `sdk/native/include`:

```bash
TARGET_DIR=$(cargo metadata --manifest-path sdk/native/Cargo.toml --format-version 1 --no-deps | bun -e 'console.log(JSON.parse(await Bun.stdin.text()).target_directory)')

xcodebuild -create-xcframework \
  -library "$TARGET_DIR/aarch64-apple-darwin/release/libtensa_zoo_ffi.a" \
  -headers sdk/native/include \
  -library "$TARGET_DIR/aarch64-apple-ios/release/libtensa_zoo_ffi.a" \
  -headers sdk/native/include \
  -library "$TARGET_DIR/aarch64-apple-ios-sim/release/libtensa_zoo_ffi.a" \
  -headers sdk/native/include \
  -output build/TensaZooFFI.xcframework
```

Then add `sdk/native/swift` as a local Swift Package dependency and link `TensaZooFFI.xcframework`:

```swift
import TensaZoo

let vad = try SileroVad(modelPath: "silero_vad_v5_fp16.svad")
let speechProb = try vad.processChunk([Float](repeating: 0, count: 512))
print("tensa-zoo v\(TensaZoo.version): prob=\(speechProb)")
```
