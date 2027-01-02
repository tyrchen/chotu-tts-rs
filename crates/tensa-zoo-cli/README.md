# `tensa-zoo-cli` (`tz`)

Unified, pure-Rust, zero-third-party-dependency edge AI CLI for running local Tensa-Zoo models directly from the terminal and Unix pipelines.

- **Zero Python, zero external Rust crates** beyond workspace engines (`tensa-zoo-rt`, `tensa-zoo-pack`, and `models/*/core`)
- **`#![forbid(unsafe_code)]`** throughout the CLI and media decoders
- **Pipe-friendly stdout/stderr split**: clean inference results on `stdout`, latency/RTF/tok/s metrics on `stderr`
- **Smart weight discovery & SHA-256 verified fetch**: checks `--model-path`, `--models-dir`, `TENSA_ZOO_MODELS_DIR`, `./studio/public/models`, and `$HOME/.cache/tensa-zoo/models`

## Build

```bash
cargo build --release -p tensa-zoo-cli
# Binary: target/release/tz
```

## Subcommands & Examples

### 1. Inspect local models or fetch from Hugging Face Hub

```bash
tz models
tz fetch pii
tz fetch all --dry-run
```

### 2. Unix pipeline: redact PII then translate EN -> ZH

```bash
cat note.txt | tz pii --redact | tz translate
```

### 3. PII detection & redaction (`openmed-pii-core`)

```bash
tz pii --redact "Email john.doe@example.com or call 415-555-0199"
tz pii --redact --style mask "Email john.doe@example.com"
tz pii --json --min-score 0.5 note.txt
```

### 4. Translation (`glossa-core` / `opus-mt-core`)

```bash
tz translate "Rust runs safely in the browser."
tz translate --engine opus-mt "Rust runs safely in the browser."
```

### 5. Speech-to-text (`moonshine-tiny-core` / `tinyasr-core`)

Supports PCM16 and IEEE Float32 RIFF WAV files (mono/stereo, auto-resampled to 16 kHz):

```bash
tz asr studio/public/samples/en_demo.wav --lang en
tz asr studio/public/samples/zh_demo.wav --lang zh
```

### 6. Semantic embeddings & similarity (`bge-zh-core`)

```bash
tz embed "Rust WebAssembly" --compare "WASM browser inference"
tz embed "Rust WebAssembly" > vec.json
```

### 7. Local OCR (`pp-ocrv5-core`)

Pure-Rust decoder supports uncompressed 24/32-bit BMP, binary P6 PPM, and binary P5 PGM:

```bash
tz ocr scan.bmp
tz ocr scan.ppm --json
```

### 8. Streaming local LLM chat & REPL (`smollm2-core`)

```bash
# One-shot streaming
tz chat "What is the capital of France?" --max-tokens 24 --temp 0

# Interactive multi-turn REPL (KV-cache persisted across turns)
tz chat
```
