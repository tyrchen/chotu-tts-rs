# tensa-zoo

[中文说明](./README.zh-CN.md) · [Live Site & Studio (GitHub Pages)](https://tyrchen.github.io/tensa-zoo/) · [Tensa Engine](https://github.com/tyrchen/tensa) · [Chotu-TTS Weights (HF)](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt) · [Public Dataset (HF)](https://huggingface.co/datasets/mlpupil/chotu-v03-bilingual-lance)

**Pure-Rust, zero-Python hub for ultra-compact edge & browser AI models** — built on a shared `#![forbid(unsafe_code)]` WebAssembly SIMD128 runtime ([`crates/tensa-zoo-rt`](./crates/tensa-zoo-rt/)), per-model inference engines & [`tensa`](https://github.com/tyrchen/tensa) GPU trainers ([`models/`](./models/)), and a unified, pluggable, bilingual (`EN` / `zh-CN`) **[Tensa-Zoo Studio](./studio/)** that runs identically on localhost and GitHub Pages.

---

## Models in the Zoo (29 Cross-Modality Edge Models)

All 29 models run 100% locally in pure Rust + WebAssembly (`+simd128` & `+relaxed-simd` dual-binary auto-selection) on top of [`tensa-cpu-kernels`](https://github.com/tyrchen/tensa) with `#![forbid(unsafe_code)]`, zero runtime crates, and zero Python.

| Model | Domain / Task | Compact Weights | WASM Engine (raw / gz) | Browser Speed (V8 `relaxed-simd`) | Directory |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`chotu-tts`** | Bilingual (`zh + en`) streaming TTS | **`909 KB`** (`.ctts` INT8) | `65 KB` / `~27 KB` | **`40–45× RT`** (`<10 ms` TTFA) | [`models/chotu-tts/`](./models/chotu-tts/) |
| **`tinyasr`** | Bilingual (`zh + en`) streaming ASR | **`18.5–25.0 MiB`** (`.tzf.gz`) | `323 KB` / `~128 KB` | **`3.3–5.0× RT`** (Live Mic) | [`models/tinyasr/`](./models/tinyasr/) |
| **`moonshine-tiny`** | English Raw-Waveform ASR (27.1M Partial-RoPE 6+6) | **`17.24 MiB`** (`.mshn` Q4) | `119 KB` / `~45 KB` | **`20–28× RT`** (`RTF 0.036`) | [`models/moonshine-tiny/`](./models/moonshine-tiny/) |
| **`silero-vad`** | Voice Activity Detection (16 kHz) | **`541 KB`** (`.svad` INT8) | `54 KB` / `~23 KB` | **`< 0.3 ms / 32 ms`** frame | [`models/silero-vad/`](./models/silero-vad/) |
| **`openwakeword`** | Multi-Wake-Word Streaming KWS (`hey_jarvis`, `alexa`, `hey_mycroft`) | **`1.06 MiB`** (`.oww` INT8) | `82 KB` / `~35 KB` | **`2.8 ms / 80 ms`** (**`29× RT`**) | [`models/openwakeword/`](./models/openwakeword/) |
| **`gtcrn`** | Speech Denoising / Enhancement (16 kHz) | **`98 KB`** (`.gtcrn` FP16) | `61 KB` / `~26 KB` | **`> 30× RT`** streaming | [`models/gtcrn/`](./models/gtcrn/) |
| **`smart-turn`** | Conversational Turn-Taking (Whisper) | **`4.84 MiB`** (`.sturn` Q4) | `124 KB` / `~49 KB` | **`~45 ms`** / utterance | [`models/smart-turn/`](./models/smart-turn/) |
| **`campplus`** | Speaker Verification / Voiceprint (192-d) | **`7.20 MiB`** (`.camp` INT8) | `115 KB` / `~44 KB` | **`~8.4× RT`** (3s audio) | [`models/campplus/`](./models/campplus/) |
| **`ced-tiny`** | Audio Event Tagging (527 AudioSet classes) | **`3.13 MiB`** (`.ced` Q4) | `128 KB` / `~53 KB` | **`~22 ms`** / 2s clip | [`models/ced-tiny/`](./models/ced-tiny/) |
| **`snac`** | 0.98 kbps Multi-Scale Neural Audio Codec (24 kHz) | **`18.84 MiB`** (`.snac` INT8) | `62 KB` / `~27 KB` | **`3.7× RT`** enc / **`2.0× RT`** dec | [`models/snac/`](./models/snac/) |
| **`bge-zh`** | Chinese Text Embeddings (`512-d`, BGE-Small) | **`12.8 MiB`** (`.bge` Q4) | `84 KB` / `~35 KB` | **`37 ms`** / query (`34 ms` JSC) | [`models/bge-zh/`](./models/bge-zh/) |
| **`minilm-reranker`** | Cross-Encoder Search Reranker (MiniLM-L6) | **`12.32 MiB`** (`.rerank` Q4) | `85 KB` / `~35 KB` | **`39 ms`** / pair (`38 ms` JSC) | [`models/minilm-reranker/`](./models/minilm-reranker/) |
| **`openmed-pii`** | 54-Class PII Privacy Redaction & NER (OpenMed-PII 33M) | **`17.68 MiB`** (`.pii` Q4) | `135 KB` / `~55 KB` | **`~38 ms`** / note (12L BERT) | [`models/openmed-pii/`](./models/openmed-pii/) |
| **`ettin`** | ModernBERT 17M Fill-Mask & Embeddings | **`11.46 MiB`** (`.ettin` Q4) | `119 KB` / `~49 KB` | **`5.1 ms`** / sentence | [`models/ettin/`](./models/ettin/) |
| **`smollm2`** | Instruction-Following Chat LLM (SmolLM2-135M, 30L Llama GQA) | **`69.27 MiB`** (`.sllm` Q4) | `126 KB` / `~53 KB` | **`72–77 tok/s`** KV-cache | [`models/smollm2/`](./models/smollm2/) |
| **`smolvlm`** | Multimodal Visual Question Answering VLM (SmolVLM-256M, SigLIP-512 + 30L Llama GQA) | **`133.40 MiB`** (`.svlm` Q4) | `171 KB` / `~66 KB` | **`7.5 s`** vis / **`32–96 tok/s`** | [`models/smolvlm/`](./models/smolvlm/) |
| **`glossa`** | Offline Technical EN → ZH Translator (52.6M Pointer-SSRU + Pass-1 Glossary) | **`32.60 MiB`** (`.glm` Q4_Mixed) | `256 KB` / `~106 KB` | **`3.1–4.7×`** multi-worker | [`models/glossa/`](./models/glossa/) |
| **`opus-mt`** | Offline English → Chinese Translator (MarianMT 6+6) | **`41.41 MiB`** (`.omt` Q4) | `110 KB` / `~47 KB` | **`22–50 ms`** / sentence | [`models/opus-mt/`](./models/opus-mt/) |
| **`tinystories`** | Autoregressive Causal LLM (GPT-Neo 33M) | **`38.03 MiB`** (`.tllm` Q4) | `105 KB` / `~45 KB` | **`130–139 tok/s`** KV-cache | [`models/tinystories/`](./models/tinystories/) |
| **`tinyclip`** | Vision-Language Zero-Shot Retrieval (ViT-8M) | **`16.20 MiB`** (`.tclip` Q4) | `131 KB` / `~56 KB` | **`81 ms`** img / **`1.8 ms`** txt | [`models/tinyclip/`](./models/tinyclip/) |
| **`chronos-bolt`** | Zero-Shot Probabilistic Time-Series Forecast | **`5.88 MiB`** (`.cbolt` Q4) | `81 KB` / `~32 KB` | **`~2.2 ms`** / forecast | [`models/chronos-bolt/`](./models/chronos-bolt/) |
| **`yolox-nano`** | Real-Time 80-Class Object Detection (416) | **`1.05 MiB`** (`.yolox` INT8) | `95 KB` / `~40 KB` | **`63 ms`** (**`15.8 FPS`**) | [`models/yolox-nano/`](./models/yolox-nano/) |
| **`yunet`** | Real-Time Face Detection + 5 Landmarks (320) | **`107 KB`** (`.ynet` FP16) | `92 KB` / `~40 KB` | **`~24 ms`** (**`42 FPS`**) | [`models/yunet/`](./models/yunet/) |
| **`rtmpose`** | 17-Keypoint Human Pose Estimation (SimCC) | **`3.33 MiB`** (`.rpose` INT8) | `127 KB` / `~49 KB` | **`45 ms`** (**`22.4 FPS`**) | [`models/rtmpose/`](./models/rtmpose/) |
| **`modnet`** | Portrait Alpha Matting (MobileNetV2) | **`6.20 MiB`** (`.mnet` INT8) | `98 KB` / `~41 KB` | **`~360 ms`** (256) / `1.46 s` (512) | [`models/modnet/`](./models/modnet/) |
| **`depth-anything`** | Monocular Relative Depth Estimation (V2 Small) | **`14.2 MiB`** (`.dpt` Q4) | `145 KB` / `~59 KB` | **`~0.6–1.1 s`** (DINOv2 ViT-S) | [`models/depth-anything/`](./models/depth-anything/) |
| **`mobilesam`** | Interactive Point-Prompt Segmentation (1024) | **`5.91 MiB`** (`.msam` Q4) | `161 KB` / `~63 KB` | **`753 ms`** enc / **`37 ms`** click | [`models/mobilesam/`](./models/mobilesam/) |
| **`pp-ocrv5`** | Bilingual (`zh + en`) Scene OCR (Det + Rec) | **`5.70 MiB`** (`.pocr` INT8) | `166 KB` / `~65 KB` | **`~47 ms`** det / **`~190 ms`** line | [`models/pp-ocrv5/`](./models/pp-ocrv5/) |
| **`realesrgan`** | 4× Image Super-Resolution (SRVGGNetCompact) | **`1.23 MiB`** (`.esr` INT8) | `70 KB` / `~29 KB` | **`349 ms`** (`64→256`, Winograd) | [`models/realesrgan/`](./models/realesrgan/) |

---

## Why `tensa-zoo`?

Generic `onnxruntime-web` forces a **`14.5 MB`** WASM runtime download before loading even a sub-1 MB model. `tensa-zoo` compiles dedicated `#![forbid(unsafe_code)]`, zero-dependency, zero-`libm` Rust engines on top of shared `tensa-zoo-rt` primitives:

| Metric | ONNX Runtime Web | `tensa-zoo` (`chotu-tts`) | `tensa-zoo` (`tinyasr`) |
| :--- | :---: | :---: | :---: |
| **WASM Engine Binary** | `14,501 KB` (`14.2 MB`) | **`63.6 KB`** (`228×` smaller) | **`167–340 KB`** (`simd128` + FMA) |
| **Model Weights** | `969 KB – 67+ MB` | **`909.5 KB`** (`.ctts`) / `3.33 MB` FP32 | **`18.5–25.0 MiB`** (`.tzf.gz` 4D-RVQ) |
| **Browser Latency / Speed** | Heavy cold start | **`< 10 ms` TTFA / `40–45× RT`** | **`3.3–5.0× RT`** (live streaming mic) |
| **Training Stack** | Python / PyTorch | **Pure Rust `tensa 0.21`** (Metal & CUDA) | **Pure Rust `tensa 0.21`** (Metal & CUDA) |
| **Safety & Dependencies** | C++ / Emscripten | **`#![forbid(unsafe_code)]`**, **0 runtime crates** | **`#![forbid(unsafe_code)]`**, **0 runtime crates** |

---

## Architecture & Repository Layout

```text
tensa-zoo/
├── Cargo.toml                       # Root Rust workspace: crates/* + models/*/core (excludes models/*/train)
├── Makefile                         # Unified entrypoints: make studio / studio-dev / check / check-train
├── crates/
│   └── tensa-zoo-rt/                # Shared #![forbid(unsafe_code)] Rust & WASM SIMD128 runtime foundation
│       └── src/{math,simd,binary,audio,wasm}.rs
├── models/
│   ├── chotu-tts/                   # Sub-1 MB bilingual streaming TTS
│   │   ├── core/                    # crate: chotu-tts-core (native + 64 KB wasm32+simd128)
│   │   ├── web/                     # npm:   chotu-tts-web (TypeScript SDK + Bun CLEX lexicon packer)
│   │   └── train/                   # crate: chotu-tts-train (standalone tensa 0.21 GPU workspace)
│   └── tinyasr/                     # Bilingual streaming Zipformer v9a & Zapformer v10 + TDT ASR
│       ├── core/                    # crate: tinyasr-core (native + wasm32+simd128 / relaxed-simd)
│       ├── web/                     # npm:   tinyasr-web (TypeScript SDK)
│       ├── train/                   # crate: tinyasr-train (standalone tensa 0.21 GPU trainer & TZF8 pruner)
│       └── recipes/                 # JSON model architecture configs
└── studio/                          # Unified bilingual Landing Page + Pluggable Tensa-Zoo Studio (Vite + React + Tailwind v4)
    ├── serve.ts                     # Pure-Bun static server (local mirror of GitHub Pages)
    ├── public/                      # Shared static assets (data/, models/, samples/, vendor/, workers/)
    └── src/
        ├── pages/                   # LandingPage, StudioShell, CatalogPage, RuntimePage
        └── plugins/                 # ZooModelPlugin contract + registry.ts + per-model workspaces
```

---

## Quick Start

### 1. Run Tensa-Zoo Studio Locally (Zero Python)

```bash
rustup target add wasm32-unknown-unknown

# Build all pure-Rust WASM engines + production Studio bundle and serve on :8787
make studio
# Landing Page → http://127.0.0.1:8787/
# Studio       → http://127.0.0.1:8787/#/studio

# Or run Vite HMR dev server while developing new model plugins
make studio-dev
```

### 2. Use the TypeScript Browser SDKs

```bash
npm install chotu-tts-web   # 64 KB bundled WASM + 909 KB bilingual streaming TTS
```

```ts
import { ChotuTTS } from "chotu-tts-web";

const tts = await ChotuTTS.create({ precision: "i8" });
await tts.speak("我们用纯 Rust 把语音引擎塞进了 64 KB WebAssembly。", { voice: "zf_wenjing" });
```

### 3. Add a New Edge Model (3 Steps)

1. **Core & Trainer**: Create `models/<name>/{core,web,train}` depending on `crates/tensa-zoo-rt` for zero-`libm` math/SIMD/binary/audio primitives and `tensa` for GPU training.
2. **Studio Plugin**: Export a `ZooModelPlugin` in `studio/src/plugins/<name>/index.tsx`.
3. **Register**: Append it to `ZOO_PLUGINS` in [`studio/src/plugins/registry.ts`](./studio/src/plugins/registry.ts) — the Landing Page showcase, Studio sidebar, Model Catalog, and Runtime Inspector update automatically.

### 4. Full Local Verification

```bash
make check        # rustfmt + clippy (native & wasm32) + Web SDKs + Studio build + all unit/WASM tests
make check-train  # clippy + release tests for both pure-Rust tensa GPU trainers
```

---

## Credits & License

- Built as the edge-model companion to [`tyrchen/tensa`](https://github.com/tyrchen/tensa).
- Upstream model acknowledgments live in [NOTICE](./NOTICE).
- Licensed under **MIT + NO CLAUDE License (`MITNC-1.0`)**; see [LICENSE](./LICENSE).
