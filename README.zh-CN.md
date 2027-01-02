# tensa-zoo

[English](./README.md) · [在线演示与 Studio (GitHub Pages)](https://tyrchen.github.io/tensa-zoo/) · [Tensa 引擎](https://github.com/tyrchen/tensa) · [Chotu-TTS 权重 (HF)](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt) · [公开训练集 (HF)](https://huggingface.co/datasets/mlpupil/chotu-v03-bilingual-lance)

**端侧与浏览器超轻小模型的纯 Rust 集散地（全栈零 Python）**：底层沉淀共享的 `#![forbid(unsafe_code)]` 纯 Rust / `wasm32 + simd128` 通用运行时（[`crates/tensa-zoo-rt`](./crates/tensa-zoo-rt/)），每个模型垂直维护自己的推理引擎与 [`tensa`](https://github.com/tyrchen/tensa) GPU 训练代码（[`models/`](./models/)），并配套一套统一、可插拔、支持中英文的 **[Tensa-Zoo Studio](./studio/)**——本地运行与 GitHub Pages 静态发布完全同源。

---

## 已收录端侧模型（29 个全模态小模型）

全部 29 个模型均基于 [`tensa-cpu-kernels`](https://github.com/tyrchen/tensa) 以纯 Rust + WebAssembly（自动选择 `+simd128` / `+relaxed-simd` 双引擎）在浏览器端 100% 本地运行，`#![forbid(unsafe_code)]`、零运行时依赖、零 Python。

| 模型 | 领域 / 任务 | 压缩权重体积 | WASM 引擎（原始 / gz） | 浏览器速度（V8 `relaxed-simd`） | 目录 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`chotu-tts`** | 中英双语流式语音合成（TTS） | **`909 KB`**（`.ctts` INT8） | `65 KB` / `~27 KB` | **`40–45× RT`**（`<10 ms` 首包） | [`models/chotu-tts/`](./models/chotu-tts/) |
| **`tinyasr`** | 中英双语流式语音识别（ASR） | **`18.5–25.0 MiB`**（`.tzf.gz`） | `323 KB` / `~128 KB` | **`3.3–5.0× RT`**（实时麦克风） | [`models/tinyasr/`](./models/tinyasr/) |
| **`moonshine-tiny`** | 英文端到端原始波形语音识别（27.1M Partial-RoPE 6+6） | **`17.24 MiB`**（`.mshn` Q4） | `119 KB` / `~45 KB` | **`20–28× RT`**（`RTF 0.036`） | [`models/moonshine-tiny/`](./models/moonshine-tiny/) |
| **`silero-vad`** | 实时语音活动检测（16 kHz） | **`541 KB`**（`.svad` INT8） | `54 KB` / `~23 KB` | **`< 0.3 ms / 32 ms`** 帧 | [`models/silero-vad/`](./models/silero-vad/) |
| **`openwakeword`** | 多唤醒词流式检测（`hey_jarvis` / `alexa` / `hey_mycroft`） | **`1.06 MiB`**（`.oww` INT8） | `82 KB` / `~35 KB` | **`2.8 ms / 80 ms`**（**`29× RT`**） | [`models/openwakeword/`](./models/openwakeword/) |
| **`gtcrn`** | 实时语音降噪增强（16 kHz） | **`98 KB`**（`.gtcrn` FP16） | `61 KB` / `~26 KB` | **`> 30× RT`** 流式处理 | [`models/gtcrn/`](./models/gtcrn/) |
| **`smart-turn`** | 对话轮次结束检测（Whisper） | **`4.84 MiB`**（`.sturn` Q4） | `124 KB` / `~49 KB` | **`~45 ms`** / 句 | [`models/smart-turn/`](./models/smart-turn/) |
| **`campplus`** | 声纹识别 / 说话人嵌入（192 维） | **`7.20 MiB`**（`.camp` INT8） | `115 KB` / `~44 KB` | **`~8.4× RT`**（3s 音频） | [`models/campplus/`](./models/campplus/) |
| **`ced-tiny`** | 527 类环境音与音频事件分类 | **`3.13 MiB`**（`.ced` Q4） | `128 KB` / `~53 KB` | **`~22 ms`** / 2s 音频 | [`models/ced-tiny/`](./models/ced-tiny/) |
| **`snac`** | 0.98 kbps 多尺度神经音频编解码器 | **`18.84 MiB`**（`.snac` INT8） | `62 KB` / `~27 KB` | 编码 **`3.7× RT`** / 解码 **`2.0× RT`** | [`models/snac/`](./models/snac/) |
| **`bge-zh`** | 中文语义向量嵌入（512 维） | **`12.8 MiB`**（`.bge` Q4） | `84 KB` / `~35 KB` | **`37 ms`** / 句（JSC `34 ms`） | [`models/bge-zh/`](./models/bge-zh/) |
| **`minilm-reranker`** | 交叉编码器检索重排（MiniLM-L6） | **`12.32 MiB`**（`.rerank` Q4） | `85 KB` / `~35 KB` | **`39 ms`** / 对（JSC `38 ms`） | [`models/minilm-reranker/`](./models/minilm-reranker/) |
| **`openmed-pii`** | 54 类 PII 隐私脱敏与 NER（OpenMed-PII 33M） | **`17.68 MiB`**（`.pii` Q4） | `135 KB` / `~55 KB` | **`~38 ms`** / 句（12 层 BERT） | [`models/openmed-pii/`](./models/openmed-pii/) |
| **`ettin`** | ModernBERT 17M 掩码预测与向量 | **`11.46 MiB`**（`.ettin` Q4） | `119 KB` / `~49 KB` | **`5.1 ms`** / 句 | [`models/ettin/`](./models/ettin/) |
| **`smollm2`** | 指令对话大模型（SmolLM2-135M，30 层 Llama GQA） | **`69.27 MiB`**（`.sllm` Q4） | `126 KB` / `~53 KB` | **`72–77 tok/s`**（KV-Cache） | [`models/smollm2/`](./models/smollm2/) |
| **`smolvlm`** | 多模态视觉问答大模型（SmolVLM-256M，SigLIP-512 + 30 层 Llama GQA） | **`133.40 MiB`**（`.svlm` Q4） | `171 KB` / `~66 KB` | 视觉 **`7.5 s`** / **`32–96 tok/s`** | [`models/smolvlm/`](./models/smolvlm/) |
| **`glossa`** | 技术文档英译中与术语锁定（52.6M Pointer-SSRU + Pass-1 `.glx`） | **`32.60 MiB`**（`.glm` Q4_Mixed） | `256 KB` / `~106 KB` | **`3.1–4.7×`** 多 Worker 并行 | [`models/glossa/`](./models/glossa/) |
| **`opus-mt`** | 离线英译中神经网络翻译（MarianMT 6+6） | **`41.41 MiB`**（`.omt` Q4） | `110 KB` / `~47 KB` | **`22–50 ms`** / 句 | [`models/opus-mt/`](./models/opus-mt/) |
| **`tinystories`** | 自回归语言模型（GPT-Neo 33M） | **`38.03 MiB`**（`.tllm` Q4） | `105 KB` / `~45 KB` | **`130–139 tok/s`**（KV-Cache） | [`models/tinystories/`](./models/tinystories/) |
| **`tinyclip`** | 图文跨模态零样本检索（ViT-8M） | **`16.20 MiB`**（`.tclip` Q4） | `131 KB` / `~56 KB` | 图像 **`81 ms`** / 文本 **`1.8 ms`** | [`models/tinyclip/`](./models/tinyclip/) |
| **`chronos-bolt`** | 零样本概率时间序列预测 | **`5.88 MiB`**（`.cbolt` Q4） | `81 KB` / `~32 KB` | **`~2.2 ms`** / 次预测 | [`models/chronos-bolt/`](./models/chronos-bolt/) |
| **`yolox-nano`** | 实时 80 类目标检测（416×416） | **`1.05 MiB`**（`.yolox` INT8） | `95 KB` / `~40 KB` | **`63 ms`**（**`15.8 FPS`**） | [`models/yolox-nano/`](./models/yolox-nano/) |
| **`yunet`** | 实时人脸检测 + 5 关键点（320） | **`107 KB`**（`.ynet` FP16） | `92 KB` / `~40 KB` | **`~24 ms`**（**`42 FPS`**） | [`models/yunet/`](./models/yunet/) |
| **`rtmpose`** | 17 关键点人体姿态估计（SimCC） | **`3.33 MiB`**（`.rpose` INT8） | `127 KB` / `~49 KB` | **`45 ms`**（**`22.4 FPS`**） | [`models/rtmpose/`](./models/rtmpose/) |
| **`modnet`** | 人像发丝级抠图（MobileNetV2） | **`6.20 MiB`**（`.mnet` INT8） | `98 KB` / `~41 KB` | **`~360 ms`**（256）/ `1.46 s`（512） | [`models/modnet/`](./models/modnet/) |
| **`depth-anything`** | 单目相对深度估计（V2 Small） | **`14.2 MiB`**（`.dpt` Q4） | `145 KB` / `~59 KB` | **`~0.6–1.1 s`**（DINOv2 ViT-S） | [`models/depth-anything/`](./models/depth-anything/) |
| **`mobilesam`** | 交互式点击万物分割（1024） | **`5.91 MiB`**（`.msam` Q4） | `161 KB` / `~63 KB` | 编码 **`753 ms`** / 点击 **`37 ms`** | [`models/mobilesam/`](./models/mobilesam/) |
| **`pp-ocrv5`** | 中英文场景文字识别（检测 + 识别） | **`5.70 MiB`**（`.pocr` INT8） | `166 KB` / `~65 KB` | 检测 **`~47 ms`** / 单行 **`~190 ms`** | [`models/pp-ocrv5/`](./models/pp-ocrv5/) |
| **`realesrgan`** | 4× 图像超分辨率（SRVGGNetCompact） | **`1.23 MiB`**（`.esr` INT8） | `70 KB` / `~29 KB` | **`349 ms`**（`64→256`，预打包 Winograd） | [`models/realesrgan/`](./models/realesrgan/) |

---

## 为什么做 `tensa-zoo`？

即便是 `< 1 MB` 的极小模型，通过通用 `onnxruntime-web` 部署到浏览器时仍要下载 **`14.5 MB`** 的 WASM 运行时。`tensa-zoo` 在共享的 `tensa-zoo-rt` 零依赖底层之上，为每个模型编译专用、极小、可审计的纯 Rust WebAssembly SIMD 推理核，并用纯 Rust `tensa` 在 Metal / CUDA 上完成训练：

| 指标 | ONNX Runtime Web | `tensa-zoo`（`chotu-tts`） | `tensa-zoo`（`tinyasr`） |
| :--- | :---: | :---: | :---: |
| **WASM 引擎本体** | `14,501 KB` (`14.2 MB`) | **`63.6 KB`**（**缩小 `228×`**） | **`167–340 KB`**（`simd128` + 硬件 FMA） |
| **紧凑模型权重** | `969 KB – 67+ MB` | **`909.5 KB`**（`.ctts`） / `3.33 MB` FP32 | **`18.5–25.0 MiB`**（`.tzf.gz` 4D-RVQ） |
| **浏览器延迟 / 吞吐** | 冷启动重 | **`< 10 ms` 首包 / `40–45× RT`** | **`3.3–5.0× RT`**（边说边出字） |
| **训练技术栈** | Python / PyTorch | **纯 Rust `tensa 0.21`**（Metal & CUDA） | **纯 Rust `tensa 0.21`**（Metal & CUDA） |
| **安全性与依赖** | C++ / Emscripten | **`#![forbid(unsafe_code)]`**、**0 运行时 crate** | **`#![forbid(unsafe_code)]`**、**0 运行时 crate** |

---

## 分层架构与目录结构

```text
tensa-zoo/
├── Cargo.toml                       # 根 Rust workspace：crates/* + models/*/core（排除 models/*/train）
├── Makefile                         # 统一入口：make studio / make studio-dev / make check / make check-train
├── crates/
│   └── tensa-zoo-rt/                # 共享 #![forbid(unsafe_code)] 纯 Rust & WASM SIMD128 通用运行时
│       └── src/{math,simd,binary,audio,wasm}.rs
├── models/
│   ├── chotu-tts/                   # < 1 MB 双语流式 TTS
│   │   ├── core/                    # crate: chotu-tts-core（原生 75× RT + 64 KB wasm32+simd128）
│   │   ├── web/                     # npm:   chotu-tts-web（浏览器 SDK + Bun CLEX 词典打包工具）
│   │   └── train/                   # crate: chotu-tts-train（独立 tensa 0.21 GPU 训练工作区）
│   └── tinyasr/                     # 中英双语流式 Zipformer v9a / Zapformer v10 + TDT ASR
│       ├── core/                    # crate: tinyasr-core（原生 + wasm32+simd128 / relaxed-simd）
│       ├── web/                     # npm:   tinyasr-web（浏览器 SDK）
│       ├── train/                   # crate: tinyasr-train（独立 tensa 0.21 GPU 训练器与 TZF8 裁剪 CLI）
│       └── recipes/                 # JSON 模型架构配置
└── studio/                          # 统一中英文首页 + 可插拔 Tensa-Zoo Studio（Vite + React 19 + Tailwind v4）
    ├── serve.ts                     # 纯 Bun 本地静态服务（与 GitHub Pages 产物完全一致）
    ├── public/                      # 静态资产（data/、models/、samples/、vendor/、workers/）
    └── src/
        ├── pages/                   # LandingPage（双语首页）、StudioShell、CatalogPage、RuntimePage
        └── plugins/                 # ZooModelPlugin 插件契约 + registry.ts + 各模型工作台
```

---

## 快速上手

### 1. 本地一键启动 Tensa-Zoo Studio（零 Python）

```bash
rustup target add wasm32-unknown-unknown

# 编译全部纯 Rust WASM 引擎 + 打包 Studio 并在 :8787 启动本地服务
make studio
# 中英文首页 → http://127.0.0.1:8787/
# 交互 Studio → http://127.0.0.1:8787/#/studio

# 开发新插件时使用 Vite 热更新
make studio-dev
```

### 2. 在业务项目中集成 TypeScript SDK

```bash
npm install chotu-tts-web
```

```ts
import { ChotuTTS } from "chotu-tts-web";

const tts = await ChotuTTS.create({ precision: "i8" });
await tts.speak("我们用纯 Rust 把语音引擎压进了 64 KB WebAssembly。", { voice: "zf_wenjing" });
```

### 3. 三步接入新的端侧小模型

1. **推理与训练**：在 `models/<name>/{core,web,train}` 创建推理引擎（依赖 `crates/tensa-zoo-rt` 复用零 `libm` 数学、SIMD128、二进制读取与音频 DSP）和基于 `tensa` 的 GPU 训练器。
2. **Studio 插件**：在 `studio/src/plugins/<name>/index.tsx` 导出 `ZooModelPlugin` 对象。
3. **单行注册**：在 [`studio/src/plugins/registry.ts`](./studio/src/plugins/registry.ts) 的 `ZOO_PLUGINS` 追加该插件——双语首页模型卡片、Studio 左侧导航、模型目录与 WASM 运行时探针全部自动生效。

### 4. 全仓库本地校验

```bash
make check        # rustfmt + clippy（原生与 wasm32）+ Web SDK + Studio 构建 + 全部单测与 WASM 测试
make check-train  # 两个纯 Rust tensa GPU 训练器的 clippy 与 release 测试
```

---

## 致谢与协议

- 作为 [`tyrchen/tensa`](https://github.com/tyrchen/tensa) 生态的端侧小模型集散地维护。
- 上游模型与第三方依赖致谢见 [NOTICE](./NOTICE)。
- 采用 **MIT + NO CLAUDE License（`MITNC-1.0`）**，详见 [LICENSE](./LICENSE)。
