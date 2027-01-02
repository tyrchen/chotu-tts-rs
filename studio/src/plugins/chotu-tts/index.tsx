import { AudioLines } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const chotuTtsPlugin: ZooModelPlugin = {
  id: "chotu-tts",
  category: "tts",
  icon: AudioLines,
  name: { en: "Chotu-TTS v0.3", zh: "Chotu-TTS v0.3" },
  shortName: { en: "Chotu-TTS", zh: "Chotu 语音合成" },
  tagline: {
    en: "Sub-1 MB Bilingual Streaming Neural TTS",
    zh: "不到 1 MB 的中英双语流式神经语音合成",
  },
  description: {
    en: "Dedicated 64 KB pure-Rust wasm32+simd128 predictor & 80 Hz ConvNeXt-FiLM DSP vocoder paired with 909 KB quantized weights and 10 bilingual/English voices (896 B each).",
    zh: "64 KB 纯 Rust wasm32+simd128 专用推理引擎 + 909 KB 量化权重 + 10 个外部音色（各 896 B），在浏览器本地实现 10 ms 首包、40–45× 实时自然朗读。",
  },
  badges: ["64 KB WASM", "909 KB INT8", "45× RT", "ZH + EN"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "63.6 KB", accent: "accent" },
    { label: { en: "Weights (INT8)", zh: "模型权重" }, value: "909 KB", accent: "metal" },
    { label: { en: "Browser Speed", zh: "浏览器速度" }, value: "40–45× RT", accent: "emerald" },
    { label: { en: "First Audio", zh: "首包延迟" }, value: "< 10 ms" },
  ],
  architecture: {
    en: "Looped-XSASWA Encoder/Decoder + 80 Hz ConvNeXt-FiLM DSP Vocoder (24 kHz)",
    zh: "Looped-XSASWA 编码/解码器 + 80 Hz ConvNeXt-FiLM DSP 声码器（24 kHz）",
  },
  coreCrate: "chotu-tts-core",
  trainCrate: "chotu-tts-train",
  npmPackage: "chotu-tts-web",
  wasmArtifacts: [
    { label: "chotu_tts_core_bg.wasm (simd128)", path: "./vendor/chotu_tts_core_bg.wasm", sizeHint: "~64 KB" },
  ],
  trainCommand:
    "cargo run --release --manifest-path models/chotu-tts/train/Cargo.toml -- --help",
  Component: lazyWorkspace(() => import("./ChotuTtsWorkspace"), "ChotuTtsWorkspace"),
};
