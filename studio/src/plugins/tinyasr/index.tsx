import { Mic } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const tinyAsrPlugin: ZooModelPlugin = {
  id: "tinyasr",
  category: "asr",
  icon: Mic,
  name: { en: "TinyASR Bilingual", zh: "TinyASR 中英语音识别" },
  shortName: { en: "TinyASR", zh: "TinyASR 识别" },
  tagline: {
    en: "Offline Streaming Zipformer v9a & Zapformer v10 + TDT ASR",
    zh: "浏览器端纯 Rust 中英双语实时语音识别引擎",
  },
  description: {
    en: "Pure-Rust wasm32+simd128 / relaxed-simd streaming transducer supporting 3-bit 4D-RVQ & Mixed 2/3-bit weights, real-time microphone decoding, AGC, VAD, and beam search.",
    zh: "纯 Rust wasm32+simd128 / relaxed-simd 流式识别引擎，支持 3-bit 4D-RVQ 与 Mixed 2/3-bit 压缩权重、实时麦克风流式转写、AGC 增益与词级时间戳。",
  },
  badges: ["167 KB WASM", "25 MiB RVQ3", "Relaxed SIMD", "ZH + EN"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "167 KB", accent: "accent" },
    { label: { en: "Weights (RVQ3)", zh: "模型权重" }, value: "18.5–25 MiB", accent: "metal" },
    { label: { en: "Browser Speed", zh: "浏览器速度" }, value: "3.3–5.0× RT", accent: "emerald" },
    { label: { en: "Input", zh: "输入采样率" }, value: "16 kHz Mono" },
  ],
  architecture: {
    en: "Zipformer v9a / Zapformer v10 Encoder + Stateless TDT/RNN-T Joiner (TZF7 & TZF8)",
    zh: "Zipformer v9a / Zapformer v10 编码器 + 无状态 TDT/RNN-T 解码器（TZF7 & TZF8）",
  },
  coreCrate: "tinyasr-core",
  trainCrate: "tinyasr-train",
  npmPackage: "tinyasr-web",
  wasmArtifacts: [
    { label: "tinyasr_core_relaxed_bg.wasm (FMA)", path: "./vendor/tinyasr_core_relaxed_bg.wasm", sizeHint: "~340 KB" },
    { label: "tinyasr_core_bg.wasm (simd128)", path: "./vendor/tinyasr_core_bg.wasm", sizeHint: "~340 KB" },
  ],
  trainCommand:
    "cargo run --release --manifest-path models/tinyasr/train/Cargo.toml -- --help",
  Component: lazyWorkspace(() => import("./TinyAsrWorkspace"), "TinyAsrWorkspace"),
};
