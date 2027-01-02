import { BookOpen } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { TinyStoriesWorkspace } from "./TinyStoriesWorkspace";

export const tinystoriesPlugin: ZooModelPlugin = {
  id: "tinystories",
  category: "nlp",
  icon: BookOpen,
  name: { en: "TinyStories-33M", zh: "TinyStories-33M 故事生成" },
  shortName: { en: "TinyStories-33M", zh: "TinyStories 故事模型" },
  tagline: {
    en: "Zero-Backend GPT-Neo Causal LM with KV-Cache & Q4 SDOT (38.0 MiB Q4 · Streaming Typewriter)",
    zh: "纯前端 GPT-Neo 自回归故事生成引擎（KV-Cache + Q4 SDOT · 38.0 MiB · 流式打字机）",
  },
  description: {
    en: "Zero-dependency 4-layer GPT-Neo causal language model (roneneldan/TinyStories-33M, MIT) built on tensa-cpu-kernels with KV-cache decoding, alternating global/local (window=256) attention, Group-64 Q4 SDOT MatVec, embedded 50K GPT-2 ByteBPE tokenizer, and live Top-K / Top-P streaming.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust 4 层 GPT-Neo 因果语言模型（roneneldan/TinyStories-33M，MIT），内置 KV-Cache 零拷贝解码、全局/局部（window=256）交替注意力、Group-64 Q4 SDOT 矩阵乘法、50K GPT-2 ByteBPE 分词器与流式 Top-K/Top-P 采样。",
  },
  badges: ["4L GPT-Neo", "38.0 MiB Q4", "KV-Cache", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "104.7 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "38.0 MiB", accent: "metal" },
    { label: { en: "Decode Speed", zh: "生成速度" }, value: "~40 tok/s", accent: "emerald" },
    { label: { en: "Attention", zh: "注意力" }, value: "Global / W256" },
  ],
  architecture: {
    en: "4-Layer GPT-Neo Causal LM (768d, 16 Heads, 3072 FFN, GELU-tanh, Global/Local W256, Tied 50K ByteBPE LM Head)",
    zh: "4 层 GPT-Neo 因果语言模型（768 维、16 头、3072 FFN、GELU-tanh、全局/局部 W256 注意力、共享 50K ByteBPE 词表）",
  },
  coreCrate: "tinystories-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "tinystories-web",
  wasmArtifacts: [
    {
      label: "tinystories_core_bg.wasm (simd128)",
      path: "./vendor/tinystories_core_bg.wasm",
      sizeHint: "104.7 KB (44.8 KB gz)",
    },
    {
      label: "tinystories_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/tinystories_core_relaxed_bg.wasm",
      sizeHint: "116.7 KB (49.9 KB gz)",
    },
  ],
  trainCommand:
    "uv run --with torch --with transformers --with numpy python3 models/tinystories/tools/convert_tinystories.py --cache-dir /tmp/tinystories --out studio/public/models/tinystories_33m_q4.tllm",
  Component: TinyStoriesWorkspace,
};
