import { Braces } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { EttinWorkspace } from "./EttinWorkspace";

export const ettinPlugin: ZooModelPlugin = {
  id: "ettin",
  category: "nlp",
  icon: Braces,
  name: { en: "Ettin-Encoder-17M", zh: "Ettin-17M 掩码与向量" },
  shortName: { en: "Ettin-17M", zh: "Ettin 现代 BERT" },
  tagline: {
    en: "100 KB WASM ModernBERT Fill-Mask & Embeddings (Q4 Vocab · 11.5 MiB · Local W128 / Global)",
    zh: "100 KB 纯 Rust WASM ModernBERT 掩码预测与语义向量（Q4 词表 · 11.5 MiB · 交替局部/全局注意力）",
  },
  description: {
    en: "Zero-dependency 7-layer ModernBERT encoder (jhu-clsp/ettin-encoder-17m, Apache-2.0) built on tensa-cpu-kernels with dual-theta RoPE, alternating local sliding-window (W=128) & global attention, GeGLU FFN, tied 50K Q4 SDOT MLM decoder, and mean-pooled 256-dim sentence embeddings.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust 7 层 ModernBERT 双向编码器（jhu-clsp/ettin-encoder-17m，Apache-2.0），支持双 θ RoPE、交替局部窗口（W=128）与全局注意力、GeGLU FFN、共享 50K Q4 SDOT 掩码解码头以及 256 维均值池化句向量。",
  },
  badges: ["100 KB WASM", "11.5 MiB Q4", "ModernBERT 7L", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "99.7 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "11.5 MiB", accent: "metal" },
    { label: { en: "Attention", zh: "注意力机制" }, value: "Global / W128", accent: "emerald" },
    { label: { en: "Hidden Dim", zh: "隐藏维度" }, value: "256-d · 7L" },
  ],
  architecture: {
    en: "7-Layer ModernBERT Encoder (256d, 4 Heads, 384 GeGLU FFN, Dual-Theta RoPE, Global L0/3/6 + Local W128 L1/2/4/5, Tied 50K ByteBPE MLM Head)",
    zh: "7 层 ModernBERT 编码器（256 维、4 头、384 GeGLU FFN、双 θ RoPE、全局 L0/3/6 + 局部 W128 L1/2/4/5、共享 50K ByteBPE 掩码解码头）",
  },
  coreCrate: "ettin-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "ettin-web",
  wasmArtifacts: [
    {
      label: "ettin_core_bg.wasm (simd128)",
      path: "./vendor/ettin_core_bg.wasm",
      sizeHint: "99.7 KB (43.0 KB gz)",
    },
    {
      label: "ettin_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/ettin_core_relaxed_bg.wasm",
      sizeHint: "114.9 KB (49.5 KB gz)",
    },
  ],
  trainCommand:
    "uv run --with torch --with transformers --with numpy python3 models/ettin/tools/convert_ettin.py --cache-dir /tmp/ettin --out studio/public/models/ettin_encoder_17m_q4.ettin",
  Component: EttinWorkspace,
};
