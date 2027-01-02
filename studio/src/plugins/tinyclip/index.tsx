import { ScanSearch } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const tinyclipPlugin: ZooModelPlugin = {
  id: "tinyclip",
  category: "vision",
  icon: ScanSearch,
  name: { en: "TinyCLIP ViT-8M · Text-3M", zh: "TinyCLIP 图文零样本分类" },
  shortName: { en: "TinyCLIP", zh: "图文检索 CLIP" },
  tagline: {
    en: "Pure-Rust WASM Zero-Shot Image Classification & Text-Image Retrieval (16.2 MiB Q4)",
    zh: "纯 Rust WASM 零样本图像分类与图文跨模态检索（16.2 MiB Q4）",
  },
  description: {
    en: "Zero-dependency 23.4M-parameter dual-encoder vision-language model (10-layer ViT-8M + 3-layer causal Text-3M + embedded 49K CLIP BPE tokenizer) running locally in WebAssembly SIMD128 / Relaxed-SIMD SDOT with real-time zero-shot label scoring.",
    zh: "基于 tensa-cpu-kernels 的 23.4M 参数双塔视觉语言模型（10 层 ViT-8M 图像编码器 + 3 层因果 Text-3M 文本编码器 + 内置 49K CLIP BPE 分词器），在浏览器本地以 Relaxed-SIMD 毫秒级完成零样本分类与图文相似度检索。",
  },
  badges: ["ViT-8M + Text-3M", "512-dim Joint", "16.2 MiB Q4", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "Parameters", zh: "模型参数" }, value: "23.4M", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "16.2 MiB", accent: "metal" },
    { label: { en: "Joint Dim", zh: "共享维度" }, value: "512-dim", accent: "emerald" },
    { label: { en: "License", zh: "开源协议" }, value: "MIT" },
  ],
  architecture: {
    en: "10-Layer ViT-8M (224px, 16×16 Patch, 256d, 4H) + 3-Layer Causal Text-3M (49,408 BPE) → 512d Joint Space",
    zh: "10 层 ViT-8M（224px、16×16 图块、256 维、4 头）+ 3 层因果 Text-3M（49,408 BPE）→ 512 维联合空间",
  },
  coreCrate: "tinyclip-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "tinyclip-web",
  wasmArtifacts: [
    {
      label: "tinyclip_core_bg.wasm (simd128)",
      path: "./vendor/tinyclip_core_bg.wasm",
      sizeHint: "130 KB (~56 KB gz)",
    },
    {
      label: "tinyclip_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/tinyclip_core_relaxed_bg.wasm",
      sizeHint: "146 KB (~62 KB gz)",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/tinyclip_vit8m_q4.tclip -o studio/public/models/tinyclip_vit8m_q4.tclip",
  Component: lazyWorkspace(() => import("./TinyClipWorkspace"), "TinyClipWorkspace"),
};
