import { Eye } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const smolvlmPlugin: ZooModelPlugin = {
  id: "smolvlm",
  category: "vision",
  icon: Eye,
  name: { en: "SmolVLM-256M-Instruct", zh: "SmolVLM-256M-Instruct 视觉问答" },
  shortName: { en: "SmolVLM-256M VQA", zh: "SmolVLM 多模态问答" },
  tagline: {
    en: "Browser-Native Vision-Language VQA (133.4 MiB Q4 · 12L SigLIP-512 + 4×4 Pixel-Shuffle + 30L Llama GQA)",
    zh: "浏览器纯前端多模态视觉问答大模型（133.4 MiB Q4 · 12 层 SigLIP-512 + 4×4 像素重排 + 30 层 Llama GQA）",
  },
  description: {
    en: "Zero-dependency pure-Rust multimodal Vision-Language Model (HuggingFaceTB/SmolVLM-256M-Instruct, Apache-2.0) built on tensa-cpu-kernels: 12-layer SigLIP-512 ViT (768d, 1024 patches, GELU-tanh) + 4×4 Pixel-Shuffle connector (64 visual tokens) + 30-layer Llama-GQA decoder (576d, 9Q/3KV, RoPE 100K, SwiGLU, KV-cache) with Group-64 Q4 4-row packed SDOT and 4 MiB chunked streaming WASM loading.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust 零依赖端侧多模态视觉问答引擎（HuggingFaceTB/SmolVLM-256M-Instruct，Apache-2.0）：12 层 SigLIP-512 ViT（768 维、1024 块、GELU-tanh）+ 4×4 像素重排连接器（64 个视觉词元）+ 30 层 Llama-GQA 解码器（576 维、9Q/3KV、RoPE 100K、SwiGLU、KV-Cache），支持 Group-64 Q4 4 行打包 SDOT 与 4 MiB 分块流式加载。",
  },
  badges: ["256M VLM", "133.4 MiB Q4", "SigLIP-512 + Llama", "Chunked WASM"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "171 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "133.4 MiB", accent: "metal" },
    { label: { en: "Visual Tokens", zh: "视觉词元" }, value: "64 tok (512px)", accent: "emerald" },
    { label: { en: "Backbone", zh: "架构" }, value: "12L ViT + 30L LLM" },
  ],
  architecture: {
    en: "Idefics3 VLM: 12L SigLIP-512 ViT (768d, 12H) → 4×4 Pixel-Shuffle (64×12288) → Modality Linear → 30L Llama-GQA (576d, 9Q/3KV, 49.3K ByteBPE)",
    zh: "Idefics3 多模态架构：12 层 SigLIP-512 ViT（768 维、12 头）→ 4×4 像素重排（64×12288）→ 模态线性投影 → 30 层 Llama-GQA（576 维、9Q/3KV、49.3K ByteBPE）",
  },
  coreCrate: "smolvlm-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "smolvlm-web",
  wasmArtifacts: [
    {
      label: "smolvlm_core_bg.wasm (simd128)",
      path: "./vendor/smolvlm_core_bg.wasm",
      sizeHint: "170.6 KB (66.1 KB gz)",
    },
    {
      label: "smolvlm_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/smolvlm_core_relaxed_bg.wasm",
      sizeHint: "178.4 KB (69.7 KB gz)",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/smolvlm_256m_q4.svlm -o studio/public/models/smolvlm_256m_q4.svlm",
  Component: lazyWorkspace(() => import("./SmolVlmWorkspace"), "SmolVlmWorkspace"),
};
