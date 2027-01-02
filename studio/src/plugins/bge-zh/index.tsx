import { Search } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const bgeZhPlugin: ZooModelPlugin = {
  id: "bge-zh",
  category: "nlp",
  icon: Search,
  name: { en: "BGE-small-zh v1.5", zh: "BGE-small-zh 语义向量" },
  shortName: { en: "BGE-small-zh", zh: "BGE 中文向量" },
  tagline: {
    en: "60 KB WASM Chinese-English Semantic Embeddings (Q4 · 12.6 MiB · ~18 ms)",
    zh: "60 KB 纯 Rust WASM 中英双语语义检索（Q4 · 12.6 MiB · ~18 ms）",
  },
  description: {
    en: "Zero-dependency 4-layer BERT encoder built on tensa-cpu-kernels (strided MHA SDPA + 4x8 packed outer-product GEMM + Relaxed-SIMD SDOT Q4 + embedded 21K WordPiece) for ~18 ms client-side semantic search.",
    zh: "基于 tensa-cpu-kernels 的 60 KB 纯 Rust 4 层 BERT 语义向量引擎（跨步 MHA + 4×8 外积 GEMM + Relaxed-SIMD SDOT Q4 + 内置 21K WordPiece），单句检索仅 ~18 ms。",
  },
  badges: ["60 KB WASM", "12.6 MiB Q4", "~18 ms", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "59.8 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "12.6 MiB", accent: "metal" },
    { label: { en: "Query Latency", zh: "查询耗时" }, value: "~18 ms", accent: "emerald" },
    { label: { en: "Embedding Dim", zh: "向量维度" }, value: "512-d L2" },
  ],
  architecture: {
    en: "4-Layer BERT Encoder (512d, 8 Heads, 2048 FFN, 21K WordPiece) + CLS L2-Norm (24M params)",
    zh: "4 层 BERT 编码器（512 维、8 头、2048 FFN、内置 21K WordPiece）+ CLS L2 归一化（24M 参数）",
  },
  coreCrate: "bge-zh-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "bge-zh-web",
  wasmArtifacts: [
    {
      label: "bge_zh_core_bg.wasm (simd128)",
      path: "./vendor/bge_zh_core_bg.wasm",
      sizeHint: "59.8 KB (26.8 KB gz)",
    },
    {
      label: "bge_zh_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/bge_zh_core_relaxed_bg.wasm",
      sizeHint: "67.9 KB (30.8 KB gz)",
    },
  ],
  trainCommand:
    "bun models/bge-zh/web/scripts/convert-safetensors.ts model.safetensors vocab.txt studio/public/models/bge_small_zh_v15_q4.bge q4",
  Component: lazyWorkspace(() => import("./BgeZhWorkspace"), "BgeZhWorkspace"),
};
