import { ArrowUpDown } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { MiniLmRerankerWorkspace } from "./MiniLmRerankerWorkspace";

export const minilmRerankerPlugin: ZooModelPlugin = {
  id: "minilm-reranker",
  category: "nlp",
  icon: ArrowUpDown,
  name: { en: "MiniLM-L6 Reranker", zh: "MiniLM-L6 语义重排" },
  shortName: { en: "MiniLM Reranker", zh: "MiniLM 重排器" },
  tagline: {
    en: "72 KB WASM Cross-Encoder Semantic Reranker (Q4 · 12.3 MiB · 0.999 FP32 Corr)",
    zh: "72 KB 纯 Rust WASM 交叉编码器语义重排（Q4 · 12.3 MiB · 0.999 FP32 相关性）",
  },
  description: {
    en: "Zero-dependency 6-layer BERT cross-encoder reranker (cross-encoder/ms-marco-MiniLM-L-6-v2, Apache-2.0) built on tensa-cpu-kernels with full query-document cross-attention, dual segment embeddings, Group-64 Q4 SDOT linear kernels, and embedded 30.5K WordPiece tokenizer for client-side RAG reranking.",
    zh: "基于 tensa-cpu-kernels 的 72 KB 纯 Rust 6 层 BERT 交叉编码器重排引擎（cross-encoder/ms-marco-MiniLM-L-6-v2，Apache-2.0），支持查询-文档全交互注意力、双段位编码、Group-64 Q4 SDOT 线性内核与内置 30.5K WordPiece 分词器，零后端实现浏览器端 RAG 精排。",
  },
  badges: ["72 KB WASM", "12.3 MiB Q4", "6L Cross-Encoder", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "72.3 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "12.3 MiB", accent: "metal" },
    { label: { en: "FP32 Corr", zh: "FP32 相关性" }, value: "0.9989", accent: "emerald" },
    { label: { en: "Params", zh: "参数量" }, value: "22.7M" },
  ],
  architecture: {
    en: "6-Layer BERT Cross-Encoder (384d, 12 Heads, 1536 FFN, 30.5K WordPiece Pair + Dual Segment Emb) + Tanh Pooler & Scalar Classifier",
    zh: "6 层 BERT 交叉编码器（384 维、12 头、1536 FFN、内置 30.5K WordPiece 句对编码 + 双段位嵌入）+ Tanh 池化与相关性分类头",
  },
  coreCrate: "minilm-reranker-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "minilm-reranker-web",
  wasmArtifacts: [
    {
      label: "minilm_reranker_core_bg.wasm (simd128)",
      path: "./vendor/minilm_reranker_core_bg.wasm",
      sizeHint: "72.3 KB (30.5 KB gz)",
    },
    {
      label: "minilm_reranker_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/minilm_reranker_core_relaxed_bg.wasm",
      sizeHint: "84.5 KB (35.7 KB gz)",
    },
  ],
  trainCommand:
    "uv run --with torch --with safetensors --with transformers --with numpy python3 models/minilm-reranker/tools/convert_minilm.py --cache-dir /tmp/minilm_reranker --out studio/public/models/minilm_l6_reranker_q4.rerank",
  Component: MiniLmRerankerWorkspace,
};
