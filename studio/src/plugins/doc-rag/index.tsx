import { FileSearch } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const docRagPlugin: ZooModelPlugin = {
  id: "doc-rag",
  category: "pipeline",
  icon: FileSearch,
  name: {
    en: "Offline Document RAG Assistant",
    zh: "端侧全离线文档 RAG 助手",
  },
  shortName: {
    en: "Document RAG",
    zh: "离线文档 RAG",
  },
  tagline: {
    en: "5-Stage 100% Browser-Local RAG (PP-OCRv5 -> BGE-zh -> MiniLM Rerank -> SmolLM2 -> Glossa)",
    zh: "5 级 100% 浏览器本地文档 RAG 流水线（OCR → 向量召回 → 交叉重排 → 本地问答 → 英译中）",
  },
  description: {
    en: "Zero-cloud, privacy-first document Q&A pipeline chaining up to five pure-Rust WebAssembly SIMD engines on demand: PP-OCRv5 Mobile INT8 image/receipt ingestion, BGE-small-zh-v1.5 512-dim dense vector indexing, MiniLM-L6-v2 cross-encoder reranking with rank-delta telemetry, SmolLM2-135M-Instruct streaming grounded generation (chunked WASM loader), and optional 1-click Glossa V5 EN→ZH translation.",
    zh: "零云端、全隐私的浏览器本地文档知识库问答流水线，按需串联 5 个纯 Rust WebAssembly SIMD 引擎：PP-OCRv5 图片/小票文字提取、BGE-small-zh-v1.5 512 维稠密向量索引召回、MiniLM-L6-v2 交叉编码器精排（含排名跃迁与置信度可视化）、SmolLM2-135M-Instruct 流式有据生成（分块流式 WASM 加载）及一键 Glossa V5 英译中翻译。",
  },
  badges: [
    "5 WASM Models",
    "Zero Cloud API",
    "<50 ms Search Mode",
    "Chunked LLM Loader",
  ],
  metrics: [
    {
      label: { en: "RAG Stages", zh: "端侧阶段" },
      value: "5 Rust WASM",
      accent: "accent",
    },
    {
      label: { en: "Search + Rerank", zh: "极速检索精排" },
      value: "24.9 MiB · <50 ms",
      accent: "emerald",
    },
    {
      label: { en: "Grounded LLM", zh: "有据问答模型" },
      value: "SmolLM2 135M Q4",
      accent: "metal",
    },
    {
      label: { en: "Cloud Calls", zh: "云端请求" },
      value: "0 (100% Local)",
    },
  ],
  architecture: {
    en: "PP-OCRv5 (5.7 MiB) -> BGE-small-zh (12.6 MiB) -> MiniLM-L6 Reranker (12.3 MiB) -> SmolLM2-135M Q4 (69.3 MiB) -> Glossa V5 (32.6 MiB)",
    zh: "PP-OCRv5 (5.7 MiB) → BGE-small-zh (12.6 MiB) → MiniLM-L6 重排 (12.3 MiB) → SmolLM2-135M Q4 (69.3 MiB) → Glossa V5 (32.6 MiB)",
  },
  coreCrate: "tensa-zoo-rt",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "tensa-zoo-studio",
  wasmArtifacts: [
    {
      label: "pp_ocrv5_core_bg.wasm (Stage 1 OCR)",
      path: "./vendor/pp_ocrv5_core_bg.wasm",
      sizeHint: "5.70 MiB INT8 .pocr",
    },
    {
      label: "bge_zh_core_bg.wasm (Stage 2 Dense Embed)",
      path: "./vendor/bge_zh_core_bg.wasm",
      sizeHint: "12.6 MiB Q4 .bge",
    },
    {
      label: "minilm_reranker_core_bg.wasm (Stage 3 Rerank)",
      path: "./vendor/minilm_reranker_core_bg.wasm",
      sizeHint: "12.3 MiB Q4 .rerank",
    },
    {
      label: "smollm2_core_bg.wasm (Stage 4 Grounded LLM)",
      path: "./vendor/smollm2_core_bg.wasm",
      sizeHint: "69.3 MiB Q4 .sllm",
    },
    {
      label: "glossa_core_bg.wasm (Stage 5 EN→ZH Translate)",
      path: "./vendor/glossa_core_bg.wasm",
      sizeHint: "32.6 MiB Q4 .glm",
    },
  ],
  trainCommand: "make build-all-wasm && make build-studio",
  Component: lazyWorkspace(() => import("./DocRagWorkspace"), "DocRagWorkspace"),
};
