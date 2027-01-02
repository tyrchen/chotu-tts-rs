import { BookOpenText } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const glossaPlugin: ZooModelPlugin = {
  id: "glossa",
  category: "nlp",
  icon: BookOpenText,
  name: { en: "Glossa V5 EN→ZH", zh: "Glossa V5 术语锁定翻译" },
  shortName: { en: "Glossa V5 EN→ZH", zh: "Glossa V5 翻译" },
  tagline: {
    en: "Offline Technical EN→ZH Translator (32.6 MiB Q4_Mixed · Pass-1 Glossary Locking · Multi-Worker Pool)",
    zh: "浏览器纯离线技术文档英译中引擎（32.6 MiB Q4_Mixed · Pass-1 术语锁定 · 多 Worker 并行池）",
  },
  description: {
    en: "Zero-dependency 52.6M Looped Deep Encoder + Shallow Pointer-SSRU Decoder EN→ZH translator trained from scratch in pure Rust with tensa. Features Q4_Mixed weights unpacked to aligned INT8 SIMD128 kernels, Pass-1 DocSymTable glossary locking (370-term .glx v2 + hot-swappable runtime overrides), Markdown & code shield, and parallel multi-worker chunked streaming.",
    zh: "纯 Rust + tensa 从零训练的 52.6M 循环深编码器 + 浅层指针复制解码器英译中翻译引擎。内置 Q4_Mixed 紧凑权重（启动自动解包为 INT8 SIMD128 核）、Pass-1 全文术语表锁定（370 词领域 .glx v2 + 运行时热插拔自定义术语）、Markdown/代码护盾以及多 Web Worker 并行流式翻译。",
  },
  badges: ["52.6M Q4_Mixed", "Pass-1 Glossary", "Markdown Shield", "Multi-Worker"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "360 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "32.6 MiB", accent: "metal" },
    { label: { en: "WMT24++ chrF", zh: "WMT24++ chrF" }, value: "32.84", accent: "emerald" },
    { label: { en: "Parallel Pool", zh: "并行加速" }, value: "3.1–4.7×" },
  ],
  architecture: {
    en: "Looped Deep Encoder (4×2L) + 4L Shallow Pointer-SSRU Decoder (512d, 32K Unigram, Q4_Mixed .glm + .glx v2)",
    zh: "循环深编码器（4×2 层）+ 4 层浅层指针复制 SSRU 解码器（512 维、32K Unigram、Q4_Mixed .glm + .glx v2）",
  },
  coreCrate: "glossa-core",
  trainCrate: "glossa-train",
  npmPackage: "glossa-web",
  wasmArtifacts: [
    {
      label: "glossa_core_bg.wasm (simd128)",
      path: "./vendor/glossa_core_bg.wasm",
      sizeHint: "360.1 KB (155.1 KB gz)",
    },
    {
      label: "glossa_core_relaxed_bg.wasm (relaxed-simd)",
      path: "./vendor/glossa_core_relaxed_bg.wasm",
      sizeHint: "360.7 KB (155.2 KB gz)",
    },
  ],
  trainCommand:
    "cargo run --release --manifest-path models/glossa/train/Cargo.toml -- --smoke-test",
  Component: lazyWorkspace(() => import("./GlossaWorkspace"), "GlossaWorkspace"),
};
