import { MessageSquareText } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const smollm2Plugin: ZooModelPlugin = {
  id: "smollm2",
  category: "nlp",
  icon: MessageSquareText,
  name: { en: "SmolLM2-135M-Instruct", zh: "SmolLM2-135M-Instruct 对话模型" },
  shortName: { en: "SmolLM2-135M", zh: "SmolLM2 指令模型" },
  tagline: {
    en: "Browser-Native Llama GQA Chat & Instruction LLM (69.3 MiB Q4 · 4-Row Packed SDOT · Multi-Turn ChatML)",
    zh: "浏览器纯前端 Llama GQA 指令对话大模型（69.3 MiB Q4 · 4 行打包 SDOT · 多轮 ChatML）",
  },
  description: {
    en: "Zero-dependency 30-layer Llama GQA instruction-following language model (HuggingFaceTB/SmolLM2-135M-Instruct, Apache-2.0) built on tensa-cpu-kernels with 9Q/3KV grouped-query attention, Half-Split RoPE (theta=100K), RMSNorm, SwiGLU, persistent KV-cache, Group-64 Q4 4-row packed SDOT MatVec, and ChatML multi-turn streaming.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust 30 层 Llama GQA 指令对话模型（HuggingFaceTB/SmolLM2-135M-Instruct，Apache-2.0），支持 9Q/3KV 分组查询注意力、RoPE（theta=100K）、RMSNorm、SwiGLU、持久多轮 KV-Cache、Group-64 Q4 4 行打包 SDOT 矩阵向量乘与 ChatML 流式输出。",
  },
  badges: ["30L Llama GQA", "69.3 MiB Q4", "ChatML", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "126.0 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "69.3 MiB", accent: "metal" },
    { label: { en: "Decode Speed", zh: "生成速度" }, value: "72–77 tok/s", accent: "emerald" },
    { label: { en: "Context", zh: "上下文" }, value: "8192 tok" },
  ],
  architecture: {
    en: "30-Layer Llama Causal LM (576d, 9Q / 3KV GQA, 1536 SwiGLU FFN, RMSNorm, RoPE 100K, Tied 49K ByteBPE ChatML)",
    zh: "30 层 Llama 因果语言模型（576 维、9Q/3KV GQA、1536 SwiGLU FFN、RMSNorm、RoPE 100K、共享 49K ByteBPE ChatML）",
  },
  coreCrate: "smollm2-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "smollm2-web",
  wasmArtifacts: [
    {
      label: "smollm2_core_bg.wasm (simd128)",
      path: "./vendor/smollm2_core_bg.wasm",
      sizeHint: "126.0 KB (52.7 KB gz)",
    },
    {
      label: "smollm2_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/smollm2_core_relaxed_bg.wasm",
      sizeHint: "139.0 KB (58.0 KB gz)",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/smollm2_135m_instruct_q4.sllm -o studio/public/models/smollm2_135m_instruct_q4.sllm",
  Component: lazyWorkspace(() => import("./SmolLm2Workspace"), "SmolLm2Workspace"),
};
