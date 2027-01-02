import { MessageSquareDashed } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const smartTurnPlugin: ZooModelPlugin = {
  id: "smart-turn",
  category: "audio",
  icon: MessageSquareDashed,
  name: { en: "Smart Turn v3", zh: "Smart Turn v3 话轮端点检测" },
  shortName: { en: "Smart Turn v3", zh: "Smart Turn 端点" },
  tagline: {
    en: "Conversational End-of-Turn Endpointing (Whisper-Tiny 4L · 5.4 MiB Q4 · 16 kHz)",
    zh: "纯前端对话话轮结束检测（4 层 Whisper-Tiny 编码器 · 5.4 MiB Q4 · 16 kHz）",
  },
  description: {
    en: "Zero-dependency pure-Rust pipecat-ai/smart-turn-v3 (BSD-2-Clause, 8M params) with built-in zero-libm 80-bin Slaney Whisper Log-Mel frontend, 4-layer Group-64 Q4 Transformer encoder, attention pooling, and 3-layer MLP turn-completion classifier.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust pipecat-ai/smart-turn-v3（BSD-2-Clause，8M 参数）：内置零 libm 80 维 Whisper Slaney Log-Mel 前端、4 层 Group-64 Q4 编码器与注意力池化，在浏览器离线判断用户是否说完。",
  },
  badges: ["8M Params", "5.4 MiB Q4", "Whisper 4L", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "5.39 MiB", accent: "accent" },
    { label: { en: "Audio Window", zh: "音频窗口" }, value: "8.0 s · 16 kHz", accent: "metal" },
    { label: { en: "Frontend", zh: "声学前端" }, value: "80×800 Mel", accent: "emerald" },
    { label: { en: "License", zh: "开源协议" }, value: "BSD-2-Clause" },
  ],
  architecture: {
    en: "Whisper-Tiny 4L Encoder (Conv1d 80→384×2 + 4× Pre-LN 384d/6H Q4) + Attention Pooling + MLP (8M)",
    zh: "4 层 Whisper-Tiny 编码器（两层 Conv1d 80→384 + 4 层 Pre-LN 384d/6H Q4）+ 注意力池化 + MLP（8M）",
  },
  coreCrate: "smart-turn-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "smart-turn-web",
  wasmArtifacts: [
    {
      label: "smart_turn_core_bg.wasm (simd128)",
      path: "./vendor/smart_turn_core_bg.wasm",
      sizeHint: "~58 KB (simd128)",
    },
    {
      label: "smart_turn_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/smart_turn_core_relaxed_bg.wasm",
      sizeHint: "~65 KB (relaxed-simd)",
    },
  ],
  trainCommand:
    "bun models/smart-turn/web/scripts/convert-onnx.ts smart-turn-v3-fp32.onnx studio/public/models/smart_turn_v3_q4.sturn q4",
  Component: lazyWorkspace(() => import("./SmartTurnWorkspace"), "SmartTurnWorkspace"),
};
