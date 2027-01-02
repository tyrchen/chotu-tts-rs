import { AudioLines } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const moonshineTinyPlugin: ZooModelPlugin = {
  id: "moonshine-tiny",
  category: "asr",
  icon: AudioLines,
  name: { en: "Moonshine-Tiny English ASR", zh: "Moonshine-Tiny 英文语音识别" },
  shortName: { en: "Moonshine", zh: "Moonshine" },
  tagline: {
    en: "27M End-to-End Raw-Waveform English ASR (Conv1d + 6+6 Partial-RoPE)",
    zh: "27M 端到端原生波形英文语音识别（Conv1d + 6+6 Partial-RoPE）",
  },
  description: {
    en: "Pure-Rust wasm32+simd128 / relaxed-simd UsefulSensors/moonshine-tiny (MIT) ASR engine: 3-layer Conv1d + GroupNorm raw 16 kHz PCM frontend, 6-layer interleaved partial-RoPE encoder, 6-layer causal + cross-attention SwiGLU KV-cache decoder, and Q4 Group-32 4-row SDOT.",
    zh: "纯 Rust wasm32+simd128 / relaxed-simd UsefulSensors/moonshine-tiny（MIT）英文语音识别引擎：3 层 Conv1d + GroupNorm 原始波形前端、6 层交错 Partial-RoPE 编码器、6 层因果 + 交叉注意力 SwiGLU KV-Cache 解码器与 Q4 Group-32 4-row SDOT 加速。",
  },
  badges: ["119 KB WASM", "17.24 MiB Q4", "20–28× RT", "EN ASR"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "119 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "17.24 MiB", accent: "metal" },
    { label: { en: "Browser Speed", zh: "浏览器速度" }, value: "20–28× RT", accent: "emerald" },
    { label: { en: "Input", zh: "输入采样率" }, value: "16 kHz PCM" },
  ],
  architecture: {
    en: "Raw-Waveform Conv1d(k127/k7/k3) + GroupNorm + 6L Partial-RoPE Encoder + 6L SwiGLU Cross-Attn Decoder (MSHN v1)",
    zh: "原始波形 Conv1d(k127/k7/k3) + GroupNorm + 6 层 Partial-RoPE 编码器 + 6 层 SwiGLU 交叉注意力解码器（MSHN v1）",
  },
  coreCrate: "moonshine-tiny-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "moonshine-tiny-web",
  wasmArtifacts: [
    {
      label: "moonshine_tiny_core_relaxed_bg.wasm (SDOT)",
      path: "./vendor/moonshine_tiny_core_relaxed_bg.wasm",
      sizeHint: "127 KB (49 KB gz)",
    },
    {
      label: "moonshine_tiny_core_bg.wasm (simd128)",
      path: "./vendor/moonshine_tiny_core_bg.wasm",
      sizeHint: "119 KB (45 KB gz)",
    },
  ],
  trainCommand:
    "bun models/moonshine-tiny/web/scripts/convert-safetensors.ts model.safetensors config.json tokenizer.json studio/public/models/moonshine_tiny_q4.mshn",
  Component: lazyWorkspace(() => import("./MoonshineWorkspace"), "MoonshineWorkspace"),
};
