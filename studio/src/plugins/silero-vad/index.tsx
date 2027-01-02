import { Activity } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const sileroVadPlugin: ZooModelPlugin = {
  id: "silero-vad",
  category: "vad",
  icon: Activity,
  name: { en: "Silero VAD v5", zh: "Silero VAD v5 语音端点检测" },
  shortName: { en: "Silero VAD", zh: "Silero 人声检测" },
  tagline: {
    en: "36 KB WASM Streaming Voice Activity Detector (90× RT)",
    zh: "36 KB 纯 Rust WASM 实时语音端点检测（90× 实时）",
  },
  description: {
    en: "Zero-dependency pure-Rust wasm32+simd128 Silero VAD v5 engine backed by tensa-cpu-kernels (STFT + 4-stage Conv1d + 128-unit LSTM) with 606 KB FP16 and 308 KB INT8 weights.",
    zh: "基于 tensa-cpu-kernels 编译的 36 KB 纯 Rust wasm32+simd128 专用推理引擎（STFT + 4 层 Conv1d + LSTM），配套 606 KB FP16 / 308 KB INT8 权重，0.35 ms/帧实时检测麦克风人声。",
  },
  badges: ["36 KB WASM", "308 KB INT8", "90× RT", "16 kHz Live"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "36.0 KB", accent: "accent" },
    { label: { en: "Weights (FP16 / I8)", zh: "模型权重" }, value: "606 / 308 KB", accent: "metal" },
    { label: { en: "Browser Speed", zh: "浏览器速度" }, value: "90× RT", accent: "emerald" },
    { label: { en: "Chunk Latency", zh: "单帧延迟" }, value: "0.35 ms / 32ms" },
  ],
  architecture: {
    en: "STFT (256-pt) + 4× ReParam Conv1d + 1-Layer LSTM (128) + Sigmoid Head (309K params)",
    zh: "256 点 STFT + 4 层 Conv1d + 单层 128 维 LSTM + Sigmoid 输出头（30.9 万参数）",
  },
  coreCrate: "silero-vad-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "silero-vad-web",
  wasmArtifacts: [
    {
      label: "silero_vad_core_bg.wasm (simd128)",
      path: "./vendor/silero_vad_core_bg.wasm",
      sizeHint: "~36 KB",
    },
  ],
  trainCommand:
    "bun models/silero-vad/web/scripts/convert-onnx.ts silero_vad.onnx studio/public/models/silero_vad_v5_fp16.svad fp16",
  Component: lazyWorkspace(() => import("./SileroVadWorkspace"), "SileroVadWorkspace"),
};
