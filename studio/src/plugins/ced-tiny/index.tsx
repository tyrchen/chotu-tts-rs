import { AudioLines } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { CedTinyWorkspace } from "./CedTinyWorkspace";

export const cedTinyPlugin: ZooModelPlugin = {
  id: "ced-tiny",
  category: "audio",
  icon: AudioLines,
  name: { en: "CED-Tiny Audio Event Tagging", zh: "CED-Tiny 527 类环境音识别" },
  shortName: { en: "CED-Tiny AudioSet", zh: "CED-Tiny 声音标签" },
  tagline: {
    en: "527-Class AudioSet General Audio Event Tagging (5.5M Params · 3.13 MiB Q4 · 16 kHz)",
    zh: "纯前端 527 类 AudioSet 通用声音事件识别（5.5M 参数 · 3.13 MiB Q4 · 16 kHz）",
  },
  description: {
    en: "Zero-dependency pure-Rust CED-Tiny (mispeech/ced-tiny, Apache-2.0, 5.5M params) with built-in zero-libm 64-bin HTK Log-Mel spectrogram, folded BatchNorm, 16×16 Audio ViT patch stem, 2D factorized time/frequency positional embeddings, 12 Q4-group64 Transformer blocks (D=192, H=3), mean pooling, and 527-class Sigmoid multi-label AudioSet radar.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust CED-Tiny（mispeech/ced-tiny，Apache-2.0，5.5M 参数）：内置零 libm 64 维 HTK Log-Mel 频谱、融合 BatchNorm、16×16 音频 ViT 分块、二维可分离时频位置编码与 12 层 Q4-group64 Transformer，实时离线识别 527 类环境与语音事件。",
  },
  badges: ["5.5M Params", "3.13 MiB Q4", "527 AudioSet Classes", "Relaxed-SIMD", "Apache-2.0"],
  metrics: [
    { label: { en: "Model Size", zh: "模型权重" }, value: "3.13 MiB Q4", accent: "accent" },
    { label: { en: "Taxonomy", zh: "声音类别" }, value: "527 AudioSet", accent: "metal" },
    { label: { en: "Frontend", zh: "声学前端" }, value: "64-Bin Log-Mel", accent: "emerald" },
    { label: { en: "License", zh: "开源协议" }, value: "Apache-2.0" },
  ],
  architecture: {
    en: "Log-Mel 64 (10·log10) → InitBN → Patch Conv2d 16×16/s16 → 2D PosEmbed → 12× Audio ViT (D=192, H=3, Q4) → MeanPool → Linear 527 + Sigmoid",
    zh: "64 维 Log-Mel → InitBN → 16×16 分块卷积 → 二维时频位置编码 → 12 层 Audio ViT (D=192, H=3, Q4) → 均值池化 → 527 类 Sigmoid",
  },
  coreCrate: "ced-tiny-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "ced-tiny-web",
  wasmArtifacts: [
    {
      label: "ced_tiny_core_bg.wasm (simd128)",
      path: "./vendor/ced_tiny_core_bg.wasm",
      sizeHint: "~128 KB (53 KB gz)",
    },
    {
      label: "ced_tiny_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/ced_tiny_core_relaxed_bg.wasm",
      sizeHint: "~144 KB (59 KB gz)",
    },
  ],
  trainCommand:
    "uv run --with safetensors --with onnxruntime --with numpy --with scipy python3 models/ced-tiny/tools/convert_ced.py --src-dir /tmp/ced_tiny --out studio/public/models/ced_tiny_q4.ced --download --verify",
  Component: CedTinyWorkspace,
};
