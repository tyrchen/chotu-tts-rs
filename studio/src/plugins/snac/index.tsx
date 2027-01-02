import { Radio } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { SnacWorkspace } from "./SnacWorkspace";

export const snacPlugin: ZooModelPlugin = {
  id: "snac",
  category: "audio",
  icon: Radio,
  name: { en: "SNAC 24kHz Neural Codec", zh: "SNAC 24kHz 多尺度神经音频编解码器" },
  shortName: { en: "SNAC 24kHz", zh: "SNAC 编解码" },
  tagline: {
    en: "0.98 kbps Multi-Scale RVQ Neural Audio Codec (19.8M Params · 18.8 MiB INT8 · 24 kHz)",
    zh: "0.98 kbps 多尺度残差矢量量化神经音频编解码（19.8M 参数 · 18.8 MiB INT8 · 24 kHz）",
  },
  description: {
    en: "Zero-backend pure-Rust wasm32+simd128 / relaxed-simd SNAC 24kHz codec (hubertsiuzdak/snac_24khz, MIT): depthwise Snake1d encoder, 3-level multi-scale RVQ (12 / 24 / 48 Hz, 4096-entry factorized codebooks, ~390× compression), and GEMM-accelerated ConvTranspose1d decoder.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust wasm32+simd128 / relaxed-simd SNAC 24kHz 编解码器（MIT）：深度可分离 Snake1d 编码器、三级多尺度 RVQ（12 / 24 / 48 Hz，4096 码本，约 390 倍压缩率）与 GEMM 加速 ConvTranspose1d 解码器。",
  },
  badges: ["19.8M Params", "18.8 MiB INT8", "0.98 kbps", "Relaxed-SIMD", "MIT"],
  metrics: [
    { label: { en: "Bitrate", zh: "压缩码率" }, value: "0.984 kbps", accent: "accent" },
    { label: { en: "Compression", zh: "压缩倍率" }, value: "390× vs PCM", accent: "emerald" },
    { label: { en: "Token Rates", zh: "多尺度帧率" }, value: "12 / 24 / 48 Hz", accent: "metal" },
    { label: { en: "Model Size", zh: "模型权重" }, value: "18.8 MiB INT8" },
  ],
  architecture: {
    en: "Snake1d Depthwise Encoder [2,4,8,8] → 3-Level Multi-Scale RVQ [4,2,1] (4096×8) → GEMM ConvTranspose1d Decoder [8,8,4,2]",
    zh: "Snake1d 深度可分离编码器 [2,4,8,8] → 三级多尺度 RVQ [4,2,1] (4096×8) → GEMM ConvTranspose1d 解码器 [8,8,4,2]",
  },
  coreCrate: "snac-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "snac-web",
  wasmArtifacts: [
    {
      label: "snac_core_bg.wasm (simd128)",
      path: "./vendor/snac_core_bg.wasm",
      sizeHint: "61.5 KB (26.7 KB gz)",
    },
    {
      label: "snac_core_relaxed_bg.wasm (relaxed-simd FMA)",
      path: "./vendor/snac_core_relaxed_bg.wasm",
      sizeHint: "61.5 KB (26.7 KB gz)",
    },
  ],
  trainCommand:
    "uv run --with torch --with numpy python3 models/snac/tools/convert_snac.py --model-dir /tmp/snac --out studio/public/models/snac_24khz_i8.snac --download",
  Component: SnacWorkspace,
};
