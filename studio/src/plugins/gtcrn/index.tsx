import { AudioWaveform } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const gtcrnPlugin: ZooModelPlugin = {
  id: "gtcrn",
  category: "audio",
  icon: AudioWaveform,
  name: { en: "GTCRN Speech Denoiser", zh: "GTCRN 实时语音降噪" },
  shortName: { en: "GTCRN Denoise", zh: "GTCRN 降噪" },
  tagline: {
    en: "104 KB FP16 Streaming 16 kHz Speech Enhancement (48.2K Params)",
    zh: "104 KB FP16 纯 Rust WASM 实时 16 kHz 语音降噪（4.82 万参数）",
  },
  description: {
    en: "Zero-dependency pure-Rust wasm32+simd128 streaming GTCRN engine (ERB + SFE + dilated causal GTConvBlocks with TRA + dual DPGRNN + Complex Ratio Mask) built on tensa-cpu-kernels with 104 KB FP16 weights.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust wasm32+simd128 实时语音增强引擎（ERB 频带压缩 + SFE + 因果空洞 GTConvBlock/TRA + 双层 DPGRNN + 复数比率掩码），权重仅 104 KB，16 ms 帧移低延迟消除宽带噪声。",
  },
  badges: ["48.2K Params", "104 KB FP16", "16 ms Hop", "MIT"],
  metrics: [
    { label: { en: "Model Size", zh: "模型权重" }, value: "104 KB FP16", accent: "accent" },
    { label: { en: "Parameters", zh: "参数量" }, value: "48.2K", accent: "metal" },
    { label: { en: "Streaming Hop", zh: "流式帧移" }, value: "16 ms (256)", accent: "emerald" },
    { label: { en: "Sample Rate", zh: "采样率" }, value: "16 kHz Mono" },
  ],
  architecture: {
    en: "512-FFT STFT + ERB (257→129) + SFE + 5× Encoder/Decoder GTConvBlocks (TRA) + 2× DPGRNN + CRM",
    zh: "512 点 STFT + ERB (257→129) + SFE + 5 级编解码 GTConvBlock (TRA) + 2 层 DPGRNN + 复数比率掩码",
  },
  coreCrate: "gtcrn-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "gtcrn-web",
  wasmArtifacts: [
    {
      label: "gtcrn_core_bg.wasm (simd128)",
      path: "./vendor/gtcrn_core_bg.wasm",
      sizeHint: "~48 KB",
    },
  ],
  trainCommand:
    "bun models/gtcrn/web/scripts/convert-onnx.ts gtcrn_simple.onnx studio/public/models/gtcrn_fp16.gtcrn fp16",
  Component: lazyWorkspace(() => import("./GtcrnWorkspace"), "GtcrnWorkspace"),
};
