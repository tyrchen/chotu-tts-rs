import { Fingerprint } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { CamPlusPlusWorkspace } from "./CamPlusPlusWorkspace";

export const campplusPlugin: ZooModelPlugin = {
  id: "campplus",
  category: "audio",
  icon: Fingerprint,
  name: { en: "CAM++ Speaker Verification", zh: "CAM++ 声纹识别与说话人验证" },
  shortName: { en: "CAM++ Voiceprint", zh: "CAM++ 声纹" },
  tagline: {
    en: "512-Dim Voiceprint Embedding & Speaker Verification (7.2M Params · 7.2 MiB INT8 · 16 kHz)",
    zh: "纯前端 512 维声纹提取与说话人验证（7.2M 参数 · 7.2 MiB INT8 · 16 kHz）",
  },
  description: {
    en: "Zero-dependency pure-Rust Wespeaker CAM++ (Apache-2.0, 7.24M params) with built-in zero-libm 80-bin Kaldi Povey filterbank + CMN, 2D ResNet FCM front-end, 3-stage Context-Aware Masking Dense-TDNN (52 layers), unbiased StatsPool, and unit-norm voiceprint cosine verification.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust WeSpeaker CAM++（Apache-2.0，7.24M 参数）：内置零 libm 80 维 Kaldi Povey 滤波器组与倒谱均值归一化、2D ResNet FCM 前端、3 阶段 52 层上下文感知掩码 Dense-TDNN 与无偏统计池化，离线完成说话人声纹比对。",
  },
  badges: ["7.24M Params", "7.20 MiB INT8", "512-Dim Voiceprint", "Relaxed-SIMD", "Apache-2.0"],
  metrics: [
    { label: { en: "Model Size", zh: "模型权重" }, value: "7.20 MiB INT8", accent: "accent" },
    { label: { en: "Embedding", zh: "声纹维度" }, value: "512-Dim L2", accent: "metal" },
    { label: { en: "Frontend", zh: "声学前端" }, value: "80-Bin Kaldi CMN", accent: "emerald" },
    { label: { en: "License", zh: "开源协议" }, value: "Apache-2.0" },
  ],
  architecture: {
    en: "Kaldi Fbank-80 (CMN) → FCM 2D ResNet (4 ResBlocks) → TDNN → 3× CAM-DenseTDNN [12,24,16] → StatsPool → Dense (512-d)",
    zh: "Kaldi 80 维 Fbank (CMN) → FCM 2D ResNet (4 残差块) → TDNN → 3 阶段 CAM-DenseTDNN [12,24,16] → 统计池化 → 512 维声纹",
  },
  coreCrate: "campplus-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "campplus-web",
  wasmArtifacts: [
    {
      label: "campplus_core_bg.wasm (simd128)",
      path: "./vendor/campplus_core_bg.wasm",
      sizeHint: "~115 KB (44 KB gz)",
    },
    {
      label: "campplus_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/campplus_core_relaxed_bg.wasm",
      sizeHint: "~118 KB (45 KB gz)",
    },
  ],
  trainCommand:
    "uv run --with onnx --with numpy python3 models/campplus/tools/convert_campplus.py --onnx voxceleb_CAM++.onnx --out studio/public/models/campplus_voxceleb_i8.camp --download",
  Component: CamPlusPlusWorkspace,
};
