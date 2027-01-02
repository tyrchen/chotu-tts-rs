import { Image as ImageIcon } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const modnetPlugin: ZooModelPlugin = {
  id: "modnet",
  category: "vision",
  icon: ImageIcon,
  name: { en: "MODNet Matting", zh: "MODNet 人像抠图" },
  shortName: { en: "MODNet", zh: "MODNet 抠图" },
  tagline: {
    en: "WebGPU + 71 KB WASM (Winograd + 4×8 FMA) Local Portrait Matting (6.25 MiB INT8)",
    zh: "WebGPU + 71 KB 纯 Rust WASM（Winograd + 4×8 FMA）本地实时人像抠图（6.25 MiB INT8）",
  },
  description: {
    en: "Zero-dependency MobileNetV2 + LR/HR/Fusion portrait alpha matting engine running on lean WGSL WebGPU Compute (~60 FPS) with seamless fallback to 71 KB WASM Relaxed-SIMD (Winograd F(2×2,3×3) + 4×8 packed GEMM).",
    zh: "基于 tensa-cpu-kernels 的零依赖人像抠图引擎：浏览器优先走 6 个极简 WGSL WebGPU Compute 核，无 GPU 环境无感回退至 71 KB（29 KB gz）纯 Rust WASM（Winograd + 4×8 外积 GEMM，单核 225 ms）。",
  },
  badges: ["WebGPU + WASM", "29 KB gz", "6.25 MiB INT8", "Winograd 3×3"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "70.7 KB", accent: "accent" },
    { label: { en: "Weights (INT8)", zh: "模型权重" }, value: "6.25 MiB", accent: "metal" },
    { label: { en: "WASM 256px", zh: "WASM 256px" }, value: "~225 ms", accent: "emerald" },
    { label: { en: "Effective Perf", zh: "等效算力" }, value: "34.4 GFLOP/s" },
  ],
  architecture: {
    en: "MobileNetV2 Backbone + SE-LRBranch + HRBranch + FusionBranch (69 Convs, 6.5M params)",
    zh: "MobileNetV2 主干 + 语义/细节/融合三分支（69 层卷积，6.5M 参数）",
  },
  coreCrate: "modnet-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "modnet-web",
  wasmArtifacts: [
    {
      label: "modnet_core_bg.wasm (simd128)",
      path: "./vendor/modnet_core_bg.wasm",
      sizeHint: "70.7 KB (28.8 KB gz)",
    },
    {
      label: "modnet_core_relaxed_bg.wasm (relaxed-simd FMA)",
      path: "./vendor/modnet_core_relaxed_bg.wasm",
      sizeHint: "70.7 KB (28.9 KB gz)",
    },
  ],
  trainCommand:
    "bun models/modnet/web/scripts/convert-onnx.ts modnet.onnx studio/public/models/modnet_i8.mnet i8",
  Component: lazyWorkspace(() => import("./ModnetWorkspace"), "ModnetWorkspace"),
};
