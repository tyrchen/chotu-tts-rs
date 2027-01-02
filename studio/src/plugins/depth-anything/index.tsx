import { Layers } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const depthAnythingPlugin: ZooModelPlugin = {
  id: "depth-anything",
  category: "vision",
  icon: Layers,
  name: { en: "Depth Anything V2 Small", zh: "Depth Anything V2 深度估计" },
  shortName: { en: "Depth Anything", zh: "3D 深度估计" },
  tagline: {
    en: "Pure-Rust WASM Monocular 3D Depth Estimation (DINOv2 ViT-S + DPT · 14.8 MiB Q4)",
    zh: "纯 Rust WASM 单目 3D 深度估计（DINOv2 ViT-S + DPT · 14.8 MiB Q4）",
  },
  description: {
    en: "Zero-dependency 24.8M-parameter DINOv2 ViT-Small + multi-scale DPT decoder running locally in WebAssembly SIMD128 / Relaxed-SIMD SDOT Q4 with interactive Inferno/Viridis/Turbo colormaps and split-slider inspection.",
    zh: "基于 tensa-cpu-kernels 的 24.8M 参数 DINOv2 ViT-Small + 多尺度 DPT 深度解码引擎，在浏览器本地以 Group-64 Q4 + Relaxed-SIMD SDOT 运行单目深度估计，支持多色图与分屏滑块对比。",
  },
  badges: ["DINOv2 ViT-S", "DPT Neck", "14.8 MiB Q4", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "Parameters", zh: "模型参数" }, value: "24.8M", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "14.8 MiB", accent: "metal" },
    { label: { en: "Patch Grid", zh: "图块网格" }, value: "14×14 px", accent: "emerald" },
    { label: { en: "License", zh: "开源协议" }, value: "Apache-2.0" },
  ],
  architecture: {
    en: "12-Layer DINOv2 ViT-Small (384d, 6 Heads, LayerScale, Stages 3/6/9/12) + 4-Scale DPT Fusion Head",
    zh: "12 层 DINOv2 ViT-Small（384 维、6 头、LayerScale、第 3/6/9/12 层特征）+ 4 尺度 DPT 融合深度头",
  },
  coreCrate: "depth-anything-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "depth-anything-web",
  wasmArtifacts: [
    {
      label: "depth_anything_core_bg.wasm (simd128)",
      path: "./vendor/depth_anything_core_bg.wasm",
      sizeHint: "~80 KB (~32 KB gz)",
    },
    {
      label: "depth_anything_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/depth_anything_core_relaxed_bg.wasm",
      sizeHint: "~88 KB (~35 KB gz)",
    },
  ],
  trainCommand:
    "bun models/depth-anything/web/scripts/convert-safetensors.ts model.safetensors studio/public/models/depth_anything_v2_small_q4.dpt q4 i8",
  Component: lazyWorkspace(() => import("./DepthAnythingWorkspace"), "DepthAnythingWorkspace"),
};
