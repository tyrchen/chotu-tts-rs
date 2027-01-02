import { Scan } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const yoloxNanoPlugin: ZooModelPlugin = {
  id: "yolox-nano",
  category: "vision",
  icon: Scan,
  name: { en: "YOLOX-Nano Detection", zh: "YOLOX-Nano 目标检测" },
  shortName: { en: "YOLOX-Nano", zh: "YOLOX 检测" },
  tagline: {
    en: "Pure-Rust WASM 80-Class COCO Anchor-Free Object Detector (0.90 MiB INT8)",
    zh: "纯 Rust WASM 80 类 COCO 无锚框实时目标检测（仅 0.90 MiB INT8 权重）",
  },
  description: {
    en: "Zero-dependency Apache-2.0 YOLOX-Nano (0.91M params, 113 pre-folded Convs: Focus 2×2 + depthwise CSPDarknet + SPP + PAFPN + 3-scale decoupled heads + class-wise NMS) running locally via WASM Relaxed-SIMD / SIMD128.",
    zh: "零依赖 Apache-2.0 YOLOX-Nano（0.91M 参数、113 层融合卷积：Focus 2×2 + 深度可分离 CSPDarknet + SPP + PAFPN + 三尺度解耦检测头 + 类别感知 NMS），浏览器纯本地运行。",
  },
  badges: ["WASM SIMD128", "0.90 MiB INT8", "80 COCO Classes", "Apache-2.0"],
  metrics: [
    { label: { en: "Weights (INT8)", zh: "模型权重" }, value: "0.90 MiB", accent: "metal" },
    { label: { en: "Parameters", zh: "参数规模" }, value: "0.91M", accent: "accent" },
    { label: { en: "Resolution", zh: "输入分辨率" }, value: "416×416", accent: "emerald" },
    { label: { en: "Categories", zh: "检测类别" }, value: "80 COCO" },
  ],
  architecture: {
    en: "Focus 2×2 + DW-CSPDarknet + SPP(5/9/13) + PAFPN + 3-Scale Decoupled Heads (113 Convs)",
    zh: "Focus 2×2 + 深度可分离 CSPDarknet + SPP(5/9/13) + PAFPN + 三尺度解耦头（113 层卷积）",
  },
  coreCrate: "yolox-nano-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "yolox-nano-web",
  wasmArtifacts: [
    {
      label: "yolox_nano_core_bg.wasm (simd128)",
      path: "./vendor/yolox_nano_core_bg.wasm",
      sizeHint: "SIMD128 baseline",
    },
    {
      label: "yolox_nano_core_relaxed_bg.wasm (relaxed-simd FMA)",
      path: "./vendor/yolox_nano_core_relaxed_bg.wasm",
      sizeHint: "Relaxed-SIMD FMA",
    },
  ],
  trainCommand:
    "bun models/yolox-nano/web/scripts/convert-onnx.ts yolox_nano.onnx studio/public/models/yolox_nano_i8.yolox i8",
  Component: lazyWorkspace(() => import("./YoloxNanoWorkspace"), "YoloxNanoWorkspace"),
};
