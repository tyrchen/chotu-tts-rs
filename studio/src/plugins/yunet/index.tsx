import { ScanFace } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { YuNetWorkspace } from "./YuNetWorkspace";

export const yunetPlugin: ZooModelPlugin = {
  id: "yunet",
  category: "vision",
  icon: ScanFace,
  name: { en: "YuNet Face Detection", zh: "YuNet 人脸与关键点检测" },
  shortName: { en: "YuNet Face", zh: "YuNet 人脸" },
  tagline: {
    en: "Ultra-Tiny Pure-Rust WASM Real-Time Face Detector + 5 Landmarks (107 KiB FP16)",
    zh: "超轻量纯 Rust WASM 实时人脸检测 + 5 点关键点定位（仅 107 KiB FP16 权重）",
  },
  description: {
    en: "Zero-dependency MIT OpenCV YuNet (53K folded params, 53 Convs: depthwise-pointwise backbone + TFPN + 3-scale cls/obj/bbox/kps heads + Greedy NMS) running locally via WASM SIMD128 with one-click Privacy Auto-Blur.",
    zh: "零依赖 MIT OpenCV YuNet（53K 融合参数、53 层卷积：深度可分离主干 + TFPN + 三尺度分类/目标/框/5关键点检测头 + NMS），浏览器纯本地 SIMD128 毫秒级运行，支持一键人脸隐私自动打码。",
  },
  badges: ["WASM SIMD128", "107 KiB FP16", "5 Landmarks", "Privacy Blur", "MIT"],
  metrics: [
    { label: { en: "Weights (FP16)", zh: "模型权重" }, value: "107 KiB", accent: "metal" },
    { label: { en: "Parameters", zh: "参数规模" }, value: "53K", accent: "accent" },
    { label: { en: "Resolution", zh: "输入分辨率" }, value: "320×320", accent: "emerald" },
    { label: { en: "Outputs", zh: "检测输出" }, value: "Box + 5 KPS" },
  ],
  architecture: {
    en: "Stem 3×3 + 5-Stage DP Backbone + TFPN (2× Nearest + Add) + 3-Scale Decoupled Cls/Obj/BBox/KPS Heads (53 Convs)",
    zh: "3×3 Stem + 五阶段深度可分离主干 + TFPN 特征金字塔 + 三尺度解耦检测与 5 点关键点头（53 层卷积）",
  },
  coreCrate: "yunet-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "yunet-web",
  wasmArtifacts: [
    {
      label: "yunet_core_bg.wasm (simd128)",
      path: "./vendor/yunet_core_bg.wasm",
      sizeHint: "SIMD128 (~92 KiB raw / ~40 KiB gz)",
    },
  ],
  trainCommand:
    "uv run --with onnx --with numpy python3 models/yunet/tools/convert_yunet.py --onnx face_detection_yunet_2023mar.onnx --out studio/public/models/yunet_2023mar_fp16.ynet",
  Component: YuNetWorkspace,
};
