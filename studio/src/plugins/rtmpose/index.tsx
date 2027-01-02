import { Activity } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { RtmPoseWorkspace } from "./RtmPoseWorkspace";

export const rtmposePlugin: ZooModelPlugin = {
  id: "rtmpose",
  category: "vision",
  icon: Activity,
  name: { en: "RTMPose-t Pose", zh: "RTMPose-t 人体姿态估计" },
  shortName: { en: "RTMPose-t", zh: "RTMPose 姿态" },
  tagline: {
    en: "Pure-Rust WASM 17-Keypoint COCO Human Pose & Joint Angle Tracker (3.33 MiB INT8)",
    zh: "纯 Rust WASM 17 关键点 COCO 实时人体姿态与关节角度分析（3.33 MiB INT8）",
  },
  description: {
    en: "Zero-dependency Apache-2.0 RTMPose-t (3.34M params: CSPNeXt-tiny + SPP(5/9/13) + ChannelAttention + GAU + SimCC 1D coordinate heads) running locally via WASM Relaxed-SIMD / SIMD128 with neon skeleton overlay and live elbow/knee biomechanics.",
    zh: "零依赖 Apache-2.0 RTMPose-t（3.34M 参数：CSPNeXt-tiny + SPP(5/9/13) + 通道注意力 + GAU + SimCC 一维坐标分类头），浏览器纯本地 WASM 实时运行，支持霓虹骨骼叠加与肘/膝关节角度解算。",
  },
  badges: ["WASM SIMD128", "3.33 MiB INT8", "17 COCO Keypoints", "Apache-2.0"],
  metrics: [
    { label: { en: "Weights (INT8)", zh: "模型权重" }, value: "3.33 MiB", accent: "metal" },
    { label: { en: "Parameters", zh: "参数规模" }, value: "3.34M", accent: "accent" },
    { label: { en: "Resolution", zh: "输入分辨率" }, value: "192×256", accent: "emerald" },
    { label: { en: "Landmarks", zh: "关键点数" }, value: "17 COCO" },
  ],
  architecture: {
    en: "CSPNeXt-tiny (384ch) + SPP(5/9/13) + ChannelAttention + GAU(256/128) + SimCC (384×512)",
    zh: "CSPNeXt-tiny (384ch) + SPP(5/9/13) + 通道注意力 + GAU(256/128) + SimCC 一维坐标头",
  },
  coreCrate: "rtmpose-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "rtmpose-web",
  wasmArtifacts: [
    {
      label: "rtmpose_core_bg.wasm (simd128)",
      path: "./vendor/rtmpose_core_bg.wasm",
      sizeHint: "SIMD128 baseline",
    },
    {
      label: "rtmpose_core_relaxed_bg.wasm (relaxed-simd FMA)",
      path: "./vendor/rtmpose_core_relaxed_bg.wasm",
      sizeHint: "Relaxed-SIMD FMA",
    },
  ],
  trainCommand:
    "uv run --with torch --with numpy --with pillow --with safetensors python3 models/rtmpose/tools/convert_rtmpose.py --input model.safetensors --output studio/public/models/rtmpose_t_i8.rpose --precision hybrid",
  Component: RtmPoseWorkspace,
};
