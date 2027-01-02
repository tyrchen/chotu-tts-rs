import { Scissors } from "lucide-react";
import type { ZooModelPlugin } from "../types";
import { MobileSamWorkspace } from "./MobileSamWorkspace";

export const mobilesamPlugin: ZooModelPlugin = {
  id: "mobilesam",
  category: "vision",
  icon: Scissors,
  name: { en: "MobileSAM", zh: "MobileSAM 交互分割" },
  shortName: { en: "MobileSAM", zh: "交互分割 SAM" },
  tagline: {
    en: "Click-to-Segment Everything Locally in WASM (TinyViT-5M + Two-Way Transformer · 5.91 MiB Q4)",
    zh: "纯 Rust WASM 本地一点即抠（TinyViT-5M + 双向 Transformer · 5.91 MiB Q4）",
  },
  description: {
    en: "Zero-dependency 10.1M-parameter MobileSAM promptable segmentation engine running locally in WebAssembly Relaxed-SIMD: encode once in ~335 ms, then refine any object interactively with positive/negative clicks in ~17 ms.",
    zh: "基于 tensa-cpu-kernels 的 10.1M 参数 MobileSAM 交互式任意物体分割引擎：图像一次编码（约 335 ms）并缓存特征，后续正/负点击提示仅需约 17 ms 毫秒级实时出蒙版并导出透明 PNG。",
  },
  badges: ["TinyViT-5M", "5.91 MiB Q4", "16 ms Click", "Apache-2.0"],
  metrics: [
    { label: { en: "Parameters", zh: "模型参数" }, value: "10.1M", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "5.91 MiB", accent: "metal" },
    { label: { en: "Click Decode", zh: "点击解码" }, value: "~16 ms", accent: "emerald" },
    { label: { en: "Parity IoU", zh: "参考 IoU" }, value: "0.993" },
  ],
  architecture: {
    en: "TinyViT-5M (448×448 Zero-Pad Windowed Attention) + SAM Random-Fourier PromptEncoder + 2-Layer Two-Way Transformer MaskDecoder",
    zh: "TinyViT-5M（448×448 零填充窗口注意力）+ SAM 随机傅里叶提示编码器 + 2 层双向 Transformer 掩码解码器",
  },
  coreCrate: "mobilesam-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "mobilesam-web",
  wasmArtifacts: [
    {
      label: "mobilesam_core_bg.wasm (simd128)",
      path: "./vendor/mobilesam_core_bg.wasm",
      sizeHint: "161 KB (63.3 KB gz)",
    },
    {
      label: "mobilesam_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/mobilesam_core_relaxed_bg.wasm",
      sizeHint: "177 KB (69.8 KB gz)",
    },
  ],
  trainCommand:
    "uv run --with numpy --with safetensors models/mobilesam/tools/convert_mobilesam.py model.safetensors studio/public/models/mobilesam_q4.msam --input-size 448 --linear q4 --conv i8",
  Component: MobileSamWorkspace,
};
