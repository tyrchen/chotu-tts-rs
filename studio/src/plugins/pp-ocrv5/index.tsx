import { ScanText } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const ppOcrv5Plugin: ZooModelPlugin = {
  id: "pp-ocrv5",
  category: "vision",
  icon: ScanText,
  name: { en: "PP-OCRv5 Mobile OCR", zh: "PP-OCRv5 端侧文字识别" },
  shortName: { en: "PP-OCRv5", zh: "PP-OCRv5 识别" },
  tagline: {
    en: "Pure-Rust WASM Bilingual (Chinese + English + Digits) End-to-End OCR (5.70 MiB INT8)",
    zh: "纯 Rust WASM 中英数字端侧端到端文字检测与识别（Det + Rec 仅 5.70 MiB INT8）",
  },
  description: {
    en: "Zero-dependency Apache-2.0 PP-OCRv5 Mobile (structurally re-parameterized PP-LCNetV3 + RSE-FPN + DBNet detector & PP-LCNetV3 + 2-layer SVTR Transformer + 18,385-char INT8 CTC recognizer) running 100% locally in WASM Relaxed-SIMD / SIMD128.",
    zh: "零依赖 Apache-2.0 PP-OCRv5 Mobile（重参数化 PP-LCNetV3 + RSE-FPN + DBNet 文本检测，与 PP-LCNetV3 + 双层 SVTR Transformer + 18,385 字符 INT8 CTC 识别），全链路纯浏览器本地运行。",
  },
  badges: ["WASM Relaxed-SIMD", "5.70 MiB INT8", "18,385 Chars", "Apache-2.0"],
  metrics: [
    { label: { en: "Weights (INT8)", zh: "模型权重" }, value: "5.70 MiB", accent: "metal" },
    { label: { en: "Vocabulary", zh: "支持字符" }, value: "18,385", accent: "accent" },
    { label: { en: "Rec Height", zh: "识别高度" }, value: "48 px", accent: "emerald" },
    { label: { en: "Languages", zh: "识别语种" }, value: "ZH / EN / 0-9" },
  ],
  architecture: {
    en: "PP-LCNetV3 (Rep-Fused) + RSE-FPN + DBHead + SVTR (2×8-Head MHA) + INT8 CTC",
    zh: "重参数化 PP-LCNetV3 + RSE-FPN + DBNet 检测头 + 双层 SVTR 注意力 + INT8 CTC",
  },
  coreCrate: "pp-ocrv5-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "pp-ocrv5-web",
  wasmArtifacts: [
    {
      label: "pp_ocrv5_core_bg.wasm (simd128)",
      path: "./vendor/pp_ocrv5_core_bg.wasm",
      sizeHint: "SIMD128 baseline",
    },
    {
      label: "pp_ocrv5_core_relaxed_bg.wasm (relaxed-simd FMA+SDOT)",
      path: "./vendor/pp_ocrv5_core_relaxed_bg.wasm",
      sizeHint: "Relaxed-SIMD FMA+SDOT",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/pp_ocrv5_mobile_i8.pocr -o studio/public/models/pp_ocrv5_mobile_i8.pocr",
  Component: lazyWorkspace(() => import("./PpOcrv5Workspace"), "PpOcrv5Workspace"),
};
