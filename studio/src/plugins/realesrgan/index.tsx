import { Sparkles } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const realesrganPlugin: ZooModelPlugin = {
  id: "realesrgan",
  category: "vision",
  icon: Sparkles,
  name: { en: "Real-ESRGAN 4× Super-Res", zh: "Real-ESRGAN 4× 超分辨率" },
  shortName: { en: "Real-ESRGAN 4×", zh: "4× 超分辨率" },
  tagline: {
    en: "Pure-Rust WASM Winograd 4× Real-World Image Upscaler (1.23 MiB INT8 · 46 dB Parity)",
    zh: "纯 Rust WASM Winograd 4× 图像超分引擎（1.23 MiB INT8 · 46 dB 无损保真）",
  },
  description: {
    en: "Zero-dependency BSD-3-Clause Real-ESRGAN General x4v3 (1.21M-param SRVGGNetCompact: 34 3×3 Convs with automatic Winograd F(2×2, 3×3), 33 per-channel PReLUs, PixelShuffle 4×, 2-buffer ping-pong arena & tiled inference) running locally in WebAssembly.",
    zh: "零依赖 BSD-3-Clause Real-ESRGAN General x4v3（1.21M 参数 SRVGGNetCompact：34 层 3×3 卷积自动走 Winograd F(2×2, 3×3) 加速、33 层逐通道 PReLU、4× PixelShuffle、双缓冲乒乓零分配与分块推理），浏览器纯本地高清放大。",
  },
  badges: ["Winograd F(2×2)", "1.23 MiB INT8", "4× Upscale", "BSD-3-Clause"],
  metrics: [
    { label: { en: "Weights (INT8)", zh: "模型权重" }, value: "1.23 MiB", accent: "metal" },
    { label: { en: "Parameters", zh: "参数规模" }, value: "1.21M", accent: "accent" },
    { label: { en: "Upscale", zh: "放大倍率" }, value: "4× SR", accent: "emerald" },
    { label: { en: "Parity PSNR", zh: "量化保真" }, value: "46.0 dB" },
  ],
  architecture: {
    en: "SRVGGNetCompact (3→64 + 32×[Conv3×3 + PReLU] Winograd Ping-Pong + Conv64→48 + PixelShuffle 4× + Nearest Residual)",
    zh: "SRVGGNetCompact（3→64 + 32×[3×3 卷积 + PReLU] Winograd 乒乓双缓冲 + 64→48 + 4× 像素重排 + 最近邻残差）",
  },
  coreCrate: "realesrgan-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "realesrgan-web",
  wasmArtifacts: [
    {
      label: "realesrgan_core_bg.wasm (simd128)",
      path: "./vendor/realesrgan_core_bg.wasm",
      sizeHint: "70.0 KB (29.4 KB gz)",
    },
    {
      label: "realesrgan_core_relaxed_bg.wasm (relaxed-simd FMA)",
      path: "./vendor/realesrgan_core_relaxed_bg.wasm",
      sizeHint: "70.0 KB (29.4 KB gz)",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/realesrgan_general_x4v3_i8.esr -o studio/public/models/realesrgan_general_x4v3_i8.esr",
  Component: lazyWorkspace(() => import("./RealEsrganWorkspace"), "RealEsrganWorkspace"),
};
