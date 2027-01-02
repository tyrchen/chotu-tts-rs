import { TrendingUp } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const chronosBoltPlugin: ZooModelPlugin = {
  id: "chronos-bolt",
  category: "nlp",
  icon: TrendingUp,
  name: { en: "Chronos-Bolt-Tiny", zh: "Chronos-Bolt-Tiny 时序预测" },
  shortName: { en: "Chronos-Bolt", zh: "Chronos 时序预测" },
  tagline: {
    en: "Zero-Shot Probabilistic Time-Series Forecasting (9 Quantiles × 64 Steps · 5.87 MiB Q4 · ~2.5 ms)",
    zh: "零样本概率时间序列预测（9 分位数 × 64 步预测 · 5.87 MiB Q4 · ~2.5 ms）",
  },
  description: {
    en: "Zero-dependency pure-Rust amazon/chronos-bolt-tiny (Apache-2.0, 8.65M params) T5 Encoder-Decoder built on tensa-cpu-kernels (InstanceNorm + 16-step patching + RMSNorm + T5 relative bias + Group-64 Q4 SDOT) outputting P10–P90 probabilistic horizons in ~2.5 ms.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust amazon/chronos-bolt-tiny（Apache-2.0，8.65M 参数）T5 编解码时序预测引擎（实例归一化 + 16 步 Patch + RMSNorm + T5 相对位置偏置 + Group-64 Q4 SDOT），仅 ~2.5 ms 输出 P10–P90 概率预测区间。",
  },
  badges: ["8.65M Params", "5.87 MiB Q4", "P10–P90 × 64", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "81.0 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "5.87 MiB", accent: "metal" },
    { label: { en: "Forecast Latency", zh: "预测耗时" }, value: "~2.5 ms", accent: "emerald" },
    { label: { en: "Horizon", zh: "预测步长" }, value: "64 × 9Q" },
  ],
  architecture: {
    en: "T5 Encoder-Decoder (4L Enc + 4L Dec, 256d, 4H, 1024 FFN, Patch-16 + REG token) -> 9 Quantiles × 64 Steps (8.65M)",
    zh: "T5 编解码器（4 层编码 + 4 层解码、256 维、4 头、1024 FFN、16 步 Patch + REG Token）→ 9 分位数 × 64 步（8.65M）",
  },
  coreCrate: "chronos-bolt-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "chronos-bolt-web",
  wasmArtifacts: [
    {
      label: "chronos_bolt_core_bg.wasm (simd128)",
      path: "./vendor/chronos_bolt_core_bg.wasm",
      sizeHint: "81.0 KB (32.1 KB gz)",
    },
    {
      label: "chronos_bolt_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/chronos_bolt_core_relaxed_bg.wasm",
      sizeHint: "93.3 KB (36.9 KB gz)",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/chronos_bolt_tiny_q4.cbolt -o studio/public/models/chronos_bolt_tiny_q4.cbolt",
  Component: lazyWorkspace(() => import("./ChronosBoltWorkspace"), "ChronosBoltWorkspace"),
};
