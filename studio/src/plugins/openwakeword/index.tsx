import { Ear } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const openWakeWordPlugin: ZooModelPlugin = {
  id: "openwakeword",
  category: "audio",
  icon: Ear,
  name: { en: "OpenWakeWord", zh: "OpenWakeWord 多唤醒词检测" },
  shortName: { en: "OpenWakeWord", zh: "OpenWakeWord 唤醒词" },
  tagline: {
    en: "82 KB WASM Multi-Wake-Word Streaming KWS (29× RT)",
    zh: "82 KB 纯 Rust WASM 多唤醒词流式检测（29× 实时）",
  },
  description: {
    en: "Zero-dependency pure-Rust wasm32+simd128 OpenWakeWord engine backed by tensa-cpu-kernels (32-band Mel + 20-layer Google Speech Embedding CNN + bundled hey_jarvis, alexa & hey_mycroft MLP heads) in a single 1.06 MiB INT8 checkpoint.",
    zh: "基于 tensa-cpu-kernels 编译的 82 KB 纯 Rust wasm32+simd128 专用流式唤醒词引擎（32 维 Mel + 20 层 Google Speech Embedding CNN + 内置 hey_jarvis / alexa / hey_mycroft 多唤醒词分类头），全部打包进单个 1.06 MiB INT8 权重文件，单帧 80ms 仅 2.8 ms。",
  },
  badges: ["82 KB WASM", "1.06 MiB INT8", "29× RT", "3 Wake Words"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "82 / 86 KB", accent: "accent" },
    { label: { en: "Bundled Weights", zh: "多词合一权重" }, value: "1.06 MiB", accent: "metal" },
    { label: { en: "Browser Speed", zh: "浏览器速度" }, value: "29× RT", accent: "emerald" },
    { label: { en: "Step Latency", zh: "80ms 帧延迟" }, value: "2.8 ms / 80ms" },
  ],
  architecture: {
    en: "512-pt STFT (32 Mel) + 20-Layer Conv2d Speech Embedding (96-d) + 3× MLP Heads w/ Verifier",
    zh: "512 点 STFT（32 维 Mel）+ 20 层 Conv2d 语音嵌入（96 维）+ 3 路唤醒词 MLP 分类头与二次校验器",
  },
  coreCrate: "openwakeword-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "openwakeword-web",
  wasmArtifacts: [
    {
      label: "openwakeword_core_bg.wasm (simd128)",
      path: "./vendor/openwakeword_core_bg.wasm",
      sizeHint: "~82 KB",
    },
    {
      label: "openwakeword_core_relaxed_bg.wasm (relaxed-simd)",
      path: "./vendor/openwakeword_core_relaxed_bg.wasm",
      sizeHint: "~86 KB",
    },
  ],
  trainCommand:
    "bun models/openwakeword/web/scripts/convert-onnx.ts <onnx_dir> studio/public/models/openwakeword_v01_i8.oww i8",
  Component: lazyWorkspace(() => import("./OpenWakeWordWorkspace"), "OpenWakeWordWorkspace"),
};
