import { Bot } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const voiceAgentPlugin: ZooModelPlugin = {
  id: "voice-agent",
  category: "audio",
  icon: Bot,
  name: {
    en: "On-Device Voice Agent",
    zh: "端侧全离线语音智能体",
  },
  shortName: {
    en: "Voice Agent",
    zh: "离线语音智能体",
  },
  tagline: {
    en: "7-Stage 100% Local Browser Voice Pipeline (Wake -> VAD -> Denoise -> Turn -> ASR -> LLM -> TTS)",
    zh: "7 级 100% 浏览器本地语音对话流水线（唤醒 → VAD → 降噪 → 话轮 → ASR → LLM → TTS）",
  },
  description: {
    en: "Flagship zero-cloud interactive voice agent chaining seven pure-Rust WebAssembly SIMD engines in one browser tab: OpenWakeWord, Silero VAD v5, GTCRN 104 KB denoiser, Smart Turn v3 endpointing, TinyASR, TinyStories-33M Q4 streaming LLM, and Chotu-TTS 909 KB bilingual speech synthesis (~50 MB full stack, <10 MB lite mode).",
    zh: "旗舰级零云端浏览器语音智能体，在单个标签页内串联 7 个纯 Rust WebAssembly SIMD 引擎：OpenWakeWord 唤醒词、Silero VAD v5 端点检测、GTCRN 104 KB 降噪、Smart Turn v3 语义话轮检测、TinyASR 语音识别、TinyStories-33M Q4 流式大模型与 Chotu-TTS 909 KB 神经语音合成（全栈约 50 MB，轻量模式 <10 MB）。",
  },
  badges: [
    "7 WASM Models",
    "Zero Cloud API",
    "~50 MB Full / <10 MB Lite",
    "100% Private",
  ],
  metrics: [
    {
      label: { en: "Pipeline Stages", zh: "端侧流水线" },
      value: "7 Rust WASM",
      accent: "accent",
    },
    {
      label: { en: "Total Footprint", zh: "全栈模型体积" },
      value: "~50 MB / <10 MB",
      accent: "metal",
    },
    {
      label: { en: "LLM + TTS Speed", zh: "生成与合成" },
      value: "40+ tok/s · 45× RT",
      accent: "emerald",
    },
    {
      label: { en: "Cloud Calls", zh: "云端请求" },
      value: "0 (100% Local)",
    },
  ],
  architecture: {
    en: "OpenWakeWord -> Silero VAD v5 -> GTCRN (104 KB) -> Smart Turn v3 (5.4 MB) -> TinyASR -> TinyStories-33M Q4 (38 MB) -> Chotu-TTS (909 KB)",
    zh: "OpenWakeWord → Silero VAD v5 → GTCRN (104 KB) → Smart Turn v3 (5.4 MB) → TinyASR → TinyStories-33M Q4 (38 MB) → Chotu-TTS (909 KB)",
  },
  coreCrate: "tensa-zoo-rt",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "tensa-zoo-studio",
  wasmArtifacts: [
    {
      label: "openwakeword_core_bg.wasm (Wake Word)",
      path: "./vendor/openwakeword_core_bg.wasm",
      sizeHint: "~48 KB",
    },
    {
      label: "silero_vad_core_bg.wasm (VAD v5)",
      path: "./vendor/silero_vad_core_bg.wasm",
      sizeHint: "~36 KB",
    },
    {
      label: "gtcrn_core_bg.wasm (104 KB Denoise)",
      path: "./vendor/gtcrn_core_bg.wasm",
      sizeHint: "~48 KB",
    },
    {
      label: "smart_turn_core_bg.wasm (Turn End)",
      path: "./vendor/smart_turn_core_bg.wasm",
      sizeHint: "~58 KB",
    },
    {
      label: "tinyasr_core_bg.wasm (ASR)",
      path: "./vendor/tinyasr_core_bg.wasm",
      sizeHint: "~340 KB",
    },
    {
      label: "tinystories_core_bg.wasm (33M Q4 LLM)",
      path: "./vendor/tinystories_core_bg.wasm",
      sizeHint: "~105 KB",
    },
    {
      label: "chotu_tts_core_bg.wasm (909 KB TTS)",
      path: "./vendor/chotu_tts_core_bg.wasm",
      sizeHint: "~64 KB",
    },
  ],
  trainCommand: "make build-all-wasm && make build-studio",
  Component: lazyWorkspace(() => import("./VoiceAgentWorkspace"), "VoiceAgentWorkspace"),
};
