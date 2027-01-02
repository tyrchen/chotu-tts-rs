import { Bot } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const voiceAgentPlugin: ZooModelPlugin = {
  id: "voice-agent",
  category: "audio",
  icon: Bot,
  name: {
    en: "On-Device Voice Agent 2.0",
    zh: "端侧全离线语音智能体 2.0",
  },
  shortName: {
    en: "Voice Agent 2.0",
    zh: "离线语音智能体 2.0",
  },
  tagline: {
    en: "8-Stage Bilingual + Privacy Voice Pipeline (Wake -> VAD -> Denoise -> Turn -> TinyASR/Moonshine -> OpenMed-PII -> SmolLM2 -> TTS)",
    zh: "8 级中英双语隐私语音流水线（唤醒 → VAD → 降噪 → 话轮 → TinyASR/Moonshine → OpenMed-PII 脱敏 → SmolLM2 → TTS）",
  },
  description: {
    en: "Flagship zero-cloud interactive Voice Agent 2.0 chaining up to eight pure-Rust WebAssembly SIMD engines in one browser tab: OpenWakeWord, Silero VAD v5, GTCRN 104 KB denoiser, Smart Turn v3 endpointing, bilingual ASR switching (TinyASR-ZH + Moonshine-Tiny 27M EN at 28.5× RT), toggleable OpenMed-PII 33M local privacy guard (54 PII classes, zero PII leaves browser), SmolLM2-135M / TinyStories-33M Q4 streaming LLM, and Chotu-TTS 909 KB bilingual speech synthesis.",
    zh: "旗舰级零云端浏览器语音智能体 2.0，在单个标签页内串联多达 8 个纯 Rust WebAssembly SIMD 引擎：OpenWakeWord 唤醒词、Silero VAD v5 端点检测、GTCRN 104 KB 降噪、Smart Turn v3 语义话轮检测、双语语音识别热切（TinyASR 中文 + Moonshine-Tiny 27M 英文 28.5× RT）、可开关 OpenMed-PII 33M 本地隐私脱敏（54 类 PII 零出端）、SmolLM2-135M / TinyStories-33M Q4 流式大模型与 Chotu-TTS 909 KB 双语神经语音合成。",
  },
  badges: [
    "8 WASM Models",
    "Bilingual ASR",
    "OpenMed-PII Guard",
    "Zero Cloud API",
  ],
  metrics: [
    {
      label: { en: "Pipeline Stages", zh: "端侧流水线" },
      value: "8 Rust WASM",
      accent: "accent",
    },
    {
      label: { en: "Bilingual ASR", zh: "双语语音识别" },
      value: "TinyASR · Moonshine",
      accent: "metal",
    },
    {
      label: { en: "Privacy Guard", zh: "隐私脱敏守卫" },
      value: "OpenMed-PII · 54 cls",
      accent: "emerald",
    },
    {
      label: { en: "Cloud Calls", zh: "云端请求" },
      value: "0 (Zero PII Leaks)",
    },
  ],
  architecture: {
    en: "OpenWakeWord -> Silero VAD v5 -> GTCRN (104 KB) -> Smart Turn v3 (5.4 MB) -> TinyASR / Moonshine-Tiny 27M -> OpenMed-PII 33M -> SmolLM2-135M / TinyStories-33M Q4 -> Chotu-TTS (909 KB)",
    zh: "OpenWakeWord → Silero VAD v5 → GTCRN (104 KB) → Smart Turn v3 (5.4 MB) → TinyASR / Moonshine-Tiny 27M → OpenMed-PII 33M 脱敏 → SmolLM2-135M / TinyStories-33M Q4 → Chotu-TTS (909 KB)",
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
      label: "tinyasr_core_bg.wasm (ZH ASR)",
      path: "./vendor/tinyasr_core_bg.wasm",
      sizeHint: "~340 KB",
    },
    {
      label: "moonshine_tiny_core_bg.wasm (EN 27M ASR)",
      path: "./vendor/moonshine_tiny_core_bg.wasm",
      sizeHint: "~119 KB",
    },
    {
      label: "openmed_pii_core_bg.wasm (33M PII Guard)",
      path: "./vendor/openmed_pii_core_bg.wasm",
      sizeHint: "~135 KB",
    },
    {
      label: "smollm2_core_bg.wasm (135M Q4 LLM)",
      path: "./vendor/smollm2_core_bg.wasm",
      sizeHint: "~124 KB",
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
