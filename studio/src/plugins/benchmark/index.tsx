import { Gauge } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const benchmarkPlugin: ZooModelPlugin = {
  id: "benchmark",
  category: "bench",
  icon: Gauge,
  name: {
    en: "Browser Benchmark Suite",
    zh: "浏览器性能基准套件",
  },
  shortName: {
    en: "Benchmark Suite",
    zh: "性能基准套件",
  },
  tagline: {
    en: "One-Click Live In-Browser Benchmarks (WASM SIMD128 · Relaxed-SIMD · WebGPU)",
    zh: "一键浏览器本地实测基准（WASM SIMD128 · Relaxed-SIMD · WebGPU 对比）",
  },
  description: {
    en: "Live hardware capability probe and reproducible in-browser benchmark runner covering Audio (Silero VAD), Embeddings & Reranking (BGE-zh, MiniLM, Ettin-17M), Translation & Chat LLM (OPUS-MT, SmolLM2-135M via streaming chunked loader), and Vision CPU vs WebGPU (YuNet, MODNet, Real-ESRGAN) with one-click Markdown & JSON export.",
    zh: "实时硬件加速探针与可复现浏览器基准测试套件，覆盖音频（Silero VAD）、语义向量与精排（BGE-zh、MiniLM、Ettin-17M）、翻译与对话大模型（OPUS-MT、SmolLM2-135M 流式分片加载）以及视觉 CPU vs WebGPU（YuNet、MODNet、Real-ESRGAN），支持一键导出 Markdown 表格与 JSON 报告。",
  },
  badges: ["11 Live Benchmarks", "CPU vs WebGPU", "Markdown / JSON Export", "Zero Backend"],
  metrics: [
    { label: { en: "Model Families", zh: "覆盖模态" }, value: "4 Families", accent: "accent" },
    { label: { en: "Benchmarks", zh: "实测用例" }, value: "11 Targets", accent: "metal" },
    { label: { en: "GPU Compare", zh: "GPU 对比" }, value: "WASM vs WebGPU", accent: "emerald" },
    { label: { en: "Report Export", zh: "报告导出" }, value: "MD & JSON" },
  ],
  architecture: {
    en: "detectCapabilities() Probe -> Streaming WASM / WGSL WebGPU Runners -> Warmup + Timed Passes -> Markdown/JSON",
    zh: "detectCapabilities() 硬件探测 → 流式 WASM / WGSL WebGPU 执行器 → 预热与多轮计时 → Markdown/JSON 导出",
  },
  coreCrate: "tensa-zoo-rt",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "tensa-zoo-rt-web",
  wasmArtifacts: [
    {
      label: "tensa-zoo-rt-web (runtime + WebGPU)",
      path: "./studio/plugins/benchmark",
      sizeHint: "Lazy-loaded chunk",
    },
  ],
  trainCommand: "make build-all-wasm && make build-studio",
  Component: lazyWorkspace(() => import("./BenchmarkWorkspace"), "BenchmarkWorkspace"),
};
