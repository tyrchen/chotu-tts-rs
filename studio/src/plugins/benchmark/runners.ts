/**
 * Live in-browser benchmark runners for representative Tensa-Zoo model families:
 * Audio (Silero VAD), Text/Embedding (BGE-zh, MiniLM-Reranker, Ettin-17M),
 * Translation/LLM (OPUS-MT, SmolLM2-135M CPU/WebGPU), and Vision (YuNet, MODNet CPU/WebGPU,
 * Real-ESRGAN CPU/WebGPU, Depth Anything V2 WebGPU, TinyCLIP CPU/WebGPU).
 */

import {
  WebGpuDepthAnythingEngine,
  WebGpuModnetEngine,
  WebGpuRealEsrganEngine,
  WebGpuSmolLm2Engine,
  WebGpuTinyClipVisionEngine,
  formatFetchProgress,
  loadChunkedWasmModel,
  type ChunkedWasmLoaderConstructor,
  type RuntimeCapabilities,
} from "../../../../crates/tensa-zoo-rt/web/index";
import type { LocalizedText } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import { formatCapabilitiesTier, loadWasmModule } from "../../lib/useWasmEngine";

export type BenchmarkFamily = "audio" | "text" | "llm" | "vision";

export interface BenchmarkRunMetrics {
  readonly acceleratorTier: string;
  readonly loadMs: number;
  readonly warmupMs: number;
  readonly measuredMs: number;
  readonly iterations: number;
  readonly throughputValue: number;
  readonly throughputUnit: string;
  readonly detail: string;
  readonly skippedReason?: string;
}

export interface BenchmarkRunContext {
  readonly onStatus: (status: string) => void;
  readonly signal: AbortSignal;
}

export interface BenchmarkCase {
  readonly id: string;
  readonly name: string;
  readonly family: BenchmarkFamily;
  readonly weightLabel: string;
  readonly defaultSelected: boolean;
  readonly requiresWebGpu?: boolean;
  readonly taskDescription: LocalizedText;
  readonly run: (ctx: BenchmarkRunContext) => Promise<BenchmarkRunMetrics>;
}

export interface BenchmarkRowResult {
  readonly id: string;
  readonly name: string;
  readonly family: BenchmarkFamily;
  readonly status: "idle" | "running" | "done" | "skipped" | "error";
  readonly statusDetail?: string;
  readonly metrics?: BenchmarkRunMetrics;
  readonly error?: string;
}

function makeSyntheticSpeechPcm(seconds: number, sampleRate = 16_000): Float32Array {
  const n = Math.floor(seconds * sampleRate);
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const env = t > 0.25 && t < seconds - 0.25 ? 0.55 : 0.03;
    pcm[i] =
      env *
      (0.55 * Math.sin(2 * Math.PI * 195 * t) +
        0.3 * Math.sin(2 * Math.PI * 410 * t) +
        0.15 * Math.sin(2 * Math.PI * 820 * t));
  }
  return pcm;
}

function makeSyntheticRgba(width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const dx = (x - width * 0.5) / (width * 0.28);
      const dy = (y - height * 0.42) / (height * 0.34);
      const inSubject = dx * dx + dy * dy < 1;
      out[idx] = inSubject ? Math.min(255, 175 + ((x + y) & 0x3f)) : (x * 255) / width;
      out[idx + 1] = inSubject ? Math.min(255, 130 + ((x * 2) & 0x3f)) : (y * 255) / height;
      out[idx + 2] = inSubject ? Math.min(255, 115 + ((y * 2) & 0x3f)) : 96;
      out[idx + 3] = 255;
    }
  }
  return out;
}

async function yieldFrame(): Promise<void> {
  await new Promise<void>((resolve) => setTimeout(resolve, 0));
}

interface WasmSileroVadMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmSileroVad: {
    new (bytes: Uint8Array): {
      reset(): void;
      process_buffer(pcm: Float32Array): Float32Array;
      free(): void;
    };
    capabilities_json(): string;
  };
}

interface WasmBgeMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmBgeZh: {
    new (bytes: Uint8Array): {
      embed(text: string, maxLen: number): Float32Array;
      free(): void;
    };
    capabilities_json(): string;
  };
}

interface WasmMiniLmMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmMiniLmReranker: {
    new (bytes: Uint8Array): {
      score(query: string, doc: string, maxLen: number): number;
      free(): void;
    };
    capabilities_json(): string;
  };
}

interface WasmEttinMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmEttin: {
    new (bytes: Uint8Array): {
      embed(text: string, maxLen: number): Float32Array;
      free(): void;
    };
    capabilities_json(): string;
  };
}

interface WasmOpusMtHandle {
  translate_with_stats(text: string, maxNewTokens: number, numBeams: number): string;
  free(): void;
}

interface WasmOpusMtMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpusMt: {
    new (bytes: Uint8Array): WasmOpusMtHandle;
    capabilities_json(): string;
  };
  WasmOpusMtLoader?: ChunkedWasmLoaderConstructor<WasmOpusMtHandle>;
}

interface WasmSmolLm2Handle {
  readonly eos_token_id: number;
  reset(): void;
  chat_start(system: string, user: string): Uint32Array;
  generate_next_token(temp: number, topK: number, topP: number, u01: number): number;
  free(): void;
}

interface WasmSmolLm2Mod {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmolLm2: {
    new (bytes: Uint8Array): WasmSmolLm2Handle;
    capabilities_json(): string;
  };
  WasmSmolLm2Loader?: ChunkedWasmLoaderConstructor<WasmSmolLm2Handle>;
}

interface WasmYuNetMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmYuNet: {
    new (bytes: Uint8Array): {
      detect_rgba(
        rgba: Uint8Array,
        w: number,
        h: number,
        scoreThresh: number,
        nmsThresh: number,
      ): string;
      free(): void;
    };
    capabilities_json(): string;
  };
}

interface WasmModnetMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmModnet: {
    new (bytes: Uint8Array): {
      predict_rgba(rgba: Uint8Array, w: number, h: number): Float32Array;
      free(): void;
    };
    capabilities_json(): string;
  };
}

interface WasmRealEsrganMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmRealEsrgan: {
    new (bytes: Uint8Array): {
      upscale_rgba(rgba: Uint8Array, w: number, h: number): Uint8Array;
      free(): void;
    };
    capabilities_json(): string;
  };
}

interface WasmTinyClipMod {
  default: (input?: unknown) => Promise<unknown>;
  WasmTinyClip: {
    new (bytes: Uint8Array): {
      encode_image_rgba(rgba: Uint8Array, w: number, h: number): Float32Array;
      free(): void;
    };
    capabilities_json(): string;
  };
}

export const BENCHMARK_CASES: readonly BenchmarkCase[] = [
  {
    id: "silero-vad",
    name: "Silero VAD v5 (FP16)",
    family: "audio",
    weightLabel: "606 KiB",
    defaultSelected: true,
    taskDescription: {
      en: "2.0s 16 kHz audio (62 × 512 frames) · 5 measured passes",
      zh: "2.0 秒 16 kHz 音频（62 帧）· 5 轮实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 606 KiB .svad...");
      const mod = await loadWasmModule<WasmSileroVadMod>(
        "silero_vad_core.js",
        "silero_vad_core_bg.wasm",
      );
      const { bytes } = await loadStudioModelBytes("./models/silero_vad_v5_fp16.svad", {
        label: "Silero VAD",
        signal,
        onStatus,
      });
      const engine = new mod.WasmSileroVad(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmSileroVad.capabilities_json());

      try {
        const audioSec = 2.0;
        const pcm = makeSyntheticSpeechPcm(audioSec);
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.reset();
        engine.process_buffer(pcm);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking (${iterations}×)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.reset();
          engine.process_buffer(pcm);
        }
        const totalMs = performance.now() - tRun0;
        const measuredMs = totalMs / iterations;
        const rtf = (audioSec * 1000) / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: rtf,
          throughputUnit: "× RT",
          detail: "2.0s @ 16 kHz (62 frames)",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "bge-zh",
    name: "BGE-small-zh v1.5 (Q4)",
    family: "text",
    weightLabel: "12.6 MiB",
    defaultSelected: true,
    taskDescription: {
      en: "512-d bilingual semantic embedding · 5 measured queries",
      zh: "512 维中英语义向量 · 5 轮实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 12.6 MiB .bge...");
      const mod = await loadWasmModule<WasmBgeMod>(
        "bge_zh_core.js",
        "bge_zh_core_bg.wasm",
        "bge_zh_core_relaxed_bg.wasm",
      );
      const { bytes } = await loadStudioModelBytes("./models/bge_small_zh_v15_q4.bge", {
        label: "BGE-small-zh Q4",
        signal,
        onStatus,
      });
      const engine = new mod.WasmBgeZh(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmBgeZh.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD (SDOT)",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const sample = "tensa-zoo 使用纯 Rust WebAssembly SIMD128 在浏览器本地离线运行超轻量模型。";
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.embed(sample, 128);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking (${iterations}×)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.embed(sample, 128);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const qps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: qps,
          throughputUnit: "q/s",
          detail: "512-d L2 · max_len=128",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "minilm-reranker",
    name: "MiniLM-L6 Reranker (Q4)",
    family: "text",
    weightLabel: "12.3 MiB",
    defaultSelected: true,
    taskDescription: {
      en: "Cross-encoder query-passage scoring · 5 measured pairs",
      zh: "Cross-Encoder 问句-段落精排 · 5 轮实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 12.3 MiB .rerank...");
      const mod = await loadWasmModule<WasmMiniLmMod>(
        "minilm_reranker_core.js",
        "minilm_reranker_core_bg.wasm",
        "minilm_reranker_core_relaxed_bg.wasm",
      );
      const { bytes } = await loadStudioModelBytes("./models/minilm_l6_reranker_q4.rerank", {
        label: "MiniLM-L6 Q4",
        signal,
        onStatus,
      });
      const engine = new mod.WasmMiniLmReranker(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmMiniLmReranker.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD (SDOT)",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const query = "How does WebAssembly SIMD accelerate browser AI inference?";
        const doc =
          "WebAssembly SIMD128 and Relaxed-SIMD vectorize 4-wide float32 and 16-wide int8 dot products directly in the browser without plugins.";
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.score(query, doc, 256);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking (${iterations}×)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.score(query, doc, 256);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const pairsPerSec = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: pairsPerSec,
          throughputUnit: "pairs/s",
          detail: "6L BERT · max_len=256",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "ettin-17m",
    name: "Ettin-17M ModernBERT (Q4)",
    family: "text",
    weightLabel: "11.5 MiB",
    defaultSelected: true,
    taskDescription: {
      en: "ModernBERT sentence embedding · 5 measured queries",
      zh: "ModernBERT 句向量编码 · 5 轮实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 11.5 MiB .ettin...");
      const mod = await loadWasmModule<WasmEttinMod>(
        "ettin_core.js",
        "ettin_core_bg.wasm",
        "ettin_core_relaxed_bg.wasm",
      );
      const { bytes } = await loadStudioModelBytes("./models/ettin_encoder_17m_q4.ettin", {
        label: "Ettin-17M Q4",
        signal,
        onStatus,
      });
      const engine = new mod.WasmEttin(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmEttin.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD (SDOT)",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const text = "Rust compiles to compact WebAssembly binaries for fast local browser inference.";
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.embed(text, 128);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking (${iterations}×)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.embed(text, 128);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const qps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: qps,
          throughputUnit: "q/s",
          detail: "ModernBERT · max_len=128",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "opus-mt",
    name: "OPUS-MT EN→ZH (Q4)",
    family: "llm",
    weightLabel: "41.4 MiB",
    defaultSelected: false,
    taskDescription: {
      en: "6+6 MarianMT greedy translation · streamed WASM load · 2 passes",
      zh: "6+6 MarianMT 贪心翻译 · 流式分片加载 · 2 轮实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + streaming 41.4 MiB .omt...");
      const mod = await loadWasmModule<WasmOpusMtMod>(
        "opus_mt_core.js",
        "opus_mt_core_bg.wasm",
        "opus_mt_core_relaxed_bg.wasm",
      );

      let engine: WasmOpusMtHandle;
      if (typeof mod.WasmOpusMtLoader === "function") {
        const LoaderCtor = mod.WasmOpusMtLoader;
        const loaded = await loadChunkedWasmModel<WasmOpusMtHandle>({
          modelUrl: "./models/opus_mt_en_zh_q4.omt",
          fetchOptions: { signal },
          onProgress: (p) => onStatus(`Streaming OPUS-MT · ${formatFetchProgress(p)}`),
          createLoader: (total) => new LoaderCtor(total),
        });
        engine = loaded.handle;
      } else {
        const { bytes } = await loadStudioModelBytes("./models/opus_mt_en_zh_q4.omt", {
          label: "OPUS-MT Q4",
          signal,
          onStatus,
        });
        engine = new mod.WasmOpusMt(bytes);
      }

      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmOpusMt.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD (SDOT)",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const sentence =
          "Open-source Rust and WebAssembly enable fast private AI directly in your browser.";
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.translate_with_stats(sentence, 64, 1);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 2;
        let totalTokens = 0;
        onStatus(`Benchmarking (${iterations}×)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          const parsed = JSON.parse(engine.translate_with_stats(sentence, 64, 1)) as {
            targetTokens: number;
          };
          totalTokens += parsed.targetTokens;
        }
        const totalMs = performance.now() - tRun0;
        const measuredMs = totalMs / iterations;
        const tokPerSec = (totalTokens * 1000) / Math.max(0.01, totalMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: tokPerSec,
          throughputUnit: "tok/s",
          detail: `${Math.round(totalTokens / iterations)} target tok · greedy`,
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "smollm2-135m",
    name: "SmolLM2-135M-Instruct (Q4)",
    family: "llm",
    weightLabel: "69.3 MiB",
    defaultSelected: false,
    taskDescription: {
      en: "30L Llama GQA ChatML prefill + 24-token decode · streamed load",
      zh: "30 层 Llama GQA 预填充 + 24 Token 解码 · 流式分片加载",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + streaming 69.3 MiB .sllm...");
      const mod = await loadWasmModule<WasmSmolLm2Mod>(
        "smollm2_core.js",
        "smollm2_core_bg.wasm",
        "smollm2_core_relaxed_bg.wasm",
      );

      let engine: WasmSmolLm2Handle;
      if (typeof mod.WasmSmolLm2Loader === "function") {
        const LoaderCtor = mod.WasmSmolLm2Loader;
        const loaded = await loadChunkedWasmModel<WasmSmolLm2Handle>({
          modelUrl: "./models/smollm2_135m_instruct_q4.sllm",
          fetchOptions: { signal },
          onProgress: (p) => onStatus(`Streaming SmolLM2 · ${formatFetchProgress(p)}`),
          createLoader: (total) => new LoaderCtor(total),
        });
        engine = loaded.handle;
      } else {
        const { bytes } = await loadStudioModelBytes("./models/smollm2_135m_instruct_q4.sllm", {
          label: "SmolLM2-135M Q4",
          signal,
          onStatus,
        });
        engine = new mod.WasmSmolLm2(bytes);
      }

      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmSmolLm2.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD (SDOT)",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const system = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
        const prompt = "Explain what Rust is in one sentence.";
        onStatus("Warming up (4 tokens)...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.chat_start(system, "Hi");
        for (let i = 0; i < 4; i++) {
          const tok = engine.generate_next_token(0, 1, 1, 0.5);
          if (tok === engine.eos_token_id || tok === 0) break;
        }
        const warmupMs = performance.now() - tWarm0;

        onStatus("Benchmarking prefill + 24 decode tokens...");
        await yieldFrame();
        const tPrefill0 = performance.now();
        engine.chat_start(system, prompt);
        const prefillMs = performance.now() - tPrefill0;

        const targetTokens = 24;
        let generated = 0;
        const tDecode0 = performance.now();
        for (let i = 0; i < targetTokens; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          const tok = engine.generate_next_token(0, 1, 1, 0.5);
          if (tok === engine.eos_token_id || tok === 0) break;
          generated++;
        }
        const decodeMs = performance.now() - tDecode0;
        const tokPerSec = (generated * 1000) / Math.max(0.01, decodeMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs: decodeMs / Math.max(1, generated),
          iterations: generated,
          throughputValue: tokPerSec,
          throughputUnit: "tok/s",
          detail: `prefill ${prefillMs.toFixed(0)} ms · ${generated} tok decode`,
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "smollm2-135m-webgpu",
    name: "SmolLM2-135M (WebGPU)",
    family: "llm",
    weightLabel: "69.3 MiB",
    defaultSelected: false,
    requiresWebGpu: true,
    taskDescription: {
      en: "30L Llama GQA single-submit GPU decode + GPU KV-cache · 32 tokens",
      zh: "30 层 Llama GQA 单提交 WebGPU 解码 + GPU KV-Cache · 32 Token",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading 69.3 MiB .sllm + uploading Q4 weights to WebGPU...");
      const { bytes } = await loadStudioModelBytes("./models/smollm2_135m_instruct_q4.sllm", {
        label: "SmolLM2-135M Q4",
        signal,
        onStatus,
      });
      const gpu = await WebGpuSmolLm2Engine.create(bytes);
      const loadMs = performance.now() - tLoad0;
      if (!gpu) {
        return {
          acceleratorTier: "WebGPU Unavailable",
          loadMs,
          warmupMs: 0,
          measuredMs: 0,
          iterations: 0,
          throughputValue: 0,
          throughputUnit: "tok/s",
          detail: "30L Llama GQA · Q4 Group-64",
          skippedReason: "WebGPU adapter unavailable in this browser",
        };
      }

      try {
        const system = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
        const prompt = "Explain what Rust is in one sentence.";
        onStatus("Warming up GPU decode pipelines (4 tokens)...");
        await yieldFrame();
        const tWarm0 = performance.now();
        await gpu.chatStart(system, "Hi");
        for (let i = 0; i < 4; i++) {
          const tok = await gpu.generateNextToken(0, 1, 1, 0.5);
          if (tok === gpu.eosTokenId || tok === 0) break;
        }
        const warmupMs = performance.now() - tWarm0;

        onStatus("Benchmarking WebGPU prefill + 32 decode tokens...");
        await yieldFrame();
        const tPrefill0 = performance.now();
        await gpu.chatStart(system, prompt);
        const prefillMs = performance.now() - tPrefill0;

        const targetTokens = 32;
        let generated = 0;
        const tDecode0 = performance.now();
        for (let i = 0; i < targetTokens; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          const tok = await gpu.generateNextToken(0, 1, 1, 0.5);
          if (tok === gpu.eosTokenId || tok === 0) break;
          generated++;
        }
        const decodeMs = performance.now() - tDecode0;
        const tokPerSec = (generated * 1000) / Math.max(0.01, decodeMs);

        return {
          acceleratorTier: "WebGPU Compute (WGSL Q4)",
          loadMs,
          warmupMs,
          measuredMs: decodeMs / Math.max(1, generated),
          iterations: generated,
          throughputValue: tokPerSec,
          throughputUnit: "tok/s",
          detail: `prefill ${prefillMs.toFixed(0)} ms · ${generated} tok single-submit`,
        };
      } finally {
        gpu.dispose();
      }
    },
  },
  {
    id: "yunet",
    name: "YuNet Face Detection (FP16)",
    family: "vision",
    weightLabel: "107 KiB",
    defaultSelected: true,
    taskDescription: {
      en: "320×320 RGBA face + 5-landmark detection · 5 measured frames",
      zh: "320×320 人脸与 5 点关键点检测 · 5 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 107 KiB .ynet...");
      const mod = await loadWasmModule<WasmYuNetMod>("yunet_core.js", "yunet_core_bg.wasm");
      const { bytes } = await loadStudioModelBytes("./models/yunet_2023mar_fp16.ynet", {
        label: "YuNet FP16",
        signal,
        onStatus,
      });
      const engine = new mod.WasmYuNet(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmYuNet.capabilities_json());

      try {
        const rgba = makeSyntheticRgba(320, 320);
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.detect_rgba(rgba, 320, 320, 0.6, 0.3);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.detect_rgba(rgba, 320, 320, 0.6, 0.3);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "320×320 RGBA",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "modnet-cpu",
    name: "MODNet Matting (CPU WASM)",
    family: "vision",
    weightLabel: "6.25 MiB",
    defaultSelected: true,
    taskDescription: {
      en: "256×256 portrait alpha matting on WASM SIMD · 3 frames",
      zh: "256×256 人像抠图（WASM CPU）· 3 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 6.25 MiB .mnet...");
      const mod = await loadWasmModule<WasmModnetMod>(
        "modnet_core.js",
        "modnet_core_bg.wasm",
        "modnet_core_relaxed_bg.wasm",
      );
      const { bytes } = await loadStudioModelBytes("./models/modnet_i8.mnet", {
        label: "MODNet INT8",
        signal,
        onStatus,
      });
      const engine = new mod.WasmModnet(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmModnet.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD (Winograd)",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const rgba = makeSyntheticRgba(256, 256);
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.predict_rgba(rgba, 256, 256);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 3;
        onStatus(`Benchmarking (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.predict_rgba(rgba, 256, 256);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "256×256 RGBA · CPU baseline",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "modnet-webgpu",
    name: "MODNet Matting (WebGPU)",
    family: "vision",
    weightLabel: "6.25 MiB",
    defaultSelected: true,
    requiresWebGpu: true,
    taskDescription: {
      en: "256×256 portrait alpha matting on 6 WGSL compute shaders · 5 frames",
      zh: "256×256 人像抠图（WebGPU WGSL）· 5 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading 6.25 MiB .mnet + WebGPU shaders...");
      const { bytes } = await loadStudioModelBytes("./models/modnet_i8.mnet", {
        label: "MODNet INT8",
        signal,
        onStatus,
      });
      const gpu = await WebGpuModnetEngine.create(bytes);
      const loadMs = performance.now() - tLoad0;
      if (!gpu) {
        return {
          acceleratorTier: "WebGPU Unavailable",
          loadMs,
          warmupMs: 0,
          measuredMs: 0,
          iterations: 0,
          throughputValue: 0,
          throughputUnit: "FPS",
          detail: "256×256 RGBA",
          skippedReason: "WebGPU adapter unavailable in this browser",
        };
      }

      try {
        const rgba = makeSyntheticRgba(256, 256);
        onStatus("Warming up GPU pipelines...");
        await yieldFrame();
        const tWarm0 = performance.now();
        await gpu.predictRgba(rgba, 256, 256);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking WebGPU (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          await gpu.predictRgba(rgba, 256, 256);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: "WebGPU Compute (WGSL)",
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "256×256 RGBA · 6 WGSL kernels",
        };
      } finally {
        gpu.dispose();
      }
    },
  },
  {
    id: "realesrgan-cpu",
    name: "Real-ESRGAN 4× (CPU WASM)",
    family: "vision",
    weightLabel: "1.3 MiB",
    defaultSelected: true,
    taskDescription: {
      en: "64×64 → 256×256 4× super-resolution on WASM SIMD · 2 frames",
      zh: "64×64 → 256×256 4 倍超分（WASM CPU）· 2 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 1.3 MiB .esr...");
      const mod = await loadWasmModule<WasmRealEsrganMod>(
        "realesrgan_core.js",
        "realesrgan_core_bg.wasm",
        "realesrgan_core_relaxed_bg.wasm",
      );
      const { bytes } = await loadStudioModelBytes("./models/realesrgan_general_x4v3_i8.esr", {
        label: "Real-ESRGAN INT8",
        signal,
        onStatus,
      });
      const engine = new mod.WasmRealEsrgan(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmRealEsrgan.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const rgba = makeSyntheticRgba(64, 64);
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.upscale_rgba(rgba, 64, 64);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 2;
        onStatus(`Benchmarking (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.upscale_rgba(rgba, 64, 64);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "64×64 → 256×256 · CPU baseline",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "realesrgan-webgpu",
    name: "Real-ESRGAN 4× (WebGPU)",
    family: "vision",
    weightLabel: "1.3 MiB",
    defaultSelected: true,
    requiresWebGpu: true,
    taskDescription: {
      en: "64×64 → 256×256 4× super-resolution on WebGPU Compute · 5 frames",
      zh: "64×64 → 256×256 4 倍超分（WebGPU）· 5 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading 1.3 MiB .esr + WebGPU shaders...");
      const { bytes } = await loadStudioModelBytes("./models/realesrgan_general_x4v3_i8.esr", {
        label: "Real-ESRGAN INT8",
        signal,
        onStatus,
      });
      const gpu = await WebGpuRealEsrganEngine.create(bytes);
      const loadMs = performance.now() - tLoad0;
      if (!gpu) {
        return {
          acceleratorTier: "WebGPU Unavailable",
          loadMs,
          warmupMs: 0,
          measuredMs: 0,
          iterations: 0,
          throughputValue: 0,
          throughputUnit: "FPS",
          detail: "64×64 → 256×256",
          skippedReason: "WebGPU adapter unavailable in this browser",
        };
      }

      try {
        const rgba = makeSyntheticRgba(64, 64);
        onStatus("Warming up GPU pipelines...");
        await yieldFrame();
        const tWarm0 = performance.now();
        await gpu.upscaleRgba(rgba, 64, 64);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking WebGPU (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          await gpu.upscaleRgba(rgba, 64, 64);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: "WebGPU Compute (WGSL)",
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "64×64 → 256×256 · single submit",
        };
      } finally {
        gpu.dispose();
      }
    },
  },
  {
    id: "depth-anything-webgpu",
    name: "Depth Anything V2 (WebGPU)",
    family: "vision",
    weightLabel: "14.6 MiB",
    defaultSelected: true,
    requiresWebGpu: true,
    taskDescription: {
      en: "224×224 DINOv2 ViT-Small + DPT depth on WebGPU Q4/INT8 · 3 frames",
      zh: "224×224 DINOv2 ViT-Small + DPT 深度估计（WebGPU）· 3 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading 14.6 MiB .dpt + WebGPU ViT/DPT shaders...");
      const { bytes } = await loadStudioModelBytes("./models/depth_anything_v2_small_q4.dpt", {
        label: "Depth Anything V2 Q4",
        signal,
        onStatus,
      });
      const gpu = await WebGpuDepthAnythingEngine.create(bytes);
      const loadMs = performance.now() - tLoad0;
      if (!gpu) {
        return {
          acceleratorTier: "WebGPU Unavailable",
          loadMs,
          warmupMs: 0,
          measuredMs: 0,
          iterations: 0,
          throughputValue: 0,
          throughputUnit: "FPS",
          detail: "224×224 DINOv2 + DPT",
          skippedReason: "WebGPU adapter unavailable in this browser",
        };
      }

      try {
        const rgba = makeSyntheticRgba(224, 224);
        onStatus("Warming up GPU pipelines...");
        await yieldFrame();
        const tWarm0 = performance.now();
        await gpu.predictRgba(rgba, 224, 224);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 3;
        onStatus(`Benchmarking WebGPU (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          await gpu.predictRgba(rgba, 224, 224);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: "WebGPU Compute (WGSL Q4)",
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "224×224 ViT-S + DPT · single submit",
        };
      } finally {
        gpu.dispose();
      }
    },
  },
  {
    id: "tinyclip-image-cpu",
    name: "TinyCLIP Image (CPU WASM)",
    family: "vision",
    weightLabel: "16.0 MiB",
    defaultSelected: true,
    taskDescription: {
      en: "224×224 ViT-8M-16 image embedding on WASM SIMD · 3 frames",
      zh: "224×224 ViT-8M-16 图像向量编码（WASM CPU）· 3 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading WASM + 16.0 MiB .tclip...");
      const mod = await loadWasmModule<WasmTinyClipMod>(
        "tinyclip_core.js",
        "tinyclip_core_bg.wasm",
        "tinyclip_core_relaxed_bg.wasm",
      );
      const { bytes } = await loadStudioModelBytes("./models/tinyclip_vit8m_q4.tclip", {
        label: "TinyCLIP ViT-8M Q4",
        signal,
        onStatus,
      });
      const engine = new mod.WasmTinyClip(bytes);
      const loadMs = performance.now() - tLoad0;
      const { backendLabel } = formatCapabilitiesTier(mod.WasmTinyClip.capabilities_json(), {
        relaxed: "WASM Relaxed-SIMD (SDOT)",
        simd: "WASM SIMD128",
        scalar: "WASM Scalar",
      });

      try {
        const rgba = makeSyntheticRgba(224, 224);
        onStatus("Warming up...");
        await yieldFrame();
        const tWarm0 = performance.now();
        engine.encode_image_rgba(rgba, 224, 224);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 3;
        onStatus(`Benchmarking (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          engine.encode_image_rgba(rgba, 224, 224);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: backendLabel,
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "224×224 → 512-d L2 · CPU baseline",
        };
      } finally {
        engine.free();
      }
    },
  },
  {
    id: "tinyclip-image-webgpu",
    name: "TinyCLIP Image (WebGPU)",
    family: "vision",
    weightLabel: "16.0 MiB",
    defaultSelected: true,
    requiresWebGpu: true,
    taskDescription: {
      en: "224×224 ViT-8M-16 image embedding on WebGPU Compute · 5 frames",
      zh: "224×224 ViT-8M-16 图像向量编码（WebGPU）· 5 帧实测",
    },
    run: async ({ onStatus, signal }) => {
      const tLoad0 = performance.now();
      onStatus("Loading 16.0 MiB .tclip + WebGPU ViT shaders...");
      const { bytes } = await loadStudioModelBytes("./models/tinyclip_vit8m_q4.tclip", {
        label: "TinyCLIP ViT-8M Q4",
        signal,
        onStatus,
      });
      const gpu = await WebGpuTinyClipVisionEngine.create(bytes);
      const loadMs = performance.now() - tLoad0;
      if (!gpu) {
        return {
          acceleratorTier: "WebGPU Unavailable",
          loadMs,
          warmupMs: 0,
          measuredMs: 0,
          iterations: 0,
          throughputValue: 0,
          throughputUnit: "FPS",
          detail: "224×224 → 512-d L2",
          skippedReason: "WebGPU adapter unavailable in this browser",
        };
      }

      try {
        const rgba = makeSyntheticRgba(224, 224);
        onStatus("Warming up GPU pipelines...");
        await yieldFrame();
        const tWarm0 = performance.now();
        await gpu.encodeImageRgba(rgba, 224, 224);
        const warmupMs = performance.now() - tWarm0;

        const iterations = 5;
        onStatus(`Benchmarking WebGPU (${iterations} frames)...`);
        await yieldFrame();
        const tRun0 = performance.now();
        for (let i = 0; i < iterations; i++) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          await gpu.encodeImageRgba(rgba, 224, 224);
        }
        const measuredMs = (performance.now() - tRun0) / iterations;
        const fps = 1000 / Math.max(0.01, measuredMs);

        return {
          acceleratorTier: "WebGPU Compute (WGSL Q4/Q8)",
          loadMs,
          warmupMs,
          measuredMs,
          iterations,
          throughputValue: fps,
          throughputUnit: "FPS",
          detail: "224×224 → 512-d L2 · single submit",
        };
      } finally {
        gpu.dispose();
      }
    },
  },
];

export function formatThroughput(m: BenchmarkRunMetrics): string {
  const val =
    m.throughputValue >= 100
      ? m.throughputValue.toFixed(0)
      : m.throughputValue >= 10
        ? m.throughputValue.toFixed(1)
        : m.throughputValue.toFixed(2);
  return `${val} ${m.throughputUnit}`;
}

export function formatBenchmarkMarkdown(
  caps: RuntimeCapabilities | null,
  coi: boolean,
  rows: readonly BenchmarkRowResult[],
): string {
  const completed = rows.filter((r) => r.status === "done" || r.status === "skipped");
  const lines: string[] = [
    "### Tensa-Zoo Browser Benchmark Report",
    "",
    `- **Best Tier**: \`${caps?.bestTier ?? "unknown"}\``,
    `- **SIMD128 / Relaxed-SIMD**: \`${caps?.simd128 ? "yes" : "no"}\` / \`${caps?.relaxedSimd ? "yes" : "no"}\``,
    `- **WebGPU**: \`${caps?.webgpu.available ? (caps.webgpu.adapterName ?? "available") : "unavailable"}\`${caps?.webgpu.f16Supported ? " (shader-f16)" : ""}`,
    `- **SharedArrayBuffer / COI**: \`${caps?.sharedArrayBuffer ? "yes" : "no"}\` / \`${coi ? "isolated" : "no"}\``,
    `- **CPU Cores**: \`${caps?.hardwareConcurrency ?? "?"}\``,
    "",
    "| Model | Family | Accelerator | Load (ms) | Warmup (ms) | Latency (ms) | Throughput | Notes |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
  ];

  for (const row of completed) {
    if (row.status === "skipped" || !row.metrics) {
      lines.push(
        `| ${row.name} | ${row.family} | ${row.metrics?.acceleratorTier ?? "Skipped"} | — | — | — | — | ${row.metrics?.skippedReason ?? "Skipped"} |`,
      );
      continue;
    }
    const m = row.metrics;
    lines.push(
      `| ${row.name} | ${row.family} | ${m.acceleratorTier} | ${m.loadMs.toFixed(0)} | ${m.warmupMs.toFixed(1)} | ${m.measuredMs.toFixed(1)} | **${formatThroughput(m)}** | ${m.detail} |`,
    );
  }
  return lines.join("\n");
}

export function formatBenchmarkJson(
  caps: RuntimeCapabilities | null,
  coi: boolean,
  rows: readonly BenchmarkRowResult[],
): string {
  const payload = {
    suite: "tensa-zoo-browser-benchmark",
    timestamp: new Date().toISOString(),
    userAgent: typeof navigator !== "undefined" ? navigator.userAgent : "unknown",
    capabilities: caps ? { ...caps, crossOriginIsolated: coi } : null,
    results: rows
      .filter((r) => r.status === "done" || r.status === "skipped" || r.status === "error")
      .map((r) => ({
        id: r.id,
        name: r.name,
        family: r.family,
        status: r.status,
        ...(r.metrics ?? {}),
        ...(r.error ? { error: r.error } : {}),
      })),
  };
  return JSON.stringify(payload, null, 2);
}
