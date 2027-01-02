/** Expected input sample rate for Silero VAD v5 (`16_000` Hz mono PCM). */
export const VAD_SAMPLE_RATE = 16_000;
/** Streaming chunk length in samples (`512` = 32 ms at 16 kHz). */
export const VAD_CHUNK_SAMPLES = 512;
/** Streaming chunk duration in milliseconds (`32` ms). */
export const VAD_CHUNK_MS = 32;

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type VadPrecision = "fp16" | "i8";

export interface SpeechSegment {
  /** Inclusive speech start timestamp in milliseconds. */
  startMs: number;
  /** Exclusive speech end timestamp in milliseconds. */
  endMs: number;
}

export interface SegmentOptions {
  /** Speech trigger probability threshold (default `0.5`). */
  threshold?: number;
  /** Silence release probability threshold (default `0.35`). */
  negThreshold?: number;
  /** Minimum speech duration in milliseconds (default `128`). */
  minSpeechMs?: number;
  /** Minimum trailing silence duration to close a segment in milliseconds (default `256`). */
  minSilenceMs?: number;
}

export interface VadAnalysisResult {
  /** Per-32ms-chunk speech probabilities in `[0, 1]`. */
  probabilities: Float32Array;
  /** Hysteresis-smoothed speech intervals. */
  segments: SpeechSegment[];
  /** Total elapsed wall-clock inference time in milliseconds. */
  elapsedMs: number;
  /** Total audio duration in seconds. */
  audioSec: number;
  /** Real-time speedup factor (`audioSec * 1000 / elapsedMs`). */
  realtimeFactor: number;
}

export interface SileroVadOptions {
  /** Weight precision (`"fp16"` = 606 KB near-exact FP32, `"i8"` = 308 KB compact). */
  precision?: VadPrecision;
  /** Pre-loaded `.svad` weight bytes (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.svad` weight file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `silero_vad_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

interface WasmSileroVadHandle {
  reset(): void;
  process_chunk(pcmChunk: Float32Array): number;
  process_buffer(pcm16k: Float32Array): Float32Array;
  free(): void;
}

interface WasmModuleExports {
  default: (input?: unknown) => Promise<unknown>;
  WasmSileroVad: {
    new (svadBytes: Uint8Array): WasmSileroVadHandle;
    capabilities_json(): string;
  };
}

/** Converts per-32ms-chunk speech probabilities into hysteresis-smoothed speech intervals. */
export function collectSpeechSegments(
  probs: Float32Array | readonly number[],
  opts: SegmentOptions = {},
): SpeechSegment[] {
  const threshold = opts.threshold ?? 0.5;
  const negTh = Math.min(opts.negThreshold ?? 0.35, threshold);
  const minSpeechMs = opts.minSpeechMs ?? 128;
  const minSilenceMs = opts.minSilenceMs ?? 256;

  const segments: SpeechSegment[] = [];
  let triggered = false;
  let startChunk = 0;
  let silenceStart: number | null = null;

  for (let i = 0; i < probs.length; i++) {
    const p = probs[i]!;
    if (!triggered) {
      if (p >= threshold) {
        triggered = true;
        startChunk = i;
        silenceStart = null;
      }
    } else if (p >= negTh) {
      silenceStart = null;
    } else {
      if (silenceStart === null) silenceStart = i;
      const silMs = (i - silenceStart + 1) * VAD_CHUNK_MS;
      if (silMs >= minSilenceMs) {
        const endChunk = silenceStart;
        const durMs = Math.max(0, endChunk - startChunk) * VAD_CHUNK_MS;
        if (durMs >= minSpeechMs) {
          segments.push({ startMs: startChunk * VAD_CHUNK_MS, endMs: endChunk * VAD_CHUNK_MS });
        }
        triggered = false;
        silenceStart = null;
      }
    }
  }

  if (triggered) {
    const endChunk = silenceStart ?? probs.length;
    const durMs = Math.max(0, endChunk - startChunk) * VAD_CHUNK_MS;
    if (durMs >= minSpeechMs) {
      segments.push({ startMs: startChunk * VAD_CHUNK_MS, endMs: endChunk * VAD_CHUNK_MS });
    }
  }
  return segments;
}

/** High-level browser/Bun SDK for the 36 KB pure-Rust Silero VAD v5 WASM SIMD128 engine. */
export class SileroVAD {
  private handle: WasmSileroVadHandle;
  public readonly capabilities: Record<string, unknown>;

  private constructor(handle: WasmSileroVadHandle, capabilities: Record<string, unknown>) {
    this.handle = handle;
    this.capabilities = capabilities;
  }

  /** Initializes the WASM engine and loads `.svad` weights. */
  static async create(options: SileroVadOptions = {}): Promise<SileroVAD> {
    const mod = (await import("../wasm/silero_vad_core.js" as string)) as WasmModuleExports;
    await mod.default(options.wasmUrl ? { module_or_path: options.wasmUrl } : undefined);

    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const precision = options.precision ?? "fp16";
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/silero_vad_v5_${precision}.svad`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch Silero VAD weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const handle = new mod.WasmSileroVad(bytes);
    const caps = JSON.parse(mod.WasmSileroVad.capabilities_json()) as Record<string, unknown>;
    return new SileroVAD(handle, caps);
  }

  /** Resets the streaming LSTM hidden state and 64-sample context window. */
  reset(): void {
    this.handle.reset();
  }

  /** Runs one 512-sample (32 ms @ 16 kHz) chunk and returns speech probability `[0, 1]`. */
  processChunk(chunk512: Float32Array): number {
    return this.handle.process_chunk(chunk512);
  }

  /** Analyzes a full 16 kHz mono PCM buffer and extracts smoothed speech segments. */
  analyze(pcm16k: Float32Array, opts: SegmentOptions = {}): VadAnalysisResult {
    const t0 = performance.now();
    const probabilities = this.handle.process_buffer(pcm16k);
    const elapsedMs = performance.now() - t0;
    const segments = collectSpeechSegments(probabilities, opts);
    const audioSec = pcm16k.length / VAD_SAMPLE_RATE;
    const realtimeFactor = elapsedMs > 0 ? (audioSec * 1000) / elapsedMs : 0;
    return { probabilities, segments, elapsedMs, audioSec, realtimeFactor };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
