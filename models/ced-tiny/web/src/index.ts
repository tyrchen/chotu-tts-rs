import {
  WasmWorkerPool,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";
const CED_N_MELS = 64;

export interface CedTinyOptions {
  /** Pre-loaded `.ced` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.ced` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `ced_tiny_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface AudioEventPrediction {
  /** AudioSet class index in `0..527`. */
  id: number;
  /** Human-readable AudioSet event label (e.g. `"Speech"`, `"Music"`, `"Sine wave"`). */
  label: string;
  /** Multi-label Sigmoid probability in `[0.0, 1.0]`. */
  score: number;
}

export interface ClassificationResult {
  /** Top-K ranked AudioSet predictions sorted by descending score. */
  predictions: AudioEventPrediction[];
  /** Input audio duration in seconds. */
  durationSec: number;
  /** End-to-end wall-clock inference latency in milliseconds. */
  latencyMs: number;
}

export interface MelSpectrogram {
  /** Channels-first `[64, nFrames]` dB Log-Mel spectrogram (`10 * log10(max(e, 1e-10))`). */
  data: Float32Array;
  /** Number of Mel frequency bins (`64`). */
  nMels: number;
  /** Number of 10 ms time frames. */
  nFrames: number;
}

interface WasmCedTinyHandle {
  readonly sample_rate: number;
  readonly num_classes: number;
  classify_pcm(pcm16k: Float32Array, topK: number): string;
  predict_probs(pcm16k: Float32Array): Float32Array;
  extract_mel(pcm16k: Float32Array): Float32Array;
  label(classId: number): string;
  free(): void;
}

interface WasmCedTinyClass {
  new (cedBytes: Uint8Array): WasmCedTinyHandle;
  capabilities_json(): string;
}

interface WasmCedTinyModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmCedTiny: WasmCedTinyClass;
}

/**
 * High-level browser/Bun SDK for **CED-Tiny** (`mispeech/ced-tiny`, Apache-2.0)
 * 527-class AudioSet general audio event tagging powered by pure-Rust WASM SIMD128 / Relaxed-SIMD.
 */
export class CedTinyClassifier {
  private handle: WasmCedTinyHandle;
  public readonly sampleRate: number;
  public readonly numClasses: number;
  public readonly capabilities: Record<string, unknown>;

  private constructor(handle: WasmCedTinyHandle, capabilities: Record<string, unknown>) {
    this.handle = handle;
    this.sampleRate = handle.sample_rate;
    this.numClasses = handle.num_classes;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.ced` weights. */
  static async create(options: CedTinyOptions = {}): Promise<CedTinyClassifier> {
    const mod = (await import("../wasm/ced_tiny_core.js" as string)) as WasmCedTinyModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/ced_tiny_q4.ced`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch CED-Tiny weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const handle = new mod.WasmCedTiny(bytes);
    const caps = JSON.parse(mod.WasmCedTiny.capabilities_json()) as Record<string, unknown>;
    return new CedTinyClassifier(handle, caps);
  }

  /** Classifies 16 kHz mono PCM and returns the top-K AudioSet event predictions. */
  classify(pcm16k: Float32Array, topK = 10): AudioEventPrediction[] {
    const raw = this.handle.classify_pcm(pcm16k, topK);
    return JSON.parse(raw) as AudioEventPrediction[];
  }

  /** Classifies 16 kHz mono PCM along with end-to-end latency telemetry. */
  classifyWithStats(pcm16k: Float32Array, topK = 10): ClassificationResult {
    const t0 = performance.now();
    const predictions = this.classify(pcm16k, topK);
    const latencyMs = performance.now() - t0;
    return {
      predictions,
      durationSec: pcm16k.length / this.sampleRate,
      latencyMs,
    };
  }

  /** Returns all 527 AudioSet Sigmoid probabilities for 16 kHz mono PCM. */
  predictProbs(pcm16k: Float32Array): Float32Array {
    return this.handle.predict_probs(pcm16k);
  }

  /** Extracts the `[64, nFrames]` dB Log-Mel spectrogram for visualization or inspection. */
  extractMel(pcm16k: Float32Array): MelSpectrogram {
    const data = this.handle.extract_mel(pcm16k);
    const nFrames = Math.floor(data.length / CED_N_MELS);
    return { data, nMels: CED_N_MELS, nFrames };
  }

  /** Looks up the AudioSet label string for a given class index (`0..526`). */
  label(classId: number): string {
    return this.handle.label(classId);
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
