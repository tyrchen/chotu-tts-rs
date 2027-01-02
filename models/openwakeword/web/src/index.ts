import {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

/** Expected input sample rate for OpenWakeWord (`16_000` Hz mono PCM). */
export const OWW_SAMPLE_RATE = 16_000;
/** Streaming step length in samples (`1280` = 80 ms at 16 kHz). */
export const OWW_CHUNK_SAMPLES = 1280;
/** Streaming step duration in milliseconds (`80` ms). */
export const OWW_CHUNK_MS = 80;

const DEFAULT_HF_MODEL_URL =
  "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/openwakeword_v01_i8.oww";

export interface OpenWakeWordOptions {
  /** Pre-loaded `.oww` weight bytes (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.oww` weight file. */
  modelUrl?: string;
  /** Base URL hosting `models/openwakeword_v01_i8.oww` (falls back to HuggingFace mirror). */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `openwakeword_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface WakeWordScore {
  /** Bundled wake-word identifier (e.g. `"hey_jarvis"`, `"alexa"`, `"hey_mycroft"`). */
  name: string;
  /** Detection probability in `[0.0, 1.0]`. */
  score: number;
  /** Whether `score >= threshold`. */
  triggered: boolean;
}

export interface WakeWordAnalysis {
  /** Peak scores per wake word across the analyzed utterance. */
  scores: WakeWordScore[];
  /** Highest-scoring wake word if any exceeded `threshold`, otherwise `null`. */
  detected: WakeWordScore | null;
  /** End-to-end wall-clock latency in milliseconds. */
  elapsedMs: number;
  /** Input audio duration in seconds. */
  audioSec: number;
  /** Real-time speedup factor (`audioSec * 1000 / elapsedMs`). */
  realtimeFactor: number;
}

interface WasmOpenWakeWordHandle {
  readonly sample_rate: number;
  readonly chunk_samples: number;
  readonly wake_word_count: number;
  wake_word_names_json(): string;
  reset(): void;
  process_pcm(pcm16k: Float32Array): Float32Array;
  score_pcm(pcm16k: Float32Array): Float32Array;
  process_pcm_timeline(pcm16k: Float32Array): Float32Array;
  last_scores(): Float32Array;
  free(): void;
}

interface WasmOpenWakeWordModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpenWakeWord: {
    new (owwBytes: Uint8Array): WasmOpenWakeWordHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for **OpenWakeWord** multi-wake-word streaming KWS
 * (`hey_jarvis`, `alexa`, `hey_mycroft`) powered by pure-Rust WASM SIMD128 / Relaxed-SIMD.
 */
export class OpenWakeWord {
  private handle: WasmOpenWakeWordHandle;
  public readonly sampleRate: number;
  public readonly chunkSamples: number;
  public readonly wakeWords: readonly string[];
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmOpenWakeWordHandle,
    wakeWords: string[],
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.sampleRate = handle.sample_rate;
    this.chunkSamples = handle.chunk_samples;
    this.wakeWords = wakeWords;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` when supported) and loads `.oww` weights. */
  static async create(options: OpenWakeWordOptions = {}): Promise<OpenWakeWord> {
    const mod = (await import("../wasm/openwakeword_core.js" as string)) as WasmOpenWakeWordModule;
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
      const candidates: string[] = [];
      if (options.modelUrl) {
        candidates.push(options.modelUrl);
      } else {
        if (options.assetBaseUrl) {
          const base = options.assetBaseUrl.replace(/\/+$/, "");
          candidates.push(`${base}/models/openwakeword_v01_i8.oww`);
        }
        candidates.push(DEFAULT_HF_MODEL_URL);
      }
      let loaded: Uint8Array | null = null;
      let lastErr = "No model URL available";
      for (const url of candidates) {
        try {
          const res = await fetch(url);
          if (res.ok) {
            loaded = new Uint8Array(await res.arrayBuffer());
            break;
          }
          lastErr = `HTTP ${res.status} fetching ${url}`;
        } catch (err) {
          lastErr = err instanceof Error ? err.message : String(err);
        }
      }
      if (!loaded) {
        throw new Error(`Failed to fetch OpenWakeWord weights: ${lastErr}`);
      }
      bytes = loaded;
    }

    const handle = new mod.WasmOpenWakeWord(bytes);
    const wakeWords = JSON.parse(handle.wake_word_names_json()) as string[];
    const caps = JSON.parse(mod.WasmOpenWakeWord.capabilities_json()) as Record<string, unknown>;
    return new OpenWakeWord(handle, wakeWords, caps);
  }

  /** Resets streaming PCM, Mel-spectrogram, and speech embedding ring buffers. */
  reset(): void {
    this.handle.reset();
  }

  /**
   * Streams an arbitrary 16 kHz mono PCM slice (`[-1.0, 1.0]`) and returns per-wake-word peak
   * probabilities observed across all 80 ms steps completed in this call.
   */
  processPcm(pcm16k: Float32Array, threshold = 0.5): WakeWordScore[] {
    const raw = this.handle.process_pcm(pcm16k);
    return this.toScores(raw, threshold);
  }

  /**
   * Streams arbitrary 16 kHz PCM and returns raw flattened `[numSteps * wakeWords.length]`
   * frame-by-frame probabilities.
   */
  processTimeline(pcm16k: Float32Array): Float32Array {
    return this.handle.process_pcm_timeline(pcm16k);
  }

  /** Resets state, scores a full 16 kHz mono utterance, and returns peak scores + telemetry. */
  analyze(pcm16k: Float32Array, threshold = 0.5): WakeWordAnalysis {
    const t0 = performance.now();
    const raw = this.handle.score_pcm(pcm16k);
    const elapsedMs = performance.now() - t0;
    const scores = this.toScores(raw, threshold);
    let detected: WakeWordScore | null = null;
    for (const s of scores) {
      if (s.triggered && (!detected || s.score > detected.score)) {
        detected = s;
      }
    }
    const audioSec = pcm16k.length / this.sampleRate;
    const realtimeFactor = elapsedMs > 0 ? (audioSec * 1000) / elapsedMs : 0;
    return { scores, detected, elapsedMs, audioSec, realtimeFactor };
  }

  /** Returns the most recently computed probabilities without advancing state. */
  lastScores(threshold = 0.5): WakeWordScore[] {
    return this.toScores(this.handle.last_scores(), threshold);
  }

  private toScores(raw: Float32Array, threshold: number): WakeWordScore[] {
    return this.wakeWords.map((name, i) => {
      const score = raw[i] ?? 0;
      return { name, score, triggered: score >= threshold };
    });
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
