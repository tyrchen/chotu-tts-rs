import {
  WasmWorkerPool,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
  type WasmSource,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const CED_N_MELS = 64;

export interface CedTinyOptions {
  /** Pre-loaded `.ced` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.ced` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `ced_tiny_core_bg.wasm`. */
  wasmUrl?: WasmSource;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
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
  private disposed = false;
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
    const { handle, capabilities } = await initZooWasm<WasmCedTinyModule, WasmCedTinyHandle>({
      importGlue: () =>
        import("../wasm/ced_tiny_core.js" as string) as Promise<WasmCedTinyModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "ced_tiny_q4.ced",
      instantiate: (m, bytes) => new m.WasmCedTiny(bytes),
    });
    return new CedTinyClassifier(handle, capabilities);
  }

  /** Classifies 16 kHz mono PCM and returns the top-K AudioSet event predictions. */
  classify(pcm16k: Float32Array, topK = 10): AudioEventPrediction[] {
    assertNotDisposed(this.disposed, "CedTinyClassifier");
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
    assertNotDisposed(this.disposed, "CedTinyClassifier");
    return this.handle.predict_probs(pcm16k);
  }

  /** Extracts the `[64, nFrames]` dB Log-Mel spectrogram for visualization or inspection. */
  extractMel(pcm16k: Float32Array): MelSpectrogram {
    assertNotDisposed(this.disposed, "CedTinyClassifier");
    const data = this.handle.extract_mel(pcm16k);
    const nFrames = Math.floor(data.length / CED_N_MELS);
    return { data, nMels: CED_N_MELS, nFrames };
  }

  /** Looks up the AudioSet label string for a given class index (`0..526`). */
  label(classId: number): string {
    assertNotDisposed(this.disposed, "CedTinyClassifier");
    return this.handle.label(classId);
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
