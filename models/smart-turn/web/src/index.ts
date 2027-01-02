import {
  WasmWorkerPool,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  type WasmSource,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled };

export type SmartTurnPrecision = "q4" | "i8";

export interface SmartTurnOptions {
  /** Weight precision (`"q4"` = 5.39 MiB compact Group-64 Q4, `"i8"` = INT8). */
  precision?: SmartTurnPrecision;
  /** Pre-loaded `.sturn` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.sturn` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `smart_turn_core_bg.wasm`. */
  wasmUrl?: WasmSource;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
}

export interface TurnPrediction {
  /** Probability that the speaker has completed their conversational turn (`[0.0, 1.0]`). */
  probability: number;
  /** `true` when `probability >= threshold`. */
  isComplete: boolean;
  /** Decision threshold applied (`0.5` by default). */
  threshold: number;
  /** End-to-end wall-clock inference latency in milliseconds. */
  latencyMs: number;
}

interface WasmSmartTurnHandle {
  readonly sample_rate: number;
  readonly max_samples: number;
  extract_mel(pcm16k: Float32Array): Float32Array;
  predict_pcm(pcm16k: Float32Array): number;
  predict_mel(mel80x800: Float32Array): number;
  free(): void;
}

interface WasmSmartTurnModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmartTurn: {
    new (sturnBytes: Uint8Array): WasmSmartTurnHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for `pipecat-ai/smart-turn-v3` (BSD-2-Clause, 8M params)
 * conversational end-of-turn endpointing powered by pure-Rust WASM SIMD128 / Relaxed-SIMD SDOT.
 */
export class SmartTurnDetector {
  private handle: WasmSmartTurnHandle;
  private disposed = false;
  public readonly sampleRate: number;
  public readonly maxSamples: number;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmSmartTurnHandle,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.sampleRate = handle.sample_rate;
    this.maxSamples = handle.max_samples;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.sturn` weights. */
  static async create(options: SmartTurnOptions = {}): Promise<SmartTurnDetector> {
    const precision = options.precision ?? "q4";
    const { handle, capabilities } = await initZooWasm<WasmSmartTurnModule, WasmSmartTurnHandle>({
      importGlue: () =>
        import("../wasm/smart_turn_core.js" as string) as Promise<WasmSmartTurnModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: `smart_turn_v3_${precision}.sturn`,
      instantiate: (m, bytes) => new m.WasmSmartTurn(bytes),
    });
    return new SmartTurnDetector(handle, capabilities);
  }

  /**
   * Extracts the `[80, 800]` Whisper Slaney Log-Mel spectrogram (`64000` floats, channels-first)
   * from 16 kHz mono PCM (left-padded with zeros / truncated to trailing 8.0 s).
   */
  extractMel(pcm16k: Float32Array): Float32Array {
    assertNotDisposed(this.disposed, "SmartTurnDetector");
    return this.handle.extract_mel(pcm16k);
  }

  /** Predicts turn-completion probability in `[0.0, 1.0]` directly from 16 kHz mono PCM. */
  predictPcm(pcm16k: Float32Array): number {
    assertNotDisposed(this.disposed, "SmartTurnDetector");
    return this.handle.predict_pcm(pcm16k);
  }

  /** Predicts turn-completion probability in `[0.0, 1.0]` from a precomputed `[80, 800]` Mel spectrogram. */
  predictMel(mel80x800: Float32Array): number {
    assertNotDisposed(this.disposed, "SmartTurnDetector");
    return this.handle.predict_mel(mel80x800);
  }

  /** Runs full end-of-turn detection and returns probability, decision flag, and latency telemetry. */
  detect(pcm16k: Float32Array, threshold = 0.5): TurnPrediction {
    assertNotDisposed(this.disposed, "SmartTurnDetector");
    const t0 = performance.now();
    const probability = this.handle.predict_pcm(pcm16k);
    const latencyMs = performance.now() - t0;
    return {
      probability,
      isComplete: probability >= threshold,
      threshold,
      latencyMs,
    };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
