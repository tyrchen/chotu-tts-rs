import {
  assertNotDisposed,
  initZooWasm,
  initZooWasmStreaming,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveModelBytes,
  resolveOptimalWasmUrl,
  selectWasmVariant,
  type ChunkedWasmLoaderConstructor,
  type ModelFetchProgress,
  type WasmSource,
} from "tensa-zoo-rt-web";

export {
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveModelBytes,
  resolveOptimalWasmUrl,
  selectWasmVariant,
  type ModelFetchProgress,
};

export type ActiveMoonshineBackend = "wasm-relaxed-simd" | "wasm-simd128";
export type WasmInput = WasmSource;

export interface MoonshineOptions {
  /** Pre-loaded `.mshn` (`MSHN` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.mshn` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `moonshine_tiny_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `moonshine_tiny_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
  /** Optional streaming download/transfer progress callback. */
  onProgress?: (progress: ModelFetchProgress) => void;
}

export interface TranscribeOptions {
  /** Maximum tokens to decode (`0` = duration-adaptive default `ceil(audioSec * 6.5)`). Default: `0`. */
  maxTokens?: number;
}

export interface TranscriptionResult {
  /** Transcribed English text. */
  text: string;
  /** Generated token IDs (excluding `<s>` / `</s>`). */
  tokenIds: number[];
  /** Number of generated tokens. */
  tokenCount: number;
  /** Number of compressed encoder frames (~41.7 Hz). */
  encoderFrames: number;
  /** Input audio duration in seconds. */
  audioSec: number;
  /** End-to-end transcription latency in milliseconds. */
  latencyMs: number;
  /** Real-time factor (`latencySec / audioSec`, lower is faster). */
  rtf: number;
  /** Inverse real-time speedup (`audioSec / latencySec`, higher is faster). */
  xrt: number;
  /** Active WASM SIMD tier. */
  backend: ActiveMoonshineBackend;
}

interface WasmMoonshineHandle {
  readonly sample_rate: number;
  readonly vocab_size: number;
  readonly max_pos: number;
  transcribe(pcm16k: Float32Array): string;
  transcribe_with_max_tokens(pcm16k: Float32Array, maxTokens: number): string;
  transcribe_json(pcm16k: Float32Array, maxTokens: number): string;
  free(): void;
}

interface WasmMoonshineModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmMoonshine: {
    new (bytes: Uint8Array): WasmMoonshineHandle;
    capabilities_json(): string;
  };
  WasmMoonshineLoader?: ChunkedWasmLoaderConstructor<WasmMoonshineHandle>;
}

/**
 * High-level browser/Bun SDK for `UsefulSensors/moonshine-tiny` (27.1M English ASR):
 * 3-layer Conv1d + GroupNorm raw-waveform frontend, 6-layer interleaved partial-RoPE
 * Transformer encoder, and 6-layer causal + cross-attention SwiGLU KV-cache decoder
 * running 100% locally in pure-Rust WebAssembly (`+simd128` / `+relaxed-simd` SDOT).
 */
export class MoonshineModel {
  private handle: WasmMoonshineHandle;
  private disposed = false;
  public readonly sampleRate: number;
  public readonly vocabSize: number;
  public readonly maxPos: number;
  public readonly backend: ActiveMoonshineBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmMoonshineHandle,
    backend: ActiveMoonshineBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.sampleRate = handle.sample_rate;
    this.vocabSize = handle.vocab_size;
    this.maxPos = handle.max_pos;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and streams `.mshn` weights. */
  static async create(options: MoonshineOptions = {}): Promise<MoonshineModel> {
    const { handle, backend, capabilities } = await initZooWasmStreaming<
      WasmMoonshineModule,
      WasmMoonshineHandle
    >({
      importGlue: () =>
        import("../wasm/moonshine_tiny_core.js" as string) as Promise<WasmMoonshineModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "moonshine_tiny_q4.mshn",
      onProgress: options.onProgress,
      getLoader: (m) => m.WasmMoonshineLoader,
      instantiateFallback: (m, bytes) => new m.WasmMoonshine(bytes),
    });
    const activeBackend: ActiveMoonshineBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new MoonshineModel(handle, activeBackend, capabilities);
  }

  /** Transcribes mono 16 kHz `Float32Array` PCM (`[-1, 1]`) into English text. */
  transcribe(pcm16k: Float32Array, opts: TranscribeOptions = {}): string {
    assertNotDisposed(this.disposed, "MoonshineModel");
    const maxTokens = opts.maxTokens ?? 0;
    return maxTokens > 0
      ? this.handle.transcribe_with_max_tokens(pcm16k, maxTokens)
      : this.handle.transcribe(pcm16k);
  }

  /** Transcribes mono 16 kHz `Float32Array` PCM and returns tokens, latency, and RTF telemetry. */
  transcribeWithStats(pcm16k: Float32Array, opts: TranscribeOptions = {}): TranscriptionResult {
    assertNotDisposed(this.disposed, "MoonshineModel");
    const maxTokens = opts.maxTokens ?? 0;
    const t0 = performance.now();
    const raw = this.handle.transcribe_json(pcm16k, maxTokens);
    const latencyMs = performance.now() - t0;
    const parsed = JSON.parse(raw) as {
      text: string;
      tokenIds: number[];
      tokenCount: number;
      encoderFrames: number;
      audioSec: number;
    };
    const audioSec = parsed.audioSec > 0 ? parsed.audioSec : pcm16k.length / this.sampleRate;
    const latencySec = Math.max(latencyMs / 1000, 1e-6);
    const rtf = audioSec > 0 ? latencySec / audioSec : 0;
    const xrt = audioSec > 0 ? audioSec / latencySec : 0;
    return {
      text: parsed.text,
      tokenIds: parsed.tokenIds,
      tokenCount: parsed.tokenCount,
      encoderFrames: parsed.encoderFrames,
      audioSec,
      latencyMs,
      rtf,
      xrt,
      backend: this.backend,
    };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
