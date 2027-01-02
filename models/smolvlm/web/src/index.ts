import {
  assertNotDisposed,
  initZooWasmStreaming,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveOptimalWasmUrl,
  selectWasmVariant,
  toUint8Array,
  type ChunkedWasmLoaderConstructor,
  type ModelFetchProgress,
  type WasmSource,
} from "tensa-zoo-rt-web";

export {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveOptimalWasmUrl,
  selectWasmVariant,
  type ModelFetchProgress,
};

export type ActiveSmolVlmBackend = "wasm-relaxed-simd" | "wasm-simd128";
export type WasmInput = WasmSource;

export interface SmolVlmOptions {
  /** Pre-loaded `.svlm` (`SVLM` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.svlm` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `smolvlm_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `smolvlm_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
  /** Optional streaming download/transfer progress callback (4 MiB chunked transfer). */
  onProgress?: (progress: ModelFetchProgress) => void;
}

export interface VqaOptions {
  /** Maximum number of new tokens to generate. Default: `96`. */
  maxNewTokens?: number;
  /** Softmax temperature (`0` = deterministic greedy argmax). Default: `0`. */
  temperature?: number;
  /** Top-K truncation (`1` = greedy, `0` = disabled). Default: `40`. */
  topK?: number;
  /** Nucleus Top-P cumulative probability threshold in `(0, 1]`. Default: `0.9`. */
  topP?: number;
  /** Deterministic PRNG seed (uint32). When omitted, uses `Math.random()`. */
  seed?: number;
  /** Optional pre-computed `[64 * 576]` visual embeddings from `encodeImage()` to skip re-encoding. */
  visualTokens?: Float32Array;
  /** Optional AbortSignal to stop streaming generation early. */
  signal?: AbortSignal;
  /** Yield to the browser event loop after every token for smooth UI streaming. Default: `false`. */
  yieldToEventLoop?: boolean;
}

export interface VqaStreamEvent {
  /** Newly sampled token ID. */
  tokenId: number;
  /** Decoded UTF-8 piece for this token. */
  tokenText: string;
  /** 1-based generated token index. */
  step: number;
  /** Cumulative VQA answer text so far. */
  answer: string;
  /** Vision encoder + connector latency in milliseconds (`0` when reusing cached `visualTokens`). */
  visionMs: number;
  /** Text prompt + visual token prefill latency in milliseconds. */
  prefillMs: number;
  /** Elapsed autoregressive decode time in milliseconds so far. */
  decodeMs: number;
  /** Instantaneous average decode speed in tokens/sec. */
  tokensPerSec: number;
}

export interface VqaResult {
  /** Final decoded VQA answer text (trimmed). */
  answer: string;
  /** Encoded multimodal prompt token IDs. */
  promptIds: Uint32Array;
  /** Generated token IDs (excluding `<end_of_utterance>`). */
  generatedIds: number[];
  /** Projected `[64 * 576]` visual tokens (can be reused for follow-up questions on the same image). */
  visualTokens: Float32Array;
  /** SigLIP vision encoder + 4×4 pixel-shuffle + modality projection latency in milliseconds. */
  visionMs: number;
  /** Multimodal Llama prefill latency in milliseconds. */
  prefillMs: number;
  /** Autoregressive decode latency in milliseconds. */
  decodeMs: number;
  /** Average decode throughput in tokens/sec. */
  tokensPerSec: number;
  /** Whether generation stopped on `<end_of_utterance>` / `<|im_end|>` / `<|endoftext|>`. */
  stoppedByEos: boolean;
  /** Active WASM SIMD tier. */
  backend: ActiveSmolVlmBackend;
}

interface WasmSmolVlmHandle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly image_size: number;
  readonly visual_tokens: number;
  readonly text_hidden: number;
  readonly bos_token_id: number;
  readonly eos_token_id: number;
  readonly image_token_id: number;
  readonly cached_len: number;
  is_stop_token(tokenId: number): boolean;
  reset(): void;
  encode_image_rgba(rgba: Uint8Array, width: number, height: number): Float32Array;
  prefill_with_image(
    rgba: Uint8Array,
    width: number,
    height: number,
    question: string,
  ): Uint32Array;
  prefill_with_visual_tokens(visualTokens: Float32Array, question: string): Uint32Array;
  ask_followup(question: string): Uint32Array;
  generate_next_token(temp: number, topK: number, topP: number, u01: number): number;
  step_token(
    tokenId: number,
    temp: number,
    topK: number,
    topP: number,
    u01: number,
  ): number;
  decode_token(id: number): string;
  decode_ids(ids: Uint32Array): string;
  ask_image(
    rgba: Uint8Array,
    width: number,
    height: number,
    question: string,
    maxTokens: number,
    temp: number,
    topK: number,
    topP: number,
    seed: number,
  ): string;
  free(): void;
}

interface WasmSmolVlmModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmolVlm: {
    new (bytes: Uint8Array): WasmSmolVlmHandle;
    capabilities_json(): string;
  };
  WasmSmolVlmLoader?: ChunkedWasmLoaderConstructor<WasmSmolVlmHandle>;
}

/** Deterministic Mulberry32 PRNG producing floats in `[0, 1)`. */
function makePrng(seed?: number): () => number {
  if (seed === undefined) {
    return () => Math.random();
  }
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * High-level browser/Bun SDK for `HuggingFaceTB/SmolVLM-256M-Instruct`
 * (12-layer SigLIP-512 ViT + 4×4 Pixel-Shuffle connector + 30-layer Llama-GQA decoder
 * with Group-64 Q4 4-row packed SDOT and chunked streaming WASM loading).
 */
export class SmolVlmModel {
  private handle: WasmSmolVlmHandle;
  private disposed = false;
  public readonly vocabSize: number;
  public readonly maxPos: number;
  public readonly imageSize: number;
  public readonly visualTokenCount: number;
  public readonly textHidden: number;
  public readonly bosTokenId: number;
  public readonly eosTokenId: number;
  public readonly imageTokenId: number;
  public readonly backend: ActiveSmolVlmBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmSmolVlmHandle,
    backend: ActiveSmolVlmBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.vocabSize = handle.vocab_size;
    this.maxPos = handle.max_pos;
    this.imageSize = handle.image_size;
    this.visualTokenCount = handle.visual_tokens;
    this.textHidden = handle.text_hidden;
    this.bosTokenId = handle.bos_token_id;
    this.eosTokenId = handle.eos_token_id;
    this.imageTokenId = handle.image_token_id;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /**
   * Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and streams the
   * ~133.4 MiB `.svlm` checkpoint in 4 MiB chunks via `WasmSmolVlmLoader`.
   */
  static async create(options: SmolVlmOptions = {}): Promise<SmolVlmModel> {
    const { handle, backend, capabilities } = await initZooWasmStreaming<
      WasmSmolVlmModule,
      WasmSmolVlmHandle
    >({
      importGlue: () => import("../wasm/smolvlm_core.js" as string) as Promise<WasmSmolVlmModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "smolvlm_256m_q4.svlm",
      onProgress: options.onProgress,
      getLoader: (m) => m.WasmSmolVlmLoader,
      instantiateFallback: (m, bytes) => new m.WasmSmolVlm(bytes),
    });
    const activeBackend: ActiveSmolVlmBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new SmolVlmModel(handle, activeBackend, capabilities);
  }

  /** Current number of tokens stored in the text KV-cache. */
  get cachedLen(): number {
    assertNotDisposed(this.disposed, "SmolVlmModel");
    return this.handle.cached_len;
  }

  /** Clears the KV-cache to start a fresh VQA session. */
  reset(): void {
    assertNotDisposed(this.disposed, "SmolVlmModel");
    this.handle.reset();
  }

  /**
   * Encodes an RGBA8 image into `[64 * 576]` projected visual token embeddings.
   * The returned `Float32Array` can be passed to `opts.visualTokens` in `askStream` / `ask`
   * to ask multiple questions about the same image without re-running the vision tower.
   */
  encodeImage(
    rgba: Uint8Array | Uint8ClampedArray | ArrayBuffer,
    width: number,
    height: number,
  ): Float32Array {
    assertNotDisposed(this.disposed, "SmolVlmModel");
    return this.handle.encode_image_rgba(toUint8Array(rgba), width, height);
  }

  /**
   * Streams a VQA answer token-by-token via `onToken` with live vision encode, prefill,
   * and autoregressive decode `tok/s` telemetry.
   */
  async askStream(
    rgba: Uint8Array | Uint8ClampedArray | ArrayBuffer,
    width: number,
    height: number,
    question: string,
    onToken?: (event: VqaStreamEvent) => void | boolean | Promise<void | boolean>,
    opts: VqaOptions = {},
  ): Promise<VqaResult> {
    assertNotDisposed(this.disposed, "SmolVlmModel");
    const maxNewTokens = Math.max(0, opts.maxNewTokens ?? 96);
    const temp = opts.temperature ?? 0;
    const topK = opts.topK ?? (temp <= 1e-6 ? 1 : 40);
    const topP = opts.topP ?? 0.9;
    const yieldToEventLoop = opts.yieldToEventLoop ?? false;
    const rng = makePrng(opts.seed);

    let visualTokens = opts.visualTokens;
    let visionMs = 0;
    if (!visualTokens) {
      const tV0 = performance.now();
      visualTokens = this.handle.encode_image_rgba(toUint8Array(rgba), width, height);
      visionMs = performance.now() - tV0;
    }

    const tP0 = performance.now();
    const promptIds = this.handle.prefill_with_visual_tokens(visualTokens, question);
    const prefillMs = performance.now() - tP0;

    const generatedIds: number[] = [];
    let stoppedByEos = false;
    let answer = "";

    const tD0 = performance.now();
    for (let step = 1; step <= maxNewTokens; step++) {
      if (opts.signal?.aborted || this.handle.cached_len >= this.maxPos) {
        break;
      }
      const nextId = this.handle.generate_next_token(temp, topK, topP, rng());
      if (this.handle.is_stop_token(nextId)) {
        stoppedByEos = true;
        break;
      }
      generatedIds.push(nextId);
      const tokenText = this.handle.decode_token(nextId);
      answer = this.handle.decode_ids(Uint32Array.from(generatedIds)).trimStart();

      const decodeMs = Math.max(0.001, performance.now() - tD0);
      const tokensPerSec = (generatedIds.length * 1000) / decodeMs;

      if (onToken) {
        const keepGoing = await onToken({
          tokenId: nextId,
          tokenText,
          step,
          answer,
          visionMs,
          prefillMs,
          decodeMs,
          tokensPerSec,
        });
        if (keepGoing === false) {
          break;
        }
      }

      if (yieldToEventLoop) {
        await new Promise<void>((resolve) => setTimeout(resolve, 0));
      }
    }

    const decodeMs = performance.now() - tD0;
    const tokensPerSec = decodeMs > 0 ? (generatedIds.length * 1000) / decodeMs : 0;

    return {
      answer: answer.trim(),
      promptIds,
      generatedIds,
      visualTokens,
      visionMs,
      prefillMs,
      decodeMs,
      tokensPerSec,
      stoppedByEos,
      backend: this.backend,
    };
  }

  /**
   * Runs visual question answering on an RGBA8 image and returns the complete {@link VqaResult}.
   */
  async ask(
    rgba: Uint8Array | Uint8ClampedArray | ArrayBuffer,
    width: number,
    height: number,
    question: string,
    opts: VqaOptions = {},
  ): Promise<VqaResult> {
    return this.askStream(rgba, width, height, question, undefined, opts);
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}

export { SmolVlmModel as SmolVlm };
