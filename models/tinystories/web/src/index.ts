import {
  assertNotDisposed,
  initZooWasmStreaming,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveOptimalWasmUrl,
  selectWasmVariant,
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

export type ActiveTinyStoriesBackend = "wasm-relaxed-simd" | "wasm-simd128";
export type WasmInput = WasmSource;

export interface TinyStoriesOptions {
  /** Pre-loaded `.tllm` (`TLLM` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.tllm` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `tinystories_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `tinystories_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
  /** Optional streaming download/transfer progress callback. */
  onProgress?: (progress: ModelFetchProgress) => void;
}

export interface SamplingOptions {
  /** Softmax temperature (`0` = greedy argmax). Default: `0.7`. */
  temperature?: number;
  /** Top-K truncation (`1` = greedy, `0` = disabled). Default: `40`. */
  topK?: number;
  /** Nucleus Top-P cumulative probability threshold in `(0, 1]`. Default: `0.9`. */
  topP?: number;
  /** Uniform random draw in `[0, 1)`. Defaults to `Math.random()`. */
  u01?: number;
}

export interface GenerateOptions {
  /** Maximum number of new tokens to generate. Default: `96`. */
  maxNewTokens?: number;
  /** Softmax temperature (`0` = greedy argmax). Default: `0.7`. */
  temperature?: number;
  /** Top-K truncation (`1` = greedy, `0` = disabled). Default: `40`. */
  topK?: number;
  /** Nucleus Top-P cumulative probability threshold in `(0, 1]`. Default: `0.9`. */
  topP?: number;
  /** Deterministic PRNG seed (uint32). When omitted, uses `Math.random()`. */
  seed?: number;
  /** Optional AbortSignal to stop streaming generation early. */
  signal?: AbortSignal;
  /** Yield to the browser event loop after every token for smooth UI streaming. Default: `false`. */
  yieldToEventLoop?: boolean;
}

export interface StreamTokenEvent {
  /** Newly sampled token ID. */
  tokenId: number;
  /** Decoded UTF-8 piece for this token. */
  tokenText: string;
  /** 1-based generated token index. */
  step: number;
  /** Cumulative generated text (excluding prompt). */
  continuation: string;
  /** Prompt prefill latency in milliseconds. */
  prefillMs: number;
  /** Elapsed decode time in milliseconds so far. */
  decodeMs: number;
  /** Instantaneous average decode speed in tokens/sec. */
  tokensPerSec: number;
}

export interface GenerateResult {
  /** Full text (`prompt + continuation`). */
  text: string;
  /** Generated continuation text only. */
  continuation: string;
  /** Encoded prompt token IDs. */
  promptIds: Uint32Array;
  /** Generated token IDs (excluding EOS). */
  generatedIds: number[];
  /** Prompt prefill latency in milliseconds. */
  prefillMs: number;
  /** Autoregressive decode latency in milliseconds. */
  decodeMs: number;
  /** Average decode throughput in tokens/sec. */
  tokensPerSec: number;
  /** Whether generation terminated on `<|endoftext|>`. */
  stoppedByEos: boolean;
  /** Active WASM SIMD tier. */
  backend: ActiveTinyStoriesBackend;
}

interface WasmTinyStoriesHandle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly eos_token_id: number;
  readonly cached_len: number;
  reset(): void;
  prefill(prompt: string): Uint32Array;
  step_token(
    tokenId: number,
    temp: number,
    topK: number,
    topP: number,
    u01: number,
  ): number;
  decode_token(id: number): string;
  decode_ids(ids: Uint32Array): string;
  generate(
    prompt: string,
    maxNewTokens: number,
    temp: number,
    topK: number,
    topP: number,
    seed: number,
  ): string;
  free(): void;
}

interface WasmTinyStoriesModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmTinyStories: {
    new (bytes: Uint8Array): WasmTinyStoriesHandle;
    capabilities_json(): string;
  };
  WasmTinyStoriesLoader?: ChunkedWasmLoaderConstructor<WasmTinyStoriesHandle>;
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
 * High-level browser/Bun SDK for `roneneldan/TinyStories-33M`
 * (4-layer GPT-Neo Causal LM with KV-Cache, alternating global/local `window = 256`
 * attention, and Group-64 Q4 SDOT MatVec in pure-Rust WebAssembly).
 */
export class TinyStories {
  private handle: WasmTinyStoriesHandle;
  private disposed = false;
  public readonly vocabSize: number;
  public readonly maxPos: number;
  public readonly eosTokenId: number;
  public readonly backend: ActiveTinyStoriesBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmTinyStoriesHandle,
    backend: ActiveTinyStoriesBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.vocabSize = handle.vocab_size;
    this.maxPos = handle.max_pos;
    this.eosTokenId = handle.eos_token_id;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and streams `.tllm` weights. */
  static async create(options: TinyStoriesOptions = {}): Promise<TinyStories> {
    const { handle, backend, capabilities } = await initZooWasmStreaming<
      WasmTinyStoriesModule,
      WasmTinyStoriesHandle
    >({
      importGlue: () =>
        import("../wasm/tinystories_core.js" as string) as Promise<WasmTinyStoriesModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "tinystories_33m_q4.tllm",
      onProgress: options.onProgress,
      getLoader: (m) => m.WasmTinyStoriesLoader,
      instantiateFallback: (m, bytes) => new m.WasmTinyStories(bytes),
    });
    const activeBackend: ActiveTinyStoriesBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new TinyStories(handle, activeBackend, capabilities);
  }

  /** Current number of tokens stored in the KV-cache. */
  get cachedLen(): number {
    assertNotDisposed(this.disposed, "TinyStories");
    return this.handle.cached_len;
  }

  /** Clears the KV-cache for a fresh story. */
  reset(): void {
    assertNotDisposed(this.disposed, "TinyStories");
    this.handle.reset();
  }

  /** Resets KV-cache, tokenizes `prompt`, and batch-prefills `ids[..len - 1]`. */
  prefill(prompt: string): Uint32Array {
    assertNotDisposed(this.disposed, "TinyStories");
    return this.handle.prefill(prompt);
  }

  /** Advances KV-cache by one token and samples the next token ID. */
  stepToken(tokenId: number, opts: SamplingOptions = {}): number {
    assertNotDisposed(this.disposed, "TinyStories");
    const temp = opts.temperature ?? 0.7;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const u01 = opts.u01 ?? Math.random();
    return this.handle.step_token(tokenId, temp, topK, topP, u01);
  }

  /** Decodes a single GPT-2 BPE token ID into UTF-8 text. */
  decodeToken(id: number): string {
    assertNotDisposed(this.disposed, "TinyStories");
    return this.handle.decode_token(id);
  }

  /** Decodes a sequence of GPT-2 BPE token IDs into UTF-8 text. */
  decodeIds(ids: Uint32Array | readonly number[]): string {
    assertNotDisposed(this.disposed, "TinyStories");
    const arr = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
    return this.handle.decode_ids(arr);
  }

  /** Synchronously generates a story completion inside Rust/WASM and returns the full string. */
  generate(prompt: string, opts: GenerateOptions = {}): string {
    assertNotDisposed(this.disposed, "TinyStories");
    const maxNewTokens = opts.maxNewTokens ?? 96;
    const temp = opts.temperature ?? 0.7;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const seed = (opts.seed ?? Math.floor(Math.random() * 0xffffffff)) >>> 0;
    return this.handle.generate(prompt, maxNewTokens, temp, topK, topP, seed);
  }

  /**
   * Streams generated tokens one by one via `onToken`, reporting live prefill latency
   * and decode `tok/s` telemetry. Returning `false` from `onToken` or aborting `opts.signal`
   * stops generation early.
   */
  async generateStream(
    prompt: string,
    opts: GenerateOptions = {},
    onToken?: (event: StreamTokenEvent) => void | boolean | Promise<void | boolean>,
  ): Promise<GenerateResult> {
    assertNotDisposed(this.disposed, "TinyStories");
    const maxNewTokens = Math.max(0, opts.maxNewTokens ?? 96);
    const temp = opts.temperature ?? 0.7;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const yieldToEventLoop = opts.yieldToEventLoop ?? false;
    const rng = makePrng(opts.seed);

    const tPrefill0 = performance.now();
    const promptIds = this.handle.prefill(prompt);
    const prefillMs = performance.now() - tPrefill0;

    let curToken =
      promptIds.length > 0 ? (promptIds[promptIds.length - 1] ?? this.eosTokenId) : this.eosTokenId;
    const generatedIds: number[] = [];
    let stoppedByEos = false;
    let continuation = "";

    const tDecode0 = performance.now();
    for (let step = 1; step <= maxNewTokens; step++) {
      if (opts.signal?.aborted) {
        break;
      }
      if (this.handle.cached_len >= this.maxPos) {
        break;
      }
      const nextId = this.handle.step_token(curToken, temp, topK, topP, rng());
      if (nextId === this.eosTokenId) {
        stoppedByEos = true;
        break;
      }
      generatedIds.push(nextId);
      const tokenText = this.handle.decode_token(nextId);
      continuation = this.handle.decode_ids(Uint32Array.from(generatedIds));
      curToken = nextId;

      const decodeMs = Math.max(0.001, performance.now() - tDecode0);
      const tokensPerSec = (generatedIds.length * 1000) / decodeMs;

      if (onToken) {
        const keepGoing = await onToken({
          tokenId: nextId,
          tokenText,
          step,
          continuation,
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

    const decodeMs = performance.now() - tDecode0;
    const tokensPerSec = decodeMs > 0 ? (generatedIds.length * 1000) / decodeMs : 0;
    const promptText = this.handle.decode_ids(promptIds);

    return {
      text: promptText + continuation,
      continuation,
      promptIds,
      generatedIds,
      prefillMs,
      decodeMs,
      tokensPerSec,
      stoppedByEos,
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
