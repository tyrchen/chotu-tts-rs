import {
  WebGpuSmolLm2Engine,
  assertNotDisposed,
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
  WebGpuSmolLm2Engine,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveOptimalWasmUrl,
  selectWasmVariant,
  type ModelFetchProgress,
};

export const DEFAULT_SYSTEM_PROMPT =
  "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

export type SmolLm2BackendPreference = "auto" | "webgpu" | "wasm";
export type ActiveSmolLm2Backend = "webgpu" | "wasm-relaxed-simd" | "wasm-simd128";
export type WasmInput = WasmSource;

export interface SmolLm2Options {
  /** Execution backend preference (`"auto"` tries WebGPU -> Relaxed-SIMD -> SIMD128). */
  backend?: SmolLm2BackendPreference;
  /** Optional GPU KV-cache max sequence length cap when using WebGPU (default `2048`). */
  maxSeqLen?: number;
  /** Pre-loaded `.sllm` (`SLLM` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.sllm` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `smollm2_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `smollm2_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
  /** Optional streaming download/transfer progress callback. */
  onProgress?: (progress: ModelFetchProgress) => void;
}

export interface ChatOptions {
  /** System prompt (defaults to SmolLM2's official ChatML system prompt). */
  system?: string;
  /** Continue existing multi-turn KV-cache instead of resetting. Default: `false`. */
  continueConversation?: boolean;
  /** Maximum number of new tokens to generate. Default: `128`. */
  maxNewTokens?: number;
  /** Softmax temperature (`0` = greedy argmax). Default: `0.6`. */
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

export interface ChatStreamEvent {
  /** Newly sampled token ID. */
  tokenId: number;
  /** Decoded UTF-8 piece for this token. */
  tokenText: string;
  /** 1-based generated token index. */
  step: number;
  /** Cumulative assistant reply text so far. */
  reply: string;
  /** Prompt prefill latency in milliseconds. */
  prefillMs: number;
  /** Elapsed decode time in milliseconds so far. */
  decodeMs: number;
  /** Instantaneous average decode speed in tokens/sec. */
  tokensPerSec: number;
}

export interface ChatResult {
  /** Assistant reply text. */
  reply: string;
  /** Encoded prompt token IDs for this turn. */
  promptIds: Uint32Array;
  /** Generated token IDs (excluding `<|im_end|>`). */
  generatedIds: number[];
  /** Prompt prefill latency in milliseconds. */
  prefillMs: number;
  /** Autoregressive decode latency in milliseconds. */
  decodeMs: number;
  /** Average decode throughput in tokens/sec. */
  tokensPerSec: number;
  /** Whether generation stopped on `<|im_end|>` / `<|endoftext|>`. */
  stoppedByEos: boolean;
  /** Active execution backend tier (`"webgpu"` | `"wasm-relaxed-simd"` | `"wasm-simd128"`). */
  backend: ActiveSmolLm2Backend;
}

interface WasmSmolLm2Handle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly bos_token_id: number;
  readonly eos_token_id: number;
  readonly cached_len: number;
  reset(): void;
  chat_start(system: string, user: string): Uint32Array;
  chat_continue(user: string): Uint32Array;
  prefill(prompt: string): Uint32Array;
  prefill_and_sample(
    prompt: string,
    temp: number,
    topK: number,
    topP: number,
    u01: number,
  ): number;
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
  chat(
    system: string,
    user: string,
    maxNewTokens: number,
    temp: number,
    topK: number,
    topP: number,
    seed: number,
  ): string;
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

interface WasmSmolLm2Module {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmolLm2: {
    new (bytes: Uint8Array): WasmSmolLm2Handle;
    capabilities_json(): string;
  };
  WasmSmolLm2Loader?: ChunkedWasmLoaderConstructor<WasmSmolLm2Handle>;
}

function hasNavigatorGpu(): boolean {
  return (
    typeof navigator !== "undefined" &&
    typeof (navigator as unknown as { gpu?: { requestAdapter?: unknown } }).gpu?.requestAdapter ===
      "function"
  );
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
 * High-level browser/Bun SDK for `HuggingFaceTB/SmolLM2-135M-Instruct`
 * (30-layer Llama GQA instruction-following LLM with RoPE, SwiGLU, RMSNorm, KV-Cache,
 * and Group-64 Q4 weights) supporting tiered acceleration:
 * WebGPU Compute (persistent GPU weights + GPU KV-cache, single submit/token) ->
 * WASM Relaxed-SIMD (SDOT) -> WASM SIMD128.
 */
export class SmolLm2 {
  private wasmHandle: WasmSmolLm2Handle | null;
  private webgpuEngine: WebGpuSmolLm2Engine | null;
  private disposed = false;
  public readonly vocabSize: number;
  public readonly maxPos: number;
  public readonly bosTokenId: number;
  public readonly eosTokenId: number;
  public readonly backend: ActiveSmolLm2Backend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    wasmHandle: WasmSmolLm2Handle | null,
    webgpuEngine: WebGpuSmolLm2Engine | null,
    backend: ActiveSmolLm2Backend,
    capabilities: Record<string, unknown>,
  ) {
    this.wasmHandle = wasmHandle;
    this.webgpuEngine = webgpuEngine;
    if (webgpuEngine) {
      this.vocabSize = webgpuEngine.vocabSize;
      this.maxPos = webgpuEngine.maxSeqLen;
      this.bosTokenId = webgpuEngine.bosTokenId;
      this.eosTokenId = webgpuEngine.eosTokenId;
    } else {
      const h = wasmHandle!;
      this.vocabSize = h.vocab_size;
      this.maxPos = h.max_pos;
      this.bosTokenId = h.bos_token_id;
      this.eosTokenId = h.eos_token_id;
    }
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /**
   * Initializes WebGPU (when `backend` is `"auto"` or `"webgpu"` and `navigator.gpu` is
   * available) or transparently falls back to streaming WASM Relaxed-SIMD / SIMD128.
   */
  static async create(options: SmolLm2Options = {}): Promise<SmolLm2> {
    const pref = options.backend ?? "auto";
    let resolvedBytes: Uint8Array | undefined;

    if (pref === "webgpu" || (pref === "auto" && hasNavigatorGpu())) {
      resolvedBytes = await resolveModelBytes({
        modelBytes: options.modelBytes,
        modelUrl: options.modelUrl,
        assetBaseUrl: options.assetBaseUrl,
        defaultModelFile: "smollm2_135m_instruct_q4.sllm",
        fetchOptions: options.onProgress ? { onProgress: options.onProgress } : undefined,
      });
      const gpu = await WebGpuSmolLm2Engine.create(
        resolvedBytes,
        options.maxSeqLen !== undefined ? { maxSeqLen: options.maxSeqLen } : undefined,
      );
      if (gpu) {
        return new SmolLm2(null, gpu, "webgpu", {
          runtime: "tensa-zoo-rt",
          webgpu: true,
          simd128: isSimdEnabled(),
          relaxedSimd: isRelaxedSimdEnabled(),
        });
      }
      if (pref === "webgpu") {
        throw new Error("WebGPU backend requested, but navigator.gpu is unavailable");
      }
    }

    const { handle, backend, capabilities } = await initZooWasmStreaming<
      WasmSmolLm2Module,
      WasmSmolLm2Handle
    >({
      importGlue: () => import("../wasm/smollm2_core.js" as string) as Promise<WasmSmolLm2Module>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: resolvedBytes ?? options.modelBytes,
      modelUrl: resolvedBytes ? undefined : options.modelUrl,
      assetBaseUrl: resolvedBytes ? undefined : options.assetBaseUrl,
      defaultModelFile: "smollm2_135m_instruct_q4.sllm",
      onProgress: options.onProgress,
      getLoader: (m) => m.WasmSmolLm2Loader,
      instantiateFallback: (m, bytes) => new m.WasmSmolLm2(bytes),
    });
    const activeBackend: ActiveSmolLm2Backend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new SmolLm2(handle, null, activeBackend, capabilities);
  }

  /** Current number of tokens stored in the KV-cache. */
  get cachedLen(): number {
    assertNotDisposed(this.disposed, "SmolLm2");
    return this.webgpuEngine ? this.webgpuEngine.cachedLen : this.wasmHandle!.cached_len;
  }

  /** Clears the KV-cache for a fresh chat conversation (zero realloc on WebGPU). */
  reset(): void {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (this.webgpuEngine) {
      this.webgpuEngine.reset();
    } else {
      this.wasmHandle!.reset();
    }
  }

  /** Starts a fresh ChatML conversation synchronously (WASM only; use `chatStartAsync` for WebGPU). */
  chatStart(system: string, user: string): Uint32Array {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (!this.wasmHandle) {
      throw new Error("Active SmolLM2 backend is WebGPU; call chatStartAsync() or chatStream()");
    }
    return this.wasmHandle.chat_start(system, user);
  }

  /** Starts a fresh ChatML conversation (`system` + `user`) and prefills into the KV-cache (WebGPU or WASM). */
  async chatStartAsync(system: string, user: string): Promise<Uint32Array> {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (this.webgpuEngine) {
      return this.webgpuEngine.chatStart(system, user);
    }
    return this.wasmHandle!.chat_start(system, user);
  }

  /** Continues the active ChatML KV-cache conversation synchronously (WASM only). */
  chatContinue(user: string): Uint32Array {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (!this.wasmHandle) {
      throw new Error("Active SmolLM2 backend is WebGPU; call chatContinueAsync() or chatStream()");
    }
    return this.wasmHandle.chat_continue(user);
  }

  /** Continues the active ChatML KV-cache conversation with a follow-up `user` message (WebGPU or WASM). */
  async chatContinueAsync(user: string): Promise<Uint32Array> {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (this.webgpuEngine) {
      return this.webgpuEngine.chatContinue(user);
    }
    return this.wasmHandle!.chat_continue(user);
  }

  /** Generates the next token synchronously (WASM only; use `generateNextTokenAsync` for WebGPU). */
  generateNextToken(
    temperature = 0.6,
    topK = 40,
    topP = 0.9,
    u01 = Math.random(),
  ): number {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (!this.wasmHandle) {
      throw new Error(
        "Active SmolLM2 backend is WebGPU; call generateNextTokenAsync() or chatStream()",
      );
    }
    return this.wasmHandle.generate_next_token(temperature, topK, topP, u01);
  }

  /** Generates the next token from the staged KV-cache state (WebGPU or WASM). */
  async generateNextTokenAsync(
    temperature = 0.6,
    topK = 40,
    topP = 0.9,
    u01 = Math.random(),
  ): Promise<number> {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (this.webgpuEngine) {
      return this.webgpuEngine.generateNextToken(temperature, topK, topP, u01);
    }
    return this.wasmHandle!.generate_next_token(temperature, topK, topP, u01);
  }

  /** Decodes a single token ID into UTF-8 text. */
  decodeToken(id: number): string {
    assertNotDisposed(this.disposed, "SmolLm2");
    return this.webgpuEngine
      ? this.webgpuEngine.decodeToken(id)
      : this.wasmHandle!.decode_token(id);
  }

  /** Decodes a sequence of token IDs into UTF-8 text. */
  decodeIds(ids: Uint32Array | readonly number[]): string {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (this.webgpuEngine) {
      return this.webgpuEngine.decodeIds(ids);
    }
    const arr = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
    return this.wasmHandle!.decode_ids(arr);
  }

  /** Synchronously runs a single-turn ChatML instruction prompt inside Rust/WASM (WASM only). */
  chat(user: string, opts: ChatOptions = {}): string {
    assertNotDisposed(this.disposed, "SmolLm2");
    if (!this.wasmHandle) {
      throw new Error("Active SmolLM2 backend is WebGPU; call chatStream() instead");
    }
    const system = opts.system ?? DEFAULT_SYSTEM_PROMPT;
    const maxNewTokens = opts.maxNewTokens ?? 128;
    const temp = opts.temperature ?? 0.6;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const seed = (opts.seed ?? Math.floor(Math.random() * 0xffffffff)) >>> 0;
    return this.wasmHandle.chat(system, user, maxNewTokens, temp, topK, topP, seed);
  }

  /**
   * Streams a ChatML instruction reply token-by-token via `onToken` with live prefill
   * latency and decode `tok/s` telemetry on WebGPU or WASM. Supports multi-turn KV-cache
   * continuation via `opts.continueConversation = true`.
   */
  async chatStream(
    user: string,
    opts: ChatOptions = {},
    onToken?: (event: ChatStreamEvent) => void | boolean | Promise<void | boolean>,
  ): Promise<ChatResult> {
    assertNotDisposed(this.disposed, "SmolLm2");
    const system = opts.system ?? DEFAULT_SYSTEM_PROMPT;
    const maxNewTokens = Math.max(0, opts.maxNewTokens ?? 128);
    const temp = opts.temperature ?? 0.6;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const yieldToEventLoop = opts.yieldToEventLoop ?? false;
    const rng = makePrng(opts.seed);

    const tPrefill0 = performance.now();
    const promptIds =
      opts.continueConversation && this.cachedLen > 0
        ? await this.chatContinueAsync(user)
        : await this.chatStartAsync(system, user);
    const prefillMs = performance.now() - tPrefill0;

    const generatedIds: number[] = [];
    let stoppedByEos = false;
    let reply = "";

    const tDecode0 = performance.now();
    for (let step = 1; step <= maxNewTokens; step++) {
      if (opts.signal?.aborted || this.cachedLen >= this.maxPos) {
        break;
      }
      const nextId = await this.generateNextTokenAsync(temp, topK, topP, rng());
      if (nextId === this.eosTokenId || nextId === 0) {
        stoppedByEos = true;
        break;
      }
      generatedIds.push(nextId);
      const tokenText = this.decodeToken(nextId);
      reply = this.decodeIds(generatedIds);

      const decodeMs = Math.max(0.001, performance.now() - tDecode0);
      const tokensPerSec = (generatedIds.length * 1000) / decodeMs;

      if (onToken) {
        const keepGoing = await onToken({
          tokenId: nextId,
          tokenText,
          step,
          reply,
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

    return {
      reply,
      promptIds,
      generatedIds,
      prefillMs,
      decodeMs,
      tokensPerSec,
      stoppedByEos,
      backend: this.backend,
    };
  }

  /** Releases underlying GPU or WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.wasmHandle?.free();
    this.webgpuEngine?.dispose();
  }
}
