import {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";
export const DEFAULT_SYSTEM_PROMPT =
  "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

export type ActiveSmolLm2Backend = "wasm-relaxed-simd" | "wasm-simd128";
export type WasmInput = string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;

/**
 * Resolves the optimal WASM binary target (`+relaxed-simd` SDOT when supported, otherwise
 * baseline `+simd128`) using `tensa-zoo-rt-web`'s live instruction probe.
 */
export function resolveOptimalWasmUrl<T>(baseline: T, relaxed?: T): T {
  if (relaxed !== undefined) {
    return selectWasmVariant(baseline, relaxed).target;
  }
  return baseline;
}

export interface SmolLm2Options {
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
  /** Active WASM SIMD tier. */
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
 * and Group-64 Q4 4-row packed SDOT in pure-Rust WebAssembly).
 */
export class SmolLm2 {
  private handle: WasmSmolLm2Handle;
  public readonly vocabSize: number;
  public readonly maxPos: number;
  public readonly bosTokenId: number;
  public readonly eosTokenId: number;
  public readonly backend: ActiveSmolLm2Backend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmSmolLm2Handle,
    backend: ActiveSmolLm2Backend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.vocabSize = handle.vocab_size;
    this.maxPos = handle.max_pos;
    this.bosTokenId = handle.bos_token_id;
    this.eosTokenId = handle.eos_token_id;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.sllm` weights. */
  static async create(options: SmolLm2Options = {}): Promise<SmolLm2> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/smollm2_135m_instruct_q4.sllm`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch SmolLM2 weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/smollm2_core.js" as string)) as WasmSmolLm2Module;
    let wasmInput: WasmInput | undefined = options.wasmUrl;
    if (options.wasmUrl !== undefined) {
      wasmInput = resolveOptimalWasmUrl(options.wasmUrl, options.relaxedWasmUrl);
    } else if (options.relaxedWasmUrl !== undefined && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmSmolLm2(bytes);
    const caps = JSON.parse(mod.WasmSmolLm2.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveSmolLm2Backend = caps.relaxedSimd
      ? "wasm-relaxed-simd"
      : "wasm-simd128";
    return new SmolLm2(handle, backend, caps);
  }

  /** Current number of tokens stored in the KV-cache. */
  get cachedLen(): number {
    return this.handle.cached_len;
  }

  /** Clears the KV-cache for a fresh chat conversation. */
  reset(): void {
    this.handle.reset();
  }

  /** Starts a fresh ChatML conversation (`system` + `user`) and prefills into the KV-cache. */
  chatStart(system: string, user: string): Uint32Array {
    return this.handle.chat_start(system, user);
  }

  /** Continues the active ChatML KV-cache conversation with a follow-up `user` message. */
  chatContinue(user: string): Uint32Array {
    return this.handle.chat_continue(user);
  }

  /** Generates the next token from the staged KV-cache state. */
  generateNextToken(
    temperature = 0.6,
    topK = 40,
    topP = 0.9,
    u01 = Math.random(),
  ): number {
    return this.handle.generate_next_token(temperature, topK, topP, u01);
  }

  /** Decodes a single token ID into UTF-8 text. */
  decodeToken(id: number): string {
    return this.handle.decode_token(id);
  }

  /** Decodes a sequence of token IDs into UTF-8 text. */
  decodeIds(ids: Uint32Array | readonly number[]): string {
    const arr = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
    return this.handle.decode_ids(arr);
  }

  /** Synchronously runs a single-turn ChatML instruction prompt inside Rust/WASM. */
  chat(user: string, opts: ChatOptions = {}): string {
    const system = opts.system ?? DEFAULT_SYSTEM_PROMPT;
    const maxNewTokens = opts.maxNewTokens ?? 128;
    const temp = opts.temperature ?? 0.6;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const seed = (opts.seed ?? Math.floor(Math.random() * 0xffffffff)) >>> 0;
    return this.handle.chat(system, user, maxNewTokens, temp, topK, topP, seed);
  }

  /**
   * Streams a ChatML instruction reply token-by-token via `onToken` with live prefill
   * latency and decode `tok/s` telemetry. Supports multi-turn KV-cache continuation via
   * `opts.continueConversation = true`.
   */
  async chatStream(
    user: string,
    opts: ChatOptions = {},
    onToken?: (event: ChatStreamEvent) => void | boolean | Promise<void | boolean>,
  ): Promise<ChatResult> {
    const system = opts.system ?? DEFAULT_SYSTEM_PROMPT;
    const maxNewTokens = Math.max(0, opts.maxNewTokens ?? 128);
    const temp = opts.temperature ?? 0.6;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const yieldToEventLoop = opts.yieldToEventLoop ?? false;
    const rng = makePrng(opts.seed);

    const tPrefill0 = performance.now();
    const promptIds =
      opts.continueConversation && this.handle.cached_len > 0
        ? this.handle.chat_continue(user)
        : this.handle.chat_start(system, user);
    const prefillMs = performance.now() - tPrefill0;

    const generatedIds: number[] = [];
    let stoppedByEos = false;
    let reply = "";

    const tDecode0 = performance.now();
    for (let step = 1; step <= maxNewTokens; step++) {
      if (opts.signal?.aborted || this.handle.cached_len >= this.maxPos) {
        break;
      }
      const nextId = this.handle.generate_next_token(temp, topK, topP, rng());
      if (nextId === this.eosTokenId || nextId === 0) {
        stoppedByEos = true;
        break;
      }
      generatedIds.push(nextId);
      const tokenText = this.handle.decode_token(nextId);
      reply = this.handle.decode_ids(Uint32Array.from(generatedIds));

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

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
