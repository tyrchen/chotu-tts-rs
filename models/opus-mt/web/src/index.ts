import {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type ActiveOpusMtBackend = "wasm-relaxed-simd" | "wasm-simd128";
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

export interface OpusMtOptions {
  /** Pre-loaded `.omt` (`OMT1` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.omt` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `opus_mt_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `opus_mt_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
}

export interface TranslateOptions {
  /** Maximum target tokens to decode. Default: `128`. */
  maxNewTokens?: number;
  /** Beam width (`1` = fast greedy, `2..=4` = beam search). Default: `1`. */
  numBeams?: number;
}

export interface TranslationStats {
  /** Translated Chinese text. */
  text: string;
  /** Number of source SentencePiece tokens (including `</s>`). */
  sourceTokens: number;
  /** Number of generated target tokens. */
  targetTokens: number;
  /** Total end-to-end translation latency in milliseconds. */
  latencyMs: number;
  /** Active WASM SIMD tier. */
  backend: ActiveOpusMtBackend;
}

interface WasmOpusMtHandle {
  readonly vocab_size: number;
  readonly max_pos: number;
  encode_source(text: string): Uint32Array;
  translate(text: string): string;
  translate_with_options(text: string, maxNewTokens: number, numBeams: number): string;
  translate_with_stats(text: string, maxNewTokens: number, numBeams: number): string;
  free(): void;
}

interface WasmOpusMtModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpusMt: {
    new (bytes: Uint8Array): WasmOpusMtHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for `Helsinki-NLP/opus-mt-en-zh`
 * (6+6 MarianMT Post-LN encoder-decoder translator with pure-Rust Viterbi SentencePiece
 * tokenizer, precomputed cross-attention KV-cache, and Group-64 Q4 SDOT in WebAssembly).
 */
export class OpusMt {
  private handle: WasmOpusMtHandle;
  public readonly vocabSize: number;
  public readonly maxPos: number;
  public readonly backend: ActiveOpusMtBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmOpusMtHandle,
    backend: ActiveOpusMtBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.vocabSize = handle.vocab_size;
    this.maxPos = handle.max_pos;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.omt` weights. */
  static async create(options: OpusMtOptions = {}): Promise<OpusMt> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/opus_mt_en_zh_q4.omt`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch OPUS-MT weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/opus_mt_core.js" as string)) as WasmOpusMtModule;
    let wasmInput: WasmInput | undefined = options.wasmUrl;
    if (options.wasmUrl !== undefined) {
      wasmInput = resolveOptimalWasmUrl(options.wasmUrl, options.relaxedWasmUrl);
    } else if (options.relaxedWasmUrl !== undefined && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmOpusMt(bytes);
    const caps = JSON.parse(mod.WasmOpusMt.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveOpusMtBackend = caps.relaxedSimd
      ? "wasm-relaxed-simd"
      : "wasm-simd128";
    return new OpusMt(handle, backend, caps);
  }

  /** Encodes English source text into MarianMT SentencePiece token IDs. */
  encodeSource(text: string): Uint32Array {
    return this.handle.encode_source(text);
  }

  /** Translates English `text` into Simplified Chinese. */
  translate(text: string, opts: TranslateOptions = {}): string {
    const maxNewTokens = opts.maxNewTokens ?? 128;
    const numBeams = opts.numBeams ?? 1;
    return this.handle.translate_with_options(text, maxNewTokens, numBeams);
  }

  /** Translates English `text` and returns token counts + wall-clock latency. */
  translateWithStats(text: string, opts: TranslateOptions = {}): TranslationStats {
    const maxNewTokens = opts.maxNewTokens ?? 128;
    const numBeams = opts.numBeams ?? 1;
    const t0 = performance.now();
    const raw = this.handle.translate_with_stats(text, maxNewTokens, numBeams);
    const latencyMs = performance.now() - t0;
    const parsed = JSON.parse(raw) as {
      text: string;
      sourceTokens: number;
      targetTokens: number;
    };
    return {
      text: parsed.text,
      sourceTokens: parsed.sourceTokens,
      targetTokens: parsed.targetTokens,
      latencyMs,
      backend: this.backend,
    };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
