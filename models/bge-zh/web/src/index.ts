import {
  WasmWorkerPool,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type BgePrecision = "q4" | "i8";

export interface BgeZhOptions {
  /** Weight precision (`"q4"` = 12.6 MiB compact, `"i8"` = 23.8 MiB). */
  precision?: BgePrecision;
  /** Pre-loaded `.bge` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.bge` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `bge_zh_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface RankedMatch {
  index: number;
  text: string;
  score: number;
}

interface WasmBgeZhHandle {
  readonly embedding_dim: number;
  tokenize(text: string, maxLen: number): Uint32Array;
  embed(text: string, maxLen: number): Float32Array;
  free(): void;
}

interface WasmBgeModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmBgeZh: {
    new (bgeBytes: Uint8Array): WasmBgeZhHandle;
    capabilities_json(): string;
    cosine_similarity(a: Float32Array, b: Float32Array): number;
  };
}

/** High-level browser/Bun SDK for `BAAI/bge-small-zh-v1.5` (~60 KB pure-Rust WASM SIMD128 / Relaxed-SIMD SDOT). */
export class BgeZhEmbedder {
  private handle: WasmBgeZhHandle;
  private mod: WasmBgeModule;
  public readonly embeddingDim: number;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmBgeZhHandle,
    mod: WasmBgeModule,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.mod = mod;
    this.embeddingDim = handle.embedding_dim;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.bge` weights. */
  static async create(options: BgeZhOptions = {}): Promise<BgeZhEmbedder> {
    const mod = (await import("../wasm/bge_zh_core.js" as string)) as WasmBgeModule;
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
      const precision = options.precision ?? "q4";
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/bge_small_zh_v15_${precision}.bge`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch BGE weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const handle = new mod.WasmBgeZh(bytes);
    const caps = JSON.parse(mod.WasmBgeZh.capabilities_json()) as Record<string, unknown>;
    return new BgeZhEmbedder(handle, mod, caps);
  }

  /** Tokenizes UTF-8 text into BERT WordPiece IDs (`[CLS] ... [SEP]`). */
  tokenize(text: string, maxLen = 128): Uint32Array {
    return this.handle.tokenize(text, maxLen);
  }

  /** Computes a 512-dim L2-normalized semantic vector for `text`. */
  embed(text: string, maxLen = 128): Float32Array {
    return this.handle.embed(text, maxLen);
  }

  /** Computes 512-dim L2-normalized semantic vectors for a batch of texts. */
  embedBatch(texts: readonly string[], maxLen = 128): Float32Array[] {
    return texts.map((text) => this.handle.embed(text, maxLen));
  }

  /** Computes cosine similarity between two L2-normalized vectors. */
  cosineSimilarity(a: Float32Array, b: Float32Array): number {
    return this.mod.WasmBgeZh.cosine_similarity(a, b);
  }

  /** Ranks `documents` by cosine similarity against `query`. */
  rank(query: string, documents: readonly string[], maxLen = 128): RankedMatch[] {
    const qv = this.embed(query, maxLen);
    return documents
      .map((text, index) => ({
        index,
        text,
        score: this.cosineSimilarity(qv, this.embed(text, maxLen)),
      }))
      .sort((a, b) => b.score - a.score);
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
