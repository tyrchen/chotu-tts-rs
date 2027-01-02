import {
  WasmWorkerPool,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  type WasmSource,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled };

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
  wasmUrl?: WasmSource;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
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
  private disposed = false;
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
    const precision = options.precision ?? "q4";
    const { handle, mod, capabilities } = await initZooWasm<WasmBgeModule, WasmBgeZhHandle>({
      importGlue: () => import("../wasm/bge_zh_core.js" as string) as Promise<WasmBgeModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: `bge_small_zh_v15_${precision}.bge`,
      instantiate: (m, bytes) => new m.WasmBgeZh(bytes),
    });
    return new BgeZhEmbedder(handle, mod, capabilities);
  }

  /** Tokenizes UTF-8 text into BERT WordPiece IDs (`[CLS] ... [SEP]`). */
  tokenize(text: string, maxLen = 128): Uint32Array {
    assertNotDisposed(this.disposed, "BgeZhEmbedder");
    return this.handle.tokenize(text, maxLen);
  }

  /** Computes a 512-dim L2-normalized semantic vector for `text`. */
  embed(text: string, maxLen = 128): Float32Array {
    assertNotDisposed(this.disposed, "BgeZhEmbedder");
    return this.handle.embed(text, maxLen);
  }

  /** Computes 512-dim L2-normalized semantic vectors for a batch of texts. */
  embedBatch(texts: readonly string[], maxLen = 128): Float32Array[] {
    assertNotDisposed(this.disposed, "BgeZhEmbedder");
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
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
