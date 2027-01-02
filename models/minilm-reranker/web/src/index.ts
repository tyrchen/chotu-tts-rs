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

export interface MiniLmRerankerOptions {
  /** Pre-loaded `.rerank` (`RRK1` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.rerank` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `minilm_reranker_core_bg.wasm`. */
  wasmUrl?: WasmSource;
  /** Optional explicit URL/buffer for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
}

export interface RerankResult {
  /** Original 0-based index in the input passage array. */
  index: number;
  /** Original candidate passage text. */
  text: string;
  /** Raw MS-MARCO cross-encoder relevance logit. */
  logit: number;
  /** Logistic sigmoid probability `1 / (1 + exp(-logit))` in `(0, 1)`. */
  score: number;
  /** New 1-based rank after cross-encoder reranking. */
  rank: number;
  /** Rank movement relative to original position (`(index + 1) - rank`; positive = promoted). */
  rankDelta: number;
}

interface WasmMiniLmRerankerHandle {
  tokenize_pair(query: string, doc: string, maxLen: number): Uint32Array;
  score(query: string, doc: string, maxLen: number): number;
  rerank(query: string, docsNewlineSep: string, maxLen: number): Float32Array;
  free(): void;
}

interface WasmMiniLmModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmMiniLmReranker: {
    new (bytes: Uint8Array): WasmMiniLmRerankerHandle;
    capabilities_json(): string;
    sigmoid(logit: number): number;
  };
}

/** High-level browser/Bun SDK for `cross-encoder/ms-marco-MiniLM-L-6-v2` (pure-Rust WASM SIMD128 / Relaxed-SIMD SDOT). */
export class MiniLmReranker {
  private handle: WasmMiniLmRerankerHandle;
  private mod: WasmMiniLmModule;
  private disposed = false;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmMiniLmRerankerHandle,
    mod: WasmMiniLmModule,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.mod = mod;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.rerank` weights. */
  static async create(options: MiniLmRerankerOptions = {}): Promise<MiniLmReranker> {
    const { handle, mod, capabilities } = await initZooWasm<
      WasmMiniLmModule,
      WasmMiniLmRerankerHandle
    >({
      importGlue: () =>
        import("../wasm/minilm_reranker_core.js" as string) as Promise<WasmMiniLmModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "minilm_l6_reranker_q4.rerank",
      instantiate: (m, bytes) => new m.WasmMiniLmReranker(bytes),
    });
    return new MiniLmReranker(handle, mod, capabilities);
  }

  /** Converts a raw relevance logit to a `(0, 1)` relevance probability. */
  sigmoid(logit: number): number {
    return this.mod.WasmMiniLmReranker.sigmoid(logit);
  }

  /** Tokenizes a `(query, doc)` pair into `[CLS] query [SEP] doc [SEP]` WordPiece IDs. */
  tokenizePair(query: string, doc: string, maxLen = 256): Uint32Array {
    assertNotDisposed(this.disposed, "MiniLmReranker");
    return this.handle.tokenize_pair(query, doc, maxLen);
  }

  /** Scores a single `(query, doc)` pair and returns the raw MS-MARCO relevance logit. */
  score(query: string, doc: string, maxLen = 256): number {
    assertNotDisposed(this.disposed, "MiniLmReranker");
    return this.handle.score(query, doc, maxLen);
  }

  /** Scores a single `(query, doc)` pair and returns the sigmoid probability in `(0, 1)`. */
  scoreProbability(query: string, doc: string, maxLen = 256): number {
    return this.sigmoid(this.score(query, doc, maxLen));
  }

  /** Computes raw logits for all candidate passages in input order in a single WASM batch call. */
  rerankLogits(query: string, docs: readonly string[], maxLen = 256): Float32Array {
    assertNotDisposed(this.disposed, "MiniLmReranker");
    if (docs.length === 0) {
      return new Float32Array(0);
    }
    const sanitized = docs.map((d) => d.replace(/\r?\n/g, " ")).join("\n");
    return this.handle.rerank(query, sanitized, maxLen);
  }

  /** Scores and sorts candidate passages descending by relevance logit, with sigmoid score and rank delta. */
  rerank(query: string, docs: readonly string[], maxLen = 256): RerankResult[] {
    if (docs.length === 0) {
      return [];
    }
    const logits = this.rerankLogits(query, docs, maxLen);
    const items = docs.map((text, index) => {
      const logit = logits[index] ?? 0;
      return {
        index,
        text,
        logit,
        score: this.sigmoid(logit),
        rank: 0,
        rankDelta: 0,
      };
    });
    items.sort((a, b) => b.logit - a.logit);
    for (let i = 0; i < items.length; i++) {
      const item = items[i]!;
      item.rank = i + 1;
      item.rankDelta = item.index + 1 - item.rank;
    }
    return items;
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
