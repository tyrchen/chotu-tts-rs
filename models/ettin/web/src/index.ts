import {
  WasmWorkerPool,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveOptimalWasmUrl,
  selectWasmVariant,
  type WasmSource,
} from "tensa-zoo-rt-web";

export {
  WasmWorkerPool,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveOptimalWasmUrl,
  selectWasmVariant,
};

export type ActiveEttinBackend = "wasm-relaxed-simd" | "wasm-simd128";
export type WasmInput = WasmSource;

export interface EttinOptions {
  /** Pre-loaded `.ettin` (`ETIN` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to an `.ettin` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `ettin_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `ettin_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
}

export interface MaskPrediction {
  /** Decoded UTF-8 token piece (e.g. `" Paris"`). */
  token: string;
  /** Softmax probability in `[0, 1]`. */
  score: number;
  /** Input text with the first `[MASK]` replaced by this prediction. */
  filled: string;
}

export interface RankedMatch {
  index: number;
  text: string;
  score: number;
}

export interface SimilarityMatrixResult {
  /** Dense `N x N` cosine similarity matrix. */
  matrix: number[][];
  /** L2-normalized 256-dim sentence embeddings for each input text. */
  embeddings: Float32Array[];
  /** Total wall-clock time in milliseconds. */
  elapsedMs: number;
}

interface WasmEttinHandle {
  hidden_size(): number;
  vocab_size(): number;
  num_layers(): number;
  tokenize(text: string, maxLen: number): Uint32Array;
  fill_mask(textWithMask: string, topK: number): string;
  embed(text: string, maxLen: number): Float32Array;
  free(): void;
}

interface WasmEttinModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmEttin: {
    new (bytes: Uint8Array): WasmEttinHandle;
    capabilities_json(): string;
    cosine_similarity(a: Float32Array, b: Float32Array): number;
  };
}

/**
 * High-level browser/Bun SDK for `jhu-clsp/ettin-encoder-17m` (7-layer ModernBERT with
 * dual-theta RoPE, alternating local `window = 128` & global attention, GeGLU FFN,
 * Masked-LM fill-mask, and mean-pooled 256-dim sentence embeddings).
 */
export class EttinModel {
  private handle: WasmEttinHandle;
  private mod: WasmEttinModule;
  private disposed = false;
  public readonly hiddenSize: number;
  public readonly vocabSize: number;
  public readonly numLayers: number;
  public readonly backend: ActiveEttinBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmEttinHandle,
    mod: WasmEttinModule,
    backend: ActiveEttinBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.mod = mod;
    this.hiddenSize = handle.hidden_size();
    this.vocabSize = handle.vocab_size();
    this.numLayers = handle.num_layers();
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.ettin` weights. */
  static async create(options: EttinOptions = {}): Promise<EttinModel> {
    const { handle, mod, backend, capabilities } = await initZooWasm<
      WasmEttinModule,
      WasmEttinHandle
    >({
      importGlue: () => import("../wasm/ettin_core.js" as string) as Promise<WasmEttinModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "ettin_encoder_17m_q4.ettin",
      instantiate: (m, bytes) => new m.WasmEttin(bytes),
    });
    const activeBackend: ActiveEttinBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new EttinModel(handle, mod, activeBackend, capabilities);
  }

  /** Tokenizes UTF-8 text into ModernBERT Byte-BPE IDs (`[CLS] ... [SEP]`). */
  tokenize(text: string, maxLen = 128): Uint32Array {
    assertNotDisposed(this.disposed, "EttinModel");
    return this.handle.tokenize(text, maxLen);
  }

  /** Runs Masked-LM fill-mask on the first `[MASK]` token in `textWithMask`. */
  fillMask(textWithMask: string, topK = 5): MaskPrediction[] {
    assertNotDisposed(this.disposed, "EttinModel");
    const raw = this.handle.fill_mask(textWithMask, topK);
    return JSON.parse(raw) as MaskPrediction[];
  }

  /** Computes a mean-pooled L2-normalized 256-dim sentence embedding. */
  embed(text: string, maxLen = 128): Float32Array {
    assertNotDisposed(this.disposed, "EttinModel");
    return this.handle.embed(text, maxLen);
  }

  /** Computes mean-pooled L2-normalized embeddings for a batch of texts. */
  embedBatch(texts: readonly string[], maxLen = 128): Float32Array[] {
    assertNotDisposed(this.disposed, "EttinModel");
    return texts.map((text) => this.handle.embed(text, maxLen));
  }

  /** Computes cosine similarity between two L2-normalized embeddings. */
  cosineSimilarity(a: Float32Array, b: Float32Array): number {
    return this.mod.WasmEttin.cosine_similarity(a, b);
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

  /** Computes a symmetric pairwise cosine similarity matrix for `texts`. */
  similarityMatrix(texts: readonly string[], maxLen = 128): SimilarityMatrixResult {
    const t0 = performance.now();
    const embeddings = this.embedBatch(texts, maxLen);
    const n = embeddings.length;
    const matrix: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(1));
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const sim = this.cosineSimilarity(embeddings[i]!, embeddings[j]!);
        matrix[i]![j] = sim;
        matrix[j]![i] = sim;
      }
    }
    return { matrix, embeddings, elapsedMs: performance.now() - t0 };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
