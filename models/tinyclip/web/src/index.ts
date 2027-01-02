import {
  WebGpuTinyClipVisionEngine,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveModelBytes,
  resolveOptimalWasmUrl,
  selectWasmVariant,
  toUint8Array,
  type WasmSource,
} from "tensa-zoo-rt-web";

export {
  WebGpuTinyClipVisionEngine,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveOptimalWasmUrl,
  selectWasmVariant,
};

export type TinyClipBackendPreference = "auto" | "webgpu" | "wasm";
export type ActiveTinyClipBackend = "webgpu" | "wasm-relaxed-simd" | "wasm-simd128";
export type WasmInput = WasmSource;

export interface TinyClipOptions {
  /** Vision encoder backend preference (`"auto"` tries WebGPU -> Relaxed-SIMD -> SIMD128). */
  backend?: TinyClipBackendPreference;
  /** Pre-loaded `.tclip` (`TCLP` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.tclip` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `tinyclip_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `tinyclip_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
}

export interface ImageEncodeResult {
  /** Unit-L2-normalized 512-dim visual embedding. */
  embedding: Float32Array;
  elapsedMs: number;
  backend: ActiveTinyClipBackend;
}

export interface TextEncodeResult {
  /** Unit-L2-normalized 512-dim text embedding. */
  embedding: Float32Array;
  tokenCount: number;
  elapsedMs: number;
  backend: ActiveTinyClipBackend;
}

export interface ZeroShotScore {
  label: string;
  /** Softmax probability in `[0, 1]` using learned `exp(logit_scale)`. */
  probability: number;
  /** Raw cosine similarity between image and text embeddings. */
  similarity: number;
}

export interface ZeroShotResult {
  /** Scores sorted by descending probability. */
  ranked: ZeroShotScore[];
  /** Softmax probabilities in the original candidate label order. */
  probabilities: Float32Array;
  imageEmbedding: Float32Array;
  imageElapsedMs: number;
  textElapsedMs: number;
  totalElapsedMs: number;
  backend: ActiveTinyClipBackend;
}

interface WasmTinyClipHandle {
  readonly embedding_dim: number;
  readonly image_size: number;
  readonly logit_scale: number;
  tokenize(text: string): Uint32Array;
  encode_image_rgba(rgba: Uint8Array, w: number, h: number): Float32Array;
  encode_text(text: string): Float32Array;
  zero_shot_classify_rgba(
    rgba: Uint8Array,
    w: number,
    h: number,
    labelsNewlineSep: string,
  ): Float32Array;
  zero_shot_from_embedding(imageEmb: Float32Array, labelsNewlineSep: string): Float32Array;
  free(): void;
}

interface WasmTinyClipModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmTinyClip: {
    new (bytes: Uint8Array): WasmTinyClipHandle;
    capabilities_json(): string;
    cosine_similarity(a: Float32Array, b: Float32Array): number;
  };
}

/**
 * High-level browser/Bun SDK for `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`
 * vision-language zero-shot image classification and text-image retrieval.
 *
 * Supports tiered vision acceleration: WebGPU Compute (`WebGpuTinyClipVisionEngine` via
 * `encodeImageRgbaAsync` / `zeroShotClassifyRgbaAsync`) -> WASM Relaxed-SIMD -> WASM SIMD128,
 * with ultra-fast sub-millisecond WASM text encoding.
 */
export class TinyClip {
  private handle: WasmTinyClipHandle;
  private mod: WasmTinyClipModule;
  private webgpuVision: WebGpuTinyClipVisionEngine | null;
  private readonly wasmBackend: "wasm-relaxed-simd" | "wasm-simd128";
  private disposed = false;
  public readonly embeddingDim: number;
  public readonly imageSize: number;
  public readonly logitScale: number;
  public readonly backend: ActiveTinyClipBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmTinyClipHandle,
    mod: WasmTinyClipModule,
    webgpuVision: WebGpuTinyClipVisionEngine | null,
    wasmBackend: "wasm-relaxed-simd" | "wasm-simd128",
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.mod = mod;
    this.webgpuVision = webgpuVision;
    this.wasmBackend = wasmBackend;
    this.embeddingDim = handle.embedding_dim;
    this.imageSize = handle.image_size;
    this.logitScale = handle.logit_scale;
    this.backend = webgpuVision ? "webgpu" : wasmBackend;
    this.capabilities = capabilities;
  }

  /**
   * Initializes WASM (auto-selecting `+relaxed-simd` when supported) and optionally
   * `WebGpuTinyClipVisionEngine` when `backend` is `"auto"` or `"webgpu"` and `navigator.gpu`
   * is available, loading `.tclip` weights once.
   */
  static async create(options: TinyClipOptions = {}): Promise<TinyClip> {
    const bytes = await resolveModelBytes({
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "tinyclip_vit8m_q4.tclip",
    });

    const { handle, mod, backend, capabilities } = await initZooWasm<
      WasmTinyClipModule,
      WasmTinyClipHandle
    >({
      importGlue: () =>
        import("../wasm/tinyclip_core.js" as string) as Promise<WasmTinyClipModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: bytes,
      instantiate: (m, b) => new m.WasmTinyClip(b),
    });
    const wasmTier: "wasm-relaxed-simd" | "wasm-simd128" =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";

    const pref = options.backend ?? "auto";
    let webgpuVision: WebGpuTinyClipVisionEngine | null = null;
    if (pref === "auto" || pref === "webgpu") {
      webgpuVision = await WebGpuTinyClipVisionEngine.create(bytes);
      if (!webgpuVision && pref === "webgpu") {
        handle.free();
        throw new Error("WebGPU backend requested, but navigator.gpu is unavailable");
      }
    }

    return new TinyClip(handle, mod, webgpuVision, wasmTier, {
      ...capabilities,
      webgpu: webgpuVision !== null,
    });
  }

  /** Tokenizes UTF-8 text into CLIP BPE token IDs (`[SOT] ... [EOT]`). */
  tokenize(text: string): Uint32Array {
    assertNotDisposed(this.disposed, "TinyClip");
    return this.handle.tokenize(text);
  }

  /**
   * Synchronously encodes an RGBA image (`width * height * 4` bytes) into a 512-dim
   * L2-normalized embedding on WASM CPU. Use {@link encodeImageRgbaAsync} for WebGPU acceleration.
   */
  encodeImageRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): ImageEncodeResult {
    assertNotDisposed(this.disposed, "TinyClip");
    const t0 = performance.now();
    const embedding = this.handle.encode_image_rgba(toUint8Array(rgba), width, height);
    const elapsedMs = performance.now() - t0;
    return { embedding, elapsedMs, backend: this.wasmBackend };
  }

  /**
   * Unified async image encoder running on WebGPU (`WebGpuTinyClipVisionEngine`) when active
   * and transparently falling back to WASM SIMD128 / Relaxed-SIMD otherwise.
   */
  async encodeImageRgbaAsync(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): Promise<ImageEncodeResult> {
    assertNotDisposed(this.disposed, "TinyClip");
    if (this.webgpuVision) {
      const t0 = performance.now();
      const embedding = await this.webgpuVision.encodeImageRgba(rgba, width, height);
      const elapsedMs = performance.now() - t0;
      return { embedding, elapsedMs, backend: "webgpu" };
    }
    return this.encodeImageRgba(rgba, width, height);
  }

  /** Encodes UTF-8 text into a 512-dim L2-normalized joint embedding. */
  encodeText(text: string): TextEncodeResult {
    assertNotDisposed(this.disposed, "TinyClip");
    const tokenCount = this.handle.tokenize(text).length;
    const t0 = performance.now();
    const embedding = this.handle.encode_text(text);
    const elapsedMs = performance.now() - t0;
    return { embedding, tokenCount, elapsedMs, backend: this.wasmBackend };
  }

  /** Computes cosine similarity between two L2-normalized embeddings. */
  cosineSimilarity(a: Float32Array, b: Float32Array): number {
    return this.mod.WasmTinyClip.cosine_similarity(a, b);
  }

  private rankLabelsFromImageEmbedding(
    imgRes: ImageEncodeResult,
    labels: readonly string[],
  ): ZeroShotResult {
    const cleanLabels = labels.map((l) => l.trim()).filter((l) => l.length > 0);
    const t0 = performance.now();
    const textEmbeddings = cleanLabels.map((l) => this.handle.encode_text(l));
    const similarities = textEmbeddings.map((te) =>
      this.mod.WasmTinyClip.cosine_similarity(imgRes.embedding, te),
    );
    const probabilities = this.handle.zero_shot_from_embedding(
      imgRes.embedding,
      cleanLabels.join("\n"),
    );
    const textElapsedMs = performance.now() - t0;

    const ranked: ZeroShotScore[] = cleanLabels
      .map((label, i) => ({
        label,
        probability: probabilities[i] ?? 0,
        similarity: similarities[i] ?? 0,
      }))
      .sort((a, b) => b.probability - a.probability);

    return {
      ranked,
      probabilities,
      imageEmbedding: imgRes.embedding,
      imageElapsedMs: imgRes.elapsedMs,
      textElapsedMs,
      totalElapsedMs: imgRes.elapsedMs + textElapsedMs,
      backend: imgRes.backend,
    };
  }

  /**
   * Synchronously performs zero-shot image classification on WASM CPU over `labels`.
   */
  zeroShotClassifyRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    labels: readonly string[],
  ): ZeroShotResult {
    assertNotDisposed(this.disposed, "TinyClip");
    const imgRes = this.encodeImageRgba(rgba, width, height);
    return this.rankLabelsFromImageEmbedding(imgRes, labels);
  }

  /**
   * Performs zero-shot image classification using WebGPU vision encoding when available
   * (transparently falling back to WASM otherwise).
   */
  async zeroShotClassifyRgbaAsync(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    labels: readonly string[],
  ): Promise<ZeroShotResult> {
    assertNotDisposed(this.disposed, "TinyClip");
    const imgRes = await this.encodeImageRgbaAsync(rgba, width, height);
    return this.rankLabelsFromImageEmbedding(imgRes, labels);
  }

  /**
   * Computes zero-shot classification probabilities against an already-encoded image embedding
   * (fast re-ranking when the user edits candidate labels without changing the image).
   */
  zeroShotFromEmbedding(
    imageEmbedding: Float32Array,
    labels: readonly string[],
  ): { ranked: ZeroShotScore[]; probabilities: Float32Array; elapsedMs: number } {
    assertNotDisposed(this.disposed, "TinyClip");
    const cleanLabels = labels.map((l) => l.trim()).filter((l) => l.length > 0);
    const t0 = performance.now();
    const probabilities = this.handle.zero_shot_from_embedding(
      imageEmbedding,
      cleanLabels.join("\n"),
    );
    const ranked: ZeroShotScore[] = cleanLabels
      .map((label, i) => {
        const te = this.handle.encode_text(label);
        return {
          label,
          probability: probabilities[i] ?? 0,
          similarity: this.mod.WasmTinyClip.cosine_similarity(imageEmbedding, te),
        };
      })
      .sort((a, b) => b.probability - a.probability);
    const elapsedMs = performance.now() - t0;
    return { ranked, probabilities, elapsedMs };
  }

  /** Releases underlying GPU and WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.webgpuVision?.dispose();
    this.handle.free();
  }
}
