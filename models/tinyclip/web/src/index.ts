import {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type ActiveTinyClipBackend = "wasm-relaxed-simd" | "wasm-simd128";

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

export interface TinyClipOptions {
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
 */
export class TinyClip {
  private handle: WasmTinyClipHandle;
  private mod: WasmTinyClipModule;
  public readonly embeddingDim: number;
  public readonly imageSize: number;
  public readonly logitScale: number;
  public readonly backend: ActiveTinyClipBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmTinyClipHandle,
    mod: WasmTinyClipModule,
    backend: ActiveTinyClipBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.mod = mod;
    this.embeddingDim = handle.embedding_dim;
    this.imageSize = handle.image_size;
    this.logitScale = handle.logit_scale;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` when supported) and loads `.tclip` weights. */
  static async create(options: TinyClipOptions = {}): Promise<TinyClip> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/tinyclip_vit8m_q4.tclip`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch TinyCLIP weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/tinyclip_core.js" as string)) as WasmTinyClipModule;
    let wasmInput: WasmInput | undefined = options.wasmUrl;
    if (options.wasmUrl !== undefined) {
      wasmInput = resolveOptimalWasmUrl(options.wasmUrl, options.relaxedWasmUrl);
    } else if (options.relaxedWasmUrl !== undefined && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmTinyClip(bytes);
    const caps = JSON.parse(mod.WasmTinyClip.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveTinyClipBackend = caps.relaxedSimd
      ? "wasm-relaxed-simd"
      : "wasm-simd128";
    return new TinyClip(handle, mod, backend, caps);
  }

  /** Tokenizes UTF-8 text into CLIP BPE token IDs (`[SOT] ... [EOT]`). */
  tokenize(text: string): Uint32Array {
    return this.handle.tokenize(text);
  }

  /** Encodes an RGBA image (`width * height * 4` bytes) into a 512-dim L2-normalized embedding. */
  encodeImageRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): ImageEncodeResult {
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    const embedding = this.handle.encode_image_rgba(view, width, height);
    const elapsedMs = performance.now() - t0;
    return { embedding, elapsedMs, backend: this.backend };
  }

  /** Encodes UTF-8 text into a 512-dim L2-normalized joint embedding. */
  encodeText(text: string): TextEncodeResult {
    const tokenCount = this.handle.tokenize(text).length;
    const t0 = performance.now();
    const embedding = this.handle.encode_text(text);
    const elapsedMs = performance.now() - t0;
    return { embedding, tokenCount, elapsedMs, backend: this.backend };
  }

  /** Computes cosine similarity between two L2-normalized embeddings. */
  cosineSimilarity(a: Float32Array, b: Float32Array): number {
    return this.mod.WasmTinyClip.cosine_similarity(a, b);
  }

  /**
   * Performs zero-shot image classification over `labels` using the learned CLIP temperature.
   * Returns both original-order softmax probabilities and descending-probability ranked entries.
   */
  zeroShotClassifyRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    labels: readonly string[],
  ): ZeroShotResult {
    const cleanLabels = labels.map((l) => l.trim()).filter((l) => l.length > 0);
    const imgRes = this.encodeImageRgba(rgba, width, height);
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
      backend: this.backend,
    };
  }

  /**
   * Computes zero-shot classification probabilities against an already-encoded image embedding
   * (fast re-ranking when the user edits candidate labels without changing the image).
   */
  zeroShotFromEmbedding(
    imageEmbedding: Float32Array,
    labels: readonly string[],
  ): { ranked: ZeroShotScore[]; probabilities: Float32Array; elapsedMs: number } {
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

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
