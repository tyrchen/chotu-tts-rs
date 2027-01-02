import {
  WasmWorkerPool,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export interface CamPlusPlusOptions {
  /** Pre-loaded `.camp` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.camp` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `campplus_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface EmbeddingResult {
  /** Unit L2-normalized voiceprint embedding vector. */
  embedding: Float32Array;
  /** Embedding dimensionality (`512` for WeSpeaker VoxCeleb CAM++). */
  dim: number;
  /** Input audio duration in seconds. */
  durationSec: number;
  /** End-to-end wall-clock inference latency in milliseconds. */
  latencyMs: number;
}

export interface VerificationResult {
  /** Cosine similarity in `[-1.0, 1.0]`. */
  similarity: number;
  /** Decision threshold applied (`0.45` by default). */
  threshold: number;
  /** `true` when `similarity >= threshold`. */
  isSameSpeaker: boolean;
  /** Unit L2-normalized embedding of clip A. */
  embeddingA: Float32Array;
  /** Unit L2-normalized embedding of clip B. */
  embeddingB: Float32Array;
  /** Latency in ms for clip A. */
  latencyAMs: number;
  /** Latency in ms for clip B. */
  latencyBMs: number;
}

interface WasmCamPlusPlusHandle {
  readonly sample_rate: number;
  readonly embedding_dim: number;
  extract_embedding(pcm16k: Float32Array): Float32Array;
  extract_embedding_from_fbank(fbankT80: Float32Array, numFrames: number): Float32Array;
  free(): void;
}

interface WasmCamPlusPlusClass {
  new (campBytes: Uint8Array): WasmCamPlusPlusHandle;
  capabilities_json(): string;
  cosine_similarity(a: Float32Array, b: Float32Array): number;
}

interface WasmCamPlusPlusModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmCamPlusPlus: WasmCamPlusPlusClass;
}

/**
 * High-level browser/Bun SDK for **CAM++** (`Wespeaker/wespeaker-voxceleb-campplus`, Apache-2.0)
 * speaker verification and voiceprint embedding powered by pure-Rust WASM SIMD128 / Relaxed-SIMD.
 */
export class CamPlusPlusEncoder {
  private handle: WasmCamPlusPlusHandle;
  private wasmClass: WasmCamPlusPlusClass;
  public readonly sampleRate: number;
  public readonly embeddingDim: number;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmCamPlusPlusHandle,
    wasmClass: WasmCamPlusPlusClass,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.wasmClass = wasmClass;
    this.sampleRate = handle.sample_rate;
    this.embeddingDim = handle.embedding_dim;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.camp` weights. */
  static async create(options: CamPlusPlusOptions = {}): Promise<CamPlusPlusEncoder> {
    const mod = (await import("../wasm/campplus_core.js" as string)) as WasmCamPlusPlusModule;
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
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/campplus_voxceleb_i8.camp`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch CAM++ weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const handle = new mod.WasmCamPlusPlus(bytes);
    const caps = JSON.parse(mod.WasmCamPlusPlus.capabilities_json()) as Record<string, unknown>;
    return new CamPlusPlusEncoder(handle, mod.WasmCamPlusPlus, caps);
  }

  /** Extracts a unit L2-normalized voiceprint embedding directly from 16 kHz mono PCM. */
  extractEmbedding(pcm16k: Float32Array): Float32Array {
    return this.handle.extract_embedding(pcm16k);
  }

  /** Extracts a unit L2-normalized voiceprint embedding along with latency telemetry. */
  extractEmbeddingWithStats(pcm16k: Float32Array): EmbeddingResult {
    const t0 = performance.now();
    const embedding = this.handle.extract_embedding(pcm16k);
    const latencyMs = performance.now() - t0;
    return {
      embedding,
      dim: embedding.length,
      durationSec: pcm16k.length / this.sampleRate,
      latencyMs,
    };
  }

  /** Extracts a unit L2-normalized voiceprint from precomputed `[numFrames, 80]` Kaldi fbank. */
  extractEmbeddingFromFbank(fbankT80: Float32Array, numFrames: number): Float32Array {
    return this.handle.extract_embedding_from_fbank(fbankT80, numFrames);
  }

  /** Computes cosine similarity in `[-1.0, 1.0]` between two voiceprint embeddings via WASM. */
  cosineSimilarity(a: Float32Array, b: Float32Array): number {
    return this.wasmClass.cosine_similarity(a, b);
  }

  /** Verifies whether two 16 kHz mono audio clips belong to the same speaker. */
  verify(pcmA: Float32Array, pcmB: Float32Array, threshold = 0.45): VerificationResult {
    const resA = this.extractEmbeddingWithStats(pcmA);
    const resB = this.extractEmbeddingWithStats(pcmB);
    const similarity = this.cosineSimilarity(resA.embedding, resB.embedding);
    return {
      similarity,
      threshold,
      isSameSpeaker: similarity >= threshold,
      embeddingA: resA.embedding,
      embeddingB: resB.embedding,
      latencyAMs: resA.latencyMs,
      latencyBMs: resB.latencyMs,
    };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
