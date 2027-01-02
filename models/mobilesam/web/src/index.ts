import {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type ActiveSamBackend = "wasm-relaxed-simd" | "wasm-simd128";

/** SAM point label: `1` = foreground, `0` = background, `2` = box top-left, `3` = box bottom-right. */
export type SamPointLabel = 0 | 1 | 2 | 3;

export interface SamPointPrompt {
  readonly x: number;
  readonly y: number;
  readonly label: SamPointLabel;
}

export interface MobileSamOptions {
  /** Pre-loaded `.msam` (`MSAM` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.msam` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `mobilesam_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for `mobilesam_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface EncodeResult {
  width: number;
  height: number;
  inputSize: number;
  elapsedMs: number;
  backend: ActiveSamBackend;
}

export interface DecodeResult {
  /** Soft alpha mask `[height * width]` in `[0.0, 1.0]` (`>= 0.5` is foreground). */
  mask: Float32Array;
  width: number;
  height: number;
  iouScore: number;
  elapsedMs: number;
  backend: ActiveSamBackend;
}

interface WasmMobileSamHandle {
  readonly input_size: number;
  readonly last_iou_score: number;
  encode_image_rgba(rgba: Uint8Array, w: number, h: number): void;
  decode_points(
    pointsXyFlat: Float32Array,
    labels: Float32Array,
    outW: number,
    outH: number,
  ): Float32Array;
  free(): void;
}

interface WasmMobileSamModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmMobileSam: {
    new (msamBytes: Uint8Array): WasmMobileSamHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for MobileSAM (`TinyViT-5M` + SAM Prompt Encoder + Two-Way
 * Transformer Mask Decoder) powered by pure-Rust WASM SIMD128 / Relaxed-SIMD (`tensa-cpu-kernels`).
 */
export class MobileSamSegmenter {
  private handle: WasmMobileSamHandle;
  private imageW = 0;
  private imageH = 0;
  public readonly inputSize: number;
  public readonly backend: ActiveSamBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmMobileSamHandle,
    backend: ActiveSamBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.inputSize = handle.input_size;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` when supported) and loads `.msam` weights. */
  static async create(options: MobileSamOptions = {}): Promise<MobileSamSegmenter> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/mobilesam_q4.msam`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch MobileSAM weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/mobilesam_core.js" as string)) as WasmMobileSamModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmMobileSam(bytes);
    const caps = JSON.parse(mod.WasmMobileSam.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveSamBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new MobileSamSegmenter(handle, backend, caps);
  }

  /**
   * Encodes an RGBA image once through `TinyViT-5M` and caches its embedding for instant
   * interactive point/box decoding.
   */
  encodeImageRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): EncodeResult {
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    this.handle.encode_image_rgba(view, width, height);
    const elapsedMs = performance.now() - t0;
    this.imageW = width;
    this.imageH = height;
    return {
      width,
      height,
      inputSize: this.inputSize,
      elapsedMs,
      backend: this.backend,
    };
  }

  /**
   * Decodes one or more point/box prompts against the cached image embedding (`< 20 ms`).
   */
  decodePoints(
    points: readonly SamPointPrompt[],
    outWidth = this.imageW,
    outHeight = this.imageH,
  ): DecodeResult {
    const xy = new Float32Array(points.length * 2);
    const labels = new Float32Array(points.length);
    for (let i = 0; i < points.length; i++) {
      const pt = points[i]!;
      xy[i * 2] = pt.x;
      xy[i * 2 + 1] = pt.y;
      labels[i] = pt.label;
    }
    const t0 = performance.now();
    const mask = this.handle.decode_points(xy, labels, outWidth, outHeight);
    const elapsedMs = performance.now() - t0;
    return {
      mask,
      width: outWidth,
      height: outHeight,
      iouScore: this.handle.last_iou_score,
      elapsedMs,
      backend: this.backend,
    };
  }

  /** Convenience helper for box prompts `[x0, y0, x1, y1]` in original image pixel coords. */
  decodeBox(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    outWidth = this.imageW,
    outHeight = this.imageH,
  ): DecodeResult {
    return this.decodePoints(
      [
        { x: Math.min(x0, x1), y: Math.min(y0, y1), label: 2 },
        { x: Math.max(x0, x1), y: Math.max(y0, y1), label: 3 },
      ],
      outWidth,
      outHeight,
    );
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}

/** Composites a translucent tinted segmentation mask overlay onto an RGBA image buffer. */
export function overlayMaskOnRgba(
  srcRgba: Uint8Array | Uint8ClampedArray,
  mask: Float32Array,
  tintRgb: readonly [number, number, number] = [34, 211, 238],
  opacity = 0.45,
  threshold = 0.5,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(srcRgba.length);
  const [tr, tg, tb] = tintRgb;
  const n = mask.length;
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const m = mask[i] ?? 0;
    if (m >= threshold) {
      const a = opacity;
      out[p] = Math.round((srcRgba[p] ?? 0) * (1 - a) + tr * a);
      out[p + 1] = Math.round((srcRgba[p + 1] ?? 0) * (1 - a) + tg * a);
      out[p + 2] = Math.round((srcRgba[p + 2] ?? 0) * (1 - a) + tb * a);
    } else {
      out[p] = srcRgba[p] ?? 0;
      out[p + 1] = srcRgba[p + 1] ?? 0;
      out[p + 2] = srcRgba[p + 2] ?? 0;
    }
    out[p + 3] = 255;
  }
  return out;
}

/** Extracts a transparent PNG cutout RGBA buffer using the soft segmentation alpha mask. */
export function extractCutoutRgba(
  srcRgba: Uint8Array | Uint8ClampedArray,
  mask: Float32Array,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(srcRgba.length);
  const n = mask.length;
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const a = Math.max(0, Math.min(1, mask[i] ?? 0));
    out[p] = srcRgba[p] ?? 0;
    out[p + 1] = srcRgba[p + 1] ?? 0;
    out[p + 2] = srcRgba[p + 2] ?? 0;
    out[p + 3] = Math.round(a * 255);
  }
  return out;
}
