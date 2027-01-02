import {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";
import { type DepthColormap, colorizeDepthToRgba, sampleColormap } from "./colormap";

export {
  colorizeDepthToRgba,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  sampleColormap,
  type DepthColormap,
};

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type ActiveDepthBackend = "wasm-relaxed-simd" | "wasm-simd128";

export interface DepthAnythingOptions {
  /** Pre-loaded `.dpt` (`DPT2` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.dpt` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `depth_anything_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for `depth_anything_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface DepthResult {
  /** Relative inverse depth `[height * width]` (larger values = closer surfaces). */
  depth: Float32Array;
  minDepth: number;
  maxDepth: number;
  width: number;
  height: number;
  elapsedMs: number;
  backend: ActiveDepthBackend;
}

interface WasmDepthAnythingHandle {
  readonly patch_size: number;
  predict_rgba(rgba: Uint8Array, width: number, height: number): Float32Array;
  free(): void;
}

interface WasmDepthAnythingModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmDepthAnything: {
    new (dptBytes: Uint8Array): WasmDepthAnythingHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for `Depth-Anything-V2-Small` monocular 3D depth estimation
 * powered by pure-Rust WASM SIMD128 / Relaxed-SIMD (`tensa-cpu-kernels`).
 */
export class DepthAnythingEstimator {
  private handle: WasmDepthAnythingHandle;
  public readonly patchSize: number;
  public readonly backend: ActiveDepthBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmDepthAnythingHandle,
    backend: ActiveDepthBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.patchSize = handle.patch_size;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` when supported) and loads `.dpt` weights. */
  static async create(options: DepthAnythingOptions = {}): Promise<DepthAnythingEstimator> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/depth_anything_v2_small_q4.dpt`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch Depth Anything weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import(
      "../wasm/depth_anything_core.js" as string
    )) as WasmDepthAnythingModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmDepthAnything(bytes);
    const caps = JSON.parse(mod.WasmDepthAnything.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveDepthBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new DepthAnythingEstimator(handle, backend, caps);
  }

  /**
   * Estimates a `[height * width]` relative inverse-depth map from an RGBA buffer.
   * `width` and `height` must be positive multiples of `14` (e.g. `196`, `224`, `280`, `518`).
   */
  predictRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): DepthResult {
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    const depth = this.handle.predict_rgba(view, width, height);
    const elapsedMs = performance.now() - t0;

    let minDepth = Infinity;
    let maxDepth = -Infinity;
    for (let i = 0; i < depth.length; i++) {
      const v = depth[i]!;
      if (v < minDepth) minDepth = v;
      if (v > maxDepth) maxDepth = v;
    }
    return {
      depth,
      minDepth: Number.isFinite(minDepth) ? minDepth : 0,
      maxDepth: Number.isFinite(maxDepth) ? maxDepth : 0,
      width,
      height,
      elapsedMs,
      backend: this.backend,
    };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
