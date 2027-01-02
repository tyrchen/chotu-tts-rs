import {
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  toUint8Array,
  type WasmSource,
} from "tensa-zoo-rt-web";
import { type DepthColormap, colorizeDepthToRgba, sampleColormap } from "./colormap";

export {
  colorizeDepthToRgba,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  sampleColormap,
  type DepthColormap,
};

export type ActiveDepthBackend = "wasm-relaxed-simd" | "wasm-simd128";

export interface DepthAnythingOptions {
  /** Pre-loaded `.dpt` (`DPT2` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.dpt` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `depth_anything_core_bg.wasm`. */
  wasmUrl?: WasmSource;
  /** Optional explicit URL for `depth_anything_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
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
  private disposed = false;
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
    const { handle, backend, capabilities } = await initZooWasm<
      WasmDepthAnythingModule,
      WasmDepthAnythingHandle
    >({
      importGlue: () =>
        import("../wasm/depth_anything_core.js" as string) as Promise<WasmDepthAnythingModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "depth_anything_v2_small_q4.dpt",
      instantiate: (m, bytes) => new m.WasmDepthAnything(bytes),
    });
    const activeBackend: ActiveDepthBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new DepthAnythingEstimator(handle, activeBackend, capabilities);
  }

  /**
   * Estimates a `[height * width]` relative inverse-depth map from an RGBA buffer.
   * `width` and `height` must be positive multiples of `14` (e.g. `196`, `224`, `280`, `518`).
   */
  predictRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): DepthResult {
    assertNotDisposed(this.disposed, "DepthAnythingEstimator");
    const t0 = performance.now();
    const depth = this.handle.predict_rgba(toUint8Array(rgba), width, height);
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
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
