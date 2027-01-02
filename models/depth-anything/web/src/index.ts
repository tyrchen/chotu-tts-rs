import {
  WebGpuDepthAnythingEngine,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveModelBytes,
  toUint8Array,
  type WasmSource,
} from "tensa-zoo-rt-web";
import { type DepthColormap, colorizeDepthToRgba, sampleColormap } from "./colormap";

export {
  WebGpuDepthAnythingEngine,
  colorizeDepthToRgba,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  sampleColormap,
  type DepthColormap,
};

export type DepthBackendPreference = "auto" | "webgpu" | "wasm";
export type ActiveDepthBackend = "webgpu" | "wasm-relaxed-simd" | "wasm-simd128";

export interface DepthAnythingOptions {
  /** Execution backend preference (`"auto"` tries WebGPU -> Relaxed-SIMD -> SIMD128). */
  backend?: DepthBackendPreference;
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

function summarizeDepth(
  depth: Float32Array,
  width: number,
  height: number,
  elapsedMs: number,
  backend: ActiveDepthBackend,
): DepthResult {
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
    backend,
  };
}

/**
 * High-level browser/Bun SDK for `Depth-Anything-V2-Small` monocular 3D depth estimation
 * supporting tiered acceleration:
 * WebGPU Compute (Q4 Group-64 / INT8 DINOv2 ViT + DPT head) -> WASM Relaxed-SIMD -> WASM SIMD128.
 */
export class DepthAnythingEstimator {
  private wasmHandle: WasmDepthAnythingHandle | null;
  private webgpuEngine: WebGpuDepthAnythingEngine | null;
  private disposed = false;
  public readonly patchSize: number;
  public readonly backend: ActiveDepthBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    wasmHandle: WasmDepthAnythingHandle | null,
    webgpuEngine: WebGpuDepthAnythingEngine | null,
    patchSize: number,
    backend: ActiveDepthBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.wasmHandle = wasmHandle;
    this.webgpuEngine = webgpuEngine;
    this.patchSize = patchSize;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /**
   * Initializes WebGPU (when `backend` is `"auto"` or `"webgpu"` and `navigator.gpu` is
   * available) or falls back seamlessly to WASM Relaxed-SIMD / SIMD128, loading `.dpt` weights.
   */
  static async create(options: DepthAnythingOptions = {}): Promise<DepthAnythingEstimator> {
    const bytes = await resolveModelBytes({
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "depth_anything_v2_small_q4.dpt",
    });

    const pref = options.backend ?? "auto";
    if (pref === "auto" || pref === "webgpu") {
      const gpu = await WebGpuDepthAnythingEngine.create(bytes);
      if (gpu) {
        return new DepthAnythingEstimator(null, gpu, gpu.patchSize, "webgpu", {
          runtime: "tensa-zoo-rt",
          webgpu: true,
          simd128: isSimdEnabled(),
          relaxedSimd: isRelaxedSimdEnabled(),
        });
      }
      if (pref === "webgpu") {
        throw new Error("WebGPU backend requested, but navigator.gpu is unavailable");
      }
    }

    const { handle, backend, capabilities } = await initZooWasm<
      WasmDepthAnythingModule,
      WasmDepthAnythingHandle
    >({
      importGlue: () =>
        import("../wasm/depth_anything_core.js" as string) as Promise<WasmDepthAnythingModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: bytes,
      instantiate: (m, b) => new m.WasmDepthAnything(b),
    });
    const activeBackend: ActiveDepthBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new DepthAnythingEstimator(handle, null, handle.patch_size, activeBackend, capabilities);
  }

  /**
   * Synchronous WASM depth prediction (throws if active backend is async `"webgpu"` — use
   * {@link predictRgbaAsync} for unified WebGPU + WASM execution).
   * `width` and `height` must be positive multiples of `14` (e.g. `196`, `224`, `280`, `518`).
   */
  predictRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): DepthResult {
    assertNotDisposed(this.disposed, "DepthAnythingEstimator");
    if (!this.wasmHandle) {
      throw new Error(
        "Active Depth Anything backend is WebGPU; call predictRgbaAsync() instead",
      );
    }
    const t0 = performance.now();
    const depth = this.wasmHandle.predict_rgba(toUint8Array(rgba), width, height);
    return summarizeDepth(depth, width, height, performance.now() - t0, this.backend);
  }

  /**
   * Unified async depth prediction running seamlessly on WebGPU or WASM.
   * `width` and `height` must be positive multiples of `14` (e.g. `196`, `224`, `280`, `518`).
   */
  async predictRgbaAsync(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): Promise<DepthResult> {
    assertNotDisposed(this.disposed, "DepthAnythingEstimator");
    if (this.webgpuEngine) {
      const t0 = performance.now();
      const depth = await this.webgpuEngine.predictRgba(rgba, width, height);
      return summarizeDepth(depth, width, height, performance.now() - t0, "webgpu");
    }
    return this.predictRgba(rgba, width, height);
  }

  /** Releases underlying GPU or WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.wasmHandle?.free();
    this.webgpuEngine?.dispose();
  }
}
