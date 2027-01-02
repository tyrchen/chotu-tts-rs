import {
  WebGpuModnetEngine,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  resolveModelBytes,
  toUint8Array,
  type WasmSource,
} from "tensa-zoo-rt-web";

export { WebGpuModnetEngine, isRelaxedSimdEnabled, isSimdEnabled };

export type ModnetPrecision = "i8" | "fp16";
export type ModnetBackendPreference = "auto" | "webgpu" | "wasm";
export type ActiveModnetBackend = "webgpu" | "wasm-relaxed-simd" | "wasm-simd128";

export interface ModnetOptions {
  /** Weight precision (`"i8"` = 6.25 MiB compact, `"fp16"` = 12.4 MiB). */
  precision?: ModnetPrecision;
  /** Execution backend preference (`"auto"` tries WebGPU -> Relaxed-SIMD -> SIMD128). */
  backend?: ModnetBackendPreference;
  /** Pre-loaded `.mnet` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.mnet` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `modnet_core_bg.wasm`. */
  wasmUrl?: WasmSource;
  /** Optional explicit URL for `modnet_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
}

export interface MatteResult {
  /** Alpha matte `[height * width]` in `[0.0, 1.0]`. */
  alpha: Float32Array;
  width: number;
  height: number;
  elapsedMs: number;
  backend: ActiveModnetBackend;
}

interface WasmModnetHandle {
  predict_rgba(rgba: Uint8Array, width: number, height: number): Float32Array;
  free(): void;
}

interface WasmModnetModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmModnet: {
    new (mnetBytes: Uint8Array): WasmModnetHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for MODNet portrait matting supporting tiered acceleration:
 * WebGPU (~60 FPS) -> WASM Relaxed-SIMD (Winograd + 4x8 packed FMA) -> WASM SIMD128.
 */
export class ModnetMatter {
  private wasmHandle: WasmModnetHandle | null;
  private webgpuEngine: WebGpuModnetEngine | null;
  private disposed = false;
  public readonly backend: ActiveModnetBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    wasmHandle: WasmModnetHandle | null,
    webgpuEngine: WebGpuModnetEngine | null,
    backend: ActiveModnetBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.wasmHandle = wasmHandle;
    this.webgpuEngine = webgpuEngine;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Initializes WebGPU (when available & enabled) or WASM (auto-selecting `+relaxed-simd`). */
  static async create(options: ModnetOptions = {}): Promise<ModnetMatter> {
    const precision = options.precision ?? "i8";
    const bytes = await resolveModelBytes({
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: `modnet_${precision}.mnet`,
    });

    const pref = options.backend ?? "auto";
    if (pref === "auto" || pref === "webgpu") {
      const gpu = await WebGpuModnetEngine.create(bytes);
      if (gpu) {
        return new ModnetMatter(null, gpu, "webgpu", {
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
      WasmModnetModule,
      WasmModnetHandle
    >({
      importGlue: () => import("../wasm/modnet_core.js" as string) as Promise<WasmModnetModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: bytes,
      instantiate: (m, b) => new m.WasmModnet(b),
    });
    const activeBackend: ActiveModnetBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new ModnetMatter(handle, null, activeBackend, capabilities);
  }

  /** Synchronous WASM prediction (throws if active backend is async `"webgpu"` — use `predictRgbaAsync`). */
  predictRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): MatteResult {
    assertNotDisposed(this.disposed, "ModnetMatter");
    if (!this.wasmHandle) {
      throw new Error("Active MODNet backend is WebGPU; call predictRgbaAsync() instead");
    }
    const t0 = performance.now();
    const alpha = this.wasmHandle.predict_rgba(toUint8Array(rgba), width, height);
    return { alpha, width, height, elapsedMs: performance.now() - t0, backend: this.backend };
  }

  /** Unified async prediction running on WebGPU or WASM seamlessly. */
  async predictRgbaAsync(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): Promise<MatteResult> {
    assertNotDisposed(this.disposed, "ModnetMatter");
    if (this.webgpuEngine) {
      const t0 = performance.now();
      const alpha = await this.webgpuEngine.predictRgba(rgba, width, height);
      return { alpha, width, height, elapsedMs: performance.now() - t0, backend: "webgpu" };
    }
    return this.predictRgba(rgba, width, height);
  }

  /** Releases underlying GPU or WASM resources. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.wasmHandle?.free();
    this.webgpuEngine?.dispose();
  }
}
