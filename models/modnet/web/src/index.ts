import {
  WebGpuModnetEngine,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { WebGpuModnetEngine, isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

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
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for `modnet_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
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
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const precision = options.precision ?? "i8";
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/modnet_${precision}.mnet`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch MODNet weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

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

    const mod = (await import("../wasm/modnet_core.js" as string)) as WasmModnetModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmModnet(bytes);
    const caps = JSON.parse(mod.WasmModnet.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveModnetBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new ModnetMatter(handle, null, backend, caps);
  }

  /** Synchronous WASM prediction (throws if active backend is async `"webgpu"` — use `predictRgbaAsync`). */
  predictRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): MatteResult {
    if (!this.wasmHandle) {
      throw new Error("Active MODNet backend is WebGPU; call predictRgbaAsync() instead");
    }
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    const alpha = this.wasmHandle.predict_rgba(view, width, height);
    return { alpha, width, height, elapsedMs: performance.now() - t0, backend: this.backend };
  }

  /** Unified async prediction running on WebGPU or WASM seamlessly. */
  async predictRgbaAsync(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): Promise<MatteResult> {
    if (this.webgpuEngine) {
      const t0 = performance.now();
      const alpha = await this.webgpuEngine.predictRgba(rgba, width, height);
      return { alpha, width, height, elapsedMs: performance.now() - t0, backend: "webgpu" };
    }
    return this.predictRgba(rgba, width, height);
  }

  /** Releases underlying GPU or WASM resources. */
  dispose(): void {
    this.wasmHandle?.free();
    this.webgpuEngine?.dispose();
  }
}
