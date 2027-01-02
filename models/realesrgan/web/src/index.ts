import {
  WebGpuRealEsrganEngine,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  mergeImageTilesRgba,
  selectWasmVariant,
  splitImageTilesRgba,
  type ProcessedImageTile,
} from "tensa-zoo-rt-web";

export { WebGpuRealEsrganEngine, isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type RealEsrganPrecision = "i8" | "fp16";
export type RealEsrganBackendPreference = "auto" | "webgpu" | "wasm";
export type ActiveRealEsrganBackend = "webgpu" | "wasm-relaxed-simd" | "wasm-simd128";

export interface RealEsrganOptions {
  /** Weight precision (`"i8"` = 1.23 MiB group-36 INT8, `"fp16"` = 2.32 MiB). */
  precision?: RealEsrganPrecision;
  /** Execution backend preference (`"auto"` tries WebGPU -> Relaxed-SIMD -> SIMD128). */
  preferredBackend?: RealEsrganBackendPreference;
  /** Pre-loaded `.esr` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.esr` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `realesrgan_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for `realesrgan_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface UpscaleOptions {
  /** Tile core width/height in LR pixels (`64` by default, `0` disables tiling). */
  tileSize?: number;
  /** Context padding around interior tile borders (`8` by default). */
  tilePad?: number;
}

export interface UpscaleTileProgress {
  /** Number of tiles finished so far (`1..total`). */
  readonly completed: number;
  /** Total number of tiles for the input image. */
  readonly total: number;
}

export interface UpscaleTiledOptions {
  /** Tile core width/height in LR pixels (`64` by default, `<= 0` disables tiling). */
  tileSize?: number;
  /** Context overlap around interior tile borders in LR pixels (`8` by default). */
  overlap?: number;
  /** Optional progress callback invoked after each tile completes. */
  onProgress?: (progress: UpscaleTileProgress) => void;
}

export interface UpscaleResult {
  /** Upscaled RGBA8 pixels (`[width * height * 4]`). */
  rgba: Uint8Array;
  width: number;
  height: number;
  inputWidth: number;
  inputHeight: number;
  scale: number;
  elapsedMs: number;
  backend: ActiveRealEsrganBackend;
}

interface WasmRealEsrganHandle {
  upscale_factor(): number;
  upscale_rgba(rgba: Uint8Array, width: number, height: number): Uint8Array;
  upscale_rgba_tiled(
    rgba: Uint8Array,
    width: number,
    height: number,
    tileSize: number,
    tilePad: number,
  ): Uint8Array;
  free(): void;
}

interface WasmRealEsrganModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmRealEsrgan: {
    new (esrBytes: Uint8Array): WasmRealEsrganHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for Real-ESRGAN General x4v3 (`SRVGGNetCompact`, 4× real-world
 * super-resolution) supporting tiered acceleration:
 * WebGPU Compute (34-layer single-submit WGSL pipeline) -> WASM Relaxed-SIMD Winograd -> WASM SIMD128.
 */
export class RealEsrganUpscaler {
  private handle: WasmRealEsrganHandle | null;
  private webgpuEngine: WebGpuRealEsrganEngine | null;
  public readonly scale: number;
  public readonly backend: ActiveRealEsrganBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmRealEsrganHandle | null,
    webgpuEngine: WebGpuRealEsrganEngine | null,
    scale: number,
    backend: ActiveRealEsrganBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.webgpuEngine = webgpuEngine;
    this.scale = scale;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /**
   * Loads `.esr` weights and initializes WebGPU (when `preferredBackend` is `"auto"` or
   * `"webgpu"` and supported) or falls back cleanly to WASM Relaxed-SIMD / SIMD128.
   */
  static async create(options: RealEsrganOptions = {}): Promise<RealEsrganUpscaler> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const precision = options.precision ?? "i8";
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/realesrgan_general_x4v3_${precision}.esr`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch Real-ESRGAN weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const pref = options.preferredBackend ?? "auto";
    if (pref === "auto" || pref === "webgpu") {
      const gpu = await WebGpuRealEsrganEngine.create(bytes);
      if (gpu) {
        return new RealEsrganUpscaler(null, gpu, gpu.scale, "webgpu", {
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

    const mod = (await import("../wasm/realesrgan_core.js" as string)) as WasmRealEsrganModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmRealEsrgan(bytes);
    const scale = handle.upscale_factor();
    const caps = JSON.parse(mod.WasmRealEsrgan.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveRealEsrganBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new RealEsrganUpscaler(handle, null, scale, backend, caps);
  }

  /**
   * Synchronous WASM RGBA8 upscaling (`4×`). Throws if the active backend is async `"webgpu"` —
   * use {@link upscaleRgbaAsync} or {@link upscaleRgbaTiled} for unified WebGPU + WASM execution.
   */
  upscaleRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    options?: UpscaleOptions,
  ): UpscaleResult {
    if (!this.handle) {
      throw new Error(
        "Active Real-ESRGAN backend is WebGPU; call upscaleRgbaAsync() or upscaleRgbaTiled() instead",
      );
    }
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    const out =
      options && (options.tileSize !== undefined || options.tilePad !== undefined)
        ? this.handle.upscale_rgba_tiled(
            view,
            width,
            height,
            options.tileSize ?? 64,
            options.tilePad ?? 8,
          )
        : this.handle.upscale_rgba(view, width, height);
    const elapsedMs = performance.now() - t0;
    return {
      rgba: out,
      width: width * this.scale,
      height: height * this.scale,
      inputWidth: width,
      inputHeight: height,
      scale: this.scale,
      elapsedMs,
      backend: this.backend,
    };
  }

  /** Unified async RGBA8 upscaling running seamlessly on WebGPU or WASM. */
  async upscaleRgbaAsync(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    options?: UpscaleOptions,
  ): Promise<UpscaleResult> {
    if (this.webgpuEngine) {
      if (
        options?.tileSize &&
        options.tileSize > 0 &&
        (width > options.tileSize || height > options.tileSize)
      ) {
        return this.upscaleRgbaTiled(rgba, width, height, {
          tileSize: options.tileSize,
          overlap: options.tilePad ?? 8,
        });
      }
      const t0 = performance.now();
      const out = await this.webgpuEngine.upscaleRgba(rgba, width, height);
      return {
        rgba: out,
        width: width * this.scale,
        height: height * this.scale,
        inputWidth: width,
        inputHeight: height,
        scale: this.scale,
        elapsedMs: performance.now() - t0,
        backend: "webgpu",
      };
    }
    return this.upscaleRgba(rgba, width, height, options);
  }

  /**
   * Asynchronously upscales an RGBA8 image by `scale` (`4×`) using JS-orchestrated overlapping
   * tiles (`splitImageTilesRgba` + `mergeImageTilesRgba`) on either WebGPU or WASM.
   *
   * Yields to the event loop between tiles whenever an image spans multiple tiles so browser UIs
   * remain responsive and can paint incremental `onProgress` updates without requiring
   * `SharedArrayBuffer` / COOP+COEP headers.
   */
  async upscaleRgbaTiled(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    options: UpscaleTiledOptions = {},
  ): Promise<UpscaleResult> {
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const tileSize = options.tileSize ?? 64;
    const overlap = options.overlap ?? 8;
    const t0 = performance.now();

    const tiles = splitImageTilesRgba(view, width, height, { tileSize, overlap });
    const total = tiles.length;
    const processed: ProcessedImageTile[] = new Array(total);

    for (let i = 0; i < total; i++) {
      const tile = tiles[i]!;
      // Disable inner tiling because `splitImageTilesRgba` already extracted each tile with
      // its full overlap receptive-field context.
      const tileOut = this.webgpuEngine
        ? await this.webgpuEngine.upscaleRgba(tile.rgba, tile.width, tile.height)
        : this.handle!.upscale_rgba_tiled(tile.rgba, tile.width, tile.height, 0, 0);
      processed[i] = {
        tile,
        rgba: tileOut,
        width: tile.width * this.scale,
        height: tile.height * this.scale,
      };
      options.onProgress?.({ completed: i + 1, total });

      if (total > 1 && i + 1 < total) {
        await new Promise<void>((resolve) => {
          if (typeof setTimeout === "function") {
            setTimeout(resolve, 0);
          } else {
            void Promise.resolve().then(resolve);
          }
        });
      }
    }

    const outWidth = width * this.scale;
    const outHeight = height * this.scale;
    const out = mergeImageTilesRgba(processed, outWidth, outHeight, this.scale);
    const elapsedMs = performance.now() - t0;

    return {
      rgba: out,
      width: outWidth,
      height: outHeight,
      inputWidth: width,
      inputHeight: height,
      scale: this.scale,
      elapsedMs,
      backend: this.backend,
    };
  }

  /** Releases underlying WebGPU or WASM memory. */
  dispose(): void {
    this.handle?.free();
    this.webgpuEngine?.dispose();
  }
}
