import { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant } from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type RealEsrganPrecision = "i8" | "fp16";
export type ActiveRealEsrganBackend = "wasm-relaxed-simd" | "wasm-simd128";

export interface RealEsrganOptions {
  /** Weight precision (`"i8"` = 1.23 MiB group-36 INT8, `"fp16"` = 2.32 MiB). */
  precision?: RealEsrganPrecision;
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
 * super-resolution) powered by pure-Rust WASM Winograd `F(2×2, 3×3)` (auto-selecting
 * `+relaxed-simd` FMA when supported).
 */
export class RealEsrganUpscaler {
  private handle: WasmRealEsrganHandle;
  public readonly scale: number;
  public readonly backend: ActiveRealEsrganBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmRealEsrganHandle,
    scale: number,
    backend: ActiveRealEsrganBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.scale = scale;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Loads `.esr` weights and initializes the WASM SIMD128 / Relaxed-SIMD upscaler. */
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
    return new RealEsrganUpscaler(handle, scale, backend, caps);
  }

  /** Upscales an RGBA8 image buffer by `scale` (`4×`) using tiled Winograd inference. */
  upscaleRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    options?: UpscaleOptions,
  ): UpscaleResult {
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

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
