import { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant } from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type YoloxPrecision = "i8" | "fp16";
export type ActiveYoloxBackend = "wasm-relaxed-simd" | "wasm-simd128";

export interface YoloxNanoOptions {
  /** Weight precision (`"i8"` = 0.90 MiB compact, `"fp16"` = 1.76 MiB). */
  precision?: YoloxPrecision;
  /** Pre-loaded `.yolox` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.yolox` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `yolox_nano_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for `yolox_nano_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface YoloxDetection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
  label: string;
}

export interface YoloxDetectResult {
  detections: YoloxDetection[];
  width: number;
  height: number;
  elapsedMs: number;
  backend: ActiveYoloxBackend;
}

interface WasmYoloxHandle {
  detect_rgba(
    rgba: Uint8Array,
    width: number,
    height: number,
    confThresh: number,
    nmsThresh: number,
  ): Float32Array;
  free(): void;
}

interface WasmYoloxModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmYoloxNano: {
    new (yoloxBytes: Uint8Array): WasmYoloxHandle;
    capabilities_json(): string;
    class_name(classId: number): string;
  };
}

/**
 * High-level browser/Bun SDK for YOLOX-Nano 80-class COCO object detection powered by
 * pure-Rust WASM (auto-selecting `+relaxed-simd` FMA when supported).
 */
export class YoloxNanoDetector {
  private handle: WasmYoloxHandle;
  private classNameFn: (classId: number) => string;
  public readonly backend: ActiveYoloxBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmYoloxHandle,
    classNameFn: (classId: number) => string,
    backend: ActiveYoloxBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.classNameFn = classNameFn;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Loads `.yolox` weights and initializes the WASM SIMD128 / Relaxed-SIMD detector. */
  static async create(options: YoloxNanoOptions = {}): Promise<YoloxNanoDetector> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const precision = options.precision ?? "i8";
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/yolox_nano_${precision}.yolox`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch YOLOX-Nano weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/yolox_nano_core.js" as string)) as WasmYoloxModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmYoloxNano(bytes);
    const caps = JSON.parse(mod.WasmYoloxNano.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveYoloxBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new YoloxNanoDetector(handle, (id) => mod.WasmYoloxNano.class_name(id), backend, caps);
  }

  /** Runs 80-class COCO object detection on an RGBA image buffer. */
  detectRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    confThresh = 0.25,
    nmsThresh = 0.45,
  ): YoloxDetectResult {
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    const flat = this.handle.detect_rgba(view, width, height, confThresh, nmsThresh);
    const elapsedMs = performance.now() - t0;

    const detections: YoloxDetection[] = [];
    for (let i = 0; i + 5 < flat.length; i += 6) {
      const classId = Math.round(flat[i + 5]!);
      detections.push({
        x1: flat[i]!,
        y1: flat[i + 1]!,
        x2: flat[i + 2]!,
        y2: flat[i + 3]!,
        score: flat[i + 4]!,
        classId,
        label: this.classNameFn(classId),
      });
    }
    return { detections, width, height, elapsedMs, backend: this.backend };
  }

  /** Returns the COCO class name for a numeric class ID (`0..80`). */
  className(classId: number): string {
    return this.classNameFn(classId);
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
