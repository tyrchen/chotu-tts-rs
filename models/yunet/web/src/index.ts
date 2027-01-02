import { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant } from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type ActiveYuNetBackend = "wasm-relaxed-simd" | "wasm-simd128";

export const LANDMARK_NAMES = [
  "right_eye",
  "left_eye",
  "nose",
  "right_mouth",
  "left_mouth",
] as const;

export type YuNetLandmarkPoint = [number, number];

export interface YuNetFace {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  /** `[right_eye, left_eye, nose, right_mouth, left_mouth]` in pixel coordinates. */
  landmarks: [
    YuNetLandmarkPoint,
    YuNetLandmarkPoint,
    YuNetLandmarkPoint,
    YuNetLandmarkPoint,
    YuNetLandmarkPoint,
  ];
}

export interface YuNetDetectResult {
  faces: YuNetFace[];
  width: number;
  height: number;
  elapsedMs: number;
  fps: number;
  backend: ActiveYuNetBackend;
}

export interface YuNetOptions {
  /** Pre-loaded `.ynet` binary checkpoint (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to `yunet_2023mar_fp16.ynet`. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `yunet_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for a relaxed-SIMD WASM variant if provided. */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

interface WasmYuNetHandle {
  detect_rgba(
    rgba: Uint8Array,
    w: number,
    h: number,
    scoreThresh: number,
    nmsThresh: number,
  ): string;
  free(): void;
}

interface WasmYuNetModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmYuNet: {
    new (bytes: Uint8Array): WasmYuNetHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for OpenCV YuNet real-time face detection and 5-point facial
 * landmark localization powered by pure-Rust `wasm32+simd128` (`yunet-core`).
 */
export class YuNetDetector {
  private handle: WasmYuNetHandle;
  public readonly backend: ActiveYuNetBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmYuNetHandle,
    backend: ActiveYuNetBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Loads `.ynet` FP16 weights and initializes the WASM SIMD128 detector. */
  static async create(options: YuNetOptions = {}): Promise<YuNetDetector> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/yunet_2023mar_fp16.ynet`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch YuNet weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/yunet_core.js" as string)) as WasmYuNetModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmYuNet(bytes);
    const caps = JSON.parse(mod.WasmYuNet.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveYuNetBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new YuNetDetector(handle, backend, caps);
  }

  /** Runs face + 5-landmark detection on an RGBA image buffer (`width × height × 4`). */
  detectRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    scoreThresh = 0.6,
    nmsThresh = 0.3,
  ): YuNetDetectResult {
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    const json = this.handle.detect_rgba(view, width, height, scoreThresh, nmsThresh);
    const elapsedMs = performance.now() - t0;
    const faces = JSON.parse(json) as YuNetFace[];
    const fps = elapsedMs > 0 ? 1000 / elapsedMs : 0;
    return { faces, width, height, elapsedMs, fps, backend: this.backend };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
