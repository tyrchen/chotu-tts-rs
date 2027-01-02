import {
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  toUint8Array,
  type WasmSource,
} from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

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
  wasmUrl?: WasmSource;
  /** Optional explicit URL for a relaxed-SIMD WASM variant if provided. */
  relaxedWasmUrl?: WasmSource;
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
  private disposed = false;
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
    const { handle, backend, capabilities } = await initZooWasm<WasmYuNetModule, WasmYuNetHandle>({
      importGlue: () => import("../wasm/yunet_core.js" as string) as Promise<WasmYuNetModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "yunet_2023mar_fp16.ynet",
      instantiate: (m, bytes) => new m.WasmYuNet(bytes),
    });
    const activeBackend: ActiveYuNetBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new YuNetDetector(handle, activeBackend, capabilities);
  }

  /** Runs face + 5-landmark detection on an RGBA image buffer (`width × height × 4`). */
  detectRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    scoreThresh = 0.6,
    nmsThresh = 0.3,
  ): YuNetDetectResult {
    assertNotDisposed(this.disposed, "YuNetDetector");
    const t0 = performance.now();
    const json = this.handle.detect_rgba(toUint8Array(rgba), width, height, scoreThresh, nmsThresh);
    const elapsedMs = performance.now() - t0;
    const faces = JSON.parse(json) as YuNetFace[];
    const fps = elapsedMs > 0 ? 1000 / elapsedMs : 0;
    return { faces, width, height, elapsedMs, fps, backend: this.backend };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
