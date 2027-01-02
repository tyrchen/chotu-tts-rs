import { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant } from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

/** Standard 17 COCO human body keypoint names in index order (`0..17`). */
export const COCO_KEYPOINTS = [
  "nose",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
] as const;

export type CocoKeypointName = (typeof COCO_KEYPOINTS)[number];

/** Standard 19-limb COCO skeleton connectivity pairs `[fromIdx, toIdx]`. */
export const COCO_SKELETON: readonly (readonly [number, number])[] = [
  [15, 13],
  [13, 11],
  [16, 14],
  [14, 12],
  [11, 12],
  [5, 11],
  [6, 12],
  [5, 6],
  [5, 7],
  [6, 8],
  [7, 9],
  [8, 10],
  [1, 2],
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [3, 5],
  [4, 6],
] as const;

export type RtmPosePrecision = "i8" | "fp16";
export type ActiveRtmPoseBackend = "wasm-relaxed-simd" | "wasm-simd128";

export interface RtmPoseOptions {
  /** Weight precision (`"i8"` = 3.33 MiB hybrid INT8, `"fp16"` = 6.36 MiB FP16). */
  precision?: RtmPosePrecision;
  /** Pre-loaded `.rpose` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.rpose` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `rtmpose_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for `rtmpose_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface PoseKeypoint {
  name: CocoKeypointName;
  x: number;
  y: number;
  score: number;
}

export interface PoseEstimateResult {
  keypoints: PoseKeypoint[];
  width: number;
  height: number;
  elapsedMs: number;
  backend: ActiveRtmPoseBackend;
}

interface WasmRtmPoseHandle {
  input_width(): number;
  input_height(): number;
  estimate_rgba(rgba: Uint8Array, width: number, height: number): string;
  free(): void;
}

interface WasmRtmPoseModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmRtmPose: {
    new (rposeBytes: Uint8Array): WasmRtmPoseHandle;
    capabilities_json(): string;
  };
}

/**
 * Computes the interior joint angle in degrees (`0..180`) at vertex `b` formed by segments `b->a`
 * and `b->c`. Returns `null` if any segment is degenerate.
 */
export function computeJointAngle(
  a: Pick<PoseKeypoint, "x" | "y">,
  b: Pick<PoseKeypoint, "x" | "y">,
  c: Pick<PoseKeypoint, "x" | "y">,
): number | null {
  const bax = a.x - b.x;
  const bay = a.y - b.y;
  const bcx = c.x - b.x;
  const bcy = c.y - b.y;
  const magA = Math.hypot(bax, bay);
  const magC = Math.hypot(bcx, bcy);
  if (magA < 1e-4 || magC < 1e-4) return null;
  const cos = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / (magA * magC)));
  return (Math.acos(cos) * 180) / Math.PI;
}

/**
 * High-level browser/Bun SDK for RTMPose-t 17-keypoint COCO human pose estimation powered by
 * pure-Rust WASM (auto-selecting `+relaxed-simd` FMA when supported).
 */
export class RtmPoseEstimator {
  private handle: WasmRtmPoseHandle;
  public readonly inputWidth: number;
  public readonly inputHeight: number;
  public readonly backend: ActiveRtmPoseBackend;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmRtmPoseHandle,
    backend: ActiveRtmPoseBackend,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.inputWidth = handle.input_width();
    this.inputHeight = handle.input_height();
    this.backend = backend;
    this.capabilities = capabilities;
  }

  /** Loads `.rpose` weights and initializes the WASM SIMD128 / Relaxed-SIMD pose estimator. */
  static async create(options: RtmPoseOptions = {}): Promise<RtmPoseEstimator> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const precision = options.precision ?? "i8";
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/rtmpose_t_${precision}.rpose`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch RTMPose-t weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/rtmpose_core.js" as string)) as WasmRtmPoseModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmRtmPose(bytes);
    const caps = JSON.parse(mod.WasmRtmPose.capabilities_json()) as Record<string, unknown>;
    const backend: ActiveRtmPoseBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new RtmPoseEstimator(handle, backend, caps);
  }

  /** Runs 17-keypoint COCO pose estimation on an RGBA image buffer (`width * height * 4`). */
  estimateRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): PoseEstimateResult {
    const view =
      rgba instanceof Uint8Array
        ? rgba
        : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const t0 = performance.now();
    const json = this.handle.estimate_rgba(view, width, height);
    const elapsedMs = performance.now() - t0;
    const keypoints = JSON.parse(json) as PoseKeypoint[];
    return { keypoints, width, height, elapsedMs, backend: this.backend };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
