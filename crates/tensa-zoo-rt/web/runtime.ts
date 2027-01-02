/**
 * Zero-dependency WebAssembly & WebGPU runtime capability probes and tiered accelerator
 * selection shared across all `tensa-zoo` browser SDKs (`clade:DES-605`).
 */

/** Minimal valid WASM module executing `v128.const 0` (`simd128` probe). */
const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
  0x02, 0x01, 0x00, 0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
]);

/**
 * Minimal valid WASM module executing `f32x4.relaxed_madd` (`0xfd 0x85 0x02`) and
 * `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0xfd 0x93 0x02`) to verify full Relaxed-SIMD support.
 */
const WASM_RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x01, 0x60, 0x03, 0x7b, 0x7b, 0x7b,
  0x01, 0x7b, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x14, 0x01, 0x12, 0x00, 0x20, 0x00, 0x20, 0x01, 0x20,
  0x02, 0xfd, 0x85, 0x02, 0x20, 0x01, 0x20, 0x02, 0xfd, 0x93, 0x02, 0x0b,
]);

/** Minimal valid WASM module declaring a shared memory (1 page, max 1) (`threads` probe). */
const WASM_ATOMICS_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x05, 0x04, 0x01, 0x03, 0x01, 0x01,
]);

export type AcceleratorTier =
  | "webgpu"
  | "wasm-threads-relaxed"
  | "wasm-relaxed-simd"
  | "wasm-simd128"
  | "scalar";

export interface WebGpuProbeResult {
  readonly available: boolean;
  readonly adapterName?: string;
  readonly f16Supported: boolean;
  readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupSizeX: number;
}

export interface RuntimeCapabilities {
  readonly simd128: boolean;
  readonly relaxedSimd: boolean;
  readonly sharedArrayBuffer: boolean;
  readonly wasmThreads: boolean;
  readonly hardwareConcurrency: number;
  readonly webgpu: WebGpuProbeResult;
  readonly bestTier: AcceleratorTier;
}

/** Returns `true` if the runtime validates `wasm32 + simd128`. */
export function isSimdEnabled(): boolean {
  try {
    return typeof WebAssembly !== "undefined" && WebAssembly.validate(WASM_SIMD_PROBE);
  } catch {
    return false;
  }
}

/**
 * Returns `true` if the runtime validates `wasm32 + simd128 + relaxed-simd`
 * (including hardware FMA and `i32x4.relaxed_dot_i8x16_i7x16_add_s` SDOT/VNNI).
 */
export function isRelaxedSimdEnabled(): boolean {
  try {
    return typeof WebAssembly !== "undefined" && WebAssembly.validate(WASM_RELAXED_SIMD_PROBE);
  } catch {
    return false;
  }
}

/** Returns `true` if `SharedArrayBuffer` and WASM shared memory atomics are usable. */
export function isWasmThreadsEnabled(): boolean {
  try {
    const isolated =
      typeof globalThis !== "undefined" &&
      ("crossOriginIsolated" in globalThis
        ? Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated)
        : true);
    return (
      isolated &&
      typeof SharedArrayBuffer !== "undefined" &&
      typeof WebAssembly !== "undefined" &&
      WebAssembly.validate(WASM_ATOMICS_PROBE)
    );
  } catch {
    return false;
  }
}

/**
 * Selects the optimal WASM binary URL/source between a baseline `simd128` build and a
 * `+relaxed-simd` build based on live instruction validation.
 */
export function selectWasmVariant<T>(baseline: T, relaxed: T): { target: T; relaxed: boolean } {
  if (isRelaxedSimdEnabled()) {
    return { target: relaxed, relaxed: true };
  }
  return { target: baseline, relaxed: false };
}

/** Probes WebGPU availability safely across browsers, Bun, and headless environments. */
export async function probeWebGpu(): Promise<WebGpuProbeResult> {
  const unavailable: WebGpuProbeResult = {
    available: false,
    f16Supported: false,
    maxStorageBufferBindingSize: 0,
    maxComputeWorkgroupSizeX: 0,
  };
  try {
    const nav = typeof navigator !== "undefined" ? (navigator as unknown as { gpu?: GpuLike }) : undefined;
    if (!nav?.gpu) return unavailable;
    const adapter = await nav.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return unavailable;
    const info = adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : undefined);
    return {
      available: true,
      adapterName: info?.description || info?.device || info?.vendor || "WebGPU Adapter",
      f16Supported: Boolean(adapter.features?.has("shader-f16")),
      maxStorageBufferBindingSize: adapter.limits?.maxStorageBufferBindingSize ?? 134_217_728,
      maxComputeWorkgroupSizeX: adapter.limits?.maxComputeWorkgroupSizeX ?? 256,
    };
  } catch {
    return unavailable;
  }
}

/** Returns a full snapshot of browser/runtime acceleration capabilities. */
export async function detectCapabilities(): Promise<RuntimeCapabilities> {
  const simd128 = isSimdEnabled();
  const relaxedSimd = simd128 && isRelaxedSimdEnabled();
  const sharedArrayBuffer = typeof SharedArrayBuffer !== "undefined";
  const wasmThreads = isWasmThreadsEnabled();
  const hardwareConcurrency =
    typeof navigator !== "undefined" && typeof navigator.hardwareConcurrency === "number"
      ? navigator.hardwareConcurrency
      : 4;
  const webgpu = await probeWebGpu();

  let bestTier: AcceleratorTier = "scalar";
  if (webgpu.available) {
    bestTier = "webgpu";
  } else if (wasmThreads && relaxedSimd) {
    bestTier = "wasm-threads-relaxed";
  } else if (relaxedSimd) {
    bestTier = "wasm-relaxed-simd";
  } else if (simd128) {
    bestTier = "wasm-simd128";
  }

  return {
    simd128,
    relaxedSimd,
    sharedArrayBuffer,
    wasmThreads,
    hardwareConcurrency,
    webgpu,
    bestTier,
  };
}

interface GpuLike {
  requestAdapter(opts?: { powerPreference?: string }): Promise<{
    info?: { vendor?: string; device?: string; description?: string };
    requestAdapterInfo?: () => Promise<{ vendor?: string; device?: string; description?: string }>;
    features?: { has(name: string): boolean };
    limits?: { maxStorageBufferBindingSize?: number; maxComputeWorkgroupSizeX?: number };
  } | null>;
}
