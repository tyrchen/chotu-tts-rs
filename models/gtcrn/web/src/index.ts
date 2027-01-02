/** Expected input/output sample rate for GTCRN (`16_000` Hz mono PCM). */
export const GTCRN_SAMPLE_RATE = 16_000;
/** Streaming STFT hop length in samples (`256` = 16 ms at 16 kHz). */
export const GTCRN_HOP_SAMPLES = 256;
/** Streaming hop duration in milliseconds (`16` ms). */
export const GTCRN_HOP_MS = 16;

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export interface DenoiseResult {
  /** Sample-aligned denoised 16 kHz mono PCM buffer. */
  pcm: Float32Array;
  /** Total elapsed wall-clock inference time in milliseconds. */
  elapsedMs: number;
  /** Total audio duration in seconds. */
  audioSec: number;
  /** Real-time speedup factor (`audioSec * 1000 / elapsedMs`). */
  realtimeFactor: number;
  /** Inverse real-time factor (`elapsedMs / (audioSec * 1000)`). */
  rtf: number;
  /** Average processing latency per 16 ms hop frame in milliseconds. */
  perFrameMs: number;
}

export interface GtcrnDenoiserOptions {
  /** Pre-loaded `.gtcrn` weight bytes (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.gtcrn` weight file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `gtcrn_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

interface WasmGtcrnHandle {
  readonly sample_rate: number;
  readonly hop_samples: number;
  reset(): void;
  process_frame(frame256: Float32Array): Float32Array;
  denoise_pcm(pcm16k: Float32Array): Float32Array;
  free(): void;
}

interface WasmModuleExports {
  default: (input?: unknown) => Promise<unknown>;
  WasmGtcrn: {
    new (gtcrnBytes: Uint8Array): WasmGtcrnHandle;
    capabilities_json(): string;
  };
}

/** Computes signal-to-noise ratio (dB) of `estimate` against `reference`. */
export function computeSnrDb(reference: Float32Array, estimate: Float32Array): number {
  const n = Math.min(reference.length, estimate.length);
  if (n === 0) return 0;
  let sigPow = 0;
  let errPow = 0;
  for (let i = 0; i < n; i++) {
    const r = reference[i]!;
    const d = estimate[i]! - r;
    sigPow += r * r;
    errPow += d * d;
  }
  return 10 * Math.log10((sigPow + 1e-12) / (errPow + 1e-12));
}

/** Computes root-mean-square amplitude of a PCM slice. */
export function computeRms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i]!;
    sum += v * v;
  }
  return Math.sqrt(sum / pcm.length);
}

/** High-level browser/Bun SDK for the pure-Rust GTCRN WASM SIMD128 speech enhancement engine. */
export class GtcrnDenoiser {
  private handle: WasmGtcrnHandle;
  public readonly capabilities: Record<string, unknown>;

  private constructor(handle: WasmGtcrnHandle, capabilities: Record<string, unknown>) {
    this.handle = handle;
    this.capabilities = capabilities;
  }

  /** Initializes the WASM engine and loads `.gtcrn` weights (~104 KB FP16). */
  static async create(options: GtcrnDenoiserOptions = {}): Promise<GtcrnDenoiser> {
    const mod = (await import("../wasm/gtcrn_core.js" as string)) as WasmModuleExports;
    await mod.default(options.wasmUrl ? { module_or_path: options.wasmUrl } : undefined);

    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/gtcrn_fp16.gtcrn`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch GTCRN weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const handle = new mod.WasmGtcrn(bytes);
    const caps = JSON.parse(mod.WasmGtcrn.capabilities_json()) as Record<string, unknown>;
    return new GtcrnDenoiser(handle, caps);
  }

  /** Resets all streaming STFT, conv cache, TRA, and DPGRNN recurrent states. */
  reset(): void {
    this.handle.reset();
  }

  /** Processes a single 256-sample (16 ms @ 16 kHz) frame and returns 256 denoised samples. */
  processFrame(frame256: Float32Array): Float32Array {
    return this.handle.process_frame(frame256);
  }

  /** Denoises a full 16 kHz mono PCM buffer (zero-lag sample-aligned) with timing telemetry. */
  denoise(pcm16k: Float32Array): DenoiseResult {
    const t0 = performance.now();
    const pcm = this.handle.denoise_pcm(pcm16k);
    const elapsedMs = performance.now() - t0;
    const audioSec = pcm16k.length / GTCRN_SAMPLE_RATE;
    const frames = Math.max(1, Math.ceil(pcm16k.length / GTCRN_HOP_SAMPLES));
    const realtimeFactor = elapsedMs > 0 ? (audioSec * 1000) / elapsedMs : 0;
    const rtf = audioSec > 0 ? elapsedMs / (audioSec * 1000) : 0;
    const perFrameMs = elapsedMs / frames;
    return { pcm, elapsedMs, audioSec, realtimeFactor, rtf, perFrameMs };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
