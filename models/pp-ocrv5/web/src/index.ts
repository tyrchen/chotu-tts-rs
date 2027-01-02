import { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant } from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type PpOcrPrecision = "i8" | "fp16";
export type ActivePpOcrBackend = "wasm-relaxed-simd" | "wasm-simd128";

export interface PpOcrOptions {
  /** Weight precision (`"i8"` = 5.70 MiB compact Det + Rec + 18,385-char dictionary). */
  precision?: PpOcrPrecision;
  /** Pre-loaded `.pocr` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.pocr` checkpoint. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `pp_ocrv5_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for `pp_ocrv5_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface PpOcrBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
}

export interface PpOcrLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  text: string;
  confidence: number;
}

export interface PpOcrDetectResult {
  boxes: PpOcrBox[];
  width: number;
  height: number;
  elapsedMs: number;
  backend: ActivePpOcrBackend;
}

export interface PpOcrLineResult {
  text: string;
  confidence: number;
  elapsedMs: number;
  backend: ActivePpOcrBackend;
}

export interface PpOcrResult {
  lines: PpOcrLine[];
  fullText: string;
  width: number;
  height: number;
  elapsedMs: number;
  backend: ActivePpOcrBackend;
}

interface WasmPpOcrHandle {
  vocab_size(): number;
  detect_rgba(rgba: Uint8Array, width: number, height: number): string;
  recognize_rgba(rgba: Uint8Array, width: number, height: number): string;
  recognize_line_rgba(rgba: Uint8Array, width: number, height: number): string;
  free(): void;
}

interface WasmPpOcrModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmPpOcr: {
    new (pocrBytes: Uint8Array): WasmPpOcrHandle;
    capabilities_json(): string;
  };
}

function asUint8(rgba: Uint8Array | Uint8ClampedArray): Uint8Array {
  return rgba instanceof Uint8Array
    ? rgba
    : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
}

/**
 * High-level browser/Bun SDK for PP-OCRv5 Mobile bilingual (Chinese + English + Digits)
 * end-to-end text detection and recognition powered by pure-Rust WASM
 * (auto-selecting `+relaxed-simd` FMA & SDOT when supported).
 */
export class PpOcrRecognizer {
  private handle: WasmPpOcrHandle;
  public readonly backend: ActivePpOcrBackend;
  public readonly vocabSize: number;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmPpOcrHandle,
    backend: ActivePpOcrBackend,
    vocabSize: number,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.backend = backend;
    this.vocabSize = vocabSize;
    this.capabilities = capabilities;
  }

  /** Loads `.pocr` weights and initializes the WASM SIMD128 / Relaxed-SIMD OCR engine. */
  static async create(options: PpOcrOptions = {}): Promise<PpOcrRecognizer> {
    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const precision = options.precision ?? "i8";
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/pp_ocrv5_mobile_${precision}.pocr`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch PP-OCRv5 weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const mod = (await import("../wasm/pp_ocrv5_core.js" as string)) as WasmPpOcrModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    const handle = new mod.WasmPpOcr(bytes);
    const caps = JSON.parse(mod.WasmPpOcr.capabilities_json()) as Record<string, unknown>;
    const backend: ActivePpOcrBackend = caps.relaxedSimd ? "wasm-relaxed-simd" : "wasm-simd128";
    return new PpOcrRecognizer(handle, backend, handle.vocab_size(), caps);
  }

  /** Runs DBNet text-region detection only on an RGBA image buffer. */
  detectRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): PpOcrDetectResult {
    const t0 = performance.now();
    const json = this.handle.detect_rgba(asUint8(rgba), width, height);
    const elapsedMs = performance.now() - t0;
    const boxes = JSON.parse(json) as PpOcrBox[];
    return { boxes, width, height, elapsedMs, backend: this.backend };
  }

  /** Runs SVTR-CTC recognition directly on a pre-cropped single text-line RGBA buffer. */
  recognizeLineRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): PpOcrLineResult {
    const t0 = performance.now();
    const json = this.handle.recognize_line_rgba(asUint8(rgba), width, height);
    const elapsedMs = performance.now() - t0;
    const parsed = JSON.parse(json) as { text: string; confidence: number };
    return {
      text: parsed.text,
      confidence: parsed.confidence,
      elapsedMs,
      backend: this.backend,
    };
  }

  /** Runs full end-to-end DBNet detection + SVTR-CTC recognition on an RGBA image buffer. */
  recognizeRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): PpOcrResult {
    const t0 = performance.now();
    const json = this.handle.recognize_rgba(asUint8(rgba), width, height);
    const elapsedMs = performance.now() - t0;
    const lines = JSON.parse(json) as PpOcrLine[];
    const fullText = lines.map((l) => l.text).join("\n");
    return { lines, fullText, width, height, elapsedMs, backend: this.backend };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
