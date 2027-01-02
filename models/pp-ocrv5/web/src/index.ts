import {
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  toUint8Array,
  type WasmSource,
} from "tensa-zoo-rt-web";

export { isRelaxedSimdEnabled, isSimdEnabled };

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
  wasmUrl?: WasmSource;
  /** Optional explicit URL for `pp_ocrv5_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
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

/**
 * High-level browser/Bun SDK for PP-OCRv5 Mobile bilingual (Chinese + English + Digits)
 * end-to-end text detection and recognition powered by pure-Rust WASM
 * (auto-selecting `+relaxed-simd` FMA & SDOT when supported).
 */
export class PpOcrRecognizer {
  private handle: WasmPpOcrHandle;
  private disposed = false;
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
    const precision = options.precision ?? "i8";
    const { handle, backend, capabilities } = await initZooWasm<WasmPpOcrModule, WasmPpOcrHandle>({
      importGlue: () => import("../wasm/pp_ocrv5_core.js" as string) as Promise<WasmPpOcrModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: `pp_ocrv5_mobile_${precision}.pocr`,
      instantiate: (m, bytes) => new m.WasmPpOcr(bytes),
    });
    const activeBackend: ActivePpOcrBackend =
      backend === "wasm-relaxed-simd" ? "wasm-relaxed-simd" : "wasm-simd128";
    return new PpOcrRecognizer(handle, activeBackend, handle.vocab_size(), capabilities);
  }

  /** Runs DBNet text-region detection only on an RGBA image buffer. */
  detectRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): PpOcrDetectResult {
    assertNotDisposed(this.disposed, "PpOcrRecognizer");
    const t0 = performance.now();
    const json = this.handle.detect_rgba(toUint8Array(rgba), width, height);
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
    assertNotDisposed(this.disposed, "PpOcrRecognizer");
    const t0 = performance.now();
    const json = this.handle.recognize_line_rgba(toUint8Array(rgba), width, height);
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
    assertNotDisposed(this.disposed, "PpOcrRecognizer");
    const t0 = performance.now();
    const json = this.handle.recognize_rgba(toUint8Array(rgba), width, height);
    const elapsedMs = performance.now() - t0;
    const lines = JSON.parse(json) as PpOcrLine[];
    const fullText = lines.map((l) => l.text).join("\n");
    return { lines, fullText, width, height, elapsedMs, backend: this.backend };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
