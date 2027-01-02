import {
  WasmWorkerPool,
  assertNotDisposed,
  initZooWasm,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
  type WasmSource,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

export interface OpenMedPiiOptions {
  /** Pre-loaded `.pii` (`PII1` v1) binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.pii` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `openmed_pii_core_bg.wasm`. */
  wasmUrl?: WasmSource;
  /** Optional explicit URL/buffer for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: WasmSource;
}

/** Masking mode for {@link OpenMedPiiModel.redact}. */
export type RedactStyle = "label" | "asterisks";

export interface RedactOptions {
  /** Minimum mean softmax confidence in `[0, 1]` to accept a PII span (default: `0.5`). */
  minScore?: number;
  /** Replacement style: `"label"` (`[EMAIL]`, `[SSN]`) or `"asterisks"` (`***`). Default: `"label"`. */
  maskStyle?: RedactStyle;
}

/** Detected PII entity span aligned to JavaScript UTF-16 string indices (`text.slice(start, end)`). */
export interface PiiSpan {
  /** Inclusive UTF-16 start code-unit index in the input string. */
  start: number;
  /** Exclusive UTF-16 end code-unit index in the input string. */
  end: number;
  /** Inclusive UTF-8 byte start offset in the input string. */
  byteStart: number;
  /** Exclusive UTF-8 byte end offset in the input string. */
  byteEnd: number;
  /** Entity class label without `B-`/`I-` prefix (e.g. `"email"`, `"ssn"`, `"first_name"`). */
  label: string;
  /** Exact matched substring from the input text. */
  text: string;
  /** Mean softmax confidence across the span's tokens in `(0, 1]`. */
  score: number;
}

/** Result returned by {@link OpenMedPiiModel.redact}. */
export interface RedactResult {
  /** Input text with all detected PII spans masked. */
  redacted: string;
  /** Detected PII spans in ascending source order. */
  spans: PiiSpan[];
}

interface WasmOpenMedPiiHandle {
  detect_json(text: string, minScore: number): string;
  redact_json(text: string, minScore: number, maskStyle: string): string;
  labels_json(): string;
  num_layers(): number;
  hidden_size(): number;
  free(): void;
}

interface WasmOpenMedPiiModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpenMedPii: {
    new (bytes: Uint8Array): WasmOpenMedPiiHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1`
 * (pure-Rust WASM SIMD128 / Relaxed-SIMD 12-layer BERT 54-class PII detector & redactor).
 */
export class OpenMedPiiModel {
  private handle: WasmOpenMedPiiHandle;
  private disposed = false;
  public readonly capabilities: Record<string, unknown>;
  public readonly numLayers: number;
  public readonly hiddenSize: number;
  public readonly labels: readonly string[];

  private constructor(
    handle: WasmOpenMedPiiHandle,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.capabilities = capabilities;
    this.numLayers = handle.num_layers();
    this.hiddenSize = handle.hidden_size();
    this.labels = JSON.parse(handle.labels_json()) as string[];
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.pii` weights. */
  static async create(options: OpenMedPiiOptions = {}): Promise<OpenMedPiiModel> {
    const { handle, capabilities } = await initZooWasm<
      WasmOpenMedPiiModule,
      WasmOpenMedPiiHandle
    >({
      importGlue: () =>
        import("../wasm/openmed_pii_core.js" as string) as Promise<WasmOpenMedPiiModule>,
      wasmUrl: options.wasmUrl,
      relaxedWasmUrl: options.relaxedWasmUrl,
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: "openmed_pii_33m_q4.pii",
      instantiate: (m, bytes) => new m.WasmOpenMedPii(bytes),
    });
    return new OpenMedPiiModel(handle, capabilities);
  }

  /** Detects PII entity spans in `text` with aggregated confidence `>= minScore` (default `0.5`). */
  detect(text: string, minScore = 0.5): PiiSpan[] {
    assertNotDisposed(this.disposed, "OpenMedPiiModel");
    if (!text) return [];
    return JSON.parse(this.handle.detect_json(text, minScore)) as PiiSpan[];
  }

  /** Detects and redacts PII spans in `text`, returning both masked text and structured spans. */
  redact(text: string, options: RedactOptions = {}): RedactResult {
    assertNotDisposed(this.disposed, "OpenMedPiiModel");
    const minScore = options.minScore ?? 0.5;
    const maskStyle = options.maskStyle ?? "label";
    if (!text) return { redacted: "", spans: [] };
    return JSON.parse(this.handle.redact_json(text, minScore, maskStyle)) as RedactResult;
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.handle.free();
  }
}
