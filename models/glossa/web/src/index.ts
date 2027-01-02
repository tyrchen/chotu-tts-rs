import {
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";
import {
  assembleStreamingOutput,
  splitDocumentChunks,
  type DocumentSegment,
} from "./chunker";

export {
  assembleStreamingOutput,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
  splitDocumentChunks,
};
export type { DocumentSegment };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export type ActiveGlossaBackend = "wasm-relaxed-simd" | "wasm-simd128" | "wasm-scalar";
export type GlossaDecodeMode = "auto" | "greedy" | "beam2";
export type WasmInput = string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;

/**
 * Resolves the optimal WASM binary target (`+relaxed-simd` when supported, otherwise
 * baseline `+simd128`) using `tensa-zoo-rt-web`'s live instruction probe.
 */
export function resolveOptimalWasmUrl<T>(baseline: T, relaxed?: T): T {
  if (relaxed !== undefined) {
    return selectWasmVariant(baseline, relaxed).target;
  }
  return baseline;
}

export interface LockedTerm {
  readonly source: string;
  readonly target: string;
  readonly origin: "user" | "lexicon" | "entity";
}

export interface GlossaOptions {
  /** Pre-loaded `.glm` (`GLM1`/`GLM2` Q4_Mixed or INT8) weight bytes (skips `fetch`). */
  glmBytes?: Uint8Array | ArrayBuffer;
  /** Pre-loaded `.glx` bilingual glossary & CSR shortlist bytes (skips `fetch`). */
  glxBytes?: Uint8Array | ArrayBuffer;
  /** Pre-loaded `glossa_vocab_32k.json` vocabulary JSON text (skips `fetch`). */
  vocabJson?: string;
  /** Explicit URL to `.glm` weights. */
  glmUrl?: string;
  /** Explicit URL to `.glx` lexicon & shortlist. */
  glxUrl?: string;
  /** Explicit URL to vocabulary JSON. */
  vocabUrl?: string;
  /** Base URL hosting `models/` when explicit URLs and buffers are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `glossa_core_bg.wasm`. */
  wasmUrl?: WasmInput;
  /** Optional explicit URL for `glossa_core_relaxed_bg.wasm` (auto-selected when supported). */
  relaxedWasmUrl?: WasmInput;
  /** Optional initial runtime glossary overrides (`[source, target]` pairs). */
  terms?: ReadonlyArray<readonly [string, string]>;
}

export interface GlossaTranslateOptions {
  /** Decoding policy (`"auto"`, `"greedy"`, `"beam2"`). Default: `"auto"`. */
  mode?: GlossaDecodeMode;
  /** Whether to enable `<PREV>` sliding-window context across clauses. Default: `true`. */
  usePrevContext?: boolean;
}

export interface GlossaTranslationStats {
  /** Translated Chinese text. */
  text: string;
  /** Pass-1 locked glossary terms applied to the input. */
  lockedTerms: LockedTerm[];
  /** Number of target tokenizer pieces generated. */
  targetTokens: number;
  /** Total end-to-end translation latency in milliseconds. */
  latencyMs: number;
  /** Active WASM SIMD tier. */
  backend: ActiveGlossaBackend;
}

interface WasmGlossaHandle {
  vocab_size(): number;
  lexicon_entries(): number;
  weight_memory_bytes(): number;
  set_term(source: string, target: string): void;
  clear_terms(): void;
  inspect_terms(text: string): string;
  token_count(text: string): number;
  translate(text: string): string;
  translate_with_mode(text: string, mode: string, usePrevContext: boolean): string;
  free(): void;
}

interface WasmGlossaModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmGlossa: {
    new (glmBytes: Uint8Array, glxBytes: Uint8Array, vocabJson: string): WasmGlossaHandle;
    is_simd_enabled(): boolean;
  };
}

function toU8(input: Uint8Array | ArrayBuffer): Uint8Array {
  return input instanceof Uint8Array ? input : new Uint8Array(input);
}

/**
 * High-level browser/Bun SDK for Glossa EN→ZH neural machine translation
 * (6L+4L Pointer-SSRU Q4_Mixed, Pass-1 domain-scoped `.glx` glossary locking,
 * hot-swappable runtime overrides, and byte-exact Markdown/code shielding).
 */
export class Glossa {
  private handle: WasmGlossaHandle;
  public readonly vocabSize: number;
  public readonly lexiconEntries: number;
  public readonly weightMemoryBytes: number;
  public readonly backend: ActiveGlossaBackend;

  private constructor(handle: WasmGlossaHandle, backend: ActiveGlossaBackend) {
    this.handle = handle;
    this.vocabSize = handle.vocab_size();
    this.lexiconEntries = handle.lexicon_entries();
    this.weightMemoryBytes = handle.weight_memory_bytes();
    this.backend = backend;
  }

  /** Initializes WASM SIMD128/Relaxed-SIMD and instantiates a Glossa translator. */
  static async create(options: GlossaOptions = {}): Promise<Glossa> {
    const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");

    const [glmBytes, glxBytes, vocabJson] = await Promise.all([
      options.glmBytes
        ? Promise.resolve(toU8(options.glmBytes))
        : fetch(options.glmUrl ?? `${base}/models/glossa_en2zh_v5_q4_mixed.glm`).then(
            async (res) => {
              if (!res.ok) throw new Error(`Failed to fetch Glossa .glm (${res.status})`);
              return new Uint8Array(await res.arrayBuffer());
            },
          ),
      options.glxBytes
        ? Promise.resolve(toU8(options.glxBytes))
        : fetch(options.glxUrl ?? `${base}/models/glossa_en2zh_v5_6.glx`).then(
            async (res) => {
              if (!res.ok) throw new Error(`Failed to fetch Glossa .glx (${res.status})`);
              return new Uint8Array(await res.arrayBuffer());
            },
          ),
      options.vocabJson !== undefined
        ? Promise.resolve(options.vocabJson)
        : fetch(options.vocabUrl ?? `${base}/models/glossa_vocab_32k.json`).then(
            async (res) => {
              if (!res.ok) throw new Error(`Failed to fetch Glossa vocab (${res.status})`);
              return res.text();
            },
          ),
    ]);

    const mod = (await import("../wasm/glossa_core.js" as string)) as WasmGlossaModule;
    let wasmInput: WasmInput | undefined = options.wasmUrl;
    let usedRelaxed = false;
    if (options.wasmUrl !== undefined && options.relaxedWasmUrl !== undefined) {
      const sel = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl);
      wasmInput = sel.target;
      usedRelaxed = sel.relaxed;
    } else if (options.relaxedWasmUrl !== undefined && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
      usedRelaxed = true;
    }

    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);
    const handle = new mod.WasmGlossa(glmBytes, glxBytes, vocabJson);
    if (options.terms) {
      for (const [source, target] of options.terms) {
        handle.set_term(source, target);
      }
    }

    const simd = mod.WasmGlossa.is_simd_enabled();
    const backend: ActiveGlossaBackend = !simd
      ? "wasm-scalar"
      : usedRelaxed
        ? "wasm-relaxed-simd"
        : "wasm-simd128";
    return new Glossa(handle, backend);
  }

  /** Registers or overrides a hot-swappable runtime glossary term (`source -> target`). */
  setTerm(source: string, target: string): void {
    this.handle.set_term(source, target);
  }

  /** Clears all runtime user glossary overrides (restoring base `.glx` lexicon behavior). */
  clearTerms(): void {
    this.handle.clear_terms();
  }

  /** Runs Pass-1 `DocumentAnalyzer` (<5 ms) and returns locked terms for `text`. */
  inspectTerms(text: string): LockedTerm[] {
    return JSON.parse(this.handle.inspect_terms(text)) as LockedTerm[];
  }

  /** Translates English `text` (plain prose or Markdown) into Simplified Chinese. */
  translate(text: string, opts: GlossaTranslateOptions = {}): string {
    const mode = opts.mode ?? "auto";
    const usePrev = opts.usePrevContext ?? true;
    return this.handle.translate_with_mode(text, mode, usePrev);
  }

  /** Translates English `text` and returns Pass-1 locked terms, token count, and latency. */
  translateWithStats(
    text: string,
    opts: GlossaTranslateOptions = {},
  ): GlossaTranslationStats {
    const t0 = performance.now();
    const lockedTerms = this.inspectTerms(text);
    const translated = this.translate(text, opts);
    const latencyMs = performance.now() - t0;
    const targetTokens = translated ? Math.max(1, this.handle.token_count(translated)) : 0;
    return {
      text: translated,
      lockedTerms,
      targetTokens,
      latencyMs,
      backend: this.backend,
    };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
