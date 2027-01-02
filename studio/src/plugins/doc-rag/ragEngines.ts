/**
 * Lazy on-demand WebAssembly engine loaders & runners for the 5-model Offline Document RAG stack:
 *
 * 1. PP-OCRv5 Mobile INT8      (5.70 MiB .pocr)     — Stage 1 image/screenshot OCR ingestion
 * 2. BGE-small-zh-v1.5 Q4      (12.6 MiB .bge)      — Stage 2 512-dim dense vector recall
 * 3. MiniLM-L6-v2 Reranker Q4  (12.3 MiB .rerank)   — Stage 3 cross-encoder precision reranking
 * 4. SmolLM2-135M-Instruct Q4  (69.3 MiB .sllm)     — Stage 4 grounded streaming LLM (chunked loader)
 * 5. Glossa V5 EN→ZH Q4_Mixed  (32.6 MiB .glm+.glx) — Stage 5 optional offline EN→ZH translation
 */

import {
  formatFetchProgress,
  type ModelFetchProgress,
} from "../../../../crates/tensa-zoo-rt/web/model-cache";
import {
  loadChunkedWasmModel,
  type ChunkedWasmLoaderConstructor,
} from "../../../../crates/tensa-zoo-rt/web/sdk-loader";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import { formatCapabilitiesTier, loadWasmModule } from "../../lib/useWasmEngine";
import type { StageId, StageTelemetry } from "./ragPipeline";

// ---------------------------------------------------------------------------
// WASM Module & Engine Handle Interfaces
// ---------------------------------------------------------------------------

export interface WasmPpOcrHandle {
  vocab_size(): number;
  recognize_rgba(rgba: Uint8Array, width: number, height: number): string;
  free(): void;
}

interface WasmPpOcrModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmPpOcr: {
    new (bytes: Uint8Array): WasmPpOcrHandle;
    capabilities_json(): string;
  };
}

export interface WasmBgeZhHandle {
  readonly embedding_dim: number;
  embed(text: string, maxLen: number): Float32Array;
  free(): void;
}

interface WasmBgeModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmBgeZh: {
    new (bytes: Uint8Array): WasmBgeZhHandle;
    capabilities_json(): string;
    cosine_similarity(a: Float32Array, b: Float32Array): number;
  };
}

export interface WasmMiniLmRerankerHandle {
  rerank(query: string, docsNewlineSep: string, maxLen: number): Float32Array;
  free(): void;
}

interface WasmMiniLmModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmMiniLmReranker: {
    new (bytes: Uint8Array): WasmMiniLmRerankerHandle;
    capabilities_json(): string;
    sigmoid(logit: number): number;
  };
}

export interface WasmSmolLm2Handle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly bos_token_id: number;
  readonly eos_token_id: number;
  readonly cached_len: number;
  reset(): void;
  chat_start(system: string, user: string): Uint32Array;
  generate_next_token(temp: number, topK: number, topP: number, u01: number): number;
  decode_ids(ids: Uint32Array): string;
  free(): void;
}

interface WasmSmolLm2Module {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmolLm2: {
    new (bytes: Uint8Array): WasmSmolLm2Handle;
    capabilities_json(): string;
  };
  WasmSmolLm2Loader?: ChunkedWasmLoaderConstructor<WasmSmolLm2Handle>;
}

export interface WasmGlossaHandle {
  vocab_size(): number;
  lexicon_entries(): number;
  inspect_terms(text: string): string;
  translate_with_mode(text: string, mode: string, usePrevContext: boolean): string;
  token_count(text: string): number;
  free(): void;
}

interface WasmGlossaModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmGlossa: {
    new (glmBytes: Uint8Array, glxBytes: Uint8Array, vocabJson: string): WasmGlossaHandle;
    capabilities_json?: () => string;
  };
}

// ---------------------------------------------------------------------------
// Engine Registry & Lifecycle
// ---------------------------------------------------------------------------

export interface RagEngines {
  ocr: WasmPpOcrHandle | null;
  bge: WasmBgeZhHandle | null;
  reranker: WasmMiniLmRerankerHandle | null;
  smollm2: WasmSmolLm2Handle | null;
  glossa: WasmGlossaHandle | null;
  inFlight: Partial<Record<StageId, Promise<unknown>>>;
}

export function createEmptyRagEngines(): RagEngines {
  return {
    ocr: null,
    bge: null,
    reranker: null,
    smollm2: null,
    glossa: null,
    inFlight: {},
  };
}

export function disposeRagEngines(engines: RagEngines): void {
  engines.ocr?.free();
  engines.bge?.free();
  engines.reranker?.free();
  engines.smollm2?.free();
  engines.glossa?.free();
  engines.ocr = null;
  engines.bge = null;
  engines.reranker = null;
  engines.smollm2 = null;
  engines.glossa = null;
  engines.inFlight = {};
}

export interface DownloadBanner {
  readonly stage: StageId;
  readonly label: string;
  readonly detail: string;
  readonly pct: number | null;
}

export interface RagLoaderCallbacks {
  readonly setStage: (id: StageId, patch: Partial<StageTelemetry>) => void;
  readonly setDownload: (banner: DownloadBanner | null) => void;
  readonly isCancelled: () => boolean;
}

function makeProgressReporter(
  stage: StageId,
  label: string,
  cb: RagLoaderCallbacks,
): (p: ModelFetchProgress) => void {
  let lastReport = 0;
  return (p) => {
    if (cb.isCancelled()) return;
    const now = performance.now();
    const isEnd = p.total !== null && p.loaded >= p.total;
    if (p.source === "remote" && !isEnd && now - lastReport < 100) return;
    lastReport = now;
    const pct = p.total && p.total > 0 ? Math.min(100, Math.round((p.loaded / p.total) * 100)) : null;
    const formatted = formatFetchProgress(p);
    cb.setDownload({ stage, label, detail: formatted, pct });
    cb.setStage(stage, { status: "loading", detail: formatted });
  };
}

// ---------------------------------------------------------------------------
// Stage 1: PP-OCRv5 Mobile INT8 (On-Demand)
// ---------------------------------------------------------------------------

export async function ensureOcrEngine(
  engines: RagEngines,
  cb: RagLoaderCallbacks,
): Promise<WasmPpOcrHandle> {
  if (engines.ocr) return engines.ocr;
  if (engines.inFlight.ocr) return engines.inFlight.ocr as Promise<WasmPpOcrHandle>;

  const task = (async () => {
    const t0 = performance.now();
    cb.setStage("ocr", { status: "loading", detail: "Loading PP-OCRv5 WASM..." });
    try {
      const mod = await loadWasmModule<WasmPpOcrModule>(
        "pp_ocrv5_core.js",
        "pp_ocrv5_core_bg.wasm",
        "pp_ocrv5_core_relaxed_bg.wasm",
      );
      if (cb.isCancelled()) throw new Error("Cancelled");

      const { bytes } = await loadStudioModelBytes("./models/pp_ocrv5_mobile_i8.pocr", {
        label: "PP-OCRv5 Mobile INT8",
        onProgress: makeProgressReporter("ocr", "PP-OCRv5 Mobile INT8 (5.7 MiB)", cb),
      });
      if (cb.isCancelled()) throw new Error("Cancelled");

      const handle = new mod.WasmPpOcr(bytes);
      const { backendLabel } = formatCapabilitiesTier(mod.WasmPpOcr.capabilities_json(), {
        relaxed: "Relaxed-SIMD",
      });
      const loadMs = performance.now() - t0;
      engines.ocr = handle;
      cb.setDownload(null);
      cb.setStage("ocr", {
        status: "ready",
        latencyMs: loadMs,
        detail: `Ready · ${backendLabel}`,
      });
      return handle;
    } catch (err) {
      cb.setDownload(null);
      if (!cb.isCancelled()) {
        cb.setStage("ocr", {
          status: "error",
          detail: err instanceof Error ? err.message : "OCR load failed",
        });
      }
      throw err;
    } finally {
      delete engines.inFlight.ocr;
    }
  })();

  engines.inFlight.ocr = task;
  return task;
}

export interface OcrExtractionResult {
  readonly text: string;
  readonly lines: readonly {
    readonly x1: number;
    readonly y1: number;
    readonly x2: number;
    readonly y2: number;
    readonly text: string;
    readonly confidence: number;
  }[];
  readonly avgConfidence: number;
  readonly latencyMs: number;
}

export function runOcrExtraction(
  ocr: WasmPpOcrHandle,
  rgba: Uint8Array,
  width: number,
  height: number,
): OcrExtractionResult {
  const t0 = performance.now();
  const rawJson = ocr.recognize_rgba(rgba, width, height);
  const latencyMs = performance.now() - t0;
  const lines = JSON.parse(rawJson) as Array<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    text: string;
    confidence: number;
  }>;
  const avgConfidence =
    lines.length > 0
      ? lines.reduce((acc, item) => acc + item.confidence, 0) / lines.length
      : 0;
  const text = lines.map((l) => l.text).join("\n");
  return { text, lines, avgConfidence, latencyMs };
}

// ---------------------------------------------------------------------------
// Stage 2: BGE-small-zh-v1.5 Q4 (Dense Vector Encoder)
// ---------------------------------------------------------------------------

export async function ensureBgeEngine(
  engines: RagEngines,
  cb: RagLoaderCallbacks,
): Promise<WasmBgeZhHandle> {
  if (engines.bge) return engines.bge;
  if (engines.inFlight.embed) return engines.inFlight.embed as Promise<WasmBgeZhHandle>;

  const task = (async () => {
    const t0 = performance.now();
    cb.setStage("embed", { status: "loading", detail: "Loading BGE-small-zh WASM..." });
    try {
      const mod = await loadWasmModule<WasmBgeModule>(
        "bge_zh_core.js",
        "bge_zh_core_bg.wasm",
        "bge_zh_core_relaxed_bg.wasm",
      );
      if (cb.isCancelled()) throw new Error("Cancelled");

      const { bytes } = await loadStudioModelBytes("./models/bge_small_zh_v15_q4.bge", {
        label: "BGE-small-zh-v1.5 Q4",
        onProgress: makeProgressReporter("embed", "BGE-small-zh-v1.5 Q4 (12.6 MiB)", cb),
      });
      if (cb.isCancelled()) throw new Error("Cancelled");

      const handle = new mod.WasmBgeZh(bytes);
      const { backendLabel } = formatCapabilitiesTier(mod.WasmBgeZh.capabilities_json(), {
        relaxed: "Relaxed-SIMD SDOT",
      });
      const loadMs = performance.now() - t0;
      engines.bge = handle;
      cb.setDownload(null);
      cb.setStage("embed", {
        status: "ready",
        latencyMs: loadMs,
        detail: `Ready · ${handle.embedding_dim}d · ${backendLabel}`,
      });
      return handle;
    } catch (err) {
      cb.setDownload(null);
      if (!cb.isCancelled()) {
        cb.setStage("embed", {
          status: "error",
          detail: err instanceof Error ? err.message : "BGE load failed",
        });
      }
      throw err;
    } finally {
      delete engines.inFlight.embed;
    }
  })();

  engines.inFlight.embed = task;
  return task;
}

// ---------------------------------------------------------------------------
// Stage 3: MiniLM-L6-v2 Cross-Encoder Reranker Q4
// ---------------------------------------------------------------------------

export async function ensureRerankerEngine(
  engines: RagEngines,
  cb: RagLoaderCallbacks,
): Promise<WasmMiniLmRerankerHandle> {
  if (engines.reranker) return engines.reranker;
  if (engines.inFlight.rerank) return engines.inFlight.rerank as Promise<WasmMiniLmRerankerHandle>;

  const task = (async () => {
    const t0 = performance.now();
    cb.setStage("rerank", { status: "loading", detail: "Loading MiniLM Reranker WASM..." });
    try {
      const mod = await loadWasmModule<WasmMiniLmModule>(
        "minilm_reranker_core.js",
        "minilm_reranker_core_bg.wasm",
        "minilm_reranker_core_relaxed_bg.wasm",
      );
      if (cb.isCancelled()) throw new Error("Cancelled");

      const { bytes } = await loadStudioModelBytes("./models/minilm_l6_reranker_q4.rerank", {
        label: "MiniLM-L6 Reranker Q4",
        onProgress: makeProgressReporter("rerank", "MiniLM-L6 Reranker Q4 (12.3 MiB)", cb),
      });
      if (cb.isCancelled()) throw new Error("Cancelled");

      const handle = new mod.WasmMiniLmReranker(bytes);
      const { backendLabel } = formatCapabilitiesTier(mod.WasmMiniLmReranker.capabilities_json(), {
        relaxed: "Relaxed-SIMD SDOT",
      });
      const loadMs = performance.now() - t0;
      engines.reranker = handle;
      cb.setDownload(null);
      cb.setStage("rerank", {
        status: "ready",
        latencyMs: loadMs,
        detail: `Ready · ${backendLabel}`,
      });
      return handle;
    } catch (err) {
      cb.setDownload(null);
      if (!cb.isCancelled()) {
        cb.setStage("rerank", {
          status: "error",
          detail: err instanceof Error ? err.message : "Reranker load failed",
        });
      }
      throw err;
    } finally {
      delete engines.inFlight.rerank;
    }
  })();

  engines.inFlight.rerank = task;
  return task;
}

// ---------------------------------------------------------------------------
// Stage 4: SmolLM2-135M-Instruct Q4 (Streaming Chunked WASM Loader)
// ---------------------------------------------------------------------------

export async function ensureSmolLm2Engine(
  engines: RagEngines,
  cb: RagLoaderCallbacks,
): Promise<WasmSmolLm2Handle> {
  if (engines.smollm2) return engines.smollm2;
  if (engines.inFlight.llm) return engines.inFlight.llm as Promise<WasmSmolLm2Handle>;

  const task = (async () => {
    const t0 = performance.now();
    cb.setStage("llm", { status: "loading", detail: "Loading SmolLM2 WASM..." });
    try {
      const mod = await loadWasmModule<WasmSmolLm2Module>(
        "smollm2_core.js",
        "smollm2_core_bg.wasm",
        "smollm2_core_relaxed_bg.wasm",
      );
      if (cb.isCancelled()) throw new Error("Cancelled");

      const onProgress = makeProgressReporter("llm", "SmolLM2-135M-Instruct Q4 (69.3 MiB)", cb);
      let handle: WasmSmolLm2Handle;
      let usedChunked = false;

      if (typeof mod.WasmSmolLm2Loader === "function") {
        const LoaderCtor = mod.WasmSmolLm2Loader;
        const streamed = await loadChunkedWasmModel<WasmSmolLm2Handle>({
          modelUrl: "./models/smollm2_135m_instruct_q4.sllm",
          createLoader: (totalBytes) => new LoaderCtor(totalBytes),
          onProgress,
        });
        handle = streamed.handle;
        usedChunked = true;
      } else {
        const { bytes } = await loadStudioModelBytes("./models/smollm2_135m_instruct_q4.sllm", {
          label: "SmolLM2-135M-Instruct Q4",
          onProgress,
        });
        handle = new mod.WasmSmolLm2(bytes);
      }

      if (cb.isCancelled()) {
        handle.free();
        throw new Error("Cancelled");
      }

      const { backendLabel } = formatCapabilitiesTier(mod.WasmSmolLm2.capabilities_json(), {
        relaxed: "Relaxed-SIMD SDOT",
      });
      const loadMs = performance.now() - t0;
      engines.smollm2 = handle;
      cb.setDownload(null);
      cb.setStage("llm", {
        status: "ready",
        latencyMs: loadMs,
        detail: `${usedChunked ? "Chunked" : "Ready"} · ${backendLabel}`,
      });
      return handle;
    } catch (err) {
      cb.setDownload(null);
      if (!cb.isCancelled()) {
        cb.setStage("llm", {
          status: "error",
          detail: err instanceof Error ? err.message : "SmolLM2 load failed",
        });
      }
      throw err;
    } finally {
      delete engines.inFlight.llm;
    }
  })();

  engines.inFlight.llm = task;
  return task;
}

export interface StreamAnswerOptions {
  readonly systemPrompt: string;
  readonly userPrompt: string;
  readonly maxNewTokens?: number;
  readonly temperature?: number;
  readonly topK?: number;
  readonly topP?: number;
  readonly shouldAbort: () => boolean;
  readonly onToken: (state: {
    readonly text: string;
    readonly tokens: number;
    readonly prefillMs: number;
    readonly decodeMs: number;
    readonly tokensPerSec: number;
  }) => void;
}

export interface StreamAnswerResult {
  readonly text: string;
  readonly tokens: number;
  readonly prefillMs: number;
  readonly decodeMs: number;
  readonly tokensPerSec: number;
  readonly stopReason: "eos" | "max_tokens" | "aborted";
}

export async function streamGroundedAnswer(
  smol: WasmSmolLm2Handle,
  opts: StreamAnswerOptions,
): Promise<StreamAnswerResult> {
  const maxNewTokens = opts.maxNewTokens ?? 160;
  const temperature = opts.temperature ?? 0.25;
  const topK = opts.topK ?? 32;
  const topP = opts.topP ?? 0.9;

  smol.reset();
  const tP0 = performance.now();
  smol.chat_start(opts.systemPrompt, opts.userPrompt);
  const prefillMs = performance.now() - tP0;

  const eosId = smol.eos_token_id;
  const genIds: number[] = [];
  let text = "";
  let stopReason: "eos" | "max_tokens" | "aborted" = "max_tokens";

  await new Promise<void>((resolve) => setTimeout(resolve, 0));

  const tD0 = performance.now();
  for (let step = 1; step <= maxNewTokens; step++) {
    if (opts.shouldAbort() || smol.cached_len >= smol.max_pos) {
      stopReason = "aborted";
      break;
    }
    const nextId = smol.generate_next_token(temperature, topK, topP, Math.random());
    if (nextId === eosId || nextId === 0) {
      stopReason = "eos";
      break;
    }
    genIds.push(nextId);
    text = smol.decode_ids(Uint32Array.from(genIds));
    const decodeMs = Math.max(0.5, performance.now() - tD0);
    const tokensPerSec = (genIds.length * 1000) / decodeMs;

    opts.onToken({
      text,
      tokens: genIds.length,
      prefillMs,
      decodeMs,
      tokensPerSec,
    });

    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }

  const decodeMs = Math.max(0.5, performance.now() - tD0);
  const tokensPerSec = genIds.length > 0 ? (genIds.length * 1000) / decodeMs : 0;

  return {
    text: text.trim(),
    tokens: genIds.length,
    prefillMs,
    decodeMs,
    tokensPerSec,
    stopReason,
  };
}

// ---------------------------------------------------------------------------
// Stage 5: Glossa V5 EN→ZH Translator (Optional On-Demand)
// ---------------------------------------------------------------------------

export async function ensureGlossaEngine(
  engines: RagEngines,
  cb: RagLoaderCallbacks,
): Promise<WasmGlossaHandle> {
  if (engines.glossa) return engines.glossa;
  if (engines.inFlight.translate) return engines.inFlight.translate as Promise<WasmGlossaHandle>;

  const task = (async () => {
    const t0 = performance.now();
    cb.setStage("translate", { status: "loading", detail: "Loading Glossa V5 WASM..." });
    try {
      const [mod, glmRes, glxRes, vocabRes] = await Promise.all([
        loadWasmModule<WasmGlossaModule>(
          "glossa_core.js",
          "glossa_core_bg.wasm",
          "glossa_core_relaxed_bg.wasm",
        ),
        loadStudioModelBytes("./models/glossa_en2zh_v5_q4_mixed.glm", {
          label: "Glossa V5 Q4_Mixed",
          onProgress: makeProgressReporter("translate", "Glossa V5 EN→ZH (32.6 MiB)", cb),
        }),
        loadStudioModelBytes("./models/glossa_en2zh_v5_6.glx", {
          label: "Glossa V5.6 Lexicon",
        }),
        loadStudioModelBytes("./models/glossa_vocab_32k.json", {
          label: "Glossa 32K Vocab",
        }),
      ]);
      if (cb.isCancelled()) throw new Error("Cancelled");

      const vocabText = new TextDecoder("utf-8").decode(vocabRes.bytes);
      const handle = new mod.WasmGlossa(glmRes.bytes, glxRes.bytes, vocabText);
      const loadMs = performance.now() - t0;
      engines.glossa = handle;
      cb.setDownload(null);
      cb.setStage("translate", {
        status: "ready",
        latencyMs: loadMs,
        detail: `Ready · ${handle.lexicon_entries()} terms`,
      });
      return handle;
    } catch (err) {
      cb.setDownload(null);
      if (!cb.isCancelled()) {
        cb.setStage("translate", {
          status: "error",
          detail: err instanceof Error ? err.message : "Glossa load failed",
        });
      }
      throw err;
    } finally {
      delete engines.inFlight.translate;
    }
  })();

  engines.inFlight.translate = task;
  return task;
}

export interface GlossaTranslationResult {
  readonly translated: string;
  readonly lockedTerms: readonly { source: string; target: string; origin: string }[];
  readonly latencyMs: number;
}

export function runGlossaTranslation(
  glossa: WasmGlossaHandle,
  text: string,
): GlossaTranslationResult {
  const t0 = performance.now();
  let lockedTerms: Array<{ source: string; target: string; origin: string }> = [];
  try {
    lockedTerms = JSON.parse(glossa.inspect_terms(text)) as Array<{
      source: string;
      target: string;
      origin: string;
    }>;
  } catch {
    lockedTerms = [];
  }
  const translated = glossa.translate_with_mode(text, "auto", true);
  const latencyMs = performance.now() - t0;
  return { translated, lockedTerms, latencyMs };
}
