export const HF_MODELS_BASE =
  "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main";

export const MODEL_FILES = {
  glm: "glossa_en2zh_v5_q4_mixed.glm",
  glx: "glossa_en2zh_v5_6.glx",
  vocab: "glossa_vocab_32k.json",
} as const;

export const MODEL_URLS = {
  glm: `${HF_MODELS_BASE}/${MODEL_FILES.glm}`,
  glx: `${HF_MODELS_BASE}/${MODEL_FILES.glx}`,
  vocab: `${HF_MODELS_BASE}/${MODEL_FILES.vocab}`,
} as const;

export const MODEL_CACHE_BUCKET = "tensa-zoo-models-v1";
export const SETTINGS_STORAGE_KEY = "glossa_extension_settings_v1";
export const OFFSCREEN_DOCUMENT_PATH = "offscreen.html";

export type DisplayMode = "bilingual" | "replace";
export type WorkerCount = 1 | 2 | 4;
export type UiLang = "en" | "zh";
export type DecodeMode = "auto" | "greedy" | "beam2";

export interface GlossaryEntry {
  readonly source: string;
  readonly target: string;
}

export interface ExtensionSettings {
  readonly displayMode: DisplayMode;
  readonly workerCount: WorkerCount;
  readonly glossary: readonly GlossaryEntry[];
  readonly uiLang: UiLang;
}

export const DEFAULT_SETTINGS: ExtensionSettings = {
  displayMode: "bilingual",
  workerCount: 2,
  glossary: [],
  uiLang: "en",
};

export type ModelStage =
  | "idle"
  | "checking"
  | "downloading"
  | "compiling"
  | "ready"
  | "error";

export interface ModelStatus {
  readonly stage: ModelStage;
  readonly cached: boolean;
  readonly progressPct: number;
  readonly loadedBytes: number;
  readonly totalBytes: number | null;
  readonly message: string;
  readonly backend: "wasm-relaxed-simd" | "wasm-simd128" | "wasm-scalar" | null;
  readonly readyWorkers: number;
  readonly targetWorkers: WorkerCount;
  readonly vocabSize: number;
  readonly lexiconEntries: number;
  readonly initMs: number | null;
  readonly error?: string;
}

export function createInitialModelStatus(targetWorkers: WorkerCount = 2): ModelStatus {
  return {
    stage: "idle",
    cached: false,
    progressPct: 0,
    loadedBytes: 0,
    totalBytes: null,
    message: "Weights will download once and stay cached offline.",
    backend: null,
    readyWorkers: 0,
    targetWorkers,
    vocabSize: 0,
    lexiconEntries: 0,
    initMs: null,
  };
}

export type TabPhase = "idle" | "extracting" | "translating" | "done" | "error";

export interface TabTranslationState {
  readonly tabId: number;
  readonly active: boolean;
  readonly phase: TabPhase;
  readonly displayMode: DisplayMode;
  readonly totalBlocks: number;
  readonly completedBlocks: number;
  readonly tokens: number;
  readonly elapsedMs: number;
  readonly error?: string;
}

export function createIdleTabState(
  tabId: number,
  displayMode: DisplayMode = "bilingual",
): TabTranslationState {
  return {
    tabId,
    active: false,
    phase: "idle",
    displayMode,
    totalBlocks: 0,
    completedBlocks: 0,
    tokens: 0,
    elapsedMs: 0,
  };
}

export interface TranslationBlockPayload {
  readonly id: string;
  readonly text: string;
}

/**
 * Normalizes custom glossary entries for persistence and worker synchronization:
 * trims whitespace, drops incomplete pairs, collapses internal whitespace, and
 * deduplicates case-insensitively by `source` (last write wins).
 */
export function normalizeGlossary(
  raw: unknown,
): GlossaryEntry[] {
  if (!Array.isArray(raw)) return [];
  const byKey = new Map<string, GlossaryEntry>();
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const rawSource = typeof rec.source === "string" ? rec.source : "";
    const rawTarget = typeof rec.target === "string" ? rec.target : "";
    const source = rawSource.replace(/\s+/g, " ").trim();
    const target = rawTarget.replace(/\s+/g, " ").trim();
    if (!source || !target) continue;
    const key = source.toLowerCase();
    // Delete first so updated entries preserve insertion order at the end.
    byKey.delete(key);
    byKey.set(key, { source, target });
  }
  return Array.from(byKey.values());
}

/** Normalizes persisted extension settings with safe defaults. */
export function normalizeSettings(raw: unknown): ExtensionSettings {
  if (!raw || typeof raw !== "object") {
    return { ...DEFAULT_SETTINGS, glossary: [] };
  }
  const rec = raw as Record<string, unknown>;
  const displayMode: DisplayMode =
    rec.displayMode === "replace" ? "replace" : "bilingual";
  const workerCount: WorkerCount =
    rec.workerCount === 1 || rec.workerCount === 2 || rec.workerCount === 4
      ? rec.workerCount
      : DEFAULT_SETTINGS.workerCount;
  const uiLang: UiLang = rec.uiLang === "zh" ? "zh" : "en";
  const glossary = normalizeGlossary(rec.glossary);
  return { displayMode, workerCount, glossary, uiLang };
}

/** Messages sent from popup -> background service worker. */
export type PopupToBackgroundMessage =
  | { readonly target: "background"; readonly type: "getState" }
  | { readonly target: "background"; readonly type: "translateTab"; readonly tabId?: number }
  | { readonly target: "background"; readonly type: "restoreTab"; readonly tabId?: number }
  | { readonly target: "background"; readonly type: "setDisplayMode"; readonly displayMode: DisplayMode }
  | { readonly target: "background"; readonly type: "setWorkerCount"; readonly workerCount: WorkerCount }
  | { readonly target: "background"; readonly type: "setGlossary"; readonly glossary: readonly GlossaryEntry[] }
  | { readonly target: "background"; readonly type: "setUiLang"; readonly uiLang: UiLang }
  | { readonly target: "background"; readonly type: "warmModel" }
  | { readonly target: "background"; readonly type: "clearCache" };

/** Messages sent from background -> offscreen document. */
export type BackgroundToOffscreenMessage =
  | { readonly target: "offscreen"; readonly type: "checkCache"; readonly workerCount: WorkerCount }
  | {
      readonly target: "offscreen";
      readonly type: "ensureReady";
      readonly workerCount: WorkerCount;
      readonly glossary: readonly GlossaryEntry[];
    }
  | { readonly target: "offscreen"; readonly type: "setWorkerCount"; readonly workerCount: WorkerCount }
  | { readonly target: "offscreen"; readonly type: "setGlossary"; readonly glossary: readonly GlossaryEntry[] }
  | {
      readonly target: "offscreen";
      readonly type: "translateBatch";
      readonly jobId: number;
      readonly tabId: number;
      readonly blocks: readonly TranslationBlockPayload[];
      readonly workerCount: WorkerCount;
      readonly glossary: readonly GlossaryEntry[];
      readonly mode?: DecodeMode;
    }
  | { readonly target: "offscreen"; readonly type: "cancelJob"; readonly jobId: number }
  | { readonly target: "offscreen"; readonly type: "clearCache" };

/** Events pushed from offscreen -> background. */
export type OffscreenToBackgroundMessage =
  | { readonly target: "background"; readonly type: "modelStatus"; readonly status: ModelStatus }
  | {
      readonly target: "background";
      readonly type: "blockTranslated";
      readonly jobId: number;
      readonly tabId: number;
      readonly blockId: string;
      readonly translated: string;
      readonly tokens: number;
      readonly completedBlocks: number;
      readonly totalBlocks: number;
    }
  | {
      readonly target: "background";
      readonly type: "jobDone";
      readonly jobId: number;
      readonly tabId: number;
      readonly completedBlocks: number;
      readonly totalBlocks: number;
      readonly totalTokens: number;
      readonly elapsedMs: number;
    }
  | {
      readonly target: "background";
      readonly type: "jobError";
      readonly jobId: number;
      readonly tabId: number;
      readonly message: string;
    };

/** Events broadcast from background -> popup. */
export type BackgroundToPopupMessage = {
  readonly target: "popup";
  readonly type: "stateUpdate";
  readonly settings: ExtensionSettings;
  readonly modelStatus: ModelStatus;
  readonly tabState: TabTranslationState | null;
};

/** Messages sent from background -> content script (via `chrome.tabs.sendMessage`). */
export type BackgroundToContentMessage =
  | { readonly target: "content"; readonly type: "ping" }
  | { readonly target: "content"; readonly type: "extractBlocks"; readonly displayMode: DisplayMode }
  | {
      readonly target: "content";
      readonly type: "applyBlock";
      readonly blockId: string;
      readonly translated: string;
      readonly displayMode: DisplayMode;
    }
  | { readonly target: "content"; readonly type: "setDisplayMode"; readonly displayMode: DisplayMode }
  | { readonly target: "content"; readonly type: "restore" };

/** Worker protocol inside the offscreen document. */
export type OffscreenToWorkerMessage =
  | {
      readonly type: "init";
      readonly workerId: number;
      readonly requestId: number;
      readonly wasmModule: WebAssembly.Module;
      readonly glmBytes: Uint8Array;
      readonly glxBytes: Uint8Array;
      readonly vocabText: string;
      readonly terms: readonly GlossaryEntry[];
    }
  | { readonly type: "setTerms"; readonly terms: readonly GlossaryEntry[] }
  | {
      readonly type: "translateBlock";
      readonly jobId: number;
      readonly blockId: string;
      readonly text: string;
      readonly mode: DecodeMode;
      readonly usePrevContext: boolean;
    };

export type WorkerToOffscreenMessage =
  | {
      readonly type: "ready";
      readonly requestId: number;
      readonly workerId: number;
      readonly initMs: number;
      readonly vocabSize: number;
      readonly lexiconEntries: number;
      readonly simd: boolean;
    }
  | {
      readonly type: "blockResult";
      readonly workerId: number;
      readonly jobId: number;
      readonly blockId: string;
      readonly translated: string;
      readonly tokens: number;
    }
  | {
      readonly type: "error";
      readonly workerId: number;
      readonly jobId?: number;
      readonly requestId?: number;
      readonly message: string;
    };
