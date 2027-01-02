import {
  clearModelCache,
  fetchModelBytes,
  formatByteSize,
  selectWasmVariant,
} from "tensa-zoo-rt-web";
import {
  createInitialModelStatus,
  MODEL_CACHE_BUCKET,
  MODEL_URLS,
  type BackgroundToOffscreenMessage,
  type DecodeMode,
  type GlossaryEntry,
  type ModelStatus,
  type OffscreenToBackgroundMessage,
  type OffscreenToWorkerMessage,
  type TranslationBlockPayload,
  type WorkerCount,
  type WorkerToOffscreenMessage,
} from "./types";

interface WorkerSlot {
  readonly id: number;
  readonly worker: Worker;
  ready: boolean;
  busy: boolean;
}

interface CompiledAssets {
  readonly wasmModule: WebAssembly.Module;
  readonly glmBytes: Uint8Array;
  readonly glxBytes: Uint8Array;
  readonly vocabText: string;
  readonly relaxed: boolean;
}

interface SnippetOutcome {
  readonly ok: boolean;
  readonly translated?: string;
  readonly tokens?: number;
  readonly elapsedMs?: number;
  readonly error?: string;
}

interface ActiveJob {
  readonly jobId: number;
  readonly tabId: number;
  readonly totalBlocks: number;
  readonly mode: DecodeMode;
  readonly startedAt: number;
  readonly isSnippet: boolean;
  readonly onComplete?: (result: SnippetOutcome) => void;
  pending: TranslationBlockPayload[];
  completedBlocks: number;
  totalTokens: number;
  cancelled: boolean;
}

const pool: WorkerSlot[] = [];
let assets: CompiledAssets | null = null;
let loadPromise: Promise<void> | null = null;
let targetWorkers: WorkerCount = 2;
let currentGlossary: readonly GlossaryEntry[] = [];
let status: ModelStatus = createInitialModelStatus(targetWorkers);
const jobs = new Map<number, ActiveJob>();
let activeJobOrder: number[] = [];
let nextSnippetJobId = -1;

function emitToBackground(msg: OffscreenToBackgroundMessage): void {
  chrome.runtime.sendMessage(msg).catch(() => {
    // Background may be waking up or popup closed; ignore transient send errors.
  });
}

function updateStatus(patch: Partial<ModelStatus>): void {
  status = { ...status, ...patch };
  emitToBackground({
    target: "background",
    type: "modelStatus",
    status,
  });
}

function countReadyWorkers(): number {
  let count = 0;
  for (let i = 0; i < Math.min(pool.length, targetWorkers); i += 1) {
    if (pool[i]?.ready) count += 1;
  }
  return count;
}

async function areWeightsCached(): Promise<boolean> {
  try {
    if (typeof caches === "undefined") return false;
    const cache = await caches.open(MODEL_CACHE_BUCKET);
    const matches = await Promise.all([
      cache.match(MODEL_URLS.glm),
      cache.match(MODEL_URLS.glx),
      cache.match(MODEL_URLS.vocab),
    ]);
    return matches.every((m) => Boolean(m && m.ok));
  } catch {
    return false;
  }
}

function nextPendingJob(): ActiveJob | null {
  while (activeJobOrder.length > 0) {
    const id = activeJobOrder[0]!;
    const job = jobs.get(id);
    if (!job || job.cancelled || job.pending.length === 0) {
      activeJobOrder.shift();
      continue;
    }
    return job;
  }
  return null;
}

function dispatchNext(slot: WorkerSlot): void {
  if (!slot.ready || slot.busy) return;
  if (slot.id >= targetWorkers) return;

  const job = nextPendingJob();
  if (!job) return;

  const block = job.pending.shift();
  if (!block) return;
  slot.busy = true;

  const req: OffscreenToWorkerMessage = {
    type: "translateBlock",
    jobId: job.jobId,
    blockId: block.id,
    text: block.text,
    mode: job.mode,
    usePrevContext: !job.isSnippet,
  };
  slot.worker.postMessage(req);
}

function hoistPendingBlocks(tabId: number, blockIds: readonly string[]): void {
  if (blockIds.length === 0) return;
  const rank = new Map<string, number>();
  for (let i = 0; i < blockIds.length; i += 1) {
    rank.set(blockIds[i]!, i);
  }
  for (const job of jobs.values()) {
    if (job.isSnippet || job.cancelled || job.tabId !== tabId || job.pending.length <= 1) {
      continue;
    }
    const promoted: TranslationBlockPayload[] = [];
    const rest: TranslationBlockPayload[] = [];
    for (const block of job.pending) {
      if (rank.has(block.id)) {
        promoted.push(block);
      } else {
        rest.push(block);
      }
    }
    if (promoted.length > 0) {
      promoted.sort((a, b) => (rank.get(a.id) ?? 0) - (rank.get(b.id) ?? 0));
      job.pending = [...promoted, ...rest];
    }
  }
}

function drainQueue(): void {
  const limit = Math.min(targetWorkers, pool.length);
  for (let i = 0; i < limit; i += 1) {
    const slot = pool[i];
    if (slot) dispatchNext(slot);
  }
}

function syncGlossaryToWorkers(glossary: readonly GlossaryEntry[]): void {
  currentGlossary = glossary;
  const msg: OffscreenToWorkerMessage = {
    type: "setTerms",
    terms: glossary,
  };
  for (const slot of pool) {
    if (slot.ready) {
      slot.worker.postMessage(msg);
    }
  }
}

function spawnWorker(id: number): Promise<void> {
  if (!assets) {
    return Promise.reject(new Error("Glossa assets not compiled"));
  }
  if (pool[id]) {
    return Promise.resolve();
  }

  return new Promise<void>((resolve, reject) => {
    const worker = new Worker(chrome.runtime.getURL("worker.js"), {
      type: "module",
    });
    const slot: WorkerSlot = { id, worker, ready: false, busy: false };
    pool[id] = slot;

    let settled = false;

    worker.addEventListener("message", (e: MessageEvent<WorkerToOffscreenMessage>) => {
      const msg = e.data;
      if (msg.type === "ready") {
        slot.ready = true;
        slot.busy = false;
        const backend = !msg.simd
          ? "wasm-scalar"
          : assets?.relaxed
            ? "wasm-relaxed-simd"
            : "wasm-simd128";
        updateStatus({
          stage: "ready",
          cached: true,
          progressPct: 100,
          backend,
          readyWorkers: countReadyWorkers(),
          targetWorkers,
          vocabSize: msg.vocabSize,
          lexiconEntries: msg.lexiconEntries,
          initMs: status.initMs ?? msg.initMs,
          message: `Ready · ${backend === "wasm-relaxed-simd" ? "Relaxed-SIMD" : "SIMD128"} · ${countReadyWorkers()}/${targetWorkers}× Workers`,
          error: undefined,
        });
        if (!settled) {
          settled = true;
          resolve();
        }
        drainQueue();
        return;
      }

      if (msg.type === "blockResult") {
        slot.busy = false;
        const job = jobs.get(msg.jobId);
        if (job && !job.cancelled) {
          job.completedBlocks += 1;
          job.totalTokens += msg.tokens;

          if (job.isSnippet) {
            const elapsedMs = performance.now() - job.startedAt;
            jobs.delete(job.jobId);
            job.onComplete?.({
              ok: true,
              translated: msg.translated,
              tokens: msg.tokens,
              elapsedMs,
            });
          } else {
            emitToBackground({
              target: "background",
              type: "blockTranslated",
              jobId: job.jobId,
              tabId: job.tabId,
              blockId: msg.blockId,
              translated: msg.translated,
              tokens: msg.tokens,
              completedBlocks: job.completedBlocks,
              totalBlocks: job.totalBlocks,
            });

            if (job.completedBlocks >= job.totalBlocks) {
              const elapsedMs = performance.now() - job.startedAt;
              jobs.delete(job.jobId);
              emitToBackground({
                target: "background",
                type: "jobDone",
                jobId: job.jobId,
                tabId: job.tabId,
                completedBlocks: job.completedBlocks,
                totalBlocks: job.totalBlocks,
                totalTokens: job.totalTokens,
                elapsedMs,
              });
            }
          }
        }
        drainQueue();
        return;
      }

      if (msg.type === "error") {
        slot.busy = false;
        if (!settled && msg.requestId !== undefined) {
          settled = true;
          reject(new Error(msg.message));
        }
        if (msg.jobId !== undefined) {
          const job = jobs.get(msg.jobId);
          if (job && !job.cancelled) {
            job.cancelled = true;
            jobs.delete(job.jobId);
            if (job.isSnippet) {
              job.onComplete?.({ ok: false, error: msg.message });
            } else {
              emitToBackground({
                target: "background",
                type: "jobError",
                jobId: job.jobId,
                tabId: job.tabId,
                message: msg.message,
              });
            }
          }
        }
        drainQueue();
      }
    });

    worker.addEventListener("error", (err) => {
      slot.busy = false;
      const message = err.message || "Worker runtime error";
      if (!settled) {
        settled = true;
        reject(new Error(message));
      }
    });

    const initMsg: OffscreenToWorkerMessage = {
      type: "init",
      workerId: id,
      requestId: id + 1,
      wasmModule: assets!.wasmModule,
      glmBytes: assets!.glmBytes,
      glxBytes: assets!.glxBytes,
      vocabText: assets!.vocabText,
      terms: currentGlossary,
    };
    worker.postMessage(initMsg);
  });
}

function ensurePoolSize(desired: WorkerCount): void {
  targetWorkers = desired;
  if (!assets) {
    updateStatus({ targetWorkers });
    return;
  }
  for (let i = pool.length; i < desired; i += 1) {
    void spawnWorker(i).catch((err) => {
      updateStatus({
        error: err instanceof Error ? err.message : String(err),
      });
    });
  }
  const ready = countReadyWorkers();
  updateStatus({
    targetWorkers,
    readyWorkers: ready,
    message:
      status.stage === "ready"
        ? `Ready · ${status.backend === "wasm-relaxed-simd" ? "Relaxed-SIMD" : "SIMD128"} · ${ready}/${targetWorkers}× Workers`
        : status.message,
  });
  drainQueue();
}

async function ensureEngineReady(
  desiredWorkers: WorkerCount,
  glossary: readonly GlossaryEntry[],
): Promise<void> {
  targetWorkers = desiredWorkers;
  currentGlossary = glossary;

  if (assets && pool[0]?.ready) {
    syncGlossaryToWorkers(glossary);
    ensurePoolSize(desiredWorkers);
    return;
  }

  if (loadPromise) {
    await loadPromise;
    syncGlossaryToWorkers(glossary);
    ensurePoolSize(desiredWorkers);
    return;
  }

  loadPromise = (async () => {
    try {
      const cachedBefore = await areWeightsCached();
      updateStatus({
        stage: cachedBefore ? "compiling" : "downloading",
        cached: cachedBefore,
        progressPct: cachedBefore ? 70 : 2,
        targetWorkers,
        message: cachedBefore
          ? "Loading cached offline weights (0 network calls)…"
          : "Downloading Glossa V5 weights from Hugging Face (one-time cache)…",
        error: undefined,
      });

      const baselineWasmUrl = chrome.runtime.getURL("vendor/glossa_core_bg.wasm");
      const relaxedWasmUrl = chrome.runtime.getURL("vendor/glossa_core_relaxed_bg.wasm");
      const { target: wasmUrl, relaxed } = selectWasmVariant(baselineWasmUrl, relaxedWasmUrl);

      let lastReportedPct = -1;

      const [wasmResp, glmRes, glxRes, vocabRes] = await Promise.all([
        fetch(wasmUrl),
        fetchModelBytes(MODEL_URLS.glm, {
          skipLocal: true,
          cacheName: MODEL_CACHE_BUCKET,
          onProgress: (p) => {
            const pct =
              p.total && p.total > 0
                ? Math.min(95, Math.round((p.loaded / p.total) * 95))
                : 50;
            if (pct !== lastReportedPct) {
              lastReportedPct = pct;
              updateStatus({
                stage: p.source === "cache" ? "compiling" : "downloading",
                cached: p.source === "cache",
                progressPct: pct,
                loadedBytes: p.loaded,
                totalBytes: p.total,
                message:
                  p.source === "cache"
                    ? "Loaded Q4_Mixed weights from offline cache…"
                    : `Downloading weights: ${formatByteSize(p.loaded)}${p.total ? ` / ${formatByteSize(p.total)}` : ""} (${pct}%)`,
              });
            }
          },
        }),
        fetchModelBytes(MODEL_URLS.glx, {
          skipLocal: true,
          cacheName: MODEL_CACHE_BUCKET,
        }),
        fetchModelBytes(MODEL_URLS.vocab, {
          skipLocal: true,
          cacheName: MODEL_CACHE_BUCKET,
        }),
      ]);

      if (!wasmResp.ok) {
        throw new Error(`Failed to load bundled WASM (${wasmResp.status})`);
      }

      updateStatus({
        stage: "compiling",
        cached: true,
        progressPct: 96,
        message: `Compiling ${relaxed ? "Relaxed-SIMD" : "SIMD128"} WASM engine & unpacking INT8 blocks…`,
      });

      const wasmBuf = await wasmResp.arrayBuffer();
      const wasmModule = await WebAssembly.compile(wasmBuf);
      const vocabText = new TextDecoder("utf-8").decode(vocabRes.bytes);

      assets = {
        wasmModule,
        glmBytes: glmRes.bytes,
        glxBytes: glxRes.bytes,
        vocabText,
        relaxed,
      };

      // Bring up worker #0 first for fast time-to-first-block, then warm remaining workers.
      await spawnWorker(0);
      for (let i = 1; i < targetWorkers; i += 1) {
        void spawnWorker(i);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      updateStatus({
        stage: "error",
        message: `Engine init failed: ${message}`,
        error: message,
      });
      loadPromise = null;
      throw err;
    }
  })();

  await loadPromise;
}

async function handleClearCache(): Promise<void> {
  // Cancel any active jobs and tear down workers so memory is released cleanly.
  for (const job of jobs.values()) {
    job.cancelled = true;
  }
  jobs.clear();
  activeJobOrder = [];

  for (const slot of pool) {
    slot.worker.terminate();
  }
  pool.length = 0;
  assets = null;
  loadPromise = null;

  await clearModelCache(MODEL_CACHE_BUCKET);
  status = createInitialModelStatus(targetWorkers);
  updateStatus({
    stage: "idle",
    cached: false,
    progressPct: 0,
    message: "Offline cache cleared. Weights will re-download on next translation.",
  });
}

chrome.runtime.onMessage.addListener((raw, _sender, sendResponse) => {
  if (!raw || typeof raw !== "object") return false;
  const msg = raw as BackgroundToOffscreenMessage;
  if (msg.target !== "offscreen") return false;

  if (msg.type === "checkCache") {
    targetWorkers = msg.workerCount;
    void (async () => {
      if (assets && pool[0]?.ready) {
        sendResponse({ ok: true, status });
        return;
      }
      const cached = await areWeightsCached();
      updateStatus({
        stage: status.stage === "downloading" || status.stage === "compiling" ? status.stage : "idle",
        cached,
        targetWorkers,
        progressPct: cached ? 100 : status.progressPct,
        message: cached
          ? "Weights cached offline (0 network calls). Ready on demand."
          : "Weights not cached yet (~33 MiB one-time download from HF Hub).",
      });
      sendResponse({ ok: true, status });
    })();
    return true;
  }

  if (msg.type === "ensureReady") {
    void ensureEngineReady(msg.workerCount, msg.glossary)
      .then(() => sendResponse({ ok: true, status }))
      .catch((err) =>
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
          status,
        }),
      );
    return true;
  }

  if (msg.type === "setWorkerCount") {
    ensurePoolSize(msg.workerCount);
    sendResponse({ ok: true, status });
    return false;
  }

  if (msg.type === "setGlossary") {
    syncGlossaryToWorkers(msg.glossary);
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "cancelJob") {
    const job = jobs.get(msg.jobId);
    if (job) {
      job.cancelled = true;
      jobs.delete(msg.jobId);
    }
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "clearCache") {
    void handleClearCache()
      .then(() => sendResponse({ ok: true, status }))
      .catch((err) =>
        sendResponse({ ok: false, error: err instanceof Error ? err.message : String(err) }),
      );
    return true;
  }

  if (msg.type === "prioritizeBlocks") {
    hoistPendingBlocks(msg.tabId, msg.blockIds);
    drainQueue();
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "translateSnippet") {
    void (async () => {
      try {
        await ensureEngineReady(msg.workerCount, msg.glossary);
        const text = msg.text.replace(/\s+/g, " ").trim();
        if (!text) {
          sendResponse({ ok: false, error: "Empty selection text." });
          return;
        }
        const jobId = nextSnippetJobId--;
        const job: ActiveJob = {
          jobId,
          tabId: -1,
          totalBlocks: 1,
          mode: msg.mode ?? "auto",
          startedAt: performance.now(),
          isSnippet: true,
          pending: [{ id: `snippet-${Math.abs(jobId)}`, text }],
          completedBlocks: 0,
          totalTokens: 0,
          cancelled: false,
          onComplete: (outcome) => {
            sendResponse(outcome);
          },
        };
        jobs.set(jobId, job);
        // Priority-insert snippets ahead of background offscreen page blocks.
        activeJobOrder.unshift(jobId);
        drainQueue();
      } catch (err) {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    })();
    return true;
  }

  if (msg.type === "translateBatch") {
    void (async () => {
      try {
        await ensureEngineReady(msg.workerCount, msg.glossary);
        if (msg.blocks.length === 0) {
          emitToBackground({
            target: "background",
            type: "jobDone",
            jobId: msg.jobId,
            tabId: msg.tabId,
            completedBlocks: 0,
            totalBlocks: 0,
            totalTokens: 0,
            elapsedMs: 0,
          });
          sendResponse({ ok: true });
          return;
        }

        // Cancel any superseded in-flight job for the same tab.
        for (const existing of jobs.values()) {
          if (!existing.isSnippet && existing.tabId === msg.tabId) {
            existing.cancelled = true;
            jobs.delete(existing.jobId);
          }
        }

        const job: ActiveJob = {
          jobId: msg.jobId,
          tabId: msg.tabId,
          totalBlocks: msg.blocks.length,
          mode: msg.mode ?? "auto",
          startedAt: performance.now(),
          isSnippet: false,
          pending: [...msg.blocks],
          completedBlocks: 0,
          totalTokens: 0,
          cancelled: false,
        };
        jobs.set(job.jobId, job);
        activeJobOrder.push(job.jobId);
        drainQueue();
        sendResponse({ ok: true });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        emitToBackground({
          target: "background",
          type: "jobError",
          jobId: msg.jobId,
          tabId: msg.tabId,
          message,
        });
        sendResponse({ ok: false, error: message });
      }
    })();
    return true;
  }

  return false;
});
