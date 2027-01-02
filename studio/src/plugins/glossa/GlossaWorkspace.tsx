import {
  ArrowRight,
  BookOpenText,
  Check,
  Copy,
  Cpu,
  Loader2,
  Plus,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import {
  assembleStreamingOutput,
  splitDocumentChunks,
} from "../../../../models/glossa/web/src/chunker";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface LockedTerm {
  source: string;
  target: string;
  origin: "user" | "lexicon" | "entity";
}

interface CustomTerm {
  source: string;
  target: string;
}

interface WorkerSlot {
  id: number;
  worker: Worker;
  ready: boolean;
  busy: boolean;
}

type DecodeMode = "auto" | "greedy" | "beam2";

const HARDWARE_CORES =
  typeof navigator !== "undefined"
    ? Math.max(1, Math.min(8, Number(navigator.hardwareConcurrency) || 4))
    : 4;
const DEFAULT_POOL_SIZE = Math.max(1, Math.min(4, HARDWARE_CORES));

const PRESETS: Record<
  string,
  {
    label: { en: string; zh: string };
    text: string;
    glossary: readonly [string, string][];
    accent?: boolean;
  }
> = {
  tech: {
    label: { en: "Tech Paper", zh: "技术论文" },
    text: "The simulation results show that the proposed solution significantly outperforms existing state-of-the-art scheduling solutions.",
    glossary: [],
  },
  markdown: {
    label: { en: "Long Markdown", zh: "长篇 Markdown" },
    text: [
      "## Local-First Neural Translation in WebAssembly",
      "",
      "Modern engineering teams read thousands of words of technical documentation, RFCs, and release notes every day. Shipping every paragraph to a remote cloud API introduces latency, recurring token costs, and privacy concerns for proprietary repositories.",
      "",
      "Glossa runs a compact 52.6M-parameter encoder-decoder model completely inside the browser using pure-Rust WebAssembly SIMD128. On startup, the runtime unpacks `Q4_Mixed` weights into aligned `int8` blocks in ~55 ms and distributes document paragraphs across a parallel Web Worker pool.",
      "",
      "```rust",
      "let translator = WasmGlossa::new(glm_bytes, glx_bytes, vocab_json)?;",
      'let zh = translator.translate_with_mode(paragraph, "auto", true);',
      "```",
      "",
      "### Key Guarantees for Technical Markdown",
      "",
      "- **Zero code corruption**: fenced code blocks, inline `code_spans`, URLs like `https://github.com/tyrchen/tensa-zoo`, and CLI flags such as `--release` pass through untouched.",
      "- **Deterministic terminology**: Pass-1 scans the full document in under 5 ms to lock product names, acronyms, and hot-swappable custom overrides before decoding begins.",
      "- **Multi-core throughput**: long posts and design docs automatically fan out across up to 4 Web Workers with work-stealing dispatch and instant cancellation while you type.",
    ].join("\n"),
    glossary: [],
  },
  un: {
    label: { en: "UN General", zh: "通用外交" },
    text: "The committee emphasized that international cooperation and transparent governance are essential to achieving sustainable economic development and long-term regional stability.",
    glossary: [],
  },
  counterfactual: {
    label: { en: "Counterfactual Stress", zh: "反事实术语锁定" },
    text: "The kernel schedules memory allocations at compile time, while the transformer achieved lower perplexity on the benchmark without violating the borrow checker.",
    glossary: [
      ["kernel", "霜月内核"],
      ["transformer", "蓝鲸协议"],
      ["borrow checker", "星纹矩阵"],
    ],
    accent: true,
  },
};

const COUNTERFACTUAL_TRIO: readonly [string, string][] = [
  ["kernel", "霜月内核"],
  ["transformer", "蓝鲸协议"],
  ["borrow checker", "星纹矩阵"],
];

interface HighlightSegment {
  text: string;
  term: LockedTerm | null;
}

function buildHighlightSegments(outputText: string, lockedTerms: LockedTerm[]): HighlightSegment[] {
  if (!outputText) return [];
  const targets = lockedTerms
    .filter((t) => t.target && t.target.length > 0)
    .sort((a, b) => {
      if (b.target.length !== a.target.length) return b.target.length - a.target.length;
      if (a.origin !== b.origin) return a.origin === "user" ? -1 : 1;
      return 0;
    });
  if (targets.length === 0) return [{ text: outputText, term: null }];

  const segments: HighlightSegment[] = [];
  let cursor = 0;
  while (cursor < outputText.length) {
    let bestIdx = -1;
    let bestTerm: LockedTerm | null = null;
    for (const term of targets) {
      const idx = outputText.indexOf(term.target, cursor);
      if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
        bestIdx = idx;
        bestTerm = term;
      }
    }
    if (bestIdx === -1 || !bestTerm) {
      segments.push({ text: outputText.slice(cursor), term: null });
      break;
    }
    if (bestIdx > cursor) {
      segments.push({ text: outputText.slice(cursor, bestIdx), term: null });
    }
    segments.push({ text: bestTerm.target, term: bestTerm });
    cursor = bestIdx + bestTerm.target.length;
  }
  return segments;
}

export function GlossaWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading WASM + 32.6 MiB Q4_Mixed Glossa V5 weights...",
  );
  const [backendLabel, setBackendLabel] = useState("—");
  const [workerLimit, setWorkerLimit] = useState<number>(DEFAULT_POOL_SIZE);
  const [readyWorkers, setReadyWorkers] = useState<number>(0);
  const [decodeMode, setDecodeMode] = useState<DecodeMode>("auto");

  const [sourceText, setSourceText] = useState(PRESETS.markdown!.text);
  const [translatedText, setTranslatedText] = useState("");
  const [lockedTerms, setLockedTerms] = useState<LockedTerm[]>([]);
  const [customTerms, setCustomTerms] = useState<CustomTerm[]>([]);
  const [newSrc, setNewSrc] = useState("");
  const [newTgt, setNewTgt] = useState("");

  const [isStreaming, setIsStreaming] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [copied, setCopied] = useState(false);

  const [metrics, setMetrics] = useState({
    latencyMs: "—",
    throughput: "—",
    chunks: "—",
    vocabLexicon: "—",
    initMs: "—",
  });

  const poolRef = useRef<WorkerSlot[]>([]);
  const assetsRef = useRef<{
    wasmModule: WebAssembly.Module;
    glmBytes: Uint8Array;
    glxBytes: Uint8Array;
    vocabText: string;
  } | null>(null);
  const jobIdRef = useRef(0);
  const activeJobRef = useRef<{
    jobId: number;
    t0: number;
    chunks: Array<{ segIdx: number; text: string }>;
    outParts: Array<string | null>;
    nextChunkIdx: number;
    completedChunks: number;
    maxCompletedSegIdx: number;
    totalTokens: number;
    mode: DecodeMode;
  } | null>(null);
  const workerLimitRef = useRef(workerLimit);
  workerLimitRef.current = workerLimit;
  const customTermsRef = useRef(customTerms);
  customTermsRef.current = customTerms;

  const workerChoices = useMemo(() => {
    const set = new Set<number>([1, 2, 4, 6].filter((n) => n <= HARDWARE_CORES));
    set.add(DEFAULT_POOL_SIZE);
    return Array.from(set).sort((a, b) => a - b);
  }, []);

  const dispatchNextChunk = useCallback((slot: WorkerSlot) => {
    const job = activeJobRef.current;
    if (!job || slot.busy || !slot.ready) return;
    if (slot.id >= workerLimitRef.current) return;
    if (job.nextChunkIdx >= job.chunks.length) return;

    const chunkIdx = job.nextChunkIdx++;
    const chunk = job.chunks[chunkIdx]!;
    slot.busy = true;
    slot.worker.postMessage({
      type: "translateChunk",
      jobId: job.jobId,
      chunkIdx,
      segIdx: chunk.segIdx,
      text: chunk.text,
      mode: job.mode,
      usePrevContext: true,
    });
  }, []);

  const drainPendingChunks = useCallback(() => {
    const pool = poolRef.current;
    const limit = Math.min(workerLimitRef.current, pool.length);
    for (let i = 0; i < limit; i++) {
      dispatchNextChunk(pool[i]!);
    }
  }, [dispatchNextChunk]);

  const spawnWorker = useCallback(
    (id: number, onFirstReady?: (vocabSize: number, lexiconEntries: number, initMs: number) => void) => {
      const assets = assetsRef.current;
      if (!assets) return;
      const workerUrl = new URL("./workers/glossa-worker.js", window.location.href);
      const worker = new Worker(workerUrl, { type: "module" });
      const slot: WorkerSlot = { id, worker, ready: false, busy: false };
      poolRef.current[id] = slot;

      worker.addEventListener("message", (e: MessageEvent) => {
        const msg = e.data;
        if (msg.type === "ready") {
          slot.ready = true;
          slot.busy = false;
          setReadyWorkers(poolRef.current.filter((s) => s?.ready).length);
          if (id === 0 && onFirstReady) {
            onFirstReady(msg.vocabSize, msg.lexiconEntries, msg.initMs);
          }
          drainPendingChunks();
          return;
        }

        if (msg.type === "terms") {
          if (msg.jobId === jobIdRef.current && Array.isArray(msg.lockedTerms)) {
            setLockedTerms(msg.lockedTerms as LockedTerm[]);
          }
          return;
        }

        if (msg.type === "chunkResult") {
          slot.busy = false;
          const job = activeJobRef.current;
          if (!job || msg.jobId !== job.jobId) return;

          job.outParts[msg.segIdx] = msg.translated;
          job.completedChunks += 1;
          job.totalTokens += msg.tokens || 0;
          if (msg.segIdx > job.maxCompletedSegIdx) {
            job.maxCompletedSegIdx = msg.segIdx;
          }

          const pct = Math.round((job.completedChunks / job.chunks.length) * 100);
          setProgressPct(pct);

          const isFinal = job.completedChunks === job.chunks.length;
          const assembled = assembleStreamingOutput(
            job.outParts,
            job.maxCompletedSegIdx,
            isFinal,
          );
          setTranslatedText(assembled);

          if (isFinal) {
            const elapsedMs = performance.now() - job.t0;
            const tokPerSec = elapsedMs > 0 ? (job.totalTokens / (elapsedMs / 1000)).toFixed(0) : "0";
            setMetrics((prev) => ({
              ...prev,
              latencyMs: `${elapsedMs.toFixed(0)} ms`,
              throughput: `${tokPerSec} tok/s`,
              chunks: `${job.chunks.length}`,
            }));
            setIsStreaming(false);
            activeJobRef.current = null;
          } else {
            dispatchNextChunk(slot);
          }
          return;
        }

        if (msg.type === "error") {
          slot.busy = false;
          if (msg.jobId === jobIdRef.current) {
            setIsStreaming(false);
            activeJobRef.current = null;
          }
          setStatusMsg(`Worker #${id} error: ${msg.message}`);
        }
      });

      worker.postMessage({
        type: "init",
        workerId: id,
        requestId: 1,
        wasmModule: assets.wasmModule,
        glmBytes: assets.glmBytes,
        glxBytes: assets.glxBytes,
        vocabText: assets.vocabText,
        terms: customTermsRef.current,
      });
    },
    [dispatchNextChunk, drainPendingChunks],
  );

  // Sync worker pool size when user increases workerLimit
  useEffect(() => {
    if (status !== "ready" || !assetsRef.current) return;
    for (let i = poolRef.current.length; i < workerLimit; i++) {
      spawnWorker(i);
    }
    setReadyWorkers(
      poolRef.current.slice(0, workerLimit).filter((s) => s?.ready).length,
    );
  }, [spawnWorker, status, workerLimit]);

  // Initial load: compile WASM once + load 3 golden assets via Cache API / HF CDN
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { target: wasmUrl, relaxed } = selectWasmVariant(
          new URL("./vendor/glossa_core_bg.wasm", window.location.href).href,
          new URL("./vendor/glossa_core_relaxed_bg.wasm", window.location.href).href,
        );
        const tierLabel = relaxed ? "Relaxed-SIMD" : "SIMD128";
        setBackendLabel(tierLabel);

        setStatusMsg("Compiling Glossa WASM engine & loading 32.6 MiB Q4_Mixed weights...");
        const [wasmResp, glmRes, glxRes, vocabRes] = await Promise.all([
          fetch(wasmUrl),
          loadStudioModelBytes("./models/glossa_en2zh_v5_q4_mixed.glm", {
            label: "Glossa V5 Q4_Mixed (.glm)",
            onStatus: (msg) => {
              if (!cancelled) setStatusMsg(msg);
            },
          }),
          loadStudioModelBytes("./models/glossa_en2zh_v5_5.glx", {
            label: "Glossa V5.5 Lexicon (.glx)",
          }),
          loadStudioModelBytes("./models/glossa_vocab_32k.json", {
            label: "Glossa 32K Vocab",
          }),
        ]);
        if (cancelled) return;
        if (!wasmResp.ok) {
          throw new Error(`Failed to fetch WASM binary (${wasmResp.status})`);
        }
        const wasmBuf = await wasmResp.arrayBuffer();
        const wasmModule = await WebAssembly.compile(wasmBuf);
        const vocabText = new TextDecoder("utf-8").decode(vocabRes.bytes);

        if (cancelled) return;
        assetsRef.current = {
          wasmModule,
          glmBytes: glmRes.bytes,
          glxBytes: glxRes.bytes,
          vocabText,
        };

        setStatusMsg("Unpacking Q4_Mixed → INT8 SIMD128 blocks in Web Worker pool...");
        spawnWorker(0, (vocabSize, lexiconEntries, initMs) => {
          if (cancelled) return;
          setMetrics((prev) => ({
            ...prev,
            vocabLexicon: `${vocabSize.toLocaleString()} / ${lexiconEntries}`,
            initMs: `${initMs.toFixed(0)} ms`,
          }));
          setStatus("ready");
          setStatusMsg(
            `Ready · 32.6 MiB Q4_Mixed .glm + 370-term .glx v2 · ${tierLabel} · ${workerLimitRef.current}× Workers`,
          );
          // Spawn remaining workers in background after worker #0 is ready
          for (let i = 1; i < workerLimitRef.current; i++) {
            spawnWorker(i);
          }
        });
      } catch (err) {
        if (!cancelled) {
          setStatus("error");
          setStatusMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();

    return () => {
      cancelled = true;
      for (const slot of poolRef.current) {
        slot?.worker.terminate();
      }
      poolRef.current = [];
      activeJobRef.current = null;
    };
  }, [spawnWorker]);

  const syncTermsToWorkers = useCallback((terms: CustomTerm[]) => {
    for (const slot of poolRef.current) {
      if (slot?.ready) {
        slot.worker.postMessage({ type: "setTerms", terms });
      }
    }
  }, []);

  const stopTranslation = useCallback(() => {
    jobIdRef.current += 1;
    activeJobRef.current = null;
    setIsStreaming(false);
    setProgressPct(0);
    // Recycle busy workers cleanly so in-flight synchronous WASM calls stop immediately
    for (const slot of poolRef.current) {
      if (slot?.busy) {
        slot.worker.terminate();
        spawnWorker(slot.id);
      }
    }
  }, [spawnWorker]);

  const runTranslate = useCallback(
    (overrideText?: string, overrideTerms?: CustomTerm[], overrideMode?: DecodeMode) => {
      const text = overrideText ?? sourceText;
      if (overrideText !== undefined) setSourceText(overrideText);

      if (overrideTerms !== undefined) {
        setCustomTerms(overrideTerms);
        customTermsRef.current = overrideTerms;
        syncTermsToWorkers(overrideTerms);
      }

      const trimmed = text.trim();
      if (!trimmed) {
        setTranslatedText("");
        setLockedTerms([]);
        return;
      }

      const pool = poolRef.current;
      const readySlot = pool.find((s) => s?.ready);
      if (!readySlot) return;

      const jobId = ++jobIdRef.current;
      const segments = splitDocumentChunks(text);
      const chunks: Array<{ segIdx: number; text: string }> = [];
      const outParts: Array<string | null> = segments.map((s, segIdx) => {
        if (s.kind === "chunk") {
          chunks.push({ segIdx, text: s.text });
          return null;
        }
        return s.text;
      });

      // Ask worker 0 (or first ready worker) to run Pass-1 DocSymTable inspection
      readySlot.worker.postMessage({ type: "inspectTerms", jobId, text });

      if (chunks.length === 0) {
        setTranslatedText(segments.map((s) => s.text).join(""));
        setIsStreaming(false);
        setProgressPct(100);
        return;
      }

      activeJobRef.current = {
        jobId,
        t0: performance.now(),
        chunks,
        outParts,
        nextChunkIdx: 0,
        completedChunks: 0,
        maxCompletedSegIdx: -1,
        totalTokens: 0,
        mode: overrideMode ?? decodeMode,
      };
      setIsStreaming(true);
      setProgressPct(0);
      drainPendingChunks();
    },
    [decodeMode, drainPendingChunks, sourceText, syncTermsToWorkers],
  );

  // Auto-run initial translation once worker #0 becomes ready
  const didInitialRunRef = useRef(false);
  useEffect(() => {
    if (status === "ready" && !didInitialRunRef.current) {
      didInitialRunRef.current = true;
      runTranslate();
    }
  }, [runTranslate, status]);

  const addCustomTerm = useCallback(
    (source: string, target: string) => {
      const s = source.trim();
      const g = target.trim();
      if (!s || !g) return;
      const norm = s.toLowerCase();
      const next = [
        ...customTermsRef.current.filter((item) => item.source.toLowerCase() !== norm),
        { source: s, target: g },
      ];
      setNewSrc("");
      setNewTgt("");
      runTranslate(undefined, next);
    },
    [runTranslate],
  );

  const removeCustomTerm = useCallback(
    (source: string) => {
      const norm = source.toLowerCase();
      const next = customTermsRef.current.filter((item) => item.source.toLowerCase() !== norm);
      runTranslate(undefined, next);
    },
    [runTranslate],
  );

  const clearCustomTerms = useCallback(() => {
    runTranslate(undefined, []);
  }, [runTranslate]);

  const applyAllCounterfactual = useCallback(() => {
    const next: CustomTerm[] = COUNTERFACTUAL_TRIO.map(([source, target]) => ({
      source,
      target,
    }));
    runTranslate(PRESETS.counterfactual!.text, next);
  }, [runTranslate]);

  const handleCopy = useCallback(async () => {
    if (!translatedText) return;
    try {
      await navigator.clipboard.writeText(translatedText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard restrictions
    }
  }, [translatedText]);

  const highlightSegments = useMemo(
    () => buildHighlightSegments(translatedText, lockedTerms),
    [lockedTerms, translatedText],
  );

  const wordCount = useMemo(() => {
    const trimmed = sourceText.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }, [sourceText]);

  return (
    <div className="w-full space-y-5">
      {/* Main Translation Workspace */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <BookOpenText className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "Glossa V5 · Offline EN→ZH Translation with Pass-1 Glossary Locking",
                  zh: "Glossa V5 · 浏览器纯离线英译中与 Pass-1 术语锁定",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Worker Pool Selector */}
            <div className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs">
              <Cpu className="h-3.5 w-3.5 text-accent" />
              <span className="text-ink-muted">{t({ en: "Workers:", zh: "并行：" })}</span>
              {workerChoices.map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => setWorkerLimit(n)}
                  className={`rounded px-1.5 py-0.5 font-mono text-xs transition ${
                    workerLimit === n
                      ? "bg-accent text-white"
                      : "text-ink-muted hover:text-ink"
                  }`}
                >
                  {n}×
                </button>
              ))}
              <span className="font-mono text-[11px] text-ink-faint">
                ({Math.min(readyWorkers, workerLimit)}/{workerLimit})
              </span>
            </div>

            <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
              Q4_Mixed · {backendLabel}
            </span>
          </div>
        </div>

        {/* Presets & Decode Mode */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">
            {Object.entries(PRESETS).map(([key, preset]) => (
              <button
                key={key}
                type="button"
                disabled={status !== "ready"}
                onClick={() =>
                  runTranslate(
                    preset.text,
                    preset.glossary.map(([source, target]) => ({ source, target })),
                  )
                }
                className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                  sourceText === preset.text
                    ? "border-accent bg-accent/10 text-accent"
                    : preset.accent
                      ? "border-emerald-brand/40 bg-emerald-brand/5 text-emerald-brand hover:border-emerald-brand"
                      : "border-hairline bg-surface-soft/70 text-ink-muted hover:border-accent/50 hover:text-ink"
                } disabled:opacity-50`}
              >
                {t(preset.label)}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5 text-xs">
            <span className="text-ink-muted">{t({ en: "Decoding:", zh: "解码：" })}</span>
            {(["auto", "greedy", "beam2"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setDecodeMode(m)}
                className={`rounded-lg border px-2 py-1 font-mono text-xs transition ${
                  decodeMode === m
                    ? "border-accent bg-accent/10 text-accent"
                    : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
                }`}
              >
                {m === "auto" ? "Auto" : m === "greedy" ? "Greedy" : "Beam=2"}
              </button>
            ))}
          </div>
        </div>

        {/* Streaming Progress Bar */}
        {isStreaming && (
          <div className="mt-3 h-1 w-full overflow-hidden rounded-full bg-surface-soft">
            <div
              className="h-full bg-accent transition-all duration-150"
              style={{ width: `${Math.max(5, progressPct)}%` }}
            />
          </div>
        )}

        {/* Side-by-Side Source & Target */}
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="flex flex-col">
            <div className="mb-1.5 flex items-center justify-between">
              <label className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({ en: "English Source (Markdown / Prose)", zh: "英文原文（支持 Markdown 与代码护盾）" })}
              </label>
              <span className="font-mono text-xs text-ink-faint">
                {wordCount} {t({ en: "words", zh: "词" })}
              </span>
            </div>
            <textarea
              rows={11}
              value={sourceText}
              onChange={(e) => setSourceText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  runTranslate();
                }
              }}
              spellCheck={false}
              placeholder={t({
                en: "Paste English prose or Markdown (Ctrl / ⌘ + Enter to translate)...",
                zh: "输入或粘贴英文段落 / Markdown 文档（Ctrl / ⌘ + Enter 立即翻译）...",
              })}
              className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-3 font-mono text-xs leading-relaxed text-ink outline-none focus:border-accent"
            />
          </div>

          <div className="flex flex-col">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-emerald-brand">
                {t({ en: "Chinese Translation (0 Network Calls)", zh: "中文译文（0 网络请求）" })}
              </span>
              <div className="flex items-center gap-2">
                {isStreaming && (
                  <button
                    type="button"
                    onClick={stopTranslation}
                    className="inline-flex items-center gap-1 rounded-md border border-red-500/40 bg-red-500/10 px-2 py-0.5 text-xs text-red-500 hover:bg-red-500/20"
                  >
                    <Square className="h-3 w-3" />
                    {t({ en: "Stop", zh: "停止" })}
                  </button>
                )}
                {translatedText && (
                  <button
                    type="button"
                    onClick={() => void handleCopy()}
                    className="inline-flex items-center gap-1 text-xs text-ink-muted hover:text-ink"
                  >
                    {copied ? (
                      <Check className="h-3.5 w-3.5 text-emerald-brand" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    {copied
                      ? t({ en: "Copied", zh: "已复制" })
                      : t({ en: "Copy", zh: "复制译文" })}
                  </button>
                )}
              </div>
            </div>
            <div className="min-h-[260px] flex-1 overflow-auto whitespace-pre-wrap rounded-xl border border-hairline bg-surface-soft/50 px-3.5 py-3 text-sm leading-relaxed text-ink">
              {translatedText ? (
                highlightSegments.map((seg, idx) =>
                  seg.term ? (
                    <mark
                      key={idx}
                      title={`Pass-1 locked (${seg.term.origin}): ${seg.term.source} → ${seg.term.target}`}
                      className={
                        seg.term.origin === "user"
                          ? "rounded bg-accent/20 px-1 py-0.5 text-accent"
                          : "rounded bg-emerald-brand/15 px-1 py-0.5 text-emerald-brand"
                      }
                    >
                      {seg.text}
                    </mark>
                  ) : (
                    <Fragment key={idx}>{seg.text}</Fragment>
                  ),
                )
              ) : isStreaming || status === "loading" ? (
                <span className="inline-flex items-center gap-2 text-sm text-ink-muted">
                  <Loader2 className="h-4 w-4 animate-spin text-accent" />
                  {t({ en: "Translating locally in WASM...", zh: "正在本地 WASM 并行翻译..." })}
                </span>
              ) : (
                <span className="text-sm text-ink-faint">
                  {t({
                    en: "Click Translate or press ⌘+Enter to run local multi-worker EN→ZH translation.",
                    zh: "点击「立即翻译」或按 ⌘+Enter 启动本地多 Worker 英译中翻译。",
                  })}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Action Row + Pass-1 Locked Terms Strip */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={status !== "ready" || !sourceText.trim()}
              onClick={() => runTranslate()}
              className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
            >
              {status === "loading" || isStreaming ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {t({ en: "Translate Locally", zh: "本地并行翻译" })}
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => {
                setSourceText("");
                setTranslatedText("");
                setLockedTerms([]);
              }}
              className="rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
            >
              {t({ en: "Clear", zh: "清空" })}
            </button>
          </div>

          <span className="text-xs text-ink-faint">
            {t({ en: "Pass-1 DocSymTable locked:", zh: "Pass-1 全文锁定术语：" })}{" "}
            <strong className="font-mono text-ink">{lockedTerms.length}</strong>
          </span>
        </div>

        {/* Locked Term Pills */}
        {lockedTerms.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5 border-t border-hairline pt-3">
            {lockedTerms.map((item) => (
              <span
                key={`${item.origin}:${item.source}`}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs ${
                  item.origin === "user"
                    ? "border-accent/40 bg-accent/10 text-accent"
                    : "border-emerald-brand/30 bg-emerald-brand/10 text-emerald-brand"
                }`}
              >
                <span>
                  {item.source} → {item.target}
                </span>
                <span className="font-mono text-[10px] uppercase opacity-75">
                  {item.origin === "user" ? "override" : item.origin === "lexicon" ? "glx" : "ent"}
                </span>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Hot-Swappable Runtime Glossary Panel */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-ink">
              {t({
                en: "Hot-Swappable Runtime Glossary (Pass-1 Anchoring)",
                zh: "热插拔运行时术语表（Pass-1 锚定与指针复制）",
              })}
            </h3>
            <p className="text-xs text-ink-muted">
              {t({
                en: "Override any English term deterministically at runtime and re-translate immediately in-browser.",
                zh: "在浏览器中动态覆盖任意英文术语的指定中文译名，无需重新训练模型即可立即生效。",
              })}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {COUNTERFACTUAL_TRIO.map(([src, tgt]) => (
              <button
                key={src}
                type="button"
                disabled={status !== "ready"}
                onClick={() => addCustomTerm(src, tgt)}
                className="rounded-lg border border-accent/30 bg-accent/5 px-2.5 py-1 text-xs text-accent transition hover:bg-accent/15 disabled:opacity-50"
              >
                {src} → {tgt}
              </button>
            ))}
            <button
              type="button"
              disabled={status !== "ready"}
              onClick={applyAllCounterfactual}
              className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs font-medium text-ink hover:border-accent disabled:opacity-50"
            >
              {t({ en: "+ Apply All 3", zh: "+ 一键测试全部 3 项" })}
            </button>
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            addCustomTerm(newSrc, newTgt);
          }}
          className="mt-3 flex flex-wrap items-center gap-2"
        >
          <input
            type="text"
            value={newSrc}
            onChange={(e) => setNewSrc(e.target.value)}
            placeholder={t({ en: "English term (e.g. kernel)", zh: "英文术语（如 kernel）" })}
            className="min-w-[180px] flex-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink outline-none focus:border-accent"
          />
          <span className="text-xs text-ink-faint">→</span>
          <input
            type="text"
            value={newTgt}
            onChange={(e) => setNewTgt(e.target.value)}
            placeholder={t({ en: "Forced Chinese gloss (e.g. 霜月内核)", zh: "指定中文译名（如 霜月内核）" })}
            className="min-w-[180px] flex-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink outline-none focus:border-accent"
          />
          <button
            type="submit"
            disabled={status !== "ready" || !newSrc.trim() || !newTgt.trim()}
            className="inline-flex items-center gap-1 rounded-xl bg-accent px-3.5 py-2 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" />
            {t({ en: "Add & Re-translate", zh: "添加并重译" })}
          </button>
          {customTerms.length > 0 && (
            <button
              type="button"
              onClick={clearCustomTerms}
              className="inline-flex items-center gap-1 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
            >
              <Trash2 className="h-3.5 w-3.5" />
              {t({ en: "Clear Overrides", zh: "清除覆盖" })}
            </button>
          )}
        </form>

        <div className="mt-3 flex flex-wrap gap-1.5">
          {customTerms.length === 0 ? (
            <span className="text-xs text-ink-faint">
              {t({
                en: "No custom overrides active (using 370-term .glx v2 technical lexicon).",
                zh: "当前未添加自定义覆盖（默认启用 370 词 .glx v2 技术领域词典）。",
              })}
            </span>
          ) : (
            customTerms.map((term) => (
              <span
                key={term.source}
                className="inline-flex items-center gap-1.5 rounded-full border border-accent/40 bg-accent/10 px-2.5 py-0.5 text-xs text-accent"
              >
                <span>
                  {term.source} → {term.target}
                </span>
                <button
                  type="button"
                  onClick={() => removeCustomTerm(term.source)}
                  aria-label={`Remove ${term.source}`}
                  className="rounded-full p-0.5 hover:bg-accent/20"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))
          )}
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Wall Latency", zh: "总耗时" })}
          value={metrics.latencyMs}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Throughput", zh: "解码吞吐" })}
          value={metrics.throughput}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Parallel Chunks", zh: "并行分块" })}
          value={metrics.chunks}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Vocab / .glx", zh: "词表 / 词典" })}
          value={metrics.vocabLexicon}
        />
        <TelemetryChip
          label={t({ en: "Worker Init", zh: "冷启解包" })}
          value={metrics.initMs}
        />
      </div>
    </div>
  );
}
