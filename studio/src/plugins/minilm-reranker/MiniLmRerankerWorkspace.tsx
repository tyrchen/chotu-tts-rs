import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Loader2,
  Minus,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmMiniLmRerankerHandle {
  tokenize_pair(query: string, doc: string, maxLen: number): Uint32Array;
  score(query: string, doc: string, maxLen: number): number;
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

interface RagPreset {
  id: string;
  label: { en: string; zh: string };
  query: string;
  /** Intentionally ordered like a noisy initial BM25/vector retrieval list so rerank deltas pop. */
  passages: readonly string[];
}

const RAG_PRESETS: readonly RagPreset[] = [
  {
    id: "wasm-simd",
    label: { en: "WASM SIMD AI", zh: "WASM SIMD 推理" },
    query: "How does WebAssembly SIMD accelerate browser AI inference?",
    passages: [
      "WebAssembly is a portable binary instruction format for a stack-based virtual machine designed as a compilation target for programming languages.",
      "To make fluffy scrambled eggs, whisk the eggs with a pinch of salt and cook slowly over low heat in a buttered non-stick skillet.",
      "Running machine learning models locally in browsers using Rust compiled to WebAssembly avoids server round-trips and keeps user data private.",
      "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, extending from the Arctic Ocean in the north to the Southern Ocean in the south.",
      "WebAssembly SIMD128 and Relaxed-SIMD vectorize 4-wide float32 and 16-wide int8 dot products directly in the browser, accelerating neural network matrix multiplications without plugins.",
    ],
  },
  {
    id: "rust-borrow",
    label: { en: "Rust Ownership", zh: "Rust 内存安全" },
    query: "Why does Rust prevent data races at compile time without a garbage collector?",
    passages: [
      "Go uses a concurrent mark-and-sweep garbage collector to automatically reclaim heap memory allocated by goroutines.",
      "Rust's cargo package manager resolves dependency graphs and downloads crates from crates.io during project builds.",
      "Coffee beans are roasted at temperatures between 180 and 240 degrees Celsius to develop aroma and flavor compounds.",
      "Rust enforces ownership and borrowing rules at compile time: each value has one owner and either multiple immutable references or one mutable reference, statically eliminating data races and use-after-free bugs without GC overhead.",
      "Static typing allows compilers to detect mismatched function arguments before a program is deployed to production.",
    ],
  },
  {
    id: "rag-rerank",
    label: { en: "RAG Reranking", zh: "RAG 精排原理" },
    query: "What is the advantage of a cross-encoder reranker over bi-encoder vector search?",
    passages: [
      "Approximate nearest neighbor indexes such as HNSW speed up billion-scale vector retrieval by navigating multi-layer proximity graphs.",
      "SQL databases use B-tree indexes to answer range queries and exact primary key lookups in logarithmic time.",
      "Bi-encoders embed queries and documents independently into fixed-size vectors, making initial retrieval fast across millions of documents.",
      "A cross-encoder concatenates the query and candidate passage together so every query token attends directly to every document token across all transformer layers, yielding far higher ranking precision on the top-K retrieved candidates.",
      "Mount Everest lies in the Mahalangur Himal sub-range of the Himalayas on the border between Nepal and China.",
    ],
  },
];

interface RankedPassage {
  originalIndex: number;
  text: string;
  logit: number;
  score: number;
  rank: number;
  rankDelta: number;
}

export function MiniLmRerankerWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading 72 KB WASM + 12.3 MiB Q4 MiniLM-L-6-v2 weights...",
  );
  const [tierLabel, setTierLabel] = useState("—");
  const [presetId, setPresetId] = useState(RAG_PRESETS[0]!.id);
  const [query, setQuery] = useState(RAG_PRESETS[0]!.query);
  const [passages, setPassages] = useState<string[]>([...RAG_PRESETS[0]!.passages]);
  const [newPassage, setNewPassage] = useState("");
  const [maxLen, setMaxLen] = useState(256);
  const [ranked, setRanked] = useState<RankedPassage[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [metrics, setMetrics] = useState({
    pairs: "—",
    msPerPair: "—",
    totalMs: "—",
    topLogit: "—",
    topProb: "—",
  });

  const engineRef = useRef<WasmMiniLmRerankerHandle | null>(null);
  const modRef = useRef<WasmMiniLmModule | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/minilm_reranker_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/minilm_reranker_core_bg.wasm", window.location.href).href,
          new URL("./vendor/minilm_reranker_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmMiniLmModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/minilm_l6_reranker_q4.rerank", {
          label: "MiniLM-L6 Reranker Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmMiniLmReranker(bytes);
        modRef.current = mod;
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmMiniLmReranker.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tier = caps.relaxedSimd
          ? "Relaxed-SIMD SDOT"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        setTierLabel(tier);
        setStatus("ready");
        setStatusMsg(`Ready · 12.3 MiB Q4 RRK1 · 6L/384d Cross-Encoder · ${tier}`);
      } catch (err) {
        if (!cancelled) {
          setStatus("error");
          setStatusMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, []);

  const runRerank = useCallback((qText: string, docs: string[], seqLimit: number) => {
    const eng = engineRef.current;
    const mod = modRef.current;
    if (!eng || !mod || !qText.trim() || docs.length === 0) {
      setRanked([]);
      return;
    }
    setIsRunning(true);
    setTimeout(() => {
      const sanitized = docs.map((d) => d.replace(/\r?\n/g, " ")).join("\n");
      const t0 = performance.now();
      const logits = eng.rerank(qText, sanitized, seqLimit);
      const totalMs = performance.now() - t0;
      const msPerPair = totalMs / docs.length;

      const items: RankedPassage[] = docs.map((text, originalIndex) => {
        const logit = logits[originalIndex] ?? 0;
        const score = mod.WasmMiniLmReranker.sigmoid(logit);
        return {
          originalIndex,
          text,
          logit,
          score,
          rank: 0,
          rankDelta: 0,
        };
      });

      items.sort((a, b) => b.logit - a.logit);
      for (let i = 0; i < items.length; i++) {
        const item = items[i]!;
        item.rank = i + 1;
        item.rankDelta = item.originalIndex + 1 - item.rank;
      }

      setRanked(items);
      const top = items[0];
      setMetrics({
        pairs: String(docs.length),
        msPerPair: `${msPerPair.toFixed(1)} ms/pair`,
        totalMs: `${totalMs.toFixed(0)} ms`,
        topLogit: top ? `${top.logit >= 0 ? "+" : ""}${top.logit.toFixed(2)}` : "—",
        topProb: top ? `${(top.score * 100).toFixed(1)}%` : "—",
      });
      setIsRunning(false);
    }, 10);
  }, []);

  useEffect(() => {
    if (status !== "ready") return;
    const timer = window.setTimeout(() => {
      runRerank(query, passages, maxLen);
    }, 200);
    return () => window.clearTimeout(timer);
  }, [status, query, passages, maxLen, runRerank]);

  const applyPreset = (preset: RagPreset) => {
    setPresetId(preset.id);
    setQuery(preset.query);
    setPassages([...preset.passages]);
  };

  const updatePassage = (originalIndex: number, text: string) => {
    setPassages((prev) => prev.map((p, i) => (i === originalIndex ? text : p)));
  };

  const removePassage = (originalIndex: number) => {
    setPassages((prev) => prev.filter((_, i) => i !== originalIndex));
  };

  const addPassage = () => {
    const trimmed = newPassage.trim();
    if (!trimmed) return;
    setPassages((prev) => [...prev, trimmed]);
    setNewPassage("");
  };

  return (
    <div className="space-y-5">
      {/* Header & Query Card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <ArrowUpDown className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "MiniLM-L-6-v2 · Client-Side Cross-Encoder Reranker",
                  zh: "MiniLM-L-6-v2 · 浏览器纯前端交叉编码器语义重排",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <label className="flex items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted">
              <span>max_len</span>
              <select
                value={maxLen}
                onChange={(e) => setMaxLen(Number(e.target.value))}
                className="bg-transparent font-mono text-ink outline-none"
              >
                <option value={128}>128</option>
                <option value={256}>256</option>
                <option value={512}>512</option>
              </select>
            </label>
            <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
              Q4 · 12.3 MiB · {tierLabel}
            </span>
          </div>
        </div>

        {/* Query input */}
        <div className="mt-4 flex gap-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") runRerank(query, passages, maxLen);
            }}
            placeholder={t({
              en: "Enter a search query to cross-encode against candidate passages...",
              zh: "输入检索问句，对候选段落执行交叉编码精排...",
            })}
            className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm text-ink outline-none focus:border-accent"
          />
          <button
            type="button"
            disabled={status !== "ready" || isRunning}
            onClick={() => runRerank(query, passages, maxLen)}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {isRunning || status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "Rerank", zh: "语义重排" })}
          </button>
        </div>

        {/* Preset RAG corpora */}
        <div className="mt-2.5 flex flex-wrap items-center gap-2">
          <span className="text-xs text-ink-faint">
            {t({ en: "RAG Demo Presets:", zh: "RAG 示例语料：" })}
          </span>
          {RAG_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset)}
              className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                presetId === preset.id
                  ? "border-accent/60 bg-accent/10 text-ink"
                  : "border-hairline bg-surface-soft/70 text-ink-muted hover:border-accent/50 hover:text-ink"
              }`}
            >
              {t(preset.label)}
            </button>
          ))}
          <button
            type="button"
            onClick={() => {
              const cur = RAG_PRESETS.find((p) => p.id === presetId) ?? RAG_PRESETS[0]!;
              applyPreset(cur);
            }}
            className="ml-auto inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft/60 px-2 py-1 text-xs text-ink-muted hover:text-ink"
            title="Reset preset"
          >
            <RotateCcw className="h-3 w-3" />
            {t({ en: "Reset", zh: "重置" })}
          </button>
        </div>
      </div>

      {/* Sorted Cross-Encoder Results */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({
              en: "Cross-Encoder Reranked Passages (Logit + Sigmoid Relevance + Rank Delta)",
              zh: "交叉编码重排结果（Logit 原始分 + Sigmoid 相关性 + 排名变化）",
            })}
          </span>
          <span className="font-mono text-xs text-ink-faint">
            {passages.length} {t({ en: "candidates", zh: "条候选" })}
          </span>
        </div>

        <div className="space-y-3">
          {ranked.map((item) => {
            const pct = Math.max(0, Math.min(100, item.score * 100));
            const isTop = item.rank === 1 && item.logit > 0;
            const isMid = !isTop && item.score >= 0.2;
            const barClass = isTop
              ? "bg-emerald-brand"
              : isMid
                ? "bg-accent"
                : "bg-ink-faint/40";
            return (
              <div
                key={`rank-${item.originalIndex}`}
                className={`rounded-xl border p-3.5 transition ${
                  isTop
                    ? "border-emerald-brand/40 bg-emerald-brand/5"
                    : "border-hairline bg-surface-soft/40"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className={`inline-flex h-6 min-w-7 items-center justify-center rounded-md px-1.5 font-mono text-xs font-bold ${
                        isTop
                          ? "bg-emerald-brand/20 text-emerald-brand"
                          : "bg-surface text-ink-muted"
                      }`}
                    >
                      #{item.rank}
                    </span>

                    {/* Rank delta indicator */}
                    <span
                      className={`inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 font-mono text-xs font-medium ${
                        item.rankDelta > 0
                          ? "bg-emerald-brand/15 text-emerald-brand"
                          : item.rankDelta < 0
                            ? "bg-amber-500/15 text-amber-400"
                            : "bg-surface text-ink-faint"
                      }`}
                      title={`Initial retrieval rank #${item.originalIndex + 1} -> reranked #${item.rank}`}
                    >
                      {item.rankDelta > 0 ? (
                        <>
                          <ArrowUp className="h-3 w-3" />+{item.rankDelta}
                        </>
                      ) : item.rankDelta < 0 ? (
                        <>
                          <ArrowDown className="h-3 w-3" />
                          {item.rankDelta}
                        </>
                      ) : (
                        <>
                          <Minus className="h-3 w-3" />0
                        </>
                      )}
                    </span>

                    <span className="font-mono text-[11px] text-ink-faint">
                      {t({
                        en: `orig #${item.originalIndex + 1}`,
                        zh: `原序 #${item.originalIndex + 1}`,
                      })}
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="rounded-md border border-hairline bg-surface px-2 py-0.5 font-mono text-xs text-ink-muted">
                      logit {item.logit >= 0 ? "+" : ""}
                      {item.logit.toFixed(2)}
                    </span>
                    <span
                      className={`rounded-md px-2 py-0.5 font-mono text-xs font-semibold ${
                        isTop
                          ? "bg-emerald-brand/15 text-emerald-brand"
                          : "bg-surface text-ink"
                      }`}
                    >
                      {pct.toFixed(1)}%
                    </span>
                    <button
                      type="button"
                      onClick={() => removePassage(item.originalIndex)}
                      className="text-ink-faint hover:text-red-400"
                      title="Remove candidate passage"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Inline editable passage text */}
                <textarea
                  rows={2}
                  value={item.text}
                  onChange={(e) => updatePassage(item.originalIndex, e.target.value)}
                  className="mt-2 w-full resize-none rounded-lg border border-transparent bg-transparent px-1 py-0.5 text-sm text-ink outline-none transition hover:border-hairline focus:border-accent/60 focus:bg-surface-soft/70"
                />

                {/* Sigmoid relevance bar */}
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-surface">
                  <div
                    className={`h-full transition-all duration-300 ${barClass}`}
                    style={{ width: `${Math.max(1.5, pct)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* Add candidate passage */}
        <div className="mt-4 flex gap-2">
          <input
            type="text"
            value={newPassage}
            onChange={(e) => setNewPassage(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") addPassage();
            }}
            placeholder={t({
              en: "Add a candidate passage to test cross-encoder reranking...",
              zh: "添加一条新的候选段落参与交叉编码重排...",
            })}
            className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink outline-none focus:border-accent"
          />
          <button
            type="button"
            onClick={addPassage}
            className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink hover:border-accent/50"
          >
            <Plus className="h-3.5 w-3.5" />
            {t({ en: "Add Passage", zh: "添加段落" })}
          </button>
        </div>
      </div>

      {/* Live Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Pairs Scored", zh: "重排对数" })}
          value={metrics.pairs}
        />
        <TelemetryChip
          label={t({ en: "Latency / Pair", zh: "单对耗时" })}
          value={metrics.msPerPair}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Total Batch", zh: "批次总耗时" })}
          value={metrics.totalMs}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Top Logit", zh: "最高 Logit" })}
          value={metrics.topLogit}
        />
        <TelemetryChip
          label={t({ en: "Top Relevance", zh: "最高相关性" })}
          value={metrics.topProb}
          accent="emerald"
        />
      </div>
    </div>
  );
}
