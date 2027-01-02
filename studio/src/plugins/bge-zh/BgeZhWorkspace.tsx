import { Loader2, Plus, Search, Sparkles, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmBgeZhHandle {
  readonly embedding_dim: number;
  tokenize(text: string, maxLen: number): Uint32Array;
  embed(text: string, maxLen: number): Float32Array;
  free(): void;
}

interface WasmBgeModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmBgeZh: {
    new (bgeBytes: Uint8Array): WasmBgeZhHandle;
    capabilities_json(): string;
    cosine_similarity(a: Float32Array, b: Float32Array): number;
  };
}

const DEFAULT_CORPUS = [
  "tensa-zoo 使用纯 Rust 编译 WebAssembly SIMD128 推理引擎，在浏览器本地离线运行超轻量模型。",
  "Silero VAD v5 在 36 KB WebAssembly 中实现 90× 实时人声端点检测，零 Python 依赖。",
  "MODNet 基于 MobileNetV2 与多尺度融合分支，在浏览器里本地完成人像发丝级抠图。",
  "今天北京天气晴朗微风，最高气温 25 度，非常适合去公园散步或骑行。",
  "番茄炒蛋的做法：鸡蛋打散先炒至金黄盛出，再炒出番茄汁后回锅翻炒均匀。",
  "Running ultra-compact speech, vision, and NLP models locally in the browser with Rust and WebAssembly.",
];

const QUICK_QUERIES = [
  "浏览器如何用 Rust 本地运行小模型？",
  "如何做一道简单的家常菜？",
  "Portrait background removal in browser",
  "今天适合出门运动吗？",
];

interface RankedDoc {
  idx: number;
  text: string;
  score: number;
}

export function BgeZhWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading 51 KB WASM + 12.6 MiB Q4 weights...");
  const [query, setQuery] = useState(QUICK_QUERIES[0]);
  const [docs, setDocs] = useState<string[]>(DEFAULT_CORPUS);
  const [newDoc, setNewDoc] = useState("");
  const [ranked, setRanked] = useState<RankedDoc[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [metrics, setMetrics] = useState({
    dim: "512",
    tokens: "—",
    queryMs: "—",
    corpusMs: "—",
    topScore: "—",
  });

  const engineRef = useRef<WasmBgeZhHandle | null>(null);
  const modRef = useRef<WasmBgeModule | null>(null);
  const docVecCacheRef = useRef<Map<string, Float32Array>>(new Map());

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/bge_zh_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/bge_zh_core_bg.wasm", window.location.href).href,
          new URL("./vendor/bge_zh_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmBgeModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/bge_small_zh_v15_q4.bge", {
          label: "BGE-Small-ZH Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmBgeZh(bytes);
        modRef.current = mod;
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmBgeZh.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (SDOT)"
          : caps.simd128
            ? "WASM SIMD128 (4×8 Packed)"
            : "WASM Scalar";
        setStatus("ready");
        setStatusMsg(`Ready · 12.6 MiB Q4 .bge · 512-dim · ${tierLabel}`);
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

  const runSearch = useCallback(
    (qText: string, corpus: string[]) => {
      const eng = engineRef.current;
      const mod = modRef.current;
      if (!eng || !mod || !qText.trim()) return;
      setIsRunning(true);
      setTimeout(() => {
        const ids = eng.tokenize(qText, 128);
        const tQ0 = performance.now();
        const qv = eng.embed(qText, 128);
        const qMs = performance.now() - tQ0;

        const cache = docVecCacheRef.current;
        const tC0 = performance.now();
        const results: RankedDoc[] = corpus.map((text, idx) => {
          let dv = cache.get(text);
          if (!dv) {
            dv = eng.embed(text, 128);
            cache.set(text, dv);
          }
          return { idx, text, score: mod.WasmBgeZh.cosine_similarity(qv, dv) };
        });
        const cMs = performance.now() - tC0;
        results.sort((a, b) => b.score - a.score);
        setRanked(results);
        setMetrics({
          dim: String(eng.embedding_dim),
          tokens: String(ids.length),
          queryMs: `${qMs.toFixed(0)} ms`,
          corpusMs: `${cMs.toFixed(0)} ms`,
          topScore: results[0] ? results[0].score.toFixed(3) : "—",
        });
        setIsRunning(false);
      }, 10);
    },
    [],
  );

  useEffect(() => {
    if (status === "ready") {
      runSearch(query, docs);
    }
  }, [status, docs, query, runSearch]);

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Search className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({ en: "BGE-small-zh-v1.5 · Client-Side Semantic Search", zh: "BGE-small-zh-v1.5 · 浏览器纯前端中英语义检索" })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            Q4 · 12.6 MiB · WordPiece Embedded
          </span>
        </div>

        {/* Query input */}
        <div className="mt-4 flex gap-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") runSearch(query, docs);
            }}
            placeholder={t({ en: "Type a Chinese or English query...", zh: "输入任意中文或英文检索问句..." })}
            className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm text-ink outline-none focus:border-accent"
          />
          <button
            type="button"
            disabled={status !== "ready" || isRunning}
            onClick={() => runSearch(query, docs)}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {isRunning || status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "Embed & Rank", zh: "向量检索" })}
          </button>
        </div>

        <div className="mt-2.5 flex flex-wrap gap-2">
          {QUICK_QUERIES.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => setQuery(q)}
              className="rounded-lg border border-hairline bg-surface-soft/70 px-2.5 py-1 text-xs text-ink-muted transition hover:border-accent/50 hover:text-ink"
            >
              {q}
            </button>
          ))}
        </div>
      </div>

      {/* Ranked semantic matches */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({ en: "Cosine Similarity Ranking (Cached Doc Vectors)", zh: "余弦相似度排序（文档向量本地缓存）" })}
          </span>
          <span className="font-mono text-xs text-ink-faint">{docs.length} docs</span>
        </div>

        <div className="space-y-2.5">
          {ranked.map((item, rankIdx) => {
            const pct = Math.max(0, Math.min(100, Math.round(item.score * 100)));
            return (
              <div
                key={`${item.idx}-${item.text.slice(0, 16)}`}
                className={`rounded-xl border p-3.5 transition ${
                  rankIdx === 0
                    ? "border-emerald-brand/40 bg-emerald-brand/5"
                    : "border-hairline bg-surface-soft/40"
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex-1 text-sm text-ink">
                    <span className="mr-2 font-mono text-xs font-semibold text-ink-faint">
                      #{rankIdx + 1}
                    </span>
                    {item.text}
                  </div>
                  <div className="flex items-center gap-2">
                    <span
                      className={`rounded-md px-2 py-0.5 font-mono text-xs font-semibold ${
                        rankIdx === 0
                          ? "bg-emerald-brand/15 text-emerald-brand"
                          : "bg-surface text-ink-muted"
                      }`}
                    >
                      {item.score.toFixed(4)}
                    </span>
                    <button
                      type="button"
                      onClick={() => setDocs((prev) => prev.filter((_, i) => i !== item.idx))}
                      className="text-ink-faint hover:text-red-400"
                      title="Remove document"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface">
                  <div
                    className={`h-full ${rankIdx === 0 ? "bg-emerald-brand" : "bg-accent/60"}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* Add custom document */}
        <div className="mt-4 flex gap-2">
          <input
            type="text"
            value={newDoc}
            onChange={(e) => setNewDoc(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && newDoc.trim()) {
                setDocs((prev) => [...prev, newDoc.trim()]);
                setNewDoc("");
              }
            }}
            placeholder={t({ en: "Add a custom document to the local index...", zh: "向本地语料库添加一条新文档..." })}
            className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink outline-none focus:border-accent"
          />
          <button
            type="button"
            onClick={() => {
              if (!newDoc.trim()) return;
              setDocs((prev) => [...prev, newDoc.trim()]);
              setNewDoc("");
            }}
            className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink hover:border-accent/50"
          >
            <Plus className="h-3.5 w-3.5" />
            {t({ en: "Add", zh: "添加" })}
          </button>
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Vector Dim", zh: "向量维度" })} value={metrics.dim} />
        <TelemetryChip label={t({ en: "Query Tokens", zh: "分词数" })} value={metrics.tokens} />
        <TelemetryChip label={t({ en: "Query Latency", zh: "问句耗时" })} value={metrics.queryMs} accent="accent" />
        <TelemetryChip label={t({ en: "Index Pass", zh: "语料检索" })} value={metrics.corpusMs} accent="metal" />
        <TelemetryChip label={t({ en: "Top Cosine", zh: "最高相似度" })} value={metrics.topScore} accent="emerald" />
      </div>
    </div>
  );
}
