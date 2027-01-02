import { Braces, Grid3x3, Loader2, Plus, Sparkles, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmEttinHandle {
  hidden_size(): number;
  vocab_size(): number;
  num_layers(): number;
  tokenize(text: string, maxLen: number): Uint32Array;
  fill_mask(textWithMask: string, topK: number): string;
  embed(text: string, maxLen: number): Float32Array;
  free(): void;
}

interface WasmEttinModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmEttin: {
    new (bytes: Uint8Array): WasmEttinHandle;
    capabilities_json(): string;
    cosine_similarity(a: Float32Array, b: Float32Array): number;
  };
}

interface MaskPrediction {
  token: string;
  score: number;
  filled: string;
}

const MASK_PRESETS: readonly string[] = [
  "The capital of France is [MASK].",
  "Rust is a fast and memory safe programming [MASK].",
  "Water freezes at zero degrees [MASK].",
  "The [MASK] orbits around the Earth once every month.",
  "Albert Einstein developed the theory of [MASK].",
];

const DEFAULT_SENTENCES: readonly string[] = [
  "Rust compiles to compact WebAssembly binaries for fast local browser inference.",
  "Running neural networks directly in the browser with WebAssembly and Rust.",
  "Fresh basil, ripe tomatoes, and mozzarella make a classic Italian caprese salad.",
  "Homemade pasta topped with olive oil, garlic, and parmesan tastes delicious.",
  "Central banks adjusted interest rates to stabilize inflation across bond markets.",
];

type TabId = "fill-mask" | "similarity";

function heatCellStyle(score: number, isDiag: boolean): string {
  if (isDiag) {
    return "bg-surface-soft text-ink-faint border-hairline";
  }
  if (score >= 0.992) {
    return "bg-emerald-brand/25 text-emerald-brand border-emerald-brand/40 font-semibold";
  }
  if (score >= 0.985) {
    return "bg-accent/20 text-accent border-accent/35 font-medium";
  }
  if (score >= 0.975) {
    return "bg-accent/10 text-ink border-hairline";
  }
  return "bg-surface-soft/50 text-ink-muted border-hairline";
}

export function EttinWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading 100 KB WASM + 11.5 MiB Ettin-17M weights...");
  const [activeTab, setActiveTab] = useState<TabId>("fill-mask");

  // Tab 1: Fill-Mask state
  const [maskInput, setMaskInput] = useState(MASK_PRESETS[0]!);
  const [predictions, setPredictions] = useState<MaskPrediction[]>([]);
  const [selectedPredIdx, setSelectedPredIdx] = useState(0);
  const [maskRunning, setMaskRunning] = useState(false);
  const [maskMetrics, setMaskMetrics] = useState({
    tokens: "—",
    latencyMs: "—",
    topToken: "—",
    topProb: "—",
  });

  // Tab 2: Similarity Matrix state
  const [sentences, setSentences] = useState<string[]>([...DEFAULT_SENTENCES]);
  const [newSentence, setNewSentence] = useState("");
  const [simMatrix, setSimMatrix] = useState<number[][]>([]);
  const [simRunning, setSimRunning] = useState(false);
  const [hoveredCell, setHoveredCell] = useState<{ i: number; j: number; score: number } | null>(
    null,
  );
  const [simMetrics, setSimMetrics] = useState({
    count: String(DEFAULT_SENTENCES.length),
    totalMs: "—",
    perSentMs: "—",
    maxOffDiag: "—",
  });

  const engineRef = useRef<WasmEttinHandle | null>(null);
  const modRef = useRef<WasmEttinModule | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/ettin_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/ettin_core_bg.wasm", window.location.href).href,
          new URL("./vendor/ettin_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmEttinModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/ettin_encoder_17m_q4.ettin", {
          label: "Ettin-17M Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmEttin(bytes);
        modRef.current = mod;
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmEttin.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (SDOT)"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        setStatus("ready");
        setStatusMsg(
          `Ready · 11.5 MiB .ettin · ${handle.num_layers()}L ModernBERT · ${handle.hidden_size()}-dim · ${tierLabel}`,
        );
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

  const runFillMask = useCallback((text: string) => {
    const eng = engineRef.current;
    if (!eng || !text.includes("[MASK]")) {
      setPredictions([]);
      return;
    }
    setMaskRunning(true);
    setTimeout(() => {
      const ids = eng.tokenize(text, 256);
      const t0 = performance.now();
      const raw = eng.fill_mask(text, 5);
      const elapsed = performance.now() - t0;
      const parsed = JSON.parse(raw) as MaskPrediction[];
      setPredictions(parsed);
      setSelectedPredIdx(0);
      setMaskMetrics({
        tokens: String(ids.length),
        latencyMs: `${elapsed.toFixed(1)} ms`,
        topToken: parsed[0] ? parsed[0].token.trim() || JSON.stringify(parsed[0].token) : "—",
        topProb: parsed[0] ? `${(parsed[0].score * 100).toFixed(1)}%` : "—",
      });
      setMaskRunning(false);
    }, 8);
  }, []);

  const runSimilarityMatrix = useCallback((list: readonly string[]) => {
    const eng = engineRef.current;
    const mod = modRef.current;
    if (!eng || !mod || list.length === 0) return;
    setSimRunning(true);
    setTimeout(() => {
      const t0 = performance.now();
      const embs = list.map((s) => eng.embed(s, 128));
      const n = embs.length;
      const mat: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(1));
      let maxOff = -1;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const sim = mod.WasmEttin.cosine_similarity(embs[i]!, embs[j]!);
          mat[i]![j] = sim;
          mat[j]![i] = sim;
          if (sim > maxOff) maxOff = sim;
        }
      }
      const totalMs = performance.now() - t0;
      setSimMatrix(mat);
      setSimMetrics({
        count: String(n),
        totalMs: `${totalMs.toFixed(1)} ms`,
        perSentMs: `${(totalMs / n).toFixed(1)} ms`,
        maxOffDiag: maxOff > -1 ? maxOff.toFixed(4) : "—",
      });
      setSimRunning(false);
    }, 8);
  }, []);

  useEffect(() => {
    if (status === "ready") {
      runFillMask(maskInput);
    }
  }, [status, maskInput, runFillMask]);

  useEffect(() => {
    if (status === "ready" && activeTab === "similarity") {
      runSimilarityMatrix(sentences);
    }
  }, [status, activeTab, sentences, runSimilarityMatrix]);

  const activePrediction = predictions[selectedPredIdx] ?? predictions[0] ?? null;

  return (
    <div className="space-y-5">
      {/* Header & Mode Switcher */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Braces className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "Ettin-Encoder-17M · ModernBERT Fill-Mask & Embeddings",
                  zh: "Ettin-Encoder-17M · ModernBERT 掩码预测与语义矩阵",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <div className="flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft p-1">
            <button
              type="button"
              onClick={() => setActiveTab("fill-mask")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                activeTab === "fill-mask"
                  ? "bg-accent text-white shadow-sm"
                  : "text-ink-muted hover:text-ink"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              {t({ en: "Fill-Mask ([MASK])", zh: "掩码预测 ([MASK])" })}
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("similarity")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                activeTab === "similarity"
                  ? "bg-accent text-white shadow-sm"
                  : "text-ink-muted hover:text-ink"
              }`}
            >
              <Grid3x3 className="h-3.5 w-3.5" />
              {t({ en: "Semantic Similarity Matrix", zh: "语义相似度矩阵" })}
            </button>
          </div>
        </div>
      </div>

      {/* Tab 1: Fill-Mask Playground */}
      {activeTab === "fill-mask" && (
        <>
          <div className="rounded-2xl border border-hairline bg-surface p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({
                  en: "Masked Input (include [MASK])",
                  zh: "掩码输入句（请包含 [MASK]）",
                })}
              </span>
              {!maskInput.includes("[MASK]") && (
                <button
                  type="button"
                  onClick={() => setMaskInput((prev) => `${prev.trim()} [MASK].`)}
                  className="rounded-md border border-accent/40 bg-accent/10 px-2 py-0.5 font-mono text-xs text-accent hover:bg-accent/20"
                >
                  + Insert [MASK]
                </button>
              )}
            </div>

            <div className="mt-2.5 flex gap-2">
              <input
                type="text"
                value={maskInput}
                onChange={(e) => setMaskInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") runFillMask(maskInput);
                }}
                placeholder={t({
                  en: "Type an English sentence containing [MASK]...",
                  zh: "输入包含 [MASK] 的英文句子...",
                })}
                className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm text-ink outline-none focus:border-accent"
              />
              <button
                type="button"
                disabled={status !== "ready" || maskRunning || !maskInput.includes("[MASK]")}
                onClick={() => runFillMask(maskInput)}
                className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
              >
                {maskRunning || status === "loading" ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="h-4 w-4" />
                )}
                {t({ en: "Predict", zh: "预测" })}
              </button>
            </div>

            <div className="mt-3 flex flex-wrap gap-2">
              {MASK_PRESETS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => setMaskInput(preset)}
                  className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                    maskInput === preset
                      ? "border-accent/60 bg-accent/10 text-ink"
                      : "border-hairline bg-surface-soft/70 text-ink-muted hover:border-accent/40 hover:text-ink"
                  }`}
                >
                  {preset}
                </button>
              ))}
            </div>

            {activePrediction && (
              <div className="mt-4 rounded-xl border border-emerald-brand/35 bg-emerald-brand/5 px-4 py-3 text-sm text-ink">
                <span className="mr-2 font-mono text-xs uppercase text-emerald-brand">
                  {t({ en: "Filled", zh: "补全结果" })}
                </span>
                {activePrediction.filled}
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-hairline bg-surface p-5">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({
                  en: "Top-5 Masked-LM Candidates (50,368-vocab Tied Q4 SDOT Decoder)",
                  zh: "Top-5 掩码候选概率（50,368 词表共享 Q4 SDOT 解码头）",
                })}
              </span>
              <span className="font-mono text-xs text-ink-faint">softmax</span>
            </div>

            {predictions.length === 0 ? (
              <p className="py-4 text-center text-xs text-ink-muted">
                {t({
                  en: "Add a [MASK] token to run ModernBERT Masked-LM prediction.",
                  zh: "请在句子中加入 [MASK] 标记以运行 ModernBERT 掩码预测。",
                })}
              </p>
            ) : (
              <div className="space-y-2.5">
                {predictions.map((pred, idx) => {
                  const pct = Math.max(0.5, Math.min(100, pred.score * 100));
                  const isSelected = idx === selectedPredIdx;
                  return (
                    <button
                      key={`${idx}-${pred.token}`}
                      type="button"
                      onClick={() => setSelectedPredIdx(idx)}
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        isSelected
                          ? "border-emerald-brand/50 bg-emerald-brand/5"
                          : "border-hairline bg-surface-soft/40 hover:border-accent/40"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-3">
                        <div className="flex items-center gap-2.5">
                          <span className="font-mono text-xs font-semibold text-ink-faint">
                            #{idx + 1}
                          </span>
                          <span className="rounded-md bg-surface px-2 py-0.5 font-mono text-sm font-semibold text-ink">
                            {pred.token.trim() || JSON.stringify(pred.token)}
                          </span>
                          <span className="hidden text-xs text-ink-muted sm:inline">
                            {pred.filled}
                          </span>
                        </div>
                        <span
                          className={`rounded-md px-2 py-0.5 font-mono text-xs font-semibold ${
                            idx === 0
                              ? "bg-emerald-brand/15 text-emerald-brand"
                              : "bg-surface text-ink-muted"
                          }`}
                        >
                          {(pred.score * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface">
                        <div
                          className={`h-full transition-all ${
                            idx === 0 ? "bg-emerald-brand" : "bg-accent/70"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <TelemetryChip label={t({ en: "Tokens", zh: "分词数" })} value={maskMetrics.tokens} />
            <TelemetryChip
              label={t({ en: "Fill-Mask Latency", zh: "掩码耗时" })}
              value={maskMetrics.latencyMs}
              accent="accent"
            />
            <TelemetryChip
              label={t({ en: "Top-1 Token", zh: "首选词元" })}
              value={maskMetrics.topToken}
              accent="emerald"
            />
            <TelemetryChip
              label={t({ en: "Top-1 Prob", zh: "最高置信度" })}
              value={maskMetrics.topProb}
              accent="metal"
            />
          </div>
        </>
      )}

      {/* Tab 2: Semantic Similarity Matrix */}
      {activeTab === "similarity" && (
        <>
          <div className="rounded-2xl border border-hairline bg-surface p-5">
            <div className="mb-3 flex items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({
                  en: "Editable Sentences (Mean-Pooled 256-dim L2 Embeddings)",
                  zh: "可编辑句集（256 维均值池化 L2 归一化向量）",
                })}
              </span>
              <button
                type="button"
                disabled={status !== "ready" || simRunning}
                onClick={() => runSimilarityMatrix(sentences)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-50"
              >
                {simRunning ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Grid3x3 className="h-3.5 w-3.5" />
                )}
                {t({ en: "Recompute Matrix", zh: "重新计算矩阵" })}
              </button>
            </div>

            <div className="space-y-2">
              {sentences.map((sent, idx) => (
                <div key={idx} className="flex items-center gap-2">
                  <span className="w-7 shrink-0 text-center font-mono text-xs font-semibold text-ink-faint">
                    S{idx + 1}
                  </span>
                  <input
                    type="text"
                    value={sent}
                    onChange={(e) => {
                      const next = [...sentences];
                      next[idx] = e.target.value;
                      setSentences(next);
                    }}
                    className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink outline-none focus:border-accent"
                  />
                  <button
                    type="button"
                    disabled={sentences.length <= 2}
                    onClick={() => setSentences((prev) => prev.filter((_, i) => i !== idx))}
                    className="text-ink-faint transition hover:text-red-400 disabled:opacity-30"
                    title="Remove sentence"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>

            {sentences.length < 8 && (
              <div className="mt-3 flex gap-2">
                <input
                  type="text"
                  value={newSentence}
                  onChange={(e) => setNewSentence(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && newSentence.trim()) {
                      setSentences((prev) => [...prev, newSentence.trim()]);
                      setNewSentence("");
                    }
                  }}
                  placeholder={t({
                    en: "Add another sentence to compare...",
                    zh: "添加一条新句子参与相似度矩阵对比...",
                  })}
                  className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink outline-none focus:border-accent"
                />
                <button
                  type="button"
                  onClick={() => {
                    if (!newSentence.trim()) return;
                    setSentences((prev) => [...prev, newSentence.trim()]);
                    setNewSentence("");
                  }}
                  className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink hover:border-accent/50"
                >
                  <Plus className="h-3.5 w-3.5" />
                  {t({ en: "Add", zh: "添加" })}
                </button>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-hairline bg-surface p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({
                  en: "Pairwise Cosine Similarity Matrix",
                  zh: "两两余弦相似度矩阵",
                })}
              </span>
              {hoveredCell && (
                <span className="font-mono text-xs text-ink-muted">
                  S{hoveredCell.i + 1} × S{hoveredCell.j + 1} ={" "}
                  <strong className="text-emerald-brand">{hoveredCell.score.toFixed(4)}</strong>
                </span>
              )}
            </div>

            {simMatrix.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full border-separate border-spacing-1.5 text-center font-mono text-xs">
                  <thead>
                    <tr>
                      <th className="w-10" />
                      {sentences.map((_, j) => (
                        <th key={j} className="pb-1 text-ink-faint">
                          S{j + 1}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {simMatrix.map((row, i) => (
                      <tr key={i}>
                        <td className="pr-1 font-semibold text-ink-faint">S{i + 1}</td>
                        {row.map((score, j) => (
                          <td
                            key={j}
                            onMouseEnter={() => setHoveredCell({ i, j, score })}
                            onMouseLeave={() => setHoveredCell(null)}
                            className={`cursor-default rounded-lg border px-2 py-2.5 transition ${heatCellStyle(
                              score,
                              i === j,
                            )}`}
                            title={`S${i + 1} vs S${j + 1}: ${score.toFixed(4)}`}
                          >
                            {score.toFixed(3)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <TelemetryChip label={t({ en: "Sentences", zh: "句子数" })} value={simMetrics.count} />
            <TelemetryChip
              label={t({ en: "Matrix Latency", zh: "矩阵总耗时" })}
              value={simMetrics.totalMs}
              accent="accent"
            />
            <TelemetryChip
              label={t({ en: "Per-Sentence", zh: "单句耗时" })}
              value={simMetrics.perSentMs}
              accent="metal"
            />
            <TelemetryChip
              label={t({ en: "Top Off-Diag", zh: "最高跨句相似" })}
              value={simMetrics.maxOffDiag}
              accent="emerald"
            />
          </div>
        </>
      )}
    </div>
  );
}
