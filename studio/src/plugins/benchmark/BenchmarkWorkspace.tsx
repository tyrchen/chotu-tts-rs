import {
  Check,
  CheckCircle2,
  ClipboardCopy,
  Code2,
  Cpu,
  Gauge,
  Loader2,
  Play,
  Square,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  detectCapabilities,
  isCrossOriginIsolated,
  type RuntimeCapabilities,
} from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs, type LocalizedText } from "../../i18n";
import type { PluginWorkspaceProps } from "../types";
import {
  BENCHMARK_CASES,
  formatBenchmarkJson,
  formatBenchmarkMarkdown,
  formatThroughput,
  type BenchmarkCase,
  type BenchmarkFamily,
  type BenchmarkRowResult,
} from "./runners";

type FamilyFilter = "all" | BenchmarkFamily;

const FAMILY_LABELS: Record<FamilyFilter, LocalizedText> = {
  all: { en: "All Families", zh: "全部类别" },
  audio: { en: "Audio", zh: "音频" },
  text: { en: "Text / Embedding", zh: "文本 / 向量" },
  llm: { en: "Translation / LLM", zh: "翻译 / 大模型" },
  vision: { en: "Vision (CPU vs WebGPU)", zh: "视觉（CPU vs WebGPU）" },
};

function makeInitialRows(): Record<string, BenchmarkRowResult> {
  const map: Record<string, BenchmarkRowResult> = {};
  for (const c of BENCHMARK_CASES) {
    map[c.id] = {
      id: c.id,
      name: c.name,
      family: c.family,
      status: "idle",
    };
  }
  return map;
}

export function BenchmarkWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [caps, setCaps] = useState<RuntimeCapabilities | null>(null);
  const [coi] = useState<boolean>(() => isCrossOriginIsolated());
  const [familyFilter, setFamilyFilter] = useState<FamilyFilter>("all");
  const [selectedIds, setSelectedIds] = useState<Set<string>>(
    () => new Set(BENCHMARK_CASES.filter((c) => c.defaultSelected).map((c) => c.id)),
  );
  const [rows, setRows] = useState<Record<string, BenchmarkRowResult>>(makeInitialRows);
  const [isRunning, setIsRunning] = useState(false);
  const [totalElapsedMs, setTotalElapsedMs] = useState<number | null>(null);
  const [copiedKind, setCopiedKind] = useState<"md" | "json" | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let alive = true;
    detectCapabilities().then((result) => {
      if (alive) setCaps(result);
    });
    return () => {
      alive = false;
      abortRef.current?.abort();
    };
  }, []);

  const visibleCases = useMemo(
    () =>
      familyFilter === "all"
        ? BENCHMARK_CASES
        : BENCHMARK_CASES.filter((c) => c.family === familyFilter),
    [familyFilter],
  );

  const orderedRows = useMemo(
    () => BENCHMARK_CASES.map((c) => rows[c.id]!),
    [rows],
  );

  const completedCount = useMemo(
    () => orderedRows.filter((r) => r.status === "done").length,
    [orderedRows],
  );

  const toggleSelect = useCallback((id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const runCases = useCallback(async (casesToRun: readonly BenchmarkCase[]) => {
    if (casesToRun.length === 0) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsRunning(true);
    const tSuite0 = performance.now();

    try {
      for (const bench of casesToRun) {
        if (controller.signal.aborted) break;
        setRows((prev) => ({
          ...prev,
          [bench.id]: {
            id: bench.id,
            name: bench.name,
            family: bench.family,
            status: "running",
            statusDetail: "Starting...",
          },
        }));

        try {
          const metrics = await bench.run({
            signal: controller.signal,
            onStatus: (detail) => {
              setRows((prev) => ({
                ...prev,
                [bench.id]: {
                  ...prev[bench.id]!,
                  status: "running",
                  statusDetail: detail,
                },
              }));
            },
          });
          setRows((prev) => ({
            ...prev,
            [bench.id]: {
              id: bench.id,
              name: bench.name,
              family: bench.family,
              status: metrics.skippedReason ? "skipped" : "done",
              statusDetail: metrics.skippedReason ?? metrics.detail,
              metrics,
            },
          }));
        } catch (err) {
          if (controller.signal.aborted) {
            setRows((prev) => ({
              ...prev,
              [bench.id]: {
                id: bench.id,
                name: bench.name,
                family: bench.family,
                status: "idle",
                statusDetail: "Stopped",
              },
            }));
            break;
          }
          setRows((prev) => ({
            ...prev,
            [bench.id]: {
              id: bench.id,
              name: bench.name,
              family: bench.family,
              status: "error",
              error: err instanceof Error ? err.message : String(err),
            },
          }));
        }
      }
    } finally {
      setTotalElapsedMs(performance.now() - tSuite0);
      setIsRunning(false);
    }
  }, []);

  const handleRunSelected = useCallback(() => {
    const queue = BENCHMARK_CASES.filter((c) => selectedIds.has(c.id));
    void runCases(queue);
  }, [runCases, selectedIds]);

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleCopy = useCallback(
    async (kind: "md" | "json") => {
      const text =
        kind === "md"
          ? formatBenchmarkMarkdown(caps, coi, orderedRows)
          : formatBenchmarkJson(caps, coi, orderedRows);
      try {
        await navigator.clipboard.writeText(text);
        setCopiedKind(kind);
        setTimeout(() => setCopiedKind(null), 2000);
      } catch {
        // Clipboard permission denied in restricted contexts.
      }
    },
    [caps, coi, orderedRows],
  );

  const capabilityCards = useMemo(
    () => [
      {
        label: { en: "WASM SIMD128", zh: "WASM SIMD128" },
        ok: Boolean(caps?.simd128),
        detail: caps?.simd128 ? "v128 4-wide active" : "Scalar fallback",
      },
      {
        label: { en: "Relaxed-SIMD (FMA/SDOT)", zh: "Relaxed-SIMD 乘加/点积" },
        ok: Boolean(caps?.relaxedSimd),
        detail: caps?.relaxedSimd ? "f32x4.madd + i8 SDOT" : "Baseline SIMD128",
      },
      {
        label: { en: "WebGPU Adapter", zh: "WebGPU 显卡后端" },
        ok: Boolean(caps?.webgpu.available),
        detail: caps?.webgpu.available
          ? `${caps.webgpu.adapterName ?? "Available"}${caps.webgpu.f16Supported ? " · f16" : ""}`
          : "Unavailable",
      },
      {
        label: { en: "SharedArrayBuffer / COI", zh: "共享内存 / 跨源隔离" },
        ok: Boolean(caps?.sharedArrayBuffer && coi),
        detail: `${caps?.sharedArrayBuffer ? "SAB" : "No SAB"} · ${coi ? "COI active" : "Not isolated"}`,
      },
      {
        label: { en: "CPU Logical Cores", zh: "CPU 逻辑核心数" },
        ok: (caps?.hardwareConcurrency ?? 0) > 1,
        detail: `${caps?.hardwareConcurrency ?? "—"} hardware threads`,
      },
      {
        label: { en: "Best Accelerator Tier", zh: "最优加速档位" },
        ok: caps !== null && caps.bestTier !== "scalar",
        detail: caps?.bestTier ?? "Probing...",
      },
    ],
    [caps, coi],
  );

  return (
    <div className="flex h-full w-full flex-col gap-5 p-5 lg:p-6">
      {/* Header & Controls */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent/12 text-accent">
              <Gauge className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold text-ink">
                {t({
                  en: "Browser Benchmark Suite · Pure-Rust WASM & WebGPU",
                  zh: "浏览器实测基准套件 · 纯 Rust WASM 与 WebGPU",
                })}
              </h1>
              <p className="text-xs text-ink-muted">
                {t({
                  en: "One-click live in-browser performance benchmarks across Audio, Embedding, Translation/LLM, and Vision (CPU vs WebGPU).",
                  zh: "一键在当前浏览器实测音频、向量检索、翻译/大模型与视觉（CPU vs WebGPU）全栈推理性能。",
                })}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {isRunning ? (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-red-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-red-600"
              >
                <Square className="h-3.5 w-3.5" />
                {t({ en: "Stop Suite", zh: "停止测试" })}
              </button>
            ) : (
              <button
                type="button"
                disabled={selectedIds.size === 0}
                onClick={handleRunSelected}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-accent px-4 py-2 text-xs font-semibold text-white transition hover:opacity-90 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {t({
                  en: `Run Selected (${selectedIds.size})`,
                  zh: `运行已选 (${selectedIds.size})`,
                })}
              </button>
            )}

            <button
              type="button"
              disabled={completedCount === 0}
              onClick={() => void handleCopy("md")}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-45"
            >
              {copiedKind === "md" ? (
                <Check className="h-3.5 w-3.5 text-emerald-brand" />
              ) : (
                <ClipboardCopy className="h-3.5 w-3.5" />
              )}
              {t({ en: "Copy Markdown Table", zh: "复制 Markdown 表格" })}
            </button>

            <button
              type="button"
              disabled={completedCount === 0}
              onClick={() => void handleCopy("json")}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-45"
            >
              {copiedKind === "json" ? (
                <Check className="h-3.5 w-3.5 text-emerald-brand" />
              ) : (
                <Code2 className="h-3.5 w-3.5" />
              )}
              {t({ en: "Copy JSON", zh: "复制 JSON" })}
            </button>
          </div>
        </div>

        {/* Summary telemetry */}
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <TelemetryChip
            label={t({ en: "Selected Models", zh: "已选模型" })}
            value={`${selectedIds.size} / ${BENCHMARK_CASES.length}`}
          />
          <TelemetryChip
            label={t({ en: "Completed", zh: "已完成" })}
            value={`${completedCount}`}
            accent="emerald"
          />
          <TelemetryChip
            label={t({ en: "Best Tier", zh: "硬件档位" })}
            value={caps?.bestTier ?? "probing..."}
            accent="accent"
          />
          <TelemetryChip
            label={t({ en: "Suite Wall Time", zh: "总实测耗时" })}
            value={totalElapsedMs !== null ? `${(totalElapsedMs / 1000).toFixed(1)} s` : "—"}
            accent="metal"
          />
        </div>
      </div>

      {/* Live Hardware / Accelerator Probe */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-muted">
          <Cpu className="h-4 w-4 text-accent" />
          {t({ en: "Live Hardware & Browser Accelerator Probe", zh: "实时硬件与浏览器加速能力探测" })}
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {capabilityCards.map((card, idx) => (
            <div
              key={idx}
              className="flex items-start justify-between gap-2.5 rounded-xl border border-hairline bg-surface-soft/50 px-3.5 py-2.5"
            >
              <div className="min-w-0">
                <div className="text-xs font-medium text-ink">{t(card.label)}</div>
                <div className="mt-0.5 truncate font-mono text-[11px] text-ink-muted" title={card.detail}>
                  {card.detail}
                </div>
              </div>
              {card.ok ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-brand" />
              ) : (
                <XCircle className="h-4 w-4 shrink-0 text-ink-faint" />
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Model Selection & Live Benchmark Table */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5">
            {(Object.keys(FAMILY_LABELS) as FamilyFilter[]).map((fam) => (
              <button
                key={fam}
                type="button"
                onClick={() => setFamilyFilter(fam)}
                className={`cursor-pointer rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                  familyFilter === fam
                    ? "bg-accent/15 text-accent"
                    : "border border-hairline bg-surface-soft/60 text-ink-muted hover:text-ink"
                }`}
              >
                {t(FAMILY_LABELS[fam])}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap gap-1.5 text-xs">
            <button
              type="button"
              disabled={isRunning}
              onClick={() =>
                setSelectedIds(new Set(BENCHMARK_CASES.filter((c) => c.defaultSelected).map((c) => c.id)))
              }
              className="cursor-pointer rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-ink-muted transition hover:text-ink disabled:opacity-50"
            >
              {t({ en: "Fast Pack (<15 MiB)", zh: "轻量快速包 (<15 MiB)" })}
            </button>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => setSelectedIds(new Set(BENCHMARK_CASES.map((c) => c.id)))}
              className="cursor-pointer rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-ink-muted transition hover:text-ink disabled:opacity-50"
            >
              {t({ en: "Select All", zh: "全选" })}
            </button>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => setSelectedIds(new Set())}
              className="cursor-pointer rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-ink-muted transition hover:text-ink disabled:opacity-50"
            >
              {t({ en: "Clear", zh: "清空" })}
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-hairline text-[11px] uppercase tracking-wider text-ink-faint">
                <th className="py-2.5 pr-3 font-medium w-8" />
                <th className="py-2.5 pr-4 font-medium">{t({ en: "Model", zh: "模型" })}</th>
                <th className="py-2.5 pr-4 font-medium">{t({ en: "Accelerator Tier", zh: "加速档位" })}</th>
                <th className="py-2.5 pr-4 text-right font-medium">{t({ en: "Load", zh: "加载" })}</th>
                <th className="py-2.5 pr-4 text-right font-medium">{t({ en: "Warmup", zh: "预热" })}</th>
                <th className="py-2.5 pr-4 text-right font-medium">{t({ en: "Latency", zh: "延迟" })}</th>
                <th className="py-2.5 pr-4 text-right font-medium">{t({ en: "Throughput", zh: "吞吐" })}</th>
                <th className="py-2.5 text-right font-medium">{t({ en: "Action", zh: "操作" })}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline">
              {visibleCases.map((bench) => {
                const row = rows[bench.id]!;
                const m = row.metrics;
                const checked = selectedIds.has(bench.id);
                return (
                  <tr
                    key={bench.id}
                    className={
                      row.status === "running"
                        ? "bg-accent/5"
                        : row.status === "done"
                          ? "bg-emerald-brand/4"
                          : ""
                    }
                  >
                    <td className="py-3 pr-3 align-top">
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={isRunning}
                        onChange={() => toggleSelect(bench.id)}
                        className="mt-0.5 h-3.5 w-3.5 accent-accent"
                        aria-label={`Select ${bench.name}`}
                      />
                    </td>
                    <td className="py-3 pr-4 align-top">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-ink">{bench.name}</span>
                        <span className="rounded bg-surface-soft px-1.5 py-0.5 font-mono text-[10px] text-ink-faint">
                          {bench.weightLabel}
                        </span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-ink-muted">
                        {t(bench.taskDescription)}
                      </div>
                      {row.status === "running" && row.statusDetail && (
                        <div className="mt-1 flex items-center gap-1.5 font-mono text-[11px] text-accent">
                          <Loader2 className="h-3 w-3 animate-spin" />
                          {row.statusDetail}
                        </div>
                      )}
                      {row.status === "error" && row.error && (
                        <div className="mt-1 font-mono text-[11px] text-red-400">{row.error}</div>
                      )}
                      {row.status === "skipped" && m?.skippedReason && (
                        <div className="mt-1 font-mono text-[11px] text-ink-faint">
                          {m.skippedReason}
                        </div>
                      )}
                    </td>
                    <td className="py-3 pr-4 align-top font-mono text-[11px] text-ink-muted">
                      {m ? (
                        <span
                          className={`inline-block rounded-md px-2 py-0.5 ${
                            m.acceleratorTier.startsWith("WebGPU Compute")
                              ? "bg-emerald-brand/15 text-emerald-brand"
                              : m.acceleratorTier.includes("Relaxed")
                                ? "bg-accent/15 text-accent"
                                : "bg-surface-soft text-ink-muted"
                          }`}
                        >
                          {m.acceleratorTier}
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td className="py-3 pr-4 text-right align-top font-mono tabular-nums text-ink-muted">
                      {m && row.status === "done" ? `${m.loadMs.toFixed(0)} ms` : "—"}
                    </td>
                    <td className="py-3 pr-4 text-right align-top font-mono tabular-nums text-ink-muted">
                      {m && row.status === "done" ? `${m.warmupMs.toFixed(1)} ms` : "—"}
                    </td>
                    <td className="py-3 pr-4 text-right align-top font-mono font-semibold tabular-nums text-ink">
                      {m && row.status === "done" ? `${m.measuredMs.toFixed(1)} ms` : "—"}
                    </td>
                    <td className="py-3 pr-4 text-right align-top font-mono font-semibold tabular-nums text-emerald-brand">
                      {m && row.status === "done" ? formatThroughput(m) : "—"}
                    </td>
                    <td className="py-3 text-right align-top">
                      <button
                        type="button"
                        disabled={isRunning}
                        onClick={() => void runCases([bench])}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-[11px] font-medium text-ink transition hover:border-accent/50 disabled:opacity-45"
                      >
                        <Play className="h-3 w-3" />
                        {t({ en: "Run", zh: "单测" })}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
