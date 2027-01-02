import { Activity, Loader2, Play, TrendingUp } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmChronosBoltHandle {
  readonly prediction_length: number;
  readonly num_quantiles: number;
  readonly context_length: number;
  quantiles(): Float32Array;
  forecast(series: Float32Array): Float32Array;
  free(): void;
}

interface WasmChronosBoltModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmChronosBolt: {
    new (bytes: Uint8Array): WasmChronosBoltHandle;
    capabilities_json(): string;
  };
}

type PresetKey = "seasonal" | "sine" | "step" | "custom";

interface ForecastState {
  p10: number[];
  p20: number[];
  p50: number[];
  p80: number[];
  p90: number[];
  latencyMs: number;
}

function generatePresetSeries(preset: Exclude<PresetKey, "custom">): number[] {
  if (preset === "seasonal") {
    const out: number[] = [];
    for (let t = 0; t < 144; t++) {
      const daily = 32 * Math.sin((2 * Math.PI * (t - 6)) / 24);
      const halfDay = 11 * Math.sin((4 * Math.PI * t) / 24 + 0.6);
      const trend = 120 + 0.35 * t;
      const jitter = 2.8 * Math.sin(t * 1.7) * Math.cos(t * 0.43);
      out.push(Number((trend + daily + halfDay + jitter).toFixed(2)));
    }
    return out;
  }
  if (preset === "sine") {
    const out: number[] = [];
    for (let t = 0; t < 128; t++) {
      const v =
        50 +
        0.25 * t +
        12 * Math.sin((2 * Math.PI * t) / 24) +
        4 * Math.cos((2 * Math.PI * t) / 12);
      out.push(Number(v.toFixed(2)));
    }
    return out;
  }
  // step change
  const out: number[] = [];
  for (let t = 0; t < 128; t++) {
    const base = t < 72 ? 42 : 78;
    const wave = 4.5 * Math.sin((2 * Math.PI * t) / 16);
    const drift = t >= 72 ? 0.12 * (t - 72) : 0.04 * t;
    const ripple = 1.4 * Math.cos(t * 1.3);
    out.push(Number((base + wave + drift + ripple).toFixed(2)));
  }
  return out;
}

const DEFAULT_CUSTOM_CSV = generatePresetSeries("seasonal").slice(-64).join(", ");

function parseCsvSeries(raw: string): number[] {
  const tokens = raw
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const out: number[] = [];
  for (const tok of tokens) {
    if (tok.toLowerCase() === "nan" || tok === "null" || tok === "-") {
      out.push(Number.NaN);
      continue;
    }
    const v = Number(tok);
    if (Number.isFinite(v)) {
      out.push(v);
    }
  }
  return out;
}

export function ChronosBoltWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading 81 KB WASM + 5.87 MiB Q4 Chronos-Bolt-Tiny weights...",
  );
  const [preset, setPreset] = useState<PresetKey>("seasonal");
  const [customCsv, setCustomCsv] = useState<string>(DEFAULT_CUSTOM_CSV);
  const [forecast, setForecast] = useState<ForecastState | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const engineRef = useRef<WasmChronosBoltHandle | null>(null);

  const history = useMemo(() => {
    if (preset === "custom") {
      return parseCsvSeries(customCsv);
    }
    return generatePresetSeries(preset);
  }, [preset, customCsv]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/chronos_bolt_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/chronos_bolt_core_bg.wasm", window.location.href).href,
          new URL("./vendor/chronos_bolt_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmChronosBoltModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/chronos_bolt_tiny_q4.cbolt", {
          label: "Chronos-Bolt-Tiny Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmChronosBolt(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmChronosBolt.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (SDOT)"
          : caps.simd128
            ? "WASM SIMD128 (4×8 Packed)"
            : "WASM Scalar";
        setStatus("ready");
        setStatusMsg(`Ready · 5.87 MiB Q4 .cbolt · 9 Quantiles × 64 Steps · ${tierLabel}`);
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

  const runForecast = useCallback((series: number[]) => {
    const eng = engineRef.current;
    if (!eng || series.length === 0) {
      setForecast(null);
      return;
    }
    const input = Float32Array.from(series);
    const t0 = performance.now();
    const raw = eng.forecast(input);
    const latencyMs = performance.now() - t0;
    const h = eng.prediction_length;
    setForecast({
      p10: Array.from(raw.subarray(0 * h, 1 * h)),
      p20: Array.from(raw.subarray(1 * h, 2 * h)),
      p50: Array.from(raw.subarray(4 * h, 5 * h)),
      p80: Array.from(raw.subarray(7 * h, 8 * h)),
      p90: Array.from(raw.subarray(8 * h, 9 * h)),
      latencyMs,
    });
  }, []);

  useEffect(() => {
    if (status === "ready") {
      runForecast(history);
    }
  }, [status, history, runForecast]);

  // SVG chart geometry
  const chart = useMemo(() => {
    const W = 820;
    const H = 310;
    const padL = 56;
    const padR = 20;
    const padT = 20;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const horizon = forecast?.p50.length ?? 64;
    const totalLen = Math.max(2, history.length + horizon);

    const allVals: number[] = [];
    for (const v of history) {
      if (Number.isFinite(v)) allVals.push(v);
    }
    if (forecast) {
      for (const v of forecast.p10) if (Number.isFinite(v)) allVals.push(v);
      for (const v of forecast.p90) if (Number.isFinite(v)) allVals.push(v);
    }

    let minY = allVals.length > 0 ? Math.min(...allVals) : 0;
    let maxY = allVals.length > 0 ? Math.max(...allVals) : 100;
    if (Math.abs(maxY - minY) < 1e-4) {
      minY -= 1;
      maxY += 1;
    }
    const margin = (maxY - minY) * 0.1;
    minY -= margin;
    maxY += margin;

    const xOf = (idx: number) => padL + (idx / (totalLen - 1)) * plotW;
    const yOf = (val: number) => padT + (1 - (val - minY) / (maxY - minY)) * plotH;

    // Historical path (breaks across NaNs)
    let histPath = "";
    let lastValidIdx = -1;
    let lastValidVal = 0;
    for (let i = 0; i < history.length; i++) {
      const v = history[i]!;
      if (!Number.isFinite(v)) continue;
      const cmd = i === 0 || !Number.isFinite(history[i - 1]!) ? "M" : "L";
      histPath += `${cmd}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)} `;
      lastValidIdx = i;
      lastValidVal = v;
    }

    const buildBandPolygon = (lo: number[], hi: number[]): string => {
      if (lo.length === 0) return "";
      const pts: string[] = [];
      if (lastValidIdx >= 0) {
        pts.push(`${xOf(lastValidIdx).toFixed(1)},${yOf(lastValidVal).toFixed(1)}`);
      }
      for (let s = 0; s < hi.length; s++) {
        pts.push(`${xOf(history.length + s).toFixed(1)},${yOf(hi[s]!).toFixed(1)}`);
      }
      for (let s = lo.length - 1; s >= 0; s--) {
        pts.push(`${xOf(history.length + s).toFixed(1)},${yOf(lo[s]!).toFixed(1)}`);
      }
      return pts.join(" ");
    };

    let p50Path = "";
    let p10Path = "";
    let p90Path = "";
    if (forecast) {
      if (lastValidIdx >= 0) {
        const anchor = `M${xOf(lastValidIdx).toFixed(1)},${yOf(lastValidVal).toFixed(1)} `;
        p50Path = anchor;
        p10Path = anchor;
        p90Path = anchor;
      }
      for (let s = 0; s < forecast.p50.length; s++) {
        const x = xOf(history.length + s).toFixed(1);
        const cmd = s === 0 && lastValidIdx < 0 ? "M" : "L";
        p50Path += `${cmd}${x},${yOf(forecast.p50[s]!).toFixed(1)} `;
        p10Path += `${cmd}${x},${yOf(forecast.p10[s]!).toFixed(1)} `;
        p90Path += `${cmd}${x},${yOf(forecast.p90[s]!).toFixed(1)} `;
      }
    }

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => {
      const val = minY + frac * (maxY - minY);
      return { val, y: yOf(val) };
    });

    return {
      W,
      H,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      totalLen,
      horizon,
      xOf,
      yOf,
      histPath,
      p50Path,
      p10Path,
      p90Path,
      band1090: forecast ? buildBandPolygon(forecast.p10, forecast.p90) : "",
      band2080: forecast ? buildBandPolygon(forecast.p20, forecast.p80) : "",
      splitX: xOf(Math.max(0, history.length - 1)),
      yTicks,
    };
  }, [history, forecast]);

  const validCount = useMemo(
    () => history.filter((v) => Number.isFinite(v)).length,
    [history],
  );
  const endP50 = forecast ? forecast.p50[forecast.p50.length - 1] : undefined;
  const endBand =
    forecast && forecast.p90.length > 0
      ? forecast.p90[forecast.p90.length - 1]! - forecast.p10[forecast.p10.length - 1]!
      : undefined;

  const presets: { key: PresetKey; label: { en: string; zh: string } }[] = [
    { key: "seasonal", label: { en: "Seasonal Traffic", zh: "周期流量" } },
    { key: "sine", label: { en: "Sine + Trend", zh: "正弦趋势" } },
    { key: "step", label: { en: "Step Change", zh: "阶跃突变" } },
    { key: "custom", label: { en: "Custom CSV", zh: "自定义 CSV" } },
  ];

  const hoverInfo = useMemo(() => {
    if (hoverIdx === null) return null;
    if (hoverIdx < history.length) {
      const val = history[hoverIdx];
      return {
        x: chart.xOf(hoverIdx),
        label: `t=${hoverIdx} (history)`,
        detail: val !== undefined && Number.isFinite(val) ? val.toFixed(2) : "NaN",
      };
    }
    const step = hoverIdx - history.length;
    if (!forecast || step < 0 || step >= forecast.p50.length) return null;
    return {
      x: chart.xOf(hoverIdx),
      label: `t+${step + 1} (forecast)`,
      detail: `P10 ${forecast.p10[step]!.toFixed(2)} · P50 ${forecast.p50[step]!.toFixed(2)} · P90 ${forecast.p90[step]!.toFixed(2)}`,
    };
  }, [hoverIdx, history, forecast, chart]);

  return (
    <div className="space-y-5">
      {/* Header & Presets */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <TrendingUp className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "Chronos-Bolt-Tiny · Zero-Shot Probabilistic Forecasting",
                  zh: "Chronos-Bolt-Tiny · 浏览器零样本概率时序预测",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            T5 4+4L · 5.87 MiB Q4 · 9 Quantiles
          </span>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">
            {presets.map((p) => (
              <button
                key={p.key}
                type="button"
                onClick={() => setPreset(p.key)}
                className={`rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                  preset === p.key
                    ? "border-accent bg-accent/15 text-accent"
                    : "border-hairline bg-surface-soft/70 text-ink-muted hover:border-accent/50 hover:text-ink"
                }`}
              >
                {t(p.label)}
              </button>
            ))}
          </div>
          <button
            type="button"
            disabled={status !== "ready" || history.length === 0}
            onClick={() => runForecast(history)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-accent px-4 py-1.5 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {status === "loading" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {t({ en: "Run Forecast", zh: "运行预测" })}
          </button>
        </div>

        {preset === "custom" && (
          <div className="mt-3">
            <label className="mb-1 block text-xs text-ink-muted">
              {t({
                en: "Paste comma, space, or newline-separated numeric values (use NaN for missing steps):",
                zh: "粘贴逗号、空格或换行分隔的数值序列（缺失值可用 NaN 表示）：",
              })}
            </label>
            <textarea
              rows={3}
              value={customCsv}
              onChange={(e) => setCustomCsv(e.target.value)}
              className="w-full rounded-xl border border-hairline bg-surface-soft p-3 font-mono text-xs text-ink outline-none focus:border-accent"
            />
          </div>
        )}
      </div>

      {/* Forecast SVG Chart */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-muted">
            <Activity className="h-4 w-4 text-accent" />
            {t({
              en: "Historical Context + 64-Step Probabilistic Horizon",
              zh: "历史序列 + 未来 64 步概率预测区间",
            })}
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[11px] text-ink-muted">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2 w-4 rounded-sm bg-ink/80" />
              {t({ en: "History", zh: "历史值" })}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2 w-4 rounded-sm bg-emerald-500" />
              {t({ en: "P50 Median", zh: "P50 中位数" })}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-4 rounded-sm bg-emerald-500/30 border border-emerald-500/50" />
              {t({ en: "P10–P90 Band", zh: "P10–P90 置信带" })}
            </span>
          </div>
        </div>

        <div className="relative overflow-hidden rounded-xl border border-hairline bg-surface-soft/40 p-2">
          <svg
            viewBox={`0 0 ${chart.W} ${chart.H}`}
            className="h-auto w-full select-none"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / rect.width) * chart.W;
              const frac = (relX - chart.padL) / chart.plotW;
              if (frac < 0 || frac > 1) {
                setHoverIdx(null);
                return;
              }
              const idx = Math.round(frac * (chart.totalLen - 1));
              setHoverIdx(Math.max(0, Math.min(chart.totalLen - 1, idx)));
            }}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Horizontal gridlines + Y labels */}
            {chart.yTicks.map((tick, idx) => (
              <g key={idx}>
                <line
                  x1={chart.padL}
                  y1={tick.y}
                  x2={chart.W - chart.padR}
                  y2={tick.y}
                  stroke="currentColor"
                  strokeOpacity={0.09}
                  strokeDasharray="3 3"
                />
                <text
                  x={chart.padL - 8}
                  y={tick.y + 4}
                  textAnchor="end"
                  className="fill-ink-faint font-mono text-[10px]"
                >
                  {tick.val.toFixed(1)}
                </text>
              </g>
            ))}

            {/* Forecast region backdrop */}
            <rect
              x={chart.splitX}
              y={chart.padT}
              width={Math.max(0, chart.W - chart.padR - chart.splitX)}
              height={chart.plotH}
              fill="#10b981"
              fillOpacity={0.04}
            />

            {/* Split line between history and forecast */}
            <line
              x1={chart.splitX}
              y1={chart.padT}
              x2={chart.splitX}
              y2={chart.H - chart.padB}
              stroke="#10b981"
              strokeOpacity={0.45}
              strokeWidth={1.25}
              strokeDasharray="4 4"
            />

            {/* P10-P90 outer uncertainty band */}
            {chart.band1090 && (
              <polygon points={chart.band1090} fill="#10b981" fillOpacity={0.16} />
            )}

            {/* P20-P80 inner uncertainty band */}
            {chart.band2080 && (
              <polygon points={chart.band2080} fill="#10b981" fillOpacity={0.22} />
            )}

            {/* P10 / P90 edge strokes */}
            {chart.p10Path && (
              <path
                d={chart.p10Path}
                fill="none"
                stroke="#10b981"
                strokeOpacity={0.45}
                strokeWidth={1}
                strokeDasharray="2 3"
              />
            )}
            {chart.p90Path && (
              <path
                d={chart.p90Path}
                fill="none"
                stroke="#10b981"
                strokeOpacity={0.45}
                strokeWidth={1}
                strokeDasharray="2 3"
              />
            )}

            {/* Historical series line */}
            {chart.histPath && (
              <path
                d={chart.histPath}
                fill="none"
                stroke="currentColor"
                className="text-ink"
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}

            {/* P50 median forecast line */}
            {chart.p50Path && (
              <path
                d={chart.p50Path}
                fill="none"
                stroke="#10b981"
                strokeWidth={2.4}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}

            {/* Interactive hover crosshair */}
            {hoverInfo && (
              <line
                x1={hoverInfo.x}
                y1={chart.padT}
                x2={hoverInfo.x}
                y2={chart.H - chart.padB}
                stroke="currentColor"
                strokeOpacity={0.35}
                strokeWidth={1}
              />
            )}

            {/* X-axis markers */}
            <text
              x={chart.padL}
              y={chart.H - 10}
              textAnchor="start"
              className="fill-ink-faint font-mono text-[10px]"
            >
              t=0
            </text>
            <text
              x={chart.splitX}
              y={chart.H - 10}
              textAnchor="middle"
              className="fill-emerald-500 font-mono text-[10px] font-semibold"
            >
              t={history.length} (now)
            </text>
            <text
              x={chart.W - chart.padR}
              y={chart.H - 10}
              textAnchor="end"
              className="fill-ink-faint font-mono text-[10px]"
            >
              t+{chart.horizon}
            </text>
          </svg>

          <div className="mt-1 flex min-h-5 items-center justify-between px-2 font-mono text-[11px] text-ink-muted">
            {hoverInfo ? (
              <>
                <span>{hoverInfo.label}</span>
                <span className="text-ink">{hoverInfo.detail}</span>
              </>
            ) : (
              <span>
                {t({
                  en: "Hover over the chart to inspect P10 / P50 / P90 values at each step.",
                  zh: "将鼠标悬停在图表上可查看每一步的 P10 / P50 / P90 预测值。",
                })}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Context Points", zh: "历史点数" })}
          value={`${validCount}/${history.length}`}
        />
        <TelemetryChip
          label={t({ en: "Forecast Horizon", zh: "预测步长" })}
          value="64 × 9Q"
        />
        <TelemetryChip
          label={t({ en: "WASM Latency", zh: "推理耗时" })}
          value={forecast ? `${forecast.latencyMs.toFixed(2)} ms` : "—"}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "P50 @ t+64", zh: "t+64 中位数" })}
          value={endP50 !== undefined ? endP50.toFixed(2) : "—"}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "P10–P90 Width", zh: "P10–P90 带宽" })}
          value={endBand !== undefined ? `±${(endBand / 2).toFixed(2)}` : "—"}
          accent="metal"
        />
      </div>
    </div>
  );
}
