import {
  Columns2,
  Download,
  Layers,
  Loader2,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import {
  type DepthColormap,
  colorizeDepthToRgba,
} from "../../../../models/depth-anything/web/src/colormap";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmDepthAnythingHandle {
  readonly patch_size: number;
  predict_rgba(rgba: Uint8Array, width: number, height: number): Float32Array;
  free(): void;
}

interface WasmDepthAnythingModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmDepthAnything: {
    new (dptBytes: Uint8Array): WasmDepthAnythingHandle;
    capabilities_json(): string;
  };
}

type ViewMode = "side-by-side" | "split-slider";

const RESOLUTIONS = [196, 224, 280] as const;

const COLORMAPS: readonly {
  id: DepthColormap;
  label: { en: string; zh: string };
  gradient: string;
}[] = [
  {
    id: "inferno",
    label: { en: "Inferno", zh: "炽焰 Inferno" },
    gradient: "linear-gradient(90deg, #000004, #781c6d, #ed6925, #fcffa4)",
  },
  {
    id: "viridis",
    label: { en: "Viridis", zh: "翠影 Viridis" },
    gradient: "linear-gradient(90deg, #440154, #31688e, #35b779, #fde725)",
  },
  {
    id: "turbo",
    label: { en: "Turbo", zh: "霓虹 Turbo" },
    gradient: "linear-gradient(90deg, #30123b, #28bceb, #a4fc3c, #fb7e21, #7a0403)",
  },
  {
    id: "grayscale",
    label: { en: "Grayscale", zh: "灰度图" },
    gradient: "linear-gradient(90deg, #09090b, #71717a, #fafafa)",
  },
];

function drawSynthetic3dScene(canvas: HTMLCanvasElement, w: number, h: number) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const horizon = Math.round(h * 0.44);

  // 1. Sky gradient (far background)
  const sky = ctx.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, "#3b82f6");
  sky.addColorStop(0.65, "#93c5fd");
  sky.addColorStop(1, "#e0f2fe");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, horizon);

  // 2. Distant mountain silhouettes
  ctx.fillStyle = "#64748b";
  ctx.beginPath();
  ctx.moveTo(0, horizon);
  ctx.lineTo(w * 0.18, horizon - h * 0.16);
  ctx.lineTo(w * 0.36, horizon - h * 0.05);
  ctx.lineTo(w * 0.58, horizon - h * 0.21);
  ctx.lineTo(w * 0.82, horizon - h * 0.08);
  ctx.lineTo(w, horizon - h * 0.14);
  ctx.lineTo(w, horizon);
  ctx.closePath();
  ctx.fill();

  // 3. Perspective ground plane with receding grid lines
  const ground = ctx.createLinearGradient(0, horizon, 0, h);
  ground.addColorStop(0, "#cbd5e1");
  ground.addColorStop(1, "#475569");
  ctx.fillStyle = ground;
  ctx.fillRect(0, horizon, w, h - horizon);

  ctx.strokeStyle = "rgba(30, 41, 59, 0.35)";
  ctx.lineWidth = 1;
  const vpX = w * 0.5;
  for (let i = -6; i <= 6; i++) {
    ctx.beginPath();
    ctx.moveTo(vpX, horizon);
    ctx.lineTo(vpX + i * w * 0.28, h);
    ctx.stroke();
  }
  for (let row = 1; row <= 6; row++) {
    const t = (row / 6) ** 1.9;
    const y = horizon + t * (h - horizon);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // 4. Mid-ground architectural monolith (left-back)
  const monoX = w * 0.14;
  const monoY = h * 0.28;
  const monoW = w * 0.18;
  const monoH = h * 0.36;
  ctx.fillStyle = "#334155";
  ctx.fillRect(monoX, monoY, monoW, monoH);
  ctx.fillStyle = "#475569";
  ctx.beginPath();
  ctx.moveTo(monoX + monoW, monoY);
  ctx.lineTo(monoX + monoW + w * 0.06, monoY + h * 0.04);
  ctx.lineTo(monoX + monoW + w * 0.06, monoY + monoH - h * 0.03);
  ctx.lineTo(monoX + monoW, monoY + monoH);
  ctx.closePath();
  ctx.fill();

  // 5. Near-ground shaded 3D sphere + cast shadow (center-right foreground)
  const cx = w * 0.57;
  const cy = h * 0.65;
  const rad = w * 0.2;

  ctx.fillStyle = "rgba(15, 23, 42, 0.38)";
  ctx.beginPath();
  ctx.ellipse(cx + rad * 0.18, cy + rad * 0.92, rad * 1.05, rad * 0.26, 0, 0, Math.PI * 2);
  ctx.fill();

  const sphereGrad = ctx.createRadialGradient(
    cx - rad * 0.35,
    cy - rad * 0.35,
    rad * 0.08,
    cx,
    cy,
    rad,
  );
  sphereGrad.addColorStop(0, "#fed7aa");
  sphereGrad.addColorStop(0.45, "#ea580c");
  sphereGrad.addColorStop(1, "#431407");
  ctx.fillStyle = sphereGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, rad, 0, Math.PI * 2);
  ctx.fill();

  // 6. Close foreground wooden pillar (far right edge)
  const pilX = w * 0.82;
  const pilY = h * 0.24;
  const pilW = w * 0.14;
  const pilH = h * 0.72;
  const pilGrad = ctx.createLinearGradient(pilX, 0, pilX + pilW, 0);
  pilGrad.addColorStop(0, "#92400e");
  pilGrad.addColorStop(0.45, "#d97706");
  pilGrad.addColorStop(1, "#451a03");
  ctx.fillStyle = pilGrad;
  ctx.fillRect(pilX, pilY, pilW, pilH);
}

export function DepthAnythingWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading pure-Rust WASM + 14.8 MiB Q4 Depth Anything V2 weights...",
  );
  const [resolution, setResolution] = useState<(typeof RESOLUTIONS)[number]>(224);
  const [colormap, setColormap] = useState<DepthColormap>("inferno");
  const [viewMode, setViewMode] = useState<ViewMode>("side-by-side");
  const [splitPct, setSplitPct] = useState(50);
  const [isBusy, setIsBusy] = useState(false);
  const [hasResult, setHasResult] = useState(false);
  const [metrics, setMetrics] = useState({
    res: "224×224",
    latency: "—",
    patches: "16×16 (257 tok)",
    range: "—",
    loadMs: "—",
  });

  const engineRef = useRef<WasmDepthAnythingHandle | null>(null);
  const srcCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const outCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const splitSrcCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const splitOutCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastDepthRef = useRef<{
    srcRgba: Uint8ClampedArray;
    depth: Float32Array;
    w: number;
    h: number;
  } | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/depth_anything_v2_small_q4.dpt", {
          label: "Depth-Anything V2 Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const jsUrl = new URL("./vendor/depth_anything_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/depth_anything_core_bg.wasm", window.location.href).href,
          new URL("./vendor/depth_anything_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmDepthAnythingModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;

        const handle = new mod.WasmDepthAnything(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmDepthAnything.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (SDOT Q4 + 4×8 FMA)"
          : caps.simd128
            ? "WASM SIMD128 (Q4 + 4×8 GEMM)"
            : "WASM Scalar";
        const loadMs = performance.now() - t0;
        setMetrics((m) => ({ ...m, loadMs: `${loadMs.toFixed(0)} ms` }));
        setStatus("ready");
        setStatusMsg(`Ready · 14.8 MiB Q4 .dpt · ${tierLabel}`);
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

  const renderCanvases = useCallback(
    (srcRgba: Uint8ClampedArray, depth: Float32Array, w: number, h: number, map: DepthColormap) => {
      const colored = colorizeDepthToRgba(depth, map);

      const paintImageData = (canvas: HTMLCanvasElement | null, rgba: Uint8ClampedArray) => {
        if (!canvas) return;
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const img = ctx.createImageData(w, h);
        img.data.set(rgba);
        ctx.putImageData(img, 0, 0);
      };

      paintImageData(srcCanvasRef.current, srcRgba);
      paintImageData(outCanvasRef.current, colored);
      paintImageData(splitSrcCanvasRef.current, srcRgba);
      paintImageData(splitOutCanvasRef.current, colored);
    },
    [],
  );

  useEffect(() => {
    const cached = lastDepthRef.current;
    if (cached) {
      renderCanvases(cached.srcRgba, cached.depth, cached.w, cached.h, colormap);
    }
  }, [colormap, viewMode, renderCanvases]);

  const runOnSourceCanvas = useCallback(
    (w: number, h: number) => {
      const eng = engineRef.current;
      const src = srcCanvasRef.current;
      if (!eng || !src) return;
      const ctx = src.getContext("2d");
      if (!ctx) return;
      const imgData = ctx.getImageData(0, 0, w, h);
      const rgba = new Uint8Array(
        imgData.data.buffer,
        imgData.data.byteOffset,
        imgData.data.byteLength,
      );

      const t0 = performance.now();
      const depth = eng.predict_rgba(rgba, w, h);
      const dt = performance.now() - t0;

      let minV = Infinity;
      let maxV = -Infinity;
      for (let i = 0; i < depth.length; i++) {
        const v = depth[i]!;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }

      const ph = h / 14;
      const pw = w / 14;
      lastDepthRef.current = {
        srcRgba: new Uint8ClampedArray(imgData.data),
        depth,
        w,
        h,
      };
      setHasResult(true);
      renderCanvases(imgData.data, depth, w, h, colormap);
      setMetrics((m) => ({
        ...m,
        res: `${w}×${h}`,
        latency: `${dt.toFixed(0)} ms`,
        patches: `${pw}×${ph} (${pw * ph + 1} tok)`,
        range: `${minV.toFixed(2)} – ${maxV.toFixed(2)}`,
      }));
    },
    [colormap, renderCanvases],
  );

  const runSyntheticDemo = useCallback(() => {
    const src = srcCanvasRef.current;
    if (!src) return;
    const w = resolution;
    const h = resolution;
    drawSynthetic3dScene(src, w, h);
    setIsBusy(true);
    setTimeout(() => {
      try {
        runOnSourceCanvas(w, h);
      } finally {
        setIsBusy(false);
      }
    }, 16);
  }, [resolution, runOnSourceCanvas]);

  const handleUpload = useCallback(
    (file: File) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const src = srcCanvasRef.current;
        if (!src) return;
        const scale = resolution / Math.max(img.width, img.height);
        const w = Math.max(56, Math.round((img.width * scale) / 14) * 14);
        const h = Math.max(56, Math.round((img.height * scale) / 14) * 14);
        src.width = w;
        src.height = h;
        const ctx = src.getContext("2d");
        ctx?.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        setIsBusy(true);
        setTimeout(() => {
          try {
            runOnSourceCanvas(w, h);
          } finally {
            setIsBusy(false);
          }
        }, 16);
      };
      img.src = url;
    },
    [resolution, runOnSourceCanvas],
  );

  const downloadPng = useCallback(() => {
    const out = outCanvasRef.current;
    if (!out || !hasResult) return;
    const a = document.createElement("a");
    a.href = out.toDataURL("image/png");
    a.download = `depth-anything-${colormap}.png`;
    a.click();
  }, [colormap, hasResult]);

  return (
    <div className="space-y-5">
      {/* Controls card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Layers className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "Depth Anything V2 Small · Monocular 3D Depth",
                  zh: "Depth Anything V2 Small · 单目 3D 深度估计",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          {/* Resolution picker (multiples of 14) */}
          <div className="flex items-center gap-1.5">
            {RESOLUTIONS.map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setResolution(r)}
                className={`rounded-lg border px-2.5 py-1 font-mono text-xs transition ${
                  resolution === r
                    ? "border-accent bg-accent/15 text-accent"
                    : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
                }`}
              >
                {r}×{r}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={status !== "ready" || isBusy}
            onClick={runSyntheticDemo}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {status === "loading" || isBusy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "Estimate Synthetic 3D Scene", zh: "运行合成 3D 场景" })}
          </button>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50">
            <Upload className="h-3.5 w-3.5 text-ink-muted" />
            {t({ en: "Upload Photo", zh: "上传照片" })}
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUpload(f);
              }}
            />
          </label>

          {/* View mode toggle */}
          <div className="flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft p-0.5">
            <button
              type="button"
              onClick={() => setViewMode("side-by-side")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                viewMode === "side-by-side"
                  ? "bg-surface text-ink shadow-sm"
                  : "text-ink-muted hover:text-ink"
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              {t({ en: "Side by Side", zh: "并排对比" })}
            </button>
            <button
              type="button"
              onClick={() => setViewMode("split-slider")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                viewMode === "split-slider"
                  ? "bg-surface text-ink shadow-sm"
                  : "text-ink-muted hover:text-ink"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {t({ en: "Split Slider", zh: "滑块对比" })}
            </button>
          </div>

          <button
            type="button"
            disabled={!hasResult}
            onClick={downloadPng}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted transition hover:text-ink disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            PNG
          </button>
        </div>

        {/* Colormap selector */}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-xs text-ink-faint">
            {t({ en: "Colormap (Far → Near):", zh: "深度色图（远 → 近）：" })}
          </span>
          {COLORMAPS.map((cm) => (
            <button
              key={cm.id}
              type="button"
              onClick={() => setColormap(cm.id)}
              className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1 text-xs transition ${
                colormap === cm.id
                  ? "border-emerald-brand bg-emerald-brand/15 text-emerald-brand"
                  : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
              }`}
            >
              <span
                className="h-2.5 w-6 rounded-sm"
                style={{ background: cm.gradient }}
              />
              {t(cm.label)}
            </button>
          ))}
        </div>
      </div>

      {/* Hidden canonical canvases always kept mounted for source pixel readback & PNG export */}
      <div className={viewMode === "side-by-side" ? "grid gap-4 md:grid-cols-2" : "hidden"}>
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({ en: "Source RGB Input", zh: "原始 RGB 输入" })}
          </div>
          <div className="flex min-h-[256px] items-center justify-center rounded-xl border border-hairline bg-surface-soft/50 p-2">
            <canvas ref={srcCanvasRef} className="max-h-[340px] max-w-full rounded-lg" />
          </div>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({
                en: "Relative Inverse Depth (Pure WASM)",
                zh: "相对逆深度图（纯 WASM）",
              })}
            </span>
            {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
          </div>
          <div className="flex min-h-[256px] items-center justify-center rounded-xl border border-hairline bg-black/80 p-2">
            <canvas ref={outCanvasRef} className="max-h-[340px] max-w-full rounded-lg" />
          </div>
        </div>
      </div>

      {/* Split-slider interactive comparison */}
      {viewMode === "split-slider" && (
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Interactive Split Comparison", zh: "交互式分屏滑块对比" })}
            </span>
            <span className="font-mono text-xs text-ink-faint">
              RGB {splitPct}% · Depth {100 - splitPct}%
            </span>
          </div>
          <div className="flex flex-col items-center gap-3">
            <div className="relative inline-block overflow-hidden rounded-xl border border-hairline bg-black/80">
              <canvas
                ref={splitOutCanvasRef}
                className="block max-h-[380px] max-w-full"
              />
              <div
                className="pointer-events-none absolute inset-0 overflow-hidden"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
              >
                <canvas
                  ref={splitSrcCanvasRef}
                  className="block max-h-[380px] max-w-full"
                />
              </div>
              <div
                className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white/90 shadow"
                style={{ left: `${splitPct}%` }}
              />
            </div>
            <input
              type="range"
              min={0}
              max={100}
              value={splitPct}
              onChange={(e) => setSplitPct(Number(e.target.value))}
              aria-label="Split comparison position"
              className="w-full max-w-md accent-accent"
            />
          </div>
        </div>
      )}

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Resolution", zh: "分辨率" })} value={metrics.res} />
        <TelemetryChip
          label={t({ en: "Inference", zh: "单帧耗时" })}
          value={metrics.latency}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "ViT Grid", zh: "ViT 网格" })}
          value={metrics.patches}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Depth Range", zh: "深度范围" })}
          value={metrics.range}
          accent="metal"
        />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
