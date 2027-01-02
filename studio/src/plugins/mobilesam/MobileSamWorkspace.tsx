import {
  Download,
  Eraser,
  Loader2,
  MinusCircle,
  MousePointerClick,
  PlusCircle,
  Scissors,
  Sparkles,
  Undo2,
  Upload,
} from "lucide-react";
import { type MouseEvent, useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmMobileSamHandle {
  readonly input_size: number;
  readonly last_iou_score: number;
  encode_image_rgba(rgba: Uint8Array, w: number, h: number): void;
  decode_points(
    pointsXyFlat: Float32Array,
    labels: Float32Array,
    outW: number,
    outH: number,
  ): Float32Array;
  free(): void;
}

interface WasmMobileSamModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmMobileSam: {
    new (msamBytes: Uint8Array): WasmMobileSamHandle;
    capabilities_json(): string;
  };
}

interface ClickPoint {
  readonly x: number;
  readonly y: number;
  readonly label: 0 | 1;
}

function drawDemoScene(canvas: HTMLCanvasElement, w: number, h: number) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Soft studio tabletop gradient
  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, "#1e293b");
  bg.addColorStop(0.55, "#334155");
  bg.addColorStop(1, "#475569");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Tabletop band
  ctx.fillStyle = "#64748b";
  ctx.fillRect(0, h * 0.64, w, h * 0.36);

  // Object 1: coral ceramic sphere
  const sphereGrad = ctx.createRadialGradient(
    w * 0.27,
    h * 0.42,
    w * 0.02,
    w * 0.3,
    h * 0.48,
    w * 0.16,
  );
  sphereGrad.addColorStop(0, "#fca5a5");
  sphereGrad.addColorStop(0.5, "#ef4444");
  sphereGrad.addColorStop(1, "#991b1b");
  ctx.fillStyle = sphereGrad;
  ctx.beginPath();
  ctx.arc(w * 0.3, h * 0.48, w * 0.145, 0, Math.PI * 2);
  ctx.fill();

  // Object 2: emerald rounded block
  ctx.fillStyle = "#10b981";
  ctx.beginPath();
  ctx.roundRect(w * 0.56, h * 0.44, w * 0.27, h * 0.3, 18);
  ctx.fill();
  ctx.fillStyle = "#34d399";
  ctx.beginPath();
  ctx.roundRect(w * 0.58, h * 0.46, w * 0.23, h * 0.08, 10);
  ctx.fill();

  // Object 3: amber star/badge top right
  ctx.fillStyle = "#f59e0b";
  ctx.beginPath();
  ctx.arc(w * 0.72, h * 0.22, w * 0.09, 0, Math.PI * 2);
  ctx.fill();
}

export function MobileSamWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading WASM + 5.91 MiB Q4 MobileSAM weights...");
  const [isEncoding, setIsEncoding] = useState(false);
  const [hasEncoded, setHasEncoded] = useState(false);
  const [pointMode, setPointMode] = useState<1 | 0>(1);
  const [points, setPoints] = useState<readonly ClickPoint[]>([]);
  const [metrics, setMetrics] = useState({
    encodeMs: "—",
    decodeMs: "—",
    iou: "—",
    fgRatio: "—",
    loadMs: "—",
  });

  const engineRef = useRef<WasmMobileSamHandle | null>(null);
  const interactiveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cutoutCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const baseImageRef = useRef<{ rgba: Uint8ClampedArray; w: number; h: number } | null>(null);

  const renderOverlay = useCallback(
    (mask: Float32Array | null, pts: readonly ClickPoint[]) => {
      const base = baseImageRef.current;
      const canvas = interactiveCanvasRef.current;
      const cutout = cutoutCanvasRef.current;
      if (!base || !canvas) return;

      const { rgba, w, h } = base;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const img = ctx.createImageData(w, h);
      const d = img.data;
      if (mask) {
        for (let i = 0; i < w * h; i++) {
          const p = i * 4;
          const m = mask[i] ?? 0;
          if (m >= 0.5) {
            d[p] = Math.round((rgba[p] ?? 0) * 0.55 + 34 * 0.45);
            d[p + 1] = Math.round((rgba[p + 1] ?? 0) * 0.55 + 211 * 0.45);
            d[p + 2] = Math.round((rgba[p + 2] ?? 0) * 0.55 + 238 * 0.45);
          } else {
            d[p] = rgba[p] ?? 0;
            d[p + 1] = rgba[p + 1] ?? 0;
            d[p + 2] = rgba[p + 2] ?? 0;
          }
          d[p + 3] = 255;
        }
      } else {
        d.set(rgba);
      }
      ctx.putImageData(img, 0, 0);

      // Draw crisp mask boundary + clicked prompt pins
      for (const pt of pts) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
        ctx.fillStyle = pt.label === 1 ? "#10b981" : "#ef4444";
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
        ctx.restore();
      }

      if (cutout) {
        cutout.width = w;
        cutout.height = h;
        const cctx = cutout.getContext("2d");
        if (cctx) {
          cctx.clearRect(0, 0, w, h);
          if (mask) {
            const cImg = cctx.createImageData(w, h);
            const cd = cImg.data;
            for (let i = 0; i < w * h; i++) {
              const p = i * 4;
              const a = Math.max(0, Math.min(1, mask[i] ?? 0));
              cd[p] = rgba[p] ?? 0;
              cd[p + 1] = rgba[p + 1] ?? 0;
              cd[p + 2] = rgba[p + 2] ?? 0;
              cd[p + 3] = Math.round(a * 255);
            }
            cctx.putImageData(cImg, 0, 0);
          }
        }
      }
    },
    [],
  );

  const runDecode = useCallback(
    (nextPoints: readonly ClickPoint[]) => {
      const eng = engineRef.current;
      const base = baseImageRef.current;
      if (!eng || !base) return;
      if (nextPoints.length === 0) {
        renderOverlay(null, []);
        setMetrics((m) => ({ ...m, decodeMs: "—", iou: "—", fgRatio: "—" }));
        return;
      }
      const xy = new Float32Array(nextPoints.length * 2);
      const labels = new Float32Array(nextPoints.length);
      for (let i = 0; i < nextPoints.length; i++) {
        const pt = nextPoints[i]!;
        xy[i * 2] = pt.x;
        xy[i * 2 + 1] = pt.y;
        labels[i] = pt.label;
      }
      const t0 = performance.now();
      const mask = eng.decode_points(xy, labels, base.w, base.h);
      const dt = performance.now() - t0;
      const iou = eng.last_iou_score;
      let fg = 0;
      for (let i = 0; i < mask.length; i++) {
        if ((mask[i] ?? 0) >= 0.5) fg++;
      }
      renderOverlay(mask, nextPoints);
      setMetrics((m) => ({
        ...m,
        decodeMs: `${dt.toFixed(1)} ms`,
        iou: iou.toFixed(3),
        fgRatio: `${Math.round((fg / mask.length) * 100)}%`,
      }));
    },
    [renderOverlay],
  );

  const encodeCanvas = useCallback(
    (canvas: HTMLCanvasElement, initialClick?: ClickPoint) => {
      const eng = engineRef.current;
      if (!eng) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const w = canvas.width;
      const h = canvas.height;
      const imgData = ctx.getImageData(0, 0, w, h);
      baseImageRef.current = { rgba: new Uint8ClampedArray(imgData.data), w, h };
      setPoints([]);
      setIsEncoding(true);
      setTimeout(() => {
        try {
          const rgba = new Uint8Array(
            imgData.data.buffer,
            imgData.data.byteOffset,
            imgData.data.byteLength,
          );
          const t0 = performance.now();
          eng.encode_image_rgba(rgba, w, h);
          const dt = performance.now() - t0;
          setHasEncoded(true);
          setMetrics((m) => ({
            ...m,
            encodeMs: `${dt.toFixed(0)} ms`,
            decodeMs: "—",
            iou: "—",
            fgRatio: "—",
          }));
          if (initialClick) {
            const pts = [initialClick];
            setPoints(pts);
            runDecode(pts);
          } else {
            renderOverlay(null, []);
          }
        } finally {
          setIsEncoding(false);
        }
      }, 10);
    },
    [renderOverlay, runDecode],
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/mobilesam_q4.msam", {
          label: "MobileSAM Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const jsUrl = new URL("./vendor/mobilesam_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/mobilesam_core_bg.wasm", window.location.href).href,
          new URL("./vendor/mobilesam_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmMobileSamModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;

        const handle = new mod.WasmMobileSam(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmMobileSam.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (SDOT Q4)"
          : caps.simd128
            ? "WASM SIMD128 (Q4)"
            : "WASM Scalar";
        const loadMs = performance.now() - t0;
        setMetrics((m) => ({ ...m, loadMs: `${loadMs.toFixed(0)} ms` }));
        setStatus("ready");
        setStatusMsg(
          `Ready · 5.91 MiB Q4 .msam (${handle.input_size}px encoder) · ${tierLabel}`,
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

  const runDemoScene = useCallback(() => {
    const canvas = interactiveCanvasRef.current;
    if (!canvas) return;
    const w = 512;
    const h = 384;
    drawDemoScene(canvas, w, h);
    encodeCanvas(canvas, { x: Math.round(w * 0.3), y: Math.round(h * 0.48), label: 1 });
  }, [encodeCanvas]);

  const handleUpload = useCallback(
    (file: File) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const canvas = interactiveCanvasRef.current;
        if (!canvas) return;
        const maxSide = 640;
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        const w = Math.max(32, Math.round(img.width * scale));
        const h = Math.max(32, Math.round(img.height * scale));
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx?.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        encodeCanvas(canvas);
      };
      img.src = url;
    },
    [encodeCanvas],
  );

  const handleCanvasClick = useCallback(
    (e: MouseEvent<HTMLCanvasElement>, forcedLabel?: 0 | 1) => {
      if (!hasEncoded || isEncoding) return;
      const canvas = interactiveCanvasRef.current;
      const base = baseImageRef.current;
      if (!canvas || !base) return;
      const rect = canvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * base.w;
      const y = ((e.clientY - rect.top) / rect.height) * base.h;
      const label: 0 | 1 = forcedLabel ?? pointMode;
      const next = [...points, { x, y, label }];
      setPoints(next);
      runDecode(next);
    },
    [hasEncoded, isEncoding, pointMode, points, runDecode],
  );

  const undoPoint = useCallback(() => {
    if (points.length === 0) return;
    const next = points.slice(0, -1);
    setPoints(next);
    runDecode(next);
  }, [points, runDecode]);

  const clearPoints = useCallback(() => {
    setPoints([]);
    runDecode([]);
  }, [runDecode]);

  const downloadCutoutPng = useCallback(() => {
    const cutout = cutoutCanvasRef.current;
    if (!cutout) return;
    const a = document.createElement("a");
    a.href = cutout.toDataURL("image/png");
    a.download = "mobilesam-cutout.png";
    a.click();
  }, []);

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Scissors className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "MobileSAM · Interactive Click-to-Segment (Pure WASM)",
                  zh: "MobileSAM · 浏览器纯本地交互式点击分割",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setPointMode(1)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                pointMode === 1
                  ? "border-emerald-brand bg-emerald-brand/15 text-emerald-brand"
                  : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
              }`}
            >
              <PlusCircle className="h-3.5 w-3.5" />
              {t({ en: "Positive (+)", zh: "前景点 (+)" })}
            </button>
            <button
              type="button"
              onClick={() => setPointMode(0)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                pointMode === 0
                  ? "border-red-500 bg-red-500/15 text-red-500"
                  : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
              }`}
            >
              <MinusCircle className="h-3.5 w-3.5" />
              {t({ en: "Negative (−)", zh: "背景点 (−)" })}
            </button>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={status !== "ready" || isEncoding}
            onClick={runDemoScene}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {status === "loading" || isEncoding ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "Encode Demo Scene", zh: "编码演示场景" })}
          </button>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50">
            <Upload className="h-3.5 w-3.5 text-ink-muted" />
            {t({ en: "Upload Image", zh: "上传图片" })}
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

          <button
            type="button"
            disabled={points.length === 0}
            onClick={undoPoint}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink-muted hover:text-ink disabled:opacity-40"
          >
            <Undo2 className="h-3.5 w-3.5" />
            {t({ en: "Undo", zh: "撤销" })}
          </button>

          <button
            type="button"
            disabled={points.length === 0}
            onClick={clearPoints}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink-muted hover:text-ink disabled:opacity-40"
          >
            <Eraser className="h-3.5 w-3.5" />
            {t({ en: "Clear Points", zh: "清空点击" })}
          </button>

          <button
            type="button"
            disabled={points.length === 0}
            onClick={downloadCutoutPng}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            {t({ en: "Export Cutout PNG", zh: "导出透明 PNG" })}
          </button>
        </div>

        <p className="mt-3 flex items-center gap-1.5 text-xs text-ink-faint">
          <MousePointerClick className="h-3.5 w-3.5 text-accent" />
          {t({
            en: "Tip: Encode image once, then left-click to add positive points or right-click to exclude background regions instantaneously.",
            zh: "提示：图片编码一次后，左键点击添加前景点，右键点击添加背景排除点，毫秒级实时更新蒙版。",
          })}
        </p>
      </div>

      {/* Interactive prompt canvas + transparent cutout preview */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Click to Prompt (Overlay)", zh: "点击交互画布（蒙版叠加）" })}
            </span>
            {isEncoding && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
          </div>
          <div className="flex min-h-[280px] items-center justify-center rounded-xl border border-hairline bg-surface-soft/50 p-2">
            <canvas
              ref={interactiveCanvasRef}
              onClick={(e) => handleCanvasClick(e)}
              onContextMenu={(e) => {
                e.preventDefault();
                handleCanvasClick(e, 0);
              }}
              className={`max-h-[360px] max-w-full rounded-lg ${hasEncoded ? "cursor-crosshair" : ""}`}
            />
          </div>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Extracted Transparent Cutout", zh: "透明抠图结果" })}
            </span>
            <span className="font-mono text-xs text-ink-faint">
              {points.length} {t({ en: "pts", zh: "点" })}
            </span>
          </div>
          <div
            className="flex min-h-[280px] items-center justify-center rounded-xl border border-hairline p-2"
            style={{
              backgroundImage:
                "repeating-conic-gradient(rgba(134,134,139,0.16) 0% 25%, transparent 0% 50%)",
              backgroundSize: "16px 16px",
            }}
          >
            <canvas ref={cutoutCanvasRef} className="max-h-[360px] max-w-full rounded-lg" />
          </div>
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Image Encode", zh: "图像编码" })}
          value={metrics.encodeMs}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Point Decode", zh: "点击解码" })}
          value={metrics.decodeMs}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Pred IoU", zh: "预测 IoU" })}
          value={metrics.iou}
          accent="metal"
        />
        <TelemetryChip label={t({ en: "Mask Area", zh: "前景占比" })} value={metrics.fgRatio} />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
