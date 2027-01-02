import {
  Download,
  ImageIcon,
  Loader2,
  MoveHorizontal,
  Sparkles,
  Type,
  Upload,
  User,
} from "lucide-react";
import { type PointerEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  WebGpuRealEsrganEngine,
  selectWasmVariant,
} from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmRealEsrganHandle {
  upscale_factor(): number;
  upscale_rgba(rgba: Uint8Array, width: number, height: number): Uint8Array;
  upscale_rgba_tiled(
    rgba: Uint8Array,
    width: number,
    height: number,
    tileSize: number,
    tilePad: number,
  ): Uint8Array;
  free(): void;
}

interface WasmRealEsrganModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmRealEsrgan: {
    new (esrBytes: Uint8Array): WasmRealEsrganHandle;
    capabilities_json(): string;
  };
}

type SampleKind = "pixel-art" | "portrait" | "text";
type BaselineMode = "bilinear" | "nearest";

const SAMPLES: readonly {
  id: SampleKind;
  size: number;
  label: { en: string; zh: string };
}[] = [
  { id: "pixel-art", size: 64, label: { en: "Pixel Scene (64×64)", zh: "像素场景 (64×64)" } },
  { id: "portrait", size: 96, label: { en: "Portrait (96×96)", zh: "人像特写 (96×96)" } },
  { id: "text", size: 128, label: { en: "Micro Text (128×128)", zh: "微缩文字 (128×128)" } },
];

/** Renders built-in low-resolution demo inputs cleanly on a canvas. */
function drawSampleScene(canvas: HTMLCanvasElement, kind: SampleKind): { w: number; h: number } {
  const size = SAMPLES.find((s) => s.id === kind)?.size ?? 64;
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return { w: size, h: size };

  if (kind === "pixel-art") {
    // Crisp 64x64 scenic sunset mountain & lighthouse scene
    const sky = ctx.createLinearGradient(0, 0, 0, size * 0.65);
    sky.addColorStop(0, "#1d3557");
    sky.addColorStop(0.55, "#e76f51");
    sky.addColorStop(1, "#f4a261");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, size, size);

    // Sun & reflection
    ctx.fillStyle = "#fff3b0";
    ctx.beginPath();
    ctx.arc(size * 0.68, size * 0.34, size * 0.14, 0, Math.PI * 2);
    ctx.fill();

    // Distant mountain range
    ctx.fillStyle = "#2b2d42";
    ctx.beginPath();
    ctx.moveTo(0, size * 0.64);
    ctx.lineTo(size * 0.22, size * 0.36);
    ctx.lineTo(size * 0.45, size * 0.58);
    ctx.lineTo(size * 0.72, size * 0.42);
    ctx.lineTo(size, size * 0.64);
    ctx.closePath();
    ctx.fill();

    // Water band
    const sea = ctx.createLinearGradient(0, size * 0.62, 0, size);
    sea.addColorStop(0, "#264653");
    sea.addColorStop(1, "#0f172a");
    ctx.fillStyle = sea;
    ctx.fillRect(0, size * 0.62, size, size * 0.38);

    // Shimmer lines on water
    ctx.fillStyle = "#ffd166";
    for (let i = 0; i < 6; i++) {
      const y = Math.round(size * (0.67 + i * 0.05));
      const w = Math.max(4, Math.round(size * (0.24 - i * 0.025)));
      ctx.fillRect(Math.round(size * 0.68 - w / 2), y, w, 1.5);
    }

    // Cliff + striped lighthouse
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(0, size * 0.56, size * 0.3, size * 0.44);
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(size * 0.12, size * 0.26, size * 0.1, size * 0.32);
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(size * 0.12, size * 0.33, size * 0.1, size * 0.06);
    ctx.fillRect(size * 0.12, size * 0.45, size * 0.1, size * 0.06);
    ctx.fillStyle = "#fde047";
    ctx.fillRect(size * 0.135, size * 0.21, size * 0.07, size * 0.05);
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.moveTo(size * 0.11, size * 0.21);
    ctx.lineTo(size * 0.17, size * 0.14);
    ctx.lineTo(size * 0.23, size * 0.21);
    ctx.closePath();
    ctx.fill();
    return { w: size, h: size };
  }

  if (kind === "portrait") {
    // 96x96 warm studio portrait with soft bokeh, glasses, hair highlights & collar
    const bg = ctx.createRadialGradient(size * 0.3, size * 0.25, 4, size * 0.5, size * 0.5, size * 0.8);
    bg.addColorStop(0, "#334155");
    bg.addColorStop(0.6, "#1e293b");
    bg.addColorStop(1, "#0f172a");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, size, size);

    // Bokeh circles
    ctx.fillStyle = "rgba(251, 191, 36, 0.22)";
    ctx.beginPath();
    ctx.arc(size * 0.2, size * 0.22, size * 0.12, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
    ctx.beginPath();
    ctx.arc(size * 0.82, size * 0.28, size * 0.14, 0, Math.PI * 2);
    ctx.fill();

    // Shoulders & jacket
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.ellipse(size * 0.5, size * 0.98, size * 0.36, size * 0.24, 0, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.moveTo(size * 0.4, size * 0.78);
    ctx.lineTo(size * 0.5, size * 0.92);
    ctx.lineTo(size * 0.6, size * 0.78);
    ctx.closePath();
    ctx.fill();

    // Neck
    ctx.fillStyle = "#d4956a";
    ctx.fillRect(size * 0.43, size * 0.66, size * 0.14, size * 0.15);

    // Hair back
    ctx.fillStyle = "#1c1917";
    ctx.beginPath();
    ctx.ellipse(size * 0.5, size * 0.42, size * 0.25, size * 0.28, 0, 0, Math.PI * 2);
    ctx.fill();

    // Face shading
    const face = ctx.createRadialGradient(
      size * 0.45,
      size * 0.42,
      size * 0.03,
      size * 0.5,
      size * 0.46,
      size * 0.22,
    );
    face.addColorStop(0, "#f5cba7");
    face.addColorStop(0.7, "#e0a57c");
    face.addColorStop(1, "#c28056");
    ctx.fillStyle = face;
    ctx.beginPath();
    ctx.ellipse(size * 0.5, size * 0.48, size * 0.19, size * 0.23, 0, 0, Math.PI * 2);
    ctx.fill();

    // Hair bangs
    ctx.fillStyle = "#1c1917";
    ctx.beginPath();
    ctx.ellipse(size * 0.5, size * 0.3, size * 0.22, size * 0.11, -0.08, Math.PI, Math.PI * 2);
    ctx.fill();

    // Eyes & glasses
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(size * 0.42, size * 0.47, 2.3, 0, Math.PI * 2);
    ctx.arc(size * 0.58, size * 0.47, 2.3, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(size * 0.35, size * 0.425, size * 0.13, size * 0.09);
    ctx.strokeRect(size * 0.52, size * 0.425, size * 0.13, size * 0.09);
    ctx.beginPath();
    ctx.moveTo(size * 0.48, size * 0.47);
    ctx.lineTo(size * 0.52, size * 0.47);
    ctx.stroke();

    // Smile
    ctx.strokeStyle = "#9a3412";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.56, size * 0.06, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();
    return { w: size, h: size };
  }

  // "text" (128x128): simulated low-res document / UI badge / diagonal chart
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, size, size);

  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, size, 24);
  ctx.fillStyle = "#38bdf8";
  ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("TENSA-ZOO 4X", 8, 15);

  ctx.fillStyle = "#1e293b";
  ctx.font = "700 14px system-ui, -apple-system, sans-serif";
  ctx.fillText("Real-ESRGAN", 8, 44);
  ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#475569";
  ctx.fillText("SRVGGNetCompact", 8, 58);
  ctx.fillText("Winograd F(2x2)", 8, 70);
  ctx.fillText("1.23 MiB · 46 dB", 8, 82);

  // Sharp color bars + diagonal line diagram
  const bars = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6", "#8b5cf6"];
  bars.forEach((c, idx) => {
    ctx.fillStyle = c;
    ctx.fillRect(8 + idx * 14, 92, 10, 26);
  });
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(84, 118);
  ctx.lineTo(120, 90);
  ctx.stroke();
  ctx.strokeStyle = "#e11d48";
  ctx.beginPath();
  ctx.arc(102, 104, 12, 0, Math.PI * 2);
  ctx.stroke();

  return { w: size, h: size };
}

export function RealEsrganWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading WASM + 1.23 MiB INT8 Real-ESRGAN General x4v3 weights...",
  );
  const [activeSample, setActiveSample] = useState<SampleKind>("pixel-art");
  const [baselineMode, setBaselineMode] = useState<BaselineMode>("bilinear");
  const [splitPct, setSplitPct] = useState(50);
  const [isBusy, setIsBusy] = useState(false);
  const [hasOutput, setHasOutput] = useState(false);
  const [activeBackend, setActiveBackend] = useState<
    "WebGPU" | "WASM Relaxed-SIMD" | "WASM SIMD128" | null
  >(null);
  const [metrics, setMetrics] = useState({
    latency: "—",
    dims: "64×64 → 256×256",
    scale: "4×",
    loadMs: "—",
    backend: "—",
  });

  const engineRef = useRef<WasmRealEsrganHandle | null>(null);
  const webgpuRef = useRef<WebGpuRealEsrganEngine | null>(null);
  const mountedRef = useRef(true);
  const lrCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const beforeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const afterCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const compareBoxRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const lastLrRef = useRef<{ w: number; h: number } | null>(null);
  const baselineModeRef = useRef<BaselineMode>(baselineMode);

  useEffect(() => {
    baselineModeRef.current = baselineMode;
  }, [baselineMode]);

  const renderBeforeCanvas = useCallback((mode: BaselineMode) => {
    const lr = lrCanvasRef.current;
    const before = beforeCanvasRef.current;
    const dims = lastLrRef.current;
    if (!lr || !before || !dims) return;
    before.width = dims.w * 4;
    before.height = dims.h * 4;
    const ctx = before.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = mode === "bilinear";
    ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, before.width, before.height);
    ctx.drawImage(lr, 0, 0, before.width, before.height);
  }, []);

  useEffect(() => {
    if (hasOutput) {
      renderBeforeCanvas(baselineMode);
    }
  }, [baselineMode, hasOutput, renderBeforeCanvas]);

  const runUpscaleFromLrCanvas = useCallback(
    async (w: number, h: number) => {
      const gpu = webgpuRef.current;
      const engine = engineRef.current;
      const lr = lrCanvasRef.current;
      const after = afterCanvasRef.current;
      if ((!gpu && !engine) || !lr || !after) return;

      const lrCtx = lr.getContext("2d");
      if (!lrCtx) return;
      const imgData = lrCtx.getImageData(0, 0, w, h);
      const rgba = new Uint8Array(
        imgData.data.buffer,
        imgData.data.byteOffset,
        imgData.data.byteLength,
      );

      const t0 = performance.now();
      let outRgba: Uint8Array;
      let scale: number;
      if (gpu) {
        outRgba = await gpu.upscaleRgba(rgba, w, h);
        scale = gpu.scale;
      } else if (engine) {
        outRgba = engine.upscale_rgba(rgba, w, h);
        scale = engine.upscale_factor();
      } else {
        return;
      }
      if (!mountedRef.current) return;
      const elapsedMs = performance.now() - t0;

      const ow = w * scale;
      const oh = h * scale;
      lastLrRef.current = { w, h };

      after.width = ow;
      after.height = oh;
      const afterCtx = after.getContext("2d");
      if (afterCtx) {
        const clamped = new Uint8ClampedArray(outRgba.length);
        clamped.set(outRgba);
        afterCtx.putImageData(new ImageData(clamped, ow, oh), 0, 0);
      }
      renderBeforeCanvas(baselineModeRef.current);
      setHasOutput(true);
      setMetrics((m) => ({
        ...m,
        latency: `${elapsedMs.toFixed(1)} ms`,
        dims: `${w}×${h} → ${ow}×${oh}`,
        scale: `${scale}×`,
      }));
    },
    [renderBeforeCanvas],
  );

  const runSample = useCallback(
    (kind: SampleKind) => {
      const lr = lrCanvasRef.current;
      if (!lr || (!webgpuRef.current && !engineRef.current)) return;
      setActiveSample(kind);
      const { w, h } = drawSampleScene(lr, kind);
      setIsBusy(true);
      setTimeout(() => {
        void runUpscaleFromLrCanvas(w, h).finally(() => {
          if (mountedRef.current) setIsBusy(false);
        });
      }, 12);
    },
    [runUpscaleFromLrCanvas],
  );

  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/realesrgan_general_x4v3_i8.esr", {
          label: "Real-ESRGAN x4v3 INT8",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        // Tier 1: Lean zero-dependency WebGPU Compute (34-layer single-submit SRVGGNetCompact)
        const gpu = await WebGpuRealEsrganEngine.create(bytes);
        if (cancelled) {
          gpu?.dispose();
          return;
        }
        if (gpu) {
          webgpuRef.current = gpu;
          const loadMs = performance.now() - t0;
          setActiveBackend("WebGPU");
          setMetrics((m) => ({
            ...m,
            loadMs: `${loadMs.toFixed(0)} ms`,
            backend: "WebGPU",
          }));
          setStatus("ready");
          setStatusMsg("Ready · 1.23 MiB INT8 .esr · WebGPU Compute (34-layer WGSL ping-pong)");
        } else {
          // Tier 2/3: WASM Relaxed-SIMD Winograd -> Baseline SIMD128
          const jsUrl = new URL("./vendor/realesrgan_core.js", window.location.href).href;
          const { target: wasmUrl } = selectWasmVariant(
            new URL("./vendor/realesrgan_core_bg.wasm", window.location.href).href,
            new URL("./vendor/realesrgan_core_relaxed_bg.wasm", window.location.href).href,
          );
          const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmRealEsrganModule;
          await mod.default({ module_or_path: wasmUrl });
          if (cancelled) return;

          const handle = new mod.WasmRealEsrgan(bytes);
          engineRef.current = handle;
          const caps = JSON.parse(mod.WasmRealEsrgan.capabilities_json()) as {
            simd128?: boolean;
            relaxedSimd?: boolean;
          };
          const badge: "WASM Relaxed-SIMD" | "WASM SIMD128" = caps.relaxedSimd
            ? "WASM Relaxed-SIMD"
            : "WASM SIMD128";
          const loadMs = performance.now() - t0;
          setActiveBackend(badge);
          setMetrics((m) => ({
            ...m,
            loadMs: `${loadMs.toFixed(0)} ms`,
            backend: badge,
          }));
          setStatus("ready");
          setStatusMsg(`Ready · 1.23 MiB INT8 .esr · Winograd F(2×2, 3×3) · ${badge}`);
        }

        // Auto-run default 64x64 pixel-art scene immediately
        const lr = lrCanvasRef.current;
        if (lr) {
          const { w, h } = drawSampleScene(lr, "pixel-art");
          setIsBusy(true);
          setTimeout(() => {
            if (!cancelled) {
              void runUpscaleFromLrCanvas(w, h).finally(() => {
                if (!cancelled) setIsBusy(false);
              });
            }
          }, 16);
        }
      } catch (err) {
        if (!cancelled) {
          setStatus("error");
          setStatusMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      mountedRef.current = false;
      cancelled = true;
      webgpuRef.current?.dispose();
      webgpuRef.current = null;
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, [runUpscaleFromLrCanvas]);

  const handleUpload = useCallback(
    (file: File) => {
      if (!webgpuRef.current && !engineRef.current) return;
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const lr = lrCanvasRef.current;
        if (!lr) {
          URL.revokeObjectURL(url);
          return;
        }
        // Cap input max side to 192px so browser 4x SR stays responsive (up to 768x768 output)
        const maxSide = 192;
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        const w = Math.max(8, Math.round(img.width * scale));
        const h = Math.max(8, Math.round(img.height * scale));
        lr.width = w;
        lr.height = h;
        const ctx = lr.getContext("2d");
        ctx?.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        setIsBusy(true);
        setTimeout(() => {
          void runUpscaleFromLrCanvas(w, h).finally(() => {
            if (mountedRef.current) setIsBusy(false);
          });
        }, 12);
      };
      img.src = url;
    },
    [runUpscaleFromLrCanvas],
  );

  const handleDownload = useCallback(() => {
    const after = afterCanvasRef.current;
    if (!after || !hasOutput) return;
    const link = document.createElement("a");
    link.download = `realesrgan_4x_${after.width}x${after.height}.png`;
    link.href = after.toDataURL("image/png");
    link.click();
  }, [hasOutput]);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const box = compareBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(0, Math.min(100, pct)));
  }, []);

  const handlePointerDown = useCallback(
    (e: PointerEvent<HTMLDivElement>) => {
      draggingRef.current = true;
      e.currentTarget.setPointerCapture(e.pointerId);
      updateSplitFromClientX(e.clientX);
    },
    [updateSplitFromClientX],
  );

  const handlePointerMove = useCallback(
    (e: PointerEvent<HTMLDivElement>) => {
      if (!draggingRef.current) return;
      updateSplitFromClientX(e.clientX);
    },
    [updateSplitFromClientX],
  );

  const handlePointerUp = useCallback(() => {
    draggingRef.current = false;
  }, []);

  return (
    <div className="space-y-5">
      <canvas ref={lrCanvasRef} className="hidden" />

      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-5 w-5 text-accent" />
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-semibold text-ink">
                  {t({
                    en: "Real-ESRGAN General x4v3 · Local 4× Super-Resolution",
                    zh: "Real-ESRGAN General x4v3 · 浏览器纯本地 4× 超分辨率",
                  })}
                </h2>
                {activeBackend && (
                  <span
                    className={`inline-flex items-center rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                      activeBackend === "WebGPU"
                        ? "bg-emerald-500/15 text-emerald-600 ring-1 ring-emerald-500/30 dark:text-emerald-400"
                        : activeBackend === "WASM Relaxed-SIMD"
                          ? "bg-accent/15 text-accent ring-1 ring-accent/30"
                          : "bg-surface-soft text-ink-muted ring-1 ring-hairline"
                    }`}
                  >
                    {activeBackend}
                  </span>
                )}
              </div>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          <button
            type="button"
            disabled={!hasOutput || isBusy}
            onClick={handleDownload}
            className="inline-flex items-center gap-2 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            {t({ en: "Download 4× PNG", zh: "下载 4× PNG" })}
          </button>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2">
          {SAMPLES.map((sample) => {
            const Icon =
              sample.id === "pixel-art" ? ImageIcon : sample.id === "portrait" ? User : Type;
            const active = activeSample === sample.id;
            return (
              <button
                key={sample.id}
                type="button"
                disabled={status !== "ready" || isBusy}
                onClick={() => runSample(sample.id)}
                className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-medium transition disabled:opacity-50 ${
                  active
                    ? "bg-accent text-white"
                    : "border border-hairline bg-surface-soft text-ink hover:border-accent"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {t(sample.label)}
              </button>
            );
          })}

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent">
            <Upload className="h-3.5 w-3.5" />
            {t({ en: "Upload Image", zh: "上传图片" })}
            <input
              type="file"
              accept="image/*"
              disabled={status !== "ready" || isBusy}
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleUpload(file);
                e.target.value = "";
              }}
            />
          </label>

          <div className="ml-auto flex items-center gap-1.5 text-xs text-ink-muted">
            <span>{t({ en: "Left baseline:", zh: "左侧对比基准：" })}</span>
            <button
              type="button"
              onClick={() => setBaselineMode("bilinear")}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                baselineMode === "bilinear"
                  ? "bg-ink text-surface"
                  : "border border-hairline bg-surface-soft text-ink-muted hover:text-ink"
              }`}
            >
              {t({ en: "Bilinear", zh: "双线性插值" })}
            </button>
            <button
              type="button"
              onClick={() => setBaselineMode("nearest")}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                baselineMode === "nearest"
                  ? "bg-ink text-surface"
                  : "border border-hairline bg-surface-soft text-ink-muted hover:text-ink"
              }`}
            >
              {t({ en: "Nearest", zh: "最近邻像素" })}
            </button>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-5">
          <TelemetryChip
            label={t({ en: "Upscale Latency", zh: "超分耗时" })}
            value={metrics.latency}
            accent="accent"
          />
          <TelemetryChip
            label={t({ en: "Resolution", zh: "分辨率变化" })}
            value={metrics.dims}
            accent="emerald"
          />
          <TelemetryChip label={t({ en: "Scale", zh: "倍率" })} value={metrics.scale} />
          <TelemetryChip
            label={t({ en: "Active Backend", zh: "推理后端" })}
            value={metrics.backend}
            accent="metal"
          />
          <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
        </div>
      </div>

      {/* Interactive Split-Curtain 4x Comparison Stage */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-medium text-ink">
            <MoveHorizontal className="h-4 w-4 text-accent" />
            {t({
              en: "Drag curtain to compare Before (LR baseline) vs After (Real-ESRGAN 4× SR)",
              zh: "拖动对比幕帘：左侧原图低清放大 vs 右侧 Real-ESRGAN 4× 超分",
            })}
          </div>
          <span className="font-mono text-xs text-ink-faint">{Math.round(splitPct)}%</span>
        </div>

        <div
          ref={compareBoxRef}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="relative mx-auto aspect-square w-full max-w-[540px] cursor-ew-resize select-none overflow-hidden rounded-xl border border-hairline bg-slate-950 touch-none"
        >
          {/* After (Real-ESRGAN 4x SR) — full background layer */}
          <canvas
            ref={afterCanvasRef}
            className="block h-full w-full object-contain"
          />

          {/* Before (LR scaled 4x via bilinear or nearest) — clipped left curtain */}
          <div
            className="pointer-events-none absolute inset-0 overflow-hidden"
            style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
          >
            <canvas
              ref={beforeCanvasRef}
              className="block h-full w-full object-contain"
            />
          </div>

          {/* Vertical divider + draggable handle */}
          <div
            className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white/90 shadow-[0_0_8px_rgba(0,0,0,0.65)]"
            style={{ left: `${splitPct}%` }}
          >
            <div className="absolute top-1/2 left-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-slate-900/90 text-white shadow-lg">
              <MoveHorizontal className="h-4 w-4" />
            </div>
          </div>

          {/* Corner labels */}
          <div className="pointer-events-none absolute top-3 left-3 rounded-lg bg-slate-950/80 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-sm">
            {baselineMode === "bilinear"
              ? t({ en: "Before · Bilinear 4×", zh: "放大前 · 双线性 4×" })
              : t({ en: "Before · Nearest 4×", zh: "放大前 · 最近邻 4×" })}
          </div>
          <div className="pointer-events-none absolute top-3 right-3 rounded-lg bg-accent/90 px-2.5 py-1 text-[11px] font-semibold text-white backdrop-blur-sm">
            {t({ en: "After · Real-ESRGAN 4×", zh: "超分后 · Real-ESRGAN 4×" })}
          </div>

          {(status === "loading" || isBusy) && (
            <div className="absolute inset-0 flex items-center justify-center bg-slate-950/60 backdrop-blur-[2px]">
              <div className="inline-flex items-center gap-2 rounded-xl bg-slate-900/95 px-4 py-2.5 text-xs font-medium text-white shadow-lg">
                <Loader2 className="h-4 w-4 animate-spin text-accent" />
                {status === "loading"
                  ? t({ en: "Loading model...", zh: "正在加载权重..." })
                  : t({ en: "Running 34-layer Winograd 4× SR...", zh: "正在执行 34 层 Winograd 4× 超分..." })}
              </div>
            </div>
          )}
        </div>

        <div className="mx-auto mt-3 flex max-w-[540px] items-center gap-3">
          <span className="text-[11px] text-ink-faint">
            {t({ en: "Before", zh: "原图" })}
          </span>
          <input
            type="range"
            min={0}
            max={100}
            value={splitPct}
            onChange={(e) => setSplitPct(Number(e.target.value))}
            aria-label="Comparison split position"
            className="h-1.5 flex-1 cursor-pointer accent-accent"
          />
          <span className="text-[11px] text-ink-faint">
            {t({ en: "4× SR", zh: "4× 超分" })}
          </span>
        </div>
      </div>
    </div>
  );
}
