import { Download, Image as ImageIcon, Loader2, Sparkles } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { WebGpuModnetEngine } from "../../../../crates/tensa-zoo-rt/web/index";
import { ImageSourcePanel } from "../../components/ImageSourcePanel";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import {
  canvasToPngDownload,
  drawFileToCanvas,
  readCanvasRgba,
  useWebcamLoop,
} from "../../lib/canvas";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import { formatCapabilitiesTier, loadWasmModule } from "../../lib/useWasmEngine";
import type { PluginWorkspaceProps } from "../types";

interface WasmModnetHandle {
  predict_rgba(rgba: Uint8Array, width: number, height: number): Float32Array;
  free(): void;
}

interface WasmModnetModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmModnet: {
    new (mnetBytes: Uint8Array): WasmModnetHandle;
    capabilities_json(): string;
  };
}

type BackdropMode = "transparent" | "alpha" | "studio-dark" | "studio-coral" | "blur";

const RESOLUTIONS = [192, 256, 320] as const;

export function ModnetWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading 58 KB WASM + 6.25 MiB INT8 weights...");
  const [resolution, setResolution] = useState<(typeof RESOLUTIONS)[number]>(256);
  const [backdrop, setBackdrop] = useState<BackdropMode>("transparent");
  const [isBusy, setIsBusy] = useState(false);
  const [metrics, setMetrics] = useState({
    res: "256×256",
    latency: "—",
    fps: "—",
    fgRatio: "—",
    loadMs: "—",
  });

  const engineRef = useRef<WasmModnetHandle | null>(null);
  const webgpuRef = useRef<WebGpuModnetEngine | null>(null);
  const inFlightRef = useRef(false);
  const srcCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const outCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastAlphaRef = useRef<{
    rgba: Uint8ClampedArray;
    alpha: Float32Array;
    w: number;
    h: number;
  } | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/modnet_i8.mnet", {
          label: "MODNet INT8",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        // Tier 1: Lean WebGPU Compute backend (~60 FPS)
        const gpu = await WebGpuModnetEngine.create(bytes);
        if (cancelled) {
          gpu?.dispose();
          return;
        }
        if (gpu) {
          webgpuRef.current = gpu;
          const loadMs = performance.now() - t0;
          setMetrics((m) => ({ ...m, loadMs: `${loadMs.toFixed(0)} ms` }));
          setStatus("ready");
          setStatusMsg("Ready · 6.25 MiB INT8 .mnet · WebGPU Compute (6 WGSL kernels)");
          return;
        }

        // Tier 2/3: WASM Relaxed-SIMD (Winograd + 4x8 Packed FMA) -> Baseline SIMD128
        const mod = await loadWasmModule<WasmModnetModule>(
          "modnet_core.js",
          "modnet_core_bg.wasm",
          "modnet_core_relaxed_bg.wasm",
        );
        if (cancelled) return;
        const handle = new mod.WasmModnet(bytes);
        engineRef.current = handle;
        const { backendLabel: tierLabel } = formatCapabilitiesTier(
          mod.WasmModnet.capabilities_json(),
          {
            relaxed: "WASM Relaxed-SIMD (Winograd + 4×8 FMA)",
            simd: "WASM SIMD128 (Winograd + 4×8)",
            scalar: "WASM Scalar",
          },
        );
        const loadMs = performance.now() - t0;
        setMetrics((m) => ({ ...m, loadMs: `${loadMs.toFixed(0)} ms` }));
        setStatus("ready");
        setStatusMsg(`Ready · 6.25 MiB INT8 .mnet · ${tierLabel}`);
      } catch (err) {
        if (!cancelled) {
          setStatus("error");
          setStatusMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
      webgpuRef.current?.dispose();
      webgpuRef.current = null;
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, []);

  const compositeOutput = useCallback(
    (rgba: Uint8ClampedArray, alpha: Float32Array, w: number, h: number, mode: BackdropMode) => {
      const outCanvas = outCanvasRef.current;
      if (!outCanvas) return;
      outCanvas.width = w;
      outCanvas.height = h;
      const ctx = outCanvas.getContext("2d");
      if (!ctx) return;

      if (mode === "blur" && srcCanvasRef.current) {
        ctx.save();
        ctx.filter = "blur(10px)";
        ctx.drawImage(srcCanvasRef.current, 0, 0, w, h);
        ctx.restore();
        const bgData = ctx.getImageData(0, 0, w, h).data;
        const comp = ctx.createImageData(w, h);
        for (let i = 0; i < w * h; i++) {
          const a = Math.max(0, Math.min(1, alpha[i] ?? 0));
          const p = i * 4;
          comp.data[p] = Math.round((rgba[p] ?? 0) * a + (bgData[p] ?? 0) * (1 - a));
          comp.data[p + 1] = Math.round((rgba[p + 1] ?? 0) * a + (bgData[p + 1] ?? 0) * (1 - a));
          comp.data[p + 2] = Math.round((rgba[p + 2] ?? 0) * a + (bgData[p + 2] ?? 0) * (1 - a));
          comp.data[p + 3] = 255;
        }
        ctx.putImageData(comp, 0, 0);
        return;
      }

      const img = ctx.createImageData(w, h);
      const d = img.data;
      for (let i = 0; i < w * h; i++) {
        const a = Math.max(0, Math.min(1, alpha[i] ?? 0));
        const p = i * 4;
        if (mode === "alpha") {
          const v = Math.round(a * 255);
          d[p] = v;
          d[p + 1] = v;
          d[p + 2] = v;
          d[p + 3] = 255;
        } else if (mode === "transparent") {
          d[p] = rgba[p] ?? 0;
          d[p + 1] = rgba[p + 1] ?? 0;
          d[p + 2] = rgba[p + 2] ?? 0;
          d[p + 3] = Math.round(a * 255);
        } else {
          const bgR = mode === "studio-dark" ? 18 : 217;
          const bgG = mode === "studio-dark" ? 20 : 119;
          const bgB = mode === "studio-dark" ? 26 : 87;
          d[p] = Math.round((rgba[p] ?? 0) * a + bgR * (1 - a));
          d[p + 1] = Math.round((rgba[p + 1] ?? 0) * a + bgG * (1 - a));
          d[p + 2] = Math.round((rgba[p + 2] ?? 0) * a + bgB * (1 - a));
          d[p + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    },
    [],
  );

  useEffect(() => {
    const cached = lastAlphaRef.current;
    if (cached) {
      compositeOutput(cached.rgba, cached.alpha, cached.w, cached.h, backdrop);
    }
  }, [backdrop, compositeOutput]);

  const runOnSourceCanvas = useCallback(
    (w: number, h: number) => {
      const gpu = webgpuRef.current;
      const eng = engineRef.current;
      if ((!gpu && !eng) || inFlightRef.current) return;
      const frame = readCanvasRgba(srcCanvasRef.current, w, h);
      if (!frame) return;
      const t0 = performance.now();

      const finish = (alpha: Float32Array) => {
        const dt = performance.now() - t0;
        let fg = 0;
        for (let i = 0; i < alpha.length; i++) {
          if ((alpha[i] ?? 0) > 0.5) fg++;
        }
        lastAlphaRef.current = { rgba: frame.clamped, alpha, w, h };
        compositeOutput(frame.clamped, alpha, w, h, backdrop);
        setMetrics((m) => ({
          ...m,
          res: `${w}×${h}`,
          latency: `${dt.toFixed(0)} ms`,
          fps: dt > 0 ? `${(1000 / dt).toFixed(1)} FPS` : "—",
          fgRatio: `${Math.round((fg / alpha.length) * 100)}%`,
        }));
      };

      if (gpu) {
        inFlightRef.current = true;
        void gpu
          .predictRgba(frame.rgba, w, h)
          .then(finish)
          .finally(() => {
            inFlightRef.current = false;
          });
        return;
      }
      if (eng) {
        finish(eng.predict_rgba(frame.rgba, w, h));
      }
    },
    [backdrop, compositeOutput],
  );

  const runSyntheticDemo = useCallback(() => {
    const src = srcCanvasRef.current;
    if (!src) return;
    const w = resolution;
    const h = resolution;
    src.width = w;
    src.height = h;
    const ctx = src.getContext("2d");
    if (!ctx) return;
    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, "#dbeafe");
    grad.addColorStop(1, "#f1f5f9");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Draw a stylized studio portrait silhouette for instant zero-upload demo
    ctx.fillStyle = "#1e3a5f";
    ctx.beginPath();
    ctx.ellipse(w * 0.5, h * 0.88, w * 0.34, h * 0.32, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#d9a78b";
    ctx.fillRect(w * 0.44, h * 0.46, w * 0.12, h * 0.16);
    ctx.beginPath();
    ctx.arc(w * 0.5, h * 0.36, w * 0.17, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#2b2522";
    ctx.beginPath();
    ctx.arc(w * 0.5, h * 0.33, w * 0.175, Math.PI, Math.PI * 2);
    ctx.fill();

    setIsBusy(true);
    setTimeout(() => {
      runOnSourceCanvas(w, h);
      setIsBusy(false);
    }, 10);
  }, [resolution, runOnSourceCanvas]);

  const {
    isCamOn,
    videoRef,
    toggle: toggleWebcam,
    stop: stopWebcam,
  } = useWebcamLoop({
    facingMode: "user",
    onFrame: (video) => {
      const src = srcCanvasRef.current;
      if (!src) return;
      const w = resolution;
      const h = resolution;
      src.width = w;
      src.height = h;
      const ctx = src.getContext("2d");
      if (ctx) {
        const side = Math.min(video.videoWidth, video.videoHeight);
        const sx = (video.videoWidth - side) / 2;
        const sy = (video.videoHeight - side) / 2;
        ctx.drawImage(video, sx, sy, side, side, 0, 0, w, h);
        runOnSourceCanvas(w, h);
      }
    },
  });

  const handleUpload = useCallback(
    (file: File) => {
      stopWebcam();
      const src = srcCanvasRef.current;
      if (!src) return;
      void drawFileToCanvas(file, src, { maxDim: resolution, multipleOf: 32, minDim: 64 }).then(
        ({ width, height }) => {
          setIsBusy(true);
          setTimeout(() => {
            runOnSourceCanvas(width, height);
            setIsBusy(false);
          }, 10);
        },
      );
    },
    [resolution, runOnSourceCanvas, stopWebcam],
  );

  const downloadPng = useCallback(() => {
    canvasToPngDownload(outCanvasRef.current, "modnet-cutout.png");
  }, []);

  return (
    <div className="space-y-5">
      <video ref={videoRef} className="hidden" playsInline muted />

      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <ImageIcon className="h-5 w-5 text-metal-brand" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({ en: "MODNet · Local Browser Portrait Matting", zh: "MODNet · 浏览器纯本地实时人像抠图" })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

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
                {r}px
              </button>
            ))}
          </div>
        </div>

        <ImageSourcePanel
          onFile={handleUpload}
          disabled={status !== "ready"}
          uploadLabel={t({ en: "Upload Portrait Photo", zh: "上传人像照片" })}
          dropHint={t({ en: "Drop portrait image", zh: "松手抠图" })}
          webcam={{
            isOn: isCamOn,
            onToggle: () => void toggleWebcam(),
            startLabel: t({ en: "Live Webcam Matting", zh: "开启摄像头实时抠图" }),
            stopLabel: t({ en: "Stop Webcam", zh: "关闭摄像头" }),
          }}
          presets={[
            {
              id: "synthetic",
              label: t({ en: "Run Synthetic Portrait", zh: "运行合成测试图" }),
              icon: <Sparkles className="h-3.5 w-3.5 text-accent" />,
              disabled: isBusy,
              onSelect: runSyntheticDemo,
            },
          ]}
          extraActions={
            <button
              type="button"
              onClick={downloadPng}
              className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
            >
              <Download className="h-3.5 w-3.5" />
              PNG
            </button>
          }
        />

        {/* Backdrop selector */}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-xs text-ink-faint">{t({ en: "Output Backdrop:", zh: "输出背景：" })}</span>
          {(
            [
              ["transparent", { en: "Transparent PNG", zh: "透明抠图" }],
              ["blur", { en: "Bokeh Blur", zh: "背景虚化" }],
              ["studio-dark", { en: "Studio Dark", zh: "深色影棚" }],
              ["studio-coral", { en: "Tensa Coral", zh: "暖橘背景" }],
              ["alpha", { en: "Alpha Matte", zh: "Alpha 蒙版" }],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setBackdrop(id)}
              className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                backdrop === id
                  ? "border-emerald-brand bg-emerald-brand/15 text-emerald-brand"
                  : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
              }`}
            >
              {t(label)}
            </button>
          ))}
        </div>
      </div>

      {/* Side-by-side input / matted output */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({ en: "Source Input", zh: "原始输入" })}
          </div>
          <div className="flex min-h-[256px] items-center justify-center rounded-xl border border-hairline bg-surface-soft/50 p-2">
            <canvas ref={srcCanvasRef} className="max-h-[320px] max-w-full rounded-lg" />
          </div>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "MODNet Alpha Cutout (Pure WASM)", zh: "MODNet 抠图结果（纯 WASM）" })}
            </span>
            {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
          </div>
          <div
            className="flex min-h-[256px] items-center justify-center rounded-xl border border-hairline p-2"
            style={{
              backgroundImage:
                "repeating-conic-gradient(rgba(134,134,139,0.16) 0% 25%, transparent 0% 50%)",
              backgroundSize: "16px 16px",
            }}
          >
            <canvas ref={outCanvasRef} className="max-h-[320px] max-w-full rounded-lg" />
          </div>
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Resolution", zh: "分辨率" })} value={metrics.res} />
        <TelemetryChip label={t({ en: "Inference", zh: "单帧耗时" })} value={metrics.latency} accent="accent" />
        <TelemetryChip label={t({ en: "Throughput", zh: "帧率" })} value={metrics.fps} accent="emerald" />
        <TelemetryChip label={t({ en: "Foreground", zh: "前景占比" })} value={metrics.fgRatio} accent="metal" />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
