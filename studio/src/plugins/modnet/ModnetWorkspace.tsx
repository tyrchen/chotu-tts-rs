import {
  Camera,
  CameraOff,
  Download,
  Image as ImageIcon,
  Loader2,
  Sparkles,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { WebGpuModnetEngine, selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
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
  const [isCamOn, setIsCamOn] = useState(false);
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
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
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
        const jsUrl = new URL("./vendor/modnet_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/modnet_core_bg.wasm", window.location.href).href,
          new URL("./vendor/modnet_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmModnetModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;
        const handle = new mod.WasmModnet(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmModnet.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (Winograd + 4×8 FMA)"
          : caps.simd128
            ? "WASM SIMD128 (Winograd + 4×8)"
            : "WASM Scalar";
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
      const src = srcCanvasRef.current;
      if ((!gpu && !eng) || !src || inFlightRef.current) return;
      const ctx = src.getContext("2d");
      if (!ctx) return;
      const imgData = ctx.getImageData(0, 0, w, h);
      const rgba = new Uint8Array(imgData.data.buffer, imgData.data.byteOffset, imgData.data.byteLength);
      const t0 = performance.now();

      const finish = (alpha: Float32Array) => {
        const dt = performance.now() - t0;
        let fg = 0;
        for (let i = 0; i < alpha.length; i++) {
          if ((alpha[i] ?? 0) > 0.5) fg++;
        }
        lastAlphaRef.current = { rgba: imgData.data, alpha, w, h };
        compositeOutput(imgData.data, alpha, w, h, backdrop);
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
          .predictRgba(rgba, w, h)
          .then(finish)
          .finally(() => {
            inFlightRef.current = false;
          });
        return;
      }
      if (eng) {
        finish(eng.predict_rgba(rgba, w, h));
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

  const stopWebcam = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    camStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    camStreamRef.current = null;
    setIsCamOn(false);
  }, []);

  useEffect(() => stopWebcam, [stopWebcam]);

  const toggleWebcam = useCallback(async () => {
    if (isCamOn) {
      stopWebcam();
      return;
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    camStreamRef.current = stream;
    const video = videoRef.current;
    if (!video) return;
    video.srcObject = stream;
    await video.play();
    setIsCamOn(true);

    const loop = () => {
      if (!camStreamRef.current) return;
      const src = srcCanvasRef.current;
      if (src && video.readyState >= 2) {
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
      }
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
  }, [isCamOn, resolution, runOnSourceCanvas, stopWebcam]);

  const handleUpload = useCallback(
    (file: File) => {
      stopWebcam();
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const src = srcCanvasRef.current;
        if (!src) return;
        const scale = resolution / Math.max(img.width, img.height);
        const w = Math.max(64, Math.round((img.width * scale) / 32) * 32);
        const h = Math.max(64, Math.round((img.height * scale) / 32) * 32);
        src.width = w;
        src.height = h;
        const ctx = src.getContext("2d");
        ctx?.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        setIsBusy(true);
        setTimeout(() => {
          runOnSourceCanvas(w, h);
          setIsBusy(false);
        }, 10);
      };
      img.src = url;
    },
    [resolution, runOnSourceCanvas, stopWebcam],
  );

  const downloadPng = useCallback(() => {
    const out = outCanvasRef.current;
    if (!out) return;
    const a = document.createElement("a");
    a.href = out.toDataURL("image/png");
    a.download = "modnet-cutout.png";
    a.click();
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

        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={status !== "ready"}
            onClick={() => void toggleWebcam()}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition disabled:opacity-50 ${
              isCamOn
                ? "bg-red-500/90 text-white hover:bg-red-500"
                : "bg-accent text-white hover:opacity-90"
            }`}
          >
            {status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : isCamOn ? (
              <CameraOff className="h-4 w-4" />
            ) : (
              <Camera className="h-4 w-4" />
            )}
            {isCamOn
              ? t({ en: "Stop Webcam", zh: "关闭摄像头" })
              : t({ en: "Live Webcam Matting", zh: "开启摄像头实时抠图" })}
          </button>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50">
            <Upload className="h-3.5 w-3.5 text-ink-muted" />
            {t({ en: "Upload Portrait Photo", zh: "上传人像照片" })}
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
            disabled={status !== "ready" || isBusy}
            onClick={runSyntheticDemo}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-accent" />
            {t({ en: "Run Synthetic Portrait", zh: "运行合成测试图" })}
          </button>

          <button
            type="button"
            onClick={downloadPng}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
          >
            <Download className="h-3.5 w-3.5" />
            PNG
          </button>
        </div>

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
