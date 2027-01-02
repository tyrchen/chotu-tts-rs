import { Camera, CameraOff, Loader2, Scan, Sparkles, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmYoloxHandle {
  detect_rgba(
    rgba: Uint8Array,
    width: number,
    height: number,
    confThresh: number,
    nmsThresh: number,
  ): Float32Array;
  free(): void;
}

interface WasmYoloxModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmYoloxNano: {
    new (yoloxBytes: Uint8Array): WasmYoloxHandle;
    capabilities_json(): string;
    class_name(classId: number): string;
  };
}

interface BoxDetection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
  label: string;
  color: string;
}

const PALETTE = [
  "#e05d44",
  "#2f9e44",
  "#228be6",
  "#f59f00",
  "#ae3ec9",
  "#0ca678",
  "#f76707",
  "#4263eb",
  "#d6336c",
  "#1098ad",
];

function colorForClass(classId: number): string {
  return PALETTE[classId % PALETTE.length] ?? "#e05d44";
}

export function YoloxNanoWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading WASM + 0.90 MiB INT8 YOLOX-Nano weights...");
  const [confThresh, setConfThresh] = useState(0.25);
  const [nmsThresh, setNmsThresh] = useState(0.45);
  const [isCamOn, setIsCamOn] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [detections, setDetections] = useState<BoxDetection[]>([]);
  const [metrics, setMetrics] = useState({
    count: "0",
    latency: "—",
    fps: "—",
    res: "416×416",
    loadMs: "—",
  });

  const engineRef = useRef<WasmYoloxHandle | null>(null);
  const classNameRef = useRef<(id: number) => string>((id) => `class_${id}`);
  const srcCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastFrameRef = useRef<{ rgba: Uint8Array; w: number; h: number } | null>(null);
  const thresholdsRef = useRef({ conf: confThresh, nms: nmsThresh });

  useEffect(() => {
    thresholdsRef.current = { conf: confThresh, nms: nmsThresh };
  }, [confThresh, nmsThresh]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/yolox_nano_i8.yolox", {
          label: "YOLOX-Nano INT8",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const jsUrl = new URL("./vendor/yolox_nano_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/yolox_nano_core_bg.wasm", window.location.href).href,
          new URL("./vendor/yolox_nano_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmYoloxModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;

        const handle = new mod.WasmYoloxNano(bytes);
        engineRef.current = handle;
        classNameRef.current = (id) => mod.WasmYoloxNano.class_name(id);
        const caps = JSON.parse(mod.WasmYoloxNano.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD FMA"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        const loadMs = performance.now() - t0;
        setMetrics((m) => ({ ...m, loadMs: `${loadMs.toFixed(0)} ms` }));
        setStatus("ready");
        setStatusMsg(`Ready · 0.90 MiB INT8 .yolox · ${tierLabel}`);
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

  const drawOverlay = useCallback((w: number, h: number, boxes: BoxDetection[]) => {
    const src = srcCanvasRef.current;
    const out = overlayCanvasRef.current;
    if (!src || !out) return;
    out.width = w;
    out.height = h;
    const ctx = out.getContext("2d");
    if (!ctx) return;

    ctx.drawImage(src, 0, 0, w, h);

    const fontSize = Math.max(12, Math.round(Math.min(w, h) * 0.032));
    ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textBaseline = "top";

    for (const d of boxes) {
      const bw = Math.max(1, d.x2 - d.x1);
      const bh = Math.max(1, d.y2 - d.y1);
      ctx.strokeStyle = d.color;
      ctx.lineWidth = Math.max(2, Math.round(Math.min(w, h) * 0.005));
      ctx.strokeRect(d.x1, d.y1, bw, bh);

      const tag = `${d.label} ${(d.score * 100).toFixed(0)}%`;
      const padX = 5;
      const padY = 3;
      const textW = ctx.measureText(tag).width;
      const pillW = textW + padX * 2;
      const pillH = fontSize + padY * 2;
      const pillY = d.y1 >= pillH ? d.y1 - pillH : d.y1;

      ctx.fillStyle = d.color;
      ctx.fillRect(d.x1, pillY, pillW, pillH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, d.x1 + padX, pillY + padY);
    }
  }, []);

  const runDetection = useCallback(
    (rgba: Uint8Array, w: number, h: number, conf: number, nms: number) => {
      const eng = engineRef.current;
      if (!eng) return;
      const t0 = performance.now();
      const flat = eng.detect_rgba(rgba, w, h, conf, nms);
      const dt = performance.now() - t0;

      const parsed: BoxDetection[] = [];
      for (let i = 0; i + 5 < flat.length; i += 6) {
        const classId = Math.round(flat[i + 5] ?? 0);
        parsed.push({
          x1: flat[i] ?? 0,
          y1: flat[i + 1] ?? 0,
          x2: flat[i + 2] ?? 0,
          y2: flat[i + 3] ?? 0,
          score: flat[i + 4] ?? 0,
          classId,
          label: classNameRef.current(classId),
          color: colorForClass(classId),
        });
      }

      drawOverlay(w, h, parsed);
      setDetections(parsed);
      setMetrics((m) => ({
        ...m,
        count: String(parsed.length),
        res: `${w}×${h}`,
        latency: `${dt.toFixed(0)} ms`,
        fps: dt > 0 ? `${(1000 / dt).toFixed(1)} FPS` : "—",
      }));
    },
    [drawOverlay],
  );

  // Re-run detection interactively when sliders adjust on a static image
  useEffect(() => {
    if (isCamOn || status !== "ready") return;
    const frame = lastFrameRef.current;
    if (!frame) return;
    runDetection(frame.rgba, frame.w, frame.h, confThresh, nmsThresh);
  }, [confThresh, nmsThresh, isCamOn, status, runDetection]);

  const captureAndRun = useCallback(
    (w: number, h: number) => {
      const src = srcCanvasRef.current;
      if (!src) return;
      const ctx = src.getContext("2d");
      if (!ctx) return;
      const imgData = ctx.getImageData(0, 0, w, h);
      const rgba = new Uint8Array(
        imgData.data.buffer,
        imgData.data.byteOffset,
        imgData.data.byteLength,
      );
      lastFrameRef.current = { rgba, w, h };
      const { conf, nms } = thresholdsRef.current;
      runDetection(rgba, w, h, conf, nms);
    },
    [runDetection],
  );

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

  const runSyntheticScene = useCallback(() => {
    stopWebcam();
    const src = srcCanvasRef.current;
    if (!src) return;
    const w = 640;
    const h = 416;
    src.width = w;
    src.height = h;
    const ctx = src.getContext("2d");
    if (!ctx) return;

    // Stylized urban street scene for instant zero-upload testing
    const sky = ctx.createLinearGradient(0, 0, 0, h * 0.58);
    sky.addColorStop(0, "#7dd3fc");
    sky.addColorStop(1, "#e0f2fe");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h * 0.58);

    // Distant skyline
    ctx.fillStyle = "#94a3b8";
    ctx.fillRect(20, 110, 75, 132);
    ctx.fillRect(110, 82, 90, 160);
    ctx.fillRect(460, 95, 120, 147);

    // Asphalt road
    ctx.fillStyle = "#475569";
    ctx.fillRect(0, h * 0.58, w, h * 0.42);
    ctx.fillStyle = "#facc15";
    for (let x = 20; x < w; x += 90) {
      ctx.fillRect(x, h * 0.8, 48, 8);
    }

    // Stylized car silhouette
    ctx.fillStyle = "#dc2626";
    ctx.beginPath();
    ctx.roundRect(230, 232, 220, 72, 14);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(270, 234);
    ctx.lineTo(304, 186);
    ctx.lineTo(396, 186);
    ctx.lineTo(426, 234);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#bae6fd";
    ctx.fillRect(306, 196, 40, 32);
    ctx.fillRect(354, 196, 42, 32);
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(282, 304, 24, 0, Math.PI * 2);
    ctx.arc(402, 304, 24, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.arc(282, 304, 11, 0, Math.PI * 2);
    ctx.arc(402, 304, 11, 0, Math.PI * 2);
    ctx.fill();

    // Stylized pedestrian silhouette
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(114, 260, 14, 66);
    ctx.fillRect(132, 260, 14, 66);
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.roundRect(108, 192, 44, 72, 10);
    ctx.fill();
    ctx.fillStyle = "#e2a888";
    ctx.beginPath();
    ctx.arc(130, 170, 18, 0, Math.PI * 2);
    ctx.fill();

    setIsBusy(true);
    setTimeout(() => {
      captureAndRun(w, h);
      setIsBusy(false);
    }, 10);
  }, [captureAndRun, stopWebcam]);

  const toggleWebcam = useCallback(async () => {
    if (isCamOn) {
      stopWebcam();
      return;
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "environment" },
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
        const w = video.videoWidth || 640;
        const h = video.videoHeight || 480;
        src.width = w;
        src.height = h;
        const ctx = src.getContext("2d");
        if (ctx) {
          ctx.drawImage(video, 0, 0, w, h);
          captureAndRun(w, h);
        }
      }
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
  }, [captureAndRun, isCamOn, stopWebcam]);

  const handleUpload = useCallback(
    (file: File) => {
      stopWebcam();
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const src = srcCanvasRef.current;
        if (!src) return;
        const maxSide = 832;
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        const w = Math.max(32, Math.round(img.width * scale));
        const h = Math.max(32, Math.round(img.height * scale));
        src.width = w;
        src.height = h;
        const ctx = src.getContext("2d");
        ctx?.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        setIsBusy(true);
        setTimeout(() => {
          captureAndRun(w, h);
          setIsBusy(false);
        }, 10);
      };
      img.src = url;
    },
    [captureAndRun, stopWebcam],
  );

  return (
    <div className="space-y-5">
      <video ref={videoRef} className="hidden" playsInline muted />
      <canvas ref={srcCanvasRef} className="hidden" />

      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Scan className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "YOLOX-Nano · Local 80-Class COCO Object Detection",
                  zh: "YOLOX-Nano · 浏览器纯本地 80 类 COCO 目标检测",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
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
              : t({ en: "Live Webcam Detection", zh: "开启摄像头实时检测" })}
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
            disabled={status !== "ready" || isBusy}
            onClick={runSyntheticScene}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-accent" />
            {t({ en: "Run Synthetic Scene", zh: "运行合成场景测试" })}
          </button>
        </div>

        {/* Confidence & NMS sliders */}
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <label className="flex flex-col gap-1.5 text-xs text-ink-muted">
            <div className="flex items-center justify-between">
              <span>{t({ en: "Confidence Threshold", zh: "置信度阈值" })}</span>
              <span className="font-mono font-semibold text-ink">{confThresh.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.9}
              step={0.05}
              value={confThresh}
              onChange={(e) => setConfThresh(Number(e.target.value))}
              className="accent-accent"
            />
          </label>

          <label className="flex flex-col gap-1.5 text-xs text-ink-muted">
            <div className="flex items-center justify-between">
              <span>{t({ en: "NMS IoU Threshold", zh: "NMS 重叠阈值" })}</span>
              <span className="font-mono font-semibold text-ink">{nmsThresh.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={nmsThresh}
              onChange={(e) => setNmsThresh(Number(e.target.value))}
              className="accent-accent"
            />
          </label>
        </div>
      </div>

      {/* Detection Canvas + Box List */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-2xl border border-hairline bg-surface p-4 lg:col-span-2">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Bounding Box Overlay (416×416 Letterbox)", zh: "目标检测框叠加（416×416 自适应缩放）" })}
            </span>
            {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
          </div>
          <div className="flex min-h-[280px] items-center justify-center rounded-xl border border-hairline bg-surface-soft/50 p-2">
            <canvas ref={overlayCanvasRef} className="max-h-[420px] max-w-full rounded-lg" />
          </div>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({ en: "Detections", zh: "检测结果" })} ({detections.length})
          </div>
          {detections.length === 0 ? (
            <p className="py-10 text-center text-xs text-ink-faint">
              {t({
                en: "Upload a photo, enable webcam, or run the synthetic scene.",
                zh: "请上传照片、开启摄像头或运行合成场景测试。",
              })}
            </p>
          ) : (
            <ul className="max-h-[380px] space-y-2 overflow-y-auto pr-1">
              {detections.map((d, i) => (
                <li
                  key={`${d.classId}-${i}`}
                  className="flex items-center justify-between rounded-xl border border-hairline bg-surface-soft/70 px-3 py-2 text-xs"
                >
                  <div className="flex items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-full"
                      style={{ backgroundColor: d.color }}
                    />
                    <span className="font-medium text-ink">{d.label}</span>
                  </div>
                  <div className="text-right font-mono">
                    <div className="font-semibold text-accent">{(d.score * 100).toFixed(1)}%</div>
                    <div className="text-[10px] text-ink-faint">
                      [{Math.round(d.x1)}, {Math.round(d.y1)}, {Math.round(d.x2)},{" "}
                      {Math.round(d.y2)}]
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Objects", zh: "检出目标" })} value={metrics.count} accent="metal" />
        <TelemetryChip label={t({ en: "Inference", zh: "单帧耗时" })} value={metrics.latency} accent="accent" />
        <TelemetryChip label={t({ en: "Throughput", zh: "帧率" })} value={metrics.fps} accent="emerald" />
        <TelemetryChip label={t({ en: "Input Size", zh: "输入尺寸" })} value={metrics.res} />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
