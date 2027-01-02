import {
  Camera,
  CameraOff,
  Eye,
  EyeOff,
  Loader2,
  ScanFace,
  ShieldCheck,
  ShieldOff,
  Sparkles,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmYuNetHandle {
  detect_rgba(
    rgba: Uint8Array,
    w: number,
    h: number,
    scoreThresh: number,
    nmsThresh: number,
  ): string;
  free(): void;
}

interface WasmYuNetModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmYuNet: {
    new (bytes: Uint8Array): WasmYuNetHandle;
    capabilities_json(): string;
  };
}

interface FaceBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  landmarks: [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ];
}

const LANDMARK_META = [
  { key: "right_eye", color: "#38bdf8", label: { en: "Right Eye", zh: "右眼" } },
  { key: "left_eye", color: "#3b82f6", label: { en: "Left Eye", zh: "左眼" } },
  { key: "nose", color: "#f59e0b", label: { en: "Nose", zh: "鼻尖" } },
  { key: "right_mouth", color: "#f43f5e", label: { en: "Right Mouth", zh: "右嘴角" } },
  { key: "left_mouth", color: "#ec4899", label: { en: "Left Mouth", zh: "左嘴角" } },
] as const;

export function YuNetWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading WASM + 107 KiB FP16 YuNet weights...");
  const [scoreThresh, setScoreThresh] = useState(0.6);
  const [nmsThresh, setNmsThresh] = useState(0.3);
  const [privacyBlur, setPrivacyBlur] = useState(false);
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [isCamOn, setIsCamOn] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [faces, setFaces] = useState<FaceBox[]>([]);
  const [metrics, setMetrics] = useState({
    count: "0",
    latency: "—",
    fps: "—",
    res: "320×320",
    loadMs: "—",
  });

  const engineRef = useRef<WasmYuNetHandle | null>(null);
  const srcCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const blurCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastFrameRef = useRef<{ rgba: Uint8Array; w: number; h: number } | null>(null);
  const lastFacesRef = useRef<FaceBox[]>([]);
  const paramsRef = useRef({
    score: scoreThresh,
    nms: nmsThresh,
    blur: privacyBlur,
    landmarks: showLandmarks,
  });

  useEffect(() => {
    paramsRef.current = {
      score: scoreThresh,
      nms: nmsThresh,
      blur: privacyBlur,
      landmarks: showLandmarks,
    };
  }, [scoreThresh, nmsThresh, privacyBlur, showLandmarks]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/yunet_2023mar_fp16.ynet", {
          label: "YuNet FP16",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const jsUrl = new URL("./vendor/yunet_core.js", window.location.href).href;
        const wasmUrl = new URL("./vendor/yunet_core_bg.wasm", window.location.href).href;
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmYuNetModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;

        const handle = new mod.WasmYuNet(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmYuNet.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        const loadMs = performance.now() - t0;
        setMetrics((m) => ({ ...m, loadMs: `${loadMs.toFixed(0)} ms` }));
        setStatus("ready");
        setStatusMsg(`Ready · 107 KiB FP16 .ynet · ${tierLabel}`);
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

  const drawOverlay = useCallback(
    (w: number, h: number, detected: FaceBox[], blurEnabled: boolean, landmarksEnabled: boolean) => {
      const src = srcCanvasRef.current;
      const out = overlayCanvasRef.current;
      if (!src || !out) return;
      out.width = w;
      out.height = h;
      const ctx = out.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(src, 0, 0, w, h);

      // Privacy Auto-Blur: Gaussian blur + subtle frosted pill over each detected face
      if (blurEnabled && detected.length > 0) {
        let scratch = blurCanvasRef.current;
        if (!scratch) {
          scratch = document.createElement("canvas");
          blurCanvasRef.current = scratch;
        }
        for (const f of detected) {
          const padX = (f.x2 - f.x1) * 0.12;
          const padY = (f.y2 - f.y1) * 0.14;
          const rx = Math.max(0, Math.floor(f.x1 - padX));
          const ry = Math.max(0, Math.floor(f.y1 - padY));
          const rw = Math.min(w - rx, Math.ceil(f.x2 - f.x1 + padX * 2));
          const rh = Math.min(h - ry, Math.ceil(f.y2 - f.y1 + padY * 2));
          if (rw <= 2 || rh <= 2) continue;

          // Downsample -> upsample pixelation + CSS blur fallback for Safari/Chrome/Firefox parity
          const pixW = Math.max(6, Math.round(rw / 12));
          const pixH = Math.max(6, Math.round(rh / 12));
          scratch.width = pixW;
          scratch.height = pixH;
          const sctx = scratch.getContext("2d");
          if (sctx) {
            sctx.imageSmoothingEnabled = true;
            sctx.drawImage(src, rx, ry, rw, rh, 0, 0, pixW, pixH);
            ctx.save();
            ctx.beginPath();
            ctx.roundRect(rx, ry, rw, rh, Math.min(rw, rh) * 0.22);
            ctx.clip();
            ctx.filter = "blur(10px)";
            ctx.drawImage(scratch, 0, 0, pixW, pixH, rx - 8, ry - 8, rw + 16, rh + 16);
            ctx.filter = "none";
            ctx.restore();
          }
        }
      }

      const minDim = Math.min(w, h);
      const fontSize = Math.max(11, Math.round(minDim * 0.032));
      const lineW = Math.max(2, Math.round(minDim * 0.005));
      const dotR = Math.max(2.5, minDim * 0.009);
      ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.textBaseline = "top";

      for (const f of detected) {
        const bw = Math.max(1, f.x2 - f.x1);
        const bh = Math.max(1, f.y2 - f.y1);
        const boxColor = blurEnabled ? "#10b981" : "#22c55e";

        ctx.strokeStyle = boxColor;
        ctx.lineWidth = lineW;
        ctx.strokeRect(f.x1, f.y1, bw, bh);

        const tag = blurEnabled
          ? `BLURRED ${(f.score * 100).toFixed(0)}%`
          : `FACE ${(f.score * 100).toFixed(0)}%`;
        const padX = 5;
        const padY = 2;
        const textW = ctx.measureText(tag).width;
        const pillW = textW + padX * 2;
        const pillH = fontSize + padY * 2;
        const pillY = f.y1 >= pillH ? f.y1 - pillH : f.y1;

        ctx.fillStyle = boxColor;
        ctx.fillRect(f.x1, pillY, pillW, pillH);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(tag, f.x1 + padX, pillY + padY);

        if (landmarksEnabled && !blurEnabled) {
          for (let li = 0; li < 5; li++) {
            const pt = f.landmarks[li];
            const meta = LANDMARK_META[li];
            if (!pt || !meta) continue;
            ctx.beginPath();
            ctx.arc(pt[0], pt[1], dotR, 0, Math.PI * 2);
            ctx.fillStyle = meta.color;
            ctx.fill();
            ctx.lineWidth = 1.25;
            ctx.strokeStyle = "#ffffff";
            ctx.stroke();
          }
        }
      }
    },
    [],
  );

  const runDetection = useCallback(
    (rgba: Uint8Array, w: number, h: number, score: number, nms: number) => {
      const eng = engineRef.current;
      if (!eng) return;
      const t0 = performance.now();
      const rawJson = eng.detect_rgba(rgba, w, h, score, nms);
      const dt = performance.now() - t0;
      const parsed = JSON.parse(rawJson) as FaceBox[];

      lastFacesRef.current = parsed;
      drawOverlay(w, h, parsed, paramsRef.current.blur, paramsRef.current.landmarks);
      setFaces(parsed);
      setMetrics((m) => ({
        ...m,
        count: String(parsed.length),
        res: `${w}×${h}`,
        latency: `${dt.toFixed(1)} ms`,
        fps: dt > 0 ? `${(1000 / dt).toFixed(1)} FPS` : "—",
      }));
    },
    [drawOverlay],
  );

  // Re-run detection when thresholds change on a static image
  useEffect(() => {
    if (isCamOn || status !== "ready") return;
    const frame = lastFrameRef.current;
    if (!frame) return;
    runDetection(frame.rgba, frame.w, frame.h, scoreThresh, nmsThresh);
  }, [scoreThresh, nmsThresh, isCamOn, status, runDetection]);

  // Re-render overlay immediately when Privacy Blur or Landmarks toggles flip on a static image
  useEffect(() => {
    if (isCamOn) return;
    const frame = lastFrameRef.current;
    if (!frame) return;
    drawOverlay(frame.w, frame.h, lastFacesRef.current, privacyBlur, showLandmarks);
  }, [privacyBlur, showLandmarks, isCamOn, drawOverlay]);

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
      const { score, nms } = paramsRef.current;
      runDetection(rgba, w, h, score, nms);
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

  const runSamplePortrait = useCallback(() => {
    stopWebcam();
    const src = srcCanvasRef.current;
    if (!src) return;
    const w = 480;
    const h = 360;
    src.width = w;
    src.height = h;
    const ctx = src.getContext("2d");
    if (!ctx) return;

    // Soft studio portrait backdrop
    const bg = ctx.createLinearGradient(0, 0, w, h);
    bg.addColorStop(0, "#1e293b");
    bg.addColorStop(1, "#334155");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Draw a shaded front-facing portrait illustration with clear eyes, nose, and mouth
    const cx = w * 0.5;
    const cy = h * 0.44;
    // Shoulders
    ctx.fillStyle = "#475569";
    ctx.beginPath();
    ctx.ellipse(cx, h * 0.96, 130, 88, 0, Math.PI, Math.PI * 2);
    ctx.fill();
    // Neck
    ctx.fillStyle = "#d49b7a";
    ctx.fillRect(cx - 24, cy + 68, 48, 56);
    // Hair back
    ctx.fillStyle = "#1f1712";
    ctx.beginPath();
    ctx.ellipse(cx, cy - 14, 78, 92, 0, 0, Math.PI * 2);
    ctx.fill();
    // Face oval with radial shading
    const skin = ctx.createRadialGradient(cx - 12, cy - 18, 12, cx, cy, 82);
    skin.addColorStop(0, "#f5cba7");
    skin.addColorStop(0.75, "#e0ac84");
    skin.addColorStop(1, "#c48a62");
    ctx.fillStyle = skin;
    ctx.beginPath();
    ctx.ellipse(cx, cy, 64, 80, 0, 0, Math.PI * 2);
    ctx.fill();
    // Eyebrows
    ctx.strokeStyle = "#2c1f17";
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(cx - 40, cy - 22);
    ctx.quadraticCurveTo(cx - 24, cy - 29, cx - 10, cy - 22);
    ctx.moveTo(cx + 10, cy - 22);
    ctx.quadraticCurveTo(cx + 24, cy - 29, cx + 40, cy - 22);
    ctx.stroke();
    // Eyes
    for (const dx of [-24, 24]) {
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.ellipse(cx + dx, cy - 8, 12, 6.5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#291d16";
      ctx.beginPath();
      ctx.arc(cx + dx, cy - 8, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(cx + dx - 1.5, cy - 9.5, 1.5, 0, Math.PI * 2);
      ctx.fill();
    }
    // Nose shadow
    ctx.strokeStyle = "#b57b56";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(cx, cy - 6);
    ctx.lineTo(cx - 4, cy + 18);
    ctx.quadraticCurveTo(cx, cy + 23, cx + 5, cy + 18);
    ctx.stroke();
    // Mouth
    ctx.fillStyle = "#b5524c";
    ctx.beginPath();
    ctx.moveTo(cx - 22, cy + 38);
    ctx.quadraticCurveTo(cx, cy + 48, cx + 22, cy + 38);
    ctx.quadraticCurveTo(cx, cy + 34, cx - 22, cy + 38);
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
        const maxSide = 960;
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
            <ScanFace className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "YuNet · Real-Time Face Detection, 5 Landmarks & Privacy Blur",
                  zh: "YuNet · 浏览器实时人脸检测、5 点关键点与隐私打码",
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
              : t({ en: "Live Webcam", zh: "开启实时摄像头" })}
          </button>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50">
            <Upload className="h-3.5 w-3.5 text-ink-muted" />
            {t({ en: "Upload Portrait", zh: "上传人像照片" })}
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
            onClick={runSamplePortrait}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-accent" />
            {t({ en: "Sample Portrait", zh: "示例人像" })}
          </button>

          <button
            type="button"
            onClick={() => setPrivacyBlur((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-medium transition ${
              privacyBlur
                ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-400"
                : "border-hairline bg-surface-soft text-ink hover:border-accent/50"
            }`}
          >
            {privacyBlur ? (
              <ShieldCheck className="h-3.5 w-3.5" />
            ) : (
              <ShieldOff className="h-3.5 w-3.5 text-ink-muted" />
            )}
            {t({ en: "Privacy Auto-Blur Faces", zh: "一键人脸隐私打码" })}
          </button>

          <button
            type="button"
            onClick={() => setShowLandmarks((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50"
          >
            {showLandmarks ? (
              <Eye className="h-3.5 w-3.5 text-accent" />
            ) : (
              <EyeOff className="h-3.5 w-3.5 text-ink-muted" />
            )}
            {t({ en: "5 Landmarks", zh: "5 点关键点" })}
          </button>
        </div>

        {/* Confidence & NMS sliders */}
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <label className="flex flex-col gap-1.5 text-xs text-ink-muted">
            <div className="flex items-center justify-between">
              <span>{t({ en: "Score Threshold", zh: "置信度阈值" })}</span>
              <span className="font-mono font-semibold text-ink">{scoreThresh.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={0.95}
              step={0.05}
              value={scoreThresh}
              onChange={(e) => setScoreThresh(Number(e.target.value))}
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
              max={0.8}
              step={0.05}
              value={nmsThresh}
              onChange={(e) => setNmsThresh(Number(e.target.value))}
              className="accent-accent"
            />
          </label>
        </div>
      </div>

      {/* Overlay Canvas + Faces & Landmarks Inspector */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-2xl border border-hairline bg-surface p-4 lg:col-span-2">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {privacyBlur
                ? t({ en: "Privacy Auto-Blur Preview", zh: "人脸隐私打码预览" })
                : t({ en: "Face Boxes & 5-Point Landmarks", zh: "人脸框与 5 点关键点叠加" })}
            </span>
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-ink-muted">
              {LANDMARK_META.map((lm) => (
                <span key={lm.key} className="inline-flex items-center gap-1">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: lm.color }}
                  />
                  {t(lm.label)}
                </span>
              ))}
            </div>
          </div>
          <div className="flex min-h-[280px] items-center justify-center rounded-xl border border-hairline bg-surface-soft/50 p-2">
            <canvas ref={overlayCanvasRef} className="max-h-[420px] max-w-full rounded-lg" />
          </div>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-ink-muted">
            <span>
              {t({ en: "Detected Faces", zh: "检出人脸" })} ({faces.length})
            </span>
            {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
          </div>
          {faces.length === 0 ? (
            <p className="py-10 text-center text-xs text-ink-faint">
              {t({
                en: "Start webcam, upload a portrait photo, or run the sample portrait.",
                zh: "请开启摄像头、上传人像照片或点击示例人像。",
              })}
            </p>
          ) : (
            <ul className="max-h-[380px] space-y-2.5 overflow-y-auto pr-1">
              {faces.map((f, i) => (
                <li
                  key={`face-${i}`}
                  className="rounded-xl border border-hairline bg-surface-soft/70 p-3 text-xs"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-ink">
                      {t({ en: `Face #${i + 1}`, zh: `人脸 #${i + 1}` })}
                    </span>
                    <span className="font-mono font-semibold text-accent">
                      {(f.score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-ink-faint">
                    box [{Math.round(f.x1)}, {Math.round(f.y1)}, {Math.round(f.x2)},{" "}
                    {Math.round(f.y2)}]
                  </div>
                  <div className="mt-2 grid grid-cols-2 gap-1 font-mono text-[10px] text-ink-muted">
                    {LANDMARK_META.map((lm, li) => {
                      const pt = f.landmarks[li];
                      return (
                        <div key={lm.key} className="flex items-center gap-1">
                          <span
                            className="h-1.5 w-1.5 shrink-0 rounded-full"
                            style={{ backgroundColor: lm.color }}
                          />
                          <span>
                            {pt ? `${Math.round(pt[0])},${Math.round(pt[1])}` : "—"}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Live Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Faces", zh: "检出人脸" })} value={metrics.count} accent="metal" />
        <TelemetryChip label={t({ en: "Inference", zh: "单帧耗时" })} value={metrics.latency} accent="accent" />
        <TelemetryChip label={t({ en: "Throughput", zh: "帧率" })} value={metrics.fps} accent="emerald" />
        <TelemetryChip label={t({ en: "Input Size", zh: "输入尺寸" })} value={metrics.res} />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
