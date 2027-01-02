import { Activity, Camera, CameraOff, Loader2, Sparkles, Upload } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmRtmPoseHandle {
  input_width(): number;
  input_height(): number;
  estimate_rgba(rgba: Uint8Array, w: number, h: number): string;
  free(): void;
}

interface WasmRtmPoseModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmRtmPose: {
    new (rposeBytes: Uint8Array): WasmRtmPoseHandle;
    capabilities_json(): string;
  };
}

interface PoseKeypoint {
  name: string;
  x: number;
  y: number;
  score: number;
}

interface JointAngleInfo {
  id: string;
  labelEn: string;
  labelZh: string;
  triad: readonly [number, number, number];
  color: string;
}

const COCO_SKELETON: readonly (readonly [number, number, string])[] = [
  // Face (neon cyan)
  [0, 1, "#22d3ee"],
  [0, 2, "#22d3ee"],
  [1, 2, "#22d3ee"],
  [1, 3, "#22d3ee"],
  [2, 4, "#22d3ee"],
  [3, 5, "#38bdf8"],
  [4, 6, "#38bdf8"],
  // Torso (neon emerald)
  [5, 6, "#34d399"],
  [5, 11, "#34d399"],
  [6, 12, "#34d399"],
  [11, 12, "#34d399"],
  // Left arm & leg (neon lime / yellow-green)
  [5, 7, "#a3e635"],
  [7, 9, "#a3e635"],
  [11, 13, "#4ade80"],
  [13, 15, "#4ade80"],
  // Right arm & leg (neon magenta / orange)
  [6, 8, "#f472b6"],
  [8, 10, "#f472b6"],
  [12, 14, "#fb923c"],
  [14, 16, "#fb923c"],
];

const JOINT_ANGLES: readonly JointAngleInfo[] = [
  {
    id: "left_elbow",
    labelEn: "Left Elbow",
    labelZh: "左肘角度",
    triad: [5, 7, 9],
    color: "#a3e635",
  },
  {
    id: "right_elbow",
    labelEn: "Right Elbow",
    labelZh: "右肘角度",
    triad: [6, 8, 10],
    color: "#f472b6",
  },
  {
    id: "left_knee",
    labelEn: "Left Knee",
    labelZh: "左膝角度",
    triad: [11, 13, 15],
    color: "#4ade80",
  },
  {
    id: "right_knee",
    labelEn: "Right Knee",
    labelZh: "右膝角度",
    triad: [12, 14, 16],
    color: "#fb923c",
  },
];

function computeAngleDeg(a: PoseKeypoint, b: PoseKeypoint, c: PoseKeypoint): number | null {
  const bax = a.x - b.x;
  const bay = a.y - b.y;
  const bcx = c.x - b.x;
  const bcy = c.y - b.y;
  const magA = Math.hypot(bax, bay);
  const magC = Math.hypot(bcx, bcy);
  if (magA < 1e-4 || magC < 1e-4) return null;
  const cos = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / (magA * magC)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function keypointColor(idx: number): string {
  if (idx <= 4) return "#22d3ee";
  if (idx === 5 || idx === 7 || idx === 9) return "#a3e635";
  if (idx === 6 || idx === 8 || idx === 10) return "#f472b6";
  if (idx === 11 || idx === 13 || idx === 15) return "#4ade80";
  return "#fb923c";
}

export function RtmPoseWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading WASM + 3.33 MiB INT8 RTMPose-t weights...");
  const [confThresh, setConfThresh] = useState(0.3);
  const [isCamOn, setIsCamOn] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [keypoints, setKeypoints] = useState<PoseKeypoint[]>([]);
  const [metrics, setMetrics] = useState({
    visible: "0 / 17",
    latency: "—",
    fps: "—",
    res: "192×256",
    loadMs: "—",
  });

  const engineRef = useRef<WasmRtmPoseHandle | null>(null);
  const srcCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastFrameRef = useRef<{ w: number; h: number; kpts: PoseKeypoint[] } | null>(null);
  const confRef = useRef(confThresh);

  useEffect(() => {
    confRef.current = confThresh;
  }, [confThresh]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/rtmpose_t_i8.rpose", {
          label: "RTMPose-Tiny INT8",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const jsUrl = new URL("./vendor/rtmpose_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/rtmpose_core_bg.wasm", window.location.href).href,
          new URL("./vendor/rtmpose_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmRtmPoseModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;

        const handle = new mod.WasmRtmPose(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmRtmPose.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD FMA"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        const loadMs = performance.now() - t0;
        setMetrics((m) => ({
          ...m,
          res: `${handle.input_width()}×${handle.input_height()}`,
          loadMs: `${loadMs.toFixed(0)} ms`,
        }));
        setStatus("ready");
        setStatusMsg(`Ready · 3.33 MiB INT8 .rpose · ${tierLabel}`);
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

  const drawOverlay = useCallback((w: number, h: number, kpts: PoseKeypoint[], thresh: number) => {
    const src = srcCanvasRef.current;
    const out = overlayCanvasRef.current;
    if (!src || !out) return;
    out.width = w;
    out.height = h;
    const ctx = out.getContext("2d");
    if (!ctx) return;

    ctx.drawImage(src, 0, 0, w, h);

    const scale = Math.max(1, Math.min(w, h) / 360);
    const lineW = Math.max(2.5, 3.2 * scale);
    const dotR = Math.max(4, 4.8 * scale);

    // Draw neon glowing skeleton limbs
    ctx.lineCap = "round";
    for (const [i, j, color] of COCO_SKELETON) {
      const a = kpts[i];
      const b = kpts[j];
      if (!a || !b || a.score < thresh || b.score < thresh) continue;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10 * scale;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.restore();
    }

    // Draw glowing keypoint joints
    for (let idx = 0; idx < kpts.length; idx++) {
      const kp = kpts[idx];
      if (!kp || kp.score < thresh) continue;
      const color = keypointColor(idx);
      ctx.save();
      ctx.fillStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 8 * scale;
      ctx.beginPath();
      ctx.arc(kp.x, kp.y, dotR, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#09090b";
      ctx.stroke();
      ctx.restore();
    }

    // Draw joint angle badges right next to elbows & knees
    const fontSize = Math.max(11, Math.round(12 * scale));
    ctx.font = `700 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textBaseline = "middle";
    for (const j of JOINT_ANGLES) {
      const [ia, ib, ic] = j.triad;
      const a = kpts[ia];
      const b = kpts[ib];
      const c = kpts[ic];
      if (!a || !b || !c || a.score < thresh || b.score < thresh || c.score < thresh) continue;
      const deg = computeAngleDeg(a, b, c);
      if (deg === null) continue;
      const text = `${Math.round(deg)}°`;
      const tw = ctx.measureText(text).width;
      const px = b.x + dotR + 6;
      const py = b.y;
      ctx.fillStyle = "rgba(9, 9, 11, 0.78)";
      ctx.beginPath();
      ctx.roundRect(px - 4, py - fontSize * 0.65, tw + 8, fontSize * 1.3, 5);
      ctx.fill();
      ctx.strokeStyle = j.color;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = j.color;
      ctx.fillText(text, px, py);
    }
  }, []);

  const runPose = useCallback(
    (rgba: Uint8Array, w: number, h: number) => {
      const eng = engineRef.current;
      if (!eng) return;
      const t0 = performance.now();
      const json = eng.estimate_rgba(rgba, w, h);
      const dt = performance.now() - t0;
      const parsed = JSON.parse(json) as PoseKeypoint[];

      lastFrameRef.current = { w, h, kpts: parsed };
      const thresh = confRef.current;
      drawOverlay(w, h, parsed, thresh);
      setKeypoints(parsed);
      const visibleCount = parsed.filter((kp) => kp.score >= thresh).length;
      setMetrics((m) => ({
        ...m,
        visible: `${visibleCount} / ${parsed.length}`,
        res: `${w}×${h}`,
        latency: `${dt.toFixed(1)} ms`,
        fps: dt > 0 ? `${(1000 / dt).toFixed(1)} FPS` : "—",
      }));
    },
    [drawOverlay],
  );

  // Instant overlay refresh when confidence threshold changes on a static image
  useEffect(() => {
    if (isCamOn || status !== "ready") return;
    const frame = lastFrameRef.current;
    if (!frame) return;
    drawOverlay(frame.w, frame.h, frame.kpts, confThresh);
    const visibleCount = frame.kpts.filter((kp) => kp.score >= confThresh).length;
    setMetrics((m) => ({ ...m, visible: `${visibleCount} / ${frame.kpts.length}` }));
  }, [confThresh, isCamOn, status, drawOverlay]);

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
      runPose(rgba, w, h);
    },
    [runPose],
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

  const runSampleAthlete = useCallback(() => {
    stopWebcam();
    const src = srcCanvasRef.current;
    if (!src) return;
    const w = 384;
    const h = 512;
    src.width = w;
    src.height = h;
    const ctx = src.getContext("2d");
    if (!ctx) return;

    // Bright outdoor athletic track backdrop
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "#dbeafe");
    bg.addColorStop(0.65, "#f1f5f9");
    bg.addColorStop(0.65, "#cbd5e1");
    bg.addColorStop(1, "#94a3b8");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const drawLimb = (
      x1: number,
      y1: number,
      x2: number,
      y2: number,
      width: number,
      color: string,
    ) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };

    // High-contrast runner/athlete figure with clear elbow & knee bends
    // Back leg (left)
    drawLimb(204, 270, 250, 355, 28, "#1e293b");
    drawLimb(250, 355, 282, 438, 22, "#1e293b");
    // Front leg (right)
    drawLimb(176, 270, 140, 352, 28, "#0f172a");
    drawLimb(140, 352, 162, 444, 22, "#0f172a");
    // Running shoes
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.ellipse(294, 446, 20, 10, 0.2, 0, Math.PI * 2);
    ctx.ellipse(154, 452, 20, 10, -0.1, 0, Math.PI * 2);
    ctx.fill();

    // Torso (red athletic jersey)
    ctx.fillStyle = "#dc2626";
    ctx.beginPath();
    ctx.moveTo(150, 148);
    ctx.lineTo(232, 148);
    ctx.lineTo(220, 274);
    ctx.lineTo(162, 274);
    ctx.closePath();
    ctx.fill();

    // Arms (bent elbows in running stride)
    drawLimb(226, 158, 276, 208, 22, "#dc2626");
    drawLimb(276, 208, 256, 260, 18, "#e5b293");
    drawLimb(154, 158, 104, 202, 22, "#b91c1c");
    drawLimb(104, 202, 128, 152, 18, "#e5b293");

    // Neck & head
    ctx.fillStyle = "#e5b293";
    ctx.fillRect(181, 124, 20, 28);
    ctx.beginPath();
    ctx.arc(191, 98, 30, 0, Math.PI * 2);
    ctx.fill();
    // Cap / hair + facial features for clear head landmarks
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(191, 90, 31, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.fillRect(160, 86, 62, 7);
    ctx.fillStyle = "#1e293b";
    ctx.beginPath();
    ctx.arc(180, 99, 3.2, 0, Math.PI * 2);
    ctx.arc(202, 99, 3.2, 0, Math.PI * 2);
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
        const maxSide = 768;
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

  const jointAngles = useMemo(() => {
    return JOINT_ANGLES.map((j) => {
      const [ia, ib, ic] = j.triad;
      const a = keypoints[ia];
      const b = keypoints[ib];
      const c = keypoints[ic];
      const valid =
        a !== undefined &&
        b !== undefined &&
        c !== undefined &&
        a.score >= confThresh &&
        b.score >= confThresh &&
        c.score >= confThresh;
      const deg = valid ? computeAngleDeg(a, b, c) : null;
      return { ...j, deg };
    });
  }, [keypoints, confThresh]);

  return (
    <div className="space-y-5">
      <video ref={videoRef} className="hidden" playsInline muted />
      <canvas ref={srcCanvasRef} className="hidden" />

      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Activity className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "RTMPose-t · Local 17-Keypoint COCO Pose & Biomechanics",
                  zh: "RTMPose-t · 浏览器纯本地 17 关键点人体姿态与关节角度",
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
              : t({ en: "Live Webcam Pose", zh: "开启摄像头实时姿态" })}
          </button>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50">
            <Upload className="h-3.5 w-3.5 text-ink-muted" />
            {t({ en: "Upload Athlete Photo", zh: "上传人物照片" })}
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
            onClick={runSampleAthlete}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-accent" />
            {t({ en: "Sample Athlete Pose", zh: "运行示例运动姿态" })}
          </button>
        </div>

        {/* Confidence Threshold Slider */}
        <div className="mt-4 max-w-md">
          <label className="flex flex-col gap-1.5 text-xs text-ink-muted">
            <div className="flex items-center justify-between">
              <span>{t({ en: "Keypoint Confidence Threshold", zh: "关键点置信度阈值" })}</span>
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
        </div>
      </div>

      {/* Skeleton Overlay + Joint Angle Calculator */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-2xl border border-hairline bg-surface p-4 lg:col-span-2">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({
                en: "Neon COCO 17-Keypoint Skeleton Overlay",
                zh: "霓虹 COCO 17 关键点骨骼叠加",
              })}
            </span>
            {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
          </div>
          <div className="flex min-h-[300px] items-center justify-center rounded-xl border border-hairline bg-surface-soft/50 p-2">
            <canvas ref={overlayCanvasRef} className="max-h-[460px] max-w-full rounded-lg" />
          </div>
        </div>

        <div className="flex flex-col gap-4">
          {/* Joint Angle Calculator */}
          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Joint Angle Calculator", zh: "关节角度解算" })}
            </div>
            <div className="space-y-3">
              {jointAngles.map((j) => {
                const pct = j.deg !== null ? Math.min(100, (j.deg / 180) * 100) : 0;
                return (
                  <div
                    key={j.id}
                    className="rounded-xl border border-hairline bg-surface-soft/70 px-3 py-2.5"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: j.color }}
                        />
                        <span className="font-medium text-ink">
                          {t({ en: j.labelEn, zh: j.labelZh })}
                        </span>
                      </div>
                      <span className="font-mono font-semibold text-ink">
                        {j.deg !== null ? `${j.deg.toFixed(1)}°` : "—"}
                      </span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-hairline/60">
                      <div
                        className="h-full rounded-full transition-all duration-150"
                        style={{ width: `${pct}%`, backgroundColor: j.color }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 17-Keypoint Confidence Table */}
          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "COCO Keypoints", zh: "17 关键点置信度" })} ({keypoints.length})
            </div>
            {keypoints.length === 0 ? (
              <p className="py-6 text-center text-xs text-ink-faint">
                {t({
                  en: "Upload a photo, enable webcam, or run the sample athlete.",
                  zh: "请上传照片、开启摄像头或运行示例运动姿态。",
                })}
              </p>
            ) : (
              <ul className="max-h-[210px] space-y-1.5 overflow-y-auto pr-1">
                {keypoints.map((kp, i) => {
                  const active = kp.score >= confThresh;
                  return (
                    <li
                      key={kp.name}
                      className={`flex items-center justify-between rounded-lg border border-hairline px-2.5 py-1 text-[11px] ${
                        active ? "bg-surface-soft/70" : "opacity-45"
                      }`}
                    >
                      <div className="flex items-center gap-1.5">
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{ backgroundColor: keypointColor(i) }}
                        />
                        <span className="font-mono text-ink">{kp.name}</span>
                      </div>
                      <span className="font-mono text-ink-muted">
                        ({Math.round(kp.x)}, {Math.round(kp.y)}) · {(kp.score * 100).toFixed(0)}%
                      </span>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Keypoints", zh: "可见关键点" })}
          value={metrics.visible}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Inference", zh: "单帧耗时" })}
          value={metrics.latency}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Throughput", zh: "帧率" })}
          value={metrics.fps}
          accent="emerald"
        />
        <TelemetryChip label={t({ en: "Frame Size", zh: "图像尺寸" })} value={metrics.res} />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
