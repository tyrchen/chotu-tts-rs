import {
  CheckCircle2,
  Clock,
  FileAudio,
  Loader2,
  MessageSquareDashed,
  Mic,
  MicOff,
  Play,
  RotateCcw,
  Sparkles,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { concatFloat32, decodeAudioBlobTo16k, resampleTo16k } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmSmartTurnHandle {
  readonly sample_rate: number;
  readonly max_samples: number;
  extract_mel(pcm16k: Float32Array): Float32Array;
  predict_pcm(pcm16k: Float32Array): number;
  predict_mel(mel80x800: Float32Array): number;
  free(): void;
}

interface WasmSmartTurnModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmartTurn: {
    new (sturnBytes: Uint8Array): WasmSmartTurnHandle;
    capabilities_json(): string;
  };
}

const SAMPLE_RATE = 16_000;
const MEL_BINS = 80;
const MEL_FRAMES = 800;

/**
 * Generates a realistic formant-modulated synthetic utterance for interactive endpointing testing:
 * - `"complete"`: falling prosodic contour across 4 syllables followed by a 0.95s trailing pause.
 * - `"incomplete"`: mid-phrase active syllables with rising inflection continuing right to the end.
 * - `"silence"`: quiet ambient noise floor.
 */
function buildSyntheticPreset(kind: "complete" | "incomplete" | "silence"): Float32Array {
  if (kind === "silence") {
    const out = new Float32Array(SAMPLE_RATE * 2);
    let seed = 1337;
    for (let i = 0; i < out.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      out[i] = ((seed / 0xffffffff) * 2 - 1) * 0.0012;
    }
    return out;
  }

  const speechSec = kind === "complete" ? 2.3 : 2.6;
  const pauseSec = kind === "complete" ? 0.95 : 0.0;
  const totalSamples = Math.round((speechSec + pauseSec) * SAMPLE_RATE);
  const speechSamples = Math.round(speechSec * SAMPLE_RATE);
  const pcm = new Float32Array(totalSamples);
  let phase0 = 0;
  let phase1 = 0;
  let phase2 = 0;
  let phase3 = 0;

  for (let i = 0; i < speechSamples; i++) {
    const t = i / SAMPLE_RATE;
    const progress = t / speechSec;
    // Complete utterances typically end with falling pitch; unfinished phrases hold/rise
    const f0 =
      kind === "complete"
        ? 165 - 52 * progress + 8 * Math.sin(2 * Math.PI * 1.4 * t)
        : 148 + 34 * progress + 12 * Math.sin(2 * Math.PI * 2.1 * t);
    const f1 = 480 + 180 * Math.sin(2 * Math.PI * 2.7 * t);
    const f2 = 1350 + 420 * Math.cos(2 * Math.PI * 1.9 * t);
    const f3 = 2550 + 210 * Math.sin(2 * Math.PI * 3.1 * t);

    phase0 += (2 * Math.PI * f0) / SAMPLE_RATE;
    phase1 += (2 * Math.PI * f1) / SAMPLE_RATE;
    phase2 += (2 * Math.PI * f2) / SAMPLE_RATE;
    phase3 += (2 * Math.PI * f3) / SAMPLE_RATE;

    // Syllabic amplitude envelope
    const syllRate = kind === "complete" ? 3.5 : 4.2;
    const syll = 0.25 + 0.75 * Math.pow(0.5 + 0.5 * Math.sin(2 * Math.PI * syllRate * t), 1.6);
    const fadeIn = Math.min(1, t / 0.08);
    const fadeOut =
      kind === "complete"
        ? Math.min(1, Math.max(0, (speechSec - t) / 0.18))
        : Math.min(1, Math.max(0.75, (speechSec - t) / 0.03));

    const voice =
      0.42 * Math.sin(phase0) +
      0.26 * Math.sin(2 * phase0) +
      0.24 * Math.sin(phase1) +
      0.15 * Math.sin(phase2) +
      0.08 * Math.sin(phase3);
    pcm[i] = voice * syll * fadeIn * fadeOut * 0.42;
  }

  return pcm;
}

const DEMO_SAMPLES = [
  { id: "en", label: { en: "English Sample", zh: "英文样例" }, url: "./samples/en_demo.wav" },
  { id: "zh", label: { en: "Mandarin Sample", zh: "中文样例" }, url: "./samples/zh_demo.wav" },
];

/** Maps normalized Whisper log-mel values (`~[-1.5, 1.5]`) to an inferno-inspired RGB color. */
function melColor(norm01: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, norm01));
  if (x < 0.25) {
    const u = x / 0.25;
    return [Math.round(14 + 62 * u), Math.round(12 + 12 * u), Math.round(28 + 86 * u)];
  }
  if (x < 0.55) {
    const u = (x - 0.25) / 0.3;
    return [Math.round(76 + 132 * u), Math.round(24 + 34 * u), Math.round(114 - 22 * u)];
  }
  if (x < 0.82) {
    const u = (x - 0.55) / 0.27;
    return [Math.round(208 + 42 * u), Math.round(58 + 114 * u), Math.round(92 - 58 * u)];
  }
  const u = (x - 0.82) / 0.18;
  return [Math.round(250 + 5 * u), Math.round(172 + 78 * u), Math.round(34 + 178 * u)];
}

function ProbabilityGauge({
  probability,
  threshold,
  hasResult,
}: {
  probability: number;
  threshold: number;
  hasResult: boolean;
}) {
  const { t } = usePrefs();
  const clamped = Math.max(0, Math.min(1, probability));
  const isComplete = clamped >= threshold;
  const r = 74;
  const cx = 100;
  const cy = 94;
  const arcLen = Math.PI * r;
  const dashOffset = arcLen * (1 - (hasResult ? clamped : 0));

  // Threshold tick coordinates on the upper semicircle (pi -> 0)
  const thAngle = Math.PI * (1 - threshold);
  const tx0 = cx + (r - 11) * Math.cos(thAngle);
  const ty0 = cy - (r - 11) * Math.sin(thAngle);
  const tx1 = cx + (r + 11) * Math.cos(thAngle);
  const ty1 = cy - (r + 11) * Math.sin(thAngle);

  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-hairline bg-surface-soft/50 p-4">
      <svg viewBox="0 0 200 112" className="h-[126px] w-[224px] overflow-visible">
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke="currentColor"
          strokeWidth={12}
          strokeLinecap="round"
          className="text-hairline"
        />
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke={hasResult ? (isComplete ? "#10b981" : "#d97757") : "transparent"}
          strokeWidth={12}
          strokeLinecap="round"
          strokeDasharray={arcLen}
          strokeDashoffset={dashOffset}
          style={{ transition: "stroke-dashoffset 220ms ease, stroke 220ms ease" }}
        />
        <line
          x1={tx0}
          y1={ty0}
          x2={tx1}
          y2={ty1}
          stroke="currentColor"
          strokeWidth={2}
          className="text-ink-muted"
        />
        <text
          x={cx}
          y={cy - 18}
          textAnchor="middle"
          className="fill-ink font-mono text-[26px] font-bold"
        >
          {hasResult ? `${(clamped * 100).toFixed(1)}%` : "—"}
        </text>
        <text
          x={cx}
          y={cy + 2}
          textAnchor="middle"
          className="fill-ink-muted text-[10px] uppercase tracking-wider"
        >
          {t({ en: "End-of-Turn Probability", zh: "话轮结束概率" })}
        </text>
      </svg>

      <div className="mt-1 flex items-center gap-2">
        {hasResult ? (
          isComplete ? (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-brand/15 px-3 py-1 text-xs font-semibold text-emerald-brand">
              <CheckCircle2 className="h-3.5 w-3.5" />
              {t({ en: "COMPLETE · Ready to respond", zh: "话轮结束 · 可立即回复" })}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-accent/15 px-3 py-1 text-xs font-semibold text-accent">
              <Clock className="h-3.5 w-3.5" />
              {t({ en: "INCOMPLETE · Keep listening", zh: "尚未说完 · 继续聆听" })}
            </span>
          )
        ) : (
          <span className="rounded-full bg-surface px-3 py-1 text-xs text-ink-faint">
            {t({ en: "Select a preset or record audio", zh: "请选择样例或录制一段语音" })}
          </span>
        )}
      </div>
    </div>
  );
}

function WhisperMelCanvas({ mel }: { mel: Float32Array | null }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = MEL_FRAMES;
    canvas.height = MEL_BINS;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!mel || mel.length < MEL_BINS * MEL_FRAMES) {
      ctx.fillStyle = "#111218";
      ctx.fillRect(0, 0, MEL_FRAMES, MEL_BINS);
      return;
    }

    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < MEL_BINS * MEL_FRAMES; i++) {
      const v = mel[i] ?? 0;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const span = Math.max(1e-3, maxV - minV);
    const img = ctx.createImageData(MEL_FRAMES, MEL_BINS);
    const data = img.data;

    for (let m = 0; m < MEL_BINS; m++) {
      // Flip vertically so low frequencies (bin 0) are at the bottom and 8 kHz (bin 79) at top
      const y = MEL_BINS - 1 - m;
      const srcRow = m * MEL_FRAMES;
      const dstRow = y * MEL_FRAMES * 4;
      for (let t = 0; t < MEL_FRAMES; t++) {
        const norm = ((mel[srcRow + t] ?? minV) - minV) / span;
        const [r, g, b] = melColor(norm);
        const off = dstRow + t * 4;
        data[off] = r;
        data[off + 1] = g;
        data[off + 2] = b;
        data[off + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [mel]);

  return (
    <canvas
      ref={canvasRef}
      className="h-[156px] w-full rounded-xl border border-hairline bg-[#111218]"
      style={{ imageRendering: "auto" }}
    />
  );
}

export function SmartTurnWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading WASM + 5.39 MiB Q4 Smart Turn v3 weights...");
  const [threshold, setThreshold] = useState(0.5);
  const [isRunning, setIsRunning] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [activeSource, setActiveSource] = useState<string>("");

  const [pcm, setPcm] = useState<Float32Array | null>(null);
  const [mel, setMel] = useState<Float32Array | null>(null);
  const [prob, setProb] = useState<number | null>(null);
  const [metrics, setMetrics] = useState({
    dur: "—",
    melMs: "—",
    inferMs: "—",
    totalMs: "—",
    decision: "—",
  });

  const engineRef = useRef<WasmSmartTurnHandle | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micChunksRef = useRef<Float32Array[]>([]);
  const recTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const playCtxRef = useRef<AudioContext | null>(null);

  const runAnalysis = useCallback(
    (audio16k: Float32Array, sourceLabel: string) => {
      const eng = engineRef.current;
      if (!eng) return;
      setIsRunning(true);
      setActiveSource(sourceLabel);
      setTimeout(() => {
        const t0 = performance.now();
        const melSpec = eng.extract_mel(audio16k);
        const t1 = performance.now();
        const p = eng.predict_mel(melSpec);
        const t2 = performance.now();

        setPcm(audio16k);
        setMel(melSpec);
        setProb(p);
        setMetrics({
          dur: `${(audio16k.length / SAMPLE_RATE).toFixed(2)}s`,
          melMs: `${(t1 - t0).toFixed(1)} ms`,
          inferMs: `${(t2 - t1).toFixed(0)} ms`,
          totalMs: `${(t2 - t0).toFixed(0)} ms`,
          decision: p >= threshold ? "COMPLETE" : "INCOMPLETE",
        });
        setIsRunning(false);
      }, 10);
    },
    [threshold],
  );

  useEffect(() => {
    if (prob !== null) {
      setMetrics((m) => ({ ...m, decision: prob >= threshold ? "COMPLETE" : "INCOMPLETE" }));
    }
  }, [prob, threshold]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/smart_turn_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/smart_turn_core_bg.wasm", window.location.href).href,
          new URL("./vendor/smart_turn_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmSmartTurnModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/smart_turn_v3_q4.sturn", {
          label: "Smart-Turn v3 Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmSmartTurn(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmSmartTurn.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (SDOT)"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        setStatus("ready");
        setStatusMsg(`Ready · 5.39 MiB Q4 .sturn · 8s trailing window · ${tierLabel}`);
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

  const stopRecording = useCallback(
    (analyze: boolean) => {
      if (recTimerRef.current) {
        clearInterval(recTimerRef.current);
        recTimerRef.current = null;
      }
      micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
      micStreamRef.current = null;
      void micCtxRef.current?.close();
      micCtxRef.current = null;
      setIsRecording(false);
      setRecSeconds(0);

      if (analyze && micChunksRef.current.length > 0) {
        const joined = concatFloat32(micChunksRef.current);
        micChunksRef.current = [];
        runAnalysis(joined, "Microphone Recording");
      } else {
        micChunksRef.current = [];
      }
    },
    [runAnalysis],
  );

  useEffect(() => () => stopRecording(false), [stopRecording]);

  const toggleRecord = useCallback(async () => {
    if (isRecording) {
      stopRecording(true);
      return;
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    micChunksRef.current = [];
    const startedAt = performance.now();

    proc.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      micChunksRef.current.push(resampleTo16k(input, ctx.sampleRate));
    };
    src.connect(proc);
    proc.connect(ctx.destination);
    micStreamRef.current = stream;
    micCtxRef.current = ctx;
    setIsRecording(true);
    setRecSeconds(0);
    recTimerRef.current = setInterval(() => {
      const s = (performance.now() - startedAt) / 1000;
      setRecSeconds(s);
      if (s >= 8.0) {
        stopRecording(true);
      }
    }, 100);
  }, [isRecording, stopRecording]);

  const handleSample = useCallback(
    async (url: string, label: string) => {
      stopRecording(false);
      const res = await fetch(url);
      if (!res.ok) return;
      const { pcm16k } = await decodeAudioBlobTo16k(await res.arrayBuffer());
      runAnalysis(pcm16k, label);
    },
    [runAnalysis, stopRecording],
  );

  const handleUpload = useCallback(
    async (file: File) => {
      stopRecording(false);
      const { pcm16k } = await decodeAudioBlobTo16k(await file.arrayBuffer());
      runAnalysis(pcm16k, file.name);
    },
    [runAnalysis, stopRecording],
  );

  const playAudio = useCallback(() => {
    if (!pcm || pcm.length === 0) return;
    const ctx = playCtxRef.current ?? new AudioContext({ sampleRate: SAMPLE_RATE });
    playCtxRef.current = ctx;
    const ab = ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
    ab.getChannelData(0).set(pcm);
    const node = ctx.createBufferSource();
    node.buffer = ab;
    node.connect(ctx.destination);
    node.start();
  }, [pcm]);

  return (
    <div className="space-y-5">
      {/* Control Card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <MessageSquareDashed className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "Smart Turn v3 · Conversational End-of-Turn Detection",
                  zh: "Smart Turn v3 · 浏览器离线对话话轮端点检测",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            Whisper 4L · 5.39 MiB Q4 · 8s Window
          </span>
        </div>

        {/* Action Row */}
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={status !== "ready" || isRunning}
            onClick={() => void toggleRecord()}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition disabled:opacity-50 ${
              isRecording
                ? "bg-red-500/90 text-white hover:bg-red-500"
                : "bg-accent text-white hover:opacity-90"
            }`}
          >
            {status === "loading" || isRunning ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : isRecording ? (
              <MicOff className="h-4 w-4" />
            ) : (
              <Mic className="h-4 w-4" />
            )}
            {isRecording
              ? `${t({ en: "Stop & Analyze", zh: "停止并检测" })} (${recSeconds.toFixed(1)}s)`
              : t({ en: "Record Utterance (≤8s)", zh: "录制语音（≤8秒）" })}
          </button>

          <button
            type="button"
            disabled={status !== "ready" || isRunning}
            onClick={() => {
              stopRecording(false);
              runAnalysis(
                buildSyntheticPreset("complete"),
                t({ en: "Synthetic: Complete + Pause", zh: "合成样例：完整说完+停顿" }),
              );
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-brand/40 bg-emerald-brand/10 px-3 py-2 text-xs font-medium text-emerald-brand transition hover:bg-emerald-brand/20 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {t({ en: "Complete + Pause Preset", zh: "说完+停顿样例" })}
          </button>

          <button
            type="button"
            disabled={status !== "ready" || isRunning}
            onClick={() => {
              stopRecording(false);
              runAnalysis(
                buildSyntheticPreset("incomplete"),
                t({ en: "Synthetic: Unfinished Mid-Sentence", zh: "合成样例：未说完中断" }),
              );
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-accent/40 bg-accent/10 px-3 py-2 text-xs font-medium text-accent transition hover:bg-accent/20 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {t({ en: "Unfinished Mid-Sentence", zh: "未说完样例" })}
          </button>

          {DEMO_SAMPLES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={status !== "ready" || isRunning}
              onClick={() => void handleSample(s.url, t(s.label))}
              className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
            >
              <FileAudio className="h-3.5 w-3.5 text-ink-muted" />
              {t(s.label)}
            </button>
          ))}

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50">
            <Upload className="h-3.5 w-3.5 text-ink-muted" />
            {t({ en: "Upload Audio", zh: "上传音频" })}
            <input
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUpload(f);
              }}
            />
          </label>

          {pcm && (
            <button
              type="button"
              onClick={playAudio}
              className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-emerald-brand/50"
            >
              <Play className="h-3.5 w-3.5 text-emerald-brand" />
              {t({ en: "Play", zh: "播放" })}
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              stopRecording(false);
              setPcm(null);
              setMel(null);
              setProb(null);
              setActiveSource("");
              setMetrics({ dur: "—", melMs: "—", inferMs: "—", totalMs: "—", decision: "—" });
            }}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t({ en: "Reset", zh: "重置" })}
          </button>
        </div>

        {/* Threshold Slider */}
        <div className="mt-4 rounded-xl border border-hairline bg-surface-soft/60 p-3">
          <div className="flex items-center justify-between text-xs">
            <span className="text-ink-muted">
              {t({
                en: "Endpointing Decision Threshold (Complete ≥ θ)",
                zh: "话轮结束判定阈值（概率 ≥ θ 触发回复）",
              })}
            </span>
            <span className="font-mono font-semibold text-ink">{threshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="mt-2 w-full accent-accent"
          />
        </div>
      </div>

      {/* Main Visualization: Probability Gauge + Whisper Log-Mel Spectrogram */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="lg:col-span-4">
          <ProbabilityGauge
            probability={prob ?? 0}
            threshold={threshold}
            hasResult={prob !== null}
          />
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-5 lg:col-span-8">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({
                en: "Whisper 80-Bin Slaney Log-Mel Spectrogram (8.0 s Trailing Window)",
                zh: "Whisper 80 维 Slaney Log-Mel 语谱图（右对齐 8.0 秒窗口）",
              })}
            </span>
            <span className="font-mono text-xs text-ink-faint">
              {activeSource ? `${activeSource} · 80×800` : "80 × 800 (left-padded)"}
            </span>
          </div>
          <WhisperMelCanvas mel={mel} />
          <div className="mt-1.5 flex justify-between font-mono text-[10px] text-ink-faint">
            <span>-8.0 s (left-pad)</span>
            <span>-4.0 s</span>
            <span>0.0 s (turn end)</span>
          </div>
        </div>
      </div>

      {/* Live Latency Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Audio Length", zh: "音频时长" })} value={metrics.dur} />
        <TelemetryChip label={t({ en: "Mel Frontend", zh: "Mel 提取" })} value={metrics.melMs} accent="metal" />
        <TelemetryChip label={t({ en: "Encoder + Head", zh: "编码器推理" })} value={metrics.inferMs} accent="accent" />
        <TelemetryChip label={t({ en: "Total Latency", zh: "端到端耗时" })} value={metrics.totalMs} />
        <TelemetryChip
          label={t({ en: "Turn Decision", zh: "话轮判定" })}
          value={metrics.decision}
          accent={metrics.decision === "COMPLETE" ? "emerald" : "accent"}
        />
      </div>
    </div>
  );
}
