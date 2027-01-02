import {
  Activity,
  FileAudio,
  Loader2,
  Mic,
  MicOff,
  Play,
  RotateCcw,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { decodeAudioBlobTo16k, resampleTo16k } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmSileroVadHandle {
  reset(): void;
  process_chunk(pcmChunk: Float32Array): number;
  process_buffer(pcm16k: Float32Array): Float32Array;
  free(): void;
}

interface WasmSileroModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmSileroVad: {
    new (svadBytes: Uint8Array): WasmSileroVadHandle;
    capabilities_json(): string;
  };
}

interface SpeechSegment {
  startMs: number;
  endMs: number;
}

const CHUNK_SAMPLES = 512;
const CHUNK_MS = 32;

const MODEL_PRESETS = [
  {
    id: "fp16" as const,
    label: { en: "Silero VAD v5 · FP16 (Near-Exact)", zh: "Silero VAD v5 · FP16（高精度推荐）" },
    sizeLabel: "606 KB",
    url: "./models/silero_vad_v5_fp16.svad",
  },
  {
    id: "i8" as const,
    label: { en: "Silero VAD v5 · INT8 (Ultra-Compact)", zh: "Silero VAD v5 · INT8（极致压缩）" },
    sizeLabel: "308 KB",
    url: "./models/silero_vad_v5_i8.svad",
  },
];

const DEMO_SAMPLES = [
  { id: "zh", label: { en: "Mandarin Sample", zh: "中文样例" }, url: "./samples/zh_demo.wav" },
  { id: "en", label: { en: "English Sample", zh: "英文样例" }, url: "./samples/en_demo.wav" },
  { id: "cs", label: { en: "Code-Switch Sample", zh: "中英混读样例" }, url: "./samples/cs_demo.wav" },
];

function collectSegments(
  probs: Float32Array | number[],
  threshold: number,
  negThreshold: number,
  minSpeechMs: number,
  minSilenceMs: number,
): SpeechSegment[] {
  const negTh = Math.min(negThreshold, threshold);
  const segs: SpeechSegment[] = [];
  let triggered = false;
  let start = 0;
  let silStart: number | null = null;

  for (let i = 0; i < probs.length; i++) {
    const p = probs[i] ?? 0;
    if (!triggered) {
      if (p >= threshold) {
        triggered = true;
        start = i;
        silStart = null;
      }
    } else if (p >= negTh) {
      silStart = null;
    } else {
      if (silStart === null) silStart = i;
      if ((i - silStart + 1) * CHUNK_MS >= minSilenceMs) {
        if ((silStart - start) * CHUNK_MS >= minSpeechMs) {
          segs.push({ startMs: start * CHUNK_MS, endMs: silStart * CHUNK_MS });
        }
        triggered = false;
        silStart = null;
      }
    }
  }
  if (triggered) {
    const end = silStart ?? probs.length;
    if ((end - start) * CHUNK_MS >= minSpeechMs) {
      segs.push({ startMs: start * CHUNK_MS, endMs: end * CHUNK_MS });
    }
  }
  return segs;
}

function VadTimelineCanvas({
  pcm,
  probs,
  segments,
  threshold,
}: {
  pcm: Float32Array | null;
  probs: number[];
  segments: SpeechSegment[];
  threshold: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = 156;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const totalMs = Math.max(probs.length * CHUNK_MS, 1);

    // Highlight detected speech regions
    ctx.fillStyle = "rgba(16, 185, 129, 0.14)";
    for (const seg of segments) {
      const x0 = (seg.startMs / totalMs) * w;
      const x1 = (seg.endMs / totalMs) * w;
      ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    }

    // Background waveform
    if (pcm && pcm.length > 0) {
      const mid = h * 0.52;
      const bars = Math.min(260, Math.floor(w / 2.5));
      const step = Math.max(1, Math.floor(pcm.length / bars));
      ctx.fillStyle = "rgba(134, 134, 139, 0.28)";
      for (let i = 0; i < bars; i++) {
        let peak = 0;
        const s0 = i * step;
        const s1 = Math.min(pcm.length, s0 + step);
        for (let j = s0; j < s1; j++) {
          const a = Math.abs(pcm[j] ?? 0);
          if (a > peak) peak = a;
        }
        const amp = Math.max(1, peak * (h * 0.42));
        ctx.fillRect((i / bars) * w, mid - amp, Math.max(1.2, w / bars - 1), amp * 2);
      }
    }

    // Threshold horizontal dashed line
    const thY = h - 10 - threshold * (h - 20);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(217, 119, 87, 0.65)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, thY);
    ctx.lineTo(w, thY);
    ctx.stroke();
    ctx.restore();

    // Probability curve
    if (probs.length > 1) {
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < probs.length; i++) {
        const x = (i / (probs.length - 1)) * w;
        const y = h - 10 - (probs[i] ?? 0) * (h - 20);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }, [pcm, probs, segments, threshold]);

  return <canvas ref={canvasRef} className="h-[156px] w-full rounded-xl border border-hairline bg-surface-soft/50" />;
}

export function SileroVadWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [presetId, setPresetId] = useState<"fp16" | "i8">("fp16");
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading 36 KB WASM SIMD128...");
  const [threshold, setThreshold] = useState(0.5);
  const [minSilenceMs, setMinSilenceMs] = useState(256);

  const [isMicOn, setIsMicOn] = useState(false);
  const [liveProb, setLiveProb] = useState(0);
  const [probs, setProbs] = useState<number[]>([]);
  const [pcm, setPcm] = useState<Float32Array | null>(null);
  const [metrics, setMetrics] = useState({
    dur: "—",
    latency: "—",
    xrt: "—",
    perChunk: "—",
    speechRatio: "—",
  });

  const engineRef = useRef<WasmSileroVadHandle | null>(null);
  const modRef = useRef<WasmSileroModule | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micBufRef = useRef<number[]>([]);
  const playCtxRef = useRef<AudioContext | null>(null);

  const segments = useMemo(
    () => collectSegments(probs, threshold, Math.max(0.1, threshold - 0.15), 128, minSilenceMs),
    [probs, threshold, minSilenceMs],
  );

  const loadGenRef = useRef(0);

  const loadModel = useCallback(async (id: "fp16" | "i8") => {
    const gen = ++loadGenRef.current;
    setStatus("loading");
    const preset = MODEL_PRESETS.find((p) => p.id === id) ?? MODEL_PRESETS[0];
    setStatusMsg(`Loading ${preset.sizeLabel} weights...`);
    try {
      if (!modRef.current) {
        const jsUrl = new URL("./vendor/silero_vad_core.js", window.location.href).href;
        const wasmUrl = new URL("./vendor/silero_vad_core_bg.wasm", window.location.href).href;
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmSileroModule;
        await mod.default({ module_or_path: wasmUrl });
        if (gen !== loadGenRef.current) return;
        modRef.current = mod;
      }
      const { bytes } = await loadStudioModelBytes(preset.url, {
        label: `Silero VAD v5 (${preset.id.toUpperCase()})`,
        onStatus: (msg) => {
          if (gen === loadGenRef.current) setStatusMsg(msg);
        },
      });
      if (gen !== loadGenRef.current) return;
      engineRef.current?.free();
      engineRef.current = new modRef.current.WasmSileroVad(bytes);
      const caps = JSON.parse(modRef.current.WasmSileroVad.capabilities_json()) as {
        simd128?: boolean;
      };
      setStatus("ready");
      setStatusMsg(
        `Ready · ${preset.sizeLabel} .svad · ${caps.simd128 ? "WASM SIMD128" : "WASM Scalar"}`,
      );
    } catch (err) {
      if (gen !== loadGenRef.current) return;
      setStatus("error");
      setStatusMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void loadModel(presetId);
    return () => {
      loadGenRef.current += 1;
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, [presetId, loadModel]);

  const stopMic = useCallback(() => {
    micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    micStreamRef.current = null;
    void micCtxRef.current?.close();
    micCtxRef.current = null;
    micBufRef.current = [];
    setIsMicOn(false);
  }, []);

  useEffect(() => stopMic, [stopMic]);

  const analyzeBuffer = useCallback(
    (audio16k: Float32Array) => {
      const eng = engineRef.current;
      if (!eng) return;
      const t0 = performance.now();
      const out = eng.process_buffer(audio16k);
      const elapsedMs = performance.now() - t0;
      const arr = Array.from(out);
      const durSec = audio16k.length / 16_000;
      const speechChunks = arr.filter((p) => p >= threshold).length;
      setPcm(audio16k);
      setProbs(arr);
      setLiveProb(arr.length > 0 ? arr[arr.length - 1] ?? 0 : 0);
      setMetrics({
        dur: `${durSec.toFixed(2)}s`,
        latency: `${elapsedMs.toFixed(1)} ms`,
        xrt: elapsedMs > 0 ? `${Math.round((durSec * 1000) / elapsedMs)}× RT` : "—",
        perChunk: arr.length > 0 ? `${(elapsedMs / arr.length).toFixed(2)} ms` : "—",
        speechRatio: arr.length > 0 ? `${Math.round((speechChunks / arr.length) * 100)}%` : "—",
      });
    },
    [threshold],
  );

  const toggleMic = useCallback(async () => {
    if (isMicOn) {
      stopMic();
      return;
    }
    const eng = engineRef.current;
    if (!eng) return;
    eng.reset();
    setPcm(null);
    setProbs([]);
    micBufRef.current = [];

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: true },
    });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    proc.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      const r16 = resampleTo16k(input, ctx.sampleRate);
      const buf = micBufRef.current;
      for (let i = 0; i < r16.length; i++) buf.push(r16[i] ?? 0);
      const newProbs: number[] = [];
      let totalMs = 0;
      while (buf.length >= CHUNK_SAMPLES) {
        const chunk = new Float32Array(buf.splice(0, CHUNK_SAMPLES));
        const t0 = performance.now();
        const p = eng.process_chunk(chunk);
        totalMs += performance.now() - t0;
        newProbs.push(p);
      }
      if (newProbs.length > 0) {
        const last = newProbs[newProbs.length - 1] ?? 0;
        setLiveProb(last);
        setProbs((prev) => [...prev, ...newProbs].slice(-250));
        setMetrics((m) => ({
          ...m,
          dur: "Live 32ms",
          perChunk: `${(totalMs / newProbs.length).toFixed(2)} ms`,
          xrt: totalMs > 0 ? `${Math.round((newProbs.length * CHUNK_MS) / totalMs)}× RT` : m.xrt,
        }));
      }
    };
    src.connect(proc);
    proc.connect(ctx.destination);
    micStreamRef.current = stream;
    micCtxRef.current = ctx;
    setIsMicOn(true);
  }, [isMicOn, stopMic]);

  const loadSample = useCallback(
    async (url: string) => {
      stopMic();
      const res = await fetch(url);
      if (!res.ok) return;
      const buf = await res.arrayBuffer();
      const { pcm16k } = await decodeAudioBlobTo16k(buf);
      analyzeBuffer(pcm16k);
    },
    [analyzeBuffer, stopMic],
  );

  const handleUpload = useCallback(
    async (file: File) => {
      stopMic();
      const { pcm16k } = await decodeAudioBlobTo16k(await file.arrayBuffer());
      analyzeBuffer(pcm16k);
    },
    [analyzeBuffer, stopMic],
  );

  const playSegment = useCallback(
    (seg?: SpeechSegment) => {
      if (!pcm) return;
      const ctx = playCtxRef.current ?? new AudioContext({ sampleRate: 16_000 });
      playCtxRef.current = ctx;
      const s0 = seg ? Math.floor((seg.startMs / 1000) * 16_000) : 0;
      const s1 = seg ? Math.min(pcm.length, Math.ceil((seg.endMs / 1000) * 16_000)) : pcm.length;
      if (s1 <= s0) return;
      const slice = pcm.subarray(s0, s1);
      const ab = ctx.createBuffer(1, slice.length, 16_000);
      ab.getChannelData(0).set(slice);
      const node = ctx.createBufferSource();
      node.buffer = ab;
      node.connect(ctx.destination);
      node.start();
    },
    [pcm],
  );

  const isSpeaking = liveProb >= threshold;

  return (
    <div className="space-y-5">
      {/* Top control bar */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Activity className="h-5 w-5 text-emerald-brand" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({ en: "Silero VAD v5 · Streaming Voice Activity Detection", zh: "Silero VAD v5 · 浏览器实时人声端点检测" })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {MODEL_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => setPresetId(p.id)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  presetId === p.id
                    ? "border-accent bg-accent/15 text-accent"
                    : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
                }`}
              >
                {p.id.toUpperCase()} · {p.sizeLabel}
              </button>
            ))}
          </div>
        </div>

        {/* Action buttons & sliders */}
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={status !== "ready"}
            onClick={() => void toggleMic()}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition disabled:opacity-50 ${
              isMicOn
                ? "bg-red-500/90 text-white hover:bg-red-500"
                : "bg-accent text-white hover:opacity-90"
            }`}
          >
            {status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : isMicOn ? (
              <MicOff className="h-4 w-4" />
            ) : (
              <Mic className="h-4 w-4" />
            )}
            {isMicOn
              ? t({ en: "Stop Live Mic", zh: "停止麦克风" })
              : t({ en: "Start Live Mic VAD", zh: "开启实时麦克风检测" })}
          </button>

          {DEMO_SAMPLES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={status !== "ready"}
              onClick={() => void loadSample(s.url)}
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
              onClick={() => playSegment()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-emerald-brand/50"
            >
              <Play className="h-3.5 w-3.5 text-emerald-brand" />
              {t({ en: "Play Full Audio", zh: "播放完整音频" })}
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              stopMic();
              engineRef.current?.reset();
              setPcm(null);
              setProbs([]);
              setLiveProb(0);
            }}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t({ en: "Reset", zh: "重置" })}
          </button>
        </div>

        {/* Live probability bar + sliders */}
        <div className="mt-4 grid gap-4 sm:grid-cols-3">
          <div className="rounded-xl border border-hairline bg-surface-soft/60 p-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-ink-muted">{t({ en: "Speech Probability", zh: "当前人声概率" })}</span>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ${
                  isSpeaking
                    ? "bg-emerald-brand/15 text-emerald-brand"
                    : "bg-surface text-ink-faint"
                }`}
              >
                {isSpeaking
                  ? t({ en: "SPEECH", zh: "人声触发" })
                  : t({ en: "SILENCE", zh: "静音" })}{" "}
                {(liveProb * 100).toFixed(0)}%
              </span>
            </div>
            <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-surface">
              <div
                className={`h-full transition-all duration-75 ${
                  isSpeaking ? "bg-emerald-brand" : "bg-ink-faint/40"
                }`}
                style={{ width: `${Math.min(100, Math.round(liveProb * 100))}%` }}
              />
            </div>
          </div>

          <div className="rounded-xl border border-hairline bg-surface-soft/60 p-3">
            <div className="flex justify-between text-xs">
              <span className="text-ink-muted">{t({ en: "Trigger Threshold", zh: "触发阈值" })}</span>
              <span className="font-mono text-ink">{threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.15}
              max={0.9}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="mt-2 w-full accent-accent"
            />
          </div>

          <div className="rounded-xl border border-hairline bg-surface-soft/60 p-3">
            <div className="flex justify-between text-xs">
              <span className="text-ink-muted">{t({ en: "Min Silence Split", zh: "静音切分间隔" })}</span>
              <span className="font-mono text-ink">{minSilenceMs} ms</span>
            </div>
            <input
              type="range"
              min={64}
              max={800}
              step={32}
              value={minSilenceMs}
              onChange={(e) => setMinSilenceMs(Number(e.target.value))}
              className="mt-2 w-full accent-accent"
            />
          </div>
        </div>
      </div>

      {/* Timeline visualization */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({ en: "32 ms Chunk Probability Timeline & Detected Segments", zh: "32 ms 帧级人声概率曲线与检测片段" })}
          </span>
          <span className="font-mono text-xs text-ink-faint">
            {probs.length} chunks · {segments.length} {t({ en: "segments", zh: "段人声" })}
          </span>
        </div>
        <VadTimelineCanvas pcm={pcm} probs={probs} segments={segments} threshold={threshold} />

        {segments.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2">
            {segments.map((seg, idx) => (
              <button
                key={`${seg.startMs}-${seg.endMs}`}
                type="button"
                disabled={!pcm}
                onClick={() => playSegment(seg)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-brand/30 bg-emerald-brand/10 px-2.5 py-1 font-mono text-xs text-emerald-brand transition hover:bg-emerald-brand/20 disabled:cursor-default"
              >
                <Play className="h-3 w-3" />
                #{idx + 1} {(seg.startMs / 1000).toFixed(2)}s – {(seg.endMs / 1000).toFixed(2)}s
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Telemetry row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Duration", zh: "音频时长" })} value={metrics.dur} />
        <TelemetryChip label={t({ en: "Total Latency", zh: "总耗时" })} value={metrics.latency} accent="accent" />
        <TelemetryChip label={t({ en: "Throughput", zh: "实时倍率" })} value={metrics.xrt} accent="emerald" />
        <TelemetryChip label={t({ en: "Per 32ms Chunk", zh: "单帧耗时" })} value={metrics.perChunk} accent="metal" />
        <TelemetryChip label={t({ en: "Speech Ratio", zh: "人声占比" })} value={metrics.speechRatio} />
      </div>
    </div>
  );
}
