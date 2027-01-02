import {
  Bell,
  Ear,
  FileAudio,
  Loader2,
  Mic,
  MicOff,
  RotateCcw,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { decodeAudioBlobTo16k, resampleTo16k } from "../../lib/audio";
import type { PluginWorkspaceProps } from "../types";

interface WasmOpenWakeWordHandle {
  readonly sample_rate: number;
  readonly chunk_samples: number;
  readonly wake_word_count: number;
  wake_word_names_json(): string;
  reset(): void;
  process_pcm(pcm16k: Float32Array): Float32Array;
  score_pcm(pcm16k: Float32Array): Float32Array;
  process_pcm_timeline(pcm16k: Float32Array): Float32Array;
  last_scores(): Float32Array;
  free(): void;
}

interface WasmOpenWakeWordModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpenWakeWord: {
    new (owwBytes: Uint8Array): WasmOpenWakeWordHandle;
    capabilities_json(): string;
  };
}

interface DetectionEvent {
  id: number;
  wakeWord: string;
  score: number;
  timeLabel: string;
}

const CHUNK_SAMPLES = 1280;
const CHUNK_MS = 80;
const MAX_HISTORY = 125; // 10 seconds @ 80 ms/step
const LOCAL_MODEL_URL = "./models/openwakeword_v01_i8.oww";
const HF_MODEL_URL =
  "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/openwakeword_v01_i8.oww";

const WAKE_WORD_META: Record<
  string,
  { title: string; phrase: string; color: string; bgClass: string; barClass: string }
> = {
  hey_jarvis: {
    title: "Hey Jarvis",
    phrase: '"Hey Jarvis"',
    color: "#10b981",
    bgClass: "border-emerald-brand/50 bg-emerald-brand/10",
    barClass: "bg-emerald-brand",
  },
  alexa: {
    title: "Alexa",
    phrase: '"Alexa"',
    color: "#d97757",
    bgClass: "border-accent/50 bg-accent/10",
    barClass: "bg-accent",
  },
  hey_mycroft: {
    title: "Hey Mycroft",
    phrase: '"Hey Mycroft"',
    color: "#6366f1",
    bgClass: "border-indigo-500/50 bg-indigo-500/10",
    barClass: "bg-indigo-500",
  },
};

const DEMO_SAMPLES = [
  { id: "en", label: { en: "English Sample (Negative)", zh: "英文样例（负样本）" }, url: "./samples/en_demo.wav" },
  { id: "zh", label: { en: "Mandarin Sample (Negative)", zh: "中文样例（负样本）" }, url: "./samples/zh_demo.wav" },
];

function displayMeta(name: string) {
  return (
    WAKE_WORD_META[name] ?? {
      title: name.replaceAll("_", " "),
      phrase: `"${name.replaceAll("_", " ")}"`,
      color: "#10b981",
      bgClass: "border-emerald-brand/50 bg-emerald-brand/10",
      barClass: "bg-emerald-brand",
    }
  );
}

async function fetchModelWithFallback(): Promise<{ bytes: Uint8Array; source: string }> {
  const candidates = [
    { url: LOCAL_MODEL_URL, label: "Local" },
    { url: HF_MODEL_URL, label: "HuggingFace" },
  ];
  let lastErr = "Unable to load openwakeword_v01_i8.oww";
  for (const c of candidates) {
    try {
      const res = await fetch(c.url);
      if (res.ok) {
        const buf = await res.arrayBuffer();
        const bytes = new Uint8Array(buf);
        if (
          bytes.length >= 4 &&
          bytes[0] === 0x4f &&
          bytes[1] === 0x57 &&
          bytes[2] === 0x57 &&
          bytes[3] === 0x31
        ) {
          return { bytes, source: c.label };
        }
        lastErr = `${c.label} returned non-OWW1 payload`;
      } else {
        lastErr = `${c.label} HTTP ${res.status}`;
      }
    } catch (err) {
      lastErr = `${c.label}: ${err instanceof Error ? err.message : String(err)}`;
    }
  }
  throw new Error(lastErr);
}

function WakeWordTimelineCanvas({
  wakeWords,
  history,
  threshold,
}: {
  wakeWords: string[];
  history: number[][];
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

    // Threshold dashed line
    const thY = h - 12 - threshold * (h - 24);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(217, 119, 87, 0.65)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, thY);
    ctx.lineTo(w, thY);
    ctx.stroke();
    ctx.restore();

    if (history.length > 1) {
      for (let wi = 0; wi < wakeWords.length; wi++) {
        const meta = displayMeta(wakeWords[wi] ?? "");
        ctx.strokeStyle = meta.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < history.length; i++) {
          const x = (i / (history.length - 1)) * w;
          const p = history[i]?.[wi] ?? 0;
          const y = h - 12 - Math.min(1, Math.max(0, p)) * (h - 24);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }
  }, [wakeWords, history, threshold]);

  return (
    <canvas
      ref={canvasRef}
      className="h-[156px] w-full rounded-xl border border-hairline bg-surface-soft/50"
    />
  );
}

export function OpenWakeWordWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading 82 KB WASM + 1.06 MiB OpenWakeWord INT8 checkpoint...",
  );
  const [wakeWords, setWakeWords] = useState<string[]>(["hey_jarvis", "alexa", "hey_mycroft"]);
  const [threshold, setThreshold] = useState(0.5);
  const [isMicOn, setIsMicOn] = useState(false);

  const [liveScores, setLiveScores] = useState<number[]>([0, 0, 0]);
  const [peakScores, setPeakScores] = useState<number[]>([0, 0, 0]);
  const [triggerCounts, setTriggerCounts] = useState<number[]>([0, 0, 0]);
  const [history, setHistory] = useState<number[][]>([]);
  const [events, setEvents] = useState<DetectionEvent[]>([]);
  const [metrics, setMetrics] = useState({
    perStep: "—",
    xrt: "—",
    engine: "WASM SIMD128",
    modelSize: "1.06 MiB",
    detections: "0",
  });

  const engineRef = useRef<WasmOpenWakeWordHandle | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micBufRef = useRef<number[]>([]);
  const lastTriggerTimeRef = useRef<Record<string, number>>({});
  const nextEventIdRef = useRef(1);
  const thresholdRef = useRef(threshold);
  thresholdRef.current = threshold;

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/openwakeword_core.js", window.location.href).href;
        const { target: wasmUrl, relaxed } = selectWasmVariant(
          new URL("./vendor/openwakeword_core_bg.wasm", window.location.href).href,
          new URL("./vendor/openwakeword_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmOpenWakeWordModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes, source } = await fetchModelWithFallback();
        if (cancelled) return;
        const handle = new mod.WasmOpenWakeWord(bytes);
        const names = JSON.parse(handle.wake_word_names_json()) as string[];
        engineRef.current = handle;
        setWakeWords(names);
        setLiveScores(new Array(names.length).fill(0));
        setPeakScores(new Array(names.length).fill(0));
        setTriggerCounts(new Array(names.length).fill(0));
        const sizeMiB = `${(bytes.length / (1024 * 1024)).toFixed(2)} MiB`;
        const simdLabel = relaxed ? "WASM Relaxed-SIMD" : "WASM SIMD128";
        setMetrics((m) => ({ ...m, engine: simdLabel, modelSize: sizeMiB }));
        setStatus("ready");
        setStatusMsg(
          `Ready · ${names.length} wake words · ${sizeMiB} (${source}) · ${simdLabel}`,
        );
      } catch (err) {
        if (cancelled) return;
        setStatus("error");
        setStatusMsg(err instanceof Error ? err.message : String(err));
      }
    })();

    return () => {
      cancelled = true;
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, []);

  const stopMic = useCallback(() => {
    micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    micStreamRef.current = null;
    void micCtxRef.current?.close();
    micCtxRef.current = null;
    micBufRef.current = [];
    setIsMicOn(false);
  }, []);

  useEffect(() => stopMic, [stopMic]);

  const recordTriggers = useCallback((names: string[], scores: number[], nowMs: number) => {
    const th = thresholdRef.current;
    const triggeredIdxs: number[] = [];
    for (let i = 0; i < names.length; i++) {
      const name = names[i]!;
      const sc = scores[i] ?? 0;
      const prevT = lastTriggerTimeRef.current[name] ?? 0;
      if (sc >= th && nowMs - prevT > 1200) {
        lastTriggerTimeRef.current[name] = nowMs;
        triggeredIdxs.push(i);
      }
    }
    if (triggeredIdxs.length > 0) {
      setTriggerCounts((prev) => {
        const next = [...prev];
        for (const idx of triggeredIdxs) next[idx] = (next[idx] ?? 0) + 1;
        const total = next.reduce((a, b) => a + b, 0);
        setMetrics((m) => ({ ...m, detections: String(total) }));
        return next;
      });
      const timeLabel = new Date().toLocaleTimeString();
      setEvents((prev) => [
        ...triggeredIdxs.map((idx) => ({
          id: nextEventIdRef.current++,
          wakeWord: names[idx]!,
          score: scores[idx] ?? 0,
          timeLabel,
        })),
        ...prev,
      ].slice(0, 12));
    }
  }, []);

  const toggleMic = useCallback(async () => {
    if (isMicOn) {
      stopMic();
      return;
    }
    const eng = engineRef.current;
    if (!eng) return;
    eng.reset();
    setHistory([]);
    setLiveScores(new Array(wakeWords.length).fill(0));
    setPeakScores(new Array(wakeWords.length).fill(0));
    micBufRef.current = [];

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    proc.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      const r16 = resampleTo16k(input, ctx.sampleRate);
      const buf = micBufRef.current;
      for (let i = 0; i < r16.length; i++) buf.push(r16[i] ?? 0);

      if (buf.length >= CHUNK_SAMPLES) {
        const nSteps = Math.floor(buf.length / CHUNK_SAMPLES);
        const take = nSteps * CHUNK_SAMPLES;
        const chunk = new Float32Array(buf.splice(0, take));
        const t0 = performance.now();
        const flat = eng.process_pcm_timeline(chunk);
        const elapsedMs = performance.now() - t0;

        const nHeads = wakeWords.length;
        const stepRows: number[][] = [];
        const batchPeak = new Array<number>(nHeads).fill(0);
        for (let s = 0; s < nSteps; s++) {
          const row: number[] = [];
          for (let h = 0; h < nHeads; h++) {
            const v = flat[s * nHeads + h] ?? 0;
            row.push(v);
            if (v > batchPeak[h]!) batchPeak[h] = v;
          }
          stepRows.push(row);
        }
        const latest = stepRows[stepRows.length - 1] ?? batchPeak;
        setLiveScores(latest);
        setPeakScores((prev) => prev.map((p, i) => Math.max(p, batchPeak[i] ?? 0)));
        setHistory((prev) => [...prev, ...stepRows].slice(-MAX_HISTORY));
        recordTriggers(wakeWords, batchPeak, performance.now());

        const msPerStep = elapsedMs / nSteps;
        setMetrics((m) => ({
          ...m,
          perStep: `${msPerStep.toFixed(2)} ms`,
          xrt: msPerStep > 0 ? `${(CHUNK_MS / msPerStep).toFixed(1)}× RT` : m.xrt,
        }));
      }
    };
    src.connect(proc);
    proc.connect(ctx.destination);
    micStreamRef.current = stream;
    micCtxRef.current = ctx;
    setIsMicOn(true);
  }, [isMicOn, stopMic, wakeWords, recordTriggers]);

  const analyzeBuffer = useCallback(
    (audio16k: Float32Array) => {
      const eng = engineRef.current;
      if (!eng) return;
      eng.reset();
      const t0 = performance.now();
      const padded = new Float32Array(audio16k.length + CHUNK_SAMPLES * 2);
      padded.set(audio16k, 0);
      const flat = eng.process_pcm_timeline(padded);
      const elapsedMs = performance.now() - t0;

      const nHeads = wakeWords.length;
      const nSteps = Math.floor(flat.length / nHeads);
      const rows: number[][] = [];
      const peaks = new Array<number>(nHeads).fill(0);
      for (let s = 0; s < nSteps; s++) {
        const row: number[] = [];
        for (let h = 0; h < nHeads; h++) {
          const v = flat[s * nHeads + h] ?? 0;
          row.push(v);
          if (v > peaks[h]!) peaks[h] = v;
        }
        rows.push(row);
      }

      setHistory(rows.slice(-MAX_HISTORY));
      setLiveScores(peaks);
      setPeakScores(peaks);
      recordTriggers(wakeWords, peaks, performance.now() + 2000);

      const msPerStep = nSteps > 0 ? elapsedMs / nSteps : 0;
      setMetrics((m) => ({
        ...m,
        perStep: nSteps > 0 ? `${msPerStep.toFixed(2)} ms` : "—",
        xrt: msPerStep > 0 ? `${(CHUNK_MS / msPerStep).toFixed(1)}× RT` : "—",
      }));
    },
    [wakeWords, recordTriggers],
  );

  const loadSample = useCallback(
    async (url: string) => {
      stopMic();
      const res = await fetch(url);
      if (!res.ok) return;
      const { pcm16k } = await decodeAudioBlobTo16k(await res.arrayBuffer());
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

  const handleReset = useCallback(() => {
    stopMic();
    engineRef.current?.reset();
    setHistory([]);
    setEvents([]);
    setLiveScores(new Array(wakeWords.length).fill(0));
    setPeakScores(new Array(wakeWords.length).fill(0));
    setTriggerCounts(new Array(wakeWords.length).fill(0));
    setMetrics((m) => ({ ...m, detections: "0" }));
  }, [stopMic, wakeWords.length]);

  return (
    <div className="space-y-5">
      {/* Top control panel */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Ear className="h-5 w-5 text-emerald-brand" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "OpenWakeWord · Multi-Wake-Word Streaming KWS",
                  zh: "OpenWakeWord · 浏览器端实时多唤醒词检测",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          <div className="flex items-center gap-3 rounded-xl border border-hairline bg-surface-soft/60 px-3 py-1.5 text-xs">
            <span className="text-ink-muted">
              {t({ en: "Trigger Threshold", zh: "触发阈值" })}
            </span>
            <input
              type="range"
              min={0.1}
              max={0.95}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-24 accent-accent"
            />
            <span className="w-9 text-right font-mono text-ink">{threshold.toFixed(2)}</span>
          </div>
        </div>

        {/* Action controls */}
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
              ? t({ en: "Stop Listening", zh: "停止监听" })
              : t({ en: "Start Live Mic Wake-Word", zh: "开启实时麦克风唤醒检测" })}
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
            {t({ en: "Upload Audio Clip", zh: "上传音频测试" })}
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

          <button
            type="button"
            onClick={handleReset}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t({ en: "Reset", zh: "重置" })}
          </button>
        </div>

        {/* 3 Wake-Word Live Cards */}
        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          {wakeWords.map((name, idx) => {
            const meta = displayMeta(name);
            const score = liveScores[idx] ?? 0;
            const peak = peakScores[idx] ?? 0;
            const count = triggerCounts[idx] ?? 0;
            const active = score >= threshold;
            return (
              <div
                key={name}
                className={`rounded-xl border p-4 transition-all ${
                  active
                    ? `${meta.bgClass} shadow-sm`
                    : "border-hairline bg-surface-soft/60"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <span
                        className="inline-block h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: meta.color }}
                      />
                      <span className="text-sm font-semibold text-ink">{meta.title}</span>
                    </div>
                    <p className="mt-0.5 text-[11px] text-ink-faint">
                      {t({ en: `Say ${meta.phrase}`, zh: `试着说 ${meta.phrase}` })}
                    </p>
                  </div>
                  <span
                    className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ${
                      active
                        ? "bg-emerald-brand/20 text-emerald-brand"
                        : "bg-surface text-ink-muted"
                    }`}
                  >
                    {(score * 100).toFixed(1)}%
                  </span>
                </div>

                <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-surface">
                  <div
                    className={`h-full transition-all duration-75 ${meta.barClass}`}
                    style={{ width: `${Math.min(100, Math.round(score * 100))}%` }}
                  />
                </div>

                <div className="mt-2.5 flex items-center justify-between font-mono text-[11px] text-ink-muted">
                  <span>
                    {t({ en: "Peak", zh: "峰值" })}: {(peak * 100).toFixed(1)}%
                  </span>
                  <span>
                    {t({ en: "Triggers", zh: "触发" })}: {count}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Live timeline canvas + Detection log */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({
              en: "80 ms Streaming Wake-Word Probability Timeline",
              zh: "80 ms 流式唤醒词概率实时曲线",
            })}
          </span>
          <div className="flex items-center gap-3 text-[11px] text-ink-muted">
            {wakeWords.map((name) => {
              const meta = displayMeta(name);
              return (
                <span key={name} className="inline-flex items-center gap-1.5">
                  <span
                    className="inline-block h-2 w-2 rounded-full"
                    style={{ backgroundColor: meta.color }}
                  />
                  {meta.title}
                </span>
              );
            })}
          </div>
        </div>
        <WakeWordTimelineCanvas
          wakeWords={wakeWords}
          history={history}
          threshold={threshold}
        />

        {events.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2">
            {events.map((ev) => {
              const meta = displayMeta(ev.wakeWord);
              return (
                <span
                  key={ev.id}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-brand/30 bg-emerald-brand/10 px-2.5 py-1 font-mono text-xs text-emerald-brand"
                >
                  <Bell className="h-3 w-3" />
                  {meta.title} · {(ev.score * 100).toFixed(1)}% ({ev.timeLabel})
                </span>
              );
            })}
          </div>
        )}
      </div>

      {/* Telemetry row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Per 80ms Step", zh: "80ms 单帧耗时" })}
          value={metrics.perStep}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Throughput", zh: "实时倍率" })}
          value={metrics.xrt}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Detections", zh: "触发次数" })}
          value={metrics.detections}
        />
        <TelemetryChip
          label={t({ en: "Bundled Model", zh: "三词合一模型" })}
          value={metrics.modelSize}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "WASM Runtime", zh: "WASM 引擎" })}
          value={metrics.engine}
        />
      </div>
    </div>
  );
}
