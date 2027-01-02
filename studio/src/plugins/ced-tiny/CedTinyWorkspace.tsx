import {
  AudioLines,
  Loader2,
  Mic,
  MicOff,
  Play,
  Radio,
  Sparkles,
  Upload,
  Volume2,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { computeRms, decodeAudioBlobTo16k, resampleTo16k } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface AudioEventPrediction {
  id: number;
  label: string;
  score: number;
}

interface WasmCedTinyHandle {
  readonly sample_rate: number;
  readonly num_classes: number;
  classify_pcm(pcm16k: Float32Array, topK: number): string;
  extract_mel(pcm16k: Float32Array): Float32Array;
  free(): void;
}

interface WasmCedTinyClass {
  new (cedBytes: Uint8Array): WasmCedTinyHandle;
  capabilities_json(): string;
}

interface WasmCedTinyModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmCedTiny: WasmCedTinyClass;
}

const SAMPLE_RATE = 16_000;
const N_MELS = 64;
const TOP_K = 10;

const DEMO_WAVS = [
  { id: "en", label: { en: "EN Speech", zh: "英文语音" }, url: "./samples/en_demo.wav" },
  { id: "zh", label: { en: "ZH Speech", zh: "中文语音" }, url: "./samples/zh_demo.wav" },
  { id: "cs", label: { en: "Mix Speech", zh: "中英混合" }, url: "./samples/cs_demo.wav" },
];

type SynthPresetKind = "sine" | "chord" | "siren" | "rain";

const SYNTH_PRESETS: readonly { id: SynthPresetKind; label: { en: string; zh: string } }[] = [
  { id: "sine", label: { en: "440 Hz Sine", zh: "440 Hz 纯音" } },
  { id: "chord", label: { en: "Piano Chord", zh: "钢琴和弦" } },
  { id: "siren", label: { en: "Alarm Siren", zh: "警报声" } },
  { id: "rain", label: { en: "Rain / Noise", zh: "雨声白噪" } },
];

function synthesizePreset(kind: SynthPresetKind, durSec = 2.0): Float32Array {
  const n = Math.round(durSec * SAMPLE_RATE);
  const pcm = new Float32Array(n);

  if (kind === "sine") {
    for (let i = 0; i < n; i++) {
      pcm[i] = 0.32 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
    }
    return pcm;
  }

  if (kind === "chord") {
    const notes = [
      { start: 0.0, freq: 261.63 },
      { start: 0.32, freq: 329.63 },
      { start: 0.64, freq: 392.0 },
      { start: 0.96, freq: 523.25 },
    ];
    for (let i = 0; i < n; i++) {
      const t = i / SAMPLE_RATE;
      let s = 0;
      for (const note of notes) {
        if (t >= note.start) {
          const dt = t - note.start;
          const env = Math.exp(-2.3 * dt) * Math.min(1, dt / 0.01);
          s +=
            env *
            (0.55 * Math.sin(2 * Math.PI * note.freq * dt) +
              0.28 * Math.sin(2 * Math.PI * 2 * note.freq * dt) +
              0.12 * Math.sin(2 * Math.PI * 3 * note.freq * dt));
        }
      }
      pcm[i] = s * 0.28;
    }
    return pcm;
  }

  if (kind === "siren") {
    let phase = 0;
    for (let i = 0; i < n; i++) {
      const t = i / SAMPLE_RATE;
      const freq = 720 + 360 * Math.sin(2 * Math.PI * 1.4 * t);
      phase += (2 * Math.PI * freq) / SAMPLE_RATE;
      pcm[i] = (0.3 * Math.sin(phase) + 0.08 * Math.sin(3 * phase)) * 0.8;
    }
    return pcm;
  }

  // Softly low-pass filtered deterministic rain / ambient noise
  let seed = 20270101;
  let lp = 0;
  for (let i = 0; i < n; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const white = (seed / 0xffffffff) * 2 - 1;
    lp = 0.72 * lp + 0.28 * white;
    pcm[i] = lp * 0.35;
  }
  return pcm;
}

/** Maps normalized mel energy `[0, 1]` to an inferno-inspired RGB color. */
function melColor(norm01: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, norm01));
  if (x < 0.25) {
    const u = x / 0.25;
    return [Math.round(14 + 62 * u), Math.round(12 + 14 * u), Math.round(28 + 86 * u)];
  }
  if (x < 0.55) {
    const u = (x - 0.25) / 0.3;
    return [Math.round(76 + 132 * u), Math.round(26 + 38 * u), Math.round(114 - 22 * u)];
  }
  if (x < 0.82) {
    const u = (x - 0.55) / 0.27;
    return [Math.round(208 + 42 * u), Math.round(64 + 106 * u), Math.round(92 - 64 * u)];
  }
  const u = (x - 0.82) / 0.18;
  return [Math.round(250 + 5 * u), Math.round(170 + 80 * u), Math.round(28 + 160 * u)];
}

function SpectrogramCanvas({ mel, nFrames }: { mel: Float32Array | null; nFrames: number }) {
  const { t } = usePrefs();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const w = Math.max(64, Math.min(480, nFrames > 0 ? nFrames : 200));
    const h = N_MELS;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!mel || nFrames <= 0 || mel.length < N_MELS * nFrames) {
      ctx.fillStyle = "#111218";
      ctx.fillRect(0, 0, w, h);
      return;
    }

    // Dynamic range [-75 dB, +25 dB] (typical for CED 10*log10 power mel)
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < N_MELS * nFrames; i++) {
      const v = mel[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const minDb = Math.max(lo, hi - 80);
    const span = Math.max(12, hi - minDb);

    const img = ctx.createImageData(w, h);
    const pixels = img.data;
    for (let y = 0; y < h; y++) {
      const melBin = h - 1 - y; // high frequency on top
      const rowOff = melBin * nFrames;
      for (let x = 0; x < w; x++) {
        const frameIdx = Math.min(nFrames - 1, Math.floor((x / w) * nFrames));
        const norm = (mel[rowOff + frameIdx] - minDb) / span;
        const [r, g, b] = melColor(norm);
        const p = (y * w + x) * 4;
        pixels[p] = r;
        pixels[p + 1] = g;
        pixels[p + 2] = b;
        pixels[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [mel, nFrames]);

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[11px] text-ink-muted">
        <span>{t({ en: "64-Bin HTK Log-Mel Spectrogram (0–8 kHz)", zh: "64 维 HTK Log-Mel 频谱图 (0–8 kHz)" })}</span>
        <span className="font-mono text-ink-faint">
          {nFrames > 0 ? `${N_MELS}×${nFrames} (${(nFrames * 0.01).toFixed(2)}s)` : "—"}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        className="h-[112px] w-full rounded-xl border border-hairline bg-[#111218]"
        style={{ imageRendering: "auto" }}
      />
    </div>
  );
}

export function CedTinyWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading WASM + 3.13 MiB Q4 CED-Tiny weights...");
  const [simdTier, setSimdTier] = useState("—");
  const [numClasses, setNumClasses] = useState(527);
  const [windowSec, setWindowSec] = useState<1.5 | 2.0>(2.0);
  const [isLive, setIsLive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [sourceLabel, setSourceLabel] = useState("");
  const [pcm, setPcm] = useState<Float32Array | null>(null);
  const [mel, setMel] = useState<Float32Array | null>(null);
  const [melFrames, setMelFrames] = useState(0);
  const [predictions, setPredictions] = useState<AudioEventPrediction[]>([]);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [rmsLevel, setRmsLevel] = useState(0);

  const engineRef = useRef<WasmCedTinyHandle | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const ringRef = useRef<Float32Array>(new Float32Array(SAMPLE_RATE * 2));
  const ringWriteRef = useRef(0);
  const ringFilledRef = useRef(0);
  const radarTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const playCtxRef = useRef<AudioContext | null>(null);

  const runClassification = useCallback((clip: Float32Array, label: string) => {
    const eng = engineRef.current;
    if (!eng || clip.length === 0) return;
    const t0 = performance.now();
    const rawJson = eng.classify_pcm(clip, TOP_K);
    const dt = performance.now() - t0;
    const melBuf = eng.extract_mel(clip);
    const parsed = JSON.parse(rawJson) as AudioEventPrediction[];
    setPcm(clip);
    setMel(melBuf);
    setMelFrames(Math.floor(melBuf.length / N_MELS));
    setPredictions(parsed);
    setLatencyMs(dt);
    setRmsLevel(computeRms(clip));
    setSourceLabel(label);
  }, []);

  const classifyAsync = useCallback(
    (clip: Float32Array, label: string) => {
      setBusy(true);
      setTimeout(() => {
        runClassification(clip, label);
        setBusy(false);
      }, 10);
    },
    [runClassification],
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/ced_tiny_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/ced_tiny_core_bg.wasm", window.location.href).href,
          new URL("./vendor/ced_tiny_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmCedTinyModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/ced_tiny_q4.ced", {
          label: "CED-Tiny Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const handle = new mod.WasmCedTiny(bytes);
        engineRef.current = handle;
        setNumClasses(handle.num_classes);
        const caps = JSON.parse(mod.WasmCedTiny.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "Relaxed-SIMD (SDOT)"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        setSimdTier(tierLabel);
        setStatus("ready");
        setStatusMsg(
          `Ready · 3.13 MiB Q4 .ced · ${handle.num_classes} AudioSet classes · ${tierLabel}`,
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

  const stopLiveMic = useCallback(() => {
    if (radarTimerRef.current) {
      clearInterval(radarTimerRef.current);
      radarTimerRef.current = null;
    }
    micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    micStreamRef.current = null;
    void micCtxRef.current?.close();
    micCtxRef.current = null;
    setIsLive(false);
  }, []);

  useEffect(() => () => stopLiveMic(), [stopLiveMic]);

  const toggleLiveMic = useCallback(async () => {
    if (isLive) {
      stopLiveMic();
      return;
    }
    const winSamples = Math.round(windowSec * SAMPLE_RATE);
    ringRef.current = new Float32Array(winSamples);
    ringWriteRef.current = 0;
    ringFilledRef.current = 0;

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);

    proc.onaudioprocess = (ev) => {
      const chunk = resampleTo16k(ev.inputBuffer.getChannelData(0), ctx.sampleRate);
      const ring = ringRef.current;
      const cap = ring.length;
      let wp = ringWriteRef.current;
      for (let i = 0; i < chunk.length; i++) {
        ring[wp] = chunk[i];
        wp = (wp + 1) % cap;
      }
      ringWriteRef.current = wp;
      ringFilledRef.current = Math.min(cap, ringFilledRef.current + chunk.length);
    };

    src.connect(proc);
    proc.connect(ctx.destination);
    micStreamRef.current = stream;
    micCtxRef.current = ctx;
    setIsLive(true);

    radarTimerRef.current = setInterval(() => {
      const filled = ringFilledRef.current;
      if (filled < SAMPLE_RATE * 0.5) return;
      const ring = ringRef.current;
      const cap = ring.length;
      const wp = ringWriteRef.current;
      const snap = new Float32Array(filled);
      const start = (wp - filled + cap) % cap;
      const firstLen = Math.min(filled, cap - start);
      snap.set(ring.subarray(start, start + firstLen), 0);
      if (firstLen < filled) {
        snap.set(ring.subarray(0, filled - firstLen), firstLen);
      }
      runClassification(snap, `Live Mic (${windowSec.toFixed(1)}s window)`);
    }, 380);
  }, [isLive, runClassification, stopLiveMic, windowSec]);

  const handleUpload = useCallback(
    async (file: File) => {
      stopLiveMic();
      const { pcm16k } = await decodeAudioBlobTo16k(await file.arrayBuffer());
      classifyAsync(pcm16k, file.name);
    },
    [classifyAsync, stopLiveMic],
  );

  const handleSample = useCallback(
    async (url: string, label: string) => {
      stopLiveMic();
      const res = await fetch(url);
      if (!res.ok) return;
      const { pcm16k } = await decodeAudioBlobTo16k(await res.arrayBuffer());
      classifyAsync(pcm16k, label);
    },
    [classifyAsync, stopLiveMic],
  );

  const handleSynth = useCallback(
    (kind: SynthPresetKind, label: string) => {
      stopLiveMic();
      classifyAsync(synthesizePreset(kind, windowSec), label);
    },
    [classifyAsync, stopLiveMic, windowSec],
  );

  const playCurrent = useCallback(() => {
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

  const topEvent = predictions[0] ?? null;

  return (
    <div className="space-y-5">
      {/* Status & Live Controls */}
      <div className="rounded-2xl border border-hairline bg-surface p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          {status === "loading" ? (
            <Loader2 className="h-4 w-4 animate-spin text-accent" />
          ) : isLive ? (
            <Radio className="h-4 w-4 animate-pulse text-emerald-brand" />
          ) : (
            <AudioLines className="h-4 w-4 text-emerald-brand" />
          )}
          <span className="text-xs font-mono text-ink-muted">{statusMsg}</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center rounded-xl border border-hairline bg-surface-soft p-0.5 text-[11px]">
            {([1.5, 2.0] as const).map((sec) => (
              <button
                key={sec}
                type="button"
                disabled={isLive}
                onClick={() => setWindowSec(sec)}
                className={`rounded-lg px-2.5 py-1 font-mono transition ${
                  windowSec === sec
                    ? "bg-surface text-ink shadow-sm"
                    : "text-ink-muted hover:text-ink"
                } disabled:opacity-50`}
              >
                {sec.toFixed(1)}s
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={status !== "ready" || busy}
            onClick={() => void toggleLiveMic()}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-medium transition ${
              isLive
                ? "bg-red-500 text-white"
                : "bg-accent text-white hover:opacity-90 disabled:opacity-40"
            }`}
          >
            {isLive ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
            {isLive
              ? t({ en: "Stop Live Radar", zh: "停止实时雷达" })
              : t({ en: "Live Mic Radar", zh: "实时麦克风雷达" })}
          </button>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-1.5 text-xs font-medium text-ink hover:border-accent/60">
            <Upload className="h-3.5 w-3.5" />
            {t({ en: "Upload Audio", zh: "上传音频" })}
            <input
              type="file"
              accept="audio/*"
              disabled={status !== "ready" || busy}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUpload(f);
                e.target.value = "";
              }}
            />
          </label>

          <button
            type="button"
            disabled={!pcm || pcm.length === 0}
            onClick={playCurrent}
            className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft px-2.5 py-1.5 text-xs text-ink hover:border-accent/60 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            {t({ en: "Play", zh: "试听" })}
          </button>
        </div>
      </div>

      {/* Telemetry Row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Top Audio Event", zh: "主识别事件" })}
          value={topEvent ? topEvent.label : "—"}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Confidence", zh: "置信度" })}
          value={topEvent ? `${(topEvent.score * 100).toFixed(1)}%` : "—"}
          accent={topEvent && topEvent.score >= 0.4 ? "accent" : undefined}
        />
        <TelemetryChip
          label={t({ en: "WASM Latency", zh: "推理耗时" })}
          value={latencyMs !== null ? `${latencyMs.toFixed(0)} ms` : "—"}
        />
        <TelemetryChip
          label={t({ en: "Taxonomy", zh: "分类体系" })}
          value={`${numClasses} AudioSet`}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "WASM Engine", zh: "WASM 后端" })}
          value={simdTier}
          accent="emerald"
        />
      </div>

      {/* Presets Strip */}
      <div className="rounded-2xl border border-hairline bg-surface p-3.5 flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-ink-muted mr-1">
          <Sparkles className="h-3.5 w-3.5 text-accent" />
          {t({ en: "Quick Presets:", zh: "快捷示例:" })}
        </span>
        {DEMO_WAVS.map((d) => (
          <button
            key={d.id}
            type="button"
            disabled={status !== "ready" || busy}
            onClick={() => void handleSample(d.url, t(d.label))}
            className="rounded-lg border border-hairline bg-surface-soft/70 px-2.5 py-1 text-xs text-ink-muted hover:border-emerald-brand/60 hover:text-ink disabled:opacity-40"
          >
            {t(d.label)}
          </button>
        ))}
        <span className="mx-1 h-4 w-px bg-hairline" />
        {SYNTH_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            disabled={status !== "ready" || busy}
            onClick={() => handleSynth(p.id, t(p.label))}
            className="rounded-lg border border-hairline bg-surface-soft/70 px-2.5 py-1 text-xs text-ink-muted hover:border-accent/60 hover:text-ink disabled:opacity-40"
          >
            {t(p.label)}
          </button>
        ))}
      </div>

      {/* Main Content: Top-10 Probability Chart + Acoustic Preview */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
        {/* Top-10 AudioSet Bar Chart */}
        <div className="lg:col-span-3 rounded-2xl border border-hairline bg-surface p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Volume2 className="h-4 w-4 text-accent" />
              <h3 className="text-sm font-semibold text-ink">
                {t({ en: "Top-10 AudioSet Event Probabilities", zh: "Top-10 AudioSet 声音事件概率" })}
              </h3>
            </div>
            {sourceLabel && (
              <span className="rounded-md bg-surface-soft px-2 py-0.5 font-mono text-[11px] text-ink-muted">
                {sourceLabel}
              </span>
            )}
          </div>

          {predictions.length === 0 ? (
            <div className="flex h-[260px] flex-col items-center justify-center rounded-xl border border-dashed border-hairline text-center px-4">
              <Radio className="h-7 w-7 text-ink-faint mb-2" />
              <p className="text-xs text-ink-muted">
                {t({
                  en: "Start the Live Mic Radar, upload an audio file, or pick a preset above to classify 527 AudioSet sound events.",
                  zh: "点击「实时麦克风雷达」、上传音频或选择上方示例，即刻识别 527 类环境与人声事件。",
                })}
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              {predictions.map((item, idx) => {
                const pct = Math.max(0, Math.min(100, item.score * 100));
                const isPrimary = idx === 0;
                const isStrong = item.score >= 0.3;
                return (
                  <div key={item.id} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="w-8 font-mono text-[10px] text-ink-faint">#{item.id}</span>
                        <span
                          className={`truncate ${
                            isPrimary ? "font-semibold text-ink" : "text-ink-muted"
                          }`}
                        >
                          {item.label}
                        </span>
                      </div>
                      <span
                        className={`font-mono text-xs tabular-nums ${
                          isPrimary
                            ? "font-bold text-emerald-brand"
                            : isStrong
                              ? "text-accent"
                              : "text-ink-muted"
                        }`}
                      >
                        {pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-surface-soft">
                      <div
                        className={`h-full rounded-full transition-all duration-200 ${
                          isPrimary
                            ? "bg-emerald-brand"
                            : isStrong
                              ? "bg-accent"
                              : "bg-metal-brand/70"
                        }`}
                        style={{ width: `${Math.max(1.5, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Spectrogram + Waveform Preview */}
        <div className="lg:col-span-2 rounded-2xl border border-hairline bg-surface p-4 flex flex-col justify-between space-y-4">
          <SpectrogramCanvas mel={mel} nFrames={melFrames} />

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-ink-muted">
              <span>{t({ en: "16 kHz Mono Waveform", zh: "16 kHz 单声道波形" })}</span>
              <span className="font-mono text-ink-faint">
                {pcm ? `${(pcm.length / SAMPLE_RATE).toFixed(2)}s · RMS ${rmsLevel.toFixed(3)}` : "—"}
              </span>
            </div>
            <WaveformCanvas pcm={pcm} active={isLive} height={82} />
          </div>

          <div className="rounded-xl border border-hairline/70 bg-surface-soft/50 p-3 text-[11px] text-ink-muted leading-relaxed">
            {t({
              en: "Runs 100% locally via pure-Rust WASM SIMD128 / Relaxed-SIMD SDOT: 64-bin HTK Log-Mel -> 16×16 Audio ViT (12 layers, Q4-group64) -> 527 independent Sigmoid AudioSet probabilities.",
              zh: "100% 离线运行于纯 Rust WASM SIMD128 / Relaxed-SIMD SDOT：64 维 HTK Log-Mel → 16×16 Audio ViT（12 层 Q4-group64）→ 527 类独立 Sigmoid 声音事件概率。",
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
