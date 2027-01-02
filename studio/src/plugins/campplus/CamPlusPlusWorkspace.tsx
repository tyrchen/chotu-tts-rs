import {
  CheckCircle2,
  Fingerprint,
  Loader2,
  Mic,
  MicOff,
  Play,
  ShieldAlert,
  Sparkles,
  Upload,
  Users,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { concatFloat32, decodeAudioBlobTo16k, resampleTo16k } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmCamPlusPlusHandle {
  readonly sample_rate: number;
  readonly embedding_dim: number;
  extract_embedding(pcm16k: Float32Array): Float32Array;
  free(): void;
}

interface WasmCamPlusPlusClass {
  new (campBytes: Uint8Array): WasmCamPlusPlusHandle;
  capabilities_json(): string;
  cosine_similarity(a: Float32Array, b: Float32Array): number;
}

interface WasmCamPlusPlusModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmCamPlusPlus: WasmCamPlusPlusClass;
}

interface SpeakerSlotState {
  label: string;
  pcm: Float32Array | null;
  embedding: Float32Array | null;
  latencyMs: number | null;
  durationSec: number | null;
}

const SAMPLE_RATE = 16_000;

interface SyntheticVoiceSpec {
  id: string;
  label: { en: string; zh: string };
  f0: number;
  f1: number;
  f2: number;
  f3: number;
  syllRate: number;
  phaseOffset: number;
}

const SYNTHETIC_VOICES: readonly SyntheticVoiceSpec[] = [
  {
    id: "baritone-1",
    label: { en: "Baritone A", zh: "男中音 A" },
    f0: 112,
    f1: 460,
    f2: 1260,
    f3: 2420,
    syllRate: 3.3,
    phaseOffset: 0.0,
  },
  {
    id: "baritone-2",
    label: { en: "Baritone A (Clip 2)", zh: "男中音 A (片段2)" },
    f0: 114,
    f1: 468,
    f2: 1275,
    f3: 2435,
    syllRate: 3.5,
    phaseOffset: 1.1,
  },
  {
    id: "soprano",
    label: { en: "Soprano B", zh: "女高音 B" },
    f0: 258,
    f1: 920,
    f2: 2620,
    f3: 3680,
    syllRate: 4.8,
    phaseOffset: 2.3,
  },
];

const DEMO_WAVS = [
  { id: "en", label: { en: "EN Sample", zh: "英文样例" }, url: "./samples/en_demo.wav" },
  { id: "zh", label: { en: "ZH Sample", zh: "中文样例" }, url: "./samples/zh_demo.wav" },
  { id: "cs", label: { en: "Mix Sample", zh: "中英样例" }, url: "./samples/cs_demo.wav" },
];

function synthesizeVoice(spec: SyntheticVoiceSpec, durSec = 2.6): Float32Array {
  const n = Math.round(durSec * SAMPLE_RATE);
  const pcm = new Float32Array(n);
  let p0 = spec.phaseOffset;
  let p1 = spec.phaseOffset * 1.6;
  let p2 = spec.phaseOffset * 2.1;
  let p3 = spec.phaseOffset * 2.9;

  for (let i = 0; i < n; i++) {
    const t = i / SAMPLE_RATE;
    const f0 = spec.f0 + 9 * Math.sin(2 * Math.PI * 1.4 * t + spec.phaseOffset);
    const f1 = spec.f1 + 85 * Math.sin(2 * Math.PI * 2.2 * t);
    const f2 = spec.f2 + 150 * Math.cos(2 * Math.PI * 1.7 * t);
    p0 += (2 * Math.PI * f0) / SAMPLE_RATE;
    p1 += (2 * Math.PI * f1) / SAMPLE_RATE;
    p2 += (2 * Math.PI * f2) / SAMPLE_RATE;
    p3 += (2 * Math.PI * spec.f3) / SAMPLE_RATE;

    const env =
      0.25 + 0.75 * Math.pow(0.5 + 0.5 * Math.sin(2 * Math.PI * spec.syllRate * t), 1.5);
    const fadeIn = Math.min(1, t / 0.06);
    const fadeOut = Math.min(1, Math.max(0, (durSec - t) / 0.08));
    const voice =
      0.42 * Math.sin(p0) +
      0.24 * Math.sin(2 * p0) +
      0.18 * Math.sin(p1) +
      0.11 * Math.sin(p2) +
      0.05 * Math.sin(p3);
    pcm[i] = voice * env * fadeIn * fadeOut * 0.42;
  }
  return pcm;
}

/** Maps a signed embedding value (typically `[-0.15, 0.15]` for 512-dim unit norm) to diverging RGB. */
function divergingColor(val: number, scale: number): [number, number, number] {
  const x = Math.max(-1, Math.min(1, val / scale));
  if (x >= 0) {
    // Slate-dark -> Warm coral/amber
    return [
      Math.round(28 + 218 * x),
      Math.round(32 + 110 * x),
      Math.round(44 + 45 * x),
    ];
  }
  const u = -x;
  // Slate-dark -> Electric cyan/emerald
  return [
    Math.round(28 + 16 * u),
    Math.round(32 + 178 * u),
    Math.round(44 + 195 * u),
  ];
}

function SimilarityGauge({
  similarity,
  threshold,
  hasResult,
}: {
  similarity: number;
  threshold: number;
  hasResult: boolean;
}) {
  const { t } = usePrefs();
  const clamped = Math.max(0, Math.min(1, similarity));
  const isSame = similarity >= threshold;
  const r = 74;
  const cx = 100;
  const cy = 94;
  const arcLen = Math.PI * r;
  const dashOffset = arcLen * (1 - (hasResult ? clamped : 0));

  const thAngle = Math.PI * (1 - Math.max(0, Math.min(1, threshold)));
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
          stroke={hasResult ? (isSame ? "#10b981" : "#d97757") : "transparent"}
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
          {hasResult ? `${(similarity * 100).toFixed(1)}%` : "—"}
        </text>
        <text
          x={cx}
          y={cy + 2}
          textAnchor="middle"
          className="fill-ink-muted text-[10px] uppercase tracking-wider"
        >
          {t({ en: "Cosine Similarity", zh: "余弦相似度" })}
        </text>
      </svg>

      <div className="mt-1 flex items-center gap-2">
        {hasResult ? (
          isSame ? (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-brand/15 px-3 py-1 text-xs font-semibold text-emerald-brand">
              <CheckCircle2 className="h-3.5 w-3.5" />
              {t({ en: "SAME SPEAKER · Verified Match", zh: "同一说话人 · 声纹匹配" })}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-accent/15 px-3 py-1 text-xs font-semibold text-accent">
              <ShieldAlert className="h-3.5 w-3.5" />
              {t({ en: "DIFFERENT SPEAKER · Distinct Voice", zh: "不同说话人 · 声纹不匹配" })}
            </span>
          )
        ) : (
          <span className="rounded-full bg-surface px-3 py-1 text-xs text-ink-faint">
            {t({ en: "Load or record both clips to compare", zh: "请为 A/B 两侧分别加载或录制语音" })}
          </span>
        )}
      </div>
    </div>
  );
}

function VoiceprintHeatmap({
  embA,
  embB,
  dim,
}: {
  embA: Float32Array | null;
  embB: Float32Array | null;
  dim: number;
}) {
  const { t } = usePrefs();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const cols = dim >= 256 ? 32 : 16;
    const rows = Math.max(1, Math.ceil(dim / cols));
    const cell = 8;
    const gap = 14;
    const panelW = cols * cell;
    const panelH = rows * cell;
    const totalW = panelW * 2 + gap;
    canvas.width = totalW;
    canvas.height = panelH;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#111218";
    ctx.fillRect(0, 0, totalW, panelH);

    const scale = Math.max(0.08, 2.2 / Math.sqrt(Math.max(1, dim)));

    const drawGrid = (emb: Float32Array | null, xOff: number) => {
      for (let i = 0; i < dim; i++) {
        const r = Math.floor(i / cols);
        const c = i % cols;
        if (!emb || i >= emb.length) {
          ctx.fillStyle = "#1c1f2b";
        } else {
          const [cr, cg, cb] = divergingColor(emb[i], scale);
          ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
        }
        ctx.fillRect(xOff + c * cell, r * cell, cell - 1, cell - 1);
      }
    };

    drawGrid(embA, 0);
    drawGrid(embB, panelW + gap);
  }, [embA, embB, dim]);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-ink-muted">
        <span>{t({ en: `Speaker A (${dim}-dim)`, zh: `说话人 A (${dim} 维)` })}</span>
        <span className="font-mono text-[11px] text-ink-faint">
          {t({ en: "Unit L2-Normalized Voiceprint Heatmap", zh: "单位 L2 归一化声纹热力图" })}
        </span>
        <span>{t({ en: `Speaker B (${dim}-dim)`, zh: `说话人 B (${dim} 维)` })}</span>
      </div>
      <canvas
        ref={canvasRef}
        className="w-full rounded-xl border border-hairline bg-[#111218] p-2"
        style={{ imageRendering: "pixelated" }}
      />
    </div>
  );
}

const EMPTY_SLOT: SpeakerSlotState = {
  label: "",
  pcm: null,
  embedding: null,
  latencyMs: null,
  durationSec: null,
};

export function CamPlusPlusWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading WASM + 7.20 MiB INT8 CAM++ weights...");
  const [embeddingDim, setEmbeddingDim] = useState(512);
  const [simdTier, setSimdTier] = useState("—");
  const [threshold, setThreshold] = useState(0.45);
  const [slotA, setSlotA] = useState<SpeakerSlotState>(EMPTY_SLOT);
  const [slotB, setSlotB] = useState<SpeakerSlotState>(EMPTY_SLOT);
  const [recordingSlot, setRecordingSlot] = useState<"A" | "B" | null>(null);
  const [recSeconds, setRecSeconds] = useState(0);
  const [busySlot, setBusySlot] = useState<"A" | "B" | null>(null);

  const engineRef = useRef<WasmCamPlusPlusHandle | null>(null);
  const wasmClassRef = useRef<WasmCamPlusPlusClass | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micChunksRef = useRef<Float32Array[]>([]);
  const recTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const playCtxRef = useRef<AudioContext | null>(null);

  const extractIntoSlot = useCallback(
    (slot: "A" | "B", pcm16k: Float32Array, label: string) => {
      const eng = engineRef.current;
      if (!eng) return;
      setBusySlot(slot);
      setTimeout(() => {
        const t0 = performance.now();
        const emb = eng.extract_embedding(pcm16k);
        const latencyMs = performance.now() - t0;
        const next: SpeakerSlotState = {
          label,
          pcm: pcm16k,
          embedding: emb,
          latencyMs,
          durationSec: pcm16k.length / SAMPLE_RATE,
        };
        if (slot === "A") setSlotA(next);
        else setSlotB(next);
        setBusySlot(null);
      }, 10);
    },
    [],
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/campplus_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/campplus_core_bg.wasm", window.location.href).href,
          new URL("./vendor/campplus_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmCamPlusPlusModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/campplus_voxceleb_i8.camp", {
          label: "CAM++ INT8",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const handle = new mod.WasmCamPlusPlus(bytes);
        engineRef.current = handle;
        wasmClassRef.current = mod.WasmCamPlusPlus;
        setEmbeddingDim(handle.embedding_dim);
        const caps = JSON.parse(mod.WasmCamPlusPlus.capabilities_json()) as {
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
          `Ready · 7.20 MiB INT8 .camp · ${handle.embedding_dim}-dim voiceprint · ${tierLabel}`,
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

  const stopRecording = useCallback(
    (slot: "A" | "B" | null, analyze: boolean) => {
      if (recTimerRef.current) {
        clearInterval(recTimerRef.current);
        recTimerRef.current = null;
      }
      micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
      micStreamRef.current = null;
      void micCtxRef.current?.close();
      micCtxRef.current = null;
      setRecordingSlot(null);
      setRecSeconds(0);

      if (analyze && slot && micChunksRef.current.length > 0) {
        const joined = concatFloat32(micChunksRef.current);
        micChunksRef.current = [];
        extractIntoSlot(slot, joined, `Mic Recording (${slot})`);
      } else {
        micChunksRef.current = [];
      }
    },
    [extractIntoSlot],
  );

  useEffect(() => () => stopRecording(null, false), [stopRecording]);

  const toggleRecord = useCallback(
    async (slot: "A" | "B") => {
      if (recordingSlot === slot) {
        stopRecording(slot, true);
        return;
      }
      if (recordingSlot) {
        stopRecording(null, false);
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
      setRecordingSlot(slot);
      setRecSeconds(0);
      recTimerRef.current = setInterval(() => {
        const s = (performance.now() - startedAt) / 1000;
        setRecSeconds(s);
        if (s >= 8.0) {
          stopRecording(slot, true);
        }
      }, 100);
    },
    [recordingSlot, stopRecording],
  );

  const handleUpload = useCallback(
    async (slot: "A" | "B", file: File) => {
      stopRecording(null, false);
      const { pcm16k } = await decodeAudioBlobTo16k(await file.arrayBuffer());
      extractIntoSlot(slot, pcm16k, file.name);
    },
    [extractIntoSlot, stopRecording],
  );

  const handleSample = useCallback(
    async (slot: "A" | "B", url: string, label: string) => {
      stopRecording(null, false);
      const res = await fetch(url);
      if (!res.ok) return;
      const { pcm16k } = await decodeAudioBlobTo16k(await res.arrayBuffer());
      extractIntoSlot(slot, pcm16k, label);
    },
    [extractIntoSlot, stopRecording],
  );

  const runPresetPair = useCallback(
    (mode: "same" | "different") => {
      const eng = engineRef.current;
      if (!eng) return;
      stopRecording(null, false);
      const specA = SYNTHETIC_VOICES[0];
      const specB = mode === "same" ? SYNTHETIC_VOICES[1] : SYNTHETIC_VOICES[2];
      const pcmA = synthesizeVoice(specA);
      const pcmB = synthesizeVoice(specB);

      setBusySlot("A");
      setTimeout(() => {
        const t0 = performance.now();
        const embA = eng.extract_embedding(pcmA);
        const latA = performance.now() - t0;
        const t1 = performance.now();
        const embB = eng.extract_embedding(pcmB);
        const latB = performance.now() - t1;
        setSlotA({
          label: specA.label.en,
          pcm: pcmA,
          embedding: embA,
          latencyMs: latA,
          durationSec: pcmA.length / SAMPLE_RATE,
        });
        setSlotB({
          label: specB.label.en,
          pcm: pcmB,
          embedding: embB,
          latencyMs: latB,
          durationSec: pcmB.length / SAMPLE_RATE,
        });
        setBusySlot(null);
      }, 10);
    },
    [stopRecording],
  );

  const playAudio = useCallback((pcm: Float32Array | null) => {
    if (!pcm || pcm.length === 0) return;
    const ctx = playCtxRef.current ?? new AudioContext({ sampleRate: SAMPLE_RATE });
    playCtxRef.current = ctx;
    const ab = ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
    ab.getChannelData(0).set(pcm);
    const node = ctx.createBufferSource();
    node.buffer = ab;
    node.connect(ctx.destination);
    node.start();
  }, []);

  const hasBoth =
    slotA.embedding !== null &&
    slotA.embedding.length > 0 &&
    slotB.embedding !== null &&
    slotB.embedding.length > 0;
  const similarity =
    hasBoth && wasmClassRef.current && slotA.embedding && slotB.embedding
      ? wasmClassRef.current.cosine_similarity(slotA.embedding, slotB.embedding)
      : 0;

  const renderSlotCard = (slot: "A" | "B", state: SpeakerSlotState) => {
    const isRec = recordingSlot === slot;
    const isBusy = busySlot === slot;
    return (
      <div className="rounded-2xl border border-hairline bg-surface p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded-lg bg-accent/15 font-mono text-xs font-bold text-accent">
              {slot}
            </span>
            <h3 className="text-sm font-semibold text-ink">
              {t({ en: `Speaker ${slot}`, zh: `说话人 ${slot}` })}
            </h3>
            {state.label && (
              <span className="truncate max-w-[140px] rounded-md bg-surface-soft px-2 py-0.5 text-[11px] text-ink-muted">
                {state.label}
              </span>
            )}
          </div>
          {state.latencyMs !== null && (
            <span className="font-mono text-xs text-emerald-brand">
              {state.latencyMs.toFixed(0)} ms
            </span>
          )}
        </div>

        <WaveformCanvas pcm={state.pcm} active={isRec} height={72} />

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={status !== "ready" || isBusy}
            onClick={() => void toggleRecord(slot)}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium transition ${
              isRec
                ? "bg-red-500 text-white"
                : "bg-accent text-white hover:opacity-90 disabled:opacity-40"
            }`}
          >
            {isRec ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
            {isRec
              ? `${t({ en: "Stop", zh: "停止" })} (${recSeconds.toFixed(1)}s)`
              : t({ en: "Record", zh: "录音" })}
          </button>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-1.5 text-xs font-medium text-ink hover:border-accent/60">
            <Upload className="h-3.5 w-3.5" />
            {t({ en: "Upload", zh: "上传" })}
            <input
              type="file"
              accept="audio/*"
              disabled={status !== "ready" || isBusy}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUpload(slot, f);
                e.target.value = "";
              }}
            />
          </label>

          <button
            type="button"
            disabled={!state.pcm}
            onClick={() => playAudio(state.pcm)}
            className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft px-2.5 py-1.5 text-xs text-ink hover:border-accent/60 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            {state.durationSec !== null ? `${state.durationSec.toFixed(1)}s` : "Play"}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 pt-1 border-t border-hairline/70">
          {SYNTHETIC_VOICES.map((v) => (
            <button
              key={v.id}
              type="button"
              disabled={status !== "ready" || isBusy}
              onClick={() => extractIntoSlot(slot, synthesizeVoice(v), t(v.label))}
              className="rounded-lg border border-hairline bg-surface-soft/60 px-2 py-1 text-[11px] text-ink-muted hover:border-accent/60 hover:text-ink disabled:opacity-40"
            >
              {t(v.label)}
            </button>
          ))}
          {DEMO_WAVS.map((d) => (
            <button
              key={d.id}
              type="button"
              disabled={status !== "ready" || isBusy}
              onClick={() => void handleSample(slot, d.url, t(d.label))}
              className="rounded-lg border border-hairline bg-surface-soft/60 px-2 py-1 text-[11px] text-ink-muted hover:border-emerald-brand/60 hover:text-ink disabled:opacity-40"
            >
              {t(d.label)}
            </button>
          ))}
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-5">
      {/* Header & Quick Pairs */}
      <div className="rounded-2xl border border-hairline bg-surface p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          {status === "loading" ? (
            <Loader2 className="h-4 w-4 animate-spin text-accent" />
          ) : (
            <Fingerprint className="h-4 w-4 text-emerald-brand" />
          )}
          <span className="text-xs font-mono text-ink-muted">{statusMsg}</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={status !== "ready" || busySlot !== null}
            onClick={() => runPresetPair("same")}
            className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-brand/15 px-3 py-1.5 text-xs font-medium text-emerald-brand hover:bg-emerald-brand/25 disabled:opacity-40"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {t({ en: "Try Same Speaker", zh: "测试同人声纹" })}
          </button>
          <button
            type="button"
            disabled={status !== "ready" || busySlot !== null}
            onClick={() => runPresetPair("different")}
            className="inline-flex items-center gap-1.5 rounded-xl bg-accent/15 px-3 py-1.5 text-xs font-medium text-accent hover:bg-accent/25 disabled:opacity-40"
          >
            <Users className="h-3.5 w-3.5" />
            {t({ en: "Try Different Speakers", zh: "测试异人声纹" })}
          </button>
        </div>
      </div>

      {/* Telemetry Row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Cosine Score", zh: "余弦相似度" })}
          value={hasBoth ? similarity.toFixed(4) : "—"}
          accent={hasBoth ? (similarity >= threshold ? "emerald" : "accent") : undefined}
        />
        <TelemetryChip
          label={t({ en: "Voiceprint Dim", zh: "声纹维度" })}
          value={`${embeddingDim}-d L2`}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Clip A Latency", zh: "片段 A 耗时" })}
          value={slotA.latencyMs !== null ? `${slotA.latencyMs.toFixed(0)} ms` : "—"}
        />
        <TelemetryChip
          label={t({ en: "Clip B Latency", zh: "片段 B 耗时" })}
          value={slotB.latencyMs !== null ? `${slotB.latencyMs.toFixed(0)} ms` : "—"}
        />
        <TelemetryChip
          label={t({ en: "WASM Engine", zh: "WASM 后端" })}
          value={simdTier}
          accent="emerald"
        />
      </div>

      {/* Side-by-side Speaker A & B Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {renderSlotCard("A", slotA)}
        {renderSlotCard("B", slotB)}
      </div>

      {/* Similarity Gauge & Voiceprint Heatmap */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="space-y-3">
          <SimilarityGauge similarity={similarity} threshold={threshold} hasResult={hasBoth} />
          <div className="rounded-2xl border border-hairline bg-surface p-3.5 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-ink-muted">
                {t({ en: "Verification Threshold", zh: "判定阈值" })}
              </span>
              <span className="font-mono font-semibold text-ink">
                {(threshold * 100).toFixed(0)}% ({threshold.toFixed(2)})
              </span>
            </div>
            <input
              type="range"
              min={0.15}
              max={0.85}
              step={0.01}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full accent-accent"
            />
          </div>
        </div>

        <div className="lg:col-span-2 rounded-2xl border border-hairline bg-surface p-4 flex flex-col justify-between">
          <VoiceprintHeatmap embA={slotA.embedding} embB={slotB.embedding} dim={embeddingDim} />
        </div>
      </div>
    </div>
  );
}
