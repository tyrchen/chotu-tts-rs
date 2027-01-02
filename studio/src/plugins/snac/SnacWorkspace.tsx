import {
  Check,
  Copy,
  Download,
  FileAudio,
  Loader2,
  Mic,
  MicOff,
  Music,
  Play,
  Radio,
  Sparkles,
  Square,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { computeRms, concatFloat32, encodeWav } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmSnacHandle {
  readonly sample_rate: number;
  encode_pcm(pcm24k: Float32Array): Uint32Array;
  decode_codes(packedCodes: Uint32Array): Float32Array;
  roundtrip_pcm(pcm24k: Float32Array): Float32Array;
  free(): void;
}

interface WasmSnacClass {
  new (snacBytes: Uint8Array): WasmSnacHandle;
  capabilities_json(): string;
}

interface WasmSnacModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmSnac: WasmSnacClass;
}

const SAMPLE_RATE = 24_000;
const HOP_LENGTH = 512;
const BITS_PER_TOKEN = 12;
const MAX_CLIP_SEC = 2.0;
const MODEL_URL = "./models/snac_24khz_i8.snac";

const DEMO_WAVS = [
  { id: "en", label: { en: "English Speech", zh: "英文语音" }, url: "./samples/en_demo.wav" },
  { id: "zh", label: { en: "Mandarin Speech", zh: "中文语音" }, url: "./samples/zh_demo.wav" },
];

function unpackCodes(packed: Uint32Array): [Uint32Array, Uint32Array, Uint32Array] {
  let pos = 0;
  const levels: Uint32Array[] = [];
  for (let i = 0; i < 3; i++) {
    const len = packed[pos++] ?? 0;
    levels.push(packed.slice(pos, pos + len));
    pos += len;
  }
  return [levels[0]!, levels[1]!, levels[2]!];
}

function resampleTo24k(pcm: Float32Array, inputRate: number): Float32Array {
  if (pcm.length === 0) return new Float32Array(0);
  if (Math.round(inputRate) === SAMPLE_RATE) return new Float32Array(pcm);
  const ratio = inputRate / SAMPLE_RATE;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  if (ratio > 1.0) {
    const cutoff = 1.0 / ratio;
    const halfWidth = Math.min(8, Math.max(2, Math.ceil(2.0 * ratio)));
    for (let i = 0; i < outLen; i++) {
      const center = (i + 0.5) * ratio - 0.5;
      const j0 = Math.max(0, Math.floor(center) - halfWidth);
      const j1 = Math.min(pcm.length - 1, Math.ceil(center) + halfWidth);
      let acc = 0;
      let wSum = 0;
      for (let j = j0; j <= j1; j++) {
        const d = j - center;
        const x = Math.PI * d * cutoff;
        const sinc = Math.abs(x) < 1e-6 ? 1.0 : Math.sin(x) / x;
        const win = 0.5 + 0.5 * Math.cos((Math.PI * d) / (halfWidth + 1));
        const w = sinc * win;
        acc += pcm[j]! * w;
        wSum += w;
      }
      out[i] = wSum > 1e-9 ? acc / wSum : 0;
    }
  } else {
    const lastIdx = pcm.length - 1;
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const i0 = Math.min(lastIdx, Math.floor(pos));
      const i1 = Math.min(lastIdx, i0 + 1);
      const frac = pos - i0;
      out[i] = pcm[i0]! * (1.0 - frac) + pcm[i1]! * frac;
    }
  }
  return out;
}

async function decodeAudioBlobTo24k(arrayBuffer: ArrayBuffer): Promise<Float32Array> {
  const Ctx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const ch = decoded.numberOfChannels;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let c = 0; c < ch; c++) {
      const data = decoded.getChannelData(c);
      for (let i = 0; i < len; i++) mono[i] = mono[i]! + data[i]! / ch;
    }
    const resampled = resampleTo24k(mono, decoded.sampleRate);
    const maxSamples = Math.floor(MAX_CLIP_SEC * SAMPLE_RATE);
    return resampled.length > maxSamples ? resampled.slice(0, maxSamples) : resampled;
  } finally {
    await ctx.close();
  }
}

/** Synthesizes a 1.0s 24 kHz harmonic speech-like contour with voiced syllables. */
function synthesizeSpeech24k(durSec = 1.0): Float32Array {
  const n = Math.round(durSec * SAMPLE_RATE);
  const out = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SAMPLE_RATE;
    const f0 = 152 + 28 * Math.sin(2 * Math.PI * 2.4 * t);
    phase += (2 * Math.PI * f0) / SAMPLE_RATE;
    const env = 0.25 + 0.75 * Math.pow(0.5 + 0.5 * Math.sin(2 * Math.PI * 3.8 * t), 1.4);
    const fade = Math.min(1, t / 0.03) * Math.min(1, Math.max(0, (durSec - t) / 0.04));
    const sig =
      0.46 * Math.sin(phase) +
      0.26 * Math.sin(2 * phase + 0.2) +
      0.16 * Math.sin(3 * phase + 0.7) +
      0.08 * Math.sin(5 * phase + 1.1);
    out[i] = sig * env * fade * 0.48;
  }
  return out;
}

/** Synthesizes a 1.0s 24 kHz warm electric-piano arpeggio clip. */
function synthesizeMusic24k(durSec = 1.0): Float32Array {
  const n = Math.round(durSec * SAMPLE_RATE);
  const out = new Float32Array(n);
  const notes = [261.63, 329.63, 392.0, 523.25]; // C4-E4-G4-C5
  for (let i = 0; i < n; i++) {
    const t = i / SAMPLE_RATE;
    let sum = 0;
    for (let k = 0; k < notes.length; k++) {
      const onset = k * 0.22;
      if (t < onset) continue;
      const dt = t - onset;
      const env = Math.min(1, dt / 0.012) * Math.exp(-3.4 * dt);
      const f = notes[k]!;
      sum +=
        env *
        (0.55 * Math.sin(2 * Math.PI * f * dt) +
          0.25 * Math.sin(2 * Math.PI * 2 * f * dt) +
          0.12 * Math.sin(2 * Math.PI * 3 * f * dt));
    }
    out[i] = Math.max(-0.92, Math.min(0.92, sum * 0.36));
  }
  return out;
}

function computeSnrAndCorr(ref: Float32Array, est: Float32Array): { snrDb: number; corr: number } {
  const n = Math.min(ref.length, est.length);
  if (n === 0) return { snrDb: 0, corr: 0 };
  let sig = 0;
  let err = 0;
  let num = 0;
  let estSq = 0;
  for (let i = 0; i < n; i++) {
    const r = ref[i]!;
    const e = est[i]!;
    const d = e - r;
    sig += r * r;
    err += d * d;
    num += r * e;
    estSq += e * e;
  }
  const snrDb = 10 * Math.log10((sig + 1e-12) / (err + 1e-12));
  const corr = num / Math.sqrt(Math.max(1e-12, sig * estSq));
  return { snrDb, corr };
}

/** Maps a discrete RVQ token id in `[0, 4096)` to a vibrant hue-coded color for raster inspection. */
function tokenColor(code: number, levelIdx: number): string {
  const hue = (code * 137.508 + levelIdx * 55) % 360;
  const sat = levelIdx === 0 ? 74 : levelIdx === 1 ? 70 : 66;
  const lit = 42 + ((code >> 4) % 24);
  return `hsl(${hue.toFixed(1)}, ${sat}%, ${lit}%)`;
}

function TokenRasterCanvas({
  levels,
}: {
  levels: [Uint32Array, Uint32Array, Uint32Array] | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const { t } = usePrefs();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width));
    const h = 156;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    if (!levels || levels[2].length === 0) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
      ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("Encode an audio clip to inspect the 3-level RVQ token raster", 16, h / 2);
      return;
    }

    const rowLabels = ["L0 · 12 Hz (stride 4)", "L1 · 24 Hz (stride 2)", "L2 · 48 Hz (stride 1)"];
    const rowH = 34;
    const topPad = 14;
    const rowGap = 14;
    const labelW = 148;
    const plotX = labelW + 8;
    const plotW = Math.max(80, w - plotX - 12);

    for (let r = 0; r < 3; r++) {
      const y = topPad + r * (rowH + rowGap);
      const codes = levels[r]!;
      ctx.fillStyle = "rgba(148, 163, 184, 0.85)";
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(rowLabels[r]!, 10, y + 14);
      ctx.fillStyle = "rgba(148, 163, 184, 0.55)";
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(`${codes.length} tokens`, 10, y + 28);

      const cellW = plotW / Math.max(1, codes.length);
      const gap = cellW > 8 ? 2 : cellW > 4 ? 1 : 0.5;
      for (let i = 0; i < codes.length; i++) {
        const code = codes[i]!;
        const x = plotX + i * cellW;
        const drawW = Math.max(1, cellW - gap);
        ctx.fillStyle = tokenColor(code, r);
        ctx.beginPath();
        ctx.roundRect(x, y, drawW, rowH, Math.min(4, drawW / 2));
        ctx.fill();

        if (drawW >= 32) {
          ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
          ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillText(String(code), x + 4, y + 21);
        }
      }
    }
  }, [levels]);

  return (
    <div className="rounded-2xl border border-hairline bg-surface-soft/50 p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
          {t({
            en: "Multi-Scale RVQ Token Raster (12 Hz / 24 Hz / 48 Hz · 4096 Codebook)",
            zh: "多尺度 RVQ 离散 Token 栅格（12 Hz / 24 Hz / 48 Hz · 4096 码本）",
          })}
        </span>
        {levels && (
          <span className="font-mono text-xs text-ink-faint">
            [{levels[0].length}, {levels[1].length}, {levels[2].length}] ={" "}
            {levels[0].length + levels[1].length + levels[2].length} tokens
          </span>
        )}
      </div>
      <canvas
        ref={canvasRef}
        style={{ height: 156 }}
        className="w-full rounded-xl border border-hairline bg-surface/60"
      />
    </div>
  );
}

export function SnacWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading SNAC 24kHz WASM SIMD128 / Relaxed-SIMD + 18.8 MiB INT8 weights...",
  );
  const [busy, setBusy] = useState(false);
  const [recording, setRecording] = useState(false);
  const [copied, setCopied] = useState(false);
  const [sourceLabel, setSourceLabel] = useState("—");

  const [origPcm, setOrigPcm] = useState<Float32Array | null>(null);
  const [decodedPcm, setDecodedPcm] = useState<Float32Array | null>(null);
  const [levels, setLevels] = useState<[Uint32Array, Uint32Array, Uint32Array] | null>(null);
  const [playingTrack, setPlayingTrack] = useState<"orig" | "decoded" | null>(null);

  const [metrics, setMetrics] = useState({
    bitrate: "0.984 kbps",
    compression: "390×",
    tokens: "—",
    encodeMs: "—",
    decodeMs: "—",
    fidelity: "—",
  });

  const engineRef = useRef<WasmSnacHandle | null>(null);
  const playCtxRef = useRef<AudioContext | null>(null);
  const playNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const recCtxRef = useRef<AudioContext | null>(null);
  const recStreamRef = useRef<MediaStream | null>(null);
  const recChunksRef = useRef<Float32Array[]>([]);

  const stopPlayback = useCallback(() => {
    try {
      playNodeRef.current?.stop();
    } catch {
      // ignore if already stopped
    }
    playNodeRef.current = null;
    setPlayingTrack(null);
  }, []);

  const runCodec = useCallback(
    (pcm24k: Float32Array, label: string) => {
      const eng = engineRef.current;
      if (!eng || pcm24k.length === 0) return;
      stopPlayback();
      setBusy(true);
      // Yield one frame so busy indicator paints before synchronous WASM compute
      requestAnimationFrame(() => {
        try {
          const tEnc0 = performance.now();
          const packed = eng.encode_pcm(pcm24k);
          const encMs = performance.now() - tEnc0;
          const lvls = unpackCodes(packed);

          const tDec0 = performance.now();
          const decodedFull = eng.decode_codes(packed);
          const decMs = performance.now() - tDec0;
          const decoded =
            decodedFull.length > pcm24k.length ? decodedFull.subarray(0, pcm24k.length) : decodedFull;

          const totalTokens = lvls[0].length + lvls[1].length + lvls[2].length;
          const paddedSec = (lvls[2].length * HOP_LENGTH) / SAMPLE_RATE;
          const bitrateKbps =
            paddedSec > 0 ? (totalTokens * BITS_PER_TOKEN) / (paddedSec * 1000) : 0;
          const ratio = bitrateKbps > 0 ? (SAMPLE_RATE * 16) / 1000 / bitrateKbps : 0;
          const { snrDb, corr } = computeSnrAndCorr(pcm24k, decoded);

          setSourceLabel(label);
          setOrigPcm(pcm24k);
          setDecodedPcm(decoded);
          setLevels(lvls);
          setMetrics({
            bitrate: `${bitrateKbps.toFixed(3)} kbps`,
            compression: `${Math.round(ratio)}× vs PCM16`,
            tokens: `${totalTokens} (${lvls[0].length}/${lvls[1].length}/${lvls[2].length})`,
            encodeMs: `${encMs.toFixed(0)} ms`,
            decodeMs: `${decMs.toFixed(0)} ms`,
            fidelity: `r=${corr.toFixed(3)} · ${snrDb.toFixed(1)} dB`,
          });
        } finally {
          setBusy(false);
        }
      });
    },
    [stopPlayback],
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/snac_core.js", window.location.href).href;
        const baseWasm = new URL("./vendor/snac_core_bg.wasm", window.location.href).href;
        const relaxedWasm = new URL("./vendor/snac_core_relaxed_bg.wasm", window.location.href)
          .href;
        const selected = selectWasmVariant(baseWasm, relaxedWasm);
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmSnacModule;
        await mod.default({ module_or_path: selected.target });

        const { bytes } = await loadStudioModelBytes(MODEL_URL, {
          label: "SNAC 24 kHz INT8",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const handle = new mod.WasmSnac(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmSnac.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        setStatus("ready");
        setStatusMsg(
          `Ready · ${(bytes.length / (1024 * 1024)).toFixed(2)} MiB .snac · ${
            caps.relaxedSimd ? "WASM Relaxed-SIMD" : caps.simd128 ? "WASM SIMD128" : "WASM Scalar"
          }`,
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
      stopPlayback();
      engineRef.current?.free();
      engineRef.current = null;
      void playCtxRef.current?.close();
      playCtxRef.current = null;
      recStreamRef.current?.getTracks().forEach((tr) => tr.stop());
      void recCtxRef.current?.close();
    };
  }, [stopPlayback]);

  const loadSampleWav = useCallback(
    async (url: string, label: string) => {
      const res = await fetch(url);
      if (!res.ok) return;
      const pcm24k = await decodeAudioBlobTo24k(await res.arrayBuffer());
      runCodec(pcm24k, label);
    },
    [runCodec],
  );

  const handleUpload = useCallback(
    async (file: File) => {
      const pcm24k = await decodeAudioBlobTo24k(await file.arrayBuffer());
      runCodec(pcm24k, file.name);
    },
    [runCodec],
  );

  const toggleRecord = useCallback(async () => {
    if (recording) {
      setRecording(false);
      const stream = recStreamRef.current;
      const ctx = recCtxRef.current;
      const inRate = ctx?.sampleRate ?? 48_000;
      stream?.getTracks().forEach((tr) => tr.stop());
      recStreamRef.current = null;
      await ctx?.close();
      recCtxRef.current = null;
      const raw = concatFloat32(recChunksRef.current);
      recChunksRef.current = [];
      if (raw.length > 0) {
        const pcm24k = resampleTo24k(raw, inRate);
        const capped =
          pcm24k.length > MAX_CLIP_SEC * SAMPLE_RATE
            ? pcm24k.slice(0, MAX_CLIP_SEC * SAMPLE_RATE)
            : pcm24k;
        runCodec(capped, `Mic (${(capped.length / SAMPLE_RATE).toFixed(2)}s)`);
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new Ctx();
      const source = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      recChunksRef.current = [];
      proc.onaudioprocess = (ev) => {
        recChunksRef.current.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      source.connect(proc);
      proc.connect(ctx.destination);
      recStreamRef.current = stream;
      recCtxRef.current = ctx;
      setRecording(true);
    } catch {
      setRecording(false);
    }
  }, [recording, runCodec]);

  const playBuffer = useCallback(
    (track: "orig" | "decoded") => {
      const pcm = track === "orig" ? origPcm : decodedPcm;
      if (!pcm || pcm.length === 0) return;
      if (playingTrack === track) {
        stopPlayback();
        return;
      }
      stopPlayback();
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = playCtxRef.current ?? new Ctx({ sampleRate: SAMPLE_RATE });
      playCtxRef.current = ctx;
      const buf = ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
      buf.getChannelData(0).set(pcm);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.onended = () => setPlayingTrack(null);
      src.start();
      playNodeRef.current = src;
      setPlayingTrack(track);
    },
    [origPcm, decodedPcm, playingTrack, stopPlayback],
  );

  const downloadDecodedWav = useCallback(() => {
    if (!decodedPcm) return;
    const blob = encodeWav(decodedPcm, SAMPLE_RATE);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "snac_24khz_decoded.wav";
    a.click();
    URL.revokeObjectURL(url);
  }, [decodedPcm]);

  const copyTokensJson = useCallback(async () => {
    if (!levels) return;
    const payload = JSON.stringify({
      codec: "snac_24khz",
      sampleRate: SAMPLE_RATE,
      bitrateKbps: 0.984,
      levels: [Array.from(levels[0]), Array.from(levels[1]), Array.from(levels[2])],
    });
    await navigator.clipboard.writeText(payload);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }, [levels]);

  return (
    <div className="space-y-6">
      {/* Status Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-hairline bg-surface-soft/70 px-4 py-3">
        <div className="flex items-center gap-2.5 text-sm">
          {status === "loading" || busy ? (
            <Loader2 className="h-4 w-4 animate-spin text-accent" />
          ) : (
            <Radio
              className={`h-4 w-4 ${status === "ready" ? "text-emerald-brand" : "text-red-500"}`}
            />
          )}
          <span className="font-medium text-ink">
            {busy
              ? t({
                  en: "Encoding & decoding 24 kHz audio in WASM...",
                  zh: "正在 WASM 中执行 24 kHz 编码与解码...",
                })
              : statusMsg}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded-full border border-accent/30 bg-accent/10 px-2.5 py-0.5 font-mono text-xs font-semibold text-accent">
            0.98 kbps · 390×
          </span>
          <span className="font-mono text-xs text-ink-faint">{sourceLabel}</span>
        </div>
      </div>

      {/* Controls */}
      <div className="flex flex-wrap items-center gap-2.5">
        <button
          type="button"
          disabled={status !== "ready" || busy}
          onClick={() => runCodec(synthesizeSpeech24k(1.0), "Synthetic Speech (1.0s @ 24kHz)")}
          className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:opacity-90 disabled:opacity-50"
        >
          <Sparkles className="h-4 w-4" />
          {t({ en: "Harmonic Speech (1s)", zh: "合成语音 (1s)" })}
        </button>

        <button
          type="button"
          disabled={status !== "ready" || busy}
          onClick={() => runCodec(synthesizeMusic24k(1.0), "Synth Arpeggio (1.0s @ 24kHz)")}
          className="inline-flex items-center gap-2 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-sm font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
        >
          <Music className="h-4 w-4 text-accent" />
          {t({ en: "Synth Music (1s)", zh: "合成音乐 (1s)" })}
        </button>

        {DEMO_WAVS.map((s) => (
          <button
            key={s.id}
            type="button"
            disabled={status !== "ready" || busy}
            onClick={() => void loadSampleWav(s.url, t(s.label))}
            className="inline-flex items-center gap-2 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-sm font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          >
            <FileAudio className="h-4 w-4 text-ink-faint" />
            {t(s.label)}
          </button>
        ))}

        <button
          type="button"
          disabled={status !== "ready" || busy}
          onClick={() => void toggleRecord()}
          className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-sm font-medium transition disabled:opacity-50 ${
            recording
              ? "border-red-500 bg-red-500/15 text-red-400"
              : "border-hairline bg-surface-soft text-ink hover:border-accent/50"
          }`}
        >
          {recording ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
          {recording
            ? t({ en: "Stop & Compress", zh: "停止并压缩" })
            : t({ en: "Record Mic", zh: "麦克风录制" })}
        </button>

        <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-sm font-medium text-ink transition hover:border-accent/50">
          <Upload className="h-4 w-4 text-ink-faint" />
          {t({ en: "Upload Audio", zh: "上传音频" })}
          <input
            type="file"
            accept="audio/*"
            className="hidden"
            disabled={status !== "ready" || busy}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleUpload(f);
              e.target.value = "";
            }}
          />
        </label>
      </div>

      {/* Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <TelemetryChip
          label={t({ en: "Bitrate", zh: "码率" })}
          value={metrics.bitrate}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Compression", zh: "压缩比" })}
          value={metrics.compression}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "RVQ Tokens", zh: "离散 Token" })}
          value={metrics.tokens}
          accent="metal"
        />
        <TelemetryChip label={t({ en: "Encode", zh: "编码耗时" })} value={metrics.encodeMs} />
        <TelemetryChip label={t({ en: "Decode", zh: "解码耗时" })} value={metrics.decodeMs} />
        <TelemetryChip label={t({ en: "Fidelity", zh: "保真度" })} value={metrics.fidelity} />
      </div>

      {/* 3-Level Multi-Scale Token Raster */}
      <TokenRasterCanvas levels={levels} />

      {/* Side-by-Side Original vs Decoded Audio */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-3 rounded-2xl border border-hairline bg-surface-soft/50 p-4">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-sm font-semibold text-ink">
                {t({ en: "Original 24 kHz PCM", zh: "原始 24 kHz PCM" })}
              </div>
              <div className="font-mono text-xs text-ink-faint">
                384 kbps (16-bit) · RMS {origPcm ? computeRms(origPcm).toFixed(3) : "—"}
              </div>
            </div>
            <button
              type="button"
              disabled={!origPcm}
              onClick={() => playBuffer("orig")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-40"
            >
              {playingTrack === "orig" ? (
                <>
                  <Square className="h-3.5 w-3.5 text-accent" />
                  {t({ en: "Stop", zh: "停止" })}
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 text-accent" />
                  {t({ en: "Play Original", zh: "播放原声" })}
                </>
              )}
            </button>
          </div>
          <WaveformCanvas pcm={origPcm} active={playingTrack === "orig"} height={84} />
        </div>

        <div className="space-y-3 rounded-2xl border border-hairline bg-surface-soft/50 p-4">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-sm font-semibold text-ink">
                {t({ en: "SNAC Decoded (0.98 kbps)", zh: "SNAC 解码重构 (0.98 kbps)" })}
              </div>
              <div className="font-mono text-xs text-ink-faint">
                {metrics.bitrate} · RMS {decodedPcm ? computeRms(decodedPcm).toFixed(3) : "—"}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={!decodedPcm}
                onClick={() => playBuffer("decoded")}
                className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-40"
              >
                {playingTrack === "decoded" ? (
                  <>
                    <Square className="h-3.5 w-3.5" />
                    {t({ en: "Stop", zh: "停止" })}
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" />
                    {t({ en: "Play Decoded", zh: "播放解码" })}
                  </>
                )}
              </button>
              <button
                type="button"
                disabled={!decodedPcm}
                onClick={downloadDecodedWav}
                title="Download 24 kHz WAV"
                className="inline-flex items-center rounded-lg border border-hairline bg-surface p-1.5 text-ink-soft transition hover:text-ink disabled:opacity-40"
              >
                <Download className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                disabled={!levels}
                onClick={() => void copyTokensJson()}
                title="Copy multi-scale RVQ tokens JSON"
                className="inline-flex items-center rounded-lg border border-hairline bg-surface p-1.5 text-ink-soft transition hover:text-ink disabled:opacity-40"
              >
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-emerald-brand" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
              </button>
            </div>
          </div>
          <WaveformCanvas pcm={decodedPcm} active={playingTrack === "decoded"} height={84} />
        </div>
      </div>
    </div>
  );
}
