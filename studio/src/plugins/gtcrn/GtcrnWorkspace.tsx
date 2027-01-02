import {
  AudioWaveform,
  Download,
  FileAudio,
  Loader2,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { computeRms, decodeAudioBlobTo16k, encodeWav } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmGtcrnHandle {
  readonly sample_rate: number;
  readonly hop_samples: number;
  reset(): void;
  process_frame(frame256: Float32Array): Float32Array;
  denoise_pcm(pcm16k: Float32Array): Float32Array;
  free(): void;
}

interface WasmGtcrnModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmGtcrn: {
    new (gtcrnBytes: Uint8Array): WasmGtcrnHandle;
    capabilities_json(): string;
  };
}

const SAMPLE_RATE = 16_000;
const HOP_SAMPLES = 256;
const MODEL_URL = "./models/gtcrn_fp16.gtcrn";

const SPEECH_SAMPLES = [
  { id: "zh", label: { en: "Mandarin + Noise", zh: "中文样例 + 噪声" }, url: "./samples/zh_demo.wav" },
  { id: "en", label: { en: "English + Noise", zh: "英文样例 + 噪声" }, url: "./samples/en_demo.wav" },
];

/** Generates a clean synthetic speech-like harmonic contour with natural voiced/unvoiced pauses. */
function synthesizeHarmonicSpeech(durationSec = 2.4): Float32Array {
  const n = Math.floor(durationSec * SAMPLE_RATE);
  const out = new Float32Array(n);
  const bursts: readonly [number, number, number][] = [
    [0.2, 0.72, 148],
    [0.92, 1.52, 172],
    [1.72, 2.22, 158],
  ];
  for (let i = 0; i < n; i++) {
    const t = i / SAMPLE_RATE;
    let env = 0;
    let baseF0 = 155;
    for (const [s0, s1, f0] of bursts) {
      if (t >= s0 && t <= s1) {
        const u = (t - s0) / (s1 - s0);
        env = Math.sin(Math.PI * u) ** 0.7;
        baseF0 = f0 + 22 * Math.sin(2 * Math.PI * 2.5 * u);
        break;
      }
    }
    if (env <= 0) continue;
    // Formant-weighted harmonic series resembling voiced vowels
    const sig =
      0.52 * Math.sin(2 * Math.PI * baseF0 * t) +
      0.34 * Math.sin(2 * Math.PI * 2 * baseF0 * t + 0.3) +
      0.24 * Math.sin(2 * Math.PI * 3 * baseF0 * t + 0.9) +
      0.16 * Math.sin(2 * Math.PI * 4 * baseF0 * t + 1.4) +
      0.1 * Math.sin(2 * Math.PI * 6 * baseF0 * t + 0.5) +
      0.06 * Math.sin(2 * Math.PI * 8 * baseF0 * t);
    out[i] = 0.24 * env * sig;
  }
  return out;
}

/** Mixes deterministic broadband white noise into `clean` at the target SNR (dB). */
function mixWhiteNoise(clean: Float32Array, snrDb: number, seedInit = 0x7e571234): Float32Array {
  let seed = seedInit >>> 0;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  const cleanRms = Math.max(computeRms(clean), 1e-4);
  const noiseRms = cleanRms / Math.pow(10, snrDb / 20);
  const scale = noiseRms * Math.sqrt(3);
  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    out[i] = Math.max(-0.98, Math.min(0.98, clean[i]! + nextRand() * scale));
  }
  return out;
}

function computeSnrDb(reference: Float32Array, estimate: Float32Array): number {
  const n = Math.min(reference.length, estimate.length);
  if (n === 0) return 0;
  let sig = 0;
  let err = 0;
  for (let i = 0; i < n; i++) {
    const r = reference[i]!;
    const d = estimate[i]! - r;
    sig += r * r;
    err += d * d;
  }
  return 10 * Math.log10((sig + 1e-12) / (err + 1e-12));
}

export function GtcrnWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading GTCRN WASM SIMD128 + 104 KB FP16 weights...");
  const [snrDb, setSnrDb] = useState(5);
  const [sourceLabel, setSourceLabel] = useState<string>("—");

  const [cleanRef, setCleanRef] = useState<Float32Array | null>(null);
  const [noisyPcm, setNoisyPcm] = useState<Float32Array | null>(null);
  const [denoisedPcm, setDenoisedPcm] = useState<Float32Array | null>(null);
  const [playingTrack, setPlayingTrack] = useState<"noisy" | "denoised" | null>(null);

  const [metrics, setMetrics] = useState({
    dur: "—",
    latency: "—",
    rtf: "—",
    perHop: "—",
    snrDelta: "—",
  });

  const engineRef = useRef<WasmGtcrnHandle | null>(null);
  const playCtxRef = useRef<AudioContext | null>(null);
  const playNodeRef = useRef<AudioBufferSourceNode | null>(null);

  const stopPlayback = useCallback(() => {
    try {
      playNodeRef.current?.stop();
    } catch {
      // ignore if already stopped
    }
    playNodeRef.current = null;
    setPlayingTrack(null);
  }, []);

  const runDenoise = useCallback(
    (noisy: Float32Array, clean: Float32Array | null, label: string) => {
      const eng = engineRef.current;
      if (!eng) return;
      stopPlayback();
      const t0 = performance.now();
      const out = eng.denoise_pcm(noisy);
      const elapsedMs = performance.now() - t0;
      const durSec = noisy.length / SAMPLE_RATE;
      const frames = Math.max(1, Math.ceil(noisy.length / HOP_SAMPLES));
      const rtf = durSec > 0 ? elapsedMs / (durSec * 1000) : 0;
      const xrt = elapsedMs > 0 ? (durSec * 1000) / elapsedMs : 0;

      let snrSummary = "—";
      if (clean && clean.length === noisy.length) {
        const inSnr = computeSnrDb(clean, noisy);
        const outSnr = computeSnrDb(clean, out);
        const gain = outSnr - inSnr;
        snrSummary = `${gain >= 0 ? "+" : ""}${gain.toFixed(1)} dB (${outSnr.toFixed(1)} dB)`;
      } else {
        const inRms = computeRms(noisy);
        const outRms = computeRms(out);
        const ratioDb = 20 * Math.log10((outRms + 1e-9) / (inRms + 1e-9));
        snrSummary = `RMS ${ratioDb.toFixed(1)} dB`;
      }

      setSourceLabel(label);
      setCleanRef(clean);
      setNoisyPcm(noisy);
      setDenoisedPcm(out);
      setMetrics({
        dur: `${durSec.toFixed(2)}s`,
        latency: `${elapsedMs.toFixed(1)} ms`,
        rtf: `${rtf.toFixed(3)} (${Math.round(xrt)}× RT)`,
        perHop: `${(elapsedMs / frames).toFixed(2)} ms`,
        snrDelta: snrSummary,
      });
    },
    [stopPlayback],
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/gtcrn_core.js", window.location.href).href;
        const wasmUrl = new URL("./vendor/gtcrn_core_bg.wasm", window.location.href).href;
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmGtcrnModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes(MODEL_URL, {
          label: "GTCRN FP16",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmGtcrn(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmGtcrn.capabilities_json()) as { simd128?: boolean };
        setStatus("ready");
        setStatusMsg(
          `Ready · ${(bytes.length / 1024).toFixed(1)} KB .gtcrn · ${caps.simd128 ? "WASM SIMD128" : "WASM Scalar"}`,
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
    };
  }, [stopPlayback]);

  const runSyntheticDemo = useCallback(
    (targetSnr = snrDb) => {
      const clean = synthesizeHarmonicSpeech(2.4);
      const noisy = mixWhiteNoise(clean, targetSnr);
      runDenoise(noisy, clean, `Synthetic Speech (${targetSnr} dB SNR)`);
    },
    [snrDb, runDenoise],
  );

  const loadSpeechSampleWithNoise = useCallback(
    async (url: string, label: string) => {
      const res = await fetch(url);
      if (!res.ok) return;
      const { pcm16k } = await decodeAudioBlobTo16k(await res.arrayBuffer());
      const noisy = mixWhiteNoise(pcm16k, snrDb);
      runDenoise(noisy, pcm16k, `${label} (${snrDb} dB SNR)`);
    },
    [snrDb, runDenoise],
  );

  const handleUpload = useCallback(
    async (file: File) => {
      const { pcm16k } = await decodeAudioBlobTo16k(await file.arrayBuffer());
      runDenoise(pcm16k, null, file.name);
    },
    [runDenoise],
  );

  const playBuffer = useCallback(
    (track: "noisy" | "denoised") => {
      if (playingTrack === track) {
        stopPlayback();
        return;
      }
      const pcm = track === "noisy" ? noisyPcm : denoisedPcm;
      if (!pcm || pcm.length === 0) return;
      stopPlayback();
      const ctx = playCtxRef.current ?? new AudioContext({ sampleRate: SAMPLE_RATE });
      playCtxRef.current = ctx;
      const ab = ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
      ab.getChannelData(0).set(pcm);
      const src = ctx.createBufferSource();
      src.buffer = ab;
      src.connect(ctx.destination);
      src.onended = () => {
        if (playNodeRef.current === src) {
          playNodeRef.current = null;
          setPlayingTrack(null);
        }
      };
      playNodeRef.current = src;
      setPlayingTrack(track);
      src.start();
    },
    [playingTrack, noisyPcm, denoisedPcm, stopPlayback],
  );

  const downloadDenoised = useCallback(() => {
    if (!denoisedPcm) return;
    const blob = encodeWav(denoisedPcm, SAMPLE_RATE);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "gtcrn_denoised_16k.wav";
    a.click();
    URL.revokeObjectURL(url);
  }, [denoisedPcm]);

  const handleSnrChange = useCallback(
    (nextSnr: number) => {
      setSnrDb(nextSnr);
      if (cleanRef && status === "ready") {
        const noisy = mixWhiteNoise(cleanRef, nextSnr);
        const base = sourceLabel.replace(/\s*\([^)]*dB SNR\)$/, "");
        runDenoise(noisy, cleanRef, `${base} (${nextSnr} dB SNR)`);
      }
    },
    [cleanRef, status, sourceLabel, runDenoise],
  );

  return (
    <div className="space-y-5">
      {/* Control card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <AudioWaveform className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "GTCRN · Real-Time 16 kHz Speech Enhancement",
                  zh: "GTCRN · 浏览器实时 16 kHz 语音降噪增强",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            {sourceLabel}
          </span>
        </div>

        {/* Action buttons */}
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={status !== "ready"}
            onClick={() => runSyntheticDemo(snrDb)}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "Run Synthetic Noisy Speech", zh: "合成带噪语音降噪演示" })}
          </button>

          {SPEECH_SAMPLES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={status !== "ready"}
              onClick={() => void loadSpeechSampleWithNoise(s.url, t(s.label))}
              className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
            >
              <FileAudio className="h-3.5 w-3.5 text-ink-muted" />
              {t(s.label)}
            </button>
          ))}

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-accent/50">
            <Upload className="h-3.5 w-3.5 text-ink-muted" />
            {t({ en: "Upload Noisy Audio", zh: "上传音频文件" })}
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

          {denoisedPcm && (
            <button
              type="button"
              onClick={downloadDenoised}
              className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs font-medium text-ink transition hover:border-emerald-brand/50"
            >
              <Download className="h-3.5 w-3.5 text-emerald-brand" />
              {t({ en: "Download WAV", zh: "导出 WAV" })}
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              stopPlayback();
              engineRef.current?.reset();
              setCleanRef(null);
              setNoisyPcm(null);
              setDenoisedPcm(null);
              setSourceLabel("—");
              setMetrics({ dur: "—", latency: "—", rtf: "—", perHop: "—", snrDelta: "—" });
            }}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t({ en: "Reset", zh: "重置" })}
          </button>
        </div>

        {/* Controllable White Noise SNR slider */}
        <div className="mt-4 rounded-xl border border-hairline bg-surface-soft/60 p-3">
          <div className="flex items-center justify-between text-xs">
            <span className="text-ink-muted">
              {t({
                en: "Injected White Noise SNR (Demo / Sample Modes)",
                zh: "注入白噪声信噪比 SNR（演示 / 样例模式）",
              })}
            </span>
            <span className="font-mono font-semibold text-ink">{snrDb} dB</span>
          </div>
          <input
            type="range"
            min={-5}
            max={20}
            step={1}
            value={snrDb}
            onChange={(e) => handleSnrChange(Number(e.target.value))}
            className="mt-2 w-full accent-accent"
          />
          <div className="mt-1 flex justify-between font-mono text-[10px] text-ink-faint">
            <span>-5 dB ({t({ en: "Heavy Noise", zh: "强噪声" })})</span>
            <span>5 dB ({t({ en: "Moderate", zh: "中等噪声" })})</span>
            <span>20 dB ({t({ en: "Light Noise", zh: "轻噪声" })})</span>
          </div>
        </div>
      </div>

      {/* Before / After Waveform Comparison */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2.5 flex items-center justify-between">
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({ en: "Before · Noisy Input", zh: "降噪前 · 带噪输入" })}
              </div>
              <div className="font-mono text-[11px] text-ink-faint">
                {noisyPcm
                  ? `RMS ${computeRms(noisyPcm).toFixed(4)}${cleanRef ? ` · SNR ${computeSnrDb(cleanRef, noisyPcm).toFixed(1)} dB` : ""}`
                  : t({ en: "Waiting for audio...", zh: "等待输入音频..." })}
              </div>
            </div>
            <button
              type="button"
              disabled={!noisyPcm}
              onClick={() => playBuffer("noisy")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-3 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-40"
            >
              {playingTrack === "noisy" ? (
                <Square className="h-3 w-3 text-accent" />
              ) : (
                <Play className="h-3 w-3 text-accent" />
              )}
              {playingTrack === "noisy"
                ? t({ en: "Stop", zh: "停止" })
                : t({ en: "Play Noisy", zh: "试听原声" })}
            </button>
          </div>
          <WaveformCanvas pcm={noisyPcm} active={playingTrack === "noisy"} height={108} />
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="mb-2.5 flex items-center justify-between">
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-emerald-brand">
                {t({ en: "After · GTCRN Denoised", zh: "降噪后 · GTCRN 增强输出" })}
              </div>
              <div className="font-mono text-[11px] text-ink-faint">
                {denoisedPcm
                  ? `RMS ${computeRms(denoisedPcm).toFixed(4)}${cleanRef ? ` · SNR ${computeSnrDb(cleanRef, denoisedPcm).toFixed(1)} dB` : ""}`
                  : t({ en: "Waiting for audio...", zh: "等待推理输出..." })}
              </div>
            </div>
            <button
              type="button"
              disabled={!denoisedPcm}
              onClick={() => playBuffer("denoised")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-brand/30 bg-emerald-brand/10 px-3 py-1.5 text-xs font-medium text-emerald-brand transition hover:bg-emerald-brand/20 disabled:opacity-40"
            >
              {playingTrack === "denoised" ? (
                <Square className="h-3 w-3" />
              ) : (
                <Play className="h-3 w-3" />
              )}
              {playingTrack === "denoised"
                ? t({ en: "Stop", zh: "停止" })
                : t({ en: "Play Denoised", zh: "试听降噪" })}
            </button>
          </div>
          <WaveformCanvas pcm={denoisedPcm} active={playingTrack === "denoised"} height={108} />
        </div>
      </div>

      {/* Telemetry Row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Duration", zh: "音频时长" })} value={metrics.dur} />
        <TelemetryChip
          label={t({ en: "Total Latency", zh: "总推理耗时" })}
          value={metrics.latency}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "RTF / Speed", zh: "实时率 / 倍率" })}
          value={metrics.rtf}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Per 16ms Hop", zh: "单帧耗时" })}
          value={metrics.perHop}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "SNR Improvement", zh: "信噪比提升" })}
          value={metrics.snrDelta}
          accent="emerald"
        />
      </div>
    </div>
  );
}
