import {
  AudioLines,
  Check,
  Copy,
  FileAudio,
  Loader2,
  Mic,
  MicOff,
  Play,
  Upload,
} from "lucide-react";
import { useCallback, useState } from "react";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import {
  computeRms,
  decodeAudioBlobTo16k,
  trimSilence,
  useAudioPlayback,
} from "../../lib/audio";
import { useMicCapture } from "../../lib/useMicCapture";
import { useWasmEngine } from "../../lib/useWasmEngine";
import type { PluginWorkspaceProps } from "../types";

interface WasmMoonshineHandle {
  readonly sample_rate: number;
  readonly vocab_size: number;
  readonly max_pos: number;
  transcribe(pcm16k: Float32Array): string;
  transcribe_json(pcm16k: Float32Array, maxTokens: number): string;
  free(): void;
}

interface WasmMoonshineModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmMoonshine: {
    new (bytes: Uint8Array): WasmMoonshineHandle;
    capabilities_json(): string;
  };
}

interface ParsedMoonshineJson {
  text: string;
  tokenIds: number[];
  tokenCount: number;
  encoderFrames: number;
  audioSec: number;
}

const SAMPLE_RATE = 16_000;

const DEMO_SAMPLES = [
  { id: "en", label: { en: "English Demo Sample", zh: "英文测试样例" }, url: "./samples/en_demo.wav" },
  { id: "cs", label: { en: "Code-Switch Sample", zh: "中英混读样例" }, url: "./samples/cs_demo.wav" },
];

export function MoonshineWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [trimVad, setTrimVad] = useState(true);
  const [busy, setBusy] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [pcm, setPcm] = useState<Float32Array | null>(null);
  const [sourceLabel, setSourceLabel] = useState("");
  const [transcript, setTranscript] = useState("");
  const [copied, setCopied] = useState(false);
  const [metrics, setMetrics] = useState({
    dur: "—",
    latency: "—",
    rtf: "—",
    xrt: "—",
    tokens: "—",
  });

  const playback = useAudioPlayback<"clip">();

  const {
    status,
    statusMsg,
    backendLabel,
    engineRef,
  } = useWasmEngine<WasmMoonshineModule, WasmMoonshineHandle>({
    jsFile: "moonshine_tiny_core.js",
    wasmFile: "moonshine_tiny_core_bg.wasm",
    relaxedWasmFile: "moonshine_tiny_core_relaxed_bg.wasm",
    modelFile: "./models/moonshine_tiny_q4.mshn",
    label: "Moonshine-Tiny Q4",
    initialStatus: "Loading WASM + 17.2 MiB Q4 Moonshine-Tiny weights...",
    tierLabels: { relaxed: "Relaxed-SIMD (SDOT)" },
    createEngine: (mod, bytes) => new mod.WasmMoonshine(bytes),
    getCapabilities: (mod) => mod.WasmMoonshine.capabilities_json(),
    formatReady: ({ engine, backendLabel: tier }) =>
      `Ready · 17.2 MiB Q4 .mshn · vocab ${engine.vocab_size} · ${tier}`,
  });

  const runTranscribe = useCallback(
    (rawPcm16k: Float32Array, label: string) => {
      const eng = engineRef.current;
      if (!eng || rawPcm16k.length === 0) return;
      setBusy(true);
      setSourceLabel(label);
      setTimeout(() => {
        try {
          const input = trimVad ? trimSilence(rawPcm16k, SAMPLE_RATE, 180) : rawPcm16k;
          setPcm(input);
          const t0 = performance.now();
          const rawJson = eng.transcribe_json(input, 0);
          const latencyMs = performance.now() - t0;
          const parsed = JSON.parse(rawJson) as ParsedMoonshineJson;
          const dur = parsed.audioSec > 0 ? parsed.audioSec : input.length / SAMPLE_RATE;
          const latencySec = Math.max(latencyMs / 1000, 1e-5);
          const rtf = dur > 0 ? latencySec / dur : 0;
          const xrt = dur > 0 ? dur / latencySec : 0;
          setTranscript(parsed.text || "");
          setMetrics({
            dur: `${dur.toFixed(2)} s`,
            latency: `${latencyMs.toFixed(0)} ms`,
            rtf: rtf.toFixed(3),
            xrt: `${xrt.toFixed(2)}× RT`,
            tokens: `${parsed.tokenCount} (${parsed.encoderFrames} fr)`,
          });
        } catch (err) {
          setTranscript(`[Error] ${String(err instanceof Error ? err.message : err)}`);
        } finally {
          setBusy(false);
        }
      }, 10);
    },
    [engineRef, trimVad],
  );

  const mic = useMicCapture({
    targetSampleRate: SAMPLE_RATE,
    bufferSize: 4096,
    audioConstraints: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    recordBuffer: true,
    onChunk: (chunk) => {
      setMicLevel(Math.min(1, computeRms(chunk) * 10));
    },
    onComplete: (pcm16k) => {
      setMicLevel(0);
      runTranscribe(pcm16k, t({ en: "Microphone Recording", zh: "麦克风录音" }));
    },
    onError: (err) => {
      setTranscript(`[Mic Error] ${err.message}`);
    },
  });

  const toggleRecording = async () => {
    if (mic.isRecording) {
      mic.stop({ emitComplete: true });
      return;
    }
    if (status !== "ready" || busy) return;
    setTranscript("");
    await mic.start();
  };

  const handleSample = async (url: string, label: string) => {
    if (status !== "ready" || busy) return;
    setBusy(true);
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const { pcm16k } = await decodeAudioBlobTo16k(await resp.arrayBuffer());
      runTranscribe(pcm16k, label);
    } catch (err) {
      setTranscript(`[Sample Error] ${String(err instanceof Error ? err.message : err)}`);
      setBusy(false);
    }
  };

  const handleFileUpload = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0 || status !== "ready") return;
    const file = fileList[0]!;
    setBusy(true);
    try {
      const { pcm16k } = await decodeAudioBlobTo16k(await file.arrayBuffer());
      runTranscribe(pcm16k, file.name);
    } catch (err) {
      setTranscript(`[Audio Decode Error] ${String(err instanceof Error ? err.message : err)}`);
      setBusy(false);
    }
  };

  const handleCopy = () => {
    if (!transcript) return;
    void navigator.clipboard.writeText(transcript);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div
      className="flex h-full w-full flex-col gap-5 p-5 lg:p-6"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        void handleFileUpload(e.dataTransfer.files);
      }}
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-hairline pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-ink">
              Moonshine-Tiny · {t({ en: "27M English Raw-Waveform ASR", zh: "27M 端到端英文语音识别" })}
            </h1>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface-soft px-2.5 py-0.5 font-mono text-xs text-ink-muted">
              <span
                className={`h-2 w-2 rounded-full ${
                  status === "ready"
                    ? "bg-emerald-brand"
                    : status === "error"
                      ? "bg-red-500"
                      : "animate-pulse bg-accent"
                }`}
              />
              {backendLabel}
            </span>
          </div>
          <p className="mt-1 text-sm text-ink-muted">
            {t({
              en: "UsefulSensors/moonshine-tiny (MIT) · Raw 16 kHz Conv1d + 6+6 Partial-RoPE Encoder-Decoder · Q4 Group-32 SDOT · 100% offline",
              zh: "UsefulSensors/moonshine-tiny（MIT）· 16 kHz 原始波形 Conv1d + 6+6 Partial-RoPE 编解码器 · Q4 Group-32 SDOT · 100% 离线",
            })}
          </p>
        </div>

        <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-hairline bg-surface-soft px-3 py-1.5 text-xs text-ink-muted">
          <input
            type="checkbox"
            checked={trimVad}
            onChange={(e) => setTrimVad(e.target.checked)}
            className="accent-accent"
          />
          {t({ en: "Trim Silence", zh: "自动裁切静音" })}
        </label>
      </div>

      {/* Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-hairline bg-surface p-3.5">
        <div className="flex items-center gap-2.5">
          {status === "loading" ? (
            <Loader2 className="h-4 w-4 animate-spin text-accent" />
          ) : (
            <AudioLines className="h-4 w-4 text-emerald-brand" />
          )}
          <span className="font-mono text-xs text-ink-muted">{statusMsg}</span>
        </div>
        {sourceLabel && (
          <span className="rounded-md bg-surface-soft px-2 py-0.5 font-mono text-[11px] text-ink-muted">
            {sourceLabel}
          </span>
        )}
      </div>

      {/* Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Audio", zh: "音频时长" })} value={metrics.dur} />
        <TelemetryChip label={t({ en: "Latency", zh: "推理耗时" })} value={metrics.latency} accent="accent" />
        <TelemetryChip label="RTF" value={metrics.rtf} accent="emerald" />
        <TelemetryChip label={t({ en: "Speed", zh: "实时倍率" })} value={metrics.xrt} accent="emerald" />
        <TelemetryChip label={t({ en: "Tokens / Frames", zh: "Token / 帧数" })} value={metrics.tokens} accent="metal" />
      </div>

      {/* Main Split Grid */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Left: Mic & File Controls */}
        <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5 xl:col-span-5">
          <div className="text-xs font-semibold uppercase tracking-wider text-ink-faint">
            {t({ en: "1. Microphone / Audio Upload / Samples", zh: "1. 麦克风录音 / 音频上传 / 内置样例" })}
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={status !== "ready" || busy}
              onClick={() => void toggleRecording()}
              className={`inline-flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-40 ${
                mic.isRecording
                  ? "animate-rec-ring bg-red-600 hover:bg-red-700"
                  : "bg-accent hover:bg-accent-hover"
              }`}
            >
              {mic.isRecording ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
              {mic.isRecording
                ? t({ en: "Stop & Transcribe", zh: "停止录音并转写" })
                : t({ en: "Record Microphone", zh: "开始麦克风录音" })}
            </button>

            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-xs font-medium text-ink transition hover:border-accent/40">
              <Upload className="h-3.5 w-3.5" />
              {t({ en: "Upload Audio", zh: "上传音频文件" })}
              <input
                type="file"
                accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac"
                disabled={status !== "ready" || busy}
                className="hidden"
                onChange={(e) => {
                  void handleFileUpload(e.target.files);
                  e.target.value = "";
                }}
              />
            </label>

            <button
              type="button"
              disabled={!pcm || pcm.length === 0}
              onClick={() => playback.play(pcm, SAMPLE_RATE, "clip", { toggle: false })}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-2.5 text-xs font-medium text-ink hover:border-accent/40 disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              {t({ en: "Play", zh: "试听" })}
            </button>
          </div>

          {mic.isRecording && (
            <div className="h-2 w-full overflow-hidden rounded-full bg-surface-soft">
              <div
                className="h-full bg-accent transition-all duration-75"
                style={{ width: `${Math.max(4, Math.round(micLevel * 100))}%` }}
              />
            </div>
          )}

          <div className="flex flex-wrap gap-2">
            {DEMO_SAMPLES.map((s) => (
              <button
                key={s.id}
                type="button"
                disabled={status !== "ready" || busy}
                onClick={() => void handleSample(s.url, t(s.label))}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-3 py-1.5 text-xs text-ink-muted transition hover:border-accent/40 hover:text-ink disabled:opacity-40"
              >
                <Play className="h-3 w-3" />
                {t(s.label)}
              </button>
            ))}
          </div>

          <div className="rounded-xl border border-hairline/70 bg-surface-soft/50 p-3 text-[11px] leading-relaxed text-ink-muted">
            {t({
              en: "Unlike Whisper's fixed 30s Mel-spectrogram window, Moonshine processes variable-length raw 16 kHz PCM directly via a 3-stage Conv1d stem (384× downsample -> 41.7 Hz) and interleaved partial-RoPE Transformer encoder-decoder, making short utterances ultra-fast.",
              zh: "不同于 Whisper 固定 30 秒梅尔谱图窗口，Moonshine 直接对变长 16 kHz 原始波形做 3 级 Conv1d 压缩（384× 下采样至 41.7 Hz）并送入交错 Partial-RoPE 编解码器，短语音延迟极低。",
            })}
          </div>
        </div>

        {/* Right: Transcript + Waveform */}
        <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5 xl:col-span-7">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-faint">
              {t({ en: "2. English Transcript", zh: "2. 英文识别结果" })}
            </span>
            <button
              type="button"
              disabled={!transcript}
              onClick={handleCopy}
              className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted hover:text-ink disabled:opacity-40"
            >
              {copied ? <Check className="h-3 w-3 text-emerald-brand" /> : <Copy className="h-3 w-3" />}
              {copied ? t({ en: "Copied", zh: "已复制" }) : t({ en: "Copy", zh: "复制" })}
            </button>
          </div>

          <div className="min-h-40 rounded-xl border border-hairline bg-paper p-4 text-base leading-relaxed text-ink">
            {busy ? (
              <span className="inline-flex items-center gap-2 text-sm text-ink-muted">
                <Loader2 className="h-4 w-4 animate-spin text-accent" />
                {t({ en: "Transcribing locally in WebAssembly...", zh: "正在浏览器 WebAssembly 中离线转写..." })}
              </span>
            ) : transcript ? (
              transcript
            ) : (
              <div className="flex flex-col items-center justify-center py-6 text-center text-sm text-ink-faint">
                <FileAudio className="mb-2 h-6 w-6 opacity-50" />
                {t({
                  en: "Record from your microphone, try the English sample, or drop any audio file here.",
                  zh: "点击麦克风录音、试听英文样例，或直接将任意音频文件拖放到此处。",
                })}
              </div>
            )}
          </div>

          <WaveformCanvas pcm={pcm} active={mic.isRecording || busy} height={88} />
        </div>
      </div>
    </div>
  );
}
