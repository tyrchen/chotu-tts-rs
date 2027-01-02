import {
  Check,
  Copy,
  FileAudio,
  Loader2,
  Mic,
  MicOff,
  Play,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import {
  computeRms,
  concatFloat32,
  decodeAudioBlobTo16k,
  resampleTo16k,
  trimSilence,
} from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface AsrModelPreset {
  id: string;
  label: { en: string; zh: string };
  sizeLabel: string;
  url: string;
}

const MODEL_PRESETS: readonly AsrModelPreset[] = [
  {
    id: "rvq3b",
    label: { en: "Official TinyASR-ZH 67M · 3-bit RVQ (Best)", zh: "TinyASR-ZH 67M 原版 3-bit RVQ（推荐）" },
    sizeLabel: "25.0 MiB",
    url: "./models/tinyasr_zh_rvq3b.tzf.gz",
  },
  {
    id: "mixed23b",
    label: { en: "Official TinyASR-ZH 67M · Mixed 2/3-bit", zh: "TinyASR-ZH 67M 原版 Mixed 2/3-bit" },
    sizeLabel: "18.5 MiB",
    url: "./models/tinyasr_zh_mixed23b.tzf.gz",
  },
];

const DEMO_SAMPLES = [
  { id: "zh", label: { en: "Mandarin Sample", zh: "中文测试样例" }, url: "./samples/zh_demo.wav" },
  { id: "en", label: { en: "English Sample", zh: "英文测试样例" }, url: "./samples/en_demo.wav" },
  { id: "cs", label: { en: "Code-Switch Sample", zh: "中英混读样例" }, url: "./samples/cs_demo.wav" },
];

interface AsrToken {
  id: number;
  piece: string;
  frame: number;
  timeSec: number;
  logp: number;
}

interface AsrResult {
  text: string;
  tokens: AsrToken[];
  numEncoderFrames: number;
  audioSec: number;
}

export function TinyAsrWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [wasmStatus, setWasmStatus] = useState("Initializing WASM SIMD128...");
  const [modelStatus, setModelStatus] = useState<"idle" | "loading" | "ready" | "missing" | "error">("idle");
  const [modelInfoText, setModelInfoText] = useState("");
  const [activePresetId, setActivePresetId] = useState(MODEL_PRESETS[0].id);

  const [beam, setBeam] = useState<1 | 4>(1);
  const [autoGain, setAutoGain] = useState(true);
  const [vadTrim, setVadTrim] = useState(true);
  const [livePreview, setLivePreview] = useState(true);
  const [showTokens, setShowTokens] = useState(false);

  const [isRecording, setIsRecording] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [pcm, setPcm] = useState<Float32Array | null>(null);
  const [transcript, setTranscript] = useState("");
  const [tokens, setTokens] = useState<AsrToken[]>([]);
  const [copied, setCopied] = useState(false);
  const [metrics, setMetrics] = useState({
    dur: "—",
    rms: "—",
    latency: "—",
    xrt: "—",
    tokens: "—",
  });

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);
  const loadGenRef = useRef(0);
  const pendingRef = useRef(
    new Map<number, { resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void }>(),
  );

  // Mic capture refs
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const recCtxRef = useRef<AudioContext | null>(null);
  const recChunksRef = useRef<Float32Array[]>([]);
  const streamPendingRef = useRef(false);

  const callWorker = useCallback(
    (payload: Record<string, unknown>, transfer?: Transferable[]) => {
      const id = ++reqIdRef.current;
      return new Promise<Record<string, unknown>>((resolve, reject) => {
        pendingRef.current.set(id, { resolve, reject });
        if (transfer) {
          workerRef.current?.postMessage({ id, ...payload }, transfer);
        } else {
          workerRef.current?.postMessage({ id, ...payload });
        }
      });
    },
    [],
  );

  const loadModelBuffer = useCallback(
    async (buf: ArrayBuffer, label: string) => {
      setModelStatus("loading");
      setModelInfoText(`Loading ${label}...`);
      try {
        const res = await callWorker({ type: "loadModel", buffer: buf }, [buf]);
        const info = res.info as { version: string; encDim: number; vocabSize: number; hasTdt: boolean };
        const mb = ((res.byteLength as number) / (1024 * 1024)).toFixed(1);
        const ms = (res.ms as number).toFixed(0);
        setModelStatus("ready");
        setModelInfoText(
          `${label} · ${info.version} · ${mb} MiB raw · vocab ${info.vocabSize} · ${ms} ms`,
        );
      } catch (err) {
        setModelStatus("error");
        setModelInfoText(String(err instanceof Error ? err.message : err));
      }
    },
    [callWorker],
  );

  const loadPreset = useCallback(
    async (preset: AsrModelPreset) => {
      const gen = ++loadGenRef.current;
      setActivePresetId(preset.id);
      setModelStatus("loading");
      setModelInfoText(`Fetching ${preset.sizeLabel}...`);
      try {
        const { bytes } = await loadStudioModelBytes(preset.url, {
          label: `TinyASR (${preset.id})`,
          onStatus: (msg) => {
            if (gen === loadGenRef.current) setModelInfoText(msg);
          },
        });
        if (gen !== loadGenRef.current) return;
        const buf =
          bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
            ? (bytes.buffer as ArrayBuffer)
            : bytes.slice().buffer;
        await loadModelBuffer(buf, preset.id);
      } catch (err) {
        if (gen !== loadGenRef.current) return;
        setModelStatus("error");
        setModelInfoText(
          `${String(err instanceof Error ? err.message : err)} — ${t({
            en: "Drop any local .tzf / .tzf.gz file below to run offline.",
            zh: "可将本地 .tzf / .tzf.gz 权重拖入下方立即离线识别。",
          })}`,
        );
      }
    },
    [loadModelBuffer, t],
  );

  useEffect(() => {
    const worker = new Worker("./workers/tinyasr-worker.js", { type: "module" });
    workerRef.current = worker;

    worker.onmessage = (ev: MessageEvent) => {
      const msg = ev.data as Record<string, unknown>;
      const id = msg.id as number;
      const p = pendingRef.current.get(id);
      if (!p) return;
      pendingRef.current.delete(id);
      if (msg.ok) p.resolve(msg);
      else p.reject(new Error(String(msg.error || "Worker error")));
    };

    void (async () => {
      try {
        const initRes = await callWorker({ type: "init" });
        const relaxed = Boolean(initRes.relaxedSimd);
        const simd = Boolean(initRes.simd);
        setWasmStatus(
          relaxed
            ? "WASM Relaxed-SIMD (Hardware FMA)"
            : simd
              ? "WASM SIMD128"
              : "WASM Scalar",
        );
        await loadPreset(MODEL_PRESETS[0]);
      } catch (err) {
        setWasmStatus(`Error: ${String(err instanceof Error ? err.message : err)}`);
      }
    })();

    return () => {
      loadGenRef.current += 1;
      mediaStreamRef.current?.getTracks().forEach((tr) => tr.stop());
      void recCtxRef.current?.close();
      worker.terminate();
      workerRef.current = null;
    };
  }, [callWorker, loadPreset]);

  const runTranscribe = useCallback(
    async (rawPcm16k: Float32Array) => {
      if (modelStatus !== "ready") return;
      setIsBusy(true);
      try {
        const input = vadTrim ? trimSilence(rawPcm16k, 16000, 180) : rawPcm16k;
        setPcm(input);
        const rms = computeRms(input);
        const copy = new Float32Array(input);
        const res = await callWorker(
          { type: "transcribe", pcmBuffer: copy.buffer, langIdx: 0, beam, autoGain },
          [copy.buffer],
        );
        const parsed = res.result as AsrResult;
        const ms = res.ms as number;
        const dur = parsed.audioSec || input.length / 16000;
        const xrt = dur / Math.max(ms / 1000, 1e-4);
        setTranscript(parsed.text || "");
        setTokens(parsed.tokens || []);
        setMetrics({
          dur: `${dur.toFixed(2)} s`,
          rms: rms.toFixed(4),
          latency: `${ms.toFixed(0)} ms`,
          xrt: `${xrt.toFixed(2)}× RT`,
          tokens: String(parsed.tokens?.length ?? 0),
        });
      } catch (err) {
        setTranscript(`[Error] ${String(err instanceof Error ? err.message : err)}`);
      } finally {
        setIsBusy(false);
      }
    },
    [autoGain, beam, callWorker, modelStatus, vadTrim],
  );

  const handleSample = async (url: string) => {
    if (modelStatus !== "ready") return;
    setIsBusy(true);
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const { pcm16k } = await decodeAudioBlobTo16k(buf);
      await runTranscribe(pcm16k);
    } catch (err) {
      setTranscript(`[Sample Error] ${String(err instanceof Error ? err.message : err)}`);
      setIsBusy(false);
    }
  };

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const file = fileList[0];
    const name = file.name.toLowerCase();
    const buf = await file.arrayBuffer();
    if (name.endsWith(".tzf") || name.endsWith(".tzf.gz")) {
      setActivePresetId("local");
      await loadModelBuffer(buf, file.name);
      return;
    }
    try {
      const { pcm16k } = await decodeAudioBlobTo16k(buf);
      await runTranscribe(pcm16k);
    } catch (err) {
      setTranscript(`[Audio Decode Error] ${String(err instanceof Error ? err.message : err)}`);
    }
  };

  const toggleRecording = async () => {
    if (isRecording) {
      setIsRecording(false);
      setMicLevel(0);
      mediaStreamRef.current?.getTracks().forEach((tr) => tr.stop());
      mediaStreamRef.current = null;
      const sampleRate = recCtxRef.current?.sampleRate ?? 48000;
      await recCtxRef.current?.close();
      recCtxRef.current = null;

      const raw = concatFloat32(recChunksRef.current);
      recChunksRef.current = [];
      const pcm16k = resampleTo16k(raw, sampleRate);
      await runTranscribe(pcm16k);
      return;
    }

    if (modelStatus !== "ready") return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      mediaStreamRef.current = stream;
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new Ctx();
      recCtxRef.current = ctx;
      recChunksRef.current = [];
      if (livePreview) {
        await callWorker({ type: "streamReset", langIdx: 0 });
      }
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      source.connect(processor);
      processor.connect(ctx.destination);

      processor.onaudioprocess = (ev) => {
        const ch = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(ch);
        recChunksRef.current.push(copy);
        const rms = computeRms(copy);
        setMicLevel(Math.min(1, rms * 10));

        if (livePreview && !streamPendingRef.current) {
          streamPendingRef.current = true;
          const chunk16k = resampleTo16k(copy, ctx.sampleRate);
          void callWorker(
            { type: "streamAccept", pcmBuffer: chunk16k.buffer },
            [chunk16k.buffer],
          )
            .then((res) => {
              const r = res.result as AsrResult;
              if (r.text) setTranscript(r.text);
            })
            .catch(() => {})
            .finally(() => {
              streamPendingRef.current = false;
            });
        }
      };
      setTranscript("");
      setTokens([]);
      setIsRecording(true);
    } catch (err) {
      setTranscript(`[Mic Error] ${String(err instanceof Error ? err.message : err)}`);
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
        void handleFiles(e.dataTransfer.files);
      }}
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-hairline pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-ink">
              TinyASR · {t({ en: "Bilingual Streaming Speech Recognition", zh: "中英双语浏览器端实时语音识别" })}
            </h1>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface-soft px-2.5 py-0.5 font-mono text-xs text-ink-muted">
              <span
                className={`h-2 w-2 rounded-full ${
                  modelStatus === "ready"
                    ? "bg-emerald-brand"
                    : modelStatus === "error"
                      ? "bg-red-500"
                      : "animate-pulse bg-accent"
                }`}
              />
              {wasmStatus}
            </span>
          </div>
          <p className="mt-1 text-sm text-ink-muted">
            {t({
              en: "Pure-Rust wasm32+simd128 / relaxed-simd Zipformer v9a & Zapformer v10 + TDT engine · 3-bit 4D-RVQ · Zero backend",
              zh: "纯 Rust wasm32+simd128 / relaxed-simd Zipformer v9a & Zapformer v10 + TDT 引擎 · 3-bit 4D-RVQ 量化 · 零后端离线识别",
            })}
          </p>
        </div>

        {/* Beam Toggle */}
        <div className="inline-flex rounded-xl border border-hairline bg-surface-soft p-1 text-xs font-medium">
          <button
            type="button"
            onClick={() => setBeam(1)}
            className={`cursor-pointer rounded-lg px-3 py-1.5 transition ${
              beam === 1 ? "bg-surface text-ink shadow-xs" : "text-ink-muted hover:text-ink"
            }`}
          >
            {t({ en: "Beam 1 (Greedy)", zh: "Beam 1（最快）" })}
          </button>
          <button
            type="button"
            onClick={() => setBeam(4)}
            className={`cursor-pointer rounded-lg px-3 py-1.5 transition ${
              beam === 4 ? "bg-surface text-ink shadow-xs" : "text-ink-muted hover:text-ink"
            }`}
          >
            Beam 4
          </button>
        </div>
      </div>

      {/* Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Audio", zh: "音频时长" })} value={metrics.dur} />
        <TelemetryChip label="RMS" value={metrics.rms} />
        <TelemetryChip label={t({ en: "Latency", zh: "推理耗时" })} value={metrics.latency} accent="accent" />
        <TelemetryChip label={t({ en: "Speed", zh: "实时倍率" })} value={metrics.xrt} accent="emerald" />
        <TelemetryChip label={t({ en: "Tokens", zh: "输出 Token" })} value={metrics.tokens} accent="metal" />
      </div>

      {/* Main Split Grid */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Left: Model & Input Controls */}
        <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5 xl:col-span-5">
          <div className="text-xs font-semibold uppercase tracking-wider text-ink-faint">
            {t({ en: "1. Model Weights (.tzf / .tzf.gz)", zh: "1. 模型权重（.tzf / .tzf.gz）" })}
          </div>
          <div className="flex flex-col gap-2">
            {MODEL_PRESETS.map((p) => {
              const active = activePresetId === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => void loadPreset(p)}
                  className={`flex cursor-pointer items-center justify-between rounded-xl border px-3.5 py-2.5 text-left transition ${
                    active
                      ? "border-accent bg-accent/10 text-ink"
                      : "border-hairline bg-surface-soft/50 text-ink-muted hover:text-ink"
                  }`}
                >
                  <span className="text-xs font-medium">{t(p.label)}</span>
                  <span className="font-mono text-[11px] text-ink-faint">{p.sizeLabel}</span>
                </button>
              );
            })}
          </div>
          <div className="rounded-xl border border-hairline bg-paper px-3 py-2 font-mono text-[11px] text-ink-muted">
            {modelStatus === "loading" && <Loader2 className="mr-1.5 inline h-3 w-3 animate-spin" />}
            {modelInfoText || t({ en: "Waiting for model...", zh: "等待加载模型..." })}
          </div>

          {/* Options */}
          <div className="flex flex-wrap gap-3 text-xs text-ink-muted">
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={autoGain}
                onChange={(e) => setAutoGain(e.target.checked)}
                className="accent-accent"
              />
              {t({ en: "Auto-Gain (AGC)", zh: "自动增益 AGC" })}
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={vadTrim}
                onChange={(e) => setVadTrim(e.target.checked)}
                className="accent-accent"
              />
              {t({ en: "Trim Silence (VAD)", zh: "自动切静音 VAD" })}
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={livePreview}
                onChange={(e) => setLivePreview(e.target.checked)}
                className="accent-accent"
              />
              {t({ en: "Live Streaming", zh: "边说边出字" })}
            </label>
          </div>

          <div className="mt-1 border-t border-hairline pt-4">
            <div className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-ink-faint">
              {t({ en: "2. Microphone / Samples / File Drop", zh: "2. 麦克风录音 / 内置样例 / 文件拖入" })}
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={modelStatus !== "ready" || isBusy}
                onClick={() => void toggleRecording()}
                className={`inline-flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-40 ${
                  isRecording
                    ? "animate-rec-ring bg-red-600 hover:bg-red-700"
                    : "bg-accent hover:bg-accent-hover"
                }`}
              >
                {isRecording ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                {isRecording
                  ? t({ en: "Stop & Transcribe", zh: "停止录音并识别" })
                  : t({ en: "Record Microphone", zh: "开始麦克风录音" })}
              </button>

              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-xs font-medium text-ink transition hover:border-accent/40">
                <Upload className="h-3.5 w-3.5" />
                {t({ en: "Audio / .tzf File", zh: "选择音频 / .tzf" })}
                <input
                  type="file"
                  accept="audio/*,.wav,.mp3,.m4a,.webm,.tzf,.gz"
                  className="hidden"
                  onChange={(e) => void handleFiles(e.target.files)}
                />
              </label>
            </div>

            {isRecording && (
              <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-surface-soft">
                <div
                  className="h-full bg-accent transition-all duration-75"
                  style={{ width: `${Math.max(4, Math.round(micLevel * 100))}%` }}
                />
              </div>
            )}

            <div className="mt-3 flex flex-wrap gap-2">
              {DEMO_SAMPLES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  disabled={modelStatus !== "ready" || isBusy}
                  onClick={() => void handleSample(s.url)}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1.5 text-xs text-ink-muted transition hover:border-accent/40 hover:text-ink disabled:opacity-40"
                >
                  <Play className="h-3 w-3" />
                  {t(s.label)}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Transcript + Waveform + Tokens */}
        <div className="flex flex-col gap-4 rounded-2xl border border-hairline bg-surface p-5 xl:col-span-7">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-faint">
              {t({ en: "3. Transcript Output", zh: "3. 识别结果" })}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setShowTokens((v) => !v)}
                className="cursor-pointer rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted hover:text-ink"
              >
                {showTokens
                  ? t({ en: "Hide Timestamps", zh: "隐藏时间戳" })
                  : t({ en: "Token Timestamps", zh: "词级时间戳" })}
              </button>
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
          </div>

          <div className="min-h-40 rounded-xl border border-hairline bg-paper p-4 text-base leading-relaxed text-ink">
            {isBusy ? (
              <span className="inline-flex items-center gap-2 text-sm text-ink-muted">
                <Loader2 className="h-4 w-4 animate-spin text-accent" />
                {t({ en: "Transcribing locally in WASM Worker...", zh: "正在浏览器 WASM Worker 中离线推理..." })}
              </span>
            ) : transcript ? (
              transcript
            ) : (
              <div className="flex flex-col items-center justify-center py-6 text-center text-sm text-ink-faint">
                <FileAudio className="mb-2 h-6 w-6 opacity-50" />
                {t({
                  en: "Record from your microphone, test a sample, or drop any audio / .tzf weight file anywhere here.",
                  zh: "点击麦克风录音、试听内置样例，或将任意音频 / .tzf 权重文件直接拖放到页面上。",
                })}
              </div>
            )}
          </div>

          <WaveformCanvas pcm={pcm} active={isRecording || isBusy} height={84} />

          {showTokens && tokens.length > 0 && (
            <div className="flex max-h-44 flex-wrap gap-1.5 overflow-y-auto rounded-xl border border-hairline bg-paper p-3">
              {tokens.map((tok, i) => (
                <span
                  key={i}
                  className="inline-flex items-center gap-1 rounded-md border border-hairline bg-surface-soft px-2 py-0.5 font-mono text-[11px] text-ink"
                >
                  <span>{tok.piece}</span>
                  <span className="text-ink-faint">{tok.timeSec.toFixed(2)}s</span>
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
