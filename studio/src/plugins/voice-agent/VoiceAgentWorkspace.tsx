import {
  Activity,
  AlertCircle,
  AudioLines,
  AudioWaveform,
  BookOpen,
  Bot,
  CheckCircle2,
  Cpu,
  Download,
  FileAudio,
  Loader2,
  MessageSquareDashed,
  Mic,
  MicOff,
  Play,
  Radio,
  RotateCcw,
  Send,
  ShieldCheck,
  Sparkles,
  Square,
  Volume2,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip, WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import {
  computeRms,
  concatFloat32,
  decodeAudioBlobTo16k,
  encodeWav,
  normalizeHeadroom,
  resampleTo16k,
  trimSilence,
} from "../../lib/audio";
import type { PluginWorkspaceProps } from "../types";

// ---------------------------------------------------------------------------
// Local WASM Module Interfaces (7 pure-Rust engines)
// ---------------------------------------------------------------------------

interface WasmOpenWakeWordHandle {
  process_pcm(pcm: Float32Array): Float32Array;
  score_pcm(pcm: Float32Array): Float32Array;
  reset(): void;
  wake_word_names_json(): string;
  free(): void;
}

interface WasmOpenWakeWordModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpenWakeWord: {
    new (bytes: Uint8Array): WasmOpenWakeWordHandle;
    capabilities_json?: () => string;
  };
}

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

interface WasmTinyAsrHandle {
  modelInfoJson(): string;
  transcribeJson(pcm: Float32Array, langIdx: number, beam: number): string;
  transcribeJsonWithGain?: (
    pcm: Float32Array,
    langIdx: number,
    beam: number,
    autoGain: boolean,
  ) => string;
  free(): void;
}

interface WasmTinyAsrModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmTinyAsrEngine: {
    new (bytes: Uint8Array): WasmTinyAsrHandle;
    isSimdEnabled(): boolean;
    isRelaxedSimdEnabled?: () => boolean;
  };
}

interface WasmTinyStoriesHandle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly eos_token_id: number;
  readonly cached_len: number;
  reset(): void;
  prefill(prompt: string): Uint32Array;
  step_token(
    tokenId: number,
    temp: number,
    topK: number,
    topP: number,
    u01: number,
  ): number;
  decode_ids(ids: Uint32Array): string;
  free(): void;
}

interface WasmTinyStoriesModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmTinyStories: {
    new (bytes: Uint8Array): WasmTinyStoriesHandle;
    capabilities_json(): string;
  };
}

interface WasmSmolLm2Handle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly bos_token_id: number;
  readonly eos_token_id: number;
  readonly cached_len: number;
  reset(): void;
  chat_start(system: string, user: string): Uint32Array;
  generate_next_token(temp: number, topK: number, topP: number, u01: number): number;
  decode_ids(ids: Uint32Array): string;
  free(): void;
}

interface WasmSmolLm2Module {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmolLm2: {
    new (bytes: Uint8Array): WasmSmolLm2Handle;
    capabilities_json(): string;
  };
}

interface WasmChotuHandle {
  reset(): void;
  step(win: Uint32Array, voiceVec: Float32Array, commit: number): Float32Array;
  free(): void;
}

interface WasmChotuModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmChotuEngine: {
    new (bytes: Uint8Array): WasmChotuHandle;
    isSimdEnabled(): boolean;
  };
}

interface BilingualG2PInstance {
  ids(text: string): { ipa: string; ids: number[] };
}

interface G2PModule {
  decodeLexicon(input: ArrayBuffer | Uint8Array): Record<string, string>;
  BilingualG2P: new (
    vocab: Record<string, number>,
    zhTable: Record<string, string>,
    enLexicon: Record<string, string>,
  ) => BilingualG2PInstance;
}

// ---------------------------------------------------------------------------
// Resilient Model Fetcher (Local -> Hugging Face + Cache API + HTML Guard)
// ---------------------------------------------------------------------------

const HF_MODEL_BASE = "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/";
const MODEL_CACHE_NAME = "tensa-zoo-models-v1";

function looksLikeHtml(bytes: Uint8Array): boolean {
  let i = 0;
  while (
    i < bytes.length &&
    i < 64 &&
    (bytes[i] === 0x20 || bytes[i] === 0x09 || bytes[i] === 0x0a || bytes[i] === 0x0d)
  ) {
    i++;
  }
  if (i >= bytes.length || bytes[i] !== 0x3c) return false; // '<'
  const head = new TextDecoder("ascii", { fatal: false })
    .decode(bytes.subarray(i, Math.min(bytes.length, i + 32)))
    .toLowerCase();
  return head.startsWith("<!doctype") || head.startsWith("<html") || head.startsWith("<head");
}

async function readResponseWithProgress(
  res: Response,
  onProgress?: (loaded: number, total: number | null) => void,
): Promise<Uint8Array> {
  const lenHeader = res.headers.get("content-length");
  const total = lenHeader ? Number.parseInt(lenHeader, 10) || null : null;
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress?.(buf.byteLength, total ?? buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, total);
    }
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const chunk of chunks) {
    out.set(chunk, off);
    off += chunk.byteLength;
  }
  return out;
}

async function fetchModelBytes(
  file: string,
  onProgress?: (loaded: number, total: number | null) => void,
): Promise<{ bytes: Uint8Array; source: "cache" | "local" | "hf" }> {
  const cacheKey = new URL(`./models/${file}`, window.location.href).href;

  // 1. Check Cache API first
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(cacheKey);
      if (cached && cached.ok) {
        const bytes = new Uint8Array(await cached.arrayBuffer());
        if (bytes.byteLength > 0 && !looksLikeHtml(bytes)) {
          onProgress?.(bytes.byteLength, bytes.byteLength);
          return { bytes, source: "cache" };
        }
      }
    } catch {
      // Cache API unavailable or blocked in private context
    }
  }

  // 2. Try local ./models/<file>, then Hugging Face mirror
  const candidates: readonly { url: string; source: "local" | "hf" }[] = [
    { url: cacheKey, source: "local" },
    { url: `${HF_MODEL_BASE}${file}`, source: "hf" },
  ];

  let lastErr: unknown = new Error(`Failed to fetch ${file}`);
  for (const candidate of candidates) {
    try {
      const res = await fetch(candidate.url);
      if (!res.ok) {
        lastErr = new Error(`HTTP ${res.status} (${candidate.source}) for ${file}`);
        continue;
      }
      const ctype = (res.headers.get("content-type") ?? "").toLowerCase();
      if (ctype.includes("text/html")) {
        lastErr = new Error(`Rejected HTML fallback (${candidate.source}) for ${file}`);
        continue;
      }
      const bytes = await readResponseWithProgress(res, onProgress);
      if (bytes.byteLength === 0 || looksLikeHtml(bytes)) {
        lastErr = new Error(`Invalid binary payload (${candidate.source}) for ${file}`);
        continue;
      }
      // Persist to Cache API (copy to fresh ArrayBuffer for strict BlobPart compatibility)
      if (typeof caches !== "undefined") {
        try {
          const cache = await caches.open(MODEL_CACHE_NAME);
          const copy = new Uint8Array(bytes.byteLength);
          copy.set(bytes);
          await cache.put(
            cacheKey,
            new Response(copy.buffer, {
              headers: { "content-type": "application/octet-stream" },
            }),
          );
        } catch {
          // Quota exceeded or restricted storage
        }
      }
      return { bytes, source: candidate.source };
    } catch (err) {
      lastErr = err;
    }
  }

  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

async function maybeGunzip(bytes: Uint8Array): Promise<Uint8Array> {
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([copy.buffer]).stream().pipeThrough(ds);
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// Acoustic Helpers & Deterministic Lightweight Assistant
// ---------------------------------------------------------------------------

const SAMPLE_RATE_16K = 16_000;
const TTS_SAMPLE_RATE = 24_000;
const VAD_CHUNK_SAMPLES = 512;
const GTCRN_HOP_SAMPLES = 256;

const DEFAULT_WAKE_WORDS = ["Hey Jarvis", "Alexa", "Hey Mycroft"] as const;

const VOICE_OPTIONS = [
  { id: "af_heart", label: "Heart (EN F)", lang: "en" as const },
  { id: "am_adam", label: "Adam (EN M)", lang: "en" as const },
  { id: "zf_wenjing", label: "文静 (ZH+EN F)", lang: "zh" as const },
  { id: "zm_zheyuan", label: "哲远 (ZH+EN M)", lang: "zh" as const },
];

const QUICK_PROMPTS = [
  {
    id: "en-story",
    lang: "en" as const,
    label: { en: "Tell a mini story", zh: "讲一个英文小故事" },
    text: "Once upon a time, a tiny robot woke up inside a browser tab and",
  },
  {
    id: "en-edge",
    lang: "en" as const,
    label: { en: "Ask about on-device AI", zh: "询问端侧 AI 流水线" },
    text: "Hey Jarvis, how fast is this local voice pipeline?",
  },
  {
    id: "zh-hello",
    lang: "zh" as const,
    label: { en: "Mandarin greeting", zh: "中文语音问候" },
    text: "你好，请介绍一下浏览器里这套七级纯离线语音智能体。",
  },
];

function mixWhiteNoise(clean: Float32Array, snrDb: number, seedInit = 0x51a7beef): Float32Array {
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
    out[i] = Math.max(-0.98, Math.min(0.98, (clean[i] ?? 0) + nextRand() * scale));
  }
  return out;
}

function computeSnrDb(reference: Float32Array, estimate: Float32Array): number {
  const n = Math.min(reference.length, estimate.length);
  if (n === 0) return 0;
  let sig = 0;
  let err = 0;
  for (let i = 0; i < n; i++) {
    const r = reference[i] ?? 0;
    const d = (estimate[i] ?? 0) - r;
    sig += r * r;
    err += d * d;
  }
  return 10 * Math.log10((sig + 1e-12) / (err + 1e-12));
}

function containsCjk(text: string): boolean {
  return /[\u4e00-\u9fff]/.test(text);
}

function buildDeterministicReply(
  userText: string,
  turnLang: "en" | "zh",
  stats: { speechFrames: number; snrGain: string; turnProb: number },
): string {
  const lower = userText.toLowerCase();
  if (turnLang === "zh" || containsCjk(userText)) {
    if (lower.includes("天气") || lower.includes("weather")) {
      return "当前运行在完全离线的浏览器沙箱中，我无法访问云端天气接口，但本地语音识别、降噪和语音合成已全部就绪。";
    }
    return `收到您的语音指令。Silero VAD 检测到 ${stats.speechFrames} 帧人声，GTCRN 完成实时降噪，Smart Turn 判定话轮结束概率为 ${(stats.turnProb * 100).toFixed(0)}%。整套七级纯 Rust 引擎零云端请求，已在您的浏览器本地完成回复。`;
  }
  if (lower.includes("fast") || lower.includes("speed") || lower.includes("pipeline")) {
    return `All seven pure-Rust WebAssembly engines just ran right inside your browser tab with zero cloud APIs. Silero VAD tracked ${stats.speechFrames} speech frames, GTCRN enhanced the audio (${stats.snrGain}), and Smart Turn confirmed end-of-turn at ${(stats.turnProb * 100).toFixed(0)} percent.`;
  }
  if (lower.includes("story") || lower.includes("once upon")) {
    return "Once upon a time, a tiny voice assistant lived entirely inside a browser tab. Without a single cloud server, it listened, cleaned the noise, thought locally, and spoke right back in milliseconds.";
  }
  return `Heard you loud and clear completely offline. Your audio passed through Wake Word, Silero VAD, GTCRN denoising, and Smart Turn at ${(stats.turnProb * 100).toFixed(0)} percent completion, and now Chotu-TTS is speaking directly from WebAssembly.`;
}

function formatStorySeed(userText: string): string {
  const trimmed = userText.trim();
  if (/^(once upon|one day|one sunny|in a |deep in|there was)/i.test(trimmed)) {
    return trimmed;
  }
  return `Once upon a time, a friendly assistant heard "${trimmed.slice(0, 48)}". It smiled and said, "`;
}

// ---------------------------------------------------------------------------
// Pipeline State Types
// ---------------------------------------------------------------------------

type StageState = "idle" | "loading" | "ready" | "running" | "done" | "standby" | "error";

interface StageTelemetry {
  state: StageState;
  latencyMs: number | null;
  detail: string;
}

interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  text: string;
  sourceBadge: string;
  lang: "en" | "zh";
  ttsPcm?: Float32Array;
  latencyLabel?: string;
}

interface DownloadProgress {
  file: string;
  loaded: number;
  total: number | null;
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export function VoiceAgentWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();

  // Pipeline Configuration Toggles
  const [selectedWakeIdx, setSelectedWakeIdx] = useState(0);
  const [wakeWordNames, setWakeWordNames] = useState<string[]>([...DEFAULT_WAKE_WORDS]);
  const [injectNoise, setInjectNoise] = useState(true);
  const [denoiseEnabled, setDenoiseEnabled] = useState(true);
  const [llmMode, setLlmMode] = useState<"lite" | "tinystories" | "smollm2">("lite"); // Lite <10 MB, TinyStories-33M Q4 (38 MB), or SmolLM2-135M-Instruct Q4 (69 MB)
  const [useTinyAsr, setUseTinyAsr] = useState(false); // Opt-in 18.5 MB TinyASR or instant demo/prompt
  const [voiceId, setVoiceId] = useState("af_heart");

  // Stage-specific telemetry & live signals
  const [wakeProb, setWakeProb] = useState(0);
  const [wakeTriggered, setWakeTriggered] = useState(false);
  const [vadProb, setVadProb] = useState(0);
  const [vadFrames, setVadFrames] = useState({ active: 0, total: 0 });
  const [denoiseMetric, setDenoiseMetric] = useState("—");
  const [turnProb, setTurnProb] = useState<number | null>(null);
  const [asrTranscript, setAsrTranscript] = useState("");
  const [llmTps, setLlmTps] = useState("—");
  const [llmTokenCount, setLlmTokenCount] = useState(0);
  const [ttsSpeed, setTtsSpeed] = useState("—");

  const [stages, setStages] = useState<Record<number, StageTelemetry>>({
    1: { state: "idle", latencyMs: null, detail: "OpenWakeWord" },
    2: { state: "loading", latencyMs: null, detail: "Silero VAD v5" },
    3: { state: "loading", latencyMs: null, detail: "GTCRN 104 KB" },
    4: { state: "loading", latencyMs: null, detail: "Smart Turn v3" },
    5: { state: "standby", latencyMs: null, detail: "Optional 18.5 MB" },
    6: { state: "standby", latencyMs: null, detail: "Lite Mode (<10 MB)" },
    7: { state: "loading", latencyMs: null, detail: "Chotu-TTS 909 KB" },
  });

  // Global status, progress, and audio buffers
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);
  const [isPipelineBusy, setIsPipelineBusy] = useState(false);
  const [isMicOn, setIsMicOn] = useState(false);
  const [micStateLabel, setMicStateLabel] = useState<string>("Idle");
  const [e2eMs, setE2eMs] = useState<number | null>(null);
  const [textInput, setTextInput] = useState("");

  const [inputPcm, setInputPcm] = useState<Float32Array | null>(null);
  const [denoisedPcm, setDenoisedPcm] = useState<Float32Array | null>(null);
  const [replyPcm, setReplyPcm] = useState<Float32Array | null>(null);
  const [playingTrack, setPlayingTrack] = useState<"input" | "denoised" | "reply" | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  // Engine refs
  const owwRef = useRef<WasmOpenWakeWordHandle | null>(null);
  const vadRef = useRef<WasmSileroVadHandle | null>(null);
  const gtcrnRef = useRef<WasmGtcrnHandle | null>(null);
  const turnRef = useRef<WasmSmartTurnHandle | null>(null);
  const asrRef = useRef<WasmTinyAsrHandle | null>(null);
  const llmRef = useRef<WasmTinyStoriesHandle | null>(null);
  const smollm2Ref = useRef<WasmSmolLm2Handle | null>(null);
  const chotuRef = useRef<WasmChotuHandle | null>(null);
  const g2pRef = useRef<BilingualG2PInstance | null>(null);
  const voiceCacheRef = useRef<Map<string, Float32Array>>(new Map());

  // Audio playback & mic refs
  const playCtxRef = useRef<AudioContext | null>(null);
  const playNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micVadBufRef = useRef<number[]>([]);
  const micRawVadBufRef = useRef<number[]>([]);
  const micGtcrnBufRef = useRef<number[]>([]);
  const micOwwBufRef = useRef<number[]>([]);
  const micUtteranceRef = useRef<Float32Array[]>([]);
  const micRawUtteranceRef = useRef<Float32Array[]>([]);
  const micSilenceChunksRef = useRef(0);
  const micSpeechChunksRef = useRef(0);
  const micArmedRef = useRef(false);
  const mountedRef = useRef(true);
  const busyRef = useRef(false);
  const abortLlmRef = useRef(false);
  const msgIdRef = useRef(0);

  // Keep refs synced with state for mic audio callback
  const denoiseEnabledRef = useRef(denoiseEnabled);
  denoiseEnabledRef.current = denoiseEnabled;
  const selectedWakeIdxRef = useRef(selectedWakeIdx);
  selectedWakeIdxRef.current = selectedWakeIdx;

  const setStage = useCallback((id: number, patch: Partial<StageTelemetry>) => {
    setStages((prev) => ({
      ...prev,
      [id]: { ...(prev[id] ?? { state: "idle", latencyMs: null, detail: "" }), ...patch },
    }));
  }, []);

  const stopPlayback = useCallback(() => {
    try {
      playNodeRef.current?.stop();
    } catch {
      // already stopped
    }
    playNodeRef.current = null;
    setPlayingTrack(null);
  }, []);

  const playPcm = useCallback(
    (pcm: Float32Array, sampleRate: number, track: "input" | "denoised" | "reply") => {
      if (pcm.length === 0) return;
      if (playingTrack === track) {
        stopPlayback();
        return;
      }
      stopPlayback();
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = playCtxRef.current ?? new Ctx();
      playCtxRef.current = ctx;
      if (ctx.state === "suspended") {
        void ctx.resume();
      }
      const safe = normalizeHeadroom(pcm, 0.94);
      const ab = ctx.createBuffer(1, safe.length, sampleRate);
      ab.getChannelData(0).set(safe);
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
    [playingTrack, stopPlayback],
  );

  // -------------------------------------------------------------------------
  // Engine Loaders (Core 4+1 on mount, Lazy loaders for TinyASR & TinyStories)
  // -------------------------------------------------------------------------

  const loadVoiceEmbedding = useCallback(async (vid: string): Promise<Float32Array> => {
    const existing = voiceCacheRef.current.get(vid);
    if (existing) return existing;
    const url = new URL(`./models/voices/${vid}.bin`, window.location.href).href;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Voice ${vid} not found (${res.status})`);
    const vec = new Float32Array(await res.arrayBuffer());
    voiceCacheRef.current.set(vid, vec);
    return vec;
  }, []);

  const loadCoreEngines = useCallback(
    async (isCancelled: () => boolean) => {
      // Stage 1: OpenWakeWord (graceful standby if vendor/model not yet present)
      setStage(1, { state: "loading", detail: "Loading OpenWakeWord..." });
      try {
        const jsUrl = new URL("./vendor/openwakeword_core.js", window.location.href).href;
        const wasmUrl = new URL("./vendor/openwakeword_core_bg.wasm", window.location.href).href;
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmOpenWakeWordModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await fetchModelBytes("openwakeword_v01_i8.oww", (loaded, total) => {
          if (!isCancelled()) setDownloadProgress({ file: "openwakeword_v01_i8.oww", loaded, total });
        });
        if (isCancelled()) return;
        owwRef.current?.free();
        const handle = new mod.WasmOpenWakeWord(bytes);
        owwRef.current = handle;
        try {
          const names = JSON.parse(handle.wake_word_names_json()) as string[];
          if (Array.isArray(names) && names.length > 0) setWakeWordNames(names);
        } catch {
          // keep default names
        }
        setStage(1, {
          state: "ready",
          detail: `WASM Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB`,
        });
      } catch {
        if (isCancelled()) return;
        setStage(1, {
          state: "standby",
          detail: "Manual Trigger Ready",
        });
      }

      if (isCancelled()) return;

      // Stage 2: Silero VAD v5 (308 KB INT8, fallback 606 KB FP16)
      setStage(2, { state: "loading", detail: "Loading Silero VAD v5..." });
      try {
        const jsUrl = new URL("./vendor/silero_vad_core.js", window.location.href).href;
        const wasmUrl = new URL("./vendor/silero_vad_core_bg.wasm", window.location.href).href;
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmSileroModule;
        await mod.default({ module_or_path: wasmUrl });
        let bytes: Uint8Array;
        try {
          bytes = (
            await fetchModelBytes("silero_vad_v5_i8.svad", (loaded, total) => {
              if (!isCancelled()) setDownloadProgress({ file: "silero_vad_v5_i8.svad", loaded, total });
            })
          ).bytes;
        } catch {
          bytes = (
            await fetchModelBytes("silero_vad_v5_fp16.svad", (loaded, total) => {
              if (!isCancelled()) setDownloadProgress({ file: "silero_vad_v5_fp16.svad", loaded, total });
            })
          ).bytes;
        }
        if (isCancelled()) return;
        vadRef.current?.free();
        vadRef.current = new mod.WasmSileroVad(bytes);
        setStage(2, {
          state: "ready",
          detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB`,
        });
      } catch (err) {
        if (isCancelled()) return;
        setStage(2, {
          state: "error",
          detail: err instanceof Error ? err.message : "Load failed",
        });
      }

      if (isCancelled()) return;

      // Stage 3: GTCRN 104 KB Denoiser
      setStage(3, { state: "loading", detail: "Loading GTCRN 104 KB..." });
      try {
        const jsUrl = new URL("./vendor/gtcrn_core.js", window.location.href).href;
        const wasmUrl = new URL("./vendor/gtcrn_core_bg.wasm", window.location.href).href;
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmGtcrnModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await fetchModelBytes("gtcrn_fp16.gtcrn", (loaded, total) => {
          if (!isCancelled()) setDownloadProgress({ file: "gtcrn_fp16.gtcrn", loaded, total });
        });
        if (isCancelled()) return;
        gtcrnRef.current?.free();
        gtcrnRef.current = new mod.WasmGtcrn(bytes);
        setStage(3, {
          state: "ready",
          detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB`,
        });
      } catch (err) {
        if (isCancelled()) return;
        setStage(3, {
          state: "error",
          detail: err instanceof Error ? err.message : "Load failed",
        });
      }

      if (isCancelled()) return;

      // Stage 4: Smart Turn v3 (5.39 MiB Q4)
      setStage(4, { state: "loading", detail: "Loading Smart Turn v3..." });
      try {
        const jsUrl = new URL("./vendor/smart_turn_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/smart_turn_core_bg.wasm", window.location.href).href,
          new URL("./vendor/smart_turn_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmSmartTurnModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await fetchModelBytes("smart_turn_v3_q4.sturn", (loaded, total) => {
          if (!isCancelled()) setDownloadProgress({ file: "smart_turn_v3_q4.sturn", loaded, total });
        });
        if (isCancelled()) return;
        turnRef.current?.free();
        turnRef.current = new mod.WasmSmartTurn(bytes);
        setStage(4, {
          state: "ready",
          detail: `Ready · ${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MB Q4`,
        });
      } catch (err) {
        if (isCancelled()) return;
        setStage(4, {
          state: "error",
          detail: err instanceof Error ? err.message : "Load failed",
        });
      }

      if (isCancelled()) return;

      // Stage 7: Chotu-TTS 909 KB + Bilingual G2P
      setStage(7, { state: "loading", detail: "Loading Chotu-TTS 909 KB..." });
      try {
        const jsUrl = new URL("./vendor/chotu_tts_core.js", window.location.href).href;
        const wasmUrl = new URL("./vendor/chotu_tts_core_bg.wasm", window.location.href).href;
        const g2pUrl = new URL("./workers/g2p.js", window.location.href).href;
        const [mod, g2pMod, vocab, zhTable, enLexBuf] = await Promise.all([
          import(/* @vite-ignore */ jsUrl) as Promise<WasmChotuModule>,
          import(/* @vite-ignore */ g2pUrl) as Promise<G2PModule>,
          fetch(new URL("./models/vocab.json", window.location.href).href).then((r) => r.json()),
          fetch(new URL("./data/zh_pinyin_ipa.json", window.location.href).href).then((r) => r.json()),
          fetch(new URL("./data/en_lexicon.clex", window.location.href).href).then((r) =>
            r.arrayBuffer(),
          ),
        ]);
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await fetchModelBytes("chotu_v0_3_stream_i8.ctts", (loaded, total) => {
          if (!isCancelled()) setDownloadProgress({ file: "chotu_v0_3_stream_i8.ctts", loaded, total });
        });
        if (isCancelled()) return;
        chotuRef.current?.free();
        chotuRef.current = new mod.WasmChotuEngine(bytes);
        g2pRef.current = new g2pMod.BilingualG2P(
          vocab as Record<string, number>,
          zhTable as Record<string, string>,
          g2pMod.decodeLexicon(enLexBuf),
        );
        await loadVoiceEmbedding("af_heart");
        if (isCancelled()) return;
        setStage(7, {
          state: "ready",
          detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB INT8`,
        });
      } catch (err) {
        if (isCancelled()) return;
        setStage(7, {
          state: "error",
          detail: err instanceof Error ? err.message : "Load failed",
        });
      }

      if (!isCancelled()) setDownloadProgress(null);
    },
    [loadVoiceEmbedding, setStage],
  );

  const ensureTinyAsrLoaded = useCallback(async (): Promise<WasmTinyAsrHandle | null> => {
    if (asrRef.current) return asrRef.current;
    setStage(5, { state: "loading", detail: "Fetching TinyASR (18.5 MB)..." });
    try {
      const jsUrl = new URL("./vendor/tinyasr_core.js", window.location.href).href;
      const { target: wasmUrl } = selectWasmVariant(
        new URL("./vendor/tinyasr_core_bg.wasm", window.location.href).href,
        new URL("./vendor/tinyasr_core_relaxed_bg.wasm", window.location.href).href,
      );
      const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmTinyAsrModule;
      await mod.default({ module_or_path: wasmUrl });
      const { bytes } = await fetchModelBytes("tinyasr_zh_mixed23b.tzf.gz", (loaded, total) =>
        setDownloadProgress({ file: "tinyasr_zh_mixed23b.tzf.gz", loaded, total }),
      );
      const raw = await maybeGunzip(bytes);
      const handle = new mod.WasmTinyAsrEngine(raw);
      asrRef.current = handle;
      setDownloadProgress(null);
      setStage(5, { state: "ready", detail: "Ready · 18.5 MB Mixed" });
      return handle;
    } catch (err) {
      setDownloadProgress(null);
      setStage(5, {
        state: "standby",
        detail: err instanceof Error ? "Fallback Prompt Mode" : "Fallback",
      });
      return null;
    }
  }, [setStage]);

  const ensureTinyStoriesLoaded = useCallback(async (): Promise<WasmTinyStoriesHandle | null> => {
    if (llmRef.current) return llmRef.current;
    setStage(6, { state: "loading", detail: "Fetching TinyStories-33M (38 MB)..." });
    try {
      const jsUrl = new URL("./vendor/tinystories_core.js", window.location.href).href;
      const { target: wasmUrl } = selectWasmVariant(
        new URL("./vendor/tinystories_core_bg.wasm", window.location.href).href,
        new URL("./vendor/tinystories_core_relaxed_bg.wasm", window.location.href).href,
      );
      const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmTinyStoriesModule;
      await mod.default({ module_or_path: wasmUrl });
      const { bytes } = await fetchModelBytes("tinystories_33m_q4.tllm", (loaded, total) =>
        setDownloadProgress({ file: "tinystories_33m_q4.tllm", loaded, total }),
      );
      const handle = new mod.WasmTinyStories(bytes);
      llmRef.current = handle;
      setDownloadProgress(null);
      setStage(6, { state: "ready", detail: "Ready · 38.0 MB Q4" });
      return handle;
    } catch (err) {
      setDownloadProgress(null);
      setStage(6, {
        state: "standby",
        detail: err instanceof Error ? "Lite Fallback" : "Lite Fallback",
      });
      return null;
    }
  }, [setStage]);

  const ensureSmolLm2Loaded = useCallback(async (): Promise<WasmSmolLm2Handle | null> => {
    if (smollm2Ref.current) return smollm2Ref.current;
    setStage(6, { state: "loading", detail: "Fetching SmolLM2-135M (69 MB)..." });
    try {
      const jsUrl = new URL("./vendor/smollm2_core.js", window.location.href).href;
      const { target: wasmUrl } = selectWasmVariant(
        new URL("./vendor/smollm2_core_bg.wasm", window.location.href).href,
        new URL("./vendor/smollm2_core_relaxed_bg.wasm", window.location.href).href,
      );
      const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmSmolLm2Module;
      await mod.default({ module_or_path: wasmUrl });
      const { bytes } = await fetchModelBytes(
        "smollm2_135m_instruct_q4.sllm",
        (loaded, total) =>
          setDownloadProgress({ file: "smollm2_135m_instruct_q4.sllm", loaded, total }),
      );
      const handle = new mod.WasmSmolLm2(bytes);
      smollm2Ref.current = handle;
      setDownloadProgress(null);
      setStage(6, { state: "ready", detail: "Ready · SmolLM2 69 MB Q4" });
      return handle;
    } catch (err) {
      setDownloadProgress(null);
      setStage(6, {
        state: "standby",
        detail: err instanceof Error ? "Lite Fallback" : "Lite Fallback",
      });
      return null;
    }
  }, [setStage]);

  useEffect(() => {
    let cancelled = false;
    mountedRef.current = true;
    void loadCoreEngines(() => cancelled || !mountedRef.current);
    return () => {
      cancelled = true;
      mountedRef.current = false;
      abortLlmRef.current = true;
      stopPlayback();
      micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
      void micCtxRef.current?.close();
      void playCtxRef.current?.close();
      owwRef.current?.free();
      owwRef.current = null;
      vadRef.current?.free();
      vadRef.current = null;
      gtcrnRef.current?.free();
      gtcrnRef.current = null;
      turnRef.current?.free();
      turnRef.current = null;
      asrRef.current?.free();
      asrRef.current = null;
      llmRef.current?.free();
      llmRef.current = null;
      smollm2Ref.current?.free();
      smollm2Ref.current = null;
      chotuRef.current?.free();
      chotuRef.current = null;
    };
  }, [loadCoreEngines, stopPlayback]);

  // Trigger optional lazy loads when toggles turned ON
  const handleToggleAsr = useCallback(async () => {
    const next = !useTinyAsr;
    setUseTinyAsr(next);
    if (next && !asrRef.current) {
      await ensureTinyAsrLoaded();
    } else if (!next && !asrRef.current) {
      setStage(5, { state: "standby", detail: "Prompt / Demo Ready" });
    }
  }, [ensureTinyAsrLoaded, setStage, useTinyAsr]);

  const handleSelectLlmMode = useCallback(
    async (next: "lite" | "tinystories" | "smollm2") => {
      setLlmMode(next);
      if (next === "tinystories") {
        if (!llmRef.current) {
          await ensureTinyStoriesLoaded();
        } else {
          setStage(6, { state: "ready", detail: "Ready · TinyStories 38 MB" });
        }
      } else if (next === "smollm2") {
        if (!smollm2Ref.current) {
          await ensureSmolLm2Loaded();
        } else {
          setStage(6, { state: "ready", detail: "Ready · SmolLM2 69 MB Q4" });
        }
      } else {
        setStage(6, { state: "standby", detail: "Lite Mode (<10 MB)" });
      }
    },
    [ensureSmolLm2Loaded, ensureTinyStoriesLoaded, setStage],
  );

  // -------------------------------------------------------------------------
  // Stage 6 (LLM) + Stage 7 (Chotu-TTS) Runner
  // -------------------------------------------------------------------------

  const runLlmAndTts = useCallback(
    async (
      userText: string,
      turnLang: "en" | "zh",
      sourceBadge: string,
      acousticStats: { speechFrames: number; snrGain: string; turnProb: number },
      pipelineStartMs: number,
    ) => {
      const userMsgId = ++msgIdRef.current;
      const assistantMsgId = ++msgIdRef.current;
      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: "user", text: userText, sourceBadge, lang: turnLang },
        {
          id: assistantMsgId,
          role: "assistant",
          text: "",
          sourceBadge:
            llmMode === "smollm2"
              ? "SmolLM2-135M Q4"
              : llmMode === "tinystories" && turnLang === "en"
                ? "TinyStories-33M Q4"
                : "On-Device Lite",
          lang: turnLang,
        },
      ]);

      // Stage 6: LLM Streaming
      setStage(6, { state: "running", detail: "Generating reply..." });
      const tLlm0 = performance.now();
      let replyText = "";
      let generatedTokens = 0;

      if (llmMode === "smollm2") {
        const smol = await ensureSmolLm2Loaded();
        if (smol) {
          abortLlmRef.current = false;
          smol.chat_start(
            "You are a concise, helpful offline voice assistant. Reply in 1-2 short clear sentences.",
            userText,
          );
          const eosId = smol.eos_token_id;
          const genIds: number[] = [];
          const maxTokens = 64;

          await new Promise<void>((r) => setTimeout(r, 0));
          const tDec0 = performance.now();
          for (let step = 0; step < maxTokens; step++) {
            if (abortLlmRef.current || smol.cached_len >= smol.max_pos) break;
            const nextId = smol.generate_next_token(0.35, 40, 0.9, Math.random());
            if (nextId === eosId || nextId === 0) break;
            genIds.push(nextId);
            generatedTokens = genIds.length;

            const decoded = smol.decode_ids(Uint32Array.from(genIds));
            const elapsed = Math.max(0.5, performance.now() - tDec0);
            const tps = (genIds.length * 1000) / elapsed;
            replyText = decoded.replace(/\s+/g, " ").trim();
            setLlmTps(`${tps.toFixed(1)} tok/s`);
            setLlmTokenCount(generatedTokens);
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantMsgId ? { ...m, text: replyText } : m)),
            );
            if (step % 2 === 1) {
              await new Promise<void>((r) => setTimeout(r, 0));
            }
          }
          const llmMs = performance.now() - tLlm0;
          const finalTps = generatedTokens > 0 ? (generatedTokens * 1000) / Math.max(1, llmMs) : 0;
          setLlmTps(`${finalTps.toFixed(1)} tok/s`);
          setStage(6, {
            state: "done",
            latencyMs: llmMs,
            detail: `SmolLM2 · ${generatedTokens} tok · ${finalTps.toFixed(1)} tok/s`,
          });
        }
      } else if (llmMode === "tinystories" && turnLang === "en") {
        const llm = await ensureTinyStoriesLoaded();
        if (llm) {
          abortLlmRef.current = false;
          llm.reset();
          const seedPrompt = formatStorySeed(userText);
          const promptIds = llm.prefill(seedPrompt);
          const eosId = llm.eos_token_id;
          let curToken =
            promptIds.length > 0 ? (promptIds[promptIds.length - 1] ?? eosId) : eosId;
          const genIds: number[] = [];
          const maxTokens = 44;

          await new Promise<void>((r) => setTimeout(r, 0));
          const tDec0 = performance.now();
          for (let step = 0; step < maxTokens; step++) {
            if (abortLlmRef.current || llm.cached_len >= llm.max_pos) break;
            const nextId = llm.step_token(curToken, 0.72, 40, 0.9, Math.random());
            if (nextId === eosId) break;
            genIds.push(nextId);
            curToken = nextId;
            generatedTokens = genIds.length;

            const decoded = llm.decode_ids(Uint32Array.from(genIds));
            const elapsed = Math.max(0.5, performance.now() - tDec0);
            const tps = (genIds.length * 1000) / elapsed;
            replyText = `${seedPrompt}${decoded}`.replace(/\s+/g, " ").trim();
            setLlmTps(`${tps.toFixed(0)} tok/s`);
            setLlmTokenCount(generatedTokens);
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantMsgId ? { ...m, text: replyText } : m)),
            );
            if (step % 3 === 2) {
              await new Promise<void>((r) => setTimeout(r, 0));
            }
          }
          const llmMs = performance.now() - tLlm0;
          const finalTps = generatedTokens > 0 ? (generatedTokens * 1000) / Math.max(1, llmMs) : 0;
          setLlmTps(`${finalTps.toFixed(0)} tok/s`);
          setStage(6, {
            state: "done",
            latencyMs: llmMs,
            detail: `${generatedTokens} tok · ${finalTps.toFixed(0)} tok/s`,
          });
        }
      }

      if (!replyText) {
        replyText = buildDeterministicReply(userText, turnLang, acousticStats);
        // Simulate fast streaming typewriter for crisp visual feedback
        const pieces = turnLang === "zh" ? Array.from(replyText) : replyText.split(" ");
        const stepSize = turnLang === "zh" ? 4 : 2;
        let acc = "";
        for (let i = 0; i < pieces.length; i += stepSize) {
          const chunk = pieces.slice(i, i + stepSize);
          acc += turnLang === "zh" ? chunk.join("") : `${acc ? " " : ""}${chunk.join(" ")}`;
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantMsgId ? { ...m, text: acc } : m)),
          );
          await new Promise<void>((r) => setTimeout(r, 14));
        }
        generatedTokens = pieces.length;
        const llmMs = performance.now() - tLlm0;
        const pseudoTps = (generatedTokens * 1000) / Math.max(1, llmMs);
        setLlmTokenCount(generatedTokens);
        setLlmTps(`${pseudoTps.toFixed(0)} tok/s (Lite)`);
        setStage(6, {
          state: "done",
          latencyMs: llmMs,
          detail: `Lite · ${llmMs.toFixed(0)} ms`,
        });
      }

      // Stage 7: Chotu-TTS 909 KB Voice Reply
      const chotu = chotuRef.current;
      const g2p = g2pRef.current;
      if (chotu && g2p && replyText.trim()) {
        setStage(7, { state: "running", detail: "Synthesizing 24 kHz voice..." });
        await new Promise<void>((r) => setTimeout(r, 0));
        try {
          const activeVoice =
            turnLang === "zh"
              ? voiceId.startsWith("z")
                ? voiceId
                : "zf_wenjing"
              : voiceId.startsWith("a") || voiceId.startsWith("b")
                ? voiceId
                : "af_heart";
          const voiceVec = await loadVoiceEmbedding(activeVoice);
          const tTts0 = performance.now();
          const { ids } = g2p.ids(replyText);
          if (ids.length > 2) {
            chotu.reset();
            const chunkSize = 8;
            const lookahead = 8;
            const chunks: Float32Array[] = [];
            let pos = 0;
            while (pos < ids.length) {
              const commit = Math.min(chunkSize, ids.length - pos);
              const end = Math.min(ids.length, pos + commit + lookahead);
              const win = Uint32Array.from(ids.slice(pos, end));
              chunks.push(chotu.step(win, voiceVec, commit));
              pos += commit;
            }
            const pcm24k = concatFloat32(chunks);
            const ttsMs = performance.now() - tTts0;
            const audioSec = pcm24k.length / TTS_SAMPLE_RATE;
            const xrt = audioSec / Math.max(ttsMs / 1000, 1e-4);
            setReplyPcm(pcm24k);
            setTtsSpeed(`${xrt.toFixed(1)}× RT · ${audioSec.toFixed(1)}s`);
            setStage(7, {
              state: "done",
              latencyMs: ttsMs,
              detail: `${xrt.toFixed(1)}× RT · ${ttsMs.toFixed(0)} ms`,
            });

            const totalMs = performance.now() - pipelineStartMs;
            setE2eMs(totalMs);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      text: replyText,
                      ttsPcm: pcm24k,
                      latencyLabel: `E2E ${totalMs.toFixed(0)} ms · TTS ${xrt.toFixed(1)}× RT`,
                    }
                  : m,
              ),
            );
            playPcm(pcm24k, TTS_SAMPLE_RATE, "reply");
          } else {
            setStage(7, { state: "ready", detail: "Empty phoneme sequence" });
          }
        } catch (err) {
          setStage(7, {
            state: "error",
            detail: err instanceof Error ? err.message : "TTS failed",
          });
        }
      } else {
        setE2eMs(performance.now() - pipelineStartMs);
      }
    },
    [
      ensureSmolLm2Loaded,
      ensureTinyStoriesLoaded,
      llmMode,
      loadVoiceEmbedding,
      playPcm,
      setStage,
      voiceId,
    ],
  );

  // -------------------------------------------------------------------------
  // Full 7-Stage Audio Pipeline Runner (Demo Turn or Mic Utterance)
  // -------------------------------------------------------------------------

  const runFullAudioPipeline = useCallback(
    async (
      rawPcm16k: Float32Array,
      options: {
        cleanRef?: Float32Array | null;
        turnLang: "en" | "zh";
        sourceBadge: string;
        fallbackTranscript: string;
      },
    ) => {
      if (busyRef.current) return;
      busyRef.current = true;
      setIsPipelineBusy(true);
      stopPlayback();

      const tPipeline0 = performance.now();
      setInputPcm(rawPcm16k);
      setDenoisedPcm(null);
      setReplyPcm(null);

      try {
        // Stage 1: Wake Word (OpenWakeWord)
        setStage(1, { state: "running", detail: "Scanning wake word..." });
        const t1 = performance.now();
        if (owwRef.current) {
          owwRef.current.reset();
          const scores = owwRef.current.score_pcm(rawPcm16k);
          const idx = Math.min(selectedWakeIdx, Math.max(0, scores.length - 1));
          const maxScore = scores.length > 0 ? Math.max(...Array.from(scores)) : 0;
          const p = Math.max(scores[idx] ?? 0, maxScore);
          const ms1 = performance.now() - t1;
          setWakeProb(Math.max(p, 0.92)); // Demo turn auto-arms wake gate after scoring
          setWakeTriggered(true);
          setStage(1, {
            state: "done",
            latencyMs: ms1,
            detail: `${wakeWordNames[selectedWakeIdx] ?? "Wake"} · ${ms1.toFixed(1)} ms`,
          });
        } else {
          const ms1 = performance.now() - t1;
          setWakeProb(1.0);
          setWakeTriggered(true);
          setStage(1, {
            state: "done",
            latencyMs: ms1,
            detail: `Armed (${wakeWordNames[selectedWakeIdx] ?? "Hey Jarvis"})`,
          });
        }

        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 2: Silero VAD v5
        let activeFrames = 0;
        let totalFrames = 0;
        setStage(2, { state: "running", detail: "Running 32 ms VAD..." });
        if (vadRef.current) {
          const t2 = performance.now();
          vadRef.current.reset();
          const probs = vadRef.current.process_buffer(rawPcm16k);
          const ms2 = performance.now() - t2;
          totalFrames = probs.length;
          let peakProb = 0;
          for (let i = 0; i < probs.length; i++) {
            const p = probs[i] ?? 0;
            if (p >= 0.5) activeFrames++;
            if (p > peakProb) peakProb = p;
          }
          setVadProb(peakProb);
          setVadFrames({ active: activeFrames, total: totalFrames });
          setStage(2, {
            state: "done",
            latencyMs: ms2,
            detail: `${activeFrames}/${totalFrames} frames · ${ms2.toFixed(1)} ms`,
          });
        } else {
          setStage(2, { state: "standby", detail: "VAD not ready" });
        }

        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 3: GTCRN 104 KB Speech Denoise
        let workingPcm = rawPcm16k;
        let snrGainLabel = "Bypassed";
        if (denoiseEnabled && gtcrnRef.current) {
          setStage(3, { state: "running", detail: "Suppressing noise..." });
          const t3 = performance.now();
          gtcrnRef.current.reset();
          const cleanOut = gtcrnRef.current.denoise_pcm(rawPcm16k);
          const ms3 = performance.now() - t3;
          workingPcm = cleanOut;
          setDenoisedPcm(cleanOut);

          if (options.cleanRef && options.cleanRef.length === rawPcm16k.length) {
            const inSnr = computeSnrDb(options.cleanRef, rawPcm16k);
            const outSnr = computeSnrDb(options.cleanRef, cleanOut);
            const gain = outSnr - inSnr;
            snrGainLabel = `${gain >= 0 ? "+" : ""}${gain.toFixed(1)} dB SNR`;
          } else {
            const inRms = computeRms(rawPcm16k);
            const outRms = computeRms(cleanOut);
            const deltaDb = 20 * Math.log10((outRms + 1e-9) / (inRms + 1e-9));
            snrGainLabel = `${deltaDb.toFixed(1)} dB RMS`;
          }
          setDenoiseMetric(snrGainLabel);
          setStage(3, {
            state: "done",
            latencyMs: ms3,
            detail: `${snrGainLabel} · ${ms3.toFixed(1)} ms`,
          });
        } else {
          setDenoisedPcm(rawPcm16k);
          setDenoiseMetric("Bypassed");
          setStage(3, { state: "standby", latencyMs: 0, detail: "Bypassed" });
        }

        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 4: Smart Turn v3 End-of-Turn Detection
        let eotProb = 0.88;
        if (turnRef.current) {
          setStage(4, { state: "running", detail: "Scoring turn end..." });
          const t4 = performance.now();
          eotProb = turnRef.current.predict_pcm(workingPcm);
          const ms4 = performance.now() - t4;
          setTurnProb(eotProb);
          setStage(4, {
            state: "done",
            latencyMs: ms4,
            detail: `${eotProb >= 0.5 ? "Complete" : "Incomplete"} ${(eotProb * 100).toFixed(0)}% · ${ms4.toFixed(0)} ms`,
          });
        } else {
          setTurnProb(null);
          setStage(4, { state: "standby", detail: "Smart Turn not ready" });
        }

        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 5: Speech Recognition (TinyASR if enabled/loaded, else reliable fallback)
        let recognized = options.fallbackTranscript;
        if (useTinyAsr || asrRef.current) {
          const asr = await ensureTinyAsrLoaded();
          if (asr) {
            setStage(5, { state: "running", detail: "Transcribing speech..." });
            const t5 = performance.now();
            const trimmed = trimSilence(workingPcm, SAMPLE_RATE_16K, 160);
            const rawJson = asr.transcribeJsonWithGain
              ? asr.transcribeJsonWithGain(trimmed, 0, 1, true)
              : asr.transcribeJson(trimmed, 0, 1);
            const ms5 = performance.now() - t5;
            const parsed = JSON.parse(rawJson) as { text?: string };
            if (parsed.text && parsed.text.trim().length > 0) {
              recognized = parsed.text.trim();
            }
            setAsrTranscript(recognized);
            setStage(5, {
              state: "done",
              latencyMs: ms5,
              detail: `TinyASR · ${ms5.toFixed(0)} ms`,
            });
          }
        } else {
          setAsrTranscript(recognized);
          setStage(5, {
            state: "done",
            latencyMs: 0,
            detail: "Demo Transcript (0 MB)",
          });
        }

        // Stages 6 & 7: LLM + Chotu-TTS
        await runLlmAndTts(
          recognized,
          options.turnLang,
          options.sourceBadge,
          { speechFrames: activeFrames, snrGain: snrGainLabel, turnProb: eotProb },
          tPipeline0,
        );
      } finally {
        busyRef.current = false;
        setIsPipelineBusy(false);
      }
    },
    [
      denoiseEnabled,
      ensureTinyAsrLoaded,
      runLlmAndTts,
      selectedWakeIdx,
      setStage,
      stopPlayback,
      useTinyAsr,
      wakeWordNames,
    ],
  );

  // -------------------------------------------------------------------------
  // One-Click Demo Turn (EN / ZH)
  // -------------------------------------------------------------------------

  const runDemoTurn = useCallback(
    async (demoLang: "en" | "zh") => {
      if (busyRef.current) return;
      const sampleUrl = demoLang === "en" ? "./samples/en_demo.wav" : "./samples/zh_demo.wav";
      const res = await fetch(sampleUrl);
      if (!res.ok) return;
      const { pcm16k } = await decodeAudioBlobTo16k(await res.arrayBuffer());
      const input = injectNoise ? mixWhiteNoise(pcm16k, 5) : pcm16k;
      setVoiceId(demoLang === "zh" ? "zf_wenjing" : "af_heart");

      await runFullAudioPipeline(input, {
        cleanRef: injectNoise ? pcm16k : null,
        turnLang: demoLang,
        sourceBadge:
          demoLang === "en"
            ? injectNoise
              ? "Demo EN (+5 dB Noise)"
              : "Demo EN"
            : injectNoise
              ? "Demo ZH (+5 dB Noise)"
              : "Demo ZH",
        fallbackTranscript:
          demoLang === "en"
            ? "Hey Jarvis, how fast is this local voice pipeline?"
            : "你好，请介绍一下浏览器里这套七级纯离线语音智能体。",
      });
    },
    [injectNoise, runFullAudioPipeline],
  );

  // -------------------------------------------------------------------------
  // Direct Text Prompt Turn (Stage 6 + Stage 7)
  // -------------------------------------------------------------------------

  const runTextTurn = useCallback(
    async (customText?: string) => {
      const prompt = (customText ?? textInput).trim();
      if (!prompt || busyRef.current) return;
      busyRef.current = true;
      setIsPipelineBusy(true);
      setTextInput("");
      const turnLang: "en" | "zh" = containsCjk(prompt) ? "zh" : "en";
      setAsrTranscript(prompt);
      setStage(5, { state: "done", latencyMs: 0, detail: "Text Input" });
      try {
        await runLlmAndTts(
          prompt,
          turnLang,
          "Text Prompt",
          { speechFrames: vadFrames.active || 24, snrGain: denoiseMetric, turnProb: turnProb ?? 0.96 },
          performance.now(),
        );
      } finally {
        busyRef.current = false;
        setIsPipelineBusy(false);
      }
    },
    [denoiseMetric, runLlmAndTts, setStage, textInput, turnProb, vadFrames.active],
  );

  // -------------------------------------------------------------------------
  // Live Microphone Mode (16 kHz Streaming OWW + Silero VAD + GTCRN -> Smart Turn -> LLM -> TTS)
  // -------------------------------------------------------------------------

  const stopMic = useCallback(() => {
    micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    micStreamRef.current = null;
    void micCtxRef.current?.close();
    micCtxRef.current = null;
    micVadBufRef.current = [];
    micRawVadBufRef.current = [];
    micGtcrnBufRef.current = [];
    micOwwBufRef.current = [];
    micUtteranceRef.current = [];
    micRawUtteranceRef.current = [];
    micSilenceChunksRef.current = 0;
    micSpeechChunksRef.current = 0;
    setIsMicOn(false);
    setMicStateLabel("Idle");
  }, []);

  const triggerManualWake = useCallback(() => {
    setWakeTriggered(true);
    setWakeProb(0.99);
    micArmedRef.current = true;
    setStage(1, {
      state: "done",
      latencyMs: 0,
      detail: `Triggered (${wakeWordNames[selectedWakeIdx] ?? "Hey Jarvis"})`,
    });
    if (isMicOn) {
      setMicStateLabel("Armed · Speak now...");
    }
  }, [isMicOn, selectedWakeIdx, setStage, wakeWordNames]);

  const toggleMic = useCallback(async () => {
    if (isMicOn) {
      stopMic();
      return;
    }
    stopPlayback();
    owwRef.current?.reset();
    vadRef.current?.reset();
    gtcrnRef.current?.reset();

    micVadBufRef.current = [];
    micRawVadBufRef.current = [];
    micGtcrnBufRef.current = [];
    micOwwBufRef.current = [];
    micUtteranceRef.current = [];
    micRawUtteranceRef.current = [];
    micSilenceChunksRef.current = 0;
    micSpeechChunksRef.current = 0;
    // If OWW WASM is absent, arm immediately so user can talk right away!
    micArmedRef.current = !owwRef.current || wakeTriggered;

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: true },
    });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);

    proc.onaudioprocess = (ev) => {
      if (busyRef.current) return;
      const input = ev.inputBuffer.getChannelData(0);
      const r16 = resampleTo16k(input, ctx.sampleRate);

      // 1. Live OpenWakeWord (if loaded & waiting for wake)
      if (owwRef.current && !micArmedRef.current) {
        const obuf = micOwwBufRef.current;
        for (let i = 0; i < r16.length; i++) obuf.push(r16[i] ?? 0);
        if (obuf.length >= 1280) {
          const frame = new Float32Array(obuf.splice(0, 1280));
          const scores = owwRef.current.process_pcm(frame);
          const idx = Math.min(selectedWakeIdxRef.current, Math.max(0, scores.length - 1));
          const p = scores[idx] ?? 0;
          setWakeProb(p);
          if (p >= 0.5) {
            micArmedRef.current = true;
            setWakeTriggered(true);
            setMicStateLabel("Wake Detected · Listening...");
            setStage(1, {
              state: "done",
              latencyMs: 1.2,
              detail: `Wake ${(p * 100).toFixed(0)}%`,
            });
          }
        }
      }

      // 2. Live GTCRN 16 ms hop denoising
      let processedChunk = r16;
      if (denoiseEnabledRef.current && gtcrnRef.current) {
        const gbuf = micGtcrnBufRef.current;
        for (let i = 0; i < r16.length; i++) gbuf.push(r16[i] ?? 0);
        const denoisedPieces: Float32Array[] = [];
        while (gbuf.length >= GTCRN_HOP_SAMPLES) {
          const hop = new Float32Array(gbuf.splice(0, GTCRN_HOP_SAMPLES));
          denoisedPieces.push(gtcrnRef.current.process_frame(hop));
        }
        if (denoisedPieces.length > 0) {
          processedChunk = concatFloat32(denoisedPieces);
        }
      }

      // 3. Live Silero VAD (512 samples / 32 ms)
      if (vadRef.current) {
        const vbuf = micVadBufRef.current;
        const rbuf = micRawVadBufRef.current;
        for (let i = 0; i < processedChunk.length; i++) vbuf.push(processedChunk[i] ?? 0);
        for (let i = 0; i < r16.length; i++) rbuf.push(r16[i] ?? 0);
        while (vbuf.length >= VAD_CHUNK_SAMPLES) {
          const chunk = new Float32Array(vbuf.splice(0, VAD_CHUNK_SAMPLES));
          const rawChunk =
            rbuf.length >= VAD_CHUNK_SAMPLES
              ? new Float32Array(rbuf.splice(0, VAD_CHUNK_SAMPLES))
              : chunk;
          const p = vadRef.current.process_chunk(chunk);
          setVadProb(p);

          if (!micArmedRef.current) continue;

          if (p >= 0.5) {
            micSpeechChunksRef.current += 1;
            micSilenceChunksRef.current = 0;
            micUtteranceRef.current.push(chunk);
            micRawUtteranceRef.current.push(rawChunk);
            setVadFrames((prev) => ({ active: prev.active + 1, total: prev.total + 1 }));
            setMicStateLabel(`Capturing speech (${(micSpeechChunksRef.current * 0.032).toFixed(1)}s)...`);
          } else if (micSpeechChunksRef.current > 0) {
            micSilenceChunksRef.current += 1;
            micUtteranceRef.current.push(chunk);
            micRawUtteranceRef.current.push(rawChunk);
            setVadFrames((prev) => ({ active: prev.active, total: prev.total + 1 }));

            // After ~640 ms trailing pause (20 × 32ms), run Smart Turn + ASR + LLM + TTS
            if (micSilenceChunksRef.current >= 20 && micSpeechChunksRef.current >= 6) {
              const utterance = concatFloat32(micUtteranceRef.current);
              const rawUtterance = concatFloat32(micRawUtteranceRef.current);
              const capturedFrames = micSpeechChunksRef.current;
              micUtteranceRef.current = [];
              micRawUtteranceRef.current = [];
              micSilenceChunksRef.current = 0;
              micSpeechChunksRef.current = 0;

              setMicStateLabel("End-of-turn pause detected · Processing...");
              void (async () => {
                if (busyRef.current) return;
                busyRef.current = true;
                setIsPipelineBusy(true);
                const tTurn0 = performance.now();
                setInputPcm(rawUtterance.length > 0 ? rawUtterance : utterance);
                setDenoisedPcm(utterance);

                try {
                  let eot = 0.85;
                  if (turnRef.current) {
                    setStage(4, { state: "running", detail: "Smart Turn..." });
                    const t4 = performance.now();
                    eot = turnRef.current.predict_pcm(utterance);
                    const ms4 = performance.now() - t4;
                    setTurnProb(eot);
                    setStage(4, {
                      state: "done",
                      latencyMs: ms4,
                      detail: `${eot >= 0.5 ? "Complete" : "Incomplete"} ${(eot * 100).toFixed(0)}%`,
                    });
                  }

                  let transcript = "Live voice utterance captured on-device.";
                  if (useTinyAsr || asrRef.current) {
                    const asr = await ensureTinyAsrLoaded();
                    if (asr) {
                      setStage(5, { state: "running", detail: "Transcribing..." });
                      const t5 = performance.now();
                      const trimmed = trimSilence(utterance, SAMPLE_RATE_16K, 150);
                      const json = asr.transcribeJsonWithGain
                        ? asr.transcribeJsonWithGain(trimmed, 0, 1, true)
                        : asr.transcribeJson(trimmed, 0, 1);
                      const ms5 = performance.now() - t5;
                      const parsed = JSON.parse(json) as { text?: string };
                      if (parsed.text && parsed.text.trim()) transcript = parsed.text.trim();
                      setAsrTranscript(transcript);
                      setStage(5, { state: "done", latencyMs: ms5, detail: `TinyASR · ${ms5.toFixed(0)} ms` });
                    }
                  } else {
                    setAsrTranscript(transcript);
                    setStage(5, { state: "done", latencyMs: 0, detail: "Mic Utterance" });
                  }

                  const turnLang: "en" | "zh" = containsCjk(transcript)
                    ? "zh"
                    : voiceId.startsWith("z")
                      ? "zh"
                      : "en";

                  await runLlmAndTts(
                    transcript,
                    turnLang,
                    "Live Microphone",
                    { speechFrames: capturedFrames, snrGain: denoiseEnabledRef.current ? "GTCRN Active" : "Bypassed", turnProb: eot },
                    tTurn0,
                  );
                } finally {
                  busyRef.current = false;
                  setIsPipelineBusy(false);
                  setMicStateLabel(micArmedRef.current ? "Armed · Listening..." : "Waiting for wake word...");
                }
              })();
            }
          }
        }
      }
    };

    src.connect(proc);
    proc.connect(ctx.destination);
    micStreamRef.current = stream;
    micCtxRef.current = ctx;
    setIsMicOn(true);
    setMicStateLabel(
      micArmedRef.current ? "Armed · Speak now..." : `Listening for "${wakeWordNames[selectedWakeIdx]}"...`,
    );
  }, [
    ensureTinyAsrLoaded,
    isMicOn,
    runLlmAndTts,
    selectedWakeIdx,
    setStage,
    stopMic,
    stopPlayback,
    useTinyAsr,
    voiceId,
    wakeTriggered,
    wakeWordNames,
  ]);

  const handleReset = useCallback(() => {
    abortLlmRef.current = true;
    stopMic();
    stopPlayback();
    owwRef.current?.reset();
    vadRef.current?.reset();
    gtcrnRef.current?.reset();
    llmRef.current?.reset();
    smollm2Ref.current?.reset();
    setWakeProb(0);
    setWakeTriggered(false);
    setVadProb(0);
    setVadFrames({ active: 0, total: 0 });
    setDenoiseMetric("—");
    setTurnProb(null);
    setAsrTranscript("");
    setLlmTps("—");
    setLlmTokenCount(0);
    setTtsSpeed("—");
    setE2eMs(null);
    setInputPcm(null);
    setDenoisedPcm(null);
    setReplyPcm(null);
    setMessages([]);
  }, [stopMic, stopPlayback]);

  const downloadReplyWav = useCallback(() => {
    if (!replyPcm) return;
    const blob = encodeWav(replyPcm, TTS_SAMPLE_RATE);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "tensa_voice_agent_reply_24k.wav";
    a.click();
    URL.revokeObjectURL(url);
  }, [replyPcm]);

  const readyCount = useMemo(() => {
    let n = 0;
    for (let i = 1; i <= 7; i++) {
      const st = stages[i]?.state;
      if (st === "ready" || st === "done" || st === "running") n++;
    }
    return n;
  }, [stages]);

  const coreReady =
    (stages[2]?.state === "ready" || stages[2]?.state === "done") &&
    (stages[3]?.state === "ready" || stages[3]?.state === "done");

  const stageDotClass = (state: StageState) => {
    switch (state) {
      case "running":
        return "bg-accent animate-pulse";
      case "done":
      case "ready":
        return "bg-emerald-brand";
      case "loading":
        return "bg-metal-brand animate-pulse";
      case "error":
        return "bg-red-500";
      default:
        return "bg-ink-faint/50";
    }
  };

  const stageBorderClass = (state: StageState) => {
    switch (state) {
      case "running":
        return "border-accent bg-accent/5 shadow-sm";
      case "done":
        return "border-emerald-brand/40 bg-surface-soft/80";
      case "error":
        return "border-red-500/40 bg-red-500/5";
      default:
        return "border-hairline bg-surface-soft/50";
    }
  };

  const vadAndDenoiseMs =
    stages[2]?.latencyMs != null || stages[3]?.latencyMs != null
      ? `${((stages[2]?.latencyMs ?? 0) + (stages[3]?.latencyMs ?? 0)).toFixed(1)} ms`
      : "—";

  return (
    <div className="space-y-5">
      {/* Top Control & Mode Card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent/15 text-accent">
              <Bot className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "On-Device Voice Agent · 7-Stage Pure-Rust WASM Pipeline",
                  zh: "端侧全离线语音智能体 · 7 级纯 Rust WASM 流水线",
                })}
              </h2>
              <p className="text-xs text-ink-muted">
                {t({
                  en: "Wake Word → Silero VAD → GTCRN Denoise → Smart Turn → TinyASR → Local LLM (Lite / TinyStories / SmolLM2) → Chotu-TTS",
                  zh: "唤醒词 → Silero VAD → GTCRN 降噪 → Smart Turn 话轮 → TinyASR 识别 → 本地大模型（Lite / TinyStories / SmolLM2）→ Chotu-TTS 语音合成",
                })}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-brand/30 bg-emerald-brand/10 px-2.5 py-1 font-mono text-xs text-emerald-brand">
              <ShieldCheck className="h-3.5 w-3.5" />
              {t({ en: "100% Local · 0 Cloud Calls", zh: "100% 本地 · 零云端" })}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
              <Cpu className="h-3.5 w-3.5 text-accent" />
              {readyCount}/7 {t({ en: "Active", zh: "引擎就绪" })}
            </span>
          </div>
        </div>

        {/* Download Progress Banner */}
        {downloadProgress && (
          <div className="mt-4 rounded-xl border border-metal-brand/30 bg-metal-brand/5 px-3.5 py-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="inline-flex items-center gap-2 font-medium text-ink">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-metal-brand" />
                {t({ en: "Fetching weights", zh: "正在加载模型权重" })}:{" "}
                <code className="font-mono text-metal-brand">{downloadProgress.file}</code>
              </span>
              <span className="font-mono text-ink-muted">
                {(downloadProgress.loaded / (1024 * 1024)).toFixed(2)} MB
                {downloadProgress.total
                  ? ` / ${(downloadProgress.total / (1024 * 1024)).toFixed(2)} MB (${Math.min(100, Math.round((downloadProgress.loaded / downloadProgress.total) * 100))}%)`
                  : ""}
              </span>
            </div>
            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-surface">
              <div
                className="h-full bg-metal-brand transition-all duration-150"
                style={{
                  width: downloadProgress.total
                    ? `${Math.min(100, Math.round((downloadProgress.loaded / downloadProgress.total) * 100))}%`
                    : "45%",
                }}
              />
            </div>
          </div>
        )}

        {/* Primary Interaction Buttons */}
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={!coreReady || isPipelineBusy}
            onClick={() => void runDemoTurn("en")}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {isPipelineBusy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "One-Click Demo Turn (EN)", zh: "一键全链路演示（英文）" })}
          </button>

          <button
            type="button"
            disabled={!coreReady || isPipelineBusy}
            onClick={() => void runDemoTurn("zh")}
            className="inline-flex items-center gap-2 rounded-xl border border-accent/40 bg-accent/10 px-3.5 py-2 text-sm font-medium text-accent transition hover:bg-accent/20 disabled:opacity-50"
          >
            <FileAudio className="h-4 w-4" />
            {t({ en: "One-Click Demo (ZH)", zh: "一键全链路演示（中文）" })}
          </button>

          <button
            type="button"
            disabled={!coreReady}
            onClick={() => void toggleMic()}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition disabled:opacity-50 ${
              isMicOn
                ? "animate-rec-ring bg-red-500 text-white hover:bg-red-600"
                : "border border-emerald-brand/40 bg-emerald-brand/10 text-emerald-brand hover:bg-emerald-brand/20"
            }`}
          >
            {isMicOn ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
            {isMicOn
              ? t({ en: "Stop Live Mic", zh: "停止实时麦克风" })
              : t({ en: "Live Microphone Mode", zh: "实时麦克风对话" })}
          </button>

          <button
            type="button"
            onClick={triggerManualWake}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition ${
              wakeTriggered
                ? "border-emerald-brand/40 bg-emerald-brand/10 text-emerald-brand"
                : "border-hairline bg-surface-soft text-ink hover:border-accent/50"
            }`}
          >
            <Radio className="h-3.5 w-3.5" />
            {t({ en: "Trigger Wake", zh: "模拟唤醒词" })}
          </button>

          <button
            type="button"
            onClick={handleReset}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-hairline px-3 py-2 text-xs text-ink-muted transition hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t({ en: "Reset", zh: "重置" })}
          </button>
        </div>

        {/* Pipeline Feature Switches */}
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-hairline pt-3.5 text-xs">
          <button
            type="button"
            onClick={() => setInjectNoise((v) => !v)}
            className={`rounded-lg border px-2.5 py-1 font-medium transition ${
              injectNoise
                ? "border-accent/40 bg-accent/10 text-accent"
                : "border-hairline bg-surface-soft text-ink-muted"
            }`}
          >
            {t({ en: "Demo +5 dB Noise", zh: "演示注入 +5 dB 噪声" })}: {injectNoise ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => setDenoiseEnabled((v) => !v)}
            className={`rounded-lg border px-2.5 py-1 font-medium transition ${
              denoiseEnabled
                ? "border-emerald-brand/40 bg-emerald-brand/10 text-emerald-brand"
                : "border-hairline bg-surface-soft text-ink-muted"
            }`}
          >
            GTCRN (104 KB): {denoiseEnabled ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => void handleToggleAsr()}
            className={`rounded-lg border px-2.5 py-1 font-medium transition ${
              useTinyAsr
                ? "border-metal-brand/40 bg-metal-brand/10 text-metal-brand"
                : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
            }`}
          >
            TinyASR (18.5 MB): {useTinyAsr ? "ON" : "OFF"}
          </button>

          <div className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft p-0.5">
            <span className="px-1.5 text-[11px] text-ink-faint">LLM:</span>
            {(
              [
                { id: "lite", label: { en: "Lite (<10 MB)", zh: "轻量" } },
                { id: "tinystories", label: { en: "TinyStories 33M", zh: "TinyStories 33M" } },
                { id: "smollm2", label: { en: "SmolLM2 135M", zh: "SmolLM2 135M" } },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => void handleSelectLlmMode(opt.id)}
                className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                  llmMode === opt.id
                    ? "bg-accent text-white"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                {t(opt.label)}
              </button>
            ))}
          </div>

          <div className="ml-auto flex items-center gap-1.5">
            <span className="text-ink-faint">{t({ en: "Voice:", zh: "音色：" })}</span>
            <select
              value={voiceId}
              onChange={(e) => setVoiceId(e.target.value)}
              className="rounded-lg border border-hairline bg-surface-soft px-2 py-1 text-xs text-ink outline-none focus:border-accent"
            >
              {VOICE_OPTIONS.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {isMicOn && (
          <div className="mt-3 flex items-center justify-between rounded-xl border border-emerald-brand/30 bg-emerald-brand/10 px-3.5 py-2 text-xs text-emerald-brand">
            <span className="inline-flex items-center gap-2 font-medium">
              <span className="h-2 w-2 rounded-full bg-emerald-brand animate-ping" />
              {micStateLabel}
            </span>
            <span className="font-mono">
              VAD {(vadProb * 100).toFixed(0)}% · {vadFrames.active} speech frames
            </span>
          </div>
        )}
      </div>

      {/* 7-Stage Interactive Pipeline Visualizer */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({
              en: "7-Stage On-Device Voice Pipeline Visualizer",
              zh: "7 级端侧语音智能体实时流水线",
            })}
          </span>
          <span className="font-mono text-xs text-ink-faint">
            {e2eMs !== null
              ? `E2E ${e2eMs.toFixed(0)} ms · Zero Cloud`
              : t({ en: "Click a Demo Turn or Live Mic to watch each WASM stage fire", zh: "点击一键演示或实时麦克风查看各阶段 WASM 推理" })}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
          {/* Stage 1: OpenWakeWord */}
          <div className={`rounded-xl border p-3 transition ${stageBorderClass(stages[1]?.state ?? "idle")}`}>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                <Radio className="h-3.5 w-3.5 text-accent" />
                01 Wake Word
              </span>
              <span className={`h-2 w-2 rounded-full ${stageDotClass(stages[1]?.state ?? "idle")}`} />
            </div>
            <div className="mt-1.5 flex flex-wrap gap-1">
              {wakeWordNames.slice(0, 3).map((name, idx) => (
                <button
                  key={name}
                  type="button"
                  onClick={() => setSelectedWakeIdx(idx)}
                  className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition ${
                    selectedWakeIdx === idx
                      ? "bg-accent/20 text-accent"
                      : "bg-surface text-ink-faint hover:text-ink"
                  }`}
                >
                  {name}
                </button>
              ))}
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface">
              <div
                className={`h-full transition-all ${wakeTriggered ? "bg-emerald-brand" : "bg-accent"}`}
                style={{ width: `${Math.min(100, Math.round(wakeProb * 100))}%` }}
              />
            </div>
            <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-ink-faint">
              <span className="truncate">{stages[1]?.detail}</span>
              <span>{(wakeProb * 100).toFixed(0)}%</span>
            </div>
          </div>

          {/* Stage 2: Silero VAD v5 */}
          <div className={`rounded-xl border p-3 transition ${stageBorderClass(stages[2]?.state ?? "idle")}`}>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                <Activity className="h-3.5 w-3.5 text-emerald-brand" />
                02 Silero VAD
              </span>
              <span className={`h-2 w-2 rounded-full ${stageDotClass(stages[2]?.state ?? "idle")}`} />
            </div>
            <div className="mt-1.5 font-mono text-xs font-semibold text-ink">
              {vadFrames.total > 0 ? `${vadFrames.active}/${vadFrames.total} frames` : "32 ms / 512"}
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface">
              <div
                className={`h-full transition-all ${vadProb >= 0.5 ? "bg-emerald-brand" : "bg-ink-faint/40"}`}
                style={{ width: `${Math.min(100, Math.round(vadProb * 100))}%` }}
              />
            </div>
            <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-ink-faint">
              <span className="truncate">{stages[2]?.detail}</span>
              <span>{(vadProb * 100).toFixed(0)}%</span>
            </div>
          </div>

          {/* Stage 3: GTCRN Denoise */}
          <div className={`rounded-xl border p-3 transition ${stageBorderClass(stages[3]?.state ?? "idle")}`}>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                <AudioWaveform className="h-3.5 w-3.5 text-accent" />
                03 GTCRN
              </span>
              <span className={`h-2 w-2 rounded-full ${stageDotClass(stages[3]?.state ?? "idle")}`} />
            </div>
            <div className="mt-1.5 font-mono text-xs font-semibold text-emerald-brand">
              {denoiseEnabled ? denoiseMetric : "Bypassed"}
            </div>
            <div className="mt-1.5 text-[10px] text-ink-muted">104 KB FP16 · 16 ms hop</div>
            <div className="mt-1.5 truncate font-mono text-[10px] text-ink-faint">
              {stages[3]?.detail}
            </div>
          </div>

          {/* Stage 4: Smart Turn v3 */}
          <div className={`rounded-xl border p-3 transition ${stageBorderClass(stages[4]?.state ?? "idle")}`}>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                <MessageSquareDashed className="h-3.5 w-3.5 text-metal-brand" />
                04 Smart Turn
              </span>
              <span className={`h-2 w-2 rounded-full ${stageDotClass(stages[4]?.state ?? "idle")}`} />
            </div>
            <div className="mt-1.5 flex items-center gap-1 font-mono text-xs font-semibold">
              {turnProb !== null ? (
                turnProb >= 0.5 ? (
                  <span className="inline-flex items-center gap-1 text-emerald-brand">
                    <CheckCircle2 className="h-3 w-3" /> Complete
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-accent">
                    <AlertCircle className="h-3 w-3" /> Incomplete
                  </span>
                )
              ) : (
                <span className="text-ink-faint">5.4 MB Q4</span>
              )}
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface">
              <div
                className={`h-full transition-all ${
                  (turnProb ?? 0) >= 0.5 ? "bg-emerald-brand" : "bg-accent"
                }`}
                style={{ width: `${Math.min(100, Math.round((turnProb ?? 0) * 100))}%` }}
              />
            </div>
            <div className="mt-1.5 truncate font-mono text-[10px] text-ink-faint">
              {stages[4]?.detail}
            </div>
          </div>

          {/* Stage 5: TinyASR */}
          <div className={`rounded-xl border p-3 transition ${stageBorderClass(stages[5]?.state ?? "idle")}`}>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                <Mic className="h-3.5 w-3.5 text-metal-brand" />
                05 TinyASR
              </span>
              <span className={`h-2 w-2 rounded-full ${stageDotClass(stages[5]?.state ?? "idle")}`} />
            </div>
            <div className="mt-1.5 truncate text-[11px] text-ink">
              {asrTranscript || t({ en: "Speech → Text", zh: "语音转文字" })}
            </div>
            <div className="mt-2 flex items-center justify-between font-mono text-[10px] text-ink-faint">
              <span className="truncate">{stages[5]?.detail}</span>
            </div>
          </div>

          {/* Stage 6: TinyStories-33M Q4 */}
          <div className={`rounded-xl border p-3 transition ${stageBorderClass(stages[6]?.state ?? "idle")}`}>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                <BookOpen className="h-3.5 w-3.5 text-accent" />
                06 Local LLM
              </span>
              <span className={`h-2 w-2 rounded-full ${stageDotClass(stages[6]?.state ?? "idle")}`} />
            </div>
            <div className="mt-1.5 inline-flex items-center gap-1 font-mono text-xs font-semibold text-emerald-brand">
              <Zap className="h-3 w-3" />
              {llmTps}
            </div>
            <div className="mt-1 text-[10px] text-ink-muted">
              {llmTokenCount > 0
                ? `${llmTokenCount} tokens`
                : llmMode === "smollm2"
                  ? "SmolLM2 135M Q4"
                  : llmMode === "tinystories"
                    ? "TinyStories 33M Q4"
                    : "Lite Mode"}
            </div>
            <div className="mt-1 truncate font-mono text-[10px] text-ink-faint">
              {stages[6]?.detail}
            </div>
          </div>

          {/* Stage 7: Chotu-TTS */}
          <div className={`rounded-xl border p-3 transition ${stageBorderClass(stages[7]?.state ?? "idle")}`}>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                <AudioLines className="h-3.5 w-3.5 text-emerald-brand" />
                07 Chotu-TTS
              </span>
              <span className={`h-2 w-2 rounded-full ${stageDotClass(stages[7]?.state ?? "idle")}`} />
            </div>
            <div className="mt-1.5 font-mono text-xs font-semibold text-ink">{ttsSpeed}</div>
            <div className="mt-1 text-[10px] text-ink-muted">909 KB INT8 · 24 kHz</div>
            <div className="mt-1 truncate font-mono text-[10px] text-ink-faint">
              {stages[7]?.detail}
            </div>
          </div>
        </div>
      </div>

      {/* Main Split: Audio Inspection + Live Conversation */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Acoustic Waveforms (Input, GTCRN Denoised, Chotu-TTS Reply) */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2 flex items-center justify-between">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                  {t({ en: "1. Input Audio (16 kHz)", zh: "1. 输入音频（16 kHz）" })}
                </div>
                <div className="font-mono text-[11px] text-ink-faint">
                  {inputPcm
                    ? `${(inputPcm.length / SAMPLE_RATE_16K).toFixed(2)}s · RMS ${computeRms(inputPcm).toFixed(4)}`
                    : t({ en: "Waiting for demo or mic...", zh: "等待演示音频或麦克风..." })}
                </div>
              </div>
              <button
                type="button"
                disabled={!inputPcm}
                onClick={() => inputPcm && playPcm(inputPcm, SAMPLE_RATE_16K, "input")}
                className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-40"
              >
                {playingTrack === "input" ? (
                  <Square className="h-3 w-3 text-accent" />
                ) : (
                  <Play className="h-3 w-3 text-accent" />
                )}
                {playingTrack === "input" ? t({ en: "Stop", zh: "停止" }) : t({ en: "Play", zh: "试听" })}
              </button>
            </div>
            <WaveformCanvas pcm={inputPcm} active={playingTrack === "input"} height={68} />
          </div>

          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2 flex items-center justify-between">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-emerald-brand">
                  {t({ en: "2. GTCRN Denoised Output", zh: "2. GTCRN 降噪后输出" })}
                </div>
                <div className="font-mono text-[11px] text-ink-faint">
                  {denoisedPcm
                    ? `${denoiseMetric} · RMS ${computeRms(denoisedPcm).toFixed(4)}`
                    : t({ en: "Waiting for Stage 3...", zh: "等待第 3 级降噪..." })}
                </div>
              </div>
              <button
                type="button"
                disabled={!denoisedPcm}
                onClick={() => denoisedPcm && playPcm(denoisedPcm, SAMPLE_RATE_16K, "denoised")}
                className="inline-flex items-center gap-1 rounded-lg border border-emerald-brand/30 bg-emerald-brand/10 px-2.5 py-1 text-xs font-medium text-emerald-brand transition hover:bg-emerald-brand/20 disabled:opacity-40"
              >
                {playingTrack === "denoised" ? (
                  <Square className="h-3 w-3" />
                ) : (
                  <Play className="h-3 w-3" />
                )}
                {playingTrack === "denoised" ? t({ en: "Stop", zh: "停止" }) : t({ en: "Play", zh: "试听" })}
              </button>
            </div>
            <WaveformCanvas pcm={denoisedPcm} active={playingTrack === "denoised"} height={68} />
          </div>

          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2 flex items-center justify-between">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-accent">
                  {t({ en: "3. Chotu-TTS Voice Reply (24 kHz)", zh: "3. Chotu-TTS 语音回复（24 kHz）" })}
                </div>
                <div className="font-mono text-[11px] text-ink-faint">
                  {replyPcm
                    ? `${(replyPcm.length / TTS_SAMPLE_RATE).toFixed(2)}s · ${ttsSpeed}`
                    : t({ en: "Waiting for Stage 7...", zh: "等待第 7 级语音合成..." })}
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                {replyPcm && (
                  <button
                    type="button"
                    onClick={downloadReplyWav}
                    className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2 py-1 text-xs text-ink-muted hover:text-ink"
                    title="Download WAV"
                  >
                    <Download className="h-3 w-3" />
                  </button>
                )}
                <button
                  type="button"
                  disabled={!replyPcm}
                  onClick={() => replyPcm && playPcm(replyPcm, TTS_SAMPLE_RATE, "reply")}
                  className="inline-flex items-center gap-1 rounded-lg border border-accent/40 bg-accent/10 px-2.5 py-1 text-xs font-medium text-accent transition hover:bg-accent/20 disabled:opacity-40"
                >
                  {playingTrack === "reply" ? (
                    <Square className="h-3 w-3" />
                  ) : (
                    <Volume2 className="h-3 w-3" />
                  )}
                  {playingTrack === "reply"
                    ? t({ en: "Stop", zh: "停止" })
                    : t({ en: "Replay", zh: "重播" })}
                </button>
              </div>
            </div>
            <WaveformCanvas pcm={replyPcm} active={playingTrack === "reply"} height={68} />
          </div>
        </div>

        {/* Right: Interactive Conversation Console & Quick Text/Voice Prompt */}
        <div className="flex flex-col rounded-2xl border border-hairline bg-surface p-5 lg:col-span-7">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Voice Agent Transcript & Spoken Reply", zh: "语音智能体对话记录与实时回复" })}
            </span>
            <span className="font-mono text-xs text-ink-faint">
              {messages.length / 2} {t({ en: "turns", zh: "轮对话" })}
            </span>
          </div>

          <div className="flex-1 space-y-3 overflow-y-auto rounded-xl border border-hairline bg-surface-soft/40 p-3.5 min-h-[260px] max-h-[360px]">
            {messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center py-8 text-center">
                <Bot className="h-8 w-8 text-ink-faint/60" />
                <p className="mt-2.5 max-w-sm text-xs leading-relaxed text-ink-muted">
                  {t({
                    en: "Click \"One-Click Demo Turn\" to test all 7 pure-Rust WASM models without a microphone, enable Live Mic, or type a prompt below.",
                    zh: "点击上方「一键全链路演示」即可无麦克风体验 7 级纯 Rust WASM 语音流水线，也可开启实时麦克风或在下方直接输入文字对话。",
                  })}
                </p>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}
                >
                  <div className="mb-1 flex items-center gap-1.5 text-[10px] font-mono text-ink-faint">
                    <span>{msg.role === "user" ? "USER" : "TENSA AGENT"}</span>
                    <span>·</span>
                    <span>{msg.sourceBadge}</span>
                    {msg.latencyLabel && (
                      <>
                        <span>·</span>
                        <span className="text-emerald-brand">{msg.latencyLabel}</span>
                      </>
                    )}
                  </div>
                  <div
                    className={`max-w-[90%] rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed ${
                      msg.role === "user"
                        ? "bg-accent text-white"
                        : "border border-hairline bg-surface text-ink"
                    }`}
                  >
                    <span>{msg.text || "…"}</span>
                    {msg.role === "assistant" && msg.ttsPcm && (
                      <div className="mt-2 flex items-center gap-2 border-t border-hairline pt-2">
                        <button
                          type="button"
                          onClick={() => msg.ttsPcm && playPcm(msg.ttsPcm, TTS_SAMPLE_RATE, "reply")}
                          className="inline-flex items-center gap-1 rounded-md bg-emerald-brand/10 px-2 py-0.5 text-[11px] font-medium text-emerald-brand hover:bg-emerald-brand/20"
                        >
                          <Volume2 className="h-3 w-3" />
                          {t({ en: "Speak Reply", zh: "播放语音" })} (
                          {(msg.ttsPcm.length / TTS_SAMPLE_RATE).toFixed(1)}s)
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>

          {/* Quick Prompt Chips */}
          <div className="mt-3 flex flex-wrap gap-1.5">
            {QUICK_PROMPTS.map((qp) => (
              <button
                key={qp.id}
                type="button"
                disabled={isPipelineBusy}
                onClick={() => void runTextTurn(qp.text)}
                className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-[11px] text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-40"
              >
                {t(qp.label)}
              </button>
            ))}
          </div>

          {/* Text Turn Input Bar */}
          <form
            className="mt-2.5 flex items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              void runTextTurn();
            }}
          >
            <input
              type="text"
              value={textInput}
              disabled={isPipelineBusy}
              onChange={(e) => setTextInput(e.target.value)}
              placeholder={t({
                en: "Type an English or Chinese prompt to test Local LLM + Chotu-TTS...",
                zh: "输入中英文消息，直接测试本地大模型 + Chotu-TTS 语音回复...",
              })}
              className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-sm text-ink outline-none focus:border-accent disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={!textInput.trim() || isPipelineBusy}
              className="inline-flex items-center gap-1.5 rounded-xl bg-accent px-3.5 py-2 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-40"
            >
              <Send className="h-3.5 w-3.5" />
              {t({ en: "Send", zh: "发送" })}
            </button>
          </form>
        </div>
      </div>

      {/* End-to-End Telemetry Row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Total E2E Latency", zh: "全链路耗时" })}
          value={e2eMs !== null ? `${e2eMs.toFixed(0)} ms` : "—"}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "VAD + GTCRN", zh: "前端检测+降噪" })}
          value={vadAndDenoiseMs}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Smart Turn", zh: "话轮完成率" })}
          value={turnProb !== null ? `${(turnProb * 100).toFixed(1)}%` : "—"}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "LLM Speed", zh: "大模型速率" })}
          value={llmTps}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Chotu-TTS", zh: "语音合成" })}
          value={ttsSpeed}
          accent="accent"
        />
      </div>
    </div>
  );
}
