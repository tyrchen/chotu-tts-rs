/** Pure state types, presets, formatting helpers, engine loaders, and stage runners for the 7-stage Voice Agent. */

import { concatFloat32, trimSilence } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import { loadWasmModule } from "../../lib/useWasmEngine";

// ---------------------------------------------------------------------------
// WASM Module & Engine Interfaces (7 pure-Rust engines)
// ---------------------------------------------------------------------------

export interface WasmOpenWakeWordHandle {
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

export interface WasmSileroVadHandle {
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

export interface WasmGtcrnHandle {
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

export interface WasmSmartTurnHandle {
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

export interface WasmTinyAsrHandle {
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

export interface WasmTinyStoriesHandle {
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

export interface WasmSmolLm2Handle {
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

export interface WasmChotuHandle {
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

export interface BilingualG2PInstance {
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

export interface VoiceAgentEngines {
  oww: WasmOpenWakeWordHandle | null;
  vad: WasmSileroVadHandle | null;
  gtcrn: WasmGtcrnHandle | null;
  turn: WasmSmartTurnHandle | null;
  asr: WasmTinyAsrHandle | null;
  llm: WasmTinyStoriesHandle | null;
  smollm2: WasmSmolLm2Handle | null;
  chotu: WasmChotuHandle | null;
  g2p: BilingualG2PInstance | null;
}

export function createEmptyEngines(): VoiceAgentEngines {
  return {
    oww: null,
    vad: null,
    gtcrn: null,
    turn: null,
    asr: null,
    llm: null,
    smollm2: null,
    chotu: null,
    g2p: null,
  };
}

// ---------------------------------------------------------------------------
// Pipeline Constants, Presets & State Types
// ---------------------------------------------------------------------------

export const SAMPLE_RATE_16K = 16_000;
export const TTS_SAMPLE_RATE = 24_000;
export const VAD_CHUNK_SAMPLES = 512;
export const GTCRN_HOP_SAMPLES = 256;

export const DEFAULT_WAKE_WORDS = ["Hey Jarvis", "Alexa", "Hey Mycroft"] as const;

export const VOICE_OPTIONS = [
  { id: "af_heart", label: "Heart (EN F)", lang: "en" as const },
  { id: "am_adam", label: "Adam (EN M)", lang: "en" as const },
  { id: "zf_wenjing", label: "文静 (ZH+EN F)", lang: "zh" as const },
  { id: "zm_zheyuan", label: "哲远 (ZH+EN M)", lang: "zh" as const },
] as const;

export const QUICK_PROMPTS = [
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
] as const;

export type LlmMode = "lite" | "tinystories" | "smollm2";
export type StageState = "idle" | "loading" | "ready" | "running" | "done" | "standby" | "error";

export interface StageTelemetry {
  state: StageState;
  latencyMs: number | null;
  detail: string;
}

export interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  text: string;
  sourceBadge: string;
  lang: "en" | "zh";
  ttsPcm?: Float32Array;
  latencyLabel?: string;
}

export interface DownloadProgress {
  file: string;
  loaded: number;
  total: number | null;
}

export interface AcousticStats {
  speechFrames: number;
  snrGain: string;
  turnProb: number;
}

export function createInitialStages(): Record<number, StageTelemetry> {
  return {
    1: { state: "idle", latencyMs: null, detail: "OpenWakeWord" },
    2: { state: "loading", latencyMs: null, detail: "Silero VAD v5" },
    3: { state: "loading", latencyMs: null, detail: "GTCRN 104 KB" },
    4: { state: "loading", latencyMs: null, detail: "Smart Turn v3" },
    5: { state: "standby", latencyMs: null, detail: "Optional 18.5 MB" },
    6: { state: "standby", latencyMs: null, detail: "Lite Mode (<10 MB)" },
    7: { state: "loading", latencyMs: null, detail: "Chotu-TTS 909 KB" },
  };
}

// ---------------------------------------------------------------------------
// Pure Formatting, Reply & Pipeline Telemetry Helpers
// ---------------------------------------------------------------------------

export function containsCjk(text: string): boolean {
  return /[\u4e00-\u9fff]/.test(text);
}

export function selectVoiceForLang(voiceId: string, turnLang: "en" | "zh"): string {
  if (turnLang === "zh") {
    return voiceId.startsWith("z") ? voiceId : "zf_wenjing";
  }
  return voiceId.startsWith("a") || voiceId.startsWith("b") ? voiceId : "af_heart";
}

export function buildDeterministicReply(
  userText: string,
  turnLang: "en" | "zh",
  stats: AcousticStats,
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

export function formatStorySeed(userText: string): string {
  const trimmed = userText.trim();
  if (/^(once upon|one day|one sunny|in a |deep in|there was)/i.test(trimmed)) {
    return trimmed;
  }
  return `Once upon a time, a friendly assistant heard "${trimmed.slice(0, 48)}". It smiled and said, "`;
}

export function countReadyStages(stages: Record<number, StageTelemetry>): number {
  let n = 0;
  for (let i = 1; i <= 7; i++) {
    const st = stages[i]?.state;
    if (st === "ready" || st === "done" || st === "running") n++;
  }
  return n;
}

export function isCorePipelineReady(stages: Record<number, StageTelemetry>): boolean {
  return (
    (stages[2]?.state === "ready" || stages[2]?.state === "done") &&
    (stages[3]?.state === "ready" || stages[3]?.state === "done")
  );
}

export function formatVadAndDenoiseMs(stages: Record<number, StageTelemetry>): string {
  if (stages[2]?.latencyMs != null || stages[3]?.latencyMs != null) {
    return `${((stages[2]?.latencyMs ?? 0) + (stages[3]?.latencyMs ?? 0)).toFixed(1)} ms`;
  }
  return "—";
}

export function stageDotClass(state: StageState): string {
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
}

export function stageBorderClass(state: StageState): string {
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
}

export async function maybeGunzip(bytes: Uint8Array): Promise<Uint8Array> {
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
// 7-Engine Loaders & Teardown
// ---------------------------------------------------------------------------

interface LoaderCallbacks {
  setStage: (id: number, patch: Partial<StageTelemetry>) => void;
  setDownloadProgress: (p: DownloadProgress | null) => void;
  isCancelled: () => boolean;
}

function fetchModel(
  file: string,
  cb: LoaderCallbacks,
): Promise<{ bytes: Uint8Array }> {
  return loadStudioModelBytes(file, {
    onProgress: (p) => {
      if (!cb.isCancelled()) {
        cb.setDownloadProgress({ file, loaded: p.loaded, total: p.total });
      }
    },
  });
}

export async function loadCoreVoiceEngines(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks & {
    setWakeWordNames: (names: string[]) => void;
    loadVoiceEmbedding: (vid: string) => Promise<Float32Array>;
  },
): Promise<void> {
  // Stage 1: OpenWakeWord (graceful standby if vendor/model absent)
  cb.setStage(1, { state: "loading", detail: "Loading OpenWakeWord..." });
  try {
    const mod = await loadWasmModule<WasmOpenWakeWordModule>(
      "openwakeword_core.js",
      "openwakeword_core_bg.wasm",
    );
    const { bytes } = await fetchModel("openwakeword_v01_i8.oww", cb);
    if (cb.isCancelled()) return;
    engines.oww?.free();
    const handle = new mod.WasmOpenWakeWord(bytes);
    engines.oww = handle;
    try {
      const names = JSON.parse(handle.wake_word_names_json()) as string[];
      if (Array.isArray(names) && names.length > 0) cb.setWakeWordNames(names);
    } catch {
      // keep defaults
    }
    cb.setStage(1, {
      state: "ready",
      detail: `WASM Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB`,
    });
  } catch {
    if (cb.isCancelled()) return;
    cb.setStage(1, { state: "standby", detail: "Manual Trigger Ready" });
  }
  if (cb.isCancelled()) return;

  // Stage 2: Silero VAD v5 (INT8 primary, FP16 fallback)
  cb.setStage(2, { state: "loading", detail: "Loading Silero VAD v5..." });
  try {
    const mod = await loadWasmModule<WasmSileroModule>(
      "silero_vad_core.js",
      "silero_vad_core_bg.wasm",
    );
    let bytes: Uint8Array;
    try {
      bytes = (await fetchModel("silero_vad_v5_i8.svad", cb)).bytes;
    } catch {
      bytes = (await fetchModel("silero_vad_v5_fp16.svad", cb)).bytes;
    }
    if (cb.isCancelled()) return;
    engines.vad?.free();
    engines.vad = new mod.WasmSileroVad(bytes);
    cb.setStage(2, { state: "ready", detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB` });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(2, { state: "error", detail: err instanceof Error ? err.message : "Load failed" });
  }
  if (cb.isCancelled()) return;

  // Stage 3: GTCRN 104 KB Denoiser
  cb.setStage(3, { state: "loading", detail: "Loading GTCRN 104 KB..." });
  try {
    const mod = await loadWasmModule<WasmGtcrnModule>("gtcrn_core.js", "gtcrn_core_bg.wasm");
    const { bytes } = await fetchModel("gtcrn_fp16.gtcrn", cb);
    if (cb.isCancelled()) return;
    engines.gtcrn?.free();
    engines.gtcrn = new mod.WasmGtcrn(bytes);
    cb.setStage(3, { state: "ready", detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB` });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(3, { state: "error", detail: err instanceof Error ? err.message : "Load failed" });
  }
  if (cb.isCancelled()) return;

  // Stage 4: Smart Turn v3 (5.39 MiB Q4)
  cb.setStage(4, { state: "loading", detail: "Loading Smart Turn v3..." });
  try {
    const mod = await loadWasmModule<WasmSmartTurnModule>(
      "smart_turn_core.js",
      "smart_turn_core_bg.wasm",
      "smart_turn_core_relaxed_bg.wasm",
    );
    const { bytes } = await fetchModel("smart_turn_v3_q4.sturn", cb);
    if (cb.isCancelled()) return;
    engines.turn?.free();
    engines.turn = new mod.WasmSmartTurn(bytes);
    cb.setStage(4, {
      state: "ready",
      detail: `Ready · ${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MB Q4`,
    });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(4, { state: "error", detail: err instanceof Error ? err.message : "Load failed" });
  }
  if (cb.isCancelled()) return;

  // Stage 7: Chotu-TTS 909 KB + Bilingual G2P
  cb.setStage(7, { state: "loading", detail: "Loading Chotu-TTS 909 KB..." });
  try {
    const g2pUrl = new URL("./workers/g2p.js", window.location.href).href;
    const [mod, g2pMod, vocab, zhTable, enLexBuf] = await Promise.all([
      loadWasmModule<WasmChotuModule>("chotu_tts_core.js", "chotu_tts_core_bg.wasm"),
      import(/* @vite-ignore */ g2pUrl) as Promise<G2PModule>,
      fetch(new URL("./models/vocab.json", window.location.href).href).then((r) => r.json()),
      fetch(new URL("./data/zh_pinyin_ipa.json", window.location.href).href).then((r) => r.json()),
      fetch(new URL("./data/en_lexicon.clex", window.location.href).href).then((r) =>
        r.arrayBuffer(),
      ),
    ]);
    const { bytes } = await fetchModel("chotu_v0_3_stream_i8.ctts", cb);
    if (cb.isCancelled()) return;
    engines.chotu?.free();
    engines.chotu = new mod.WasmChotuEngine(bytes);
    engines.g2p = new g2pMod.BilingualG2P(
      vocab as Record<string, number>,
      zhTable as Record<string, string>,
      g2pMod.decodeLexicon(enLexBuf),
    );
    await cb.loadVoiceEmbedding("af_heart");
    if (cb.isCancelled()) return;
    cb.setStage(7, {
      state: "ready",
      detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB INT8`,
    });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(7, { state: "error", detail: err instanceof Error ? err.message : "Load failed" });
  }

  if (!cb.isCancelled()) cb.setDownloadProgress(null);
}

export async function loadOptionalTinyAsr(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmTinyAsrHandle | null> {
  if (engines.asr) return engines.asr;
  cb.setStage(5, { state: "loading", detail: "Fetching TinyASR (18.5 MB)..." });
  try {
    const mod = await loadWasmModule<WasmTinyAsrModule>(
      "tinyasr_core.js",
      "tinyasr_core_bg.wasm",
      "tinyasr_core_relaxed_bg.wasm",
    );
    const { bytes } = await fetchModel("tinyasr_zh_mixed23b.tzf.gz", cb);
    const raw = await maybeGunzip(bytes);
    const handle = new mod.WasmTinyAsrEngine(raw);
    engines.asr = handle;
    cb.setDownloadProgress(null);
    cb.setStage(5, { state: "ready", detail: "Ready · 18.5 MB Mixed" });
    return handle;
  } catch (err) {
    cb.setDownloadProgress(null);
    cb.setStage(5, {
      state: "standby",
      detail: err instanceof Error ? "Fallback Prompt Mode" : "Fallback",
    });
    return null;
  }
}

export async function loadOptionalTinyStories(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmTinyStoriesHandle | null> {
  if (engines.llm) return engines.llm;
  cb.setStage(6, { state: "loading", detail: "Fetching TinyStories-33M (38 MB)..." });
  try {
    const mod = await loadWasmModule<WasmTinyStoriesModule>(
      "tinystories_core.js",
      "tinystories_core_bg.wasm",
      "tinystories_core_relaxed_bg.wasm",
    );
    const { bytes } = await fetchModel("tinystories_33m_q4.tllm", cb);
    const handle = new mod.WasmTinyStories(bytes);
    engines.llm = handle;
    cb.setDownloadProgress(null);
    cb.setStage(6, { state: "ready", detail: "Ready · 38.0 MB Q4" });
    return handle;
  } catch {
    cb.setDownloadProgress(null);
    cb.setStage(6, { state: "standby", detail: "Lite Fallback" });
    return null;
  }
}

export async function loadOptionalSmolLm2(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmSmolLm2Handle | null> {
  if (engines.smollm2) return engines.smollm2;
  cb.setStage(6, { state: "loading", detail: "Fetching SmolLM2-135M (69 MB)..." });
  try {
    const mod = await loadWasmModule<WasmSmolLm2Module>(
      "smollm2_core.js",
      "smollm2_core_bg.wasm",
      "smollm2_core_relaxed_bg.wasm",
    );
    const { bytes } = await fetchModel("smollm2_135m_instruct_q4.sllm", cb);
    const handle = new mod.WasmSmolLm2(bytes);
    engines.smollm2 = handle;
    cb.setDownloadProgress(null);
    cb.setStage(6, { state: "ready", detail: "Ready · SmolLM2 69 MB Q4" });
    return handle;
  } catch {
    cb.setDownloadProgress(null);
    cb.setStage(6, { state: "standby", detail: "Lite Fallback" });
    return null;
  }
}

export function disposeVoiceEngines(engines: VoiceAgentEngines): void {
  engines.oww?.free();
  engines.vad?.free();
  engines.gtcrn?.free();
  engines.turn?.free();
  engines.asr?.free();
  engines.llm?.free();
  engines.smollm2?.free();
  engines.chotu?.free();
  engines.oww = null;
  engines.vad = null;
  engines.gtcrn = null;
  engines.turn = null;
  engines.asr = null;
  engines.llm = null;
  engines.smollm2 = null;
  engines.chotu = null;
  engines.g2p = null;
}

// ---------------------------------------------------------------------------
// Stage 6 (LLM Streaming) & Stage 7 (Chotu-TTS Chunked Synthesis)
// ---------------------------------------------------------------------------

export async function streamSmolLm2Reply(
  smol: WasmSmolLm2Handle,
  userText: string,
  shouldAbort: () => boolean,
  onProgress: (text: string, tokens: number, tpsLabel: string) => void,
): Promise<{ replyText: string; generatedTokens: number; elapsedMs: number }> {
  const t0 = performance.now();
  smol.chat_start(
    "You are a concise, helpful offline voice assistant. Reply in 1-2 short clear sentences.",
    userText,
  );
  const eosId = smol.eos_token_id;
  const genIds: number[] = [];
  const maxTokens = 64;
  let replyText = "";

  await new Promise<void>((r) => setTimeout(r, 0));
  const tDec0 = performance.now();
  for (let step = 0; step < maxTokens; step++) {
    if (shouldAbort() || smol.cached_len >= smol.max_pos) break;
    const nextId = smol.generate_next_token(0.35, 40, 0.9, Math.random());
    if (nextId === eosId || nextId === 0) break;
    genIds.push(nextId);

    const decoded = smol.decode_ids(Uint32Array.from(genIds));
    const elapsed = Math.max(0.5, performance.now() - tDec0);
    const tps = (genIds.length * 1000) / elapsed;
    replyText = decoded.replace(/\s+/g, " ").trim();
    onProgress(replyText, genIds.length, `${tps.toFixed(1)} tok/s`);
    if (step % 2 === 1) {
      await new Promise<void>((r) => setTimeout(r, 0));
    }
  }
  return { replyText, generatedTokens: genIds.length, elapsedMs: performance.now() - t0 };
}

export async function streamTinyStoriesReply(
  llm: WasmTinyStoriesHandle,
  userText: string,
  shouldAbort: () => boolean,
  onProgress: (text: string, tokens: number, tpsLabel: string) => void,
): Promise<{ replyText: string; generatedTokens: number; elapsedMs: number }> {
  const t0 = performance.now();
  llm.reset();
  const seedPrompt = formatStorySeed(userText);
  const promptIds = llm.prefill(seedPrompt);
  const eosId = llm.eos_token_id;
  let curToken = promptIds.length > 0 ? (promptIds[promptIds.length - 1] ?? eosId) : eosId;
  const genIds: number[] = [];
  const maxTokens = 44;
  let replyText = "";

  await new Promise<void>((r) => setTimeout(r, 0));
  const tDec0 = performance.now();
  for (let step = 0; step < maxTokens; step++) {
    if (shouldAbort() || llm.cached_len >= llm.max_pos) break;
    const nextId = llm.step_token(curToken, 0.72, 40, 0.9, Math.random());
    if (nextId === eosId) break;
    genIds.push(nextId);
    curToken = nextId;

    const decoded = llm.decode_ids(Uint32Array.from(genIds));
    const elapsed = Math.max(0.5, performance.now() - tDec0);
    const tps = (genIds.length * 1000) / elapsed;
    replyText = `${seedPrompt}${decoded}`.replace(/\s+/g, " ").trim();
    onProgress(replyText, genIds.length, `${tps.toFixed(0)} tok/s`);
    if (step % 3 === 2) {
      await new Promise<void>((r) => setTimeout(r, 0));
    }
  }
  return { replyText, generatedTokens: genIds.length, elapsedMs: performance.now() - t0 };
}

export function runStage4Turn(
  turn: WasmSmartTurnHandle | null,
  pcm16k: Float32Array,
  defaultProb: number,
): { prob: number; latencyMs: number | null; detail: string; state: StageState } {
  if (!turn) {
    return { prob: defaultProb, latencyMs: null, detail: "Smart Turn not ready", state: "standby" };
  }
  const t0 = performance.now();
  const prob = turn.predict_pcm(pcm16k);
  const latencyMs = performance.now() - t0;
  return {
    prob,
    latencyMs,
    detail: `${prob >= 0.5 ? "Complete" : "Incomplete"} ${(prob * 100).toFixed(0)}% · ${latencyMs.toFixed(0)} ms`,
    state: "done",
  };
}

export function transcribeWithTinyAsr(
  asr: WasmTinyAsrHandle,
  pcm16k: Float32Array,
  fallbackText: string,
  padMs = 160,
): { text: string; latencyMs: number } {
  const t0 = performance.now();
  const trimmed = trimSilence(pcm16k, SAMPLE_RATE_16K, padMs);
  const rawJson = asr.transcribeJsonWithGain
    ? asr.transcribeJsonWithGain(trimmed, 0, 1, true)
    : asr.transcribeJson(trimmed, 0, 1);
  const latencyMs = performance.now() - t0;
  const parsed = JSON.parse(rawJson) as { text?: string };
  const text = parsed.text && parsed.text.trim().length > 0 ? parsed.text.trim() : fallbackText;
  return { text, latencyMs };
}

export function synthesizeChotuReply(
  chotu: WasmChotuHandle,
  g2p: BilingualG2PInstance,
  replyText: string,
  voiceVec: Float32Array,
): { pcm24k: Float32Array; ttsMs: number; xrt: number; audioSec: number } | null {
  const t0 = performance.now();
  const { ids } = g2p.ids(replyText);
  if (ids.length <= 2) return null;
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
  const ttsMs = performance.now() - t0;
  const audioSec = pcm24k.length / TTS_SAMPLE_RATE;
  const xrt = audioSec / Math.max(ttsMs / 1000, 1e-4);
  return { pcm24k, ttsMs, xrt, audioSec };
}
