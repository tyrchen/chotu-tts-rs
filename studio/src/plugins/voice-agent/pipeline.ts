/**
 * Pure state types, presets, bilingual ASR routing, OpenMed-PII redaction helpers,
 * turn telemetry formatters, lazy engine loaders, and stage runners for the
 * 8-stage Voice Agent 2.0 pipeline.
 */

import {
  loadChunkedWasmModel,
  type ChunkedWasmLoaderConstructor,
} from "../../../../crates/tensa-zoo-rt/web/sdk-loader";
import { concatFloat32, trimSilence } from "../../lib/audio";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import { loadWasmModule } from "../../lib/useWasmEngine";

// ---------------------------------------------------------------------------
// Pipeline Stage Registry (8 pure-Rust WASM stages)
// ---------------------------------------------------------------------------

export const STAGE_IDS = {
  WAKE_WORD: 1,
  VAD: 2,
  DENOISE: 3,
  SMART_TURN: 4,
  ASR: 5,
  PRIVACY_GUARD: 6,
  LLM: 7,
  TTS: 8,
} as const;

export const TOTAL_STAGES = 8;

// ---------------------------------------------------------------------------
// WASM Module & Engine Interfaces (pure-Rust engines)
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

export interface WasmMoonshineHandle {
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

export interface PiiSpan {
  start: number;
  end: number;
  byteStart?: number;
  byteEnd?: number;
  label: string;
  text: string;
  score: number;
}

export interface WasmOpenMedPiiHandle {
  detect_json(text: string, minScore: number): string;
  redact_json(text: string, minScore: number, maskStyle: string): string;
  labels_json(): string;
  num_layers(): number;
  hidden_size(): number;
  free(): void;
}

interface WasmOpenMedPiiModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpenMedPii: {
    new (bytes: Uint8Array): WasmOpenMedPiiHandle;
    capabilities_json(): string;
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
  WasmSmolLm2Loader?: ChunkedWasmLoaderConstructor<WasmSmolLm2Handle>;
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

type OptionalLoaderKey = "tinyasr" | "moonshine" | "pii" | "tinystories" | "smollm2";

export interface VoiceAgentEngines {
  oww: WasmOpenWakeWordHandle | null;
  vad: WasmSileroVadHandle | null;
  gtcrn: WasmGtcrnHandle | null;
  turn: WasmSmartTurnHandle | null;
  asr: WasmTinyAsrHandle | null;
  moonshine: WasmMoonshineHandle | null;
  pii: WasmOpenMedPiiHandle | null;
  llm: WasmTinyStoriesHandle | null;
  smollm2: WasmSmolLm2Handle | null;
  chotu: WasmChotuHandle | null;
  g2p: BilingualG2PInstance | null;
  inFlight: Partial<Record<OptionalLoaderKey, Promise<unknown>>>;
}

export function createEmptyEngines(): VoiceAgentEngines {
  return {
    oww: null,
    vad: null,
    gtcrn: null,
    turn: null,
    asr: null,
    moonshine: null,
    pii: null,
    llm: null,
    smollm2: null,
    chotu: null,
    g2p: null,
    inFlight: {},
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

export type AsrEngineMode = "off" | "auto" | "tinyasr" | "moonshine";
export type ResolvedAsrEngine = "none" | "tinyasr" | "moonshine";
export type LlmMode = "lite" | "tinystories" | "smollm2";
export type StageState = "idle" | "loading" | "ready" | "running" | "done" | "standby" | "error";

export type PiiCategory = "identity" | "contact" | "financial" | "secret" | "temporal";

export interface PiiEntityChip {
  label: string;
  chip: string;
  count: number;
  maxScore: number;
  category: PiiCategory;
}

export interface PrivacyRedactionReport {
  enabled: boolean;
  redactedPrompt: string;
  entityChips: PiiEntityChip[];
  redactedCount: number;
  latencyMs: number | null;
  engineLabel: string;
}

export interface TurnTelemetrySummary {
  asrEngine: ResolvedAsrEngine;
  asrLabel: string;
  asrLatencyMs: number | null;
  asrSpeedLabel: string | null;
  privacy: PrivacyRedactionReport | null;
  e2eMs: number | null;
  summaryLine: string;
}

export interface QuickPromptPreset {
  id: string;
  lang: "en" | "zh";
  containsPii?: boolean;
  label: { en: string; zh: string };
  text: string;
}

export const QUICK_PROMPTS: readonly QuickPromptPreset[] = [
  {
    id: "en-pii",
    lang: "en",
    containsPii: true,
    label: { en: "Privacy Guard PII Test (EN)", zh: "英文隐私脱敏测试（PII）" },
    text: "Hi, I am Daniel Brooks, email dan.brooks@northstar.io, phone 415-555-0148, SSN 123-45-6789. Please check my account.",
  },
  {
    id: "zh-pii",
    lang: "zh",
    containsPii: true,
    label: { en: "Bilingual PII Test (ZH+EN)", zh: "中英混合隐私脱敏测试" },
    text: "你好，我是 Alice Chen，邮箱 alice.chen@acme.io，联系电话 415-555-0199，请帮我查询预约状态。",
  },
  {
    id: "en-edge",
    lang: "en",
    label: { en: "Ask about Voice Agent 2.0", zh: "询问端侧语音流水线" },
    text: "Hey Jarvis, how fast is this local voice pipeline?",
  },
  {
    id: "en-story",
    lang: "en",
    label: { en: "Tell a mini story (EN)", zh: "讲一个英文小故事" },
    text: "Once upon a time, a tiny robot woke up inside a browser tab and",
  },
  {
    id: "zh-hello",
    lang: "zh",
    label: { en: "Mandarin greeting (ZH)", zh: "中文语音问候" },
    text: "你好，请介绍一下浏览器里这套八级纯离线语音智能体。",
  },
] as const;

export const DEMO_AUDIO_PRESETS = {
  en: {
    url: "./samples/en_demo.wav",
    lang: "en" as const,
    defaultVoice: "af_heart",
    fallbackTranscript: "Hey Jarvis, how fast is this local voice pipeline?",
  },
  zh: {
    url: "./samples/zh_demo.wav",
    lang: "zh" as const,
    defaultVoice: "zf_wenjing",
    fallbackTranscript: "你好，请介绍一下浏览器里这套八级纯离线语音智能体。",
  },
} as const;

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
  privacyReport?: PrivacyRedactionReport;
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
  redactedCount?: number;
}

export function createInitialStages(): Record<number, StageTelemetry> {
  return {
    [STAGE_IDS.WAKE_WORD]: { state: "idle", latencyMs: null, detail: "OpenWakeWord" },
    [STAGE_IDS.VAD]: { state: "loading", latencyMs: null, detail: "Silero VAD v5" },
    [STAGE_IDS.DENOISE]: { state: "loading", latencyMs: null, detail: "GTCRN 104 KB" },
    [STAGE_IDS.SMART_TURN]: { state: "loading", latencyMs: null, detail: "Smart Turn v3" },
    [STAGE_IDS.ASR]: { state: "standby", latencyMs: null, detail: "Auto (Moonshine / TinyASR)" },
    [STAGE_IDS.PRIVACY_GUARD]: {
      state: "standby",
      latencyMs: null,
      detail: "OpenMed-PII 33M (Off)",
    },
    [STAGE_IDS.LLM]: { state: "standby", latencyMs: null, detail: "Lite Mode (<10 MB)" },
    [STAGE_IDS.TTS]: { state: "loading", latencyMs: null, detail: "Chotu-TTS 909 KB" },
  };
}

// ---------------------------------------------------------------------------
// Pure Bilingual ASR Routing Helpers
// ---------------------------------------------------------------------------

/** Resolves which ASR engine should execute for a given selector mode and target language. */
export function resolveAsrEngine(
  mode: AsrEngineMode,
  turnLang: "en" | "zh",
): ResolvedAsrEngine {
  switch (mode) {
    case "off":
      return "none";
    case "tinyasr":
      return "tinyasr";
    case "moonshine":
      return "moonshine";
    case "auto":
      return turnLang === "en" ? "moonshine" : "tinyasr";
  }
}

/** Infers default spoken language from selected Chotu-TTS voice ID for Auto live-mic routing. */
export function inferLangFromVoice(voiceId: string): "en" | "zh" {
  return voiceId.startsWith("z") ? "zh" : "en";
}

/** Formats a concise human-readable ASR engine badge label. */
export function formatAsrEngineLabel(engine: ResolvedAsrEngine): string {
  switch (engine) {
    case "moonshine":
      return "Moonshine-Tiny 27M (EN)";
    case "tinyasr":
      return "TinyASR (ZH)";
    default:
      return "Demo Transcript (0 MB)";
  }
}

// ---------------------------------------------------------------------------
// Pure OpenMed-PII Privacy Guard Helpers
// ---------------------------------------------------------------------------

const PII_CATEGORY_MAP: Record<string, PiiCategory> = {
  first_name: "identity",
  last_name: "identity",
  user_name: "identity",
  age: "identity",
  gender: "identity",
  date_of_birth: "identity",
  occupation: "identity",
  email: "contact",
  phone_number: "contact",
  fax_number: "contact",
  street_address: "contact",
  city: "contact",
  state: "contact",
  county: "contact",
  country: "contact",
  postcode: "contact",
  url: "contact",
  ssn: "financial",
  credit_debit_card: "financial",
  cvv: "financial",
  pin: "financial",
  account_number: "financial",
  bank_routing_number: "financial",
  swift_bic: "financial",
  tax_id: "financial",
  medical_record_number: "financial",
  health_plan_beneficiary_number: "financial",
  certificate_license_number: "financial",
  license_plate: "financial",
  api_key: "secret",
  password: "secret",
  http_cookie: "secret",
  ipv4: "secret",
  ipv6: "secret",
  mac_address: "secret",
  device_identifier: "secret",
  unique_id: "secret",
  customer_id: "secret",
  employee_id: "secret",
  date: "temporal",
  date_time: "temporal",
  time: "temporal",
  company_name: "temporal",
};

export const PII_CHIP_STYLES: Record<PiiCategory, string> = {
  identity: "border-indigo-400/40 bg-indigo-500/15 text-indigo-300",
  contact: "border-sky-400/40 bg-sky-500/15 text-sky-300",
  financial: "border-rose-400/40 bg-rose-500/15 text-rose-300",
  secret: "border-amber-400/40 bg-amber-500/15 text-amber-300",
  temporal: "border-emerald-400/40 bg-emerald-500/15 text-emerald-300",
};

/** Maps an OpenMed-PII entity label (e.g. `"email"`, `"ssn"`) to a visual color category. */
export function piiCategoryForLabel(label: string): PiiCategory {
  return PII_CATEGORY_MAP[label.toLowerCase()] ?? "identity";
}

/** Formats a PII class label into bracketed chip form, e.g. `"first_name"` -> `"[FIRST_NAME]"`. */
export function formatPiiChipLabel(label: string): string {
  const cleaned = label.trim().replace(/^\[|\]$/g, "").toUpperCase();
  return `[${cleaned || "PII"}]`;
}

/** Aggregates raw OpenMed-PII spans into deduplicated, order-preserving entity chips. */
export function summarizePiiSpans(spans: readonly PiiSpan[]): PiiEntityChip[] {
  const byLabel = new Map<string, PiiEntityChip>();
  for (const span of spans) {
    const key = span.label.toLowerCase();
    const existing = byLabel.get(key);
    if (existing) {
      existing.count += 1;
      if (span.score > existing.maxScore) existing.maxScore = span.score;
    } else {
      byLabel.set(key, {
        label: key,
        chip: formatPiiChipLabel(key),
        count: 1,
        maxScore: span.score,
        category: piiCategoryForLabel(key),
      });
    }
  }
  return Array.from(byLabel.values());
}

/** Runs OpenMed-PII local WASM redaction and returns a privacy-safe report (no raw PII stored). */
export function redactWithOpenMedPii(
  pii: WasmOpenMedPiiHandle,
  rawText: string,
  minScore = 0.5,
): PrivacyRedactionReport {
  const trimmed = rawText.trim();
  if (!trimmed) {
    return {
      enabled: true,
      redactedPrompt: "",
      entityChips: [],
      redactedCount: 0,
      latencyMs: 0,
      engineLabel: "OpenMed-PII 33M",
    };
  }
  const t0 = performance.now();
  const rawJson = pii.redact_json(trimmed, minScore, "label");
  const latencyMs = performance.now() - t0;
  const parsed = JSON.parse(rawJson) as { redacted?: string; spans?: PiiSpan[] };
  const spans = Array.isArray(parsed.spans) ? parsed.spans : [];
  const redactedPrompt = typeof parsed.redacted === "string" ? parsed.redacted : trimmed;
  return {
    enabled: true,
    redactedPrompt,
    entityChips: summarizePiiSpans(spans),
    redactedCount: spans.length,
    latencyMs,
    engineLabel: "OpenMed-PII 33M",
  };
}

/** Formats a compact badge describing Privacy Guard redaction results for telemetry cards. */
export function formatPrivacyTelemetryBadge(report: PrivacyRedactionReport | null): string {
  if (!report || !report.enabled) return "Off";
  const ms = report.latencyMs !== null ? `${report.latencyMs.toFixed(1)} ms` : "—";
  if (report.redactedCount === 0) return `Clean (0 PII) · ${ms}`;
  return `${report.redactedCount} PII masked · ${ms}`;
}

/** Builds a structured turn telemetry summary string combining ASR, Privacy Guard, and E2E latency. */
export function formatTurnTelemetry(params: {
  asrEngine: ResolvedAsrEngine;
  asrLatencyMs: number | null;
  asrSpeedLabel?: string | null;
  privacy: PrivacyRedactionReport | null;
  e2eMs: number | null;
}): TurnTelemetrySummary {
  const asrLabel = formatAsrEngineLabel(params.asrEngine);
  const parts: string[] = [];
  if (params.asrEngine !== "none") {
    const asrMs = params.asrLatencyMs !== null ? `${params.asrLatencyMs.toFixed(0)} ms` : "—";
    parts.push(
      params.asrSpeedLabel
        ? `${asrLabel} (${params.asrSpeedLabel}, ${asrMs})`
        : `${asrLabel} (${asrMs})`,
    );
  }
  if (params.privacy?.enabled) {
    const chips = params.privacy.entityChips.map((c) => c.chip).join(" ");
    const ms =
      params.privacy.latencyMs !== null ? `${params.privacy.latencyMs.toFixed(1)} ms` : "—";
    parts.push(
      params.privacy.redactedCount > 0
        ? `PII Guard: ${params.privacy.redactedCount} masked ${chips} (${ms})`
        : `PII Guard: Clean (${ms})`,
    );
  }
  if (params.e2eMs !== null) {
    parts.push(`E2E ${params.e2eMs.toFixed(0)} ms`);
  }
  return {
    asrEngine: params.asrEngine,
    asrLabel,
    asrLatencyMs: params.asrLatencyMs,
    asrSpeedLabel: params.asrSpeedLabel ?? null,
    privacy: params.privacy,
    e2eMs: params.e2eMs,
    summaryLine: parts.join(" · ") || "Ready",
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
    if (stats.redactedCount && stats.redactedCount > 0) {
      return `已通过本地 OpenMed-PII 隐私守卫自动脱敏 ${stats.redactedCount} 处敏感信息，原始隐私未离开您的浏览器。我已安全收到脱敏后的指令并完成离线处理。`;
    }
    if (lower.includes("天气") || lower.includes("weather")) {
      return "当前运行在完全离线的浏览器沙箱中，我无法访问云端天气接口，但本地语音识别、降噪、隐私脱敏和语音合成已全部就绪。";
    }
    return `收到您的语音指令。Silero VAD 检测到 ${stats.speechFrames} 帧人声，GTCRN 完成实时降噪，Smart Turn 判定话轮结束概率为 ${(stats.turnProb * 100).toFixed(0)}%。整套八级纯 Rust 引擎零云端请求，已在您的浏览器本地完成回复。`;
  }
  if (stats.redactedCount && stats.redactedCount > 0) {
    return `Privacy Guard masked ${stats.redactedCount} sensitive item${stats.redactedCount === 1 ? "" : "s"} locally with OpenMed-PII before my language model ever saw your message. Zero PII left your browser, and I can safely help with your redacted request offline.`;
  }
  if (lower.includes("fast") || lower.includes("speed") || lower.includes("pipeline")) {
    return `All eight pure-Rust WebAssembly engines just ran right inside your browser tab with zero cloud APIs. Silero VAD tracked ${stats.speechFrames} speech frames, GTCRN enhanced the audio (${stats.snrGain}), and Smart Turn confirmed end-of-turn at ${(stats.turnProb * 100).toFixed(0)} percent.`;
  }
  if (lower.includes("story") || lower.includes("once upon")) {
    return "Once upon a time, a tiny voice assistant lived entirely inside a browser tab. Without a single cloud server, it listened, cleaned the noise, guarded privacy locally, thought offline, and spoke right back in milliseconds.";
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
  for (let i = 1; i <= TOTAL_STAGES; i++) {
    const st = stages[i]?.state;
    if (st === "ready" || st === "done" || st === "running") n++;
  }
  return n;
}

export function isCorePipelineReady(stages: Record<number, StageTelemetry>): boolean {
  return (
    (stages[STAGE_IDS.VAD]?.state === "ready" || stages[STAGE_IDS.VAD]?.state === "done") &&
    (stages[STAGE_IDS.DENOISE]?.state === "ready" || stages[STAGE_IDS.DENOISE]?.state === "done")
  );
}

export function formatVadAndDenoiseMs(stages: Record<number, StageTelemetry>): string {
  if (stages[STAGE_IDS.VAD]?.latencyMs != null || stages[STAGE_IDS.DENOISE]?.latencyMs != null) {
    return `${((stages[STAGE_IDS.VAD]?.latencyMs ?? 0) + (stages[STAGE_IDS.DENOISE]?.latencyMs ?? 0)).toFixed(1)} ms`;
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
// 8-Engine Loaders & Teardown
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
  cb.setStage(STAGE_IDS.WAKE_WORD, { state: "loading", detail: "Loading OpenWakeWord..." });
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
    cb.setStage(STAGE_IDS.WAKE_WORD, {
      state: "ready",
      detail: `WASM Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB`,
    });
  } catch {
    if (cb.isCancelled()) return;
    cb.setStage(STAGE_IDS.WAKE_WORD, { state: "standby", detail: "Manual Trigger Ready" });
  }
  if (cb.isCancelled()) return;

  // Stage 2: Silero VAD v5 (INT8 primary, FP16 fallback)
  cb.setStage(STAGE_IDS.VAD, { state: "loading", detail: "Loading Silero VAD v5..." });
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
    cb.setStage(STAGE_IDS.VAD, {
      state: "ready",
      detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB`,
    });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(STAGE_IDS.VAD, {
      state: "error",
      detail: err instanceof Error ? err.message : "Load failed",
    });
  }
  if (cb.isCancelled()) return;

  // Stage 3: GTCRN 104 KB Denoiser
  cb.setStage(STAGE_IDS.DENOISE, { state: "loading", detail: "Loading GTCRN 104 KB..." });
  try {
    const mod = await loadWasmModule<WasmGtcrnModule>("gtcrn_core.js", "gtcrn_core_bg.wasm");
    const { bytes } = await fetchModel("gtcrn_fp16.gtcrn", cb);
    if (cb.isCancelled()) return;
    engines.gtcrn?.free();
    engines.gtcrn = new mod.WasmGtcrn(bytes);
    cb.setStage(STAGE_IDS.DENOISE, {
      state: "ready",
      detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB`,
    });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(STAGE_IDS.DENOISE, {
      state: "error",
      detail: err instanceof Error ? err.message : "Load failed",
    });
  }
  if (cb.isCancelled()) return;

  // Stage 4: Smart Turn v3 (5.39 MiB Q4)
  cb.setStage(STAGE_IDS.SMART_TURN, { state: "loading", detail: "Loading Smart Turn v3..." });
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
    cb.setStage(STAGE_IDS.SMART_TURN, {
      state: "ready",
      detail: `Ready · ${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MB Q4`,
    });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(STAGE_IDS.SMART_TURN, {
      state: "error",
      detail: err instanceof Error ? err.message : "Load failed",
    });
  }
  if (cb.isCancelled()) return;

  // Stage 8: Chotu-TTS 909 KB + Bilingual G2P
  cb.setStage(STAGE_IDS.TTS, { state: "loading", detail: "Loading Chotu-TTS 909 KB..." });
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
    cb.setStage(STAGE_IDS.TTS, {
      state: "ready",
      detail: `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB INT8`,
    });
  } catch (err) {
    if (cb.isCancelled()) return;
    cb.setStage(STAGE_IDS.TTS, {
      state: "error",
      detail: err instanceof Error ? err.message : "Load failed",
    });
  }

  if (!cb.isCancelled()) cb.setDownloadProgress(null);
}

export async function loadOptionalTinyAsr(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmTinyAsrHandle | null> {
  if (engines.asr) return engines.asr;
  if (engines.inFlight.tinyasr) {
    return engines.inFlight.tinyasr as Promise<WasmTinyAsrHandle | null>;
  }

  const task = (async () => {
    cb.setStage(STAGE_IDS.ASR, { state: "loading", detail: "Fetching TinyASR-ZH (18.5 MB)..." });
    try {
      const mod = await loadWasmModule<WasmTinyAsrModule>(
        "tinyasr_core.js",
        "tinyasr_core_bg.wasm",
        "tinyasr_core_relaxed_bg.wasm",
      );
      const { bytes } = await fetchModel("tinyasr_zh_mixed23b.tzf.gz", cb);
      const raw = await maybeGunzip(bytes);
      if (cb.isCancelled()) return null;
      const handle = new mod.WasmTinyAsrEngine(raw);
      engines.asr = handle;
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.ASR, { state: "ready", detail: "Ready · TinyASR-ZH 18.5 MB" });
      return handle;
    } catch (err) {
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.ASR, {
        state: "standby",
        detail: err instanceof Error ? "TinyASR Fallback" : "Fallback",
      });
      return null;
    } finally {
      delete engines.inFlight.tinyasr;
    }
  })();

  engines.inFlight.tinyasr = task;
  return task;
}

export async function loadOptionalMoonshine(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmMoonshineHandle | null> {
  if (engines.moonshine) return engines.moonshine;
  if (engines.inFlight.moonshine) {
    return engines.inFlight.moonshine as Promise<WasmMoonshineHandle | null>;
  }

  const task = (async () => {
    cb.setStage(STAGE_IDS.ASR, {
      state: "loading",
      detail: "Fetching Moonshine-Tiny 27M (17.2 MiB Q4)...",
    });
    try {
      const mod = await loadWasmModule<WasmMoonshineModule>(
        "moonshine_tiny_core.js",
        "moonshine_tiny_core_bg.wasm",
        "moonshine_tiny_core_relaxed_bg.wasm",
      );
      const { bytes } = await fetchModel("moonshine_tiny_q4.mshn", cb);
      if (cb.isCancelled()) return null;
      const handle = new mod.WasmMoonshine(bytes);
      engines.moonshine = handle;
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.ASR, {
        state: "ready",
        detail: "Ready · Moonshine 27M (17.2 MiB Q4)",
      });
      return handle;
    } catch (err) {
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.ASR, {
        state: "standby",
        detail: err instanceof Error ? "Moonshine Fallback" : "Fallback",
      });
      return null;
    } finally {
      delete engines.inFlight.moonshine;
    }
  })();

  engines.inFlight.moonshine = task;
  return task;
}

export async function loadOptionalOpenMedPii(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmOpenMedPiiHandle | null> {
  if (engines.pii) return engines.pii;
  if (engines.inFlight.pii) {
    return engines.inFlight.pii as Promise<WasmOpenMedPiiHandle | null>;
  }

  const task = (async () => {
    cb.setStage(STAGE_IDS.PRIVACY_GUARD, {
      state: "loading",
      detail: "Fetching OpenMed-PII 33M (17.7 MiB Q4)...",
    });
    try {
      const mod = await loadWasmModule<WasmOpenMedPiiModule>(
        "openmed_pii_core.js",
        "openmed_pii_core_bg.wasm",
        "openmed_pii_core_relaxed_bg.wasm",
      );
      const { bytes } = await fetchModel("openmed_pii_33m_q4.pii", cb);
      if (cb.isCancelled()) return null;
      const handle = new mod.WasmOpenMedPii(bytes);
      engines.pii = handle;
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.PRIVACY_GUARD, {
        state: "ready",
        detail: "Ready · OpenMed-PII 33M (54 cls)",
      });
      return handle;
    } catch (err) {
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.PRIVACY_GUARD, {
        state: "error",
        detail: err instanceof Error ? err.message : "OpenMed-PII load failed",
      });
      return null;
    } finally {
      delete engines.inFlight.pii;
    }
  })();

  engines.inFlight.pii = task;
  return task;
}

export async function loadOptionalTinyStories(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmTinyStoriesHandle | null> {
  if (engines.llm) return engines.llm;
  if (engines.inFlight.tinystories) {
    return engines.inFlight.tinystories as Promise<WasmTinyStoriesHandle | null>;
  }

  const task = (async () => {
    cb.setStage(STAGE_IDS.LLM, { state: "loading", detail: "Fetching TinyStories-33M (38 MB)..." });
    try {
      const mod = await loadWasmModule<WasmTinyStoriesModule>(
        "tinystories_core.js",
        "tinystories_core_bg.wasm",
        "tinystories_core_relaxed_bg.wasm",
      );
      const { bytes } = await fetchModel("tinystories_33m_q4.tllm", cb);
      if (cb.isCancelled()) return null;
      const handle = new mod.WasmTinyStories(bytes);
      engines.llm = handle;
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.LLM, { state: "ready", detail: "Ready · TinyStories 38 MB Q4" });
      return handle;
    } catch {
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.LLM, { state: "standby", detail: "Lite Fallback" });
      return null;
    } finally {
      delete engines.inFlight.tinystories;
    }
  })();

  engines.inFlight.tinystories = task;
  return task;
}

export async function loadOptionalSmolLm2(
  engines: VoiceAgentEngines,
  cb: LoaderCallbacks,
): Promise<WasmSmolLm2Handle | null> {
  if (engines.smollm2) return engines.smollm2;
  if (engines.inFlight.smollm2) {
    return engines.inFlight.smollm2 as Promise<WasmSmolLm2Handle | null>;
  }

  const task = (async () => {
    cb.setStage(STAGE_IDS.LLM, {
      state: "loading",
      detail: "Streaming SmolLM2-135M (69.3 MiB Q4)...",
    });
    try {
      const mod = await loadWasmModule<WasmSmolLm2Module>(
        "smollm2_core.js",
        "smollm2_core_bg.wasm",
        "smollm2_core_relaxed_bg.wasm",
      );
      const modelFile = "./models/smollm2_135m_instruct_q4.sllm";
      let handle: WasmSmolLm2Handle;
      let chunked = false;

      if (typeof mod.WasmSmolLm2Loader === "function") {
        const LoaderCtor = mod.WasmSmolLm2Loader;
        const streamed = await loadChunkedWasmModel<WasmSmolLm2Handle>({
          modelUrl: modelFile,
          createLoader: (totalBytes) => new LoaderCtor(totalBytes),
          onProgress: (p) => {
            if (!cb.isCancelled()) {
              cb.setDownloadProgress({
                file: "smollm2_135m_instruct_q4.sllm",
                loaded: p.loaded,
                total: p.total,
              });
            }
          },
        });
        handle = streamed.handle;
        chunked = true;
      } else {
        const { bytes } = await fetchModel("smollm2_135m_instruct_q4.sllm", cb);
        handle = new mod.WasmSmolLm2(bytes);
      }

      if (cb.isCancelled()) {
        handle.free();
        return null;
      }
      engines.smollm2 = handle;
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.LLM, {
        state: "ready",
        detail: chunked ? "Ready · SmolLM2 69 MB (Chunked)" : "Ready · SmolLM2 69 MB Q4",
      });
      return handle;
    } catch {
      cb.setDownloadProgress(null);
      cb.setStage(STAGE_IDS.LLM, { state: "standby", detail: "Lite Fallback" });
      return null;
    } finally {
      delete engines.inFlight.smollm2;
    }
  })();

  engines.inFlight.smollm2 = task;
  return task;
}

export function disposeVoiceEngines(engines: VoiceAgentEngines): void {
  engines.oww?.free();
  engines.vad?.free();
  engines.gtcrn?.free();
  engines.turn?.free();
  engines.asr?.free();
  engines.moonshine?.free();
  engines.pii?.free();
  engines.llm?.free();
  engines.smollm2?.free();
  engines.chotu?.free();
  engines.oww = null;
  engines.vad = null;
  engines.gtcrn = null;
  engines.turn = null;
  engines.asr = null;
  engines.moonshine = null;
  engines.pii = null;
  engines.llm = null;
  engines.smollm2 = null;
  engines.chotu = null;
  engines.g2p = null;
  engines.inFlight = {};
}

// ---------------------------------------------------------------------------
// Stage 7 (LLM Streaming) & Stage 8 (Chotu-TTS Chunked Synthesis)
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

export function transcribeWithMoonshine(
  moonshine: WasmMoonshineHandle,
  pcm16k: Float32Array,
  fallbackText: string,
  padMs = 180,
): { text: string; latencyMs: number; xrt: number; tokenCount: number; audioSec: number } {
  const t0 = performance.now();
  const trimmed = trimSilence(pcm16k, SAMPLE_RATE_16K, padMs);
  const rawJson = moonshine.transcribe_json(trimmed, 0);
  const latencyMs = performance.now() - t0;
  const parsed = JSON.parse(rawJson) as {
    text?: string;
    tokenCount?: number;
    audioSec?: number;
  };
  const audioSec =
    typeof parsed.audioSec === "number" && parsed.audioSec > 0
      ? parsed.audioSec
      : trimmed.length / SAMPLE_RATE_16K;
  const latencySec = Math.max(latencyMs / 1000, 1e-5);
  const xrt = audioSec > 0 ? audioSec / latencySec : 0;
  const text = parsed.text && parsed.text.trim().length > 0 ? parsed.text.trim() : fallbackText;
  return {
    text,
    latencyMs,
    xrt,
    tokenCount: parsed.tokenCount ?? 0,
    audioSec,
  };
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
