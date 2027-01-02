import {
  Bot,
  Cpu,
  FileAudio,
  Languages,
  Loader2,
  Lock,
  Mic,
  MicOff,
  Radio,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import {
  computeRms,
  computeSnrDb,
  concatFloat32,
  decodeAudioBlobTo16k,
  downloadWav,
  mixWhiteNoise,
  useAudioPlayback,
} from "../../lib/audio";
import { useMicCapture } from "../../lib/useMicCapture";
import type { PluginWorkspaceProps } from "../types";
import {
  DEFAULT_WAKE_WORDS,
  DEMO_AUDIO_PRESETS,
  GTCRN_HOP_SAMPLES,
  SAMPLE_RATE_16K,
  STAGE_IDS,
  TOTAL_STAGES,
  TTS_SAMPLE_RATE,
  VAD_CHUNK_SAMPLES,
  VOICE_OPTIONS,
  buildDeterministicReply,
  containsCjk,
  countReadyStages,
  createEmptyEngines,
  createInitialStages,
  disposeVoiceEngines,
  formatAsrEngineLabel,
  formatPrivacyTelemetryBadge,
  formatTurnTelemetry,
  formatVadAndDenoiseMs,
  inferLangFromVoice,
  isCorePipelineReady,
  loadCoreVoiceEngines,
  loadOptionalMoonshine,
  loadOptionalOpenMedPii,
  loadOptionalSmolLm2,
  loadOptionalTinyAsr,
  loadOptionalTinyStories,
  redactWithOpenMedPii,
  resolveAsrEngine,
  runStage4Turn,
  selectVoiceForLang,
  streamSmolLm2Reply,
  streamTinyStoriesReply,
  synthesizeChotuReply,
  transcribeWithMoonshine,
  transcribeWithTinyAsr,
  type AcousticStats,
  type AsrEngineMode,
  type ChatMessage,
  type DownloadProgress,
  type LlmMode,
  type PrivacyRedactionReport,
  type ResolvedAsrEngine,
  type StageTelemetry,
  type VoiceAgentEngines,
} from "./pipeline";
import { StagePipelineCard } from "./StagePipelineCard";
import { VoiceConsolePanel } from "./VoiceConsolePanel";

export function VoiceAgentWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();

  // Pipeline Configuration Toggles
  const [selectedWakeIdx, setSelectedWakeIdx] = useState(0);
  const [wakeWordNames, setWakeWordNames] = useState<string[]>([...DEFAULT_WAKE_WORDS]);
  const [injectNoise, setInjectNoise] = useState(true);
  const [denoiseEnabled, setDenoiseEnabled] = useState(true);
  const [asrMode, setAsrMode] = useState<AsrEngineMode>("auto");
  const [activeAsrEngine, setActiveAsrEngine] = useState<ResolvedAsrEngine>("none");
  const [asrSpeedLabel, setAsrSpeedLabel] = useState<string | null>(null);
  const [privacyGuardEnabled, setPrivacyGuardEnabled] = useState(false);
  const [lastPrivacyReport, setLastPrivacyReport] = useState<PrivacyRedactionReport | null>(null);
  const [llmMode, setLlmMode] = useState<LlmMode>("lite");
  const [voiceId, setVoiceId] = useState("af_heart");

  // Stage telemetry & live signals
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
  const [stages, setStages] = useState<Record<number, StageTelemetry>>(createInitialStages);

  // Global status, audio waveforms & chat transcript
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);
  const [isPipelineBusy, setIsPipelineBusy] = useState(false);
  const [micStateLabel, setMicStateLabel] = useState("Idle");
  const [e2eMs, setE2eMs] = useState<number | null>(null);
  const [textInput, setTextInput] = useState("");
  const [inputPcm, setInputPcm] = useState<Float32Array | null>(null);
  const [denoisedPcm, setDenoisedPcm] = useState<Float32Array | null>(null);
  const [replyPcm, setReplyPcm] = useState<Float32Array | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const enginesRef = useRef<VoiceAgentEngines>(createEmptyEngines());
  const voiceCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const playback = useAudioPlayback<"input" | "denoised" | "reply">();

  // Streaming mic ring/frame buffers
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

  // Fresh refs to avoid stale closures in streaming mic callbacks
  const denoiseEnabledRef = useRef(denoiseEnabled);
  denoiseEnabledRef.current = denoiseEnabled;
  const selectedWakeIdxRef = useRef(selectedWakeIdx);
  selectedWakeIdxRef.current = selectedWakeIdx;
  const asrModeRef = useRef(asrMode);
  asrModeRef.current = asrMode;
  const privacyGuardEnabledRef = useRef(privacyGuardEnabled);
  privacyGuardEnabledRef.current = privacyGuardEnabled;
  const voiceIdRef = useRef(voiceId);
  voiceIdRef.current = voiceId;

  const setStage = useCallback((id: number, patch: Partial<StageTelemetry>) => {
    setStages((prev) => ({
      ...prev,
      [id]: { ...(prev[id] ?? { state: "idle", latencyMs: null, detail: "" }), ...patch },
    }));
  }, []);

  const playTrack = useCallback(
    (pcm: Float32Array, sampleRate: number, track: "input" | "denoised" | "reply") => {
      playback.play(pcm, sampleRate, track, { normalize: true });
    },
    [playback.play],
  );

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

  const loaderCallbacks = useCallback(
    (isCancelled: () => boolean) => ({ setStage, setDownloadProgress, isCancelled }),
    [setStage],
  );

  const ensureTinyAsr = useCallback(
    () => loadOptionalTinyAsr(enginesRef.current, loaderCallbacks(() => !mountedRef.current)),
    [loaderCallbacks],
  );

  const ensureMoonshine = useCallback(
    () => loadOptionalMoonshine(enginesRef.current, loaderCallbacks(() => !mountedRef.current)),
    [loaderCallbacks],
  );

  const ensureOpenMedPii = useCallback(
    () => loadOptionalOpenMedPii(enginesRef.current, loaderCallbacks(() => !mountedRef.current)),
    [loaderCallbacks],
  );

  const ensureTinyStories = useCallback(
    () => loadOptionalTinyStories(enginesRef.current, loaderCallbacks(() => !mountedRef.current)),
    [loaderCallbacks],
  );

  const ensureSmolLm2 = useCallback(
    () => loadOptionalSmolLm2(enginesRef.current, loaderCallbacks(() => !mountedRef.current)),
    [loaderCallbacks],
  );

  useEffect(() => {
    let cancelled = false;
    mountedRef.current = true;
    void loadCoreVoiceEngines(enginesRef.current, {
      ...loaderCallbacks(() => cancelled || !mountedRef.current),
      setWakeWordNames,
      loadVoiceEmbedding,
    });
    return () => {
      cancelled = true;
      mountedRef.current = false;
      abortLlmRef.current = true;
      playback.stop();
      disposeVoiceEngines(enginesRef.current);
    };
  }, [loadVoiceEmbedding, loaderCallbacks, playback.stop]);

  const handleSelectAsrMode = useCallback(
    async (next: AsrEngineMode) => {
      setAsrMode(next);
      asrModeRef.current = next;
      if (next === "moonshine") {
        setActiveAsrEngine("moonshine");
        if (!enginesRef.current.moonshine) {
          await ensureMoonshine();
        } else {
          setStage(STAGE_IDS.ASR, {
            state: "ready",
            detail: "Ready · Moonshine 27M (17.2 MiB Q4)",
          });
        }
      } else if (next === "tinyasr") {
        setActiveAsrEngine("tinyasr");
        if (!enginesRef.current.asr) {
          await ensureTinyAsr();
        } else {
          setStage(STAGE_IDS.ASR, {
            state: "ready",
            detail: "Ready · TinyASR-ZH 18.5 MB",
          });
        }
      } else if (next === "auto") {
        const inferred = resolveAsrEngine("auto", inferLangFromVoice(voiceIdRef.current));
        setActiveAsrEngine(inferred);
        setStage(STAGE_IDS.ASR, {
          state: "standby",
          detail: "Auto (Lazy EN Moonshine / ZH TinyASR)",
        });
      } else {
        setActiveAsrEngine("none");
        setStage(STAGE_IDS.ASR, { state: "standby", detail: "Off · Demo Transcript (0 MB)" });
      }
    },
    [ensureMoonshine, ensureTinyAsr, setStage],
  );

  const handleTogglePrivacyGuard = useCallback(
    async (explicit?: boolean) => {
      const next = explicit ?? !privacyGuardEnabledRef.current;
      setPrivacyGuardEnabled(next);
      privacyGuardEnabledRef.current = next;
      if (next) {
        if (!enginesRef.current.pii) {
          await ensureOpenMedPii();
        } else {
          setStage(STAGE_IDS.PRIVACY_GUARD, {
            state: "ready",
            detail: "Ready · OpenMed-PII 33M (54 cls)",
          });
        }
      } else {
        setLastPrivacyReport(null);
        setStage(STAGE_IDS.PRIVACY_GUARD, {
          state: "standby",
          latencyMs: null,
          detail: "OpenMed-PII 33M (Off)",
        });
      }
    },
    [ensureOpenMedPii, setStage],
  );

  const handleSelectLlmMode = useCallback(
    async (next: LlmMode) => {
      setLlmMode(next);
      if (next === "tinystories") {
        if (!enginesRef.current.llm) await ensureTinyStories();
        else setStage(STAGE_IDS.LLM, { state: "ready", detail: "Ready · TinyStories 38 MB Q4" });
      } else if (next === "smollm2") {
        if (!enginesRef.current.smollm2) await ensureSmolLm2();
        else setStage(STAGE_IDS.LLM, { state: "ready", detail: "Ready · SmolLM2 69 MB Q4" });
      } else {
        setStage(STAGE_IDS.LLM, { state: "standby", detail: "Lite Mode (<10 MB)" });
      }
    },
    [ensureSmolLm2, ensureTinyStories, setStage],
  );

  // -------------------------------------------------------------------------
  // Stage 5 (Bilingual ASR) & Stage 6 (Privacy Guard: OpenMed-PII 33M)
  // -------------------------------------------------------------------------

  const runBilingualAsr = useCallback(
    async (
      pcm16k: Float32Array,
      turnLang: "en" | "zh",
      fallbackTranscript: string,
      padMs: number,
    ): Promise<{
      text: string;
      resolvedEngine: ResolvedAsrEngine;
      latencyMs: number;
      speedLabel: string | null;
      sourceSuffix: string;
    }> => {
      const target = resolveAsrEngine(asrModeRef.current, turnLang);
      setActiveAsrEngine(target);

      if (target === "moonshine") {
        const moonshine = await ensureMoonshine();
        if (moonshine) {
          setStage(STAGE_IDS.ASR, { state: "running", detail: "Moonshine-Tiny 27M..." });
          const res = transcribeWithMoonshine(moonshine, pcm16k, fallbackTranscript, padMs);
          const speedLabel = `${res.xrt.toFixed(1)}× RT`;
          setAsrSpeedLabel(speedLabel);
          setStage(STAGE_IDS.ASR, {
            state: "done",
            latencyMs: res.latencyMs,
            detail: `Moonshine · ${speedLabel} · ${res.latencyMs.toFixed(0)} ms`,
          });
          return {
            text: res.text,
            resolvedEngine: "moonshine",
            latencyMs: res.latencyMs,
            speedLabel,
            sourceSuffix: "Moonshine 27M",
          };
        }
      } else if (target === "tinyasr") {
        const asr = await ensureTinyAsr();
        if (asr) {
          setStage(STAGE_IDS.ASR, { state: "running", detail: "TinyASR-ZH transcribing..." });
          const res = transcribeWithTinyAsr(asr, pcm16k, fallbackTranscript, padMs);
          setAsrSpeedLabel(null);
          setStage(STAGE_IDS.ASR, {
            state: "done",
            latencyMs: res.latencyMs,
            detail: `TinyASR-ZH · ${res.latencyMs.toFixed(0)} ms`,
          });
          return {
            text: res.text,
            resolvedEngine: "tinyasr",
            latencyMs: res.latencyMs,
            speedLabel: null,
            sourceSuffix: "TinyASR-ZH",
          };
        }
      }

      setAsrSpeedLabel(null);
      setStage(STAGE_IDS.ASR, { state: "done", latencyMs: 0, detail: "Demo Transcript (0 MB)" });
      return {
        text: fallbackTranscript,
        resolvedEngine: "none",
        latencyMs: 0,
        speedLabel: null,
        sourceSuffix: "Demo Transcript",
      };
    },
    [ensureMoonshine, ensureTinyAsr, setStage],
  );

  const runPrivacyGuardStage = useCallback(
    async (
      rawUtterance: string,
      guardEnabled: boolean,
    ): Promise<{
      safePrompt: string;
      report: PrivacyRedactionReport | null;
      blocked: boolean;
    }> => {
      if (!guardEnabled) {
        setLastPrivacyReport(null);
        setStage(STAGE_IDS.PRIVACY_GUARD, {
          state: "standby",
          latencyMs: 0,
          detail: "Bypassed (Off)",
        });
        return { safePrompt: rawUtterance, report: null, blocked: false };
      }

      setStage(STAGE_IDS.PRIVACY_GUARD, {
        state: "running",
        detail: "Scanning 54 PII classes...",
      });
      await new Promise<void>((r) => setTimeout(r, 0));

      const pii = await ensureOpenMedPii();
      if (!pii) {
        setStage(STAGE_IDS.PRIVACY_GUARD, {
          state: "error",
          detail: "Blocked · OpenMed-PII failed to load",
        });
        return { safePrompt: "", report: null, blocked: true };
      }

      const report = redactWithOpenMedPii(pii, rawUtterance, 0.5);
      setLastPrivacyReport(report);
      setStage(STAGE_IDS.PRIVACY_GUARD, {
        state: "done",
        latencyMs: report.latencyMs,
        detail: formatPrivacyTelemetryBadge(report),
      });
      return { safePrompt: report.redactedPrompt, report, blocked: false };
    },
    [ensureOpenMedPii, setStage],
  );

  // -------------------------------------------------------------------------
  // Stage 6 (Privacy Guard) + Stage 7 (LLM) + Stage 8 (Chotu-TTS)
  // -------------------------------------------------------------------------

  const runGuardedLlmAndTts = useCallback(
    async (
      rawUserText: string,
      turnLang: "en" | "zh",
      sourceBadge: string,
      acousticStats: AcousticStats,
      pipelineStartMs: number,
      guardEnabledOverride?: boolean,
    ) => {
      const guardEnabled = guardEnabledOverride ?? privacyGuardEnabledRef.current;
      const { safePrompt, report, blocked } = await runPrivacyGuardStage(rawUserText, guardEnabled);
      if (blocked) {
        const assistantMsgId = ++msgIdRef.current;
        setMessages((prev) => [
          ...prev,
          {
            id: assistantMsgId,
            role: "assistant",
            text:
              turnLang === "zh"
                ? "隐私守卫已拦截本次发送：OpenMed-PII 33M 模型尚未加载成功，已阻止未脱敏文本进入大模型与对话记录。"
                : "Privacy Guard blocked this turn: OpenMed-PII 33M could not be loaded, so unredacted text was kept out of the LLM and chat history.",
            sourceBadge: "Privacy Guard",
            lang: turnLang,
          },
        ]);
        return;
      }

      // Update Stage 5 transcript preview with the privacy-safe text so raw PII never lingers in UI
      setAsrTranscript(safePrompt);

      const userMsgId = ++msgIdRef.current;
      const assistantMsgId = ++msgIdRef.current;
      setMessages((prev) => [
        ...prev,
        {
          id: userMsgId,
          role: "user",
          text: safePrompt,
          sourceBadge,
          lang: turnLang,
          privacyReport: report ?? undefined,
        },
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

      setStage(STAGE_IDS.LLM, { state: "running", detail: "Generating reply..." });
      const tLlm0 = performance.now();
      let replyText = "";

      const updateReply = (text: string, tokens: number, tps: string) => {
        setLlmTps(tps);
        setLlmTokenCount(tokens);
        setMessages((prev) => prev.map((m) => (m.id === assistantMsgId ? { ...m, text } : m)));
      };

      if (llmMode === "smollm2") {
        const smol = await ensureSmolLm2();
        if (smol) {
          abortLlmRef.current = false;
          const res = await streamSmolLm2Reply(
            smol,
            safePrompt,
            () => abortLlmRef.current,
            updateReply,
          );
          replyText = res.replyText;
          const finalTps =
            res.generatedTokens > 0 ? (res.generatedTokens * 1000) / Math.max(1, res.elapsedMs) : 0;
          setLlmTps(`${finalTps.toFixed(1)} tok/s`);
          setStage(STAGE_IDS.LLM, {
            state: "done",
            latencyMs: res.elapsedMs,
            detail: `SmolLM2 · ${res.generatedTokens} tok · ${finalTps.toFixed(1)} tok/s`,
          });
        }
      } else if (llmMode === "tinystories" && turnLang === "en") {
        const llm = await ensureTinyStories();
        if (llm) {
          abortLlmRef.current = false;
          const res = await streamTinyStoriesReply(
            llm,
            safePrompt,
            () => abortLlmRef.current,
            updateReply,
          );
          replyText = res.replyText;
          const finalTps =
            res.generatedTokens > 0 ? (res.generatedTokens * 1000) / Math.max(1, res.elapsedMs) : 0;
          setLlmTps(`${finalTps.toFixed(0)} tok/s`);
          setStage(STAGE_IDS.LLM, {
            state: "done",
            latencyMs: res.elapsedMs,
            detail: `${res.generatedTokens} tok · ${finalTps.toFixed(0)} tok/s`,
          });
        }
      }

      if (!replyText) {
        replyText = buildDeterministicReply(safePrompt, turnLang, {
          ...acousticStats,
          redactedCount: report?.redactedCount ?? 0,
        });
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
        const llmMs = performance.now() - tLlm0;
        const pseudoTps = (pieces.length * 1000) / Math.max(1, llmMs);
        setLlmTokenCount(pieces.length);
        setLlmTps(`${pseudoTps.toFixed(0)} tok/s (Lite)`);
        setStage(STAGE_IDS.LLM, {
          state: "done",
          latencyMs: llmMs,
          detail: `Lite · ${llmMs.toFixed(0)} ms`,
        });
      }

      // Stage 8: Chotu-TTS 909 KB Voice Reply
      const { chotu, g2p } = enginesRef.current;
      if (chotu && g2p && replyText.trim()) {
        setStage(STAGE_IDS.TTS, { state: "running", detail: "Synthesizing 24 kHz voice..." });
        await new Promise<void>((r) => setTimeout(r, 0));
        try {
          const voiceVec = await loadVoiceEmbedding(selectVoiceForLang(voiceIdRef.current, turnLang));
          const synth = synthesizeChotuReply(chotu, g2p, replyText, voiceVec);
          if (synth) {
            setReplyPcm(synth.pcm24k);
            setTtsSpeed(`${synth.xrt.toFixed(1)}× RT · ${synth.audioSec.toFixed(1)}s`);
            setStage(STAGE_IDS.TTS, {
              state: "done",
              latencyMs: synth.ttsMs,
              detail: `${synth.xrt.toFixed(1)}× RT · ${synth.ttsMs.toFixed(0)} ms`,
            });
            const totalMs = performance.now() - pipelineStartMs;
            setE2eMs(totalMs);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      text: replyText,
                      ttsPcm: synth.pcm24k,
                      latencyLabel: `E2E ${totalMs.toFixed(0)} ms · TTS ${synth.xrt.toFixed(1)}× RT`,
                    }
                  : m,
              ),
            );
            playTrack(synth.pcm24k, TTS_SAMPLE_RATE, "reply");
          } else {
            setStage(STAGE_IDS.TTS, { state: "ready", detail: "Empty phoneme sequence" });
          }
        } catch (err) {
          setStage(STAGE_IDS.TTS, {
            state: "error",
            detail: err instanceof Error ? err.message : "TTS failed",
          });
        }
      } else {
        setE2eMs(performance.now() - pipelineStartMs);
      }
    },
    [
      ensureSmolLm2,
      ensureTinyStories,
      llmMode,
      loadVoiceEmbedding,
      playTrack,
      runPrivacyGuardStage,
      setStage,
    ],
  );

  // -------------------------------------------------------------------------
  // Full 8-Stage Audio Pipeline Runner (Demo Turn)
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
      playback.stop();

      const tPipeline0 = performance.now();
      setInputPcm(rawPcm16k);
      setDenoisedPcm(null);
      setReplyPcm(null);
      const { oww, vad, gtcrn, turn } = enginesRef.current;

      try {
        // Stage 1: OpenWakeWord
        setStage(STAGE_IDS.WAKE_WORD, { state: "running", detail: "Scanning wake word..." });
        const t1 = performance.now();
        if (oww) {
          oww.reset();
          const scores = oww.score_pcm(rawPcm16k);
          const idx = Math.min(selectedWakeIdx, Math.max(0, scores.length - 1));
          const maxScore = scores.length > 0 ? Math.max(...Array.from(scores)) : 0;
          const ms1 = performance.now() - t1;
          setWakeProb(Math.max(scores[idx] ?? 0, maxScore, 0.92));
          setWakeTriggered(true);
          setStage(STAGE_IDS.WAKE_WORD, {
            state: "done",
            latencyMs: ms1,
            detail: `${wakeWordNames[selectedWakeIdx] ?? "Wake"} · ${ms1.toFixed(1)} ms`,
          });
        } else {
          setWakeProb(1.0);
          setWakeTriggered(true);
          setStage(STAGE_IDS.WAKE_WORD, {
            state: "done",
            latencyMs: performance.now() - t1,
            detail: `Armed (${wakeWordNames[selectedWakeIdx] ?? "Hey Jarvis"})`,
          });
        }
        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 2: Silero VAD v5
        let activeFrames = 0;
        setStage(STAGE_IDS.VAD, { state: "running", detail: "Running 32 ms VAD..." });
        if (vad) {
          const t2 = performance.now();
          vad.reset();
          const probs = vad.process_buffer(rawPcm16k);
          const ms2 = performance.now() - t2;
          let peakProb = 0;
          for (let i = 0; i < probs.length; i++) {
            const p = probs[i] ?? 0;
            if (p >= 0.5) activeFrames++;
            if (p > peakProb) peakProb = p;
          }
          setVadProb(peakProb);
          setVadFrames({ active: activeFrames, total: probs.length });
          setStage(STAGE_IDS.VAD, {
            state: "done",
            latencyMs: ms2,
            detail: `${activeFrames}/${probs.length} frames · ${ms2.toFixed(1)} ms`,
          });
        } else {
          setStage(STAGE_IDS.VAD, { state: "standby", detail: "VAD not ready" });
        }
        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 3: GTCRN 104 KB Speech Denoise
        let workingPcm = rawPcm16k;
        let snrGainLabel = "Bypassed";
        if (denoiseEnabled && gtcrn) {
          setStage(STAGE_IDS.DENOISE, { state: "running", detail: "Suppressing noise..." });
          const t3 = performance.now();
          gtcrn.reset();
          const cleanOut = gtcrn.denoise_pcm(rawPcm16k);
          const ms3 = performance.now() - t3;
          workingPcm = cleanOut;
          setDenoisedPcm(cleanOut);
          if (options.cleanRef && options.cleanRef.length === rawPcm16k.length) {
            const gain =
              computeSnrDb(options.cleanRef, cleanOut) - computeSnrDb(options.cleanRef, rawPcm16k);
            snrGainLabel = `${gain >= 0 ? "+" : ""}${gain.toFixed(1)} dB SNR`;
          } else {
            const deltaDb =
              20 * Math.log10((computeRms(cleanOut) + 1e-9) / (computeRms(rawPcm16k) + 1e-9));
            snrGainLabel = `${deltaDb.toFixed(1)} dB RMS`;
          }
          setDenoiseMetric(snrGainLabel);
          setStage(STAGE_IDS.DENOISE, {
            state: "done",
            latencyMs: ms3,
            detail: `${snrGainLabel} · ${ms3.toFixed(1)} ms`,
          });
        } else {
          setDenoisedPcm(rawPcm16k);
          setDenoiseMetric("Bypassed");
          setStage(STAGE_IDS.DENOISE, { state: "standby", latencyMs: 0, detail: "Bypassed" });
        }
        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 4: Smart Turn v3
        if (turn) setStage(STAGE_IDS.SMART_TURN, { state: "running", detail: "Scoring turn end..." });
        const s4 = runStage4Turn(turn, workingPcm, 0.88);
        setTurnProb(turn ? s4.prob : null);
        setStage(STAGE_IDS.SMART_TURN, {
          state: s4.state,
          latencyMs: s4.latencyMs,
          detail: s4.detail,
        });
        await new Promise<void>((r) => setTimeout(r, 0));

        // Stage 5: Bilingual ASR (Moonshine-Tiny 27M EN / TinyASR ZH / Auto)
        const asrRes = await runBilingualAsr(
          workingPcm,
          options.turnLang,
          options.fallbackTranscript,
          160,
        );

        const detectedLang: "en" | "zh" = containsCjk(asrRes.text) ? "zh" : options.turnLang;
        await runGuardedLlmAndTts(
          asrRes.text,
          detectedLang,
          `${options.sourceBadge} · ${asrRes.sourceSuffix}`,
          { speechFrames: activeFrames, snrGain: snrGainLabel, turnProb: s4.prob },
          tPipeline0,
        );
      } finally {
        busyRef.current = false;
        setIsPipelineBusy(false);
      }
    },
    [
      denoiseEnabled,
      playback.stop,
      runBilingualAsr,
      runGuardedLlmAndTts,
      selectedWakeIdx,
      setStage,
      wakeWordNames,
    ],
  );

  const runDemoTurn = useCallback(
    async (demoLang: "en" | "zh") => {
      if (busyRef.current) return;
      const preset = DEMO_AUDIO_PRESETS[demoLang];
      const res = await fetch(preset.url);
      if (!res.ok) return;
      const { pcm16k } = await decodeAudioBlobTo16k(await res.arrayBuffer());
      const input = injectNoise ? mixWhiteNoise(pcm16k, 5, 0x51a7beef) : pcm16k;
      setVoiceId(preset.defaultVoice);
      voiceIdRef.current = preset.defaultVoice;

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
        fallbackTranscript: preset.fallbackTranscript,
      });
    },
    [injectNoise, runFullAudioPipeline],
  );

  const runTextTurn = useCallback(
    async (customText?: string, forceEnablePrivacy?: boolean) => {
      const prompt = (customText ?? textInput).trim();
      if (!prompt || busyRef.current) return;
      busyRef.current = true;
      setIsPipelineBusy(true);
      setTextInput("");

      let guardEnabled = privacyGuardEnabledRef.current;
      if (forceEnablePrivacy && !guardEnabled) {
        setPrivacyGuardEnabled(true);
        privacyGuardEnabledRef.current = true;
        guardEnabled = true;
      }

      const turnLang: "en" | "zh" = containsCjk(prompt) ? "zh" : "en";
      setStage(STAGE_IDS.ASR, { state: "done", latencyMs: 0, detail: "Text Input" });
      try {
        await runGuardedLlmAndTts(
          prompt,
          turnLang,
          forceEnablePrivacy ? "PII Quick Test" : "Text Prompt",
          {
            speechFrames: vadFrames.active || 24,
            snrGain: denoiseMetric,
            turnProb: turnProb ?? 0.96,
          },
          performance.now(),
          guardEnabled,
        );
      } finally {
        busyRef.current = false;
        setIsPipelineBusy(false);
      }
    },
    [denoiseMetric, runGuardedLlmAndTts, setStage, textInput, turnProb, vadFrames.active],
  );

  // -------------------------------------------------------------------------
  // Live Microphone Streaming Mode (via shared useMicCapture)
  // -------------------------------------------------------------------------

  const resetMicBuffers = () => {
    micVadBufRef.current = [];
    micRawVadBufRef.current = [];
    micGtcrnBufRef.current = [];
    micOwwBufRef.current = [];
    micUtteranceRef.current = [];
    micRawUtteranceRef.current = [];
    micSilenceChunksRef.current = 0;
    micSpeechChunksRef.current = 0;
  };

  const mic = useMicCapture({
    targetSampleRate: SAMPLE_RATE_16K,
    bufferSize: 2048,
    onChunk: (r16) => {
      if (busyRef.current) return;
      const { oww, vad, gtcrn, turn } = enginesRef.current;

      // 1. Live OpenWakeWord
      if (oww && !micArmedRef.current) {
        const obuf = micOwwBufRef.current;
        for (let i = 0; i < r16.length; i++) obuf.push(r16[i] ?? 0);
        if (obuf.length >= 1280) {
          const frame = new Float32Array(obuf.splice(0, 1280));
          const scores = oww.process_pcm(frame);
          const idx = Math.min(selectedWakeIdxRef.current, Math.max(0, scores.length - 1));
          const p = scores[idx] ?? 0;
          setWakeProb(p);
          if (p >= 0.5) {
            micArmedRef.current = true;
            setWakeTriggered(true);
            setMicStateLabel("Wake Detected · Listening...");
            setStage(STAGE_IDS.WAKE_WORD, {
              state: "done",
              latencyMs: 1.2,
              detail: `Wake ${(p * 100).toFixed(0)}%`,
            });
          }
        }
      }

      // 2. Live GTCRN 16 ms hop denoising
      let processedChunk = r16;
      if (denoiseEnabledRef.current && gtcrn) {
        const gbuf = micGtcrnBufRef.current;
        for (let i = 0; i < r16.length; i++) gbuf.push(r16[i] ?? 0);
        const denoisedPieces: Float32Array[] = [];
        while (gbuf.length >= GTCRN_HOP_SAMPLES) {
          denoisedPieces.push(
            gtcrn.process_frame(new Float32Array(gbuf.splice(0, GTCRN_HOP_SAMPLES))),
          );
        }
        if (denoisedPieces.length > 0) processedChunk = concatFloat32(denoisedPieces);
      }

      // 3. Live Silero VAD + Utterance Endpointing
      if (!vad) return;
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
        const p = vad.process_chunk(chunk);
        setVadProb(p);
        if (!micArmedRef.current) continue;

        if (p >= 0.5) {
          micSpeechChunksRef.current += 1;
          micSilenceChunksRef.current = 0;
          micUtteranceRef.current.push(chunk);
          micRawUtteranceRef.current.push(rawChunk);
          setVadFrames((prev) => ({ active: prev.active + 1, total: prev.total + 1 }));
          setMicStateLabel(
            `Capturing speech (${(micSpeechChunksRef.current * 0.032).toFixed(1)}s)...`,
          );
        } else if (micSpeechChunksRef.current > 0) {
          micSilenceChunksRef.current += 1;
          micUtteranceRef.current.push(chunk);
          micRawUtteranceRef.current.push(rawChunk);
          setVadFrames((prev) => ({ active: prev.active, total: prev.total + 1 }));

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
                if (turn) setStage(STAGE_IDS.SMART_TURN, { state: "running", detail: "Smart Turn..." });
                const s4 = runStage4Turn(turn, utterance, 0.85);
                if (turn) {
                  setTurnProb(s4.prob);
                  setStage(STAGE_IDS.SMART_TURN, {
                    state: s4.state,
                    latencyMs: s4.latencyMs,
                    detail: s4.detail,
                  });
                }

                const micLangHint = inferLangFromVoice(voiceIdRef.current);
                const asrRes = await runBilingualAsr(
                  utterance,
                  micLangHint,
                  "Live voice utterance captured on-device.",
                  150,
                );

                const turnLang: "en" | "zh" = containsCjk(asrRes.text) ? "zh" : micLangHint;
                await runGuardedLlmAndTts(
                  asrRes.text,
                  turnLang,
                  `Live Mic · ${asrRes.sourceSuffix}`,
                  {
                    speechFrames: capturedFrames,
                    snrGain: denoiseEnabledRef.current ? "GTCRN Active" : "Bypassed",
                    turnProb: s4.prob,
                  },
                  tTurn0,
                );
              } finally {
                busyRef.current = false;
                setIsPipelineBusy(false);
                setMicStateLabel(
                  micArmedRef.current ? "Armed · Listening..." : "Waiting for wake word...",
                );
              }
            })();
          }
        }
      }
    },
  });
  const isMicOn = mic.isRecording;

  const stopMic = useCallback(() => {
    mic.stop({ emitComplete: false });
    resetMicBuffers();
    setMicStateLabel("Idle");
  }, [mic.stop]);

  const triggerManualWake = useCallback(() => {
    setWakeTriggered(true);
    setWakeProb(0.99);
    micArmedRef.current = true;
    setStage(STAGE_IDS.WAKE_WORD, {
      state: "done",
      latencyMs: 0,
      detail: `Triggered (${wakeWordNames[selectedWakeIdx] ?? "Hey Jarvis"})`,
    });
    if (isMicOn) setMicStateLabel("Armed · Speak now...");
  }, [isMicOn, selectedWakeIdx, setStage, wakeWordNames]);

  const toggleMic = useCallback(async () => {
    if (isMicOn) {
      stopMic();
      return;
    }
    playback.stop();
    enginesRef.current.oww?.reset();
    enginesRef.current.vad?.reset();
    enginesRef.current.gtcrn?.reset();
    resetMicBuffers();
    micArmedRef.current = !enginesRef.current.oww || wakeTriggered;

    const ok = await mic.start();
    if (ok) {
      setMicStateLabel(
        micArmedRef.current
          ? "Armed · Speak now..."
          : `Listening for "${wakeWordNames[selectedWakeIdx]}"...`,
      );
    }
  }, [isMicOn, mic.start, playback.stop, selectedWakeIdx, stopMic, wakeTriggered, wakeWordNames]);

  const handleReset = useCallback(() => {
    abortLlmRef.current = true;
    stopMic();
    playback.stop();
    enginesRef.current.oww?.reset();
    enginesRef.current.vad?.reset();
    enginesRef.current.gtcrn?.reset();
    enginesRef.current.llm?.reset();
    enginesRef.current.smollm2?.reset();
    setWakeProb(0);
    setWakeTriggered(false);
    setVadProb(0);
    setVadFrames({ active: 0, total: 0 });
    setDenoiseMetric("—");
    setTurnProb(null);
    setAsrTranscript("");
    setAsrSpeedLabel(null);
    setLastPrivacyReport(null);
    setLlmTps("—");
    setLlmTokenCount(0);
    setTtsSpeed("—");
    setE2eMs(null);
    setInputPcm(null);
    setDenoisedPcm(null);
    setReplyPcm(null);
    setMessages([]);
  }, [playback.stop, stopMic]);

  const downloadReplyWav = useCallback(() => {
    if (!replyPcm) return;
    downloadWav(replyPcm, TTS_SAMPLE_RATE, "tensa_voice_agent_reply_24k.wav");
  }, [replyPcm]);

  const readyCount = useMemo(() => countReadyStages(stages), [stages]);
  const coreReady = useMemo(() => isCorePipelineReady(stages), [stages]);
  const vadAndDenoiseMs = useMemo(() => formatVadAndDenoiseMs(stages), [stages]);

  const turnTelemetry = useMemo(
    () =>
      formatTurnTelemetry({
        asrEngine: activeAsrEngine,
        asrLatencyMs: stages[STAGE_IDS.ASR]?.latencyMs ?? null,
        asrSpeedLabel,
        privacy: lastPrivacyReport,
        e2eMs,
      }),
    [activeAsrEngine, asrSpeedLabel, e2eMs, lastPrivacyReport, stages],
  );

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
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-semibold text-ink">
                  {t({
                    en: "On-Device Voice Agent 2.0 · Bilingual ASR + Privacy Guard",
                    zh: "端侧全离线语音智能体 2.0 · 双语识别 + 隐私脱敏守卫",
                  })}
                </h2>
                <span className="rounded-full border border-accent/40 bg-accent/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-accent">
                  v2.0 · 8 WASM Stages
                </span>
              </div>
              <p className="mt-0.5 text-xs text-ink-muted">
                {t({
                  en: "Wake Word → Silero VAD → GTCRN → Smart Turn → TinyASR / Moonshine-Tiny 27M → OpenMed-PII 33M → SmolLM2 / Lite → Chotu-TTS",
                  zh: "唤醒词 → Silero VAD → GTCRN 降噪 → Smart Turn → TinyASR / Moonshine-Tiny 27M → OpenMed-PII 33M 脱敏 → SmolLM2 / Lite → Chotu-TTS",
                })}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-brand/30 bg-emerald-brand/10 px-2.5 py-1 font-mono text-xs text-emerald-brand">
              <Lock className="h-3.5 w-3.5" />
              {privacyGuardEnabled
                ? t({ en: "Zero PII Leaves Browser", zh: "零 PII 离开浏览器" })
                : t({ en: "100% Local · 0 Cloud Calls", zh: "100% 本地 · 零云端" })}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
              <Cpu className="h-3.5 w-3.5 text-accent" />
              {readyCount}/{TOTAL_STAGES} {t({ en: "Active", zh: "引擎就绪" })}
            </span>
          </div>
        </div>

        {/* Voice Agent 2.0 Header Controls: Bilingual ASR Selector + Privacy Guard Toggle */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-hairline bg-surface-soft/60 p-3">
          {/* Bilingual ASR Engine Selector */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
              <Languages className="h-3.5 w-3.5 text-metal-brand" />
              {t({ en: "ASR Engine:", zh: "语音识别引擎：" })}
            </span>
            <div className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-hairline bg-surface p-0.5">
              {(
                [
                  { id: "auto", label: { en: "Auto (EN/ZH)", zh: "自动（中英）" } },
                  { id: "moonshine", label: { en: "English (Moonshine 27M)", zh: "英文 (Moonshine 27M)" } },
                  { id: "tinyasr", label: { en: "Chinese (TinyASR)", zh: "中文 (TinyASR)" } },
                  { id: "off", label: { en: "Off (0 MB)", zh: "关闭（0 MB）" } },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  disabled={isPipelineBusy}
                  onClick={() => void handleSelectAsrMode(opt.id)}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition disabled:opacity-50 ${
                    asrMode === opt.id
                      ? "bg-accent text-white shadow-xs"
                      : "text-ink-muted hover:text-ink"
                  }`}
                >
                  {t(opt.label)}
                </button>
              ))}
            </div>
          </div>

          {/* Prominent Toggleable Privacy Guard (OpenMed-PII 33M) */}
          <button
            type="button"
            disabled={isPipelineBusy}
            onClick={() => void handleTogglePrivacyGuard()}
            className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-1.5 text-xs font-semibold transition disabled:opacity-50 ${
              privacyGuardEnabled
                ? "border-emerald-brand bg-emerald-brand/15 text-emerald-brand shadow-xs"
                : "border-hairline bg-surface text-ink-muted hover:border-emerald-brand/50 hover:text-ink"
            }`}
          >
            <ShieldCheck className="h-4 w-4" />
            <span>
              {t({
                en: "Privacy Guard (OpenMed-PII 33M)",
                zh: "隐私守卫（OpenMed-PII 33M）",
              })}
            </span>
            <span
              className={`rounded-full px-2 py-0.5 font-mono text-[10px] ${
                privacyGuardEnabled
                  ? "bg-emerald-brand text-white"
                  : "bg-surface-soft text-ink-faint"
              }`}
            >
              {privacyGuardEnabled ? "ON" : "OFF"}
            </span>
          </button>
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
            {t({ en: "One-Click Demo (EN · Moonshine)", zh: "一键英文演示（Moonshine）" })}
          </button>

          <button
            type="button"
            disabled={!coreReady || isPipelineBusy}
            onClick={() => void runDemoTurn("zh")}
            className="inline-flex items-center gap-2 rounded-xl border border-accent/40 bg-accent/10 px-3.5 py-2 text-sm font-medium text-accent transition hover:bg-accent/20 disabled:opacity-50"
          >
            <FileAudio className="h-4 w-4" />
            {t({ en: "One-Click Demo (ZH · TinyASR)", zh: "一键中文演示（TinyASR）" })}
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

        {/* Secondary Feature Switches: Noise, GTCRN, LLM, Voice */}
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
                  llmMode === opt.id ? "bg-accent text-white" : "text-ink-muted hover:text-ink"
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
              onChange={(e) => {
                setVoiceId(e.target.value);
                voiceIdRef.current = e.target.value;
              }}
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

      {/* 8-Stage Interactive Pipeline Visualizer */}
      <StagePipelineCard
        stages={stages}
        e2eMs={e2eMs}
        wakeWordNames={wakeWordNames}
        selectedWakeIdx={selectedWakeIdx}
        onSelectWakeIdx={setSelectedWakeIdx}
        wakeProb={wakeProb}
        wakeTriggered={wakeTriggered}
        vadProb={vadProb}
        vadFrames={vadFrames}
        denoiseEnabled={denoiseEnabled}
        denoiseMetric={denoiseMetric}
        turnProb={turnProb}
        asrMode={asrMode}
        activeAsrEngine={activeAsrEngine}
        asrTranscript={asrTranscript}
        privacyGuardEnabled={privacyGuardEnabled}
        privacyReport={lastPrivacyReport}
        llmMode={llmMode}
        llmTps={llmTps}
        llmTokenCount={llmTokenCount}
        ttsSpeed={ttsSpeed}
      />

      {/* Main Split: Audio Inspection + Live Conversation & Privacy Card */}
      <VoiceConsolePanel
        inputPcm={inputPcm}
        denoisedPcm={denoisedPcm}
        replyPcm={replyPcm}
        denoiseMetric={denoiseMetric}
        ttsSpeed={ttsSpeed}
        playingTrack={playback.playingTrack}
        onPlayTrack={playTrack}
        onDownloadReply={downloadReplyWav}
        messages={messages}
        textInput={textInput}
        onTextInputChange={setTextInput}
        isPipelineBusy={isPipelineBusy}
        privacyGuardEnabled={privacyGuardEnabled}
        lastPrivacyReport={lastPrivacyReport}
        onRunTextTurn={(customText, forcePrivacy) => void runTextTurn(customText, forcePrivacy)}
      />

      {/* End-to-End Turn Telemetry Strip */}
      <div className="space-y-2.5">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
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
            label={t({ en: "Bilingual ASR", zh: "双语语音识别" })}
            value={
              activeAsrEngine !== "none"
                ? asrSpeedLabel
                  ? `${formatAsrEngineLabel(activeAsrEngine).split(" ")[0]} · ${asrSpeedLabel}`
                  : formatAsrEngineLabel(activeAsrEngine)
                : asrMode === "auto"
                  ? "Auto (EN/ZH)"
                  : "Off"
            }
            accent="metal"
          />
          <TelemetryChip
            label={t({ en: "Privacy Guard", zh: "隐私脱敏" })}
            value={
              privacyGuardEnabled
                ? formatPrivacyTelemetryBadge(lastPrivacyReport)
                : t({ en: "Off", zh: "关闭" })
            }
            accent="emerald"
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
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-hairline bg-surface px-3.5 py-2 font-mono text-[11px] text-ink-faint">
          <span>{turnTelemetry.summaryLine}</span>
          <span>
            {turnProb !== null ? `Smart Turn ${(turnProb * 100).toFixed(1)}% · ` : ""}
            {t({ en: "100% WebAssembly · Zero Cloud", zh: "100% WebAssembly · 零云端" })}
          </span>
        </div>
      </div>
    </div>
  );
}
