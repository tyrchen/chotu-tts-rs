/** Audio waveform inspection & interactive chat console for On-Device Voice Agent 2.0. */

import { Bot, Download, Lock, Play, Send, ShieldCheck, Square, Volume2 } from "lucide-react";
import { WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { computeRms } from "../../lib/audio";
import {
  PII_CHIP_STYLES,
  QUICK_PROMPTS,
  SAMPLE_RATE_16K,
  TTS_SAMPLE_RATE,
  type ChatMessage,
  type PrivacyRedactionReport,
} from "./pipeline";

export type VoiceTrackId = "input" | "denoised" | "reply";

export interface VoiceConsolePanelProps {
  inputPcm: Float32Array | null;
  denoisedPcm: Float32Array | null;
  replyPcm: Float32Array | null;
  denoiseMetric: string;
  ttsSpeed: string;
  playingTrack: VoiceTrackId | null;
  onPlayTrack: (pcm: Float32Array, sampleRate: number, track: VoiceTrackId) => void;
  onDownloadReply: () => void;
  messages: readonly ChatMessage[];
  textInput: string;
  onTextInputChange: (v: string) => void;
  isPipelineBusy: boolean;
  privacyGuardEnabled: boolean;
  lastPrivacyReport: PrivacyRedactionReport | null;
  onRunTextTurn: (customText?: string, forceEnablePrivacy?: boolean) => void;
}

export function VoiceConsolePanel({
  inputPcm,
  denoisedPcm,
  replyPcm,
  denoiseMetric,
  ttsSpeed,
  playingTrack,
  onPlayTrack,
  onDownloadReply,
  messages,
  textInput,
  onTextInputChange,
  isPipelineBusy,
  privacyGuardEnabled,
  lastPrivacyReport,
  onRunTextTurn,
}: VoiceConsolePanelProps) {
  const { t } = usePrefs();

  const tracks = [
    {
      id: "input" as const,
      title: t({ en: "1. Input Audio (16 kHz)", zh: "1. 输入音频（16 kHz）" }),
      titleClass: "text-ink-muted",
      subtitle: inputPcm
        ? `${(inputPcm.length / SAMPLE_RATE_16K).toFixed(2)}s · RMS ${computeRms(inputPcm).toFixed(4)}`
        : t({ en: "Waiting for demo or mic...", zh: "等待演示音频或麦克风..." }),
      pcm: inputPcm,
      sampleRate: SAMPLE_RATE_16K,
      btnClass: "border-hairline bg-surface-soft text-ink hover:border-accent/50",
      playLabel: t({ en: "Play", zh: "试听" }),
      iconAccent: "text-accent",
    },
    {
      id: "denoised" as const,
      title: t({ en: "2. GTCRN Denoised Output", zh: "2. GTCRN 降噪后输出" }),
      titleClass: "text-emerald-brand",
      subtitle: denoisedPcm
        ? `${denoiseMetric} · RMS ${computeRms(denoisedPcm).toFixed(4)}`
        : t({ en: "Waiting for Stage 3...", zh: "等待第 3 级降噪..." }),
      pcm: denoisedPcm,
      sampleRate: SAMPLE_RATE_16K,
      btnClass: "border-emerald-brand/30 bg-emerald-brand/10 text-emerald-brand hover:bg-emerald-brand/20",
      playLabel: t({ en: "Play", zh: "试听" }),
      iconAccent: "",
    },
    {
      id: "reply" as const,
      title: t({
        en: "3. Chotu-TTS Voice Reply (24 kHz)",
        zh: "3. Chotu-TTS 语音回复（24 kHz）",
      }),
      titleClass: "text-accent",
      subtitle: replyPcm
        ? `${(replyPcm.length / TTS_SAMPLE_RATE).toFixed(2)}s · ${ttsSpeed}`
        : t({ en: "Waiting for Stage 8...", zh: "等待第 8 级语音合成..." }),
      pcm: replyPcm,
      sampleRate: TTS_SAMPLE_RATE,
      btnClass: "border-accent/40 bg-accent/10 text-accent hover:bg-accent/20",
      playLabel: t({ en: "Replay", zh: "重播" }),
      iconAccent: "",
      downloadable: true,
    },
  ];

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-5">
        {tracks.map((tr) => {
          const isPlaying = playingTrack === tr.id;
          return (
            <div key={tr.id} className="rounded-2xl border border-hairline bg-surface p-4">
              <div className="mb-2 flex items-center justify-between">
                <div>
                  <div className={`text-xs font-semibold uppercase tracking-wider ${tr.titleClass}`}>
                    {tr.title}
                  </div>
                  <div className="font-mono text-[11px] text-ink-faint">{tr.subtitle}</div>
                </div>
                <div className="flex items-center gap-1.5">
                  {tr.downloadable && tr.pcm && (
                    <button
                      type="button"
                      onClick={onDownloadReply}
                      className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2 py-1 text-xs text-ink-muted hover:text-ink"
                      title="Download WAV"
                    >
                      <Download className="h-3 w-3" />
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={!tr.pcm}
                    onClick={() => tr.pcm && onPlayTrack(tr.pcm, tr.sampleRate, tr.id)}
                    className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-medium transition disabled:opacity-40 ${tr.btnClass}`}
                  >
                    {isPlaying ? (
                      <Square className={`h-3 w-3 ${tr.iconAccent}`} />
                    ) : tr.id === "reply" ? (
                      <Volume2 className="h-3 w-3" />
                    ) : (
                      <Play className={`h-3 w-3 ${tr.iconAccent}`} />
                    )}
                    {isPlaying ? t({ en: "Stop", zh: "停止" }) : tr.playLabel}
                  </button>
                </div>
              </div>
              <WaveformCanvas pcm={tr.pcm} active={isPlaying} height={68} />
            </div>
          );
        })}
      </div>

      {/* Right: Interactive Conversation Console & Privacy Guard Telemetry */}
      <div className="flex flex-col rounded-2xl border border-hairline bg-surface p-5 lg:col-span-7">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({ en: "Voice Agent Transcript & Spoken Reply", zh: "语音智能体对话记录与实时回复" })}
          </span>
          <div className="flex items-center gap-2 font-mono text-xs text-ink-faint">
            {privacyGuardEnabled && (
              <span className="inline-flex items-center gap-1 rounded-md border border-emerald-brand/35 bg-emerald-brand/10 px-2 py-0.5 text-[10px] font-medium text-emerald-brand">
                <Lock className="h-2.5 w-2.5" />
                {t({ en: "Zero PII leaves browser", zh: "零 PII 离开浏览器" })}
              </span>
            )}
            <span>
              {Math.floor(messages.length / 2)} {t({ en: "turns", zh: "轮对话" })}
            </span>
          </div>
        </div>

        {/* Turn Privacy Guard Redaction Card */}
        {lastPrivacyReport?.enabled && (
          <div className="mb-3 rounded-xl border border-emerald-brand/35 bg-emerald-brand/5 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-emerald-brand">
                <ShieldCheck className="h-3.5 w-3.5" />
                {t({
                  en: "Privacy Guard (OpenMed-PII 33M) · Zero PII leaves browser",
                  zh: "隐私守卫（OpenMed-PII 33M）· 零 PII 离开浏览器",
                })}
              </span>
              <span className="rounded-md border border-emerald-brand/30 bg-surface px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-brand">
                {lastPrivacyReport.redactedCount > 0
                  ? `${lastPrivacyReport.redactedCount} masked`
                  : "Clean (0 PII)"}
                {lastPrivacyReport.latencyMs !== null
                  ? ` · ${lastPrivacyReport.latencyMs.toFixed(1)} ms`
                  : ""}
              </span>
            </div>

            {lastPrivacyReport.entityChips.length > 0 && (
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <span className="text-[10px] font-medium text-ink-faint">
                  {t({ en: "Detected PII:", zh: "已拦截敏感实体：" })}
                </span>
                {lastPrivacyReport.entityChips.map((chip) => (
                  <span
                    key={chip.label}
                    className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${PII_CHIP_STYLES[chip.category]}`}
                  >
                    {chip.chip}
                    {chip.count > 1 && <span className="opacity-75">×{chip.count}</span>}
                  </span>
                ))}
              </div>
            )}

            <div className="mt-2 rounded-lg border border-hairline bg-surface px-2.5 py-1.5 font-mono text-[11px] text-ink-muted">
              <span className="mr-1.5 font-semibold text-emerald-brand">
                {t({ en: "Redacted Prompt → LLM:", zh: "脱敏后送入 LLM：" })}
              </span>
              <span className="text-ink">{lastPrivacyReport.redactedPrompt}</span>
            </div>
          </div>
        )}

        <div className="min-h-[240px] max-h-[360px] flex-1 space-y-3 overflow-y-auto rounded-xl border border-hairline bg-surface-soft/40 p-3.5">
          {messages.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center py-8 text-center">
              <Bot className="h-8 w-8 text-ink-faint/60" />
              <p className="mt-2.5 max-w-sm text-xs leading-relaxed text-ink-muted">
                {t({
                  en: 'Click "One-Click Demo (EN)" or "(ZH)" to test bilingual Moonshine/TinyASR without a microphone, toggle Privacy Guard (OpenMed-PII 33M), or try a quick utterance below.',
                  zh: "点击上方「一键英文/中文演示」即可无麦克风体验 Moonshine 与 TinyASR 双语语音流水线，也可开启 OpenMed-PII 隐私守卫或直接点击下方快捷语句测试。",
                })}
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}
              >
                <div className="mb-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-ink-faint">
                  <span>{msg.role === "user" ? "USER" : "TENSA AGENT"}</span>
                  <span>·</span>
                  <span>{msg.sourceBadge}</span>
                  {msg.privacyReport?.enabled && (
                    <>
                      <span>·</span>
                      <span className="inline-flex items-center gap-0.5 text-emerald-brand">
                        <ShieldCheck className="h-2.5 w-2.5" />
                        {msg.privacyReport.redactedCount > 0
                          ? `PII Masked (${msg.privacyReport.redactedCount})`
                          : "PII Clean"}
                        {msg.privacyReport.latencyMs !== null
                          ? ` · ${msg.privacyReport.latencyMs.toFixed(1)} ms`
                          : ""}
                      </span>
                    </>
                  )}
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
                  {msg.role === "user" &&
                    msg.privacyReport?.enabled &&
                    msg.privacyReport.entityChips.length > 0 && (
                      <div className="mt-2 flex flex-wrap items-center gap-1 border-t border-white/20 pt-1.5">
                        <span className="font-mono text-[10px] text-white/80">
                          {t({ en: "Redacted locally:", zh: "本地已脱敏：" })}
                        </span>
                        {msg.privacyReport.entityChips.map((chip) => (
                          <span
                            key={chip.label}
                            className="rounded bg-white/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white"
                          >
                            {chip.chip}
                            {chip.count > 1 ? `×${chip.count}` : ""}
                          </span>
                        ))}
                      </div>
                    )}
                  {msg.role === "assistant" && msg.ttsPcm && (
                    <div className="mt-2 flex items-center gap-2 border-t border-hairline pt-2">
                      <button
                        type="button"
                        onClick={() =>
                          msg.ttsPcm && onPlayTrack(msg.ttsPcm, TTS_SAMPLE_RATE, "reply")
                        }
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

        <div className="mt-3 flex flex-wrap gap-1.5">
          {QUICK_PROMPTS.map((qp) => (
            <button
              key={qp.id}
              type="button"
              disabled={isPipelineBusy}
              onClick={() => onRunTextTurn(qp.text, qp.containsPii)}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] transition disabled:opacity-40 ${
                qp.containsPii
                  ? "border-emerald-brand/35 bg-emerald-brand/10 font-medium text-emerald-brand hover:bg-emerald-brand/20"
                  : "border-hairline bg-surface-soft text-ink-muted hover:border-accent/50 hover:text-ink"
              }`}
            >
              {qp.containsPii && <ShieldCheck className="h-3 w-3" />}
              {t(qp.label)}
            </button>
          ))}
        </div>

        <form
          className="mt-2.5 flex items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            onRunTextTurn();
          }}
        >
          <input
            type="text"
            value={textInput}
            disabled={isPipelineBusy}
            onChange={(e) => onTextInputChange(e.target.value)}
            placeholder={t({
              en: privacyGuardEnabled
                ? "Type a message (OpenMed-PII will redact sensitive data locally before LLM)..."
                : "Type an English or Chinese prompt to test Local LLM + Chotu-TTS...",
              zh: privacyGuardEnabled
                ? "输入中英文消息（OpenMed-PII 将在本地先脱敏再送入大模型）..."
                : "输入中英文消息，直接测试本地大模型 + Chotu-TTS 语音回复...",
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
  );
}
