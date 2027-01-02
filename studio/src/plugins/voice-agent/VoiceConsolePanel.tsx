/** Audio waveform inspection & interactive chat console for the On-Device Voice Agent. */

import { Bot, Download, Play, Send, Square, Volume2 } from "lucide-react";
import { WaveformCanvas } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { computeRms } from "../../lib/audio";
import {
  QUICK_PROMPTS,
  SAMPLE_RATE_16K,
  TTS_SAMPLE_RATE,
  type ChatMessage,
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
  onRunTextTurn: (customText?: string) => void;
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
        : t({ en: "Waiting for Stage 7...", zh: "等待第 7 级语音合成..." }),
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

        <div className="min-h-[260px] max-h-[360px] flex-1 space-y-3 overflow-y-auto rounded-xl border border-hairline bg-surface-soft/40 p-3.5">
          {messages.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center py-8 text-center">
              <Bot className="h-8 w-8 text-ink-faint/60" />
              <p className="mt-2.5 max-w-sm text-xs leading-relaxed text-ink-muted">
                {t({
                  en: 'Click "One-Click Demo Turn" to test all 7 pure-Rust WASM models without a microphone, enable Live Mic, or type a prompt below.',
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
                <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] text-ink-faint">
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
                        onClick={() => msg.ttsPcm && onPlayTrack(msg.ttsPcm, TTS_SAMPLE_RATE, "reply")}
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
              onClick={() => onRunTextTurn(qp.text)}
              className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-[11px] text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-40"
            >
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
  );
}
