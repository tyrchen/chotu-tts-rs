/** 7-Stage Interactive Pipeline Visualizer card for the On-Device Voice Agent workspace. */

import {
  Activity,
  AlertCircle,
  AudioLines,
  AudioWaveform,
  BookOpen,
  CheckCircle2,
  MessageSquareDashed,
  Mic,
  Radio,
  Zap,
} from "lucide-react";
import { usePrefs } from "../../i18n";
import {
  stageBorderClass,
  stageDotClass,
  type LlmMode,
  type StageTelemetry,
} from "./pipeline";

export interface StagePipelineCardProps {
  stages: Record<number, StageTelemetry>;
  e2eMs: number | null;
  wakeWordNames: readonly string[];
  selectedWakeIdx: number;
  onSelectWakeIdx: (idx: number) => void;
  wakeProb: number;
  wakeTriggered: boolean;
  vadProb: number;
  vadFrames: { active: number; total: number };
  denoiseEnabled: boolean;
  denoiseMetric: string;
  turnProb: number | null;
  asrTranscript: string;
  llmMode: LlmMode;
  llmTps: string;
  llmTokenCount: number;
  ttsSpeed: string;
}

export function StagePipelineCard({
  stages,
  e2eMs,
  wakeWordNames,
  selectedWakeIdx,
  onSelectWakeIdx,
  wakeProb,
  wakeTriggered,
  vadProb,
  vadFrames,
  denoiseEnabled,
  denoiseMetric,
  turnProb,
  asrTranscript,
  llmMode,
  llmTps,
  llmTokenCount,
  ttsSpeed,
}: StagePipelineCardProps) {
  const { t } = usePrefs();

  return (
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
            : t({
                en: "Click a Demo Turn or Live Mic to watch each WASM stage fire",
                zh: "点击一键演示或实时麦克风查看各阶段 WASM 推理",
              })}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
        {/* Stage 1: OpenWakeWord */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(stages[1]?.state ?? "idle")}`}
        >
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
                onClick={() => onSelectWakeIdx(idx)}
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
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(stages[2]?.state ?? "idle")}`}
        >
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
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(stages[3]?.state ?? "idle")}`}
        >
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
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(stages[4]?.state ?? "idle")}`}
        >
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
              className={`h-full transition-all ${(turnProb ?? 0) >= 0.5 ? "bg-emerald-brand" : "bg-accent"}`}
              style={{ width: `${Math.min(100, Math.round((turnProb ?? 0) * 100))}%` }}
            />
          </div>
          <div className="mt-1.5 truncate font-mono text-[10px] text-ink-faint">
            {stages[4]?.detail}
          </div>
        </div>

        {/* Stage 5: TinyASR */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(stages[5]?.state ?? "idle")}`}
        >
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

        {/* Stage 6: Local LLM */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(stages[6]?.state ?? "idle")}`}
        >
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
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(stages[7]?.state ?? "idle")}`}
        >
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
  );
}
