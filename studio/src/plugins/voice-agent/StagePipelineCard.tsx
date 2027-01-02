/** 8-Stage Interactive Pipeline Visualizer card for On-Device Voice Agent 2.0. */

import {
  Activity,
  AlertCircle,
  AudioLines,
  AudioWaveform,
  BookOpen,
  CheckCircle2,
  Lock,
  MessageSquareDashed,
  Mic,
  Radio,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { usePrefs } from "../../i18n";
import {
  PII_CHIP_STYLES,
  STAGE_IDS,
  formatAsrEngineLabel,
  formatPrivacyTelemetryBadge,
  stageBorderClass,
  stageDotClass,
  type AsrEngineMode,
  type LlmMode,
  type PrivacyRedactionReport,
  type ResolvedAsrEngine,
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
  asrMode: AsrEngineMode;
  activeAsrEngine: ResolvedAsrEngine;
  asrTranscript: string;
  privacyGuardEnabled: boolean;
  privacyReport: PrivacyRedactionReport | null;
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
  asrMode,
  activeAsrEngine,
  asrTranscript,
  privacyGuardEnabled,
  privacyReport,
  llmMode,
  llmTps,
  llmTokenCount,
  ttsSpeed,
}: StagePipelineCardProps) {
  const { t } = usePrefs();

  const s1 = stages[STAGE_IDS.WAKE_WORD];
  const s2 = stages[STAGE_IDS.VAD];
  const s3 = stages[STAGE_IDS.DENOISE];
  const s4 = stages[STAGE_IDS.SMART_TURN];
  const s5 = stages[STAGE_IDS.ASR];
  const s6 = stages[STAGE_IDS.PRIVACY_GUARD];
  const s7 = stages[STAGE_IDS.LLM];
  const s8 = stages[STAGE_IDS.TTS];

  const asrEngineTag =
    activeAsrEngine !== "none"
      ? formatAsrEngineLabel(activeAsrEngine)
      : asrMode === "moonshine"
        ? "Moonshine-Tiny 27M"
        : asrMode === "tinyasr"
          ? "TinyASR (ZH)"
          : asrMode === "auto"
            ? t({ en: "Auto (EN/ZH)", zh: "自动（中英）" })
            : t({ en: "Off (0 MB)", zh: "关闭（0 MB）" });

  return (
    <div className="rounded-2xl border border-hairline bg-surface p-5">
      <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
          {t({
            en: "8-Stage Voice Agent 2.0 Pipeline Visualizer",
            zh: "8 级语音智能体 2.0 端侧实时流水线",
          })}
        </span>
        <span className="font-mono text-xs text-ink-faint">
          {e2eMs !== null
            ? `E2E ${e2eMs.toFixed(0)} ms · ${privacyGuardEnabled ? "Zero PII Leaves Browser" : "Zero Cloud"}`
            : t({
                en: "Click an EN/ZH Demo Turn, Quick PII Test, or Live Mic to watch all 8 WASM stages fire",
                zh: "点击中英文一键演示、隐私脱敏样例或实时麦克风，查看 8 级 WASM 引擎实时运行",
              })}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 2xl:grid-cols-8">
        {/* Stage 1: OpenWakeWord */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(s1?.state ?? "idle")}`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <Radio className="h-3.5 w-3.5 text-accent" />
              01 Wake Word
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s1?.state ?? "idle")}`} />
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
            <span className="truncate">{s1?.detail}</span>
            <span>{(wakeProb * 100).toFixed(0)}%</span>
          </div>
        </div>

        {/* Stage 2: Silero VAD v5 */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(s2?.state ?? "idle")}`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <Activity className="h-3.5 w-3.5 text-emerald-brand" />
              02 Silero VAD
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s2?.state ?? "idle")}`} />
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
            <span className="truncate">{s2?.detail}</span>
            <span>{(vadProb * 100).toFixed(0)}%</span>
          </div>
        </div>

        {/* Stage 3: GTCRN Denoise */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(s3?.state ?? "idle")}`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <AudioWaveform className="h-3.5 w-3.5 text-accent" />
              03 GTCRN
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s3?.state ?? "idle")}`} />
          </div>
          <div className="mt-1.5 font-mono text-xs font-semibold text-emerald-brand">
            {denoiseEnabled ? denoiseMetric : "Bypassed"}
          </div>
          <div className="mt-1.5 text-[10px] text-ink-muted">104 KB FP16 · 16 ms hop</div>
          <div className="mt-1.5 truncate font-mono text-[10px] text-ink-faint">{s3?.detail}</div>
        </div>

        {/* Stage 4: Smart Turn v3 */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(s4?.state ?? "idle")}`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <MessageSquareDashed className="h-3.5 w-3.5 text-metal-brand" />
              04 Smart Turn
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s4?.state ?? "idle")}`} />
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
          <div className="mt-1.5 truncate font-mono text-[10px] text-ink-faint">{s4?.detail}</div>
        </div>

        {/* Stage 5: Bilingual ASR (TinyASR-ZH / Moonshine-Tiny-EN) */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(s5?.state ?? "idle")}`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <Mic className="h-3.5 w-3.5 text-metal-brand" />
              05 Bilingual ASR
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s5?.state ?? "idle")}`} />
          </div>
          <div className="mt-1 truncate font-mono text-[10px] font-semibold text-metal-brand">
            {asrEngineTag}
          </div>
          <div className="mt-1 truncate text-[11px] text-ink">
            {asrTranscript || t({ en: "Speech → Text", zh: "语音转文字" })}
          </div>
          <div className="mt-1.5 truncate font-mono text-[10px] text-ink-faint">{s5?.detail}</div>
        </div>

        {/* Stage 6: Privacy Guard (OpenMed-PII 33M) */}
        <div
          className={`rounded-xl border p-3 transition ${
            privacyGuardEnabled
              ? stageBorderClass(s6?.state ?? "standby")
              : "border-hairline bg-surface-soft/40 opacity-80"
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <ShieldCheck
                className={`h-3.5 w-3.5 ${privacyGuardEnabled ? "text-emerald-brand" : "text-ink-faint"}`}
              />
              06 Privacy Guard
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s6?.state ?? "standby")}`} />
          </div>
          <div className="mt-1 flex items-center gap-1 font-mono text-[10px] font-semibold text-emerald-brand">
            <Lock className="h-2.5 w-2.5" />
            {privacyGuardEnabled
              ? formatPrivacyTelemetryBadge(privacyReport)
              : t({ en: "OpenMed-PII · Off", zh: "隐私守卫 · 关闭" })}
          </div>
          {privacyGuardEnabled && privacyReport && privacyReport.entityChips.length > 0 ? (
            <div className="mt-1.5 flex flex-wrap gap-1">
              {privacyReport.entityChips.slice(0, 3).map((chip) => (
                <span
                  key={chip.label}
                  className={`rounded border px-1 py-0.2 font-mono text-[9px] font-semibold ${PII_CHIP_STYLES[chip.category]}`}
                >
                  {chip.chip}
                </span>
              ))}
              {privacyReport.entityChips.length > 3 && (
                <span className="font-mono text-[9px] text-ink-faint">
                  +{privacyReport.entityChips.length - 3}
                </span>
              )}
            </div>
          ) : (
            <div className="mt-1 text-[10px] text-ink-muted">
              {privacyGuardEnabled
                ? t({ en: "Zero PII leaves browser", zh: "零 PII 离开浏览器" })
                : "33M Q4 · 54 classes"}
            </div>
          )}
          <div className="mt-1 truncate font-mono text-[10px] text-ink-faint">{s6?.detail}</div>
        </div>

        {/* Stage 7: Local LLM */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(s7?.state ?? "idle")}`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <BookOpen className="h-3.5 w-3.5 text-accent" />
              07 Local LLM
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s7?.state ?? "idle")}`} />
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
          <div className="mt-1 truncate font-mono text-[10px] text-ink-faint">{s7?.detail}</div>
        </div>

        {/* Stage 8: Chotu-TTS */}
        <div
          className={`rounded-xl border p-3 transition ${stageBorderClass(s8?.state ?? "idle")}`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
              <AudioLines className="h-3.5 w-3.5 text-emerald-brand" />
              08 Chotu-TTS
            </span>
            <span className={`h-2 w-2 rounded-full ${stageDotClass(s8?.state ?? "idle")}`} />
          </div>
          <div className="mt-1.5 font-mono text-xs font-semibold text-ink">{ttsSpeed}</div>
          <div className="mt-1 text-[10px] text-ink-muted">909 KB INT8 · 24 kHz</div>
          <div className="mt-1 truncate font-mono text-[10px] text-ink-faint">{s8?.detail}</div>
        </div>
      </div>
    </div>
  );
}
