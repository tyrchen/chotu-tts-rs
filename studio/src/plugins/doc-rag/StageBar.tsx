/** 5-Stage Interactive RAG Pipeline Visualizer & On-Demand Engine Preloader. */

import {
  ArrowUpDown,
  BookOpenText,
  Download,
  Loader2,
  MessageSquareText,
  ScanText,
  Search,
} from "lucide-react";
import type { ComponentType } from "react";
import { usePrefs } from "../../i18n";
import type { DownloadBanner } from "./ragEngines";
import {
  stageBorderClass,
  stageDotClass,
  type StageId,
  type StageTelemetry,
} from "./ragPipeline";

export interface StageBarProps {
  readonly stages: Record<StageId, StageTelemetry>;
  readonly ragMode: "search-only" | "full-rag";
  readonly rerankEnabled: boolean;
  readonly summaryLine: string | null;
  readonly download: DownloadBanner | null;
  readonly onWarmStage: (stage: StageId) => void;
}

interface StageMeta {
  readonly id: StageId;
  readonly num: string;
  readonly name: { readonly en: string; readonly zh: string };
  readonly role: { readonly en: string; readonly zh: string };
  readonly icon: ComponentType<{ className?: string }>;
  readonly iconColor: string;
}

const STAGE_META: readonly StageMeta[] = [
  {
    id: "ocr",
    num: "01",
    name: { en: "PP-OCRv5", zh: "PP-OCRv5" },
    role: { en: "Image -> Text OCR", zh: "图片文字提取" },
    icon: ScanText,
    iconColor: "text-accent",
  },
  {
    id: "embed",
    num: "02",
    name: { en: "BGE-small-zh", zh: "BGE 语义向量" },
    role: { en: "512-d Dense Recall", zh: "512维 向量召回" },
    icon: Search,
    iconColor: "text-emerald-brand",
  },
  {
    id: "rerank",
    num: "03",
    name: { en: "MiniLM-L6", zh: "MiniLM 重排" },
    role: { en: "Cross-Encoder Rerank", zh: "交叉编码精排" },
    icon: ArrowUpDown,
    iconColor: "text-metal-brand",
  },
  {
    id: "llm",
    num: "04",
    name: { en: "SmolLM2-135M", zh: "SmolLM2 问答" },
    role: { en: "Grounded Streaming", zh: "有据流式回答" },
    icon: MessageSquareText,
    iconColor: "text-accent",
  },
  {
    id: "translate",
    num: "05",
    name: { en: "Glossa V5", zh: "Glossa 翻译" },
    role: { en: "EN->ZH Translation", zh: "一键英译中" },
    icon: BookOpenText,
    iconColor: "text-emerald-brand",
  },
];

export function StageBar({
  stages,
  ragMode,
  rerankEnabled,
  summaryLine,
  download,
  onWarmStage,
}: StageBarProps) {
  const { t } = usePrefs();

  return (
    <div className="rounded-2xl border border-hairline bg-surface p-5">
      <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
          {t({
            en: "5-Stage Local WASM Document RAG Pipeline (Lazy Loaded On Demand)",
            zh: "5 级纯本地 WASM 文档 RAG 流水线（按需懒加载）",
          })}
        </span>
        <span className="font-mono text-xs text-ink-faint">
          {summaryLine
            ? `${summaryLine} · Zero Cloud`
            : t({
                en: "Models load on first use & cache in browser Cache API",
                zh: "各模型首次触发时自动按需加载并持久化至浏览器缓存",
              })}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {STAGE_META.map((meta) => {
          const Icon = meta.icon;
          const info = stages[meta.id];
          const isSkipped =
            (meta.id === "rerank" && !rerankEnabled) ||
            (meta.id === "llm" && ragMode === "search-only");
          const canWarm =
            info.status === "idle" || info.status === "standby" || info.status === "error";

          return (
            <div
              key={meta.id}
              className={`rounded-xl border p-3 transition ${
                isSkipped
                  ? "border-hairline bg-surface-soft/25 opacity-65"
                  : stageBorderClass(info.status)
              }`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-ink">
                  <Icon className={`h-3.5 w-3.5 ${meta.iconColor}`} />
                  {meta.num} {t(meta.name)}
                </span>
                <span className={`h-2 w-2 rounded-full ${stageDotClass(info.status)}`} />
              </div>

              <div className="mt-1 flex items-center justify-between text-[10px] text-ink-muted">
                <span>{t(meta.role)}</span>
                <span className="font-mono text-ink-faint">{info.sizeHint}</span>
              </div>

              <div className="mt-2 flex items-center justify-between gap-1.5 font-mono text-[10px]">
                <span className="truncate text-ink-faint" title={info.detail}>
                  {isSkipped
                    ? t({ en: "Bypassed (Fast)", zh: "已跳过（极速）" })
                    : info.detail}
                </span>
                {info.status === "loading" ? (
                  <Loader2 className="h-3 w-3 shrink-0 animate-spin text-metal-brand" />
                ) : info.latencyMs !== null && !isSkipped ? (
                  <span className="shrink-0 font-semibold text-emerald-brand">
                    {info.latencyMs.toFixed(0)} ms
                  </span>
                ) : canWarm && !isSkipped ? (
                  <button
                    type="button"
                    onClick={() => onWarmStage(meta.id)}
                    className="inline-flex shrink-0 cursor-pointer items-center gap-0.5 rounded border border-hairline bg-surface px-1.5 py-0.5 text-[10px] text-ink-muted transition hover:border-accent/50 hover:text-ink"
                    title={t({ en: "Preload this WASM engine", zh: "预加载此 WASM 引擎" })}
                  >
                    <Download className="h-2.5 w-2.5" />
                    {t({ en: "Load", zh: "加载" })}
                  </button>
                ) : null}
              </div>
            </div>
          );
        })}
      </div>

      {download && (
        <div className="mt-3 rounded-xl border border-metal-brand/30 bg-metal-brand/5 px-3.5 py-2.5">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="inline-flex items-center gap-2 font-medium text-ink">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-metal-brand" />
              {download.label}
            </span>
            <span className="font-mono text-[11px] text-ink-muted">{download.detail}</span>
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface">
            <div
              className="h-full bg-metal-brand transition-all duration-150"
              style={{ width: `${download.pct !== null ? Math.max(4, download.pct) : 35}%` }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
