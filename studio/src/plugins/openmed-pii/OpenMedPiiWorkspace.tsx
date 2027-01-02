import {
  Check,
  Copy,
  EyeOff,
  Loader2,
  Lock,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { useWasmEngine } from "../../lib/useWasmEngine";
import type { PluginWorkspaceProps } from "../types";

interface PiiSpan {
  start: number;
  end: number;
  byteStart: number;
  byteEnd: number;
  label: string;
  text: string;
  score: number;
}

interface RedactResult {
  redacted: string;
  spans: PiiSpan[];
}

type MaskStyle = "label" | "asterisks";

interface WasmOpenMedPiiHandle {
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

interface SamplePreset {
  id: string;
  label: { en: string; zh: string };
  text: string;
}

const SAMPLE_PRESETS: readonly SamplePreset[] = [
  {
    id: "support-ticket",
    label: { en: "Customer Support Ticket", zh: "客服工单" },
    text: "Hi team, my name is Daniel Brooks (dan.brooks@northstar.io, 415-555-0148). I was double-charged on Visa card 4532 8910 2234 5678 for an order shipped to 742 Evergreen Terrace, Austin, TX 78701. Please refund account 90482155.",
  },
  {
    id: "medical-note",
    label: { en: "Medical Note", zh: "临床病历" },
    text: "Patient Maria Gonzalez (DOB 04/18/1986, SSN 123-45-6789) presented at Mercy General Hospital with mild hypertension. Emergency contact: Carlos Gonzalez at maria.gonzalez@example.com or 617-555-0192. Blood type O+.",
  },
  {
    id: "devops-log",
    label: { en: "DevOps Log (API Key & IP)", zh: "运维日志（密钥与 IP）" },
    text: "2026-04-12 09:41:22 WARN auth_svc: User jchen_ops (jchen@acmecloud.com) from IP 192.168.14.88 (MAC 00:1A:2B:3C:4D:5E) failed login using password mySecretPass99! on https://internal.acmecloud.com/hook",
  },
];

type PiiCategory = "identity" | "contact" | "financial" | "secret" | "temporal";

const CATEGORY_MAP: Record<string, PiiCategory> = {
  first_name: "identity",
  last_name: "identity",
  user_name: "identity",
  age: "identity",
  gender: "identity",
  date_of_birth: "identity",
  occupation: "identity",
  race_ethnicity: "identity",
  religious_belief: "identity",
  political_view: "identity",
  sexuality: "identity",
  education_level: "identity",
  employment_status: "identity",
  language: "identity",
  email: "contact",
  phone_number: "contact",
  fax_number: "contact",
  street_address: "contact",
  city: "contact",
  state: "contact",
  county: "contact",
  country: "contact",
  postcode: "contact",
  coordinate: "contact",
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
  vehicle_identifier: "financial",
  biometric_identifier: "financial",
  blood_type: "financial",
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

const CATEGORY_STYLES: Record<
  PiiCategory,
  { highlight: string; chip: string; badge: string; label: { en: string; zh: string } }
> = {
  identity: {
    highlight: "bg-indigo-500/20 border-indigo-400/50 text-indigo-200",
    chip: "border-indigo-400/40 bg-indigo-500/15 text-indigo-200",
    badge: "bg-indigo-500/35 text-indigo-100",
    label: { en: "Identity", zh: "身份信息" },
  },
  contact: {
    highlight: "bg-sky-500/20 border-sky-400/50 text-sky-200",
    chip: "border-sky-400/40 bg-sky-500/15 text-sky-200",
    badge: "bg-sky-500/35 text-sky-100",
    label: { en: "Contact & Geo", zh: "联系与地址" },
  },
  financial: {
    highlight: "bg-rose-500/20 border-rose-400/50 text-rose-200",
    chip: "border-rose-400/40 bg-rose-500/15 text-rose-200",
    badge: "bg-rose-500/35 text-rose-100",
    label: { en: "Financial / Gov ID", zh: "金融与证件" },
  },
  secret: {
    highlight: "bg-amber-500/20 border-amber-400/50 text-amber-200",
    chip: "border-amber-400/40 bg-amber-500/15 text-amber-200",
    badge: "bg-amber-500/35 text-amber-100",
    label: { en: "Secrets & Net", zh: "密钥与网络" },
  },
  temporal: {
    highlight: "bg-emerald-500/20 border-emerald-400/50 text-emerald-200",
    chip: "border-emerald-400/40 bg-emerald-500/15 text-emerald-200",
    badge: "bg-emerald-500/35 text-emerald-100",
    label: { en: "Date & Org", zh: "时间与机构" },
  },
};

function categoryForLabel(label: string): PiiCategory {
  return CATEGORY_MAP[label] ?? "identity";
}

interface TextSegment {
  text: string;
  span?: PiiSpan;
}

function buildHighlightedSegments(text: string, spans: readonly PiiSpan[]): TextSegment[] {
  if (spans.length === 0) {
    return [{ text }];
  }
  const segs: TextSegment[] = [];
  let cursor = 0;
  for (const span of spans) {
    if (span.start < cursor || span.end > text.length || span.start >= span.end) continue;
    if (span.start > cursor) {
      segs.push({ text: text.slice(cursor, span.start) });
    }
    segs.push({ text: text.slice(span.start, span.end), span });
    cursor = span.end;
  }
  if (cursor < text.length) {
    segs.push({ text: text.slice(cursor) });
  }
  return segs;
}

export function OpenMedPiiWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [presetId, setPresetId] = useState(SAMPLE_PRESETS[0]!.id);
  const [inputText, setInputText] = useState(SAMPLE_PRESETS[0]!.text);
  const [minScore, setMinScore] = useState(0.5);
  const [maskStyle, setMaskStyle] = useState<MaskStyle>("label");
  const [result, setResult] = useState<RedactResult>({ redacted: "", spans: [] });
  const [isRunning, setIsRunning] = useState(false);
  const [copied, setCopied] = useState(false);
  const [labelCount, setLabelCount] = useState(54);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  const {
    status,
    statusMsg,
    backendLabel: tierLabel,
    engineRef,
  } = useWasmEngine<WasmOpenMedPiiModule, WasmOpenMedPiiHandle>({
    jsFile: "openmed_pii_core.js",
    wasmFile: "openmed_pii_core_bg.wasm",
    relaxedWasmFile: "openmed_pii_core_relaxed_bg.wasm",
    modelFile: "./models/openmed_pii_33m_q4.pii",
    label: "OpenMed-PII 33M Q4",
    initialStatus: "Loading WASM + 17.7 MiB Q4 OpenMed-PII 33M weights...",
    tierLabels: { relaxed: "Relaxed-SIMD SDOT" },
    createEngine: (mod, bytes) => new mod.WasmOpenMedPii(bytes),
    getCapabilities: (mod) => mod.WasmOpenMedPii.capabilities_json(),
    onReady: ({ engine }) => {
      try {
        const labels = JSON.parse(engine.labels_json()) as string[];
        if (labels.length > 0) setLabelCount(labels.length);
      } catch {
        // Ignore parse fallback
      }
    },
    formatReady: ({ backendLabel }) =>
      `Ready · 17.7 MiB Q4 PII1 · 12L/384d · 54 PII Classes · ${backendLabel}`,
  });

  const runRedact = useCallback((text: string, threshold: number, style: MaskStyle) => {
    const eng = engineRef.current;
    if (!eng || !text.trim()) {
      setResult({ redacted: text, spans: [] });
      setLatencyMs(null);
      return;
    }
    setIsRunning(true);
    window.setTimeout(() => {
      const t0 = performance.now();
      const raw = eng.redact_json(text, threshold, style);
      const elapsed = performance.now() - t0;
      const parsed = JSON.parse(raw) as RedactResult;
      setResult(parsed);
      setLatencyMs(elapsed);
      setIsRunning(false);
    }, 10);
  }, []);

  useEffect(() => {
    if (status !== "ready") return;
    const timer = window.setTimeout(() => {
      runRedact(inputText, minScore, maskStyle);
    }, 150);
    return () => window.clearTimeout(timer);
  }, [status, inputText, minScore, maskStyle, runRedact]);

  const segments = useMemo(
    () => buildHighlightedSegments(inputText, result.spans),
    [inputText, result.spans],
  );

  const uniqueClasses = useMemo(
    () => new Set(result.spans.map((s) => s.label)).size,
    [result.spans],
  );

  const applyPreset = (preset: SamplePreset) => {
    setPresetId(preset.id);
    setInputText(preset.text);
  };

  const copyRedacted = async () => {
    if (!result.redacted) return;
    try {
      await navigator.clipboard.writeText(result.redacted);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  return (
    <div className="space-y-5">
      {/* Header & Controls Card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="h-5 w-5 text-emerald-brand" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "OpenMed-PII 33M · Client-Side Privacy Redaction & NER",
                  zh: "OpenMed-PII 33M · 浏览器零上传隐私脱敏与 NER",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 rounded-lg border border-emerald-brand/40 bg-emerald-brand/10 px-2.5 py-1 text-xs font-medium text-emerald-brand">
              <Lock className="h-3.5 w-3.5" />
              {t({ en: "Zero Data Leaves Browser", zh: "数据 100% 留存本地" })}
            </span>
            <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
              Q4 · 17.7 MiB · {tierLabel}
            </span>
          </div>
        </div>

        {/* Sample Presets */}
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <span className="text-xs text-ink-faint">
            {t({ en: "Sample Texts:", zh: "示例文本：" })}
          </span>
          {SAMPLE_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset)}
              className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                presetId === preset.id
                  ? "border-accent/60 bg-accent/10 text-ink"
                  : "border-hairline bg-surface-soft/70 text-ink-muted hover:border-accent/50 hover:text-ink"
              }`}
            >
              {t(preset.label)}
            </button>
          ))}
          <button
            type="button"
            onClick={() => {
              const cur = SAMPLE_PRESETS.find((p) => p.id === presetId) ?? SAMPLE_PRESETS[0]!;
              applyPreset(cur);
            }}
            className="ml-auto inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft/60 px-2 py-1 text-xs text-ink-muted hover:text-ink"
            title="Reset sample"
          >
            <RotateCcw className="h-3 w-3" />
            {t({ en: "Reset", zh: "重置" })}
          </button>
        </div>

        {/* Editable Input Textarea */}
        <div className="mt-3">
          <textarea
            rows={4}
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder={t({
              en: "Paste a support ticket, clinical note, or server log to detect and redact 54 PII classes locally...",
              zh: "粘贴客服工单、临床病历或运维日志，在浏览器本地实时识别并脱敏 54 类隐私实体...",
            })}
            className="w-full rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm leading-relaxed text-ink outline-none focus:border-accent"
          />
        </div>

        {/* Controls Bar: Threshold + Mask Style + Scan Button */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted">
              <span>{t({ en: "Min Confidence", zh: "置信度阈值" })}</span>
              <input
                type="range"
                min={0.2}
                max={0.95}
                step={0.05}
                value={minScore}
                onChange={(e) => setMinScore(Number(e.target.value))}
                className="w-24 accent-accent"
              />
              <span className="w-9 text-right font-mono text-ink">
                {(minScore * 100).toFixed(0)}%
              </span>
            </label>

            <div className="inline-flex overflow-hidden rounded-lg border border-hairline bg-surface-soft p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setMaskStyle("label")}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  maskStyle === "label"
                    ? "bg-accent text-white"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                {t({ en: "[LABEL] Tags", zh: "[标签] 替换" })}
              </button>
              <button
                type="button"
                onClick={() => setMaskStyle("asterisks")}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  maskStyle === "asterisks"
                    ? "bg-accent text-white"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                {t({ en: "*** Mask", zh: "*** 星号遮蔽" })}
              </button>
            </div>
          </div>

          <button
            type="button"
            disabled={status !== "ready" || isRunning}
            onClick={() => runRedact(inputText, minScore, maskStyle)}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {isRunning || status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "Scan & Redact", zh: "扫描并脱敏" })}
          </button>
        </div>
      </div>

      {/* Dual View: Live Highlighted Entities + Instant Redacted Output */}
      <div className="grid gap-5 lg:grid-cols-2">
        {/* Highlighted Entities Panel */}
        <div className="rounded-2xl border border-hairline bg-surface p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Detected PII Highlights", zh: "隐私实体高亮标注" })}
            </span>
            <div className="flex flex-wrap items-center gap-1.5">
              {(Object.keys(CATEGORY_STYLES) as PiiCategory[]).map((cat) => (
                <span
                  key={cat}
                  className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${CATEGORY_STYLES[cat].chip}`}
                >
                  {t(CATEGORY_STYLES[cat].label)}
                </span>
              ))}
            </div>
          </div>

          <div className="min-h-[120px] whitespace-pre-wrap break-words rounded-xl border border-hairline bg-surface-soft/50 p-3.5 text-sm leading-7 text-ink">
            {segments.map((seg, idx) => {
              if (!seg.span) {
                return <span key={`plain-${idx}`}>{seg.text}</span>;
              }
              const cat = categoryForLabel(seg.span.label);
              const style = CATEGORY_STYLES[cat];
              return (
                <span
                  key={`span-${seg.span.start}-${seg.span.end}-${idx}`}
                  title={`${seg.span.label} (${(seg.span.score * 100).toFixed(1)}%) · [${seg.span.start}..${seg.span.end}]`}
                  className={`mx-0.5 inline-flex items-baseline gap-1 rounded-md border px-1.5 py-0.5 align-baseline ${style.highlight}`}
                >
                  <span className="font-medium">{seg.text}</span>
                  <span
                    className={`rounded px-1 py-0.2 font-mono text-[10px] font-semibold uppercase tracking-tight ${style.badge}`}
                  >
                    {seg.span.label}
                  </span>
                </span>
              );
            })}
          </div>
        </div>

        {/* Redacted Output Panel */}
        <div className="rounded-2xl border border-hairline bg-surface p-5">
          <div className="mb-3 flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-ink-muted">
              <EyeOff className="h-3.5 w-3.5 text-emerald-brand" />
              {t({ en: "Redacted Safe Output", zh: "安全脱敏输出" })}
            </span>
            <button
              type="button"
              onClick={copyRedacted}
              disabled={!result.redacted}
              className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-brand" />
                  {t({ en: "Copied", zh: "已复制" })}
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  {t({ en: "Copy Redacted", zh: "复制脱敏文本" })}
                </>
              )}
            </button>
          </div>

          <div className="min-h-[120px] whitespace-pre-wrap break-words rounded-xl border border-emerald-brand/30 bg-emerald-brand/5 p-3.5 font-mono text-sm leading-7 text-ink">
            {result.redacted || (
              <span className="text-ink-faint">
                {t({ en: "Redacted output will appear here...", zh: "脱敏结果将在此实时呈现..." })}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Entity Chips Breakdown */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({
              en: `Detected Entity Spans (${result.spans.length})`,
              zh: `已识别敏感实体（${result.spans.length} 处）`,
            })}
          </span>
          <span className="font-mono text-xs text-ink-faint">
            {labelCount} {t({ en: "supported PII classes", zh: "类内置 PII 标签" })}
          </span>
        </div>

        {result.spans.length === 0 ? (
          <p className="text-xs text-ink-faint">
            {t({
              en: "No PII entities above the current confidence threshold.",
              zh: "当前置信度阈值下未检测到隐私敏感实体。",
            })}
          </p>
        ) : (
          <div className="flex flex-wrap gap-2">
            {result.spans.map((span, idx) => {
              const cat = categoryForLabel(span.label);
              const style = CATEGORY_STYLES[cat];
              return (
                <div
                  key={`chip-${span.start}-${idx}`}
                  className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1 text-xs ${style.chip}`}
                >
                  <span className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase ${style.badge}`}>
                    {span.label}
                  </span>
                  <span className="font-medium text-ink">{span.text}</span>
                  <span className="font-mono text-[11px] opacity-80">
                    {(span.score * 100).toFixed(0)}%
                  </span>
                  <span className="font-mono text-[10px] opacity-60">
                    [{span.start}:{span.end}]
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Live Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Entities Found", zh: "检出实体数" })}
          value={String(result.spans.length)}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Unique Classes", zh: "涉及类别" })}
          value={`${uniqueClasses} / ${labelCount}`}
        />
        <TelemetryChip
          label={t({ en: "Inference Latency", zh: "推理耗时" })}
          value={latencyMs !== null ? `${latencyMs.toFixed(1)} ms` : "—"}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Characters", zh: "扫描字符数" })}
          value={String(inputText.length)}
        />
        <TelemetryChip
          label={t({ en: "Privacy", zh: "隐私保护" })}
          value={t({ en: "100% Local", zh: "纯本地推理" })}
          accent="emerald"
        />
      </div>
    </div>
  );
}
