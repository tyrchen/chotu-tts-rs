import { ArrowRight, Check, Copy, Languages, Loader2, Sparkles } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmOpusMtHandle {
  readonly vocab_size: number;
  readonly max_pos: number;
  translate_with_stats(text: string, maxNewTokens: number, numBeams: number): string;
  free(): void;
}

interface WasmOpusMtModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmOpusMt: {
    new (bytes: Uint8Array): WasmOpusMtHandle;
    capabilities_json(): string;
  };
}

const SAMPLE_SENTENCES = [
  {
    id: "hello",
    label: { en: "Greeting", zh: "日常问候" },
    text: "Hello, how are you?",
  },
  {
    id: "weather",
    label: { en: "Weather", zh: "天气描述" },
    text: "The weather is very nice today.",
  },
  {
    id: "browser-ml",
    label: { en: "Browser AI", zh: "浏览器机器学习" },
    text: "Machine learning runs directly in your browser.",
  },
  {
    id: "rust-wasm",
    label: { en: "Rust + WASM", zh: "Rust 与 WASM" },
    text: "Open-source Rust and WebAssembly enable fast private AI on every device.",
  },
  {
    id: "travel",
    label: { en: "Travel", zh: "出行问路" },
    text: "Excuse me, where is the nearest train station?",
  },
];

export function OpusMtWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading WASM + 41.4 MiB Q4 OPUS-MT EN→ZH weights...",
  );
  const [backendLabel, setBackendLabel] = useState("—");
  const [sourceText, setSourceText] = useState(SAMPLE_SENTENCES[2]!.text);
  const [translatedText, setTranslatedText] = useState("");
  const [numBeams, setNumBeams] = useState<1 | 2 | 4>(1);
  const [isTranslating, setIsTranslating] = useState(false);
  const [copied, setCopied] = useState(false);

  const [metrics, setMetrics] = useState({
    latencyMs: "—",
    sourceTokens: "—",
    targetTokens: "—",
    decodeMode: "Greedy (Beam=1)",
  });

  const engineRef = useRef<WasmOpusMtHandle | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/opus_mt_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/opus_mt_core_bg.wasm", window.location.href).href,
          new URL("./vendor/opus_mt_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmOpusMtModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/opus_mt_en_zh_q4.omt", {
          label: "OPUS-MT EN→ZH Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmOpusMt(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmOpusMt.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "Relaxed-SIMD SDOT"
          : caps.simd128
            ? "SIMD128"
            : "Scalar";
        setBackendLabel(tierLabel);
        setStatus("ready");
        setStatusMsg(
          `Ready · 41.4 MiB Q4 .omt · 6+6 MarianMT · Viterbi SentencePiece · ${tierLabel}`,
        );
      } catch (err) {
        if (!cancelled) {
          setStatus("error");
          setStatusMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, []);

  const runTranslate = useCallback(
    async (overrideText?: string) => {
      const eng = engineRef.current;
      if (!eng || isTranslating) return;
      const input = (overrideText ?? sourceText).trim();
      if (!input) return;

      if (overrideText !== undefined) setSourceText(overrideText);
      setIsTranslating(true);
      await new Promise<void>((r) => setTimeout(r, 0));

      try {
        const t0 = performance.now();
        const rawJson = eng.translate_with_stats(input, 128, numBeams);
        const elapsedMs = performance.now() - t0;
        const parsed = JSON.parse(rawJson) as {
          text: string;
          sourceTokens: number;
          targetTokens: number;
        };
        setTranslatedText(parsed.text);
        setMetrics({
          latencyMs: `${elapsedMs.toFixed(1)} ms`,
          sourceTokens: `${parsed.sourceTokens}`,
          targetTokens: `${parsed.targetTokens}`,
          decodeMode: numBeams === 1 ? "Greedy (Beam=1)" : `Beam Search (${numBeams})`,
        });
      } finally {
        setIsTranslating(false);
      }
    },
    [isTranslating, numBeams, sourceText],
  );

  const handleCopy = useCallback(async () => {
    if (!translatedText) return;
    try {
      await navigator.clipboard.writeText(translatedText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore
    }
  }, [translatedText]);

  return (
    <div className="space-y-5">
      {/* Header & Controls */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Languages className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "OPUS-MT EN→ZH · Offline Neural Machine Translation",
                  zh: "OPUS-MT EN→ZH · 浏览器纯离线英译中神经网络翻译",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            Q4 SDOT · 6+6 MarianMT · {backendLabel}
          </span>
        </div>

        {/* Presets & Beam Selector */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">
            {SAMPLE_SENTENCES.map((s) => (
              <button
                key={s.id}
                type="button"
                disabled={isTranslating}
                onClick={() => void runTranslate(s.text)}
                className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                  sourceText === s.text
                    ? "border-accent bg-accent/10 text-accent"
                    : "border-hairline bg-surface-soft/70 text-ink-muted hover:border-accent/50 hover:text-ink"
                } disabled:opacity-50`}
              >
                {t(s.label)}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5 text-xs">
            <span className="text-ink-muted">{t({ en: "Decoding:", zh: "解码策略：" })}</span>
            {([1, 2, 4] as const).map((b) => (
              <button
                key={b}
                type="button"
                disabled={isTranslating}
                onClick={() => setNumBeams(b)}
                className={`rounded-lg border px-2 py-1 font-mono text-xs transition ${
                  numBeams === b
                    ? "border-accent bg-accent/10 text-accent"
                    : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
                }`}
              >
                {b === 1 ? "Greedy" : `Beam=${b}`}
              </button>
            ))}
          </div>
        </div>

        {/* Side-by-side Translator */}
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="flex flex-col">
            <label className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "English Source", zh: "英文原文 (EN)" })}
            </label>
            <textarea
              rows={5}
              value={sourceText}
              disabled={isTranslating}
              onChange={(e) => setSourceText(e.target.value)}
              placeholder="Enter English text to translate into Chinese..."
              className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-3 text-sm text-ink outline-none focus:border-accent disabled:opacity-60"
            />
          </div>

          <div className="flex flex-col">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-emerald-brand">
                {t({ en: "Chinese Translation (ZH)", zh: "中文译文 (ZH)" })}
              </span>
              {translatedText && (
                <button
                  type="button"
                  onClick={() => void handleCopy()}
                  className="inline-flex items-center gap-1 text-xs text-ink-muted hover:text-ink"
                >
                  {copied ? (
                    <Check className="h-3.5 w-3.5 text-emerald-brand" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                  {copied
                    ? t({ en: "Copied", zh: "已复制" })
                    : t({ en: "Copy", zh: "复制译文" })}
                </button>
              )}
            </div>
            <div className="min-h-[132px] flex-1 whitespace-pre-wrap rounded-xl border border-hairline bg-surface-soft/50 px-3.5 py-3 text-base leading-relaxed text-ink">
              {isTranslating ? (
                <span className="inline-flex items-center gap-2 text-sm text-ink-muted">
                  <Loader2 className="h-4 w-4 animate-spin text-accent" />
                  {t({ en: "Translating locally in WASM...", zh: "正在本地 WASM 翻译..." })}
                </span>
              ) : translatedText ? (
                translatedText
              ) : (
                <span className="text-sm text-ink-faint">
                  {t({
                    en: "Click Translate or select a preset above to run offline MarianMT translation.",
                    zh: "点击「立即翻译」或选择上方例句，体验纯本地 MarianMT 离线英译中。",
                  })}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Action Button */}
        <div className="mt-4 flex items-center gap-3">
          <button
            type="button"
            disabled={status !== "ready" || isTranslating || !sourceText.trim()}
            onClick={() => void runTranslate()}
            className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            {status === "loading" || isTranslating ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {t({ en: "Translate EN → ZH", zh: "立即翻译 EN → ZH" })}
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Latency", zh: "翻译耗时" })}
          value={metrics.latencyMs}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Source Tokens", zh: "源词元数" })}
          value={metrics.sourceTokens}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Target Tokens", zh: "译文词元数" })}
          value={metrics.targetTokens}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Decoding", zh: "解码模式" })}
          value={metrics.decodeMode}
        />
        <TelemetryChip
          label={t({ en: "SIMD Backend", zh: "SIMD 后端" })}
          value={backendLabel}
        />
      </div>
    </div>
  );
}
