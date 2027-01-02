import { BookOpen, Copy, Check, Loader2, Play, RotateCcw, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmTinyStoriesHandle {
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
  decode_token(id: number): string;
  decode_ids(ids: Uint32Array): string;
  generate(
    prompt: string,
    maxNewTokens: number,
    temp: number,
    topK: number,
    topP: number,
    seed: number,
  ): string;
  free(): void;
}

interface WasmTinyStoriesModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmTinyStories: {
    new (bytes: Uint8Array): WasmTinyStoriesHandle;
    capabilities_json(): string;
  };
}

interface PromptPreset {
  id: string;
  label: { en: string; zh: string };
  prompt: string;
}

const STORY_PRESETS: readonly PromptPreset[] = [
  {
    id: "lily",
    label: { en: "Lily & the Sunshine", zh: "莉莉与阳光" },
    prompt: "Once upon a time, there was a little girl named Lily. She",
  },
  {
    id: "dog",
    label: { en: "The Little Dog", zh: "小狗历险" },
    prompt: "Once upon a time, a little dog",
  },
  {
    id: "robot",
    label: { en: "Friendly Robot", zh: "友善机器人" },
    prompt: "One sunny morning, Tim found a tiny shiny robot in his garden. The robot",
  },
  {
    id: "forest",
    label: { en: "Magic Forest", zh: "魔法森林" },
    prompt: "Deep in the green forest, a small rabbit discovered a glowing golden key under a big oak tree.",
  },
  {
    id: "rainy",
    label: { en: "Rainy Day Boat", zh: "雨天小纸船" },
    prompt: "It was raining outside, so Mia folded a bright blue paper boat and",
  },
];

export function TinyStoriesWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading WASM + 38.0 MiB Q4 TinyStories-33M weights...",
  );
  const [backendLabel, setBackendLabel] = useState("—");
  const [prompt, setPrompt] = useState(STORY_PRESETS[0]!.prompt);
  const [continuation, setContinuation] = useState("");
  const [activePrompt, setActivePrompt] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [copied, setCopied] = useState(false);

  // Sampling controls
  const [temperature, setTemperature] = useState(0.7);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(96);

  // Live telemetry
  const [metrics, setMetrics] = useState({
    prefillMs: "—",
    tokPerSec: "—",
    generated: "0",
    kvCache: "0 / 2048",
    eos: "—",
  });

  const engineRef = useRef<WasmTinyStoriesHandle | null>(null);
  const abortRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/tinystories_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/tinystories_core_bg.wasm", window.location.href).href,
          new URL("./vendor/tinystories_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmTinyStoriesModule;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes("./models/tinystories_33m_q4.tllm", {
          label: "TinyStories-33M Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;
        const handle = new mod.WasmTinyStories(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmTinyStories.capabilities_json()) as {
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
          `Ready · 38.0 MiB Q4 .tllm · 4L GPT-Neo (Global/W256) · ${tierLabel}`,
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
      abortRef.current = true;
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, []);

  const stopGeneration = useCallback(() => {
    abortRef.current = true;
  }, []);

  const handleReset = useCallback(() => {
    abortRef.current = true;
    engineRef.current?.reset();
    setContinuation("");
    setActivePrompt("");
    setIsGenerating(false);
    setMetrics({
      prefillMs: "—",
      tokPerSec: "—",
      generated: "0",
      kvCache: "0 / 2048",
      eos: "—",
    });
  }, []);

  const runGenerate = useCallback(async () => {
    const eng = engineRef.current;
    if (!eng || isGenerating) return;
    const trimmed = prompt.trim();
    if (!trimmed) return;

    abortRef.current = false;
    setIsGenerating(true);
    setActivePrompt(trimmed);
    setContinuation("");

    const tP0 = performance.now();
    const promptIds = eng.prefill(trimmed);
    const prefillMs = performance.now() - tP0;

    const eosId = eng.eos_token_id;
    let curToken =
      promptIds.length > 0 ? (promptIds[promptIds.length - 1] ?? eosId) : eosId;
    const genIds: number[] = [];
    let hitEos = false;

    setMetrics({
      prefillMs: `${prefillMs.toFixed(1)} ms`,
      tokPerSec: "…",
      generated: `0 / ${maxTokens}`,
      kvCache: `${eng.cached_len} / ${eng.max_pos}`,
      eos: "streaming",
    });

    // Yield once so prefill telemetry renders before decode loop begins
    await new Promise<void>((resolve) => setTimeout(resolve, 0));

    const tD0 = performance.now();
    for (let step = 1; step <= maxTokens; step++) {
      if (abortRef.current || eng.cached_len >= eng.max_pos) {
        break;
      }
      const nextId = eng.step_token(
        curToken,
        temperature,
        topK,
        topP,
        Math.random(),
      );
      if (nextId === eosId) {
        hitEos = true;
        break;
      }
      genIds.push(nextId);
      curToken = nextId;

      const decoded = eng.decode_ids(Uint32Array.from(genIds));
      const elapsedMs = Math.max(0.001, performance.now() - tD0);
      const tps = (genIds.length * 1000) / elapsedMs;

      setContinuation(decoded);
      setMetrics({
        prefillMs: `${prefillMs.toFixed(1)} ms`,
        tokPerSec: `${tps.toFixed(1)} tok/s`,
        generated: `${genIds.length} / ${maxTokens}`,
        kvCache: `${eng.cached_len} / ${eng.max_pos}`,
        eos: "streaming",
      });

      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }

    const totalDecodeMs = Math.max(0.001, performance.now() - tD0);
    const finalTps = (genIds.length * 1000) / totalDecodeMs;
    setMetrics({
      prefillMs: `${prefillMs.toFixed(1)} ms`,
      tokPerSec: genIds.length > 0 ? `${finalTps.toFixed(1)} tok/s` : "—",
      generated: `${genIds.length} / ${maxTokens}`,
      kvCache: `${eng.cached_len} / ${eng.max_pos}`,
      eos: abortRef.current ? "stopped" : hitEos ? "EOS" : "max_tokens",
    });
    setIsGenerating(false);
  }, [isGenerating, maxTokens, prompt, temperature, topK, topP]);

  const handleCopy = useCallback(async () => {
    const fullText = activePrompt + continuation;
    if (!fullText) return;
    try {
      await navigator.clipboard.writeText(fullText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable in restricted context
    }
  }, [activePrompt, continuation]);

  return (
    <div className="space-y-5">
      {/* Header + Prompt Input */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <BookOpen className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "TinyStories-33M · Client-Side Streaming Causal LM",
                  zh: "TinyStories-33M · 浏览器纯前端流式故事生成",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            Q4 SDOT · 4L GPT-Neo · {backendLabel}
          </span>
        </div>

        {/* Presets */}
        <div className="mt-4 flex flex-wrap gap-2">
          {STORY_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              disabled={isGenerating}
              onClick={() => setPrompt(preset.prompt)}
              className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                prompt === preset.prompt
                  ? "border-accent bg-accent/10 text-accent"
                  : "border-hairline bg-surface-soft/70 text-ink-muted hover:border-accent/50 hover:text-ink"
              } disabled:opacity-50`}
            >
              {t(preset.label)}
            </button>
          ))}
        </div>

        {/* Prompt Textarea */}
        <div className="mt-3">
          <textarea
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            disabled={isGenerating}
            placeholder={t({
              en: "Enter the beginning of a short story...",
              zh: "输入英文故事开头...",
            })}
            className="w-full rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm text-ink outline-none focus:border-accent disabled:opacity-60"
          />
        </div>

        {/* Sampling Sliders */}
        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <label className="block space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-ink-muted">
                {t({ en: "Temperature", zh: "温度 (Temp)" })}
              </span>
              <span className="font-mono text-ink">
                {temperature === 0 ? "0.00 (Greedy)" : temperature.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={1.4}
              step={0.05}
              value={temperature}
              disabled={isGenerating}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-full accent-accent"
            />
          </label>

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-ink-muted">Top-K</span>
              <span className="font-mono text-ink">{topK}</span>
            </div>
            <input
              type="range"
              min={1}
              max={100}
              step={1}
              value={topK}
              disabled={isGenerating}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full accent-accent"
            />
          </label>

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-ink-muted">Top-P</span>
              <span className="font-mono text-ink">{topP.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={1.0}
              step={0.05}
              value={topP}
              disabled={isGenerating}
              onChange={(e) => setTopP(Number(e.target.value))}
              className="w-full accent-accent"
            />
          </label>

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-ink-muted">
                {t({ en: "Max Tokens", zh: "最大生成长度" })}
              </span>
              <span className="font-mono text-ink">{maxTokens}</span>
            </div>
            <input
              type="range"
              min={16}
              max={256}
              step={8}
              value={maxTokens}
              disabled={isGenerating}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="w-full accent-accent"
            />
          </label>
        </div>

        {/* Action Buttons */}
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          {!isGenerating ? (
            <button
              type="button"
              disabled={status !== "ready" || !prompt.trim()}
              onClick={() => void runGenerate()}
              className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
            >
              {status === "loading" ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              {t({ en: "Generate Story", zh: "生成故事" })}
            </button>
          ) : (
            <button
              type="button"
              onClick={stopGeneration}
              className="inline-flex items-center gap-2 rounded-xl bg-red-500/90 px-4 py-2 text-sm font-medium text-white transition hover:opacity-90"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              {t({ en: "Stop", zh: "停止生成" })}
            </button>
          )}

          <button
            type="button"
            disabled={status !== "ready"}
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t({ en: "Reset KV-Cache", zh: "清空缓存" })}
          </button>

          {(activePrompt || continuation) && (
            <button
              type="button"
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink-muted transition hover:border-accent/50 hover:text-ink"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-emerald-brand" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              {copied
                ? t({ en: "Copied", zh: "已复制" })
                : t({ en: "Copy Story", zh: "复制全文" })}
            </button>
          )}
        </div>
      </div>

      {/* Streaming Typewriter Output */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({
              en: "Live Streaming Output (Typewriter)",
              zh: "实时流式输出（逐词生成）",
            })}
          </span>
          <span className="font-mono text-xs text-ink-faint">{metrics.eos}</span>
        </div>

        <div className="min-h-[150px] whitespace-pre-wrap rounded-xl border border-hairline bg-surface-soft/50 p-4 font-serif text-base leading-relaxed text-ink">
          {activePrompt ? (
            <>
              <span className="font-semibold text-ink">{activePrompt}</span>
              <span className="text-ink/90">{continuation}</span>
              {isGenerating && (
                <span className="ml-0.5 inline-block h-4 w-2 animate-pulse bg-accent align-middle" />
              )}
            </>
          ) : (
            <span className="font-sans text-sm text-ink-faint">
              {t({
                en: "Select a preset or type a story opening above, then click Generate Story to stream tokens locally in WebAssembly.",
                zh: "选择上方预设或输入故事开头，点击「生成故事」即可在浏览器 WebAssembly 中本地流式生成。",
              })}
            </span>
          )}
        </div>
      </div>

      {/* Live Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Prefill", zh: "首字预填充" })}
          value={metrics.prefillMs}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Decode Speed", zh: "生成速度" })}
          value={metrics.tokPerSec}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Generated", zh: "已生成词元" })}
          value={metrics.generated}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "KV-Cache", zh: "KV 缓存" })}
          value={metrics.kvCache}
        />
        <TelemetryChip
          label={t({ en: "SIMD Backend", zh: "SIMD 后端" })}
          value={backendLabel}
        />
      </div>
    </div>
  );
}
