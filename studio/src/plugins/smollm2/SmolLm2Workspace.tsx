import {
  Bot,
  Check,
  Copy,
  Loader2,
  MessageSquareText,
  RotateCcw,
  Send,
  Square,
  User,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmSmolLm2Handle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly bos_token_id: number;
  readonly eos_token_id: number;
  readonly cached_len: number;
  reset(): void;
  chat_start(system: string, user: string): Uint32Array;
  chat_continue(user: string): Uint32Array;
  generate_next_token(temp: number, topK: number, topP: number, u01: number): number;
  decode_token(id: number): string;
  decode_ids(ids: Uint32Array): string;
  free(): void;
}

interface WasmSmolLm2Module {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmolLm2: {
    new (bytes: Uint8Array): WasmSmolLm2Handle;
    capabilities_json(): string;
  };
}

interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  stats?: string;
}

const DEFAULT_SYSTEM =
  "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

const CHAT_PRESETS = [
  {
    id: "france",
    label: { en: "Capital of France", zh: "法国首都" },
    prompt: "What is the capital of France?",
  },
  {
    id: "rust",
    label: { en: "Explain Rust", zh: "一句话解释 Rust" },
    prompt: "Explain what Rust is in one sentence.",
  },
  {
    id: "haiku",
    label: { en: "Browser AI Haiku", zh: "端侧 AI 俳句" },
    prompt: "Write a short haiku about running AI privately inside a web browser.",
  },
  {
    id: "tips",
    label: { en: "3 Coding Tips", zh: "三条编程建议" },
    prompt: "Give me 3 concise tips for writing clean, reliable software.",
  },
];

export function SmolLm2Workspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading WASM + 69.3 MiB Q4 SmolLM2-135M-Instruct weights...",
  );
  const [backendLabel, setBackendLabel] = useState("—");
  const [systemPrompt, setSystemPrompt] = useState(DEFAULT_SYSTEM);
  const [userInput, setUserInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isGenerating, setIsGenerating] = useState(false);
  const [copiedId, setCopiedId] = useState<number | null>(null);

  const [temperature, setTemperature] = useState(0.3);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(128);

  const [metrics, setMetrics] = useState({
    prefillMs: "—",
    tokPerSec: "—",
    generated: "0",
    kvCache: "0 / 8192",
    stopReason: "—",
  });

  const engineRef = useRef<WasmSmolLm2Handle | null>(null);
  const abortRef = useRef(false);
  const msgIdRef = useRef(0);
  const hasTurnRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const jsUrl = new URL("./vendor/smollm2_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/smollm2_core_bg.wasm", window.location.href).href,
          new URL("./vendor/smollm2_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmSmolLm2Module;
        await mod.default({ module_or_path: wasmUrl });
        const { bytes } = await loadStudioModelBytes(
          "./models/smollm2_135m_instruct_q4.sllm",
          {
            label: "SmolLM2-135M-Instruct Q4",
            onStatus: (msg) => {
              if (!cancelled) setStatusMsg(msg);
            },
          },
        );
        if (cancelled) return;
        const handle = new mod.WasmSmolLm2(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmSmolLm2.capabilities_json()) as {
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
          `Ready · 69.3 MiB Q4 .sllm · 30L Llama GQA (9Q/3KV) · ${tierLabel}`,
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
    hasTurnRef.current = false;
    setMessages([]);
    setIsGenerating(false);
    setMetrics({
      prefillMs: "—",
      tokPerSec: "—",
      generated: "0",
      kvCache: "0 / 8192",
      stopReason: "—",
    });
  }, []);

  const sendMessage = useCallback(
    async (overridePrompt?: string) => {
      const eng = engineRef.current;
      if (!eng || isGenerating) return;
      const text = (overridePrompt ?? userInput).trim();
      if (!text) return;

      if (!overridePrompt) setUserInput("");
      abortRef.current = false;
      setIsGenerating(true);

      const userId = ++msgIdRef.current;
      const assistantId = ++msgIdRef.current;
      setMessages((prev) => [
        ...prev,
        { id: userId, role: "user", content: text },
        { id: assistantId, role: "assistant", content: "" },
      ]);

      const tP0 = performance.now();
      if (hasTurnRef.current && eng.cached_len > 0) {
        eng.chat_continue(text);
      } else {
        eng.chat_start(systemPrompt, text);
        hasTurnRef.current = true;
      }
      const prefillMs = performance.now() - tP0;

      const eosId = eng.eos_token_id;
      const genIds: number[] = [];
      let hitEos = false;

      setMetrics({
        prefillMs: `${prefillMs.toFixed(1)} ms`,
        tokPerSec: "…",
        generated: `0 / ${maxTokens}`,
        kvCache: `${eng.cached_len} / ${eng.max_pos}`,
        stopReason: "streaming",
      });

      await new Promise<void>((resolve) => setTimeout(resolve, 0));

      const tD0 = performance.now();
      for (let step = 1; step <= maxTokens; step++) {
        if (abortRef.current || eng.cached_len >= eng.max_pos) {
          break;
        }
        const nextId = eng.generate_next_token(temperature, topK, topP, Math.random());
        if (nextId === eosId || nextId === 0) {
          hitEos = true;
          break;
        }
        genIds.push(nextId);
        const decoded = eng.decode_ids(Uint32Array.from(genIds));
        const elapsedMs = Math.max(0.001, performance.now() - tD0);
        const tps = (genIds.length * 1000) / elapsedMs;

        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, content: decoded } : m)),
        );
        setMetrics({
          prefillMs: `${prefillMs.toFixed(1)} ms`,
          tokPerSec: `${tps.toFixed(1)} tok/s`,
          generated: `${genIds.length} / ${maxTokens}`,
          kvCache: `${eng.cached_len} / ${eng.max_pos}`,
          stopReason: "streaming",
        });

        await new Promise<void>((resolve) => setTimeout(resolve, 0));
      }

      const totalDecodeMs = Math.max(0.001, performance.now() - tD0);
      const finalTps = (genIds.length * 1000) / totalDecodeMs;
      const statsLabel = `${genIds.length} tok · ${finalTps.toFixed(1)} tok/s · prefill ${prefillMs.toFixed(0)} ms`;
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, stats: statsLabel } : m)),
      );
      setMetrics({
        prefillMs: `${prefillMs.toFixed(1)} ms`,
        tokPerSec: genIds.length > 0 ? `${finalTps.toFixed(1)} tok/s` : "—",
        generated: `${genIds.length} / ${maxTokens}`,
        kvCache: `${eng.cached_len} / ${eng.max_pos}`,
        stopReason: abortRef.current ? "stopped" : hitEos ? "<|im_end|>" : "max_tokens",
      });
      setIsGenerating(false);
    },
    [isGenerating, maxTokens, systemPrompt, temperature, topK, topP, userInput],
  );

  const handleCopy = useCallback(async (id: number, content: string) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // ignore
    }
  }, []);

  return (
    <div className="space-y-5">
      {/* Header & Controls */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <MessageSquareText className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "SmolLM2-135M-Instruct · Browser-Native ChatML LLM",
                  zh: "SmolLM2-135M-Instruct · 浏览器纯前端指令对话大模型",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            Q4 4-Row SDOT · 30L Llama GQA · {backendLabel}
          </span>
        </div>

        {/* System Prompt */}
        <div className="mt-4">
          <label className="mb-1 block text-xs font-medium text-ink-muted">
            {t({ en: "System Prompt (ChatML)", zh: "系统提示词（ChatML）" })}
          </label>
          <input
            type="text"
            value={systemPrompt}
            disabled={isGenerating}
            onChange={(e) => setSystemPrompt(e.target.value)}
            className="w-full rounded-xl border border-hairline bg-surface-soft px-3 py-1.5 text-xs text-ink outline-none focus:border-accent disabled:opacity-60"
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
              max={1.2}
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
              min={32}
              max={384}
              step={16}
              value={maxTokens}
              disabled={isGenerating}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="w-full accent-accent"
            />
          </label>
        </div>
      </div>

      {/* Multi-turn Chat Transcript */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            {t({
              en: "Multi-Turn ChatML Conversation (Persistent KV-Cache)",
              zh: "多轮 ChatML 对话（持久 KV-Cache）",
            })}
          </span>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs text-ink-faint">{metrics.stopReason}</span>
            <button
              type="button"
              disabled={status !== "ready" || messages.length === 0}
              onClick={handleReset}
              className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-40"
            >
              <RotateCcw className="h-3 w-3" />
              {t({ en: "New Chat", zh: "新对话" })}
            </button>
          </div>
        </div>

        <div className="min-h-[240px] max-h-[420px] space-y-3 overflow-y-auto rounded-xl border border-hairline bg-surface-soft/40 p-4">
          {messages.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center py-8 text-center">
              <Bot className="h-8 w-8 text-ink-faint/60" />
              <p className="mt-2 max-w-md text-xs text-ink-muted">
                {t({
                  en: "Ask any question or click a preset below to chat with SmolLM2-135M-Instruct running 100% locally in WebAssembly.",
                  zh: "点击下方示例问题或直接输入提问，与纯本地 WebAssembly 运行的 SmolLM2-135M-Instruct 进行多轮对话。",
                })}
              </p>
            </div>
          ) : (
            messages.map((m) => (
              <div
                key={m.id}
                className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}
              >
                <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] text-ink-faint">
                  {m.role === "user" ? (
                    <User className="h-3 w-3" />
                  ) : (
                    <Bot className="h-3 w-3 text-accent" />
                  )}
                  <span>{m.role === "user" ? "USER" : "SMOLLM2-135M"}</span>
                  {m.stats && (
                    <>
                      <span>·</span>
                      <span className="text-emerald-brand">{m.stats}</span>
                    </>
                  )}
                </div>
                <div
                  className={`max-w-[90%] whitespace-pre-wrap rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed ${
                    m.role === "user"
                      ? "bg-accent text-white"
                      : "border border-hairline bg-surface text-ink"
                  }`}
                >
                  {m.content}
                  {m.role === "assistant" && isGenerating && m.id === msgIdRef.current && (
                    <span className="ml-0.5 inline-block h-4 w-2 animate-pulse bg-accent align-middle" />
                  )}
                  {m.role === "assistant" && m.content && !isGenerating && (
                    <div className="mt-2 flex justify-end border-t border-hairline pt-1.5">
                      <button
                        type="button"
                        onClick={() => void handleCopy(m.id, m.content)}
                        className="inline-flex items-center gap-1 text-[11px] text-ink-faint hover:text-ink"
                      >
                        {copiedId === m.id ? (
                          <Check className="h-3 w-3 text-emerald-brand" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        {copiedId === m.id ? "Copied" : "Copy"}
                      </button>
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        {/* Presets */}
        <div className="mt-3 flex flex-wrap gap-2">
          {CHAT_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              disabled={status !== "ready" || isGenerating}
              onClick={() => void sendMessage(preset.prompt)}
              className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-40"
            >
              {t(preset.label)}
            </button>
          ))}
        </div>

        {/* Input Form */}
        <form
          className="mt-3 flex items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            void sendMessage();
          }}
        >
          <input
            type="text"
            value={userInput}
            disabled={status !== "ready" || isGenerating}
            onChange={(e) => setUserInput(e.target.value)}
            placeholder={t({
              en: "Ask SmolLM2-135M-Instruct anything (supports multi-turn follow-ups)...",
              zh: "向 SmolLM2-135M-Instruct 提问（支持多轮连续追问）...",
            })}
            className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm text-ink outline-none focus:border-accent disabled:opacity-60"
          />
          {!isGenerating ? (
            <button
              type="submit"
              disabled={status !== "ready" || !userInput.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-accent px-4 py-2.5 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
            >
              {status === "loading" ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Send className="h-4 w-4" />
              )}
              {t({ en: "Send", zh: "发送" })}
            </button>
          ) : (
            <button
              type="button"
              onClick={stopGeneration}
              className="inline-flex items-center gap-1.5 rounded-xl bg-red-500/90 px-4 py-2.5 text-sm font-medium text-white transition hover:opacity-90"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              {t({ en: "Stop", zh: "停止" })}
            </button>
          )}
        </form>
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
