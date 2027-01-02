import {
  Bot,
  Check,
  ClipboardPaste,
  Copy,
  Eye,
  Image as ImageIcon,
  Loader2,
  RotateCcw,
  Send,
  Square,
  User,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChunkedWasmLoaderConstructor, ModelFetchProgress } from "../../../../crates/tensa-zoo-rt/web/index";
import { ImageSourcePanel, type ImagePresetButton } from "../../components/ImageSourcePanel";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { drawFileToCanvas, readCanvasRgba } from "../../lib/canvas";
import { useWasmEngine } from "../../lib/useWasmEngine";
import type { PluginWorkspaceProps } from "../types";

interface WasmSmolVlmHandle {
  readonly vocab_size: number;
  readonly max_pos: number;
  readonly image_size: number;
  readonly visual_tokens: number;
  readonly text_hidden: number;
  readonly bos_token_id: number;
  readonly eos_token_id: number;
  readonly cached_len: number;
  is_stop_token(tokenId: number): boolean;
  reset(): void;
  encode_image_rgba(rgba: Uint8Array, width: number, height: number): Float32Array;
  prefill_with_visual_tokens(visualTokens: Float32Array, question: string): Uint32Array;
  ask_followup(question: string): Uint32Array;
  generate_next_token(temp: number, topK: number, topP: number, u01: number): number;
  decode_token(id: number): string;
  decode_ids(ids: Uint32Array): string;
  free(): void;
}

interface WasmSmolVlmModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmSmolVlm: {
    new (bytes: Uint8Array): WasmSmolVlmHandle;
    capabilities_json(): string;
  };
  WasmSmolVlmLoader?: ChunkedWasmLoaderConstructor<WasmSmolVlmHandle>;
}

type SampleSceneId = "red_apple" | "sunset_ocean" | "snow_mountain" | "geometric_shapes";

interface VqaMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  stats?: string;
}

const SAMPLE_SCENES: readonly { id: SampleSceneId; label: { en: string; zh: string } }[] = [
  { id: "red_apple", label: { en: "Red Apple", zh: "红苹果" } },
  { id: "sunset_ocean", label: { en: "Ocean Sunset", zh: "海上日落" } },
  { id: "snow_mountain", label: { en: "Snowy Mountain", zh: "雪山松林" } },
  { id: "geometric_shapes", label: { en: "Color Shapes", zh: "几何色块" } },
];

const QUESTION_PRESETS = [
  {
    id: "describe",
    label: { en: "Describe image", zh: "一句话描述" },
    prompt: "Describe this image in one sentence.",
  },
  {
    id: "color",
    label: { en: "Main colors", zh: "主要颜色" },
    prompt: "What are the main colors and objects in this image?",
  },
  {
    id: "detail",
    label: { en: "Detailed caption", zh: "详细说明" },
    prompt: "Provide a clear, concise description of what you see in this picture.",
  },
  {
    id: "count",
    label: { en: "Center object", zh: "画面主体" },
    prompt: "What is in the center of the image?",
  },
];

function drawSampleScene(canvas: HTMLCanvasElement, scene: SampleSceneId) {
  const w = 384;
  const h = 384;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  if (scene === "red_apple") {
    ctx.fillStyle = "#f2f2ec";
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "rgba(30, 30, 30, 0.14)";
    ctx.beginPath();
    ctx.ellipse(192, 316, 90, 20, 0, 0, Math.PI * 2);
    ctx.fill();

    const grad = ctx.createRadialGradient(160, 172, 16, 192, 210, 108);
    grad.addColorStop(0, "#f24c4c");
    grad.addColorStop(0.65, "#cd1c1c");
    grad.addColorStop(1, "#7c0d0d");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(192, 210, 104, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = "#5c3a1e";
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(192, 114);
    ctx.quadraticCurveTo(196, 86, 206, 72);
    ctx.stroke();

    ctx.fillStyle = "#2d9b37";
    ctx.beginPath();
    ctx.ellipse(228, 94, 40, 18, -0.35, 0, Math.PI * 2);
    ctx.fill();
    return;
  }

  if (scene === "sunset_ocean") {
    const sky = ctx.createLinearGradient(0, 0, 0, 204);
    sky.addColorStop(0, "#243b8a");
    sky.addColorStop(0.55, "#c26a52");
    sky.addColorStop(1, "#fcaa48");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, 204);

    ctx.fillStyle = "#ffe366";
    ctx.beginPath();
    ctx.arc(192, 162, 46, 0, Math.PI * 2);
    ctx.fill();

    const sea = ctx.createLinearGradient(0, 204, 0, h);
    sea.addColorStop(0, "#104ba5");
    sea.addColorStop(1, "#1273d7");
    ctx.fillStyle = sea;
    ctx.fillRect(0, 204, w, h - 204);

    ctx.fillStyle = "rgba(255, 220, 120, 0.5)";
    for (let row = 0; row < 7; row++) {
      const rw = 84 - row * 9;
      ctx.fillRect(192 - rw / 2, 218 + row * 20, rw, 6);
    }
    return;
  }

  if (scene === "snow_mountain") {
    const sky = ctx.createLinearGradient(0, 0, 0, 260);
    sky.addColorStop(0, "#2563eb");
    sky.addColorStop(1, "#bfdbfe");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "#475569";
    ctx.beginPath();
    ctx.moveTo(0, 300);
    ctx.lineTo(116, 120);
    ctx.lineTo(236, 300);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#334155";
    ctx.beginPath();
    ctx.moveTo(128, 300);
    ctx.lineTo(254, 88);
    ctx.lineTo(384, 300);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.moveTo(116, 120);
    ctx.lineTo(82, 178);
    ctx.lineTo(116, 166);
    ctx.lineTo(150, 180);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(254, 88);
    ctx.lineTo(206, 168);
    ctx.lineTo(250, 150);
    ctx.lineTo(300, 170);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#14532d";
    ctx.fillRect(0, 290, w, 94);
    return;
  }

  // geometric_shapes
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = "#ef4444";
  ctx.beginPath();
  ctx.arc(110, 120, 62, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#2563eb";
  ctx.fillRect(210, 62, 118, 118);

  ctx.fillStyle = "#16a34a";
  ctx.beginPath();
  ctx.moveTo(192, 206);
  ctx.lineTo(112, 336);
  ctx.lineTo(272, 336);
  ctx.closePath();
  ctx.fill();
}

export function SmolVlmWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [activeScene, setActiveScene] = useState<SampleSceneId | "custom">("red_apple");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<VqaMessage[]>([]);
  const [isBusy, setIsBusy] = useState(false);
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<ModelFetchProgress | null>(null);
  const [imageVersion, setImageVersion] = useState(0);

  const [temperature, setTemperature] = useState(0.0);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(96);

  const [metrics, setMetrics] = useState({
    visionMs: "—",
    prefillMs: "—",
    tokPerSec: "—",
    generated: "0",
    kvCache: "0 / 8192",
  });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const abortRef = useRef(false);
  const msgIdRef = useRef(0);
  const cachedVisualRef = useRef<{ version: number; tokens: Float32Array } | null>(null);
  const hasImageTurnRef = useRef(false);

  const { status, statusMsg, backendLabel, engineRef } = useWasmEngine<
    WasmSmolVlmModule,
    WasmSmolVlmHandle
  >({
    jsFile: "smolvlm_core.js",
    wasmFile: "smolvlm_core_bg.wasm",
    relaxedWasmFile: "smolvlm_core_relaxed_bg.wasm",
    modelFile: "./models/smolvlm_256m_q4.svlm",
    label: "SmolVLM-256M-Instruct Q4",
    initialStatus: "Streaming 133.4 MiB Q4 SmolVLM-256M-Instruct in 4 MiB chunks...",
    tierLabels: { relaxed: "Relaxed-SIMD SDOT", simd: "SIMD128", scalar: "Scalar" },
    createEngine: (mod, bytes) => new mod.WasmSmolVlm(bytes),
    createLoader: (mod, totalBytes) =>
      typeof mod.WasmSmolVlmLoader === "function" ? new mod.WasmSmolVlmLoader(totalBytes) : null,
    onProgress: (p) => setDownloadProgress(p),
    getCapabilities: (mod) => mod.WasmSmolVlm.capabilities_json(),
    formatReady: ({ backendLabel: tier }) =>
      `Ready · 133.4 MiB Q4 .svlm · 12L SigLIP-512 + 30L Llama GQA · ${tier}`,
    onReady: () => setDownloadProgress(null),
    onDispose: () => {
      abortRef.current = true;
    },
  });

  useEffect(() => {
    if (canvasRef.current && activeScene !== "custom") {
      drawSampleScene(canvasRef.current, activeScene);
    }
  }, [activeScene]);

  const invalidateImageCache = useCallback(() => {
    cachedVisualRef.current = null;
    hasImageTurnRef.current = false;
    setImageVersion((v) => v + 1);
  }, []);

  const handleSelectScene = useCallback(
    (scene: SampleSceneId) => {
      setActiveScene(scene);
      if (canvasRef.current) {
        drawSampleScene(canvasRef.current, scene);
      }
      invalidateImageCache();
    },
    [invalidateImageCache],
  );

  const handleImageFile = useCallback(
    (file: File) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      void drawFileToCanvas(file, canvas, { maxDim: 512 }).then(() => {
        setActiveScene("custom");
        invalidateImageCache();
      });
    },
    [invalidateImageCache],
  );

  // Support Ctrl+V / Cmd+V image paste anywhere in the workspace
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            handleImageFile(file);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleImageFile]);

  const stopGeneration = useCallback(() => {
    abortRef.current = true;
  }, []);

  const handleReset = useCallback(() => {
    abortRef.current = true;
    engineRef.current?.reset();
    hasImageTurnRef.current = false;
    setMessages([]);
    setIsBusy(false);
    setMetrics({
      visionMs: "—",
      prefillMs: "—",
      tokPerSec: "—",
      generated: "0",
      kvCache: "0 / 8192",
    });
  }, [engineRef]);

  const askQuestion = useCallback(
    async (overridePrompt?: string) => {
      const eng = engineRef.current;
      const canvas = canvasRef.current;
      if (!eng || !canvas || isBusy) return;
      const q = (overridePrompt ?? question).trim();
      if (!q) return;

      if (!overridePrompt) setQuestion("");
      abortRef.current = false;
      setIsBusy(true);

      const userId = ++msgIdRef.current;
      const assistantId = ++msgIdRef.current;
      setMessages((prev) => [
        ...prev,
        { id: userId, role: "user", content: q },
        { id: assistantId, role: "assistant", content: "" },
      ]);

      // Yield once so React paints the pending message before synchronous vision/prefill work
      await new Promise<void>((resolve) => setTimeout(resolve, 16));

      try {
        let visionMs = 0;
        let prefillMs = 0;

        if (
          hasImageTurnRef.current &&
          cachedVisualRef.current?.version === imageVersion &&
          eng.cached_len > 0
        ) {
          const tP0 = performance.now();
          eng.ask_followup(q);
          prefillMs = performance.now() - tP0;
        } else {
          let visTokens =
            cachedVisualRef.current?.version === imageVersion
              ? cachedVisualRef.current.tokens
              : null;
          if (!visTokens) {
            const frame = readCanvasRgba(canvas);
            if (!frame) throw new Error("Canvas RGBA buffer unavailable");
            const tV0 = performance.now();
            visTokens = eng.encode_image_rgba(frame.rgba, frame.width, frame.height);
            visionMs = performance.now() - tV0;
            cachedVisualRef.current = { version: imageVersion, tokens: visTokens };
          }
          const tP0 = performance.now();
          eng.prefill_with_visual_tokens(visTokens, q);
          prefillMs = performance.now() - tP0;
          hasImageTurnRef.current = true;
        }

        const genIds: number[] = [];
        setMetrics({
          visionMs: visionMs > 0 ? `${visionMs.toFixed(0)} ms` : "cached (0 ms)",
          prefillMs: `${prefillMs.toFixed(0)} ms`,
          tokPerSec: "…",
          generated: `0 / ${maxTokens}`,
          kvCache: `${eng.cached_len} / ${eng.max_pos}`,
        });

        await new Promise<void>((resolve) => setTimeout(resolve, 0));

        const tD0 = performance.now();
        for (let step = 1; step <= maxTokens; step++) {
          if (abortRef.current || eng.cached_len >= eng.max_pos) {
            break;
          }
          const effTopK = temperature <= 1e-6 ? 1 : topK;
          const nextId = eng.generate_next_token(temperature, effTopK, topP, Math.random());
          if (eng.is_stop_token(nextId)) {
            break;
          }
          genIds.push(nextId);
          const decoded = eng.decode_ids(Uint32Array.from(genIds)).trimStart();
          const elapsedMs = Math.max(0.001, performance.now() - tD0);
          const tps = (genIds.length * 1000) / elapsedMs;

          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, content: decoded } : m)),
          );
          setMetrics({
            visionMs: visionMs > 0 ? `${visionMs.toFixed(0)} ms` : "cached (0 ms)",
            prefillMs: `${prefillMs.toFixed(0)} ms`,
            tokPerSec: `${tps.toFixed(1)} tok/s`,
            generated: `${genIds.length} / ${maxTokens}`,
            kvCache: `${eng.cached_len} / ${eng.max_pos}`,
          });

          await new Promise<void>((resolve) => setTimeout(resolve, 0));
        }

        const totalDecodeMs = Math.max(0.001, performance.now() - tD0);
        const finalTps = (genIds.length * 1000) / totalDecodeMs;
        const visTag = visionMs > 0 ? `vision ${visionMs.toFixed(0)} ms · ` : "vision cached · ";
        const statsLabel = `${visTag}${genIds.length} tok · ${finalTps.toFixed(1)} tok/s`;
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, stats: statsLabel } : m)),
        );
        setMetrics({
          visionMs: visionMs > 0 ? `${visionMs.toFixed(0)} ms` : "cached (0 ms)",
          prefillMs: `${prefillMs.toFixed(0)} ms`,
          tokPerSec: genIds.length > 0 ? `${finalTps.toFixed(1)} tok/s` : "—",
          generated: `${genIds.length} / ${maxTokens}`,
          kvCache: `${eng.cached_len} / ${eng.max_pos}`,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, content: `Error: ${msg}` } : m)),
        );
      } finally {
        setIsBusy(false);
      }
    },
    [engineRef, imageVersion, isBusy, maxTokens, question, temperature, topK, topP],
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

  const imagePresets = useMemo<readonly ImagePresetButton[]>(
    () =>
      SAMPLE_SCENES.map((s) => ({
        id: s.id,
        label: t(s.label),
        icon: <ImageIcon className="h-3.5 w-3.5" />,
        primary: activeScene === s.id,
        disabled: isBusy,
        onSelect: () => handleSelectScene(s.id),
      })),
    [activeScene, handleSelectScene, isBusy, t],
  );

  const downloadPct =
    downloadProgress && downloadProgress.total && downloadProgress.total > 0
      ? Math.min(100, Math.round((downloadProgress.loaded / downloadProgress.total) * 100))
      : null;

  return (
    <div className="space-y-5">
      {/* Header & Chunked Download Progress */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Eye className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "SmolVLM-256M-Instruct · Browser-Native Visual Question Answering",
                  zh: "SmolVLM-256M-Instruct · 浏览器纯前端多模态视觉问答",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            133.4 MiB Q4 · 12L SigLIP + 30L Llama · {backendLabel}
          </span>
        </div>

        {/* Chunked Streaming Download Progress Bar */}
        {status === "loading" && (
          <div className="mt-3 space-y-1">
            <div className="flex items-center justify-between text-[11px] font-mono text-ink-muted">
              <span>
                {t({
                  en: "4 MiB Chunked WASM Streaming Transfer",
                  zh: "4 MiB 分块 WASM 流式装载",
                })}
              </span>
              <span>
                {downloadProgress
                  ? `${(downloadProgress.loaded / 1048576).toFixed(1)} MiB${
                      downloadProgress.total
                        ? ` / ${(downloadProgress.total / 1048576).toFixed(1)} MiB (${downloadPct}%)`
                        : ""
                    }`
                  : "…"}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-surface-soft">
              <div
                className="h-full bg-accent transition-all duration-150"
                style={{ width: `${downloadPct ?? 12}%` }}
              />
            </div>
          </div>
        )}

        <ImageSourcePanel
          onFile={handleImageFile}
          disabled={isBusy}
          uploadLabel={t({ en: "Upload Image", zh: "上传图片" })}
          dropHint={t({ en: "Drop image to analyze", zh: "松手加载图片" })}
          presets={imagePresets}
          extraActions={
            <span className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-surface-soft/70 px-2.5 py-1.5 text-[11px] text-ink-faint">
              <ClipboardPaste className="h-3 w-3" />
              {t({ en: "Paste Ctrl/⌘+V", zh: "支持 Ctrl/⌘+V 粘贴" })}
            </span>
          }
        />

        {/* Sampling Controls */}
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
              max={1.0}
              step={0.05}
              value={temperature}
              disabled={isBusy}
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
              disabled={isBusy}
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
              disabled={isBusy}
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
              min={24}
              max={256}
              step={8}
              value={maxTokens}
              disabled={isBusy}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="w-full accent-accent"
            />
          </label>
        </div>
      </div>

      {/* Main Two-Column Grid: Image Preview + Streaming VQA Chat */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="lg:col-span-5">
          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({
                  en: "Input Image → 512×512 (64 Visual Tokens)",
                  zh: "输入图像 → 512×512（64 视觉词元）",
                })}
              </span>
              {cachedVisualRef.current?.version === imageVersion && (
                <span className="rounded-md bg-emerald-brand/15 px-2 py-0.5 font-mono text-[10px] text-emerald-brand">
                  {t({ en: "Visual Cached", zh: "视觉特征已缓存" })}
                </span>
              )}
            </div>
            <div className="flex items-center justify-center rounded-xl border border-hairline bg-surface-soft p-3">
              <canvas
                ref={canvasRef}
                width={384}
                height={384}
                className="max-h-72 w-auto rounded-lg object-contain shadow-sm"
              />
            </div>
            <p className="mt-2.5 text-[11px] text-ink-faint">
              {t({
                en: "First question encodes the image with 12-layer SigLIP-512; follow-up questions reuse the KV-cache instantaneously.",
                zh: "首次提问运行 12 层 SigLIP-512 编码器；同一图像的后续追问直接复用 KV-Cache 零重算。",
              })}
            </p>
          </div>
        </div>

        <div className="flex flex-col rounded-2xl border border-hairline bg-surface p-5 lg:col-span-7">
          <div className="mb-3 flex items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Streaming VQA Transcript", zh: "流式视觉问答对话" })}
            </span>
            <button
              type="button"
              disabled={status !== "ready" || messages.length === 0}
              onClick={handleReset}
              className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-40"
            >
              <RotateCcw className="h-3 w-3" />
              {t({ en: "Clear", zh: "清空" })}
            </button>
          </div>

          <div className="min-h-[240px] max-h-[380px] flex-1 space-y-3 overflow-y-auto rounded-xl border border-hairline bg-surface-soft/40 p-4">
            {messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center py-8 text-center">
                <Bot className="h-8 w-8 text-ink-faint/60" />
                <p className="mt-2 max-w-md text-xs text-ink-muted">
                  {t({
                    en: "Pick a sample scene, upload or paste an image, then click a prompt below or ask any question in English.",
                    zh: "选择示例图片、上传或粘贴任意图片，然后点击下方快捷问题或输入英文提问。",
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
                    <span>{m.role === "user" ? "USER" : "SMOLVLM-256M"}</span>
                    {m.stats && (
                      <>
                        <span>·</span>
                        <span className="text-emerald-brand">{m.stats}</span>
                      </>
                    )}
                  </div>
                  <div
                    className={`max-w-[92%] whitespace-pre-wrap rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed ${
                      m.role === "user"
                        ? "bg-accent text-white"
                        : "border border-hairline bg-surface text-ink"
                    }`}
                  >
                    {m.content || (
                      <span className="inline-flex items-center gap-1.5 text-xs text-ink-muted">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />
                        {t({ en: "Encoding image & thinking...", zh: "正在编码图像并推理..." })}
                      </span>
                    )}
                    {m.role === "assistant" && m.content && !isBusy && (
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

          {/* Quick VQA Prompts */}
          <div className="mt-3 flex flex-wrap gap-2">
            {QUESTION_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                disabled={status !== "ready" || isBusy}
                onClick={() => void askQuestion(preset.prompt)}
                className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-40"
              >
                {t(preset.label)}
              </button>
            ))}
          </div>

          {/* Question Input */}
          <form
            className="mt-3 flex items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              void askQuestion();
            }}
          >
            <input
              type="text"
              value={question}
              disabled={status !== "ready" || isBusy}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={t({
                en: "Ask SmolVLM-256M about this image (e.g., Describe this image in one sentence.)...",
                zh: "向 SmolVLM-256M 提问关于这张图片的内容（英文提问效果最佳）...",
              })}
              className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm text-ink outline-none focus:border-accent disabled:opacity-60"
            />
            {!isBusy ? (
              <button
                type="submit"
                disabled={status !== "ready" || !question.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-accent px-4 py-2.5 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
              >
                {status === "loading" ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Send className="h-4 w-4" />
                )}
                {t({ en: "Ask", zh: "提问" })}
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
      </div>

      {/* Live Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Vision Encode", zh: "视觉编码" })}
          value={metrics.visionMs}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Prompt Prefill", zh: "词元预填充" })}
          value={metrics.prefillMs}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Decode Speed", zh: "生成速度" })}
          value={metrics.tokPerSec}
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Generated", zh: "已生成词元" })}
          value={metrics.generated}
        />
        <TelemetryChip
          label={t({ en: "KV-Cache", zh: "KV 缓存" })}
          value={metrics.kvCache}
        />
      </div>
    </div>
  );
}
