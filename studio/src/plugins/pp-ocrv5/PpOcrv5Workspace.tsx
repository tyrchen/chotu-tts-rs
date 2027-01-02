import { Check, Clipboard, Copy, FileText, Loader2, ScanText, Sparkles, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmPpOcrHandle {
  vocab_size(): number;
  detect_rgba(rgba: Uint8Array, width: number, height: number): string;
  recognize_rgba(rgba: Uint8Array, width: number, height: number): string;
  recognize_line_rgba(rgba: Uint8Array, width: number, height: number): string;
  free(): void;
}

interface WasmPpOcrModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmPpOcr: {
    new (pocrBytes: Uint8Array): WasmPpOcrHandle;
    capabilities_json(): string;
  };
}

interface OcrLineItem {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  text: string;
  confidence: number;
  color: string;
}

const PALETTE = [
  "#228be6",
  "#0ca678",
  "#f59f00",
  "#e05d44",
  "#ae3ec9",
  "#4263eb",
  "#1098ad",
  "#f76707",
];

function colorForLine(index: number): string {
  return PALETTE[index % PALETTE.length] ?? "#228be6";
}

export function PpOcrv5Workspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading WASM + 5.70 MiB INT8 PP-OCRv5 Mobile (Det + Rec + 18,385 chars)...",
  );
  const [isBusy, setIsBusy] = useState(false);
  const [lines, setLines] = useState<OcrLineItem[]>([]);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [copiedAll, setCopiedAll] = useState(false);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [metrics, setMetrics] = useState({
    count: "0",
    latency: "—",
    avgConf: "—",
    res: "—",
    loadMs: "—",
  });

  const engineRef = useRef<WasmPpOcrHandle | null>(null);
  const srcCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastSizeRef = useRef<{ w: number; h: number } | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/pp_ocrv5_mobile_i8.pocr", {
          label: "PP-OCRv5 Mobile INT8",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const jsUrl = new URL("./vendor/pp_ocrv5_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/pp_ocrv5_core_bg.wasm", window.location.href).href,
          new URL("./vendor/pp_ocrv5_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmPpOcrModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;

        const handle = new mod.WasmPpOcr(bytes);
        engineRef.current = handle;
        const caps = JSON.parse(mod.WasmPpOcr.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD FMA+SDOT"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        const loadMs = performance.now() - t0;
        setMetrics((m) => ({ ...m, loadMs: `${loadMs.toFixed(0)} ms` }));
        setStatus("ready");
        setStatusMsg(
          `Ready · 5.70 MiB INT8 .pocr · ${handle.vocab_size().toLocaleString()} chars · ${tierLabel}`,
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

  const drawOverlay = useCallback(
    (w: number, h: number, items: OcrLineItem[], activeIdx: number | null) => {
      const src = srcCanvasRef.current;
      const out = overlayCanvasRef.current;
      if (!src || !out) return;
      out.width = w;
      out.height = h;
      const ctx = out.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(src, 0, 0, w, h);

      const fontSize = Math.max(11, Math.round(Math.min(w, h) * 0.032));
      ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.textBaseline = "top";

      items.forEach((item, idx) => {
        const bw = Math.max(1, item.x2 - item.x1);
        const bh = Math.max(1, item.y2 - item.y1);
        const isActive = activeIdx === idx;

        ctx.fillStyle = isActive ? `${item.color}38` : `${item.color}18`;
        ctx.fillRect(item.x1, item.y1, bw, bh);

        ctx.strokeStyle = item.color;
        ctx.lineWidth = isActive ? 3 : 2;
        ctx.strokeRect(item.x1, item.y1, bw, bh);

        const tag = `#${idx + 1} ${(item.confidence * 100).toFixed(0)}%`;
        const padX = 5;
        const padY = 2;
        const pillW = ctx.measureText(tag).width + padX * 2;
        const pillH = fontSize + padY * 2;
        const pillY = item.y1 >= pillH ? item.y1 - pillH : item.y1;

        ctx.fillStyle = item.color;
        ctx.fillRect(item.x1, pillY, pillW, pillH);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(tag, item.x1 + padX, pillY + padY);
      });
    },
    [],
  );

  useEffect(() => {
    const sz = lastSizeRef.current;
    if (sz) {
      drawOverlay(sz.w, sz.h, lines, hoveredIdx);
    }
  }, [drawOverlay, hoveredIdx, lines]);

  const runOcrOnSource = useCallback(
    (w: number, h: number) => {
      const eng = engineRef.current;
      const src = srcCanvasRef.current;
      if (!eng || !src) return;
      const ctx = src.getContext("2d");
      if (!ctx) return;

      const imgData = ctx.getImageData(0, 0, w, h);
      const rgba = new Uint8Array(
        imgData.data.buffer,
        imgData.data.byteOffset,
        imgData.data.byteLength,
      );

      const t0 = performance.now();
      const rawJson = eng.recognize_rgba(rgba, w, h);
      const dt = performance.now() - t0;

      const parsed = JSON.parse(rawJson) as Array<{
        x1: number;
        y1: number;
        x2: number;
        y2: number;
        text: string;
        confidence: number;
      }>;
      const items: OcrLineItem[] = parsed.map((line, i) => ({
        ...line,
        color: colorForLine(i),
      }));

      lastSizeRef.current = { w, h };
      setLines(items);
      drawOverlay(w, h, items, null);

      const avg =
        items.length > 0
          ? items.reduce((acc, item) => acc + item.confidence, 0) / items.length
          : 0;
      setMetrics((m) => ({
        ...m,
        count: String(items.length),
        latency: `${dt.toFixed(0)} ms`,
        avgConf: items.length > 0 ? `${(avg * 100).toFixed(1)}%` : "—",
        res: `${w}×${h}`,
      }));
    },
    [drawOverlay],
  );

  const loadImageBlob = useCallback(
    (blob: Blob) => {
      const img = new Image();
      const url = URL.createObjectURL(blob);
      img.onload = () => {
        const src = srcCanvasRef.current;
        if (!src) return;
        const maxSide = 960;
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        const w = Math.max(32, Math.round(img.width * scale));
        const h = Math.max(32, Math.round(img.height * scale));
        src.width = w;
        src.height = h;
        const ctx = src.getContext("2d");
        ctx?.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        setIsBusy(true);
        setTimeout(() => {
          runOcrOnSource(w, h);
          setIsBusy(false);
        }, 16);
      };
      img.src = url;
    },
    [runOcrOnSource],
  );

  // Support global Ctrl+V / Cmd+V screenshot paste
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (status !== "ready" || isBusy) return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            loadImageBlob(file);
            return;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [isBusy, loadImageBlob, status]);

  const runSampleReceipt = useCallback(() => {
    const src = srcCanvasRef.current;
    if (!src) return;
    const w = 640;
    const h = 420;
    src.width = w;
    src.height = h;
    const ctx = src.getContext("2d");
    if (!ctx) return;

    // Warm paper receipt background
    ctx.fillStyle = "#faf8f3";
    ctx.fillRect(0, 0, w, h);

    // Subtle border & header rule
    ctx.strokeStyle = "#d6d3cb";
    ctx.lineWidth = 2;
    ctx.strokeRect(18, 18, w - 36, h - 36);

    ctx.fillStyle = "#18181b";
    ctx.textBaseline = "top";
    ctx.font = '700 32px -apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
    ctx.fillText("Tensa Zoo 端侧推理实验室", 44, 42);

    ctx.fillStyle = "#3f3f46";
    ctx.font = '500 24px -apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
    ctx.fillText("模型: PP-OCRv5 Mobile INT8 (5.70 MB)", 44, 110);
    ctx.fillText("手冲瑰夏咖啡  ¥48.00", 44, 174);
    ctx.fillText("Rust WASM Relaxed-SIMD 2027", 44, 238);
    ctx.fillText("订单编号: TZ-2027-0101-8892", 44, 302);

    ctx.fillStyle = "#71717a";
    ctx.font = '500 20px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText("ZERO BACKEND · 100% LOCAL INFERENCE", 44, 360);

    setIsBusy(true);
    setTimeout(() => {
      runOcrOnSource(w, h);
      setIsBusy(false);
    }, 16);
  }, [runOcrOnSource]);

  const runSampleCard = useCallback(() => {
    const src = srcCanvasRef.current;
    if (!src) return;
    const w = 640;
    const h = 240;
    src.width = w;
    src.height = h;
    const ctx = src.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#111827";
    ctx.textBaseline = "top";
    ctx.font = '700 34px -apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
    ctx.fillText("Tensa Zoo 2027 端侧推理引擎", 40, 56);

    ctx.fillStyle = "#374151";
    ctx.font = '500 26px -apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
    ctx.fillText("支持简体中文、English 与数字 0123456789", 40, 134);

    setIsBusy(true);
    setTimeout(() => {
      runOcrOnSource(w, h);
      setIsBusy(false);
    }, 16);
  }, [runOcrOnSource]);

  const copyAllText = useCallback(async () => {
    const text = lines.map((l) => l.text).join("\n");
    if (!text) return;
    await navigator.clipboard.writeText(text);
    setCopiedAll(true);
    setTimeout(() => setCopiedAll(false), 1500);
  }, [lines]);

  const copySingleLine = useCallback(async (text: string, idx: number) => {
    await navigator.clipboard.writeText(text);
    setCopiedIdx(idx);
    setTimeout(() => setCopiedIdx(null), 1200);
  }, []);

  return (
    <div className="space-y-5">
      <canvas ref={srcCanvasRef} className="hidden" />

      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <ScanText className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "PP-OCRv5 Mobile · Local Bilingual Text Detection & Recognition",
                  zh: "PP-OCRv5 Mobile · 浏览器纯本地中英数字端到端 OCR",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-[11px] text-ink-muted">
            <Clipboard className="h-3 w-3 text-accent" />
            {t({ en: "Tip: Press Ctrl/⌘+V to paste a screenshot", zh: "提示：按 Ctrl/⌘+V 直接粘贴截图" })}
          </span>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90">
            {status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Upload className="h-4 w-4" />
            )}
            {t({ en: "Upload Image", zh: "上传图片 / 截图" })}
            <input
              type="file"
              accept="image/*"
              disabled={status !== "ready" || isBusy}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) loadImageBlob(f);
              }}
            />
          </label>

          <button
            type="button"
            disabled={status !== "ready" || isBusy}
            onClick={runSampleReceipt}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          >
            <FileText className="h-3.5 w-3.5 text-accent" />
            {t({ en: "Sample Bilingual Receipt", zh: "生成中英小票样例" })}
          </button>

          <button
            type="button"
            disabled={status !== "ready" || isBusy}
            onClick={runSampleCard}
            className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-accent" />
            {t({ en: "Sample Bilingual Card", zh: "生成双语卡片样例" })}
          </button>
        </div>
      </div>

      {/* Canvas Overlay + Copyable Extracted Text List */}
      <div className="grid gap-4 lg:grid-cols-5">
        <div className="rounded-2xl border border-hairline bg-surface p-4 lg:col-span-3">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({
                en: "Detected Text Regions (DBNet + Reading Order)",
                zh: "文本框检测叠加（DBNet + 阅读顺序排列）",
              })}
            </span>
            {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
          </div>
          <div className="flex min-h-[280px] items-center justify-center rounded-xl border border-hairline bg-surface-soft/50 p-2">
            <canvas ref={overlayCanvasRef} className="max-h-[440px] max-w-full rounded-lg" />
          </div>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4 lg:col-span-2">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              {t({ en: "Extracted Text", zh: "识别文本" })} ({lines.length})
            </span>
            {lines.length > 0 && (
              <button
                type="button"
                onClick={() => void copyAllText()}
                className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-[11px] font-medium text-ink transition hover:border-accent/50"
              >
                {copiedAll ? (
                  <Check className="h-3 w-3 text-emerald-500" />
                ) : (
                  <Copy className="h-3 w-3 text-ink-muted" />
                )}
                {copiedAll
                  ? t({ en: "Copied", zh: "已复制" })
                  : t({ en: "Copy All", zh: "复制全部" })}
              </button>
            )}
          </div>

          {lines.length === 0 ? (
            <p className="py-12 text-center text-xs text-ink-faint">
              {t({
                en: "Upload or paste a screenshot, or click a sample receipt/card button to run OCR.",
                zh: "请上传或粘贴图片截图，或点击上方按钮生成中英双语测试样例。",
              })}
            </p>
          ) : (
            <ul className="max-h-[400px] space-y-2 overflow-y-auto pr-1">
              {lines.map((line, idx) => (
                <li
                  key={`${idx}-${line.x1}-${line.y1}`}
                  onMouseEnter={() => setHoveredIdx(idx)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  className={`rounded-xl border px-3 py-2 text-xs transition ${
                    hoveredIdx === idx
                      ? "border-accent bg-surface-soft"
                      : "border-hairline bg-surface-soft/60"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-start gap-2">
                      <span
                        className="mt-0.5 inline-flex h-4 min-w-[1.25rem] shrink-0 items-center justify-center rounded px-1 font-mono text-[10px] font-bold text-white"
                        style={{ backgroundColor: line.color }}
                      >
                        {idx + 1}
                      </span>
                      <span className="select-all break-all font-medium text-ink">{line.text}</span>
                    </div>
                    <button
                      type="button"
                      title={t({ en: "Copy line", zh: "复制本行" })}
                      onClick={() => void copySingleLine(line.text, idx)}
                      className="shrink-0 rounded p-1 text-ink-muted hover:bg-surface hover:text-ink"
                    >
                      {copiedIdx === idx ? (
                        <Check className="h-3.5 w-3.5 text-emerald-500" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-ink-faint">
                    <span>
                      [{Math.round(line.x1)}, {Math.round(line.y1)}, {Math.round(line.x2)},{" "}
                      {Math.round(line.y2)}]
                    </span>
                    <span className="font-semibold text-accent">
                      {(line.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Telemetry */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Text Lines", zh: "识别行数" })} value={metrics.count} accent="metal" />
        <TelemetryChip label={t({ en: "Total Latency", zh: "端到端耗时" })} value={metrics.latency} accent="accent" />
        <TelemetryChip label={t({ en: "Avg Confidence", zh: "平均置信度" })} value={metrics.avgConf} accent="emerald" />
        <TelemetryChip label={t({ en: "Image Size", zh: "图像尺寸" })} value={metrics.res} />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
