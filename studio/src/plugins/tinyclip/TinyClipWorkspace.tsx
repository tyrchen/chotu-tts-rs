import { Image as ImageIcon, Loader2, ScanSearch, Search, Sparkles, Upload } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { selectWasmVariant } from "../../../../crates/tensa-zoo-rt/web/index";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { loadStudioModelBytes } from "../../lib/modelLoader";
import type { PluginWorkspaceProps } from "../types";

interface WasmTinyClipHandle {
  readonly embedding_dim: number;
  readonly image_size: number;
  readonly logit_scale: number;
  tokenize(text: string): Uint32Array;
  encode_image_rgba(rgba: Uint8Array, w: number, h: number): Float32Array;
  encode_text(text: string): Float32Array;
  zero_shot_classify_rgba(
    rgba: Uint8Array,
    w: number,
    h: number,
    labelsNewlineSep: string,
  ): Float32Array;
  zero_shot_from_embedding(imageEmb: Float32Array, labelsNewlineSep: string): Float32Array;
  free(): void;
}

interface WasmTinyClipModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmTinyClip: {
    new (bytes: Uint8Array): WasmTinyClipHandle;
    capabilities_json(): string;
    cosine_similarity(a: Float32Array, b: Float32Array): number;
  };
}

type SampleSceneId = "sunset_ocean" | "red_apple" | "snow_mountain" | "night_city";

const SAMPLE_SCENES: readonly {
  id: SampleSceneId;
  label: { en: string; zh: string };
}[] = [
  { id: "sunset_ocean", label: { en: "Ocean Sunset", zh: "海上日落" } },
  { id: "red_apple", label: { en: "Red Apple", zh: "红苹果" } },
  { id: "snow_mountain", label: { en: "Snowy Mountain", zh: "雪山松林" } },
  { id: "night_city", label: { en: "Night Skyline", zh: "城市夜景" } },
];

const DEFAULT_LABELS = [
  "a photo of a sunset over the ocean",
  "a photo of a red apple",
  "a photo of a snowy mountain",
  "a photo of a city skyline at night",
  "a photo of a cute cat",
].join("\n");

interface RankedLabel {
  label: string;
  probability: number;
  similarity: number;
}

function parseCandidateLabels(raw: string): string[] {
  return raw
    .split(/[\n,]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

function drawSampleScene(canvas: HTMLCanvasElement, scene: SampleSceneId) {
  const w = 224;
  const h = 224;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  if (scene === "sunset_ocean") {
    const sky = ctx.createLinearGradient(0, 0, 0, 120);
    sky.addColorStop(0, "#283c8c");
    sky.addColorStop(0.55, "#b86b58");
    sky.addColorStop(1, "#faaa50");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, 120);

    ctx.fillStyle = "#ffe15a";
    ctx.beginPath();
    ctx.arc(112, 95, 26, 0, Math.PI * 2);
    ctx.fill();

    const sea = ctx.createLinearGradient(0, 120, 0, h);
    sea.addColorStop(0, "#124ba5");
    sea.addColorStop(1, "#1273d7");
    ctx.fillStyle = sea;
    ctx.fillRect(0, 120, w, h - 120);

    ctx.fillStyle = "rgba(255, 215, 110, 0.45)";
    for (let row = 0; row < 6; row++) {
      const rw = 44 - row * 5;
      ctx.fillRect(112 - rw / 2, 128 + row * 12, rw, 4);
    }
    return;
  }

  if (scene === "red_apple") {
    ctx.fillStyle = "#f0f0eb";
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "rgba(30, 30, 30, 0.14)";
    ctx.beginPath();
    ctx.ellipse(112, 182, 52, 12, 0, 0, Math.PI * 2);
    ctx.fill();

    const appleGrad = ctx.createRadialGradient(94, 102, 10, 112, 122, 60);
    appleGrad.addColorStop(0, "#f24c4c");
    appleGrad.addColorStop(0.65, "#cd1c1c");
    appleGrad.addColorStop(1, "#7c0d0d");
    ctx.fillStyle = appleGrad;
    ctx.beginPath();
    ctx.arc(112, 122, 58, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = "#5c3a1e";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(112, 68);
    ctx.quadraticCurveTo(114, 52, 120, 44);
    ctx.stroke();

    ctx.fillStyle = "#2d9b37";
    ctx.beginPath();
    ctx.ellipse(132, 56, 22, 10, -0.35, 0, Math.PI * 2);
    ctx.fill();
    return;
  }

  if (scene === "snow_mountain") {
    const sky = ctx.createLinearGradient(0, 0, 0, 150);
    sky.addColorStop(0, "#2563eb");
    sky.addColorStop(1, "#bfdbfe");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "#475569";
    ctx.beginPath();
    ctx.moveTo(0, 175);
    ctx.lineTo(68, 72);
    ctx.lineTo(138, 175);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#334155";
    ctx.beginPath();
    ctx.moveTo(74, 175);
    ctx.lineTo(148, 52);
    ctx.lineTo(224, 175);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.moveTo(68, 72);
    ctx.lineTo(48, 105);
    ctx.lineTo(68, 98);
    ctx.lineTo(88, 106);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(148, 52);
    ctx.lineTo(120, 98);
    ctx.lineTo(146, 88);
    ctx.lineTo(175, 99);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#14532d";
    ctx.fillRect(0, 168, w, 56);
    return;
  }

  // night_city
  const night = ctx.createLinearGradient(0, 0, 0, h);
  night.addColorStop(0, "#020617");
  night.addColorStop(0.7, "#0f172a");
  night.addColorStop(1, "#1e293b");
  ctx.fillStyle = night;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = "#fef08a";
  ctx.beginPath();
  ctx.arc(178, 42, 14, 0, Math.PI * 2);
  ctx.fill();

  const buildings = [
    [10, 110, 34, 114],
    [48, 76, 36, 148],
    [88, 54, 42, 170],
    [134, 92, 34, 132],
    [172, 68, 40, 156],
  ];
  for (const [bx, by, bw, bh] of buildings) {
    ctx.fillStyle = "#111827";
    ctx.fillRect(bx!, by!, bw!, bh!);
    ctx.fillStyle = "#facc15";
    for (let wy = by! + 8; wy < h - 14; wy += 14) {
      for (let wx = bx! + 6; wx < bx! + bw! - 8; wx += 10) {
        if ((wx + wy) % 3 !== 0) {
          ctx.fillRect(wx, wy, 5, 7);
        }
      }
    }
  }
}

export function TinyClipWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState(
    "Loading pure-Rust WASM + 16.2 MiB Q4 TinyCLIP weights...",
  );
  const [activeScene, setActiveScene] = useState<SampleSceneId | "custom">("sunset_ocean");
  const [labelsInput, setLabelsInput] = useState(DEFAULT_LABELS);
  const [queryText, setQueryText] = useState("a bright orange sun setting over calm blue sea");
  const [ranked, setRanked] = useState<RankedLabel[]>([]);
  const [liveProbe, setLiveProbe] = useState<{
    similarity: number;
    logit: number;
    tokens: number;
    elapsedMs: number;
  } | null>(null);
  const [isEncodingImage, setIsEncodingImage] = useState(false);
  const [metrics, setMetrics] = useState({
    dim: "512",
    imgMs: "—",
    txtMs: "—",
    topProb: "—",
    loadMs: "—",
  });

  const engineRef = useRef<WasmTinyClipHandle | null>(null);
  const modRef = useRef<WasmTinyClipModule | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const imageEmbRef = useRef<Float32Array | null>(null);
  const textVecCacheRef = useRef<Map<string, Float32Array>>(new Map());

  const candidateLabels = useMemo(() => parseCandidateLabels(labelsInput), [labelsInput]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        const { bytes } = await loadStudioModelBytes("./models/tinyclip_vit8m_q4.tclip", {
          label: "TinyCLIP ViT-8M Q4",
          onStatus: (msg) => {
            if (!cancelled) setStatusMsg(msg);
          },
        });
        if (cancelled) return;

        const jsUrl = new URL("./vendor/tinyclip_core.js", window.location.href).href;
        const { target: wasmUrl } = selectWasmVariant(
          new URL("./vendor/tinyclip_core_bg.wasm", window.location.href).href,
          new URL("./vendor/tinyclip_core_relaxed_bg.wasm", window.location.href).href,
        );
        const mod = (await import(/* @vite-ignore */ jsUrl)) as WasmTinyClipModule;
        await mod.default({ module_or_path: wasmUrl });
        if (cancelled) return;

        const handle = new mod.WasmTinyClip(bytes);
        modRef.current = mod;
        engineRef.current = handle;

        const caps = JSON.parse(mod.WasmTinyClip.capabilities_json()) as {
          simd128?: boolean;
          relaxedSimd?: boolean;
        };
        const tierLabel = caps.relaxedSimd
          ? "WASM Relaxed-SIMD (SDOT)"
          : caps.simd128
            ? "WASM SIMD128"
            : "WASM Scalar";
        const loadMs = performance.now() - t0;

        setMetrics((m) => ({
          ...m,
          dim: String(handle.embedding_dim),
          loadMs: `${loadMs.toFixed(0)} ms`,
        }));
        setStatus("ready");
        setStatusMsg(`Ready · 16.2 MiB Q4 .tclip · 512-dim · ${tierLabel}`);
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

  const scoreLabels = useCallback((labels: readonly string[]) => {
    const eng = engineRef.current;
    const mod = modRef.current;
    const imgEmb = imageEmbRef.current;
    if (!eng || !mod || !imgEmb) return;
    if (labels.length === 0) {
      setRanked([]);
      return;
    }

    const cache = textVecCacheRef.current;
    const t0 = performance.now();
    const sims: number[] = [];
    for (const lbl of labels) {
      let tv = cache.get(lbl);
      if (!tv) {
        tv = eng.encode_text(lbl);
        cache.set(lbl, tv);
      }
      sims.push(mod.WasmTinyClip.cosine_similarity(imgEmb, tv));
    }
    const scale = eng.logit_scale;
    const logits = sims.map((s) => s * scale);
    const maxLogit = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sumExp);
    const txtMs = performance.now() - t0;

    const items: RankedLabel[] = labels
      .map((label, i) => ({
        label,
        probability: probs[i] ?? 0,
        similarity: sims[i] ?? 0,
      }))
      .sort((a, b) => b.probability - a.probability);

    setRanked(items);
    setMetrics((m) => ({
      ...m,
      txtMs: `${txtMs.toFixed(1)} ms`,
      topProb: items[0] ? `${(items[0].probability * 100).toFixed(1)}%` : "—",
    }));
  }, []);

  const scoreLiveQuery = useCallback((query: string) => {
    const eng = engineRef.current;
    const mod = modRef.current;
    const imgEmb = imageEmbRef.current;
    const trimmed = query.trim();
    if (!eng || !mod || !imgEmb || !trimmed) {
      setLiveProbe(null);
      return;
    }
    const tokens = eng.tokenize(trimmed).length;
    const t0 = performance.now();
    const tv = eng.encode_text(trimmed);
    const elapsedMs = performance.now() - t0;
    const similarity = mod.WasmTinyClip.cosine_similarity(imgEmb, tv);
    setLiveProbe({
      similarity,
      logit: similarity * eng.logit_scale,
      tokens,
      elapsedMs,
    });
  }, []);

  const encodeCurrentCanvas = useCallback(() => {
    const eng = engineRef.current;
    const canvas = canvasRef.current;
    if (!eng || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    setIsEncodingImage(true);
    setTimeout(() => {
      try {
        const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const rgba = new Uint8Array(
          imgData.data.buffer,
          imgData.data.byteOffset,
          imgData.data.byteLength,
        );
        const t0 = performance.now();
        const emb = eng.encode_image_rgba(rgba, canvas.width, canvas.height);
        const imgMs = performance.now() - t0;
        imageEmbRef.current = emb;
        setMetrics((m) => ({ ...m, imgMs: `${imgMs.toFixed(0)} ms` }));
        scoreLabels(candidateLabels);
        scoreLiveQuery(queryText);
      } finally {
        setIsEncodingImage(false);
      }
    }, 12);
  }, [candidateLabels, queryText, scoreLabels, scoreLiveQuery]);

  const selectSample = useCallback(
    (scene: SampleSceneId) => {
      setActiveScene(scene);
      if (canvasRef.current) {
        drawSampleScene(canvasRef.current, scene);
        if (status === "ready") {
          encodeCurrentCanvas();
        }
      }
    },
    [status, encodeCurrentCanvas],
  );

  // Initial draw + encode once WASM is ready
  useEffect(() => {
    if (canvasRef.current && activeScene !== "custom") {
      drawSampleScene(canvasRef.current, activeScene);
    }
  }, [activeScene]);

  useEffect(() => {
    if (status === "ready") {
      encodeCurrentCanvas();
    }
    // Only trigger initial encode when model transitions to ready
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status]);

  // Re-score labels immediately when user edits candidates (reuses cached image embedding)
  useEffect(() => {
    if (status === "ready" && imageEmbRef.current) {
      scoreLabels(candidateLabels);
    }
  }, [status, candidateLabels, scoreLabels]);

  // Live text-to-image similarity scoring
  useEffect(() => {
    if (status === "ready" && imageEmbRef.current) {
      scoreLiveQuery(queryText);
    }
  }, [status, queryText, scoreLiveQuery]);

  const handleUpload = useCallback(
    (file: File) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const canvas = canvasRef.current;
        if (!canvas) {
          URL.revokeObjectURL(url);
          return;
        }
        canvas.width = 224;
        canvas.height = 224;
        const ctx = canvas.getContext("2d");
        if (ctx) {
          // Center-crop square to preserve aspect ratio for CLIP
          const side = Math.min(img.width, img.height);
          const sx = Math.floor((img.width - side) / 2);
          const sy = Math.floor((img.height - side) / 2);
          ctx.drawImage(img, sx, sy, side, side, 0, 0, 224, 224);
        }
        URL.revokeObjectURL(url);
        setActiveScene("custom");
        if (status === "ready") {
          encodeCurrentCanvas();
        }
      };
      img.src = url;
    },
    [status, encodeCurrentCanvas],
  );

  return (
    <div className="space-y-5">
      {/* Header Card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <ScanSearch className="h-5 w-5 text-accent" />
            <div>
              <h2 className="text-base font-semibold text-ink">
                {t({
                  en: "TinyCLIP ViT-8M · Zero-Shot Vision-Language Studio",
                  zh: "TinyCLIP ViT-8M · 浏览器零样本图文理解工作台",
                })}
              </h2>
              <p className="text-xs text-ink-muted">{statusMsg}</p>
            </div>
          </div>
          <span className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 font-mono text-xs text-ink-muted">
            Q4 · 16.2 MiB · 49K CLIP BPE Embedded
          </span>
        </div>

        {/* Sample Scene Selector + Upload */}
        <div className="mt-4 flex flex-wrap items-center gap-2">
          {SAMPLE_SCENES.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={status !== "ready" || isEncodingImage}
              onClick={() => selectSample(s.id)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                activeScene === s.id
                  ? "border-accent bg-accent/15 text-accent"
                  : "border-hairline bg-surface-soft text-ink-muted hover:border-accent/50 hover:text-ink"
              }`}
            >
              <ImageIcon className="h-3.5 w-3.5" />
              {t(s.label)}
            </button>
          ))}
          <button
            type="button"
            disabled={status !== "ready"}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-accent px-3.5 py-1.5 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" />
            {t({ en: "Upload Image", zh: "上传图片" })}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleUpload(f);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      {/* Main Two-Column Grid: Image Preview + Zero-Shot Bar Chart */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Image Preview & Live Text-to-Image Similarity */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({ en: "Input Image (224×224)", zh: "输入图像（224×224）" })}
              </span>
              {isEncodingImage && (
                <span className="inline-flex items-center gap-1 text-xs text-accent">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  {t({ en: "Encoding...", zh: "编码中..." })}
                </span>
              )}
            </div>
            <div className="flex items-center justify-center rounded-xl border border-hairline bg-surface-soft p-3">
              <canvas
                ref={canvasRef}
                width={224}
                height={224}
                className="h-56 w-56 rounded-lg object-cover shadow-sm"
              />
            </div>
          </div>

          {/* Live Text-to-Image Similarity Probe */}
          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2 flex items-center gap-2">
              <Search className="h-4 w-4 text-accent" />
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({ en: "Live Text-to-Image Similarity", zh: "实时图文相似度探测" })}
              </span>
            </div>
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder={t({
                en: "Type any English description to score against this image...",
                zh: "输入任意英文描述，实时计算与当前图像的余弦相似度...",
              })}
              className="w-full rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-xs text-ink outline-none focus:border-accent"
            />
            {liveProbe && (
              <div className="mt-3 grid grid-cols-3 gap-2">
                <div className="rounded-lg border border-hairline bg-surface-soft/60 p-2 text-center">
                  <div className="text-[10px] uppercase text-ink-faint">
                    {t({ en: "Cosine Sim", zh: "余弦相似度" })}
                  </div>
                  <div className="font-mono text-sm font-semibold text-emerald-brand">
                    {liveProbe.similarity.toFixed(4)}
                  </div>
                </div>
                <div className="rounded-lg border border-hairline bg-surface-soft/60 p-2 text-center">
                  <div className="text-[10px] uppercase text-ink-faint">
                    {t({ en: "CLIP Logit", zh: "CLIP Logit" })}
                  </div>
                  <div className="font-mono text-sm font-semibold text-ink">
                    {liveProbe.logit.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-lg border border-hairline bg-surface-soft/60 p-2 text-center">
                  <div className="text-[10px] uppercase text-ink-faint">
                    {t({ en: "Text Encode", zh: "文本耗时" })}
                  </div>
                  <div className="font-mono text-sm font-semibold text-accent">
                    {liveProbe.elapsedMs.toFixed(2)} ms
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right: Candidate Labels & Zero-Shot Classification Bar Chart */}
        <div className="flex flex-col gap-4 lg:col-span-7">
          <div className="rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({
                  en: "Candidate Labels (newline or comma separated)",
                  zh: "候选标签（换行或逗号分隔，实时重排）",
                })}
              </span>
              <span className="font-mono text-xs text-ink-faint">
                {candidateLabels.length} {t({ en: "labels", zh: "项" })}
              </span>
            </div>
            <textarea
              rows={4}
              value={labelsInput}
              onChange={(e) => setLabelsInput(e.target.value)}
              className="w-full rounded-xl border border-hairline bg-surface-soft p-3 font-mono text-xs text-ink outline-none focus:border-accent"
            />
          </div>

          <div className="flex-1 rounded-2xl border border-hairline bg-surface p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <Sparkles className="h-4 w-4 text-accent" />
                <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                  {t({
                    en: "Zero-Shot Classification Probabilities",
                    zh: "零样本分类概率分布（Softmax）",
                  })}
                </span>
              </div>
              <span className="font-mono text-[11px] text-ink-faint">
                exp(logit_scale) ≈ 50.0
              </span>
            </div>

            <div className="space-y-2.5">
              {ranked.map((item, idx) => {
                const pct = Math.max(0, Math.min(100, item.probability * 100));
                return (
                  <div
                    key={`${idx}-${item.label}`}
                    className={`rounded-xl border p-3 transition ${
                      idx === 0
                        ? "border-emerald-brand/40 bg-emerald-brand/5"
                        : "border-hairline bg-surface-soft/40"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="truncate font-medium text-ink">
                        <span className="mr-1.5 font-mono text-ink-faint">#{idx + 1}</span>
                        {item.label}
                      </span>
                      <div className="flex shrink-0 items-center gap-2 font-mono">
                        <span className="text-[11px] text-ink-muted">
                          cos {item.similarity.toFixed(3)}
                        </span>
                        <span
                          className={`rounded-md px-2 py-0.5 font-semibold ${
                            idx === 0
                              ? "bg-emerald-brand/15 text-emerald-brand"
                              : "bg-surface text-ink-muted"
                          }`}
                        >
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                    </div>
                    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-surface">
                      <div
                        className={`h-full transition-all duration-300 ${
                          idx === 0 ? "bg-emerald-brand" : "bg-accent/65"
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip label={t({ en: "Joint Dim", zh: "向量维度" })} value={metrics.dim} />
        <TelemetryChip
          label={t({ en: "Image Encode", zh: "图像编码" })}
          value={metrics.imgMs}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "Label Scoring", zh: "标签打分" })}
          value={metrics.txtMs}
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Top Confidence", zh: "最高置信度" })}
          value={metrics.topProb}
          accent="emerald"
        />
        <TelemetryChip label={t({ en: "Cold Load", zh: "加载耗时" })} value={metrics.loadMs} />
      </div>
    </div>
  );
}
