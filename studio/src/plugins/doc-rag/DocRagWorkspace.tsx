import {
  ArrowDown,
  ArrowUp,
  BookOpen,
  BookOpenText,
  Check,
  ChevronDown,
  ChevronUp,
  Clipboard,
  Copy,
  Database,
  FileImage,
  FileSearch,
  FileText,
  FileUp,
  Layers,
  Loader2,
  Minus,
  Plus,
  ScanText,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { TelemetryChip } from "../../components/TelemetryCard";
import { usePrefs } from "../../i18n";
import { drawFileToCanvas, readCanvasRgba } from "../../lib/canvas";
import type { PluginWorkspaceProps } from "../types";
import {
  createEmptyRagEngines,
  disposeRagEngines,
  ensureBgeEngine,
  ensureGlossaEngine,
  ensureOcrEngine,
  ensureRerankerEngine,
  ensureSmolLm2Engine,
  runGlossaTranslation,
  runOcrExtraction,
  streamGroundedAnswer,
  type DownloadBanner,
  type GlossaTranslationResult,
  type RagEngines,
} from "./ragEngines";
import {
  SAMPLE_KNOWLEDGE_BASES,
  buildGroundedPrompt,
  chunkDocuments,
  createInitialRagStages,
  createRagDocument,
  formatPipelineSummary,
  fuseRerankResults,
  rankByCosine,
  type DocumentChunk,
  type GroundedPromptResult,
  type IndexedChunk,
  type PipelineTimings,
  type RagDocument,
  type RerankedChunk,
  type StageId,
  type StageTelemetry,
} from "./ragPipeline";
import { StageBar } from "./StageBar";

type RagMode = "search-only" | "full-rag";

function loadSampleDocuments(kbId: string): RagDocument[] {
  const kb = SAMPLE_KNOWLEDGE_BASES.find((item) => item.id === kbId) ?? SAMPLE_KNOWLEDGE_BASES[0]!;
  return kb.documents.map((doc) => createRagDocument(doc));
}

export function DocRagWorkspace(_props: PluginWorkspaceProps) {
  const { t } = usePrefs();

  // Mode & Pipeline Controls
  const [ragMode, setRagMode] = useState<RagMode>("search-only");
  const [rerankEnabled, setRerankEnabled] = useState(true);
  const [showSettings, setShowSettings] = useState(false);
  const [chunkSize, setChunkSize] = useState(360);
  const [chunkOverlap, setChunkOverlap] = useState(70);
  const [recallTopK, setRecallTopK] = useState(6);
  const [contextTopN, setContextTopN] = useState(3);
  const [maxGenTokens, setMaxGenTokens] = useState(144);

  // Stage 1: Knowledge Base & Ingestion State
  const [activeKbId, setActiveKbId] = useState<string>(SAMPLE_KNOWLEDGE_BASES[0]!.id);
  const [documents, setDocuments] = useState<RagDocument[]>(() =>
    loadSampleDocuments(SAMPLE_KNOWLEDGE_BASES[0]!.id),
  );
  const [noteTitle, setNoteTitle] = useState("");
  const [noteBody, setNoteBody] = useState("");
  const [showNoteForm, setShowNoteForm] = useState(false);
  const [ocrBusy, setOcrBusy] = useState(false);
  const [lastOcrPreview, setLastOcrPreview] = useState<{
    title: string;
    lines: number;
    avgConf: number;
    latencyMs: number;
  } | null>(null);

  // Stage 2–5: Query, Results, Answer & Translation State
  const [query, setQuery] = useState<string>(
    SAMPLE_KNOWLEDGE_BASES[0]!.sampleQueries[0]!.query,
  );
  const [indexedChunks, setIndexedChunks] = useState<IndexedChunk[]>([]);
  const [indexSignature, setIndexSignature] = useState<string>("");
  const [reranked, setReranked] = useState<RerankedChunk[]>([]);
  const [promptInfo, setPromptInfo] = useState<GroundedPromptResult | null>(null);
  const [showPromptInspector, setShowPromptInspector] = useState(false);

  const [answerText, setAnswerText] = useState("");
  const [answerMeta, setAnswerMeta] = useState<{
    tokens: number;
    prefillMs: number;
    tps: number;
    stopReason: string;
  } | null>(null);
  const [answerTranslation, setAnswerTranslation] = useState<GlossaTranslationResult | null>(null);
  const [chunkTranslations, setChunkTranslations] = useState<
    Record<string, GlossaTranslationResult>
  >({});
  const [translatingKey, setTranslatingKey] = useState<string | null>(null);
  const [copiedAnswer, setCopiedAnswer] = useState(false);

  // Execution & Stage Telemetry State
  const [stages, setStages] = useState<Record<StageId, StageTelemetry>>(createInitialRagStages);
  const [download, setDownload] = useState<DownloadBanner | null>(null);
  const [timings, setTimings] = useState<PipelineTimings>({});
  const [isRunning, setIsRunning] = useState(false);
  const [isStreamingLlm, setIsStreamingLlm] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Refs for WASM engines, embedding cache, OCR canvas, and cancellation
  const enginesRef = useRef<RagEngines>(createEmptyRagEngines());
  const vecCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const ocrCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const mountedRef = useRef(true);
  const abortLlmRef = useRef(false);
  const docCounterRef = useRef(1);

  const activeKb = useMemo(
    () => SAMPLE_KNOWLEDGE_BASES.find((item) => item.id === activeKbId) ?? SAMPLE_KNOWLEDGE_BASES[0]!,
    [activeKbId],
  );

  // Pure chunking computed live so the user always sees exact chunk count
  const { chunks, chunkMs } = useMemo(() => {
    const t0 = performance.now();
    const list = chunkDocuments(documents, { chunkSize, overlap: chunkOverlap });
    return { chunks: list, chunkMs: performance.now() - t0 };
  }, [documents, chunkSize, chunkOverlap]);

  const currentSignature = useMemo(
    () => `${chunkSize}:${chunkOverlap}:${chunks.map((c) => `${c.id}:${c.text.length}`).join("|")}`,
    [chunkSize, chunkOverlap, chunks],
  );

  const isIndexFresh = indexedChunks.length === chunks.length && indexSignature === currentSignature;

  const setStage = useCallback((id: StageId, patch: Partial<StageTelemetry>) => {
    setStages((prev) => ({
      ...prev,
      [id]: { ...prev[id], ...patch },
    }));
  }, []);

  const loaderCb = useMemo(
    () => ({
      setStage,
      setDownload,
      isCancelled: () => !mountedRef.current,
    }),
    [setStage],
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortLlmRef.current = true;
      disposeRagEngines(enginesRef.current);
    };
  }, []);

  // Preload a single stage on demand from the StageBar
  const handleWarmStage = useCallback(
    async (stage: StageId) => {
      setErrorBanner(null);
      try {
        if (stage === "ocr") await ensureOcrEngine(enginesRef.current, loaderCb);
        else if (stage === "embed") await ensureBgeEngine(enginesRef.current, loaderCb);
        else if (stage === "rerank") await ensureRerankerEngine(enginesRef.current, loaderCb);
        else if (stage === "llm") await ensureSmolLm2Engine(enginesRef.current, loaderCb);
        else if (stage === "translate") await ensureGlossaEngine(enginesRef.current, loaderCb);
      } catch (err) {
        if (mountedRef.current) {
          setErrorBanner(err instanceof Error ? err.message : String(err));
        }
      }
    },
    [loaderCb],
  );

  // Switch built-in bilingual sample knowledge base
  const applySampleKb = useCallback((kbId: string) => {
    const kb = SAMPLE_KNOWLEDGE_BASES.find((item) => item.id === kbId);
    if (!kb) return;
    setActiveKbId(kb.id);
    setDocuments(kb.documents.map((d) => createRagDocument(d)));
    setQuery(kb.sampleQueries[0]?.query ?? "");
    setReranked([]);
    setPromptInfo(null);
    setAnswerText("");
    setAnswerMeta(null);
    setAnswerTranslation(null);
    setChunkTranslations({});
    setLastOcrPreview(null);
    setErrorBanner(null);
  }, []);

  // Stage 1: Upload .txt / .md files
  const handleUploadTextFiles = useCallback(async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const added: RagDocument[] = [];
    for (const file of Array.from(files)) {
      const raw = await file.text();
      if (!raw.trim()) continue;
      const isMd = /\.md$/i.test(file.name);
      added.push(
        createRagDocument({
          id: `file-${Date.now()}-${docCounterRef.current++}`,
          title: file.name,
          sourceType: isMd ? "markdown" : "text",
          content: raw,
        }),
      );
    }
    if (added.length > 0) {
      setDocuments((prev) => [...added, ...prev]);
      setErrorBanner(null);
    }
  }, []);

  // Stage 1: Add pasted note
  const handleAddNote = useCallback(() => {
    const body = noteBody.trim();
    if (!body) return;
    const title = noteTitle.trim() || `Note #${docCounterRef.current}`;
    const doc = createRagDocument({
      id: `note-${Date.now()}-${docCounterRef.current++}`,
      title,
      sourceType: "paste",
      content: body,
    });
    setDocuments((prev) => [doc, ...prev]);
    setNoteTitle("");
    setNoteBody("");
    setShowNoteForm(false);
    setErrorBanner(null);
  }, [noteBody, noteTitle]);

  // Stage 1: Run PP-OCRv5 WASM on canvas & ingest extracted text as a RAG document
  const runOcrCanvasAndIngest = useCallback(
    async (title: string, width: number, height: number) => {
      const canvas = ocrCanvasRef.current;
      if (!canvas) return;
      const frame = readCanvasRgba(canvas, width, height);
      if (!frame) return;

      setOcrBusy(true);
      setErrorBanner(null);
      try {
        const ocr = await ensureOcrEngine(enginesRef.current, loaderCb);
        if (!mountedRef.current) return;

        setStage("ocr", { status: "running", detail: `Scanning ${width}×${height}...` });
        await new Promise<void>((r) => setTimeout(r, 16));

        const res = runOcrExtraction(ocr, frame.rgba, width, height);
        setTimings((prev) => ({ ...prev, ocrMs: res.latencyMs }));
        setStage("ocr", {
          status: "done",
          latencyMs: res.latencyMs,
          detail: `${res.lines.length} lines · ${(res.avgConfidence * 100).toFixed(0)}% conf`,
        });

        if (!res.text.trim()) {
          setErrorBanner(
            t({
              en: "PP-OCRv5 detected no readable text lines in that image.",
              zh: "PP-OCRv5 未在该图片中检测到可识别文本行。",
            }),
          );
          return;
        }

        const doc = createRagDocument({
          id: `ocr-${Date.now()}-${docCounterRef.current++}`,
          title,
          sourceType: "ocr",
          content: res.text,
          ocrLines: res.lines.length,
          ocrAvgConf: res.avgConfidence,
        });
        setDocuments((prev) => [doc, ...prev]);
        setLastOcrPreview({
          title,
          lines: res.lines.length,
          avgConf: res.avgConfidence,
          latencyMs: res.latencyMs,
        });
      } catch (err) {
        if (mountedRef.current) {
          setErrorBanner(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (mountedRef.current) setOcrBusy(false);
      }
    },
    [loaderCb, setStage, t],
  );

  const handleUploadImageFile = useCallback(
    async (file: File) => {
      const canvas = ocrCanvasRef.current;
      if (!canvas) return;
      const { width, height } = await drawFileToCanvas(file, canvas, { maxDim: 960, minDim: 32 });
      await runOcrCanvasAndIngest(`OCR · ${file.name}`, width, height);
    },
    [runOcrCanvasAndIngest],
  );

  // Synthesize a clean bilingual receipt canvas and run real PP-OCRv5 WASM on it
  const handleSampleReceiptOcr = useCallback(async () => {
    const canvas = ocrCanvasRef.current;
    if (!canvas) return;
    const w = 680;
    const h = 420;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#faf8f3";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#d6d3cb";
    ctx.lineWidth = 2;
    ctx.strokeRect(18, 18, w - 36, h - 36);

    ctx.fillStyle = "#18181b";
    ctx.textBaseline = "top";
    ctx.font = '700 30px -apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
    ctx.fillText("Tensa Coffee Lab 端侧咖啡馆", 42, 40);

    ctx.fillStyle = "#27272a";
    ctx.font = '500 24px -apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
    ctx.fillText("Order ID: TZ-2027-0419", 42, 108);
    ctx.fillText("Pour-over Geisha Coffee  ¥52.00", 42, 168);
    ctx.fillText("Matcha Oat Croissant  ¥28.00", 42, 228);
    ctx.fillText("Total Paid: ¥80.00 (Wi-Fi: TensaEdge2027)", 42, 288);

    ctx.fillStyle = "#52525b";
    ctx.font = '500 20px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText("Receipt Policy: 7-day digital invoice support", 42, 352);

    await runOcrCanvasAndIngest("OCR · Sample Receipt (TZ-2027-0419)", w, h);
    setQuery("What was the total paid and Wi-Fi password on the Tensa Coffee Lab receipt?");
  }, [runOcrCanvasAndIngest]);

  // Global Ctrl+V / Cmd+V screenshot paste -> PP-OCRv5 ingestion
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (ocrBusy) return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            void handleUploadImageFile(file);
            return;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleUploadImageFile, ocrBusy]);

  // Stage 2: Embed all chunks (reusing cached vectors for unchanged chunks)
  const ensureIndexed = useCallback(
    async (targetChunks: readonly DocumentChunk[]): Promise<IndexedChunk[]> => {
      if (targetChunks.length === 0) {
        setIndexedChunks([]);
        setIndexSignature(currentSignature);
        return [];
      }
      if (isIndexFresh) {
        return indexedChunks;
      }

      const bge = await ensureBgeEngine(enginesRef.current, loaderCb);
      if (!mountedRef.current) return [];

      setStage("embed", {
        status: "running",
        detail: `Indexing ${targetChunks.length} chunks...`,
      });
      await new Promise<void>((r) => setTimeout(r, 10));

      const cache = vecCacheRef.current;
      const t0 = performance.now();
      const nextIndexed: IndexedChunk[] = [];
      let newlyEmbedded = 0;

      for (const chunk of targetChunks) {
        let vec = cache.get(chunk.text);
        if (!vec) {
          vec = bge.embed(chunk.text, 256);
          cache.set(chunk.text, vec);
          newlyEmbedded++;
        }
        nextIndexed.push({ chunk, vector: vec });
      }
      const embedIndexMs = performance.now() - t0;

      setIndexedChunks(nextIndexed);
      setIndexSignature(currentSignature);
      setTimings((prev) => ({ ...prev, chunkMs, embedIndexMs }));
      setStage("embed", {
        status: "ready",
        latencyMs: embedIndexMs,
        detail: `${nextIndexed.length} vecs (${newlyEmbedded} new)`,
      });
      return nextIndexed;
    },
    [chunkMs, currentSignature, indexedChunks, isIndexFresh, loaderCb, setStage],
  );

  // Full Pipeline Execution (Stage 2 Recall -> Stage 3 Rerank -> Optional Stage 4 SmolLM2 Streaming)
  const handleRunQuery = useCallback(
    async (overrideQuery?: string, overrideMode?: RagMode) => {
      const q = (overrideQuery ?? query).trim();
      const mode = overrideMode ?? ragMode;
      if (!q || isRunning || chunks.length === 0) return;

      if (overrideQuery !== undefined) setQuery(overrideQuery);
      setErrorBanner(null);
      setIsRunning(true);
      setAnswerText("");
      setAnswerMeta(null);
      setAnswerTranslation(null);
      setChunkTranslations({});
      abortLlmRef.current = false;

      try {
        // Stage 2: Ensure corpus vectors & embed query
        const corpus = await ensureIndexed(chunks);
        if (!mountedRef.current || corpus.length === 0) return;

        const bge = await ensureBgeEngine(enginesRef.current, loaderCb);
        if (!mountedRef.current) return;

        setStage("embed", { status: "running", detail: "Embedding query..." });
        await new Promise<void>((r) => setTimeout(r, 8));

        const tQ0 = performance.now();
        const queryVec = bge.embed(q, 128);
        const queryEmbedMs = performance.now() - tQ0;

        const tS0 = performance.now();
        const candidates = rankByCosine(queryVec, corpus, recallTopK);
        const denseSearchMs = performance.now() - tS0;

        setStage("embed", {
          status: "done",
          latencyMs: queryEmbedMs + denseSearchMs,
          detail: `Top-${candidates.length} · ${(candidates[0]?.denseScore ?? 0).toFixed(3)} cos`,
        });

        // Stage 3: Cross-Encoder Precision Reranking (MiniLM-L6-v2)
        let rerankMs: number | null = null;
        let finalRanked: RerankedChunk[];

        if (rerankEnabled && candidates.length > 0) {
          const reranker = await ensureRerankerEngine(enginesRef.current, loaderCb);
          if (!mountedRef.current) return;

          setStage("rerank", {
            status: "running",
            detail: `Scoring ${candidates.length} pairs...`,
          });
          await new Promise<void>((r) => setTimeout(r, 8));

          const sanitizedDocs = candidates
            .map((c) => c.chunk.text.replace(/\r?\n/g, " "))
            .join("\n");
          const tR0 = performance.now();
          const logits = reranker.rerank(q, sanitizedDocs, 256);
          rerankMs = performance.now() - tR0;

          finalRanked = fuseRerankResults(candidates, logits);
          const topProb = finalRanked[0]?.rerankProb ?? 0;
          setStage("rerank", {
            status: "done",
            latencyMs: rerankMs,
            detail: `Top ${(topProb * 100).toFixed(1)}% · ${candidates.length} pairs`,
          });
        } else {
          finalRanked = fuseRerankResults(candidates, null);
          setStage("rerank", {
            status: "standby",
            latencyMs: null,
            detail: "Bypassed",
          });
        }

        setReranked(finalRanked);

        const builtPrompt = buildGroundedPrompt(q, finalRanked, {
          maxChunks: contextTopN,
          maxContextChars: 1450,
        });
        setPromptInfo(builtPrompt);

        setTimings((prev) => ({
          ...prev,
          queryEmbedMs,
          denseSearchMs,
          rerankMs,
          llmPrefillMs: null,
          llmDecodeMs: null,
          llmTokens: null,
          translateMs: null,
        }));

        // Stage 4: Grounded Local Answer via SmolLM2-135M-Instruct (when Full RAG mode is active)
        if (mode === "full-rag") {
          const smol = await ensureSmolLm2Engine(enginesRef.current, loaderCb);
          if (!mountedRef.current) return;

          setIsStreamingLlm(true);
          setStage("llm", { status: "running", detail: "Prefilling context..." });

          const streamRes = await streamGroundedAnswer(smol, {
            systemPrompt: builtPrompt.systemPrompt,
            userPrompt: builtPrompt.userPrompt,
            maxNewTokens: maxGenTokens,
            temperature: 0.25,
            topK: 32,
            topP: 0.9,
            shouldAbort: () => abortLlmRef.current || !mountedRef.current,
            onToken: (state) => {
              if (!mountedRef.current) return;
              setAnswerText(state.text);
              setAnswerMeta({
                tokens: state.tokens,
                prefillMs: state.prefillMs,
                tps: state.tokensPerSec,
                stopReason: "streaming",
              });
              setStage("llm", {
                status: "running",
                latencyMs: state.prefillMs + state.decodeMs,
                detail: `${state.tokensPerSec.toFixed(1)} tok/s · ${state.tokens} tok`,
              });
            },
          });

          if (!mountedRef.current) return;
          setIsStreamingLlm(false);
          setAnswerText(streamRes.text);
          setAnswerMeta({
            tokens: streamRes.tokens,
            prefillMs: streamRes.prefillMs,
            tps: streamRes.tokensPerSec,
            stopReason: streamRes.stopReason,
          });
          setTimings((prev) => ({
            ...prev,
            llmPrefillMs: streamRes.prefillMs,
            llmDecodeMs: streamRes.decodeMs,
            llmTokens: streamRes.tokens,
          }));
          setStage("llm", {
            status: "done",
            latencyMs: streamRes.prefillMs + streamRes.decodeMs,
            detail: `${streamRes.tokensPerSec.toFixed(1)} tok/s · ${streamRes.tokens} tok`,
          });
        }
      } catch (err) {
        if (mountedRef.current) {
          setErrorBanner(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (mountedRef.current) {
          setIsStreamingLlm(false);
          setIsRunning(false);
        }
      }
    },
    [
      chunks,
      contextTopN,
      ensureIndexed,
      isRunning,
      loaderCb,
      maxGenTokens,
      query,
      ragMode,
      recallTopK,
      rerankEnabled,
      setStage,
    ],
  );

  // Stage 5: Optional 1-click Glossa V5 EN->ZH translation for Answer or Chunk
  const handleTranslateText = useCallback(
    async (key: "answer" | string, text: string) => {
      if (!text.trim() || translatingKey !== null) return;
      setTranslatingKey(key);
      setErrorBanner(null);
      try {
        const glossa = await ensureGlossaEngine(enginesRef.current, loaderCb);
        if (!mountedRef.current) return;

        setStage("translate", { status: "running", detail: "Translating EN→ZH..." });
        await new Promise<void>((r) => setTimeout(r, 12));

        const res = runGlossaTranslation(glossa, text);
        if (!mountedRef.current) return;

        if (key === "answer") {
          setAnswerTranslation(res);
        } else {
          setChunkTranslations((prev) => ({ ...prev, [key]: res }));
        }
        setTimings((prev) => ({ ...prev, translateMs: res.latencyMs }));
        setStage("translate", {
          status: "done",
          latencyMs: res.latencyMs,
          detail: `${res.lockedTerms.length} terms locked`,
        });
      } catch (err) {
        if (mountedRef.current) {
          setErrorBanner(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (mountedRef.current) setTranslatingKey(null);
      }
    },
    [loaderCb, setStage, translatingKey],
  );

  const handleCopyAnswer = useCallback(async () => {
    if (!answerText) return;
    try {
      await navigator.clipboard.writeText(answerText);
      setCopiedAnswer(true);
      setTimeout(() => setCopiedAnswer(false), 1400);
    } catch {
      // ignore clipboard restrictions
    }
  }, [answerText]);

  const summary = useMemo(
    () =>
      timings.queryEmbedMs !== undefined
        ? formatPipelineSummary(timings, {
            docCount: documents.length,
            chunkCount: chunks.length,
            recalled: reranked.length,
          })
        : null,
    [chunks.length, documents.length, reranked.length, timings],
  );

  const usedChunkIds = useMemo(
    () => new Set(promptInfo?.usedChunks.map((item) => item.chunk.id) ?? []),
    [promptInfo],
  );

  return (
    <div className="space-y-5">
      <canvas ref={ocrCanvasRef} className="hidden" />

      {/* Top Hero Header & Mode Selector */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-accent/12 text-accent">
              <FileSearch className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-semibold text-ink">
                  {t({
                    en: "Offline Document RAG Assistant · 5 Pure-Rust WASM Models",
                    zh: "端侧全离线文档 RAG 助手 · 5 个纯 Rust WASM 模型联动",
                  })}
                </h2>
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-brand/12 px-2 py-0.5 text-[11px] font-semibold text-emerald-brand">
                  <ShieldCheck className="h-3 w-3" />
                  {t({ en: "100% Local · Zero Cloud", zh: "100% 本地 · 零云端请求" })}
                </span>
              </div>
              <p className="mt-1 text-xs text-ink-muted">
                {t({
                  en: "Ingest images (PP-OCRv5), Markdown or notes → embed with BGE-small-zh → precision rerank with MiniLM-L6 → stream grounded citations with SmolLM2-135M → optional Glossa EN→ZH translation.",
                  zh: "支持图片截图（PP-OCRv5）、Markdown 与笔记入库 → BGE-small-zh 向量召回 → MiniLM-L6 交叉编码精排 → SmolLM2-135M 流式有据问答 → Glossa 一键英译中。",
                })}
              </p>
            </div>
          </div>

          {/* Mode Switcher: Fast Search-Only vs Full Grounded RAG */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-xl border border-hairline bg-surface-soft p-1 text-xs">
              <button
                type="button"
                onClick={() => setRagMode("search-only")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                  ragMode === "search-only"
                    ? "bg-emerald-brand text-white shadow-xs"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                <Zap className="h-3.5 w-3.5" />
                {t({
                  en: "Retrieve & Rerank (<50 ms)",
                  zh: "极速检索精排 (<50 ms)",
                })}
              </button>
              <button
                type="button"
                onClick={() => setRagMode("full-rag")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                  ragMode === "full-rag"
                    ? "bg-accent text-white shadow-xs"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                {t({
                  en: "Full RAG + SmolLM2 (69 MiB)",
                  zh: "完整问答 + SmolLM2 (69 MiB)",
                })}
              </button>
            </div>

            <button
              type="button"
              onClick={() => setShowSettings((v) => !v)}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition ${
                showSettings
                  ? "border-accent bg-accent/10 text-accent"
                  : "border-hairline bg-surface-soft text-ink-muted hover:text-ink"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {t({ en: "Pipeline Settings", zh: "流水线参数" })}
            </button>
          </div>
        </div>

        {/* Collapsible Chunker & Retrieval Settings */}
        {showSettings && (
          <div className="mt-4 grid grid-cols-1 gap-4 rounded-xl border border-hairline bg-surface-soft/50 p-4 sm:grid-cols-2 lg:grid-cols-5">
            <label className="block space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="text-ink-muted">{t({ en: "Chunk Size", zh: "切片大小" })}</span>
                <span className="font-mono text-ink">{chunkSize} chars</span>
              </div>
              <input
                type="range"
                min={160}
                max={640}
                step={20}
                value={chunkSize}
                onChange={(e) => setChunkSize(Number(e.target.value))}
                className="w-full accent-accent"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="text-ink-muted">{t({ en: "Chunk Overlap", zh: "切片重叠" })}</span>
                <span className="font-mono text-ink">{chunkOverlap} chars</span>
              </div>
              <input
                type="range"
                min={0}
                max={140}
                step={10}
                value={chunkOverlap}
                onChange={(e) => setChunkOverlap(Number(e.target.value))}
                className="w-full accent-accent"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="text-ink-muted">{t({ en: "Dense Top-K", zh: "召回 Top-K" })}</span>
                <span className="font-mono text-ink">{recallTopK}</span>
              </div>
              <input
                type="range"
                min={2}
                max={12}
                step={1}
                value={recallTopK}
                onChange={(e) => setRecallTopK(Number(e.target.value))}
                className="w-full accent-accent"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="text-ink-muted">{t({ en: "LLM Context Top-N", zh: "问答引用段数" })}</span>
                <span className="font-mono text-ink">{contextTopN}</span>
              </div>
              <input
                type="range"
                min={1}
                max={5}
                step={1}
                value={contextTopN}
                onChange={(e) => setContextTopN(Number(e.target.value))}
                className="w-full accent-accent"
              />
            </label>

            <div className="flex flex-col justify-between gap-2">
              <label className="flex cursor-pointer items-center justify-between text-xs text-ink">
                <span>{t({ en: "MiniLM Cross-Encoder", zh: "启用 MiniLM 精排" })}</span>
                <input
                  type="checkbox"
                  checked={rerankEnabled}
                  onChange={(e) => setRerankEnabled(e.target.checked)}
                  className="h-4 w-4 accent-accent"
                />
              </label>
              <label className="flex items-center justify-between text-xs text-ink-muted">
                <span>{t({ en: "Max LLM Tokens", zh: "最大生成词元" })}</span>
                <select
                  value={maxGenTokens}
                  onChange={(e) => setMaxGenTokens(Number(e.target.value))}
                  className="rounded border border-hairline bg-surface px-1.5 py-0.5 font-mono text-xs text-ink outline-none"
                >
                  <option value={96}>96</option>
                  <option value={144}>144</option>
                  <option value={224}>224</option>
                </select>
              </label>
            </div>
          </div>
        )}
      </div>

      {/* 5-Stage Pipeline Visualizer */}
      <StageBar
        stages={stages}
        ragMode={ragMode}
        rerankEnabled={rerankEnabled}
        summaryLine={summary?.summaryLine ?? null}
        download={download}
        onWarmStage={(stage) => void handleWarmStage(stage)}
      />

      {errorBanner && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-500">
          {errorBanner}
        </div>
      )}

      {/* Main Two-Column RAG Workbench */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* LEFT COLUMN (5 cols): Stage 1 Document Ingestion & Local Vector Index */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-hairline bg-surface p-5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Database className="h-4 w-4 text-accent" />
                <h3 className="text-sm font-semibold text-ink">
                  {t({ en: "Stage 1 · Local Knowledge Base", zh: "阶段 1 · 本地文档知识库" })}
                </h3>
              </div>
              <span className="rounded-md bg-surface-soft px-2 py-0.5 font-mono text-[11px] text-ink-muted">
                {documents.length} {t({ en: "docs", zh: "篇" })} · {chunks.length}{" "}
                {t({ en: "chunks", zh: "切片" })}
              </span>
            </div>

            {/* Built-in Bilingual Sample Knowledge Bases */}
            <div className="mt-3">
              <div className="mb-1.5 text-[11px] font-medium text-ink-muted">
                {t({ en: "1-Click Bilingual Sample Knowledge Bases", zh: "一键切换内置双语示例知识库" })}
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {SAMPLE_KNOWLEDGE_BASES.map((kb) => (
                  <button
                    key={kb.id}
                    type="button"
                    onClick={() => applySampleKb(kb.id)}
                    className={`cursor-pointer rounded-xl border p-2.5 text-left transition ${
                      activeKbId === kb.id
                        ? "border-accent bg-accent/8"
                        : "border-hairline bg-surface-soft/50 hover:border-accent/40"
                    }`}
                  >
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                      <BookOpen className="h-3.5 w-3.5 shrink-0 text-accent" />
                      <span className="truncate">{t(kb.title)}</span>
                    </div>
                    <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-ink-muted">
                      {t(kb.description)}
                    </p>
                  </button>
                ))}
              </div>
            </div>

            {/* Ingestion Action Buttons: Upload .md/.txt, Upload Image OCR, Sample Receipt OCR, Paste Note */}
            <div className="mt-3.5 flex flex-wrap gap-2">
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50">
                <FileUp className="h-3.5 w-3.5 text-accent" />
                {t({ en: "Upload .txt / .md", zh: "上传 .txt / .md" })}
                <input
                  type="file"
                  accept=".txt,.md,.markdown,text/plain,text/markdown"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    void handleUploadTextFiles(e.target.files);
                    e.target.value = "";
                  }}
                />
              </label>

              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50">
                {ocrBusy ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />
                ) : (
                  <FileImage className="h-3.5 w-3.5 text-accent" />
                )}
                {t({ en: "Image OCR", zh: "图片 OCR 入库" })}
                <input
                  type="file"
                  accept="image/*"
                  disabled={ocrBusy}
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void handleUploadImageFile(f);
                    e.target.value = "";
                  }}
                />
              </label>

              <button
                type="button"
                disabled={ocrBusy}
                onClick={() => void handleSampleReceiptOcr()}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-accent/35 bg-accent/8 px-3 py-1.5 text-xs font-medium text-accent transition hover:bg-accent/15 disabled:opacity-50"
              >
                <ScanText className="h-3.5 w-3.5" />
                {t({ en: "Sample Receipt OCR", zh: "测试小票 OCR" })}
              </button>

              <button
                type="button"
                onClick={() => setShowNoteForm((v) => !v)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50"
              >
                <Plus className="h-3.5 w-3.5 text-emerald-brand" />
                {t({ en: "Paste Note", zh: "粘贴笔记" })}
              </button>
            </div>

            <div className="mt-2 flex items-center gap-1.5 text-[11px] text-ink-faint">
              <Clipboard className="h-3 w-3 shrink-0" />
              {t({
                en: "Tip: Press Ctrl/⌘+V anywhere to OCR a clipboard screenshot with PP-OCRv5.",
                zh: "提示：在页面任意处按 Ctrl/⌘+V 可直接粘贴截图，自动调用 PP-OCRv5 提取文本入库。",
              })}
            </div>

            {lastOcrPreview && (
              <div className="mt-2.5 flex items-center justify-between rounded-xl border border-emerald-brand/35 bg-emerald-brand/8 px-3 py-2 text-[11px]">
                <span className="truncate font-medium text-emerald-brand">
                  ✓ {lastOcrPreview.title}
                </span>
                <span className="shrink-0 font-mono text-ink-muted">
                  {lastOcrPreview.lines} lines · {(lastOcrPreview.avgConf * 100).toFixed(0)}% ·{" "}
                  {lastOcrPreview.latencyMs.toFixed(0)} ms
                </span>
              </div>
            )}

            {/* Quick Paste Note Form */}
            {showNoteForm && (
              <div className="mt-3 space-y-2 rounded-xl border border-hairline bg-surface-soft/60 p-3">
                <input
                  type="text"
                  value={noteTitle}
                  onChange={(e) => setNoteTitle(e.target.value)}
                  placeholder={t({ en: "Document title (e.g. Meeting Notes.md)", zh: "文档标题（如 会议纪要.md）" })}
                  className="w-full rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-xs text-ink outline-none focus:border-accent"
                />
                <textarea
                  rows={4}
                  value={noteBody}
                  onChange={(e) => setNoteBody(e.target.value)}
                  placeholder={t({
                    en: "Paste Markdown, notes, or technical specs to index locally...",
                    zh: "粘贴 Markdown、技术笔记或任意文本，自动切片并建立本地向量索引...",
                  })}
                  className="w-full rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-xs text-ink outline-none focus:border-accent"
                />
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setShowNoteForm(false)}
                    className="rounded-lg border border-hairline px-2.5 py-1 text-xs text-ink-muted hover:text-ink"
                  >
                    {t({ en: "Cancel", zh: "取消" })}
                  </button>
                  <button
                    type="button"
                    disabled={!noteBody.trim()}
                    onClick={handleAddNote}
                    className="rounded-lg bg-accent px-3 py-1 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
                  >
                    {t({ en: "Add to Index", zh: "加入知识库" })}
                  </button>
                </div>
              </div>
            )}

            {/* Document List */}
            <div className="mt-4 max-h-[360px] space-y-2 overflow-y-auto pr-1">
              {documents.length === 0 ? (
                <p className="rounded-xl border border-dashed border-hairline py-8 text-center text-xs text-ink-faint">
                  {t({
                    en: "No documents loaded. Pick a sample knowledge base, upload .md/.txt, or OCR an image.",
                    zh: "当前知识库为空。请选择上方示例知识库、上传文件或粘贴图片截图。",
                  })}
                </p>
              ) : (
                documents.map((doc) => {
                  const docChunkCount = chunks.filter((c) => c.docId === doc.id).length;
                  return (
                    <div
                      key={doc.id}
                      className="rounded-xl border border-hairline bg-surface-soft/45 p-3"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5">
                            <FileText className="h-3.5 w-3.5 shrink-0 text-accent" />
                            <span className="truncate text-xs font-semibold text-ink">
                              {doc.title}
                            </span>
                          </div>
                          <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-ink-faint">
                            <span className="rounded bg-surface px-1.5 py-0.5 uppercase">
                              {doc.sourceType}
                            </span>
                            <span>{docChunkCount} chunks</span>
                            <span>·</span>
                            <span>{doc.charCount} chars</span>
                            {doc.ocrLines !== undefined && (
                              <>
                                <span>·</span>
                                <span className="text-emerald-brand">
                                  OCR {doc.ocrLines} lines
                                </span>
                              </>
                            )}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            setDocuments((prev) => prev.filter((item) => item.id !== doc.id))
                          }
                          className="shrink-0 cursor-pointer rounded p-1 text-ink-faint transition hover:bg-surface hover:text-red-400"
                          title={t({ en: "Remove document", zh: "移除文档" })}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <p className="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-ink-muted">
                        {doc.content}
                      </p>
                    </div>
                  );
                })
              )}
            </div>

            {/* Vector Index Freshness Bar */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-3">
              <div className="flex items-center gap-2 text-xs">
                <Layers className="h-3.5 w-3.5 text-emerald-brand" />
                {isIndexFresh && indexedChunks.length > 0 ? (
                  <span className="text-emerald-brand">
                    {t({
                      en: `Indexed ${indexedChunks.length} vectors (512-d BGE)`,
                      zh: `已索引 ${indexedChunks.length} 条 512 维向量`,
                    })}
                  </span>
                ) : (
                  <span className="text-ink-muted">
                    {t({
                      en: `${chunks.length} chunks ready (auto-indexes on search)`,
                      zh: `${chunks.length} 条切片待索引（提问时自动构建）`,
                    })}
                  </span>
                )}
              </div>
              <button
                type="button"
                disabled={isRunning || chunks.length === 0 || isIndexFresh}
                onClick={() => void ensureIndexed(chunks)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-45"
              >
                <Database className="h-3 w-3 text-accent" />
                {isIndexFresh
                  ? t({ en: "Up to Date", zh: "已同步" })
                  : t({ en: "Build Vector Index", zh: "立即构建索引" })}
              </button>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN (7 cols): Stage 2–5 Query, Grounded Answer & Evidence Inspector */}
        <div className="space-y-4 lg:col-span-7">
          {/* Query Input Card */}
          <div className="rounded-2xl border border-hairline bg-surface p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {ragMode === "full-rag"
                  ? t({
                      en: "Ask Your Offline Knowledge Base (Retrieve → Rerank → SmolLM2 Stream)",
                      zh: "向本地知识库提问（向量召回 → 交叉精排 → SmolLM2 流式问答）",
                    })
                  : t({
                      en: "Instant Semantic Search & Cross-Encoder Rerank (Zero LLM Download)",
                      zh: "极速语义检索与交叉编码精排（无需下载大模型）",
                    })}
              </span>
              <span className="font-mono text-[11px] text-ink-faint">
                Top-{recallTopK} {rerankEnabled ? "→ MiniLM Rerank" : "Dense Only"}
              </span>
            </div>

            <form
              className="mt-3 flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                void handleRunQuery();
              }}
            >
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={t({
                  en: "Ask a question in English or Chinese about your local documents...",
                  zh: "用中文或英文针对本地文档库提问...",
                })}
                className="flex-1 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2.5 text-sm text-ink outline-none focus:border-accent"
              />
              {!isStreamingLlm ? (
                <button
                  type="submit"
                  disabled={isRunning || !query.trim() || chunks.length === 0}
                  className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-medium text-white transition hover:bg-accent-hover disabled:opacity-50"
                >
                  {isRunning ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : ragMode === "full-rag" ? (
                    <Sparkles className="h-4 w-4" />
                  ) : (
                    <Search className="h-4 w-4" />
                  )}
                  {ragMode === "full-rag"
                    ? t({ en: "Ask RAG", zh: "检索并回答" })
                    : t({ en: "Search & Rerank", zh: "检索精排" })}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => {
                    abortLlmRef.current = true;
                  }}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-red-500/90 px-4 py-2.5 text-sm font-medium text-white transition hover:opacity-90"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  {t({ en: "Abort", zh: "停止生成" })}
                </button>
              )}
            </form>

            {/* Sample Queries for Active KB */}
            <div className="mt-3 flex flex-wrap gap-1.5">
              {activeKb.sampleQueries.map((sq) => (
                <button
                  key={sq.query}
                  type="button"
                  disabled={isRunning}
                  onClick={() => void handleRunQuery(sq.query)}
                  className="cursor-pointer rounded-lg border border-hairline bg-surface-soft/75 px-2.5 py-1 text-xs text-ink-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-50"
                >
                  {t(sq.label)}
                </button>
              ))}
            </div>
          </div>

          {/* Stage 4 + 5: Grounded Streaming Answer Panel */}
          {(ragMode === "full-rag" || answerText) && (
            <div className="rounded-2xl border border-hairline bg-surface p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-accent" />
                  <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                    {t({
                      en: "Stage 4 · Grounded Answer (SmolLM2-135M-Instruct)",
                      zh: "阶段 4 · 本地有据回答（SmolLM2-135M-Instruct）",
                    })}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {answerMeta && (
                    <span className="rounded-md bg-emerald-brand/12 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-brand">
                      {answerMeta.tps.toFixed(1)} tok/s · {answerMeta.tokens} tok · prefill{" "}
                      {answerMeta.prefillMs.toFixed(0)} ms
                    </span>
                  )}
                  {answerText && !isStreamingLlm && (
                    <>
                      <button
                        type="button"
                        disabled={translatingKey !== null}
                        onClick={() => void handleTranslateText("answer", answerText)}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-emerald-brand/40 bg-emerald-brand/10 px-2.5 py-1 text-xs font-medium text-emerald-brand transition hover:bg-emerald-brand/20 disabled:opacity-50"
                      >
                        {translatingKey === "answer" ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <BookOpenText className="h-3 w-3" />
                        )}
                        {t({ en: "Translate -> 中文 (Glossa)", zh: "Glossa 英译中" })}
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleCopyAnswer()}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-hairline bg-surface-soft px-2 py-1 text-xs text-ink-muted hover:text-ink"
                      >
                        {copiedAnswer ? (
                          <Check className="h-3 w-3 text-emerald-brand" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        {copiedAnswer ? t({ en: "Copied", zh: "已复制" }) : t({ en: "Copy", zh: "复制" })}
                      </button>
                    </>
                  )}
                </div>
              </div>

              <div className="mt-3 min-h-[96px] rounded-xl border border-hairline bg-surface-soft/45 p-4 text-sm leading-relaxed text-ink">
                {answerText ? (
                  <div className="whitespace-pre-wrap">
                    {answerText}
                    {isStreamingLlm && (
                      <span className="ml-0.5 inline-block h-4 w-2 animate-pulse bg-accent align-middle" />
                    )}
                  </div>
                ) : isStreamingLlm ? (
                  <span className="inline-flex items-center gap-2 text-xs text-ink-muted">
                    <Loader2 className="h-4 w-4 animate-spin text-accent" />
                    {t({
                      en: "Prefilling grounded context in SmolLM2-135M WASM...",
                      zh: "正在 SmolLM2-135M WASM 中预填充上下文并流式生成...",
                    })}
                  </span>
                ) : (
                  <span className="text-xs text-ink-faint">
                    {t({
                      en: "Click Ask RAG to retrieve, rerank, and stream a citation-grounded answer locally.",
                      zh: "点击「检索并回答」，在本地完成向量召回、精排与带引用的流式生成。",
                    })}
                  </span>
                )}
              </div>

              {/* Stage 5: Optional Glossa V5 EN->ZH Translation Box */}
              {answerTranslation && (
                <div className="mt-3 rounded-xl border border-emerald-brand/35 bg-emerald-brand/6 p-3.5">
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-brand">
                      <BookOpenText className="h-3.5 w-3.5" />
                      {t({
                        en: "Stage 5 · Glossa V5 Offline EN→ZH Translation",
                        zh: "阶段 5 · Glossa V5 本地英译中译文",
                      })}
                    </span>
                    <span className="font-mono text-ink-faint">
                      {answerTranslation.latencyMs.toFixed(0)} ms ·{" "}
                      {answerTranslation.lockedTerms.length} Pass-1 terms
                    </span>
                  </div>
                  <p className="whitespace-pre-wrap text-sm leading-relaxed text-ink">
                    {answerTranslation.translated}
                  </p>
                  {answerTranslation.lockedTerms.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {answerTranslation.lockedTerms.slice(0, 8).map((term) => (
                        <span
                          key={`${term.origin}:${term.source}`}
                          className="rounded-full border border-emerald-brand/30 bg-surface px-2 py-0.5 font-mono text-[10px] text-emerald-brand"
                        >
                          {term.source} → {term.target}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Collapsible Grounded Prompt Inspector */}
              {promptInfo && (
                <div className="mt-3">
                  <button
                    type="button"
                    onClick={() => setShowPromptInspector((v) => !v)}
                    className="inline-flex cursor-pointer items-center gap-1 text-[11px] font-medium text-ink-faint hover:text-ink"
                  >
                    {showPromptInspector ? (
                      <ChevronUp className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" />
                    )}
                    {t({
                      en: `Inspect Grounded Prompt (${promptInfo.usedChunks.length} citations · ${promptInfo.contextChars} chars)`,
                      zh: `查看注入大模型的受控提示词（${promptInfo.usedChunks.length} 段引用 · ${promptInfo.contextChars} 字符）`,
                    })}
                  </button>
                  {showPromptInspector && (
                    <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap rounded-xl border border-hairline bg-surface-soft/70 p-3 font-mono text-[11px] leading-relaxed text-ink-muted">
                      {`[SYSTEM]\n${promptInfo.systemPrompt}\n\n[USER]\n${promptInfo.userPrompt}`}
                    </pre>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Stage 2 & 3: Retrieved & Reranked Evidence Chunk Inspector */}
          <div className="rounded-2xl border border-hairline bg-surface p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
                {t({
                  en: "Stage 2 & 3 · Retrieved & Reranked Evidence Chunks",
                  zh: "阶段 2 & 3 · 召回与交叉编码精排证据片段",
                })}
              </span>
              {ragMode === "search-only" && reranked.length > 0 && (
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={() => {
                    setRagMode("full-rag");
                    void handleRunQuery(query, "full-rag");
                  }}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-accent/40 bg-accent/10 px-2.5 py-1 text-xs font-medium text-accent hover:bg-accent/20"
                >
                  <Sparkles className="h-3 w-3" />
                  {t({
                    en: "Generate Grounded Answer with SmolLM2",
                    zh: "使用 SmolLM2 基于以上证据生成回答",
                  })}
                </button>
              )}
            </div>

            {reranked.length === 0 ? (
              <div className="rounded-xl border border-dashed border-hairline py-10 text-center text-xs text-ink-faint">
                {t({
                  en: "Run a query above to inspect Stage 2 BGE-small-zh cosine recall and Stage 3 MiniLM-L6 cross-encoder rank deltas.",
                  zh: "在上方输入问题或点击示例提问，实时查看 BGE-small-zh 向量召回与 MiniLM-L6 交叉编码重排排名变化。",
                })}
              </div>
            ) : (
              <div className="space-y-3">
                {reranked.map((item) => {
                  const densePct = Math.max(0, Math.min(100, item.denseScore * 100));
                  const rerankPct =
                    item.rerankProb !== null
                      ? Math.max(0, Math.min(100, item.rerankProb * 100))
                      : null;
                  const inContext = usedChunkIds.has(item.chunk.id);
                  const chunkTrans = chunkTranslations[item.chunk.id];

                  return (
                    <div
                      key={item.chunk.id}
                      className={`rounded-xl border p-3.5 transition ${
                        item.finalRank === 1
                          ? "border-emerald-brand/45 bg-emerald-brand/5"
                          : "border-hairline bg-surface-soft/40"
                      }`}
                    >
                      {/* Top Metadata Row: Final Rank, Delta Badge, Doc Title, Context Tag, Glossa Button */}
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`inline-flex h-6 min-w-7 items-center justify-center rounded-md px-1.5 font-mono text-xs font-bold ${
                              item.finalRank === 1
                                ? "bg-emerald-brand/20 text-emerald-brand"
                                : "bg-surface text-ink-muted"
                            }`}
                          >
                            #{item.finalRank}
                          </span>

                          {/* Before/After Rank Delta */}
                          {item.rerankProb !== null && (
                            <span
                              className={`inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 font-mono text-[11px] font-medium ${
                                item.rankDelta > 0
                                  ? "bg-emerald-brand/15 text-emerald-brand"
                                  : item.rankDelta < 0
                                    ? "bg-amber-500/15 text-amber-500"
                                    : "bg-surface text-ink-faint"
                              }`}
                              title={`Dense recall #${item.denseRank} → Cross-encoder #${item.finalRank}`}
                            >
                              {item.rankDelta > 0 ? (
                                <>
                                  <ArrowUp className="h-3 w-3" />+{item.rankDelta}
                                </>
                              ) : item.rankDelta < 0 ? (
                                <>
                                  <ArrowDown className="h-3 w-3" />
                                  {item.rankDelta}
                                </>
                              ) : (
                                <>
                                  <Minus className="h-3 w-3" />0
                                </>
                              )}
                            </span>
                          )}

                          <span className="font-mono text-[11px] text-ink-faint">
                            BGE #{item.denseRank}
                          </span>

                          <span className="truncate text-xs font-semibold text-ink">
                            {item.chunk.docTitle}
                          </span>

                          <span className="font-mono text-[10px] text-ink-faint">
                            c{item.chunk.chunkIndex + 1}
                          </span>

                          {inContext && (
                            <span className="rounded-full bg-accent/15 px-2 py-0.5 text-[10px] font-semibold text-accent">
                              {t({ en: "In LLM Context", zh: "已注入上下文" })}
                            </span>
                          )}
                        </div>

                        <button
                          type="button"
                          disabled={translatingKey !== null}
                          onClick={() => void handleTranslateText(item.chunk.id, item.chunk.text)}
                          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-hairline bg-surface px-2 py-0.5 text-[11px] text-ink-muted transition hover:border-emerald-brand/50 hover:text-emerald-brand disabled:opacity-45"
                        >
                          {translatingKey === item.chunk.id ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <BookOpenText className="h-3 w-3" />
                          )}
                          {t({ en: "EN→ZH", zh: "英译中" })}
                        </button>
                      </div>

                      {/* Chunk Excerpt Text */}
                      <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-ink">
                        {item.chunk.text}
                      </p>

                      {/* Optional Glossa Translation for this Chunk */}
                      {chunkTrans && (
                        <div className="mt-2 rounded-lg border border-emerald-brand/30 bg-emerald-brand/6 px-3 py-2 text-xs text-ink">
                          <div className="mb-0.5 flex items-center justify-between font-mono text-[10px] text-emerald-brand">
                            <span>Glossa V5 EN→ZH</span>
                            <span>{chunkTrans.latencyMs.toFixed(0)} ms</span>
                          </div>
                          {chunkTrans.translated}
                        </div>
                      )}

                      {/* Dual Score Bars: Stage 2 Dense Cosine + Stage 3 Cross-Encoder Relevance */}
                      <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
                        <div>
                          <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-ink-faint">
                            <span>BGE Cosine</span>
                            <span className="text-ink-muted">{item.denseScore.toFixed(4)}</span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface">
                            <div
                              className="h-full bg-metal-brand transition-all duration-300"
                              style={{ width: `${Math.max(2, densePct)}%` }}
                            />
                          </div>
                        </div>

                        {rerankPct !== null && item.rerankLogit !== null && (
                          <div>
                            <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-ink-faint">
                              <span>
                                MiniLM Rerank (logit {item.rerankLogit >= 0 ? "+" : ""}
                                {item.rerankLogit.toFixed(2)})
                              </span>
                              <span
                                className={`font-semibold ${
                                  rerankPct >= 50 ? "text-emerald-brand" : "text-ink-muted"
                                }`}
                              >
                                {rerankPct.toFixed(1)}%
                              </span>
                            </div>
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface">
                              <div
                                className={`h-full transition-all duration-300 ${
                                  rerankPct >= 50 ? "bg-emerald-brand" : "bg-accent/70"
                                }`}
                                style={{ width: `${Math.max(2, rerankPct)}%` }}
                              />
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Bottom Live Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <TelemetryChip
          label={t({ en: "Indexed Chunks", zh: "向量切片数" })}
          value={indexedChunks.length > 0 ? `${indexedChunks.length} × 512d` : `${chunks.length} ready`}
        />
        <TelemetryChip
          label={t({ en: "Dense Recall", zh: "向量召回耗时" })}
          value={
            timings.queryEmbedMs != null
              ? `${((timings.queryEmbedMs ?? 0) + (timings.denseSearchMs ?? 0)).toFixed(1)} ms`
              : "—"
          }
          accent="metal"
        />
        <TelemetryChip
          label={t({ en: "Cross-Encoder", zh: "交叉精排耗时" })}
          value={timings.rerankMs != null ? `${timings.rerankMs.toFixed(1)} ms` : "—"}
          accent="accent"
        />
        <TelemetryChip
          label={t({ en: "SmolLM2 Speed", zh: "问答生成速度" })}
          value={
            answerMeta
              ? `${answerMeta.tps.toFixed(1)} tok/s`
              : ragMode === "search-only"
                ? "Search-Only"
                : "—"
          }
          accent="emerald"
        />
        <TelemetryChip
          label={t({ en: "Total Latency", zh: "端到端耗时" })}
          value={summary ? `${summary.totalMs.toFixed(0)} ms` : "—"}
        />
      </div>
    </div>
  );
}
