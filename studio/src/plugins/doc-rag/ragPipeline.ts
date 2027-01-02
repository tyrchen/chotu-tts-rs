/**
 * Pure TypeScript offline Document RAG pipeline primitives (zero DOM or React dependencies).
 *
 * Covers:
 * - Bilingual (EN + CJK) paragraph- and sentence-aware overlapping document chunking
 * - Dense vector cosine Top-K recall
 * - Cross-encoder rerank fusion with rank-delta & relevance probability telemetry
 * - Character-budgeted grounded prompt construction for compact local LLMs (SmolLM2-135M)
 * - Pipeline stage timing & summary formatting
 * - Built-in bilingual sample knowledge bases for 1-click offline demos
 */

// ---------------------------------------------------------------------------
// Core Data Structures
// ---------------------------------------------------------------------------

export type DocumentSourceType = "sample" | "markdown" | "text" | "ocr" | "paste";

export interface RagDocument {
  readonly id: string;
  readonly title: string;
  readonly sourceType: DocumentSourceType;
  readonly content: string;
  readonly charCount: number;
  readonly ocrLines?: number;
  readonly ocrAvgConf?: number;
}

export interface DocumentChunk {
  readonly id: string;
  readonly docId: string;
  readonly docTitle: string;
  readonly chunkIndex: number;
  readonly text: string;
  readonly startOffset: number;
  readonly endOffset: number;
}

export interface ChunkOptions {
  /** Target maximum characters per chunk. Default: `360`. */
  readonly chunkSize?: number;
  /** Overlapping characters carried from the previous chunk. Default: `70`. */
  readonly overlap?: number;
  /** Minimum character floor for trailing fragment merging when safe. Default: `40`. */
  readonly minChunkSize?: number;
}

export interface IndexedChunk {
  readonly chunk: DocumentChunk;
  readonly vector: Float32Array;
}

export interface RecallCandidate {
  readonly chunk: DocumentChunk;
  /** Cosine similarity from Stage 2 dense encoder (BGE-small-zh-v1.5). */
  readonly denseScore: number;
  /** 1-based rank from dense vector search. */
  readonly denseRank: number;
}

export interface RerankedChunk {
  readonly chunk: DocumentChunk;
  readonly denseScore: number;
  readonly denseRank: number;
  /** Raw cross-encoder logit from Stage 3 (MiniLM-L6-v2), or `null` if bypassed. */
  readonly rerankLogit: number | null;
  /** `sigmoid(rerankLogit)` in `[0, 1]`, or `null` if bypassed. */
  readonly rerankProb: number | null;
  /** 1-based final rank after cross-encoder reranking. */
  readonly finalRank: number;
  /** `denseRank - finalRank` (`> 0` means promoted by reranker). */
  readonly rankDelta: number;
  /** Blended score in `[0, 1]` for unified UI ranking bars. */
  readonly fusedScore: number;
}

export interface RerankFuseOptions {
  /** Weight assigned to cross-encoder sigmoid probability in `fusedScore`. Default: `0.85`. */
  readonly alpha?: number;
}

export interface GroundedPromptOptions {
  /** Maximum characters allocated to retrieved context excerpts. Default: `1500`. */
  readonly maxContextChars?: number;
  /** Maximum number of top reranked chunks to inject. Default: `3`. */
  readonly maxChunks?: number;
  /** Preferred instruction language. `"auto"` inspects the query for CJK characters. */
  readonly language?: "en" | "zh" | "auto";
}

export interface GroundedPromptResult {
  readonly systemPrompt: string;
  readonly userPrompt: string;
  readonly usedChunks: readonly RerankedChunk[];
  readonly contextChars: number;
  readonly truncated: boolean;
}

export type StageId = "ocr" | "embed" | "rerank" | "llm" | "translate";

export type StageStatus = "idle" | "standby" | "loading" | "ready" | "running" | "done" | "error";

export interface StageTelemetry {
  readonly status: StageStatus;
  readonly latencyMs: number | null;
  readonly detail: string;
  readonly sizeHint: string;
}

export interface PipelineTimings {
  readonly ocrMs?: number | null;
  readonly chunkMs?: number | null;
  readonly embedIndexMs?: number | null;
  readonly queryEmbedMs?: number | null;
  readonly denseSearchMs?: number | null;
  readonly rerankMs?: number | null;
  readonly llmPrefillMs?: number | null;
  readonly llmDecodeMs?: number | null;
  readonly llmTokens?: number | null;
  readonly translateMs?: number | null;
}

export interface PipelineSummary {
  readonly totalMs: number;
  readonly retrievalMs: number;
  readonly generationMs: number;
  readonly tokensPerSec: number | null;
  readonly summaryLine: string;
}

export interface SampleKnowledgeBase {
  readonly id: string;
  readonly title: { readonly en: string; readonly zh: string };
  readonly description: { readonly en: string; readonly zh: string };
  readonly documents: readonly {
    readonly id: string;
    readonly title: string;
    readonly sourceType: "sample";
    readonly content: string;
  }[];
  readonly sampleQueries: readonly {
    readonly label: { readonly en: string; readonly zh: string };
    readonly query: string;
  }[];
}

// ---------------------------------------------------------------------------
// Text Normalization & Sentence-Aware Overlapping Chunker
// ---------------------------------------------------------------------------

/** Returns `true` when `text` contains any CJK Unified Ideograph. */
export function containsCjk(text: string): boolean {
  return /[\u3400-\u9fff\uf900-\ufaff]/.test(text);
}

/** Normalizes line endings and collapses redundant blank lines while preserving paragraph breaks. */
export function normalizeDocumentText(raw: string): string {
  return raw
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/**
 * Splits a single paragraph into sentence units across both English (`. ! ?`) and
 * CJK (`。 ！ ？ ；`) sentence terminators without dropping punctuation.
 */
export function splitSentences(paragraph: string): string[] {
  const cleaned = paragraph.trim();
  if (!cleaned) return [];

  const units: string[] = [];
  let start = 0;

  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i]!;
    const next = cleaned[i + 1];

    const isCjkStop = ch === "。" || ch === "！" || ch === "？" || ch === "；";
    const isAsciiStop =
      (ch === "." || ch === "!" || ch === "?") &&
      (next === undefined || next === " " || next === "\n" || next === "\t" || next === '"' || next === ")");

    // Avoid splitting common decimal numbers like `5.70` or `v1.5`
    const prev = i > 0 ? cleaned[i - 1] : undefined;
    const isDecimalOrVersion =
      ch === "." &&
      prev !== undefined &&
      next !== undefined &&
      /[0-9A-Za-z]/.test(prev) &&
      /[0-9A-Za-z]/.test(next);

    if ((isCjkStop || isAsciiStop) && !isDecimalOrVersion) {
      let end = i + 1;
      while (end < cleaned.length && (cleaned[end] === '"' || cleaned[end] === "'" || cleaned[end] === "”" || cleaned[end] === "」" || cleaned[end] === ")")) {
        end++;
      }
      const piece = cleaned.slice(start, end).trim();
      if (piece) units.push(piece);
      start = end;
      i = end - 1;
    }
  }

  if (start < cleaned.length) {
    const tail = cleaned.slice(start).trim();
    if (tail) units.push(tail);
  }

  return units;
}

/** Hard-splits an oversized unpunctuated segment into overlapping windows of at most `chunkSize`. */
function hardSplitSegment(text: string, chunkSize: number, overlap: number): string[] {
  const out: string[] = [];
  const step = Math.max(1, chunkSize - overlap);
  let pos = 0;

  while (pos < text.length) {
    let end = Math.min(text.length, pos + chunkSize);
    if (end < text.length) {
      // Try to snap backward to a word boundary for Latin text
      const windowSlice = text.slice(pos, end);
      const lastSpace = windowSlice.lastIndexOf(" ");
      if (lastSpace > Math.floor(chunkSize * 0.55)) {
        end = pos + lastSpace;
      }
    }
    const piece = text.slice(pos, end).trim();
    if (piece) out.push(piece);
    if (end >= text.length) break;
    pos = Math.max(pos + 1, end - overlap);
    if (pos + step <= end - overlap) {
      pos = pos + step;
    }
  }
  return out;
}

function joinUnits(a: string, b: string): string {
  if (!a) return b;
  if (!b) return a;
  if (a.endsWith("\n") || b.startsWith("\n")) return `${a}${b}`;
  // No extra space needed between adjacent CJK characters
  const lastA = a[a.length - 1]!;
  const firstB = b[0]!;
  if (containsCjk(lastA) && containsCjk(firstB)) {
    return `${a}${b}`;
  }
  return `${a} ${b}`;
}

/**
 * Extracts a clean tail suffix of up to `overlap` characters from `chunkText` aligned
 * to sentence or word boundaries where possible.
 */
function extractOverlapTail(chunkText: string, overlap: number): string {
  if (overlap <= 0 || chunkText.length === 0) return "";
  if (chunkText.length <= overlap) return chunkText;

  const rawTail = chunkText.slice(chunkText.length - overlap);
  // If Latin text cuts mid-word, advance to the next space unless that loses too much
  if (!containsCjk(rawTail[0] ?? "")) {
    const firstSpace = rawTail.indexOf(" ");
    if (firstSpace > 0 && firstSpace < Math.floor(overlap * 0.5)) {
      return rawTail.slice(firstSpace + 1).trim();
    }
  }
  return rawTail.trim();
}

/**
 * Splits a document into paragraph- and sentence-aware overlapping chunks suitable for
 * dense embedding (BGE-small-zh-v1.5) and cross-encoder reranking (MiniLM-L6-v2).
 */
export function chunkDocument(
  doc: Pick<RagDocument, "id" | "title" | "content">,
  options: ChunkOptions = {},
): DocumentChunk[] {
  const normalized = normalizeDocumentText(doc.content);
  if (!normalized) return [];

  const chunkSize = Math.max(60, Math.floor(options.chunkSize ?? 360));
  const overlap = Math.max(0, Math.min(Math.floor(options.overlap ?? 70), chunkSize - 20));
  const minChunkSize = Math.max(0, Math.min(Math.floor(options.minChunkSize ?? 40), chunkSize));

  // Break into paragraphs first (preserve Markdown heading/block separations)
  const paragraphs = normalized
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0);

  // Flatten paragraphs into atomic units (sentences or hard-split segments)
  interface Unit {
    text: string;
    paraBreakBefore: boolean;
  }
  const units: Unit[] = [];

  paragraphs.forEach((para, pIdx) => {
    const lines = para
      .split("\n")
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    const paraSentences: string[] = [];
    for (const line of lines) {
      // Keep markdown headings or bullet lines as discrete sentence units
      if (/^(#{1,6}\s|[-*+]\s|\d+\.\s)/.test(line)) {
        paraSentences.push(line);
      } else {
        paraSentences.push(...splitSentences(line));
      }
    }

    let firstInPara = true;
    for (const sentence of paraSentences) {
      if (sentence.length <= chunkSize) {
        units.push({ text: sentence, paraBreakBefore: pIdx > 0 && firstInPara });
        firstInPara = false;
      } else {
        const pieces = hardSplitSegment(sentence, chunkSize, overlap);
        for (const piece of pieces) {
          units.push({ text: piece, paraBreakBefore: pIdx > 0 && firstInPara });
          firstInPara = false;
        }
      }
    }
  });

  // Greedily pack units into chunks with sliding overlap
  const rawChunks: string[] = [];
  let current = "";

  for (const unit of units) {
    const sep = current ? (unit.paraBreakBefore ? "\n" : null) : null;
    const candidate = sep
      ? `${current}${sep}${unit.text}`
      : joinUnits(current, unit.text);

    if (candidate.length <= chunkSize) {
      current = candidate;
      continue;
    }

    if (current) {
      rawChunks.push(current.trim());
      const tail = extractOverlapTail(current, overlap);
      const seeded = tail ? joinUnits(tail, unit.text) : unit.text;
      if (seeded.length <= chunkSize) {
        current = seeded;
      } else {
        current = unit.text;
      }
    } else {
      rawChunks.push(unit.text.trim());
      current = "";
    }
  }

  if (current.trim()) {
    // Merge very small trailing chunk into previous if it stays within reasonable headroom
    if (
      rawChunks.length > 0 &&
      current.trim().length < minChunkSize &&
      rawChunks[rawChunks.length - 1]!.length + current.trim().length + 1 <= Math.round(chunkSize * 1.25)
    ) {
      rawChunks[rawChunks.length - 1] = joinUnits(rawChunks[rawChunks.length - 1]!, current.trim());
    } else {
      rawChunks.push(current.trim());
    }
  }

  // Compute approximate character offsets into `normalized`
  let searchCursor = 0;
  return rawChunks.map((text, chunkIndex) => {
    const probe = text.slice(0, Math.min(32, text.length));
    let startOffset = normalized.indexOf(probe, Math.max(0, searchCursor - overlap - 24));
    if (startOffset === -1) {
      startOffset = normalized.indexOf(probe);
    }
    if (startOffset === -1) {
      startOffset = Math.min(searchCursor, normalized.length);
    }
    const endOffset = Math.min(normalized.length, startOffset + text.length);
    searchCursor = endOffset;

    return {
      id: `${doc.id}#c${chunkIndex}`,
      docId: doc.id,
      docTitle: doc.title,
      chunkIndex,
      text,
      startOffset,
      endOffset,
    };
  });
}

/** Chunks an array of documents into a flat list of `DocumentChunk` records. */
export function chunkDocuments(
  docs: readonly Pick<RagDocument, "id" | "title" | "content">[],
  options: ChunkOptions = {},
): DocumentChunk[] {
  const all: DocumentChunk[] = [];
  for (const doc of docs) {
    all.push(...chunkDocument(doc, options));
  }
  return all;
}

// ---------------------------------------------------------------------------
// Stage 2: Dense Vector Cosine Similarity & Top-K Recall
// ---------------------------------------------------------------------------

/** Computes cosine similarity between two equal-length float vectors (safe on zero norms). */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;

  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = a[i]!;
    const vb = b[i]!;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }

  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom <= 1e-12 || !Number.isFinite(denom)) return 0;
  return dot / denom;
}

/**
 * Ranks indexed chunks against a query embedding by descending cosine similarity
 * and returns the Top-K dense recall candidates with 1-based `denseRank`.
 */
export function rankByCosine(
  queryVec: Float32Array,
  indexed: readonly IndexedChunk[],
  topK = 8,
): RecallCandidate[] {
  if (indexed.length === 0 || topK <= 0) return [];

  const scored = indexed.map((entry, idx) => ({
    chunk: entry.chunk,
    denseScore: cosineSimilarity(queryVec, entry.vector),
    idx,
  }));

  scored.sort((a, b) => {
    if (b.denseScore !== a.denseScore) return b.denseScore - a.denseScore;
    return a.idx - b.idx;
  });

  const limit = Math.min(Math.floor(topK), scored.length);
  const out: RecallCandidate[] = [];
  for (let i = 0; i < limit; i++) {
    const item = scored[i]!;
    out.push({
      chunk: item.chunk,
      denseScore: item.denseScore,
      denseRank: i + 1,
    });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Stage 3: Cross-Encoder Precision Reranking & Fusion
// ---------------------------------------------------------------------------

/** Numerically stable logistic sigmoid mapping a cross-encoder logit to `(0, 1)`. */
export function sigmoid(logit: number): number {
  if (!Number.isFinite(logit)) return 0.5;
  if (logit >= 0) {
    const z = Math.exp(-logit);
    return 1 / (1 + z);
  }
  const z = Math.exp(logit);
  return z / (1 + z);
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

/**
 * Combines Stage 2 dense recall candidates with Stage 3 cross-encoder logits (or cleanly
 * passes through dense ranks when `logits` is `null`), computing relevance probabilities,
 * fused scores, and before/after `rankDelta = denseRank - finalRank`.
 */
export function fuseRerankResults(
  candidates: readonly RecallCandidate[],
  logits: readonly number[] | Float32Array | null,
  options: RerankFuseOptions = {},
): RerankedChunk[] {
  if (candidates.length === 0) return [];

  const alpha = clamp01(options.alpha ?? 0.85);

  if (logits === null) {
    return candidates.map((c, idx) => ({
      chunk: c.chunk,
      denseScore: c.denseScore,
      denseRank: c.denseRank,
      rerankLogit: null,
      rerankProb: null,
      finalRank: idx + 1,
      rankDelta: 0,
      fusedScore: clamp01((c.denseScore + 1) / 2),
    }));
  }

  const enriched = candidates.map((c, idx) => {
    const logit = idx < logits.length ? Number(logits[idx]!) : 0;
    const prob = sigmoid(logit);
    const normDense = clamp01(c.denseScore);
    const fusedScore = alpha * prob + (1 - alpha) * normDense;
    return {
      chunk: c.chunk,
      denseScore: c.denseScore,
      denseRank: c.denseRank,
      rerankLogit: logit,
      rerankProb: prob,
      fusedScore,
    };
  });

  // Sort primarily by cross-encoder logit (descending), tie-breaking by denseScore
  enriched.sort((a, b) => {
    if (b.rerankLogit !== a.rerankLogit) return b.rerankLogit - a.rerankLogit;
    if (b.denseScore !== a.denseScore) return b.denseScore - a.denseScore;
    return a.denseRank - b.denseRank;
  });

  return enriched.map((item, idx) => {
    const finalRank = idx + 1;
    return {
      ...item,
      finalRank,
      rankDelta: item.denseRank - finalRank,
    };
  });
}

// ---------------------------------------------------------------------------
// Stage 4: Grounded Prompt Builder (Budgeted for SmolLM2-135M-Instruct)
// ---------------------------------------------------------------------------

/**
 * Builds a concise, citation-grounded ChatML system + user prompt from top reranked chunks
 * within a strict character budget so SmolLM2-135M prefills quickly and stays grounded.
 */
export function buildGroundedPrompt(
  query: string,
  chunks: readonly RerankedChunk[],
  options: GroundedPromptOptions = {},
): GroundedPromptResult {
  const maxContextChars = Math.max(120, Math.floor(options.maxContextChars ?? 1500));
  const maxChunks = Math.max(1, Math.floor(options.maxChunks ?? 3));
  const lang =
    options.language === "en" || options.language === "zh"
      ? options.language
      : containsCjk(query)
        ? "zh"
        : "en";

  const systemPrompt =
    lang === "zh"
      ? "You are a concise, factual offline document assistant. Answer the question using ONLY the provided numbered context excerpts. Cite sources like [1] or [2]. If the context does not contain the answer, clearly say so."
      : "You are a concise, factual offline document assistant. Answer the user question using ONLY the numbered context excerpts below, citing sources as [1], [2]. Keep the answer clear and under 4 sentences. If the answer is not in the context, say you cannot find it in the documents.";

  const selected = chunks.slice(0, maxChunks);
  const usedChunks: RerankedChunk[] = [];
  const blocks: string[] = [];
  let contextChars = 0;
  let truncated = chunks.length > maxChunks;

  for (let i = 0; i < selected.length; i++) {
    const item = selected[i]!;
    const header = `[${i + 1}] (${item.chunk.docTitle})\n`;
    const remaining = maxContextChars - contextChars - header.length;

    if (remaining < 48) {
      truncated = true;
      break;
    }

    let excerpt = item.chunk.text.trim();
    if (excerpt.length > remaining) {
      excerpt = `${excerpt.slice(0, Math.max(1, remaining - 1)).trimEnd()}…`;
      truncated = true;
    }

    const block = `${header}${excerpt}`;
    blocks.push(block);
    usedChunks.push(item);
    contextChars += block.length + 2;
  }

  const contextSection =
    blocks.length > 0
      ? blocks.join("\n\n")
      : "(No matching document excerpts were retrieved.)";

  const userPrompt = `Context:\n${contextSection}\n\nQuestion: ${query.trim()}\nAnswer concisely with citations [1], [2]:`;

  return {
    systemPrompt,
    userPrompt,
    usedChunks,
    contextChars,
    truncated,
  };
}

// ---------------------------------------------------------------------------
// Pipeline Telemetry Formatting & Stage Styles
// ---------------------------------------------------------------------------

export function formatPipelineSummary(
  timings: PipelineTimings,
  counts?: {
    readonly docCount?: number;
    readonly chunkCount?: number;
    readonly recalled?: number;
    readonly reranked?: number;
  },
): PipelineSummary {
  const queryEmbed = Math.max(0, timings.queryEmbedMs ?? 0);
  const denseSearch = Math.max(0, timings.denseSearchMs ?? 0);
  const rerank = Math.max(0, timings.rerankMs ?? 0);
  const retrievalMs = queryEmbed + denseSearch + rerank;

  const prefill = Math.max(0, timings.llmPrefillMs ?? 0);
  const decode = Math.max(0, timings.llmDecodeMs ?? 0);
  const generationMs = prefill + decode;

  const ocr = Math.max(0, timings.ocrMs ?? 0);
  const translate = Math.max(0, timings.translateMs ?? 0);
  const totalMs = ocr + retrievalMs + generationMs + translate;

  const llmTokens = timings.llmTokens ?? 0;
  const tokensPerSec =
    decode > 0 && llmTokens > 0 ? (llmTokens * 1000) / decode : null;

  const parts: string[] = [];
  if (counts?.chunkCount !== undefined) {
    parts.push(`${counts.chunkCount} chunks`);
  }
  if (retrievalMs > 0) {
    parts.push(`retrieve ${retrievalMs.toFixed(0)} ms`);
  }
  if (rerank > 0) {
    parts.push(`rerank ${rerank.toFixed(0)} ms`);
  }
  if (generationMs > 0 && tokensPerSec !== null) {
    parts.push(`LLM ${tokensPerSec.toFixed(1)} tok/s`);
  }
  if (translate > 0) {
    parts.push(`Glossa ${translate.toFixed(0)} ms`);
  }
  parts.push(`total ${totalMs.toFixed(0)} ms`);

  return {
    totalMs,
    retrievalMs,
    generationMs,
    tokensPerSec,
    summaryLine: parts.join(" · "),
  };
}

export function createInitialRagStages(): Record<StageId, StageTelemetry> {
  return {
    ocr: {
      status: "standby",
      latencyMs: null,
      detail: "On-demand image OCR",
      sizeHint: "5.7 MiB INT8",
    },
    embed: {
      status: "idle",
      latencyMs: null,
      detail: "512-d dense index",
      sizeHint: "12.6 MiB Q4",
    },
    rerank: {
      status: "standby",
      latencyMs: null,
      detail: "6L cross-encoder",
      sizeHint: "12.3 MiB Q4",
    },
    llm: {
      status: "standby",
      latencyMs: null,
      detail: "Chunked Q4 stream",
      sizeHint: "69.3 MiB Q4",
    },
    translate: {
      status: "standby",
      latencyMs: null,
      detail: "1-click EN→ZH",
      sizeHint: "32.6 MiB Q4",
    },
  };
}

export function stageBorderClass(status: StageStatus): string {
  switch (status) {
    case "running":
      return "border-accent bg-accent/10 shadow-xs";
    case "done":
      return "border-emerald-brand/45 bg-emerald-brand/5";
    case "ready":
      return "border-hairline bg-surface-soft/75";
    case "loading":
      return "border-metal-brand/50 bg-metal-brand/5";
    case "error":
      return "border-red-500/50 bg-red-500/5";
    default:
      return "border-hairline bg-surface-soft/35";
  }
}

export function stageDotClass(status: StageStatus): string {
  switch (status) {
    case "running":
      return "bg-accent animate-pulse";
    case "done":
      return "bg-emerald-brand";
    case "ready":
      return "bg-emerald-brand/75";
    case "loading":
      return "bg-metal-brand animate-pulse";
    case "error":
      return "bg-red-500";
    default:
      return "bg-ink-faint/40";
  }
}

// ---------------------------------------------------------------------------
// Built-in Bilingual Sample Knowledge Bases
// ---------------------------------------------------------------------------

export const SAMPLE_KNOWLEDGE_BASES: readonly SampleKnowledgeBase[] = [
  {
    id: "tensa-zoo-arch",
    title: {
      en: "Tensa-Zoo Architecture Docs",
      zh: "Tensa-Zoo 架构技术文档",
    },
    description: {
      en: "Bilingual engineering notes on WASM Relaxed-SIMD, Q4 quantization, OCR, RAG reranking, SmolLM2 chunked loading, and Glossa translation.",
      zh: "涵盖 WASM Relaxed-SIMD、Q4 量化、端侧 OCR、交叉编码重排、SmolLM2 分块流式加载与 Glossa 翻译的双语架构文档。",
    },
    documents: [
      {
        id: "tz-runtime",
        title: "tensa-zoo-rt & WASM SIMD Architecture.md",
        sourceType: "sample",
        content: `# Tensa-Zoo Pure-Rust Runtime Foundation

tensa-zoo is a zero-Python hub for ultra-compact edge and browser AI models. Every model runtime is built in pure Rust with #![forbid(unsafe_code)] and compiles directly to wasm32-unknown-unknown with zero ONNX Runtime and zero cloud API calls.

WebAssembly Relaxed-SIMD accelerates matrix-vector multiplication using 16-wide SDOT (i32x4_relaxed_dot_i8x16_i7x16_add) and fused multiply-add instructions. On modern Chrome and Safari builds, Relaxed-SIMD speeds up Group-64 Q4 quantized linear layers by 1.8x to 2.6x over baseline SIMD128 while keeping binary sizes under 150 KB.

Model checkpoints are resolved local-first from ./models/, cached persistently in the browser Cache API, and seamlessly fall back to the Hugging Face Hub CDN (mlpupil/tensa-zoo-models) when hosted statically on GitHub Pages.`,
      },
      {
        id: "tz-rag-models",
        title: "Offline RAG 5-Model Stack.md",
        sourceType: "sample",
        content: `# Five-Stage Client-Side Document RAG Stack

Stage 1 uses PP-OCRv5 Mobile INT8 (5.70 MiB .pocr) combining a structurally re-parameterized PP-LCNetV3 + DBNet text detector and a 2-layer SVTR Transformer CTC recognizer supporting 18,385 Simplified Chinese, English, and numeric characters directly on browser canvas images.

Stage 2 embeds document chunks and user queries with BGE-small-zh-v1.5 Q4 (12.6 MiB .bge, 4-layer BERT, 512-dim L2-normalized vectors, embedded 21K WordPiece tokenizer). Typical query embedding latency is around 18 milliseconds on laptop CPUs.

Stage 3 refines the Top-K dense recall candidates using MiniLM-L6-v2 Cross-Encoder Reranker Q4 (12.3 MiB .rerank, 6-layer BERT, 384-dim). Unlike a bi-encoder that encodes query and chunk separately, the cross-encoder attends across every query token and passage token jointly, lifting precision dramatically while maintaining 0.9989 correlation with FP32 weights.

Stage 4 streams grounded answers via SmolLM2-135M-Instruct Q4 (69.3 MiB .sllm, 30-layer Llama GQA with 9 query heads and 3 KV heads, RoPE theta 100K). Its chunked WasmSmolLm2Loader streams weights in 4 MiB chunks directly into WASM memory to avoid full-file double copies, decoding at 70+ tok/s locally.

Stage 5 optionally translates English answers or passages into Chinese using Glossa V5 (32.6 MiB Q4_Mixed .glm + 370-term .glx v2 lexicon), featuring Pass-1 DocSymTable glossary locking and Markdown code shielding.`,
      },
      {
        id: "tz-zh-notes",
        title: "端侧隐私与性能设计笔记.md",
        sourceType: "sample",
        content: `# 端侧全离线知识库隐私设计

在 Tensa-Zoo 离线文档 RAG 助手中，用户上传的图片截图、Markdown 笔记、向量索引与问答对话全程停留在本地浏览器内存中，不会向任何远程推理 API 发送原文数据。

系统提供两种运行模式：一是「极速检索重排模式（Retrieve & Rerank Only）」，仅加载 BGE-small-zh（12.6 MiB）与 MiniLM-L6 重排器（12.3 MiB），无需下载 69.3 MiB 的 SmolLM2 大模型，即可在 50 毫秒内完成中英双语语义检索与交叉编码精排；二是「完整问答模式（Full Grounded RAG）」，在精排后自动构造带 [1][2] 引用的受控上下文提示词，由 SmolLM2-135M 流式生成有据可查的本地回答。

对于英文技术文档或英文回答，用户可一键调用 Glossa V5 本地英译中模型，利用 Pass-1 术语锁定机制保留专业名词一致性。`,
      },
    ],
    sampleQueries: [
      {
        label: { en: "How does Relaxed-SIMD speed up Q4?", zh: "Relaxed-SIMD 如何加速 Q4？" },
        query: "How does WebAssembly Relaxed-SIMD accelerate Group-64 Q4 models in tensa-zoo?",
      },
      {
        label: { en: "Why use MiniLM cross-encoder?", zh: "为何需要 MiniLM 交叉编码精排？" },
        query: "Why is MiniLM-L6-v2 cross-encoder reranking more precise than bi-encoder dense search?",
      },
      {
        label: { en: "How does SmolLM2 avoid double copy?", zh: "SmolLM2 如何避免内存双份拷贝？" },
        query: "How does SmolLM2-135M load its 69.3 MiB checkpoint without doubling memory?",
      },
      {
        label: { en: "极速检索模式有什么优势？", zh: "极速检索模式有什么优势？" },
        query: "极速检索重排模式和完整问答模式有什么区别？需要下载大模型吗？",
      },
    ],
  },
  {
    id: "travel-product-faq",
    title: {
      en: "Travel & Smart Device FAQ",
      zh: "出行与智能硬件客服手册",
    },
    description: {
      en: "Practical bilingual FAQ covering airline lithium battery rules, Japan rail passes, warranty policies, and offline privacy guarantees.",
      zh: "包含航班锂电池规定、日本铁路通票、设备保修与离线隐私承诺的实用双语知识库。",
    },
    documents: [
      {
        id: "faq-flight",
        title: "Airline Cabin & Battery Policy.md",
        sourceType: "sample",
        content: `# Cabin Luggage & Power Bank Guidelines

Carry-on luggage is limited to one cabin suitcase up to 10 kg (55 x 40 x 23 cm) plus one personal item such as a backpack or laptop sleeve that fits under the seat in front of you.

Lithium-ion power banks MUST be carried in cabin baggage and are strictly forbidden in checked luggage. Power banks rated up to 100 Wh (approximately 27,000 mAh at 3.7V) are allowed without prior approval (limit two per passenger). Batteries between 100 Wh and 160 Wh require airline approval at check-in, and batteries exceeding 160 Wh are prohibited on passenger aircraft.

Boarding passes can be scanned offline using local OCR to extract flight numbers, gate assignments, and seat codes even while your device is in airplane mode.`,
      },
      {
        id: "faq-japan-rail",
        title: "Tokyo & Kyoto Transit Guide.md",
        sourceType: "sample",
        content: `# Tokyo and Kyoto Rail Transit Tips

The Tokaido Shinkansen Nozomi connects Tokyo Station and Kyoto Station in roughly 2 hours and 10 minutes. Passengers carrying oversized baggage with total dimensions (length + width + height) between 160 cm and 250 cm must book a seat with an oversized baggage area in advance at no extra charge.

For local subways and convenience stores in Tokyo, Osaka, and Kyoto, digital IC cards (Suica or PASMO in Apple Wallet) allow instant tap-to-ride transit without buying paper tickets.

Early morning visits before 7:30 AM are strongly recommended for Fushimi Inari Shrine and Arashiyama Bamboo Grove in Kyoto to avoid peak tour bus crowds.`,
      },
      {
        id: "faq-warranty",
        title: "Edge Pocket Reader 保修与隐私条款.md",
        sourceType: "sample",
        content: `# 智能离线扫描仪保修与数据安全说明

标准硬件保修期为自签收之日起 24 个月，覆盖主板、屏幕与电池非人为性能故障；原装充电线与硅胶保护套享受 6 个月质保。若设备在购买后 15 天内出现硬件质量问题，支持免费换新或全额退款。

所有扫描的发票、合同与笔记均在设备本地芯片完成 OCR 文字提取与语义索引，默认关闭云端同步。用户可随时在「隐私与存储」菜单中一键清空本地向量缓存。`,
      },
    ],
    sampleQueries: [
      {
        label: { en: "Power bank limit on flights?", zh: "航班充电宝容量限制？" },
        query: "What is the maximum Wh limit for lithium power banks in carry-on luggage?",
      },
      {
        label: { en: "Shinkansen oversized baggage rule?", zh: "新干线超大行李规定？" },
        query: "When do I need to reserve an oversized baggage seat on the Tokaido Shinkansen?",
      },
      {
        label: { en: "设备保修期多久？", zh: "设备保修期多久？" },
        query: "智能离线扫描仪的标准硬件保修期是多少个月？15天内坏了怎么办？",
      },
    ],
  },
];

/** Helper to create a `RagDocument` from raw text input. */
export function createRagDocument(input: {
  id: string;
  title: string;
  sourceType: DocumentSourceType;
  content: string;
  ocrLines?: number;
  ocrAvgConf?: number;
}): RagDocument {
  const cleaned = normalizeDocumentText(input.content);
  return {
    id: input.id,
    title: input.title,
    sourceType: input.sourceType,
    content: cleaned,
    charCount: cleaned.length,
    ocrLines: input.ocrLines,
    ocrAvgConf: input.ocrAvgConf,
  };
}
