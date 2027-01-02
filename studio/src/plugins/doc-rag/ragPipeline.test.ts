import { describe, expect, test } from "bun:test";
import {
  SAMPLE_KNOWLEDGE_BASES,
  buildGroundedPrompt,
  chunkDocument,
  chunkDocuments,
  containsCjk,
  cosineSimilarity,
  createInitialRagStages,
  createRagDocument,
  formatPipelineSummary,
  fuseRerankResults,
  normalizeDocumentText,
  rankByCosine,
  sigmoid,
  splitSentences,
  stageBorderClass,
  stageDotClass,
  type IndexedChunk,
  type RecallCandidate,
} from "./ragPipeline";

describe("doc-rag/ragPipeline chunking", () => {
  test("splits English and CJK sentences while preserving decimals and version numbers", () => {
    const en = splitSentences(
      "BGE-small-zh v1.5 runs in 18.5 ms! Does it use WASM? Yes, pure Rust.",
    );
    expect(en).toEqual([
      "BGE-small-zh v1.5 runs in 18.5 ms!",
      "Does it use WASM?",
      "Yes, pure Rust.",
    ]);

    const zh = splitSentences("纯本地运行不需要云端。支持中文与英文检索！请问延迟是多少？");
    expect(zh).toEqual([
      "纯本地运行不需要云端。",
      "支持中文与英文检索！",
      "请问延迟是多少？",
    ]);
  });

  test("chunkDocument handles empty/whitespace docs cleanly", () => {
    expect(chunkDocument({ id: "empty", title: "Empty", content: "   \n\n\t  " })).toEqual([]);
  });

  test("chunkDocument respects chunkSize, produces deterministic IDs, and overlaps adjacent chunks", () => {
    const content = [
      "First sentence introduces WebAssembly SIMD128 vector math for local inference in browsers.",
      "Second sentence explains how Relaxed-SIMD SDOT accelerates Group-64 Q4 linear layers by over two times.",
      "Third sentence describes MiniLM cross-encoder reranking over top candidate chunks.",
      "Fourth sentence covers SmolLM2 chunked streaming weights without full-file double copies.",
    ].join(" ");

    const chunks = chunkDocument(
      { id: "doc1", title: "Architecture.md", content },
      { chunkSize: 160, overlap: 45, minChunkSize: 20 },
    );

    expect(chunks.length).toBeGreaterThanOrEqual(2);
    expect(chunks[0]!.id).toBe("doc1#c0");
    expect(chunks[1]!.id).toBe("doc1#c1");
    expect(chunks[0]!.docTitle).toBe("Architecture.md");

    // Verify overlap: tail tokens of chunk 0 appear at the start of chunk 1
    const tailWords = chunks[0]!.text.split(/\s+/).slice(-3).join(" ");
    expect(chunks[1]!.text).toContain(tailWords);
  });

  test("chunkDocument splits CJK paragraphs and hard-splits long unpunctuated spans safely", () => {
    const longCjk =
      "端侧离线文档问答系统完全在浏览器中运行" +
      "不需要任何云端服务器接口调用也不上传用户的私人数据".repeat(6);
    const chunks = chunkDocument(
      { id: "zh1", title: "隐私说明.md", content: longCjk },
      { chunkSize: 90, overlap: 20, minChunkSize: 10 },
    );

    expect(chunks.length).toBeGreaterThan(2);
    for (const c of chunks) {
      expect(c.text.length).toBeLessThanOrEqual(115);
      expect(c.startOffset).toBeGreaterThanOrEqual(0);
      expect(c.endOffset).toBeGreaterThan(c.startOffset);
    }
  });

  test("chunkDocuments aggregates chunks across multiple documents", () => {
    const kb = SAMPLE_KNOWLEDGE_BASES[0]!;
    const chunks = chunkDocuments(kb.documents, { chunkSize: 360, overlap: 70 });
    expect(chunks.length).toBeGreaterThan(kb.documents.length);
    const uniqueDocs = new Set(chunks.map((c) => c.docId));
    expect(uniqueDocs.size).toBe(kb.documents.length);
  });

  test("normalizeDocumentText and createRagDocument compute accurate char counts", () => {
    const doc = createRagDocument({
      id: "d1",
      title: "Note",
      sourceType: "paste",
      content: "Line 1\r\n\r\n\r\n\r\nLine 2   \n",
    });
    expect(normalizeDocumentText("A\r\n\r\n\r\nB")).toBe("A\n\nB");
    expect(doc.content).toBe("Line 1\n\nLine 2");
    expect(doc.charCount).toBe("Line 1\n\nLine 2".length);
  });
});

describe("doc-rag/ragPipeline dense recall & cross-encoder reranking", () => {
  const makeChunk = (i: number, text: string) => ({
    id: `doc#c${i}`,
    docId: "doc",
    docTitle: "Doc.md",
    chunkIndex: i,
    text,
    startOffset: i * 50,
    endOffset: i * 50 + text.length,
  });

  test("cosineSimilarity handles normalized, unnormalized, orthogonal, and zero vectors", () => {
    expect(cosineSimilarity(new Float32Array([1, 0, 0]), new Float32Array([1, 0, 0]))).toBeCloseTo(1, 5);
    expect(cosineSimilarity(new Float32Array([2, 0]), new Float32Array([5, 0]))).toBeCloseTo(1, 5);
    expect(cosineSimilarity(new Float32Array([1, 0]), new Float32Array([0, 1]))).toBeCloseTo(0, 5);
    expect(cosineSimilarity(new Float32Array([0, 0]), new Float32Array([1, 1]))).toBe(0);
    expect(cosineSimilarity(new Float32Array([]), new Float32Array([]))).toBe(0);
  });

  test("rankByCosine returns Top-K sorted descending with 1-based denseRank", () => {
    const indexed: IndexedChunk[] = [
      { chunk: makeChunk(0, "off-topic"), vector: new Float32Array([0, 1, 0]) },
      { chunk: makeChunk(1, "best match"), vector: new Float32Array([0.98, 0.2, 0]) },
      { chunk: makeChunk(2, "second match"), vector: new Float32Array([0.7, 0.7, 0]) },
      { chunk: makeChunk(3, "opposite"), vector: new Float32Array([-1, 0, 0]) },
    ];

    const top2 = rankByCosine(new Float32Array([1, 0, 0]), indexed, 2);
    expect(top2).toHaveLength(2);
    expect(top2[0]!.chunk.id).toBe("doc#c1");
    expect(top2[0]!.denseRank).toBe(1);
    expect(top2[1]!.chunk.id).toBe("doc#c2");
    expect(top2[1]!.denseRank).toBe(2);
    expect(top2[0]!.denseScore).toBeGreaterThan(top2[1]!.denseScore);
  });

  test("fuseRerankResults promotes relevant candidate and calculates accurate rankDelta", () => {
    const candidates: RecallCandidate[] = [
      { chunk: makeChunk(0, "generic"), denseScore: 0.82, denseRank: 1 },
      { chunk: makeChunk(1, "distractor"), denseScore: 0.79, denseRank: 2 },
      { chunk: makeChunk(2, "exact answer"), denseScore: 0.74, denseRank: 3 },
    ];

    // Cross-encoder strongly promotes candidate #3 (index 2) to finalRank #1
    const reranked = fuseRerankResults(candidates, new Float32Array([-1.2, -4.5, 5.4]));
    expect(reranked[0]!.chunk.id).toBe("doc#c2");
    expect(reranked[0]!.finalRank).toBe(1);
    expect(reranked[0]!.denseRank).toBe(3);
    expect(reranked[0]!.rankDelta).toBe(2); // promoted by +2 positions
    expect(reranked[0]!.rerankProb!).toBeCloseTo(sigmoid(5.4), 5);
    expect(reranked[0]!.rerankProb!).toBeGreaterThan(0.99);

    expect(reranked[1]!.chunk.id).toBe("doc#c0");
    expect(reranked[1]!.finalRank).toBe(2);
    expect(reranked[1]!.rankDelta).toBe(-1); // demoted from #1 -> #2

    expect(reranked[2]!.chunk.id).toBe("doc#c1");
    expect(reranked[2]!.finalRank).toBe(3);
    expect(reranked[2]!.rankDelta).toBe(-1); // demoted from #2 -> #3
  });

  test("fuseRerankResults cleanly preserves dense order when reranker is bypassed (null logits)", () => {
    const candidates: RecallCandidate[] = [
      { chunk: makeChunk(0, "a"), denseScore: 0.9, denseRank: 1 },
      { chunk: makeChunk(1, "b"), denseScore: 0.6, denseRank: 2 },
    ];

    const bypass = fuseRerankResults(candidates, null);
    expect(bypass).toHaveLength(2);
    expect(bypass[0]!.finalRank).toBe(1);
    expect(bypass[0]!.rankDelta).toBe(0);
    expect(bypass[0]!.rerankLogit).toBeNull();
    expect(bypass[0]!.rerankProb).toBeNull();
  });
});

describe("doc-rag/ragPipeline grounded prompt budgeting & telemetry", () => {
  test("buildGroundedPrompt injects numbered citations and enforces maxContextChars budget", () => {
    const makeReranked = (rank: number, text: string) => ({
      chunk: {
        id: `d#c${rank}`,
        docId: "d",
        docTitle: `Doc${rank}.md`,
        chunkIndex: rank,
        text,
        startOffset: 0,
        endOffset: text.length,
      },
      denseScore: 0.85,
      denseRank: rank,
      rerankLogit: 4.0 - rank,
      rerankProb: 0.95,
      finalRank: rank,
      rankDelta: 0,
      fusedScore: 0.9,
    });

    const chunks = [
      makeReranked(1, "Power banks up to 100 Wh are allowed in carry-on luggage. ".repeat(4)),
      makeReranked(2, "Batteries over 160 Wh are prohibited on passenger aircraft. ".repeat(4)),
      makeReranked(3, "Checked baggage may not contain loose lithium batteries. ".repeat(4)),
    ];

    const prompt = buildGroundedPrompt("What is the power bank Wh limit?", chunks, {
      maxContextChars: 340,
      maxChunks: 3,
    });

    expect(prompt.usedChunks.length).toBeGreaterThanOrEqual(1);
    expect(prompt.usedChunks.length).toBeLessThanOrEqual(2);
    expect(prompt.truncated).toBe(true);
    expect(prompt.userPrompt).toContain("[1] (Doc1.md)");
    expect(prompt.userPrompt).toContain("Question: What is the power bank Wh limit?");
    expect(prompt.systemPrompt).toContain("ONLY");
  });

  test("buildGroundedPrompt handles empty context and CJK detection", () => {
    expect(containsCjk("你好世界")).toBe(true);
    expect(containsCjk("Hello RAG")).toBe(false);

    const emptyPrompt = buildGroundedPrompt("保修期多久？", []);
    expect(emptyPrompt.usedChunks).toHaveLength(0);
    expect(emptyPrompt.userPrompt).toContain("No matching document excerpts");
  });

  test("formatPipelineSummary computes retrieval, generation, tok/s, and summaryLine", () => {
    const summary = formatPipelineSummary(
      {
        queryEmbedMs: 18,
        denseSearchMs: 1.5,
        rerankMs: 22.5,
        llmPrefillMs: 110,
        llmDecodeMs: 2000,
        llmTokens: 140,
        translateMs: 180,
      },
      { chunkCount: 14 },
    );

    expect(summary.retrievalMs).toBeCloseTo(42, 3);
    expect(summary.generationMs).toBeCloseTo(2110, 3);
    expect(summary.totalMs).toBeCloseTo(2332, 3);
    expect(summary.tokensPerSec).toBeCloseTo(70, 2);
    expect(summary.summaryLine).toContain("14 chunks");
    expect(summary.summaryLine).toContain("retrieve 42 ms");
    expect(summary.summaryLine).toContain("LLM 70.0 tok/s");
    expect(summary.summaryLine).toContain("Glossa 180 ms");
  });

  test("stage telemetry initializers, styles, and built-in sample KBs are valid", () => {
    const stages = createInitialRagStages();
    expect(Object.keys(stages)).toEqual(["ocr", "embed", "rerank", "llm", "translate"]);
    expect(stageBorderClass("running")).toContain("border-accent");
    expect(stageBorderClass("done")).toContain("border-emerald-brand");
    expect(stageDotClass("loading")).toContain("bg-metal-brand");
    expect(stageDotClass("error")).toContain("bg-red-500");

    expect(SAMPLE_KNOWLEDGE_BASES.length).toBeGreaterThanOrEqual(2);
    for (const kb of SAMPLE_KNOWLEDGE_BASES) {
      expect(kb.documents.length).toBeGreaterThanOrEqual(2);
      expect(kb.sampleQueries.length).toBeGreaterThanOrEqual(2);
    }
  });
});
