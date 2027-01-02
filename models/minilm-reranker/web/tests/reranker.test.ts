import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { MiniLmReranker } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/minilm_reranker_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/minilm_reranker_core_relaxed_bg.wasm");
const Q4_MODEL = resolve(
  import.meta.dir,
  "../../../../studio/public/models/minilm_l6_reranker_q4.rerank",
);

const VERIFY_QUERY = "How does WebAssembly SIMD accelerate browser AI inference?";
const VERIFY_DOCS = [
  "WebAssembly SIMD128 and Relaxed-SIMD vectorize 4-wide float32 and 16-wide int8 dot products directly in the browser, accelerating neural network matrix multiplications without plugins.",
  "Running machine learning models locally in browsers using Rust compiled to WebAssembly avoids server round-trips and keeps user data private.",
  "WebAssembly is a portable binary instruction format for a stack-based virtual machine designed as a compilation target for programming languages.",
  "To make fluffy scrambled eggs, whisk the eggs with a pinch of salt and cook slowly over low heat in a buttered non-stick skillet.",
  "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, extending from the Arctic Ocean in the north to the Southern Ocean in the south.",
];

// PyTorch FP32 reference logits verified by models/minilm-reranker/tools/convert_minilm.py
const FP32_REF_LOGITS = [3.5619, -4.9218, -2.9035, -11.4202, -11.4624];

function pearson(a: readonly number[], b: readonly number[]): number {
  const n = a.length;
  const meanA = a.reduce((s, v) => s + v, 0) / n;
  const meanB = b.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let da2 = 0;
  let db2 = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i]! - meanA;
    const db = b[i]! - meanB;
    num += da * db;
    da2 += da * da;
    db2 += db * db;
  }
  return num / Math.sqrt(da2 * db2);
}

describe("MiniLM-L-6-v2 Cross-Encoder Reranker WASM", () => {
  it("ranks the relevant passage #1 with strong margin and >=0.99 FP32 logit correlation", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(Q4_MODEL)) {
      return;
    }
    const reranker = await MiniLmReranker.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(Q4_MODEL)),
    });

    const ids = reranker.tokenizePair(VERIFY_QUERY, VERIFY_DOCS[0]!, 256);
    expect(ids[0]).toBe(101); // [CLS]
    expect(ids[ids.length - 1]).toBe(102); // [SEP]

    // Warmup
    const single0 = reranker.score(VERIFY_QUERY, VERIFY_DOCS[0]!, 256);

    // Timed batch rerank
    const t0 = performance.now();
    const logits = reranker.rerankLogits(VERIFY_QUERY, VERIFY_DOCS, 256);
    const batchMs = performance.now() - t0;
    const msPerPair = batchMs / VERIFY_DOCS.length;

    expect(logits.length).toBe(VERIFY_DOCS.length);
    expect(Math.abs(logits[0]! - single0)).toBeLessThan(1e-4);

    const corr = pearson(FP32_REF_LOGITS, Array.from(logits));
    expect(corr).toBeGreaterThanOrEqual(0.99);

    const ranked = reranker.rerank(VERIFY_QUERY, VERIFY_DOCS, 256);
    expect(ranked[0]!.index).toBe(0);
    expect(ranked[0]!.rank).toBe(1);
    expect(ranked[0]!.logit).toBeGreaterThan(2.5);
    expect(ranked[0]!.score).toBeGreaterThan(0.9);
    // Strong margin over distractors
    expect(ranked[0]!.logit).toBeGreaterThan(ranked[1]!.logit + 4.0);
    expect(ranked[ranked.length - 1]!.logit).toBeLessThan(-9.0);
    expect(ranked[ranked.length - 1]!.score).toBeLessThan(0.01);

    // Exact FP32 ranking order: [0, 2, 1, 3, 4]
    expect(ranked.map((r) => r.index)).toEqual([0, 2, 1, 3, 4]);

    console.info(
      `[minilm-reranker-web] caps=${JSON.stringify(reranker.capabilities)} corr=${corr.toFixed(6)} batch=${batchMs.toFixed(1)}ms (${msPerPair.toFixed(1)} ms/pair)`,
    );

    reranker.dispose();
  });
});
