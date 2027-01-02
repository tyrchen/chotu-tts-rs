import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { TinyStories } from "../src/index";

const SIMD_WASM = resolve(import.meta.dir, "../wasm/tinystories_core_bg.wasm");
const RELAXED_WASM = resolve(import.meta.dir, "../wasm/tinystories_core_relaxed_bg.wasm");

function findModelPath(): string | null {
  const candidates = [
    resolve(import.meta.dir, "../../../../studio/public/models/tinystories_33m_q4.tllm"),
    resolve(
      import.meta.dir,
      "../../../../../tensa-zoo/studio/public/models/tinystories_33m_q4.tllm",
    ),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

describe("TinyStories-33M WASM Causal LM (Q4 SDOT + KV-Cache)", () => {
  it("auto-selects relaxed-simd and streams a coherent English story", async () => {
    const modelPath = findModelPath();
    if (!existsSync(SIMD_WASM) || !modelPath) {
      return;
    }

    const modelBytes = new Uint8Array(readFileSync(modelPath));
    const simdBytes = new Uint8Array(readFileSync(SIMD_WASM));
    const relaxedBytes = existsSync(RELAXED_WASM)
      ? new Uint8Array(readFileSync(RELAXED_WASM))
      : undefined;

    const model = await TinyStories.create({
      wasmUrl: simdBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes,
    });

    expect(model.vocabSize).toBe(50257);
    expect(model.maxPos).toBe(2048);
    expect(model.eosTokenId).toBe(50256);

    const streamedPieces: string[] = [];
    const dogRes = await model.generateStream(
      "Once upon a time, a little dog",
      { maxNewTokens: 48, temperature: 0, topK: 1, seed: 42 },
      (ev) => {
        streamedPieces.push(ev.tokenText);
      },
    );

    expect(streamedPieces.length).toBeGreaterThan(20);
    expect(dogRes.generatedIds.length).toBe(streamedPieces.length);
    expect(dogRes.text).toStartWith("Once upon a time, a little dog");
    expect(dogRes.continuation.trim().length).toBeGreaterThan(40);
    expect(dogRes.tokensPerSec).toBeGreaterThan(5);

    // Check greedy reference alignment on Lily prompt
    const lilyStory = model.generate(
      "Once upon a time, there was a little girl named Lily. She",
      { maxNewTokens: 24, temperature: 0, topK: 1, seed: 42 },
    );
    expect(lilyStory).toStartWith(
      "Once upon a time, there was a little girl named Lily. She loved to play outside",
    );

    console.log(
      `[TinyStories ${dogRes.backend}] prefill=${dogRes.prefillMs.toFixed(1)}ms decode=${dogRes.decodeMs.toFixed(1)}ms tokens=${dogRes.generatedIds.length} speed=${dogRes.tokensPerSec.toFixed(2)} tok/s`,
    );
    console.log(`[TinyStories story] ${dogRes.text}`);

    model.dispose();
  });
});
