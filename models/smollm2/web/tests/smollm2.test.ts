import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { SmolLm2 } from "../src/index";

const SIMD_WASM = resolve(import.meta.dir, "../wasm/smollm2_core_bg.wasm");
const RELAXED_WASM = resolve(import.meta.dir, "../wasm/smollm2_core_relaxed_bg.wasm");

function findModelPath(): string | null {
  const candidates = [
    resolve(import.meta.dir, "../../../../studio/public/models/smollm2_135m_instruct_q4.sllm"),
    resolve(
      import.meta.dir,
      "../../../../../tensa-zoo/studio/public/models/smollm2_135m_instruct_q4.sllm",
    ),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

describe("SmolLM2-135M-Instruct WASM Chat LLM (Q4 4-Row Packed SDOT + GQA)", () => {
  it("answers real instructions in ChatML format and reports relaxed-simd tok/s", async () => {
    const modelPath = findModelPath();
    if (!existsSync(SIMD_WASM) || !modelPath) {
      return;
    }

    const modelBytes = new Uint8Array(readFileSync(modelPath));
    const simdBytes = new Uint8Array(readFileSync(SIMD_WASM));
    const relaxedBytes = existsSync(RELAXED_WASM)
      ? new Uint8Array(readFileSync(RELAXED_WASM))
      : undefined;

    await expect(
      SmolLm2.create({
        backend: "webgpu",
        wasmUrl: simdBytes,
        relaxedWasmUrl: relaxedBytes,
        modelBytes,
      }),
    ).rejects.toThrow(/WebGPU/i);

    const llm = await SmolLm2.create({
      backend: "auto",
      wasmUrl: simdBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes,
    });

    expect(llm.vocabSize).toBe(49152);
    expect(llm.bosTokenId).toBe(1);
    expect(llm.eosTokenId).toBe(2);

    // 1. Capital of France
    const q1 = await llm.chatStream("What is the capital of France?", {
      maxNewTokens: 48,
      temperature: 0,
      topK: 1,
      seed: 42,
    });
    expect(q1.reply).toContain("Paris");
    expect(q1.tokensPerSec).toBeGreaterThan(2);
    console.log(
      `[SmolLM2 ${q1.backend}] Q1 prefill=${q1.prefillMs.toFixed(1)}ms decode=${q1.decodeMs.toFixed(1)}ms tokens=${q1.generatedIds.length} speed=${q1.tokensPerSec.toFixed(2)} tok/s`,
    );
    console.log(`[SmolLM2 Q1] ${q1.reply}`);

    // 2. Multi-turn follow-up on active KV-cache
    const q1Followup = await llm.chatStream("What famous tower is located there?", {
      continueConversation: true,
      maxNewTokens: 48,
      temperature: 0,
      topK: 1,
      seed: 42,
    });
    expect(q1Followup.reply.length).toBeGreaterThan(10);
    console.log(
      `[SmolLM2 ${q1Followup.backend}] Q1-turn2 prefill=${q1Followup.prefillMs.toFixed(1)}ms decode=${q1Followup.decodeMs.toFixed(1)}ms tokens=${q1Followup.generatedIds.length} speed=${q1Followup.tokensPerSec.toFixed(2)} tok/s`,
    );
    console.log(`[SmolLM2 Q1-turn2] ${q1Followup.reply}`);

    // 3. Explain Rust in one sentence
    const q2 = await llm.chatStream("Explain what Rust is in one sentence.", {
      maxNewTokens: 64,
      temperature: 0,
      topK: 1,
      seed: 42,
    });
    expect(q2.reply.trim().length).toBeGreaterThan(20);
    console.log(
      `[SmolLM2 ${q2.backend}] Q2 prefill=${q2.prefillMs.toFixed(1)}ms decode=${q2.decodeMs.toFixed(1)}ms tokens=${q2.generatedIds.length} speed=${q2.tokensPerSec.toFixed(2)} tok/s`,
    );
    console.log(`[SmolLM2 Q2] ${q2.reply}`);

    llm.dispose();
  });
});
