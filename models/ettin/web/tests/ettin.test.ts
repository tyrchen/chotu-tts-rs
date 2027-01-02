import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { EttinModel } from "../src/index";

const SIMD_WASM = resolve(import.meta.dir, "../wasm/ettin_core_bg.wasm");
const RELAXED_WASM = resolve(import.meta.dir, "../wasm/ettin_core_relaxed_bg.wasm");
const ETIN_MODEL = resolve(
  import.meta.dir,
  "../../../../studio/public/models/ettin_encoder_17m_q4.ettin",
);

describe("Ettin-Encoder-17M WASM ModernBERT (Fill-Mask + Embeddings)", () => {
  it("predicts Paris for France capital [MASK] and ranks related sentences highest", async () => {
    if (!existsSync(SIMD_WASM) || !existsSync(ETIN_MODEL)) {
      return;
    }

    const modelBytes = new Uint8Array(readFileSync(ETIN_MODEL));
    const simdBytes = new Uint8Array(readFileSync(SIMD_WASM));
    const relaxedBytes = existsSync(RELAXED_WASM)
      ? new Uint8Array(readFileSync(RELAXED_WASM))
      : undefined;

    const model = await EttinModel.create({
      wasmUrl: simdBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes,
    });

    expect(model.hiddenSize).toBe(256);
    expect(model.vocabSize).toBe(50368);
    expect(model.numLayers).toBe(7);

    // 1. Fill-Mask check
    const tMask0 = performance.now();
    const francePreds = model.fillMask("The capital of France is [MASK].", 5);
    const maskMs = performance.now() - tMask0;

    expect(francePreds.length).toBe(5);
    const top3Tokens = francePreds.slice(0, 3).map((p) => p.token.trim());
    expect(top3Tokens).toContain("Paris");
    expect(francePreds[0]!.token.trim()).toBe("Paris");
    expect(francePreds[0]!.filled).toBe("The capital of France is Paris.");
    expect(francePreds[0]!.score).toBeGreaterThan(0.2);

    const rustPreds = model.fillMask(
      "Rust is a fast and memory safe programming [MASK].",
      5,
    );
    expect(rustPreds[0]!.token.trim()).toBe("language");

    // 2. Semantic sentence embeddings check
    const tEmb0 = performance.now();
    const ranked = model.rank(
      "WebAssembly allows Rust programs to run at near-native speed in the browser.",
      [
        "Fresh basil, ripe tomatoes, and mozzarella make a classic Italian caprese salad.",
        "Compiling Rust to WASM enables fast local client-side execution inside browsers.",
        "Central banks raised interest rates to curb inflation across global bond markets.",
      ],
      128,
    );
    const embBatchMs = performance.now() - tEmb0;

    expect(ranked[0]!.index).toBe(1);
    expect(ranked[0]!.score).toBeGreaterThan(ranked[1]!.score);
    expect(ranked[0]!.score).toBeGreaterThan(ranked[2]!.score);

    // 3. Long sequence (>140 tokens) exercising local sliding window=128
    const longText = (
      "ModernBERT alternates global attention on every third layer with local sliding window " +
      "attention of size 128 on intermediate layers using rotary positional embeddings and " +
      "GeGLU feed-forward blocks. "
    ).repeat(6);
    const longIds = model.tokenize(longText, 256);
    expect(longIds.length).toBeGreaterThan(140);
    const longVec = model.embed(longText, 256);
    expect(longVec.length).toBe(256);
    let normSq = 0;
    for (let i = 0; i < longVec.length; i++) {
      normSq += longVec[i]! * longVec[i]!;
    }
    expect(Math.abs(normSq - 1.0)).toBeLessThan(1e-4);

    console.log(
      `[Ettin ${model.backend}] fillMask=${maskMs.toFixed(1)}ms embed(4 sents)=${embBatchMs.toFixed(1)}ms (~${(embBatchMs / 4).toFixed(1)}ms/sent)`,
    );
    console.log(
      `[Ettin Top-5] ${francePreds.map((p) => `${JSON.stringify(p.token)}(${(p.score * 100).toFixed(1)}%)`).join(", ")}`,
    );

    model.dispose();
  });
});
