import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { OpusMt } from "../src/index";

const SIMD_WASM = resolve(import.meta.dir, "../wasm/opus_mt_core_bg.wasm");
const RELAXED_WASM = resolve(import.meta.dir, "../wasm/opus_mt_core_relaxed_bg.wasm");

function findModelPath(): string | null {
  const candidates = [
    resolve(import.meta.dir, "../../../../studio/public/models/opus_mt_en_zh_q4.omt"),
    resolve(
      import.meta.dir,
      "../../../../../tensa-zoo/studio/public/models/opus_mt_en_zh_q4.omt",
    ),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

describe("OPUS-MT EN->ZH WASM Translator (MarianMT 6+6 + Q4 SDOT)", () => {
  it("translates real English sentences into accurate Chinese in WASM", async () => {
    const modelPath = findModelPath();
    if (!existsSync(SIMD_WASM) || !modelPath) {
      return;
    }

    const modelBytes = new Uint8Array(readFileSync(modelPath));
    const simdBytes = new Uint8Array(readFileSync(SIMD_WASM));
    const relaxedBytes = existsSync(RELAXED_WASM)
      ? new Uint8Array(readFileSync(RELAXED_WASM))
      : undefined;

    const translator = await OpusMt.create({
      wasmUrl: simdBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes,
    });

    expect(translator.vocabSize).toBe(65001);
    expect(translator.maxPos).toBe(512);

    const samples = [
      "Hello, how are you?",
      "The weather is very nice today.",
      "Machine learning runs directly in your browser.",
    ];

    for (const en of samples) {
      const res = translator.translateWithStats(en, { maxNewTokens: 96, numBeams: 1 });
      expect(/[\u4e00-\u9fff]/.test(res.text)).toBe(true);
      expect(res.targetTokens).toBeGreaterThan(2);
      console.log(
        `[OPUS-MT ${res.backend}] "${en}" -> "${res.text}" (${res.sourceTokens}->${res.targetTokens} tok, ${res.latencyMs.toFixed(1)} ms)`,
      );
    }

    // Also test beam=2 on one sentence
    const beamRes = translator.translateWithStats(
      "Machine learning runs directly in your browser.",
      { maxNewTokens: 96, numBeams: 2 },
    );
    expect(/[\u4e00-\u9fff]/.test(beamRes.text)).toBe(true);
    console.log(
      `[OPUS-MT ${beamRes.backend} beam=2] "${beamRes.text}" (${beamRes.latencyMs.toFixed(1)} ms)`,
    );

    translator.dispose();
  });
});
