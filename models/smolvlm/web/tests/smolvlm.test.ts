import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { SmolVlmModel } from "../src/index";

const SIMD_WASM = resolve(import.meta.dir, "../wasm/smolvlm_core_bg.wasm");
const RELAXED_WASM = resolve(import.meta.dir, "../wasm/smolvlm_core_relaxed_bg.wasm");

function findModelPath(): string | null {
  const candidates = [
    resolve(import.meta.dir, "../../../../studio/public/models/smolvlm_256m_q4.svlm"),
    resolve(
      import.meta.dir,
      "../../../../../tensa-zoo/studio/public/models/smolvlm_256m_q4.svlm",
    ),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

function makeRedAppleScene(w: number, h: number): Uint8Array {
  const rgba = new Uint8Array(w * h * 4);
  const cx = w * 0.5;
  const cy = h * 0.55;
  const rad = Math.min(w, h) * 0.28;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      let r = 242;
      let g = 242;
      let b = 236;
      const dx = x - cx;
      const dy = y - cy;
      const dist = Math.hypot(dx, dy);
      if (dist < rad) {
        const shade = 1.0 - 0.35 * (dist / rad);
        r = Math.max(0, Math.min(255, Math.round(225 * shade)));
        g = Math.max(0, Math.min(255, Math.round(28 * shade)));
        b = Math.max(0, Math.min(255, Math.round(26 * shade)));
      }
      if (Math.abs(x - cx) < w * 0.018 && y < cy - rad * 0.85 && y > cy - rad * 1.35) {
        r = 96;
        g = 62;
        b = 32;
      }
      const lx = (x - (cx + rad * 0.32)) / (rad * 0.38);
      const ly = (y - (cy - rad * 1.15)) / (rad * 0.16);
      if (lx * lx + ly * ly < 1.0) {
        r = 44;
        g = 158;
        b = 56;
      }
      rgba[i] = r;
      rgba[i + 1] = g;
      rgba[i + 2] = b;
      rgba[i + 3] = 255;
    }
  }
  return rgba;
}

describe("SmolVLM-256M-Instruct WASM VQA (12L SigLIP-512 + 4x4 Pixel-Shuffle + 30L Llama GQA)", () => {
  it(
    "streams coherent English VQA description via WasmSmolVlmLoader and reports vision ms + decode tok/s",
    async () => {
      const modelPath = findModelPath();
      if (!existsSync(SIMD_WASM) || !modelPath) {
        return;
      }

      const modelBytes = new Uint8Array(readFileSync(modelPath));
      const simdBytes = new Uint8Array(readFileSync(SIMD_WASM));
      const relaxedBytes = existsSync(RELAXED_WASM)
        ? new Uint8Array(readFileSync(RELAXED_WASM))
        : undefined;

      const progressEvents: number[] = [];
      const vlm = await SmolVlmModel.create({
        wasmUrl: simdBytes,
        relaxedWasmUrl: relaxedBytes,
        modelBytes,
        onProgress: (p) => progressEvents.push(p.loaded),
      });

      expect(vlm.vocabSize).toBe(49280);
      expect(vlm.imageSize).toBe(512);
      expect(vlm.visualTokenCount).toBe(64);
      expect(vlm.textHidden).toBe(576);
      expect(vlm.bosTokenId).toBe(1);
      expect(vlm.eosTokenId).toBe(49279);
      expect(vlm.imageTokenId).toBe(49190);
      expect(progressEvents.length).toBeGreaterThan(0);

      const rgba = makeRedAppleScene(256, 256);
      let streamedSteps = 0;
      const res = await vlm.askStream(
        rgba,
        256,
        256,
        "Describe this image in one sentence.",
        () => {
          streamedSteps += 1;
        },
        {
          maxNewTokens: 48,
          temperature: 0,
          topK: 1,
          seed: 42,
        },
      );

      expect(streamedSteps).toBeGreaterThan(4);
      expect(res.visualTokens.length).toBe(64 * 576);
      expect(res.answer.length).toBeGreaterThan(12);
      const lower = res.answer.toLowerCase();
      expect(
        lower.includes("red") ||
          lower.includes("apple") ||
          lower.includes("green") ||
          lower.includes("circle"),
      ).toBe(true);
      expect(res.tokensPerSec).toBeGreaterThan(1);

      console.log(
        `[SmolVLM ${res.backend}] Q1 vision=${res.visionMs.toFixed(1)}ms prefill=${res.prefillMs.toFixed(1)}ms decode=${res.decodeMs.toFixed(1)}ms tokens=${res.generatedIds.length} speed=${res.tokensPerSec.toFixed(2)} tok/s`,
      );
      console.log(`[SmolVLM Q1] ${res.answer}`);

      // Second question reusing cached visual tokens (0 ms vision encode!)
      const res2 = await vlm.ask(
        rgba,
        256,
        256,
        "What is the main color of the object in the center?",
        {
          visualTokens: res.visualTokens,
          maxNewTokens: 32,
          temperature: 0,
          topK: 1,
          seed: 42,
        },
      );
      expect(res2.visionMs).toBe(0);
      expect(res2.answer.toLowerCase()).toContain("red");
      console.log(
        `[SmolVLM ${res2.backend}] Q2 (cached vision) prefill=${res2.prefillMs.toFixed(1)}ms decode=${res2.decodeMs.toFixed(1)}ms tokens=${res2.generatedIds.length} speed=${res2.tokensPerSec.toFixed(2)} tok/s`,
      );
      console.log(`[SmolVLM Q2] ${res2.answer}`);

      vlm.reset();
      expect(vlm.cachedLen).toBe(0);
      vlm.dispose();
    },
    120_000,
  );
});
