import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { SmartTurnDetector } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/smart_turn_core_bg.wasm");
const Q4_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/smart_turn_v3_q4.sturn");

function makeSyntheticSpeech(durationSec: number, trailingPauseSec: number): Float32Array {
  const sr = 16_000;
  const total = Math.round((durationSec + trailingPauseSec) * sr);
  const speechSamples = Math.round(durationSec * sr);
  const pcm = new Float32Array(total);
  for (let i = 0; i < speechSamples; i++) {
    const t = i / sr;
    const f0 = 145 - 25 * (t / Math.max(durationSec, 0.1));
    const syllEnv = 0.5 + 0.5 * Math.sin(2 * Math.PI * 3.8 * t);
    const sig =
      0.45 * Math.sin(2 * Math.PI * f0 * t) +
      0.28 * Math.sin(2 * Math.PI * 520 * t) +
      0.16 * Math.sin(2 * Math.PI * 1450 * t);
    pcm[i] = sig * syllEnv * 0.4;
  }
  return pcm;
}

describe("Smart Turn v3 (.sturn + WASM SIMD128)", () => {
  it("has a valid converted STRN v1 Q4 binary header and exact size", () => {
    if (!existsSync(Q4_MODEL)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(Q4_MODEL));
    expect(bytes.byteLength).toBe(5_647_264);
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    expect(magic).toBe("STRN");
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(dv.getUint16(4, true)).toBe(1); // version
    expect(dv.getUint16(6, true)).toBe(3); // Q4Group64
    expect(dv.getUint16(8, true)).toBe(80); // n_mels
    expect(dv.getUint16(10, true)).toBe(800); // max_frames
    expect(dv.getUint16(12, true)).toBe(384); // hidden
    expect(dv.getUint16(14, true)).toBe(4); // num_layers
    expect(dv.getUint16(16, true)).toBe(6); // num_heads
    expect(dv.getUint16(18, true)).toBe(1536); // intermediate
    expect(dv.getUint16(20, true)).toBe(256); // pool_hidden
    expect(dv.getUint16(22, true)).toBe(64); // cls_hidden
  });

  it("predicts finite turn-completion probabilities in [0, 1] via WASM", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(Q4_MODEL)) {
      return;
    }
    const detector = await SmartTurnDetector.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      modelBytes: new Uint8Array(readFileSync(Q4_MODEL)),
    });

    expect(detector.sampleRate).toBe(16_000);
    expect(detector.maxSamples).toBe(128_000);

    const silence = new Float32Array(32_000);
    const completeSpeech = makeSyntheticSpeech(2.2, 0.9);
    const unfinishedSpeech = makeSyntheticSpeech(2.5, 0.0);

    const mel = detector.extractMel(completeSpeech);
    expect(mel.length).toBe(80 * 800);
    expect(Number.isFinite(mel[0])).toBe(true);
    expect(Number.isFinite(mel[mel.length - 1])).toBe(true);

    const pSil = detector.predictPcm(silence);
    const pComp = detector.predictPcm(completeSpeech);
    const pCompMel = detector.predictMel(mel);
    const pUnfin = detector.predictPcm(unfinishedSpeech);

    for (const p of [pSil, pComp, pCompMel, pUnfin]) {
      expect(Number.isFinite(p)).toBe(true);
      expect(p).toBeGreaterThanOrEqual(0.0);
      expect(p).toBeLessThanOrEqual(1.0);
    }
    expect(Math.abs(pComp - pCompMel)).toBeLessThan(1e-5);

    const res = detector.detect(completeSpeech, 0.5);
    expect(res.probability).toBeCloseTo(pComp, 5);
    expect(res.isComplete).toBe(pComp >= 0.5);
    expect(res.latencyMs).toBeGreaterThanOrEqual(0);

    detector.dispose();
  });
});
