import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { CamPlusPlusEncoder } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/campplus_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/campplus_core_relaxed_bg.wasm");
const MODEL_PATH = resolve(
  import.meta.dir,
  "../../../../studio/public/models/campplus_voxceleb_i8.camp",
);

function makeSyntheticSpeaker(
  f0: number,
  f1: number,
  f2: number,
  f3: number,
  syllRate: number,
  durSec: number,
  phaseOffset = 0,
): Float32Array {
  const sr = 16_000;
  const n = Math.round(durSec * sr);
  const pcm = new Float32Array(n);
  let p0 = phaseOffset;
  let p1 = phaseOffset * 1.7;
  let p2 = phaseOffset * 2.3;
  let p3 = phaseOffset * 3.1;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const pitch = f0 + 10 * Math.sin(2 * Math.PI * 1.3 * t + phaseOffset);
    p0 += (2 * Math.PI * pitch) / sr;
    p1 += (2 * Math.PI * (f1 + 90 * Math.sin(2 * Math.PI * 2.1 * t))) / sr;
    p2 += (2 * Math.PI * (f2 + 160 * Math.cos(2 * Math.PI * 1.7 * t))) / sr;
    p3 += (2 * Math.PI * f3) / sr;
    const env = 0.25 + 0.75 * Math.pow(0.5 + 0.5 * Math.sin(2 * Math.PI * syllRate * t), 1.5);
    const sig =
      0.42 * Math.sin(p0) +
      0.24 * Math.sin(2 * p0) +
      0.18 * Math.sin(p1) +
      0.11 * Math.sin(p2) +
      0.05 * Math.sin(p3);
    pcm[i] = sig * env * 0.42;
  }
  return pcm;
}

function l2Norm(v: Float32Array): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

describe("CAM++ (.camp + WASM SIMD128 / Relaxed-SIMD)", () => {
  it("has a valid CAMP v1 per-channel INT8 binary header", () => {
    if (!existsSync(MODEL_PATH)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(MODEL_PATH));
    expect(bytes.byteLength).toBe(7_554_144);
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    expect(magic).toBe("CAMP");
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(dv.getUint16(4, true)).toBe(1); // version
    expect(dv.getUint16(6, true)).toBe(1); // PerChannelI8
    expect(dv.getUint16(8, true)).toBe(80); // feat_dim
    expect(dv.getUint16(10, true)).toBe(512); // emb_dim (WeSpeaker VoxCeleb)
    expect(dv.getUint16(12, true)).toBe(32); // m_channels
    expect(dv.getUint16(14, true)).toBe(128); // init_channels
    expect(dv.getUint16(16, true)).toBe(32); // growth_rate
    expect(dv.getUint16(18, true)).toBe(128); // bn_channels
    expect(dv.getUint16(20, true)).toBe(100); // seg_len
    expect(dv.getUint8(31)).toBe(3); // flags: transit_last_relu_bias | fcm_fp16
  });

  it("extracts unit-norm voiceprints and verifies same vs distinct signals in WASM", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(MODEL_PATH)) {
      return;
    }

    const encoder = await CamPlusPlusEncoder.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(MODEL_PATH)),
    });

    expect(encoder.sampleRate).toBe(16_000);
    expect(encoder.embeddingDim).toBe(512);

    const spkA1 = makeSyntheticSpeaker(115, 480, 1320, 2450, 3.4, 3.0, 0.0);
    const spkA2 = makeSyntheticSpeaker(116, 485, 1330, 2460, 3.5, 3.0, 0.8);
    const spkB = makeSyntheticSpeaker(265, 980, 2680, 3750, 5.1, 3.0, 1.4);

    const resA1 = encoder.extractEmbeddingWithStats(spkA1);
    const resA2 = encoder.extractEmbeddingWithStats(spkA2);
    const resB = encoder.extractEmbeddingWithStats(spkB);

    expect(resA1.embedding.length).toBe(512);
    expect(resA2.embedding.length).toBe(512);
    expect(resB.embedding.length).toBe(512);
    expect(Math.abs(l2Norm(resA1.embedding) - 1.0)).toBeLessThan(1e-4);
    expect(Math.abs(l2Norm(resB.embedding) - 1.0)).toBeLessThan(1e-4);

    const simSelf = encoder.cosineSimilarity(resA1.embedding, resA1.embedding);
    const simSame = encoder.cosineSimilarity(resA1.embedding, resA2.embedding);
    const simDiff = encoder.cosineSimilarity(resA1.embedding, resB.embedding);

    expect(simSelf).toBeGreaterThan(0.999);
    expect(simSame).toBeGreaterThan(0.9);
    expect(simDiff).toBeLessThan(simSame - 0.15);

    const ver = encoder.verify(spkA1, spkA2, 0.5);
    expect(ver.isSameSpeaker).toBe(true);
    expect(ver.similarity).toBeCloseTo(simSame, 4);

    encoder.dispose();
  });
});
