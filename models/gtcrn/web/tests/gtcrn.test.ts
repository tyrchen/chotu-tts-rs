import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  GTCRN_HOP_SAMPLES,
  GTCRN_SAMPLE_RATE,
  GtcrnDenoiser,
  computeRms,
  computeSnrDb,
} from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/gtcrn_core_bg.wasm");
const FP16_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/gtcrn_fp16.gtcrn");
const ZH_SAMPLE = resolve(import.meta.dir, "../../../../studio/public/samples/zh_demo.wav");

function readWav16k(path: string, maxSamples = 32_000): Float32Array {
  const buf = new Uint8Array(readFileSync(path));
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 12;
  let dataStart = 44;
  let dataLen = buf.length - 44;
  while (pos + 8 <= buf.length) {
    const id = String.fromCharCode(buf[pos]!, buf[pos + 1]!, buf[pos + 2]!, buf[pos + 3]!);
    const sz = dv.getUint32(pos + 4, true);
    if (id === "data") {
      dataStart = pos + 8;
      dataLen = sz;
      break;
    }
    pos += 8 + sz;
  }
  const n = Math.min(maxSamples, Math.floor(dataLen / 2));
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pcm[i] = dv.getInt16(dataStart + i * 2, true) / 32768.0;
  }
  return pcm;
}

/** Deterministic synthetic speech-like harmonic bursts (with quiet pauses) + broadband white noise. */
function makeNoisySpeech(
  clean: Float32Array,
  targetSnrDb: number,
  seedInit = 0x51a7c0de,
): Float32Array {
  let seed = seedInit >>> 0;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  const cleanRms = computeRms(clean);
  const noiseRms = cleanRms / Math.pow(10, targetSnrDb / 20);
  const scale = noiseRms * Math.sqrt(3);
  const noisy = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    noisy[i] = clean[i]! + nextRand() * scale;
  }
  return noisy;
}

function makeSyntheticSpeech(durationSec = 1.5): Float32Array {
  const n = Math.floor(durationSec * GTCRN_SAMPLE_RATE);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / GTCRN_SAMPLE_RATE;
    // Two voiced bursts separated by silence so noise-floor suppression is clearly measurable
    const env =
      (t >= 0.25 && t <= 0.75) || (t >= 0.95 && t <= 1.35)
        ? 0.5 - 0.5 * Math.cos(2 * Math.PI * ((t % 0.5) / 0.5))
        : 0.0;
    const f0 = 155 + 25 * Math.sin(2 * Math.PI * 2.2 * t);
    const sig =
      0.55 * Math.sin(2 * Math.PI * f0 * t) +
      0.3 * Math.sin(2 * Math.PI * 2 * f0 * t) +
      0.15 * Math.sin(2 * Math.PI * 3 * f0 * t) +
      0.08 * Math.sin(2 * Math.PI * 4 * f0 * t);
    out[i] = 0.22 * env * sig;
  }
  return out;
}

describe("GTCRN WASM SIMD128 Speech Enhancement", () => {
  it("validates converted GTCR v1 FP16 checkpoint header", () => {
    if (!existsSync(FP16_MODEL)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(FP16_MODEL));
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = String.fromCharCode(bytes[0]!, bytes[1]!, bytes[2]!, bytes[3]!);
    expect(magic).toBe("GTCR");
    expect(dv.getUint16(4, true)).toBe(1); // version 1
    expect(dv.getUint16(6, true)).toBe(1); // fp16
    expect(dv.getUint32(8, true)).toBe(GTCRN_SAMPLE_RATE);
    expect(dv.getUint16(12, true)).toBe(512);
    expect(dv.getUint16(14, true)).toBe(GTCRN_HOP_SAMPLES);
    expect(bytes.length).toBeGreaterThan(95_000);
    expect(bytes.length).toBeLessThan(115_000);
  });

  it("suppresses broadband white noise and improves SNR in WASM", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(FP16_MODEL)) {
      return;
    }
    const wasmBytes = new Uint8Array(readFileSync(WASM_PATH));
    const modelBytes = new Uint8Array(readFileSync(FP16_MODEL));
    const denoiser = await GtcrnDenoiser.create({ wasmUrl: wasmBytes, modelBytes });

    // 1. Real speech (when sample exists) or synthetic speech + 5 dB white noise
    const clean = existsSync(ZH_SAMPLE) ? readWav16k(ZH_SAMPLE) : makeSyntheticSpeech(1.5);
    const noisy = makeNoisySpeech(clean, 5.0);
    const inputSnr = computeSnrDb(clean, noisy);

    const res = denoiser.denoise(noisy);
    expect(res.pcm.length).toBe(noisy.length);
    for (let i = 0; i < res.pcm.length; i++) {
      expect(Number.isFinite(res.pcm[i]!)).toBe(true);
    }
    const outputSnr = computeSnrDb(clean, res.pcm);
    expect(outputSnr).toBeGreaterThan(inputSnr + 4.0);

    // 2. Pure broadband white noise floor drops substantially (>12 dB attenuation)
    const pureNoise = makeNoisySpeech(new Float32Array(GTCRN_SAMPLE_RATE), 0, 999);
    // Replace with unit-scale white noise (rms ~ 0.05)
    let seed = 42;
    for (let i = 0; i < pureNoise.length; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      pureNoise[i] = ((seed / 0xffffffff) * 2 - 1) * 0.08;
    }
    const noiseRes = denoiser.denoise(pureNoise);
    const inNoiseRms = computeRms(pureNoise.subarray(2048));
    const outNoiseRms = computeRms(noiseRes.pcm.subarray(2048));
    expect(outNoiseRms).toBeLessThan(inNoiseRms * 0.25);

    // 3. Streaming frame-by-frame matches denoise_pcm (shifted by 1 hop latency)
    denoiser.reset();
    const shortNoisy = noisy.subarray(0, GTCRN_HOP_SAMPLES * 8);
    const batch = denoiser.denoise(shortNoisy);
    denoiser.reset();
    denoiser.processFrame(shortNoisy.subarray(0, GTCRN_HOP_SAMPLES)); // prime
    let maxDiff = 0;
    for (let f = 1; f <= 8; f++) {
      const inp =
        f < 8
          ? shortNoisy.subarray(f * GTCRN_HOP_SAMPLES, (f + 1) * GTCRN_HOP_SAMPLES)
          : new Float32Array(GTCRN_HOP_SAMPLES);
      const out = denoiser.processFrame(inp);
      const ref = batch.pcm.subarray((f - 1) * GTCRN_HOP_SAMPLES, f * GTCRN_HOP_SAMPLES);
      for (let i = 0; i < GTCRN_HOP_SAMPLES; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(out[i]! - ref[i]!));
      }
    }
    expect(maxDiff).toBeLessThan(1e-6);
    denoiser.dispose();
  });
});
