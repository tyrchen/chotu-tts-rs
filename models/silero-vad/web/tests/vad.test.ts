import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { SileroVAD, VAD_CHUNK_SAMPLES, collectSpeechSegments } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/silero_vad_core_bg.wasm");
const FP16_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/silero_vad_v5_fp16.svad");
const I8_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/silero_vad_v5_i8.svad");
const ZH_SAMPLE = resolve(import.meta.dir, "../../../../studio/public/samples/zh_demo.wav");

function readWav16k(path: string): Float32Array {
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
  const n = dataLen / 2;
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pcm[i] = dv.getInt16(dataStart + i * 2, true) / 32768.0;
  }
  return pcm;
}

describe("Silero VAD v5 WASM SIMD128", () => {
  it("groups hysteresis speech segments cleanly", () => {
    const segs = collectSpeechSegments([0.05, 0.1, 0.85, 0.92, 0.78, 0.4, 0.9, 0.1, 0.1, 0.1, 0.1], {
      threshold: 0.5,
      negThreshold: 0.35,
      minSpeechMs: 96,
      minSilenceMs: 128,
    });
    expect(segs).toEqual([{ startMs: 64, endMs: 224 }]);
  });

  it("distinguishes silence from real Mandarin speech in WASM (FP16 & INT8)", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(FP16_MODEL) || !existsSync(ZH_SAMPLE)) {
      return;
    }
    const wasmBytes = new Uint8Array(readFileSync(WASM_PATH));
    const fp16Bytes = new Uint8Array(readFileSync(FP16_MODEL));
    const vad = await SileroVAD.create({ wasmUrl: wasmBytes, modelBytes: fp16Bytes });

    // 1. Silence stays near zero
    const silence = new Float32Array(VAD_CHUNK_SAMPLES * 32);
    const silRes = vad.analyze(silence);
    expect(Math.max(...silRes.probabilities)).toBeLessThan(0.1);
    expect(silRes.segments.length).toBe(0);

    // 2. Real Mandarin speech triggers strongly with high speedup
    const pcm = readWav16k(ZH_SAMPLE);
    const speechRes = vad.analyze(pcm);
    expect(Math.max(...speechRes.probabilities)).toBeGreaterThan(0.95);
    expect(speechRes.segments.length).toBeGreaterThanOrEqual(1);

    // 3. Streaming chunk-by-chunk matches batch buffer
    vad.reset();
    let maxStreamDiff = 0;
    for (let i = 0; i < speechRes.probabilities.length; i++) {
      const chunk = pcm.subarray(i * VAD_CHUNK_SAMPLES, (i + 1) * VAD_CHUNK_SAMPLES);
      const p = vad.processChunk(chunk);
      maxStreamDiff = Math.max(maxStreamDiff, Math.abs(p - speechRes.probabilities[i]!));
    }
    expect(maxStreamDiff).toBeLessThan(1e-6);
    vad.dispose();

    // 4. INT8 weights also load and detect speech
    if (existsSync(I8_MODEL)) {
      const vadI8 = await SileroVAD.create({
        wasmUrl: wasmBytes,
        modelBytes: new Uint8Array(readFileSync(I8_MODEL)),
      });
      const i8Res = vadI8.analyze(pcm);
      expect(Math.max(...i8Res.probabilities)).toBeGreaterThan(0.9);
      expect(i8Res.segments.length).toBeGreaterThanOrEqual(1);
      vadI8.dispose();
    }
  });
});
