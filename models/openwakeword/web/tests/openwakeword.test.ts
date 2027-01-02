import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { OWW_CHUNK_SAMPLES, OWW_SAMPLE_RATE, OpenWakeWord } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/openwakeword_core_bg.wasm");
const MODEL_PATH =
  process.env.OWW_MODEL_PATH ??
  resolve(import.meta.dir, "../../../../studio/public/models/openwakeword_v01_i8.oww");
const EN_SAMPLE = resolve(
  import.meta.dir,
  "../../../../studio/public/samples/en_demo.wav",
);

function readWav16k(path: string): Float32Array {
  const buf = new Uint8Array(readFileSync(path));
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 12;
  let dataStart = 44;
  let dataLen = buf.length - 44;
  while (pos + 8 <= buf.length) {
    const id = String.fromCharCode(
      buf[pos]!,
      buf[pos + 1]!,
      buf[pos + 2]!,
      buf[pos + 3]!,
    );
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

describe("OpenWakeWord WASM SIMD128", () => {
  it("exports expected 16 kHz / 80 ms streaming constants", () => {
    expect(OWW_SAMPLE_RATE).toBe(16_000);
    expect(OWW_CHUNK_SAMPLES).toBe(1280);
  });

  it("loads OWW1 INT8 checkpoint and rejects silence & unrelated speech", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(MODEL_PATH)) {
      return;
    }
    const wasmBytes = new Uint8Array(readFileSync(WASM_PATH));
    const modelBytes = new Uint8Array(readFileSync(MODEL_PATH));
    const oww = await OpenWakeWord.create({ wasmUrl: wasmBytes, modelBytes });

    expect(oww.wakeWords).toEqual(["hey_jarvis", "alexa", "hey_mycroft"]);

    // 1. Silence produces near-zero scores across all wake-word heads
    const silence = new Float32Array(OWW_SAMPLE_RATE * 2);
    const silRes = oww.analyze(silence);
    for (const s of silRes.scores) {
      expect(s.score).toBeLessThan(0.1);
    }
    expect(silRes.detected).toBeNull();

    // 2. Unrelated English demo speech does not false-trigger any wake word
    if (existsSync(EN_SAMPLE)) {
      const enPcm = readWav16k(EN_SAMPLE);
      const enRes = oww.analyze(enPcm);
      for (const s of enRes.scores) {
        expect(s.score).toBeLessThan(0.2);
      }
    }

    // 3. Streaming arbitrary chunk sizes matches full-buffer timeline deterministically
    oww.reset();
    const probe = new Float32Array(OWW_CHUNK_SAMPLES * 4);
    const full = oww.processTimeline(probe);
    expect(full.length).toBe(4 * oww.wakeWords.length);

    oww.reset();
    const streamed: number[] = [];
    for (let i = 0; i < probe.length; i += 512) {
      const part = oww.processTimeline(probe.subarray(i, Math.min(probe.length, i + 512)));
      for (let j = 0; j < part.length; j++) streamed.push(part[j]!);
    }
    expect(streamed.length).toBe(full.length);
    for (let i = 0; i < full.length; i++) {
      expect(Math.abs(streamed[i]! - full[i]!)).toBeLessThan(1e-6);
    }

    oww.dispose();
  });
});
