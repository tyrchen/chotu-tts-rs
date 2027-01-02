import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { MoonshineModel } from "../src/index";

const SIMD_WASM = resolve(import.meta.dir, "../wasm/moonshine_tiny_core_bg.wasm");
const RELAXED_WASM = resolve(import.meta.dir, "../wasm/moonshine_tiny_core_relaxed_bg.wasm");

function findModelPath(): string | null {
  const candidates = [
    resolve(import.meta.dir, "../../../../studio/public/models/moonshine_tiny_q4.mshn"),
    resolve(
      import.meta.dir,
      "../../../../../tensa-zoo/studio/public/models/moonshine_tiny_q4.mshn",
    ),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

function readWavMono16k(path: string): Float32Array {
  const buf = readFileSync(path);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 12;
  let channels = 1;
  let bitsPerSample = 16;
  while (pos + 8 <= buf.byteLength) {
    const id = buf.subarray(pos, pos + 4).toString("ascii");
    const len = dv.getUint32(pos + 4, true);
    pos += 8;
    if (pos + len > buf.byteLength) break;
    if (id === "fmt " && len >= 16) {
      channels = dv.getUint16(pos + 2, true);
      bitsPerSample = dv.getUint16(pos + 14, true);
    } else if (id === "data" && bitsPerSample === 16) {
      const frames = Math.floor(len / (2 * channels));
      const pcm = new Float32Array(frames);
      for (let i = 0; i < frames; i++) {
        pcm[i] = dv.getInt16(pos + i * 2 * channels, true) / 32768.0;
      }
      return pcm;
    }
    pos += len + (len & 1);
  }
  throw new Error(`Invalid 16-bit PCM WAV: ${path}`);
}

describe("Moonshine-Tiny 27M English ASR WASM Engine", () => {
  it("transcribes real English speech accurately in WebAssembly", async () => {
    const modelPath = findModelPath();
    if (!existsSync(SIMD_WASM) || !modelPath) {
      return;
    }

    const modelBytes = new Uint8Array(readFileSync(modelPath));
    const simdBytes = new Uint8Array(readFileSync(SIMD_WASM));
    const relaxedBytes = existsSync(RELAXED_WASM)
      ? new Uint8Array(readFileSync(RELAXED_WASM))
      : undefined;

    const asr = await MoonshineModel.create({
      wasmUrl: simdBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes,
    });

    expect(asr.sampleRate).toBe(16000);
    expect(asr.vocabSize).toBe(32768);
    expect(asr.maxPos).toBe(194);

    // Verify short silence returns empty string without error
    expect(asr.transcribe(new Float32Array(128))).toBe("");

    // Test built-in English sample
    const sampleWav = resolve(import.meta.dir, "../../../../studio/public/samples/en_demo.wav");
    if (existsSync(sampleWav)) {
      const pcm = readWavMono16k(sampleWav);
      const res = asr.transcribeWithStats(pcm);
      expect(res.text.length).toBeGreaterThan(5);
      expect(res.encoderFrames).toBeGreaterThan(0);
      console.log(
        `[Moonshine ${res.backend}] en_demo.wav (${res.audioSec.toFixed(2)}s): "${res.text}" (${res.tokenCount} tok, ${res.latencyMs.toFixed(1)} ms, RTF=${res.rtf.toFixed(3)}, ${res.xrt.toFixed(1)}x RT)`,
      );
    }

    // Test generated English speech WAV if present
    if (existsSync("/tmp/mshn_test.wav")) {
      const pcm = readWavMono16k("/tmp/mshn_test.wav");
      const res = asr.transcribeWithStats(pcm);
      const lower = res.text.toLowerCase();
      console.log(
        `[Moonshine ${res.backend}] mshn_test.wav (${res.audioSec.toFixed(2)}s): "${res.text}" (${res.tokenCount} tok, ${res.latencyMs.toFixed(1)} ms, RTF=${res.rtf.toFixed(3)}, ${res.xrt.toFixed(1)}x RT)`,
      );
      expect(lower).toContain("quick");
      expect(lower).toContain("brown");
      expect(lower).toContain("fox");
      expect(lower).toContain("lazy");
      expect(lower).toContain("dog");
    }

    asr.dispose();
  });
});
