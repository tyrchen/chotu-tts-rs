import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { CedTinyClassifier } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/ced_tiny_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/ced_tiny_core_relaxed_bg.wasm");
const MODEL_PATH = resolve(import.meta.dir, "../../../../studio/public/models/ced_tiny_q4.ced");
const EN_WAV_PATH = resolve(import.meta.dir, "../../../../studio/public/samples/en_demo.wav");
const ZH_WAV_PATH = resolve(import.meta.dir, "../../../../studio/public/samples/zh_demo.wav");

function readWav16kPcm(path: string): Float32Array {
  const buf = readFileSync(path);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  // Locate "data" chunk cleanly in standard RIFF WAV headers
  let offset = 12;
  while (offset + 8 <= buf.byteLength) {
    const id = String.fromCharCode(buf[offset], buf[offset + 1], buf[offset + 2], buf[offset + 3]);
    const size = dv.getUint32(offset + 4, true);
    if (id === "data") {
      const n = Math.floor(size / 2);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        out[i] = dv.getInt16(offset + 8 + i * 2, true) / 32768;
      }
      return out;
    }
    offset += 8 + size + (size & 1);
  }
  throw new Error(`No data chunk found in WAV: ${path}`);
}

function makeSineTone(freqHz: number, durSec: number, amp = 0.3): Float32Array {
  const sr = 16_000;
  const n = Math.round(durSec * sr);
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pcm[i] = amp * Math.sin((2 * Math.PI * freqHz * i) / sr);
  }
  return pcm;
}

function makePianoChord(durSec: number): Float32Array {
  const sr = 16_000;
  const n = Math.round(durSec * sr);
  const pcm = new Float32Array(n);
  // C major arpeggio + chord (C4, E4, G4, C5) with percussive exponential envelope
  const notes = [
    { start: 0.0, freq: 261.63 },
    { start: 0.35, freq: 329.63 },
    { start: 0.7, freq: 392.0 },
    { start: 1.05, freq: 523.25 },
  ];
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let s = 0;
    for (const note of notes) {
      if (t >= note.start) {
        const dt = t - note.start;
        const env = Math.exp(-2.4 * dt) * Math.min(1, dt / 0.01);
        s +=
          env *
          (0.55 * Math.sin(2 * Math.PI * note.freq * dt) +
            0.28 * Math.sin(2 * Math.PI * 2 * note.freq * dt) +
            0.12 * Math.sin(2 * Math.PI * 3 * note.freq * dt));
      }
    }
    pcm[i] = s * 0.25;
  }
  return pcm;
}

describe("CED-Tiny (.ced + WASM SIMD128 / Relaxed-SIMD)", () => {
  it("has a valid CED1 v1 Q4-group64 binary header", () => {
    if (!existsSync(MODEL_PATH)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(MODEL_PATH));
    expect(bytes.byteLength).toBeGreaterThan(3_000_000);
    expect(bytes.byteLength).toBeLessThan(3_600_000);
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    expect(magic).toBe("CED1");
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(dv.getUint16(4, true)).toBe(1); // version
    expect(dv.getUint16(6, true)).toBe(3); // Q4Group64
    expect(dv.getUint16(8, true)).toBe(64); // n_mels
    expect(dv.getUint16(10, true)).toBe(16); // patch_size
    expect(dv.getUint16(12, true)).toBe(16); // patch_stride
    expect(dv.getUint16(14, true)).toBe(192); // embed_dim
    expect(dv.getUint16(16, true)).toBe(12); // num_layers
    expect(dv.getUint16(18, true)).toBe(3); // num_heads
    expect(dv.getUint16(20, true)).toBe(768); // mlp_dim
    expect(dv.getUint16(22, true)).toBe(527); // num_classes
    expect(dv.getUint16(24, true)).toBe(1012); // max_frames
    expect(dv.getUint16(26, true)).toBe(63); // max_time_patches
    expect(dv.getUint16(28, true)).toBe(4); // freq_patches
    expect(dv.getUint16(30, true)).toBe(64); // q4_group_size
  });

  it("classifies 527 AudioSet events accurately on real speech, music, and tone audio in WASM", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(MODEL_PATH)) {
      return;
    }

    const clf = await CedTinyClassifier.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(MODEL_PATH)),
    });

    expect(clf.sampleRate).toBe(16_000);
    expect(clf.numClasses).toBe(527);
    expect(clf.label(0)).toBe("Speech");
    expect(clf.label(137)).toBe("Music");
    expect(clf.label(501)).toBe("Sine wave");

    // 1. 2-second 440 Hz sine wave -> Sine wave top-1
    const sine = makeSineTone(440, 2.0);
    const sineRes = clf.classifyWithStats(sine, 5);
    expect(sineRes.predictions.length).toBe(5);
    expect(sineRes.predictions[0].label).toBe("Sine wave");
    expect(sineRes.predictions[0].score).toBeGreaterThan(0.75);

    // 2. Real English speech sample -> Speech / Speech synthesizer in top-2
    if (existsSync(EN_WAV_PATH)) {
      const enPcm = readWav16kPcm(EN_WAV_PATH);
      const enRes = clf.classifyWithStats(enPcm, 5);
      expect(enRes.predictions.length).toBe(5);
      const labels = enRes.predictions.map((p) => p.label);
      expect(labels.slice(0, 2).some((l) => l === "Speech" || l === "Speech synthesizer")).toBe(
        true,
      );
      expect(enRes.predictions[0].score).toBeGreaterThan(0.5);
    }

    // 3. Real Mandarin speech sample -> Speech / Speech synthesizer in top-2
    if (existsSync(ZH_WAV_PATH)) {
      const zhPcm = readWav16kPcm(ZH_WAV_PATH);
      const zhRes = clf.classifyWithStats(zhPcm, 5);
      const labels = zhRes.predictions.map((p) => p.label);
      expect(labels.slice(0, 2).some((l) => l === "Speech" || l === "Speech synthesizer")).toBe(
        true,
      );
    }

    // 4. Harmonic arpeggio chord -> Music / Musical instrument in top-5
    const chord = makePianoChord(2.0);
    const chordRes = clf.classifyWithStats(chord, 5);
    expect(chordRes.predictions.length).toBe(5);
    const musicLabels = chordRes.predictions.map((p) => p.label);
    expect(
      musicLabels.some(
        (l) =>
          l.includes("Music") ||
          l.includes("Piano") ||
          l.includes("Keyboard") ||
          l.includes("Synthesizer") ||
          l.includes("Chime") ||
          l.includes("Bell") ||
          l.includes("Mallet"),
      ),
    ).toBe(true);

    // 5. Full probability vector & spectrogram sanity
    const probs = clf.predictProbs(sine);
    expect(probs.length).toBe(527);
    for (let i = 0; i < probs.length; i++) {
      expect(probs[i]).toBeGreaterThanOrEqual(0);
      expect(probs[i]).toBeLessThanOrEqual(1);
    }
    const mel = clf.extractMel(sine);
    expect(mel.nMels).toBe(64);
    expect(mel.nFrames).toBeGreaterThan(190);
    expect(mel.data.length).toBe(64 * mel.nFrames);

    clf.dispose();
  });
});
