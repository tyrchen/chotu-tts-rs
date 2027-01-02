import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { SnacCodec, packSnacCodes, unpackSnacCodes } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/snac_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/snac_core_relaxed_bg.wasm");
const MODEL_PATH = resolve(
  import.meta.dir,
  "../../../../studio/public/models/snac_24khz_i8.snac",
);

function makeHarmonicClip24k(durSec = 1.0): Float32Array {
  const sr = 24_000;
  const n = Math.round(durSec * sr);
  const pcm = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const f0 = 150.0 + 30.0 * Math.sin(2 * Math.PI * 2.5 * t);
    phase += (2 * Math.PI * f0) / sr;
    const env = 0.3 + 0.7 * Math.pow(0.5 + 0.5 * Math.sin(2 * Math.PI * 4.0 * t), 1.5);
    const sig =
      0.45 * Math.sin(phase) +
      0.25 * Math.sin(2 * phase) +
      0.15 * Math.sin(3 * phase) +
      0.08 * Math.sin(5 * phase);
    pcm[i] = sig * env * 0.5;
  }
  return pcm;
}

function rms(x: Float32Array): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i]! * x[i]!;
  return Math.sqrt(s / Math.max(1, x.length));
}

function correlation(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i]!;
    mb += b[i]!;
  }
  ma /= n;
  mb /= n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i]! - ma;
    const xb = b[i]! - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  return num / Math.sqrt(Math.max(1e-12, da * db));
}

describe("SNAC 24kHz (.snac + WASM SIMD128 / Relaxed-SIMD)", () => {
  it("has a valid SNAC v1 mixed INT8+FP16 binary header", () => {
    if (!existsSync(MODEL_PATH)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(MODEL_PATH));
    expect(bytes.byteLength).toBeGreaterThan(18 * 1024 * 1024);
    expect(bytes.byteLength).toBeLessThan(22 * 1024 * 1024);
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    expect(magic).toBe("SNAC");
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(dv.getUint16(4, true)).toBe(1); // version
    expect(dv.getUint16(6, true)).toBe(1); // MixedI8F16
    expect(dv.getUint32(8, true)).toBe(24_000); // sample_rate
    expect(dv.getUint16(12, true)).toBe(48); // encoder_dim
    expect(dv.getUint16(14, true)).toBe(1024); // decoder_dim
    expect(dv.getUint16(16, true)).toBe(4096); // codebook_size
    expect(dv.getUint16(18, true)).toBe(8); // codebook_dim
    expect([bytes[20], bytes[21], bytes[22], bytes[23]]).toEqual([2, 4, 8, 8]);
    expect([bytes[24], bytes[25], bytes[26], bytes[27]]).toEqual([8, 8, 4, 2]);
    expect([bytes[28], bytes[29], bytes[30]]).toEqual([4, 2, 1]);
    expect(bytes[31]).toBe(1); // depthwise
  });

  it("encodes 1s 24 kHz audio to 0.98 kbps 3-level RVQ tokens and decodes audible audio", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(MODEL_PATH)) {
      return;
    }

    const codec = await SnacCodec.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(MODEL_PATH)),
    });

    expect(codec.sampleRate).toBe(24_000);

    const clip = makeHarmonicClip24k(1.0);
    const rt = codec.roundtrip(clip);

    // 1.0s (24000 samples) -> padded to 24576 -> T_z=48 -> [12, 24, 48] tokens
    expect(rt.encoded.levels[0].length).toBe(12);
    expect(rt.encoded.levels[1].length).toBe(24);
    expect(rt.encoded.levels[2].length).toBe(48);
    expect(rt.encoded.totalTokens).toBe(84);
    expect(rt.encoded.bitrateKbps).toBeCloseTo(0.984375, 4);
    expect(rt.encoded.compressionRatio).toBeGreaterThan(380);

    // All discrete code indices must lie inside [0, 4096)
    for (const lvl of rt.encoded.levels) {
      for (let i = 0; i < lvl.length; i++) {
        expect(lvl[i]!).toBeLessThan(4096);
      }
    }

    // Verify pack/unpack roundtrip helper
    const repacked = packSnacCodes(rt.encoded.levels);
    expect(repacked).toEqual(rt.encoded.packed);
    const unpacked = unpackSnacCodes(repacked);
    expect(unpacked[0]).toEqual(rt.encoded.levels[0]);
    expect(unpacked[1]).toEqual(rt.encoded.levels[1]);
    expect(unpacked[2]).toEqual(rt.encoded.levels[2]);

    // Decoded audio must be finite, bounded in [-1, 1], audible, and correlated with original
    expect(rt.decoded.length).toBe(clip.length);
    for (let i = 0; i < rt.decoded.length; i++) {
      const v = rt.decoded[i]!;
      expect(Number.isFinite(v)).toBe(true);
      expect(Math.abs(v)).toBeLessThanOrEqual(1.0001);
    }
    expect(rms(rt.decoded)).toBeGreaterThan(0.05);
    expect(correlation(clip, rt.decoded)).toBeGreaterThan(0.8);

    console.info(
      `[SNAC WASM 1s 24kHz] encode=${rt.encoded.latencyMs.toFixed(1)}ms decode=${rt.decodeLatencyMs.toFixed(1)}ms ` +
        `tokens=[${rt.encoded.levels[0].length},${rt.encoded.levels[1].length},${rt.encoded.levels[2].length}] ` +
        `bitrate=${rt.encoded.bitrateKbps.toFixed(3)}kbps corr=${correlation(clip, rt.decoded).toFixed(4)}`,
    );

    codec.dispose();
  }, 60_000);
});
