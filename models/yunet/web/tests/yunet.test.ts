import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { YuNetDetector } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/yunet_core_bg.wasm");
const FP16_MODEL = resolve(
  import.meta.dir,
  "../../../../studio/public/models/yunet_2023mar_fp16.ynet",
);
const PARITY_RGBA =
  "/Users/tchen/.gemini/antigravity-cli/brain/b2e27e3c-5a02-4483-b954-f4060349da96/scratch/yunet/test_320_rgba.bin";

describe("YuNet binary & WASM SIMD128", () => {
  it("verifies converted YNET v1 FP16 checkpoint header and size", () => {
    expect(existsSync(FP16_MODEL)).toBe(true);
    const bytes = new Uint8Array(readFileSync(FP16_MODEL));
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(magic).toBe("YNET");
    expect(dv.getUint16(4, true)).toBe(1);
    expect(dv.getUint16(6, true)).toBe(1);
    expect(bytes.byteLength).toBe(109_384);
  });

  it("runs end-to-end 320x320 WASM inference and reports latency & FPS", async () => {
    expect(existsSync(WASM_PATH)).toBe(true);
    expect(existsSync(FP16_MODEL)).toBe(true);

    const detector = await YuNetDetector.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      modelBytes: new Uint8Array(readFileSync(FP16_MODEL)),
    });

    const W = 320;
    const H = 320;
    const hasRealFixture = existsSync(PARITY_RGBA);
    const rgba = hasRealFixture
      ? new Uint8Array(readFileSync(PARITY_RGBA))
      : (() => {
          const buf = new Uint8Array(W * H * 4);
          for (let y = 0; y < H; y++) {
            for (let x = 0; x < W; x++) {
              const i = (y * W + x) * 4;
              buf[i] = (x * 255) / W;
              buf[i + 1] = (y * 255) / H;
              buf[i + 2] = 128;
              buf[i + 3] = 255;
            }
          }
          return buf;
        })();

    // Warm-up pass
    const warm = detector.detectRgba(rgba, W, H, 0.6, 0.3);
    expect(warm.width).toBe(W);
    expect(warm.height).toBe(H);

    // Timed benchmark over 5 passes
    const runs = 5;
    let totalMs = 0;
    let last = warm;
    for (let r = 0; r < runs; r++) {
      last = detector.detectRgba(rgba, W, H, 0.6, 0.3);
      totalMs += last.elapsedMs;
    }
    const avgMs = totalMs / runs;
    const avgFps = 1000 / avgMs;
    console.log(
      `[YuNet WASM 320x320] avg=${avgMs.toFixed(2)} ms (${avgFps.toFixed(1)} FPS) faces=${last.faces.length} backend=${last.backend}`,
    );

    expect(Number.isFinite(avgMs)).toBe(true);
    expect(avgMs).toBeGreaterThan(0);

    for (const face of last.faces) {
      expect(Number.isFinite(face.x1)).toBe(true);
      expect(Number.isFinite(face.y1)).toBe(true);
      expect(Number.isFinite(face.x2)).toBe(true);
      expect(Number.isFinite(face.y2)).toBe(true);
      expect(face.x2).toBeGreaterThan(face.x1);
      expect(face.y2).toBeGreaterThan(face.y1);
      expect(face.score).toBeGreaterThanOrEqual(0.6);
      expect(face.score).toBeLessThanOrEqual(1.0);
      expect(face.landmarks.length).toBe(5);
      for (const [lx, ly] of face.landmarks) {
        expect(Number.isFinite(lx)).toBe(true);
        expect(Number.isFinite(ly)).toBe(true);
      }
    }

    if (hasRealFixture) {
      expect(last.faces.length).toBe(1);
      const f = last.faces[0]!;
      expect(Math.abs(f.score - 0.8706)).toBeLessThan(0.01);
      expect(Math.abs(f.x1 - 129.6)).toBeLessThan(0.5);
      expect(Math.abs(f.y1 - 89.9)).toBeLessThan(0.5);
      expect(Math.abs(f.x2 - 152.6)).toBeLessThan(0.5);
      expect(Math.abs(f.y2 - 120.5)).toBeLessThan(0.5);
    }

    detector.dispose();
  });
});
