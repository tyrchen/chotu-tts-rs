import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { YoloxNanoDetector } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/yolox_nano_core_bg.wasm");
const I8_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/yolox_nano_i8.yolox");

describe("YOLOX-Nano binary & WASM SIMD128", () => {
  it("verifies converted YLOX v1 INT8 checkpoint header and size", () => {
    if (!existsSync(I8_MODEL)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(I8_MODEL));
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(magic).toBe("YLOX");
    expect(dv.getUint16(4, true)).toBe(1);
    expect(dv.getUint16(6, true)).toBe(2);
    expect(bytes.byteLength).toBe(944_226);
  });

  it("runs end-to-end 416x416 detection and produces finite boxes with valid latency", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(I8_MODEL)) {
      return;
    }
    const detector = await YoloxNanoDetector.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      modelBytes: new Uint8Array(readFileSync(I8_MODEL)),
    });

    const W = 416;
    const H = 416;
    const rgba = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        // Sky-to-road gradient with a high-contrast foreground silhouette
        if (y < H * 0.55) {
          rgba[i] = 175;
          rgba[i + 1] = 205;
          rgba[i + 2] = 235;
        } else {
          rgba[i] = 84;
          rgba[i + 1] = 88;
          rgba[i + 2] = 94;
        }
        const inCar = x >= 110 && x <= 310 && y >= 210 && y <= 315;
        if (inCar) {
          rgba[i] = 210;
          rgba[i + 1] = 52;
          rgba[i + 2] = 48;
        }
        rgba[i + 3] = 255;
      }
    }

    const res = detector.detectRgba(rgba, W, H, 0.25, 0.45);
    expect(res.width).toBe(W);
    expect(res.height).toBe(H);
    expect(Number.isFinite(res.elapsedMs)).toBe(true);
    expect(res.elapsedMs).toBeGreaterThan(0);
    for (const det of res.detections) {
      expect(Number.isFinite(det.x1)).toBe(true);
      expect(Number.isFinite(det.y1)).toBe(true);
      expect(Number.isFinite(det.x2)).toBe(true);
      expect(Number.isFinite(det.y2)).toBe(true);
      expect(Number.isFinite(det.score)).toBe(true);
      expect(det.x2).toBeGreaterThan(det.x1);
      expect(det.y2).toBeGreaterThan(det.y1);
      expect(det.score).toBeGreaterThanOrEqual(0.25);
      expect(det.score).toBeLessThanOrEqual(1.0);
      expect(det.classId).toBeGreaterThanOrEqual(0);
      expect(det.classId).toBeLessThan(80);
      expect(det.label.length).toBeGreaterThan(0);
    }
    expect(detector.className(0)).toBe("person");
    expect(detector.className(2)).toBe("car");
    detector.dispose();
  });
});
