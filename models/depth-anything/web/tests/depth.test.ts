import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { DepthAnythingEstimator, colorizeDepthToRgba, sampleColormap } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/depth_anything_core_bg.wasm");
const DPT_MODEL_CANDIDATES = [
  resolve(import.meta.dir, "../../../../studio/public/models/depth_anything_v2_small_q4.dpt"),
  "/Users/tchen/projects/mycode/rust/tensa-zoo/studio/public/models/depth_anything_v2_small_q4.dpt",
];
const DPT_MODEL = DPT_MODEL_CANDIDATES.find((p) => existsSync(p));

describe("Depth Anything V2 Small SDK", () => {
  it("colorizes normalized depth maps across Inferno, Viridis, Turbo, and Grayscale", () => {
    const depth = new Float32Array([0.0, 0.5, 1.0, 2.0]);
    for (const map of ["inferno", "viridis", "turbo", "grayscale"] as const) {
      const rgba = colorizeDepthToRgba(depth, map);
      expect(rgba.length).toBe(16);
      expect(rgba[3]).toBe(255);
      expect(rgba[15]).toBe(255);
      const [r0, g0, b0] = sampleColormap(0, map);
      expect(rgba[0]).toBe(r0);
      expect(rgba[1]).toBe(g0);
      expect(rgba[2]).toBe(b0);
    }
  });

  it("rejects backend: 'webgpu' cleanly when navigator.gpu is unavailable", async () => {
    if (!DPT_MODEL) return;
    await expect(
      DepthAnythingEstimator.create({
        backend: "webgpu",
        modelBytes: new Uint8Array(readFileSync(DPT_MODEL)),
      }),
    ).rejects.toThrow(/WebGPU backend requested/i);
  });

  it("falls back automatically from backend: 'auto' to WASM and predicts finite depth at 224x224", async () => {
    if (!existsSync(WASM_PATH) || !DPT_MODEL) {
      return;
    }

    const estimator = await DepthAnythingEstimator.create({
      backend: "auto",
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      modelBytes: new Uint8Array(readFileSync(DPT_MODEL)),
    });
    expect(estimator.backend === "wasm-simd128" || estimator.backend === "wasm-relaxed-simd").toBe(
      true,
    );
    expect(estimator.patchSize).toBe(14);

    const W = 224;
    const H = 224;
    const rgba = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        // Horizon at y = 112: bright sky above, perspective road/ground below
        let r: number;
        let g: number;
        let b: number;
        if (y < 112) {
          const t = y / 112;
          r = Math.round(135 + 80 * t);
          g = Math.round(185 + 50 * t);
          b = 240;
        } else {
          const t = (y - 112) / 112;
          r = Math.round(95 + 45 * t);
          g = Math.round(100 + 40 * t);
          b = Math.round(90 + 35 * t);
        }

        // Large foreground shaded sphere centered at (112, 148), radius 48
        const dx = x - 112;
        const dy = y - 148;
        const dist2 = dx * dx + dy * dy;
        if (dist2 < 48 * 48) {
          const nx = dx / 48;
          const ny = dy / 48;
          const nz = Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny));
          const shade = Math.max(0.2, nx * -0.4 + ny * -0.5 + nz * 0.77);
          r = Math.round(220 * shade);
          g = Math.round(95 * shade);
          b = Math.round(65 * shade);
        }

        rgba[i] = r;
        rgba[i + 1] = g;
        rgba[i + 2] = b;
        rgba[i + 3] = 255;
      }
    }

    const res = estimator.predictRgba(rgba, W, H);
    expect(res.depth.length).toBe(W * H);
    expect(res.width).toBe(W);
    expect(res.height).toBe(H);
    expect(res.backend).toBe(estimator.backend);

    // Unified async API produces identical output on WASM fallback
    const asyncRes = await estimator.predictRgbaAsync(rgba, W, H);
    expect(asyncRes.backend).toBe(estimator.backend);
    expect(asyncRes.depth).toEqual(res.depth);

    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < res.depth.length; i++) {
      const v = res.depth[i]!;
      expect(Number.isFinite(v)).toBe(true);
      expect(v).toBeGreaterThanOrEqual(0);
      sum += v;
      sumSq += v * v;
    }
    const mean = sum / res.depth.length;
    const variance = sumSq / res.depth.length - mean * mean;
    expect(res.maxDepth - res.minDepth).toBeGreaterThan(1e-3);
    expect(variance).toBeGreaterThan(1e-4);

    estimator.dispose();
  });
});
