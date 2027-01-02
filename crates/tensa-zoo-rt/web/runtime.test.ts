import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  ALL_WGSL_SHADERS,
  detectCapabilities,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  mapWithConcurrency,
  parseMnetBinary,
  selectWasmVariant,
} from "./index";

describe("tensa-zoo-rt browser accelerator runtime", () => {
  test("validates live WASM SIMD128 and Relaxed-SIMD (FMA + SDOT) probes", async () => {
    expect(isSimdEnabled()).toBe(true);
    expect(isRelaxedSimdEnabled()).toBe(true);

    const pick = selectWasmVariant("base.wasm", "relaxed.wasm");
    expect(pick.relaxed).toBe(true);
    expect(pick.target).toBe("relaxed.wasm");

    const caps = await detectCapabilities();
    expect(caps.simd128).toBe(true);
    expect(caps.relaxedSimd).toBe(true);
    expect(caps.hardwareConcurrency).toBeGreaterThan(0);
    expect(caps.bestTier).not.toBe("scalar");
  });

  test("mapWithConcurrency preserves deterministic order across parallel lanes", async () => {
    const inputs = [10, 20, 30, 40, 50, 60, 70, 80];
    const results = await mapWithConcurrency(inputs, 4, async (v, idx) => {
      await Promise.resolve();
      return v * 2 + idx;
    });
    expect(results).toEqual(inputs.map((v, idx) => v * 2 + idx));
  });

  test("all 6 lean WGSL compute shaders are compact (< 12 KB total) and well-formed", () => {
    const entries = Object.entries(ALL_WGSL_SHADERS);
    expect(entries.length).toBe(6);
    let totalBytes = 0;
    for (const [name, src] of entries) {
      expect(src.includes("@compute"), `${name} missing @compute`).toBe(true);
      expect(src.includes("fn main("), `${name} missing fn main`).toBe(true);
      totalBytes += src.length;
    }
    expect(totalBytes).toBeLessThan(12 * 1024);
  });

  test("parseMnetBinary decodes real INT8 .mnet weights cleanly for WebGPU upload", () => {
    const mnetPath = resolve(import.meta.dir, "../../../studio/public/models/modnet_i8.mnet");
    if (!existsSync(mnetPath)) return;
    const bytes = new Uint8Array(readFileSync(mnetPath));
    const parsed = parseMnetBinary(bytes);
    expect(parsed.precision).toBe("i8");
    expect(parsed.blocks.length).toBe(17);
    expect(parsed.stem.weight.length).toBe(32 * 3 * 9);
    expect(parsed.backboneHead.weight.length).toBe(1280 * 320);
    expect(parsed.seW1.length).toBe(320 * 1280);
    expect(parsed.convF1.weight.length).toBe(16);
    expect(Number.isFinite(parsed.stem.weight[0])).toBe(true);
    expect(Number.isFinite(parsed.convF1.bias[0])).toBe(true);
  });
});
