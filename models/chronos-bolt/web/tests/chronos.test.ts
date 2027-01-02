import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { ChronosBoltForecaster } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/chronos_bolt_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/chronos_bolt_core_relaxed_bg.wasm");
const Q4_MODEL = resolve(
  import.meta.dir,
  "../../../../studio/public/models/chronos_bolt_tiny_q4.cbolt",
);

function pearsonCorrelation(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += a[i]!;
    meanB += b[i]!;
  }
  meanA /= n;
  meanB /= n;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i]! - meanA;
    const db = b[i]! - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  return num / Math.sqrt(denA * denB);
}

describe("Chronos-Bolt-Tiny WASM SIMD128 / Relaxed-SIMD", () => {
  it("produces finite, monotonic 9x64 forecasts that track a synthetic seasonal+trend curve", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(Q4_MODEL)) {
      return;
    }

    const forecaster = await ChronosBoltForecaster.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(Q4_MODEL)),
    });

    expect(forecaster.predictionLength).toBe(64);
    expect(forecaster.numQuantiles).toBe(9);
    expect(forecaster.contextLength).toBe(2048);

    // Synthetic seasonal + linear trend series (128 history -> 64 future)
    const full = new Float32Array(192);
    for (let t = 0; t < 192; t++) {
      full[t] =
        50.0 +
        0.25 * t +
        12.0 * Math.sin((2 * Math.PI * t) / 24.0) +
        4.0 * Math.cos((2 * Math.PI * t) / 12.0);
    }
    const history = full.subarray(0, 128);
    const futureGt = full.subarray(128, 192);

    // Warmup + timed forecast
    forecaster.forecast(history);
    const res = forecaster.forecast(history);

    expect(res.raw.length).toBe(9 * 64);
    for (let i = 0; i < res.raw.length; i++) {
      expect(Number.isFinite(res.raw[i])).toBe(true);
    }

    // Strict monotonicity across all 9 quantiles at every step
    for (let step = 0; step < 64; step++) {
      for (let q = 1; q < 9; q++) {
        expect(res.quantiles[q - 1]![step]!).toBeLessThanOrEqual(res.quantiles[q]![step]!);
      }
      expect(res.p10[step]!).toBeLessThanOrEqual(res.p50[step]!);
      expect(res.p50[step]!).toBeLessThanOrEqual(res.p90[step]!);
    }

    // Accuracy against ground truth
    let mae = 0;
    for (let step = 0; step < 64; step++) {
      mae += Math.abs(res.p50[step]! - futureGt[step]!);
    }
    mae /= 64;
    const corr = pearsonCorrelation(res.p50, futureGt);

    console.log(
      `[Chronos-Bolt WASM] caps=${JSON.stringify(forecaster.capabilities)} ` +
        `latency=${res.latencyMs.toFixed(2)} ms, P50 MAE=${mae.toFixed(3)}, corr=${corr.toFixed(4)}`,
    );

    expect(mae).toBeLessThan(6.0);
    expect(corr).toBeGreaterThan(0.85);

    // Missing values (NaN) + non-multiple-of-16 length
    const withNaNs = Float32Array.from(history.subarray(0, 75));
    withNaNs[12] = Number.NaN;
    withNaNs[13] = Number.NaN;
    const nanRes = forecaster.forecast(withNaNs);
    expect(nanRes.raw.length).toBe(576);
    for (let i = 0; i < nanRes.raw.length; i++) {
      expect(Number.isFinite(nanRes.raw[i])).toBe(true);
    }

    forecaster.dispose();
  });
});
