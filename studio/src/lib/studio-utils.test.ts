import { describe, expect, test } from "bun:test";
import {
  computeRms,
  computeSnrDb,
  concatFloat32,
  encodeWav16,
  mixWhiteNoise,
  normalizeHeadroom,
  resamplePcm,
  resampleTo16k,
  trimSilence,
} from "./audio";
import { fitDimensions } from "./canvas";
import { formatCapabilitiesTier } from "./useWasmEngine";
import {
  buildDeterministicReply,
  containsCjk,
  countReadyStages,
  createEmptyEngines,
  createInitialStages,
  disposeVoiceEngines,
  formatStorySeed,
  formatVadAndDenoiseMs,
  isCorePipelineReady,
  selectVoiceForLang,
  stageBorderClass,
  stageDotClass,
  synthesizeChotuReply,
} from "../plugins/voice-agent/pipeline";

describe("studio/lib/audio pure helpers", () => {
  test("concatFloat32 preserves order and length", () => {
    const out = concatFloat32([new Float32Array([1, 2]), new Float32Array([3, 4, 5])]);
    expect(Array.from(out)).toEqual([1, 2, 3, 4, 5]);
  });

  test("normalizeHeadroom scales peaks above ceiling and leaves quiet audio untouched", () => {
    const quiet = new Float32Array([0.1, -0.2, 0.3]);
    expect(normalizeHeadroom(quiet, 0.94)).toBe(quiet);

    const loud = new Float32Array([0.5, -2.0, 1.0]);
    const scaled = normalizeHeadroom(loud, 0.9);
    expect(Math.max(...Array.from(scaled).map(Math.abs))).toBeCloseTo(0.9, 5);
  });

  test("computeRms, mixWhiteNoise, and computeSnrDb hit target SNR accurately", () => {
    const clean = new Float32Array(1600);
    for (let i = 0; i < clean.length; i++) {
      clean[i] = 0.4 * Math.sin((2 * Math.PI * 220 * i) / 16000);
    }
    expect(computeRms(clean)).toBeCloseTo(0.4 / Math.SQRT2, 2);

    const noisy = mixWhiteNoise(clean, 10, 0x12345678);
    expect(noisy.length).toBe(clean.length);
    const measuredSnr = computeSnrDb(clean, noisy);
    expect(measuredSnr).toBeGreaterThan(8.5);
    expect(measuredSnr).toBeLessThan(11.5);
  });

  test("encodeWav16 writes valid RIFF/WAVE header and sample rate", async () => {
    const pcm = new Float32Array([0, 0.5, -0.5, 0.25]);
    const blob = encodeWav16(pcm, 24_000);
    expect(blob.type).toBe("audio/wav");
    const buf = await blob.arrayBuffer();
    const view = new DataView(buf);
    const magic = String.fromCharCode(
      view.getUint8(0),
      view.getUint8(1),
      view.getUint8(2),
      view.getUint8(3),
    );
    expect(magic).toBe("RIFF");
    expect(view.getUint32(24, true)).toBe(24_000);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getUint32(40, true)).toBe(pcm.length * 2);
  });

  test("resamplePcm and resampleTo16k produce expected output lengths", () => {
    const pcm48k = new Float32Array(4800).fill(0.25);
    const pcm16k = resampleTo16k(pcm48k, 48_000);
    expect(pcm16k.length).toBe(1600);
    expect(pcm16k[800]!).toBeCloseTo(0.25, 3);

    const pcm24k = resamplePcm(pcm48k, 48_000, 24_000);
    expect(pcm24k.length).toBe(2400);
    expect(pcm24k[1200]!).toBeCloseTo(0.25, 3);
  });

  test("trimSilence trims leading and trailing zeros", () => {
    const pcm = new Float32Array(16_000);
    for (let i = 6000; i < 10_000; i++) pcm[i] = 0.5;
    const trimmed = trimSilence(pcm, 16_000, 20);
    expect(trimmed.length).toBeLessThan(pcm.length);
    expect(trimmed.length).toBeGreaterThanOrEqual(4000);
  });
});

describe("studio/lib/canvas fitDimensions", () => {
  test("preserves aspect ratio under maxDim without upscaling", () => {
    expect(fitDimensions(1600, 800, { maxDim: 800 })).toEqual({ width: 800, height: 400 });
    expect(fitDimensions(400, 300, { maxDim: 800 })).toEqual({ width: 400, height: 300 });
  });

  test("snaps dimensions to patch grid multiples with minDim floor", () => {
    expect(fitDimensions(640, 480, { maxDim: 224, multipleOf: 14, minDim: 56 })).toEqual({
      width: 224,
      height: 168,
    });
    expect(fitDimensions(100, 20, { maxDim: 224, multipleOf: 14, minDim: 56 })).toEqual({
      width: 224,
      height: 56,
    });
  });

  test("supports squareCrop mode for CLIP", () => {
    expect(fitDimensions(1024, 768, { maxDim: 224, squareCrop: true })).toEqual({
      width: 224,
      height: 224,
    });
  });
});

describe("studio/lib/useWasmEngine formatCapabilitiesTier", () => {
  test("formats Relaxed-SIMD, SIMD128, Scalar, and custom tier labels", () => {
    expect(formatCapabilitiesTier('{"simd128":true,"relaxedSimd":true}').backendLabel).toBe(
      "WASM Relaxed-SIMD",
    );
    expect(formatCapabilitiesTier('{"simd128":true,"relaxedSimd":false}').backendLabel).toBe(
      "WASM SIMD128",
    );
    expect(formatCapabilitiesTier("invalid-json").backendLabel).toBe("WASM Scalar");
    expect(
      formatCapabilitiesTier(
        { simd128: true, relaxedSimd: true },
        { relaxed: "Relaxed-SIMD SDOT" },
      ).backendLabel,
    ).toBe("Relaxed-SIMD SDOT");
  });
});

describe("voice-agent/pipeline pure helpers", () => {
  test("containsCjk and selectVoiceForLang handle bilingual routing", () => {
    expect(containsCjk("你好世界")).toBe(true);
    expect(containsCjk("Hello world")).toBe(false);
    expect(selectVoiceForLang("af_heart", "zh")).toBe("zf_wenjing");
    expect(selectVoiceForLang("zm_zheyuan", "zh")).toBe("zm_zheyuan");
    expect(selectVoiceForLang("zf_wenjing", "en")).toBe("af_heart");
    expect(selectVoiceForLang("am_adam", "en")).toBe("am_adam");
  });

  test("buildDeterministicReply and formatStorySeed produce valid prompts/replies", () => {
    const enReply = buildDeterministicReply("How fast is this pipeline?", "en", {
      speechFrames: 32,
      snrGain: "+6.2 dB SNR",
      turnProb: 0.91,
    });
    expect(enReply).toContain("32 speech frames");
    expect(enReply).toContain("+6.2 dB SNR");
    expect(enReply).toContain("91 percent");

    const zhReply = buildDeterministicReply("今天天气怎么样？", "zh", {
      speechFrames: 10,
      snrGain: "Bypassed",
      turnProb: 0.8,
    });
    expect(zhReply).toContain("离线");

    expect(formatStorySeed("Once upon a time there was a cat")).toBe(
      "Once upon a time there was a cat",
    );
    expect(formatStorySeed("Hello agent")).toStartWith('Once upon a time, a friendly assistant heard "Hello agent"');
  });

  test("stage telemetry selectors and class formatters", () => {
    const stages = createInitialStages();
    expect(countReadyStages(stages)).toBe(0);
    expect(isCorePipelineReady(stages)).toBe(false);
    expect(formatVadAndDenoiseMs(stages)).toBe("—");

    stages[2] = { state: "done", latencyMs: 4.5, detail: "ok" };
    stages[3] = { state: "done", latencyMs: 7.25, detail: "ok" };
    stages[7] = { state: "ready", latencyMs: null, detail: "ready" };
    expect(countReadyStages(stages)).toBe(3);
    expect(isCorePipelineReady(stages)).toBe(true);
    expect(formatVadAndDenoiseMs(stages)).toBe("11.8 ms");
    expect(stageDotClass("running")).toContain("bg-accent");
    expect(stageBorderClass("error")).toContain("border-red-500");
  });

  test("disposeVoiceEngines frees all loaded handles and nulls references", () => {
    const engines = createEmptyEngines();
    let freed = 0;
    const mockFree = { free: () => { freed++; } };
    engines.vad = mockFree as unknown as NonNullable<typeof engines.vad>;
    engines.gtcrn = mockFree as unknown as NonNullable<typeof engines.gtcrn>;
    engines.chotu = mockFree as unknown as NonNullable<typeof engines.chotu>;
    disposeVoiceEngines(engines);
    expect(freed).toBe(3);
    expect(engines.vad).toBeNull();
    expect(engines.gtcrn).toBeNull();
    expect(engines.chotu).toBeNull();
  });

  test("synthesizeChotuReply runs chunked lookahead synthesis", () => {
    const commits: number[] = [];
    const mockChotu = {
      reset() {},
      step(_win: Uint32Array, _voice: Float32Array, commit: number) {
        commits.push(commit);
        return new Float32Array(commit * 100);
      },
      free() {},
    };
    const mockG2p = {
      ids: () => ({ ipa: "test", ids: Array.from({ length: 18 }, (_, i) => i + 1) }),
    };
    const res = synthesizeChotuReply(mockChotu, mockG2p, "hello", new Float32Array(16));
    expect(res).not.toBeNull();
    expect(commits).toEqual([8, 8, 2]);
    expect(res!.pcm24k.length).toBe(1800);
  });
});
