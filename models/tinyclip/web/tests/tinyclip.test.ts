import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { TinyClip, resolveOptimalWasmUrl } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/tinyclip_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/tinyclip_core_relaxed_bg.wasm");
function findModelPath(): string | null {
  const candidates = [
    resolve(import.meta.dir, "../../../../studio/public/models/tinyclip_vit8m_q4.tclip"),
    resolve(
      import.meta.dir,
      "../../../../../tensa-zoo/studio/public/models/tinyclip_vit8m_q4.tclip",
    ),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

function makeSyntheticScene(kind: "sunset_ocean" | "red_apple", width = 224, height = 224): Uint8Array {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const sy = (y * 224) / height;
    for (let x = 0; x < width; x++) {
      const sx = (x * 224) / width;
      const i = (y * width + x) * 4;
      let r = 0;
      let g = 0;
      let b = 0;
      if (kind === "sunset_ocean") {
        if (sy < 120) {
          const t = sy / 120;
          r = Math.trunc(40 + 210 * t);
          g = Math.trunc(60 + 110 * t);
          b = Math.trunc(140 - 60 * t);
        } else {
          r = 18;
          g = Math.trunc(75 + (40 * (sy - 120)) / 104);
          b = Math.trunc(165 + (50 * (sy - 120)) / 104);
        }
        if ((sx - 112) ** 2 + (sy - 95) ** 2 < 26 * 26) {
          r = 255;
          g = 225;
          b = 90;
        }
      } else {
        r = 240;
        g = 240;
        b = 235;
        if ((sx - 112) ** 2 + (sy - 122) ** 2 < 58 * 58) {
          r = 205;
          g = 28;
          b = 28;
        }
        if ((sx - 128) ** 2 / (22 * 22) + (sy - 56) ** 2 / (10 * 10) < 1.0) {
          r = 45;
          g = 155;
          b = 55;
        }
      }
      rgba[i] = r;
      rgba[i + 1] = g;
      rgba[i + 2] = b;
      rgba[i + 3] = 255;
    }
  }
  return rgba;
}

function l2Norm(vec: Float32Array): number {
  let s = 0;
  for (let i = 0; i < vec.length; i++) {
    s += vec[i]! * vec[i]!;
  }
  return Math.sqrt(s);
}

describe("TinyCLIP ViT-8M-16-Text-3M Web SDK", () => {
  it("selects an optimal WASM target cleanly", () => {
    const picked = resolveOptimalWasmUrl("base.wasm", "relaxed.wasm");
    expect(picked === "base.wasm" || picked === "relaxed.wasm").toBe(true);
    expect(resolveOptimalWasmUrl("only-base.wasm")).toBe("only-base.wasm");
  });

  it("encodes images & texts to unit-norm 512-dim vectors and performs zero-shot classification in WASM", async () => {
    const modelPath = findModelPath();
    if (!existsSync(WASM_PATH) || !modelPath) {
      return;
    }

    const modelBytes = new Uint8Array(readFileSync(modelPath));
    const wasmBytes = new Uint8Array(readFileSync(WASM_PATH));
    const relaxedBytes = existsSync(RELAXED_WASM_PATH)
      ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
      : undefined;

    await expect(
      TinyClip.create({
        backend: "webgpu",
        wasmUrl: wasmBytes,
        relaxedWasmUrl: relaxedBytes,
        modelBytes,
      }),
    ).rejects.toThrow(/WebGPU/i);

    const clip = await TinyClip.create({
      backend: "auto",
      wasmUrl: wasmBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes,
    });

    expect(clip.embeddingDim).toBe(512);
    expect(clip.imageSize).toBe(224);
    expect(clip.logitScale).toBeGreaterThan(40);

    const labels = [
      "a photo of a sunset over the ocean",
      "a photo of a red apple",
      "a photo of a black cat",
      "a photo of a snowy mountain",
    ];

    // 1. Text encoding unit norm & tokenization
    const txtRes = clip.encodeText(labels[1]!);
    expect(txtRes.embedding.length).toBe(512);
    expect(txtRes.tokenCount).toBeGreaterThan(2);
    expect(Math.abs(l2Norm(txtRes.embedding) - 1.0)).toBeLessThan(1e-4);

    // 2. Image encoding at 224x224 & automatic bilinear resize from 128x96
    const appleRgba = makeSyntheticScene("red_apple", 224, 224);
    const imgRes = clip.encodeImageRgba(appleRgba, 224, 224);
    expect(imgRes.embedding.length).toBe(512);
    expect(Math.abs(l2Norm(imgRes.embedding) - 1.0)).toBeLessThan(1e-4);

    // Unified async API falls back seamlessly to WASM when WebGPU is unavailable
    const imgAsyncRes = await clip.encodeImageRgbaAsync(appleRgba, 224, 224);
    expect(imgAsyncRes.embedding.length).toBe(512);
    expect(clip.cosineSimilarity(imgRes.embedding, imgAsyncRes.embedding)).toBeGreaterThan(0.9999);

    const smallApple = makeSyntheticScene("red_apple", 128, 96);
    const resizedRes = clip.encodeImageRgba(smallApple, 128, 96);
    expect(resizedRes.embedding.length).toBe(512);
    expect(Math.abs(l2Norm(resizedRes.embedding) - 1.0)).toBeLessThan(1e-4);
    expect(clip.cosineSimilarity(imgRes.embedding, resizedRes.embedding)).toBeGreaterThan(0.95);

    // 3. Semantic zero-shot classification on both synthetic scenes
    const appleCls = clip.zeroShotClassifyRgba(appleRgba, 224, 224, labels);
    expect(appleCls.ranked[0]!.label).toBe("a photo of a red apple");
    expect(appleCls.ranked[0]!.probability).toBeGreaterThan(0.8);
    let probSum = 0;
    for (const p of appleCls.probabilities) probSum += p;
    expect(Math.abs(probSum - 1.0)).toBeLessThan(1e-4);

    const sunsetRgba = makeSyntheticScene("sunset_ocean", 224, 224);
    const sunsetCls = clip.zeroShotClassifyRgba(sunsetRgba, 224, 224, labels);
    expect(sunsetCls.ranked[0]!.label).toBe("a photo of a sunset over the ocean");
    expect(sunsetCls.ranked[0]!.probability).toBeGreaterThan(0.7);

    // 4. Semantic cross-modal alignment: matching image-text pair beats non-matching pair
    const sunsetTxt = clip.encodeText(labels[0]!).embedding;
    const appleTxt = clip.encodeText(labels[1]!).embedding;
    expect(clip.cosineSimilarity(sunsetCls.imageEmbedding, sunsetTxt)).toBeGreaterThan(
      clip.cosineSimilarity(sunsetCls.imageEmbedding, appleTxt),
    );
    expect(clip.cosineSimilarity(appleCls.imageEmbedding, appleTxt)).toBeGreaterThan(
      clip.cosineSimilarity(appleCls.imageEmbedding, sunsetTxt),
    );

    clip.dispose();
  });
});
