import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { MobileSamSegmenter, extractCutoutRgba, overlayMaskOnRgba } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/mobilesam_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/mobilesam_core_relaxed_bg.wasm");
const MSAM_MODEL = resolve(
  import.meta.dir,
  "../../../../studio/public/models/mobilesam_q4.msam",
);

function buildSyntheticScene(w: number, h: number) {
  const rgba = new Uint8Array(w * h * 4);
  const gtCircle = new Uint8Array(w * h);
  const gtSquare = new Uint8Array(w * h);

  const cx = Math.round(w * 0.3125); // 160 @ 512
  const cy = Math.round(h * 0.3516); // 180 @ 512
  const radius = Math.round(w * 0.1367); // 70 @ 512
  const sqX0 = Math.round(w * 0.5664);
  const sqX1 = Math.round(w * 0.8398);
  const sqY0 = Math.round(h * 0.4688);
  const sqY1 = Math.round(h * 0.7617);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      let r = 40 + Math.floor((y * 60) / h);
      let g = 60 + Math.floor((x * 50) / w);
      let b = 90 + Math.floor(((h - y) * 60) / h);

      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy < radius * radius) {
        r = 235;
        g = 55;
        b = 45;
        gtCircle[idx] = 1;
      } else if (x >= sqX0 && x <= sqX1 && y >= sqY0 && y <= sqY1) {
        r = 210;
        g = 225;
        b = 50;
        gtSquare[idx] = 1;
      }

      const p = idx * 4;
      rgba[p] = r;
      rgba[p + 1] = g;
      rgba[p + 2] = b;
      rgba[p + 3] = 255;
    }
  }
  return {
    rgba,
    gtCircle,
    gtSquare,
    circlePt: { x: cx, y: cy },
    squarePt: { x: Math.round((sqX0 + sqX1) / 2), y: Math.round((sqY0 + sqY1) / 2) },
    circleBox: [cx - radius - 5, cy - radius - 5, cx + radius + 5, cy + radius + 5] as const,
  };
}

function maskIoU(pred: Float32Array, gt: Uint8Array): number {
  let inter = 0;
  let union = 0;
  for (let i = 0; i < pred.length; i++) {
    const p = (pred[i] ?? 0) >= 0.5;
    const g = gt[i] === 1;
    if (p && g) inter++;
    if (p || g) union++;
  }
  return union > 0 ? inter / union : 0;
}

describe("MobileSAM Web SDK", () => {
  it("composites overlay and cutout helpers cleanly", () => {
    const rgba = new Uint8Array([100, 120, 140, 255, 20, 30, 40, 255]);
    const mask = new Float32Array([0.9, 0.1]);
    const ov = overlayMaskOnRgba(rgba, mask, [0, 255, 0], 0.5, 0.5);
    expect(ov[1]).toBeGreaterThan(120);
    expect(ov[4]).toBe(20);
    const cut = extractCutoutRgba(rgba, mask);
    expect(cut[3]).toBeGreaterThan(200);
    expect(cut[7]).toBeLessThan(40);
  });

  it("encodes once and interactively segments distinct clicked objects with high IoU in WASM", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(MSAM_MODEL)) {
      return;
    }

    const segmenter = await MobileSamSegmenter.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(MSAM_MODEL)),
    });

    expect(segmenter.inputSize).toBe(448);

    const W = 512;
    const H = 512;
    const scene = buildSyntheticScene(W, H);

    const enc = segmenter.encodeImageRgba(scene.rgba, W, H);
    expect(enc.width).toBe(W);
    expect(enc.height).toBe(H);
    expect(enc.elapsedMs).toBeGreaterThan(0);

    // 1. Click inside red circle
    const resCircle = segmenter.decodePoints([{ ...scene.circlePt, label: 1 }], W, H);
    expect(resCircle.mask.length).toBe(W * H);
    expect(resCircle.iouScore).toBeGreaterThan(0.75);
    const iouCircle = maskIoU(resCircle.mask, scene.gtCircle);
    expect(iouCircle).toBeGreaterThan(0.9);

    // 2. Click inside yellow-green square (reuses cached image embedding)
    const resSquare = segmenter.decodePoints([{ ...scene.squarePt, label: 1 }], W, H);
    expect(resSquare.iouScore).toBeGreaterThan(0.75);
    const iouSquare = maskIoU(resSquare.mask, scene.gtSquare);
    expect(iouSquare).toBeGreaterThan(0.9);

    // 3. Box prompt around the red circle
    const [bx0, by0, bx1, by1] = scene.circleBox;
    const resBox = segmenter.decodeBox(bx0, by0, bx1, by1, W, H);
    const iouBox = maskIoU(resBox.mask, scene.gtCircle);
    expect(iouBox).toBeGreaterThan(0.9);

    console.log(
      `[MobileSAM ${segmenter.backend}] encode=${enc.elapsedMs.toFixed(1)}ms ` +
        `decode_circle=${resCircle.elapsedMs.toFixed(1)}ms (IoU=${iouCircle.toFixed(4)}) ` +
        `decode_square=${resSquare.elapsedMs.toFixed(1)}ms (IoU=${iouSquare.toFixed(4)}) ` +
        `decode_box=${resBox.elapsedMs.toFixed(1)}ms (IoU=${iouBox.toFixed(4)})`,
    );

    segmenter.dispose();
  });
});
