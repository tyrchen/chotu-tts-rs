import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { ModnetMatter } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/modnet_core_bg.wasm");
const I8_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/modnet_i8.mnet");

describe("MODNet WASM SIMD128", () => {
  it("separates portrait foreground from studio background at 256x256", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(I8_MODEL)) {
      return;
    }
    const matter = await ModnetMatter.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      modelBytes: new Uint8Array(readFileSync(I8_MODEL)),
    });

    const W = 256;
    const H = 256;
    const rgba = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        const dx = x - 128;
        const dyHead = y - 92;
        const dyBody = y - 210;
        const inHead = dx * dx + dyHead * dyHead < 44 * 44;
        const inBody = (dx * dx) / (86 * 86) + (dyBody * dyBody) / (90 * 90) < 1.0 && y > 130;
        if (inHead) {
          rgba[i] = 215;
          rgba[i + 1] = 172;
          rgba[i + 2] = 148;
          rgba[i + 3] = 255;
        } else if (inBody) {
          rgba[i] = 35;
          rgba[i + 1] = 55;
          rgba[i + 2] = 95;
          rgba[i + 3] = 255;
        } else {
          rgba[i] = 240;
          rgba[i + 1] = 244;
          rgba[i + 2] = 248;
          rgba[i + 3] = 255;
        }
      }
    }

    const res = matter.predictRgba(rgba, W, H);
    expect(res.alpha.length).toBe(W * H);
    expect(res.alpha[5 * W + 5]!).toBeLessThan(0.1);
    expect(res.alpha[180 * W + 128]!).toBeGreaterThan(0.9);
    matter.dispose();
  });
});
