import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { RealEsrganUpscaler } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/realesrgan_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/realesrgan_core_relaxed_bg.wasm");
const I8_MODEL = resolve(
  import.meta.dir,
  "../../../../studio/public/models/realesrgan_general_x4v3_i8.esr",
);

/** Builds a crisp 256x256 HR geometric/text scene and its 4x box-downsampled 64x64 LR pair. */
function makeHrLrPair(): { hr: Uint8Array; lr: Uint8Array; lrW: number; lrH: number } {
  const hrW = 256;
  const hrH = 256;
  const hr = new Uint8Array(hrW * hrH * 4);
  for (let y = 0; y < hrH; y++) {
    for (let x = 0; x < hrW; x++) {
      let r = Math.round((0.15 + 0.35 * (x / hrW) + 0.1 * Math.sin(x * 0.08) * Math.cos(y * 0.06)) * 255);
      let g = Math.round((0.2 + 0.35 * (y / hrH) + 0.1 * Math.cos((x - y) * 0.07)) * 255);
      let b = Math.round((0.3 + 0.3 * ((hrH - y) / hrH)) * 255);

      const dx = x - 84;
      const dy = y - 92;
      const r2 = dx * dx + dy * dy;
      if (r2 < 46 * 46) {
        r = 224;
        g = 71;
        b = 56;
      }
      if (r2 >= 30 * 30 && r2 < 36 * 36) {
        r = 245;
        g = 240;
        b = 217;
      }
      if (Math.abs((x - 30) * 0.7 - (y - 20)) < 6) {
        r = 242;
        g = 209;
        b = 46;
      }
      if (x >= 150 && x <= 225 && y >= 130 && y <= 220) {
        r = 36;
        g = 166;
        b = 122;
      }
      if (
        (y >= 148 && y < 204 && x >= 166 && x < 174) ||
        (y >= 172 && y < 180 && x >= 166 && x < 208) ||
        (y >= 148 && y < 204 && x >= 200 && x < 208)
      ) {
        r = 242;
        g = 242;
        b = 242;
      }
      const p = (y * hrW + x) * 4;
      hr[p] = Math.max(0, Math.min(255, r));
      hr[p + 1] = Math.max(0, Math.min(255, g));
      hr[p + 2] = Math.max(0, Math.min(255, b));
      hr[p + 3] = 255;
    }
  }

  const lrW = 64;
  const lrH = 64;
  const lr = new Uint8Array(lrW * lrH * 4);
  for (let ly = 0; ly < lrH; ly++) {
    for (let lx = 0; lx < lrW; lx++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let dy = 0; dy < 4; dy++) {
        for (let dx = 0; dx < 4; dx++) {
          const p = ((ly * 4 + dy) * hrW + (lx * 4 + dx)) * 4;
          sr += hr[p]!;
          sg += hr[p + 1]!;
          sb += hr[p + 2]!;
        }
      }
      const q = (ly * lrW + lx) * 4;
      lr[q] = Math.round(sr / 16);
      lr[q + 1] = Math.round(sg / 16);
      lr[q + 2] = Math.round(sb / 16);
      lr[q + 3] = 255;
    }
  }
  return { hr, lr, lrW, lrH };
}

function nearest4x(lr: Uint8Array, w: number, h: number): Uint8Array {
  const ow = w * 4;
  const oh = h * 4;
  const out = new Uint8Array(ow * oh * 4);
  for (let y = 0; y < oh; y++) {
    const sy = y >> 2;
    for (let x = 0; x < ow; x++) {
      const sx = x >> 2;
      const sp = (sy * w + sx) * 4;
      const dp = (y * ow + x) * 4;
      out[dp] = lr[sp]!;
      out[dp + 1] = lr[sp + 1]!;
      out[dp + 2] = lr[sp + 2]!;
      out[dp + 3] = lr[sp + 3]!;
    }
  }
  return out;
}

function bilinear4x(lr: Uint8Array, w: number, h: number): Uint8Array {
  const ow = w * 4;
  const oh = h * 4;
  const out = new Uint8Array(ow * oh * 4);
  for (let y = 0; y < oh; y++) {
    const fy = Math.max(0, Math.min(h - 1, (y + 0.5) / 4 - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(h - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < ow; x++) {
      const fx = Math.max(0, Math.min(w - 1, (x + 0.5) / 4 - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(w - 1, x0 + 1);
      const wx = fx - x0;
      const dp = (y * ow + x) * 4;
      for (let c = 0; c < 4; c++) {
        const v00 = lr[(y0 * w + x0) * 4 + c]!;
        const v01 = lr[(y0 * w + x1) * 4 + c]!;
        const v10 = lr[(y1 * w + x0) * 4 + c]!;
        const v11 = lr[(y1 * w + x1) * 4 + c]!;
        const top = v00 + (v01 - v00) * wx;
        const bot = v10 + (v11 - v10) * wx;
        out[dp + c] = Math.round(top + (bot - top) * wy);
      }
    }
  }
  return out;
}

function psnrRgb(a: Uint8Array, b: Uint8Array): number {
  let mse = 0;
  let count = 0;
  for (let i = 0; i < a.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const d = (a[i + c]! - b[i + c]!) / 255;
      mse += d * d;
      count++;
    }
  }
  mse /= count;
  return mse < 1e-12 ? 100 : 10 * Math.log10(1 / mse);
}

function edgeSharpness(rgba: Uint8Array, w: number, h: number): number {
  // Mean squared Sobel gradient magnitude on luminance (higher = crisper edges than blurry bilinear)
  let sum = 0;
  let n = 0;
  const lum = (x: number, y: number) => {
    const p = (y * w + x) * 4;
    return 0.299 * rgba[p]! + 0.587 * rgba[p + 1]! + 0.114 * rgba[p + 2]!;
  };
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const gx =
        -lum(x - 1, y - 1) +
        lum(x + 1, y - 1) -
        2 * lum(x - 1, y) +
        2 * lum(x + 1, y) -
        lum(x - 1, y + 1) +
        lum(x + 1, y + 1);
      const gy =
        -lum(x - 1, y - 1) -
        2 * lum(x, y - 1) -
        lum(x + 1, y - 1) +
        lum(x - 1, y + 1) +
        2 * lum(x, y + 1) +
        lum(x + 1, y + 1);
      sum += gx * gx + gy * gy;
      n++;
    }
  }
  return sum / n;
}

describe("Real-ESRGAN General x4v3 binary & WASM SIMD128", () => {
  it("verifies converted ESRG v1 INT8 checkpoint header and size", () => {
    if (!existsSync(I8_MODEL)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(I8_MODEL));
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(magic).toBe("ESRG");
    expect(dv.getUint16(4, true)).toBe(1); // version
    expect(dv.getUint16(6, true)).toBe(3); // Int8Group
    expect(dv.getUint16(8, true)).toBe(4); // upscale
    expect(dv.getUint16(10, true)).toBe(64); // num_feat
    expect(dv.getUint16(12, true)).toBe(32); // num_conv
    expect(dv.getUint16(14, true)).toBe(36); // group_size
    expect(bytes.byteLength).toBe(1_293_328);
  });

  it("upscales 64x64 -> 256x256 in WASM sharper & higher fidelity than nearest/bilinear", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(I8_MODEL)) {
      return;
    }

    const upscaler = await RealEsrganUpscaler.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(I8_MODEL)),
    });

    expect(upscaler.scale).toBe(4);
    const { hr, lr, lrW, lrH } = makeHrLrPair();
    // Warm-up + timed run
    const res = upscaler.upscaleRgba(lr, lrW, lrH);
    expect(res.width).toBe(256);
    expect(res.height).toBe(256);
    expect(res.rgba.length).toBe(256 * 256 * 4);
    expect(Number.isFinite(res.elapsedMs)).toBe(true);
    expect(res.elapsedMs).toBeGreaterThan(0);

    const near = nearest4x(lr, lrW, lrH);
    const bilin = bilinear4x(lr, lrW, lrH);
    const psnrSr = psnrRgb(hr, res.rgba);
    const psnrNear = psnrRgb(hr, near);
    const psnrBilin = psnrRgb(hr, bilin);
    const sharpSr = edgeSharpness(res.rgba, 256, 256);
    const sharpBilin = edgeSharpness(bilin, 256, 256);

    console.log(
      `[realesrgan-web] 64x64->256x256 (${res.backend}): ${res.elapsedMs.toFixed(1)} ms | ` +
        `PSNR vs HR: SR=${psnrSr.toFixed(2)} dB > Bilinear=${psnrBilin.toFixed(2)} dB > Nearest=${psnrNear.toFixed(2)} dB | ` +
        `Sobel edge energy: SR=${sharpSr.toFixed(0)} > Bilinear=${sharpBilin.toFixed(0)}`,
    );

    expect(psnrSr).toBeGreaterThan(psnrNear);
    expect(psnrSr).toBeGreaterThan(psnrBilin);
    expect(sharpSr).toBeGreaterThan(sharpBilin);

    // Alpha preservation check on small translucent RGBA image
    const smallAlpha = new Uint8Array(8 * 8 * 4);
    for (let i = 0; i < 64; i++) {
      smallAlpha[i * 4] = 200;
      smallAlpha[i * 4 + 1] = 100;
      smallAlpha[i * 4 + 2] = 50;
      smallAlpha[i * 4 + 3] = i < 32 ? 0 : 255;
    }
    const alphaRes = upscaler.upscaleRgba(smallAlpha, 8, 8);
    expect(alphaRes.width).toBe(32);
    expect(alphaRes.height).toBe(32);
    expect(alphaRes.rgba[3]).toBe(0);
    expect(alphaRes.rgba[alphaRes.rgba.length - 1]).toBe(255);

    // Unified async API matches synchronous WASM output bit-for-bit
    const asyncRes = await upscaler.upscaleRgbaAsync(smallAlpha, 8, 8);
    expect(asyncRes.backend).toBe(upscaler.backend);
    expect(asyncRes.rgba).toEqual(alphaRes.rgba);

    // Explicit "webgpu" preference rejects cleanly when navigator.gpu is absent
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      await expect(
        RealEsrganUpscaler.create({
          preferredBackend: "webgpu",
          modelBytes: new Uint8Array(readFileSync(I8_MODEL)),
        }),
      ).rejects.toThrow(/WebGPU/);
    }

    upscaler.dispose();
  });

  it("supports preferredBackend auto/wasm fallback and rejects explicit webgpu when unavailable", async () => {
    if (!existsSync(WASM_PATH)) {
      return;
    }

    // Build a minimal valid synthetic ESRG v1 Int8PerChannel binary (numFeat=4, numConv=0, upscale=4)
    const numFeat = 4;
    const upscale = 4;
    const lastOutC = 3 * upscale * upscale;
    const chunks: Uint8Array[] = [];
    const pushU16 = (v: number) => {
      const b = new Uint8Array(2);
      new DataView(b.buffer).setUint16(0, v, true);
      chunks.push(b);
    };
    const pushF32 = (v: number) => {
      const b = new Uint8Array(4);
      new DataView(b.buffer).setFloat32(0, v, true);
      chunks.push(b);
    };
    chunks.push(new Uint8Array([0x45, 0x53, 0x52, 0x47]));
    pushU16(1);
    pushU16(2); // Int8PerChannel
    pushU16(upscale);
    pushU16(numFeat);
    pushU16(0); // numConv
    pushU16(0);
    // firstConv: 3 -> 4 + PReLU
    for (let i = 0; i < numFeat; i++) pushF32(1.0);
    chunks.push(new Uint8Array(numFeat * 3 * 9));
    for (let i = 0; i < numFeat; i++) pushF32(0.0);
    for (let i = 0; i < numFeat; i++) pushF32(0.25);
    // lastConv: 4 -> 48
    for (let i = 0; i < lastOutC; i++) pushF32(1.0);
    chunks.push(new Uint8Array(lastOutC * numFeat * 9));
    for (let i = 0; i < lastOutC; i++) pushF32(0.0);
    const totalLen = chunks.reduce((s, c) => s + c.byteLength, 0);
    const syntheticEsr = new Uint8Array(totalLen);
    let off = 0;
    for (const c of chunks) {
      syntheticEsr.set(c, off);
      off += c.byteLength;
    }

    const wasmBytes = new Uint8Array(readFileSync(WASM_PATH));
    const relaxedBytes = existsSync(RELAXED_WASM_PATH)
      ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
      : undefined;

    const autoUpscaler = await RealEsrganUpscaler.create({
      preferredBackend: "auto",
      wasmUrl: wasmBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes: syntheticEsr,
    });
    expect(["wasm-relaxed-simd", "wasm-simd128"]).toContain(autoUpscaler.backend);

    const rgba = new Uint8Array(4 * 4 * 4).fill(120);
    const syncRes = autoUpscaler.upscaleRgba(rgba, 4, 4);
    const asyncRes = await autoUpscaler.upscaleRgbaAsync(rgba, 4, 4);
    expect(asyncRes.width).toBe(16);
    expect(asyncRes.height).toBe(16);
    expect(asyncRes.rgba).toEqual(syncRes.rgba);
    autoUpscaler.dispose();

    const wasmOnly = await RealEsrganUpscaler.create({
      preferredBackend: "wasm",
      wasmUrl: wasmBytes,
      relaxedWasmUrl: relaxedBytes,
      modelBytes: syntheticEsr,
    });
    expect(["wasm-relaxed-simd", "wasm-simd128"]).toContain(wasmOnly.backend);
    wasmOnly.dispose();

    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      await expect(
        RealEsrganUpscaler.create({
          preferredBackend: "webgpu",
          modelBytes: syntheticEsr,
        }),
      ).rejects.toThrow(/WebGPU/);
    }
  });
});
