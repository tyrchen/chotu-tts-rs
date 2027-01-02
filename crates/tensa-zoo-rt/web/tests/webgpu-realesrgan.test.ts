import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  REALESRGAN_WGSL_SHADERS,
  ShardedWasmExecutor,
  WGSL_CONV2D_3X3_PRELU,
  WGSL_PIXEL_SHUFFLE_4X_RESIDUAL_RGBA,
  WGSL_RGBA_TO_CHW_F32,
  WebGpuRealEsrganEngine,
  isCrossOriginIsolated,
  parseEsrgBinary,
  registerCoiServiceWorker,
  type ShardedWorkerRequest,
  type WebGpuBufferLike,
  type WebGpuDeviceLike,
} from "../index";

/** Encodes a finite normal/zero f32 value to IEEE-754 binary16 bits for synthetic ESRG tests. */
function f32ToF16Bits(val: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const x = u32[0]!;
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = x & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

/** Builds a valid synthetic `ESRG` v1 binary for any precision (`1`=Fp16, `2`=I8PerCh, `3`=I8Group). */
function buildSyntheticEsrg(
  precCode: 1 | 2 | 3,
  opts: { upscale?: number; numFeat?: number; numConv?: number; groupSize?: number } = {},
): Uint8Array {
  const upscale = opts.upscale ?? 4;
  const numFeat = opts.numFeat ?? 8;
  const numConv = opts.numConv ?? 2;
  const groupSize = precCode === 3 ? (opts.groupSize ?? 36) : 0;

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

  chunks.push(new Uint8Array([0x45, 0x53, 0x52, 0x47])); // "ESRG"
  pushU16(1); // version
  pushU16(precCode);
  pushU16(upscale);
  pushU16(numFeat);
  pushU16(numConv);
  pushU16(groupSize);

  const writeLayer = (outC: number, inC: number, hasPrelu: boolean, layerIdx: number) => {
    const cols = inC * 9;
    const total = outC * cols;
    if (precCode === 1) {
      for (let r = 0; r < outC; r++) {
        for (let c = 0; c < cols; c++) {
          const val = ((r + c + layerIdx) % 7 - 3) * 0.125;
          pushU16(f32ToF16Bits(val));
        }
      }
    } else if (precCode === 2) {
      for (let r = 0; r < outC; r++) {
        pushF32(0.01 * (r + 1));
      }
      const q = new Uint8Array(total);
      for (let i = 0; i < total; i++) {
        const signed = ((i + layerIdx) % 11) - 5;
        q[i] = signed & 0xff;
      }
      chunks.push(q);
    } else {
      const nGroups = Math.ceil(cols / groupSize);
      for (let r = 0; r < outC; r++) {
        for (let g = 0; g < nGroups; g++) {
          pushU16(f32ToF16Bits(0.0625 * (g + 1)));
        }
      }
      const q = new Uint8Array(total);
      for (let i = 0; i < total; i++) {
        const signed = ((i * 3 + layerIdx) % 9) - 4;
        q[i] = signed & 0xff;
      }
      chunks.push(q);
    }

    for (let r = 0; r < outC; r++) {
      pushF32(0.05 * (r + 1) - 0.1);
    }
    if (hasPrelu) {
      for (let r = 0; r < outC; r++) {
        pushF32(0.2 + 0.01 * r);
      }
    }
  };

  writeLayer(numFeat, 3, true, 0);
  for (let i = 0; i < numConv; i++) {
    writeLayer(numFeat, numFeat, true, i + 1);
  }
  writeLayer(3 * upscale * upscale, numFeat, false, numConv + 1);

  const totalLen = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const out = new Uint8Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

describe("WebGPU Real-ESRGAN WGSL shaders & ESRG parser", () => {
  test("all 3 Real-ESRGAN WGSL shaders are compact, non-empty, and have valid @compute @workgroup_size entrypoints", () => {
    const entries = Object.entries(REALESRGAN_WGSL_SHADERS);
    expect(entries.length).toBe(3);

    let totalBytes = 0;
    for (const [name, src] of entries) {
      expect(src.trim().length, `${name} should be non-empty`).toBeGreaterThan(100);
      expect(src.includes("@compute"), `${name} missing @compute`).toBe(true);
      expect(src.includes("@workgroup_size("), `${name} missing @workgroup_size`).toBe(true);
      expect(src.includes("fn main("), `${name} missing fn main`).toBe(true);
      totalBytes += src.length;
    }
    expect(totalBytes).toBeLessThan(8 * 1024);
    expect(WGSL_RGBA_TO_CHW_F32).toContain("var<storage, read_write> chw");
    expect(WGSL_CONV2D_3X3_PRELU).toContain("has_prelu");
    expect(WGSL_PIXEL_SHUFFLE_4X_RESIDUAL_RGBA).toContain("out_rgba");
  });

  test("parseEsrgBinary decodes synthetic Fp16, Int8PerChannel, and Int8Group (group-36) binaries accurately", () => {
    // 1. Fp16
    const fp16Parsed = parseEsrgBinary(buildSyntheticEsrg(1, { numFeat: 8, numConv: 2 }));
    expect(fp16Parsed.version).toBe(1);
    expect(fp16Parsed.precision).toBe("fp16");
    expect(fp16Parsed.upscale).toBe(4);
    expect(fp16Parsed.numFeat).toBe(8);
    expect(fp16Parsed.numConv).toBe(2);
    expect(fp16Parsed.layers.length).toBe(4);
    expect(fp16Parsed.firstConv.weight.length).toBe(8 * 3 * 9);
    expect(fp16Parsed.firstConv.prelu?.length).toBe(8);
    expect(fp16Parsed.bodyConvs.length).toBe(2);
    expect(fp16Parsed.bodyConvs[0]!.weight.length).toBe(8 * 8 * 9);
    expect(fp16Parsed.lastConv.outC).toBe(48);
    expect(fp16Parsed.lastConv.weight.length).toBe(48 * 8 * 9);
    expect(fp16Parsed.lastConv.prelu).toBeNull();
    // Exact check on element (0, 0) of firstConv: ((0 + 0 + 0) % 7 - 3) * 0.125 = -0.375
    expect(fp16Parsed.firstConv.weight[0]).toBeCloseTo(-0.375, 6);
    expect(fp16Parsed.firstConv.bias[0]).toBeCloseTo(-0.05, 6);
    expect(fp16Parsed.firstConv.prelu![0]).toBeCloseTo(0.2, 6);

    // 2. Int8PerChannel
    const i8PcParsed = parseEsrgBinary(buildSyntheticEsrg(2, { numFeat: 8, numConv: 1 }));
    expect(i8PcParsed.precision).toBe("i8-per-channel");
    expect(i8PcParsed.layers.length).toBe(3);
    // Row 0 scale = 0.01, q[0] = -5 => -0.05
    expect(i8PcParsed.firstConv.weight[0]).toBeCloseTo(-0.05, 6);
    // Row 1 scale = 0.02, q[27] = ((27 % 11) - 5) = 0
    expect(i8PcParsed.firstConv.weight[27]).toBeCloseTo(0.0, 6);

    // 3. Int8Group (group-36, full 34-layer SRVGGNetCompact topology)
    const i8GrpParsed = parseEsrgBinary(
      buildSyntheticEsrg(3, { numFeat: 8, numConv: 32, groupSize: 36 }),
    );
    expect(i8GrpParsed.precision).toBe("i8-group");
    expect(i8GrpParsed.groupSize).toBe(36);
    expect(i8GrpParsed.layers.length).toBe(34);
    // Body layer 0 has cols = 8*9 = 72 => 2 groups of 36: group 0 scale=0.0625, group 1 scale=0.125
    // For i=0, layerIdx=1: q = (1 % 9) - 4 = -3 => -3 * 0.0625 = -0.1875
    expect(i8GrpParsed.bodyConvs[0]!.weight[0]).toBeCloseTo(-0.1875, 6);
    // For i=36, layerIdx=1: q = ((36*3 + 1) % 9) - 4 = (109 % 9) - 4 = 1 - 4 = -3 => -3 * 0.125 = -0.375
    expect(i8GrpParsed.bodyConvs[0]!.weight[36]).toBeCloseTo(-0.375, 6);

    for (const layer of i8GrpParsed.layers) {
      for (let i = 0; i < layer.weight.length; i++) {
        expect(Number.isFinite(layer.weight[i])).toBe(true);
      }
      for (let i = 0; i < layer.bias.length; i++) {
        expect(Number.isFinite(layer.bias[i])).toBe(true);
      }
      if (layer.prelu) {
        for (let i = 0; i < layer.prelu.length; i++) {
          expect(Number.isFinite(layer.prelu[i])).toBe(true);
        }
      }
    }

    // Invalid headers / trailing bytes must throw
    expect(() => parseEsrgBinary(new Uint8Array([0, 1, 2, 3]))).toThrow();
    const valid = buildSyntheticEsrg(1, { numFeat: 4, numConv: 0 });
    const withTrailing = new Uint8Array(valid.byteLength + 1);
    withTrailing.set(valid);
    expect(() => parseEsrgBinary(withTrailing)).toThrow(/trailing/);
  });

  test("parseEsrgBinary decodes real 34-layer INT8 Real-ESRGAN General x4v3 checkpoint", () => {
    const candidates = [
      resolve(import.meta.dir, "../../../../studio/public/models/realesrgan_general_x4v3_i8.esr"),
      "/Users/tchen/projects/mycode/rust/tensa-zoo/studio/public/models/realesrgan_general_x4v3_i8.esr",
    ];
    const modelPath = candidates.find((p) => existsSync(p));
    if (!modelPath) return;

    const bytes = new Uint8Array(readFileSync(modelPath));
    const parsed = parseEsrgBinary(bytes);

    expect(parsed.version).toBe(1);
    expect(parsed.precision).toBe("i8-group");
    expect(parsed.upscale).toBe(4);
    expect(parsed.numFeat).toBe(64);
    expect(parsed.numConv).toBe(32);
    expect(parsed.groupSize).toBe(36);
    expect(parsed.layers.length).toBe(34);

    // Layer 0: 3 -> 64 + PReLU
    expect(parsed.firstConv.inC).toBe(3);
    expect(parsed.firstConv.outC).toBe(64);
    expect(parsed.firstConv.weight.length).toBe(64 * 3 * 9);
    expect(parsed.firstConv.bias.length).toBe(64);
    expect(parsed.firstConv.prelu?.length).toBe(64);

    // Layers 1..32: 64 -> 64 + PReLU
    expect(parsed.bodyConvs.length).toBe(32);
    for (const layer of parsed.bodyConvs) {
      expect(layer.inC).toBe(64);
      expect(layer.outC).toBe(64);
      expect(layer.weight.length).toBe(64 * 64 * 9);
      expect(layer.bias.length).toBe(64);
      expect(layer.prelu?.length).toBe(64);
    }

    // Layer 33: 64 -> 48 (no PReLU)
    expect(parsed.lastConv.inC).toBe(64);
    expect(parsed.lastConv.outC).toBe(48);
    expect(parsed.lastConv.weight.length).toBe(48 * 64 * 9);
    expect(parsed.lastConv.bias.length).toBe(48);
    expect(parsed.lastConv.prelu).toBeNull();

    // Verify all decoded weights, biases, and PReLU slopes are finite and non-zero
    let nonZeroWeights = 0;
    for (const layer of parsed.layers) {
      for (let i = 0; i < layer.weight.length; i++) {
        const w = layer.weight[i]!;
        expect(Number.isFinite(w)).toBe(true);
        if (w !== 0) nonZeroWeights++;
      }
      for (let i = 0; i < layer.bias.length; i++) {
        expect(Number.isFinite(layer.bias[i])).toBe(true);
      }
      if (layer.prelu) {
        for (let i = 0; i < layer.prelu.length; i++) {
          expect(Number.isFinite(layer.prelu[i])).toBe(true);
        }
      }
    }
    expect(nonZeroWeights).toBeGreaterThan(100_000);
  });

  test("WebGpuRealEsrganEngine uploads 34 layers once, submits single command buffer, and disposes cleanly", async () => {
    const activeBuffers = new Set<WebGpuBufferLike>();
    let totalCreated = 0;
    let totalDestroyed = 0;
    let submitCount = 0;
    let computePassCount = 0;
    let copyCount = 0;
    let deviceDestroyed = false;

    const mockDevice: WebGpuDeviceLike = {
      createShaderModule: () => ({}),
      createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createBuffer: ({ size }) => {
        totalCreated++;
        const backing = new ArrayBuffer(size);
        const buf: WebGpuBufferLike = {
          destroy() {
            if (activeBuffers.delete(buf)) totalDestroyed++;
          },
          async mapAsync() {
            // no-op
          },
          getMappedRange() {
            return backing;
          },
          unmap() {
            // no-op
          },
        };
        activeBuffers.add(buf);
        return buf;
      },
      createBindGroup: () => ({}),
      createCommandEncoder: () => ({
        beginComputePass: () => {
          computePassCount++;
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        copyBufferToBuffer() {
          copyCount++;
        },
        finish: () => ({}),
      }),
      queue: {
        writeBuffer() {},
        submit() {
          submitCount++;
        },
      },
      destroy() {
        deviceDestroyed = true;
      },
    };

    const bytes = buildSyntheticEsrg(3, { numFeat: 8, numConv: 32, groupSize: 36 });
    const engine = await WebGpuRealEsrganEngine.create(mockDevice, bytes);
    expect(engine.scale).toBe(4);
    expect(engine.numFeat).toBe(8);
    expect(engine.numConv).toBe(32);

    // 1 dummyPrelu + 34 weights + 34 biases + 33 prelus = 102 persistent GPU buffers
    const persistentBuffers = activeBuffers.size;
    expect(persistentBuffers).toBe(102);

    const rgba = new Uint8Array(8 * 6 * 4);
    const out = await engine.upscaleRgba(rgba, 8, 6);
    expect(out.byteLength).toBe(32 * 24 * 4);
    expect(submitCount).toBe(1);
    expect(computePassCount).toBe(36); // 1 RGBA->CHW + 34 Conv3x3 + 1 PixelShuffle
    expect(copyCount).toBe(1);
    // All per-call temporary buffers must be released immediately
    expect(activeBuffers.size).toBe(persistentBuffers);

    engine.dispose();
    expect(activeBuffers.size).toBe(0);
    expect(totalDestroyed).toBe(totalCreated);
    // Caller-owned device should not be destroyed by engine.dispose()
    expect(deviceDestroyed).toBe(false);
  });
});

describe("COOP/COEP helpers & ShardedWasmExecutor", () => {
  test("isCrossOriginIsolated and registerCoiServiceWorker degrade safely outside browsers", async () => {
    expect(typeof isCrossOriginIsolated()).toBe("boolean");
    const reg = await registerCoiServiceWorker("./coi-sw.js");
    if (!isCrossOriginIsolated()) {
      expect(reg.supported).toBe(false);
      expect(reg.registered).toBe(false);
    }
  });

  test("ShardedWasmExecutor produces bit-exact deterministic output in both SharedArrayBuffer and Transferable modes", async () => {
    const totalTiles = 37;
    const elementsPerTile = 4;
    const totalElements = totalTiles * elementsPerTile;
    const input = new Float32Array(totalElements);
    for (let i = 0; i < totalElements; i++) {
      input[i] = Math.sin(i * 0.23) * 1.5 + 0.25;
    }

    // Deterministic shard kernel: y[i] = x[i] * 2.5 - 0.125 + tileIdx * 0.01
    const shardKernel = async (req: ShardedWorkerRequest) => {
      await Promise.resolve();
      const { tileStart, tileEnd, elementOffset, elementLength, shardIndex } = req.shard;
      if (req.mode === "shared-array-buffer") {
        const src = new Float32Array(req.sharedInput!);
        const dst = new Float32Array(req.sharedOutput!);
        for (let t = tileStart; t < tileEnd; t++) {
          const base = t * elementsPerTile;
          for (let k = 0; k < elementsPerTile; k++) {
            dst[base + k] = src[base + k]! * 2.5 - 0.125 + t * 0.01;
          }
        }
        return { shardIndex, tileStart, tileEnd };
      }

      const src = new Float32Array(req.input!);
      const slice = new Float32Array(elementLength);
      for (let t = tileStart; t < tileEnd; t++) {
        const srcBase = t * elementsPerTile;
        const dstBase = srcBase - elementOffset;
        for (let k = 0; k < elementsPerTile; k++) {
          slice[dstBase + k] = src[srcBase + k]! * 2.5 - 0.125 + t * 0.01;
        }
      }
      return { shardIndex, tileStart, tileEnd, output: slice };
    };

    const singleExec = ShardedWasmExecutor.fromRunner(1, shardKernel);
    const multiExec = ShardedWasmExecutor.fromRunner(4, shardKernel);

    const baseline = await singleExec.execute({
      totalTiles,
      elementsPerTile,
      input,
      forceMode: "transferable",
    });
    expect(baseline.shardCount).toBe(1);
    expect(baseline.mode).toBe("transferable");

    const transfer4 = await multiExec.execute({
      totalTiles,
      elementsPerTile,
      input,
      forceMode: "transferable",
    });
    expect(transfer4.shardCount).toBe(4);
    expect(transfer4.mode).toBe("transferable");
    expect(transfer4.ranges).toEqual([
      { start: 0, end: 10 },
      { start: 10, end: 19 },
      { start: 19, end: 28 },
      { start: 28, end: 37 },
    ]);
    expect(transfer4.output).toEqual(baseline.output);

    if (typeof SharedArrayBuffer !== "undefined") {
      const sab4 = await multiExec.execute({
        totalTiles,
        elementsPerTile,
        input,
        forceMode: "shared-array-buffer",
      });
      expect(sab4.shardCount).toBe(4);
      expect(sab4.mode).toBe("shared-array-buffer");
      expect(sab4.output.buffer instanceof SharedArrayBuffer).toBe(true);
      expect(Array.from(sab4.output)).toEqual(Array.from(baseline.output));

      // Verify auto-detection picks SAB when crossOriginIsolated === true
      const prevIsolated = (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated;
      try {
        (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated = true;
        expect(isCrossOriginIsolated()).toBe(true);
        expect(multiExec.resolveMode()).toBe("shared-array-buffer");
        const autoSab = await multiExec.execute({ totalTiles, elementsPerTile, input });
        expect(autoSab.mode).toBe("shared-array-buffer");
        expect(Array.from(autoSab.output)).toEqual(Array.from(baseline.output));
      } finally {
        (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated = prevIsolated;
      }
    }

    // Verify custom scatterShard hook in Transferable mode
    const scattered = await multiExec.execute({
      totalTiles,
      elementsPerTile,
      input,
      forceMode: "transferable",
      scatterShard: (shard, shardOut, target) => {
        target.set(shardOut, shard.elementOffset);
      },
    });
    expect(scattered.output).toEqual(baseline.output);

    singleExec.dispose();
    multiExec.dispose();
  });
});
