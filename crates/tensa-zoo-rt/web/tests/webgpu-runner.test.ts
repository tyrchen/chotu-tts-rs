import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  GPU_COPY_DST,
  GPU_COPY_SRC,
  GPU_MAP_READ,
  GPU_STORAGE,
  GPU_UNIFORM,
  WebGpuModnetEngine,
  WebGpuRunner,
  acquireWebGpuDevice,
  alignGpuBufferSize,
  type WebGpuBufferLike,
  type WebGpuDeviceLike,
} from "../index";

interface MockBufferRecord {
  readonly buf: WebGpuBufferLike;
  readonly backing: Uint8Array;
  readonly size: number;
  readonly usage: number;
  readonly label?: string;
  destroyed: boolean;
  mapped: boolean;
  mapCount: number;
  unmapCount: number;
}

interface MockDispatchRecord {
  pipeline: unknown;
  bindGroup: unknown;
  wgX: number;
  wgY?: number;
  wgZ?: number;
}

function createMockGpuDevice() {
  const activeBuffers = new Set<WebGpuBufferLike>();
  const bufferRecords = new Map<WebGpuBufferLike, MockBufferRecord>();
  const dispatches: MockDispatchRecord[] = [];
  const bindGroupEntries: Array<Array<{ binding: number; resource: { buffer: WebGpuBufferLike } }>> = [];
  let shaderCompilations = 0;
  let pipelineCompilations = 0;
  let submitCount = 0;
  let copyCount = 0;
  let deviceDestroyed = false;

  const device: WebGpuDeviceLike = {
    createShaderModule({ code, label }) {
      shaderCompilations++;
      return { kind: "shader", code, label };
    },
    createComputePipeline({ compute, label }) {
      pipelineCompilations++;
      const layoutToken = { kind: "bgl", id: pipelineCompilations, label };
      return {
        getBindGroupLayout(index: number) {
          return { layoutToken, index, entryPoint: compute.entryPoint };
        },
      };
    },
    createBuffer({ size, usage, label }) {
      const backing = new Uint8Array(size);
      const rec: MockBufferRecord = {
        buf: undefined as unknown as WebGpuBufferLike,
        backing,
        size,
        usage,
        label,
        destroyed: false,
        mapped: false,
        mapCount: 0,
        unmapCount: 0,
      };
      const buf: WebGpuBufferLike = {
        destroy() {
          rec.destroyed = true;
          activeBuffers.delete(buf);
        },
        async mapAsync(mode: number) {
          if ((mode & GPU_MAP_READ) === 0) {
            throw new Error(`unexpected mapAsync mode ${mode}`);
          }
          rec.mapped = true;
          rec.mapCount++;
        },
        getMappedRange() {
          return rec.backing.buffer;
        },
        unmap() {
          rec.mapped = false;
          rec.unmapCount++;
        },
      };
      (rec as { buf: WebGpuBufferLike }).buf = buf;
      activeBuffers.add(buf);
      bufferRecords.set(buf, rec);
      return buf;
    },
    createBindGroup({ layout, entries }) {
      bindGroupEntries.push(entries);
      return { layout, entries };
    },
    createCommandEncoder() {
      const ops: Array<() => void> = [];
      return {
        beginComputePass() {
          let curPipe: unknown;
          let curBg: unknown;
          return {
            setPipeline(p) {
              curPipe = p;
            },
            setBindGroup(_idx, bg) {
              curBg = bg;
            },
            dispatchWorkgroups(wgX, wgY, wgZ) {
              dispatches.push({ pipeline: curPipe, bindGroup: curBg, wgX, wgY, wgZ });
            },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copyCount++;
          ops.push(() => {
            const s = bufferRecords.get(src)!;
            const d = bufferRecords.get(dst)!;
            d.backing.set(s.backing.subarray(srcOff, srcOff + size), dstOff);
          });
        },
        finish() {
          return { ops };
        },
      };
    },
    queue: {
      writeBuffer(buf, offset, data) {
        const rec = bufferRecords.get(buf)!;
        const src = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        rec.backing.set(src, offset);
      },
      submit(commands) {
        submitCount++;
        for (const cmd of commands as Array<{ ops: Array<() => void> }>) {
          for (const op of cmd.ops) op();
        }
      },
    },
    destroy() {
      deviceDestroyed = true;
    },
  };

  return {
    device,
    activeBuffers,
    bufferRecords,
    dispatches,
    bindGroupEntries,
    get shaderCompilations() {
      return shaderCompilations;
    },
    get pipelineCompilations() {
      return pipelineCompilations;
    },
    get submitCount() {
      return submitCount;
    },
    get copyCount() {
      return copyCount;
    },
    get deviceDestroyed() {
      return deviceDestroyed;
    },
  };
}

describe("WebGpuRunner shared WebGPU context", () => {
  test("alignGpuBufferSize rounds up to 4-byte boundary with 16-byte minimum", () => {
    expect(alignGpuBufferSize(0)).toBe(16);
    expect(alignGpuBufferSize(4)).toBe(16);
    expect(alignGpuBufferSize(16)).toBe(16);
    expect(alignGpuBufferSize(17)).toBe(20);
    expect(alignGpuBufferSize(24)).toBe(24);
    expect(alignGpuBufferSize(25)).toBe(28);
  });

  test("acquireWebGpuDevice reports clean errors when navigator.gpu is unavailable", async () => {
    await expect(acquireWebGpuDevice()).rejects.toThrow(/navigator\.gpu is unavailable/i);
    const runner = await WebGpuRunner.tryCreate();
    expect(runner).toBeNull();
  });

  test("caches compiled compute pipelines and encodes dispatches cleanly", () => {
    const mock = createMockGpuDevice();
    const runner = new WebGpuRunner(mock.device, false);

    const wgsl = "@compute @workgroup_size(16, 1, 1) fn main() {}";
    const p1 = runner.createComputePipeline(wgsl, "test-kernel");
    const p2 = runner.createComputePipeline(wgsl, "test-kernel-duplicate");
    expect(p1).toBe(p2);
    expect(mock.shaderCompilations).toBe(1);
    expect(mock.pipelineCompilations).toBe(1);
    expect(runner.cachedPipelineCount).toBe(1);

    const pAlt = runner.createComputePipeline(wgsl, "test-alt-entry", "alt_main");
    expect(pAlt).not.toBe(p1);
    expect(mock.pipelineCompilations).toBe(2);
    expect(runner.cachedPipelineCount).toBe(2);

    const u = runner.createUniformBuffer(new Uint32Array([1, 2, 3, 4]));
    const s = runner.createStorageBuffer(64);
    const bg = runner.createBindGroup(p1, [u, s]);
    const enc = runner.createCommandEncoder();
    runner.encodeDispatch(enc, p1, bg, 4, 2, 3);

    expect(mock.dispatches.length).toBe(1);
    expect(mock.dispatches[0]).toEqual({
      pipeline: p1,
      bindGroup: bg,
      wgX: 4,
      wgY: 2,
      wgZ: 3,
    });
    expect(mock.bindGroupEntries[0]!.map((e) => e.binding)).toEqual([0, 1]);

    runner.dispose();
  });

  test("creates typed buffers, performs single-submit readback, and disposes with zero leaks", async () => {
    const mock = createMockGpuDevice();
    const runner = new WebGpuRunner(mock.device, true);

    const payload = new Float32Array([1.5, -2.25, 3.75, 4.0, 5.5]);
    const src = runner.uploadStorageBuffer(payload, { usage: GPU_COPY_SRC, label: "src" });
    const uni = runner.createUniformBuffer(new Uint32Array([5, 0, 0, 0]), { label: "uni" });
    const staging = runner.createReadbackBuffer(payload.byteLength, { label: "staging" });

    // Also test external buffer registration via trackBuffer
    const ext = mock.device.createBuffer({ size: 16, usage: GPU_STORAGE });
    expect(runner.trackBuffer(ext)).toBe(ext);

    expect(runner.trackedBufferCount).toBe(4);
    expect(mock.activeBuffers.size).toBe(4);

    // Verify usage bitmasks & alignment
    expect(mock.bufferRecords.get(src)!.usage).toBe(GPU_STORAGE | GPU_COPY_DST | GPU_COPY_SRC);
    expect(mock.bufferRecords.get(src)!.size).toBe(20);
    expect(mock.bufferRecords.get(uni)!.usage).toBe(GPU_UNIFORM | GPU_COPY_DST);
    expect(mock.bufferRecords.get(uni)!.size).toBe(16);
    expect(mock.bufferRecords.get(staging)!.usage).toBe(GPU_COPY_DST | GPU_MAP_READ);

    // Verify writeBuffer updates storage data before single-submit readback
    const updated = new Float32Array([9.25, -0.5, 42.0, 1.0, -7.5]);
    runner.writeBuffer(src, updated);

    const enc = runner.createCommandEncoder();
    const outAb = await runner.submitAndReadback(enc, src, staging, updated.byteLength);
    expect(mock.copyCount).toBe(1);
    expect(mock.submitCount).toBe(1);

    const outF32 = new Float32Array(outAb);
    expect(Array.from(outF32)).toEqual(Array.from(updated));
    // Staging buffer must be unmapped after readback
    const stagingRec = mock.bufferRecords.get(staging)!;
    expect(stagingRec.mapCount).toBe(1);
    expect(stagingRec.unmapCount).toBe(1);
    expect(stagingRec.mapped).toBe(false);

    // Temporary buffers passed via `temps` are not permanently tracked unless `track: true`
    const temps: WebGpuBufferLike[] = [];
    const tmpBuf = runner.createStorageBuffer(32, { temps });
    expect(temps.length).toBe(1);
    expect(runner.trackedBufferCount).toBe(4);
    tmpBuf.destroy();
    expect(mock.activeBuffers.size).toBe(4);

    // Dispose must destroy every tracked buffer and owned device, and be idempotent
    runner.dispose();
    expect(runner.isDisposed).toBe(true);
    expect(runner.trackedBufferCount).toBe(0);
    expect(runner.cachedPipelineCount).toBe(0);
    expect(mock.activeBuffers.size).toBe(0);
    expect(mock.deviceDestroyed).toBe(true);

    // Idempotent second dispose & guard against use-after-dispose
    runner.dispose();
    expect(() => runner.createStorageBuffer(16)).toThrow(/disposed/i);
  });

  test("does not destroy caller-owned device on dispose()", () => {
    const mock = createMockGpuDevice();
    const runner = new WebGpuRunner(mock.device, false);
    runner.createStorageBuffer(32);
    expect(mock.activeBuffers.size).toBe(1);

    runner.dispose();
    expect(mock.activeBuffers.size).toBe(0);
    expect(mock.deviceDestroyed).toBe(false);
  });

  test("WebGpuModnetEngine delegates to WebGpuRunner with single submit and zero buffer leaks", async () => {
    const candidates = [
      resolve(import.meta.dir, "../../../../studio/public/models/modnet_i8.mnet"),
      "/Users/tchen/projects/mycode/rust/tensa-zoo/studio/public/models/modnet_i8.mnet",
    ];
    const mnetPath = candidates.find((p) => existsSync(p));
    if (!mnetPath) return;

    const mock = createMockGpuDevice();
    const bytes = new Uint8Array(readFileSync(mnetPath));
    const engine = await WebGpuModnetEngine.create(mock.device, bytes);
    expect(mock.pipelineCompilations).toBe(6);

    const persistentCount = mock.activeBuffers.size;
    expect(persistentCount).toBeGreaterThan(100);

    const rgba = new Uint8Array(64 * 64 * 4);
    const alpha = await engine.predictRgba(rgba, 64, 64);
    expect(alpha.length).toBe(64 * 64);
    expect(mock.submitCount).toBe(1);
    expect(mock.copyCount).toBe(1);
    expect(mock.dispatches.length).toBeGreaterThan(60);
    // All temporary buffers created during predictRgba must be destroyed immediately.
    expect(mock.activeBuffers.size).toBe(persistentCount);

    engine.dispose();
    expect(mock.activeBuffers.size).toBe(0);
    expect(mock.deviceDestroyed).toBe(false);
  });
});
