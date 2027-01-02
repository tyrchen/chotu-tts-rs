import { describe, expect, it } from "bun:test";
import {
  BinaryWriter,
  ONNX_DTYPE,
  ProtoReader,
  assertNotDisposed,
  bf16BitsToF32,
  f16BitsToF32,
  f32ToF16Bits,
  initZooWasm,
  initZooWasmStreaming,
  isRelaxedSimdEnabled,
  loadChunkedWasmModel,
  parseOnnxInitializers,
  parseOnnxTensorProto,
  parsePackedVarints,
  parseProtoFields,
  parseSafetensors,
  quantizeGroupQ4,
  quantizePerChannelI8,
  resolveBinarySource,
  resolveModelBytes,
  resolveOptimalWasmUrl,
  resolveWasmSource,
  toUint8Array,
  transpose2d,
  type ChunkedWasmLoader,
  type ModelFetchProgress,
} from "../index";

// Helpers to construct synthetic protobuf wire messages for ONNX tests
function encodeVarint(val: bigint | number): Uint8Array {
  let v = typeof val === "bigint" ? BigInt.asUintN(64, val) : BigInt.asUintN(64, BigInt(val));
  const out: number[] = [];
  while (true) {
    const byte = Number(v & 0x7fn);
    v >>= 7n;
    if (v === 0n) {
      out.push(byte);
      break;
    }
    out.push(byte | 0x80);
  }
  return new Uint8Array(out);
}

function pbTag(fieldNum: number, wireType: number): Uint8Array {
  return encodeVarint((BigInt(fieldNum) << 3n) | BigInt(wireType));
}

function pbBytes(fieldNum: number, payload: Uint8Array): Uint8Array {
  const w = new BinaryWriter();
  w.writeBytes(pbTag(fieldNum, 2));
  w.writeBytes(encodeVarint(payload.byteLength));
  w.writeBytes(payload);
  return w.toUint8Array();
}

function pbString(fieldNum: number, s: string): Uint8Array {
  return pbBytes(fieldNum, new TextEncoder().encode(s));
}

function pbVarint(fieldNum: number, v: bigint | number): Uint8Array {
  const w = new BinaryWriter();
  w.writeBytes(pbTag(fieldNum, 0));
  w.writeBytes(encodeVarint(v));
  return w.toUint8Array();
}

function pbFloat32(fieldNum: number, v: number): Uint8Array {
  const w = new BinaryWriter();
  w.writeBytes(pbTag(fieldNum, 5));
  w.writeF32(v);
  return w.toUint8Array();
}

function concatBytes(...parts: Uint8Array[]): Uint8Array {
  const w = new BinaryWriter();
  for (const p of parts) w.writeBytes(p);
  return w.toUint8Array();
}

describe("sdk-loader", () => {
  it("resolves Uint8Array and ArrayBuffer sources directly without fetching", async () => {
    const u8 = new Uint8Array([1, 2, 3, 4]);
    expect(await resolveBinarySource(u8)).toBe(u8);

    const ab = new Uint8Array([10, 20, 30]).buffer;
    const fromAb = await resolveBinarySource(ab);
    expect(Array.from(fromAb)).toEqual([10, 20, 30]);
  });

  it("resolves string and URL sources via fetchModelBytes with HTML rejection and HF fallback", async () => {
    const calls: string[] = [];
    const mockFetch = (async (input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      calls.push(url);
      if (url.includes("local.example")) {
        return new Response("<!DOCTYPE html><html><body>SPA 404</body></html>", {
          status: 200,
          headers: { "content-type": "text/html" },
        });
      }
      return new Response(new Uint8Array([0x53, 0x56, 0x41, 0x44]), {
        status: 200,
        headers: { "content-type": "application/octet-stream" },
      });
    }) as unknown as typeof fetch;

    const bytes = await resolveModelBytes({
      assetBaseUrl: "https://local.example",
      defaultModelFile: "silero_vad_v5_fp16.svad",
      fetchOptions: { fetchImpl: mockFetch, noCache: true },
    });
    expect(Array.from(bytes)).toEqual([0x53, 0x56, 0x41, 0x44]);
    expect(calls.length).toBe(2);
    expect(calls[0]).toBe("https://local.example/models/silero_vad_v5_fp16.svad");
    expect(calls[1]).toContain("huggingface.co/mlpupil/tensa-zoo-models");

    // Also test URL instance source
    const fromUrl = await resolveBinarySource(new URL("https://cdn.example/test.bin"), {
      fetchImpl: mockFetch,
      noCache: true,
    });
    expect(Array.from(fromUrl)).toEqual([0x53, 0x56, 0x41, 0x44]);
  });

  it("normalizes WASM sources and picks optimal relaxed/baseline variant", () => {
    const ab = new Uint8Array([0x00, 0x61, 0x73, 0x6d]).buffer;
    const normalized = resolveWasmSource(ab);
    expect(normalized).toBeInstanceOf(Uint8Array);
    expect((normalized as Uint8Array).byteLength).toBe(4);

    const url = new URL("https://example.com/core.wasm");
    expect(resolveWasmSource(url)).toBe(url);
    expect(resolveWasmSource("core.wasm")).toBe("core.wasm");

    expect(resolveOptimalWasmUrl("base.wasm")).toBe("base.wasm");
    const chosen = resolveOptimalWasmUrl("base.wasm", "relaxed.wasm");
    expect(chosen).toBe(isRelaxedSimdEnabled() ? "relaxed.wasm" : "base.wasm");
  });

  it("initializes mock WASM glue, parses capabilities_json(), and reports backend tier", async () => {
    let initArg: unknown = null;
    let receivedBytesLen = 0;

    const mockMod = {
      default: async (input?: unknown) => {
        initArg = input;
      },
      WasmMockModel: class {
        readonly bytes: Uint8Array;
        constructor(bytes: Uint8Array) {
          this.bytes = bytes;
          receivedBytesLen = bytes.byteLength;
        }
        static capabilities_json(): string {
          return JSON.stringify({ runtime: "tensa-zoo-rt", simd128: true, relaxedSimd: true });
        }
      },
    };

    const res = await initZooWasm({
      importGlue: async () => mockMod,
      wasmUrl: "https://example.com/base.wasm",
      relaxedWasmUrl: "https://example.com/relaxed.wasm",
      modelBytes: new Uint8Array([1, 2, 3, 4, 5]),
      instantiate: (m, bytes) => new m.WasmMockModel(bytes),
    });

    expect(receivedBytesLen).toBe(5);
    expect(res.backend).toBe("wasm-relaxed-simd");
    expect(res.capabilities.relaxedSimd).toBe(true);
    expect(res.mod).toBe(mockMod);
    expect(res.handle.bytes.byteLength).toBe(5);
    const expectedUrl = isRelaxedSimdEnabled()
      ? "https://example.com/relaxed.wasm"
      : "https://example.com/base.wasm";
    expect(initArg).toEqual({ module_or_path: expectedUrl });

    // Scalar capability fallback check
    const scalarRes = await initZooWasm({
      importGlue: async () => ({
        default: async () => {},
        WasmScalar: class {
          static capabilities_json(): string {
            return JSON.stringify({ simd128: false, relaxedSimd: false });
          }
        },
      }),
      modelBytes: new Uint8Array([9]),
      instantiate: () => ({ ok: true }),
    });
    expect(scalarRes.backend).toBe("wasm-scalar");
  });

  it("enforces assertNotDisposed and converts Uint8ClampedArray via toUint8Array", () => {
    expect(() => assertNotDisposed(false, "MockSdk")).not.toThrow();
    expect(() => assertNotDisposed(true, "MockSdk")).toThrow(/MockSdk has been disposed/);

    const clamped = new Uint8ClampedArray([10, 20, 30, 255]);
    const u8 = toUint8Array(clamped);
    expect(u8).toBeInstanceOf(Uint8Array);
    expect(Array.from(u8)).toEqual([10, 20, 30, 255]);
  });
});

describe("sdk-loader: streaming chunked WASM loader", () => {
  class MockChunkedLoader implements ChunkedWasmLoader<{ payload: Uint8Array }> {
    readonly declaredTotal: number;
    readonly chunks: Uint8Array[] = [];
    freed = false;
    finished = false;
    private received = 0;

    constructor(totalBytes: number) {
      this.declaredTotal = totalBytes;
    }

    append_chunk(chunk: Uint8Array): number {
      this.chunks.push(new Uint8Array(chunk));
      this.received += chunk.byteLength;
      return this.received;
    }

    finish(): { payload: Uint8Array } {
      this.finished = true;
      const out = new Uint8Array(this.received);
      let off = 0;
      for (const c of this.chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return { payload: out };
    }

    free(): void {
      this.freed = true;
    }
  }

  it("streams ReadableStream with HF fallback on HTML/404, emits progress, and builds handle", async () => {
    const expected = new Uint8Array(25);
    for (let i = 0; i < expected.length; i++) expected[i] = i + 1;

    const calls: string[] = [];
    const mockFetch = (async (input: string | URL | Request) => {
      const url =
        typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      calls.push(url);
      if (url.includes("local.example")) {
        // Simulate SPA returning HTML with 200 and no HTML content-type header
        const htmlStream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(new TextEncoder().encode("<!DOCTYPE html><html>SPA</html>"));
            controller.close();
          },
        });
        return new Response(htmlStream, {
          status: 200,
          headers: { "content-type": "application/octet-stream" },
        });
      }
      const binStream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(expected.subarray(0, 10));
          controller.enqueue(expected.subarray(10, 20));
          controller.enqueue(expected.subarray(20));
          controller.close();
        },
      });
      return new Response(binStream, {
        status: 200,
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(expected.byteLength),
        },
      });
    }) as unknown as typeof fetch;

    const createdLoaders: MockChunkedLoader[] = [];
    const progressEvents: ModelFetchProgress[] = [];

    const res = await loadChunkedWasmModel({
      assetBaseUrl: "https://local.example",
      defaultModelFile: "smollm2_135m_instruct_q4.sllm",
      chunkBytes: 6,
      onProgress: (p) => progressEvents.push(p),
      fetchOptions: { fetchImpl: mockFetch, noCache: true },
      createLoader: (total) => {
        const loader = new MockChunkedLoader(total);
        createdLoaders.push(loader);
        return loader;
      },
    });

    expect(calls.length).toBe(2);
    expect(calls[0]).toBe("https://local.example/models/smollm2_135m_instruct_q4.sllm");
    expect(calls[1]).toContain("huggingface.co/mlpupil/tensa-zoo-models");
    // HTML fallback was rejected before creating any WASM loader.
    expect(createdLoaders.length).toBe(1);
    const loader = createdLoaders[0]!;
    expect(loader.declaredTotal).toBe(expected.byteLength);
    expect(loader.finished).toBe(true);
    expect(loader.freed).toBe(false);
    expect(Math.max(...loader.chunks.map((c) => c.byteLength))).toBeLessThanOrEqual(6);
    expect(Array.from(res.handle.payload)).toEqual(Array.from(expected));
    expect(res.source).toBe("remote");
    expect(res.totalBytes).toBe(expected.byteLength);
    expect(progressEvents.length).toBeGreaterThanOrEqual(3);
    expect(progressEvents[progressEvents.length - 1]!.loaded).toBe(expected.byteLength);
    expect(progressEvents[progressEvents.length - 1]!.source).toBe("remote");
  });

  it("passes totalBytes=0 to loader when Content-Length is omitted (unknown length)", async () => {
    const payload = new Uint8Array([0x53, 0x4c, 0x4c, 0x4d, 1, 2, 3, 4, 5, 6]);
    const mockFetch = (async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(payload.subarray(0, 4));
          controller.enqueue(payload.subarray(4));
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "content-type": "application/octet-stream" },
      });
    }) as unknown as typeof fetch;

    let observedTotal = -1;
    const res = await loadChunkedWasmModel({
      modelUrl: "https://cdn.example/unknown_len.sllm",
      fetchOptions: { fetchImpl: mockFetch, noCache: true },
      createLoader: (total) => {
        observedTotal = total;
        return new MockChunkedLoader(total);
      },
    });

    expect(observedTotal).toBe(0);
    expect(res.totalBytes).toBe(payload.byteLength);
    expect(Array.from(res.handle.payload)).toEqual(Array.from(payload));
  });

  it("chunks pre-loaded Uint8Array and ArrayBuffer inputs with max chunk <= chunkBytes", async () => {
    const data = new Uint8Array(100);
    for (let i = 0; i < data.length; i++) data[i] = i & 0xff;

    let loader!: MockChunkedLoader;
    const events: ModelFetchProgress[] = [];
    const res = await loadChunkedWasmModel({
      modelBytes: data,
      chunkBytes: 16,
      onProgress: (p) => events.push(p),
      createLoader: (total) => {
        loader = new MockChunkedLoader(total);
        return loader;
      },
    });

    expect(loader.declaredTotal).toBe(100);
    expect(loader.chunks.length).toBe(7); // ceil(100 / 16)
    expect(Math.max(...loader.chunks.map((c) => c.byteLength))).toBeLessThanOrEqual(16);
    expect(Array.from(res.handle.payload)).toEqual(Array.from(data));
    expect(res.source).toBe("memory");
    expect(events.length).toBe(7);
    expect(events[events.length - 1]!.loaded).toBe(100);

    // ArrayBuffer input also works identically
    let abLoader!: MockChunkedLoader;
    const abRes = await loadChunkedWasmModel({
      modelBytes: data.buffer,
      chunkBytes: 32,
      createLoader: (total) => {
        abLoader = new MockChunkedLoader(total);
        return abLoader;
      },
    });
    expect(abLoader.chunks.length).toBe(4);
    expect(Math.max(...abLoader.chunks.map((c) => c.byteLength))).toBeLessThanOrEqual(32);
    expect(Array.from(abRes.handle.payload)).toEqual(Array.from(data));
  });

  it("calls loader.free() cleanly on mid-stream network failure and append_chunk error", async () => {
    // 1. Mid-stream network error after first chunk
    let netLoader!: MockChunkedLoader;
    const brokenFetch = (async () => {
      let sent = false;
      const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
          if (!sent) {
            sent = true;
            controller.enqueue(new Uint8Array([0x53, 0x4c, 0x4c, 0x4d, 1, 2]));
          } else {
            controller.error(new Error("simulated TCP reset"));
          }
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "content-type": "application/octet-stream", "content-length": "100" },
      });
    }) as unknown as typeof fetch;

    await expect(
      loadChunkedWasmModel({
        modelUrl: "https://cdn.example/broken.sllm",
        fetchOptions: { fetchImpl: brokenFetch, noCache: true },
        createLoader: (total) => {
          netLoader = new MockChunkedLoader(total);
          return netLoader;
        },
      }),
    ).rejects.toThrow(/simulated TCP reset/);
    expect(netLoader.freed).toBe(true);
    expect(netLoader.finished).toBe(false);

    // 2. WASM loader error during append_chunk on pre-loaded bytes
    let freedOnChunkErr = false;
    await expect(
      loadChunkedWasmModel({
        modelBytes: new Uint8Array(64),
        chunkBytes: 16,
        createLoader: () => ({
          append_chunk: () => {
            throw new Error("chunk overflow");
          },
          finish: () => ({}),
          free: () => {
            freedOnChunkErr = true;
          },
        }),
      }),
    ).rejects.toThrow(/chunk overflow/);
    expect(freedOnChunkErr).toBe(true);
  });

  it("initZooWasmStreaming uses Wasm*Loader when present and falls back cleanly when absent", async () => {
    const payload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

    // 1. Module with chunked loader
    const streamingRes = await initZooWasmStreaming({
      importGlue: async () => ({
        default: async () => {},
        WasmModel: class {
          static capabilities_json() {
            return JSON.stringify({ simd128: true, relaxedSimd: false });
          }
        },
        WasmModelLoader: MockChunkedLoader,
      }),
      modelBytes: payload,
      chunkBytes: 3,
      getLoader: (m) => m.WasmModelLoader,
      instantiateFallback: () => {
        throw new Error("fallback should not be called when loader exists");
      },
    });
    expect(streamingRes.usedStreamingLoader).toBe(true);
    expect(streamingRes.backend).toBe("wasm-simd128");
    expect(Array.from(streamingRes.handle.payload)).toEqual(Array.from(payload));

    // 2. Older module without chunked loader falls back transparently
    const fallbackRes = await initZooWasmStreaming({
      importGlue: async () => ({
        default: async () => {},
        WasmModel: class {
          readonly bytes: Uint8Array;
          constructor(bytes: Uint8Array) {
            this.bytes = bytes;
          }
          static capabilities_json() {
            return JSON.stringify({ simd128: true, relaxedSimd: true });
          }
        },
      }),
      modelBytes: payload,
      getLoader: () => undefined,
      instantiateFallback: (m, bytes) => new m.WasmModel(bytes),
    });
    expect(fallbackRes.usedStreamingLoader).toBe(false);
    expect(fallbackRes.backend).toBe("wasm-relaxed-simd");
    expect(Array.from(fallbackRes.handle.bytes)).toEqual(Array.from(payload));
  });
});

describe("pack-utils: float16 / bfloat16", () => {
  it("round-trips normal, negative, zero, subnormal, infinity, and NaN values", () => {
    expect(f32ToF16Bits(0)).toBe(0x0000);
    expect(f32ToF16Bits(-0)).toBe(0x8000);
    expect(f32ToF16Bits(1.0)).toBe(0x3c00);
    expect(f32ToF16Bits(-2.0)).toBe(0xc000);
    expect(f32ToF16Bits(0.5)).toBe(0x3800);
    expect(f32ToF16Bits(65504)).toBe(0x7bff);
    expect(f32ToF16Bits(Infinity)).toBe(0x7c00);
    expect(f32ToF16Bits(-Infinity)).toBe(0xfc00);
    expect(Number.isNaN(f16BitsToF32(f32ToF16Bits(NaN)))).toBe(true);

    for (const v of [0, 1, -1, 0.25, -0.125, 3.5, 42.5, 0.00006103515625, 1e-5]) {
      const rt = f16BitsToF32(f32ToF16Bits(v));
      expect(Math.abs(rt - v)).toBeLessThan(Math.max(1e-6, Math.abs(v) * 1e-3));
    }
    expect(f16BitsToF32(0x7c00)).toBe(Infinity);
    expect(f16BitsToF32(0xfc00)).toBe(-Infinity);
    expect(Object.is(f16BitsToF32(0x8000), -0)).toBe(true);

    // BF16 exact tests: 1.0 = 0x3f80, -2.5 = 0xc020, 0.5 = 0x3f00
    expect(bf16BitsToF32(0x3f80)).toBe(1.0);
    expect(bf16BitsToF32(0xc020)).toBe(-2.5);
    expect(bf16BitsToF32(0x3f00)).toBe(0.5);
  });
});

describe("pack-utils: BinaryWriter & transpose2d", () => {
  it("writes all primitive types and grows cleanly beyond initial capacity", () => {
    const w = new BinaryWriter(16);
    w.writeMagic("TEST")
      .writeU8(0xab)
      .writeU16(0x1234)
      .writeU32(0xdeadbeef)
      .writeI32(-42)
      .writeF32(1.5)
      .writeF16Array(new Float32Array([1.0, -2.0]))
      .writeF32Array(new Float32Array([3.25, -0.5]))
      .writeI8Array(new Int8Array([-127, 0, 127]))
      .writeStringU16("你好");

    const out = w.toUint8Array();
    const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
    expect(new TextDecoder().decode(out.subarray(0, 4))).toBe("TEST");
    expect(out[4]).toBe(0xab);
    expect(dv.getUint16(5, true)).toBe(0x1234);
    expect(dv.getUint32(7, true)).toBe(0xdeadbeef);
    expect(dv.getInt32(11, true)).toBe(-42);
    expect(dv.getFloat32(15, true)).toBe(1.5);
    expect(f16BitsToF32(dv.getUint16(19, true))).toBe(1.0);
    expect(f16BitsToF32(dv.getUint16(21, true))).toBe(-2.0);
    expect(dv.getFloat32(23, true)).toBe(3.25);
    expect(dv.getFloat32(27, true)).toBe(-0.5);
    expect(dv.getInt8(31)).toBe(-127);
    expect(dv.getInt8(32)).toBe(0);
    expect(dv.getInt8(33)).toBe(127);
    const strLen = dv.getUint16(34, true);
    expect(strLen).toBe(6);
    expect(new TextDecoder().decode(out.subarray(36, 36 + strLen))).toBe("你好");
    expect(out.byteLength).toBe(42);
  });

  it("transposes 2D row-major matrices", () => {
    const t = transpose2d(new Float32Array([1, 2, 3, 4, 5, 6]), 2, 3);
    expect(Array.from(t)).toEqual([1, 4, 2, 5, 3, 6]);
  });
});

describe("pack-utils: quantization (INT8 & Group Q4)", () => {
  it("quantizes per-channel INT8 with f16 and f32 scales accurately", () => {
    const rows = 3;
    const cols = 16;
    const weights = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        weights[r * cols + c] = Math.sin(r * 7 + c * 0.5) * (r + 1);
      }
    }

    for (const fmt of ["f16", "f32"] as const) {
      const q = quantizePerChannelI8(weights, rows, cols, fmt);
      expect(q.scaleBytes.byteLength).toBe(rows * (fmt === "f16" ? 2 : 4));
      expect(q.data.length).toBe(rows * cols);

      const sdv = new DataView(q.scaleBytes.buffer);
      let maxErr = 0;
      for (let r = 0; r < rows; r++) {
        const scale =
          fmt === "f16" ? f16BitsToF32(sdv.getUint16(r * 2, true)) : sdv.getFloat32(r * 4, true);
        for (let c = 0; c < cols; c++) {
          const recon = q.data[r * cols + c]! * scale;
          const err = Math.abs(recon - weights[r * cols + c]!);
          if (err > maxErr) maxErr = err;
        }
      }
      expect(maxErr).toBeLessThan(0.03);
    }
  });

  it("quantizes Group-64 Q4 matching tensa-cpu-kernels nibble layout with low error", () => {
    const rows = 4;
    const cols = 128;
    const groupSize = 64;
    const weights = new Float32Array(rows * cols);
    for (let i = 0; i < weights.length; i++) {
      weights[i] = Math.cos(i * 0.37) * 0.8;
    }

    const q = quantizeGroupQ4(weights, rows, cols, groupSize);
    expect(q.groupsPerRow).toBe(2);
    expect(q.scaleBytes.byteLength).toBe(rows * 2 * 2);
    expect(q.packed.byteLength).toBe(rows * (cols / 2));

    const sdv = new DataView(q.scaleBytes.buffer);
    let sqErr = 0;
    let sqNorm = 0;
    for (let r = 0; r < rows; r++) {
      for (let g = 0; g < q.groupsPerRow; g++) {
        const scale = f16BitsToF32(sdv.getUint16((r * q.groupsPerRow + g) * 2, true));
        for (let k = g * groupSize; k < (g + 1) * groupSize; k += 2) {
          const byte = q.packed[r * (cols / 2) + (k >> 1)]!;
          const q0 = (byte & 0x0f) - 8;
          const q1 = ((byte >>> 4) & 0x0f) - 8;
          expect(q0).toBeGreaterThanOrEqual(-7);
          expect(q0).toBeLessThanOrEqual(7);
          expect(q1).toBeGreaterThanOrEqual(-7);
          expect(q1).toBeLessThanOrEqual(7);

          const w0 = weights[r * cols + k]!;
          const w1 = weights[r * cols + k + 1]!;
          sqErr += (q0 * scale - w0) ** 2 + (q1 * scale - w1) ** 2;
          sqNorm += w0 * w0 + w1 * w1;
        }
      }
    }
    const relRmse = Math.sqrt(sqErr / sqNorm);
    expect(relRmse).toBeLessThan(0.08);
  });
});

describe("pack-utils: parseSafetensors", () => {
  it("decodes F32, F16, BF16, I8, U8, I32, I64 tensors and preserves metadata", () => {
    const payload = new BinaryWriter();
    const offsets: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};

    const add = (name: string, dtype: string, shape: number[], writeFn: () => void) => {
      const start = payload.byteLength;
      writeFn();
      offsets[name] = { dtype, shape, data_offsets: [start, payload.byteLength] };
    };

    add("t_f32", "F32", [2], () => payload.writeF32Array(new Float32Array([1.25, -3.5])));
    add("t_f16", "F16", [2], () => payload.writeF16Array(new Float32Array([0.5, -2.0])));
    add("t_bf16", "BF16", [2], () => {
      payload.writeU16(0x3f80); // 1.0
      payload.writeU16(0xc020); // -2.5
    });
    add("t_i8", "I8", [3], () => payload.writeI8Array(new Int8Array([-128, 0, 127])));
    add("t_u8", "U8", [3], () => payload.writeBytes(new Uint8Array([0, 42, 255])));
    add("t_i32", "I32", [2], () => {
      payload.writeI32(-1000);
      payload.writeI32(2048);
    });
    add("t_i64", "I64", [2], () => {
      const b = new Uint8Array(16);
      const dv = new DataView(b.buffer);
      dv.setBigInt64(0, -12345n, true);
      dv.setBigInt64(8, 67890n, true);
      payload.writeBytes(b);
    });

    const headerObj = { __metadata__: { format: "pt" }, ...offsets };
    const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
    const file = new BinaryWriter();
    const lenBuf = new Uint8Array(8);
    new DataView(lenBuf.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
    file.writeBytes(lenBuf).writeBytes(headerBytes).writeBytes(payload.toUint8Array());

    const st = parseSafetensors(file.toUint8Array());
    expect(st.metadata).toEqual({ format: "pt" });
    expect(st.keys().length).toBe(7);
    expect(Array.from(st.getFloat32("t_f32", [2], "F32"))).toEqual([1.25, -3.5]);
    expect(Array.from(st.getFloat32("t_f16", [2]))).toEqual([0.5, -2.0]);
    expect(Array.from(st.getFloat32("t_bf16", [2]))).toEqual([1.0, -2.5]);
    expect(Array.from(st.getFloat32("t_i8", [3]))).toEqual([-128, 0, 127]);
    expect(Array.from(st.getFloat32("t_u8", [3]))).toEqual([0, 42, 255]);
    expect(Array.from(st.getFloat32("t_i32", [2]))).toEqual([-1000, 2048]);
    expect(Array.from(st.getFloat32("t_i64", [2]))).toEqual([-12345, 67890]);
    expect(() => st.getFloat32("t_f32", [3])).toThrow(/Shape mismatch/);
    expect(() => st.getFloat32("missing")).toThrow(/Missing tensor/);
  });
});

describe("pack-utils: ProtoReader & parseOnnxInitializers", () => {
  it("reads varints, signed varints, packed varints, strings, floats, and skips unknown fields", () => {
    const packed = concatBytes(encodeVarint(10), encodeVarint(-5), encodeVarint(300));
    const msg = concatBytes(
      pbVarint(1, 150),
      pbString(2, "hello"),
      pbFloat32(3, 2.75),
      pbBytes(4, packed),
    );
    const reader = new ProtoReader(msg);
    const seen: Record<number, unknown> = {};
    while (reader.hasMore) {
      const { fieldNumber, wireType } = reader.readTag();
      if (fieldNumber === 1) seen[1] = reader.readVarintNum();
      else if (fieldNumber === 2) seen[2] = reader.readString();
      else if (fieldNumber === 3) seen[3] = reader.readFloat32();
      else if (fieldNumber === 4) seen[4] = parsePackedVarints(reader.readLengthDelimited());
      else reader.skipField(wireType);
    }
    expect(seen[1]).toBe(150);
    expect(seen[2]).toBe("hello");
    expect(seen[3]).toBe(2.75);
    expect(seen[4]).toEqual([10, -5, 300]);

    const fields = parseProtoFields(msg);
    expect(fields.length).toBe(4);
    expect(fields[0]!.num).toBe(1);
  });

  it("parses ONNX ModelProto initializers across raw_data, float_data, int64_data, and fp16", () => {
    // Tensor 1: FP32 raw_data
    const rawF32 = new BinaryWriter().writeF32Array(new Float32Array([1.5, -2.5, 3.0])).toUint8Array();
    const tRaw = concatBytes(
      pbVarint(1, 3),
      pbVarint(2, ONNX_DTYPE.FLOAT),
      pbString(8, "w_raw"),
      pbBytes(9, rawF32),
    );

    // Tensor 2: FP32 float_data repeated fixed32
    const tFloatData = concatBytes(
      pbVarint(1, 2),
      pbVarint(2, ONNX_DTYPE.FLOAT),
      pbFloat32(4, 0.25),
      pbFloat32(4, -0.75),
      pbString(8, "w_float_data"),
    );

    // Tensor 3: FP16 raw_data
    const rawF16 = new BinaryWriter().writeF16Array(new Float32Array([0.5, 4.0])).toUint8Array();
    const tFp16 = concatBytes(
      pbBytes(1, concatBytes(encodeVarint(1), encodeVarint(2))),
      pbVarint(2, ONNX_DTYPE.FLOAT16),
      pbString(8, "w_fp16"),
      pbBytes(9, rawF16),
    );

    // Tensor 4: INT64 int64_data (field 7)
    const tI64 = concatBytes(
      pbVarint(1, 2),
      pbVarint(2, ONNX_DTYPE.INT64),
      pbVarint(7, -7),
      pbVarint(7, 42),
      pbString(8, "w_i64"),
    );

    const graphProto = concatBytes(
      pbBytes(5, tRaw),
      pbBytes(5, tFloatData),
      pbBytes(5, tFp16),
      pbBytes(5, tI64),
    );
    const modelProto = pbBytes(7, graphProto);

    const all = parseOnnxInitializers(modelProto);
    expect(all.size).toBe(4);
    expect(Array.from(all.get("w_raw")!.data)).toEqual([1.5, -2.5, 3.0]);
    expect(all.get("w_raw")!.dims).toEqual([3]);
    expect(Array.from(all.get("w_float_data")!.data)).toEqual([0.25, -0.75]);
    expect(Array.from(all.get("w_fp16")!.data)).toEqual([0.5, 4.0]);
    expect(all.get("w_fp16")!.dims).toEqual([1, 2]);
    expect(Array.from(all.get("w_i64")!.data)).toEqual([-7, 42]);

    const fp32Only = parseOnnxInitializers(modelProto, { fp32Only: true });
    expect(fp32Only.size).toBe(2);
    expect(fp32Only.has("w_raw")).toBe(true);
    expect(fp32Only.has("w_float_data")).toBe(true);

    const single = parseOnnxTensorProto(tFp16);
    expect(single?.name).toBe("w_fp16");
  });
});
