import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  ALL_WGSL_SHADERS,
  BinaryWriter,
  GPU_MAP_READ,
  REALESRGAN_WGSL_SHADERS,
  WEBGPU_Q4_WGSL_SHADERS,
  WEBGPU_VIT_WGSL_SHADERS,
  WGSL_GELU_F32,
  WGSL_MHA_SDPA_F32,
  WGSL_Q4_GROUP64_GEMV,
  WGSL_Q8_PER_CHANNEL_GEMM,
  WGSL_SWIGLU_F32,
  WebGpuDepthAnythingEngine,
  WebGpuLinearKernel,
  WebGpuQ4Linear,
  decodeF16ScalesToF32,
  evalQ4Group64Reference,
  evalQ8PerChannelReference,
  f16BitsToF32,
  packI8ToU32Words,
  parseDpt2Binary,
  quantizeGroupQ4,
  quantizePerChannelI8,
  unpackQ4Group64ToU32Words,
  type WebGpuBufferLike,
  type WebGpuDeviceLike,
} from "../index";

interface MockDispatch {
  label?: string;
  wgX: number;
  wgY?: number;
  wgZ?: number;
}

function createMockGpuDevice() {
  const activeBuffers = new Set<WebGpuBufferLike>();
  const backings = new Map<WebGpuBufferLike, Uint8Array>();
  const dispatches: MockDispatch[] = [];
  const pipelineLabels = new Map<unknown, string | undefined>();
  let totalCreated = 0;
  let totalDestroyed = 0;
  let shaderCompilations = 0;
  let pipelineCompilations = 0;
  let submitCount = 0;
  let copyCount = 0;
  let deviceDestroyed = false;

  const device: WebGpuDeviceLike = {
    createShaderModule({ code, label }) {
      shaderCompilations++;
      return { code, label };
    },
    createComputePipeline({ compute, label }) {
      pipelineCompilations++;
      const pipe = {
        getBindGroupLayout(index: number) {
          return { index, entryPoint: compute.entryPoint, label };
        },
      };
      pipelineLabels.set(pipe, label);
      return pipe;
    },
    createBuffer({ size }) {
      totalCreated++;
      const backing = new Uint8Array(size);
      const buf: WebGpuBufferLike = {
        destroy() {
          if (activeBuffers.delete(buf)) totalDestroyed++;
        },
        async mapAsync(mode: number) {
          if ((mode & GPU_MAP_READ) === 0) {
            throw new Error(`unexpected mapAsync mode ${mode}`);
          }
        },
        getMappedRange() {
          return backing.buffer;
        },
        unmap() {},
      };
      activeBuffers.add(buf);
      backings.set(buf, backing);
      return buf;
    },
    createBindGroup({ layout, entries }) {
      return { layout, entries };
    },
    createCommandEncoder() {
      const ops: Array<() => void> = [];
      return {
        beginComputePass() {
          let curLabel: string | undefined;
          return {
            setPipeline(p) {
              curLabel = pipelineLabels.get(p);
            },
            setBindGroup() {},
            dispatchWorkgroups(wgX, wgY, wgZ) {
              dispatches.push({ label: curLabel, wgX, wgY, wgZ });
            },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copyCount++;
          ops.push(() => {
            const s = backings.get(src)!;
            const d = backings.get(dst)!;
            d.set(s.subarray(srcOff, srcOff + size), dstOff);
          });
        },
        finish() {
          return { ops };
        },
      };
    },
    queue: {
      writeBuffer(buf, offset, data) {
        const dst = backings.get(buf)!;
        const src = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        dst.set(src, offset);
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
    dispatches,
    get totalCreated() {
      return totalCreated;
    },
    get totalDestroyed() {
      return totalDestroyed;
    },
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

function deterministicFloatArray(len: number, seed = 1): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = Math.sin((i + 1) * 0.37 + seed * 1.13) * 0.85;
  }
  return out;
}

/** Builds a valid synthetic `DPT2` v1 checkpoint for fast deterministic unit testing. */
function buildSyntheticDpt2(opts: {
  vitPrecCode: 2 | 3;
  convPrecCode: 1 | 2;
  hidden?: number;
  numHeads?: number;
  mlpDim?: number;
  patchSize?: number;
  posGrid?: number;
  fusionHidden?: number;
  headHidden?: number;
}): Uint8Array {
  const hidden = opts.hidden ?? 16;
  const numLayers = 12;
  const numHeads = opts.numHeads ?? 2;
  const mlpDim = opts.mlpDim ?? 32;
  const patchSize = opts.patchSize ?? 2;
  const posGrid = opts.posGrid ?? 2;
  const fusionHidden = opts.fusionHidden ?? 8;
  const headHidden = opts.headHidden ?? 8;
  const neckHidden = [48, 96, 192, 384] as const;

  const w = new BinaryWriter(256 * 1024);
  w.writeMagic("DPT2")
    .writeU16(1)
    .writeU16(opts.vitPrecCode)
    .writeU16(opts.convPrecCode)
    .writeU16(hidden)
    .writeU16(numLayers)
    .writeU16(numHeads)
    .writeU16(mlpDim)
    .writeU16(patchSize)
    .writeU16(posGrid)
    .writeU16(fusionHidden)
    .writeU16(headHidden)
    .writeU16(0);

  let seed = 1;
  const vec = (n: number) => deterministicFloatArray(n, seed++);
  const writeQuant = (rows: number, cols: number) => {
    const mat = vec(rows * cols);
    if (opts.vitPrecCode === 2) {
      w.writePerChannelI8(mat, rows, cols, "f16");
    } else {
      w.writeGroupQ4(mat, rows, cols, 64);
    }
  };
  const writeConvMat = (rows: number, cols: number) => {
    const mat = vec(rows * cols);
    if (opts.convPrecCode === 1) {
      w.writeF16Array(mat);
    } else {
      w.writePerChannelI8(mat, rows, cols, "f16");
    }
  };
  const writeConv = (outC: number, inC: number, k: number, hasBias: boolean) => {
    writeConvMat(outC, inC * k * k);
    if (hasBias) w.writeF32Array(vec(outC));
  };
  const writeDeconv = (inC: number, outC: number, k: number) => {
    writeConvMat(inC, outC * k * k);
    w.writeF32Array(vec(outC));
  };
  const writeResUnit = (c: number) => {
    writeConv(c, c, 3, true);
    writeConv(c, c, 3, true);
  };
  const writeFusion = (c: number, hasRes1: boolean) => {
    if (hasRes1) writeResUnit(c);
    writeResUnit(c);
    writeConv(c, c, 1, true);
  };

  // Backbone embeddings
  w.writeF32Array(vec(hidden)); // cls_token
  w.writeF16Array(vec((posGrid * posGrid + 1) * hidden)); // pos_embed
  writeConv(hidden, 3, patchSize, true); // patch_proj

  // 12 DINOv2 blocks
  for (let i = 0; i < numLayers; i++) {
    w.writeF32Array(vec(hidden)); // norm1_w
    w.writeF32Array(vec(hidden)); // norm1_b
    writeQuant(hidden, hidden);
    w.writeF32Array(vec(hidden)); // q_b
    writeQuant(hidden, hidden);
    w.writeF32Array(vec(hidden)); // k_b
    writeQuant(hidden, hidden);
    w.writeF32Array(vec(hidden)); // v_b
    writeQuant(hidden, hidden);
    w.writeF32Array(vec(hidden)); // o_b
    w.writeF32Array(vec(hidden)); // ls1
    w.writeF32Array(vec(hidden)); // norm2_w
    w.writeF32Array(vec(hidden)); // norm2_b
    writeQuant(mlpDim, hidden);
    w.writeF32Array(vec(mlpDim)); // fc1_b
    writeQuant(hidden, mlpDim);
    w.writeF32Array(vec(hidden)); // fc2_b
    w.writeF32Array(vec(hidden)); // ls2
  }

  w.writeF32Array(vec(hidden)); // backbone_ln_w
  w.writeF32Array(vec(hidden)); // backbone_ln_b

  // DPT Neck: Reassemble
  writeConv(neckHidden[0], hidden, 1, true);
  writeDeconv(neckHidden[0], neckHidden[0], 4);
  writeConv(neckHidden[1], hidden, 1, true);
  writeDeconv(neckHidden[1], neckHidden[1], 2);
  writeConv(neckHidden[2], hidden, 1, true);
  writeConv(neckHidden[3], hidden, 1, true);
  writeConv(neckHidden[3], neckHidden[3], 3, true);

  // DPT Neck: Scratch Convs (no bias)
  for (const ch of neckHidden) {
    writeConv(fusionHidden, ch, 3, false);
  }

  // DPT Neck: 4-Stage Fusion
  writeFusion(fusionHidden, false);
  writeFusion(fusionHidden, true);
  writeFusion(fusionHidden, true);
  writeFusion(fusionHidden, true);

  // DPT Head
  writeConv(headHidden, fusionHidden, 3, true);
  writeConv(headHidden, headHidden, 3, true);
  writeConv(1, headHidden, 1, true);

  return w.toUint8Array();
}

describe("WebGPU Q4 Group-64 & Transformer WGSL shaders", () => {
  test("all Q4/Transformer and ViT WGSL shaders are valid, balanced, compact, and have @compute entrypoints", () => {
    const allShaders = [
      ...Object.entries(WEBGPU_Q4_WGSL_SHADERS),
      ...Object.entries(WEBGPU_VIT_WGSL_SHADERS),
    ];
    expect(Object.keys(WEBGPU_Q4_WGSL_SHADERS).length).toBe(8);
    expect(Object.keys(WEBGPU_VIT_WGSL_SHADERS).length).toBe(6);

    let totalBytes = 0;
    for (const [name, src] of allShaders) {
      expect(src.trim().length, `${name} should be non-empty`).toBeGreaterThan(100);
      expect(src.includes("@compute"), `${name} missing @compute`).toBe(true);
      expect(src.includes("@workgroup_size("), `${name} missing @workgroup_size`).toBe(true);
      expect(src.includes("fn main("), `${name} missing fn main`).toBe(true);
      expect(src.includes("@group(0) @binding(0)"), `${name} missing uniform binding 0`).toBe(true);

      // Verify balanced braces and parentheses
      let braces = 0;
      let parens = 0;
      for (const ch of src) {
        if (ch === "{") braces++;
        else if (ch === "}") braces--;
        else if (ch === "(") parens++;
        else if (ch === ")") parens--;
        expect(braces, `${name} unbalanced closing brace`).toBeGreaterThanOrEqual(0);
        expect(parens, `${name} unbalanced closing paren`).toBeGreaterThanOrEqual(0);
      }
      expect(braces, `${name} unclosed braces`).toBe(0);
      expect(parens, `${name} unclosed parens`).toBe(0);
      totalBytes += src.length;
    }

    expect(totalBytes).toBeLessThan(20 * 1024);
    expect(WGSL_Q4_GROUP64_GEMV).toContain("var<workgroup> smem");
    expect(WGSL_Q4_GROUP64_GEMV).toContain("workgroupBarrier()");
    expect(WGSL_Q4_GROUP64_GEMV).toContain("i32(w & 0xfu) - 8");
    expect(WGSL_Q8_PER_CHANNEL_GEMM).toContain("extractBits(");
    expect(WGSL_MHA_SDPA_F32).toContain("p.causal");
    expect(WGSL_GELU_F32).toContain("fn erf_f32(");
    expect(WGSL_SWIGLU_F32).toContain("silu * up[i]");
  });

  test("no WGSL shader declares a WGSL reserved keyword as a variable, parameter, or struct field", () => {
    // Regression guard for Dawn/Tint parser errors (e.g. `let patch = gid.y;` in
    // `WGSL_TOKENS_TO_CHW_F32` was rejected because `patch` is a WGSL reserved word per §15.3).
    const wgslReservedWords = new Set([
      "NULL", "Self", "abstract", "active", "alignas", "alignof", "as", "asm",
      "asm_fragment", "async", "attribute", "auto", "await", "become", "cast",
      "catch", "class", "co_await", "co_return", "co_yield", "coherent",
      "column_major", "common", "compile", "compile_fragment", "concept",
      "const_cast", "consteval", "constexpr", "constinit", "crate", "debugger",
      "decltype", "delete", "demote", "demote_to_helper", "do", "dynamic_cast",
      "enum", "explicit", "export", "extends", "extern", "external", "fallthrough",
      "filter", "final", "finally", "friend", "from", "fxgroup", "get", "goto",
      "groupshared", "highp", "impl", "implements", "import", "inline", "instanceof",
      "interface", "layout", "lowp", "macro", "macro_rules", "match", "mediump",
      "meta", "mod", "module", "move", "mut", "mutable", "namespace", "new", "nil",
      "noexcept", "noinline", "nointerpolation", "non_coherent", "noncoherent",
      "noperspective", "null", "nullptr", "of", "operator", "package", "packoffset",
      "partition", "pass", "patch", "pixelfragment", "precise", "precision",
      "premerge", "priv", "protected", "pub", "public", "readonly", "ref",
      "regardless", "register", "reinterpret_cast", "require", "resource",
      "restrict", "self", "set", "shared", "sizeof", "smooth", "snorm", "static",
      "static_assert", "static_cast", "std", "subroutine", "super", "target",
      "template", "this", "thread_local", "throw", "trait", "try", "type",
      "typedef", "typeid", "typename", "typeof", "union", "unless", "unorm",
      "unsafe", "unsized", "use", "using", "varying", "virtual", "volatile",
      "wgsl", "where", "with", "writeonly", "yield",
    ]);

    const all23Shaders: Array<[string, string]> = [
      ...Object.entries(ALL_WGSL_SHADERS).map(([k, v]): [string, string] => [`ALL.${k}`, v]),
      ...Object.entries(REALESRGAN_WGSL_SHADERS).map(([k, v]): [string, string] => [`ESRG.${k}`, v]),
      ...Object.entries(WEBGPU_Q4_WGSL_SHADERS).map(([k, v]): [string, string] => [`Q4.${k}`, v]),
      ...Object.entries(WEBGPU_VIT_WGSL_SHADERS).map(([k, v]): [string, string] => [`VIT.${k}`, v]),
    ];
    expect(all23Shaders.length).toBe(23);

    const declRe = /\b(?:let|var(?:\s*<[^>]+>)?|const)\s+([A-Za-z_][A-Za-z0-9_]*)\b/g;
    for (const [label, src] of all23Shaders) {
      let m: RegExpExecArray | null;
      while ((m = declRe.exec(src)) !== null) {
        const ident = m[1]!;
        expect(
          wgslReservedWords.has(ident),
          `${label} uses WGSL reserved keyword '${ident}' as an identifier`,
        ).toBe(false);
      }
    }
  });

  test("Q4 Group-64 u32 packing & reference evaluator match quantizeGroupQ4 bit-for-bit (aligned and tail-padded cols)", () => {
    for (const [rows, cols] of [
      [17, 128],
      [9, 70],
    ] as const) {
      const weights = deterministicFloatArray(rows * cols, 7);
      const q = quantizeGroupQ4(weights, rows, cols, 64);
      const packedU32 = unpackQ4Group64ToU32Words(q.packed, rows, cols);
      const scales = decodeF16ScalesToF32(q.scaleBytes);
      const bias = deterministicFloatArray(rows, 19);

      expect(packedU32.wordsPerRow).toBe(Math.ceil(cols / 8));
      expect(packedU32.words.length).toBe(rows * packedU32.wordsPerRow);
      expect(scales.length).toBe(rows * q.groupsPerRow);

      // Bit-exact check: every nibble in packedU32 must match quantizeGroupQ4 lo/hi nibble layout
      const bytesPerRow = cols >>> 1;
      for (let r = 0; r < rows; r++) {
        for (let k = 0; k < cols; k++) {
          const byte = q.packed[r * bytesPerRow + (k >>> 1)]!;
          const expectedNib = (k & 1) === 0 ? byte & 0x0f : (byte >>> 4) & 0x0f;
          const word = packedU32.words[r * packedU32.wordsPerRow + (k >>> 3)]!;
          const actualNib = (word >>> ((k & 7) * 4)) & 0x0f;
          expect(actualNib).toBe(expectedNib);
        }
        // Tail padding nibbles past cols must decode to 8 (zero weight)
        for (let k = cols; k < packedU32.wordsPerRow * 8; k++) {
          const word = packedU32.words[r * packedU32.wordsPerRow + (k >>> 3)]!;
          const padNib = (word >>> ((k & 7) * 4)) & 0x0f;
          expect(padNib).toBe(8);
        }
      }

      // Direct FP32 dequantized reference from raw quantizeGroupQ4 output
      const deq = new Float32Array(rows * cols);
      const sdv = new DataView(q.scaleBytes.buffer, q.scaleBytes.byteOffset, q.scaleBytes.byteLength);
      for (let r = 0; r < rows; r++) {
        for (let k = 0; k < cols; k++) {
          const g = Math.floor(k / 64);
          const sc = f16BitsToF32(sdv.getUint16((r * q.groupsPerRow + g) * 2, true));
          const byte = q.packed[r * bytesPerRow + (k >>> 1)]!;
          const nib = (k & 1) === 0 ? byte & 0x0f : (byte >>> 4) & 0x0f;
          deq[r * cols + k] = (nib - 8) * sc;
        }
      }

      // Verify both GEMV (m = 1) and batched GEMM (m = 5)
      for (const m of [1, 5]) {
        const x = deterministicFloatArray(m * cols, 31 + m);
        const yRef = evalQ4Group64Reference(
          x,
          m,
          rows,
          cols,
          packedU32.words,
          packedU32.wordsPerRow,
          scales,
          64,
          bias,
        );
        for (let rm = 0; rm < m; rm++) {
          for (let r = 0; r < rows; r++) {
            let expected = bias[r]!;
            for (let k = 0; k < cols; k++) {
              expected += x[rm * cols + k]! * deq[r * cols + k]!;
            }
            expect(yRef[rm * rows + r]).toBeCloseTo(expected, 5);
          }
        }
      }
    }
  });

  test("INT8 per-channel u32 packing & reference evaluator match quantizePerChannelI8 bit-for-bit", () => {
    for (const [rows, cols] of [
      [13, 64],
      [7, 19],
    ] as const) {
      const weights = deterministicFloatArray(rows * cols, 41);
      const q = quantizePerChannelI8(weights, rows, cols, "f16");
      const packedU32 = packI8ToU32Words(q.data, rows, cols);
      const scales = decodeF16ScalesToF32(q.scaleBytes);
      const bias = deterministicFloatArray(rows, 53);

      expect(packedU32.wordsPerRow).toBe(Math.ceil(cols / 4));
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const w = packedU32.words[r * packedU32.wordsPerRow + (c >>> 2)]!;
          const lane = c & 3;
          const signedVal = (w << (24 - lane * 8)) >> 24;
          expect(signedVal).toBe(q.data[r * cols + c]);
        }
      }

      const m = 4;
      const x = deterministicFloatArray(m * cols, 67);
      const yRef = evalQ8PerChannelReference(
        x,
        m,
        rows,
        cols,
        packedU32.words,
        packedU32.wordsPerRow,
        scales,
        bias,
      );
      for (let rm = 0; rm < m; rm++) {
        for (let r = 0; r < rows; r++) {
          let dot = 0;
          for (let c = 0; c < cols; c++) {
            dot += q.data[r * cols + c]! * x[rm * cols + c]!;
          }
          expect(yRef[rm * rows + r]).toBeCloseTo(dot * scales[r]! + bias[r]!, 5);
        }
      }
    }
  });
});

describe("DPT2 binary parser & WebGPU ViT/Q4 engines", () => {
  test("parseDpt2Binary decodes synthetic Q4+I8 and I8+FP16 DPT2 checkpoints and rejects corrupt binaries", () => {
    const q4Parsed = parseDpt2Binary(buildSyntheticDpt2({ vitPrecCode: 3, convPrecCode: 2 }));
    expect(q4Parsed.version).toBe(1);
    expect(q4Parsed.vitPrecision).toBe("q4");
    expect(q4Parsed.convPrecision).toBe("i8");
    expect(q4Parsed.hidden).toBe(16);
    expect(q4Parsed.numLayers).toBe(12);
    expect(q4Parsed.numHeads).toBe(2);
    expect(q4Parsed.mlpDim).toBe(32);
    expect(q4Parsed.blocks.length).toBe(12);
    expect(q4Parsed.blocks[0]!.qW.kind).toBe("q4");
    expect(q4Parsed.blocks[0]!.fc1W.rows).toBe(32);
    expect(q4Parsed.blocks[0]!.fc1W.cols).toBe(16);
    expect(q4Parsed.fusionLayers[0].res1).toBeNull();
    expect(q4Parsed.fusionLayers[1].res1).not.toBeNull();
    expect(q4Parsed.headConv3.outC).toBe(1);

    const i8Parsed = parseDpt2Binary(buildSyntheticDpt2({ vitPrecCode: 2, convPrecCode: 1 }));
    expect(i8Parsed.vitPrecision).toBe("i8");
    expect(i8Parsed.convPrecision).toBe("fp16");
    expect(i8Parsed.blocks[0]!.qW.kind).toBe("q8");

    // Corrupt / truncated / trailing-byte checks
    expect(() => parseDpt2Binary(new Uint8Array([0, 1, 2, 3]))).toThrow(/truncated/i);
    expect(() => parseDpt2Binary(new Uint8Array(32))).toThrow(/invalid magic/i);
    const valid = buildSyntheticDpt2({ vitPrecCode: 3, convPrecCode: 2 });
    const withTrailing = new Uint8Array(valid.byteLength + 1);
    withTrailing.set(valid);
    expect(() => parseDpt2Binary(withTrailing)).toThrow(/trailing/i);
  });

  test("parseDpt2Binary decodes real Depth Anything V2 Small Q4 checkpoint", () => {
    const candidates = [
      resolve(import.meta.dir, "../../../../studio/public/models/depth_anything_v2_small_q4.dpt"),
      "/Users/tchen/projects/mycode/rust/tensa-zoo/studio/public/models/depth_anything_v2_small_q4.dpt",
    ];
    const modelPath = candidates.find((p) => existsSync(p));
    if (!modelPath) return;

    const bytes = new Uint8Array(readFileSync(modelPath));
    const parsed = parseDpt2Binary(bytes);

    expect(parsed.version).toBe(1);
    expect(parsed.vitPrecision).toBe("q4");
    expect(parsed.convPrecision).toBe("i8");
    expect(parsed.hidden).toBe(384);
    expect(parsed.numLayers).toBe(12);
    expect(parsed.numHeads).toBe(6);
    expect(parsed.mlpDim).toBe(1536);
    expect(parsed.patchSize).toBe(14);
    expect(parsed.posGrid).toBe(37);
    expect(parsed.fusionHidden).toBe(64);
    expect(parsed.headHidden).toBe(32);
    expect(parsed.blocks.length).toBe(12);

    // Check finite weights across all 12 ViT blocks + DPT head
    let nonZeroScales = 0;
    for (const blk of parsed.blocks) {
      expect(blk.qW.kind).toBe("q4");
      expect(blk.qW.rows).toBe(384);
      expect(blk.qW.cols).toBe(384);
      expect(blk.fc1W.rows).toBe(1536);
      expect(blk.fc1W.cols).toBe(384);
      expect(blk.fc2W.rows).toBe(384);
      expect(blk.fc2W.cols).toBe(1536);
      for (const mat of [blk.qW, blk.kW, blk.vW, blk.oW, blk.fc1W, blk.fc2W]) {
        for (let i = 0; i < mat.scales.length; i++) {
          const s = mat.scales[i]!;
          expect(Number.isFinite(s)).toBe(true);
          if (s !== 0) nonZeroScales++;
        }
      }
      for (const vec of [blk.norm1W, blk.norm1B, blk.ls1, blk.norm2W, blk.norm2B, blk.ls2]) {
        for (let i = 0; i < vec.length; i++) {
          expect(Number.isFinite(vec[i])).toBe(true);
        }
      }
    }
    expect(nonZeroScales).toBeGreaterThan(100_000);
    for (let i = 0; i < parsed.headConv3.weight.length; i++) {
      expect(Number.isFinite(parsed.headConv3.weight[i])).toBe(true);
    }
  });

  test("WebGpuQ4Linear & WebGpuLinearKernel dispatch GEMV/GEMM in single submit with zero leaked buffers", async () => {
    const mock = createMockGpuDevice();
    const rows = 32;
    const cols = 128;
    const q4 = quantizeGroupQ4(deterministicFloatArray(rows * cols, 3), rows, cols, 64);
    const bias = deterministicFloatArray(rows, 9);

    const linear = new WebGpuQ4Linear(mock.device, {
      rows,
      cols,
      packed: q4.packed,
      scales: q4.scaleBytes,
      groupSize: 64,
      bias,
    });
    const persistentBuffers = mock.activeBuffers.size;
    expect(persistentBuffers).toBe(3); // packed, scales, bias

    // Single-vector decode (m = 1) must select GEMV with (rows, 1, 1) workgroups
    const outVec = await linear.forward(deterministicFloatArray(cols, 11), 1);
    expect(outVec.length).toBe(rows);
    expect(mock.submitCount).toBe(1);
    expect(mock.copyCount).toBe(1);
    expect(mock.dispatches[0]).toEqual({ label: "q4-group64-gemv", wgX: rows, wgY: 1, wgZ: 1 });
    expect(mock.activeBuffers.size).toBe(persistentBuffers);

    // Batched prefill / ViT tokens (m = 17) must select GEMM with (ceil(rows/16), ceil(m/16), 1)
    const outBatch = await linear.forward(deterministicFloatArray(17 * cols, 13), 17);
    expect(outBatch.length).toBe(17 * rows);
    expect(mock.submitCount).toBe(2);
    expect(mock.dispatches[1]).toEqual({
      label: "q4-group64-gemm",
      wgX: Math.ceil(rows / 16),
      wgY: Math.ceil(17 / 16),
      wgZ: 1,
    });
    expect(mock.activeBuffers.size).toBe(persistentBuffers);

    linear.dispose();
    expect(mock.activeBuffers.size).toBe(0);
    expect(mock.deviceDestroyed).toBe(false);
    await expect(linear.forward(deterministicFloatArray(cols, 1), 1)).rejects.toThrow(/disposed/i);

    // Per-channel INT8 WebGpuLinearKernel
    const q8 = quantizePerChannelI8(deterministicFloatArray(rows * cols, 17), rows, cols, "f16");
    const k8 = WebGpuLinearKernel.fromQ8(mock.device, {
      rows,
      cols,
      data: q8.data,
      scales: q8.scaleBytes,
      bias,
    });
    expect(mock.activeBuffers.size).toBe(3);
    const outQ8 = await k8.forward(deterministicFloatArray(3 * cols, 21), 3);
    expect(outQ8.length).toBe(3 * rows);
    expect(mock.dispatches[2]).toEqual({
      label: "q8-per-channel-gemm",
      wgX: Math.ceil(rows / 16),
      wgY: 1,
      wgZ: 1,
    });
    expect(mock.activeBuffers.size).toBe(3);
    k8.dispose();
    expect(mock.activeBuffers.size).toBe(0);
    expect(mock.totalDestroyed).toBe(mock.totalCreated);
  });

  test("WebGpuDepthAnythingEngine uploads once, runs single-submit ViT+DPT pass, and disposes with zero leaks", async () => {
    const mock = createMockGpuDevice();
    const bytes = buildSyntheticDpt2({
      vitPrecCode: 3,
      convPrecCode: 2,
      hidden: 16,
      numHeads: 2,
      mlpDim: 32,
      patchSize: 2,
      posGrid: 2,
      fusionHidden: 8,
      headHidden: 8,
    });

    const engine = await WebGpuDepthAnythingEngine.create(mock.device, bytes);
    expect(engine.patchSize).toBe(2);
    expect(engine.hidden).toBe(16);
    expect(engine.numLayers).toBe(12);
    expect(engine.vitPrecision).toBe("q4");

    const persistentCount = mock.activeBuffers.size;
    expect(persistentCount).toBeGreaterThan(300);

    // 1. Native posGrid resolution (4x4 -> 2x2 patches == posGrid 2)
    const rgba4 = new Uint8Array(4 * 4 * 4);
    const depth4 = await engine.predictRgba(rgba4, 4, 4);
    expect(depth4.length).toBe(16);
    expect(mock.submitCount).toBe(1);
    expect(mock.copyCount).toBe(1);
    expect(mock.dispatches.length).toBeGreaterThan(150);
    expect(mock.activeBuffers.size).toBe(persistentCount);

    // 2. Non-native resolution (6x6 -> 3x3 patches != posGrid 2, exercises bicubic pos interpolation)
    const rgba6 = new Uint8Array(6 * 6 * 4);
    const depth6 = await engine.predictRgba(rgba6, 6, 6);
    expect(depth6.length).toBe(36);
    expect(mock.submitCount).toBe(2);
    expect(mock.copyCount).toBe(2);
    expect(mock.activeBuffers.size).toBe(persistentCount);

    // Dispose must destroy every persistent GPU buffer (zero leaks!)
    engine.dispose();
    expect(mock.activeBuffers.size).toBe(0);
    expect(mock.totalDestroyed).toBe(mock.totalCreated);
    expect(mock.deviceDestroyed).toBe(false);
    await expect(engine.predictRgba(rgba4, 4, 4)).rejects.toThrow(/disposed/i);
  });

  test("WebGpuDepthAnythingEngine handles real Depth Anything V2 Small Q4 checkpoint on mock GPUDevice", async () => {
    const candidates = [
      resolve(import.meta.dir, "../../../../studio/public/models/depth_anything_v2_small_q4.dpt"),
      "/Users/tchen/projects/mycode/rust/tensa-zoo/studio/public/models/depth_anything_v2_small_q4.dpt",
    ];
    const modelPath = candidates.find((p) => existsSync(p));
    if (!modelPath) return;

    const mock = createMockGpuDevice();
    const bytes = new Uint8Array(readFileSync(modelPath));
    const engine = await WebGpuDepthAnythingEngine.create(mock.device, bytes);
    expect(engine.patchSize).toBe(14);
    expect(engine.hidden).toBe(384);
    expect(engine.numLayers).toBe(12);

    const persistentCount = mock.activeBuffers.size;
    const rgba = new Uint8Array(28 * 28 * 4);
    const depth = await engine.predictRgba(rgba, 28, 28);
    expect(depth.length).toBe(28 * 28);
    expect(mock.submitCount).toBe(1);
    expect(mock.copyCount).toBe(1);
    expect(mock.activeBuffers.size).toBe(persistentCount);

    engine.dispose();
    expect(mock.activeBuffers.size).toBe(0);
    expect(mock.totalDestroyed).toBe(mock.totalCreated);
  });
});
