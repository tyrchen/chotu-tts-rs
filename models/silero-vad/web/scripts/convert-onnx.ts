#!/usr/bin/env bun
/**
 * Zero-Python ONNX -> `.svad` compact binary exporter for Silero VAD v5 (16 kHz).
 *
 * Extracts the 16 kHz `then_branch` initializers from official MIT-licensed Silero VAD v5 ONNX,
 * permutes ONNX LSTM `[i, o, f, c]` weights/biases to PyTorch/tensa `[i, f, g, o]` gate order,
 * folds `b_ih + b_hh`, and writes compact `.svad` checkpoints (`fp16` ~605 KB or `i8` ~308 KB).
 *
 * Usage:
 *   bun models/silero-vad/web/scripts/convert-onnx.ts <silero_vad.onnx> <out.svad> [fp16|i8|fp32]
 */

const [onnxPath, outPath, precisionArg = "fp16"] = process.argv.slice(2);
if (!onnxPath || !outPath) {
  console.error("Usage: bun convert-onnx.ts <silero_vad.onnx> <out.svad> [fp16|i8|fp32]");
  process.exit(1);
}

const precisionCode = precisionArg === "fp32" ? 0 : precisionArg === "fp16" ? 1 : precisionArg === "i8" ? 2 : -1;
if (precisionCode < 0) {
  throw new Error(`Unsupported precision: ${precisionArg} (expected fp32 | fp16 | i8)`);
}

const buf = new Uint8Array(await Bun.file(onnxPath).arrayBuffer());
const td = new TextDecoder();

function readVarint(b: Uint8Array, pos: number): [bigint, number] {
  let res = 0n;
  let shift = 0n;
  while (true) {
    const byte = b[pos++]!;
    res |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) break;
    shift += 7n;
  }
  return [res, pos];
}

interface Field {
  num: number;
  wt: number;
  val: bigint | Uint8Array;
}

function parseFields(b: Uint8Array, start = 0, end = b.length): Field[] {
  const fields: Field[] = [];
  let pos = start;
  while (pos < end) {
    const [tag, p1] = readVarint(b, pos);
    pos = p1;
    const num = Number(tag >> 3n);
    const wt = Number(tag & 7n);
    if (wt === 0) {
      const [v, p2] = readVarint(b, pos);
      pos = p2;
      fields.push({ num, wt, val: v });
    } else if (wt === 1) {
      fields.push({ num, wt, val: b.subarray(pos, pos + 8) });
      pos += 8;
    } else if (wt === 2) {
      const [len, p2] = readVarint(b, pos);
      pos = p2;
      fields.push({ num, wt, val: b.subarray(pos, pos + Number(len)) });
      pos += Number(len);
    } else if (wt === 5) {
      fields.push({ num, wt, val: b.subarray(pos, pos + 4) });
      pos += 4;
    } else {
      throw new Error(`Unsupported protobuf wire type ${wt}`);
    }
  }
  return fields;
}

function f32ToF16(val: number): number {
  const f32 = new Float32Array([val]);
  const u32 = new Uint32Array(f32.buffer)[0]!;
  const sign = (u32 >>> 16) & 0x8000;
  const exp = ((u32 >>> 23) & 0xff) - 127 + 15;
  const mant = u32 & 0x007fffff;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((m >>> 13) + ((m >>> 12) & 1));
  }
  const rounded = mant + 0x00000fff + ((mant >>> 13) & 1);
  if ((rounded & 0x00800000) !== 0) {
    const e2 = exp + 1;
    return e2 >= 31 ? sign | 0x7c00 : sign | (e2 << 10);
  }
  return sign | (exp << 10) | (rounded >>> 13);
}

// Extract 16 kHz then_branch graph initializers
const model = parseFields(buf);
const rootGraph = parseFields(model.find((f) => f.num === 7)!.val as Uint8Array);
const ifNode = parseFields(
  rootGraph
    .filter((f) => f.num === 1)
    .find((n) => td.decode(parseFields(n.val as Uint8Array).find((x) => x.num === 4)!.val as Uint8Array) === "If")!
    .val as Uint8Array,
);
const thenAttr = ifNode
  .filter((f) => f.num === 5)
  .find((a) => td.decode(parseFields(a.val as Uint8Array).find((x) => x.num === 1)!.val as Uint8Array) === "then_branch")!;
const thenGraph = parseFields(parseFields(thenAttr.val as Uint8Array).find((x) => x.num === 6)!.val as Uint8Array);

const tensors = new Map<string, { dims: number[]; data: Float32Array }>();
for (const inf of thenGraph.filter((f) => f.num === 5)) {
  const tf = parseFields(inf.val as Uint8Array);
  const dtype = Number((tf.find((x) => x.num === 2)?.val as bigint | undefined) ?? 0n);
  if (dtype !== 1) continue; // FP32 only
  const dims = tf.filter((x) => x.num === 1).map((x) => Number(x.val as bigint));
  const rawName = td.decode((tf.find((x) => x.num === 8)?.val as Uint8Array) ?? new Uint8Array());
  const name = rawName.replace("If_0_then_branch__Inline_0__", "");
  const raw = tf.find((x) => x.num === 9)?.val as Uint8Array | undefined;
  if (!raw) continue;
  const copy = new Uint8Array(raw.length);
  copy.set(raw);
  tensors.set(name, { dims, data: new Float32Array(copy.buffer) });
}

function need(suffix: string, expectedLen: number): Float32Array {
  for (const [k, v] of tensors) {
    if (k === suffix || k.endsWith(suffix)) {
      if (v.data.length !== expectedLen) {
        throw new Error(`Tensor ${k} length ${v.data.length} != expected ${expectedLen}`);
      }
      return v.data;
    }
  }
  throw new Error(`Missing tensor matching ${suffix}`);
}

// Find LSTM W, R, B by exact shapes [1,512,128], [1,512,128], [1,1024] in initializer order
const lstm512x128: Float32Array[] = [];
let lstmBiasRaw: Float32Array | undefined;
for (const [, v] of tensors) {
  if (v.dims.length === 3 && v.dims[0] === 1 && v.dims[1] === 512 && v.dims[2] === 128) {
    lstm512x128.push(v.data);
  } else if (v.dims.length === 2 && v.dims[0] === 1 && v.dims[1] === 1024) {
    lstmBiasRaw = v.data;
  }
}
if (lstm512x128.length !== 2 || !lstmBiasRaw) {
  throw new Error(`Expected 2 LSTM weight tensors and 1 bias tensor, found ${lstm512x128.length}`);
}

// Permute ONNX LSTM gate order [i(0), o(1), f(2), c(3)] -> PyTorch/tensa [i(0), f(2), c(3), o(1)]
const GATE_PERM = [0, 2, 3, 1];
function permuteLstmMatrix(src: Float32Array, hidden: number, cols: number): Float32Array {
  const dst = new Float32Array(src.length);
  const blockSize = hidden * cols;
  for (let dstGate = 0; dstGate < 4; dstGate++) {
    const srcGate = GATE_PERM[dstGate]!;
    dst.set(src.subarray(srcGate * blockSize, (srcGate + 1) * blockSize), dstGate * blockSize);
  }
  return dst;
}

const lstmWih = permuteLstmMatrix(lstm512x128[0]!, 128, 128);
const lstmWhh = permuteLstmMatrix(lstm512x128[1]!, 128, 128);
const lstmB = new Float32Array(512);
for (let dstGate = 0; dstGate < 4; dstGate++) {
  const srcGate = GATE_PERM[dstGate]!;
  for (let k = 0; k < 128; k++) {
    lstmB[dstGate * 128 + k] = lstmBiasRaw[srcGate * 128 + k]! + lstmBiasRaw[512 + srcGate * 128 + k]!;
  }
}

const chunks: Uint8Array[] = [];
function pushU16(v: number) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v, true);
  chunks.push(b);
}
function pushU32(v: number) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v, true);
  chunks.push(b);
}
function pushF32Array(arr: Float32Array) {
  const b = new Uint8Array(arr.length * 4);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < arr.length; i++) dv.setFloat32(i * 4, arr[i]!, true);
  chunks.push(b);
}
function pushMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precisionCode === 0) {
    pushF32Array(arr);
  } else if (precisionCode === 1) {
    const b = new Uint8Array(arr.length * 2);
    const dv = new DataView(b.buffer);
    for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, f32ToF16(arr[i]!), true);
    chunks.push(b);
  } else {
    // Per-channel symmetric INT8: [rows * f16 scales] + [rows * cols * i8]
    const scales = new Uint8Array(rows * 2);
    const sdv = new DataView(scales.buffer);
    const q = new Int8Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      let maxAbs = 0;
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const a = Math.abs(arr[off + c]!);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs > 1e-8 ? maxAbs / 127.0 : 1.0 / 127.0;
      const scaleF16 = f32ToF16(scale);
      sdv.setUint16(r * 2, scaleF16, true);
      const inv = maxAbs > 1e-8 ? 127.0 / maxAbs : 0.0;
      for (let c = 0; c < cols; c++) {
        q[off + c] = Math.max(-127, Math.min(127, Math.round(arr[off + c]! * inv)));
      }
    }
    chunks.push(scales);
    chunks.push(new Uint8Array(q.buffer));
  }
}

// Header (16 bytes)
chunks.push(new TextEncoder().encode("SVAD"));
pushU16(1); // format version
pushU16(precisionCode);
pushU32(16000);
pushU16(512);
pushU16(64);

// Weights in fixed SileroVadWeights::from_bytes order
pushMatrix(need("stft.forward_basis_buffer", 258 * 256), 258, 256);
pushMatrix(need("encoder.0.reparam_conv.weight", 128 * 129 * 3), 128, 129 * 3);
pushF32Array(need("encoder.0.reparam_conv.bias", 128));
pushMatrix(need("encoder.1.reparam_conv.weight", 64 * 128 * 3), 64, 128 * 3);
pushF32Array(need("encoder.1.reparam_conv.bias", 64));
pushMatrix(need("encoder.2.reparam_conv.weight", 64 * 64 * 3), 64, 64 * 3);
pushF32Array(need("encoder.2.reparam_conv.bias", 64));
pushMatrix(need("encoder.3.reparam_conv.weight", 128 * 64 * 3), 128, 64 * 3);
pushF32Array(need("encoder.3.reparam_conv.bias", 128));
pushMatrix(lstmWih, 512, 128);
pushMatrix(lstmWhh, 512, 128);
pushF32Array(lstmB);
pushF32Array(need("decoder.decoder.2.weight", 128));
pushF32Array(need("decoder.decoder.2.bias", 1));

const totalBytes = chunks.reduce((a, b) => a + b.length, 0);
const out = new Uint8Array(totalBytes);
let offset = 0;
for (const c of chunks) {
  out.set(c, offset);
  offset += c.length;
}
await Bun.write(outPath, out);
console.log(`Wrote ${outPath} (${precisionArg}): ${totalBytes} bytes (${(totalBytes / 1024).toFixed(2)} KB)`);
