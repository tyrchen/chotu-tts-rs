#!/usr/bin/env bun
/**
 * Zero-Python ONNX -> `.mnet` compact binary converter for Apache-2.0 MODNet (`Xenova/modnet`).
 *
 * Pre-folds all 16 IBNorm half-channel BatchNorm layers directly into the preceding Conv2d
 * weights & biases, transposes SE-Block MatMul weights to `[out, in]`, and packs all 69
 * convolutions + 2 SE linears as INT8 (`~6.2 MiB`) or FP16 (`~12.4 MiB`).
 *
 * Usage:
 *   bun models/modnet/web/scripts/convert-onnx.ts <modnet.onnx> <out.mnet> [i8|fp16]
 */

const [onnxPath, outPath, precArg = "i8"] = process.argv.slice(2);
if (!onnxPath || !outPath) {
  console.error("Usage: bun convert-onnx.ts <modnet.onnx> <out.mnet> [i8|fp16]");
  process.exit(1);
}
const precCode = precArg === "fp16" ? 1 : precArg === "i8" ? 2 : -1;
if (precCode < 0) throw new Error(`Unsupported precision: ${precArg} (expected i8 | fp16)`);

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

const model = parseFields(buf);
const graph = parseFields(model.find((f) => f.num === 7)!.val as Uint8Array);

const inits = new Map<string, { dims: number[]; data: Float32Array }>();
for (const inf of graph.filter((f) => f.num === 5)) {
  const tf = parseFields(inf.val as Uint8Array);
  const dtype = Number((tf.find((x) => x.num === 2)?.val as bigint | undefined) ?? 0n);
  if (dtype !== 1) continue;
  const dims = tf.filter((x) => x.num === 1).map((x) => Number(x.val as bigint));
  const name = td.decode((tf.find((x) => x.num === 8)?.val as Uint8Array) ?? new Uint8Array());
  const raw = tf.find((x) => x.num === 9)?.val as Uint8Array | undefined;
  if (!raw) continue;
  const copy = new Uint8Array(raw.length);
  copy.set(raw);
  inits.set(name, { dims, data: new Float32Array(copy.buffer) });
}

// Collect Conv and MatMul nodes in topological graph order
interface ConvNode {
  wName: string;
  bName: string;
}
const convNodes: ConvNode[] = [];
const matmulNames: string[] = [];
for (const nf of graph.filter((f) => f.num === 1)) {
  const f = parseFields(nf.val as Uint8Array);
  const op = td.decode(f.find((x) => x.num === 4)!.val as Uint8Array);
  const ins = f.filter((x) => x.num === 1).map((x) => td.decode(x.val as Uint8Array));
  if (op === "Conv") {
    convNodes.push({ wName: ins[1]!, bName: ins[2]! });
  } else if (op === "MatMul") {
    matmulNames.push(ins[1]!);
  }
}

if (convNodes.length !== 69 || matmulNames.length !== 2) {
  throw new Error(`Unexpected MODNet graph: convs=${convNodes.length}, matmuls=${matmulNames.length}`);
}

const chunks: Uint8Array[] = [];
function pushU16(v: number) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v, true);
  chunks.push(b);
}
function pushF32(arr: Float32Array) {
  const b = new Uint8Array(arr.length * 4);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < arr.length; i++) dv.setFloat32(i * 4, arr[i]!, true);
  chunks.push(b);
}
function pushMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precCode === 1) {
    const b = new Uint8Array(arr.length * 2);
    const dv = new DataView(b.buffer);
    for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, f32ToF16(arr[i]!), true);
    chunks.push(b);
  } else {
    const scales = new Uint8Array(rows * 2);
    const sdv = new DataView(scales.buffer);
    const q = new Int8Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      let maxAbs = 0;
      for (let c = 0; c < cols; c++) {
        const a = Math.abs(arr[off + c]!);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs > 1e-8 ? maxAbs / 127.0 : 1.0 / 127.0;
      sdv.setUint16(r * 2, f32ToF16(scale), true);
      const inv = maxAbs > 1e-8 ? 127.0 / maxAbs : 0.0;
      for (let c = 0; c < cols; c++) {
        q[off + c] = Math.max(-127, Math.min(127, Math.round(arr[off + c]! * inv)));
      }
    }
    chunks.push(scales);
    chunks.push(new Uint8Array(q.buffer));
  }
}

function getInit(name: string): { dims: number[]; data: Float32Array } {
  const v = inits.get(name);
  if (!v) throw new Error(`Missing initializer: ${name}`);
  return v;
}

function pushConv(wName: string, bName: string, foldIbnPrefix?: string) {
  const wInit = getInit(wName);
  const bInit = getInit(bName);
  const outC = wInit.dims[0]!;
  const cols = wInit.data.length / outC;
  const w = new Float32Array(wInit.data);
  const b = new Float32Array(bInit.data);

  if (foldIbnPrefix) {
    // Pre-fold BatchNorm into channels 0..outC/2
    const gamma = getInit(`${foldIbnPrefix}.bnorm.weight`).data;
    const beta = getInit(`${foldIbnPrefix}.bnorm.bias`).data;
    const mean = getInit(`${foldIbnPrefix}.bnorm.running_mean`).data;
    const rvar = getInit(`${foldIbnPrefix}.bnorm.running_var`).data;
    const eps = 1e-5;
    const half = outC / 2;
    for (let c = 0; c < half; c++) {
      const scale = gamma[c]! / Math.sqrt(rvar[c]! + eps);
      const rowOff = c * cols;
      for (let j = 0; j < cols; j++) {
        w[rowOff + j] = w[rowOff + j]! * scale;
      }
      b[c] = (b[c]! - mean[c]!) * scale + beta[c]!;
    }
  }

  pushMatrix(w, outC, cols);
  pushF32(b);
}

function pushTransposedMatMul(name: string, expectedIn: number, expectedOut: number) {
  const init = getInit(name);
  if (init.dims[0] !== expectedIn || init.dims[1] !== expectedOut) {
    throw new Error(`MatMul ${name} dims [${init.dims}] != [${expectedIn},${expectedOut}]`);
  }
  const out = new Float32Array(expectedOut * expectedIn);
  for (let i = 0; i < expectedIn; i++) {
    for (let o = 0; o < expectedOut; o++) {
      out[o * expectedIn + i] = init.data[i * expectedOut + o]!;
    }
  }
  pushMatrix(out, expectedOut, expectedIn);
}

// Header (8 bytes)
chunks.push(new TextEncoder().encode("MNET"));
pushU16(1);
pushU16(precCode);

// 1. MobileNetV2 Backbone: convNodes[0..52] (stem + 17 blocks + head, BN already pre-folded)
for (let i = 0; i < 52; i++) {
  pushConv(convNodes[i]!.wName, convNodes[i]!.bName);
}

// 2. SE-Block MatMuls
pushTransposedMatMul(matmulNames[0]!, 1280, 320);
pushTransposedMatMul(matmulNames[1]!, 320, 1280);

// 3. LRBranch + HRBranch + FusionBranch (convNodes[52..69])
for (let i = 52; i < 69; i++) {
  const cn = convNodes[i]!;
  // All 16 decoder convs except final f_branch.conv_f.1 have `.layers.1.bnorm.*`
  const ibnPrefix = cn.wName.endsWith(".layers.0.weight") && !cn.wName.includes("conv_f.1")
    ? cn.wName.replace(".layers.0.weight", ".layers.1")
    : undefined;
  pushConv(cn.wName, cn.bName, ibnPrefix);
}

const totalBytes = chunks.reduce((a, b) => a + b.length, 0);
const out = new Uint8Array(totalBytes);
let offset = 0;
for (const c of chunks) {
  out.set(c, offset);
  offset += c.length;
}
await Bun.write(outPath, out);
console.log(`Wrote ${outPath} (${precArg}): ${totalBytes} bytes (${(totalBytes / 1048576).toFixed(2)} MiB)`);
