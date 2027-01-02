#!/usr/bin/env bun
/**
 * Zero-Python ONNX -> `.sturn` compact binary converter for Smart Turn v3
 * (`pipecat-ai/smart-turn-v3`, BSD-2-Clause, 8M params, 4-layer Whisper-Tiny encoder +
 * attention pooling + 3-layer MLP turn-completion classifier).
 *
 * Dynamically traces all anonymous `val_*` MatMul weights in the ONNX graph to their exact
 * Whisper encoder / attention-pooling layers, transposes `MatMul(x, W)` weights from
 * `[in, out]` to `[out, in]`, preserves `Gemm(transB=1)` `[out, in]` weights, quantizes the
 * 4 Transformer encoder blocks' linear layers to Group-64 Q4 (or symmetric INT8), and keeps
 * Conv1d stem, positional embeddings, attention pooling, and classifier head in FP16/FP32.
 *
 * Usage:
 *   bun models/smart-turn/web/scripts/convert-onnx.ts <smart-turn-v3-fp32.onnx> <out.sturn> [q4|i8]
 */

const [onnxPath, outPath, precArg = "q4"] = process.argv.slice(2);
if (!onnxPath || !outPath) {
  console.error(
    "Usage: bun convert-onnx.ts <smart-turn-v3-fp32.onnx> <out.sturn> [q4|i8]",
  );
  process.exit(1);
}
const precCode = precArg === "i8" ? 2 : precArg === "q4" ? 3 : -1;
if (precCode < 0) {
  throw new Error(`Unsupported precision: ${precArg} (expected q4 | i8)`);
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

const model = parseFields(buf);
const graph = parseFields(model.find((f) => f.num === 7)!.val as Uint8Array);

interface TensorInit {
  dims: number[];
  data: Float32Array;
}

const inits = new Map<string, TensorInit>();
for (const inf of graph.filter((f) => f.num === 5)) {
  const tf = parseFields(inf.val as Uint8Array);
  const dtype = Number((tf.find((x) => x.num === 2)?.val as bigint | undefined) ?? 0n);
  if (dtype !== 1) continue; // FP32 only
  const dims = tf.filter((x) => x.num === 1).map((x) => Number(x.val as bigint));
  const name = td.decode((tf.find((x) => x.num === 8)?.val as Uint8Array) ?? new Uint8Array());
  const raw = tf.find((x) => x.num === 9)?.val as Uint8Array | undefined;
  if (!raw) continue;
  const copy = new Uint8Array(raw.length);
  copy.set(raw);
  inits.set(name, { dims, data: new Float32Array(copy.buffer) });
}

interface GraphNode {
  op: string;
  name: string;
  ins: string[];
  outs: string[];
}

const nodes: GraphNode[] = [];
for (const nf of graph.filter((f) => f.num === 1)) {
  const f = parseFields(nf.val as Uint8Array);
  const op = td.decode(f.find((x) => x.num === 4)!.val as Uint8Array);
  const name = td.decode((f.find((x) => x.num === 3)?.val as Uint8Array) ?? new Uint8Array());
  const ins = f.filter((x) => x.num === 1).map((x) => td.decode(x.val as Uint8Array));
  const outs = f.filter((x) => x.num === 2).map((x) => td.decode(x.val as Uint8Array));
  nodes.push({ op, name, ins, outs });
}

// Trace every MatMul(x, W) where W is an initializer, mapping W to its semantic name
// using either its downstream Add(..., <biasName>) or its shared LayerNorm input (for k_proj).
const addBiasByInput = new Map<string, string>();
const lnOutputToLayer = new Map<string, number>();
for (const n of nodes) {
  if (n.op === "Add" && n.ins.length === 2) {
    if (inits.has(n.ins[1]!)) addBiasByInput.set(n.ins[0]!, n.ins[1]!);
    if (inits.has(n.ins[0]!)) addBiasByInput.set(n.ins[1]!, n.ins[0]!);
  } else if (n.op === "LayerNormalization" && n.ins.length >= 2) {
    const m = n.ins[1]!.match(/^inner\.encoder\.layers\.(\d+)\.self_attn_layer_norm\.weight$/);
    if (m) lnOutputToLayer.set(n.outs[0]!, Number(m[1]));
  }
}

const tracedMatMuls = new Map<string, string>();
for (const n of nodes) {
  if (n.op !== "MatMul" || n.ins.length !== 2) continue;
  const [xName, wName] = [n.ins[0]!, n.ins[1]!];
  if (!inits.has(wName)) continue;

  const biasName = addBiasByInput.get(n.outs[0]!);
  if (biasName) {
    if (!biasName.endsWith(".bias")) {
      throw new Error(`Unexpected bias name ${biasName} for MatMul ${wName}`);
    }
    const weightKey = biasName.replace(/\.bias$/, ".weight");
    tracedMatMuls.set(weightKey, wName);
  } else {
    const layerIdx = lnOutputToLayer.get(xName);
    if (layerIdx === undefined) {
      throw new Error(`Unmatched biasless MatMul weight ${wName} with input ${xName}`);
    }
    tracedMatMuls.set(`inner.encoder.layers.${layerIdx}.self_attn.k_proj.weight`, wName);
  }
}

function getInit(name: string, expectedDims: number[]): Float32Array {
  const t = inits.get(name);
  if (!t) throw new Error(`Missing initializer: ${name}`);
  if (
    t.dims.length !== expectedDims.length ||
    t.dims.some((d, i) => d !== expectedDims[i])
  ) {
    throw new Error(
      `Tensor ${name} dims [${t.dims.join(",")}] != expected [${expectedDims.join(",")}]`,
    );
  }
  for (let i = 0; i < t.data.length; i++) {
    if (!Number.isFinite(t.data[i]!)) {
      throw new Error(`Non-finite value in ${name} at index ${i}`);
    }
  }
  return t.data;
}

function getTransposedMatMul(
  semanticName: string,
  expectedIn: number,
  expectedOut: number,
): Float32Array {
  const rawName = tracedMatMuls.get(semanticName);
  if (!rawName) throw new Error(`Missing traced MatMul weight: ${semanticName}`);
  const src = getInit(rawName, [expectedIn, expectedOut]);
  const dst = new Float32Array(expectedOut * expectedIn);
  for (let i = 0; i < expectedIn; i++) {
    for (let o = 0; o < expectedOut; o++) {
      dst[o * expectedIn + i] = src[i * expectedOut + o]!;
    }
  }
  return dst;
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
function pushF16(arr: Float32Array) {
  const b = new Uint8Array(arr.length * 2);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, f32ToF16(arr[i]!), true);
  chunks.push(b);
}
function pushQuantMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precCode === 2) {
    // Symmetric per-channel INT8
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
  } else {
    // Group-64 signed 4-bit nibbles (offset +8 -> [0..15])
    const G = 64;
    if (cols % G !== 0) {
      throw new Error(`Q4Group64 requires cols (${cols}) divisible by ${G}`);
    }
    const groupsPerRow = cols / G;
    const scales = new Uint8Array(rows * groupsPerRow * 2);
    const sdv = new DataView(scales.buffer);
    const packed = new Uint8Array(rows * (cols / 2));
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      const pOff = r * (cols / 2);
      for (let g = 0; g < groupsPerRow; g++) {
        const k0 = g * G;
        const k1 = k0 + G;
        let maxAbs = 0;
        for (let k = k0; k < k1; k++) {
          const a = Math.abs(arr[off + k]!);
          if (a > maxAbs) maxAbs = a;
        }
        const scale = maxAbs > 1e-8 ? maxAbs / 7.0 : 1.0 / 7.0;
        sdv.setUint16((r * groupsPerRow + g) * 2, f32ToF16(scale), true);
        const inv = maxAbs > 1e-8 ? 7.0 / maxAbs : 0.0;
        for (let k = k0; k < k1; k += 2) {
          const q0 = Math.max(-7, Math.min(7, Math.round(arr[off + k]! * inv))) + 8;
          const q1 = Math.max(-7, Math.min(7, Math.round(arr[off + k + 1]! * inv))) + 8;
          packed[pOff + (k >> 1)] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
        }
      }
    }
    chunks.push(scales);
    chunks.push(packed);
  }
}

// Architecture constants matching pipecat-ai/smart-turn-v3
const N_MELS = 80;
const MAX_FRAMES = 800;
const POS_LEN = 400;
const HIDDEN = 384;
const LAYERS = 4;
const HEADS = 6;
const INTER = 1536;
const POOL_HIDDEN = 256;
const CLS_HIDDEN = 64;

if (tracedMatMuls.size !== LAYERS * 6 + 2) {
  throw new Error(
    `Expected ${LAYERS * 6 + 2} traced MatMul weights, found ${tracedMatMuls.size}`,
  );
}

// Header (24 bytes)
chunks.push(new TextEncoder().encode("STRN"));
pushU16(1); // format version
pushU16(precCode);
pushU16(N_MELS);
pushU16(MAX_FRAMES);
pushU16(HIDDEN);
pushU16(LAYERS);
pushU16(HEADS);
pushU16(INTER);
pushU16(POOL_HIDDEN);
pushU16(CLS_HIDDEN);

// Conv stem + positional embeddings (FP16 weights, FP32 biases)
pushF16(getInit("inner.encoder.conv1.weight", [HIDDEN, N_MELS, 3]));
pushF32(getInit("inner.encoder.conv1.bias", [HIDDEN]));
pushF16(getInit("inner.encoder.conv2.weight", [HIDDEN, HIDDEN, 3]));
pushF32(getInit("inner.encoder.conv2.bias", [HIDDEN]));
pushF16(getInit("inner.encoder.embed_positions.weight", [POS_LEN, HIDDEN]));

// 4 Whisper Encoder blocks (Pre-LN; k_proj has no bias)
for (let l = 0; l < LAYERS; l++) {
  const p = `inner.encoder.layers.${l}`;
  pushF32(getInit(`${p}.self_attn_layer_norm.weight`, [HIDDEN]));
  pushF32(getInit(`${p}.self_attn_layer_norm.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.q_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);
  pushF32(getInit(`${p}.self_attn.q_proj.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.k_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.v_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);
  pushF32(getInit(`${p}.self_attn.v_proj.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.out_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);
  pushF32(getInit(`${p}.self_attn.out_proj.bias`, [HIDDEN]));

  pushF32(getInit(`${p}.final_layer_norm.weight`, [HIDDEN]));
  pushF32(getInit(`${p}.final_layer_norm.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.fc1.weight`, HIDDEN, INTER), INTER, HIDDEN);
  pushF32(getInit(`${p}.fc1.bias`, [INTER]));

  pushQuantMatrix(getTransposedMatMul(`${p}.fc2.weight`, INTER, HIDDEN), HIDDEN, INTER);
  pushF32(getInit(`${p}.fc2.bias`, [HIDDEN]));
}

// Final encoder LayerNorm
pushF32(getInit("inner.encoder.layer_norm.weight", [HIDDEN]));
pushF32(getInit("inner.encoder.layer_norm.bias", [HIDDEN]));

// Attention pooling head (FP16 weights, FP32 biases)
pushF16(getTransposedMatMul("inner.pool_attention.0.weight", HIDDEN, POOL_HIDDEN));
pushF32(getInit("inner.pool_attention.0.bias", [POOL_HIDDEN]));
pushF16(getTransposedMatMul("inner.pool_attention.2.weight", POOL_HIDDEN, 1));
pushF32(getInit("inner.pool_attention.2.bias", [1]));

// Classifier head (Gemm transB=1 -> already [out, in], FP16 weights, FP32 biases/LN)
pushF16(getInit("inner.classifier.0.weight", [POOL_HIDDEN, HIDDEN]));
pushF32(getInit("inner.classifier.0.bias", [POOL_HIDDEN]));
pushF32(getInit("inner.classifier.1.weight", [POOL_HIDDEN]));
pushF32(getInit("inner.classifier.1.bias", [POOL_HIDDEN]));
pushF16(getInit("inner.classifier.4.weight", [CLS_HIDDEN, POOL_HIDDEN]));
pushF32(getInit("inner.classifier.4.bias", [CLS_HIDDEN]));
pushF16(getInit("inner.classifier.6.weight", [1, CLS_HIDDEN]));
pushF32(getInit("inner.classifier.6.bias", [1]));

const totalBytes = chunks.reduce((a, b) => a + b.length, 0);
const out = new Uint8Array(totalBytes);
let offset = 0;
for (const c of chunks) {
  out.set(c, offset);
  offset += c.length;
}
await Bun.write(outPath, out);

// Compute quick SHA-256 checksum for sanity reporting
const hashBuf = new Uint8Array(await crypto.subtle.digest("SHA-256", out));
const sha256 = Array.from(hashBuf)
  .map((b) => b.toString(16).padStart(2, "0"))
  .join("");

console.log(`Traced ${tracedMatMuls.size} MatMul weights cleanly:`);
for (const [sem, raw] of tracedMatMuls) {
  console.log(`  ${sem} <- ${raw}`);
}
console.log(
  `Wrote ${outPath} (${precArg}): ${totalBytes} bytes (${(totalBytes / 1048576).toFixed(2)} MiB) sha256=${sha256.slice(0, 16)}...`,
);
