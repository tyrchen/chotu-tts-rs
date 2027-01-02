#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + vocab.txt -> `.bge` compact binary converter
 * for `BAAI/bge-small-zh-v1.5` (MIT License, 24.0M params, 4-layer BERT, 512-dim).
 *
 * Usage:
 *   bun models/bge-zh/web/scripts/convert-safetensors.ts <model.safetensors> <vocab.txt> <out.bge> [q4|i8]
 */

const [stPath, vocabPath, outPath, precArg = "q4"] = process.argv.slice(2);
if (!stPath || !vocabPath || !outPath) {
  console.error("Usage: bun convert-safetensors.ts <model.safetensors> <vocab.txt> <out.bge> [q4|i8]");
  process.exit(1);
}
const precCode = precArg === "i8" ? 2 : precArg === "q4" ? 3 : -1;
if (precCode < 0) throw new Error(`Unsupported precision: ${precArg} (expected q4 | i8)`);

const raw = new Uint8Array(await Bun.file(stPath).arrayBuffer());
const vocabBytes = new Uint8Array(await Bun.file(vocabPath).arrayBuffer());
const hlen = Number(new DataView(raw.buffer).getBigUint64(0, true));
const hdr = JSON.parse(new TextDecoder().decode(raw.subarray(8, 8 + hlen))) as Record<
  string,
  { dtype: string; shape: number[]; data_offsets: [number, number] }
>;
const dataBase = 8 + hlen;

function getF32(name: string): Float32Array {
  const meta = hdr[name];
  if (!meta) throw new Error(`Missing tensor: ${name}`);
  const [s, e] = meta.data_offsets;
  const slice = new Uint8Array(e - s);
  slice.set(raw.subarray(dataBase + s, dataBase + e));
  return new Float32Array(slice.buffer);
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
    const groupsPerRow = Math.ceil(cols / G);
    const scales = new Uint8Array(rows * groupsPerRow * 2);
    const sdv = new DataView(scales.buffer);
    const packed = new Uint8Array(rows * (cols / 2));
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      const pOff = r * (cols / 2);
      for (let g = 0; g < groupsPerRow; g++) {
        const k0 = g * G;
        const k1 = Math.min(k0 + G, cols);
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

// Header (24 bytes)
const VOCAB = 21128;
const MAX_POS = 512;
const HIDDEN = 512;
const LAYERS = 4;
const HEADS = 8;
const INTER = 2048;

chunks.push(new TextEncoder().encode("BGE1"));
pushU16(1);
pushU16(precCode);
pushU32(VOCAB);
pushU16(MAX_POS);
pushU16(HIDDEN);
pushU16(LAYERS);
pushU16(HEADS);
pushU16(INTER);
pushU16(0);

// Embedded vocab
pushU32(vocabBytes.length);
chunks.push(vocabBytes);

// Embeddings
pushQuantMatrix(getF32("embeddings.word_embeddings.weight"), VOCAB, HIDDEN);
pushF16(getF32("embeddings.position_embeddings.weight"));
pushF32(getF32("embeddings.token_type_embeddings.weight").subarray(0, HIDDEN));
pushF32(getF32("embeddings.LayerNorm.weight"));
pushF32(getF32("embeddings.LayerNorm.bias"));

// 4 Encoder layers
for (let l = 0; l < LAYERS; l++) {
  const p = `encoder.layer.${l}`;
  pushQuantMatrix(getF32(`${p}.attention.self.query.weight`), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.self.query.bias`));
  pushQuantMatrix(getF32(`${p}.attention.self.key.weight`), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.self.key.bias`));
  pushQuantMatrix(getF32(`${p}.attention.self.value.weight`), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.self.value.bias`));
  pushQuantMatrix(getF32(`${p}.attention.output.dense.weight`), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.output.dense.bias`));
  pushF32(getF32(`${p}.attention.output.LayerNorm.weight`));
  pushF32(getF32(`${p}.attention.output.LayerNorm.bias`));
  pushQuantMatrix(getF32(`${p}.intermediate.dense.weight`), INTER, HIDDEN);
  pushF32(getF32(`${p}.intermediate.dense.bias`));
  pushQuantMatrix(getF32(`${p}.output.dense.weight`), HIDDEN, INTER);
  pushF32(getF32(`${p}.output.dense.bias`));
  pushF32(getF32(`${p}.output.LayerNorm.weight`));
  pushF32(getF32(`${p}.output.LayerNorm.bias`));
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
