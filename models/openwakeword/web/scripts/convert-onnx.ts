#!/usr/bin/env bun
/**
 * Zero-Python ONNX -> `.oww` (`OWW1` v1) compact binary exporter for OpenWakeWord.
 *
 * Bundles:
 *   1. Exact 512-pt STFT window (FP16) & transposed 32x257 Mel filterbank (FP16)
 *      extracted directly from `melspectrogram.onnx`.
 *   2. Shared Google Speech Embedding backbone (`embedding_model.onnx`, 20 Conv2d layers)
 *      quantized to per-channel symmetric INT8 (or FP16/FP32).
 *   3. Multiple wake-word MLP classifier heads (`hey_jarvis`, `alexa`, `hey_mycroft`,
 *      with optional LayerNorm and conditional verifier MLP) in a single `.oww` file.
 *
 * Usage:
 *   bun models/openwakeword/web/scripts/convert-onnx.ts <onnx_dir> <out.oww> [i8|fp16|fp32]
 */

import { existsSync } from "node:fs";
import { join } from "node:path";

const [onnxDir, outPath, precisionArg = "i8"] = process.argv.slice(2);
if (!onnxDir || !outPath) {
  console.error(
    "Usage: bun convert-onnx.ts <onnx_dir> <out.oww> [i8|fp16|fp32]",
  );
  process.exit(1);
}

const precisionCode =
  precisionArg === "fp32"
    ? 0
    : precisionArg === "fp16"
      ? 1
      : precisionArg === "i8"
        ? 2
        : -1;
if (precisionCode < 0) {
  throw new Error(
    `Unsupported precision: ${precisionArg} (expected fp32 | fp16 | i8)`,
  );
}

const td = new TextDecoder();
const te = new TextEncoder();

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

function readSignedInt64(v: bigint): number {
  return v >= 1n << 63n ? Number(v - (1n << 64n)) : Number(v);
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

function parseInts(fs: Field[], fieldNum: number): number[] {
  const out: number[] = [];
  for (const f of fs) {
    if (f.num !== fieldNum) continue;
    if (f.wt === 0) {
      out.push(readSignedInt64(f.val as bigint));
    } else if (f.wt === 2) {
      const b = f.val as Uint8Array;
      let p = 0;
      while (p < b.length) {
        const [v, p2] = readVarint(b, p);
        p = p2;
        out.push(readSignedInt64(v));
      }
    }
  }
  return out;
}

interface OnnxTensor {
  dims: number[];
  data: Float32Array;
}

async function loadOnnxInitializers(
  filePath: string,
): Promise<Map<string, OnnxTensor>> {
  const buf = new Uint8Array(await Bun.file(filePath).arrayBuffer());
  const model = parseFields(buf);
  const graphField = model.find((f) => f.num === 7);
  if (!graphField) throw new Error(`Missing ONNX graph in ${filePath}`);
  const graph = parseFields(graphField.val as Uint8Array);

  const tensors = new Map<string, OnnxTensor>();
  for (const inf of graph.filter((f) => f.num === 5)) {
    const tf = parseFields(inf.val as Uint8Array);
    const dtype = Number(
      (tf.find((x) => x.num === 2)?.val as bigint | undefined) ?? 0n,
    );
    if (dtype !== 1) continue; // FP32 only
    const dims = parseInts(tf, 1);
    const name = td.decode(
      (tf.find((x) => x.num === 8)?.val as Uint8Array) ?? new Uint8Array(),
    );
    const raw = tf.find((x) => x.num === 9)?.val as Uint8Array | undefined;
    if (raw) {
      const copy = new Uint8Array(raw.length);
      copy.set(raw);
      tensors.set(name, { dims, data: new Float32Array(copy.buffer) });
    } else {
      const f4 = tf.filter((x) => x.num === 4);
      if (f4.length > 0) {
        const arr = new Float32Array(f4.length);
        for (let i = 0; i < f4.length; i++) {
          const b = f4[i]!.val as Uint8Array;
          arr[i] = new DataView(b.buffer, b.byteOffset, 4).getFloat32(0, true);
        }
        tensors.set(name, { dims, data: arr });
      }
    }
  }
  return tensors;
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

function pushU8(v: number) {
  chunks.push(new Uint8Array([v & 0xff]));
}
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
function pushF32(v: number) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setFloat32(0, v, true);
  chunks.push(b);
}
function pushF32Array(arr: Float32Array) {
  const b = new Uint8Array(arr.length * 4);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < arr.length; i++) dv.setFloat32(i * 4, arr[i]!, true);
  chunks.push(b);
}
function pushF16Array(arr: Float32Array) {
  const b = new Uint8Array(arr.length * 2);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < arr.length; i++) {
    dv.setUint16(i * 2, f32ToF16(arr[i]!), true);
  }
  chunks.push(b);
}
function pushStringU16(s: string) {
  const bytes = te.encode(s);
  pushU16(bytes.length);
  chunks.push(bytes);
}
function pushMatrix(arr: Float32Array, rows: number, cols: number) {
  if (arr.length !== rows * cols) {
    throw new Error(
      `Matrix length ${arr.length} != ${rows} * ${cols} (${rows * cols})`,
    );
  }
  if (precisionCode === 0) {
    pushF32Array(arr);
  } else if (precisionCode === 1) {
    pushF16Array(arr);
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
      sdv.setUint16(r * 2, f32ToF16(scale), true);
      const inv = maxAbs > 1e-8 ? 127.0 / maxAbs : 0.0;
      for (let c = 0; c < cols; c++) {
        q[off + c] = Math.max(
          -127,
          Math.min(127, Math.round(arr[off + c]! * inv)),
        );
      }
    }
    chunks.push(scales);
    chunks.push(new Uint8Array(q.buffer));
  }
}

function need(
  map: Map<string, OnnxTensor>,
  name: string,
  expectedLen: number,
): Float32Array {
  const t = map.get(name);
  if (!t) throw new Error(`Missing tensor: ${name}`);
  if (t.data.length !== expectedLen) {
    throw new Error(
      `Tensor ${name} length ${t.data.length} != expected ${expectedLen}`,
    );
  }
  return t.data;
}

// 1. Load melspectrogram.onnx
const melTensors = await loadOnnxInitializers(
  join(onnxDir, "melspectrogram.onnx"),
);
const convReal = need(melTensors, "0.stft.conv_real.weight", 257 * 512);
const stftWindow = convReal.slice(0, 512); // k=0 => win[n] * cos(0) = win[n]
const melW = need(melTensors, "1.melW", 257 * 32);
// Transpose melW [257, 32] -> [32, 257] for SIMD dot products
const melWT = new Float32Array(32 * 257);
for (let k = 0; k < 257; k++) {
  for (let m = 0; m < 32; m++) {
    melWT[m * 257 + k] = melW[k * 32 + m]!;
  }
}

// 2. Load embedding_model.onnx
const embTensors = await loadOnnxInitializers(
  join(onnxDir, "embedding_model.onnx"),
);

interface ConvSpec {
  wName: string;
  bName: string | null;
  outC: number;
  inC: number;
  kh: number;
  kw: number;
}

const EMB_CONVS: ConvSpec[] = [
  { wName: "model/conv2d/Conv2D_weights_fused_bn", bName: "model/conv2d/Conv2D_bias_fused_bn", outC: 24, inC: 1, kh: 3, kw: 3 },
  { wName: "model/conv2d_1/Conv2D_weights_fused_bn", bName: "model/conv2d_1/Conv2D_bias_fused_bn", outC: 24, inC: 24, kh: 1, kw: 3 },
  { wName: "model/conv2d_2/Conv2D_weights_fused_bn", bName: "model/conv2d_2/Conv2D_bias_fused_bn", outC: 24, inC: 24, kh: 3, kw: 1 },
  { wName: "model/conv2d_3/Conv2D_weights_fused_bn", bName: "model/conv2d_3/Conv2D_bias_fused_bn", outC: 48, inC: 24, kh: 1, kw: 3 },
  { wName: "model/conv2d_4/Conv2D_weights_fused_bn", bName: "model/conv2d_4/Conv2D_bias_fused_bn", outC: 48, inC: 48, kh: 3, kw: 1 },
  { wName: "model/conv2d_5/Conv2D_weights_fused_bn", bName: "model/conv2d_5/Conv2D_bias_fused_bn", outC: 48, inC: 48, kh: 1, kw: 3 },
  { wName: "model/conv2d_6/Conv2D_weights_fused_bn", bName: "model/conv2d_6/Conv2D_bias_fused_bn", outC: 48, inC: 48, kh: 3, kw: 1 },
  { wName: "model/conv2d_7/Conv2D_weights_fused_bn", bName: "model/conv2d_7/Conv2D_bias_fused_bn", outC: 72, inC: 48, kh: 1, kw: 3 },
  { wName: "model/conv2d_8/Conv2D_weights_fused_bn", bName: "model/conv2d_8/Conv2D_bias_fused_bn", outC: 72, inC: 72, kh: 3, kw: 1 },
  { wName: "model/conv2d_9/Conv2D_weights_fused_bn", bName: "model/conv2d_9/Conv2D_bias_fused_bn", outC: 72, inC: 72, kh: 1, kw: 3 },
  { wName: "model/conv2d_10/Conv2D_weights_fused_bn", bName: "model/conv2d_10/Conv2D_bias_fused_bn", outC: 72, inC: 72, kh: 3, kw: 1 },
  { wName: "model/conv2d_11/Conv2D_weights_fused_bn", bName: "model/conv2d_11/Conv2D_bias_fused_bn", outC: 96, inC: 72, kh: 1, kw: 3 },
  { wName: "model/conv2d_12/Conv2D_weights_fused_bn", bName: "model/conv2d_12/Conv2D_bias_fused_bn", outC: 96, inC: 96, kh: 3, kw: 1 },
  { wName: "model/conv2d_13/Conv2D_weights_fused_bn", bName: "model/conv2d_13/Conv2D_bias_fused_bn", outC: 96, inC: 96, kh: 1, kw: 3 },
  { wName: "model/conv2d_14/Conv2D_weights_fused_bn", bName: "model/conv2d_14/Conv2D_bias_fused_bn", outC: 96, inC: 96, kh: 3, kw: 1 },
  { wName: "model/conv2d_15/Conv2D_weights_fused_bn", bName: "model/conv2d_15/Conv2D_bias_fused_bn", outC: 96, inC: 96, kh: 1, kw: 3 },
  { wName: "model/conv2d_16/Conv2D_weights_fused_bn", bName: "model/conv2d_16/Conv2D_bias_fused_bn", outC: 96, inC: 96, kh: 3, kw: 1 },
  { wName: "model/conv2d_17/Conv2D_weights_fused_bn", bName: "model/conv2d_17/Conv2D_bias_fused_bn", outC: 96, inC: 96, kh: 1, kw: 3 },
  { wName: "model/conv2d_18/Conv2D_weights_fused_bn", bName: "model/conv2d_18/Conv2D_bias_fused_bn", outC: 96, inC: 96, kh: 3, kw: 1 },
  { wName: "model/conv2d_19/Conv2D/ReadVariableOp:0", bName: null, outC: 96, inC: 96, kh: 3, kw: 1 },
];

// 3. Load wake-word classifier heads
const WAKE_WORDS: { name: string; file: string }[] = [
  { name: "hey_jarvis", file: "hey_jarvis_v0.1.onnx" },
  { name: "alexa", file: "alexa_v0.1.onnx" },
  { name: "hey_mycroft", file: "hey_mycroft_v0.1.onnx" },
].filter((w) => existsSync(join(onnxDir, w.file)));

if (WAKE_WORDS.length === 0) {
  throw new Error(`No wake-word ONNX models found in ${onnxDir}`);
}

interface ParsedMlp {
  hiddenDim: number;
  inDim: number;
  hasLayerNorm: boolean;
  fc1W: Float32Array;
  fc1B: Float32Array;
  ln1W?: Float32Array;
  ln1B?: Float32Array;
  fc2W: Float32Array;
  fc2B: Float32Array;
  ln2W?: Float32Array;
  ln2B?: Float32Array;
  fc3W: Float32Array;
  fc3B: number;
}

function parseMlp(
  tensors: Map<string, OnnxTensor>,
  prefix: string,
): ParsedMlp {
  const fc1T = tensors.get(`${prefix}1.weight`);
  if (!fc1T || fc1T.dims.length !== 2) {
    throw new Error(`Missing ${prefix}1.weight`);
  }
  const hiddenDim = fc1T.dims[0]!;
  const inDim = fc1T.dims[1]!;
  const fc1B = need(tensors, `${prefix}1.bias`, hiddenDim);

  // Detect LayerNorm vs plain MLP (alexa has 1, 3, 5; mycroft/jarvis have 1, 2(LN), 4, 5(LN), 7)
  const hasLayerNorm = tensors.has(`${prefix}2.weight`);
  if (hasLayerNorm) {
    const ln1W = need(tensors, `${prefix}2.weight`, hiddenDim);
    const ln1B = need(tensors, `${prefix}2.bias`, hiddenDim);
    const fc2W = need(tensors, `${prefix}4.weight`, hiddenDim * hiddenDim);
    const fc2B = need(tensors, `${prefix}4.bias`, hiddenDim);
    const ln2W = need(tensors, `${prefix}5.weight`, hiddenDim);
    const ln2B = need(tensors, `${prefix}5.bias`, hiddenDim);
    const fc3W = need(tensors, `${prefix}7.weight`, hiddenDim);
    const fc3B = need(tensors, `${prefix}7.bias`, 1)[0]!;
    return {
      hiddenDim,
      inDim,
      hasLayerNorm: true,
      fc1W: fc1T.data,
      fc1B,
      ln1W,
      ln1B,
      fc2W,
      fc2B,
      ln2W,
      ln2B,
      fc3W,
      fc3B,
    };
  }
  const fc2W = need(tensors, `${prefix}3.weight`, hiddenDim * hiddenDim);
  const fc2B = need(tensors, `${prefix}3.bias`, hiddenDim);
  const fc3W = need(tensors, `${prefix}5.weight`, hiddenDim);
  const fc3B = need(tensors, `${prefix}5.bias`, 1)[0]!;
  return {
    hiddenDim,
    inDim,
    hasLayerNorm: false,
    fc1W: fc1T.data,
    fc1B,
    fc2W,
    fc2B,
    fc3W,
    fc3B,
  };
}

function pushMlp(mlp: ParsedMlp) {
  pushU16(mlp.hiddenDim);
  pushU8(mlp.hasLayerNorm ? 1 : 0);
  pushMatrix(mlp.fc1W, mlp.hiddenDim, mlp.inDim);
  pushF32Array(mlp.fc1B);
  if (mlp.hasLayerNorm) {
    pushF32Array(mlp.ln1W!);
    pushF32Array(mlp.ln1B!);
  }
  pushMatrix(mlp.fc2W, mlp.hiddenDim, mlp.hiddenDim);
  pushF32Array(mlp.fc2B);
  if (mlp.hasLayerNorm) {
    pushF32Array(mlp.ln2W!);
    pushF32Array(mlp.ln2B!);
  }
  pushF32Array(mlp.fc3W);
  pushF32(mlp.fc3B);
}

// Write OWW1 header (16 bytes)
chunks.push(te.encode("OWW1"));
pushU16(1); // format version
pushU16(precisionCode);
pushU32(16000); // sample rate
pushU16(WAKE_WORDS.length);
pushU16(0); // reserved flags

// Section 1: Mel frontend (STFT window [512] FP16 + transposed melW [32, 257] FP16)
pushF16Array(stftWindow);
pushF16Array(melWT);

// Section 2: Shared Google Speech Embedding backbone (20 Conv2d layers)
for (const spec of EMB_CONVS) {
  const cols = spec.inC * spec.kh * spec.kw;
  const w = need(embTensors, spec.wName, spec.outC * cols);
  pushMatrix(w, spec.outC, cols);
  if (spec.bName) {
    pushF32Array(need(embTensors, spec.bName, spec.outC));
  }
}

// Section 3: Wake-word heads
for (const ww of WAKE_WORDS) {
  const tensors = await loadOnnxInitializers(join(onnxDir, ww.file));
  const primaryPrefix = tensors.has("model.1.weight") ? "model." : "";
  const primary = parseMlp(tensors, primaryPrefix);
  const embedFrames = Math.round(primary.inDim / 96);
  if (embedFrames * 96 !== primary.inDim) {
    throw new Error(`Unexpected input dim ${primary.inDim} in ${ww.file}`);
  }
  const hasVerifier = tensors.has("verifier_model.1.weight");
  const verifier = hasVerifier ? parseMlp(tensors, "verifier_model.") : null;

  pushStringU16(ww.name);
  pushU16(embedFrames);
  pushU8(hasVerifier ? 1 : 0);
  if (hasVerifier) {
    pushF32(0.5); // official ONNX GreaterOrEqual threshold
  }
  pushMlp(primary);
  if (verifier) {
    pushMlp(verifier);
  }
  console.log(
    `  + head "${ww.name}": frames=${embedFrames}, hidden=${primary.hiddenDim}, LN=${primary.hasLayerNorm}, verifier=${hasVerifier ? `yes(h=${verifier!.hiddenDim})` : "no"}`,
  );
}

const totalBytes = chunks.reduce((a, b) => a + b.length, 0);
const out = new Uint8Array(totalBytes);
let offset = 0;
for (const c of chunks) {
  out.set(c, offset);
  offset += c.length;
}
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (${precisionArg}): ${totalBytes} bytes (${(totalBytes / 1024).toFixed(2)} KB / ${(totalBytes / (1024 * 1024)).toFixed(3)} MiB)`,
);
