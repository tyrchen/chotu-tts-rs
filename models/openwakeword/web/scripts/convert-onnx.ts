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
import {
  BinaryWriter,
  parseOnnxInitializers,
  transpose2d,
  type OnnxTensor,
} from "../../../../crates/tensa-zoo-rt/web/pack-utils";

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

async function loadOnnxInitializers(filePath: string): Promise<Map<string, OnnxTensor>> {
  const buf = new Uint8Array(await Bun.file(filePath).arrayBuffer());
  return parseOnnxInitializers(buf, { fp32Only: true });
}

const writer = new BinaryWriter(2 * 1024 * 1024);

function pushMatrix(arr: Float32Array, rows: number, cols: number) {
  if (arr.length !== rows * cols) {
    throw new Error(
      `Matrix length ${arr.length} != ${rows} * ${cols} (${rows * cols})`,
    );
  }
  if (precisionCode === 0) {
    writer.writeF32Array(arr);
  } else if (precisionCode === 1) {
    writer.writeF16Array(arr);
  } else {
    writer.writePerChannelI8(arr, rows, cols);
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
const melWT = transpose2d(melW, 257, 32);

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
  writer.writeU16(mlp.hiddenDim).writeU8(mlp.hasLayerNorm ? 1 : 0);
  pushMatrix(mlp.fc1W, mlp.hiddenDim, mlp.inDim);
  writer.writeF32Array(mlp.fc1B);
  if (mlp.hasLayerNorm) {
    writer.writeF32Array(mlp.ln1W!).writeF32Array(mlp.ln1B!);
  }
  pushMatrix(mlp.fc2W, mlp.hiddenDim, mlp.hiddenDim);
  writer.writeF32Array(mlp.fc2B);
  if (mlp.hasLayerNorm) {
    writer.writeF32Array(mlp.ln2W!).writeF32Array(mlp.ln2B!);
  }
  writer.writeF32Array(mlp.fc3W).writeF32(mlp.fc3B);
}

// Write OWW1 header (16 bytes)
writer
  .writeMagic("OWW1")
  .writeU16(1) // format version
  .writeU16(precisionCode)
  .writeU32(16000) // sample rate
  .writeU16(WAKE_WORDS.length)
  .writeU16(0); // reserved flags

// Section 1: Mel frontend (STFT window [512] FP16 + transposed melW [32, 257] FP16)
writer.writeF16Array(stftWindow).writeF16Array(melWT);

// Section 2: Shared Google Speech Embedding backbone (20 Conv2d layers)
for (const spec of EMB_CONVS) {
  const cols = spec.inC * spec.kh * spec.kw;
  const w = need(embTensors, spec.wName, spec.outC * cols);
  pushMatrix(w, spec.outC, cols);
  if (spec.bName) {
    writer.writeF32Array(need(embTensors, spec.bName, spec.outC));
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

  writer.writeStringU16(ww.name).writeU16(embedFrames).writeU8(hasVerifier ? 1 : 0);
  if (hasVerifier) {
    writer.writeF32(0.5); // official ONNX GreaterOrEqual threshold
  }
  pushMlp(primary);
  if (verifier) {
    pushMlp(verifier);
  }
  console.log(
    `  + head "${ww.name}": frames=${embedFrames}, hidden=${primary.hiddenDim}, LN=${primary.hasLayerNorm}, verifier=${hasVerifier ? `yes(h=${verifier!.hiddenDim})` : "no"}`,
  );
}

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (${precisionArg}): ${out.byteLength} bytes (${(out.byteLength / 1024).toFixed(2)} KB / ${(out.byteLength / (1024 * 1024)).toFixed(3)} MiB)`,
);
