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

import {
  BinaryWriter,
  parseOnnxInitializers,
  parseProtoFields,
} from "../../../../crates/tensa-zoo-rt/web/pack-utils";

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

// Extract 16 kHz then_branch graph initializers
const model = parseProtoFields(buf);
const rootGraph = parseProtoFields(model.find((f) => f.num === 7)!.val as Uint8Array);
const ifNode = parseProtoFields(
  rootGraph
    .filter((f) => f.num === 1)
    .find((n) => td.decode(parseProtoFields(n.val as Uint8Array).find((x) => x.num === 4)!.val as Uint8Array) === "If")!
    .val as Uint8Array,
);
const thenAttr = ifNode
  .filter((f) => f.num === 5)
  .find((a) => td.decode(parseProtoFields(a.val as Uint8Array).find((x) => x.num === 1)!.val as Uint8Array) === "then_branch")!;
const thenGraphBytes = parseProtoFields(thenAttr.val as Uint8Array).find((x) => x.num === 6)!.val as Uint8Array;

const rawTensors = parseOnnxInitializers(thenGraphBytes, { isGraphProto: true, fp32Only: true });
const tensors = new Map<string, { dims: number[]; data: Float32Array }>();
for (const [rawName, t] of rawTensors) {
  tensors.set(rawName.replace("If_0_then_branch__Inline_0__", ""), { dims: t.dims, data: t.data });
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

const writer = new BinaryWriter(768 * 1024);
function pushMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precisionCode === 0) {
    writer.writeF32Array(arr);
  } else if (precisionCode === 1) {
    writer.writeF16Array(arr);
  } else {
    writer.writePerChannelI8(arr, rows, cols);
  }
}

// Header (16 bytes)
writer
  .writeMagic("SVAD")
  .writeU16(1) // format version
  .writeU16(precisionCode)
  .writeU32(16000)
  .writeU16(512)
  .writeU16(64);

// Weights in fixed SileroVadWeights::from_bytes order
pushMatrix(need("stft.forward_basis_buffer", 258 * 256), 258, 256);
pushMatrix(need("encoder.0.reparam_conv.weight", 128 * 129 * 3), 128, 129 * 3);
writer.writeF32Array(need("encoder.0.reparam_conv.bias", 128));
pushMatrix(need("encoder.1.reparam_conv.weight", 64 * 128 * 3), 64, 128 * 3);
writer.writeF32Array(need("encoder.1.reparam_conv.bias", 64));
pushMatrix(need("encoder.2.reparam_conv.weight", 64 * 64 * 3), 64, 64 * 3);
writer.writeF32Array(need("encoder.2.reparam_conv.bias", 64));
pushMatrix(need("encoder.3.reparam_conv.weight", 128 * 64 * 3), 128, 64 * 3);
writer.writeF32Array(need("encoder.3.reparam_conv.bias", 128));
pushMatrix(lstmWih, 512, 128);
pushMatrix(lstmWhh, 512, 128);
writer.writeF32Array(lstmB);
writer.writeF32Array(need("decoder.decoder.2.weight", 128));
writer.writeF32Array(need("decoder.decoder.2.bias", 1));

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (${precisionArg}): ${out.byteLength} bytes (${(out.byteLength / 1024).toFixed(2)} KB)`,
);
