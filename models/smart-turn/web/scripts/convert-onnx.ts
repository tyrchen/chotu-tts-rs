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

import {
  BinaryWriter,
  parseOnnxInitializers,
  parseProtoFields,
  transpose2d,
} from "../../../../crates/tensa-zoo-rt/web/pack-utils";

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

const inits = parseOnnxInitializers(buf, { fp32Only: true });
const model = parseProtoFields(buf);
const graph = parseProtoFields(model.find((f) => f.num === 7)!.val as Uint8Array);

interface GraphNode {
  op: string;
  name: string;
  ins: string[];
  outs: string[];
}

const nodes: GraphNode[] = [];
for (const nf of graph.filter((f) => f.num === 1)) {
  const f = parseProtoFields(nf.val as Uint8Array);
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
  return transpose2d(getInit(rawName, [expectedIn, expectedOut]), expectedIn, expectedOut);
}

const writer = new BinaryWriter(8 * 1024 * 1024);

function pushQuantMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precCode === 2) {
    writer.writePerChannelI8(arr, rows, cols);
  } else {
    if (cols % 64 !== 0) {
      throw new Error(`Q4Group64 requires cols (${cols}) divisible by 64`);
    }
    writer.writeGroupQ4(arr, rows, cols, 64);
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
writer
  .writeMagic("STRN")
  .writeU16(1) // format version
  .writeU16(precCode)
  .writeU16(N_MELS)
  .writeU16(MAX_FRAMES)
  .writeU16(HIDDEN)
  .writeU16(LAYERS)
  .writeU16(HEADS)
  .writeU16(INTER)
  .writeU16(POOL_HIDDEN)
  .writeU16(CLS_HIDDEN);

// Conv stem + positional embeddings (FP16 weights, FP32 biases)
writer
  .writeF16Array(getInit("inner.encoder.conv1.weight", [HIDDEN, N_MELS, 3]))
  .writeF32Array(getInit("inner.encoder.conv1.bias", [HIDDEN]))
  .writeF16Array(getInit("inner.encoder.conv2.weight", [HIDDEN, HIDDEN, 3]))
  .writeF32Array(getInit("inner.encoder.conv2.bias", [HIDDEN]))
  .writeF16Array(getInit("inner.encoder.embed_positions.weight", [POS_LEN, HIDDEN]));

// 4 Whisper Encoder blocks (Pre-LN; k_proj has no bias)
for (let l = 0; l < LAYERS; l++) {
  const p = `inner.encoder.layers.${l}`;
  writer
    .writeF32Array(getInit(`${p}.self_attn_layer_norm.weight`, [HIDDEN]))
    .writeF32Array(getInit(`${p}.self_attn_layer_norm.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.q_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);
  writer.writeF32Array(getInit(`${p}.self_attn.q_proj.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.k_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.v_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);
  writer.writeF32Array(getInit(`${p}.self_attn.v_proj.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.self_attn.out_proj.weight`, HIDDEN, HIDDEN), HIDDEN, HIDDEN);
  writer.writeF32Array(getInit(`${p}.self_attn.out_proj.bias`, [HIDDEN]));

  writer
    .writeF32Array(getInit(`${p}.final_layer_norm.weight`, [HIDDEN]))
    .writeF32Array(getInit(`${p}.final_layer_norm.bias`, [HIDDEN]));

  pushQuantMatrix(getTransposedMatMul(`${p}.fc1.weight`, HIDDEN, INTER), INTER, HIDDEN);
  writer.writeF32Array(getInit(`${p}.fc1.bias`, [INTER]));

  pushQuantMatrix(getTransposedMatMul(`${p}.fc2.weight`, INTER, HIDDEN), HIDDEN, INTER);
  writer.writeF32Array(getInit(`${p}.fc2.bias`, [HIDDEN]));
}

// Final encoder LayerNorm
writer
  .writeF32Array(getInit("inner.encoder.layer_norm.weight", [HIDDEN]))
  .writeF32Array(getInit("inner.encoder.layer_norm.bias", [HIDDEN]));

// Attention pooling head (FP16 weights, FP32 biases)
writer
  .writeF16Array(getTransposedMatMul("inner.pool_attention.0.weight", HIDDEN, POOL_HIDDEN))
  .writeF32Array(getInit("inner.pool_attention.0.bias", [POOL_HIDDEN]))
  .writeF16Array(getTransposedMatMul("inner.pool_attention.2.weight", POOL_HIDDEN, 1))
  .writeF32Array(getInit("inner.pool_attention.2.bias", [1]));

// Classifier head (Gemm transB=1 -> already [out, in], FP16 weights, FP32 biases/LN)
writer
  .writeF16Array(getInit("inner.classifier.0.weight", [POOL_HIDDEN, HIDDEN]))
  .writeF32Array(getInit("inner.classifier.0.bias", [POOL_HIDDEN]))
  .writeF32Array(getInit("inner.classifier.1.weight", [POOL_HIDDEN]))
  .writeF32Array(getInit("inner.classifier.1.bias", [POOL_HIDDEN]))
  .writeF16Array(getInit("inner.classifier.4.weight", [CLS_HIDDEN, POOL_HIDDEN]))
  .writeF32Array(getInit("inner.classifier.4.bias", [CLS_HIDDEN]))
  .writeF16Array(getInit("inner.classifier.6.weight", [1, CLS_HIDDEN]))
  .writeF32Array(getInit("inner.classifier.6.bias", [1]));

const out = writer.toUint8Array();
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
  `Wrote ${outPath} (${precArg}): ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB) sha256=${sha256.slice(0, 16)}...`,
);
