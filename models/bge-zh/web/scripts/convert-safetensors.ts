#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + vocab.txt -> `.bge` compact binary converter
 * for `BAAI/bge-small-zh-v1.5` (MIT License, 24.0M params, 4-layer BERT, 512-dim).
 *
 * Usage:
 *   bun models/bge-zh/web/scripts/convert-safetensors.ts <model.safetensors> <vocab.txt> <out.bge> [q4|i8]
 */

import { BinaryWriter, parseSafetensors } from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [stPath, vocabPath, outPath, precArg = "q4"] = process.argv.slice(2);
if (!stPath || !vocabPath || !outPath) {
  console.error("Usage: bun convert-safetensors.ts <model.safetensors> <vocab.txt> <out.bge> [q4|i8]");
  process.exit(1);
}
const precCode = precArg === "i8" ? 2 : precArg === "q4" ? 3 : -1;
if (precCode < 0) throw new Error(`Unsupported precision: ${precArg} (expected q4 | i8)`);

const st = parseSafetensors(new Uint8Array(await Bun.file(stPath).arrayBuffer()));
const vocabBytes = new Uint8Array(await Bun.file(vocabPath).arrayBuffer());
const getF32 = (name: string): Float32Array => st.getFloat32(name);

const writer = new BinaryWriter(precCode === 2 ? 26 * 1024 * 1024 : 14 * 1024 * 1024);

function pushQuantMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precCode === 2) {
    writer.writePerChannelI8(arr, rows, cols);
  } else {
    writer.writeGroupQ4(arr, rows, cols, 64);
  }
}

// Header (24 bytes)
const VOCAB = 21128;
const MAX_POS = 512;
const HIDDEN = 512;
const LAYERS = 4;
const HEADS = 8;
const INTER = 2048;

writer
  .writeMagic("BGE1")
  .writeU16(1)
  .writeU16(precCode)
  .writeU32(VOCAB)
  .writeU16(MAX_POS)
  .writeU16(HIDDEN)
  .writeU16(LAYERS)
  .writeU16(HEADS)
  .writeU16(INTER)
  .writeU16(0);

// Embedded vocab
writer.writeU32(vocabBytes.length).writeBytes(vocabBytes);

// Embeddings
pushQuantMatrix(getF32("embeddings.word_embeddings.weight"), VOCAB, HIDDEN);
writer.writeF16Array(getF32("embeddings.position_embeddings.weight"));
writer.writeF32Array(getF32("embeddings.token_type_embeddings.weight").subarray(0, HIDDEN));
writer.writeF32Array(getF32("embeddings.LayerNorm.weight"));
writer.writeF32Array(getF32("embeddings.LayerNorm.bias"));

// 4 Encoder layers
for (let l = 0; l < LAYERS; l++) {
  const p = `encoder.layer.${l}`;
  pushQuantMatrix(getF32(`${p}.attention.self.query.weight`), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.self.query.bias`));
  pushQuantMatrix(getF32(`${p}.attention.self.key.weight`), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.self.key.bias`));
  pushQuantMatrix(getF32(`${p}.attention.self.value.weight`), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.self.value.bias`));
  pushQuantMatrix(getF32(`${p}.attention.output.dense.weight`), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.output.dense.bias`));
  writer.writeF32Array(getF32(`${p}.attention.output.LayerNorm.weight`));
  writer.writeF32Array(getF32(`${p}.attention.output.LayerNorm.bias`));
  pushQuantMatrix(getF32(`${p}.intermediate.dense.weight`), INTER, HIDDEN);
  writer.writeF32Array(getF32(`${p}.intermediate.dense.bias`));
  pushQuantMatrix(getF32(`${p}.output.dense.weight`), HIDDEN, INTER);
  writer.writeF32Array(getF32(`${p}.output.dense.bias`));
  writer.writeF32Array(getF32(`${p}.output.LayerNorm.weight`));
  writer.writeF32Array(getF32(`${p}.output.LayerNorm.bias`));
}

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (${precArg}): ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB)`,
);
