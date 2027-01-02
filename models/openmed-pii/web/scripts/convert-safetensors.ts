#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + config.json + vocab.txt -> `.pii` (`PII1` v1)
 * compact binary converter for `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1` (Apache-2.0,
 * 33M params, 12-layer BERT token classifier, 54 PII entity classes / 106 BIO labels).
 *
 * Usage:
 *   bun models/openmed-pii/web/scripts/convert-safetensors.ts <hf_dir> <out.pii> [q4|i8]
 */

import { join } from "node:path";
import { BinaryWriter, parseSafetensors } from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [hfDir, outPath, precArg = "q4"] = process.argv.slice(2);
if (!hfDir || !outPath) {
  console.error("Usage: bun convert-safetensors.ts <hf_dir> <out.pii> [q4|i8]");
  process.exit(1);
}

const precCode = precArg === "i8" ? 2 : precArg === "q4" ? 3 : -1;
if (precCode < 0) {
  throw new Error(`Unsupported precision: ${precArg} (expected q4 | i8)`);
}

interface BertTokenClsConfig {
  vocab_size: number;
  max_position_embeddings: number;
  hidden_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  intermediate_size: number;
  layer_norm_eps?: number;
  id2label: Record<string, string>;
}

interface TokenizerConfig {
  do_lower_case?: boolean;
}

const config = (await Bun.file(join(hfDir, "config.json")).json()) as BertTokenClsConfig;
const tokCfgFile = Bun.file(join(hfDir, "tokenizer_config.json"));
const tokCfg: TokenizerConfig = (await tokCfgFile.exists())
  ? ((await tokCfgFile.json()) as TokenizerConfig)
  : { do_lower_case: true };

const st = parseSafetensors(
  new Uint8Array(await Bun.file(join(hfDir, "model.safetensors")).arrayBuffer()),
);
const vocabBytes = new Uint8Array(await Bun.file(join(hfDir, "vocab.txt")).arrayBuffer());

const VOCAB = config.vocab_size;
const MAX_POS = config.max_position_embeddings;
const HIDDEN = config.hidden_size;
const LAYERS = config.num_hidden_layers;
const HEADS = config.num_attention_heads;
const INTER = config.intermediate_size;
const LN_EPS = config.layer_norm_eps ?? 1e-12;
const DO_LOWER_CASE = tokCfg.do_lower_case ?? true;

const labelEntries = Object.entries(config.id2label)
  .map(([k, v]) => [Number(k), v] as const)
  .sort((a, b) => a[0] - b[0]);
const NUM_LABELS = labelEntries.length;
for (let i = 0; i < NUM_LABELS; i++) {
  if (labelEntries[i]![0] !== i) {
    throw new Error(`Non-contiguous id2label index at ${i}: got ${labelEntries[i]![0]}`);
  }
}

const getF32 = (name: string, shape?: readonly number[]): Float32Array =>
  st.getFloat32(name, shape);

const writer = new BinaryWriter(precCode === 2 ? 36 * 1024 * 1024 : 20 * 1024 * 1024);

function pushQuantMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precCode === 2) {
    writer.writePerChannelI8(arr, rows, cols);
  } else {
    writer.writeGroupQ4(arr, rows, cols, 64);
  }
}

// Header (32 bytes)
writer
  .writeMagic("PII1")
  .writeU16(1) // format version
  .writeU16(precCode) // 2 = INT8, 3 = Q4Group64
  .writeU32(VOCAB)
  .writeU16(MAX_POS)
  .writeU16(HIDDEN)
  .writeU16(LAYERS)
  .writeU16(HEADS)
  .writeU16(INTER)
  .writeU16(NUM_LABELS)
  .writeU16(DO_LOWER_CASE ? 1 : 0) // flags
  .writeU16(0) // reserved
  .writeF32(LN_EPS);

// Embedded id2label table
for (const [, label] of labelEntries) {
  writer.writeStringU16(label);
}

// Embedded WordPiece vocab.txt
writer.writeU32(vocabBytes.length).writeBytes(vocabBytes);

// Embeddings
pushQuantMatrix(getF32("bert.embeddings.word_embeddings.weight", [VOCAB, HIDDEN]), VOCAB, HIDDEN);
writer.writeF16Array(getF32("bert.embeddings.position_embeddings.weight", [MAX_POS, HIDDEN]));
const tokenTypeEmb = getF32("bert.embeddings.token_type_embeddings.weight");
writer.writeF32Array(tokenTypeEmb.subarray(0, HIDDEN));
writer.writeF32Array(getF32("bert.embeddings.LayerNorm.weight", [HIDDEN]));
writer.writeF32Array(getF32("bert.embeddings.LayerNorm.bias", [HIDDEN]));

// 12 BERT Encoder layers
for (let l = 0; l < LAYERS; l++) {
  const p = `bert.encoder.layer.${l}`;
  pushQuantMatrix(getF32(`${p}.attention.self.query.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.self.query.bias`, [HIDDEN]));
  pushQuantMatrix(getF32(`${p}.attention.self.key.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.self.key.bias`, [HIDDEN]));
  pushQuantMatrix(getF32(`${p}.attention.self.value.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.self.value.bias`, [HIDDEN]));
  pushQuantMatrix(getF32(`${p}.attention.output.dense.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.output.dense.bias`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.attention.output.LayerNorm.weight`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.attention.output.LayerNorm.bias`, [HIDDEN]));
  pushQuantMatrix(getF32(`${p}.intermediate.dense.weight`, [INTER, HIDDEN]), INTER, HIDDEN);
  writer.writeF32Array(getF32(`${p}.intermediate.dense.bias`, [INTER]));
  pushQuantMatrix(getF32(`${p}.output.dense.weight`, [HIDDEN, INTER]), HIDDEN, INTER);
  writer.writeF32Array(getF32(`${p}.output.dense.bias`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.output.LayerNorm.weight`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.output.LayerNorm.bias`, [HIDDEN]));
}

// FP32 Token Classification Head (163 KB)
writer.writeF32Array(getF32("classifier.weight", [NUM_LABELS, HIDDEN]));
writer.writeF32Array(getF32("classifier.bias", [NUM_LABELS]));

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (${precArg}): ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB), ${LAYERS}L/${HIDDEN}d, ${NUM_LABELS} BIO labels`,
);
