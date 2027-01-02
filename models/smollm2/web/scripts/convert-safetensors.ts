#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + tokenizer.json -> `.sllm` (`SLLM` v1 Q4Group64)
 * compact binary converter for `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0,
 * 30-layer Llama GQA causal LM, 576d, 9Q/3KV heads, 1536 SwiGLU FFN, 49152 ByteBPE).
 *
 * Usage:
 *   bun models/smollm2/web/scripts/convert-safetensors.ts <model.safetensors> <config.json> <tokenizer.json> <out.sllm>
 */

import { BinaryWriter, parseSafetensors } from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [stPath, cfgPath, tokPath, outPath] = process.argv.slice(2);
if (!stPath || !cfgPath || !tokPath || !outPath) {
  console.error(
    "Usage: bun convert-safetensors.ts <model.safetensors> <config.json> <tokenizer.json> <out.sllm>",
  );
  process.exit(1);
}

interface LlamaConfig {
  vocab_size: number;
  max_position_embeddings: number;
  hidden_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  intermediate_size: number;
  bos_token_id: number;
  eos_token_id: number;
  rope_theta: number;
  rms_norm_eps: number;
}

interface HfTokenizerJson {
  model: {
    vocab: Record<string, number>;
    merges: Array<string | [string, string]>;
  };
  added_tokens?: Array<{ id: number; content: string }>;
}

const cfg = (await Bun.file(cfgPath).json()) as LlamaConfig;
const tok = (await Bun.file(tokPath).json()) as HfTokenizerJson;
const st = parseSafetensors(new Uint8Array(await Bun.file(stPath).arrayBuffer()));
const getTensorF32 = (name: string): Float32Array => st.getFloat32(name);

const writer = new BinaryWriter(80 * 1024 * 1024);

// Build complete ID -> piece table from vocab + added_tokens
const vocabSize = cfg.vocab_size;
const idToPiece = new Array<string>(vocabSize).fill("");
const pieceToId = new Map<string, number>();

for (const [piece, id] of Object.entries(tok.model.vocab)) {
  if (id >= 0 && id < vocabSize) {
    idToPiece[id] = piece;
    pieceToId.set(piece, id);
  }
}
for (const at of tok.added_tokens ?? []) {
  if (at.id >= 0 && at.id < vocabSize) {
    idToPiece[at.id] = at.content;
    pieceToId.set(at.content, at.id);
  }
}

const eotId = pieceToId.get("<|endoftext|>") ?? 0;
const bosId = pieceToId.get("<|im_start|>") ?? cfg.bos_token_id;
const eosId = pieceToId.get("<|im_end|>") ?? cfg.eos_token_id;

const merges: Array<[number, number, number]> = [];
for (const m of tok.model.merges) {
  let left: string;
  let right: string;
  if (Array.isArray(m)) {
    [left, right] = m;
  } else {
    const sp = m.indexOf(" ");
    if (sp < 0) continue;
    left = m.slice(0, sp);
    right = m.slice(sp + 1);
  }
  const a = pieceToId.get(left);
  const b = pieceToId.get(right);
  const merged = pieceToId.get(left + right);
  if (a !== undefined && b !== undefined && merged !== undefined) {
    merges.push([a, b, merged]);
  }
}

const hidden = cfg.hidden_size;
const numLayers = cfg.num_hidden_layers;
const numHeads = cfg.num_attention_heads;
const numKvHeads = cfg.num_key_value_heads;
const headDim = hidden / numHeads;
const kvDim = numKvHeads * headDim;
const inter = cfg.intermediate_size;

console.log(
  `Converting SmolLM2: vocab=${vocabSize} L=${numLayers} d=${hidden} H=${numHeads}/${numKvHeads} inter=${inter} merges=${merges.length} bos=${bosId} eos=${eosId} eot=${eotId}`,
);

// Header (40 bytes)
writer
  .writeMagic("SLLM")
  .writeU16(1) // format version
  .writeU16(3) // Q4Group64
  .writeU32(vocabSize)
  .writeU16(cfg.max_position_embeddings)
  .writeU16(hidden)
  .writeU16(numLayers)
  .writeU16(numHeads)
  .writeU16(numKvHeads)
  .writeU16(inter)
  .writeU32(bosId)
  .writeU32(eosId)
  .writeU32(eotId)
  .writeF32(cfg.rope_theta)
  .writeF32(cfg.rms_norm_eps);

// Embedded ByteBpeTokenizer table
writer.writeU32(vocabSize);
for (let id = 0; id < vocabSize; id++) {
  writer.writeStringU16(idToPiece[id] ?? "");
}
writer.writeU32(merges.length);
for (const [a, b, c] of merges) {
  writer.writeU32(a).writeU32(b).writeU32(c);
}

// Tied token embeddings / lm_head
writer.writeGroupQ4(getTensorF32("model.embed_tokens.weight"), vocabSize, hidden, 64);

// 30 Llama transformer layers
for (let l = 0; l < numLayers; l++) {
  const p = `model.layers.${l}`;
  writer.writeF32Array(getTensorF32(`${p}.input_layernorm.weight`));
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.q_proj.weight`), hidden, hidden, 64);
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.k_proj.weight`), kvDim, hidden, 64);
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.v_proj.weight`), kvDim, hidden, 64);
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.o_proj.weight`), hidden, hidden, 64);
  writer.writeF32Array(getTensorF32(`${p}.post_attention_layernorm.weight`));
  writer.writeGroupQ4(getTensorF32(`${p}.mlp.gate_proj.weight`), inter, hidden, 64);
  writer.writeGroupQ4(getTensorF32(`${p}.mlp.up_proj.weight`), inter, hidden, 64);
  writer.writeGroupQ4(getTensorF32(`${p}.mlp.down_proj.weight`), hidden, inter, 64);
}

// Final RMSNorm
writer.writeF32Array(getTensorF32("model.norm.weight"));

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath}: ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB)`,
);
