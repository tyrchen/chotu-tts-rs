#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + `tokenizer.json` + `config.json` ->
 * `.mshn` (`MSHN` v1 Q4Group32 + FP16 Conv1d) compact binary converter for
 * `UsefulSensors/moonshine-tiny` (MIT, 27.1M English ASR).
 *
 * Uses Q4 Group-32 (`288 = 9 * 32`, `1152 = 36 * 32`) so every Transformer linear layer and the
 * tied `[32768, 288]` LM head activate 4-row pre-packed SDOT SIMD128 acceleration in
 * `tensa-cpu-kernels`, while keeping the 3-layer raw-waveform Conv1d frontend in exact FP16.
 *
 * Usage:
 *   bun models/moonshine-tiny/web/scripts/convert-safetensors.ts <model.safetensors> <config.json> <tokenizer.json> <out.mshn>
 */

import { BinaryWriter, parseSafetensors } from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [stPath, cfgPath, tokPath, outPath] = process.argv.slice(2);
if (!stPath || !cfgPath || !tokPath || !outPath) {
  console.error(
    "Usage: bun convert-safetensors.ts <model.safetensors> <config.json> <tokenizer.json> <out.mshn>",
  );
  process.exit(1);
}

interface MoonshineConfig {
  vocab_size: number;
  max_position_embeddings: number;
  hidden_size: number;
  encoder_num_hidden_layers: number;
  decoder_num_hidden_layers: number;
  encoder_num_attention_heads: number;
  intermediate_size: number;
  partial_rotary_factor?: number;
  bos_token_id: number;
  eos_token_id: number;
  pad_token_id: number;
  rope_theta?: number;
}

interface HfTokenizerJson {
  model: {
    vocab: Record<string, number>;
  };
  added_tokens?: Array<{
    id: number;
    content: string;
    special?: boolean;
  }>;
}

const cfg = (await Bun.file(cfgPath).json()) as MoonshineConfig;
const tokJson = (await Bun.file(tokPath).json()) as HfTokenizerJson;
const st = parseSafetensors(new Uint8Array(await Bun.file(stPath).arrayBuffer()));
const getTensorF32 = (name: string): Float32Array => st.getFloat32(name);

const vocabSize = cfg.vocab_size;
const maxPos = cfg.max_position_embeddings;
const hidden = cfg.hidden_size;
const encLayers = cfg.encoder_num_hidden_layers;
const decLayers = cfg.decoder_num_hidden_layers;
const numHeads = cfg.encoder_num_attention_heads;
const intermediate = cfg.intermediate_size;
const headDim = hidden / numHeads;
const rotaryDim = Math.floor(headDim * (cfg.partial_rotary_factor ?? 0.9)) & ~1;
const q4GroupSize = hidden % 32 === 0 ? 32 : 64;
const precisionTag = q4GroupSize === 32 ? 4 : 3;
const bosId = cfg.bos_token_id;
const eosId = cfg.eos_token_id;
const padId = cfg.pad_token_id;
const ropeTheta = cfg.rope_theta ?? 10000.0;
const normEps = 1e-5;

// Build ID -> piece table (vocab + added_tokens)
const idToPiece = new Array<string>(vocabSize).fill("");
for (const [piece, id] of Object.entries(tokJson.model.vocab)) {
  if (id >= 0 && id < vocabSize) {
    idToPiece[id] = piece;
  }
}
for (const tok of tokJson.added_tokens ?? []) {
  if (tok.id >= 0 && tok.id < vocabSize) {
    idToPiece[tok.id] = tok.content;
  }
}

console.log(
  `Converting Moonshine-Tiny: vocab=${vocabSize} d=${hidden} L=${encLayers}+${decLayers} H=${numHeads} ffn=${intermediate} rotary=${rotaryDim} q4g=${q4GroupSize}`,
);

const writer = new BinaryWriter(24 * 1024 * 1024);

// Header (48 bytes)
writer
  .writeMagic("MSHN")
  .writeU16(1) // version
  .writeU16(precisionTag) // 4 = Q4Group32 (+ FP16 Conv), 3 = Q4Group64
  .writeU32(vocabSize)
  .writeU16(maxPos)
  .writeU16(hidden)
  .writeU16(encLayers)
  .writeU16(decLayers)
  .writeU16(numHeads)
  .writeU16(intermediate)
  .writeU16(rotaryDim)
  .writeU16(q4GroupSize)
  .writeU32(bosId)
  .writeU32(eosId)
  .writeU32(padId)
  .writeF32(ropeTheta)
  .writeF32(normEps);

// Decoder vocabulary table
for (let id = 0; id < vocabSize; id++) {
  writer.writeStringU16(idToPiece[id] ?? "");
}

// Tied embed_tokens / proj_out [vocabSize, hidden]
writer.writeGroupQ4(
  getTensorF32("model.decoder.embed_tokens.weight"),
  vocabSize,
  hidden,
  q4GroupSize,
);

// Encoder 3-layer Conv1d + GroupNorm raw-waveform frontend (FP16 conv weights for acoustic fidelity)
writer
  .writeF16Array(getTensorF32("model.encoder.conv1.weight"))
  .writeF32Array(getTensorF32("model.encoder.groupnorm.weight"))
  .writeF32Array(getTensorF32("model.encoder.groupnorm.bias"))
  .writeF16Array(getTensorF32("model.encoder.conv2.weight"))
  .writeF32Array(getTensorF32("model.encoder.conv2.bias"))
  .writeF16Array(getTensorF32("model.encoder.conv3.weight"))
  .writeF32Array(getTensorF32("model.encoder.conv3.bias"));

// 6 Encoder layers
for (let l = 0; l < encLayers; l++) {
  const p = `model.encoder.layers.${l}`;
  writer
    .writeF32Array(getTensorF32(`${p}.input_layernorm.weight`))
    .writeGroupQ4(getTensorF32(`${p}.self_attn.q_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.self_attn.k_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.self_attn.v_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.self_attn.o_proj.weight`), hidden, hidden, q4GroupSize)
    .writeF32Array(getTensorF32(`${p}.post_attention_layernorm.weight`))
    .writeGroupQ4(getTensorF32(`${p}.mlp.fc1.weight`), intermediate, hidden, q4GroupSize)
    .writeF32Array(getTensorF32(`${p}.mlp.fc1.bias`))
    .writeGroupQ4(getTensorF32(`${p}.mlp.fc2.weight`), hidden, intermediate, q4GroupSize)
    .writeF32Array(getTensorF32(`${p}.mlp.fc2.bias`));
}
writer.writeF32Array(getTensorF32("model.encoder.layer_norm.weight"));

// 6 Decoder layers
for (let l = 0; l < decLayers; l++) {
  const p = `model.decoder.layers.${l}`;
  writer
    .writeF32Array(getTensorF32(`${p}.input_layernorm.weight`))
    .writeGroupQ4(getTensorF32(`${p}.self_attn.q_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.self_attn.k_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.self_attn.v_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.self_attn.o_proj.weight`), hidden, hidden, q4GroupSize)
    .writeF32Array(getTensorF32(`${p}.post_attention_layernorm.weight`))
    .writeGroupQ4(getTensorF32(`${p}.encoder_attn.q_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.encoder_attn.k_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.encoder_attn.v_proj.weight`), hidden, hidden, q4GroupSize)
    .writeGroupQ4(getTensorF32(`${p}.encoder_attn.o_proj.weight`), hidden, hidden, q4GroupSize)
    .writeF32Array(getTensorF32(`${p}.final_layernorm.weight`))
    .writeGroupQ4(getTensorF32(`${p}.mlp.fc1.weight`), intermediate * 2, hidden, q4GroupSize)
    .writeF32Array(getTensorF32(`${p}.mlp.fc1.bias`))
    .writeGroupQ4(getTensorF32(`${p}.mlp.fc2.weight`), hidden, intermediate, q4GroupSize)
    .writeF32Array(getTensorF32(`${p}.mlp.fc2.bias`));
}
writer.writeF32Array(getTensorF32("model.decoder.norm.weight"));

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath}: ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB)`,
);
