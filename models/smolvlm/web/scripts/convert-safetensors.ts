#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + config.json + tokenizer.json -> `.svlm`
 * (`SVLM` v1 Q4Group64) compact binary converter for `HuggingFaceTB/SmolVLM-256M-Instruct`
 * (Apache-2.0, Idefics3ForConditionalGeneration: 12L SigLIP-512 ViT + 4x4 Pixel-Shuffle
 * + Modality Projection + 30L Llama GQA causal LM with untied lm_head & 49280 ByteBPE).
 *
 * Usage:
 *   bun models/smolvlm/web/scripts/convert-safetensors.ts \
 *     <model.safetensors> <config.json> <tokenizer.json> <out.svlm>
 */

import { BinaryWriter, parseSafetensors } from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [stPath, cfgPath, tokPath, outPath] = process.argv.slice(2);
if (!stPath || !cfgPath || !tokPath || !outPath) {
  console.error(
    "Usage: bun convert-safetensors.ts <model.safetensors> <config.json> <tokenizer.json> <out.svlm>",
  );
  process.exit(1);
}

interface SmolVlmConfig {
  image_token_id: number;
  scale_factor: number;
  vocab_size: number;
  vision_config: {
    image_size: number;
    patch_size: number;
    hidden_size: number;
    num_hidden_layers: number;
    num_attention_heads: number;
    intermediate_size: number;
    layer_norm_eps: number;
  };
  text_config: {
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
  };
}

interface HfTokenizerJson {
  model: {
    vocab: Record<string, number>;
    merges: Array<string | [string, string]>;
  };
  added_tokens?: Array<{ id: number; content: string }>;
}

const cfg = (await Bun.file(cfgPath).json()) as SmolVlmConfig;
const tok = (await Bun.file(tokPath).json()) as HfTokenizerJson;
const st = parseSafetensors(new Uint8Array(await Bun.file(stPath).arrayBuffer()));
const getTensorF32 = (name: string, expectedShape?: readonly number[]): Float32Array =>
  st.getFloat32(name, expectedShape);

const vcfg = cfg.vision_config;
const tcfg = cfg.text_config;

const vocabSize = tcfg.vocab_size;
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
const bosId = pieceToId.get("<|im_start|>") ?? tcfg.bos_token_id;
const imEndId = pieceToId.get("<|im_end|>") ?? tcfg.eos_token_id;
const globalImgId = pieceToId.get("<global-img>") ?? 49152;
const fakeImgId = pieceToId.get("<fake_token_around_image>") ?? 49189;
const imageTokenId = pieceToId.get("<image>") ?? cfg.image_token_id;
const eosId = pieceToId.get("<end_of_utterance>") ?? 49279;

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

const imgSize = vcfg.image_size;
const patchSize = vcfg.patch_size;
const grid = imgSize / patchSize;
const numPatches = grid * grid;
const vHidden = vcfg.hidden_size;
const vLayers = vcfg.num_hidden_layers;
const vHeads = vcfg.num_attention_heads;
const vInter = vcfg.intermediate_size;
const scaleFactor = cfg.scale_factor;
const projInDim = vHidden * scaleFactor * scaleFactor;

const tHidden = tcfg.hidden_size;
const tLayers = tcfg.num_hidden_layers;
const tHeads = tcfg.num_attention_heads;
const tKvHeads = tcfg.num_key_value_heads;
const tHeadDim = tHidden / tHeads;
const tKvDim = tKvHeads * tHeadDim;
const tInter = tcfg.intermediate_size;

console.log(
  `Converting SmolVLM-256M-Instruct: vision=${vLayers}L/${vHidden}d/${vHeads}H/${imgSize}px(p=${patchSize},sf=${scaleFactor}) ` +
    `text=${tLayers}L/${tHidden}d/${tHeads}Q-${tKvHeads}KV/inter=${tInter}/vocab=${vocabSize} ` +
    `merges=${merges.length} bos=${bosId} eos=${eosId} img=${imageTokenId} fake=${fakeImgId} global=${globalImgId}`,
);

const writer = new BinaryWriter(150 * 1024 * 1024);

// Header (76 bytes)
writer
  .writeMagic("SVLM")
  .writeU16(1) // format version
  .writeU16(3) // Q4Group64
  .writeU16(imgSize)
  .writeU16(patchSize)
  .writeU16(vHidden)
  .writeU16(vLayers)
  .writeU16(vHeads)
  .writeU16(vInter)
  .writeU16(scaleFactor)
  .writeF32(vcfg.layer_norm_eps)
  .writeU32(vocabSize)
  .writeU16(tcfg.max_position_embeddings)
  .writeU16(tHidden)
  .writeU16(tLayers)
  .writeU16(tHeads)
  .writeU16(tKvHeads)
  .writeU16(tInter)
  .writeU32(bosId)
  .writeU32(eosId)
  .writeU32(eotId)
  .writeU32(imEndId)
  .writeU32(imageTokenId)
  .writeU32(fakeImgId)
  .writeU32(globalImgId)
  .writeF32(tcfg.rope_theta)
  .writeF32(tcfg.rms_norm_eps);

// 1. Embedded ByteBpeTokenizer table
writer.writeU32(vocabSize);
for (let id = 0; id < vocabSize; id++) {
  writer.writeStringU16(idToPiece[id] ?? "");
}
writer.writeU32(merges.length);
for (const [a, b, c] of merges) {
  writer.writeU32(a).writeU32(b).writeU32(c);
}

// 2. SigLIP Vision Tower
writer.writeF16Array(
  getTensorF32("model.vision_model.embeddings.patch_embedding.weight", [
    vHidden,
    3,
    patchSize,
    patchSize,
  ]),
);
writer.writeF32Array(
  getTensorF32("model.vision_model.embeddings.patch_embedding.bias", [vHidden]),
);
writer.writeF16Array(
  getTensorF32("model.vision_model.embeddings.position_embedding.weight", [numPatches, vHidden]),
);

for (let l = 0; l < vLayers; l++) {
  const p = `model.vision_model.encoder.layers.${l}`;
  writer.writeF32Array(getTensorF32(`${p}.layer_norm1.weight`, [vHidden]));
  writer.writeF32Array(getTensorF32(`${p}.layer_norm1.bias`, [vHidden]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.q_proj.weight`, [vHidden, vHidden]),
    vHidden,
    vHidden,
    64,
  );
  writer.writeF32Array(getTensorF32(`${p}.self_attn.q_proj.bias`, [vHidden]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.k_proj.weight`, [vHidden, vHidden]),
    vHidden,
    vHidden,
    64,
  );
  writer.writeF32Array(getTensorF32(`${p}.self_attn.k_proj.bias`, [vHidden]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.v_proj.weight`, [vHidden, vHidden]),
    vHidden,
    vHidden,
    64,
  );
  writer.writeF32Array(getTensorF32(`${p}.self_attn.v_proj.bias`, [vHidden]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.out_proj.weight`, [vHidden, vHidden]),
    vHidden,
    vHidden,
    64,
  );
  writer.writeF32Array(getTensorF32(`${p}.self_attn.out_proj.bias`, [vHidden]));
  writer.writeF32Array(getTensorF32(`${p}.layer_norm2.weight`, [vHidden]));
  writer.writeF32Array(getTensorF32(`${p}.layer_norm2.bias`, [vHidden]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.mlp.fc1.weight`, [vInter, vHidden]),
    vInter,
    vHidden,
    64,
  );
  writer.writeF32Array(getTensorF32(`${p}.mlp.fc1.bias`, [vInter]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.mlp.fc2.weight`, [vHidden, vInter]),
    vHidden,
    vInter,
    64,
  );
  writer.writeF32Array(getTensorF32(`${p}.mlp.fc2.bias`, [vHidden]));
}

writer.writeF32Array(getTensorF32("model.vision_model.post_layernorm.weight", [vHidden]));
writer.writeF32Array(getTensorF32("model.vision_model.post_layernorm.bias", [vHidden]));

// 3. Modality Projection Connector (no bias)
writer.writeGroupQ4(
  getTensorF32("model.connector.modality_projection.proj.weight", [tHidden, projInDim]),
  tHidden,
  projInDim,
  64,
);

// 4. Text LLM (30-layer Llama GQA with untied embed_tokens & lm_head)
writer.writeGroupQ4(
  getTensorF32("model.text_model.embed_tokens.weight", [vocabSize, tHidden]),
  vocabSize,
  tHidden,
  64,
);

for (let l = 0; l < tLayers; l++) {
  const p = `model.text_model.layers.${l}`;
  writer.writeF32Array(getTensorF32(`${p}.input_layernorm.weight`, [tHidden]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.q_proj.weight`, [tHidden, tHidden]),
    tHidden,
    tHidden,
    64,
  );
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.k_proj.weight`, [tKvDim, tHidden]),
    tKvDim,
    tHidden,
    64,
  );
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.v_proj.weight`, [tKvDim, tHidden]),
    tKvDim,
    tHidden,
    64,
  );
  writer.writeGroupQ4(
    getTensorF32(`${p}.self_attn.o_proj.weight`, [tHidden, tHidden]),
    tHidden,
    tHidden,
    64,
  );
  writer.writeF32Array(getTensorF32(`${p}.post_attention_layernorm.weight`, [tHidden]));
  writer.writeGroupQ4(
    getTensorF32(`${p}.mlp.gate_proj.weight`, [tInter, tHidden]),
    tInter,
    tHidden,
    64,
  );
  writer.writeGroupQ4(
    getTensorF32(`${p}.mlp.up_proj.weight`, [tInter, tHidden]),
    tInter,
    tHidden,
    64,
  );
  writer.writeGroupQ4(
    getTensorF32(`${p}.mlp.down_proj.weight`, [tHidden, tInter]),
    tHidden,
    tInter,
    64,
  );
}

writer.writeF32Array(getTensorF32("model.text_model.norm.weight", [tHidden]));
writer.writeGroupQ4(getTensorF32("lm_head.weight", [vocabSize, tHidden]), vocabSize, tHidden, 64);

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath}: ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB)`,
);
