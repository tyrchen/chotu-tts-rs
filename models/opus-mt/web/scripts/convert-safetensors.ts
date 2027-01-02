#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + SentencePiece (`source.spm`) + `vocab.json` ->
 * `.omt` (`OMT1` v1 Q4Group64) compact binary converter for `Helsinki-NLP/opus-mt-en-zh`
 * (Apache-2.0, 6+6 MarianMT encoder-decoder, 512d, 8 heads, 2048 Swish FFN, 65001 vocab).
 *
 * Usage:
 *   bun models/opus-mt/web/scripts/convert-safetensors.ts <model.safetensors> <config.json> <source.spm> <vocab.json> <out.omt>
 */

import {
  BinaryWriter,
  ProtoReader,
  parseSafetensors,
} from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [stPath, cfgPath, srcSpmPath, vocabPath, outPath] = process.argv.slice(2);
if (!stPath || !cfgPath || !srcSpmPath || !vocabPath || !outPath) {
  console.error(
    "Usage: bun convert-safetensors.ts <model.safetensors> <config.json> <source.spm> <vocab.json> <out.omt>",
  );
  process.exit(1);
}

interface MarianConfig {
  vocab_size: number;
  max_position_embeddings: number;
  d_model: number;
  encoder_layers: number;
  decoder_layers: number;
  encoder_attention_heads: number;
  encoder_ffn_dim: number;
  eos_token_id: number;
  pad_token_id: number;
  decoder_start_token_id: number;
  scale_embedding?: boolean;
  activation_function?: string;
}

const cfg = (await Bun.file(cfgPath).json()) as MarianConfig;
const vocab = (await Bun.file(vocabPath).json()) as Record<string, number>;
const srcSpmBytes = new Uint8Array(await Bun.file(srcSpmPath).arrayBuffer());
const st = parseSafetensors(new Uint8Array(await Bun.file(stPath).arrayBuffer()));
const getTensorF32 = (name: string): Float32Array => st.getFloat32(name);

/**
 * Parses SentencePiece ModelProto wire format (repeated field 1: SentencePiece { 1: piece, 2: score, 3: type }).
 */
function parseSentencePieceProto(
  buf: Uint8Array,
): Array<{ piece: string; score: number; type: number }> {
  const pieces: Array<{ piece: string; score: number; type: number }> = [];
  const reader = new ProtoReader(buf);
  while (reader.hasMore) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1 && wireType === 2) {
      const sub = new ProtoReader(reader.readLengthDelimited());
      let piece = "";
      let score = 0.0;
      let type = 1;
      while (sub.hasMore) {
        const { fieldNumber: sf, wireType: sw } = sub.readTag();
        if (sf === 1 && sw === 2) piece = sub.readString();
        else if (sf === 2 && sw === 5) score = sub.readFloat32();
        else if (sf === 3 && sw === 0) type = sub.readVarintNum();
        else sub.skipField(sw);
      }
      pieces.push({ piece, score, type });
    } else {
      reader.skipField(wireType);
    }
  }
  return pieces;
}

const writer = new BinaryWriter(48 * 1024 * 1024);

const vocabSize = cfg.vocab_size;
const maxPos = cfg.max_position_embeddings;
const dModel = cfg.d_model;
const encLayers = cfg.encoder_layers;
const decLayers = cfg.decoder_layers;
const numHeads = cfg.encoder_attention_heads;
const ffnDim = cfg.encoder_ffn_dim;
const eosId = cfg.eos_token_id;
const unkId = vocab["<unk>"] ?? 1;
const padId = cfg.pad_token_id;
const decStartId = cfg.decoder_start_token_id;
const scaleEmb = cfg.scale_embedding !== false;
const isSwish = (cfg.activation_function ?? "swish").toLowerCase() === "swish";
const flags = (scaleEmb ? 1 : 0) | (isSwish ? 2 : 0);

// Parse source SentencePiece Unigram pieces and map to vocab.json IDs
const rawSrcPieces = parseSentencePieceProto(srcSpmBytes);
const srcEntries: Array<{ piece: string; score: number; id: number }> = [];
for (const sp of rawSrcPieces) {
  if (sp.type !== 1 || !sp.piece) continue;
  const id = vocab[sp.piece];
  if (id !== undefined && id >= 0 && id < vocabSize) {
    srcEntries.push({ piece: sp.piece, score: sp.score, id });
  }
}

// Target ID -> piece table from vocab.json
const idToPiece = new Array<string>(vocabSize).fill("");
for (const [piece, id] of Object.entries(vocab)) {
  if (id >= 0 && id < vocabSize) {
    idToPiece[id] = piece;
  }
}

console.log(
  `Converting OPUS-MT EN->ZH: vocab=${vocabSize} d=${dModel} L=${encLayers}+${decLayers} H=${numHeads} ffn=${ffnDim} srcPieces=${srcEntries.length} flags=0x${flags.toString(16)}`,
);

// Header (44 bytes)
writer
  .writeMagic("OMT1")
  .writeU16(1) // version
  .writeU16(3) // Q4Group64
  .writeU32(vocabSize)
  .writeU16(maxPos)
  .writeU16(dModel)
  .writeU16(encLayers)
  .writeU16(decLayers)
  .writeU16(numHeads)
  .writeU16(ffnDim)
  .writeU32(eosId)
  .writeU32(unkId)
  .writeU32(padId)
  .writeU32(decStartId)
  .writeU16(flags)
  .writeU16(0) // reserved
  .writeF32(1e-5); // LayerNorm eps

// Tokenizer section: source Unigram pieces + target vocab pieces
writer.writeU32(srcEntries.length);
for (const e of srcEntries) {
  writer.writeStringU16(e.piece).writeF32(e.score).writeU32(e.id);
}
writer.writeU32(vocabSize);
for (let id = 0; id < vocabSize; id++) {
  writer.writeStringU16(idToPiece[id] ?? "");
}

// Shared embeddings + sinusoidal position table + final_logits_bias
writer.writeGroupQ4(getTensorF32("model.shared.weight"), vocabSize, dModel, 64);
writer.writeF16Array(getTensorF32("model.encoder.embed_positions.weight"));
writer.writeF16Array(getTensorF32("final_logits_bias"));

// 6 Encoder layers
for (let l = 0; l < encLayers; l++) {
  const p = `model.encoder.layers.${l}`;
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.q_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.q_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.k_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.k_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.v_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.v_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.out_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.out_proj.bias`));
  writer.writeF32Array(getTensorF32(`${p}.self_attn_layer_norm.weight`));
  writer.writeF32Array(getTensorF32(`${p}.self_attn_layer_norm.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.fc1.weight`), ffnDim, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.fc1.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.fc2.weight`), dModel, ffnDim, 64);
  writer.writeF32Array(getTensorF32(`${p}.fc2.bias`));
  writer.writeF32Array(getTensorF32(`${p}.final_layer_norm.weight`));
  writer.writeF32Array(getTensorF32(`${p}.final_layer_norm.bias`));
}

// 6 Decoder layers
for (let l = 0; l < decLayers; l++) {
  const p = `model.decoder.layers.${l}`;
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.q_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.q_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.k_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.k_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.v_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.v_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.self_attn.out_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.self_attn.out_proj.bias`));
  writer.writeF32Array(getTensorF32(`${p}.self_attn_layer_norm.weight`));
  writer.writeF32Array(getTensorF32(`${p}.self_attn_layer_norm.bias`));

  writer.writeGroupQ4(getTensorF32(`${p}.encoder_attn.q_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.encoder_attn.q_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.encoder_attn.k_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.encoder_attn.k_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.encoder_attn.v_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.encoder_attn.v_proj.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.encoder_attn.out_proj.weight`), dModel, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.encoder_attn.out_proj.bias`));
  writer.writeF32Array(getTensorF32(`${p}.encoder_attn_layer_norm.weight`));
  writer.writeF32Array(getTensorF32(`${p}.encoder_attn_layer_norm.bias`));

  writer.writeGroupQ4(getTensorF32(`${p}.fc1.weight`), ffnDim, dModel, 64);
  writer.writeF32Array(getTensorF32(`${p}.fc1.bias`));
  writer.writeGroupQ4(getTensorF32(`${p}.fc2.weight`), dModel, ffnDim, 64);
  writer.writeF32Array(getTensorF32(`${p}.fc2.bias`));
  writer.writeF32Array(getTensorF32(`${p}.final_layer_norm.weight`));
  writer.writeF32Array(getTensorF32(`${p}.final_layer_norm.bias`));
}

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath}: ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB)`,
);
