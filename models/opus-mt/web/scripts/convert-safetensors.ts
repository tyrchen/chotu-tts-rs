#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + SentencePiece (`source.spm`) + `vocab.json` ->
 * `.omt` (`OMT1` v1 Q4Group64) compact binary converter for `Helsinki-NLP/opus-mt-en-zh`
 * (Apache-2.0, 6+6 MarianMT encoder-decoder, 512d, 8 heads, 2048 Swish FFN, 65001 vocab).
 *
 * Usage:
 *   bun models/opus-mt/web/scripts/convert-safetensors.ts <model.safetensors> <config.json> <source.spm> <vocab.json> <out.omt>
 */

const [stPath, cfgPath, srcSpmPath, vocabPath, outPath] = process.argv.slice(2);
if (!stPath || !cfgPath || !srcSpmPath || !vocabPath || !outPath) {
  console.error(
    "Usage: bun convert-safetensors.ts <model.safetensors> <config.json> <source.spm> <vocab.json> <out.omt>",
  );
  process.exit(1);
}

interface SafetensorMeta {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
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
const raw = new Uint8Array(await Bun.file(stPath).arrayBuffer());

const hlen = Number(new DataView(raw.buffer, raw.byteOffset, 8).getBigUint64(0, true));
const hdr = JSON.parse(new TextDecoder().decode(raw.subarray(8, 8 + hlen))) as Record<
  string,
  SafetensorMeta
>;
const dataBase = 8 + hlen;

const convBuf = new ArrayBuffer(4);
const convU32 = new Uint32Array(convBuf);
const convF32 = new Float32Array(convBuf);

function getTensorF32(name: string): Float32Array {
  const meta = hdr[name];
  if (!meta) throw new Error(`Missing tensor: ${name}`);
  const [s, e] = meta.data_offsets;
  const bytes = raw.subarray(dataBase + s, dataBase + e);
  if (meta.dtype === "F32") {
    const copy = new Uint8Array(e - s);
    copy.set(bytes);
    return new Float32Array(copy.buffer);
  }
  if (meta.dtype === "BF16") {
    const n = (e - s) >>> 1;
    const out = new Float32Array(n);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < n; i++) {
      convU32[0] = dv.getUint16(i * 2, true) << 16;
      out[i] = convF32[0]!;
    }
    return out;
  }
  throw new Error(`Unsupported dtype ${meta.dtype} for ${name}`);
}

function f32ToF16(val: number): number {
  convF32[0] = val;
  const u32 = convU32[0]!;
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

/**
 * Parses SentencePiece ModelProto wire format (repeated field 1: SentencePiece { 1: piece, 2: score, 3: type }).
 */
function parseSentencePieceProto(
  buf: Uint8Array,
): Array<{ piece: string; score: number; type: number }> {
  const dec = new TextDecoder();
  let off = 0;
  const pieces: Array<{ piece: string; score: number; type: number }> = [];

  const readVarint = (b: Uint8Array, state: { o: number }): number => {
    let v = 0n;
    let sh = 0n;
    while (state.o < b.length) {
      const byte = b[state.o++]!;
      v |= BigInt(byte & 0x7f) << sh;
      if ((byte & 0x80) === 0) break;
      sh += 7n;
    }
    return Number(v);
  };

  const st = { o: 0 };
  while (st.o < buf.length) {
    const tag = readVarint(buf, st);
    const field = tag >>> 3;
    const wire = tag & 7;
    if (wire === 2) {
      const len = readVarint(buf, st);
      const sub = buf.subarray(st.o, st.o + len);
      st.o += len;
      if (field === 1) {
        const sst = { o: 0 };
        let piece = "";
        let score = 0.0;
        let type = 1;
        while (sst.o < sub.length) {
          const stag = readVarint(sub, sst);
          const sf = stag >>> 3;
          const sw = stag & 7;
          if (sf === 1 && sw === 2) {
            const slen = readVarint(sub, sst);
            piece = dec.decode(sub.subarray(sst.o, sst.o + slen));
            sst.o += slen;
          } else if (sf === 2 && sw === 5) {
            score = new DataView(sub.buffer, sub.byteOffset + sst.o, 4).getFloat32(0, true);
            sst.o += 4;
          } else if (sf === 3 && sw === 0) {
            type = readVarint(sub, sst);
          } else if (sw === 0) {
            readVarint(sub, sst);
          } else if (sw === 2) {
            sst.o += readVarint(sub, sst);
          } else if (sw === 5) {
            sst.o += 4;
          } else if (sw === 1) {
            sst.o += 8;
          }
        }
        pieces.push({ piece, score, type });
      }
    } else if (wire === 0) {
      readVarint(buf, st);
    } else if (wire === 5) {
      st.o += 4;
    } else if (wire === 1) {
      st.o += 8;
    }
    off = st.o;
  }
  void off;
  return pieces;
}

const chunks: Uint8Array[] = [];
const enc = new TextEncoder();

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
function pushF32Scalar(v: number) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setFloat32(0, v, true);
  chunks.push(b);
}
function pushF32(arr: Float32Array) {
  const b = new Uint8Array(arr.length * 4);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < arr.length; i++) dv.setFloat32(i * 4, arr[i]!, true);
  chunks.push(b);
}
function pushF16(arr: Float32Array) {
  const b = new Uint8Array(arr.length * 2);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, f32ToF16(arr[i]!), true);
  chunks.push(b);
}

function pushQ4Group64(arr: Float32Array, rows: number, cols: number) {
  if (arr.length !== rows * cols) {
    throw new Error(`Q4 shape mismatch: got ${arr.length}, expected ${rows}x${cols}`);
  }
  const G = 64;
  const groupsPerRow = Math.ceil(cols / G);
  const scales = new Uint8Array(rows * groupsPerRow * 2);
  const sdv = new DataView(scales.buffer);
  const packed = new Uint8Array(rows * (cols / 2));

  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    const pOff = r * (cols / 2);
    for (let g = 0; g < groupsPerRow; g++) {
      const k0 = g * G;
      const k1 = Math.min(k0 + G, cols);
      let maxAbs = 0;
      for (let k = k0; k < k1; k++) {
        const a = Math.abs(arr[off + k]!);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs > 1e-8 ? maxAbs / 7.0 : 1.0 / 7.0;
      sdv.setUint16((r * groupsPerRow + g) * 2, f32ToF16(scale), true);
      const inv = maxAbs > 1e-8 ? 7.0 / maxAbs : 0.0;
      for (let k = k0; k < k1; k += 2) {
        const q0 = Math.max(-7, Math.min(7, Math.round(arr[off + k]! * inv))) + 8;
        const q1 = Math.max(-7, Math.min(7, Math.round(arr[off + k + 1]! * inv))) + 8;
        packed[pOff + (k >> 1)] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
      }
    }
  }
  chunks.push(scales);
  chunks.push(packed);
}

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
chunks.push(enc.encode("OMT1"));
pushU16(1); // version
pushU16(3); // Q4Group64
pushU32(vocabSize);
pushU16(maxPos);
pushU16(dModel);
pushU16(encLayers);
pushU16(decLayers);
pushU16(numHeads);
pushU16(ffnDim);
pushU32(eosId);
pushU32(unkId);
pushU32(padId);
pushU32(decStartId);
pushU16(flags);
pushU16(0); // reserved
pushF32Scalar(1e-5); // LayerNorm eps

// Tokenizer section: source Unigram pieces + target vocab pieces
pushU32(srcEntries.length);
for (const e of srcEntries) {
  const b = enc.encode(e.piece);
  pushU16(b.length);
  chunks.push(b);
  pushF32Scalar(e.score);
  pushU32(e.id);
}
pushU32(vocabSize);
for (let id = 0; id < vocabSize; id++) {
  const b = enc.encode(idToPiece[id] ?? "");
  pushU16(b.length);
  chunks.push(b);
}

// Shared embeddings + sinusoidal position table + final_logits_bias
pushQ4Group64(getTensorF32("model.shared.weight"), vocabSize, dModel);
pushF16(getTensorF32("model.encoder.embed_positions.weight"));
pushF16(getTensorF32("final_logits_bias"));

// 6 Encoder layers
for (let l = 0; l < encLayers; l++) {
  const p = `model.encoder.layers.${l}`;
  pushQ4Group64(getTensorF32(`${p}.self_attn.q_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.q_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.self_attn.k_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.k_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.self_attn.v_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.v_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.self_attn.out_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.out_proj.bias`));
  pushF32(getTensorF32(`${p}.self_attn_layer_norm.weight`));
  pushF32(getTensorF32(`${p}.self_attn_layer_norm.bias`));
  pushQ4Group64(getTensorF32(`${p}.fc1.weight`), ffnDim, dModel);
  pushF32(getTensorF32(`${p}.fc1.bias`));
  pushQ4Group64(getTensorF32(`${p}.fc2.weight`), dModel, ffnDim);
  pushF32(getTensorF32(`${p}.fc2.bias`));
  pushF32(getTensorF32(`${p}.final_layer_norm.weight`));
  pushF32(getTensorF32(`${p}.final_layer_norm.bias`));
}

// 6 Decoder layers
for (let l = 0; l < decLayers; l++) {
  const p = `model.decoder.layers.${l}`;
  pushQ4Group64(getTensorF32(`${p}.self_attn.q_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.q_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.self_attn.k_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.k_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.self_attn.v_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.v_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.self_attn.out_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.self_attn.out_proj.bias`));
  pushF32(getTensorF32(`${p}.self_attn_layer_norm.weight`));
  pushF32(getTensorF32(`${p}.self_attn_layer_norm.bias`));

  pushQ4Group64(getTensorF32(`${p}.encoder_attn.q_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.encoder_attn.q_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.encoder_attn.k_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.encoder_attn.k_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.encoder_attn.v_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.encoder_attn.v_proj.bias`));
  pushQ4Group64(getTensorF32(`${p}.encoder_attn.out_proj.weight`), dModel, dModel);
  pushF32(getTensorF32(`${p}.encoder_attn.out_proj.bias`));
  pushF32(getTensorF32(`${p}.encoder_attn_layer_norm.weight`));
  pushF32(getTensorF32(`${p}.encoder_attn_layer_norm.bias`));

  pushQ4Group64(getTensorF32(`${p}.fc1.weight`), ffnDim, dModel);
  pushF32(getTensorF32(`${p}.fc1.bias`));
  pushQ4Group64(getTensorF32(`${p}.fc2.weight`), dModel, ffnDim);
  pushF32(getTensorF32(`${p}.fc2.bias`));
  pushF32(getTensorF32(`${p}.final_layer_norm.weight`));
  pushF32(getTensorF32(`${p}.final_layer_norm.bias`));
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
  `Wrote ${outPath}: ${totalBytes} bytes (${(totalBytes / 1048576).toFixed(2)} MiB)`,
);
