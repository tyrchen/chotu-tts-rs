#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors + tokenizer.json -> `.sllm` (`SLLM` v1 Q4Group64)
 * compact binary converter for `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0,
 * 30-layer Llama GQA causal LM, 576d, 9Q/3KV heads, 1536 SwiGLU FFN, 49152 ByteBPE).
 *
 * Usage:
 *   bun models/smollm2/web/scripts/convert-safetensors.ts <model.safetensors> <config.json> <tokenizer.json> <out.sllm>
 */

const [stPath, cfgPath, tokPath, outPath] = process.argv.slice(2);
if (!stPath || !cfgPath || !tokPath || !outPath) {
  console.error(
    "Usage: bun convert-safetensors.ts <model.safetensors> <config.json> <tokenizer.json> <out.sllm>",
  );
  process.exit(1);
}

interface SafetensorMeta {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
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
  if (meta.dtype === "F16") {
    const n = (e - s) >>> 1;
    const out = new Float32Array(n);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < n; i++) {
      out[i] = f16ToF32(dv.getUint16(i * 2, true));
    }
    return out;
  }
  throw new Error(`Unsupported dtype ${meta.dtype} for ${name}`);
}

function f16ToF32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) {
    if (mant === 0) {
      convU32[0] = sign;
      return convF32[0]!;
    }
    let m = mant;
    let e = -14;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    m &= 0x03ff;
    convU32[0] = sign | ((e + 127) << 23) | (m << 13);
    return convF32[0]!;
  }
  if (exp === 31) {
    convU32[0] = sign | 0x7f800000 | (mant << 13);
    return convF32[0]!;
  }
  convU32[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  return convF32[0]!;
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
chunks.push(enc.encode("SLLM"));
pushU16(1); // format version
pushU16(3); // Q4Group64
pushU32(vocabSize);
pushU16(cfg.max_position_embeddings);
pushU16(hidden);
pushU16(numLayers);
pushU16(numHeads);
pushU16(numKvHeads);
pushU16(inter);
pushU32(bosId);
pushU32(eosId);
pushU32(eotId);
pushF32Scalar(cfg.rope_theta);
pushF32Scalar(cfg.rms_norm_eps);

// Embedded ByteBpeTokenizer table
pushU32(vocabSize);
for (let id = 0; id < vocabSize; id++) {
  const bytes = enc.encode(idToPiece[id] ?? "");
  pushU16(bytes.length);
  chunks.push(bytes);
}
pushU32(merges.length);
const mergeBuf = new Uint8Array(merges.length * 12);
const mdv = new DataView(mergeBuf.buffer);
for (let i = 0; i < merges.length; i++) {
  const [a, b, c] = merges[i]!;
  mdv.setUint32(i * 12, a, true);
  mdv.setUint32(i * 12 + 4, b, true);
  mdv.setUint32(i * 12 + 8, c, true);
}
chunks.push(mergeBuf);

// Tied token embeddings / lm_head
pushQ4Group64(getTensorF32("model.embed_tokens.weight"), vocabSize, hidden);

// 30 Llama transformer layers
for (let l = 0; l < numLayers; l++) {
  const p = `model.layers.${l}`;
  pushF32(getTensorF32(`${p}.input_layernorm.weight`));
  pushQ4Group64(getTensorF32(`${p}.self_attn.q_proj.weight`), hidden, hidden);
  pushQ4Group64(getTensorF32(`${p}.self_attn.k_proj.weight`), kvDim, hidden);
  pushQ4Group64(getTensorF32(`${p}.self_attn.v_proj.weight`), kvDim, hidden);
  pushQ4Group64(getTensorF32(`${p}.self_attn.o_proj.weight`), hidden, hidden);
  pushF32(getTensorF32(`${p}.post_attention_layernorm.weight`));
  pushQ4Group64(getTensorF32(`${p}.mlp.gate_proj.weight`), inter, hidden);
  pushQ4Group64(getTensorF32(`${p}.mlp.up_proj.weight`), inter, hidden);
  pushQ4Group64(getTensorF32(`${p}.mlp.down_proj.weight`), hidden, inter);
}

// Final RMSNorm
pushF32(getTensorF32("model.norm.weight"));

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
