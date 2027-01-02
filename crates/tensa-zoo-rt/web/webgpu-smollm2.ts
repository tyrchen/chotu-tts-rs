/**
 * Zero-dependency WebGPU Compute 30-layer Llama GQA causal LLM engine for
 * `HuggingFaceTB/SmolLM2-135M-Instruct` (`SLLM` v1) built cleanly on
 * {@link WebGpuRunner} and {@link WebGpuQ4Linear}.
 *
 * Parses the exact `SLLM` v1 checkpoint (`models/smollm2/core/src/engine.rs`), uploads
 * Group-64 Q4 weights + tied `embed_tokens`/`lm_head` once to persistent GPU storage
 * buffers, maintains a persistent GPU KV-cache (`[num_layers, max_seq, kv_dim]`), and
 * runs each autoregressive decode step across all 30 layers + final RMSNorm + tied
 * `lm_head` in a **single GPU command-buffer submission** with zero per-token buffer
 * allocations or intermediate CPU readbacks.
 */

import { f16BitsToF32 } from "./pack-utils";
import {
  WGSL_RMSNORM_F32,
  WGSL_SWIGLU_F32,
  WebGpuQ4Linear,
} from "./webgpu-q4";
import {
  GPU_COPY_DST,
  GPU_COPY_SRC,
  WebGpuRunner,
  acquireWebGpuDevice,
  type WebGpuBufferLike,
  type WebGpuComputePipelineLike,
  type WebGpuDeviceLike,
} from "./webgpu-runner";

const SLLM_MAGIC = [0x53, 0x4c, 0x4c, 0x4d] as const; // "SLLM"
const SLLM_VERSION = 1;
const SLLM_PRECISION_Q4_GROUP64 = 3;
const SLLM_Q4_GROUP_SIZE = 64;
const DEFAULT_MAX_SEQ_CAP = 2048;
const MAX_KV_BUFFER_BYTES = 120 * 1024 * 1024; // Safe headroom under WebGPU 128 MiB storage limit

/** Default ChatML system prompt matching `HuggingFaceTB/SmolLM2-135M-Instruct`. */
export const DEFAULT_SMOLLM2_SYSTEM_PROMPT =
  "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

// ---------------------------------------------------------------------------
// 1. Minimal SmolLM2 Decode & Prefill WGSL Compute Shaders
// ---------------------------------------------------------------------------

/**
 * Dequantizes Group-64 signed Q4 embedding rows directly from the tied `embed_tokens`
 * GPU storage buffers (`packed` u32 words + `scales` f32) for `seq_len` token IDs.
 */
export const WGSL_Q4_EMBED_LOOKUP_F32 = /* wgsl */ `
struct Q4EmbedParams {
  seq_len: u32,
  hidden: u32,
  words_per_row: u32,
  groups_per_row: u32,
  group_size: u32,
  vocab_size: u32,
  id_offset: u32,
  _p0: u32,
};
@group(0) @binding(0) var<uniform> p: Q4EmbedParams;
@group(0) @binding(1) var<storage, read> token_ids: array<u32>;
@group(0) @binding(2) var<storage, read> packed: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let t = gid.y;
  if (c >= p.hidden || t >= p.seq_len) { return; }
  let tok_id = min(token_ids[p.id_offset + t], p.vocab_size - 1u);
  let wi = c / 8u;
  let shift = (c % 8u) * 4u;
  let word = packed[tok_id * p.words_per_row + wi];
  let nib = (word >> shift) & 0xfu;
  let sc = scales[tok_id * p.groups_per_row + (c / p.group_size)];
  dst_buf[t * p.hidden + c] = f32(i32(nib) - 8) * sc;
}
`;

/**
 * Applies half-split Llama RoPE to `q_buf` in-place and `k_src` on-the-fly at sequence
 * positions `pos_base + t`, writing rotated K and raw V directly into persistent GPU
 * KV-cache buffers `[num_layers, max_seq, kv_dim]`.
 */
export const WGSL_ROPE_KV_WRITE_F32 = /* wgsl */ `
struct RopeKvParams {
  seq_len: u32,
  layer_idx: u32,
  max_seq: u32,
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  use_step_state: u32,
  static_pos_offset: u32,
  rope_theta: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<uniform> p: RopeKvParams;
@group(0) @binding(1) var<storage, read> step_state: array<u32>;
@group(0) @binding(2) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read> k_src: array<f32>;
@group(0) @binding(4) var<storage, read> v_src: array<f32>;
@group(0) @binding(5) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half = p.head_dim / 2u;
  let idx = gid.x;
  let t = gid.y;
  if (idx >= p.num_heads * half || t >= p.seq_len) { return; }

  let head = idx / half;
  let dim_i = idx % half;
  let pos_base = select(p.static_pos_offset, step_state[1], p.use_step_state != 0u);
  let pos = min(pos_base + t, p.max_seq - 1u);

  let inv_freq = 1.0 / pow(p.rope_theta, f32(2u * dim_i) / f32(p.head_dim));
  let angle = f32(pos) * inv_freq;
  let cos_v = cos(angle);
  let sin_v = sin(angle);

  let q_off = t * (p.num_heads * p.head_dim) + head * p.head_dim;
  let q0 = q_buf[q_off + dim_i];
  let q1 = q_buf[q_off + half + dim_i];
  q_buf[q_off + dim_i] = fma(q0, cos_v, -q1 * sin_v);
  q_buf[q_off + half + dim_i] = fma(q1, cos_v, q0 * sin_v);

  if (head < p.num_kv_heads) {
    let kv_dim = p.num_kv_heads * p.head_dim;
    let kv_src_off = t * kv_dim + head * p.head_dim;
    let kv_dst_off = (p.layer_idx * p.max_seq + pos) * kv_dim + head * p.head_dim;
    let k0 = k_src[kv_src_off + dim_i];
    let k1 = k_src[kv_src_off + half + dim_i];
    k_cache[kv_dst_off + dim_i] = fma(k0, cos_v, -k1 * sin_v);
    k_cache[kv_dst_off + half + dim_i] = fma(k1, cos_v, k0 * sin_v);
    v_cache[kv_dst_off + dim_i] = v_src[kv_src_off + dim_i];
    v_cache[kv_dst_off + half + dim_i] = v_src[kv_src_off + half + dim_i];
  }
}
`;

/**
 * Causal Grouped-Query Attention (GQA) decode & prefill reading directly from persistent
 * GPU KV-cache `[num_layers, max_seq, kv_dim]` with FlashAttention-style online softmax
 * (zero intermediate score matrix). Supports `head_dim <= 256` (SmolLM2: 9 Q / 3 KV, hd=64).
 */
export const WGSL_GQA_DECODE_F32 = /* wgsl */ `
struct GqaDecodeParams {
  q_len: u32,
  layer_idx: u32,
  max_seq: u32,
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  use_step_state: u32,
  static_pos_offset: u32,
  static_kv_len: u32,
  scale: f32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> p: GqaDecodeParams;
@group(0) @binding(1) var<storage, read> step_state: array<u32>;
@group(0) @binding(2) var<storage, read> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read> v_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst_buf: array<f32>;

var<workgroup> q_sh: array<f32, 256>;
var<workgroup> acc_sh: array<f32, 256>;
var<workgroup> dot_sh: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let q_pos = wid.x;
  let head = wid.y;
  if (q_pos >= p.q_len || head >= p.num_heads) { return; }

  let tid = lid.x;
  let hd = p.head_dim;
  let q_stride = p.num_heads * hd;
  let kv_stride = p.num_kv_heads * hd;
  let kv_head = (head * p.num_kv_heads) / p.num_heads;
  let q_base = q_pos * q_stride + head * hd;

  for (var d: u32 = tid; d < hd; d += 64u) {
    q_sh[d] = q_buf[q_base + d];
    acc_sh[d] = 0.0;
  }
  workgroupBarrier();

  let pos_off = select(p.static_pos_offset, step_state[1], p.use_step_state != 0u);
  let total_kv = select(p.static_kv_len, step_state[2], p.use_step_state != 0u);
  let max_kv = min(total_kv, min(p.max_seq, q_pos + pos_off + 1u));
  let layer_kv_base = p.layer_idx * p.max_seq * kv_stride;

  var m_val: f32 = -1e30;
  var l_val: f32 = 0.0;

  for (var kv_pos: u32 = 0u; kv_pos < max_kv; kv_pos++) {
    let kv_base = layer_kv_base + kv_pos * kv_stride + kv_head * hd;
    var partial: f32 = 0.0;
    for (var d: u32 = tid; d < hd; d += 64u) {
      partial = fma(q_sh[d], k_cache[kv_base + d], partial);
    }
    dot_sh[tid] = partial;
    workgroupBarrier();
    for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
      if (tid < stride) { dot_sh[tid] += dot_sh[tid + stride]; }
      workgroupBarrier();
    }

    let score = dot_sh[0] * p.scale;
    let new_m = max(m_val, score);
    let alpha = exp(m_val - new_m);
    let beta = exp(score - new_m);
    l_val = l_val * alpha + beta;
    m_val = new_m;

    for (var d: u32 = tid; d < hd; d += 64u) {
      acc_sh[d] = fma(beta, v_cache[kv_base + d], acc_sh[d] * alpha);
    }
    workgroupBarrier();
  }

  let inv_l = select(0.0, 1.0 / l_val, l_val > 0.0);
  for (var d: u32 = tid; d < hd; d += 64u) {
    dst_buf[q_base + d] = acc_sh[d] * inv_l;
  }
}
`;

/** In-place elementwise residual addition: `dst_buf[i] += src_buf[i]`. */
export const WGSL_ADD_INPLACE_F32 = /* wgsl */ `
struct AddInplaceParams { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: AddInplaceParams;
@group(0) @binding(1) var<storage, read> src_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.len) { return; }
  dst_buf[i] = dst_buf[i] + src_buf[i];
}
`;

export const WEBGPU_SMOLLM2_WGSL_SHADERS = {
  q4EmbedLookupF32: WGSL_Q4_EMBED_LOOKUP_F32,
  ropeKvWriteF32: WGSL_ROPE_KV_WRITE_F32,
  gqaDecodeF32: WGSL_GQA_DECODE_F32,
  addInplaceF32: WGSL_ADD_INPLACE_F32,
} as const;

// ---------------------------------------------------------------------------
// 2. Pure-TS Byte-Level BPE Tokenizer (100% Bit-Exact with Rust ByteBpeTokenizer)
// ---------------------------------------------------------------------------

const UNICODE_LETTER_RE = /^\p{L}$/u;
const UNICODE_WS_RE = /^\s$/u;

function isAsciiDigitCode(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function buildGpt2ByteMaps(): {
  byteToChar: string[];
  cpToByte: Map<number, number>;
} {
  const isDirect = new Uint8Array(256);
  for (let b = 0x21; b <= 0x7e; b++) isDirect[b] = 1;
  for (let b = 0xa1; b <= 0xac; b++) isDirect[b] = 1;
  for (let b = 0xae; b <= 0xff; b++) isDirect[b] = 1;

  const byteToChar: string[] = new Array(256);
  const cpToByte = new Map<number, number>();
  let nextCp = 256;
  for (let b = 0; b < 256; b++) {
    const cp = isDirect[b] ? b : nextCp++;
    byteToChar[b] = String.fromCodePoint(cp);
    cpToByte.set(cp, b);
  }
  return { byteToChar, cpToByte };
}

function gpt2Pretokenize(text: string): string[] {
  const chars = Array.from(text);
  const n = chars.length;
  const out: string[] = [];
  let i = 0;

  while (i < n) {
    const start = i;
    const first = chars[i]!;
    if (first === " ") {
      if (i + 1 < n) {
        const second = chars[i + 1]!;
        const secCode = second.codePointAt(0)!;
        if (UNICODE_LETTER_RE.test(second)) {
          i += 2;
          while (i < n && UNICODE_LETTER_RE.test(chars[i]!)) i++;
          out.push(chars.slice(start, i).join(""));
          continue;
        }
        if (isAsciiDigitCode(secCode)) {
          i += 2;
          let count = 1;
          while (i < n && count < 3 && isAsciiDigitCode(chars[i]!.codePointAt(0)!)) {
            i++;
            count++;
          }
          out.push(chars.slice(start, i).join(""));
          continue;
        }
        if (!UNICODE_WS_RE.test(second)) {
          i += 2;
          out.push(chars.slice(start, i).join(""));
          continue;
        }
      }
      i += 1;
      out.push(" ");
    } else if (UNICODE_LETTER_RE.test(first)) {
      i += 1;
      while (i < n && UNICODE_LETTER_RE.test(chars[i]!)) i++;
      out.push(chars.slice(start, i).join(""));
    } else if (isAsciiDigitCode(first.codePointAt(0)!)) {
      i += 1;
      let count = 1;
      while (i < n && count < 3 && isAsciiDigitCode(chars[i]!.codePointAt(0)!)) {
        i++;
        count++;
      }
      out.push(chars.slice(start, i).join(""));
    } else {
      i += 1;
      out.push(first);
    }
  }
  return out;
}

/**
 * Pure-TypeScript byte-level BPE tokenizer mirroring `tensa_zoo_rt::tokenizer::ByteBpeTokenizer`
 * and `SmolLm2Engine::encode` / `decode` bit-for-bit.
 */
export class SllmByteBpeTokenizer {
  private readonly idToPiece: string[];
  private readonly pieceToId: Map<string, number>;
  private readonly merges: Map<number, number>; // key = a * 65536 + b (or BigInt fallback), val = rank
  private readonly mergeResult: Map<number, number>;
  private readonly byteToChar: string[];
  private readonly cpToByte: Map<number, number>;
  private readonly utf8Enc = new TextEncoder();
  private readonly utf8Dec = new TextDecoder("utf-8", { fatal: false });
  private readonly bosId: number;
  private readonly eosId: number;
  private readonly eotId: number;
  private readonly maxPos: number;

  constructor(
    idToPiece: string[],
    mergesRaw: Uint32Array,
    bosId: number,
    eosId: number,
    eotId: number,
    maxPos: number,
  ) {
    this.idToPiece = idToPiece;
    this.pieceToId = new Map<string, number>();
    for (let i = 0; i < idToPiece.length; i++) {
      this.pieceToId.set(idToPiece[i]!, i);
    }
    this.merges = new Map<number, number>();
    this.mergeResult = new Map<number, number>();
    const mergeCount = Math.floor(mergesRaw.length / 3);
    for (let rank = 0; rank < mergeCount; rank++) {
      const a = mergesRaw[rank * 3]!;
      const b = mergesRaw[rank * 3 + 1]!;
      const merged = mergesRaw[rank * 3 + 2]!;
      const key = a * 0x100000 + b;
      this.merges.set(key, rank);
      this.mergeResult.set(key, merged);
    }
    const { byteToChar, cpToByte } = buildGpt2ByteMaps();
    this.byteToChar = byteToChar;
    this.cpToByte = cpToByte;
    this.bosId = bosId;
    this.eosId = eosId;
    this.eotId = eotId;
    this.maxPos = maxPos;
  }

  /** Number of entries in the BPE vocabulary. */
  get vocabSize(): number {
    return this.idToPiece.length;
  }

  private encodeBpeSegment(text: string, maxLen: number): number[] {
    if (text.length === 0 || maxLen <= 0) return [];
    const out: number[] = [];
    for (const chunk of gpt2Pretokenize(text)) {
      if (out.length >= maxLen) break;
      const rawBytes = this.utf8Enc.encode(chunk);
      const syms: number[] = [];
      for (let i = 0; i < rawBytes.length; i++) {
        const mapped = this.byteToChar[rawBytes[i]!]!;
        const id = this.pieceToId.get(mapped);
        if (id !== undefined) syms.push(id);
      }
      while (syms.length >= 2) {
        let bestRank = 0x7fffffff;
        let bestA = 0;
        let bestB = 0;
        let bestMerged = 0;
        for (let i = 0; i + 1 < syms.length; i++) {
          const a = syms[i]!;
          const b = syms[i + 1]!;
          const key = a * 0x100000 + b;
          const rank = this.merges.get(key);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestA = a;
            bestB = b;
            bestMerged = this.mergeResult.get(key)!;
          }
        }
        if (bestRank === 0x7fffffff) break;
        let write = 0;
        let i = 0;
        while (i < syms.length) {
          if (i + 1 < syms.length && syms[i] === bestA && syms[i + 1] === bestB) {
            syms[write++] = bestMerged;
            i += 2;
          } else {
            syms[write++] = syms[i++]!;
          }
        }
        syms.length = write;
      }
      const take = Math.min(maxLen - out.length, syms.length);
      for (let i = 0; i < take; i++) out.push(syms[i]!);
    }
    return out;
  }

  private encodeRegularInto(text: string, out: number[]): void {
    let start = 0;
    let i = 0;
    while (i < text.length && out.length < this.maxPos) {
      const code = text.charCodeAt(i);
      if (isAsciiDigitCode(code)) {
        if (i > start) {
          const rem = this.maxPos - out.length;
          const seg = this.encodeBpeSegment(text.slice(start, i), rem);
          for (let j = 0; j < seg.length; j++) out.push(seg[j]!);
        }
        if (out.length < this.maxPos) {
          const digitId = this.pieceToId.get(text[i]!);
          if (digitId !== undefined) out.push(digitId);
        }
        i += 1;
        start = i;
      } else {
        i += 1;
      }
    }
    if (start < text.length && out.length < this.maxPos) {
      const rem = this.maxPos - out.length;
      const seg = this.encodeBpeSegment(text.slice(start), rem);
      for (let j = 0; j < seg.length; j++) out.push(seg[j]!);
    }
  }

  /** Encodes UTF-8 `text` into SmolLM2 token IDs respecting ChatML specials and individual digits. */
  encode(text: string): Uint32Array {
    const out: number[] = [];
    const specials: Array<[string, number]> = [
      ["<|im_start|>", this.bosId],
      ["<|im_end|>", this.eosId],
      ["<|endoftext|>", this.eotId],
    ];
    let rest = text;
    while (rest.length > 0 && out.length < this.maxPos) {
      let bestPos = -1;
      let bestLen = 0;
      let bestId = 0;
      for (const [lit, id] of specials) {
        const pos = rest.indexOf(lit);
        if (pos !== -1 && (bestPos === -1 || pos < bestPos)) {
          bestPos = pos;
          bestLen = lit.length;
          bestId = id;
        }
      }
      if (bestPos !== -1) {
        if (bestPos > 0) {
          this.encodeRegularInto(rest.slice(0, bestPos), out);
        }
        if (out.length < this.maxPos) {
          out.push(bestId);
        }
        rest = rest.slice(bestPos + bestLen);
      } else {
        this.encodeRegularInto(rest, out);
        break;
      }
    }
    return Uint32Array.from(out);
  }

  /** Decodes a single token ID into its UTF-8 string piece (omitting ChatML control tokens). */
  decodeToken(id: number): string {
    if (id === this.bosId || id === this.eosId || id === this.eotId) return "";
    return this.decodeIds([id]);
  }

  /** Decodes a sequence of token IDs into UTF-8 text (omitting ChatML control tokens). */
  decodeIds(ids: Uint32Array | readonly number[]): string {
    const bytes: number[] = [];
    for (let idx = 0; idx < ids.length; idx++) {
      const id = ids[idx]!;
      if (id === this.bosId || id === this.eosId || id === this.eotId) continue;
      const piece = this.idToPiece[id];
      if (!piece) continue;
      for (const ch of piece) {
        const cp = ch.codePointAt(0)!;
        const b = this.cpToByte.get(cp);
        if (b !== undefined) {
          bytes.push(b);
        } else {
          const encoded = this.utf8Enc.encode(ch);
          for (let j = 0; j < encoded.length; j++) bytes.push(encoded[j]!);
        }
      }
    }
    return this.utf8Dec.decode(new Uint8Array(bytes));
  }

  /** Builds ChatML token IDs for a system + user message turn. */
  buildChatTurnIds(system: string, user: string): Uint32Array {
    const sys = system.trim().length === 0 ? DEFAULT_SMOLLM2_SYSTEM_PROMPT : system.trim();
    return this.encode(
      `<|im_start|>system\n${sys}<|im_end|>\n<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n`,
    );
  }

  /** Builds ChatML token IDs for a follow-up user turn continuing an active KV-cache. */
  buildChatContinueIds(user: string): Uint32Array {
    return this.encode(
      `<|im_end|>\n<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n`,
    );
  }
}

// ---------------------------------------------------------------------------
// 3. Bit-Exact `SLLM` v1 Binary Checkpoint Parser
// ---------------------------------------------------------------------------

/** Compact Group-64 signed Q4 matrix parsed from `.sllm`. */
export interface ParsedSllmQ4Matrix {
  readonly rows: number;
  readonly cols: number;
  readonly groupSize: number;
  readonly scales: Float32Array;
  readonly packed: Uint8Array;
}

/** One Llama GQA Transformer decoder layer parsed from `.sllm`. */
export interface ParsedSllmLayer {
  readonly inNormW: Float32Array;
  readonly qW: ParsedSllmQ4Matrix;
  readonly kW: ParsedSllmQ4Matrix;
  readonly vW: ParsedSllmQ4Matrix;
  readonly oW: ParsedSllmQ4Matrix;
  readonly postNormW: Float32Array;
  readonly gateW: ParsedSllmQ4Matrix;
  readonly upW: ParsedSllmQ4Matrix;
  readonly downW: ParsedSllmQ4Matrix;
}

/** Fully parsed `SLLM` v1 checkpoint matching `models/smollm2/core/src/engine.rs`. */
export interface ParsedSllmWeights {
  readonly version: number;
  readonly vocabSize: number;
  readonly maxPos: number;
  readonly hidden: number;
  readonly numLayers: number;
  readonly numHeads: number;
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly kvDim: number;
  readonly intermediate: number;
  readonly bosTokenId: number;
  readonly eosTokenId: number;
  readonly eotTokenId: number;
  readonly ropeTheta: number;
  readonly rmsNormEps: number;
  readonly tokenizer: SllmByteBpeTokenizer;
  readonly embedTokens: ParsedSllmQ4Matrix;
  readonly layers: ReadonlyArray<ParsedSllmLayer>;
  readonly finalNormW: Float32Array;
}

/**
 * Parses an `SLLM` v1 `.sllm` compact binary checkpoint (`smollm2_135m_instruct_q4.sllm`)
 * byte-for-byte identically to `models/smollm2/core/src/engine.rs`.
 */
export function parseSllmBinary(bytes: Uint8Array): ParsedSllmWeights {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const utf8Dec = new TextDecoder("utf-8", { fatal: true });
  let pos = 0;

  const check = (n: number) => {
    if (n < 0 || pos + n > bytes.byteLength) {
      throw new Error("sllm: truncated binary");
    }
  };
  const readU16 = (): number => {
    check(2);
    const v = view.getUint16(pos, true);
    pos += 2;
    return v;
  };
  const readU32 = (): number => {
    check(4);
    const v = view.getUint32(pos, true);
    pos += 4;
    return v;
  };
  const readF32 = (): number => {
    check(4);
    const v = view.getFloat32(pos, true);
    pos += 4;
    return v;
  };
  const readF32Vec = (n: number): Float32Array => {
    check(n * 4);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = view.getFloat32(pos, true);
      pos += 4;
    }
    return out;
  };
  const readF16VecAsF32 = (n: number): Float32Array => {
    check(n * 2);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = f16BitsToF32(view.getUint16(pos, true));
      pos += 2;
    }
    return out;
  };
  const takeBytes = (n: number): Uint8Array => {
    check(n);
    const slice = bytes.subarray(pos, pos + n);
    pos += n;
    return slice;
  };

  check(44);
  if (
    bytes[0] !== SLLM_MAGIC[0] ||
    bytes[1] !== SLLM_MAGIC[1] ||
    bytes[2] !== SLLM_MAGIC[2] ||
    bytes[3] !== SLLM_MAGIC[3]
  ) {
    throw new Error("sllm: invalid magic header");
  }
  pos = 4;

  const version = readU16();
  if (version !== SLLM_VERSION) {
    throw new Error(`sllm: unsupported format version ${version}`);
  }
  const precision = readU16();
  if (precision !== SLLM_PRECISION_Q4_GROUP64) {
    throw new Error(`sllm: unsupported weight precision ${precision}`);
  }

  const vocabSize = readU32();
  const maxPos = readU16();
  const hidden = readU16();
  const numLayers = readU16();
  const numHeads = readU16();
  const numKvHeads = readU16();
  const intermediate = readU16();
  const bosTokenId = readU32();
  const eosTokenId = readU32();
  const eotTokenId = readU32();
  const ropeTheta = readF32();
  const rmsNormEps = readF32();

  if (
    vocabSize === 0 ||
    maxPos === 0 ||
    hidden === 0 ||
    numLayers === 0 ||
    numHeads === 0 ||
    numKvHeads === 0 ||
    intermediate === 0 ||
    hidden % numHeads !== 0 ||
    numHeads % numKvHeads !== 0
  ) {
    throw new Error("sllm: invalid model hyperparameters");
  }
  const headDim = hidden / numHeads;
  if ((headDim & 1) !== 0) {
    throw new Error("sllm: head_dim must be even");
  }
  const kvDim = numKvHeads * headDim;

  // Embedded ByteBPE tokenizer
  const bpeVocabLen = readU32();
  const idToPiece: string[] = new Array(bpeVocabLen);
  for (let i = 0; i < bpeVocabLen; i++) {
    const blen = readU16();
    const raw = takeBytes(blen);
    idToPiece[i] = utf8Dec.decode(raw);
  }
  const mergeLen = readU32();
  check(mergeLen * 12);
  const mergesRaw = new Uint32Array(mergeLen * 3);
  for (let i = 0; i < mergeLen * 3; i++) {
    mergesRaw[i] = view.getUint32(pos, true);
    pos += 4;
  }
  const tokenizer = new SllmByteBpeTokenizer(
    idToPiece,
    mergesRaw,
    bosTokenId,
    eosTokenId,
    eotTokenId,
    maxPos,
  );

  const readQ4Matrix = (rows: number, cols: number): ParsedSllmQ4Matrix => {
    if (cols === 0 || (cols & 1) !== 0) {
      throw new Error(`sllm: Q4 cols (${cols}) must be positive even`);
    }
    const groupsPerRow = Math.ceil(cols / SLLM_Q4_GROUP_SIZE);
    const scales = readF16VecAsF32(rows * groupsPerRow);
    const packed = takeBytes(rows * (cols >>> 1));
    return {
      rows,
      cols,
      groupSize: SLLM_Q4_GROUP_SIZE,
      scales,
      packed: new Uint8Array(packed),
    };
  };

  const embedTokens = readQ4Matrix(vocabSize, hidden);
  const layers: ParsedSllmLayer[] = [];
  for (let i = 0; i < numLayers; i++) {
    const inNormW = readF32Vec(hidden);
    const qW = readQ4Matrix(hidden, hidden);
    const kW = readQ4Matrix(kvDim, hidden);
    const vW = readQ4Matrix(kvDim, hidden);
    const oW = readQ4Matrix(hidden, hidden);
    const postNormW = readF32Vec(hidden);
    const gateW = readQ4Matrix(intermediate, hidden);
    const upW = readQ4Matrix(intermediate, hidden);
    const downW = readQ4Matrix(hidden, intermediate);
    layers.push({ inNormW, qW, kW, vW, oW, postNormW, gateW, upW, downW });
  }
  const finalNormW = readF32Vec(hidden);

  if (pos !== bytes.byteLength) {
    throw new Error(`sllm: unexpected trailing bytes (${bytes.byteLength - pos})`);
  }

  return {
    version,
    vocabSize,
    maxPos,
    hidden,
    numLayers,
    numHeads,
    numKvHeads,
    headDim,
    kvDim,
    intermediate,
    bosTokenId,
    eosTokenId,
    eotTokenId,
    ropeTheta,
    rmsNormEps,
    tokenizer,
    embedTokens,
    layers,
    finalNormW,
  };
}

// ---------------------------------------------------------------------------
// 4. Top-K / Top-P Sampling (Matching `tensa-cpu-kernels::sample_top_k_top_p`)
// ---------------------------------------------------------------------------

/**
 * Samples a token ID from `logits` using greedy argmax (`temperature <= 1e-6 || topK === 1`)
 * or Top-K + Top-P nucleus sampling matching `tensa-cpu-kernels`.
 */
export function sampleTopKTopP(
  logits: Float32Array,
  temperature = 0.6,
  topK = 40,
  topP = 0.9,
  u01 = Math.random(),
): number {
  const n = logits.length;
  if (n === 0) return 0;
  if (temperature <= 1e-6 || topK === 1) {
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = logits[i]!;
      if (v > bestVal) {
        bestVal = v;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  const k = topK <= 0 ? n : Math.min(topK, n);
  const invT = 1.0 / temperature;

  // Fast top-k candidate selection without sorting all 49k entries when k << n
  const candIdx = new Int32Array(k);
  const candVal = new Float32Array(k);
  if (k < n) {
    let filled = 0;
    let minPos = 0;
    let minVal = Infinity;
    for (let i = 0; i < n; i++) {
      const v = logits[i]!;
      if (filled < k) {
        candIdx[filled] = i;
        candVal[filled] = v;
        if (v < minVal) {
          minVal = v;
          minPos = filled;
        }
        filled++;
      } else if (v > minVal) {
        candIdx[minPos] = i;
        candVal[minPos] = v;
        minVal = candVal[0]!;
        minPos = 0;
        for (let j = 1; j < k; j++) {
          if (candVal[j]! < minVal) {
            minVal = candVal[j]!;
            minPos = j;
          }
        }
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      candIdx[i] = i;
      candVal[i] = logits[i]!;
    }
  }

  const order = Array.from({ length: k }, (_, i) => i).sort((a, b) => candVal[b]! - candVal[a]!);
  const maxL = candVal[order[0]!]!;
  const probs = new Float32Array(k);
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp((candVal[order[i]!]! - maxL) * invT);
    probs[i] = p;
    sum += p;
  }
  const invSum = 1.0 / Math.max(sum, 1e-30);
  for (let i = 0; i < k; i++) probs[i]! *= invSum;

  const pThresh = Math.max(1e-6, Math.min(1.0, topP));
  let cum = 0;
  let cut = k;
  for (let i = 0; i < k; i++) {
    cum += probs[i]!;
    if (cum >= pThresh) {
      cut = i + 1;
      break;
    }
  }
  let renorm = 0;
  for (let i = 0; i < cut; i++) renorm += probs[i]!;
  const targetMass = Math.max(0, Math.min(0.9999999, u01)) * renorm;
  let acc = 0;
  for (let i = 0; i < cut; i++) {
    acc += probs[i]!;
    if (acc >= targetMass) {
      return candIdx[order[i]!]!;
    }
  }
  return candIdx[order[cut - 1]!]!;
}

// ---------------------------------------------------------------------------
// 5. Full WebGPU SmolLM2-135M Decode & Prefill Engine (Single Submit / Token)
// ---------------------------------------------------------------------------

/** Optional configuration for {@link WebGpuSmolLm2Engine}. */
export interface WebGpuSmolLm2Options {
  /**
   * Maximum sequence length allocated in the persistent GPU KV-cache.
   * Defaults to `min(maxPos, 2048)` (clamped to stay safely within WebGPU's 128 MiB
   * default storage buffer binding limit).
   */
  readonly maxSeqLen?: number;
}

interface StaticDispatch {
  readonly pipeline: WebGpuComputePipelineLike;
  readonly bindGroup: unknown;
  readonly wgX: number;
  readonly wgY: number;
  readonly wgZ: number;
}

interface GpuSmolLayer {
  readonly inNormW: WebGpuBufferLike;
  readonly q: WebGpuQ4Linear;
  readonly k: WebGpuQ4Linear;
  readonly v: WebGpuQ4Linear;
  readonly o: WebGpuQ4Linear;
  readonly postNormW: WebGpuBufferLike;
  readonly gate: WebGpuQ4Linear;
  readonly up: WebGpuQ4Linear;
  readonly down: WebGpuQ4Linear;
}

/**
 * Full WebGPU Compute engine for `SmolLM2-135M-Instruct` (30-layer Llama GQA causal LM
 * with persistent Q4 Group-64 weights, persistent `[num_layers, max_seq, kv_dim]` GPU
 * KV-cache, and single-command-buffer decode execution).
 */
export class WebGpuSmolLm2Engine {
  public readonly vocabSize: number;
  public readonly maxPos: number;
  public readonly maxSeqLen: number;
  public readonly hidden: number;
  public readonly numLayers: number;
  public readonly numHeads: number;
  public readonly numKvHeads: number;
  public readonly headDim: number;
  public readonly kvDim: number;
  public readonly intermediate: number;
  public readonly bosTokenId: number;
  public readonly eosTokenId: number;
  public readonly eotTokenId: number;
  public readonly ropeTheta: number;
  public readonly rmsNormEps: number;
  public readonly attnScale: number;
  public readonly tokenizer: SllmByteBpeTokenizer;

  private readonly runner: WebGpuRunner;
  private readonly pipelines: {
    embedLookup: WebGpuComputePipelineLike;
    rmsNorm: WebGpuComputePipelineLike;
    ropeKvWrite: WebGpuComputePipelineLike;
    gqaDecode: WebGpuComputePipelineLike;
    swiglu: WebGpuComputePipelineLike;
    addInplace: WebGpuComputePipelineLike;
  };

  private readonly lmHead: WebGpuQ4Linear;
  private readonly layers: GpuSmolLayer[];
  private readonly finalNormW: WebGpuBufferLike;
  private readonly q4Linears: WebGpuQ4Linear[] = [];

  // Persistent GPU KV-cache [num_layers, max_seq, kv_dim]
  private readonly kCacheBuf: WebGpuBufferLike;
  private readonly vCacheBuf: WebGpuBufferLike;

  // Persistent single-token decode scratch & readback buffers (zero per-token alloc!)
  private readonly stepStateBuf: WebGpuBufferLike;
  private readonly hBuf: WebGpuBufferLike;
  private readonly xNormBuf: WebGpuBufferLike;
  private readonly qBuf: WebGpuBufferLike;
  private readonly kBuf: WebGpuBufferLike;
  private readonly vBuf: WebGpuBufferLike;
  private readonly ctxBuf: WebGpuBufferLike;
  private readonly projBuf: WebGpuBufferLike;
  private readonly gateBuf: WebGpuBufferLike;
  private readonly upBuf: WebGpuBufferLike;
  private readonly swigluBuf: WebGpuBufferLike;
  private readonly logitsBuf: WebGpuBufferLike;
  private readonly logitsReadbackBuf: WebGpuBufferLike;
  private readonly syncReadbackBuf: WebGpuBufferLike;

  // Pre-recorded static decode dispatch graph (0 createBuffer / 0 createBindGroup per token!)
  private readonly decodePlan: StaticDispatch[] = [];

  private kvLen = 0;
  private pendingToken: number | null = null;

  private constructor(
    device: WebGpuDeviceLike,
    parsed: ParsedSllmWeights,
    ownsDevice: boolean,
    options?: WebGpuSmolLm2Options,
  ) {
    this.runner = new WebGpuRunner(device, ownsDevice);
    this.vocabSize = parsed.vocabSize;
    this.maxPos = parsed.maxPos;
    this.hidden = parsed.hidden;
    this.numLayers = parsed.numLayers;
    this.numHeads = parsed.numHeads;
    this.numKvHeads = parsed.numKvHeads;
    this.headDim = parsed.headDim;
    this.kvDim = parsed.kvDim;
    this.intermediate = parsed.intermediate;
    this.bosTokenId = parsed.bosTokenId;
    this.eosTokenId = parsed.eosTokenId;
    this.eotTokenId = parsed.eotTokenId;
    this.ropeTheta = parsed.ropeTheta;
    this.rmsNormEps = parsed.rmsNormEps;
    this.attnScale = 1.0 / Math.sqrt(parsed.headDim);
    this.tokenizer = parsed.tokenizer;

    const maxSafeSeq = Math.max(
      1,
      Math.floor(MAX_KV_BUFFER_BYTES / (parsed.numLayers * parsed.kvDim * 4)),
    );
    const requestedSeq = options?.maxSeqLen ?? Math.min(parsed.maxPos, DEFAULT_MAX_SEQ_CAP);
    this.maxSeqLen = Math.max(1, Math.min(parsed.maxPos, maxSafeSeq, Math.floor(requestedSeq)));

    this.pipelines = {
      embedLookup: this.runner.createComputePipeline(
        WGSL_Q4_EMBED_LOOKUP_F32,
        "sllm-q4-embed-lookup",
      ),
      rmsNorm: this.runner.createComputePipeline(WGSL_RMSNORM_F32, "sllm-rmsnorm"),
      ropeKvWrite: this.runner.createComputePipeline(WGSL_ROPE_KV_WRITE_F32, "sllm-rope-kv-write"),
      gqaDecode: this.runner.createComputePipeline(WGSL_GQA_DECODE_F32, "sllm-gqa-decode"),
      swiglu: this.runner.createComputePipeline(WGSL_SWIGLU_F32, "sllm-swiglu"),
      addInplace: this.runner.createComputePipeline(WGSL_ADD_INPLACE_F32, "sllm-add-inplace"),
    };

    const upQ4 = (mat: ParsedSllmQ4Matrix, label: string): WebGpuQ4Linear => {
      const q4 = new WebGpuQ4Linear(
        this.runner,
        {
          rows: mat.rows,
          cols: mat.cols,
          packed: mat.packed,
          scales: mat.scales,
          groupSize: mat.groupSize,
          bias: null,
        },
        label,
      );
      this.q4Linears.push(q4);
      return q4;
    };

    // Tied Q4 embed_tokens & lm_head uploaded once to GPU
    this.lmHead = upQ4(parsed.embedTokens, "sllm-embed-lmhead");
    this.layers = parsed.layers.map((l, i) => ({
      inNormW: this.runner.uploadStorageBuffer(l.inNormW, { label: `sllm-l${i}-in-norm` }),
      q: upQ4(l.qW, `sllm-l${i}-q`),
      k: upQ4(l.kW, `sllm-l${i}-k`),
      v: upQ4(l.vW, `sllm-l${i}-v`),
      o: upQ4(l.oW, `sllm-l${i}-o`),
      postNormW: this.runner.uploadStorageBuffer(l.postNormW, { label: `sllm-l${i}-post-norm` }),
      gate: upQ4(l.gateW, `sllm-l${i}-gate`),
      up: upQ4(l.upW, `sllm-l${i}-up`),
      down: upQ4(l.downW, `sllm-l${i}-down`),
    }));
    this.finalNormW = this.runner.uploadStorageBuffer(parsed.finalNormW, {
      label: "sllm-final-norm",
    });

    // Persistent GPU KV-cache [num_layers, max_seq, kv_dim]
    const kvBytes = this.numLayers * this.maxSeqLen * this.kvDim * 4;
    this.kCacheBuf = this.runner.createStorageBuffer(kvBytes, { label: "sllm-k-cache" });
    this.vCacheBuf = this.runner.createStorageBuffer(kvBytes, { label: "sllm-v-cache" });

    // Persistent single-token decode buffers
    this.stepStateBuf = this.runner.createStorageBuffer(16, {
      usage: GPU_COPY_DST,
      label: "sllm-step-state",
    });
    this.hBuf = this.runner.createStorageBuffer(this.hidden * 4, {
      usage: GPU_COPY_SRC | GPU_COPY_DST,
      label: "sllm-h",
    });
    this.xNormBuf = this.runner.createStorageBuffer(this.hidden * 4, { label: "sllm-xnorm" });
    this.qBuf = this.runner.createStorageBuffer(this.hidden * 4, { label: "sllm-q" });
    this.kBuf = this.runner.createStorageBuffer(this.kvDim * 4, { label: "sllm-k" });
    this.vBuf = this.runner.createStorageBuffer(this.kvDim * 4, { label: "sllm-v" });
    this.ctxBuf = this.runner.createStorageBuffer(this.hidden * 4, { label: "sllm-ctx" });
    this.projBuf = this.runner.createStorageBuffer(this.hidden * 4, { label: "sllm-proj" });
    this.gateBuf = this.runner.createStorageBuffer(this.intermediate * 4, { label: "sllm-gate" });
    this.upBuf = this.runner.createStorageBuffer(this.intermediate * 4, { label: "sllm-up" });
    this.swigluBuf = this.runner.createStorageBuffer(this.intermediate * 4, {
      label: "sllm-swiglu",
    });
    this.logitsBuf = this.runner.createStorageBuffer(this.vocabSize * 4, {
      usage: GPU_COPY_SRC,
      label: "sllm-logits",
    });
    this.logitsReadbackBuf = this.runner.createReadbackBuffer(this.vocabSize * 4, {
      label: "sllm-logits-rb",
    });
    this.syncReadbackBuf = this.runner.createReadbackBuffer(16, { label: "sllm-sync-rb" });

    this.buildStaticDecodePlan();
  }

  private buildStaticDecodePlan(): void {
    const push = (
      pipeline: WebGpuComputePipelineLike,
      buffers: ReadonlyArray<WebGpuBufferLike>,
      wgX: number,
      wgY = 1,
      wgZ = 1,
    ) => {
      this.decodePlan.push({
        pipeline,
        bindGroup: this.runner.createBindGroup(pipeline, buffers),
        wgX,
        wgY,
        wgZ,
      });
    };
    const pushGemv = (q4: WebGpuQ4Linear, xBuf: WebGpuBufferLike, outBuf: WebGpuBufferLike) => {
      const prepared = q4.prepareStaticGemv(xBuf, outBuf);
      this.decodePlan.push({
        pipeline: prepared.pipeline,
        bindGroup: prepared.bindGroup,
        wgX: prepared.wgX,
        wgY: 1,
        wgZ: 1,
      });
    };

    // 1. Q4 embed_tokens lookup for single token step_state[0]
    const uEmbed = this.runner.createUniformBuffer(
      new Uint32Array([
        1,
        this.hidden,
        this.lmHead.wordsPerRow,
        this.lmHead.groupsPerRow,
        this.lmHead.groupSize,
        this.vocabSize,
        0,
        0,
      ]),
      { label: "sllm-u-embed" },
    );
    push(
      this.pipelines.embedLookup,
      [uEmbed, this.stepStateBuf, this.lmHead.packedBuffer, this.lmHead.scalesBuffer, this.hBuf],
      Math.ceil(this.hidden / 64),
      1,
      1,
    );

    // Shared static uniforms for single-token RMSNorm, SwiGLU, residual Add
    const rmsAb = new ArrayBuffer(16);
    const rmsDv = new DataView(rmsAb);
    rmsDv.setUint32(0, 1, true);
    rmsDv.setUint32(4, this.hidden, true);
    rmsDv.setFloat32(8, this.rmsNormEps, true);
    rmsDv.setUint32(12, 0, true);
    const uRms1 = this.runner.createUniformBuffer(new Uint32Array(rmsAb), { label: "sllm-u-rms1" });
    const uSwiglu1 = this.runner.createUniformBuffer(new Uint32Array([this.intermediate, 0, 0, 0]), {
      label: "sllm-u-swiglu1",
    });
    const uAdd1 = this.runner.createUniformBuffer(new Uint32Array([this.hidden, 0, 0, 0]), {
      label: "sllm-u-add1",
    });
    const ropeWgX = Math.ceil((this.numHeads * (this.headDim >>> 1)) / 64);
    const swigluWgX = Math.ceil(this.intermediate / 256);
    const addWgX = Math.ceil(this.hidden / 256);

    // 2. All 30 Llama GQA decoder layers
    for (let i = 0; i < this.layers.length; i++) {
      const l = this.layers[i]!;
      push(this.pipelines.rmsNorm, [uRms1, this.hBuf, l.inNormW, this.xNormBuf], 1, 1, 1);
      pushGemv(l.q, this.xNormBuf, this.qBuf);
      pushGemv(l.k, this.xNormBuf, this.kBuf);
      pushGemv(l.v, this.xNormBuf, this.vBuf);

      const ropeAb = new ArrayBuffer(48);
      const ropeDv = new DataView(ropeAb);
      ropeDv.setUint32(0, 1, true); // seq_len = 1
      ropeDv.setUint32(4, i, true); // layer_idx
      ropeDv.setUint32(8, this.maxSeqLen, true);
      ropeDv.setUint32(12, this.numHeads, true);
      ropeDv.setUint32(16, this.numKvHeads, true);
      ropeDv.setUint32(20, this.headDim, true);
      ropeDv.setUint32(24, 1, true); // use_step_state = 1
      ropeDv.setUint32(28, 0, true);
      ropeDv.setFloat32(32, this.ropeTheta, true);
      const uRope = this.runner.createUniformBuffer(new Uint32Array(ropeAb), {
        label: `sllm-u-rope-l${i}`,
      });
      push(
        this.pipelines.ropeKvWrite,
        [uRope, this.stepStateBuf, this.qBuf, this.kBuf, this.vBuf, this.kCacheBuf, this.vCacheBuf],
        ropeWgX,
        1,
        1,
      );

      const gqaAb = new ArrayBuffer(48);
      const gqaDv = new DataView(gqaAb);
      gqaDv.setUint32(0, 1, true); // q_len = 1
      gqaDv.setUint32(4, i, true); // layer_idx
      gqaDv.setUint32(8, this.maxSeqLen, true);
      gqaDv.setUint32(12, this.numHeads, true);
      gqaDv.setUint32(16, this.numKvHeads, true);
      gqaDv.setUint32(20, this.headDim, true);
      gqaDv.setUint32(24, 1, true); // use_step_state = 1
      gqaDv.setUint32(28, 0, true);
      gqaDv.setUint32(32, 0, true);
      gqaDv.setFloat32(36, this.attnScale, true);
      const uGqa = this.runner.createUniformBuffer(new Uint32Array(gqaAb), {
        label: `sllm-u-gqa-l${i}`,
      });
      push(
        this.pipelines.gqaDecode,
        [uGqa, this.stepStateBuf, this.qBuf, this.kCacheBuf, this.vCacheBuf, this.ctxBuf],
        1,
        this.numHeads,
        1,
      );

      pushGemv(l.o, this.ctxBuf, this.projBuf);
      push(this.pipelines.addInplace, [uAdd1, this.projBuf, this.hBuf], addWgX, 1, 1);

      push(this.pipelines.rmsNorm, [uRms1, this.hBuf, l.postNormW, this.xNormBuf], 1, 1, 1);
      pushGemv(l.gate, this.xNormBuf, this.gateBuf);
      pushGemv(l.up, this.xNormBuf, this.upBuf);
      push(
        this.pipelines.swiglu,
        [uSwiglu1, this.gateBuf, this.upBuf, this.swigluBuf],
        swigluWgX,
        1,
        1,
      );
      pushGemv(l.down, this.swigluBuf, this.projBuf);
      push(this.pipelines.addInplace, [uAdd1, this.projBuf, this.hBuf], addWgX, 1, 1);
    }

    // 3. Final RMSNorm + tied Q4 lm_head GEMV -> logits[vocabSize]
    push(this.pipelines.rmsNorm, [uRms1, this.hBuf, this.finalNormW, this.xNormBuf], 1, 1, 1);
    pushGemv(this.lmHead, this.xNormBuf, this.logitsBuf);
  }

  /**
   * Creates a WebGPU SmolLM2-135M engine by acquiring a GPU device (returns `null` if WebGPU
   * is unavailable), or from a caller-provided `GPUDevice`.
   */
  static async create(
    sllmBytes: Uint8Array,
    options?: WebGpuSmolLm2Options,
  ): Promise<WebGpuSmolLm2Engine | null>;
  static async create(
    device: WebGpuDeviceLike,
    sllmBytes: Uint8Array,
    options?: WebGpuSmolLm2Options,
  ): Promise<WebGpuSmolLm2Engine>;
  static async create(
    deviceOrBytes: WebGpuDeviceLike | Uint8Array,
    bytesOrOptions?: Uint8Array | WebGpuSmolLm2Options,
    maybeOptions?: WebGpuSmolLm2Options,
  ): Promise<WebGpuSmolLm2Engine | null> {
    if (deviceOrBytes instanceof Uint8Array) {
      try {
        const device = await acquireWebGpuDevice({ powerPreference: "high-performance" });
        const parsed = parseSllmBinary(deviceOrBytes);
        return new WebGpuSmolLm2Engine(
          device,
          parsed,
          true,
          bytesOrOptions as WebGpuSmolLm2Options | undefined,
        );
      } catch {
        return null;
      }
    }
    if (!(bytesOrOptions instanceof Uint8Array)) {
      throw new Error("sllm: sllmBytes is required when passing a WebGPU device");
    }
    const parsed = parseSllmBinary(bytesOrOptions);
    return new WebGpuSmolLm2Engine(deviceOrBytes, parsed, false, maybeOptions);
  }

  /** Whether `.dispose()` has already been called. */
  get isDisposed(): boolean {
    return this.runner.isDisposed;
  }

  /** Current number of tokens cached in the persistent GPU KV-cache. */
  get cachedLen(): number {
    return this.kvLen;
  }

  private assertActive(): void {
    if (this.runner.isDisposed) {
      throw new Error("sllm: WebGpuSmolLm2Engine has been disposed");
    }
  }

  /** Resets the KV-cache position counter to `0` with zero GPU reallocations. */
  reset(): void {
    this.assertActive();
    this.kvLen = 0;
    this.pendingToken = null;
  }

  /** Encodes UTF-8 `text` into SmolLM2 token IDs. */
  encode(text: string): Uint32Array {
    return this.tokenizer.encode(text);
  }

  /** Decodes a single token ID into its UTF-8 string piece. */
  decodeToken(id: number): string {
    return this.tokenizer.decodeToken(id);
  }

  /** Decodes a sequence of token IDs into UTF-8 text. */
  decodeIds(ids: Uint32Array | readonly number[]): string {
    return this.tokenizer.decodeIds(ids);
  }

  /**
   * Batch-prefills `tokenIds` into the persistent GPU KV-cache starting at `cachedLen`
   * in a single GPU command-buffer submission across all 30 layers.
   */
  async prefillTokens(tokenIds: Uint32Array | readonly number[]): Promise<void> {
    this.assertActive();
    const avail = Math.max(0, this.maxSeqLen - this.kvLen);
    const seqLen = Math.min(tokenIds.length, avail);
    if (seqLen === 0) return;

    const posOffset = this.kvLen;
    const totalKv = posOffset + seqLen;
    const idsArr = new Uint32Array(seqLen);
    for (let i = 0; i < seqLen; i++) idsArr[i] = tokenIds[i]! >>> 0;

    const temps: WebGpuBufferLike[] = [];
    try {
      const makeStorage = (floats: number, extra = 0): WebGpuBufferLike =>
        this.runner.createStorageBuffer(floats * 4, { usage: extra, temps });
      const makeUniform = (words: Uint32Array | ArrayBuffer): WebGpuBufferLike =>
        this.runner.createUniformBuffer(
          words instanceof Uint32Array ? words : new Uint32Array(words),
          { temps },
        );

      const idsBuf = this.runner.uploadStorageBuffer(idsArr, { temps });
      const hBuf = makeStorage(seqLen * this.hidden, GPU_COPY_SRC);
      const xNormBuf = makeStorage(seqLen * this.hidden);
      const qBuf = makeStorage(seqLen * this.hidden);
      const kBuf = makeStorage(seqLen * this.kvDim);
      const vBuf = makeStorage(seqLen * this.kvDim);
      const ctxBuf = makeStorage(seqLen * this.hidden);
      const projBuf = makeStorage(seqLen * this.hidden);
      const gateBuf = makeStorage(seqLen * this.intermediate);
      const upBuf = makeStorage(seqLen * this.intermediate);
      const swigluBuf = makeStorage(seqLen * this.intermediate);

      const enc = this.runner.createCommandEncoder();

      // 1. Batched Q4 embedding lookup
      const uEmbed = makeUniform(
        new Uint32Array([
          seqLen,
          this.hidden,
          this.lmHead.wordsPerRow,
          this.lmHead.groupsPerRow,
          this.lmHead.groupSize,
          this.vocabSize,
          0,
          0,
        ]),
      );
      this.runner.dispatch(
        enc,
        this.pipelines.embedLookup,
        [uEmbed, idsBuf, this.lmHead.packedBuffer, this.lmHead.scalesBuffer, hBuf],
        Math.ceil(this.hidden / 64),
        seqLen,
        1,
      );

      const rmsAb = new ArrayBuffer(16);
      const rmsDv = new DataView(rmsAb);
      rmsDv.setUint32(0, seqLen, true);
      rmsDv.setUint32(4, this.hidden, true);
      rmsDv.setFloat32(8, this.rmsNormEps, true);
      rmsDv.setUint32(12, 0, true);
      const uRms = makeUniform(rmsAb);
      const uSwiglu = makeUniform(new Uint32Array([seqLen * this.intermediate, 0, 0, 0]));
      const uAdd = makeUniform(new Uint32Array([seqLen * this.hidden, 0, 0, 0]));
      const ropeWgX = Math.ceil((this.numHeads * (this.headDim >>> 1)) / 64);
      const swigluWgX = Math.ceil((seqLen * this.intermediate) / 256);
      const addWgX = Math.ceil((seqLen * this.hidden) / 256);

      // 2. Batched 30-layer causal prefill writing K/V straight into persistent GPU KV-cache
      for (let i = 0; i < this.layers.length; i++) {
        const l = this.layers[i]!;
        this.runner.dispatch(enc, this.pipelines.rmsNorm, [uRms, hBuf, l.inNormW, xNormBuf], seqLen, 1, 1);
        l.q.encodeForward(enc, xNormBuf, seqLen, qBuf, temps);
        l.k.encodeForward(enc, xNormBuf, seqLen, kBuf, temps);
        l.v.encodeForward(enc, xNormBuf, seqLen, vBuf, temps);

        const ropeAb = new ArrayBuffer(48);
        const ropeDv = new DataView(ropeAb);
        ropeDv.setUint32(0, seqLen, true);
        ropeDv.setUint32(4, i, true);
        ropeDv.setUint32(8, this.maxSeqLen, true);
        ropeDv.setUint32(12, this.numHeads, true);
        ropeDv.setUint32(16, this.numKvHeads, true);
        ropeDv.setUint32(20, this.headDim, true);
        ropeDv.setUint32(24, 0, true); // static_pos_offset
        ropeDv.setUint32(28, posOffset, true);
        ropeDv.setFloat32(32, this.ropeTheta, true);
        const uRope = makeUniform(ropeAb);
        this.runner.dispatch(
          enc,
          this.pipelines.ropeKvWrite,
          [uRope, this.stepStateBuf, qBuf, kBuf, vBuf, this.kCacheBuf, this.vCacheBuf],
          ropeWgX,
          seqLen,
          1,
        );

        const gqaAb = new ArrayBuffer(48);
        const gqaDv = new DataView(gqaAb);
        gqaDv.setUint32(0, seqLen, true);
        gqaDv.setUint32(4, i, true);
        gqaDv.setUint32(8, this.maxSeqLen, true);
        gqaDv.setUint32(12, this.numHeads, true);
        gqaDv.setUint32(16, this.numKvHeads, true);
        gqaDv.setUint32(20, this.headDim, true);
        gqaDv.setUint32(24, 0, true); // static pos_offset + kv_len
        gqaDv.setUint32(28, posOffset, true);
        gqaDv.setUint32(32, totalKv, true);
        gqaDv.setFloat32(36, this.attnScale, true);
        const uGqa = makeUniform(gqaAb);
        this.runner.dispatch(
          enc,
          this.pipelines.gqaDecode,
          [uGqa, this.stepStateBuf, qBuf, this.kCacheBuf, this.vCacheBuf, ctxBuf],
          seqLen,
          this.numHeads,
          1,
        );

        l.o.encodeForward(enc, ctxBuf, seqLen, projBuf, temps);
        this.runner.dispatch(enc, this.pipelines.addInplace, [uAdd, projBuf, hBuf], addWgX, 1, 1);

        this.runner.dispatch(
          enc,
          this.pipelines.rmsNorm,
          [uRms, hBuf, l.postNormW, xNormBuf],
          seqLen,
          1,
          1,
        );
        l.gate.encodeForward(enc, xNormBuf, seqLen, gateBuf, temps);
        l.up.encodeForward(enc, xNormBuf, seqLen, upBuf, temps);
        this.runner.dispatch(
          enc,
          this.pipelines.swiglu,
          [uSwiglu, gateBuf, upBuf, swigluBuf],
          swigluWgX,
          1,
          1,
        );
        l.down.encodeForward(enc, swigluBuf, seqLen, projBuf, temps);
        this.runner.dispatch(enc, this.pipelines.addInplace, [uAdd, projBuf, hBuf], addWgX, 1, 1);
      }

      // Single GPU submit + tiny 4-byte sync readback so GPU work completes before temp cleanup
      await this.runner.submitAndReadback(enc, hBuf, this.syncReadbackBuf, 4);
      this.kvLen = totalKv;
    } finally {
      for (const b of temps) b.destroy();
    }
  }

  /**
   * Executes a single autoregressive decode step for `tokenId` across all 30 layers +
   * final RMSNorm + tied Q4 `lm_head` in **one GPU command-buffer submission** (zero
   * per-token buffer or bind-group allocations) and returns logits `[vocabSize]`.
   */
  async forwardTokenLogits(tokenId: number): Promise<Float32Array> {
    this.assertActive();
    const pos = Math.min(this.kvLen, this.maxSeqLen - 1);
    const appendKv = this.kvLen < this.maxSeqLen;
    const effectiveKvLen = appendKv ? this.kvLen + 1 : this.maxSeqLen;

    this.runner.writeBuffer(
      this.stepStateBuf,
      new Uint32Array([tokenId >>> 0, pos >>> 0, effectiveKvLen >>> 0, 0]),
    );

    const enc = this.runner.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = 0; i < this.decodePlan.length; i++) {
      const d = this.decodePlan[i]!;
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup);
      pass.dispatchWorkgroups(d.wgX, d.wgY, d.wgZ);
    }
    pass.end();

    const raw = await this.runner.submitAndReadback(
      enc,
      this.logitsBuf,
      this.logitsReadbackBuf,
      this.vocabSize * 4,
    );
    if (appendKv) {
      this.kvLen = effectiveKvLen;
    }
    return new Float32Array(raw);
  }

  /** Advances the GPU KV-cache by `tokenId` and samples the next token ID. */
  async stepToken(
    tokenId: number,
    temperature = 0.6,
    topK = 40,
    topP = 0.9,
    u01 = Math.random(),
  ): Promise<number> {
    this.assertActive();
    if (this.kvLen >= this.maxSeqLen) {
      return this.eosTokenId;
    }
    const logits = await this.forwardTokenLogits(tokenId);
    return sampleTopKTopP(logits, temperature, topK, topP, u01);
  }

  /**
   * Resets KV-cache, formats a ChatML system+user turn, prefills `ids[..len - 1]` on GPU,
   * and stages `ids[len - 1]` for {@link generateNextToken}.
   */
  async chatStart(system: string, user: string): Promise<Uint32Array> {
    this.reset();
    const ids = this.tokenizer.buildChatTurnIds(system, user);
    if (ids.length > 1) {
      await this.prefillTokens(ids.subarray(0, ids.length - 1));
    }
    this.pendingToken = ids.length > 0 ? ids[ids.length - 1]! : this.bosTokenId;
    return ids;
  }

  /**
   * Appends a follow-up ChatML user turn onto the active GPU KV-cache and stages the
   * assistant header token for {@link generateNextToken}.
   */
  async chatContinue(user: string): Promise<Uint32Array> {
    this.assertActive();
    const ids = this.tokenizer.buildChatContinueIds(user);
    if (ids.length > 1) {
      await this.prefillTokens(ids.subarray(0, ids.length - 1));
    }
    this.pendingToken = ids.length > 0 ? ids[ids.length - 1]! : this.bosTokenId;
    return ids;
  }

  /** Consumes the staged pending token, runs one GPU decode step, and stages the sampled token. */
  async generateNextToken(
    temperature = 0.6,
    topK = 40,
    topP = 0.9,
    u01 = Math.random(),
  ): Promise<number> {
    this.assertActive();
    const cur = this.pendingToken ?? this.bosTokenId;
    const next = await this.stepToken(cur, temperature, topK, topP, u01);
    this.pendingToken = next;
    return next;
  }

  /** Releases all persistent GPU weight, KV-cache, and scratch buffers (idempotent). */
  dispose(): void {
    for (const q4 of this.q4Linears) {
      q4.dispose();
    }
    this.q4Linears.length = 0;
    this.decodePlan.length = 0;
    this.runner.dispose();
  }
}
