/**
 * Zero-dependency WebGPU Compute microkernel suite for quantized Transformer workloads:
 * Group-64 signed 4-bit GEMV/GEMM (`(nibble - 8) * scale`), per-channel INT8 GEMM,
 * LayerNorm, RMSNorm, exact GELU, SwiGLU, and FlashAttention-style online-softmax MHA/GQA SDPA.
 *
 * Built cleanly on {@link WebGpuRunner} with persistent GPU weight buffers, single-submit
 * execution, zero buffer leaks on `.dispose()`, and bit-exact pure-TS packing & reference
 * evaluators matching `tensa-cpu-kernels` and `pack-utils.ts`.
 */

import { f16BitsToF32 } from "./pack-utils";
import {
  GPU_COPY_SRC,
  WebGpuRunner,
  type WebGpuBufferLike,
  type WebGpuCommandEncoderLike,
  type WebGpuComputePipelineLike,
  type WebGpuDeviceLike,
} from "./webgpu-runner";

// ---------------------------------------------------------------------------
// 1. Compact Reusable WGSL Compute Shaders (Q4 Group-64, Q8, Norm, Act, SDPA)
// ---------------------------------------------------------------------------

/**
 * Group-64 signed 4-bit matrix-vector product (GEMV) for single-token decode:
 * `y[r] = sum_k ((nibble - 8) * scale[r, k / group_size]) * x[k] + bias[r]`.
 *
 * Reads 8 nibbles per little-endian `u32` word (matching `tensa-cpu-kernels` lo/hi byte layout)
 * and performs a 64-lane workgroup tree reduction per output row.
 */
export const WGSL_Q4_GROUP64_GEMV = /* wgsl */ `
struct Q4GemvParams {
  rows: u32,
  cols: u32,
  words_per_row: u32,
  groups_per_row: u32,
  group_size: u32,
  has_bias: u32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> p: Q4GemvParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> packed: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let r = wid.x;
  if (r >= p.rows) { return; }
  let tid = lid.x;
  let row_w = r * p.words_per_row;
  let row_s = r * p.groups_per_row;
  var acc: f32 = 0.0;

  for (var wi: u32 = tid; wi < p.words_per_row; wi += 64u) {
    let k = wi * 8u;
    let w = packed[row_w + wi];
    let sc = scales[row_s + (k / p.group_size)];
    if (k + 8u <= p.cols) {
      var d: f32 = f32(i32(w & 0xfu) - 8) * x[k];
      d = fma(f32(i32((w >> 4u) & 0xfu) - 8), x[k + 1u], d);
      d = fma(f32(i32((w >> 8u) & 0xfu) - 8), x[k + 2u], d);
      d = fma(f32(i32((w >> 12u) & 0xfu) - 8), x[k + 3u], d);
      d = fma(f32(i32((w >> 16u) & 0xfu) - 8), x[k + 4u], d);
      d = fma(f32(i32((w >> 20u) & 0xfu) - 8), x[k + 5u], d);
      d = fma(f32(i32((w >> 24u) & 0xfu) - 8), x[k + 6u], d);
      d = fma(f32(i32((w >> 28u) & 0xfu) - 8), x[k + 7u], d);
      acc = fma(d, sc, acc);
    } else {
      var d: f32 = 0.0;
      for (var j: u32 = 0u; j < 8u; j++) {
        let col = k + j;
        if (col < p.cols) {
          let nib = (w >> (j * 4u)) & 0xfu;
          d = fma(f32(i32(nib) - 8), x[col], d);
        }
      }
      acc = fma(d, sc, acc);
    }
  }

  smem[tid] = acc;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem[tid] += smem[tid + stride]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    var out_v = smem[0];
    if (p.has_bias != 0u) { out_v += bias[r]; }
    y[r] = out_v;
  }
}
`;

/**
 * Batched Group-64 signed 4-bit linear projection (`[M, K] × [N, K]^T + bias`) for
 * prompt prefill and ViT token matrices.
 */
export const WGSL_Q4_GROUP64_GEMM = /* wgsl */ `
struct Q4GemmParams {
  m: u32,
  rows: u32,
  cols: u32,
  words_per_row: u32,
  groups_per_row: u32,
  group_size: u32,
  has_bias: u32,
  _p0: u32,
};
@group(0) @binding(0) var<uniform> p: Q4GemmParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> packed: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  let row_m = gid.y;
  if (n >= p.rows || row_m >= p.m) { return; }

  let x_base = row_m * p.cols;
  let w_base = n * p.words_per_row;
  let s_base = n * p.groups_per_row;
  var acc: f32 = select(0.0, bias[n], p.has_bias != 0u);

  for (var wi: u32 = 0u; wi < p.words_per_row; wi++) {
    let k = wi * 8u;
    let w = packed[w_base + wi];
    let sc = scales[s_base + (k / p.group_size)];
    if (k + 8u <= p.cols) {
      let xk = x_base + k;
      var d: f32 = f32(i32(w & 0xfu) - 8) * x[xk];
      d = fma(f32(i32((w >> 4u) & 0xfu) - 8), x[xk + 1u], d);
      d = fma(f32(i32((w >> 8u) & 0xfu) - 8), x[xk + 2u], d);
      d = fma(f32(i32((w >> 12u) & 0xfu) - 8), x[xk + 3u], d);
      d = fma(f32(i32((w >> 16u) & 0xfu) - 8), x[xk + 4u], d);
      d = fma(f32(i32((w >> 20u) & 0xfu) - 8), x[xk + 5u], d);
      d = fma(f32(i32((w >> 24u) & 0xfu) - 8), x[xk + 6u], d);
      d = fma(f32(i32((w >> 28u) & 0xfu) - 8), x[xk + 7u], d);
      acc = fma(d, sc, acc);
    } else {
      var d: f32 = 0.0;
      for (var j: u32 = 0u; j < 8u; j++) {
        let col = k + j;
        if (col < p.cols) {
          let nib = (w >> (j * 4u)) & 0xfu;
          d = fma(f32(i32(nib) - 8), x[x_base + col], d);
        }
      }
      acc = fma(d, sc, acc);
    }
  }

  y[row_m * p.rows + n] = acc;
}
`;

/**
 * Batched per-channel symmetric INT8 linear projection (`[M, K] × [N, K]^T + bias`).
 * Unpacks 4 signed `i8` weights per little-endian `u32` word via WGSL `extractBits`.
 */
export const WGSL_Q8_PER_CHANNEL_GEMM = /* wgsl */ `
struct Q8GemmParams {
  m: u32,
  rows: u32,
  cols: u32,
  words_per_row: u32,
  has_bias: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Q8GemmParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> packed: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  let row_m = gid.y;
  if (n >= p.rows || row_m >= p.m) { return; }

  let x_base = row_m * p.cols;
  let w_base = n * p.words_per_row;
  var dot_acc: f32 = 0.0;

  for (var wi: u32 = 0u; wi < p.words_per_row; wi++) {
    let k = wi * 4u;
    let wi32 = i32(packed[w_base + wi]);
    if (k + 4u <= p.cols) {
      let xk = x_base + k;
      dot_acc = fma(f32(extractBits(wi32, 0u, 8u)), x[xk], dot_acc);
      dot_acc = fma(f32(extractBits(wi32, 8u, 8u)), x[xk + 1u], dot_acc);
      dot_acc = fma(f32(extractBits(wi32, 16u, 8u)), x[xk + 2u], dot_acc);
      dot_acc = fma(f32(extractBits(wi32, 24u, 8u)), x[xk + 3u], dot_acc);
    } else {
      for (var j: u32 = 0u; j < 4u; j++) {
        let col = k + j;
        if (col < p.cols) {
          let q = f32(extractBits(wi32, j * 8u, 8u));
          dot_acc = fma(q, x[x_base + col], dot_acc);
        }
      }
    }
  }

  var res = dot_acc * scales[n];
  if (p.has_bias != 0u) { res += bias[n]; }
  y[row_m * p.rows + n] = res;
}
`;

/** Row-wise LayerNorm over `[rows, dim]`: `out = ((x - mean) * inv_std) * weight + bias`. */
export const WGSL_LAYERNORM_F32 = /* wgsl */ `
struct LayerNormParams { rows: u32, dim: u32, eps: f32, _pad: u32 };
@group(0) @binding(0) var<uniform> p: LayerNormParams;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem_sum: array<f32, 256>;
var<workgroup> smem_sq: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let r = wid.x;
  if (r >= p.rows) { return; }
  let tid = lid.x;
  let base = r * p.dim;

  var s: f32 = 0.0;
  for (var i: u32 = tid; i < p.dim; i += 256u) {
    s += inp[base + i];
  }
  smem_sum[tid] = s;
  workgroupBarrier();
  for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem_sum[tid] += smem_sum[tid + stride]; }
    workgroupBarrier();
  }
  let mean = smem_sum[0] / f32(p.dim);
  workgroupBarrier();

  var sq: f32 = 0.0;
  for (var i: u32 = tid; i < p.dim; i += 256u) {
    let d = inp[base + i] - mean;
    sq += d * d;
  }
  smem_sq[tid] = sq;
  workgroupBarrier();
  for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem_sq[tid] += smem_sq[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(smem_sq[0] / f32(p.dim) + p.eps);
  workgroupBarrier();

  for (var i: u32 = tid; i < p.dim; i += 256u) {
    out[base + i] = fma((inp[base + i] - mean) * inv_std, weight[i], bias[i]);
  }
}
`;

/** Row-wise RMSNorm over `[rows, dim]`: `out = x * inverseSqrt(mean(x^2) + eps) * weight`. */
export const WGSL_RMSNORM_F32 = /* wgsl */ `
struct RmsNormParams { rows: u32, dim: u32, eps: f32, _pad: u32 };
@group(0) @binding(0) var<uniform> p: RmsNormParams;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem_sq: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let r = wid.x;
  if (r >= p.rows) { return; }
  let tid = lid.x;
  let base = r * p.dim;

  var sq: f32 = 0.0;
  for (var i: u32 = tid; i < p.dim; i += 256u) {
    let v = inp[base + i];
    sq = fma(v, v, sq);
  }
  smem_sq[tid] = sq;
  workgroupBarrier();
  for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem_sq[tid] += smem_sq[tid + stride]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(smem_sq[0] / f32(p.dim) + p.eps);
  workgroupBarrier();

  for (var i: u32 = tid; i < p.dim; i += 256u) {
    out[base + i] = inp[base + i] * inv_rms * weight[i];
  }
}
`;

/** In-place elementwise exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`, Abramowitz & Stegun 7.1.26). */
export const WGSL_GELU_F32 = /* wgsl */ `
struct GeluParams { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: GeluParams;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

fn erf_f32(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592;
  let y = 1.0 - poly * t * exp(-ax * ax);
  return select(-y, y, x >= 0.0);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.len) { return; }
  let x = data[i];
  data[i] = 0.5 * x * (1.0 + erf_f32(x * 0.7071067811865475));
}
`;

/** Elementwise SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`. */
export const WGSL_SWIGLU_F32 = /* wgsl */ `
struct SwigluParams { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: SwigluParams;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.len) { return; }
  let g = gate[i];
  let silu = g / (1.0 + exp(-clamp(g, -80.0, 80.0)));
  out[i] = silu * up[i];
}
`;

/**
 * Multi-head & GQA scaled dot-product attention with FlashAttention-style online softmax
 * (zero `O(seq_len^2)` attention score buffer). Supports bidirectional ViT (`causal = 0`)
 * and causal LM (`causal = 1` with `query_pos_offset`) for `head_dim <= 256`.
 */
export const WGSL_MHA_SDPA_F32 = /* wgsl */ `
struct SdpaParams {
  q_len: u32,
  kv_len: u32,
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  causal: u32,
  query_pos_offset: u32,
  scale: f32,
};
@group(0) @binding(0) var<uniform> p: SdpaParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> q_sh: array<f32, 256>;
var<workgroup> out_sh: array<f32, 256>;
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
    q_sh[d] = q[q_base + d];
    out_sh[d] = 0.0;
  }
  workgroupBarrier();

  let max_kv = select(p.kv_len, min(p.kv_len, q_pos + p.query_pos_offset + 1u), p.causal != 0u);
  var m_val: f32 = -1e30;
  var l_val: f32 = 0.0;

  for (var kv_pos: u32 = 0u; kv_pos < max_kv; kv_pos++) {
    let kv_base = kv_pos * kv_stride + kv_head * hd;
    var partial: f32 = 0.0;
    for (var d: u32 = tid; d < hd; d += 64u) {
      partial = fma(q_sh[d], k[kv_base + d], partial);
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
      out_sh[d] = fma(beta, v[kv_base + d], out_sh[d] * alpha);
    }
    workgroupBarrier();
  }

  let inv_l = select(0.0, 1.0 / l_val, l_val > 0.0);
  for (var d: u32 = tid; d < hd; d += 64u) {
    out[q_base + d] = out_sh[d] * inv_l;
  }
}
`;

export const WEBGPU_Q4_WGSL_SHADERS = {
  q4Group64Gemv: WGSL_Q4_GROUP64_GEMV,
  q4Group64Gemm: WGSL_Q4_GROUP64_GEMM,
  q8PerChannelGemm: WGSL_Q8_PER_CHANNEL_GEMM,
  layerNormF32: WGSL_LAYERNORM_F32,
  rmsNormF32: WGSL_RMSNORM_F32,
  geluF32: WGSL_GELU_F32,
  swigluF32: WGSL_SWIGLU_F32,
  mhaSdpaF32: WGSL_MHA_SDPA_F32,
} as const;

// ---------------------------------------------------------------------------
// 2. Pure-TS Q4/Q8 u32 Word Packing & Bit-Exact Reference Evaluators
// ---------------------------------------------------------------------------

/** Row-aligned `u32`-packed Group-64 Q4 nibble matrix (8 nibbles per 32-bit word). */
export interface Q4PackedWords {
  readonly words: Uint32Array;
  readonly wordsPerRow: number;
  readonly rows: number;
  readonly cols: number;
}

/** Row-aligned `u32`-packed signed INT8 matrix (4 `i8` weights per 32-bit word). */
export interface I8PackedWords {
  readonly words: Uint32Array;
  readonly wordsPerRow: number;
  readonly rows: number;
  readonly cols: number;
}

/**
 * Decodes little-endian IEEE-754 `f16` scale bytes (`2 * n` bytes) into a `Float32Array`.
 */
export function decodeF16ScalesToF32(scaleBytes: Uint8Array): Float32Array {
  if ((scaleBytes.byteLength & 1) !== 0) {
    throw new Error(`q4: f16 scale byte length (${scaleBytes.byteLength}) must be even`);
  }
  const n = scaleBytes.byteLength >>> 1;
  const out = new Float32Array(n);
  const dv = new DataView(scaleBytes.buffer, scaleBytes.byteOffset, scaleBytes.byteLength);
  for (let i = 0; i < n; i++) {
    out[i] = f16BitsToF32(dv.getUint16(i * 2, true));
  }
  return out;
}

/**
 * Repacks row-major Q4 nibble bytes (`[rows, cols / 2]`, where each byte stores
 * `lo = b & 0x0f`, `hi = b >> 4` matching `tensa-cpu-kernels` and `quantizeGroupQ4`) into
 * row-aligned little-endian `Uint32Array` words (`8` nibbles per `u32`).
 *
 * When `cols` is not a multiple of `8`, trailing padding bytes in the final `u32` of each row
 * are filled with `0x88` (two zero-valued nibbles `8 - 8 = 0`).
 */
export function unpackQ4Group64ToU32Words(
  packedBytes: Uint8Array,
  rows: number,
  cols: number,
): Q4PackedWords {
  if (rows <= 0 || cols <= 0 || (cols & 1) !== 0) {
    throw new Error(`q4: invalid matrix dimensions ${rows}x${cols} (cols must be positive even)`);
  }
  const bytesPerRow = cols >>> 1;
  const expectedBytes = rows * bytesPerRow;
  if (packedBytes.byteLength !== expectedBytes) {
    throw new Error(
      `q4: packed byte length ${packedBytes.byteLength} != expected ${expectedBytes}`,
    );
  }
  const wordsPerRow = Math.ceil(cols / 8);
  const words = new Uint32Array(rows * wordsPerRow);

  for (let r = 0; r < rows; r++) {
    const srcRow = r * bytesPerRow;
    const dstRow = r * wordsPerRow;
    for (let wi = 0; wi < wordsPerRow; wi++) {
      const bOff = wi * 4;
      const b0 = bOff < bytesPerRow ? packedBytes[srcRow + bOff]! : 0x88;
      const b1 = bOff + 1 < bytesPerRow ? packedBytes[srcRow + bOff + 1]! : 0x88;
      const b2 = bOff + 2 < bytesPerRow ? packedBytes[srcRow + bOff + 2]! : 0x88;
      const b3 = bOff + 3 < bytesPerRow ? packedBytes[srcRow + bOff + 3]! : 0x88;
      words[dstRow + wi] = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0;
    }
  }

  return { words, wordsPerRow, rows, cols };
}

/**
 * Packs row-major signed `i8` weights (`[rows, cols]`) into row-aligned little-endian
 * `Uint32Array` words (`4` signed `i8` elements per `u32`, zero-padded at row tails).
 */
export function packI8ToU32Words(
  data: Int8Array | Uint8Array,
  rows: number,
  cols: number,
): I8PackedWords {
  if (rows <= 0 || cols <= 0) {
    throw new Error(`q8: invalid matrix dimensions ${rows}x${cols}`);
  }
  const expected = rows * cols;
  if (data.length !== expected) {
    throw new Error(`q8: data length ${data.length} != expected ${expected}`);
  }
  const wordsPerRow = Math.ceil(cols / 4);
  const words = new Uint32Array(rows * wordsPerRow);

  for (let r = 0; r < rows; r++) {
    const srcRow = r * cols;
    const dstRow = r * wordsPerRow;
    for (let wi = 0; wi < wordsPerRow; wi++) {
      const cOff = wi * 4;
      const b0 = cOff < cols ? data[srcRow + cOff]! & 0xff : 0;
      const b1 = cOff + 1 < cols ? data[srcRow + cOff + 1]! & 0xff : 0;
      const b2 = cOff + 2 < cols ? data[srcRow + cOff + 2]! & 0xff : 0;
      const b3 = cOff + 3 < cols ? data[srcRow + cOff + 3]! & 0xff : 0;
      words[dstRow + wi] = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0;
    }
  }

  return { words, wordsPerRow, rows, cols };
}

/**
 * Pure-TS bit-exact reference evaluator mirroring {@link WGSL_Q4_GROUP64_GEMV} and
 * {@link WGSL_Q4_GROUP64_GEMM} directly over `u32`-packed Q4 words and `f32` group scales.
 */
export function evalQ4Group64Reference(
  x: Float32Array,
  m: number,
  rows: number,
  cols: number,
  words: Uint32Array,
  wordsPerRow: number,
  scales: Float32Array,
  groupSize = 64,
  bias: Float32Array | null = null,
): Float32Array {
  if (x.length !== m * cols) {
    throw new Error(`q4 ref: x length ${x.length} != ${m} * ${cols}`);
  }
  const groupsPerRow = Math.ceil(cols / groupSize);
  const out = new Float32Array(m * rows);

  for (let rowM = 0; rowM < m; rowM++) {
    const xBase = rowM * cols;
    const yBase = rowM * rows;
    for (let r = 0; r < rows; r++) {
      const wBase = r * wordsPerRow;
      const sBase = r * groupsPerRow;
      let acc = bias ? bias[r]! : 0.0;
      for (let wi = 0; wi < wordsPerRow; wi++) {
        const k = wi * 8;
        const w = words[wBase + wi]!;
        const sc = scales[sBase + Math.floor(k / groupSize)]!;
        let d = 0.0;
        const lanes = Math.min(8, cols - k);
        for (let j = 0; j < lanes; j++) {
          const nib = (w >>> (j * 4)) & 0xf;
          d += (nib - 8) * x[xBase + k + j]!;
        }
        acc += d * sc;
      }
      out[yBase + r] = acc;
    }
  }
  return out;
}

/**
 * Pure-TS bit-exact reference evaluator mirroring {@link WGSL_Q8_PER_CHANNEL_GEMM} directly
 * over `u32`-packed 4×`i8` words and per-channel `f32` scales.
 */
export function evalQ8PerChannelReference(
  x: Float32Array,
  m: number,
  rows: number,
  cols: number,
  words: Uint32Array,
  wordsPerRow: number,
  scales: Float32Array,
  bias: Float32Array | null = null,
): Float32Array {
  if (x.length !== m * cols) {
    throw new Error(`q8 ref: x length ${x.length} != ${m} * ${cols}`);
  }
  const out = new Float32Array(m * rows);

  for (let rowM = 0; rowM < m; rowM++) {
    const xBase = rowM * cols;
    const yBase = rowM * rows;
    for (let r = 0; r < rows; r++) {
      const wBase = r * wordsPerRow;
      let dot = 0.0;
      for (let wi = 0; wi < wordsPerRow; wi++) {
        const k = wi * 4;
        const w = words[wBase + wi]!;
        const lanes = Math.min(4, cols - k);
        for (let j = 0; j < lanes; j++) {
          const q = (w << (24 - j * 8)) >> 24;
          dot += q * x[xBase + k + j]!;
        }
      }
      out[yBase + r] = dot * scales[r]! + (bias ? bias[r]! : 0.0);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 3. Persistent WebGPU Q4 & Q8 Linear Kernel Wrappers
// ---------------------------------------------------------------------------

/** Weight payload for creating a {@link WebGpuQ4Linear} or Q4 {@link WebGpuLinearKernel}. */
export interface Q4LinearWeightsInput {
  readonly rows: number;
  readonly cols: number;
  /** Raw nibble-packed bytes (`rows * (cols / 2)`) matching `quantizeGroupQ4().packed`. */
  readonly packed: Uint8Array;
  /** Per-group scales (`rows * ceil(cols / groupSize)` `f32`s or little-endian `f16` bytes). */
  readonly scales: Float32Array | Uint8Array;
  /** Group size in elements (default `64`, must be a positive multiple of `8`). */
  readonly groupSize?: number;
  /** Optional bias vector `[rows]`. */
  readonly bias?: Float32Array | null;
}

/** Weight payload for creating a per-channel INT8 {@link WebGpuLinearKernel}. */
export interface Q8LinearWeightsInput {
  readonly rows: number;
  readonly cols: number;
  /** Row-major signed INT8 weights (`rows * cols`). */
  readonly data: Int8Array | Uint8Array;
  /** Per-row scales (`rows` `f32`s or little-endian `f16` bytes). */
  readonly scales: Float32Array | Uint8Array;
  /** Optional bias vector `[rows]`. */
  readonly bias?: Float32Array | null;
}

function resolveRunner(runnerOrDevice: WebGpuRunner | WebGpuDeviceLike): {
  runner: WebGpuRunner;
  ownsRunner: boolean;
} {
  if (runnerOrDevice instanceof WebGpuRunner) {
    return { runner: runnerOrDevice, ownsRunner: false };
  }
  return { runner: new WebGpuRunner(runnerOrDevice, false), ownsRunner: true };
}

function resolveScalesF32(scales: Float32Array | Uint8Array, expectedCount: number): Float32Array {
  const f32 = scales instanceof Float32Array ? scales : decodeF16ScalesToF32(scales);
  if (f32.length !== expectedCount) {
    throw new Error(`linear: scale count ${f32.length} != expected ${expectedCount}`);
  }
  return f32;
}

/**
 * Persistent WebGPU Group-64 signed 4-bit linear projection (`y = x @ W^T + bias`).
 *
 * Uploads packed `u32` weights, `f32` group scales, and optional bias once to GPU storage
 * buffers, dispatches {@link WGSL_Q4_GROUP64_GEMV} for single-vector decode (`m === 1`) and
 * {@link WGSL_Q4_GROUP64_GEMM} for batched prefill / ViT tokens (`m > 1`), and releases all
 * owned GPU buffers cleanly on `.dispose()`.
 */
export class WebGpuQ4Linear {
  public readonly rows: number;
  public readonly cols: number;
  public readonly groupSize: number;
  public readonly wordsPerRow: number;
  public readonly groupsPerRow: number;
  public readonly hasBias: boolean;

  private readonly runner: WebGpuRunner;
  private readonly ownsRunner: boolean;
  private readonly ownedBuffers: WebGpuBufferLike[] = [];
  private readonly gemvPipeline: WebGpuComputePipelineLike;
  private readonly gemmPipeline: WebGpuComputePipelineLike;
  private readonly packedBuf: WebGpuBufferLike;
  private readonly scalesBuf: WebGpuBufferLike;
  private readonly biasBuf: WebGpuBufferLike;
  private disposed = false;

  constructor(
    runnerOrDevice: WebGpuRunner | WebGpuDeviceLike,
    weights: Q4LinearWeightsInput,
    label = "q4-linear",
  ) {
    const groupSize = weights.groupSize ?? 64;
    if (groupSize <= 0 || groupSize % 8 !== 0) {
      throw new Error(`q4: groupSize (${groupSize}) must be a positive multiple of 8`);
    }
    const { words, wordsPerRow } = unpackQ4Group64ToU32Words(
      weights.packed,
      weights.rows,
      weights.cols,
    );
    const groupsPerRow = Math.ceil(weights.cols / groupSize);
    const scalesF32 = resolveScalesF32(weights.scales, weights.rows * groupsPerRow);
    if (weights.bias && weights.bias.length !== weights.rows) {
      throw new Error(`q4: bias length ${weights.bias.length} != rows ${weights.rows}`);
    }

    const { runner, ownsRunner } = resolveRunner(runnerOrDevice);
    this.runner = runner;
    this.ownsRunner = ownsRunner;
    this.rows = weights.rows;
    this.cols = weights.cols;
    this.groupSize = groupSize;
    this.wordsPerRow = wordsPerRow;
    this.groupsPerRow = groupsPerRow;
    this.hasBias = weights.bias != null;

    this.gemvPipeline = this.runner.createComputePipeline(WGSL_Q4_GROUP64_GEMV, "q4-group64-gemv");
    this.gemmPipeline = this.runner.createComputePipeline(WGSL_Q4_GROUP64_GEMM, "q4-group64-gemm");

    const upload = (data: ArrayBufferView, suffix: string): WebGpuBufferLike => {
      const buf = this.runner.uploadStorageBuffer(data, {
        label: `${label}-${suffix}`,
        track: ownsRunner,
      });
      if (!ownsRunner) {
        this.ownedBuffers.push(buf);
      }
      return buf;
    };

    this.packedBuf = upload(words, "packed");
    this.scalesBuf = upload(scalesF32, "scales");
    this.biasBuf = upload(weights.bias ?? new Float32Array(4), "bias");
  }

  /** Whether `.dispose()` has already been called. */
  get isDisposed(): boolean {
    return this.disposed;
  }

  /** Read-only access to the persistent GPU packed `u32` nibble buffer (for tied embeddings). */
  get packedBuffer(): WebGpuBufferLike {
    this.assertActive();
    return this.packedBuf;
  }

  /** Read-only access to the persistent GPU `f32` group-scale buffer (for tied embeddings). */
  get scalesBuffer(): WebGpuBufferLike {
    this.assertActive();
    return this.scalesBuf;
  }

  /**
   * Pre-builds a reusable static single-vector GEMV dispatch (`m = 1`) bound to fixed
   * `xBuf` and `outBuf` storage buffers so autoregressive decode loops incur zero per-token
   * uniform-buffer or bind-group allocations.
   */
  prepareStaticGemv(
    xBuf: WebGpuBufferLike,
    outBuf: WebGpuBufferLike,
  ): { pipeline: WebGpuComputePipelineLike; bindGroup: unknown; wgX: number } {
    this.assertActive();
    const u = this.runner.createUniformBuffer(
      new Uint32Array([
        this.rows,
        this.cols,
        this.wordsPerRow,
        this.groupsPerRow,
        this.groupSize,
        this.hasBias ? 1 : 0,
        0,
        0,
      ]),
      { track: this.ownsRunner },
    );
    if (!this.ownsRunner) {
      this.ownedBuffers.push(u);
    }
    const bindGroup = this.runner.createBindGroup(this.gemvPipeline, [
      u,
      xBuf,
      this.packedBuf,
      this.scalesBuf,
      this.biasBuf,
      outBuf,
    ]);
    return { pipeline: this.gemvPipeline, bindGroup, wgX: this.rows };
  }

  private assertActive(): void {
    if (this.disposed || this.runner.isDisposed) {
      throw new Error("q4: WebGpuQ4Linear has been disposed");
    }
  }

  /**
   * Encodes a Q4 Group-64 forward pass into an existing command encoder (zero intermediate
   * submissions or readbacks). Automatically selects GEMV for `m === 1` and GEMM for `m > 1`.
   */
  encodeForward(
    encoder: WebGpuCommandEncoderLike,
    xBuf: WebGpuBufferLike,
    m: number,
    outBuf: WebGpuBufferLike,
    temps: WebGpuBufferLike[],
  ): void {
    this.assertActive();
    if (!Number.isInteger(m) || m <= 0) {
      throw new RangeError(`q4: batch size m (${m}) must be a positive integer`);
    }
    const biasFlag = this.hasBias ? 1 : 0;
    if (m === 1) {
      const u = this.runner.createUniformBuffer(
        new Uint32Array([
          this.rows,
          this.cols,
          this.wordsPerRow,
          this.groupsPerRow,
          this.groupSize,
          biasFlag,
          0,
          0,
        ]),
        { temps },
      );
      this.runner.dispatch(
        encoder,
        this.gemvPipeline,
        [u, xBuf, this.packedBuf, this.scalesBuf, this.biasBuf, outBuf],
        this.rows,
        1,
        1,
      );
      return;
    }

    const u = this.runner.createUniformBuffer(
      new Uint32Array([
        m,
        this.rows,
        this.cols,
        this.wordsPerRow,
        this.groupsPerRow,
        this.groupSize,
        biasFlag,
        0,
      ]),
      { temps },
    );
    this.runner.dispatch(
      encoder,
      this.gemmPipeline,
      [u, xBuf, this.packedBuf, this.scalesBuf, this.biasBuf, outBuf],
      Math.ceil(this.rows / 16),
      Math.ceil(m / 16),
      1,
    );
  }

  /**
   * Executes a standalone single-submit forward pass for `x` (`[m, cols]`) and returns `[m, rows]`.
   */
  async forward(x: Float32Array, m?: number): Promise<Float32Array> {
    this.assertActive();
    const batch = m ?? x.length / this.cols;
    if (!Number.isInteger(batch) || batch <= 0 || x.length !== batch * this.cols) {
      throw new RangeError(`q4: input length ${x.length} does not match ${batch} * ${this.cols}`);
    }
    const outBytes = batch * this.rows * 4;
    const temps: WebGpuBufferLike[] = [];
    try {
      const xBuf = this.runner.uploadStorageBuffer(x, { temps });
      const outBuf = this.runner.createStorageBuffer(outBytes, { usage: GPU_COPY_SRC, temps });
      const readbackBuf = this.runner.createReadbackBuffer(outBytes, { temps });
      const enc = this.runner.createCommandEncoder();
      this.encodeForward(enc, xBuf, batch, outBuf, temps);
      const raw = await this.runner.submitAndReadback(enc, outBuf, readbackBuf, outBytes);
      return new Float32Array(raw);
    } finally {
      for (const b of temps) b.destroy();
    }
  }

  /** Releases all GPU buffers owned by this linear layer (idempotent). */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.ownsRunner) {
      this.runner.dispose();
    } else {
      for (const b of this.ownedBuffers) b.destroy();
      this.ownedBuffers.length = 0;
    }
  }
}

/**
 * Unified persistent WebGPU quantized linear kernel supporting both Group-64 Q4
 * (`WebGpuQ4Linear`) and per-channel symmetric INT8 (`WGSL_Q8_PER_CHANNEL_GEMM`).
 */
export class WebGpuLinearKernel {
  public readonly kind: "q4" | "q8";
  public readonly rows: number;
  public readonly cols: number;
  public readonly hasBias: boolean;

  private readonly q4Impl: WebGpuQ4Linear | null;
  private readonly runner: WebGpuRunner | null;
  private readonly ownsRunner: boolean;
  private readonly ownedBuffers: WebGpuBufferLike[] = [];
  private readonly q8Pipeline: WebGpuComputePipelineLike | null;
  private readonly wordsPerRow: number;
  private readonly packedBuf: WebGpuBufferLike | null;
  private readonly scalesBuf: WebGpuBufferLike | null;
  private readonly biasBuf: WebGpuBufferLike | null;
  private disposed = false;

  private constructor(
    kind: "q4" | "q8",
    runner: WebGpuRunner | null,
    ownsRunner: boolean,
    rows: number,
    cols: number,
    hasBias: boolean,
    q4Impl: WebGpuQ4Linear | null,
    q8State: {
      pipeline: WebGpuComputePipelineLike;
      wordsPerRow: number;
      packedBuf: WebGpuBufferLike;
      scalesBuf: WebGpuBufferLike;
      biasBuf: WebGpuBufferLike;
      ownedBuffers: WebGpuBufferLike[];
    } | null,
  ) {
    this.kind = kind;
    this.runner = runner;
    this.ownsRunner = ownsRunner;
    this.rows = rows;
    this.cols = cols;
    this.hasBias = hasBias;
    this.q4Impl = q4Impl;
    this.q8Pipeline = q8State?.pipeline ?? null;
    this.wordsPerRow = q8State?.wordsPerRow ?? 0;
    this.packedBuf = q8State?.packedBuf ?? null;
    this.scalesBuf = q8State?.scalesBuf ?? null;
    this.biasBuf = q8State?.biasBuf ?? null;
    if (q8State) {
      this.ownedBuffers.push(...q8State.ownedBuffers);
    }
  }

  /** Creates a Group-64 Q4 GPU linear kernel. */
  static fromQ4(
    runnerOrDevice: WebGpuRunner | WebGpuDeviceLike,
    weights: Q4LinearWeightsInput,
    label = "q4-linear",
  ): WebGpuLinearKernel {
    const q4 = new WebGpuQ4Linear(runnerOrDevice, weights, label);
    return new WebGpuLinearKernel(
      "q4",
      null,
      false,
      q4.rows,
      q4.cols,
      q4.hasBias,
      q4,
      null,
    );
  }

  /** Creates a per-channel symmetric INT8 GPU linear kernel. */
  static fromQ8(
    runnerOrDevice: WebGpuRunner | WebGpuDeviceLike,
    weights: Q8LinearWeightsInput,
    label = "q8-linear",
  ): WebGpuLinearKernel {
    const { words, wordsPerRow } = packI8ToU32Words(weights.data, weights.rows, weights.cols);
    const scalesF32 = resolveScalesF32(weights.scales, weights.rows);
    if (weights.bias && weights.bias.length !== weights.rows) {
      throw new Error(`q8: bias length ${weights.bias.length} != rows ${weights.rows}`);
    }

    const { runner, ownsRunner } = resolveRunner(runnerOrDevice);
    const pipeline = runner.createComputePipeline(WGSL_Q8_PER_CHANNEL_GEMM, "q8-per-channel-gemm");
    const ownedBuffers: WebGpuBufferLike[] = [];
    const upload = (data: ArrayBufferView, suffix: string): WebGpuBufferLike => {
      const buf = runner.uploadStorageBuffer(data, {
        label: `${label}-${suffix}`,
        track: ownsRunner,
      });
      if (!ownsRunner) {
        ownedBuffers.push(buf);
      }
      return buf;
    };

    const packedBuf = upload(words, "packed");
    const scalesBuf = upload(scalesF32, "scales");
    const biasBuf = upload(weights.bias ?? new Float32Array(4), "bias");

    return new WebGpuLinearKernel(
      "q8",
      runner,
      ownsRunner,
      weights.rows,
      weights.cols,
      weights.bias != null,
      null,
      { pipeline, wordsPerRow, packedBuf, scalesBuf, biasBuf, ownedBuffers },
    );
  }

  /** Whether `.dispose()` has already been called. */
  get isDisposed(): boolean {
    return this.disposed;
  }

  /** Encodes the linear projection onto `encoder` without submitting. */
  encodeForward(
    encoder: WebGpuCommandEncoderLike,
    xBuf: WebGpuBufferLike,
    m: number,
    outBuf: WebGpuBufferLike,
    temps: WebGpuBufferLike[],
  ): void {
    if (this.disposed) {
      throw new Error("linear: WebGpuLinearKernel has been disposed");
    }
    if (this.q4Impl) {
      this.q4Impl.encodeForward(encoder, xBuf, m, outBuf, temps);
      return;
    }
    if (!Number.isInteger(m) || m <= 0) {
      throw new RangeError(`q8: batch size m (${m}) must be a positive integer`);
    }
    const runner = this.runner!;
    const u = runner.createUniformBuffer(
      new Uint32Array([
        m,
        this.rows,
        this.cols,
        this.wordsPerRow,
        this.hasBias ? 1 : 0,
        0,
        0,
        0,
      ]),
      { temps },
    );
    runner.dispatch(
      encoder,
      this.q8Pipeline!,
      [u, xBuf, this.packedBuf!, this.scalesBuf!, this.biasBuf!, outBuf],
      Math.ceil(this.rows / 16),
      Math.ceil(m / 16),
      1,
    );
  }

  /** Runs a single-submit forward pass for `x` (`[m, cols]`) and returns `[m, rows]`. */
  async forward(x: Float32Array, m?: number): Promise<Float32Array> {
    if (this.disposed) {
      throw new Error("linear: WebGpuLinearKernel has been disposed");
    }
    if (this.q4Impl) {
      return this.q4Impl.forward(x, m);
    }
    const batch = m ?? x.length / this.cols;
    if (!Number.isInteger(batch) || batch <= 0 || x.length !== batch * this.cols) {
      throw new RangeError(`q8: input length ${x.length} does not match ${batch} * ${this.cols}`);
    }
    const runner = this.runner!;
    const outBytes = batch * this.rows * 4;
    const temps: WebGpuBufferLike[] = [];
    try {
      const xBuf = runner.uploadStorageBuffer(x, { temps });
      const outBuf = runner.createStorageBuffer(outBytes, { usage: GPU_COPY_SRC, temps });
      const readbackBuf = runner.createReadbackBuffer(outBytes, { temps });
      const enc = runner.createCommandEncoder();
      this.encodeForward(enc, xBuf, batch, outBuf, temps);
      const raw = await runner.submitAndReadback(enc, outBuf, readbackBuf, outBytes);
      return new Float32Array(raw);
    } finally {
      for (const b of temps) b.destroy();
    }
  }

  /** Releases all GPU buffers owned by this kernel (idempotent). */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.q4Impl) {
      this.q4Impl.dispose();
      return;
    }
    if (this.ownsRunner) {
      this.runner!.dispose();
    } else {
      for (const b of this.ownedBuffers) b.destroy();
      this.ownedBuffers.length = 0;
    }
  }
}
