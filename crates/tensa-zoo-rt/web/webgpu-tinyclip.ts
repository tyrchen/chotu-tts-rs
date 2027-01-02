/**
 * Zero-dependency WebGPU Compute Vision Encoder for
 * `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` (`TCLP` v1) built cleanly on
 * {@link WebGpuRunner}, {@link WebGpuLinearKernel} (Group-64 Q4 & per-channel INT8),
 * and shared ViT/Conv WGSL shaders.
 *
 * Parses the exact `TCLP` v1 vision tower (`models/tinyclip/core/src/engine.rs`), uploads
 * weights once to GPU storage buffers, and executes PatchEmbed + PosEmbed + Pre-LayerNorm +
 * bidirectional ViT blocks (Q4/Q8 linear + MHA SDPA + GELU/QuickGELU) + Post-LayerNorm +
 * Visual Projection + L2 Normalize in a single GPU command-buffer submission with zero
 * intermediate CPU readbacks and zero buffer leaks.
 */

import { f16BitsToF32 } from "./pack-utils";
import { WGSL_CONV2D_FUSED, WGSL_LINEAR_F32 } from "./webgpu";
import {
  WGSL_GELU_F32,
  WGSL_LAYERNORM_F32,
  WGSL_MHA_SDPA_F32,
  WebGpuLinearKernel,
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
import { WGSL_LAYERSCALE_ADD_F32, WGSL_PATCH_TO_TOKENS_F32 } from "./webgpu-vit";

const TCLP_MAGIC = [0x54, 0x43, 0x4c, 0x50] as const; // "TCLP"
const TCLP_VERSION = 1;
const TCLP_PRECISION_Q4_GROUP64 = 3;
const TCLP_PRECISION_Q4_HYBRID = 4;
const TCLP_Q4_GROUP_SIZE = 64;
const TCLP_LN_EPS = 1e-5;
const TCLP_L2_EPS = 1e-12;

// OpenAI CLIP RGB normalization constants matching `tensa_zoo_rt::vision_io::RgbaNorm::CLIP`.
const CLIP_MEAN_R = 0.48145466;
const CLIP_MEAN_G = 0.4578275;
const CLIP_MEAN_B = 0.40821073;
const CLIP_INV_STD_R = 1.0 / 0.26862954;
const CLIP_INV_STD_G = 1.0 / 0.2613026;
const CLIP_INV_STD_B = 1.0 / 0.2757771;

// ---------------------------------------------------------------------------
// 1. Compact TinyCLIP Auxiliary WGSL Compute Shaders
// ---------------------------------------------------------------------------

/** In-place elementwise OpenAI CLIP QuickGELU (`x * sigmoid(1.702 * x)`). */
export const WGSL_QUICK_GELU_F32 = /* wgsl */ `
struct QuickGeluParams { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: QuickGeluParams;
@group(0) @binding(1) var<storage, read_write> data_buf: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.len) { return; }
  let x = data_buf[i];
  data_buf[i] = x / (1.0 + exp(-clamp(1.702 * x, -80.0, 80.0)));
}
`;

/** In-place single-vector L2 normalization (`x /= max(norm2(x), eps)`). */
export const WGSL_L2_NORMALIZE_F32 = /* wgsl */ `
struct L2NormParams { dim: u32, eps: f32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: L2NormParams;
@group(0) @binding(1) var<storage, read_write> vec_buf: array<f32>;

var<workgroup> smem_sq: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var sq: f32 = 0.0;
  for (var i: u32 = tid; i < p.dim; i += 256u) {
    let v = vec_buf[i];
    sq = fma(v, v, sq);
  }
  smem_sq[tid] = sq;
  workgroupBarrier();
  for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem_sq[tid] += smem_sq[tid + stride]; }
    workgroupBarrier();
  }
  let norm_val = sqrt(smem_sq[0]);
  let inv_norm = select(0.0, 1.0 / norm_val, norm_val > p.eps);
  workgroupBarrier();

  for (var i: u32 = tid; i < p.dim; i += 256u) {
    vec_buf[i] = vec_buf[i] * inv_norm;
  }
}
`;

export const WEBGPU_TINYCLIP_WGSL_SHADERS = {
  quickGeluF32: WGSL_QUICK_GELU_F32,
  l2NormalizeF32: WGSL_L2_NORMALIZE_F32,
} as const;

// ---------------------------------------------------------------------------
// 2. Bit-Exact `TCLP` v1 Vision Tower Binary Parser
// ---------------------------------------------------------------------------

/** Quantization layout stored inside a `.tclip` (`TCLP` v1) checkpoint. */
export type TinyClipPrecision = "q4-group64" | "q4-hybrid";

/** Feed-forward activation inside CLIP Transformer blocks. */
export type TinyClipActivation = "gelu" | "quick-gelu";

/** Quantized linear weight matrix for a TinyCLIP vision layer (Q4 Group-64 or per-channel INT8). */
export type ParsedTclpQuantMatrix =
  | {
      readonly kind: "q4";
      readonly rows: number;
      readonly cols: number;
      readonly groupSize: number;
      readonly scales: Float32Array;
      readonly packed: Uint8Array;
    }
  | {
      readonly kind: "q8";
      readonly rows: number;
      readonly cols: number;
      readonly scales: Float32Array;
      readonly data: Int8Array;
    };

/** Decoded TinyCLIP Vision Transformer encoder block. */
export interface ParsedTclpVisionLayer {
  readonly ln1W: Float32Array;
  readonly ln1B: Float32Array;
  readonly qW: ParsedTclpQuantMatrix;
  readonly qB: Float32Array;
  readonly kW: ParsedTclpQuantMatrix;
  readonly kB: Float32Array;
  readonly vW: ParsedTclpQuantMatrix;
  readonly vB: Float32Array;
  readonly oW: ParsedTclpQuantMatrix;
  readonly oB: Float32Array;
  readonly ln2W: Float32Array;
  readonly ln2B: Float32Array;
  readonly fc1W: ParsedTclpQuantMatrix;
  readonly fc1B: Float32Array;
  readonly fc2W: ParsedTclpQuantMatrix;
  readonly fc2B: Float32Array;
}

/** Fully parsed `TCLP` v1 vision tower matching `models/tinyclip/core/src/engine.rs`. */
export interface ParsedTclpVisionWeights {
  readonly version: number;
  readonly precision: TinyClipPrecision;
  readonly activation: TinyClipActivation;
  readonly vocabSize: number;
  readonly contextLen: number;
  readonly imageSize: number;
  readonly patchSize: number;
  readonly gridSize: number;
  readonly visionHidden: number;
  readonly visionNumLayers: number;
  readonly visionHeads: number;
  readonly visionIntermediate: number;
  readonly projectionDim: number;
  readonly logitScaleExp: number;
  readonly clsPlusPos: Float32Array;
  readonly posPatchChw: Float32Array;
  readonly patchWeight: Float32Array;
  readonly preLnW: Float32Array;
  readonly preLnB: Float32Array;
  readonly layers: ReadonlyArray<ParsedTclpVisionLayer>;
  readonly postLnW: Float32Array;
  readonly postLnB: Float32Array;
  readonly visualProjW: Float32Array;
}

/**
 * Parses the vision tower from a `TCLP` v1 `.tclip` binary checkpoint
 * (`tinyclip_vit8m_q4.tclip`) matching `models/tinyclip/core/src/engine.rs` byte-for-byte.
 */
export function parseTclpVisionBinary(bytes: Uint8Array): ParsedTclpVisionWeights {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 0;

  const check = (n: number) => {
    if (n < 0 || pos + n > bytes.byteLength) {
      throw new Error("tclip: truncated binary");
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

  check(40);
  if (
    bytes[0] !== TCLP_MAGIC[0] ||
    bytes[1] !== TCLP_MAGIC[1] ||
    bytes[2] !== TCLP_MAGIC[2] ||
    bytes[3] !== TCLP_MAGIC[3]
  ) {
    throw new Error("tclip: invalid magic header");
  }
  pos = 4;

  const version = readU16();
  if (version !== TCLP_VERSION) {
    throw new Error(`tclip: unsupported format version ${version}`);
  }
  const precCode = readU16();
  const precision: TinyClipPrecision =
    precCode === TCLP_PRECISION_Q4_GROUP64
      ? "q4-group64"
      : precCode === TCLP_PRECISION_Q4_HYBRID
        ? "q4-hybrid"
        : (() => {
            throw new Error(`tclip: unsupported quantization precision ${precCode}`);
          })();

  const vocabSize = readU32();
  const contextLen = readU16();
  const imageSize = readU16();
  const patchSize = readU16();
  const visionHidden = readU16();
  const visionNumLayers = readU16();
  const visionHeads = readU16();
  const visionIntermediate = readU16();
  const textHidden = readU16();
  readU16(); // textNumLayers
  const textHeads = readU16();
  readU16(); // textIntermediate
  const projectionDim = readU16();
  const actCode = readU16();
  const activation: TinyClipActivation =
    actCode === 0
      ? "gelu"
      : actCode === 1
        ? "quick-gelu"
        : (() => {
            throw new Error(`tclip: unknown activation kind ${actCode}`);
          })();
  const logitScale = readF32();
  const logitScaleExp = Math.min(Math.exp(logitScale), 100.0);

  if (
    vocabSize === 0 ||
    contextLen < 2 ||
    imageSize === 0 ||
    patchSize === 0 ||
    imageSize % patchSize !== 0 ||
    visionHidden === 0 ||
    visionHeads === 0 ||
    visionHidden % visionHeads !== 0 ||
    textHidden === 0 ||
    textHeads === 0 ||
    textHidden % textHeads !== 0 ||
    projectionDim === 0
  ) {
    throw new Error("tclip: invalid model config header");
  }

  // Skip embedded CLIP BPE tokenizer table (text encoder remains on WASM)
  const bpeVocabLen = readU32();
  for (let i = 0; i < bpeVocabLen; i++) {
    const blen = readU16();
    check(blen);
    pos += blen;
  }
  const mergeLen = readU32();
  check(mergeLen * 12);
  pos += mergeLen * 12;

  const readQ4 = (rows: number, cols: number): ParsedTclpQuantMatrix => {
    if (cols === 0 || (cols & 1) !== 0) {
      throw new Error(`tclip: Q4 cols (${cols}) must be positive even`);
    }
    const groupsPerRow = Math.ceil(cols / TCLP_Q4_GROUP_SIZE);
    const scales = readF16VecAsF32(rows * groupsPerRow);
    const packed = takeBytes(rows * (cols >>> 1));
    return {
      kind: "q4",
      rows,
      cols,
      groupSize: TCLP_Q4_GROUP_SIZE,
      scales,
      packed: new Uint8Array(packed),
    };
  };

  const readQ8 = (rows: number, cols: number): ParsedTclpQuantMatrix => {
    const scales = readF16VecAsF32(rows);
    const raw = takeBytes(rows * cols);
    const data = new Int8Array(raw.length);
    for (let i = 0; i < raw.length; i++) {
      const b = raw[i]!;
      data[i] = b > 127 ? b - 256 : b;
    }
    return { kind: "q8", rows, cols, scales, data };
  };

  // Vision embeddings & patch projection
  const gridSize = imageSize / patchSize;
  const nPatches = gridSize * gridSize;
  const visTokens = nPatches + 1;
  const clsEmb = readF32Vec(visionHidden);
  const posRaw = readF16VecAsF32(visTokens * visionHidden);

  const clsPlusPos = new Float32Array(visionHidden);
  for (let c = 0; c < visionHidden; c++) {
    clsPlusPos[c] = clsEmb[c]! + posRaw[c]!;
  }
  const posPatchChw = new Float32Array(visionHidden * nPatches);
  for (let p = 0; p < nPatches; p++) {
    const tokOff = (1 + p) * visionHidden;
    for (let c = 0; c < visionHidden; c++) {
      posPatchChw[c * nPatches + p] = posRaw[tokOff + c]!;
    }
  }

  const patchWeight = readF16VecAsF32(visionHidden * 3 * patchSize * patchSize);
  const preLnW = readF32Vec(visionHidden);
  const preLnB = readF32Vec(visionHidden);

  const visMlpI8 = precision === "q4-hybrid";
  const layers: ParsedTclpVisionLayer[] = [];
  for (let i = 0; i < visionNumLayers; i++) {
    const ln1W = readF32Vec(visionHidden);
    const ln1B = readF32Vec(visionHidden);
    const qW = readQ4(visionHidden, visionHidden);
    const qB = readF32Vec(visionHidden);
    const kW = readQ4(visionHidden, visionHidden);
    const kB = readF32Vec(visionHidden);
    const vW = readQ4(visionHidden, visionHidden);
    const vB = readF32Vec(visionHidden);
    const oW = readQ4(visionHidden, visionHidden);
    const oB = readF32Vec(visionHidden);
    const ln2W = readF32Vec(visionHidden);
    const ln2B = readF32Vec(visionHidden);
    const fc1W = visMlpI8
      ? readQ8(visionIntermediate, visionHidden)
      : readQ4(visionIntermediate, visionHidden);
    const fc1B = readF32Vec(visionIntermediate);
    const fc2W = visMlpI8
      ? readQ8(visionHidden, visionIntermediate)
      : readQ4(visionHidden, visionIntermediate);
    const fc2B = readF32Vec(visionHidden);
    layers.push({
      ln1W,
      ln1B,
      qW,
      qB,
      kW,
      kB,
      vW,
      vB,
      oW,
      oB,
      ln2W,
      ln2B,
      fc1W,
      fc1B,
      fc2W,
      fc2B,
    });
  }

  const postLnW = readF32Vec(visionHidden);
  const postLnB = readF32Vec(visionHidden);
  const visualProjW = readF16VecAsF32(projectionDim * visionHidden);

  return {
    version,
    precision,
    activation,
    vocabSize,
    contextLen,
    imageSize,
    patchSize,
    gridSize,
    visionHidden,
    visionNumLayers,
    visionHeads,
    visionIntermediate,
    projectionDim,
    logitScaleExp,
    clsPlusPos,
    posPatchChw,
    patchWeight,
    preLnW,
    preLnB,
    layers,
    postLnW,
    postLnB,
    visualProjW,
  };
}

// ---------------------------------------------------------------------------
// 3. CLIP RGBA8 -> Bilinear Normalized CHW Preprocessing (Matching `vision_io.rs`)
// ---------------------------------------------------------------------------

/**
 * Converts an RGBA8 image (`[height, width, 4]`) into a CLIP-normalized `[3, targetSize, targetSize]`
 * CHW `Float32Array` with PyTorch half-pixel bilinear interpolation matching `rgba_to_chw_bilinear_norm`.
 */
export function preprocessRgbaToClipChw(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  targetSize: number,
): Float32Array {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError("tclip: image dimensions must be positive integers");
  }
  const srcHw = width * height;
  if (rgba.length < srcHw * 4) {
    throw new RangeError(`tclip: rgba buffer (${rgba.length}) shorter than ${srcHw * 4} bytes`);
  }

  const dstHw = targetSize * targetSize;
  const chw = new Float32Array(3 * dstHw);
  const s0 = CLIP_INV_STD_R / 255.0;
  const s1 = CLIP_INV_STD_G / 255.0;
  const s2 = CLIP_INV_STD_B / 255.0;
  const b0 = -CLIP_MEAN_R * CLIP_INV_STD_R;
  const b1 = -CLIP_MEAN_G * CLIP_INV_STD_G;
  const b2 = -CLIP_MEAN_B * CLIP_INV_STD_B;

  if (width === targetSize && height === targetSize) {
    for (let i = 0; i < dstHw; i++) {
      const p4 = i * 4;
      chw[i] = rgba[p4]! * s0 + b0;
      chw[dstHw + i] = rgba[p4 + 1]! * s1 + b1;
      chw[2 * dstHw + i] = rgba[p4 + 2]! * s2 + b2;
    }
    return chw;
  }

  const buildCoords = (srcLen: number, dstLen: number) => {
    const maxI = srcLen - 1;
    const i0 = new Int32Array(dstLen);
    const i1 = new Int32Array(dstLen);
    const w = new Float32Array(dstLen);
    for (let o = 0; o < dstLen; o++) {
      const s =
        dstLen > 1 ? Math.max(0, Math.min(maxI, ((o + 0.5) * srcLen) / dstLen - 0.5)) : 0;
      const fl = Math.floor(s);
      i0[o] = fl;
      i1[o] = Math.min(fl + 1, maxI);
      w[o] = s - fl;
    }
    return { i0, i1, w };
  };

  const xc = buildCoords(width, targetSize);
  const yc = buildCoords(height, targetSize);

  for (let oy = 0; oy < targetSize; oy++) {
    const row0 = yc.i0[oy]! * width;
    const row1 = yc.i1[oy]! * width;
    const wy = yc.w[oy]!;
    const wy0 = 1.0 - wy;
    const outRow = oy * targetSize;

    for (let ox = 0; ox < targetSize; ox++) {
      const x0 = xc.i0[ox]!;
      const x1 = xc.i1[ox]!;
      const wx = xc.w[ox]!;
      const p00 = (row0 + x0) * 4;
      const p01 = (row0 + x1) * 4;
      const p10 = (row1 + x0) * 4;
      const p11 = (row1 + x1) * 4;

      const rTop = rgba[p00]! + (rgba[p01]! - rgba[p00]!) * wx;
      const rBot = rgba[p10]! + (rgba[p11]! - rgba[p10]!) * wx;
      chw[outRow + ox] = (rTop * wy0 + rBot * wy) * s0 + b0;

      const gTop = rgba[p00 + 1]! + (rgba[p01 + 1]! - rgba[p00 + 1]!) * wx;
      const gBot = rgba[p10 + 1]! + (rgba[p11 + 1]! - rgba[p10 + 1]!) * wx;
      chw[dstHw + outRow + ox] = (gTop * wy0 + gBot * wy) * s1 + b1;

      const bTop = rgba[p00 + 2]! + (rgba[p01 + 2]! - rgba[p00 + 2]!) * wx;
      const bBot = rgba[p10 + 2]! + (rgba[p11 + 2]! - rgba[p10 + 2]!) * wx;
      chw[2 * dstHw + outRow + ox] = (bTop * wy0 + bBot * wy) * s2 + b2;
    }
  }
  return chw;
}

// ---------------------------------------------------------------------------
// 4. Full WebGPU TinyCLIP Vision Encoder Engine (Single-Submit Pipeline)
// ---------------------------------------------------------------------------

interface GpuClipLayer {
  readonly ln1W: WebGpuBufferLike;
  readonly ln1B: WebGpuBufferLike;
  readonly q: WebGpuLinearKernel;
  readonly k: WebGpuLinearKernel;
  readonly v: WebGpuLinearKernel;
  readonly o: WebGpuLinearKernel;
  readonly ln2W: WebGpuBufferLike;
  readonly ln2B: WebGpuBufferLike;
  readonly fc1: WebGpuLinearKernel;
  readonly fc2: WebGpuLinearKernel;
}

/**
 * Full WebGPU Compute Vision Encoder for `TinyCLIP-ViT-8M-16` (`TCLP` v1):
 * PatchEmbed + PosEmbed + Pre-LayerNorm + N ViT blocks (Q4/Q8 linear + MHA SDPA +
 * GELU/QuickGELU) + Post-LayerNorm + Visual Projection + L2 Normalize in a single GPU submit.
 */
export class WebGpuTinyClipVisionEngine {
  public readonly precision: TinyClipPrecision;
  public readonly activation: TinyClipActivation;
  public readonly imageSize: number;
  public readonly patchSize: number;
  public readonly gridSize: number;
  public readonly visionHidden: number;
  public readonly visionNumLayers: number;
  public readonly visionHeads: number;
  public readonly visionIntermediate: number;
  public readonly embeddingDim: number;
  public readonly logitScale: number;

  private readonly runner: WebGpuRunner;
  private readonly dummyBuf: WebGpuBufferLike;
  private readonly zeroPatchBiasBuf: WebGpuBufferLike;
  private readonly pipelines: {
    conv: WebGpuComputePipelineLike;
    patchToTokens: WebGpuComputePipelineLike;
    layerNorm: WebGpuComputePipelineLike;
    sdpa: WebGpuComputePipelineLike;
    act: WebGpuComputePipelineLike;
    add: WebGpuComputePipelineLike;
    linearF32: WebGpuComputePipelineLike;
    l2Norm: WebGpuComputePipelineLike;
  };

  private readonly clsPlusPosBuf: WebGpuBufferLike;
  private readonly posPatchBuf: WebGpuBufferLike;
  private readonly patchWeightBuf: WebGpuBufferLike;
  private readonly preLnW: WebGpuBufferLike;
  private readonly preLnB: WebGpuBufferLike;
  private readonly layers: GpuClipLayer[];
  private readonly postLnW: WebGpuBufferLike;
  private readonly postLnB: WebGpuBufferLike;
  private readonly visualProjBuf: WebGpuBufferLike;
  private readonly linearKernels: WebGpuLinearKernel[] = [];

  // Reusable persistent fixed-size buffers for 224x224 vision inference
  private readonly inChwBuf: WebGpuBufferLike;
  private readonly patchOutBuf: WebGpuBufferLike;
  private readonly tokensBuf: WebGpuBufferLike;
  private readonly normBuf: WebGpuBufferLike;
  private readonly qBuf: WebGpuBufferLike;
  private readonly kBuf: WebGpuBufferLike;
  private readonly vBuf: WebGpuBufferLike;
  private readonly ctxBuf: WebGpuBufferLike;
  private readonly projBuf: WebGpuBufferLike;
  private readonly midBuf: WebGpuBufferLike;
  private readonly pooledBuf: WebGpuBufferLike;
  private readonly embedBuf: WebGpuBufferLike;
  private readonly readbackBuf: WebGpuBufferLike;

  // Static uniform buffers (fixed shape for imageSize x imageSize)
  private readonly uConv: WebGpuBufferLike;
  private readonly uPatchTok: WebGpuBufferLike;
  private readonly uLnAll: WebGpuBufferLike;
  private readonly uLnCls: WebGpuBufferLike;
  private readonly uSdpa: WebGpuBufferLike;
  private readonly uAct: WebGpuBufferLike;
  private readonly uAdd: WebGpuBufferLike;
  private readonly uVisProj: WebGpuBufferLike;
  private readonly uL2: WebGpuBufferLike;

  private constructor(
    device: WebGpuDeviceLike,
    parsed: ParsedTclpVisionWeights,
    ownsDevice: boolean,
  ) {
    this.runner = new WebGpuRunner(device, ownsDevice);
    this.precision = parsed.precision;
    this.activation = parsed.activation;
    this.imageSize = parsed.imageSize;
    this.patchSize = parsed.patchSize;
    this.gridSize = parsed.gridSize;
    this.visionHidden = parsed.visionHidden;
    this.visionNumLayers = parsed.visionNumLayers;
    this.visionHeads = parsed.visionHeads;
    this.visionIntermediate = parsed.visionIntermediate;
    this.embeddingDim = parsed.projectionDim;
    this.logitScale = parsed.logitScaleExp;

    this.pipelines = {
      conv: this.runner.createComputePipeline(WGSL_CONV2D_FUSED, "tclip-conv2d"),
      patchToTokens: this.runner.createComputePipeline(
        WGSL_PATCH_TO_TOKENS_F32,
        "tclip-patch-to-tokens",
      ),
      layerNorm: this.runner.createComputePipeline(WGSL_LAYERNORM_F32, "tclip-layernorm"),
      sdpa: this.runner.createComputePipeline(WGSL_MHA_SDPA_F32, "tclip-mha-sdpa"),
      act:
        parsed.activation === "quick-gelu"
          ? this.runner.createComputePipeline(WGSL_QUICK_GELU_F32, "tclip-quick-gelu")
          : this.runner.createComputePipeline(WGSL_GELU_F32, "tclip-gelu"),
      add: this.runner.createComputePipeline(WGSL_LAYERSCALE_ADD_F32, "tclip-res-add"),
      linearF32: this.runner.createComputePipeline(WGSL_LINEAR_F32, "tclip-visual-proj"),
      l2Norm: this.runner.createComputePipeline(WGSL_L2_NORMALIZE_F32, "tclip-l2-norm"),
    };

    const d = parsed.visionHidden;
    const nPatches = parsed.gridSize * parsed.gridSize;
    const seqLen = 1 + nPatches;
    const hd = d / parsed.visionHeads;

    this.dummyBuf = this.runner.uploadStorageBuffer(new Float32Array(4), { label: "tclip-dummy" });
    this.zeroPatchBiasBuf = this.runner.uploadStorageBuffer(new Float32Array(d), {
      label: "tclip-zero-bias",
    });
    this.clsPlusPosBuf = this.runner.uploadStorageBuffer(parsed.clsPlusPos, {
      label: "tclip-cls-pos",
    });
    this.posPatchBuf = this.runner.uploadStorageBuffer(parsed.posPatchChw, {
      label: "tclip-pos-patch",
    });
    this.patchWeightBuf = this.runner.uploadStorageBuffer(parsed.patchWeight, {
      label: "tclip-patch-w",
    });
    this.preLnW = this.runner.uploadStorageBuffer(parsed.preLnW, { label: "tclip-preln-w" });
    this.preLnB = this.runner.uploadStorageBuffer(parsed.preLnB, { label: "tclip-preln-b" });

    const upLinear = (
      mat: ParsedTclpQuantMatrix,
      bias: Float32Array,
      label: string,
    ): WebGpuLinearKernel => {
      const k =
        mat.kind === "q4"
          ? WebGpuLinearKernel.fromQ4(
              this.runner,
              {
                rows: mat.rows,
                cols: mat.cols,
                packed: mat.packed,
                scales: mat.scales,
                groupSize: mat.groupSize,
                bias,
              },
              label,
            )
          : WebGpuLinearKernel.fromQ8(
              this.runner,
              {
                rows: mat.rows,
                cols: mat.cols,
                data: mat.data,
                scales: mat.scales,
                bias,
              },
              label,
            );
      this.linearKernels.push(k);
      return k;
    };

    this.layers = parsed.layers.map((l, i) => ({
      ln1W: this.runner.uploadStorageBuffer(l.ln1W, { label: `tclip-l${i}-ln1w` }),
      ln1B: this.runner.uploadStorageBuffer(l.ln1B, { label: `tclip-l${i}-ln1b` }),
      q: upLinear(l.qW, l.qB, `tclip-l${i}-q`),
      k: upLinear(l.kW, l.kB, `tclip-l${i}-k`),
      v: upLinear(l.vW, l.vB, `tclip-l${i}-v`),
      o: upLinear(l.oW, l.oB, `tclip-l${i}-o`),
      ln2W: this.runner.uploadStorageBuffer(l.ln2W, { label: `tclip-l${i}-ln2w` }),
      ln2B: this.runner.uploadStorageBuffer(l.ln2B, { label: `tclip-l${i}-ln2b` }),
      fc1: upLinear(l.fc1W, l.fc1B, `tclip-l${i}-fc1`),
      fc2: upLinear(l.fc2W, l.fc2B, `tclip-l${i}-fc2`),
    }));

    this.postLnW = this.runner.uploadStorageBuffer(parsed.postLnW, { label: "tclip-postln-w" });
    this.postLnB = this.runner.uploadStorageBuffer(parsed.postLnB, { label: "tclip-postln-b" });
    this.visualProjBuf = this.runner.uploadStorageBuffer(parsed.visualProjW, {
      label: "tclip-vis-proj-w",
    });

    // Persistent fixed-resolution scratch & output buffers
    this.inChwBuf = this.runner.createStorageBuffer(3 * parsed.imageSize * parsed.imageSize * 4, {
      usage: GPU_COPY_DST,
      label: "tclip-in-chw",
    });
    this.patchOutBuf = this.runner.createStorageBuffer(d * nPatches * 4, {
      label: "tclip-patch-out",
    });
    this.tokensBuf = this.runner.createStorageBuffer(seqLen * d * 4, { label: "tclip-tokens" });
    this.normBuf = this.runner.createStorageBuffer(seqLen * d * 4, { label: "tclip-norm" });
    this.qBuf = this.runner.createStorageBuffer(seqLen * d * 4, { label: "tclip-q" });
    this.kBuf = this.runner.createStorageBuffer(seqLen * d * 4, { label: "tclip-k" });
    this.vBuf = this.runner.createStorageBuffer(seqLen * d * 4, { label: "tclip-v" });
    this.ctxBuf = this.runner.createStorageBuffer(seqLen * d * 4, { label: "tclip-ctx" });
    this.projBuf = this.runner.createStorageBuffer(seqLen * d * 4, { label: "tclip-proj" });
    this.midBuf = this.runner.createStorageBuffer(seqLen * parsed.visionIntermediate * 4, {
      label: "tclip-mid",
    });
    this.pooledBuf = this.runner.createStorageBuffer(d * 4, { label: "tclip-pooled" });
    this.embedBuf = this.runner.createStorageBuffer(parsed.projectionDim * 4, {
      usage: GPU_COPY_SRC,
      label: "tclip-embed",
    });
    this.readbackBuf = this.runner.createReadbackBuffer(parsed.projectionDim * 4, {
      label: "tclip-embed-rb",
    });

    // Static uniform buffers
    this.uConv = this.runner.createUniformBuffer(
      new Uint32Array([
        3,
        d,
        parsed.imageSize,
        parsed.imageSize,
        parsed.gridSize,
        parsed.gridSize,
        parsed.patchSize,
        parsed.patchSize,
        parsed.patchSize,
        parsed.patchSize,
        0,
        0,
        1,
        0,
        0,
        0,
      ]),
      { label: "tclip-u-conv" },
    );
    this.uPatchTok = this.runner.createUniformBuffer(new Uint32Array([d, nPatches, 0, 0]), {
      label: "tclip-u-patchtok",
    });

    const makeLnUniform = (rows: number, label: string): WebGpuBufferLike => {
      const ab = new ArrayBuffer(16);
      const dv = new DataView(ab);
      dv.setUint32(0, rows, true);
      dv.setUint32(4, d, true);
      dv.setFloat32(8, TCLP_LN_EPS, true);
      dv.setUint32(12, 0, true);
      return this.runner.createUniformBuffer(new Uint32Array(ab), { label });
    };
    this.uLnAll = makeLnUniform(seqLen, "tclip-u-ln-all");
    this.uLnCls = makeLnUniform(1, "tclip-u-ln-cls");

    const sdpaAb = new ArrayBuffer(32);
    const sdpaDv = new DataView(sdpaAb);
    sdpaDv.setUint32(0, seqLen, true);
    sdpaDv.setUint32(4, seqLen, true);
    sdpaDv.setUint32(8, parsed.visionHeads, true);
    sdpaDv.setUint32(12, parsed.visionHeads, true);
    sdpaDv.setUint32(16, hd, true);
    sdpaDv.setUint32(20, 0, true); // bidirectional ViT
    sdpaDv.setUint32(24, 0, true);
    sdpaDv.setFloat32(28, 1.0 / Math.sqrt(hd), true);
    this.uSdpa = this.runner.createUniformBuffer(new Uint32Array(sdpaAb), {
      label: "tclip-u-sdpa",
    });

    this.uAct = this.runner.createUniformBuffer(
      new Uint32Array([seqLen * parsed.visionIntermediate, 0, 0, 0]),
      { label: "tclip-u-act" },
    );
    this.uAdd = this.runner.createUniformBuffer(new Uint32Array([seqLen * d, d, 0, 0]), {
      label: "tclip-u-add",
    });
    this.uVisProj = this.runner.createUniformBuffer(
      new Uint32Array([1, parsed.projectionDim, d, 0]),
      { label: "tclip-u-visproj" },
    );

    const l2Ab = new ArrayBuffer(16);
    const l2Dv = new DataView(l2Ab);
    l2Dv.setUint32(0, parsed.projectionDim, true);
    l2Dv.setFloat32(4, TCLP_L2_EPS, true);
    l2Dv.setUint32(8, 0, true);
    l2Dv.setUint32(12, 0, true);
    this.uL2 = this.runner.createUniformBuffer(new Uint32Array(l2Ab), { label: "tclip-u-l2" });
  }

  /**
   * Creates a WebGPU TinyCLIP vision encoder by acquiring a GPU device (returns `null` if
   * WebGPU is unavailable), or from a caller-provided `GPUDevice`.
   */
  static async create(tclipBytes: Uint8Array): Promise<WebGpuTinyClipVisionEngine | null>;
  static async create(
    device: WebGpuDeviceLike,
    tclipBytes: Uint8Array,
  ): Promise<WebGpuTinyClipVisionEngine>;
  static async create(
    deviceOrBytes: WebGpuDeviceLike | Uint8Array,
    maybeBytes?: Uint8Array,
  ): Promise<WebGpuTinyClipVisionEngine | null> {
    if (deviceOrBytes instanceof Uint8Array) {
      try {
        const device = await acquireWebGpuDevice({ powerPreference: "high-performance" });
        const parsed = parseTclpVisionBinary(deviceOrBytes);
        return new WebGpuTinyClipVisionEngine(device, parsed, true);
      } catch {
        return null;
      }
    }
    if (!maybeBytes) {
      throw new Error("tclip: tclipBytes is required when passing a WebGPU device");
    }
    const parsed = parseTclpVisionBinary(maybeBytes);
    return new WebGpuTinyClipVisionEngine(deviceOrBytes, parsed, false);
  }

  /** Whether `.dispose()` has already been called. */
  get isDisposed(): boolean {
    return this.runner.isDisposed;
  }

  /**
   * Encodes an RGBA8 image (`width * height * 4` bytes, automatically bilinearly resized to
   * `imageSize × imageSize`) into a unit-L2-normalized `[embeddingDim]` embedding in a single
   * GPU command-buffer submission.
   */
  async encodeImageRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): Promise<Float32Array> {
    if (this.runner.isDisposed) {
      throw new Error("tclip: WebGpuTinyClipVisionEngine has been disposed");
    }
    const chw = preprocessRgbaToClipChw(rgba, width, height, this.imageSize);
    return this.encodeImageChw(chw);
  }

  /**
   * Encodes a CLIP-normalized `[3, imageSize, imageSize]` CHW `Float32Array` into a
   * unit-L2-normalized `[embeddingDim]` embedding in a single GPU submit.
   */
  async encodeImageChw(chw: Float32Array): Promise<Float32Array> {
    if (this.runner.isDisposed) {
      throw new Error("tclip: WebGpuTinyClipVisionEngine has been disposed");
    }
    const expected = 3 * this.imageSize * this.imageSize;
    if (chw.length < expected) {
      throw new RangeError(`tclip: chw buffer (${chw.length}) shorter than ${expected} floats`);
    }

    const d = this.visionHidden;
    const grid = this.gridSize;
    const nPatches = grid * grid;
    const seqLen = 1 + nPatches;

    const temps: WebGpuBufferLike[] = [];
    try {
      this.runner.writeBuffer(this.inChwBuf, chw.subarray(0, expected));
      const enc = this.runner.createCommandEncoder();

      // 1. PatchEmbed Conv2d(3 -> d, k=patch, s=patch, pad=0, no bias)
      this.runner.dispatch(
        enc,
        this.pipelines.conv,
        [
          this.uConv,
          this.inChwBuf,
          this.patchWeightBuf,
          this.zeroPatchBiasBuf,
          this.dummyBuf,
          this.patchOutBuf,
        ],
        Math.ceil(grid / 16),
        Math.ceil(grid / 16),
        d,
      );

      // 2. Prepend CLS + PosEmbed -> [seqLen, d]
      this.runner.dispatch(
        enc,
        this.pipelines.patchToTokens,
        [this.uPatchTok, this.clsPlusPosBuf, this.patchOutBuf, this.posPatchBuf, this.normBuf],
        Math.ceil(d / 16),
        Math.ceil(seqLen / 16),
        1,
      );

      // 3. Pre-LayerNorm -> tokensBuf
      this.runner.dispatch(
        enc,
        this.pipelines.layerNorm,
        [this.uLnAll, this.normBuf, this.preLnW, this.preLnB, this.tokensBuf],
        seqLen,
        1,
        1,
      );

      // 4. Bidirectional ViT encoder layers
      const addWg = Math.ceil((seqLen * d) / 256);
      const actWg = Math.ceil((seqLen * this.visionIntermediate) / 256);

      for (let i = 0; i < this.layers.length; i++) {
        const l = this.layers[i]!;
        this.runner.dispatch(
          enc,
          this.pipelines.layerNorm,
          [this.uLnAll, this.tokensBuf, l.ln1W, l.ln1B, this.normBuf],
          seqLen,
          1,
          1,
        );
        l.q.encodeForward(enc, this.normBuf, seqLen, this.qBuf, temps);
        l.k.encodeForward(enc, this.normBuf, seqLen, this.kBuf, temps);
        l.v.encodeForward(enc, this.normBuf, seqLen, this.vBuf, temps);
        this.runner.dispatch(
          enc,
          this.pipelines.sdpa,
          [this.uSdpa, this.qBuf, this.kBuf, this.vBuf, this.ctxBuf],
          seqLen,
          this.visionHeads,
          1,
        );
        l.o.encodeForward(enc, this.ctxBuf, seqLen, this.projBuf, temps);
        this.runner.dispatch(
          enc,
          this.pipelines.add,
          [this.uAdd, this.projBuf, this.dummyBuf, this.tokensBuf],
          addWg,
          1,
          1,
        );

        this.runner.dispatch(
          enc,
          this.pipelines.layerNorm,
          [this.uLnAll, this.tokensBuf, l.ln2W, l.ln2B, this.normBuf],
          seqLen,
          1,
          1,
        );
        l.fc1.encodeForward(enc, this.normBuf, seqLen, this.midBuf, temps);
        this.runner.dispatch(enc, this.pipelines.act, [this.uAct, this.midBuf], actWg, 1, 1);
        l.fc2.encodeForward(enc, this.midBuf, seqLen, this.projBuf, temps);
        this.runner.dispatch(
          enc,
          this.pipelines.add,
          [this.uAdd, this.projBuf, this.dummyBuf, this.tokensBuf],
          addWg,
          1,
          1,
        );
      }

      // 5. Post-LayerNorm on CLS token (row 0) -> pooledBuf[d]
      this.runner.dispatch(
        enc,
        this.pipelines.layerNorm,
        [this.uLnCls, this.tokensBuf, this.postLnW, this.postLnB, this.pooledBuf],
        1,
        1,
        1,
      );

      // 6. Visual Projection [1, d] x [projDim, d]^T -> embedBuf[projDim] + L2 Normalize
      this.runner.dispatch(
        enc,
        this.pipelines.linearF32,
        [this.uVisProj, this.pooledBuf, this.visualProjBuf, this.embedBuf],
        Math.ceil(this.embeddingDim / 16),
        1,
        1,
      );
      this.runner.dispatch(enc, this.pipelines.l2Norm, [this.uL2, this.embedBuf], 1, 1, 1);

      const raw = await this.runner.submitAndReadback(
        enc,
        this.embedBuf,
        this.readbackBuf,
        this.embeddingDim * 4,
      );
      return new Float32Array(raw);
    } finally {
      for (const b of temps) b.destroy();
    }
  }

  /** Releases all persistent GPU buffers (and destroys the device if owned). */
  dispose(): void {
    for (const k of this.linearKernels) {
      k.dispose();
    }
    this.linearKernels.length = 0;
    this.runner.dispose();
  }
}
