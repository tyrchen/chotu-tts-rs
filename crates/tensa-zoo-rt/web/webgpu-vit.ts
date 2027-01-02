/**
 * Zero-dependency WebGPU Compute ViT Transformer & Depth Anything V2 Small (`DPT2` v1)
 * engine for `tensa-zoo`.
 *
 * Parses the exact `DPT2` v1 binary checkpoint (`Q4Group64` / `Int8` ViT weights + `Fp16` /
 * `Int8` DPT neck/head convs) matching `models/depth-anything/core/src/engine.rs` byte-for-byte,
 * uploads quantized ViT projections + conv weights once to GPU storage buffers, and executes
 * PatchEmbed + PosEmbed + 12-layer DINOv2 ViT-Small + 4-stage DPT Neck & Depth Head in a single
 * GPU command buffer submission with zero intermediate CPU readbacks and zero buffer leaks.
 */

import { f16BitsToF32 } from "./pack-utils";
import { WGSL_CONV2D_FUSED } from "./webgpu";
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
  type WebGpuCommandEncoderLike,
  type WebGpuComputePipelineLike,
  type WebGpuDeviceLike,
} from "./webgpu-runner";

const DPT2_MAGIC = [0x44, 0x50, 0x54, 0x32] as const; // "DPT2"
const DPT2_VERSION = 1;
const DPT2_LN_EPS = 1e-6;
const DPT2_Q4_GROUP_SIZE = 64;
const DPT2_NECK_HIDDEN = [48, 96, 192, 384] as const;
const DPT2_OUT_LAYER_INDICES = [2, 5, 8, 11] as const;

// ---------------------------------------------------------------------------
// 1. Compact ViT + DPT Auxiliary WGSL Compute Shaders
// ---------------------------------------------------------------------------

/**
 * Prepends `cls_plus_pos[D]` and transposes `patch_chw[D, P] + pos_patch_chw[D, P]` into
 * `[1 + P, D]` token matrix layout for DINOv2 ViT encoder blocks.
 */
export const WGSL_PATCH_TO_TOKENS_F32 = /* wgsl */ `
struct PatchTokParams { hidden: u32, n_patches: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: PatchTokParams;
@group(0) @binding(1) var<storage, read> cls_plus_pos: array<f32>;
@group(0) @binding(2) var<storage, read> patch_chw: array<f32>;
@group(0) @binding(3) var<storage, read> pos_patch_chw: array<f32>;
@group(0) @binding(4) var<storage, read_write> tokens: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let t = gid.y;
  if (c >= p.hidden || t > p.n_patches) { return; }
  if (t == 0u) {
    tokens[c] = cls_plus_pos[c];
  } else {
    let idx = c * p.n_patches + (t - 1u);
    tokens[t * p.hidden + c] = patch_chw[idx] + pos_patch_chw[idx];
  }
}
`;

/**
 * In-place residual add with optional per-channel LayerScale gamma:
 * `dst[i] += has_gamma ? src[i] * gamma[i % dim] : src[i]`.
 */
export const WGSL_LAYERSCALE_ADD_F32 = /* wgsl */ `
struct LsParams { len: u32, dim: u32, has_gamma: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> p: LsParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.len) { return; }
  if (p.has_gamma != 0u) {
    dst[i] = fma(src[i], gamma[i % p.dim], dst[i]);
  } else {
    dst[i] = dst[i] + src[i];
  }
}
`;

/** Drops the leading CLS token from `[1 + P, D]` tokens and transposes into `[D, P]` CHW. */
export const WGSL_TOKENS_TO_CHW_F32 = /* wgsl */ `
struct TokChwParams { hidden: u32, n_patches: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: TokChwParams;
@group(0) @binding(1) var<storage, read> tokens: array<f32>;
@group(0) @binding(2) var<storage, read_write> chw: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let patch_idx = gid.y;
  if (c >= p.hidden || patch_idx >= p.n_patches) { return; }
  chw[c * p.n_patches + patch_idx] = tokens[(1u + patch_idx) * p.hidden + c];
}
`;

/** 2D transposed convolution matching `conv_transpose_2d_f32` (`weight: [in_c, out_c, kh, kw]`). */
export const WGSL_CONV_TRANSPOSE_2D_F32 = /* wgsl */ `
struct DeconvParams {
  in_c: u32, out_c: u32, in_h: u32, in_w: u32,
  out_h: u32, out_w: u32, kh: u32, kw: u32,
  sh: u32, sw: u32, ph: u32, pw: u32,
};
@group(0) @binding(0) var<uniform> p: DeconvParams;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let oc = gid.z;
  if (ox >= p.out_w || oy >= p.out_h || oc >= p.out_c) { return; }

  let in_hw = p.in_h * p.in_w;
  let k_hw = p.kh * p.kw;
  let hy = oy + p.ph;
  let wx = ox + p.pw;
  var acc: f32 = bias[oc];

  for (var ky: u32 = 0u; ky < p.kh; ky++) {
    if (hy < ky || ((hy - ky) % p.sh) != 0u) { continue; }
    let iy = (hy - ky) / p.sh;
    if (iy >= p.in_h) { continue; }
    for (var kx: u32 = 0u; kx < p.kw; kx++) {
      if (wx < kx || ((wx - kx) % p.sw) != 0u) { continue; }
      let ix = (wx - kx) / p.sw;
      if (ix >= p.in_w) { continue; }
      let k_off = ky * p.kw + kx;
      let in_pix = iy * p.in_w + ix;
      for (var ic: u32 = 0u; ic < p.in_c; ic++) {
        let w_idx = (ic * p.out_c + oc) * k_hw + k_off;
        acc = fma(inp[ic * in_hw + in_pix], weight[w_idx], acc);
      }
    }
  }

  out[oc * p.out_h * p.out_w + oy * p.out_w + ox] = acc;
}
`;

/** 2D CHW bilinear resize supporting both `pytorch_half_pixel` (`mode=0`) and `align_corners` (`mode=1`). */
export const WGSL_BILINEAR_RESIZE_MODE_F32 = /* wgsl */ `
struct ResizeModeParams {
  channels: u32, in_h: u32, in_w: u32, out_h: u32,
  out_w: u32, align_corners: u32, _p0: u32, _p1: u32,
};
@group(0) @binding(0) var<uniform> p: ResizeModeParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let c = gid.z;
  if (ox >= p.out_w || oy >= p.out_h || c >= p.channels) { return; }

  var sy: f32 = 0.0;
  var sx: f32 = 0.0;
  if (p.align_corners != 0u) {
    sy = select(0.0, f32(oy) * f32(p.in_h - 1u) / f32(p.out_h - 1u), p.out_h > 1u && p.in_h > 1u);
    sx = select(0.0, f32(ox) * f32(p.in_w - 1u) / f32(p.out_w - 1u), p.out_w > 1u && p.in_w > 1u);
  } else {
    sy = select(0.0, clamp((f32(oy) + 0.5) * f32(p.in_h) / f32(p.out_h) - 0.5, 0.0, f32(p.in_h - 1u)), p.out_h > 1u);
    sx = select(0.0, clamp((f32(ox) + 0.5) * f32(p.in_w) / f32(p.out_w) - 0.5, 0.0, f32(p.in_w - 1u)), p.out_w > 1u);
  }

  let y0 = u32(floor(sy));
  let x0 = u32(floor(sx));
  let y1 = min(y0 + 1u, p.in_h - 1u);
  let x1 = min(x0 + 1u, p.in_w - 1u);
  let wy = sy - f32(y0);
  let wx = sx - f32(x0);

  let base = c * p.in_h * p.in_w;
  let top = mix(src[base + y0 * p.in_w + x0], src[base + y0 * p.in_w + x1], wx);
  let bot = mix(src[base + y1 * p.in_w + x0], src[base + y1 * p.in_w + x1], wx);
  dst[c * p.out_h * p.out_w + oy * p.out_w + ox] = mix(top, bot, wy);
}
`;

/** Out-of-place ReLU for DPT pre-activation residual blocks. */
export const WGSL_RELU_F32 = /* wgsl */ `
struct ReluParams { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> p: ReluParams;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.len) { return; }
  out[i] = max(inp[i], 0.0);
}
`;

export const WEBGPU_VIT_WGSL_SHADERS = {
  patchToTokensF32: WGSL_PATCH_TO_TOKENS_F32,
  layerScaleAddF32: WGSL_LAYERSCALE_ADD_F32,
  tokensToChwF32: WGSL_TOKENS_TO_CHW_F32,
  convTranspose2dF32: WGSL_CONV_TRANSPOSE_2D_F32,
  bilinearResizeModeF32: WGSL_BILINEAR_RESIZE_MODE_F32,
  reluF32: WGSL_RELU_F32,
} as const;

// ---------------------------------------------------------------------------
// 2. Bit-Exact `DPT2` v1 Binary Checkpoint Parser
// ---------------------------------------------------------------------------

/** Quantization precision for ViT linear weights inside a `.dpt` checkpoint. */
export type DptVitPrecision = "i8" | "q4";

/** Storage precision for DPT neck/head convolution weights inside a `.dpt` checkpoint. */
export type DptConvPrecision = "fp16" | "i8";

/** Compact quantized ViT linear weight matrix ready for direct GPU upload. */
export type ParsedDptQuantMatrix =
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

/** Decoded 2D convolution layer (`[outC, inC, k, k]` + optional `[outC]` bias). */
export interface ParsedDptConvLayer {
  readonly inC: number;
  readonly outC: number;
  readonly k: number;
  readonly stride: number;
  readonly pad: number;
  readonly weight: Float32Array;
  readonly bias: Float32Array | null;
}

/** Decoded 2D transposed convolution layer (`[inC, outC, k, k]` + `[outC]` bias). */
export interface ParsedDptDeconvLayer {
  readonly inC: number;
  readonly outC: number;
  readonly k: number;
  readonly stride: number;
  readonly pad: number;
  readonly weight: Float32Array;
  readonly bias: Float32Array;
}

/** Decoded DINOv2 ViT encoder block with Pre-LN, QKV/O, MLP, and LayerScale gammas. */
export interface ParsedDptBlock {
  readonly norm1W: Float32Array;
  readonly norm1B: Float32Array;
  readonly qW: ParsedDptQuantMatrix;
  readonly qB: Float32Array;
  readonly kW: ParsedDptQuantMatrix;
  readonly kB: Float32Array;
  readonly vW: ParsedDptQuantMatrix;
  readonly vB: Float32Array;
  readonly oW: ParsedDptQuantMatrix;
  readonly oB: Float32Array;
  readonly ls1: Float32Array;
  readonly norm2W: Float32Array;
  readonly norm2B: Float32Array;
  readonly fc1W: ParsedDptQuantMatrix;
  readonly fc1B: Float32Array;
  readonly fc2W: ParsedDptQuantMatrix;
  readonly fc2B: Float32Array;
  readonly ls2: Float32Array;
}

/** Decoded DPT pre-activation residual unit. */
export interface ParsedDptResUnit {
  readonly conv1: ParsedDptConvLayer;
  readonly conv2: ParsedDptConvLayer;
}

/** Decoded DPT feature fusion stage. */
export interface ParsedDptFusionLayer {
  readonly res1: ParsedDptResUnit | null;
  readonly res2: ParsedDptResUnit;
  readonly projection: ParsedDptConvLayer;
}

/** Fully parsed `DPT2` v1 checkpoint matching `models/depth-anything/core/src/engine.rs`. */
export interface ParsedDpt2Weights {
  readonly version: number;
  readonly vitPrecision: DptVitPrecision;
  readonly convPrecision: DptConvPrecision;
  readonly hidden: number;
  readonly numLayers: number;
  readonly numHeads: number;
  readonly mlpDim: number;
  readonly patchSize: number;
  readonly posGrid: number;
  readonly fusionHidden: number;
  readonly headHidden: number;
  readonly clsToken: Float32Array;
  readonly posCls: Float32Array;
  readonly posPatchChw: Float32Array;
  readonly patchProj: ParsedDptConvLayer;
  readonly blocks: ReadonlyArray<ParsedDptBlock>;
  readonly backboneLnW: Float32Array;
  readonly backboneLnB: Float32Array;
  readonly reassembleProj: readonly [
    ParsedDptConvLayer,
    ParsedDptConvLayer,
    ParsedDptConvLayer,
    ParsedDptConvLayer,
  ];
  readonly reassembleDeconv0: ParsedDptDeconvLayer;
  readonly reassembleDeconv1: ParsedDptDeconvLayer;
  readonly reassembleDown3: ParsedDptConvLayer;
  readonly neckConvs: readonly [
    ParsedDptConvLayer,
    ParsedDptConvLayer,
    ParsedDptConvLayer,
    ParsedDptConvLayer,
  ];
  readonly fusionLayers: readonly [
    ParsedDptFusionLayer,
    ParsedDptFusionLayer,
    ParsedDptFusionLayer,
    ParsedDptFusionLayer,
  ];
  readonly headConv1: ParsedDptConvLayer;
  readonly headConv2: ParsedDptConvLayer;
  readonly headConv3: ParsedDptConvLayer;
}

/**
 * Parses a Depth Anything V2 Small `DPT2` v1 binary checkpoint (`Q4Group64` / `Int8` ViT +
 * `Fp16` / `Int8` convs) matching `models/depth-anything/core/src/engine.rs` byte-for-byte.
 */
export function parseDpt2Binary(bytes: Uint8Array): ParsedDpt2Weights {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 0;

  const check = (n: number) => {
    if (n < 0 || pos + n > bytes.byteLength) {
      throw new Error("dpt: truncated binary");
    }
  };
  const readU16 = (): number => {
    check(2);
    const v = view.getUint16(pos, true);
    pos += 2;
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

  check(28);
  if (
    bytes[0] !== DPT2_MAGIC[0] ||
    bytes[1] !== DPT2_MAGIC[1] ||
    bytes[2] !== DPT2_MAGIC[2] ||
    bytes[3] !== DPT2_MAGIC[3]
  ) {
    throw new Error("dpt: invalid magic header");
  }
  pos = 4;

  const version = readU16();
  if (version !== DPT2_VERSION) {
    throw new Error(`dpt: unsupported format version ${version}`);
  }
  const vitPrecCode = readU16();
  const vitPrecision: DptVitPrecision =
    vitPrecCode === 2
      ? "i8"
      : vitPrecCode === 3
        ? "q4"
        : (() => {
            throw new Error(`dpt: unknown ViT weight precision ${vitPrecCode}`);
          })();

  const convPrecCode = readU16();
  const convPrecision: DptConvPrecision =
    convPrecCode === 1
      ? "fp16"
      : convPrecCode === 2
        ? "i8"
        : (() => {
            throw new Error(`dpt: unknown conv weight precision ${convPrecCode}`);
          })();

  const hidden = readU16();
  const numLayers = readU16();
  const numHeads = readU16();
  const mlpDim = readU16();
  const patchSize = readU16();
  const posGrid = readU16();
  const fusionHidden = readU16();
  const headHidden = readU16();
  readU16(); // reserved

  if (
    hidden === 0 ||
    numHeads === 0 ||
    hidden % numHeads !== 0 ||
    numLayers !== 12 ||
    patchSize === 0 ||
    posGrid === 0 ||
    fusionHidden === 0 ||
    headHidden === 0
  ) {
    throw new Error("dpt: invalid model architecture header");
  }

  const readQuantMatrix = (rows: number, cols: number): ParsedDptQuantMatrix => {
    if (vitPrecision === "i8") {
      const scales = readF16VecAsF32(rows);
      const raw = takeBytes(rows * cols);
      const data = new Int8Array(raw.length);
      for (let i = 0; i < raw.length; i++) {
        const b = raw[i]!;
        data[i] = b > 127 ? b - 256 : b;
      }
      return { kind: "q8", rows, cols, scales, data };
    }
    const groupsPerRow = Math.ceil(cols / DPT2_Q4_GROUP_SIZE);
    const scales = readF16VecAsF32(rows * groupsPerRow);
    const packed = takeBytes(rows * (cols >>> 1));
    return {
      kind: "q4",
      rows,
      cols,
      groupSize: DPT2_Q4_GROUP_SIZE,
      scales,
      packed: new Uint8Array(packed),
    };
  };

  const readConvMatrix = (rows: number, cols: number): Float32Array => {
    const total = rows * cols;
    if (convPrecision === "fp16") {
      return readF16VecAsF32(total);
    }
    const scales = readF16VecAsF32(rows);
    const raw = takeBytes(total);
    const out = new Float32Array(total);
    for (let r = 0; r < rows; r++) {
      const sc = scales[r]!;
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const b = raw[off + c]!;
        out[off + c] = (b > 127 ? b - 256 : b) * sc;
      }
    }
    return out;
  };

  const readConv = (
    outC: number,
    inC: number,
    k: number,
    stride: number,
    pad: number,
    hasBias: boolean,
  ): ParsedDptConvLayer => ({
    inC,
    outC,
    k,
    stride,
    pad,
    weight: readConvMatrix(outC, inC * k * k),
    bias: hasBias ? readF32Vec(outC) : null,
  });

  const readDeconv = (
    inC: number,
    outC: number,
    k: number,
    stride: number,
    pad: number,
  ): ParsedDptDeconvLayer => ({
    inC,
    outC,
    k,
    stride,
    pad,
    weight: readConvMatrix(inC, outC * k * k),
    bias: readF32Vec(outC),
  });

  const readResUnit = (channels: number): ParsedDptResUnit => ({
    conv1: readConv(channels, channels, 3, 1, 1, true),
    conv2: readConv(channels, channels, 3, 1, 1, true),
  });

  const readFusionLayer = (channels: number, hasRes1: boolean): ParsedDptFusionLayer => ({
    res1: hasRes1 ? readResUnit(channels) : null,
    res2: readResUnit(channels),
    projection: readConv(channels, channels, 1, 1, 0, true),
  });

  // Backbone embeddings
  const clsToken = readF32Vec(hidden);
  const posPatches = posGrid * posGrid;
  const posRaw = readF16VecAsF32((posPatches + 1) * hidden);
  const posCls = posRaw.slice(0, hidden);
  const posPatchChw = new Float32Array(hidden * posPatches);
  for (let p = 0; p < posPatches; p++) {
    const tokOff = (1 + p) * hidden;
    for (let c = 0; c < hidden; c++) {
      posPatchChw[c * posPatches + p] = posRaw[tokOff + c]!;
    }
  }
  const patchProj = readConv(hidden, 3, patchSize, patchSize, 0, true);

  // 12 DINOv2 encoder blocks
  const blocks: ParsedDptBlock[] = [];
  for (let i = 0; i < numLayers; i++) {
    const norm1W = readF32Vec(hidden);
    const norm1B = readF32Vec(hidden);
    const qW = readQuantMatrix(hidden, hidden);
    const qB = readF32Vec(hidden);
    const kW = readQuantMatrix(hidden, hidden);
    const kB = readF32Vec(hidden);
    const vW = readQuantMatrix(hidden, hidden);
    const vB = readF32Vec(hidden);
    const oW = readQuantMatrix(hidden, hidden);
    const oB = readF32Vec(hidden);
    const ls1 = readF32Vec(hidden);
    const norm2W = readF32Vec(hidden);
    const norm2B = readF32Vec(hidden);
    const fc1W = readQuantMatrix(mlpDim, hidden);
    const fc1B = readF32Vec(mlpDim);
    const fc2W = readQuantMatrix(hidden, mlpDim);
    const fc2B = readF32Vec(hidden);
    const ls2 = readF32Vec(hidden);
    blocks.push({
      norm1W,
      norm1B,
      qW,
      qB,
      kW,
      kB,
      vW,
      vB,
      oW,
      oB,
      ls1,
      norm2W,
      norm2B,
      fc1W,
      fc1B,
      fc2W,
      fc2B,
      ls2,
    });
  }

  const backboneLnW = readF32Vec(hidden);
  const backboneLnB = readF32Vec(hidden);

  // DPT Neck: Reassemble
  const proj0 = readConv(DPT2_NECK_HIDDEN[0], hidden, 1, 1, 0, true);
  const reassembleDeconv0 = readDeconv(DPT2_NECK_HIDDEN[0], DPT2_NECK_HIDDEN[0], 4, 4, 0);
  const proj1 = readConv(DPT2_NECK_HIDDEN[1], hidden, 1, 1, 0, true);
  const reassembleDeconv1 = readDeconv(DPT2_NECK_HIDDEN[1], DPT2_NECK_HIDDEN[1], 2, 2, 0);
  const proj2 = readConv(DPT2_NECK_HIDDEN[2], hidden, 1, 1, 0, true);
  const proj3 = readConv(DPT2_NECK_HIDDEN[3], hidden, 1, 1, 0, true);
  const reassembleDown3 = readConv(DPT2_NECK_HIDDEN[3], DPT2_NECK_HIDDEN[3], 3, 2, 1, true);

  // DPT Neck: Scratch Convs (no bias)
  const nc0 = readConv(fusionHidden, DPT2_NECK_HIDDEN[0], 3, 1, 1, false);
  const nc1 = readConv(fusionHidden, DPT2_NECK_HIDDEN[1], 3, 1, 1, false);
  const nc2 = readConv(fusionHidden, DPT2_NECK_HIDDEN[2], 3, 1, 1, false);
  const nc3 = readConv(fusionHidden, DPT2_NECK_HIDDEN[3], 3, 1, 1, false);

  // DPT Neck: 4-Stage Fusion
  const fl0 = readFusionLayer(fusionHidden, false);
  const fl1 = readFusionLayer(fusionHidden, true);
  const fl2 = readFusionLayer(fusionHidden, true);
  const fl3 = readFusionLayer(fusionHidden, true);

  // DPT Depth Estimation Head
  const headConv1 = readConv(headHidden, fusionHidden, 3, 1, 1, true);
  const headConv2 = readConv(headHidden, headHidden, 3, 1, 1, true);
  const headConv3 = readConv(1, headHidden, 1, 1, 0, true);

  if (pos !== bytes.byteLength) {
    throw new Error(`dpt: unexpected trailing bytes (${bytes.byteLength - pos})`);
  }

  return {
    version,
    vitPrecision,
    convPrecision,
    hidden,
    numLayers,
    numHeads,
    mlpDim,
    patchSize,
    posGrid,
    fusionHidden,
    headHidden,
    clsToken,
    posCls,
    posPatchChw,
    patchProj,
    blocks,
    backboneLnW,
    backboneLnB,
    reassembleProj: [proj0, proj1, proj2, proj3],
    reassembleDeconv0,
    reassembleDeconv1,
    reassembleDown3,
    neckConvs: [nc0, nc1, nc2, nc3],
    fusionLayers: [fl0, fl1, fl2, fl3],
    headConv1,
    headConv2,
    headConv3,
  };
}

// ---------------------------------------------------------------------------
// 3. PyTorch Bicubic 2D CHW Resize (for Position Embedding Interpolation)
// ---------------------------------------------------------------------------

function cubicWeight(x: number): number {
  const a = -0.75;
  const ax = Math.abs(x);
  if (ax <= 1.0) return ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0;
  if (ax < 2.0) return ((a * ax - 5.0 * a) * ax + 8.0 * a) * ax - 4.0 * a;
  return 0.0;
}

function bicubicResize2dChw(
  src: Float32Array,
  channels: number,
  inH: number,
  inW: number,
  outH: number,
  outW: number,
): Float32Array {
  const out = new Float32Array(channels * outH * outW);
  const inHw = inH * inW;
  const outHw = outH * outW;

  const yIdx = new Int32Array(outH * 4);
  const yWt = new Float32Array(outH * 4);
  for (let oy = 0; oy < outH; oy++) {
    const sy = ((oy + 0.5) * inH) / outH - 0.5;
    const y0 = Math.floor(sy);
    const wy = sy - y0;
    let sum = 0;
    for (let m = 0; m < 4; m++) {
      const k = m - 1;
      yIdx[oy * 4 + m] = Math.max(0, Math.min(inH - 1, y0 + k));
      const w = cubicWeight(wy - k);
      yWt[oy * 4 + m] = w;
      sum += w;
    }
    const inv = sum !== 0 ? 1 / sum : 1;
    for (let m = 0; m < 4; m++) yWt[oy * 4 + m]! *= inv;
  }

  const xIdx = new Int32Array(outW * 4);
  const xWt = new Float32Array(outW * 4);
  for (let ox = 0; ox < outW; ox++) {
    const sx = ((ox + 0.5) * inW) / outW - 0.5;
    const x0 = Math.floor(sx);
    const wx = sx - x0;
    let sum = 0;
    for (let n = 0; n < 4; n++) {
      const k = n - 1;
      xIdx[ox * 4 + n] = Math.max(0, Math.min(inW - 1, x0 + k));
      const w = cubicWeight(wx - k);
      xWt[ox * 4 + n] = w;
      sum += w;
    }
    const inv = sum !== 0 ? 1 / sum : 1;
    for (let n = 0; n < 4; n++) xWt[ox * 4 + n]! *= inv;
  }

  for (let c = 0; c < channels; c++) {
    const sBase = c * inHw;
    const dBase = c * outHw;
    for (let oy = 0; oy < outH; oy++) {
      const yi0 = yIdx[oy * 4]! * inW;
      const yi1 = yIdx[oy * 4 + 1]! * inW;
      const yi2 = yIdx[oy * 4 + 2]! * inW;
      const yi3 = yIdx[oy * 4 + 3]! * inW;
      const wy0 = yWt[oy * 4]!;
      const wy1 = yWt[oy * 4 + 1]!;
      const wy2 = yWt[oy * 4 + 2]!;
      const wy3 = yWt[oy * 4 + 3]!;
      const dRow = dBase + oy * outW;

      for (let ox = 0; ox < outW; ox++) {
        const xi0 = xIdx[ox * 4]!;
        const xi1 = xIdx[ox * 4 + 1]!;
        const xi2 = xIdx[ox * 4 + 2]!;
        const xi3 = xIdx[ox * 4 + 3]!;
        const wx0 = xWt[ox * 4]!;
        const wx1 = xWt[ox * 4 + 1]!;
        const wx2 = xWt[ox * 4 + 2]!;
        const wx3 = xWt[ox * 4 + 3]!;

        const r0 =
          src[sBase + yi0 + xi0]! * wx0 +
          src[sBase + yi0 + xi1]! * wx1 +
          src[sBase + yi0 + xi2]! * wx2 +
          src[sBase + yi0 + xi3]! * wx3;
        const r1 =
          src[sBase + yi1 + xi0]! * wx0 +
          src[sBase + yi1 + xi1]! * wx1 +
          src[sBase + yi1 + xi2]! * wx2 +
          src[sBase + yi1 + xi3]! * wx3;
        const r2 =
          src[sBase + yi2 + xi0]! * wx0 +
          src[sBase + yi2 + xi1]! * wx1 +
          src[sBase + yi2 + xi2]! * wx2 +
          src[sBase + yi2 + xi3]! * wx3;
        const r3 =
          src[sBase + yi3 + xi0]! * wx0 +
          src[sBase + yi3 + xi1]! * wx1 +
          src[sBase + yi3 + xi2]! * wx2 +
          src[sBase + yi3 + xi3]! * wx3;

        out[dRow + ox] = r0 * wy0 + r1 * wy1 + r2 * wy2 + r3 * wy3;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 4. Complete WebGPU Depth Anything V2 Small Engine (Single-Submit Pipeline)
// ---------------------------------------------------------------------------

interface GpuConv {
  readonly meta: ParsedDptConvLayer;
  readonly weight: WebGpuBufferLike;
  readonly bias: WebGpuBufferLike;
}

interface GpuDeconv {
  readonly meta: ParsedDptDeconvLayer;
  readonly weight: WebGpuBufferLike;
  readonly bias: WebGpuBufferLike;
}

interface GpuResUnit {
  readonly conv1: GpuConv;
  readonly conv2: GpuConv;
}

interface GpuFusionLayer {
  readonly res1: GpuResUnit | null;
  readonly res2: GpuResUnit;
  readonly projection: GpuConv;
}

interface GpuVitBlock {
  readonly norm1W: WebGpuBufferLike;
  readonly norm1B: WebGpuBufferLike;
  readonly q: WebGpuLinearKernel;
  readonly k: WebGpuLinearKernel;
  readonly v: WebGpuLinearKernel;
  readonly o: WebGpuLinearKernel;
  readonly ls1: WebGpuBufferLike;
  readonly norm2W: WebGpuBufferLike;
  readonly norm2B: WebGpuBufferLike;
  readonly fc1: WebGpuLinearKernel;
  readonly fc2: WebGpuLinearKernel;
  readonly ls2: WebGpuBufferLike;
}

/**
 * Full WebGPU Compute engine for `Depth-Anything-V2-Small` (12-layer DINOv2 ViT-Small
 * with native Q4 Group-64 / INT8 GPU linear kernels + 4-stage DPT neck & depth head).
 *
 * Uploads all quantized ViT and DPT weights once at load time, executes the entire model
 * in a single GPU command encoder submission with zero intermediate CPU readbacks, and
 * releases every GPU buffer on `.dispose()`.
 */
export class WebGpuDepthAnythingEngine {
  public readonly patchSize: number;
  public readonly hidden: number;
  public readonly numLayers: number;
  public readonly numHeads: number;
  public readonly mlpDim: number;
  public readonly posGrid: number;
  public readonly vitPrecision: DptVitPrecision;
  public readonly convPrecision: DptConvPrecision;

  private readonly runner: WebGpuRunner;
  private readonly dummyBuf: WebGpuBufferLike;
  private readonly pipelines: {
    conv: WebGpuComputePipelineLike;
    deconv: WebGpuComputePipelineLike;
    resize: WebGpuComputePipelineLike;
    relu: WebGpuComputePipelineLike;
    patchToTokens: WebGpuComputePipelineLike;
    tokensToChw: WebGpuComputePipelineLike;
    layerNorm: WebGpuComputePipelineLike;
    gelu: WebGpuComputePipelineLike;
    sdpa: WebGpuComputePipelineLike;
    lsAdd: WebGpuComputePipelineLike;
  };

  private readonly posPatchChwCpu: Float32Array;
  private readonly clsPlusPosBuf: WebGpuBufferLike;
  private readonly posPatchNativeBuf: WebGpuBufferLike;
  private readonly patchProj: GpuConv;
  private readonly blocks: GpuVitBlock[];
  private readonly backboneLnW: WebGpuBufferLike;
  private readonly backboneLnB: WebGpuBufferLike;
  private readonly reassembleProj: [GpuConv, GpuConv, GpuConv, GpuConv];
  private readonly reassembleDeconv0: GpuDeconv;
  private readonly reassembleDeconv1: GpuDeconv;
  private readonly reassembleDown3: GpuConv;
  private readonly neckConvs: [GpuConv, GpuConv, GpuConv, GpuConv];
  private readonly fusionLayers: [GpuFusionLayer, GpuFusionLayer, GpuFusionLayer, GpuFusionLayer];
  private readonly headConv1: GpuConv;
  private readonly headConv2: GpuConv;
  private readonly headConv3: GpuConv;
  private readonly linearKernels: WebGpuLinearKernel[] = [];

  private constructor(
    device: WebGpuDeviceLike,
    parsed: ParsedDpt2Weights,
    ownsDevice: boolean,
  ) {
    this.runner = new WebGpuRunner(device, ownsDevice);
    this.patchSize = parsed.patchSize;
    this.hidden = parsed.hidden;
    this.numLayers = parsed.numLayers;
    this.numHeads = parsed.numHeads;
    this.mlpDim = parsed.mlpDim;
    this.posGrid = parsed.posGrid;
    this.vitPrecision = parsed.vitPrecision;
    this.convPrecision = parsed.convPrecision;
    this.posPatchChwCpu = parsed.posPatchChw;

    this.pipelines = {
      conv: this.runner.createComputePipeline(WGSL_CONV2D_FUSED, "dpt-conv2d-fused"),
      deconv: this.runner.createComputePipeline(WGSL_CONV_TRANSPOSE_2D_F32, "dpt-deconv2d"),
      resize: this.runner.createComputePipeline(WGSL_BILINEAR_RESIZE_MODE_F32, "dpt-resize"),
      relu: this.runner.createComputePipeline(WGSL_RELU_F32, "dpt-relu"),
      patchToTokens: this.runner.createComputePipeline(
        WGSL_PATCH_TO_TOKENS_F32,
        "dpt-patch-to-tokens",
      ),
      tokensToChw: this.runner.createComputePipeline(WGSL_TOKENS_TO_CHW_F32, "dpt-tokens-to-chw"),
      layerNorm: this.runner.createComputePipeline(WGSL_LAYERNORM_F32, "dpt-layernorm"),
      gelu: this.runner.createComputePipeline(WGSL_GELU_F32, "dpt-gelu"),
      sdpa: this.runner.createComputePipeline(WGSL_MHA_SDPA_F32, "dpt-mha-sdpa"),
      lsAdd: this.runner.createComputePipeline(WGSL_LAYERSCALE_ADD_F32, "dpt-layerscale-add"),
    };

    this.dummyBuf = this.runner.uploadStorageBuffer(new Float32Array(4));

    const clsPlusPos = new Float32Array(parsed.hidden);
    for (let i = 0; i < parsed.hidden; i++) {
      clsPlusPos[i] = parsed.clsToken[i]! + parsed.posCls[i]!;
    }
    this.clsPlusPosBuf = this.runner.uploadStorageBuffer(clsPlusPos);
    this.posPatchNativeBuf = this.runner.uploadStorageBuffer(parsed.posPatchChw);

    const upConv = (c: ParsedDptConvLayer): GpuConv => ({
      meta: c,
      weight: this.runner.uploadStorageBuffer(c.weight),
      bias: this.runner.uploadStorageBuffer(c.bias ?? new Float32Array(c.outC)),
    });
    const upDeconv = (d: ParsedDptDeconvLayer): GpuDeconv => ({
      meta: d,
      weight: this.runner.uploadStorageBuffer(d.weight),
      bias: this.runner.uploadStorageBuffer(d.bias),
    });
    const upRes = (u: ParsedDptResUnit): GpuResUnit => ({
      conv1: upConv(u.conv1),
      conv2: upConv(u.conv2),
    });
    const upFusion = (f: ParsedDptFusionLayer): GpuFusionLayer => ({
      res1: f.res1 ? upRes(f.res1) : null,
      res2: upRes(f.res2),
      projection: upConv(f.projection),
    });
    const upLinear = (
      mat: ParsedDptQuantMatrix,
      bias: Float32Array,
      label: string,
    ): WebGpuLinearKernel => {
      const kernel =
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
      this.linearKernels.push(kernel);
      return kernel;
    };

    this.patchProj = upConv(parsed.patchProj);
    this.blocks = parsed.blocks.map((blk, i) => ({
      norm1W: this.runner.uploadStorageBuffer(blk.norm1W),
      norm1B: this.runner.uploadStorageBuffer(blk.norm1B),
      q: upLinear(blk.qW, blk.qB, `vit-b${i}-q`),
      k: upLinear(blk.kW, blk.kB, `vit-b${i}-k`),
      v: upLinear(blk.vW, blk.vB, `vit-b${i}-v`),
      o: upLinear(blk.oW, blk.oB, `vit-b${i}-o`),
      ls1: this.runner.uploadStorageBuffer(blk.ls1),
      norm2W: this.runner.uploadStorageBuffer(blk.norm2W),
      norm2B: this.runner.uploadStorageBuffer(blk.norm2B),
      fc1: upLinear(blk.fc1W, blk.fc1B, `vit-b${i}-fc1`),
      fc2: upLinear(blk.fc2W, blk.fc2B, `vit-b${i}-fc2`),
      ls2: this.runner.uploadStorageBuffer(blk.ls2),
    }));

    this.backboneLnW = this.runner.uploadStorageBuffer(parsed.backboneLnW);
    this.backboneLnB = this.runner.uploadStorageBuffer(parsed.backboneLnB);
    this.reassembleProj = [
      upConv(parsed.reassembleProj[0]),
      upConv(parsed.reassembleProj[1]),
      upConv(parsed.reassembleProj[2]),
      upConv(parsed.reassembleProj[3]),
    ];
    this.reassembleDeconv0 = upDeconv(parsed.reassembleDeconv0);
    this.reassembleDeconv1 = upDeconv(parsed.reassembleDeconv1);
    this.reassembleDown3 = upConv(parsed.reassembleDown3);
    this.neckConvs = [
      upConv(parsed.neckConvs[0]),
      upConv(parsed.neckConvs[1]),
      upConv(parsed.neckConvs[2]),
      upConv(parsed.neckConvs[3]),
    ];
    this.fusionLayers = [
      upFusion(parsed.fusionLayers[0]),
      upFusion(parsed.fusionLayers[1]),
      upFusion(parsed.fusionLayers[2]),
      upFusion(parsed.fusionLayers[3]),
    ];
    this.headConv1 = upConv(parsed.headConv1);
    this.headConv2 = upConv(parsed.headConv2);
    this.headConv3 = upConv(parsed.headConv3);
  }

  /**
   * Creates a WebGPU Depth Anything V2 engine by acquiring a GPU device (returns `null` if
   * WebGPU is unavailable), or from a caller-provided `GPUDevice`.
   */
  static async create(dptBytes: Uint8Array): Promise<WebGpuDepthAnythingEngine | null>;
  static async create(
    device: WebGpuDeviceLike,
    dptBytes: Uint8Array,
  ): Promise<WebGpuDepthAnythingEngine>;
  static async create(
    deviceOrBytes: WebGpuDeviceLike | Uint8Array,
    maybeBytes?: Uint8Array,
  ): Promise<WebGpuDepthAnythingEngine | null> {
    if (deviceOrBytes instanceof Uint8Array) {
      try {
        const device = await acquireWebGpuDevice({ powerPreference: "high-performance" });
        const parsed = parseDpt2Binary(deviceOrBytes);
        return new WebGpuDepthAnythingEngine(device, parsed, true);
      } catch {
        return null;
      }
    }
    if (!maybeBytes) {
      throw new Error("dpt: dptBytes is required when passing a WebGPU device");
    }
    const parsed = parseDpt2Binary(maybeBytes);
    return new WebGpuDepthAnythingEngine(deviceOrBytes, parsed, false);
  }

  /** Whether `.dispose()` has been called. */
  get isDisposed(): boolean {
    return this.runner.isDisposed;
  }

  /**
   * Estimates a `[height * width]` relative inverse-depth map from an RGBA8 image entirely on
   * the GPU in a single command-buffer submission. `width` and `height` must be positive
   * multiples of `patchSize` (`14`).
   */
  async predictRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): Promise<Float32Array> {
    if (this.runner.isDisposed) {
      throw new Error("dpt: WebGpuDepthAnythingEngine has been disposed");
    }
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width <= 0 ||
      height <= 0 ||
      width % this.patchSize !== 0 ||
      height % this.patchSize !== 0
    ) {
      throw new RangeError(
        `dpt: width and height must be positive multiples of patchSize (${this.patchSize})`,
      );
    }
    const hw = width * height;
    if (rgba.length < hw * 4) {
      throw new RangeError(`dpt: rgba buffer (${rgba.length}) shorter than ${hw * 4} bytes`);
    }

    // ImageNet normalization into CHW f32
    const chw = new Float32Array(3 * hw);
    const inv255 = 1.0 / 255.0;
    const meanR = 0.485;
    const meanG = 0.456;
    const meanB = 0.406;
    const invStdR = 1.0 / 0.229;
    const invStdG = 1.0 / 0.224;
    const invStdB = 1.0 / 0.225;
    for (let i = 0; i < hw; i++) {
      const p4 = i * 4;
      chw[i] = (rgba[p4]! * inv255 - meanR) * invStdR;
      chw[hw + i] = (rgba[p4 + 1]! * inv255 - meanG) * invStdG;
      chw[2 * hw + i] = (rgba[p4 + 2]! * inv255 - meanB) * invStdB;
    }

    return this.predictChw(chw, width, height);
  }

  /**
   * Estimates a `[height * width]` relative inverse-depth map from an ImageNet-normalized
   * `[3, height, width]` CHW `Float32Array` in a single GPU command submission.
   */
  async predictChw(chw: Float32Array, width: number, height: number): Promise<Float32Array> {
    if (this.runner.isDisposed) {
      throw new Error("dpt: WebGpuDepthAnythingEngine has been disposed");
    }
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width <= 0 ||
      height <= 0 ||
      width % this.patchSize !== 0 ||
      height % this.patchSize !== 0
    ) {
      throw new RangeError(
        `dpt: width and height must be positive multiples of patchSize (${this.patchSize})`,
      );
    }
    const hw = width * height;
    if (chw.length < 3 * hw) {
      throw new RangeError(`dpt: chw buffer (${chw.length}) shorter than ${3 * hw} floats`);
    }

    const d = this.hidden;
    const heads = this.numHeads;
    const hd = d / heads;
    const ph = height / this.patchSize;
    const pw = width / this.patchSize;
    const nPatches = ph * pw;
    const seqLen = 1 + nPatches;

    const temps: WebGpuBufferLike[] = [];
    try {
      const makeStorage = (floats: number, extraUsage = 0): WebGpuBufferLike =>
        this.runner.createStorageBuffer(floats * 4, {
          usage: GPU_COPY_SRC | GPU_COPY_DST | extraUsage,
          temps,
        });
      const makeUniform = (words: Uint32Array | ArrayBuffer): WebGpuBufferLike =>
        this.runner.createUniformBuffer(
          words instanceof Uint32Array ? words : new Uint32Array(words),
          { temps },
        );

      const enc: WebGpuCommandEncoderLike = this.runner.createCommandEncoder();

      const runConv = (
        layer: GpuConv,
        src: WebGpuBufferLike,
        inH: number,
        inW: number,
        act: number,
        res: WebGpuBufferLike | null = null,
      ): { buf: WebGpuBufferLike; h: number; w: number } => {
        const m = layer.meta;
        const oh = Math.floor((inH + 2 * m.pad - m.k) / m.stride) + 1;
        const ow = Math.floor((inW + 2 * m.pad - m.k) / m.stride) + 1;
        const outBuf = makeStorage(m.outC * oh * ow);
        const u = makeUniform(
          new Uint32Array([
            m.inC,
            m.outC,
            inH,
            inW,
            oh,
            ow,
            m.k,
            m.k,
            m.stride,
            m.stride,
            m.pad,
            m.pad,
            1,
            act,
            res ? 1 : 0,
            0,
          ]),
        );
        this.runner.dispatch(
          enc,
          this.pipelines.conv,
          [u, src, layer.weight, layer.bias, res ?? this.dummyBuf, outBuf],
          Math.ceil(ow / 16),
          Math.ceil(oh / 16),
          m.outC,
        );
        return { buf: outBuf, h: oh, w: ow };
      };

      const runDeconv = (
        layer: GpuDeconv,
        src: WebGpuBufferLike,
        inH: number,
        inW: number,
      ): { buf: WebGpuBufferLike; h: number; w: number } => {
        const m = layer.meta;
        const oh = (inH - 1) * m.stride - 2 * m.pad + m.k;
        const ow = (inW - 1) * m.stride - 2 * m.pad + m.k;
        const outBuf = makeStorage(m.outC * oh * ow);
        const u = makeUniform(
          new Uint32Array([
            m.inC,
            m.outC,
            inH,
            inW,
            oh,
            ow,
            m.k,
            m.k,
            m.stride,
            m.stride,
            m.pad,
            m.pad,
          ]),
        );
        this.runner.dispatch(
          enc,
          this.pipelines.deconv,
          [u, src, layer.weight, layer.bias, outBuf],
          Math.ceil(ow / 16),
          Math.ceil(oh / 16),
          m.outC,
        );
        return { buf: outBuf, h: oh, w: ow };
      };

      const runResize = (
        src: WebGpuBufferLike,
        c: number,
        inH: number,
        inW: number,
        outH: number,
        outW: number,
        alignCorners: boolean,
      ): WebGpuBufferLike => {
        const outBuf = makeStorage(c * outH * outW);
        const u = makeUniform(
          new Uint32Array([c, inH, inW, outH, outW, alignCorners ? 1 : 0, 0, 0]),
        );
        this.runner.dispatch(
          enc,
          this.pipelines.resize,
          [u, src, outBuf],
          Math.ceil(outW / 16),
          Math.ceil(outH / 16),
          c,
        );
        return outBuf;
      };

      const runRelu = (src: WebGpuBufferLike, len: number): WebGpuBufferLike => {
        const outBuf = makeStorage(len);
        const u = makeUniform(new Uint32Array([len, 0, 0, 0]));
        this.runner.dispatch(enc, this.pipelines.relu, [u, src, outBuf], Math.ceil(len / 256));
        return outBuf;
      };

      const runLayerScaleAdd = (
        dst: WebGpuBufferLike,
        src: WebGpuBufferLike,
        len: number,
        gamma: WebGpuBufferLike | null,
      ): void => {
        const u = makeUniform(new Uint32Array([len, d, gamma ? 1 : 0, 0]));
        this.runner.dispatch(
          enc,
          this.pipelines.lsAdd,
          [u, src, gamma ?? this.dummyBuf, dst],
          Math.ceil(len / 256),
        );
      };

      const runLayerNorm = (
        src: WebGpuBufferLike,
        w: WebGpuBufferLike,
        b: WebGpuBufferLike,
        outBuf: WebGpuBufferLike,
      ): void => {
        const ab = new ArrayBuffer(16);
        const dv = new DataView(ab);
        dv.setUint32(0, seqLen, true);
        dv.setUint32(4, d, true);
        dv.setFloat32(8, DPT2_LN_EPS, true);
        dv.setUint32(12, 0, true);
        const u = makeUniform(ab);
        this.runner.dispatch(enc, this.pipelines.layerNorm, [u, src, w, b, outBuf], seqLen, 1, 1);
      };

      const runResUnit = (
        unit: GpuResUnit,
        src: WebGpuBufferLike,
        h: number,
        w: number,
      ): WebGpuBufferLike => {
        const len = unit.conv1.meta.inC * h * w;
        const act1 = runRelu(src, len);
        const mid = runConv(unit.conv1, act1, h, w, 1);
        return runConv(unit.conv2, mid.buf, h, w, 0, src).buf;
      };

      const runFusion = (
        layer: GpuFusionLayer,
        hiddenBuf: WebGpuBufferLike,
        h: number,
        w: number,
        residual: { buf: WebGpuBufferLike; h: number; w: number } | null,
        targetH: number,
        targetW: number,
      ): WebGpuBufferLike => {
        const c = layer.projection.meta.inC;
        if (layer.res1 && residual) {
          const aligned =
            residual.h !== h || residual.w !== w
              ? runResize(residual.buf, c, residual.h, residual.w, h, w, false)
              : residual.buf;
          const resProcessed = runResUnit(layer.res1, aligned, h, w);
          runLayerScaleAdd(hiddenBuf, resProcessed, c * h * w, null);
        }
        const refined = runResUnit(layer.res2, hiddenBuf, h, w);
        const upsampled = runResize(refined, c, h, w, targetH, targetW, true);
        return runConv(layer.projection, upsampled, targetH, targetW, 0).buf;
      };

      // 1. Upload CHW image and run PatchEmbed
      const inBuf = this.runner.uploadStorageBuffer(chw.subarray(0, 3 * hw), { temps });
      const patchOut = runConv(this.patchProj, inBuf, height, width, 0);

      // 2. Build [1 + ph*pw, hidden] tokens with native or bicubic-resized position embeddings
      const posPatchBuf =
        ph === this.posGrid && pw === this.posGrid
          ? this.posPatchNativeBuf
          : this.runner.uploadStorageBuffer(
              bicubicResize2dChw(this.posPatchChwCpu, d, this.posGrid, this.posGrid, ph, pw),
              { temps },
            );
      const tokensBuf = makeStorage(seqLen * d);
      const uPatchTok = makeUniform(new Uint32Array([d, nPatches, 0, 0]));
      this.runner.dispatch(
        enc,
        this.pipelines.patchToTokens,
        [uPatchTok, this.clsPlusPosBuf, patchOut.buf, posPatchBuf, tokensBuf],
        Math.ceil(d / 16),
        Math.ceil(seqLen / 16),
        1,
      );

      // 3. 12-layer DINOv2 ViT-Small encoder (reusable scratch buffers across layers)
      const normBuf = makeStorage(seqLen * d);
      const qBuf = makeStorage(seqLen * d);
      const kBuf = makeStorage(seqLen * d);
      const vBuf = makeStorage(seqLen * d);
      const ctxBuf = makeStorage(seqLen * d);
      const projBuf = makeStorage(seqLen * d);
      const midBuf = makeStorage(seqLen * this.mlpDim);

      const sdpaAb = new ArrayBuffer(32);
      const sdpaDv = new DataView(sdpaAb);
      sdpaDv.setUint32(0, seqLen, true);
      sdpaDv.setUint32(4, seqLen, true);
      sdpaDv.setUint32(8, heads, true);
      sdpaDv.setUint32(12, heads, true);
      sdpaDv.setUint32(16, hd, true);
      sdpaDv.setUint32(20, 0, true); // bidirectional ViT
      sdpaDv.setUint32(24, 0, true);
      sdpaDv.setFloat32(28, 1.0 / Math.sqrt(hd), true);
      const uSdpa = makeUniform(sdpaAb);
      const uGelu = makeUniform(new Uint32Array([seqLen * this.mlpDim, 0, 0, 0]));
      const uTokChw = makeUniform(new Uint32Array([d, nPatches, 0, 0]));

      const stages: WebGpuBufferLike[] = [];
      let nextStage = 0;

      for (let i = 0; i < this.blocks.length; i++) {
        const blk = this.blocks[i]!;
        // Attention sub-block
        runLayerNorm(tokensBuf, blk.norm1W, blk.norm1B, normBuf);
        blk.q.encodeForward(enc, normBuf, seqLen, qBuf, temps);
        blk.k.encodeForward(enc, normBuf, seqLen, kBuf, temps);
        blk.v.encodeForward(enc, normBuf, seqLen, vBuf, temps);
        this.runner.dispatch(
          enc,
          this.pipelines.sdpa,
          [uSdpa, qBuf, kBuf, vBuf, ctxBuf],
          seqLen,
          heads,
          1,
        );
        blk.o.encodeForward(enc, ctxBuf, seqLen, projBuf, temps);
        runLayerScaleAdd(tokensBuf, projBuf, seqLen * d, blk.ls1);

        // MLP sub-block
        runLayerNorm(tokensBuf, blk.norm2W, blk.norm2B, normBuf);
        blk.fc1.encodeForward(enc, normBuf, seqLen, midBuf, temps);
        this.runner.dispatch(
          enc,
          this.pipelines.gelu,
          [uGelu, midBuf],
          Math.ceil((seqLen * this.mlpDim) / 256),
        );
        blk.fc2.encodeForward(enc, midBuf, seqLen, projBuf, temps);
        runLayerScaleAdd(tokensBuf, projBuf, seqLen * d, blk.ls2);

        // Extract DPT output stage [2, 5, 8, 11]
        if (nextStage < DPT2_OUT_LAYER_INDICES.length && i === DPT2_OUT_LAYER_INDICES[nextStage]) {
          runLayerNorm(tokensBuf, this.backboneLnW, this.backboneLnB, normBuf);
          const stageChw = makeStorage(d * nPatches);
          this.runner.dispatch(
            enc,
            this.pipelines.tokensToChw,
            [uTokChw, normBuf, stageChw],
            Math.ceil(d / 16),
            Math.ceil(nPatches / 16),
            1,
          );
          stages.push(stageChw);
          nextStage++;
        }
      }

      // 4. DPT Neck: Reassemble + 3x3 Scratch Convs
      const p0 = runConv(this.reassembleProj[0], stages[0]!, ph, pw, 0);
      const r0 = runDeconv(this.reassembleDeconv0, p0.buf, ph, pw);
      const c0 = runConv(this.neckConvs[0], r0.buf, r0.h, r0.w, 0);

      const p1 = runConv(this.reassembleProj[1], stages[1]!, ph, pw, 0);
      const r1 = runDeconv(this.reassembleDeconv1, p1.buf, ph, pw);
      const c1 = runConv(this.neckConvs[1], r1.buf, r1.h, r1.w, 0);

      const r2 = runConv(this.reassembleProj[2], stages[2]!, ph, pw, 0);
      const c2 = runConv(this.neckConvs[2], r2.buf, r2.h, r2.w, 0);

      const p3 = runConv(this.reassembleProj[3], stages[3]!, ph, pw, 0);
      const r3 = runConv(this.reassembleDown3, p3.buf, ph, pw, 0);
      const c3 = runConv(this.neckConvs[3], r3.buf, r3.h, r3.w, 0);

      // 5. DPT Neck: 4-Stage Hierarchical Feature Fusion
      const f0 = runFusion(this.fusionLayers[0], c3.buf, c3.h, c3.w, null, c2.h, c2.w);
      const f1 = runFusion(this.fusionLayers[1], f0, c2.h, c2.w, c2, c1.h, c1.w);
      const f2 = runFusion(this.fusionLayers[2], f1, c1.h, c1.w, c1, c0.h, c0.w);
      const h8 = c0.h * 2;
      const w8 = c0.w * 2;
      const f3 = runFusion(this.fusionLayers[3], f2, c0.h, c0.w, c0, h8, w8);

      // 6. DPT Depth Estimation Head
      const head1 = runConv(this.headConv1, f3, h8, w8, 0);
      const head1Up = runResize(
        head1.buf,
        this.headConv1.meta.outC,
        h8,
        w8,
        height,
        width,
        true,
      );
      const head2 = runConv(this.headConv2, head1Up, height, width, 1);
      const depth = runConv(this.headConv3, head2.buf, height, width, 1);

      // Single copy + single submit + single readback
      const readbackBuf = this.runner.createReadbackBuffer(hw * 4, { temps });
      const raw = await this.runner.submitAndReadback(enc, depth.buf, readbackBuf, hw * 4);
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
