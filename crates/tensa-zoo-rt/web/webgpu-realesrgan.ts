/**
 * Zero-dependency WebGPU Compute engine for Real-ESRGAN General x4v3 (`SRVGGNetCompact`,
 * 34 3×3 convolutions + 33 PReLUs + 4× PixelShuffle + nearest-neighbor residual skip).
 *
 * Decodes the exact `ESRG` v1 binary checkpoint (`Fp16`, `Int8PerChannel`, `Int8Group`)
 * matching `models/realesrgan/core/src/engine.rs` bit-for-bit, uploads all weights once to
 * GPU storage buffers, and executes the entire 34-layer pipeline in a single GPU command
 * encoder submission with two ping-pong feature buffers (zero intermediate CPU readbacks).
 */

// ---------------------------------------------------------------------------
// 1. Compact Zero-Dependency WGSL Compute Shaders
// ---------------------------------------------------------------------------

/** Converts packed RGBA8 `array<u32>` into planar RGB CHW `[3, H, W]` `array<f32>` in `[0, 1]`. */
export const WGSL_RGBA_TO_CHW_F32 = /* wgsl */ `
struct RgbaParams { width: u32, height: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> p: RgbaParams;
@group(0) @binding(1) var<storage, read> rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> chw: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  if (x >= p.width || y >= p.height) { return; }
  let hw = p.width * p.height;
  let idx = y * p.width + x;
  let px = rgba[idx];
  let inv = 1.0 / 255.0;
  chw[idx] = f32(px & 0xffu) * inv;
  chw[hw + idx] = f32((px >> 8u) & 0xffu) * inv;
  chw[2u * hw + idx] = f32((px >> 16u) & 0xffu) * inv;
}
`;

/** 3×3 pad-1 stride-1 Conv2d over CHW f32 tensors with optional fused per-channel PReLU. */
export const WGSL_CONV2D_3X3_PRELU = /* wgsl */ `
struct Conv3x3Params {
  in_c: u32, out_c: u32, h: u32, w: u32,
  has_prelu: u32, _p0: u32, _p1: u32, _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Conv3x3Params;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> prelu: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let oc = gid.z;
  if (ox >= p.w || oy >= p.h || oc >= p.out_c) { return; }

  let hw = p.h * p.w;
  let w_oc = oc * p.in_c * 9u;
  let iy_base = i32(oy) - 1;
  let ix_base = i32(ox) - 1;
  var acc: f32 = bias[oc];

  for (var ic: u32 = 0u; ic < p.in_c; ic++) {
    let in_off = ic * hw;
    let w_ic = w_oc + ic * 9u;
    for (var ky: u32 = 0u; ky < 3u; ky++) {
      let iy = iy_base + i32(ky);
      if (iy < 0 || iy >= i32(p.h)) { continue; }
      let row_off = in_off + u32(iy) * p.w;
      let w_row = w_ic + ky * 3u;
      for (var kx: u32 = 0u; kx < 3u; kx++) {
        let ix = ix_base + i32(kx);
        if (ix >= 0 && ix < i32(p.w)) {
          acc = fma(inp[row_off + u32(ix)], weight[w_row + kx], acc);
        }
      }
    }
  }

  if (p.has_prelu != 0u && acc < 0.0) {
    acc = acc * prelu[oc];
  }
  out[oc * hw + oy * p.w + ox] = acc;
}
`;

/**
 * 4× (or general `upscale`) PixelShuffle from `[3 * r^2, H, W]` + nearest-neighbor RGB input
 * residual + `[0, 1]` clamp + `pytorch_half_pixel` bilinear alpha preservation -> packed RGBA8 `u32`.
 */
export const WGSL_PIXEL_SHUFFLE_4X_RESIDUAL_RGBA = /* wgsl */ `
struct ShuffleParams { in_h: u32, in_w: u32, upscale: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> p: ShuffleParams;
@group(0) @binding(1) var<storage, read> feat: array<f32>;
@group(0) @binding(2) var<storage, read> in_rgba: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_rgba: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let r = p.upscale;
  let out_w = p.in_w * r;
  let out_h = p.in_h * r;
  if (ox >= out_w || oy >= out_h) { return; }

  let iy = oy / r;
  let ix = ox / r;
  let ry = oy % r;
  let rx = ox % r;
  let r2 = r * r;
  let sub = ry * r + rx;
  let in_hw = p.in_h * p.in_w;
  let in_idx = iy * p.in_w + ix;

  let lr_px = in_rgba[in_idx];
  let inv = 1.0 / 255.0;
  let base_r = f32(lr_px & 0xffu) * inv;
  let base_g = f32((lr_px >> 8u) & 0xffu) * inv;
  let base_b = f32((lr_px >> 16u) & 0xffu) * inv;

  let rf = clamp(feat[sub * in_hw + in_idx] + base_r, 0.0, 1.0);
  let gf = clamp(feat[(r2 + sub) * in_hw + in_idx] + base_g, 0.0, 1.0);
  let bf = clamp(feat[(2u * r2 + sub) * in_hw + in_idx] + base_b, 0.0, 1.0);

  let sy = select(0.0, clamp((f32(oy) + 0.5) * f32(p.in_h) / f32(out_h) - 0.5, 0.0, f32(p.in_h - 1u)), out_h > 1u);
  let sx = select(0.0, clamp((f32(ox) + 0.5) * f32(p.in_w) / f32(out_w) - 0.5, 0.0, f32(p.in_w - 1u)), out_w > 1u);
  let y0 = u32(floor(sy));
  let x0 = u32(floor(sx));
  let y1 = min(y0 + 1u, p.in_h - 1u);
  let x1 = min(x0 + 1u, p.in_w - 1u);
  let wy = sy - f32(y0);
  let wx = sx - f32(x0);

  let a00 = f32((in_rgba[y0 * p.in_w + x0] >> 24u) & 0xffu) * inv;
  let a01 = f32((in_rgba[y0 * p.in_w + x1] >> 24u) & 0xffu) * inv;
  let a10 = f32((in_rgba[y1 * p.in_w + x0] >> 24u) & 0xffu) * inv;
  let a11 = f32((in_rgba[y1 * p.in_w + x1] >> 24u) & 0xffu) * inv;
  let af = clamp(mix(mix(a00, a01, wx), mix(a10, a11, wx), wy), 0.0, 1.0);

  let r8 = u32(rf * 255.0 + 0.5) & 0xffu;
  let g8 = u32(gf * 255.0 + 0.5) & 0xffu;
  let b8 = u32(bf * 255.0 + 0.5) & 0xffu;
  let a8 = u32(af * 255.0 + 0.5) & 0xffu;
  out_rgba[oy * out_w + ox] = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
}
`;

export const REALESRGAN_WGSL_SHADERS = {
  rgbaToChwF32: WGSL_RGBA_TO_CHW_F32,
  conv2d3x3Prelu: WGSL_CONV2D_3X3_PRELU,
  pixelShuffle4xResidualRgba: WGSL_PIXEL_SHUFFLE_4X_RESIDUAL_RGBA,
} as const;

// ---------------------------------------------------------------------------
// 2. Bit-Exact `ESRG` v1 Binary Checkpoint Parser
// ---------------------------------------------------------------------------

/** Weight precision stored in an `ESRG` v1 binary checkpoint. */
export type EsrgPrecision = "fp16" | "i8-per-channel" | "i8-group";

/** Single 3×3 convolution layer with optional per-channel PReLU slopes. */
export interface ParsedEsrgConvLayer {
  readonly inC: number;
  readonly outC: number;
  /** Row-major `[outC, inC, 3, 3]` f32 weights matching `realesrgan-core`. */
  readonly weight: Float32Array;
  /** Per-output-channel f32 biases `[outC]`. */
  readonly bias: Float32Array;
  /** Per-output-channel PReLU slopes `[outC]`, or `null` for the final conv layer. */
  readonly prelu: Float32Array | null;
}

/** Fully decoded `ESRG` v1 checkpoint ready for WebGPU upload. */
export interface ParsedEsrgWeights {
  readonly version: number;
  readonly precision: EsrgPrecision;
  readonly upscale: number;
  readonly numFeat: number;
  readonly numConv: number;
  readonly groupSize: number;
  /** All `2 + numConv` conv layers in execution order (`34` for Real-ESRGAN General x4v3). */
  readonly layers: ReadonlyArray<ParsedEsrgConvLayer>;
  readonly firstConv: ParsedEsrgConvLayer;
  readonly bodyConvs: ReadonlyArray<ParsedEsrgConvLayer>;
  readonly lastConv: ParsedEsrgConvLayer;
}

function f16ToF32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const mant = bits & 0x03ff;
  if (exp === 0) {
    return sign * (mant * 5.960464477539063e-8); // 2^-24
  }
  if (exp === 31) {
    return mant === 0 ? sign * Infinity : Number.NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

/**
 * Parses a Real-ESRGAN `ESRG` v1 binary checkpoint (`Fp16`, `Int8PerChannel`, `Int8Group`)
 * into `[out_c, in_c, 3, 3]` f32 weights, biases, and PReLU slopes matching
 * `models/realesrgan/core/src/engine.rs` bit-for-bit.
 */
export function parseEsrgBinary(bytes: Uint8Array): ParsedEsrgWeights {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 0;
  const check = (n: number) => {
    if (pos + n > bytes.byteLength) {
      throw new Error("esrg: truncated binary");
    }
  };

  check(16);
  if (
    bytes[0] !== 0x45 ||
    bytes[1] !== 0x53 ||
    bytes[2] !== 0x52 ||
    bytes[3] !== 0x47
  ) {
    throw new Error("esrg: invalid magic header");
  }
  pos = 4;

  const version = view.getUint16(pos, true);
  pos += 2;
  if (version !== 1) {
    throw new Error(`esrg: unsupported format version ${version}`);
  }

  const precCode = view.getUint16(pos, true);
  pos += 2;
  let precision: EsrgPrecision;
  if (precCode === 1) {
    precision = "fp16";
  } else if (precCode === 2) {
    precision = "i8-per-channel";
  } else if (precCode === 3) {
    precision = "i8-group";
  } else {
    throw new Error(`esrg: unknown weight precision ${precCode}`);
  }

  const upscale = view.getUint16(pos, true);
  pos += 2;
  const numFeat = view.getUint16(pos, true);
  pos += 2;
  const numConv = view.getUint16(pos, true);
  pos += 2;
  const groupSize = view.getUint16(pos, true);
  pos += 2;

  if (upscale === 0 || upscale > 8) {
    throw new Error(`esrg: invalid upscale factor ${upscale}`);
  }
  if (numFeat === 0 || numFeat > 256) {
    throw new Error(`esrg: invalid num_feat ${numFeat}`);
  }
  if (numConv > 128) {
    throw new Error(`esrg: invalid num_conv ${numConv}`);
  }
  if (precision === "i8-group" && groupSize === 0) {
    throw new Error("esrg: group_size must be positive for Int8Group");
  }

  const readF16Vec = (n: number): Float32Array => {
    check(n * 2);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = f16ToF32(view.getUint16(pos, true));
      pos += 2;
    }
    return out;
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

  const readWeightMatrix = (rows: number, cols: number): Float32Array => {
    const total = rows * cols;
    if (precision === "fp16") {
      return readF16Vec(total);
    }
    if (precision === "i8-per-channel") {
      const scales = readF32Vec(rows);
      check(total);
      const out = new Float32Array(total);
      for (let r = 0; r < rows; r++) {
        const s = scales[r]!;
        const base = r * cols;
        for (let c = 0; c < cols; c++) {
          const b = bytes[pos++]!;
          const q = b > 127 ? b - 256 : b;
          out[base + c] = q * s;
        }
      }
      return out;
    }
    // Int8Group
    const nGroups = Math.ceil(cols / groupSize);
    const scales = readF16Vec(rows * nGroups);
    check(total);
    const out = new Float32Array(total);
    for (let r = 0; r < rows; r++) {
      const rowBase = r * cols;
      const scBase = r * nGroups;
      for (let g = 0; g < nGroups; g++) {
        const s = scales[scBase + g]!;
        const start = g * groupSize;
        const end = Math.min(start + groupSize, cols);
        for (let c = start; c < end; c++) {
          const b = bytes[pos + rowBase + c]!;
          const q = b > 127 ? b - 256 : b;
          out[rowBase + c] = q * s;
        }
      }
    }
    pos += total;
    return out;
  };

  const readLayer = (outC: number, inC: number, hasPrelu: boolean): ParsedEsrgConvLayer => {
    const weight = readWeightMatrix(outC, inC * 9);
    const bias = readF32Vec(outC);
    const prelu = hasPrelu ? readF32Vec(outC) : null;
    return { inC, outC, weight, bias, prelu };
  };

  const firstConv = readLayer(numFeat, 3, true);
  const bodyConvs: ParsedEsrgConvLayer[] = [];
  for (let i = 0; i < numConv; i++) {
    bodyConvs.push(readLayer(numFeat, numFeat, true));
  }
  const lastOutC = 3 * upscale * upscale;
  const lastConv = readLayer(lastOutC, numFeat, false);

  if (pos !== bytes.byteLength) {
    throw new Error(`esrg: unexpected trailing bytes (${bytes.byteLength - pos})`);
  }

  const layers: ParsedEsrgConvLayer[] = [firstConv, ...bodyConvs, lastConv];

  return {
    version,
    precision,
    upscale,
    numFeat,
    numConv,
    groupSize,
    layers,
    firstConv,
    bodyConvs,
    lastConv,
  };
}

// ---------------------------------------------------------------------------
// 3. WebGPU Real-ESRGAN Compute Engine (Single-Submit Ping-Pong Pipeline)
// ---------------------------------------------------------------------------

/** Minimal structural WebGPU buffer interface (avoids requiring `@webgpu/types`). */
export interface WebGpuBufferLike {
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

/** Minimal structural WebGPU device interface (avoids requiring `@webgpu/types`). */
export interface WebGpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: "auto";
    compute: { module: unknown; entryPoint: string };
  }): {
    getBindGroupLayout(index: number): unknown;
  };
  createBuffer(desc: { size: number; usage: number }): WebGpuBufferLike;
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: WebGpuBufferLike } }>;
  }): unknown;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(pipeline: unknown): void;
      setBindGroup(index: number, bindGroup: unknown): void;
      dispatchWorkgroups(x: number, y?: number, z?: number): void;
      end(): void;
    };
    copyBufferToBuffer(
      src: WebGpuBufferLike,
      srcOffset: number,
      dst: WebGpuBufferLike,
      dstOffset: number,
      size: number,
    ): void;
    finish(): unknown;
  };
  queue: {
    writeBuffer(buf: WebGpuBufferLike, offset: number, data: ArrayBufferView): void;
    submit(commands: unknown[]): void;
  };
  destroy(): void;
}

const GPU_MAP_READ = 0x01;
const GPU_COPY_SRC = 0x04;
const GPU_COPY_DST = 0x08;
const GPU_UNIFORM = 0x40;
const GPU_STORAGE = 0x80;

interface GpuEsrgLayer {
  readonly inC: number;
  readonly outC: number;
  readonly hasPrelu: boolean;
  readonly weight: WebGpuBufferLike;
  readonly bias: WebGpuBufferLike;
  readonly prelu: WebGpuBufferLike;
}

/**
 * Full WebGPU `SRVGGNetCompact` (Real-ESRGAN General x4v3) 4× super-resolution engine.
 *
 * Uploads all 34 conv weights, biases, and PReLU slopes to GPU storage buffers once at load
 * time, executes the entire 36-pass pipeline (`RGBA->CHW` + 34 `Conv3x3+PReLU` + `PixelShuffle`
 * residual & bilinear alpha) in a single GPU command submission using two ping-pong buffers,
 * and reads back only the final 4× RGBA8 output.
 */
export class WebGpuRealEsrganEngine {
  private readonly device: WebGpuDeviceLike;
  private readonly ownsDevice: boolean;
  private readonly ownedBuffers: WebGpuBufferLike[] = [];
  private readonly dummyPreluBuf: WebGpuBufferLike;
  private readonly pipelines: {
    rgbaToChw: { getBindGroupLayout(index: number): unknown };
    conv3x3: { getBindGroupLayout(index: number): unknown };
    pixelShuffle: { getBindGroupLayout(index: number): unknown };
  };
  private readonly layers: GpuEsrgLayer[];
  private disposed = false;

  public readonly scale: number;
  public readonly numFeat: number;
  public readonly numConv: number;
  public readonly precision: EsrgPrecision;

  private constructor(
    device: WebGpuDeviceLike,
    parsed: ParsedEsrgWeights,
    ownsDevice: boolean,
  ) {
    this.device = device;
    this.ownsDevice = ownsDevice;
    this.scale = parsed.upscale;
    this.numFeat = parsed.numFeat;
    this.numConv = parsed.numConv;
    this.precision = parsed.precision;

    const makePipe = (code: string) =>
      device.createComputePipeline({
        layout: "auto",
        compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
      });

    this.pipelines = {
      rgbaToChw: makePipe(WGSL_RGBA_TO_CHW_F32),
      conv3x3: makePipe(WGSL_CONV2D_3X3_PRELU),
      pixelShuffle: makePipe(WGSL_PIXEL_SHUFFLE_4X_RESIDUAL_RGBA),
    };

    this.dummyPreluBuf = this.uploadF32(new Float32Array(4));
    this.layers = parsed.layers.map((layer) => ({
      inC: layer.inC,
      outC: layer.outC,
      hasPrelu: layer.prelu !== null,
      weight: this.uploadF32(layer.weight),
      bias: this.uploadF32(layer.bias),
      prelu: layer.prelu ? this.uploadF32(layer.prelu) : this.dummyPreluBuf,
    }));
  }

  /**
   * Creates a `WebGpuRealEsrganEngine` by auto-requesting a high-performance WebGPU device
   * (returns `null` if WebGPU is unavailable), or from a caller-provided `GPUDevice`.
   */
  static async create(modelBytes: Uint8Array): Promise<WebGpuRealEsrganEngine | null>;
  static async create(
    device: WebGpuDeviceLike,
    modelBytes: Uint8Array,
  ): Promise<WebGpuRealEsrganEngine>;
  static async create(
    deviceOrBytes: WebGpuDeviceLike | Uint8Array,
    maybeBytes?: Uint8Array,
  ): Promise<WebGpuRealEsrganEngine | null> {
    if (deviceOrBytes instanceof Uint8Array) {
      try {
        const nav =
          typeof navigator !== "undefined"
            ? (navigator as unknown as {
                gpu?: {
                  requestAdapter(
                    opts?: unknown,
                  ): Promise<{ requestDevice(): Promise<WebGpuDeviceLike> } | null>;
                };
              })
            : undefined;
        const adapter = await nav?.gpu?.requestAdapter({ powerPreference: "high-performance" });
        if (!adapter) return null;
        const device = await adapter.requestDevice();
        const parsed = parseEsrgBinary(deviceOrBytes);
        return new WebGpuRealEsrganEngine(device, parsed, true);
      } catch {
        return null;
      }
    }

    if (!maybeBytes) {
      throw new Error("esrg: modelBytes is required when passing a WebGPU device");
    }
    const parsed = parseEsrgBinary(maybeBytes);
    return new WebGpuRealEsrganEngine(deviceOrBytes, parsed, false);
  }

  private uploadF32(arr: Float32Array): WebGpuBufferLike {
    const buf = this.device.createBuffer({
      size: Math.max(16, arr.byteLength),
      usage: GPU_STORAGE | GPU_COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, arr);
    this.ownedBuffers.push(buf);
    return buf;
  }

  private makeUniform(words: Uint32Array, temps: WebGpuBufferLike[]): WebGpuBufferLike {
    const buf = this.device.createBuffer({
      size: Math.max(16, words.byteLength),
      usage: GPU_UNIFORM | GPU_COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, words);
    temps.push(buf);
    return buf;
  }

  private makeStorage(
    bytes: number,
    temps: WebGpuBufferLike[],
    extraUsage = 0,
  ): WebGpuBufferLike {
    const aligned = Math.max(16, (bytes + 3) & ~3);
    const buf = this.device.createBuffer({
      size: aligned,
      usage: GPU_STORAGE | extraUsage,
    });
    temps.push(buf);
    return buf;
  }

  /**
   * Upscales an RGBA8 image (`width × height × 4`) by `scale` (`4×`) entirely on the GPU in a
   * single command encoder submission with ping-pong buffers and zero intermediate readbacks.
   */
  async upscaleRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): Promise<Uint8Array> {
    if (this.disposed) {
      throw new Error("esrg: WebGpuRealEsrganEngine has been disposed");
    }
    if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
      throw new RangeError(`esrg: width and height must be positive integers (got ${width}x${height})`);
    }
    const hw = width * height;
    const inBytes = hw * 4;
    if (rgba.length < inBytes) {
      throw new RangeError(`esrg: rgba buffer (${rgba.length}) shorter than ${inBytes} bytes`);
    }

    const view =
      rgba instanceof Uint8Array
        ? rgba.byteLength === inBytes
          ? rgba
          : rgba.subarray(0, inBytes)
        : new Uint8Array(rgba.buffer, rgba.byteOffset, inBytes);

    const r = this.scale;
    const outW = width * r;
    const outH = height * r;
    const outBytes = outW * outH * 4;
    const lastOutC = 3 * r * r;
    const maxC = Math.max(this.numFeat, lastOutC);

    const temps: WebGpuBufferLike[] = [];
    try {
      // Upload input RGBA8 pixels once
      const inRgbaBuf = this.makeStorage(inBytes, temps, GPU_COPY_DST);
      this.device.queue.writeBuffer(inRgbaBuf, 0, view);

      // Allocate planar RGB input + 2 ping-pong feature buffers + final HR RGBA output
      const inChwBuf = this.makeStorage(3 * hw * 4, temps);
      const pingBuf = this.makeStorage(maxC * hw * 4, temps);
      const pongBuf = this.makeStorage(maxC * hw * 4, temps);
      const outRgbaBuf = this.makeStorage(outBytes, temps, GPU_COPY_SRC);
      const readbackBuf = this.device.createBuffer({
        size: Math.max(16, outBytes),
        usage: GPU_COPY_DST | GPU_MAP_READ,
      });
      temps.push(readbackBuf);

      // Uniform buffers (5 total for all 36 compute passes!)
      const uRgba = this.makeUniform(new Uint32Array([width, height, 0, 0]), temps);
      const uFirst = this.makeUniform(
        new Uint32Array([3, this.numFeat, height, width, 1, 0, 0, 0]),
        temps,
      );
      const uBody = this.makeUniform(
        new Uint32Array([this.numFeat, this.numFeat, height, width, 1, 0, 0, 0]),
        temps,
      );
      const uLast = this.makeUniform(
        new Uint32Array([this.numFeat, lastOutC, height, width, 0, 0, 0, 0]),
        temps,
      );
      const uShuffle = this.makeUniform(new Uint32Array([height, width, r, 0]), temps);

      const enc = this.device.createCommandEncoder();
      const wgX = Math.ceil(width / 16);
      const wgY = Math.ceil(height / 16);

      // Pass 0: RGBA8 u32 -> CHW f32 [0, 1]
      {
        const pipe = this.pipelines.rgbaToChw;
        const bg = this.device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uRgba } },
            { binding: 1, resource: { buffer: inRgbaBuf } },
            { binding: 2, resource: { buffer: inChwBuf } },
          ],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgX, wgY, 1);
        pass.end();
      }

      const dispatchConv = (
        layer: GpuEsrgLayer,
        uniformBuf: WebGpuBufferLike,
        srcBuf: WebGpuBufferLike,
        dstBuf: WebGpuBufferLike,
      ) => {
        const pipe = this.pipelines.conv3x3;
        const bg = this.device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuf } },
            { binding: 1, resource: { buffer: srcBuf } },
            { binding: 2, resource: { buffer: layer.weight } },
            { binding: 3, resource: { buffer: layer.bias } },
            { binding: 4, resource: { buffer: layer.prelu } },
            { binding: 5, resource: { buffer: dstBuf } },
          ],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgX, wgY, layer.outC);
        pass.end();
      };

      // Pass 1: First conv (3 -> numFeat + PReLU) into pingBuf
      dispatchConv(this.layers[0]!, uFirst, inChwBuf, pingBuf);

      // Passes 2..1+numConv: Body convs (numFeat -> numFeat + PReLU) alternating ping <-> pong
      let cur = pingBuf;
      let nxt = pongBuf;
      for (let i = 1; i <= this.numConv; i++) {
        dispatchConv(this.layers[i]!, uBody, cur, nxt);
        const tmp = cur;
        cur = nxt;
        nxt = tmp;
      }

      // Pass 2+numConv: Final conv (numFeat -> 3 * r^2, no PReLU) into nxt
      dispatchConv(this.layers[this.layers.length - 1]!, uLast, cur, nxt);

      // Final pass: PixelShuffle + nearest-neighbor residual + bilinear alpha -> packed RGBA8
      {
        const pipe = this.pipelines.pixelShuffle;
        const bg = this.device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uShuffle } },
            { binding: 1, resource: { buffer: nxt } },
            { binding: 2, resource: { buffer: inRgbaBuf } },
            { binding: 3, resource: { buffer: outRgbaBuf } },
          ],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(outW / 16), Math.ceil(outH / 16), 1);
        pass.end();
      }

      // Single copy + single submit + single readback
      enc.copyBufferToBuffer(outRgbaBuf, 0, readbackBuf, 0, outBytes);
      this.device.queue.submit([enc.finish()]);

      await readbackBuf.mapAsync(GPU_MAP_READ);
      const result = new Uint8Array(readbackBuf.getMappedRange().slice(0, outBytes));
      readbackBuf.unmap();
      return result;
    } finally {
      for (const buf of temps) {
        buf.destroy();
      }
    }
  }

  /** Releases all GPU weight/bias/PReLU buffers (and destroys the device if owned). */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buf of this.ownedBuffers) {
      buf.destroy();
    }
    this.ownedBuffers.length = 0;
    if (this.ownsDevice) {
      this.device.destroy();
    }
  }
}
