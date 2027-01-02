#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors -> `.dpt` (`DPT2` v1) compact binary converter
 * for `depth-anything/Depth-Anything-V2-Small-hf` (Apache-2.0, 24.8M params,
 * DINOv2 ViT-Small + DPT multi-scale monocular depth estimation).
 *
 * Usage:
 *   bun models/depth-anything/web/scripts/convert-safetensors.ts <model.safetensors> <out.dpt> [q4|i8] [i8|fp16]
 */

const [stPath, outPath, vitPrecArg = "q4", convPrecArg = "i8"] = process.argv.slice(2);
if (!stPath || !outPath) {
  console.error(
    "Usage: bun convert-safetensors.ts <model.safetensors> <out.dpt> [vit:q4|i8] [conv:i8|fp16]",
  );
  process.exit(1);
}

const vitPrecCode = vitPrecArg === "i8" ? 2 : vitPrecArg === "q4" ? 3 : -1;
if (vitPrecCode < 0) {
  throw new Error(`Unsupported ViT precision: ${vitPrecArg} (expected q4 | i8)`);
}
const convPrecCode = convPrecArg === "fp16" ? 1 : convPrecArg === "i8" ? 2 : -1;
if (convPrecCode < 0) {
  throw new Error(`Unsupported Conv precision: ${convPrecArg} (expected i8 | fp16)`);
}

const raw = new Uint8Array(await Bun.file(stPath).arrayBuffer());
const hlen = Number(new DataView(raw.buffer).getBigUint64(0, true));
const hdr = JSON.parse(new TextDecoder().decode(raw.subarray(8, 8 + hlen))) as Record<
  string,
  { dtype: string; shape: number[]; data_offsets: [number, number] }
>;
const dataBase = 8 + hlen;
const consumed = new Set<string>();

function getF32(name: string, expectedShape: readonly number[]): Float32Array {
  const meta = hdr[name];
  if (!meta) throw new Error(`Missing tensor: ${name}`);
  if (meta.dtype !== "F32") {
    throw new Error(`Unexpected dtype for ${name}: ${meta.dtype} (expected F32)`);
  }
  if (
    meta.shape.length !== expectedShape.length ||
    meta.shape.some((d, i) => d !== expectedShape[i])
  ) {
    throw new Error(
      `Shape mismatch for ${name}: got [${meta.shape.join(",")}], expected [${expectedShape.join(",")}]`,
    );
  }
  consumed.add(name);
  const [s, e] = meta.data_offsets;
  const slice = new Uint8Array(e - s);
  slice.set(raw.subarray(dataBase + s, dataBase + e));
  return new Float32Array(slice.buffer);
}

function f32ToF16(val: number): number {
  const f32 = new Float32Array([val]);
  const u32 = new Uint32Array(f32.buffer)[0]!;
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

function pushU16(v: number) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v, true);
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

function pushInt8Matrix(arr: Float32Array, rows: number, cols: number) {
  if (arr.length !== rows * cols) {
    throw new Error(`INT8 matrix length mismatch: ${arr.length} != ${rows} * ${cols}`);
  }
  const scales = new Uint8Array(rows * 2);
  const sdv = new DataView(scales.buffer);
  const q = new Int8Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let maxAbs = 0;
    for (let c = 0; c < cols; c++) {
      const a = Math.abs(arr[off + c]!);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 1e-8 ? maxAbs / 127.0 : 1.0 / 127.0;
    sdv.setUint16(r * 2, f32ToF16(scale), true);
    const inv = maxAbs > 1e-8 ? 127.0 / maxAbs : 0.0;
    for (let c = 0; c < cols; c++) {
      q[off + c] = Math.max(-127, Math.min(127, Math.round(arr[off + c]! * inv)));
    }
  }
  chunks.push(scales);
  chunks.push(new Uint8Array(q.buffer));
}

function pushVitMatrix(arr: Float32Array, rows: number, cols: number) {
  if (vitPrecCode === 2) {
    pushInt8Matrix(arr, rows, cols);
    return;
  }
  // Group-64 signed 4-bit nibbles (offset +8 -> [0..15])
  const G = 64;
  if (cols % G !== 0) {
    throw new Error(`Q4 Group-64 matrix cols (${cols}) must be divisible by ${G}`);
  }
  const groupsPerRow = cols / G;
  const scales = new Uint8Array(rows * groupsPerRow * 2);
  const sdv = new DataView(scales.buffer);
  const packed = new Uint8Array(rows * (cols / 2));
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    const pOff = r * (cols / 2);
    for (let g = 0; g < groupsPerRow; g++) {
      const k0 = g * G;
      const k1 = k0 + G;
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

function pushConvMatrix(arr: Float32Array, rows: number, cols: number) {
  if (convPrecCode === 1) {
    pushF16(arr);
  } else {
    pushInt8Matrix(arr, rows, cols);
  }
}

// Model topology constants for Depth-Anything-V2-Small-hf
const HIDDEN = 384;
const LAYERS = 12;
const HEADS = 6;
const MLP_DIM = 1536;
const PATCH_SIZE = 14;
const POS_GRID = 37; // 518 / 14 = 37 -> 1 + 37*37 = 1370 tokens
const FUSION_HIDDEN = 64;
const HEAD_HIDDEN = 32;

// 1. Header (28 bytes)
chunks.push(new TextEncoder().encode("DPT2"));
pushU16(1); // format version
pushU16(vitPrecCode);
pushU16(convPrecCode);
pushU16(HIDDEN);
pushU16(LAYERS);
pushU16(HEADS);
pushU16(MLP_DIM);
pushU16(PATCH_SIZE);
pushU16(POS_GRID);
pushU16(FUSION_HIDDEN);
pushU16(HEAD_HIDDEN);
pushU16(0); // reserved

// 2. Backbone Embeddings
pushF32(getF32("backbone.embeddings.cls_token", [1, 1, HIDDEN]));
pushF16(getF32("backbone.embeddings.position_embeddings", [1, 1 + POS_GRID * POS_GRID, HIDDEN]));
pushConvMatrix(
  getF32("backbone.embeddings.patch_embeddings.projection.weight", [
    HIDDEN,
    3,
    PATCH_SIZE,
    PATCH_SIZE,
  ]),
  HIDDEN,
  3 * PATCH_SIZE * PATCH_SIZE,
);
pushF32(getF32("backbone.embeddings.patch_embeddings.projection.bias", [HIDDEN]));

// 3. Backbone DINOv2 ViT-Small 12 Encoder Blocks
for (let l = 0; l < LAYERS; l++) {
  const p = `backbone.encoder.layer.${l}`;
  pushF32(getF32(`${p}.norm1.weight`, [HIDDEN]));
  pushF32(getF32(`${p}.norm1.bias`, [HIDDEN]));

  pushVitMatrix(getF32(`${p}.attention.attention.query.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.attention.query.bias`, [HIDDEN]));
  pushVitMatrix(getF32(`${p}.attention.attention.key.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.attention.key.bias`, [HIDDEN]));
  pushVitMatrix(getF32(`${p}.attention.attention.value.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.attention.value.bias`, [HIDDEN]));
  pushVitMatrix(getF32(`${p}.attention.output.dense.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  pushF32(getF32(`${p}.attention.output.dense.bias`, [HIDDEN]));
  pushF32(getF32(`${p}.layer_scale1.lambda1`, [HIDDEN]));

  pushF32(getF32(`${p}.norm2.weight`, [HIDDEN]));
  pushF32(getF32(`${p}.norm2.bias`, [HIDDEN]));

  pushVitMatrix(getF32(`${p}.mlp.fc1.weight`, [MLP_DIM, HIDDEN]), MLP_DIM, HIDDEN);
  pushF32(getF32(`${p}.mlp.fc1.bias`, [MLP_DIM]));
  pushVitMatrix(getF32(`${p}.mlp.fc2.weight`, [HIDDEN, MLP_DIM]), HIDDEN, MLP_DIM);
  pushF32(getF32(`${p}.mlp.fc2.bias`, [HIDDEN]));
  pushF32(getF32(`${p}.layer_scale2.lambda1`, [HIDDEN]));
}

// 4. Backbone Final LayerNorm (applied to each extracted stage [3, 6, 9, 12])
pushF32(getF32("backbone.layernorm.weight", [HIDDEN]));
pushF32(getF32("backbone.layernorm.bias", [HIDDEN]));

// 5. DPT Neck: Reassemble Stage (layers 0..3)
// Stage 0: 384 -> 48 (1x1 conv), ConvTranspose2d(48 -> 48, k=4, s=4)
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.0.projection.weight", [48, HIDDEN, 1, 1]),
  48,
  HIDDEN,
);
pushF32(getF32("neck.reassemble_stage.layers.0.projection.bias", [48]));
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.0.resize.weight", [48, 48, 4, 4]),
  48,
  48 * 16,
);
pushF32(getF32("neck.reassemble_stage.layers.0.resize.bias", [48]));

// Stage 1: 384 -> 96 (1x1 conv), ConvTranspose2d(96 -> 96, k=2, s=2)
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.1.projection.weight", [96, HIDDEN, 1, 1]),
  96,
  HIDDEN,
);
pushF32(getF32("neck.reassemble_stage.layers.1.projection.bias", [96]));
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.1.resize.weight", [96, 96, 2, 2]),
  96,
  96 * 4,
);
pushF32(getF32("neck.reassemble_stage.layers.1.resize.bias", [96]));

// Stage 2: 384 -> 192 (1x1 conv), identity resize
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.2.projection.weight", [192, HIDDEN, 1, 1]),
  192,
  HIDDEN,
);
pushF32(getF32("neck.reassemble_stage.layers.2.projection.bias", [192]));

// Stage 3: 384 -> 384 (1x1 conv), Conv2d(384 -> 384, k=3, s=2, p=1)
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.3.projection.weight", [384, HIDDEN, 1, 1]),
  384,
  HIDDEN,
);
pushF32(getF32("neck.reassemble_stage.layers.3.projection.bias", [384]));
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.3.resize.weight", [384, 384, 3, 3]),
  384,
  384 * 9,
);
pushF32(getF32("neck.reassemble_stage.layers.3.resize.bias", [384]));

// 6. DPT Neck: Scratch Convs (k=3, s=1, p=1, no bias)
const neckChannels = [48, 96, 192, 384] as const;
for (let i = 0; i < 4; i++) {
  const ch = neckChannels[i]!;
  pushConvMatrix(getF32(`neck.convs.${i}.weight`, [FUSION_HIDDEN, ch, 3, 3]), FUSION_HIDDEN, ch * 9);
}

// 7. DPT Neck: Fusion Stage (layers 0..3; layer 0 operates on deepest stage without residual_layer1)
for (let i = 0; i < 4; i++) {
  const p = `neck.fusion_stage.layers.${i}`;
  if (i > 0) {
    pushConvMatrix(
      getF32(`${p}.residual_layer1.convolution1.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 3, 3]),
      FUSION_HIDDEN,
      FUSION_HIDDEN * 9,
    );
    pushF32(getF32(`${p}.residual_layer1.convolution1.bias`, [FUSION_HIDDEN]));
    pushConvMatrix(
      getF32(`${p}.residual_layer1.convolution2.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 3, 3]),
      FUSION_HIDDEN,
      FUSION_HIDDEN * 9,
    );
    pushF32(getF32(`${p}.residual_layer1.convolution2.bias`, [FUSION_HIDDEN]));
  }
  pushConvMatrix(
    getF32(`${p}.residual_layer2.convolution1.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 3, 3]),
    FUSION_HIDDEN,
    FUSION_HIDDEN * 9,
  );
  pushF32(getF32(`${p}.residual_layer2.convolution1.bias`, [FUSION_HIDDEN]));
  pushConvMatrix(
    getF32(`${p}.residual_layer2.convolution2.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 3, 3]),
    FUSION_HIDDEN,
    FUSION_HIDDEN * 9,
  );
  pushF32(getF32(`${p}.residual_layer2.convolution2.bias`, [FUSION_HIDDEN]));
  pushConvMatrix(
    getF32(`${p}.projection.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 1, 1]),
    FUSION_HIDDEN,
    FUSION_HIDDEN,
  );
  pushF32(getF32(`${p}.projection.bias`, [FUSION_HIDDEN]));
}

// 8. DPT Depth Estimation Head
pushConvMatrix(
  getF32("head.conv1.weight", [HEAD_HIDDEN, FUSION_HIDDEN, 3, 3]),
  HEAD_HIDDEN,
  FUSION_HIDDEN * 9,
);
pushF32(getF32("head.conv1.bias", [HEAD_HIDDEN]));
pushConvMatrix(
  getF32("head.conv2.weight", [HEAD_HIDDEN, HEAD_HIDDEN, 3, 3]),
  HEAD_HIDDEN,
  HEAD_HIDDEN * 9,
);
pushF32(getF32("head.conv2.bias", [HEAD_HIDDEN]));
pushConvMatrix(getF32("head.conv3.weight", [1, HEAD_HIDDEN, 1, 1]), 1, HEAD_HIDDEN);
pushF32(getF32("head.conv3.bias", [1]));

// Verify all 287 tensors are accounted for
const expectedUnused = new Set([
  "backbone.embeddings.mask_token",
  "neck.fusion_stage.layers.0.residual_layer1.convolution1.weight",
  "neck.fusion_stage.layers.0.residual_layer1.convolution1.bias",
  "neck.fusion_stage.layers.0.residual_layer1.convolution2.weight",
  "neck.fusion_stage.layers.0.residual_layer1.convolution2.bias",
]);
const allKeys = Object.keys(hdr).filter((k) => k !== "__metadata__");
const unaccounted = allKeys.filter((k) => !consumed.has(k) && !expectedUnused.has(k));
if (unaccounted.length > 0) {
  throw new Error(`Unaccounted tensors in safetensors: ${unaccounted.join(", ")}`);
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
  `Wrote ${outPath} (vit=${vitPrecArg}, conv=${convPrecArg}, ${consumed.size}/${allKeys.length} tensors): ${totalBytes} bytes (${(totalBytes / 1048576).toFixed(2)} MiB)`,
);
