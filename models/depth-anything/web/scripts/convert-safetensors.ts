#!/usr/bin/env bun
/**
 * Zero-Python HuggingFace safetensors -> `.dpt` (`DPT2` v1) compact binary converter
 * for `depth-anything/Depth-Anything-V2-Small-hf` (Apache-2.0, 24.8M params,
 * DINOv2 ViT-Small + DPT multi-scale monocular depth estimation).
 *
 * Usage:
 *   bun models/depth-anything/web/scripts/convert-safetensors.ts <model.safetensors> <out.dpt> [q4|i8] [i8|fp16]
 */

import { BinaryWriter, parseSafetensors } from "../../../../crates/tensa-zoo-rt/web/pack-utils";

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

const st = parseSafetensors(new Uint8Array(await Bun.file(stPath).arrayBuffer()));
const consumed = new Set<string>();

function getF32(name: string, expectedShape: readonly number[]): Float32Array {
  const data = st.getFloat32(name, expectedShape, "F32");
  consumed.add(name);
  return data;
}

const writer = new BinaryWriter(20 * 1024 * 1024);

function pushVitMatrix(arr: Float32Array, rows: number, cols: number) {
  if (vitPrecCode === 2) {
    writer.writePerChannelI8(arr, rows, cols);
    return;
  }
  if (cols % 64 !== 0) {
    throw new Error(`Q4 Group-64 matrix cols (${cols}) must be divisible by 64`);
  }
  writer.writeGroupQ4(arr, rows, cols, 64);
}

function pushConvMatrix(arr: Float32Array, rows: number, cols: number) {
  if (convPrecCode === 1) {
    writer.writeF16Array(arr);
  } else {
    writer.writePerChannelI8(arr, rows, cols);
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
writer
  .writeMagic("DPT2")
  .writeU16(1) // format version
  .writeU16(vitPrecCode)
  .writeU16(convPrecCode)
  .writeU16(HIDDEN)
  .writeU16(LAYERS)
  .writeU16(HEADS)
  .writeU16(MLP_DIM)
  .writeU16(PATCH_SIZE)
  .writeU16(POS_GRID)
  .writeU16(FUSION_HIDDEN)
  .writeU16(HEAD_HIDDEN)
  .writeU16(0); // reserved

// 2. Backbone Embeddings
writer.writeF32Array(getF32("backbone.embeddings.cls_token", [1, 1, HIDDEN]));
writer.writeF16Array(
  getF32("backbone.embeddings.position_embeddings", [1, 1 + POS_GRID * POS_GRID, HIDDEN]),
);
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
writer.writeF32Array(getF32("backbone.embeddings.patch_embeddings.projection.bias", [HIDDEN]));

// 3. Backbone DINOv2 ViT-Small 12 Encoder Blocks
for (let l = 0; l < LAYERS; l++) {
  const p = `backbone.encoder.layer.${l}`;
  writer.writeF32Array(getF32(`${p}.norm1.weight`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.norm1.bias`, [HIDDEN]));

  pushVitMatrix(getF32(`${p}.attention.attention.query.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.attention.query.bias`, [HIDDEN]));
  pushVitMatrix(getF32(`${p}.attention.attention.key.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.attention.key.bias`, [HIDDEN]));
  pushVitMatrix(getF32(`${p}.attention.attention.value.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.attention.value.bias`, [HIDDEN]));
  pushVitMatrix(getF32(`${p}.attention.output.dense.weight`, [HIDDEN, HIDDEN]), HIDDEN, HIDDEN);
  writer.writeF32Array(getF32(`${p}.attention.output.dense.bias`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.layer_scale1.lambda1`, [HIDDEN]));

  writer.writeF32Array(getF32(`${p}.norm2.weight`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.norm2.bias`, [HIDDEN]));

  pushVitMatrix(getF32(`${p}.mlp.fc1.weight`, [MLP_DIM, HIDDEN]), MLP_DIM, HIDDEN);
  writer.writeF32Array(getF32(`${p}.mlp.fc1.bias`, [MLP_DIM]));
  pushVitMatrix(getF32(`${p}.mlp.fc2.weight`, [HIDDEN, MLP_DIM]), HIDDEN, MLP_DIM);
  writer.writeF32Array(getF32(`${p}.mlp.fc2.bias`, [HIDDEN]));
  writer.writeF32Array(getF32(`${p}.layer_scale2.lambda1`, [HIDDEN]));
}

// 4. Backbone Final LayerNorm (applied to each extracted stage [3, 6, 9, 12])
writer.writeF32Array(getF32("backbone.layernorm.weight", [HIDDEN]));
writer.writeF32Array(getF32("backbone.layernorm.bias", [HIDDEN]));

// 5. DPT Neck: Reassemble Stage (layers 0..3)
// Stage 0: 384 -> 48 (1x1 conv), ConvTranspose2d(48 -> 48, k=4, s=4)
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.0.projection.weight", [48, HIDDEN, 1, 1]),
  48,
  HIDDEN,
);
writer.writeF32Array(getF32("neck.reassemble_stage.layers.0.projection.bias", [48]));
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.0.resize.weight", [48, 48, 4, 4]),
  48,
  48 * 16,
);
writer.writeF32Array(getF32("neck.reassemble_stage.layers.0.resize.bias", [48]));

// Stage 1: 384 -> 96 (1x1 conv), ConvTranspose2d(96 -> 96, k=2, s=2)
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.1.projection.weight", [96, HIDDEN, 1, 1]),
  96,
  HIDDEN,
);
writer.writeF32Array(getF32("neck.reassemble_stage.layers.1.projection.bias", [96]));
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.1.resize.weight", [96, 96, 2, 2]),
  96,
  96 * 4,
);
writer.writeF32Array(getF32("neck.reassemble_stage.layers.1.resize.bias", [96]));

// Stage 2: 384 -> 192 (1x1 conv), identity resize
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.2.projection.weight", [192, HIDDEN, 1, 1]),
  192,
  HIDDEN,
);
writer.writeF32Array(getF32("neck.reassemble_stage.layers.2.projection.bias", [192]));

// Stage 3: 384 -> 384 (1x1 conv), Conv2d(384 -> 384, k=3, s=2, p=1)
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.3.projection.weight", [384, HIDDEN, 1, 1]),
  384,
  HIDDEN,
);
writer.writeF32Array(getF32("neck.reassemble_stage.layers.3.projection.bias", [384]));
pushConvMatrix(
  getF32("neck.reassemble_stage.layers.3.resize.weight", [384, 384, 3, 3]),
  384,
  384 * 9,
);
writer.writeF32Array(getF32("neck.reassemble_stage.layers.3.resize.bias", [384]));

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
    writer.writeF32Array(getF32(`${p}.residual_layer1.convolution1.bias`, [FUSION_HIDDEN]));
    pushConvMatrix(
      getF32(`${p}.residual_layer1.convolution2.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 3, 3]),
      FUSION_HIDDEN,
      FUSION_HIDDEN * 9,
    );
    writer.writeF32Array(getF32(`${p}.residual_layer1.convolution2.bias`, [FUSION_HIDDEN]));
  }
  pushConvMatrix(
    getF32(`${p}.residual_layer2.convolution1.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 3, 3]),
    FUSION_HIDDEN,
    FUSION_HIDDEN * 9,
  );
  writer.writeF32Array(getF32(`${p}.residual_layer2.convolution1.bias`, [FUSION_HIDDEN]));
  pushConvMatrix(
    getF32(`${p}.residual_layer2.convolution2.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 3, 3]),
    FUSION_HIDDEN,
    FUSION_HIDDEN * 9,
  );
  writer.writeF32Array(getF32(`${p}.residual_layer2.convolution2.bias`, [FUSION_HIDDEN]));
  pushConvMatrix(
    getF32(`${p}.projection.weight`, [FUSION_HIDDEN, FUSION_HIDDEN, 1, 1]),
    FUSION_HIDDEN,
    FUSION_HIDDEN,
  );
  writer.writeF32Array(getF32(`${p}.projection.bias`, [FUSION_HIDDEN]));
}

// 8. DPT Depth Estimation Head
pushConvMatrix(
  getF32("head.conv1.weight", [HEAD_HIDDEN, FUSION_HIDDEN, 3, 3]),
  HEAD_HIDDEN,
  FUSION_HIDDEN * 9,
);
writer.writeF32Array(getF32("head.conv1.bias", [HEAD_HIDDEN]));
pushConvMatrix(
  getF32("head.conv2.weight", [HEAD_HIDDEN, HEAD_HIDDEN, 3, 3]),
  HEAD_HIDDEN,
  HEAD_HIDDEN * 9,
);
writer.writeF32Array(getF32("head.conv2.bias", [HEAD_HIDDEN]));
pushConvMatrix(getF32("head.conv3.weight", [1, HEAD_HIDDEN, 1, 1]), 1, HEAD_HIDDEN);
writer.writeF32Array(getF32("head.conv3.bias", [1]));

// Verify all 287 tensors are accounted for
const expectedUnused = new Set([
  "backbone.embeddings.mask_token",
  "neck.fusion_stage.layers.0.residual_layer1.convolution1.weight",
  "neck.fusion_stage.layers.0.residual_layer1.convolution1.bias",
  "neck.fusion_stage.layers.0.residual_layer1.convolution2.weight",
  "neck.fusion_stage.layers.0.residual_layer1.convolution2.bias",
]);
const allKeys = st.keys();
const unaccounted = allKeys.filter((k) => !consumed.has(k) && !expectedUnused.has(k));
if (unaccounted.length > 0) {
  throw new Error(`Unaccounted tensors in safetensors: ${unaccounted.join(", ")}`);
}

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (vit=${vitPrecArg}, conv=${convPrecArg}, ${consumed.size}/${allKeys.length} tensors): ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB)`,
);
