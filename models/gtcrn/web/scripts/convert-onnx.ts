#!/usr/bin/env bun
/**
 * Zero-dependency ONNX -> `.gtcrn` compact binary exporter for GTCRN (16 kHz speech enhancement).
 *
 * Extracts all weights from MIT-licensed `gtcrn_simple.onnx` (48.2K params, Xiaobin-Rong/gtcrn):
 * - Folds all 11 decoder BatchNormalization layers into their preceding ConvTranspose weights/biases (`eps = 1e-5`)
 * - Transposes decoder 1x1 pointwise ConvTranspose weights to `[C_out, C_in]` and flips 3x3 depthwise
 *   ConvTranspose kernels 180° so Rust executes them directly via `tensa_zoo_rt::conv::depthwise_conv2d_f32`
 * - Permutes all 14 ONNX GRU layers from `[z, r, h]` to PyTorch/tensa `[r, z, n]` gate order (preserving
 *   separate `b_ih` and `b_hh` for exact `linear_before_reset = 1` semantics)
 * - Transposes ERB `[192, 64]` / `[64, 192]` and FC matrices for contiguous SIMD dot products
 * - Packs a compact `GTCR` v1 binary (`fp16` ~101 KB or `fp32` ~189 KB)
 *
 * Usage:
 *   bun models/gtcrn/web/scripts/convert-onnx.ts <gtcrn_simple.onnx> <out.gtcrn> [fp16|fp32]
 */

import {
  BinaryWriter,
  parseOnnxInitializers,
  parsePackedVarints,
  parseProtoFields,
  transpose2d,
} from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [onnxPath, outPath, precisionArg = "fp16"] = process.argv.slice(2);
if (!onnxPath || !outPath) {
  console.error("Usage: bun convert-onnx.ts <gtcrn_simple.onnx> <out.gtcrn> [fp16|fp32]");
  process.exit(1);
}

const precisionCode = precisionArg === "fp32" ? 0 : precisionArg === "fp16" ? 1 : -1;
if (precisionCode < 0) {
  throw new Error(`Unsupported precision: ${precisionArg} (expected fp32 | fp16)`);
}

const buf = new Uint8Array(await Bun.file(onnxPath).arrayBuffer());
const td = new TextDecoder();

function parseSignedVarint(v: bigint): number {
  return Number(BigInt.asIntN(64, v));
}

interface OnnxNode {
  op: string;
  inputs: string[];
  outputs: string[];
  attrs: Map<string, number | number[] | string>;
}

// Parse ONNX ModelProto -> GraphProto initializers & nodes
const tensors = parseOnnxInitializers(buf, { fp32Only: true });
const model = parseProtoFields(buf);
const graph = parseProtoFields(model.find((f) => f.num === 7)!.val as Uint8Array);

const nodes: OnnxNode[] = graph
  .filter((f) => f.num === 1)
  .map((n) => {
    const fs = parseProtoFields(n.val as Uint8Array);
    const inputs = fs.filter((x) => x.num === 1).map((x) => td.decode(x.val as Uint8Array));
    const outputs = fs.filter((x) => x.num === 2).map((x) => td.decode(x.val as Uint8Array));
    const op = td.decode((fs.find((x) => x.num === 4)?.val as Uint8Array) ?? new Uint8Array());
    const attrs = new Map<string, number | number[] | string>();
    for (const af of fs.filter((x) => x.num === 5)) {
      const afs = parseProtoFields(af.val as Uint8Array);
      const aname = td.decode((afs.find((x) => x.num === 1)?.val as Uint8Array) ?? new Uint8Array());
      const fVal = afs.find((x) => x.num === 2);
      const iVal = afs.find((x) => x.num === 3);
      const sVal = afs.find((x) => x.num === 4);
      const intsVals = afs.filter((x) => x.num === 8);
      if (fVal) {
        const b = fVal.val as Uint8Array;
        attrs.set(aname, new DataView(b.buffer, b.byteOffset, 4).getFloat32(0, true));
      } else if (iVal) {
        attrs.set(aname, parseSignedVarint(iVal.val as bigint));
      } else if (sVal) {
        attrs.set(aname, td.decode(sVal.val as Uint8Array));
      } else if (intsVals.length > 0) {
        attrs.set(
          aname,
          intsVals.flatMap((x) =>
            x.wt === 2
              ? parsePackedVarints(x.val as Uint8Array)
              : [parseSignedVarint(x.val as bigint)],
          ),
        );
      }
    }
    return { op, inputs, outputs, attrs };
  });

function getTensor(name: string, expectedDims?: number[]): Float32Array {
  const t = tensors.get(name);
  if (!t) throw new Error(`Missing tensor: ${name}`);
  if (expectedDims) {
    if (
      t.dims.length !== expectedDims.length ||
      t.dims.some((d, i) => d !== expectedDims[i])
    ) {
      throw new Error(
        `Tensor ${name} shape [${t.dims.join(",")}] != expected [${expectedDims.join(",")}]`,
      );
    }
  }
  return t.data;
}

/**
 * Permutes a single-direction ONNX GRU weight/bias tensor from `[z(0), r(1), h(2)]`
 * to PyTorch/tensa `[r(1), z(0), n(2)]` gate order.
 */
function permuteGruGates(src: Float32Array, hidden: number, cols: number): Float32Array {
  const dst = new Float32Array(src.length);
  const block = hidden * cols;
  const perm = [1, 0, 2]; // dstGate 0=r<-src 1, 1=z<-src 0, 2=n<-src 2
  for (let dstGate = 0; dstGate < 3; dstGate++) {
    const srcGate = perm[dstGate]!;
    dst.set(src.subarray(srcGate * block, (srcGate + 1) * block), dstGate * block);
  }
  return dst;
}

interface GruConverted {
  wIh: Float32Array;
  wHh: Float32Array;
  bIh: Float32Array;
  bHh: Float32Array;
}

function extractGruDirection(
  node: OnnxNode,
  dir: number,
  hidden: number,
  inDim: number,
): GruConverted {
  const numDirs = dir === 0 && node.attrs.get("direction") !== "bidirectional" ? 1 : 2;
  const wAll = getTensor(node.inputs[1]!, [numDirs, 3 * hidden, inDim]);
  const rAll = getTensor(node.inputs[2]!, [numDirs, 3 * hidden, hidden]);
  const bAll = getTensor(node.inputs[3]!, [numDirs, 6 * hidden]);

  const wOff = dir * 3 * hidden * inDim;
  const rOff = dir * 3 * hidden * hidden;
  const bOff = dir * 6 * hidden;

  const wIh = permuteGruGates(wAll.subarray(wOff, wOff + 3 * hidden * inDim), hidden, inDim);
  const wHh = permuteGruGates(rAll.subarray(rOff, rOff + 3 * hidden * hidden), hidden, hidden);
  const bIh = permuteGruGates(bAll.subarray(bOff, bOff + 3 * hidden), hidden, 1);
  const bHh = permuteGruGates(bAll.subarray(bOff + 3 * hidden, bOff + 6 * hidden), hidden, 1);
  return { wIh, wHh, bIh, bHh };
}

/**
 * Folds BatchNormalization `(gamma, beta, mean, var, eps)` directly into the preceding
 * ONNX ConvTranspose weight `[C_in, C_out / groups, Kh, Kw]` and bias `[C_out]`.
 */
function foldConvTransposeBn(
  convNode: OnnxNode,
  bnNode: OnnxNode,
  cIn: number,
  cOut: number,
  kh: number,
  kw: number,
  groups: number,
): { weight: Float32Array; bias: Float32Array } {
  const cInG = cIn / groups;
  const cOutG = cOut / groups;
  const w = getTensor(convNode.inputs[1]!, [cIn, cOutG, kh, kw]);
  const b = getTensor(convNode.inputs[2]!, [cOut]);

  const gamma = getTensor(bnNode.inputs[1]!, [cOut]);
  const beta = getTensor(bnNode.inputs[2]!, [cOut]);
  const mean = getTensor(bnNode.inputs[3]!, [cOut]);
  const variance = getTensor(bnNode.inputs[4]!, [cOut]);
  const eps = (bnNode.attrs.get("epsilon") as number | undefined) ?? 1e-5;

  const scale = new Float32Array(cOut);
  const bNew = new Float32Array(cOut);
  for (let oc = 0; oc < cOut; oc++) {
    const s = gamma[oc]! / Math.sqrt(variance[oc]! + eps);
    scale[oc] = s;
    bNew[oc] = (b[oc]! - mean[oc]!) * s + beta[oc]!;
  }

  const wNew = new Float32Array(w.length);
  const kSize = kh * kw;
  for (let g = 0; g < groups; g++) {
    for (let icL = 0; icL < cInG; icL++) {
      const ic = g * cInG + icL;
      for (let ocL = 0; ocL < cOutG; ocL++) {
        const oc = g * cOutG + ocL;
        const s = scale[oc]!;
        const base = (ic * cOutG + ocL) * kSize;
        for (let k = 0; k < kSize; k++) {
          wNew[base + k] = w[base + k]! * s;
        }
      }
    }
  }
  return { weight: wNew, bias: bNew };
}

/** Flips each 3x3 depthwise kernel 180 degrees so ConvTranspose(stride=1) == Conv2d(stride=1). */
function flipDepthwise3x3(w: Float32Array, channels: number): Float32Array {
  const out = new Float32Array(w.length);
  for (let c = 0; c < channels; c++) {
    const base = c * 9;
    for (let ky = 0; ky < 3; ky++) {
      for (let kx = 0; kx < 3; kx++) {
        out[base + (2 - ky) * 3 + (2 - kx)] = w[base + ky * 3 + kx]!;
      }
    }
  }
  return out;
}

// Collect parameterized operator nodes in topological execution order
const convNodes = nodes.filter((n) => n.op === "Conv");
const convTNodes = nodes.filter((n) => n.op === "ConvTranspose");
const bnNodes = nodes.filter((n) => n.op === "BatchNormalization");
const preluNodes = nodes.filter((n) => n.op === "PRelu");
const gruNodes = nodes.filter((n) => n.op === "GRU");
const matmulNodes = nodes.filter((n) => n.op === "MatMul");

if (
  convNodes.length !== 11 ||
  convTNodes.length !== 11 ||
  bnNodes.length !== 11 ||
  preluNodes.length !== 15 ||
  gruNodes.length !== 14 ||
  matmulNodes.length !== 12
) {
  throw new Error(
    `Unexpected GTCRN graph counts: conv=${convNodes.length} convT=${convTNodes.length} bn=${bnNodes.length} prelu=${preluNodes.length} gru=${gruNodes.length} matmul=${matmulNodes.length}`,
  );
}

// Verify decoder ConvTranspose -> BatchNormalization exact pairing
for (let i = 0; i < 11; i++) {
  if (bnNodes[i]!.inputs[0] !== convTNodes[i]!.outputs[0]) {
    throw new Error(`BN[${i}] input ${bnNodes[i]!.inputs[0]} != ConvTranspose[${i}] output ${convTNodes[i]!.outputs[0]}`);
  }
}

const writer = new BinaryWriter(256 * 1024);
function pushWeights(arr: Float32Array) {
  if (precisionCode === 0) {
    writer.writeF32Array(arr);
  } else {
    writer.writeF16Array(arr);
  }
}
function pushGru(g: GruConverted) {
  pushWeights(g.wIh);
  pushWeights(g.wHh);
  writer.writeF32Array(g.bIh).writeF32Array(g.bHh);
}

// 1. Header (16 bytes)
writer
  .writeMagic("GTCR")
  .writeU16(1) // format version
  .writeU16(precisionCode) // 0=fp32, 1=fp16
  .writeU32(16000) // sample rate
  .writeU16(512) // n_fft
  .writeU16(256); // hop_size

// 2. ERB compress & expand matrices (transposed for contiguous SIMD dot products)
const erbBm = getTensor(matmulNodes[0]!.inputs[1]!, [192, 64]);
const erbBs = getTensor(matmulNodes[11]!.inputs[1]!, [64, 192]);
pushWeights(transpose2d(erbBm, 192, 64)); // [64, 192]
pushWeights(transpose2d(erbBs, 64, 192)); // [192, 64]

// 3. Encoder Conv0 & Conv1 (BN already folded in gtcrn_simple.onnx)
pushWeights(getTensor(convNodes[0]!.inputs[1]!, [16, 9, 1, 5]));
writer.writeF32Array(getTensor(convNodes[0]!.inputs[2]!, [16]));
writer.writeF32(getTensor(preluNodes[0]!.inputs[1]!, [1, 1, 1])[0]!);

pushWeights(getTensor(convNodes[1]!.inputs[1]!, [16, 8, 1, 5]));
writer.writeF32Array(getTensor(convNodes[1]!.inputs[2]!, [16]));
writer.writeF32(getTensor(preluNodes[1]!.inputs[1]!, [1, 1, 1])[0]!);

// 4. Three Encoder GTConvBlocks (dilations 1, 2, 5)
const encDils = [1, 2, 5];
for (let i = 0; i < 3; i++) {
  const pc1Node = convNodes[2 + i * 3]!;
  const dcNode = convNodes[3 + i * 3]!;
  const pc2Node = convNodes[4 + i * 3]!;
  const dils = dcNode.attrs.get("dilations") as number[];
  if (dils[0] !== encDils[i] || dils[1] !== 1) {
    throw new Error(`Encoder GTConvBlock ${i} dilation [${dils}] != [${encDils[i]}, 1]`);
  }
  pushWeights(getTensor(pc1Node.inputs[1]!, [16, 24, 1, 1]));
  writer.writeF32Array(getTensor(pc1Node.inputs[2]!, [16]));
  writer.writeF32(getTensor(preluNodes[2 + i * 2]!.inputs[1]!, [1, 1, 1])[0]!);

  pushWeights(getTensor(dcNode.inputs[1]!, [16, 1, 3, 3]));
  writer.writeF32Array(getTensor(dcNode.inputs[2]!, [16]));
  writer.writeF32(getTensor(preluNodes[3 + i * 2]!.inputs[1]!, [1, 1, 1])[0]!);

  pushWeights(getTensor(pc2Node.inputs[1]!, [8, 16, 1, 1]));
  writer.writeF32Array(getTensor(pc2Node.inputs[2]!, [8]));

  pushGru(extractGruDirection(gruNodes[i]!, 0, 16, 8));
  const traFcW = getTensor(matmulNodes[1 + i]!.inputs[1]!, [16, 8]);
  pushWeights(transpose2d(traFcW, 16, 8)); // [8, 16]
  writer.writeF32Array(getTensor(`encoder.en_convs.${2 + i}.tra.att_fc.bias`, [8]));
}

// 5. Two DPGRNN Blocks
for (let b = 0; b < 2; b++) {
  const prefix = `dpgrnn${b + 1}`;
  const gBase = 3 + b * 4;
  const mBase = 4 + b * 2;

  // Intra-frequency Grouped BiGRU: 2 groups x 2 directions (hidden=4, in=8)
  for (let grp = 0; grp < 2; grp++) {
    const gn = gruNodes[gBase + grp]!;
    pushGru(extractGruDirection(gn, 0, 4, 8)); // forward
    pushGru(extractGruDirection(gn, 1, 4, 8)); // backward
  }
  const intraFcW = getTensor(matmulNodes[mBase]!.inputs[1]!, [16, 16]);
  pushWeights(transpose2d(intraFcW, 16, 16));
  writer
    .writeF32Array(getTensor(`${prefix}.intra_fc.bias`, [16]))
    .writeF32Array(getTensor(`${prefix}.intra_ln.weight`, [33, 16]))
    .writeF32Array(getTensor(`${prefix}.intra_ln.bias`, [33, 16]));

  // Inter-time Grouped Causal GRU: 2 groups (hidden=8, in=8)
  for (let grp = 0; grp < 2; grp++) {
    pushGru(extractGruDirection(gruNodes[gBase + 2 + grp]!, 0, 8, 8));
  }
  const interFcW = getTensor(matmulNodes[mBase + 1]!.inputs[1]!, [16, 16]);
  pushWeights(transpose2d(interFcW, 16, 16));
  writer
    .writeF32Array(getTensor(`${prefix}.inter_fc.bias`, [16]))
    .writeF32Array(getTensor(`${prefix}.inter_ln.weight`, [33, 16]))
    .writeF32Array(getTensor(`${prefix}.inter_ln.bias`, [33, 16]));
}

// 6. Three Decoder GTConvTransposeBlocks (dilations 5, 2, 1) with folded BN + kernel orientation normalized
const decDils = [5, 2, 1];
for (let i = 0; i < 3; i++) {
  const pc1Idx = i * 3;
  const dcIdx = i * 3 + 1;
  const pc2Idx = i * 3 + 2;

  const dils = convTNodes[dcIdx]!.attrs.get("dilations") as number[];
  if (dils[0] !== decDils[i] || dils[1] !== 1) {
    throw new Error(`Decoder GTConvTransposeBlock ${i} dilation [${dils}] != [${decDils[i]}, 1]`);
  }

  // point_conv1: ConvTranspose [24, 16, 1, 1] -> fold BN -> transpose to Conv1x1 [16, 24]
  const pc1 = foldConvTransposeBn(convTNodes[pc1Idx]!, bnNodes[pc1Idx]!, 24, 16, 1, 1, 1);
  pushWeights(transpose2d(pc1.weight, 24, 16));
  writer.writeF32Array(pc1.bias);
  writer.writeF32(getTensor(preluNodes[8 + i * 2]!.inputs[1]!, [1, 1, 1])[0]!);

  // depth_conv: ConvTranspose [16, 1, 3, 3] group=16 -> fold BN -> flip 180° for depthwise_conv2d_f32
  const dc = foldConvTransposeBn(convTNodes[dcIdx]!, bnNodes[dcIdx]!, 16, 16, 3, 3, 16);
  pushWeights(flipDepthwise3x3(dc.weight, 16));
  writer.writeF32Array(dc.bias);
  writer.writeF32(getTensor(preluNodes[9 + i * 2]!.inputs[1]!, [1, 1, 1])[0]!);

  // point_conv2: ConvTranspose [16, 8, 1, 1] -> fold BN -> transpose to Conv1x1 [8, 16]
  const pc2 = foldConvTransposeBn(convTNodes[pc2Idx]!, bnNodes[pc2Idx]!, 16, 8, 1, 1, 1);
  pushWeights(transpose2d(pc2.weight, 16, 8));
  writer.writeF32Array(pc2.bias);

  pushGru(extractGruDirection(gruNodes[11 + i]!, 0, 16, 8));
  const traFcW = getTensor(matmulNodes[8 + i]!.inputs[1]!, [16, 8]);
  pushWeights(transpose2d(traFcW, 16, 8)); // [8, 16]
  writer.writeF32Array(getTensor(`decoder.de_convs.${i}.tra.att_fc.bias`, [8]));
}

// 7. Decoder ConvTranspose3 (group=2, [16, 8, 1, 5]) & ConvTranspose4 (group=1, [16, 2, 1, 5]) with folded BN
const dec3 = foldConvTransposeBn(convTNodes[9]!, bnNodes[9]!, 16, 16, 1, 5, 2);
pushWeights(dec3.weight); // [16, 8, 5]
writer.writeF32Array(dec3.bias); // [16]
writer.writeF32(getTensor(preluNodes[14]!.inputs[1]!, [1, 1, 1])[0]!);

const dec4 = foldConvTransposeBn(convTNodes[10]!, bnNodes[10]!, 16, 2, 1, 5, 1);
pushWeights(dec4.weight); // [16, 2, 5]
writer.writeF32Array(dec4.bias); // [2]

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (${precisionArg}): ${out.byteLength} bytes (${(out.byteLength / 1024).toFixed(2)} KB)`,
);
