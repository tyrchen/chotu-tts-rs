#!/usr/bin/env bun
/**
 * Zero-Python ONNX -> `.mnet` compact binary converter for Apache-2.0 MODNet (`Xenova/modnet`).
 *
 * Pre-folds all 16 IBNorm half-channel BatchNorm layers directly into the preceding Conv2d
 * weights & biases, transposes SE-Block MatMul weights to `[out, in]`, and packs all 69
 * convolutions + 2 SE linears as INT8 (`~6.2 MiB`) or FP16 (`~12.4 MiB`).
 *
 * Usage:
 *   bun models/modnet/web/scripts/convert-onnx.ts <modnet.onnx> <out.mnet> [i8|fp16]
 */

import {
  BinaryWriter,
  parseOnnxInitializers,
  parseProtoFields,
  transpose2d,
  type OnnxTensor,
} from "../../../../crates/tensa-zoo-rt/web/pack-utils";

const [onnxPath, outPath, precArg = "i8"] = process.argv.slice(2);
if (!onnxPath || !outPath) {
  console.error("Usage: bun convert-onnx.ts <modnet.onnx> <out.mnet> [i8|fp16]");
  process.exit(1);
}
const precCode = precArg === "fp16" ? 1 : precArg === "i8" ? 2 : -1;
if (precCode < 0) throw new Error(`Unsupported precision: ${precArg} (expected i8 | fp16)`);

const buf = new Uint8Array(await Bun.file(onnxPath).arrayBuffer());
const td = new TextDecoder();

const inits = parseOnnxInitializers(buf, { fp32Only: true });
const model = parseProtoFields(buf);
const graph = parseProtoFields(model.find((f) => f.num === 7)!.val as Uint8Array);

// Collect Conv and MatMul nodes in topological graph order
interface ConvNode {
  wName: string;
  bName: string;
}
const convNodes: ConvNode[] = [];
const matmulNames: string[] = [];
for (const nf of graph.filter((f) => f.num === 1)) {
  const f = parseProtoFields(nf.val as Uint8Array);
  const op = td.decode(f.find((x) => x.num === 4)!.val as Uint8Array);
  const ins = f.filter((x) => x.num === 1).map((x) => td.decode(x.val as Uint8Array));
  if (op === "Conv") {
    convNodes.push({ wName: ins[1]!, bName: ins[2]! });
  } else if (op === "MatMul") {
    matmulNames.push(ins[1]!);
  }
}

if (convNodes.length !== 69 || matmulNames.length !== 2) {
  throw new Error(`Unexpected MODNet graph: convs=${convNodes.length}, matmuls=${matmulNames.length}`);
}

const writer = new BinaryWriter(precCode === 1 ? 14 * 1024 * 1024 : 7 * 1024 * 1024);

function pushMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precCode === 1) {
    writer.writeF16Array(arr);
  } else {
    writer.writePerChannelI8(arr, rows, cols);
  }
}

function getInit(name: string): OnnxTensor {
  const v = inits.get(name);
  if (!v) throw new Error(`Missing initializer: ${name}`);
  return v;
}

function pushConv(wName: string, bName: string, foldIbnPrefix?: string) {
  const wInit = getInit(wName);
  const bInit = getInit(bName);
  const outC = wInit.dims[0]!;
  const cols = wInit.data.length / outC;
  const w = new Float32Array(wInit.data);
  const b = new Float32Array(bInit.data);

  if (foldIbnPrefix) {
    // Pre-fold BatchNorm into channels 0..outC/2
    const gamma = getInit(`${foldIbnPrefix}.bnorm.weight`).data;
    const beta = getInit(`${foldIbnPrefix}.bnorm.bias`).data;
    const mean = getInit(`${foldIbnPrefix}.bnorm.running_mean`).data;
    const rvar = getInit(`${foldIbnPrefix}.bnorm.running_var`).data;
    const eps = 1e-5;
    const half = outC / 2;
    for (let c = 0; c < half; c++) {
      const scale = gamma[c]! / Math.sqrt(rvar[c]! + eps);
      const rowOff = c * cols;
      for (let j = 0; j < cols; j++) {
        w[rowOff + j] = w[rowOff + j]! * scale;
      }
      b[c] = (b[c]! - mean[c]!) * scale + beta[c]!;
    }
  }

  pushMatrix(w, outC, cols);
  writer.writeF32Array(b);
}

function pushTransposedMatMul(name: string, expectedIn: number, expectedOut: number) {
  const init = getInit(name);
  if (init.dims[0] !== expectedIn || init.dims[1] !== expectedOut) {
    throw new Error(`MatMul ${name} dims [${init.dims}] != [${expectedIn},${expectedOut}]`);
  }
  pushMatrix(transpose2d(init.data, expectedIn, expectedOut), expectedOut, expectedIn);
}

// Header (8 bytes)
writer.writeMagic("MNET").writeU16(1).writeU16(precCode);

// 1. MobileNetV2 Backbone: convNodes[0..52] (stem + 17 blocks + head, BN already pre-folded)
for (let i = 0; i < 52; i++) {
  pushConv(convNodes[i]!.wName, convNodes[i]!.bName);
}

// 2. SE-Block MatMuls
pushTransposedMatMul(matmulNames[0]!, 1280, 320);
pushTransposedMatMul(matmulNames[1]!, 320, 1280);

// 3. LRBranch + HRBranch + FusionBranch (convNodes[52..69])
for (let i = 52; i < 69; i++) {
  const cn = convNodes[i]!;
  // All 16 decoder convs except final f_branch.conv_f.1 have `.layers.1.bnorm.*`
  const ibnPrefix =
    cn.wName.endsWith(".layers.0.weight") && !cn.wName.includes("conv_f.1")
      ? cn.wName.replace(".layers.0.weight", ".layers.1")
      : undefined;
  pushConv(cn.wName, cn.bName, ibnPrefix);
}

const out = writer.toUint8Array();
await Bun.write(outPath, out);
console.log(
  `Wrote ${outPath} (${precArg}): ${out.byteLength} bytes (${(out.byteLength / 1048576).toFixed(2)} MiB)`,
);
