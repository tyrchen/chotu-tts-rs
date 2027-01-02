#!/usr/bin/env bun
/**
 * Zero-Python ONNX -> `.yolox` compact binary converter for Apache-2.0 YOLOX-Nano
 * (`yolox_nano.onnx`, 0.91M params, 113 pre-folded Convs, 80 COCO classes).
 *
 * Verifies every single one of the 113 Conv nodes against the exact YOLOX-Nano
 * CSPDarknet + SPP + PAFPN + 3-scale decoupled head specification (`out_c`, `in_c`,
 * `kernel`, `stride`, `pad`, `groups`, bias shape) and packs weights as per-channel
 * symmetric INT8 (~0.90 MiB) or FP16 (~1.76 MiB) with FP32 biases.
 *
 * Usage:
 *   bun models/yolox-nano/web/scripts/convert-onnx.ts <yolox_nano.onnx> <out.yolox> [i8|fp16]
 */

const [onnxPath, outPath, precArg = "i8"] = process.argv.slice(2);
if (!onnxPath || !outPath) {
  console.error("Usage: bun convert-onnx.ts <yolox_nano.onnx> <out.yolox> [i8|fp16]");
  process.exit(1);
}
const precCode = precArg === "fp16" ? 1 : precArg === "i8" ? 2 : -1;
if (precCode < 0) throw new Error(`Unsupported precision: ${precArg} (expected i8 | fp16)`);

const buf = new Uint8Array(await Bun.file(onnxPath).arrayBuffer());
const td = new TextDecoder();

function readVarint(b: Uint8Array, pos: number): [bigint, number] {
  let res = 0n;
  let shift = 0n;
  while (true) {
    const byte = b[pos++]!;
    res |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) break;
    shift += 7n;
  }
  return [res, pos];
}

interface Field {
  num: number;
  wt: number;
  val: bigint | Uint8Array;
}

function parseFields(b: Uint8Array, start = 0, end = b.length): Field[] {
  const fields: Field[] = [];
  let pos = start;
  while (pos < end) {
    const [tag, p1] = readVarint(b, pos);
    pos = p1;
    const num = Number(tag >> 3n);
    const wt = Number(tag & 7n);
    if (wt === 0) {
      const [v, p2] = readVarint(b, pos);
      pos = p2;
      fields.push({ num, wt, val: v });
    } else if (wt === 1) {
      fields.push({ num, wt, val: b.subarray(pos, pos + 8) });
      pos += 8;
    } else if (wt === 2) {
      const [len, p2] = readVarint(b, pos);
      pos = p2;
      fields.push({ num, wt, val: b.subarray(pos, pos + Number(len)) });
      pos += Number(len);
    } else if (wt === 5) {
      fields.push({ num, wt, val: b.subarray(pos, pos + 4) });
      pos += 4;
    }
  }
  return fields;
}

function parsePackedVarints(b: Uint8Array): number[] {
  const out: number[] = [];
  let pos = 0;
  while (pos < b.length) {
    const [v, p2] = readVarint(b, pos);
    pos = p2;
    out.push(Number(BigInt.asIntN(64, v)));
  }
  return out;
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

type ConvSpec = readonly [
  outC: number,
  inC: number,
  k: number,
  stride: number,
  pad: number,
  groups: number,
];

function dwConvSpecs(inC: number, outC: number, stride: number): ConvSpec[] {
  return [
    [inC, inC, 3, stride, 1, inC],
    [outC, inC, 1, 1, 0, 1],
  ];
}

function bottleneckSpecs(c: number): ConvSpec[] {
  return [
    [c, c, 1, 1, 0, 1],
    ...dwConvSpecs(c, c, 1),
  ];
}

function cspSpecs(inC: number, outC: number, n: number): ConvSpec[] {
  const hidden = outC / 2;
  const specs: ConvSpec[] = [
    [hidden, inC, 1, 1, 0, 1],
    [hidden, inC, 1, 1, 0, 1],
  ];
  for (let i = 0; i < n; i++) {
    specs.push(...bottleneckSpecs(hidden));
  }
  specs.push([outC, outC, 1, 1, 0, 1]);
  return specs;
}

function headScaleSpecs(inC: number): ConvSpec[] {
  return [
    [64, inC, 1, 1, 0, 1], // stem
    ...dwConvSpecs(64, 64, 1), // cls_conv0
    ...dwConvSpecs(64, 64, 1), // cls_conv1
    [80, 64, 1, 1, 0, 1], // cls_pred
    ...dwConvSpecs(64, 64, 1), // reg_conv0
    ...dwConvSpecs(64, 64, 1), // reg_conv1
    [4, 64, 1, 1, 0, 1], // reg_pred
    [1, 64, 1, 1, 0, 1], // obj_pred
  ];
}

const EXPECTED_CONVS: ConvSpec[] = [
  // Stem after Focus 2x2 ([3,416,416] -> [12,208,208])
  [16, 12, 3, 1, 1, 1],
  // dark2 (stride 4)
  ...dwConvSpecs(16, 32, 2),
  ...cspSpecs(32, 32, 1),
  // dark3 (stride 8 -> C3)
  ...dwConvSpecs(32, 64, 2),
  ...cspSpecs(64, 64, 3),
  // dark4 (stride 16 -> C4)
  ...dwConvSpecs(64, 128, 2),
  ...cspSpecs(128, 128, 3),
  // dark5 (stride 32 -> C5): DWConv + SPP + CSPLayer(shortcut=false)
  ...dwConvSpecs(128, 256, 2),
  [128, 256, 1, 1, 0, 1], // spp.conv1
  [256, 512, 1, 1, 0, 1], // spp.conv2
  ...cspSpecs(256, 256, 1),
  // PAFPN top-down
  [128, 256, 1, 1, 0, 1], // lateral_conv0
  ...cspSpecs(256, 128, 1), // C3_p4
  [64, 128, 1, 1, 0, 1], // reduce_conv1
  ...cspSpecs(128, 64, 1), // C3_p3 -> P3
  // PAFPN bottom-up
  ...dwConvSpecs(64, 64, 2), // bu_conv2
  ...cspSpecs(128, 128, 1), // C3_n3 -> P4
  ...dwConvSpecs(128, 128, 2), // bu_conv1
  ...cspSpecs(256, 256, 1), // C3_n4 -> P5
  // 3-scale decoupled heads (P3: 64, P4: 128, P5: 256)
  ...headScaleSpecs(64),
  ...headScaleSpecs(128),
  ...headScaleSpecs(256),
];

if (EXPECTED_CONVS.length !== 113) {
  throw new Error(`Internal spec table mismatch: ${EXPECTED_CONVS.length} !== 113`);
}

const model = parseFields(buf);
const graph = parseFields(model.find((f) => f.num === 7)!.val as Uint8Array);

const inits = new Map<string, { dims: number[]; data: Float32Array }>();
for (const inf of graph.filter((f) => f.num === 5)) {
  const tf = parseFields(inf.val as Uint8Array);
  const dtype = Number((tf.find((x) => x.num === 2)?.val as bigint | undefined) ?? 0n);
  if (dtype !== 1) continue;
  const dims = tf.filter((x) => x.num === 1).map((x) => Number(x.val as bigint));
  const name = td.decode((tf.find((x) => x.num === 8)?.val as Uint8Array) ?? new Uint8Array());
  const raw = tf.find((x) => x.num === 9)?.val as Uint8Array | undefined;
  if (!raw) continue;
  const copy = new Uint8Array(raw.length);
  copy.set(raw);
  inits.set(name, { dims, data: new Float32Array(copy.buffer) });
}

interface ConvNode {
  name: string;
  wName: string;
  bName: string;
  stride: number;
  pad: number;
  group: number;
  kernel: number;
}

const convNodes: ConvNode[] = [];
for (const nf of graph.filter((f) => f.num === 1)) {
  const f = parseFields(nf.val as Uint8Array);
  const op = td.decode(f.find((x) => x.num === 4)!.val as Uint8Array);
  if (op !== "Conv") continue;
  const name = f.find((x) => x.num === 3)
    ? td.decode(f.find((x) => x.num === 3)!.val as Uint8Array)
    : `Conv_${convNodes.length}`;
  const ins = f.filter((x) => x.num === 1).map((x) => td.decode(x.val as Uint8Array));

  let group = 1;
  let strides = [1, 1];
  let pads = [0, 0, 0, 0];
  let kernelShape = [1, 1];
  for (const af of f.filter((x) => x.num === 5)) {
    const a = parseFields(af.val as Uint8Array);
    const aname = td.decode(a.find((x) => x.num === 1)!.val as Uint8Array);
    const iVal = a.find((x) => x.num === 3);
    const intsVals = a.filter((x) => x.num === 8);
    if (aname === "group" && iVal) {
      group = Number(BigInt.asIntN(64, iVal.val as bigint));
    } else if (intsVals.length > 0) {
      const arr: number[] = [];
      for (const iv of intsVals) {
        if (iv.wt === 0) arr.push(Number(BigInt.asIntN(64, iv.val as bigint)));
        else if (iv.wt === 2) arr.push(...parsePackedVarints(iv.val as Uint8Array));
      }
      if (aname === "strides") strides = arr;
      else if (aname === "pads") pads = arr;
      else if (aname === "kernel_shape") kernelShape = arr;
    }
  }
  if (strides[0] !== strides[1]) {
    throw new Error(`${name}: non-square stride ${JSON.stringify(strides)}`);
  }
  if (kernelShape[0] !== kernelShape[1]) {
    throw new Error(`${name}: non-square kernel ${JSON.stringify(kernelShape)}`);
  }
  if (pads[0] !== pads[1] || pads[0] !== pads[2] || pads[0] !== pads[3]) {
    throw new Error(`${name}: asymmetric pads ${JSON.stringify(pads)}`);
  }
  if (!ins[1] || !ins[2]) {
    throw new Error(`${name}: missing weight or bias initializer`);
  }
  convNodes.push({
    name,
    wName: ins[1],
    bName: ins[2],
    stride: strides[0]!,
    pad: pads[0]!,
    group,
    kernel: kernelShape[0]!,
  });
}

if (convNodes.length !== EXPECTED_CONVS.length) {
  throw new Error(
    `Unexpected YOLOX-Nano conv count: got ${convNodes.length}, expected ${EXPECTED_CONVS.length}`,
  );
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
function pushMatrix(arr: Float32Array, rows: number, cols: number) {
  if (precCode === 1) {
    const b = new Uint8Array(arr.length * 2);
    const dv = new DataView(b.buffer);
    for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, f32ToF16(arr[i]!), true);
    chunks.push(b);
  } else {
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
}

// Header (8 bytes): "YLOX" + u16 version (1) + u16 precision (1=fp16, 2=i8)
chunks.push(new TextEncoder().encode("YLOX"));
pushU16(1);
pushU16(precCode);

let totalWeightElems = 0;
let totalBiasElems = 0;

for (let i = 0; i < convNodes.length; i++) {
  const cn = convNodes[i]!;
  const [expOutC, expInC, expK, expStride, expPad, expGroups] = EXPECTED_CONVS[i]!;
  const wInit = inits.get(cn.wName);
  const bInit = inits.get(cn.bName);
  if (!wInit || !bInit) {
    throw new Error(`Conv[${i}] (${cn.name}): missing weight/bias initializer`);
  }
  const expInPerGroup = expInC / expGroups;
  const [wOutC, wInG, wKh, wKw] = wInit.dims;
  if (
    wOutC !== expOutC ||
    wInG !== expInPerGroup ||
    wKh !== expK ||
    wKw !== expK ||
    cn.stride !== expStride ||
    cn.pad !== expPad ||
    cn.group !== expGroups ||
    bInit.dims.length !== 1 ||
    bInit.dims[0] !== expOutC
  ) {
    throw new Error(
      `Conv[${i}] (${cn.name}) mismatch: got w=${JSON.stringify(wInit.dims)} b=${JSON.stringify(bInit.dims)} s=${cn.stride} p=${cn.pad} g=${cn.group}, expected w=[${expOutC},${expInPerGroup},${expK},${expK}] b=[${expOutC}] s=${expStride} p=${expPad} g=${expGroups}`,
    );
  }
  const cols = expInPerGroup * expK * expK;
  pushMatrix(wInit.data, expOutC, cols);
  pushF32(bInit.data);
  totalWeightElems += wInit.data.length;
  totalBiasElems += bInit.data.length;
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
  `Verified all ${convNodes.length} Conv layers (${(totalWeightElems + totalBiasElems).toLocaleString()} params).`,
);
console.log(
  `Wrote ${outPath} (${precArg}): ${totalBytes.toLocaleString()} bytes (${(totalBytes / 1048576).toFixed(2)} MiB)`,
);
