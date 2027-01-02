/**
 * Zero-dependency binary weight packing, quantization, Safetensors parsing, and minimal
 * Protobuf/ONNX initializer decoding primitives shared across all `tensa-zoo` converter scripts.
 *
 * Uses only standard Web/ECMAScript typed arrays so it runs identically in Bun, Node, Deno,
 * and browsers with zero native or Python dependencies.
 */

const _convBuf = new ArrayBuffer(4);
const _convF32 = new Float32Array(_convBuf);
const _convU32 = new Uint32Array(_convBuf);
const _textEncoder = new TextEncoder();
const _textDecoder = new TextDecoder();

/**
 * Converts an IEEE-754 single-precision float (`number`) to IEEE-754 half-precision (`f16`)
 * 16-bit unsigned integer bits using round-to-nearest-even.
 */
export function f32ToF16Bits(val: number): number {
  _convF32[0] = val;
  const u32 = _convU32[0]!;
  const sign = (u32 >>> 16) & 0x8000;
  const rawExp = (u32 >>> 23) & 0xff;
  const exp = rawExp - 127 + 15;
  const mant = u32 & 0x007fffff;
  if (exp >= 31) {
    if (rawExp === 0xff && mant !== 0) {
      return sign | 0x7e00 | (mant >>> 13);
    }
    return sign | 0x7c00;
  }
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

/**
 * Converts IEEE-754 half-precision (`f16`) 16-bit unsigned integer bits to a JS `number` (`f32`).
 */
export function f16BitsToF32(bits: number): number {
  const h = bits & 0xffff;
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) {
    if (mant === 0) {
      _convU32[0] = sign;
      return _convF32[0]!;
    }
    let m = mant;
    let e = -14;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    m &= 0x03ff;
    _convU32[0] = sign | ((e + 127) << 23) | (m << 13);
    return _convF32[0]!;
  }
  if (exp === 31) {
    _convU32[0] = sign | 0x7f800000 | (mant << 13);
    return _convF32[0]!;
  }
  _convU32[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  return _convF32[0]!;
}

/**
 * Converts `bfloat16` 16-bit unsigned integer bits to a JS `number` (`f32`).
 */
export function bf16BitsToF32(bits: number): number {
  _convU32[0] = (bits & 0xffff) << 16;
  return _convF32[0]!;
}

/**
 * Transposes a 2D row-major `Float32Array` from `[rows, cols]` to `[cols, rows]`.
 */
export function transpose2d(src: Float32Array, rows: number, cols: number): Float32Array {
  if (src.length !== rows * cols) {
    throw new Error(`transpose2d length ${src.length} != ${rows} * ${cols}`);
  }
  const dst = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rOff = r * cols;
    for (let c = 0; c < cols; c++) {
      dst[c * rows + r] = src[rOff + c]!;
    }
  }
  return dst;
}

/** Per-channel symmetric INT8 quantization result. */
export interface QuantizedI8Result {
  /** Per-row FP32 scale factors (`maxAbs / 127`). */
  readonly scalesF32: Float32Array;
  /** Little-endian serialized scales (`rows * 2` bytes for `"f16"`, `rows * 4` for `"f32"`). */
  readonly scaleBytes: Uint8Array;
  /** Symmetric quantized weights `[rows * cols]` in `[-127, 127]`. */
  readonly data: Int8Array;
  readonly rows: number;
  readonly cols: number;
  readonly scaleFormat: "f16" | "f32";
}

/**
 * Quantizes a `[rows, cols]` weight matrix to symmetric per-channel INT8 (`[-127, 127]`)
 * with either IEEE-754 `f16` (default) or `f32` per-row scales.
 */
export function quantizePerChannelI8(
  weights: Float32Array,
  rows: number,
  cols: number,
  scaleFormat: "f16" | "f32" = "f16",
): QuantizedI8Result {
  if (weights.length !== rows * cols) {
    throw new Error(`INT8 matrix length mismatch: ${weights.length} != ${rows} * ${cols}`);
  }
  const scalesF32 = new Float32Array(rows);
  const scaleBytes = new Uint8Array(rows * (scaleFormat === "f16" ? 2 : 4));
  const sdv = new DataView(scaleBytes.buffer);
  const data = new Int8Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let maxAbs = 0;
    for (let c = 0; c < cols; c++) {
      const a = Math.abs(weights[off + c]!);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 1e-8 ? maxAbs / 127.0 : 1.0 / 127.0;
    scalesF32[r] = scale;
    if (scaleFormat === "f16") {
      sdv.setUint16(r * 2, f32ToF16Bits(scale), true);
    } else {
      sdv.setFloat32(r * 4, scale, true);
    }
    const inv = maxAbs > 1e-8 ? 127.0 / maxAbs : 0.0;
    for (let c = 0; c < cols; c++) {
      data[off + c] = Math.max(-127, Math.min(127, Math.round(weights[off + c]! * inv)));
    }
  }

  return { scalesF32, scaleBytes, data, rows, cols, scaleFormat };
}

/** Group-quantized 4-bit nibble packing result matching `tensa-cpu-kernels`. */
export interface QuantizedQ4Result {
  /** Little-endian IEEE-754 `f16` per-group scales (`rows * groupsPerRow * 2` bytes). */
  readonly scaleBytes: Uint8Array;
  /** Packed nibble pairs (`rows * (cols / 2)` bytes): lo = `q0 + 8`, hi = `q1 + 8`. */
  readonly packed: Uint8Array;
  readonly rows: number;
  readonly cols: number;
  readonly groupSize: number;
  readonly groupsPerRow: number;
}

/**
 * Quantizes a `[rows, cols]` weight matrix to group-wise symmetric 4-bit nibbles matching
 * `tensa-cpu-kernels` (`q in [-7, 7]` stored as `(q + 8)` lo/hi nibbles + `f16` per-group scales).
 */
export function quantizeGroupQ4(
  weights: Float32Array,
  rows: number,
  cols: number,
  groupSize = 64,
): QuantizedQ4Result {
  if (weights.length !== rows * cols) {
    throw new Error(`Q4 matrix length mismatch: ${weights.length} != ${rows} * ${cols}`);
  }
  if (cols % 2 !== 0) {
    throw new Error(`Q4 matrix cols (${cols}) must be even for nibble packing`);
  }
  if (groupSize <= 0 || groupSize % 2 !== 0) {
    throw new Error(`Q4 groupSize (${groupSize}) must be a positive even integer`);
  }
  const groupsPerRow = Math.ceil(cols / groupSize);
  const scaleBytes = new Uint8Array(rows * groupsPerRow * 2);
  const sdv = new DataView(scaleBytes.buffer);
  const halfCols = cols >>> 1;
  const packed = new Uint8Array(rows * halfCols);

  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    const pOff = r * halfCols;
    for (let g = 0; g < groupsPerRow; g++) {
      const k0 = g * groupSize;
      const k1 = Math.min(k0 + groupSize, cols);
      let maxAbs = 0;
      for (let k = k0; k < k1; k++) {
        const a = Math.abs(weights[off + k]!);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs > 1e-8 ? maxAbs / 7.0 : 1.0 / 7.0;
      sdv.setUint16((r * groupsPerRow + g) * 2, f32ToF16Bits(scale), true);
      const inv = maxAbs > 1e-8 ? 7.0 / maxAbs : 0.0;
      for (let k = k0; k < k1; k += 2) {
        const q0 = Math.max(-7, Math.min(7, Math.round(weights[off + k]! * inv))) + 8;
        const q1 = Math.max(-7, Math.min(7, Math.round(weights[off + k + 1]! * inv))) + 8;
        packed[pOff + (k >> 1)] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
      }
    }
  }

  return { scaleBytes, packed, rows, cols, groupSize, groupsPerRow };
}

/**
 * Growable little-endian binary writer backed by a dynamically resized `ArrayBuffer`.
 */
export class BinaryWriter {
  private buf: ArrayBuffer;
  private bytes: Uint8Array;
  private dv: DataView;
  private offset = 0;

  constructor(initialCapacity = 4096) {
    const cap = Math.max(64, initialCapacity);
    this.buf = new ArrayBuffer(cap);
    this.bytes = new Uint8Array(this.buf);
    this.dv = new DataView(this.buf);
  }

  /** Total number of bytes written so far. */
  get byteLength(): number {
    return this.offset;
  }

  private ensure(extra: number): void {
    const needed = this.offset + extra;
    if (needed <= this.buf.byteLength) return;
    let nextCap = this.buf.byteLength;
    while (nextCap < needed) {
      nextCap = nextCap < 64 * 1024 * 1024 ? nextCap * 2 : nextCap + 32 * 1024 * 1024;
    }
    const nextBuf = new ArrayBuffer(nextCap);
    const nextBytes = new Uint8Array(nextBuf);
    nextBytes.set(this.bytes.subarray(0, this.offset));
    this.buf = nextBuf;
    this.bytes = nextBytes;
    this.dv = new DataView(nextBuf);
  }

  /** Writes an ASCII/UTF-8 magic tag (e.g. `"BGE1"`, `"SVAD"`). */
  writeMagic(magic: string): this {
    return this.writeBytes(_textEncoder.encode(magic));
  }

  /** Writes an unsigned 8-bit integer. */
  writeU8(v: number): this {
    this.ensure(1);
    this.bytes[this.offset++] = v & 0xff;
    return this;
  }

  /** Writes a little-endian unsigned 16-bit integer. */
  writeU16(v: number): this {
    this.ensure(2);
    this.dv.setUint16(this.offset, v, true);
    this.offset += 2;
    return this;
  }

  /** Writes a little-endian unsigned 32-bit integer. */
  writeU32(v: number): this {
    this.ensure(4);
    this.dv.setUint32(this.offset, v, true);
    this.offset += 4;
    return this;
  }

  /** Writes a little-endian signed 32-bit integer. */
  writeI32(v: number): this {
    this.ensure(4);
    this.dv.setInt32(this.offset, v, true);
    this.offset += 4;
    return this;
  }

  /** Writes a little-endian IEEE-754 32-bit float. */
  writeF32(v: number): this {
    this.ensure(4);
    this.dv.setFloat32(this.offset, v, true);
    this.offset += 4;
    return this;
  }

  /** Writes raw bytes verbatim. */
  writeBytes(data: Uint8Array): this {
    if (data.byteLength === 0) return this;
    this.ensure(data.byteLength);
    this.bytes.set(data, this.offset);
    this.offset += data.byteLength;
    return this;
  }

  /** Writes signed 8-bit integer values as raw bytes. */
  writeI8Array(arr: Int8Array): this {
    return this.writeBytes(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
  }

  /** Writes an array of little-endian IEEE-754 32-bit floats. */
  writeF32Array(arr: Float32Array | readonly number[]): this {
    const len = arr.length;
    if (len === 0) return this;
    this.ensure(len * 4);
    let pos = this.offset;
    for (let i = 0; i < len; i++) {
      this.dv.setFloat32(pos, arr[i]!, true);
      pos += 4;
    }
    this.offset = pos;
    return this;
  }

  /** Converts and writes an array of floats as little-endian IEEE-754 16-bit floats. */
  writeF16Array(arr: Float32Array | readonly number[]): this {
    const len = arr.length;
    if (len === 0) return this;
    this.ensure(len * 2);
    let pos = this.offset;
    for (let i = 0; i < len; i++) {
      this.dv.setUint16(pos, f32ToF16Bits(arr[i]!), true);
      pos += 2;
    }
    this.offset = pos;
    return this;
  }

  /** Writes a UTF-8 string prefixed by its `u16` little-endian byte length. */
  writeStringU16(str: string): this {
    const encoded = _textEncoder.encode(str);
    if (encoded.byteLength > 0xffff) {
      throw new Error(`String byte length (${encoded.byteLength}) exceeds u16 max (65535)`);
    }
    this.writeU16(encoded.byteLength);
    return this.writeBytes(encoded);
  }

  /** Quantizes and writes a matrix as per-channel symmetric INT8 (`scales` + `i8 data`). */
  writePerChannelI8(
    weights: Float32Array,
    rows: number,
    cols: number,
    scaleFormat: "f16" | "f32" = "f16",
  ): this {
    const q = quantizePerChannelI8(weights, rows, cols, scaleFormat);
    this.writeBytes(q.scaleBytes);
    return this.writeI8Array(q.data);
  }

  /** Quantizes and writes a matrix as group-wise 4-bit nibbles (`f16 scales` + `packed nibbles`). */
  writeGroupQ4(weights: Float32Array, rows: number, cols: number, groupSize = 64): this {
    const q = quantizeGroupQ4(weights, rows, cols, groupSize);
    this.writeBytes(q.scaleBytes);
    return this.writeBytes(q.packed);
  }

  /** Returns a tightly trimmed `Uint8Array` copy of all written bytes. */
  toUint8Array(): Uint8Array<ArrayBuffer> {
    return new Uint8Array(this.buf.slice(0, this.offset));
  }
}

/** Tensor entry metadata in a Hugging Face `.safetensors` header. */
export interface SafetensorMeta {
  readonly dtype: string;
  readonly shape: readonly number[];
  readonly data_offsets: readonly [number, number];
}

/** Parsed Hugging Face `.safetensors` container with typed `Float32Array` decoding. */
export interface ParsedSafetensors {
  /** Tensor metadata map (excludes `__metadata__`). */
  readonly tensors: ReadonlyMap<string, SafetensorMeta>;
  /** Optional header `__metadata__` dictionary. */
  readonly metadata: Record<string, string> | undefined;
  /** Returns `true` if tensor `name` exists. */
  has(name: string): boolean;
  /** Returns all tensor names in the archive. */
  keys(): string[];
  /** Returns raw bytes for tensor `name`. */
  getRawBytes(name: string): Uint8Array;
  /**
   * Decodes tensor `name` (`F32`, `F16`, `BF16`, `I8`, `U8`, `I32`, `I64`) into `Float32Array`.
   * Optionally validates `expectedShape` and/or `expectedDtype`.
   */
  getFloat32(
    name: string,
    expectedShape?: readonly number[],
    expectedDtype?: string,
  ): Float32Array;
}

type TensorDtype = "F32" | "F16" | "BF16" | "I8" | "U8" | "I32" | "I64";

function decodeRawTensorBytes(bytes: Uint8Array, dtype: TensorDtype): Float32Array {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  switch (dtype) {
    case "F32": {
      const n = bytes.byteLength >>> 2;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }
    case "F16": {
      const n = bytes.byteLength >>> 1;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = f16BitsToF32(dv.getUint16(i * 2, true));
      return out;
    }
    case "BF16": {
      const n = bytes.byteLength >>> 1;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = bf16BitsToF32(dv.getUint16(i * 2, true));
      return out;
    }
    case "I8": {
      const out = new Float32Array(bytes.byteLength);
      for (let i = 0; i < bytes.byteLength; i++) out[i] = dv.getInt8(i);
      return out;
    }
    case "U8": {
      const out = new Float32Array(bytes.byteLength);
      for (let i = 0; i < bytes.byteLength; i++) out[i] = bytes[i]!;
      return out;
    }
    case "I32": {
      const n = bytes.byteLength >>> 2;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = dv.getInt32(i * 4, true);
      return out;
    }
    case "I64": {
      const n = bytes.byteLength >>> 3;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = Number(dv.getBigInt64(i * 8, true));
      return out;
    }
  }
}

const VALID_SAFETENSOR_DTYPES = new Set<string>(["F32", "F16", "BF16", "I8", "U8", "I32", "I64"]);

/**
 * Parses a Hugging Face `.safetensors` buffer and provides zero-dependency decoding of
 * `F32`, `F16`, `BF16`, `I8`, `U8`, `I32`, and `I64` tensors to `Float32Array`.
 */
export function parseSafetensors(buf: Uint8Array): ParsedSafetensors {
  if (buf.byteLength < 8) {
    throw new Error(`Truncated safetensors buffer: ${buf.byteLength} bytes`);
  }
  const hlen = Number(new DataView(buf.buffer, buf.byteOffset, 8).getBigUint64(0, true));
  const dataBase = 8 + hlen;
  if (dataBase > buf.byteLength) {
    throw new Error(`Invalid safetensors header length ${hlen} (buffer=${buf.byteLength})`);
  }
  const rawHdr = JSON.parse(_textDecoder.decode(buf.subarray(8, dataBase))) as Record<
    string,
    unknown
  >;

  let metadata: Record<string, string> | undefined;
  const tensors = new Map<string, SafetensorMeta>();
  for (const [k, v] of Object.entries(rawHdr)) {
    if (k === "__metadata__") {
      metadata = v as Record<string, string>;
    } else {
      tensors.set(k, v as SafetensorMeta);
    }
  }

  function getMeta(name: string): SafetensorMeta {
    const meta = tensors.get(name);
    if (!meta) throw new Error(`Missing tensor: ${name}`);
    return meta;
  }

  function getRawBytes(name: string): Uint8Array {
    const meta = getMeta(name);
    const [s, e] = meta.data_offsets;
    if (s < 0 || e < s || dataBase + e > buf.byteLength) {
      throw new Error(`Invalid data_offsets [${s}, ${e}] for tensor ${name}`);
    }
    return buf.subarray(dataBase + s, dataBase + e);
  }

  function getFloat32(
    name: string,
    expectedShape?: readonly number[],
    expectedDtype?: string,
  ): Float32Array {
    const meta = getMeta(name);
    if (expectedDtype !== undefined && meta.dtype !== expectedDtype) {
      throw new Error(
        `Unexpected dtype for ${name}: ${meta.dtype} (expected ${expectedDtype})`,
      );
    }
    if (expectedShape !== undefined) {
      if (
        meta.shape.length !== expectedShape.length ||
        meta.shape.some((d, i) => d !== expectedShape[i])
      ) {
        throw new Error(
          `Shape mismatch for ${name}: got [${meta.shape.join(",")}], expected [${expectedShape.join(",")}]`,
        );
      }
    }
    if (!VALID_SAFETENSOR_DTYPES.has(meta.dtype)) {
      throw new Error(`Unsupported safetensors dtype ${meta.dtype} for ${name}`);
    }
    return decodeRawTensorBytes(getRawBytes(name), meta.dtype as TensorDtype);
  }

  return {
    tensors,
    metadata,
    has: (name: string) => tensors.has(name),
    keys: () => Array.from(tensors.keys()),
    getRawBytes,
    getFloat32,
  };
}

/**
 * Minimal zero-dependency Protocol Buffers binary wire-format reader.
 */
export class ProtoReader {
  private readonly buf: Uint8Array;
  public pos: number;
  public readonly end: number;

  constructor(buf: Uint8Array, start = 0, end = buf.length) {
    this.buf = buf;
    this.pos = start;
    this.end = end;
  }

  /** Returns `true` while unread bytes remain in the slice. */
  get hasMore(): boolean {
    return this.pos < this.end;
  }

  /** Reads an unsigned base-128 varint as `bigint`. */
  readVarint(): bigint {
    let res = 0n;
    let shift = 0n;
    while (this.pos < this.end) {
      const byte = this.buf[this.pos++]!;
      res |= BigInt(byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) return res;
      shift += 7n;
    }
    throw new Error("Unexpected EOF while reading protobuf varint");
  }

  /** Reads an unsigned base-128 varint as a JS `number`. */
  readVarintNum(): number {
    return Number(this.readVarint());
  }

  /** Reads a two's-complement 64-bit signed varint as a JS `number`. */
  readSignedVarint(): number {
    return Number(BigInt.asIntN(64, this.readVarint()));
  }

  /** Reads a protobuf field tag and splits it into `{ fieldNumber, wireType }`. */
  readTag(): { fieldNumber: number; wireType: number } {
    const tag = this.readVarint();
    return {
      fieldNumber: Number(tag >> 3n),
      wireType: Number(tag & 7n),
    };
  }

  /** Reads a 4-byte wire-type-5 slice. */
  readFixed32Bytes(): Uint8Array {
    if (this.pos + 4 > this.end) {
      throw new Error("Unexpected EOF while reading protobuf fixed32");
    }
    const slice = this.buf.subarray(this.pos, this.pos + 4);
    this.pos += 4;
    return slice;
  }

  /** Reads an 8-byte wire-type-1 slice. */
  readFixed64Bytes(): Uint8Array {
    if (this.pos + 8 > this.end) {
      throw new Error("Unexpected EOF while reading protobuf fixed64");
    }
    const slice = this.buf.subarray(this.pos, this.pos + 8);
    this.pos += 8;
    return slice;
  }

  /** Reads a little-endian 32-bit IEEE-754 float (wire type 5). */
  readFloat32(): number {
    const slice = this.readFixed32Bytes();
    return new DataView(slice.buffer, slice.byteOffset, 4).getFloat32(0, true);
  }

  /** Reads a length-delimited byte slice (wire type 2). */
  readLengthDelimited(): Uint8Array {
    const len = this.readVarintNum();
    if (len < 0 || this.pos + len > this.end) {
      throw new Error(`Invalid protobuf length-delimited size ${len}`);
    }
    const slice = this.buf.subarray(this.pos, this.pos + len);
    this.pos += len;
    return slice;
  }

  /** Reads a length-delimited UTF-8 string (wire type 2). */
  readString(): string {
    return _textDecoder.decode(this.readLengthDelimited());
  }

  /** Skips a field payload according to its protobuf wire type (`0`, `1`, `2`, `5`). */
  skipField(wireType: number): void {
    if (wireType === 0) {
      this.readVarint();
    } else if (wireType === 1) {
      this.readFixed64Bytes();
    } else if (wireType === 2) {
      this.readLengthDelimited();
    } else if (wireType === 5) {
      this.readFixed32Bytes();
    } else {
      throw new Error(`Unsupported protobuf wire type ${wireType}`);
    }
  }
}

/** Raw decoded protobuf wire field produced by {@link parseProtoFields}. */
export interface ProtoField {
  readonly num: number;
  readonly wt: number;
  readonly val: bigint | Uint8Array;
}

/** Parses all top-level wire fields in a protobuf message buffer. */
export function parseProtoFields(buf: Uint8Array, start = 0, end = buf.length): ProtoField[] {
  const reader = new ProtoReader(buf, start, end);
  const fields: ProtoField[] = [];
  while (reader.hasMore) {
    const { fieldNumber, wireType } = reader.readTag();
    if (wireType === 0) {
      fields.push({ num: fieldNumber, wt: wireType, val: reader.readVarint() });
    } else if (wireType === 1) {
      fields.push({ num: fieldNumber, wt: wireType, val: reader.readFixed64Bytes() });
    } else if (wireType === 2) {
      fields.push({ num: fieldNumber, wt: wireType, val: reader.readLengthDelimited() });
    } else if (wireType === 5) {
      fields.push({ num: fieldNumber, wt: wireType, val: reader.readFixed32Bytes() });
    } else {
      throw new Error(`Unsupported protobuf wire type ${wireType}`);
    }
  }
  return fields;
}

/** Decodes a packed repeated signed varint byte slice (`wireType === 2`). */
export function parsePackedVarints(buf: Uint8Array): number[] {
  const reader = new ProtoReader(buf);
  const out: number[] = [];
  while (reader.hasMore) {
    out.push(reader.readSignedVarint());
  }
  return out;
}

/** Decoded ONNX `TensorProto` initializer. */
export interface OnnxTensor {
  readonly name: string;
  readonly dataType: number;
  readonly dims: number[];
  readonly data: Float32Array;
}

/** ONNX `TensorProto.DataType` enum constants. */
export const ONNX_DTYPE = {
  FLOAT: 1,
  UINT8: 2,
  INT8: 3,
  INT32: 6,
  INT64: 7,
  FLOAT16: 10,
  BFLOAT16: 16,
} as const;

/**
 * Decodes a single ONNX `TensorProto` message into `{ name, dataType, dims, data }`.
 * Supports `FLOAT` (1), `UINT8` (2), `INT8` (3), `INT32` (6), `INT64` (7), `FLOAT16` (10),
 * and `BFLOAT16` (16) from either `raw_data` or typed repeated fields (`float_data`,
 * `int32_data`, `int64_data`). Returns `null` for unsupported dtypes or empty payloads.
 */
export function parseOnnxTensorProto(buf: Uint8Array): OnnxTensor | null {
  const reader = new ProtoReader(buf);
  const dims: number[] = [];
  let dataType = 0;
  let name = "";
  let rawData: Uint8Array | undefined;
  const floatVals: number[] = [];
  const int32Vals: number[] = [];
  const int64Vals: number[] = [];

  while (reader.hasMore) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1) {
      if (wireType === 0) dims.push(reader.readSignedVarint());
      else if (wireType === 2) dims.push(...parsePackedVarints(reader.readLengthDelimited()));
      else reader.skipField(wireType);
    } else if (fieldNumber === 2 && wireType === 0) {
      dataType = reader.readVarintNum();
    } else if (fieldNumber === 4) {
      if (wireType === 5) {
        floatVals.push(reader.readFloat32());
      } else if (wireType === 2) {
        const b = reader.readLengthDelimited();
        const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
        for (let i = 0; i + 4 <= b.byteLength; i += 4) {
          floatVals.push(dv.getFloat32(i, true));
        }
      } else {
        reader.skipField(wireType);
      }
    } else if (fieldNumber === 5) {
      if (wireType === 0) int32Vals.push(reader.readSignedVarint());
      else if (wireType === 2) int32Vals.push(...parsePackedVarints(reader.readLengthDelimited()));
      else reader.skipField(wireType);
    } else if (fieldNumber === 7) {
      if (wireType === 0) int64Vals.push(reader.readSignedVarint());
      else if (wireType === 2) int64Vals.push(...parsePackedVarints(reader.readLengthDelimited()));
      else reader.skipField(wireType);
    } else if (fieldNumber === 8 && wireType === 2) {
      name = reader.readString();
    } else if (fieldNumber === 9 && wireType === 2) {
      rawData = reader.readLengthDelimited();
    } else {
      reader.skipField(wireType);
    }
  }

  const onnxDtypeMap: Record<number, TensorDtype> = {
    [ONNX_DTYPE.FLOAT]: "F32",
    [ONNX_DTYPE.FLOAT16]: "F16",
    [ONNX_DTYPE.BFLOAT16]: "BF16",
    [ONNX_DTYPE.INT8]: "I8",
    [ONNX_DTYPE.UINT8]: "U8",
    [ONNX_DTYPE.INT32]: "I32",
    [ONNX_DTYPE.INT64]: "I64",
  };

  let data: Float32Array;
  if (rawData !== undefined) {
    const dtypeName = onnxDtypeMap[dataType];
    if (!dtypeName) return null;
    data = decodeRawTensorBytes(rawData, dtypeName);
  } else if (dataType === ONNX_DTYPE.FLOAT && floatVals.length > 0) {
    data = Float32Array.from(floatVals);
  } else if (dataType === ONNX_DTYPE.FLOAT16 && int32Vals.length > 0) {
    data = new Float32Array(int32Vals.length);
    for (let i = 0; i < int32Vals.length; i++) data[i] = f16BitsToF32(int32Vals[i]!);
  } else if (dataType === ONNX_DTYPE.BFLOAT16 && int32Vals.length > 0) {
    data = new Float32Array(int32Vals.length);
    for (let i = 0; i < int32Vals.length; i++) data[i] = bf16BitsToF32(int32Vals[i]!);
  } else if (
    (dataType === ONNX_DTYPE.INT32 ||
      dataType === ONNX_DTYPE.INT8 ||
      dataType === ONNX_DTYPE.UINT8) &&
    int32Vals.length > 0
  ) {
    data = Float32Array.from(int32Vals);
  } else if (dataType === ONNX_DTYPE.INT64 && int64Vals.length > 0) {
    data = Float32Array.from(int64Vals);
  } else {
    return null;
  }

  return { name, dataType, dims, data };
}

/** Options for {@link parseOnnxInitializers}. */
export interface ParseOnnxInitializersOptions {
  /** Set `true` when `buf` is already a `GraphProto` slice instead of a full `ModelProto`. */
  readonly isGraphProto?: boolean;
  /** When `true`, skips non-FP32 (`data_type !== 1`) initializers. Default: `false`. */
  readonly fp32Only?: boolean;
}

/**
 * Extracts all `TensorProto` initializers from an ONNX `ModelProto` (or `GraphProto`) binary
 * into a `Map<name, OnnxTensor>`.
 */
export function parseOnnxInitializers(
  buf: Uint8Array,
  options: ParseOnnxInitializersOptions = {},
): Map<string, OnnxTensor> {
  let graphBuf: Uint8Array | undefined;
  if (options.isGraphProto) {
    graphBuf = buf;
  } else {
    const modelReader = new ProtoReader(buf);
    while (modelReader.hasMore) {
      const { fieldNumber, wireType } = modelReader.readTag();
      if (fieldNumber === 7 && wireType === 2) {
        graphBuf = modelReader.readLengthDelimited();
        break;
      }
      modelReader.skipField(wireType);
    }
  }
  if (!graphBuf) {
    throw new Error("Missing ONNX GraphProto (field 7) in ModelProto");
  }

  const tensors = new Map<string, OnnxTensor>();
  const graphReader = new ProtoReader(graphBuf);
  while (graphReader.hasMore) {
    const { fieldNumber, wireType } = graphReader.readTag();
    if (fieldNumber === 5 && wireType === 2) {
      const tensor = parseOnnxTensorProto(graphReader.readLengthDelimited());
      if (tensor && (!options.fp32Only || tensor.dataType === ONNX_DTYPE.FLOAT)) {
        tensors.set(tensor.name, tensor);
      }
    } else {
      graphReader.skipField(wireType);
    }
  }
  return tensors;
}
