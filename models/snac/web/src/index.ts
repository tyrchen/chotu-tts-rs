import {
  WasmWorkerPool,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";
const HOP_LENGTH = 512;
const BITS_PER_TOKEN = 12; // log2(4096)

export interface SnacOptions {
  /** Pre-loaded `.snac` v1 binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.snac` file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `snac_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export type SnacCodeLevels = readonly [Uint32Array, Uint32Array, Uint32Array];

export interface SnacEncodedResult {
  /** Packed 3-level token stream `[n0, c0..., n1, c1..., n2, c2...]`. */
  packed: Uint32Array;
  /** Unpacked multi-scale 12 Hz / 24 Hz / 48 Hz code streams. */
  levels: [Uint32Array, Uint32Array, Uint32Array];
  /** Total discrete tokens across all 3 levels (`n0 + n1 + n2`). */
  totalTokens: number;
  /** Bits per discrete token (`12` for 4096-entry codebooks). */
  bitsPerToken: number;
  /** Original input duration in seconds. */
  durationSec: number;
  /** Codec frame-aligned duration in seconds (`n2 * 512 / 24000`). */
  paddedDurationSec: number;
  /** Effective neural codec bitrate in kbps (`~0.984 kbps` for SNAC 24kHz). */
  bitrateKbps: number;
  /** Compression ratio versus uncompressed 24 kHz 16-bit mono PCM (`384 kbps`). */
  compressionRatio: number;
  /** Encode wall-clock latency in milliseconds. */
  latencyMs: number;
}

export interface SnacDecodedResult {
  /** Reconstructed 24 kHz mono PCM in `[-1, 1]`. */
  pcm: Float32Array;
  /** Codec output sample rate (`24000`). */
  sampleRate: number;
  /** Output duration in seconds. */
  durationSec: number;
  /** Decode wall-clock latency in milliseconds. */
  latencyMs: number;
}

export interface SnacRoundtripResult {
  /** Multi-scale RVQ encoding result and bitrate telemetry. */
  encoded: SnacEncodedResult;
  /** Reconstructed 24 kHz mono PCM trimmed to the input length. */
  decoded: Float32Array;
  /** Decode wall-clock latency in milliseconds. */
  decodeLatencyMs: number;
  /** Total encode + decode wall-clock latency in milliseconds. */
  totalLatencyMs: number;
}

interface WasmSnacHandle {
  readonly sample_rate: number;
  encode_pcm(pcm24k: Float32Array): Uint32Array;
  decode_codes(packedCodes: Uint32Array): Float32Array;
  roundtrip_pcm(pcm24k: Float32Array): Float32Array;
  free(): void;
}

interface WasmSnacClass {
  new (snacBytes: Uint8Array): WasmSnacHandle;
  capabilities_json(): string;
}

interface WasmSnacModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmSnac: WasmSnacClass;
}

/** Unpacks `[n0, c0..., n1, c1..., n2, c2...]` into 3 multi-scale code arrays. */
export function unpackSnacCodes(packed: Uint32Array): [Uint32Array, Uint32Array, Uint32Array] {
  let pos = 0;
  const levels: Uint32Array[] = [];
  for (let i = 0; i < 3; i++) {
    if (pos >= packed.length) {
      throw new Error(`Truncated SNAC packed codes at level ${i}`);
    }
    const len = packed[pos++]!;
    if (pos + len > packed.length) {
      throw new Error(`Invalid SNAC level ${i} length ${len} (remaining ${packed.length - pos})`);
    }
    levels.push(packed.slice(pos, pos + len));
    pos += len;
  }
  return [levels[0]!, levels[1]!, levels[2]!];
}

/** Packs 3 multi-scale code arrays into `[n0, c0..., n1, c1..., n2, c2...]`. */
export function packSnacCodes(levels: SnacCodeLevels): Uint32Array {
  const total = 3 + levels[0].length + levels[1].length + levels[2].length;
  const out = new Uint32Array(total);
  let pos = 0;
  for (let i = 0; i < 3; i++) {
    const lvl = levels[i]!;
    out[pos++] = lvl.length;
    out.set(lvl, pos);
    pos += lvl.length;
  }
  return out;
}

/**
 * High-level browser/Bun SDK for **SNAC 24kHz** (`hubertsiuzdak/snac_24khz`, MIT)
 * 0.98 kbps multi-scale neural audio codec powered by pure-Rust WASM SIMD128 / Relaxed-SIMD.
 */
export class SnacCodec {
  private handle: WasmSnacHandle;
  public readonly sampleRate: number;
  public readonly capabilities: Record<string, unknown>;

  private constructor(handle: WasmSnacHandle, capabilities: Record<string, unknown>) {
    this.handle = handle;
    this.sampleRate = handle.sample_rate;
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` when supported) and loads `.snac` weights. */
  static async create(options: SnacOptions = {}): Promise<SnacCodec> {
    const mod = (await import("../wasm/snac_core.js" as string)) as WasmSnacModule;
    let wasmInput = options.wasmUrl;
    if (options.relaxedWasmUrl && options.wasmUrl) {
      wasmInput = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl).target;
    } else if (!wasmInput && options.relaxedWasmUrl && isRelaxedSimdEnabled()) {
      wasmInput = options.relaxedWasmUrl;
    }
    await mod.default(wasmInput ? { module_or_path: wasmInput } : undefined);

    let bytes: Uint8Array;
    if (options.modelBytes) {
      bytes =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
    } else {
      const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
      const url = options.modelUrl ?? `${base}/models/snac_24khz_i8.snac`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch SNAC weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const handle = new mod.WasmSnac(bytes);
    const caps = JSON.parse(mod.WasmSnac.capabilities_json()) as Record<string, unknown>;
    return new SnacCodec(handle, caps);
  }

  /** Encodes 24 kHz mono PCM into 3-level multi-scale RVQ tokens with bitrate telemetry. */
  encode(pcm24k: Float32Array): SnacEncodedResult {
    const t0 = performance.now();
    const packed = this.handle.encode_pcm(pcm24k);
    const latencyMs = performance.now() - t0;
    const levels = unpackSnacCodes(packed);
    const totalTokens = levels[0].length + levels[1].length + levels[2].length;
    const durationSec = pcm24k.length / this.sampleRate;
    const paddedDurationSec = (levels[2].length * HOP_LENGTH) / this.sampleRate;
    const bitrateKbps =
      paddedDurationSec > 0 ? (totalTokens * BITS_PER_TOKEN) / (paddedDurationSec * 1000) : 0;
    const pcm16Kbps = (this.sampleRate * 16) / 1000;
    const compressionRatio = bitrateKbps > 0 ? pcm16Kbps / bitrateKbps : 0;
    return {
      packed,
      levels,
      totalTokens,
      bitsPerToken: BITS_PER_TOKEN,
      durationSec,
      paddedDurationSec,
      bitrateKbps,
      compressionRatio,
      latencyMs,
    };
  }

  /** Decodes packed or unpacked 3-level multi-scale RVQ tokens back to 24 kHz mono PCM. */
  decode(packedOrLevels: Uint32Array | SnacCodeLevels): SnacDecodedResult {
    const packed =
      packedOrLevels instanceof Uint32Array ? packedOrLevels : packSnacCodes(packedOrLevels);
    const t0 = performance.now();
    const pcm = this.handle.decode_codes(packed);
    const latencyMs = performance.now() - t0;
    return {
      pcm,
      sampleRate: this.sampleRate,
      durationSec: pcm.length / this.sampleRate,
      latencyMs,
    };
  }

  /** Encodes and decodes 24 kHz mono PCM, returning both token streams and trimmed audio. */
  roundtrip(pcm24k: Float32Array): SnacRoundtripResult {
    const encoded = this.encode(pcm24k);
    const dec = this.decode(encoded.packed);
    const decoded = dec.pcm.length > pcm24k.length ? dec.pcm.subarray(0, pcm24k.length) : dec.pcm;
    return {
      encoded,
      decoded,
      decodeLatencyMs: dec.latencyMs,
      totalLatencyMs: encoded.latencyMs + dec.latencyMs,
    };
  }

  /** Runs fused WASM `roundtrip_pcm` directly without intermediate JS unpacking. */
  roundtripPcm(pcm24k: Float32Array): Float32Array {
    return this.handle.roundtrip_pcm(pcm24k);
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
