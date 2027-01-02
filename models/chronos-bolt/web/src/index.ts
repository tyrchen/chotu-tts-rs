import {
  WasmWorkerPool,
  isRelaxedSimdEnabled,
  isSimdEnabled,
  selectWasmVariant,
} from "tensa-zoo-rt-web";

export { WasmWorkerPool, isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant };

const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

export interface ChronosBoltOptions {
  /** Pre-loaded `.cbolt` binary blob (skips `fetch`). */
  modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a `.cbolt` checkpoint file. */
  modelUrl?: string;
  /** Base URL hosting `models/` when `modelUrl` and `modelBytes` are omitted. */
  assetBaseUrl?: string;
  /** Explicit URL, `BufferSource`, or `WebAssembly.Module` for `chronos_bolt_core_bg.wasm`. */
  wasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
  /** Optional explicit URL/bytes for the `+relaxed-simd` build (auto-selected when supported). */
  relaxedWasmUrl?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module;
}

export interface ChronosForecastResult {
  /** Raw flat row-major `[numQuantiles * predictionLength]` buffer (`9 * 64 = 576`). */
  raw: Float32Array;
  /** Individual quantile trajectories `[P10, P20, ..., P90]`, each of length `predictionLength`. */
  quantiles: Float32Array[];
  /** 10th percentile trajectory (`length = 64`). */
  p10: Float32Array;
  /** 20th percentile trajectory (`length = 64`). */
  p20: Float32Array;
  /** 50th percentile (median) trajectory (`length = 64`). */
  p50: Float32Array;
  /** 80th percentile trajectory (`length = 64`). */
  p80: Float32Array;
  /** 90th percentile trajectory (`length = 64`). */
  p90: Float32Array;
  /** Alias for `p50` median forecast. */
  median: Float32Array;
  /** End-to-end wall-clock inference latency in milliseconds. */
  latencyMs: number;
}

interface WasmChronosBoltHandle {
  readonly prediction_length: number;
  readonly num_quantiles: number;
  readonly context_length: number;
  quantiles(): Float32Array;
  forecast(series: Float32Array): Float32Array;
  free(): void;
}

interface WasmChronosBoltModule {
  default: (input?: unknown) => Promise<unknown>;
  WasmChronosBolt: {
    new (bytes: Uint8Array): WasmChronosBoltHandle;
    capabilities_json(): string;
  };
}

/**
 * High-level browser/Bun SDK for `amazon/chronos-bolt-tiny` (Apache-2.0, ~8.65M params)
 * zero-shot probabilistic time-series forecasting powered by pure-Rust WASM SIMD128 /
 * Relaxed-SIMD SDOT.
 */
export class ChronosBoltForecaster {
  private handle: WasmChronosBoltHandle;
  public readonly predictionLength: number;
  public readonly numQuantiles: number;
  public readonly contextLength: number;
  public readonly quantiles: Float32Array;
  public readonly capabilities: Record<string, unknown>;

  private constructor(
    handle: WasmChronosBoltHandle,
    capabilities: Record<string, unknown>,
  ) {
    this.handle = handle;
    this.predictionLength = handle.prediction_length;
    this.numQuantiles = handle.num_quantiles;
    this.contextLength = handle.context_length;
    this.quantiles = handle.quantiles();
    this.capabilities = capabilities;
  }

  /** Initializes WASM (auto-selecting `+relaxed-simd` SDOT when supported) and loads `.cbolt` weights. */
  static async create(options: ChronosBoltOptions = {}): Promise<ChronosBoltForecaster> {
    const mod = (await import("../wasm/chronos_bolt_core.js" as string)) as WasmChronosBoltModule;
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
      const url = options.modelUrl ?? `${base}/models/chronos_bolt_tiny_q4.cbolt`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch Chronos-Bolt weights (${res.status}): ${url}`);
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    const handle = new mod.WasmChronosBolt(bytes);
    const caps = JSON.parse(mod.WasmChronosBolt.capabilities_json()) as Record<string, unknown>;
    return new ChronosBoltForecaster(handle, caps);
  }

  /** Forecasts raw `[numQuantiles * predictionLength]` quantiles (`Float32Array`). */
  forecastRaw(series: Float32Array | readonly number[]): Float32Array {
    const input = series instanceof Float32Array ? series : Float32Array.from(series);
    return this.handle.forecast(input);
  }

  /** Runs probabilistic forecasting and returns structured P10..P90 trajectories + latency. */
  forecast(series: Float32Array | readonly number[]): ChronosForecastResult {
    const input = series instanceof Float32Array ? series : Float32Array.from(series);
    const t0 = performance.now();
    const raw = this.handle.forecast(input);
    const latencyMs = performance.now() - t0;

    const h = this.predictionLength;
    const q = this.numQuantiles;
    const quantiles: Float32Array[] = [];
    for (let i = 0; i < q; i++) {
      quantiles.push(raw.subarray(i * h, (i + 1) * h));
    }
    const p10 = quantiles[0]!;
    const p20 = quantiles[Math.min(1, q - 1)]!;
    const p50 = quantiles[Math.floor(q / 2)]!;
    const p80 = quantiles[Math.min(7, q - 1)]!;
    const p90 = quantiles[q - 1]!;

    return {
      raw,
      quantiles,
      p10,
      p20,
      p50,
      p80,
      p90,
      median: p50,
      latencyMs,
    };
  }

  /** Releases underlying WASM memory. */
  dispose(): void {
    this.handle.free();
  }
}
