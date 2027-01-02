/**
 * Shared zero-dependency WASM + binary weight loader helpers for all `tensa-zoo` Web SDKs.
 *
 * Centralizes `selectWasmVariant`, `Uint8Array | ArrayBuffer | string | URL` source resolution
 * with Cache API + Hugging Face Hub CDN fallback (via `fetchModelBytes`), `capabilities_json()`
 * parsing, and `dispose()` lifecycle guards.
 */

import {
  DEFAULT_HF_MODELS_BASE,
  DEFAULT_STREAM_CHUNK_BYTES,
  fetchModelBytes,
  streamModelChunks,
  type FetchModelOptions,
  type ModelFetchProgress,
  type ModelFetchSource,
  type StreamModelOptions,
} from "./model-cache";
import { isRelaxedSimdEnabled, isSimdEnabled, selectWasmVariant } from "./runtime";

/** Default GitHub Pages asset host used when explicit URLs and byte buffers are omitted. */
export const DEFAULT_ASSET_BASE = "https://tyrchen.github.io/tensa-zoo";

/** Accepted input forms for model checkpoints and binary assets. */
export type BinarySource = Uint8Array | ArrayBuffer | string | URL;

/** Accepted input forms for `.wasm` modules passed to `wasm-bindgen` init functions. */
export type WasmSource = BinarySource | WebAssembly.Module;

/** Active WebAssembly SIMD execution tier reported by `initZooWasm`. */
export type WasmBackendTier = "wasm-relaxed-simd" | "wasm-simd128" | "wasm-scalar";

/** Minimal `wasm-bindgen` ES module surface expected by `initZooWasm`. */
export interface ZooWasmGlueModule {
  default: (input?: unknown) => Promise<unknown>;
}

/** Options for {@link resolveModelBytes}. */
export interface ResolveModelBytesOptions {
  /** Pre-loaded checkpoint bytes (skips network fetch). */
  readonly modelBytes?: Uint8Array | ArrayBuffer;
  /** Explicit URL to a checkpoint file. */
  readonly modelUrl?: string | URL;
  /** Base URL hosting `models/<defaultModelFile>` when `modelBytes` and `modelUrl` are omitted. */
  readonly assetBaseUrl?: string;
  /** Default checkpoint filename under `models/` (e.g. `"bge_small_zh_v15_q4.bge"`). */
  readonly defaultModelFile?: string;
  /** Optional `fetchModelBytes` options (Cache API, progress callback, custom fetch, AbortSignal). */
  readonly fetchOptions?: FetchModelOptions;
}

/** Options for {@link initZooWasm}. */
export interface InitZooWasmOptions<Mod extends ZooWasmGlueModule, Handle>
  extends ResolveModelBytesOptions {
  /** Dynamic importer returning the `wasm-bindgen` JS glue module. */
  readonly importGlue: () => Promise<Mod>;
  /** Explicit URL, bytes, or `WebAssembly.Module` for the baseline `+simd128` `.wasm` binary. */
  readonly wasmUrl?: WasmSource;
  /** Optional `+relaxed-simd` `.wasm` binary (auto-selected when the runtime supports it). */
  readonly relaxedWasmUrl?: WasmSource;
  /** Instantiates the model handle once WASM is initialized and model bytes are loaded. */
  readonly instantiate: (mod: Mod, modelBytes: Uint8Array) => Handle | Promise<Handle>;
  /**
   * Optional capabilities extractor. When omitted, `initZooWasm` auto-detects a static
   * `capabilities_json()` method on the exported `Wasm*` class in `mod`.
   */
  readonly getCapabilities?: (
    mod: Mod,
    handle: Handle,
  ) => string | Record<string, unknown> | undefined;
}

/** Return payload from {@link initZooWasm}. */
export interface InitZooWasmResult<Mod, Handle> {
  readonly handle: Handle;
  readonly backend: WasmBackendTier;
  readonly capabilities: Record<string, unknown>;
  readonly mod: Mod;
  readonly modelBytes: Uint8Array;
}

/**
 * Converts a `Uint8Array`, `Uint8ClampedArray`, or `ArrayBuffer` into a `Uint8Array` view
 * without copying pixel or weight payloads.
 */
export function toUint8Array(
  input: Uint8Array | Uint8ClampedArray | ArrayBuffer,
): Uint8Array {
  if (input instanceof Uint8Array) {
    return input;
  }
  if (input instanceof Uint8ClampedArray) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  return new Uint8Array(input);
}

/**
 * Resolves a {@link BinarySource} (`Uint8Array | ArrayBuffer | string | URL`) to raw bytes.
 * String and `URL` sources are fetched via {@link fetchModelBytes} (Cache API + HF Hub CDN
 * fallback + HTML SPA fallback rejection).
 */
export async function resolveBinarySource(
  src: BinarySource,
  options?: FetchModelOptions,
): Promise<Uint8Array> {
  if (src instanceof Uint8Array) {
    return src;
  }
  if (src instanceof ArrayBuffer) {
    return new Uint8Array(src);
  }
  const urlStr = src instanceof URL ? src.toString() : src;
  const result = await fetchModelBytes(urlStr, options);
  return result.bytes;
}

/**
 * Resolves model checkpoint bytes from the standard SDK option triple
 * (`modelBytes`, `modelUrl`, `assetBaseUrl` + `defaultModelFile`).
 *
 * When `assetBaseUrl` (or {@link DEFAULT_ASSET_BASE}) is used, tries
 * `${base}/models/${defaultModelFile}` first and falls back to Hugging Face Hub CDN
 * with Cache API persistence.
 */
export async function resolveModelBytes(
  options: ResolveModelBytesOptions,
): Promise<Uint8Array> {
  if (options.modelBytes !== undefined) {
    return resolveBinarySource(options.modelBytes, options.fetchOptions);
  }
  if (options.modelUrl !== undefined) {
    return resolveBinarySource(options.modelUrl, options.fetchOptions);
  }
  if (options.defaultModelFile !== undefined) {
    const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
    const localUrl = `${base}/models/${options.defaultModelFile}`;
    const remoteUrl = `${DEFAULT_HF_MODELS_BASE}/${options.defaultModelFile}`;
    return resolveBinarySource(options.defaultModelFile, {
      localUrl,
      remoteUrl,
      ...options.fetchOptions,
    });
  }
  throw new Error(
    "Model source missing: provide `modelBytes`, `modelUrl`, or `defaultModelFile`",
  );
}

/**
 * Normalizes a WASM module input (`ArrayBuffer` -> `Uint8Array`, otherwise passed through)
 * for `wasm-bindgen`'s `init({ module_or_path })`.
 */
export function resolveWasmSource(src: BinarySource): Uint8Array | string | URL;
export function resolveWasmSource(
  src: WasmSource,
): Uint8Array | string | URL | WebAssembly.Module;
export function resolveWasmSource(
  src: WasmSource,
): Uint8Array | string | URL | WebAssembly.Module {
  if (src instanceof ArrayBuffer) {
    return new Uint8Array(src);
  }
  return src;
}

/**
 * Resolves the optimal WASM binary target (`+relaxed-simd` when supported, otherwise
 * baseline `+simd128`) using `tensa-zoo-rt-web`'s live instruction probe.
 */
export function resolveOptimalWasmUrl<T>(baseline: T, relaxed?: T): T {
  if (relaxed !== undefined) {
    return selectWasmVariant(baseline, relaxed).target;
  }
  return baseline;
}

/**
 * Guard helper for SDK instances with manual WASM/GPU `dispose()` lifecycles.
 * Throws a descriptive error if called after `dispose()`.
 */
export function assertNotDisposed(disposed: boolean, name: string): void {
  if (disposed) {
    throw new Error(`${name} has been disposed and can no longer be used`);
  }
}

function extractAutoCapabilities(mod: unknown): Record<string, unknown> {
  if (!mod || typeof mod !== "object") {
    return {};
  }
  const record = mod as Record<string, unknown>;
  if (typeof record.capabilities_json === "function") {
    return parseCapabilitiesValue(
      (record.capabilities_json as () => string)(),
    );
  }
  for (const value of Object.values(record)) {
    if (
      (typeof value === "function" || (typeof value === "object" && value !== null)) &&
      typeof (value as { capabilities_json?: unknown }).capabilities_json === "function"
    ) {
      return parseCapabilitiesValue(
        (value as { capabilities_json: () => string }).capabilities_json(),
      );
    }
  }
  return {};
}

function parseCapabilitiesValue(
  raw: string | Record<string, unknown> | undefined,
): Record<string, unknown> {
  if (raw === undefined) {
    return {};
  }
  if (typeof raw === "string") {
    return JSON.parse(raw) as Record<string, unknown>;
  }
  return raw;
}

function inferBackendTier(
  capabilities: Record<string, unknown>,
  usedRelaxed: boolean,
): WasmBackendTier {
  if (
    typeof capabilities.relaxedSimd === "boolean" ||
    typeof capabilities.simd128 === "boolean"
  ) {
    if (capabilities.relaxedSimd) {
      return "wasm-relaxed-simd";
    }
    if (capabilities.simd128 === false) {
      return "wasm-scalar";
    }
    return "wasm-simd128";
  }
  if (usedRelaxed) {
    return "wasm-relaxed-simd";
  }
  return isSimdEnabled() ? "wasm-simd128" : "wasm-scalar";
}

/**
 * Unified WASM + model initialization pipeline shared across `tensa-zoo` browser SDKs:
 * 1. Dynamically imports `wasm-bindgen` glue (`importGlue`) and loads model bytes in parallel.
 * 2. Selects `+relaxed-simd` vs baseline `+simd128` WASM via `selectWasmVariant`.
 * 3. Calls `mod.default({ module_or_path })` and constructs the model handle.
 * 4. Parses `capabilities_json()` and classifies the active {@link WasmBackendTier}.
 */
export async function initZooWasm<Mod extends ZooWasmGlueModule, Handle>(
  options: InitZooWasmOptions<Mod, Handle>,
): Promise<InitZooWasmResult<Mod, Handle>> {
  const hasModelSource =
    options.modelBytes !== undefined ||
    options.modelUrl !== undefined ||
    options.defaultModelFile !== undefined;

  const [mod, modelBytes] = await Promise.all([
    options.importGlue(),
    hasModelSource ? resolveModelBytes(options) : Promise.resolve(new Uint8Array(0)),
  ]);

  let wasmInput: Uint8Array | string | URL | WebAssembly.Module | undefined;
  let usedRelaxed = false;
  if (options.wasmUrl !== undefined && options.relaxedWasmUrl !== undefined) {
    const selected = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl);
    wasmInput = resolveWasmSource(selected.target);
    usedRelaxed = selected.relaxed;
  } else if (options.wasmUrl !== undefined) {
    wasmInput = resolveWasmSource(options.wasmUrl);
  } else if (options.relaxedWasmUrl !== undefined && isRelaxedSimdEnabled()) {
    wasmInput = resolveWasmSource(options.relaxedWasmUrl);
    usedRelaxed = true;
  }

  await mod.default(wasmInput !== undefined ? { module_or_path: wasmInput } : undefined);

  const handle = await options.instantiate(mod, modelBytes);
  const capabilities = options.getCapabilities
    ? parseCapabilitiesValue(options.getCapabilities(mod, handle))
    : extractAutoCapabilities(mod);
  const backend = inferBackendTier(capabilities, usedRelaxed);

  return { handle, backend, capabilities, mod, modelBytes };
}

/**
 * WASM chunked model loader surface backed by `tensa_zoo_rt::wasm::ChunkedModelBuffer`.
 * Supports both `{ append_chunk, finish }` and `{ push_chunk, build }` method pairs.
 */
export interface ChunkedWasmLoader<Handle> {
  append_chunk?(chunk: Uint8Array): number;
  push_chunk?(chunk: Uint8Array): number;
  finish?(): Handle;
  build?(): Handle;
  free(): void;
}

/** Constructor interface for a `wasm-bindgen` chunked loader (e.g. `WasmSmolLm2Loader`). */
export interface ChunkedWasmLoaderConstructor<Handle> {
  new (totalBytes: number): ChunkedWasmLoader<Handle>;
}

/** Options for {@link loadChunkedWasmModel}. */
export interface LoadChunkedWasmModelOptions<Handle> extends ResolveModelBytesOptions {
  /** Instantiates a fresh WASM chunked loader (`totalBytes = 0` when `Content-Length` is unknown). */
  readonly createLoader: (totalBytes: number) => ChunkedWasmLoader<Handle>;
  /** Maximum byte length pushed per `append_chunk` call (defaults to 4 MiB). */
  readonly chunkBytes?: number;
  /** Optional streaming download/transfer progress callback. */
  readonly onProgress?: (progress: ModelFetchProgress) => void;
}

/** Return payload from {@link loadChunkedWasmModel}. */
export interface LoadChunkedWasmModelResult<Handle> {
  readonly handle: Handle;
  readonly totalBytes: number;
  readonly source: ModelFetchSource | "memory";
}

/** Options for {@link initZooWasmStreaming}. */
export interface InitZooWasmStreamingOptions<Mod extends ZooWasmGlueModule, Handle>
  extends ResolveModelBytesOptions {
  /** Dynamic importer returning the `wasm-bindgen` JS glue module. */
  readonly importGlue: () => Promise<Mod>;
  /** Explicit URL, bytes, or `WebAssembly.Module` for the baseline `+simd128` `.wasm` binary. */
  readonly wasmUrl?: WasmSource;
  /** Optional `+relaxed-simd` `.wasm` binary (auto-selected when the runtime supports it). */
  readonly relaxedWasmUrl?: WasmSource;
  /** Returns the chunked WASM loader constructor when supported by the loaded module. */
  readonly getLoader?: (mod: Mod) => ChunkedWasmLoaderConstructor<Handle> | undefined;
  /** Fallback one-shot constructor used when `getLoader` returns `undefined`. */
  readonly instantiateFallback: (mod: Mod, modelBytes: Uint8Array) => Handle | Promise<Handle>;
  /** Maximum byte length pushed per chunk (defaults to 4 MiB). */
  readonly chunkBytes?: number;
  /** Optional streaming download/transfer progress callback. */
  readonly onProgress?: (progress: ModelFetchProgress) => void;
  /**
   * Optional capabilities extractor. When omitted, auto-detects a static `capabilities_json()`
   * method on the exported `Wasm*` class in `mod`.
   */
  readonly getCapabilities?: (
    mod: Mod,
    handle: Handle,
  ) => string | Record<string, unknown> | undefined;
}

/** Return payload from {@link initZooWasmStreaming}. */
export interface InitZooWasmStreamingResult<Mod, Handle> {
  readonly handle: Handle;
  readonly backend: WasmBackendTier;
  readonly capabilities: Record<string, unknown>;
  readonly mod: Mod;
  readonly totalBytes: number;
  readonly usedStreamingLoader: boolean;
}

function appendChunkToLoader<Handle>(loader: ChunkedWasmLoader<Handle>, chunk: Uint8Array): number {
  if (typeof loader.append_chunk === "function") {
    return loader.append_chunk(chunk);
  }
  if (typeof loader.push_chunk === "function") {
    return loader.push_chunk(chunk);
  }
  throw new Error("ChunkedWasmLoader is missing `append_chunk` / `push_chunk` method");
}

function finishChunkedLoader<Handle>(loader: ChunkedWasmLoader<Handle>): Handle {
  if (typeof loader.finish === "function") {
    return loader.finish();
  }
  if (typeof loader.build === "function") {
    return loader.build();
  }
  throw new Error("ChunkedWasmLoader is missing `finish` / `build` method");
}

function resolveStreamTarget(options: ResolveModelBytesOptions): {
  target: string;
  fetchOptions: FetchModelOptions;
} {
  if (options.modelUrl !== undefined) {
    const target = options.modelUrl instanceof URL ? options.modelUrl.toString() : options.modelUrl;
    return { target, fetchOptions: options.fetchOptions ?? {} };
  }
  if (options.defaultModelFile !== undefined) {
    const base = (options.assetBaseUrl ?? DEFAULT_ASSET_BASE).replace(/\/+$/, "");
    const localUrl = `${base}/models/${options.defaultModelFile}`;
    const remoteUrl = `${DEFAULT_HF_MODELS_BASE}/${options.defaultModelFile}`;
    return {
      target: options.defaultModelFile,
      fetchOptions: {
        localUrl,
        remoteUrl,
        ...options.fetchOptions,
      },
    };
  }
  throw new Error(
    "Model source missing: provide `modelBytes`, `modelUrl`, or `defaultModelFile`",
  );
}

/**
 * Streams a model checkpoint directly into a WASM `ChunkedModelBuffer`-backed loader in
 * bounded chunks (`<= 4 MiB` by default), eliminating full-file double-copies across the
 * JS-to-WASM boundary.
 *
 * - Pre-loaded `Uint8Array | ArrayBuffer`: slices into zero-copy views (`<= chunkBytes`)
 *   and pre-reserves exact capacity once (`new Loader(bytes.byteLength)`).
 * - URL / `defaultModelFile`: streams `Response.body.getReader()` with Cache API + HF Hub
 *   fallback, passing exact `Content-Length` (or `0` for dynamic growth) to `createLoader`.
 * - Guarantees `loader.free()` is invoked if any stream or chunk error occurs before `finish()`.
 */
export async function loadChunkedWasmModel<Handle>(
  options: LoadChunkedWasmModelOptions<Handle>,
): Promise<LoadChunkedWasmModelResult<Handle>> {
  const chunkBytes = Math.max(1, Math.floor(options.chunkBytes ?? DEFAULT_STREAM_CHUNK_BYTES));
  const onProgress = options.onProgress ?? options.fetchOptions?.onProgress;

  if (options.modelBytes !== undefined) {
    const bytes = toUint8Array(options.modelBytes);
    const totalBytes = bytes.byteLength;
    const loader = options.createLoader(totalBytes);
    let consumed = false;
    try {
      let loaded = 0;
      for (let offset = 0; offset < totalBytes; offset += chunkBytes) {
        const end = Math.min(offset + chunkBytes, totalBytes);
        appendChunkToLoader(loader, bytes.subarray(offset, end));
        loaded = end;
        onProgress?.({ loaded, total: totalBytes, source: "local" });
      }
      if (totalBytes === 0) {
        onProgress?.({ loaded: 0, total: 0, source: "local" });
      }
      consumed = true;
      const handle = finishChunkedLoader(loader);
      return { handle, totalBytes, source: "memory" };
    } catch (err) {
      if (!consumed) {
        try {
          loader.free();
        } catch {
          // Ignore double-free / cleanup errors on broken handles.
        }
      }
      throw err;
    }
  }

  const { target, fetchOptions } = resolveStreamTarget(options);
  const streamOpts: StreamModelOptions = {
    ...fetchOptions,
    chunkBytes,
    onProgress,
  };

  const state: { loader: ChunkedWasmLoader<Handle> | null } = { loader: null };
  let consumed = false;
  try {
    const streamRes = await streamModelChunks(
      target,
      {
        onStart: ({ totalBytes }) => {
          state.loader = options.createLoader(totalBytes ?? 0);
        },
        onChunk: (chunk) => {
          if (!state.loader) {
            state.loader = options.createLoader(0);
          }
          appendChunkToLoader(state.loader, chunk);
        },
      },
      streamOpts,
    );

    if (!state.loader) {
      throw new Error(`Model stream for ${target} produced zero bytes`);
    }

    consumed = true;
    const handle = finishChunkedLoader(state.loader);
    return {
      handle,
      totalBytes: streamRes.totalBytes,
      source: streamRes.source,
    };
  } catch (err) {
    if (state.loader && !consumed) {
      try {
        state.loader.free();
      } catch {
        // Ignore cleanup errors.
      }
    }
    throw err;
  }
}

/**
 * Streaming-first WASM initialization pipeline for large model checkpoints (`> 25 MiB`):
 * 1. Imports and initializes the optimal `+relaxed-simd` / `+simd128` WASM module first.
 * 2. When `getLoader(mod)` exposes a `ChunkedWasmLoaderConstructor`, streams the checkpoint
 *    directly into WASM memory via {@link loadChunkedWasmModel}.
 * 3. Otherwise falls back seamlessly to `resolveModelBytes` + `instantiateFallback`.
 */
export async function initZooWasmStreaming<Mod extends ZooWasmGlueModule, Handle>(
  options: InitZooWasmStreamingOptions<Mod, Handle>,
): Promise<InitZooWasmStreamingResult<Mod, Handle>> {
  const mod = await options.importGlue();

  let wasmInput: Uint8Array | string | URL | WebAssembly.Module | undefined;
  let usedRelaxed = false;
  if (options.wasmUrl !== undefined && options.relaxedWasmUrl !== undefined) {
    const selected = selectWasmVariant(options.wasmUrl, options.relaxedWasmUrl);
    wasmInput = resolveWasmSource(selected.target);
    usedRelaxed = selected.relaxed;
  } else if (options.wasmUrl !== undefined) {
    wasmInput = resolveWasmSource(options.wasmUrl);
  } else if (options.relaxedWasmUrl !== undefined && isRelaxedSimdEnabled()) {
    wasmInput = resolveWasmSource(options.relaxedWasmUrl);
    usedRelaxed = true;
  }

  await mod.default(wasmInput !== undefined ? { module_or_path: wasmInput } : undefined);

  const LoaderCtor = options.getLoader?.(mod);
  const onProgress = options.onProgress ?? options.fetchOptions?.onProgress;
  let handle: Handle;
  let totalBytes: number;
  let usedStreamingLoader = false;

  if (typeof LoaderCtor === "function") {
    const loaded = await loadChunkedWasmModel<Handle>({
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: options.defaultModelFile,
      fetchOptions: options.fetchOptions,
      chunkBytes: options.chunkBytes,
      onProgress,
      createLoader: (bytes) => new LoaderCtor(bytes),
    });
    handle = loaded.handle;
    totalBytes = loaded.totalBytes;
    usedStreamingLoader = true;
  } else {
    const modelBytes = await resolveModelBytes({
      modelBytes: options.modelBytes,
      modelUrl: options.modelUrl,
      assetBaseUrl: options.assetBaseUrl,
      defaultModelFile: options.defaultModelFile,
      fetchOptions: onProgress
        ? { ...options.fetchOptions, onProgress }
        : options.fetchOptions,
    });
    handle = await options.instantiateFallback(mod, modelBytes);
    totalBytes = modelBytes.byteLength;
  }

  const capabilities = options.getCapabilities
    ? parseCapabilitiesValue(options.getCapabilities(mod, handle))
    : extractAutoCapabilities(mod);
  const backend = inferBackendTier(capabilities, usedRelaxed);

  return { handle, backend, capabilities, mod, totalBytes, usedStreamingLoader };
}
