/**
 * Shared zero-dependency WASM + binary weight loader helpers for all `tensa-zoo` Web SDKs.
 *
 * Centralizes `selectWasmVariant`, `Uint8Array | ArrayBuffer | string | URL` source resolution
 * with Cache API + Hugging Face Hub CDN fallback (via `fetchModelBytes`), `capabilities_json()`
 * parsing, and `dispose()` lifecycle guards.
 */

import {
  DEFAULT_HF_MODELS_BASE,
  fetchModelBytes,
  type FetchModelOptions,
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
