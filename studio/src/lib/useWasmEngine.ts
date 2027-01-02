/** Universal React hook & loader for Tensa-Zoo WebAssembly engines and model checkpoints. */

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { selectWasmVariant } from "../../../crates/tensa-zoo-rt/web/index";
import { loadStudioModelBytes, type ModelFetchResult } from "./modelLoader";

export type WasmEngineStatus = "loading" | "ready" | "error";

export interface WasmCapabilitiesInfo {
  simd128?: boolean;
  relaxedSimd?: boolean;
}

export interface WasmTierLabels {
  relaxed?: string;
  simd?: string;
  scalar?: string;
}

export interface WasmFreeable {
  free(): void;
}

export interface WasmModuleBase {
  default: (input?: unknown) => Promise<unknown>;
}

export interface WasmEngineReadyInfo<TModule extends WasmModuleBase, TEngine extends WasmFreeable> {
  mod: TModule;
  engine: TEngine;
  bytes: Uint8Array;
  source: ModelFetchResult["source"];
  loadMs: number;
  backendLabel: string;
  caps: WasmCapabilitiesInfo;
}

export interface UseWasmEngineOptions<TModule extends WasmModuleBase, TEngine extends WasmFreeable> {
  /** WASM glue JS path (e.g. `"./vendor/bge_zh_core.js"` or `"bge_zh_core.js"`). */
  jsFile: string;
  /** Standard SIMD128 WASM path (e.g. `"./vendor/bge_zh_core_bg.wasm"` or `"bge_zh_core_bg.wasm"`). */
  wasmFile: string;
  /** Optional Relaxed-SIMD WASM path for automatic browser variant selection. */
  relaxedWasmFile?: string;
  /** Model checkpoint file or relative path passed to `loadStudioModelBytes`. */
  modelFile: string;
  /** Human-readable model label shown during weight download progress. */
  label: string;
  /** Initial status message shown before first progress callback. */
  initialStatus?: string;
  /** Optional custom capability tier labels. */
  tierLabels?: WasmTierLabels;
  /** Construct the WASM engine handle from the loaded module and model bytes. */
  createEngine: (mod: TModule, bytes: Uint8Array) => TEngine;
  /** Optional extractor for capabilities JSON string or parsed object. */
  getCapabilities?: (mod: TModule, engine: TEngine) => string | WasmCapabilitiesInfo | null | undefined;
  /** Optional custom ready status formatter. */
  formatReady?: (info: WasmEngineReadyInfo<TModule, TEngine>) => string;
  /** Optional callback fired once the engine is instantiated and ready. */
  onReady?: (info: WasmEngineReadyInfo<TModule, TEngine>) => void;
  /** Optional cleanup hook invoked when the component unmounts or before reloading. */
  onDispose?: () => void;
  /** Reuse initialized WASM module across preset switches / reloads (default: `true`). */
  cacheModule?: boolean;
}

export interface UseWasmEngineResult<TModule extends WasmModuleBase, TEngine extends WasmFreeable> {
  status: WasmEngineStatus;
  statusMsg: string;
  setStatusMsg: (msg: string) => void;
  backendLabel: string;
  engineRef: RefObject<TEngine | null>;
  modRef: RefObject<TModule | null>;
  reload: () => void;
}

const moduleCache = new Map<string, Promise<WasmModuleBase>>();

/** Resolves a vendor filename or relative path against `window.location.href`. */
export function resolveVendorUrl(fileOrPath: string): string {
  const normalized =
    fileOrPath.startsWith("./") || fileOrPath.startsWith("/") || fileOrPath.includes("://")
      ? fileOrPath
      : `./vendor/${fileOrPath}`;
  return new URL(normalized, window.location.href).href;
}

/** Parses `capabilities_json()` output and formats a consistent hardware acceleration tier badge. */
export function formatCapabilitiesTier(
  capsInput: string | WasmCapabilitiesInfo | null | undefined,
  labels?: WasmTierLabels,
): { backendLabel: string; caps: WasmCapabilitiesInfo } {
  let caps: WasmCapabilitiesInfo = {};
  if (typeof capsInput === "string") {
    try {
      caps = JSON.parse(capsInput) as WasmCapabilitiesInfo;
    } catch {
      caps = {};
    }
  } else if (capsInput && typeof capsInput === "object") {
    caps = capsInput;
  }

  const backendLabel = caps.relaxedSimd
    ? (labels?.relaxed ?? "WASM Relaxed-SIMD")
    : caps.simd128
      ? (labels?.simd ?? "WASM SIMD128")
      : (labels?.scalar ?? "WASM Scalar");

  return { backendLabel, caps };
}

/** Imperatively imports and initializes a Tensa-Zoo WASM module (with optional Relaxed-SIMD selection). */
export async function loadWasmModule<TModule extends WasmModuleBase>(
  jsFile: string,
  wasmFile: string,
  relaxedWasmFile?: string,
  useCache = true,
): Promise<TModule> {
  const jsUrl = resolveVendorUrl(jsFile);
  const baseWasmUrl = resolveVendorUrl(wasmFile);
  const wasmUrl = relaxedWasmFile
    ? selectWasmVariant(baseWasmUrl, resolveVendorUrl(relaxedWasmFile)).target
    : baseWasmUrl;

  const cacheKey = `${jsUrl}::${wasmUrl}`;
  if (useCache) {
    const existing = moduleCache.get(cacheKey);
    if (existing) return existing as Promise<TModule>;
  }

  const loadPromise = (async () => {
    const mod = (await import(/* @vite-ignore */ jsUrl)) as TModule;
    await mod.default({ module_or_path: wasmUrl });
    return mod;
  })();

  if (useCache) {
    moduleCache.set(cacheKey, loadPromise);
    loadPromise.catch(() => {
      moduleCache.delete(cacheKey);
    });
  }

  return loadPromise;
}

/**
 * Universal React hook for loading any Tensa-Zoo WASM engine + model checkpoint.
 *
 * Handles Relaxed-SIMD variant selection, CDN-resilient weight download with progress,
 * `capabilities_json()` tier formatting, React StrictMode cancellation safety,
 * preset switching (`modelFile` changes), manual `reload()`, and `.free()` cleanup.
 */
export function useWasmEngine<TModule extends WasmModuleBase, TEngine extends WasmFreeable>(
  options: UseWasmEngineOptions<TModule, TEngine>,
): UseWasmEngineResult<TModule, TEngine> {
  const {
    jsFile,
    wasmFile,
    relaxedWasmFile,
    modelFile,
    label,
    initialStatus,
    cacheModule = true,
  } = options;

  const [status, setStatus] = useState<WasmEngineStatus>("loading");
  const [statusMsg, setStatusMsg] = useState(initialStatus ?? `Loading ${label}...`);
  const [backendLabel, setBackendLabel] = useState("—");
  const [reloadNonce, setReloadNonce] = useState(0);

  const engineRef = useRef<TEngine | null>(null);
  const modRef = useRef<TModule | null>(null);
  const genRef = useRef(0);

  // Keep latest callbacks in refs so callers do not need to memoize inline closures.
  const callbacksRef = useRef(options);
  callbacksRef.current = options;

  const reload = useCallback(() => {
    setReloadNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    const gen = ++genRef.current;
    const isStale = () => gen !== genRef.current;

    setStatus("loading");
    setStatusMsg(callbacksRef.current.initialStatus ?? `Loading ${label}...`);

    (async () => {
      try {
        const t0 = performance.now();
        const mod = await loadWasmModule<TModule>(jsFile, wasmFile, relaxedWasmFile, cacheModule);
        if (isStale()) return;

        const { bytes, source } = await loadStudioModelBytes(modelFile, {
          label,
          onStatus: (msg) => {
            if (!isStale()) setStatusMsg(msg);
          },
        });
        if (isStale()) return;

        engineRef.current?.free();
        const engine = callbacksRef.current.createEngine(mod, bytes);
        if (isStale()) {
          engine.free();
          return;
        }

        modRef.current = mod;
        engineRef.current = engine;

        const rawCaps = callbacksRef.current.getCapabilities?.(mod, engine);
        const { backendLabel: tier, caps } = formatCapabilitiesTier(
          rawCaps,
          callbacksRef.current.tierLabels,
        );
        const loadMs = performance.now() - t0;

        const readyInfo: WasmEngineReadyInfo<TModule, TEngine> = {
          mod,
          engine,
          bytes,
          source,
          loadMs,
          backendLabel: tier,
          caps,
        };

        setBackendLabel(tier);
        setStatus("ready");
        setStatusMsg(
          callbacksRef.current.formatReady
            ? callbacksRef.current.formatReady(readyInfo)
            : `Ready · ${(bytes.byteLength / (1024 * 1024)).toFixed(2)} MiB · ${tier}`,
        );
        callbacksRef.current.onReady?.(readyInfo);
      } catch (err) {
        if (!isStale()) {
          setStatus("error");
          setStatusMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();

    return () => {
      genRef.current += 1;
      callbacksRef.current.onDispose?.();
      engineRef.current?.free();
      engineRef.current = null;
    };
  }, [jsFile, wasmFile, relaxedWasmFile, modelFile, label, cacheModule, reloadNonce]);

  return {
    status,
    statusMsg,
    setStatusMsg,
    backendLabel,
    engineRef,
    modRef,
    reload,
  };
}
