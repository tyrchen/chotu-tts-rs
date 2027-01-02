/**
 * Resilient browser model weight fetcher with local-first resolution, Hugging Face Hub
 * CDN fallback, streaming progress reporting, and Cache API persistence.
 *
 * Resolution order:
 * 1. Browser Cache API (`tensa-zoo-models-v1`) keyed by canonical remote URL (instant hit).
 * 2. Local `./models/<file>` (dev server / offline bundle), rejecting HTML SPA fallbacks.
 * 3. Remote CDN URL (`https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/<file>`),
 *    persisted back into Cache API on success.
 */

export const DEFAULT_HF_MODELS_BASE =
  "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main";

export const MODEL_CACHE_NAME = "tensa-zoo-models-v1";

export type ModelFetchSource = "cache" | "local" | "remote";

export interface ModelFetchProgress {
  /** Bytes received so far. */
  readonly loaded: number;
  /** Total byte length when `Content-Length` is known, otherwise `null`. */
  readonly total: number | null;
  /** Which source is currently serving the file. */
  readonly source: ModelFetchSource;
}

export interface FetchModelOptions {
  /** Local URL tried before remote fallback (defaults to `./models/<fileName>`). */
  readonly localUrl?: string;
  /** Remote fallback URL (defaults to `${DEFAULT_HF_MODELS_BASE}/${fileName}`). */
  readonly remoteUrl?: string;
  /** Skip trying `localUrl` and fetch directly from cache / remote. */
  readonly skipLocal?: boolean;
  /** Disable Cache API read/write (defaults to `false`). */
  readonly noCache?: boolean;
  /** Optional custom Cache API bucket name (defaults to `tensa-zoo-models-v1`). */
  readonly cacheName?: string;
  /** Optional AbortSignal forwarded to `fetch`. */
  readonly signal?: AbortSignal;
  /** Optional streaming download progress callback. */
  readonly onProgress?: (progress: ModelFetchProgress) => void;
  /** Optional custom `fetch` implementation (useful in tests or proxied environments). */
  readonly fetchImpl?: typeof fetch;
}

export interface ModelFetchResult {
  readonly bytes: Uint8Array;
  readonly source: ModelFetchSource;
  readonly url: string;
}

/** Extracts the bare file name from a relative path (`./models/foo.bge`) or URL. */
export function extractModelFileName(fileNameOrUrl: string): string {
  const clean = fileNameOrUrl.split("?")[0]?.split("#")[0] ?? fileNameOrUrl;
  const idx = clean.lastIndexOf("/");
  return idx >= 0 ? clean.slice(idx + 1) : clean;
}

/** Formats a byte count cleanly for status banners (e.g. `12.4 MiB`, `606 KiB`). */
export function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(0)} KiB`;
  }
  return `${bytes} B`;
}

/** Formats a `ModelFetchProgress` update into a compact human-readable string. */
export function formatFetchProgress(p: ModelFetchProgress): string {
  const via = p.source === "local" ? "local" : p.source === "cache" ? "cache" : "HF Hub";
  if (p.total && p.total > 0) {
    const pct = Math.min(100, Math.round((p.loaded / p.total) * 100));
    return `${pct}% (${formatByteSize(p.loaded)} / ${formatByteSize(p.total)} · ${via})`;
  }
  return `${formatByteSize(p.loaded)} · ${via}`;
}

function isLikelyHtmlFallback(res: Response, bytes?: Uint8Array): boolean {
  const ct = (res.headers.get("content-type") ?? "").toLowerCase();
  if (ct.includes("text/html") || ct.includes("application/xhtml")) {
    return true;
  }
  if (bytes && bytes.byteLength >= 15) {
    // Detect `<!doctype html` or `<html` even when a static host omits Content-Type
    let i = 0;
    while (i < Math.min(bytes.byteLength, 32) && (bytes[i] === 0x20 || bytes[i] === 0x0a || bytes[i] === 0x0d || bytes[i] === 0x09)) {
      i++;
    }
    if (bytes[i] === 0x3c /* '<' */) {
      const head = new TextDecoder()
        .decode(bytes.subarray(i, Math.min(bytes.byteLength, i + 16)))
        .toLowerCase();
      if (head.startsWith("<!doctype") || head.startsWith("<html")) {
        return true;
      }
    }
  }
  return false;
}

async function readResponseWithProgress(
  res: Response,
  source: ModelFetchSource,
  onProgress?: (progress: ModelFetchProgress) => void,
): Promise<Uint8Array> {
  const lenHeader = res.headers.get("content-length");
  const total = lenHeader ? Number.parseInt(lenHeader, 10) : Number.NaN;
  const knownTotal = Number.isFinite(total) && total > 0 ? total : null;

  if (!res.body || !onProgress) {
    const bytes = new Uint8Array(await res.arrayBuffer());
    onProgress?.({ loaded: bytes.byteLength, total: knownTotal ?? bytes.byteLength, source });
    return bytes;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress({ loaded, total: knownTotal, source });
      }
    }
  } finally {
    reader.releaseLock();
  }

  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  onProgress({ loaded, total: knownTotal ?? loaded, source });
  return out;
}

async function openModelCache(cacheName: string): Promise<Cache | null> {
  try {
    if (typeof caches === "undefined" || typeof caches.open !== "function") {
      return null;
    }
    return await caches.open(cacheName);
  } catch {
    return null;
  }
}

/**
 * Fetches a compact model checkpoint as `Uint8Array` with automatic Cache API persistence
 * and Hugging Face Hub CDN fallback.
 */
export async function fetchModelBytes(
  fileNameOrUrl: string,
  options: FetchModelOptions = {},
): Promise<ModelFetchResult> {
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const fileName = extractModelFileName(fileNameOrUrl);
  const isAbsoluteUrl = /^https?:\/\//i.test(fileNameOrUrl);
  const localUrl = options.localUrl ?? (isAbsoluteUrl ? undefined : fileNameOrUrl.includes("/") ? fileNameOrUrl : `./models/${fileName}`);
  const remoteUrl = options.remoteUrl ?? (isAbsoluteUrl ? fileNameOrUrl : `${DEFAULT_HF_MODELS_BASE}/${fileName}`);
  const cacheName = options.cacheName ?? MODEL_CACHE_NAME;

  // 1. Check browser Cache API keyed by canonical remote URL
  const cache = options.noCache ? null : await openModelCache(cacheName);
  if (cache) {
    try {
      const cached = await cache.match(remoteUrl);
      if (cached && cached.ok) {
        const bytes = new Uint8Array(await cached.arrayBuffer());
        if (bytes.byteLength > 0 && !isLikelyHtmlFallback(cached, bytes)) {
          options.onProgress?.({ loaded: bytes.byteLength, total: bytes.byteLength, source: "cache" });
          return { bytes, source: "cache", url: remoteUrl };
        }
      }
    } catch {
      // Ignore cache read errors (e.g., restricted storage) and continue to network.
    }
  }

  // 2. Try local `./models/<file>` first when running locally / self-hosted
  if (!options.skipLocal && localUrl) {
    try {
      const localRes = await fetchFn(localUrl, { signal: options.signal });
      if (localRes.ok && !isLikelyHtmlFallback(localRes)) {
        const bytes = await readResponseWithProgress(localRes, "local", options.onProgress);
        if (bytes.byteLength > 0 && !isLikelyHtmlFallback(localRes, bytes)) {
          return { bytes, source: "local", url: localUrl };
        }
      }
    } catch (err) {
      if (options.signal?.aborted) throw err;
      // Local weight missing or unreachable; fall through to remote CDN.
    }
  }

  // 3. Fallback to Hugging Face Hub CDN and persist to Cache API
  const remoteRes = await fetchFn(remoteUrl, { signal: options.signal, mode: "cors" });
  if (!remoteRes.ok) {
    throw new Error(`HTTP ${remoteRes.status} fetching ${fileName} from ${remoteUrl}`);
  }
  const bytes = await readResponseWithProgress(remoteRes, "remote", options.onProgress);
  if (bytes.byteLength === 0 || isLikelyHtmlFallback(remoteRes, bytes)) {
    throw new Error(`Unexpected empty or HTML response when fetching ${fileName} from ${remoteUrl}`);
  }

  if (cache) {
    try {
      const cacheBuf = new ArrayBuffer(bytes.byteLength);
      new Uint8Array(cacheBuf).set(bytes);
      await cache.put(
        remoteUrl,
        new Response(cacheBuf, {
          status: 200,
          headers: {
            "content-type": "application/octet-stream",
            "content-length": String(bytes.byteLength),
          },
        }),
      );
    } catch {
      // Best-effort cache write (quota or private-mode failures are non-fatal).
    }
  }

  return { bytes, source: "remote", url: remoteUrl };
}

/** Evicts all cached model binaries from the browser Cache API. */
export async function clearModelCache(cacheName = MODEL_CACHE_NAME): Promise<boolean> {
  try {
    if (typeof caches === "undefined" || typeof caches.delete !== "function") {
      return false;
    }
    return await caches.delete(cacheName);
  } catch {
    return false;
  }
}
