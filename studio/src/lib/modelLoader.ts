import {
  DEFAULT_HF_MODELS_BASE,
  fetchModelBytes,
  formatFetchProgress,
  type ModelFetchProgress,
  type ModelFetchResult,
} from "../../../crates/tensa-zoo-rt/web/model-cache";

export { DEFAULT_HF_MODELS_BASE, formatFetchProgress };
export type { ModelFetchProgress, ModelFetchResult };

/**
 * Loads a Studio model checkpoint with local-first resolution (`./models/<file>`),
 * automatic Hugging Face Hub CDN fallback (`mlpupil/tensa-zoo-models`), and browser
 * Cache API persistence.
 */
export async function loadStudioModelBytes(
  fileNameOrPath: string,
  options: {
    readonly onStatus?: (message: string) => void;
    readonly onProgress?: (progress: ModelFetchProgress) => void;
    readonly label?: string;
    readonly signal?: AbortSignal;
  } = {},
): Promise<ModelFetchResult> {
  let lastReport = 0;
  return fetchModelBytes(fileNameOrPath, {
    signal: options.signal,
    onProgress: (p) => {
      options.onProgress?.(p);
      if (options.onStatus) {
        const now = performance.now();
        if (p.source !== "remote" || now - lastReport >= 120 || (p.total !== null && p.loaded >= p.total)) {
          lastReport = now;
          const prefix = options.label ? `Loading ${options.label}` : "Downloading weights";
          options.onStatus(`${prefix} · ${formatFetchProgress(p)}`);
        }
      }
    },
  });
}
