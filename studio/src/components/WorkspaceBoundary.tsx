import { AlertTriangle, RefreshCw } from "lucide-react";
import { Component, type ErrorInfo, type ReactNode } from "react";
import { usePrefs } from "../i18n";

interface WorkspaceSkeletonProps {
  /** Optional model/view title displayed above the loading skeleton. */
  readonly label?: string;
}

/**
 * Sleek dark/slate shimmer skeleton shown while a lazy-loaded Studio workspace chunk downloads.
 */
export function WorkspaceSkeleton({ label }: WorkspaceSkeletonProps) {
  const { t } = usePrefs();
  return (
    <div
      className="mx-auto w-full max-w-6xl space-y-5 px-4 py-6 sm:px-6"
      role="status"
      aria-live="polite"
      aria-label={t({ en: "Loading workspace", zh: "正在加载工作台" })}
    >
      {/* Top workspace header card */}
      <div className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 animate-pulse rounded-xl bg-slate-200/80 dark:bg-slate-800/80" />
            <div className="space-y-2">
              <div className="flex items-center gap-2">
                {label ? (
                  <span className="text-sm font-semibold text-ink">{label}</span>
                ) : (
                  <div className="h-4 w-44 animate-pulse rounded-md bg-slate-200/80 dark:bg-slate-800/80" />
                )}
                <span className="rounded-full bg-accent/12 px-2 py-0.5 font-mono text-[10px] font-medium text-accent">
                  {t({ en: "Loading module…", zh: "加载模块中…" })}
                </span>
              </div>
              <div className="h-3 w-64 animate-pulse rounded-md bg-slate-200/60 dark:bg-slate-800/60" />
            </div>
          </div>
          <div className="h-8 w-28 animate-pulse rounded-xl bg-slate-200/70 dark:bg-slate-800/70" />
        </div>

        <div className="mt-5 flex flex-wrap gap-2.5">
          <div className="h-9 w-40 animate-pulse rounded-xl bg-slate-200/80 dark:bg-slate-800/80" />
          <div className="h-9 w-28 animate-pulse rounded-xl bg-slate-200/60 dark:bg-slate-800/60" />
          <div className="h-9 w-28 animate-pulse rounded-xl bg-slate-200/60 dark:bg-slate-800/60" />
        </div>
      </div>

      {/* Main interactive stage skeleton */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="h-56 animate-pulse rounded-2xl border border-hairline bg-surface p-5">
          <div className="h-3 w-32 rounded-md bg-slate-200/70 dark:bg-slate-800/70" />
          <div className="mt-4 h-36 rounded-xl bg-slate-200/50 dark:bg-slate-800/50" />
        </div>
        <div className="h-56 animate-pulse rounded-2xl border border-hairline bg-surface p-5">
          <div className="h-3 w-36 rounded-md bg-slate-200/70 dark:bg-slate-800/70" />
          <div className="mt-4 space-y-2.5">
            <div className="h-10 rounded-xl bg-slate-200/50 dark:bg-slate-800/50" />
            <div className="h-10 rounded-xl bg-slate-200/50 dark:bg-slate-800/50" />
            <div className="h-10 rounded-xl bg-slate-200/40 dark:bg-slate-800/40" />
          </div>
        </div>
      </div>

      {/* Telemetry chips skeleton */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[0, 1, 2, 3].map((idx) => (
          <div
            key={idx}
            className="h-16 animate-pulse rounded-xl border border-hairline bg-surface p-3"
          >
            <div className="h-2.5 w-16 rounded bg-slate-200/60 dark:bg-slate-800/60" />
            <div className="mt-2.5 h-4 w-20 rounded bg-slate-200/80 dark:bg-slate-800/80" />
          </div>
        ))}
      </div>
    </div>
  );
}

interface ErrorFallbackViewProps {
  readonly error: Error;
  readonly isChunkError: boolean;
  readonly onRetry: () => void;
  readonly onBack?: () => void;
}

function ErrorFallbackView({ error, isChunkError, onRetry, onBack }: ErrorFallbackViewProps) {
  const { t } = usePrefs();
  return (
    <div className="mx-auto flex w-full max-w-xl flex-col items-center justify-center px-4 py-16 text-center">
      <div className="w-full rounded-2xl border border-hairline bg-surface p-6 shadow-sm">
        <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-xl bg-accent/12 text-accent">
          <AlertTriangle className="h-5 w-5" />
        </div>
        <h2 className="mt-4 text-base font-semibold text-ink">
          {isChunkError
            ? t({ en: "Failed to load workspace module", zh: "工作台模块加载失败" })
            : t({ en: "Something went wrong in this workspace", zh: "当前工作台发生异常" })}
        </h2>
        <p className="mt-2 text-xs leading-relaxed text-ink-muted">
          {isChunkError
            ? t({
                en: "The lazy-loaded bundle could not be fetched (offline, interrupted network, or updated deployment). Click Retry to reload.",
                zh: "按需加载的模块分块获取失败（网络波动、离线或页面已更新部署）。请点击重试重新加载。",
              })
            : error.message || t({ en: "Unexpected rendering error.", zh: "发生未知渲染错误。" })}
        </p>
        {isChunkError && error.message && (
          <pre className="mt-3 max-h-24 overflow-auto rounded-xl border border-hairline bg-surface-soft px-3 py-2 text-left font-mono text-[11px] text-ink-faint">
            {error.message}
          </pre>
        )}
        <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-accent px-4 py-2 text-xs font-semibold text-white transition hover:bg-accent-hover"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            {t({ en: "Retry", zh: "重试" })}
          </button>
          {onBack && (
            <button
              type="button"
              onClick={onBack}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-4 py-2 text-xs font-medium text-ink transition hover:border-accent/40"
            >
              {t({ en: "Back to Model Catalog", zh: "返回模型目录" })}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function isDynamicImportError(err: Error): boolean {
  const msg = `${err.name} ${err.message}`.toLowerCase();
  return (
    msg.includes("chunkloaderror") ||
    msg.includes("failed to fetch dynamically imported module") ||
    msg.includes("importing a module script failed") ||
    msg.includes("error loading dynamically imported module") ||
    msg.includes("loading chunk")
  );
}

interface WorkspaceErrorBoundaryProps {
  readonly children: ReactNode;
  /** Optional navigation handler to return to the catalog on failure. */
  readonly onBack?: () => void;
}

interface WorkspaceErrorBoundaryState {
  readonly error: Error | null;
}

/**
 * React ErrorBoundary protecting lazy-loaded Studio chunks and workspace renders.
 * Prevents blank screens and offers one-click recovery (reloading stale chunks when needed).
 */
export class WorkspaceErrorBoundary extends Component<
  WorkspaceErrorBoundaryProps,
  WorkspaceErrorBoundaryState
> {
  override state: WorkspaceErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): WorkspaceErrorBoundaryState {
    return { error };
  }

  override componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Handled visibly in fallback UI; keep console clean in production.
  }

  private handleRetry = () => {
    const err = this.state.error;
    if (err && isDynamicImportError(err)) {
      window.location.reload();
      return;
    }
    this.setState({ error: null });
  };

  override render() {
    if (this.state.error) {
      return (
        <ErrorFallbackView
          error={this.state.error}
          isChunkError={isDynamicImportError(this.state.error)}
          onRetry={this.handleRetry}
          onBack={this.props.onBack}
        />
      );
    }
    return this.props.children;
  }
}
