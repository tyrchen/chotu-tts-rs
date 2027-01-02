/**
 * Cross-Origin Isolation (`COOP`/`COEP`) helpers and multi-worker sharded execution pool
 * supporting both zero-copy `SharedArrayBuffer` shared output views (when `crossOriginIsolated`)
 * and `Transferable` shard buffers (fallback on static hosts without isolation).
 */

import { computeShardRanges, type ShardRange } from "./tile-pool";
import { mapWithConcurrency, type WasmWorkerPool } from "./worker-pool";

/** Transport strategy used by {@link ShardedWasmExecutor}. */
export type ShardedTransportMode = "shared-array-buffer" | "transferable";

/** Options for {@link registerCoiServiceWorker}. */
export interface CoiRegisterOptions {
  /** Optional Service Worker scope (defaults to the directory containing `swUrl`). */
  readonly scope?: string;
  /**
   * Automatically reload the page once when the Service Worker activates so COOP/COEP
   * headers take effect immediately (guarded with `sessionStorage` to prevent reload loops).
   * Defaults to `false`.
   */
  readonly reloadIfActivating?: boolean;
}

/** Result of attempting to register the opt-in Cross-Origin Isolation Service Worker. */
export interface CoiRegistrationResult {
  readonly isolated: boolean;
  readonly supported: boolean;
  readonly registered: boolean;
  readonly reloadRequired: boolean;
  readonly registration?: ServiceWorkerRegistration;
  readonly error?: string;
}

/** Deterministic metadata describing one shard's contiguous tile & output element slice. */
export interface ShardDescriptor {
  readonly shardIndex: number;
  readonly totalShards: number;
  readonly tileStart: number;
  readonly tileEnd: number;
  readonly elementOffset: number;
  readonly elementLength: number;
}

/** Request payload sent to each shard worker / runner. */
export interface ShardedWorkerRequest {
  readonly mode: ShardedTransportMode;
  readonly shard: ShardDescriptor;
  /** Shared output buffer (present when `mode === "shared-array-buffer"`). */
  readonly sharedOutput?: SharedArrayBuffer;
  /** Shared read-only input buffer (present when `mode === "shared-array-buffer"` and input was supplied). */
  readonly sharedInput?: SharedArrayBuffer;
  /** Owned copy of input buffer transferred in `"transferable"` mode. */
  readonly input?: ArrayBuffer;
  /** Optional caller metadata forwarded to every shard. */
  readonly meta?: Record<string, unknown>;
}

/** Response returned by each shard worker / runner. */
export interface ShardedWorkerResponse {
  readonly shardIndex: number;
  readonly tileStart: number;
  readonly tileEnd: number;
  /**
   * Contiguous shard output in `"transferable"` mode. In `"shared-array-buffer"` mode,
   * workers write directly into `sharedOutput` and may omit `output`.
   */
  readonly output?: Float32Array;
}

/** Configuration for a single {@link ShardedWasmExecutor.execute} call. */
export interface ShardedRunOptions {
  /** Total number of tiles to partition across workers. */
  readonly totalTiles: number;
  /** Number of `f32` elements produced per tile (defaults to `1`). */
  readonly elementsPerTile?: number;
  /** Total output length in `f32` elements (defaults to `totalTiles * elementsPerTile`). */
  readonly totalOutputElements?: number;
  /** Optional input tensor shared (SAB) or copied/transferred to each shard. */
  readonly input?: Float32Array;
  /** Optional caller metadata forwarded to every shard. */
  readonly meta?: Record<string, unknown>;
  /** Explicit transport override; defaults to `"shared-array-buffer"` when cross-origin isolated. */
  readonly forceMode?: ShardedTransportMode;
  /**
   * Optional custom scatter hook for `"transferable"` mode when a shard writes non-contiguous
   * regions into the final output tensor (e.g., 2×2 Winograd tiles in CHW layout).
   */
  readonly scatterShard?: (
    shard: ShardDescriptor,
    shardOutput: Float32Array,
    target: Float32Array,
  ) => void;
}

/** Aggregated result returned by {@link ShardedWasmExecutor.execute}. */
export interface ShardedExecutionResult {
  readonly output: Float32Array;
  readonly mode: ShardedTransportMode;
  readonly shardCount: number;
  readonly ranges: ReadonlyArray<ShardRange>;
  readonly elapsedMs: number;
}

const COI_RELOAD_STORAGE_KEY = "tensa_zoo_coi_sw_reloaded";

/**
 * Returns `true` when the runtime is actively cross-origin isolated (`COOP` + `COEP`)
 * and `SharedArrayBuffer` is available for zero-copy multi-threaded WASM execution.
 */
export function isCrossOriginIsolated(): boolean {
  try {
    return (
      typeof globalThis !== "undefined" &&
      Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated) &&
      typeof SharedArrayBuffer !== "undefined"
    );
  } catch {
    return false;
  }
}

/**
 * Registers the opt-in Cross-Origin Isolation Service Worker (`coi-sw.js`) so static hosts
 * like GitHub Pages can enable `SharedArrayBuffer` and WASM Atomics without server headers.
 */
export async function registerCoiServiceWorker(
  swUrl = "./coi-sw.js",
  options: CoiRegisterOptions = {},
): Promise<CoiRegistrationResult> {
  if (isCrossOriginIsolated()) {
    return {
      isolated: true,
      supported: true,
      registered: false,
      reloadRequired: false,
    };
  }

  const swContainer =
    typeof navigator !== "undefined" && "serviceWorker" in navigator
      ? navigator.serviceWorker
      : undefined;
  if (!swContainer || typeof swContainer.register !== "function") {
    return {
      isolated: false,
      supported: false,
      registered: false,
      reloadRequired: false,
    };
  }

  try {
    const registration = await swContainer.register(
      swUrl,
      options.scope ? { scope: options.scope } : undefined,
    );

    if (options.reloadIfActivating && typeof window !== "undefined") {
      const alreadyReloaded =
        typeof sessionStorage !== "undefined" &&
        sessionStorage.getItem(COI_RELOAD_STORAGE_KEY) === "1";
      if (!alreadyReloaded) {
        const activating = registration.installing ?? registration.waiting;
        if (activating) {
          activating.addEventListener("statechange", () => {
            if (activating.state === "activated") {
              try {
                sessionStorage.setItem(COI_RELOAD_STORAGE_KEY, "1");
              } catch {
                // ignore storage restrictions
              }
              window.location.reload();
            }
          });
        } else if (registration.active && !swContainer.controller) {
          try {
            sessionStorage.setItem(COI_RELOAD_STORAGE_KEY, "1");
          } catch {
            // ignore storage restrictions
          }
          window.location.reload();
        }
      }
    }

    return {
      isolated: false,
      supported: true,
      registered: true,
      reloadRequired: true,
      registration,
    };
  } catch (err) {
    return {
      isolated: false,
      supported: true,
      registered: false,
      reloadRequired: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

export type ShardRunnerFn = (
  req: ShardedWorkerRequest,
) => Promise<ShardedWorkerResponse> | ShardedWorkerResponse;

export interface ShardedExecutorOptions {
  /** Preferred transport mode (`undefined` = auto-detect via `isCrossOriginIsolated()`). */
  readonly preferredMode?: ShardedTransportMode;
}

/**
 * Multi-worker sharded execution orchestrator built on {@link computeShardRanges}.
 *
 * - When cross-origin isolated (or `mode === "shared-array-buffer"`), allocates a single
 *   `SharedArrayBuffer` output view so all shards write their disjoint slices directly in
 *   parallel with zero intermediate copy.
 * - Otherwise falls back seamlessly to `"transferable"` mode, passing owned `ArrayBuffer`
 *   payloads and deterministically reassembling shard outputs in exact tile order.
 */
export class ShardedWasmExecutor {
  private readonly pool: WasmWorkerPool<ShardedWorkerRequest, ShardedWorkerResponse> | null;
  private readonly runner: ShardRunnerFn | null;
  private readonly lanes: number;
  private readonly preferredMode?: ShardedTransportMode;
  private disposed = false;

  private constructor(
    pool: WasmWorkerPool<ShardedWorkerRequest, ShardedWorkerResponse> | null,
    runner: ShardRunnerFn | null,
    lanes: number,
    options: ShardedExecutorOptions = {},
  ) {
    this.pool = pool;
    this.runner = runner;
    this.lanes = Math.max(1, Math.floor(lanes));
    this.preferredMode = options.preferredMode;
  }

  /** Creates a sharded executor backed by a dedicated {@link WasmWorkerPool}. */
  static fromWorkerPool(
    pool: WasmWorkerPool<ShardedWorkerRequest, ShardedWorkerResponse>,
    options: ShardedExecutorOptions = {},
  ): ShardedWasmExecutor {
    return new ShardedWasmExecutor(pool, null, pool.size, options);
  }

  /**
   * Creates a sharded executor backed by a caller-supplied async/sync shard runner across
   * `workerCount` concurrent lanes (ideal for in-process fallback and deterministic tests).
   */
  static fromRunner(
    workerCount: number,
    runner: ShardRunnerFn,
    options: ShardedExecutorOptions = {},
  ): ShardedWasmExecutor {
    if (!Number.isInteger(workerCount) || workerCount <= 0) {
      throw new RangeError(`workerCount must be a positive integer (got ${workerCount})`);
    }
    return new ShardedWasmExecutor(null, runner, workerCount, options);
  }

  /** Maximum number of parallel worker shards used by this executor. */
  get workerCount(): number {
    return this.lanes;
  }

  /** Resolves the transport mode that will be used for a given optional override. */
  resolveMode(forceMode?: ShardedTransportMode): ShardedTransportMode {
    const requested = forceMode ?? this.preferredMode;
    if (requested === "shared-array-buffer") {
      if (typeof SharedArrayBuffer === "undefined") {
        throw new Error("SharedArrayBuffer mode requested, but SharedArrayBuffer is unavailable");
      }
      return "shared-array-buffer";
    }
    if (requested === "transferable") {
      return "transferable";
    }
    return isCrossOriginIsolated() ? "shared-array-buffer" : "transferable";
  }

  /**
   * Partitions `options.totalTiles` via {@link computeShardRanges} across workers, dispatches
   * all shards in parallel, and returns the deterministically reconstructed `Float32Array`.
   */
  async execute(options: ShardedRunOptions): Promise<ShardedExecutionResult> {
    if (this.disposed) {
      throw new Error("ShardedWasmExecutor has been disposed");
    }
    const elementsPerTile = options.elementsPerTile ?? 1;
    if (!Number.isInteger(elementsPerTile) || elementsPerTile <= 0) {
      throw new RangeError(
        `elementsPerTile must be a positive integer (got ${elementsPerTile})`,
      );
    }
    const totalOutputElements =
      options.totalOutputElements ?? options.totalTiles * elementsPerTile;
    if (!Number.isInteger(totalOutputElements) || totalOutputElements < 0) {
      throw new RangeError(
        `totalOutputElements must be a non-negative integer (got ${totalOutputElements})`,
      );
    }

    const t0 = performance.now();
    const mode = this.resolveMode(options.forceMode);
    const ranges = computeShardRanges(options.totalTiles, this.lanes);
    if (ranges.length === 0) {
      return {
        output: new Float32Array(totalOutputElements),
        mode,
        shardCount: 0,
        ranges,
        elapsedMs: performance.now() - t0,
      };
    }

    const descriptors: ShardDescriptor[] = ranges.map((range, shardIndex) => {
      const elementOffset = range.start * elementsPerTile;
      const rawLen = (range.end - range.start) * elementsPerTile;
      const elementLength = Math.min(rawLen, Math.max(0, totalOutputElements - elementOffset));
      return {
        shardIndex,
        totalShards: ranges.length,
        tileStart: range.start,
        tileEnd: range.end,
        elementOffset,
        elementLength,
      };
    });

    if (mode === "shared-array-buffer") {
      const sharedOutput = new SharedArrayBuffer(
        totalOutputElements * Float32Array.BYTES_PER_ELEMENT,
      );
      let sharedInput: SharedArrayBuffer | undefined;
      if (options.input) {
        sharedInput = new SharedArrayBuffer(options.input.byteLength);
        new Float32Array(sharedInput).set(options.input);
      }

      const requests: ShardedWorkerRequest[] = descriptors.map((shard) => ({
        mode,
        shard,
        sharedOutput,
        sharedInput,
        meta: options.meta,
      }));

      await this.dispatchAll(requests, false);
      return {
        output: new Float32Array(sharedOutput),
        mode,
        shardCount: ranges.length,
        ranges,
        elapsedMs: performance.now() - t0,
      };
    }

    // Transferable fallback mode (works without COOP/COEP headers)
    const requests: ShardedWorkerRequest[] = descriptors.map((shard) => {
      let inputBuf: ArrayBuffer | undefined;
      if (options.input) {
        const copy = new Float32Array(options.input.length);
        copy.set(options.input);
        inputBuf = copy.buffer;
      }
      return {
        mode,
        shard,
        input: inputBuf,
        meta: options.meta,
      };
    });

    const responses = await this.dispatchAll(requests, true);
    const output = new Float32Array(totalOutputElements);

    for (let i = 0; i < descriptors.length; i++) {
      const desc = descriptors[i]!;
      const res = responses[i];
      if (!res?.output) {
        throw new Error(`Shard ${desc.shardIndex} returned no output buffer in transferable mode`);
      }
      if (options.scatterShard) {
        options.scatterShard(desc, res.output, output);
      } else {
        output.set(res.output.subarray(0, desc.elementLength), desc.elementOffset);
      }
    }

    return {
      output,
      mode,
      shardCount: ranges.length,
      ranges,
      elapsedMs: performance.now() - t0,
    };
  }

  private async dispatchAll(
    requests: readonly ShardedWorkerRequest[],
    transferInput: boolean,
  ): Promise<ShardedWorkerResponse[]> {
    if (this.pool) {
      const { results } = await this.pool.mapParallel(
        requests,
        transferInput ? (req) => (req.input ? [req.input] : undefined) : undefined,
      );
      return results;
    }
    if (this.runner) {
      return mapWithConcurrency(requests, this.lanes, (req) => this.runner!(req));
    }
    throw new Error("ShardedWasmExecutor has no backing worker pool or runner");
  }

  /** Releases underlying worker pool resources, if any. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.pool?.dispose();
  }
}
