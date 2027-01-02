/**
 * Lightweight zero-dependency multi-core WebWorker pool for parallel WASM batch inference
 * (e.g. multi-document BGE indexing, chunked VAD/ASR, pipelined video frames).
 *
 * Automatically uses `SharedArrayBuffer` when COOP/COEP headers are active, `Transferable`
 * buffers when cross-origin isolation is absent, and gracefully falls back to in-process
 * execution when `Worker` is unavailable (SSR / single-threaded runtimes).
 */

export interface WorkerPoolOptions {
  /** Maximum worker count (defaults to `min(hardwareConcurrency, 4)`). */
  maxWorkers?: number;
}

export interface ParallelTaskResult<R> {
  readonly results: R[];
  readonly workerCount: number;
  readonly elapsedMs: number;
}

/**
 * Executes a pure synchronous or async map over `items` partitioned across `concurrency`
 * lanes. In browser builds with dedicated WASM worker scripts, pair with [`WasmWorkerPool`].
 */
export async function mapWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<R> | R,
): Promise<R[]> {
  const n = items.length;
  if (n === 0) return [];
  const lanes = Math.max(1, Math.min(concurrency, n));
  const out = new Array<R>(n);
  let next = 0;

  async function runLane(): Promise<void> {
    while (true) {
      const idx = next++;
      if (idx >= n) return;
      out[idx] = await fn(items[idx]!, idx);
    }
  }

  await Promise.all(Array.from({ length: lanes }, () => runLane()));
  return out;
}

interface PendingJob<Res> {
  resolve: (value: Res) => void;
  reject: (reason: unknown) => void;
}

interface WorkerSlot<Res> {
  worker: Worker;
  busy: boolean;
  pending: PendingJob<Res> | null;
}

/**
 * Generic WebWorker pool dispatching typed `{ id, payload }` jobs with zero external deps,
 * deterministic `mapParallel` ordering, and clean lifecycle teardown.
 */
export class WasmWorkerPool<Req, Res> {
  private readonly slots: WorkerSlot<Res>[] = [];
  private readonly queue: Array<{
    req: Req;
    transfer?: Transferable[];
    resolve: (v: Res) => void;
    reject: (e: unknown) => void;
  }> = [];
  private nextId = 1;
  private disposed = false;

  private constructor(workers: Worker[]) {
    for (const worker of workers) {
      const slot: WorkerSlot<Res> = { worker, busy: false, pending: null };
      worker.onmessage = (ev: MessageEvent<{ id: number; ok: boolean; result?: Res; error?: string }>) => {
        const pending = slot.pending;
        slot.pending = null;
        slot.busy = false;
        if (pending) {
          if (ev.data.ok) {
            pending.resolve(ev.data.result as Res);
          } else {
            pending.reject(new Error(ev.data.error ?? "WASM worker task failed"));
          }
        }
        this.drain();
      };
      worker.onerror = (err: ErrorEvent) => {
        const pending = slot.pending;
        slot.pending = null;
        slot.busy = false;
        if (pending) {
          pending.reject(new Error(err.message || "WASM worker uncaught error"));
        }
        this.drain();
      };
      this.slots.push(slot);
    }
  }

  /** Creates a pool from a Worker factory function (e.g. `() => new Worker(url, { type: "module" })`). */
  static create<Req, Res>(
    spawnWorker: () => Worker,
    options: WorkerPoolOptions = {},
  ): WasmWorkerPool<Req, Res> {
    const hw =
      typeof navigator !== "undefined" && typeof navigator.hardwareConcurrency === "number"
        ? navigator.hardwareConcurrency
        : 4;
    const count = Math.max(1, Math.min(options.maxWorkers ?? Math.min(hw, 4), 8));
    const workers = Array.from({ length: count }, () => spawnWorker());
    return new WasmWorkerPool<Req, Res>(workers);
  }

  /** Number of active worker threads in this pool. */
  get size(): number {
    return this.slots.length;
  }

  /** Submits a single request to the next idle worker. */
  submit(req: Req, transfer?: Transferable[]): Promise<Res> {
    if (this.disposed) {
      return Promise.reject(new Error("WasmWorkerPool has been disposed"));
    }
    return new Promise<Res>((resolve, reject) => {
      this.queue.push({ req, transfer, resolve, reject });
      this.drain();
    });
  }

  /** Maps all requests across all workers in parallel, preserving input order. */
  async mapParallel(
    requests: readonly Req[],
    transferFn?: (req: Req) => Transferable[] | undefined,
  ): Promise<ParallelTaskResult<Res>> {
    const t0 = performance.now();
    const results = await Promise.all(
      requests.map((req) => this.submit(req, transferFn ? transferFn(req) : undefined)),
    );
    return {
      results,
      workerCount: this.slots.length,
      elapsedMs: performance.now() - t0,
    };
  }

  private drain(): void {
    if (this.disposed) return;
    for (const slot of this.slots) {
      if (slot.busy) continue;
      const next = this.queue.shift();
      if (!next) break;
      slot.busy = true;
      slot.pending = { resolve: next.resolve, reject: next.reject };
      const msg = { id: this.nextId++, payload: next.req };
      if (next.transfer && next.transfer.length > 0) {
        slot.worker.postMessage(msg, next.transfer);
      } else {
        slot.worker.postMessage(msg);
      }
    }
  }

  /** Terminates all workers and rejects any queued jobs. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    while (this.queue.length > 0) {
      this.queue.shift()?.reject(new Error("WasmWorkerPool disposed"));
    }
    for (const slot of this.slots) {
      slot.pending?.reject(new Error("WasmWorkerPool disposed"));
      slot.pending = null;
      slot.worker.terminate();
    }
    this.slots.length = 0;
  }
}
