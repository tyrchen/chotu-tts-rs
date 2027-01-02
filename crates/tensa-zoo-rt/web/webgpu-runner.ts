/**
 * Zero-dependency shared WebGPU Compute runner & lifecycle manager for `tensa-zoo` browser engines.
 *
 * Centralizes device acquisition, aligned GPU buffer allocation/upload, pipeline caching,
 * compute pass dispatch encoding, single-submit staging readback, and leak-free `.dispose()`
 * across vision and transformer WebGPU backends (MODNet, Real-ESRGAN, etc.).
 */

/** Minimal structural WebGPU buffer interface (avoids requiring `@webgpu/types`). */
export interface WebGpuBufferLike {
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

/** Minimal structural WebGPU compute pipeline interface. */
export interface WebGpuComputePipelineLike {
  getBindGroupLayout(index: number): unknown;
}

/** Minimal structural WebGPU compute pass encoder interface. */
export interface WebGpuComputePassEncoderLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

/** Minimal structural WebGPU command encoder interface. */
export interface WebGpuCommandEncoderLike {
  beginComputePass(): WebGpuComputePassEncoderLike;
  copyBufferToBuffer(
    src: WebGpuBufferLike,
    srcOffset: number,
    dst: WebGpuBufferLike,
    dstOffset: number,
    size: number,
  ): void;
  finish(): unknown;
}

/** Minimal structural WebGPU device interface (avoids requiring `@webgpu/types`). */
export interface WebGpuDeviceLike {
  createShaderModule(desc: { code: string; label?: string }): unknown;
  createComputePipeline(desc: {
    layout: "auto";
    compute: { module: unknown; entryPoint: string };
    label?: string;
  }): WebGpuComputePipelineLike;
  createBuffer(desc: { size: number; usage: number; label?: string }): WebGpuBufferLike;
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: WebGpuBufferLike } }>;
  }): unknown;
  createCommandEncoder(): WebGpuCommandEncoderLike;
  queue: {
    writeBuffer(buf: WebGpuBufferLike, offset: number, data: ArrayBufferView): void;
    submit(commands: unknown[]): void;
  };
  destroy(): void;
}

/** Options for WebGPU adapter acquisition. */
export interface WebGpuAdapterOptions {
  readonly powerPreference?: "low-power" | "high-performance";
}

/** Options controlling buffer usage flags, debug labels, and lifetime tracking. */
export interface WebGpuBufferOptions {
  /** Additional `GPUBufferUsage` bitmask flags to OR into the default usage. */
  readonly usage?: number;
  /** Optional debug label forwarded to `device.createBuffer`. */
  readonly label?: string;
  /**
   * Optional per-invocation temporary buffer array. When provided, the created buffer is pushed
   * here instead of being tracked permanently by the runner (unless `track: true` is also set).
   */
  readonly temps?: WebGpuBufferLike[];
  /**
   * Explicitly control whether the runner tracks this buffer for automatic destruction in
   * `dispose()`. Defaults to `true` when `temps` is omitted, and `false` when `temps` is passed.
   */
  readonly track?: boolean;
}

/** Standard WebGPU `GPUBufferUsage` bitmask flags. */
export const GPU_MAP_READ = 0x01;
export const GPU_COPY_SRC = 0x04;
export const GPU_COPY_DST = 0x08;
export const GPU_UNIFORM = 0x40;
export const GPU_STORAGE = 0x80;

export const GPU_BUFFER_USAGE = {
  MAP_READ: GPU_MAP_READ,
  COPY_SRC: GPU_COPY_SRC,
  COPY_DST: GPU_COPY_DST,
  UNIFORM: GPU_UNIFORM,
  STORAGE: GPU_STORAGE,
} as const;

/** Aligns a byte size up to a 4-byte multiple with a minimum of 16 bytes for WebGPU buffers. */
export function alignGpuBufferSize(byteSize: number): number {
  const n = Math.max(0, Math.ceil(byteSize));
  return Math.max(16, (n + 3) & ~3);
}

interface NavigatorGpuLike {
  gpu?: {
    requestAdapter(
      opts?: WebGpuAdapterOptions,
    ): Promise<{ requestDevice(): Promise<WebGpuDeviceLike> } | null>;
  };
}

/**
 * Acquires a WebGPU device from `navigator.gpu` with descriptive error messages when WebGPU,
 * an adapter, or device creation is unavailable.
 */
export async function acquireWebGpuDevice(
  options: WebGpuAdapterOptions = { powerPreference: "high-performance" },
): Promise<WebGpuDeviceLike> {
  const nav = typeof navigator !== "undefined" ? (navigator as unknown as NavigatorGpuLike) : undefined;
  if (!nav?.gpu || typeof nav.gpu.requestAdapter !== "function") {
    throw new Error("webgpu: navigator.gpu is unavailable in this environment");
  }
  const adapter = await nav.gpu.requestAdapter(options);
  if (!adapter) {
    throw new Error("webgpu: no compatible GPU adapter was returned by requestAdapter()");
  }
  try {
    return await adapter.requestDevice();
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(`webgpu: failed to acquire GPUDevice (${detail})`);
  }
}

/**
 * Reusable zero-dependency WebGPU compute execution context with tracked buffer cleanup,
 * WGSL compute pipeline caching, bind-group/dispatch helpers, and single-submit readback.
 */
export class WebGpuRunner {
  public readonly device: WebGpuDeviceLike;
  public readonly ownsDevice: boolean;
  private readonly trackedBuffers = new Set<WebGpuBufferLike>();
  private readonly pipelineCache = new Map<string, WebGpuComputePipelineLike>();
  private disposed = false;

  constructor(device: WebGpuDeviceLike, ownsDevice = false) {
    this.device = device;
    this.ownsDevice = ownsDevice;
  }

  /** Acquires a new WebGPU device and returns an owning `WebGpuRunner`. */
  static async create(options?: WebGpuAdapterOptions): Promise<WebGpuRunner> {
    const device = await acquireWebGpuDevice(options);
    return new WebGpuRunner(device, true);
  }

  /** Attempts to acquire a WebGPU device, returning `null` if WebGPU is unavailable. */
  static async tryCreate(options?: WebGpuAdapterOptions): Promise<WebGpuRunner | null> {
    try {
      return await WebGpuRunner.create(options);
    } catch {
      return null;
    }
  }

  /** Whether `dispose()` has already been called on this runner. */
  get isDisposed(): boolean {
    return this.disposed;
  }

  /** Number of persistent GPU buffers currently tracked for cleanup on `dispose()`. */
  get trackedBufferCount(): number {
    return this.trackedBuffers.size;
  }

  /** Number of compiled compute pipelines currently cached by this runner. */
  get cachedPipelineCount(): number {
    return this.pipelineCache.size;
  }

  private assertActive(): void {
    if (this.disposed) {
      throw new Error("webgpu: WebGpuRunner has been disposed");
    }
  }

  /** Registers an externally created buffer to be destroyed when `dispose()` is called. */
  trackBuffer<T extends WebGpuBufferLike>(buf: T): T {
    this.assertActive();
    this.trackedBuffers.add(buf);
    return buf;
  }

  private allocateBuffer(
    byteSize: number,
    usage: number,
    opts?: WebGpuBufferOptions,
  ): WebGpuBufferLike {
    this.assertActive();
    const desc: { size: number; usage: number; label?: string } = {
      size: alignGpuBufferSize(byteSize),
      usage,
    };
    if (opts?.label !== undefined) {
      desc.label = opts.label;
    }
    const buf = this.device.createBuffer(desc);
    if (opts?.temps) {
      opts.temps.push(buf);
      if (opts.track === true) {
        this.trackedBuffers.add(buf);
      }
    } else if (opts?.track !== false) {
      this.trackedBuffers.add(buf);
    }
    return buf;
  }

  /** Allocates a 4-byte-aligned GPU storage buffer (min 16 bytes). */
  createStorageBuffer(byteSize: number, opts?: WebGpuBufferOptions): WebGpuBufferLike {
    return this.allocateBuffer(byteSize, GPU_STORAGE | (opts?.usage ?? 0), opts);
  }

  /** Allocates a GPU storage buffer with `COPY_DST` and immediately uploads `data`. */
  uploadStorageBuffer(data: ArrayBufferView, opts?: WebGpuBufferOptions): WebGpuBufferLike {
    const buf = this.allocateBuffer(
      data.byteLength,
      GPU_STORAGE | GPU_COPY_DST | (opts?.usage ?? 0),
      opts,
    );
    this.device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  /** Allocates a GPU uniform buffer (`UNIFORM | COPY_DST`) and uploads `data`. */
  createUniformBuffer(data: ArrayBufferView, opts?: WebGpuBufferOptions): WebGpuBufferLike {
    const buf = this.allocateBuffer(
      data.byteLength,
      GPU_UNIFORM | GPU_COPY_DST | (opts?.usage ?? 0),
      opts,
    );
    this.device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  /** Allocates a CPU-mappable readback staging buffer (`COPY_DST | MAP_READ`). */
  createReadbackBuffer(byteSize: number, opts?: WebGpuBufferOptions): WebGpuBufferLike {
    return this.allocateBuffer(byteSize, GPU_COPY_DST | GPU_MAP_READ | (opts?.usage ?? 0), opts);
  }

  /** Uploads `data` into `buf` at `offset` bytes via `device.queue.writeBuffer`. */
  writeBuffer(buf: WebGpuBufferLike, data: ArrayBufferView, offset = 0): void {
    this.assertActive();
    this.device.queue.writeBuffer(buf, offset, data);
  }

  /**
   * Compiles (or returns a cached) compute pipeline for the given WGSL source and entry point.
   */
  createComputePipeline(
    wgsl: string,
    label?: string,
    entryPoint = "main",
  ): WebGpuComputePipelineLike {
    this.assertActive();
    const cacheKey = `${entryPoint}\0${wgsl}`;
    const cached = this.pipelineCache.get(cacheKey);
    if (cached) {
      return cached;
    }
    const moduleDesc: { code: string; label?: string } = { code: wgsl };
    const pipeDesc: {
      layout: "auto";
      compute: { module: unknown; entryPoint: string };
      label?: string;
    } = {
      layout: "auto",
      compute: { module: undefined, entryPoint },
    };
    if (label !== undefined) {
      moduleDesc.label = label;
      pipeDesc.label = label;
    }
    pipeDesc.compute.module = this.device.createShaderModule(moduleDesc);
    const pipeline = this.device.createComputePipeline(pipeDesc);
    this.pipelineCache.set(cacheKey, pipeline);
    return pipeline;
  }

  /** Creates a bind group for `pipeline` binding `buffers` sequentially starting at binding `0`. */
  createBindGroup(
    pipeline: WebGpuComputePipelineLike,
    buffers: ReadonlyArray<WebGpuBufferLike>,
    groupIndex = 0,
  ): unknown {
    this.assertActive();
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(groupIndex),
      entries: buffers.map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
  }

  /** Creates a fresh GPU command encoder. */
  createCommandEncoder(): WebGpuCommandEncoderLike {
    this.assertActive();
    return this.device.createCommandEncoder();
  }

  /** Encodes a single compute pass dispatch onto `encoder`. */
  encodeDispatch(
    encoder: WebGpuCommandEncoderLike,
    pipeline: WebGpuComputePipelineLike,
    bindGroup: unknown,
    wgX: number,
    wgY = 1,
    wgZ = 1,
  ): void {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(wgX, wgY, wgZ);
    pass.end();
  }

  /** Convenience helper that builds a sequential bind group and encodes a compute dispatch. */
  dispatch(
    encoder: WebGpuCommandEncoderLike,
    pipeline: WebGpuComputePipelineLike,
    buffers: ReadonlyArray<WebGpuBufferLike>,
    wgX: number,
    wgY = 1,
    wgZ = 1,
  ): void {
    const bindGroup = this.createBindGroup(pipeline, buffers);
    this.encodeDispatch(encoder, pipeline, bindGroup, wgX, wgY, wgZ);
  }

  /**
   * Copies `byteLen` bytes from `srcBuf` to `stagingBuf`, submits the finished command buffer
   * once, maps `stagingBuf`, copies the range into a detached `ArrayBuffer`, and unmaps.
   */
  async submitAndReadback(
    encoder: WebGpuCommandEncoderLike,
    srcBuf: WebGpuBufferLike,
    stagingBuf: WebGpuBufferLike,
    byteLen: number,
  ): Promise<ArrayBuffer> {
    this.assertActive();
    encoder.copyBufferToBuffer(srcBuf, 0, stagingBuf, 0, byteLen);
    this.device.queue.submit([encoder.finish()]);
    await stagingBuf.mapAsync(GPU_MAP_READ);
    try {
      return stagingBuf.getMappedRange().slice(0, byteLen);
    } finally {
      stagingBuf.unmap();
    }
  }

  /** Destroys all tracked buffers, clears cached pipelines, and destroys owned device (idempotent). */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buf of this.trackedBuffers) {
      buf.destroy();
    }
    this.trackedBuffers.clear();
    this.pipelineCache.clear();
    if (this.ownsDevice) {
      this.device.destroy();
    }
  }
}
