/**
 * Zero-dependency, COOP/COEP-free image-tiling and deterministic batch-sharding utilities
 * for multi-core WASM / WebWorker inference (works on static hosts such as GitHub Pages
 * without `SharedArrayBuffer`).
 */

import { mapWithConcurrency } from "./worker-pool";

/** Default core tile width/height in input pixels. */
export const DEFAULT_TILE_SIZE = 128;

/** Default overlap context margin around interior tile borders in input pixels. */
export const DEFAULT_TILE_OVERLAP = 8;

/** A single RGBA8 tile extracted from an input image with optional interior context padding. */
export interface ImageTile {
  /** Zero-based tile column index. */
  readonly col: number;
  /** Zero-based tile row index. */
  readonly row: number;
  /** Top-left X coordinate of the non-overlapping core region in input image pixels. */
  readonly x0: number;
  /** Top-left Y coordinate of the non-overlapping core region in input image pixels. */
  readonly y0: number;
  /** Total tile width in input pixels (`coreWidth + padLeft + padRight`). */
  readonly width: number;
  /** Total tile height in input pixels (`coreHeight + padTop + padBottom`). */
  readonly height: number;
  /** Overlap context pixels on the left side (`0` for the leftmost column). */
  readonly padLeft: number;
  /** Overlap context pixels on the top side (`0` for the top row). */
  readonly padTop: number;
  /** Overlap context pixels on the right side (`0` for the rightmost column). */
  readonly padRight: number;
  /** Overlap context pixels on the bottom side (`0` for the bottom row). */
  readonly padBottom: number;
  /** Owned contiguous RGBA8 buffer for the padded tile (`width * height * 4` bytes). */
  readonly rgba: Uint8Array;
}

/** Configuration for {@link splitImageTilesRgba}. */
export interface TileSplitOptions {
  /** Core tile width/height in input pixels (defaults to `128`; `<= 0` disables tiling). */
  tileSize?: number;
  /** Overlap context margin in input pixels around interior borders (defaults to `8`). */
  overlap?: number;
}

/** A processed tile ready to be stitched back into a full frame by {@link mergeImageTilesRgba}. */
export interface ProcessedImageTile {
  /** Source tile metadata produced by {@link splitImageTilesRgba}. */
  readonly tile: ImageTile;
  /** Processed RGBA8 pixels for the full (padded) tile (`width * height * 4` bytes). */
  readonly rgba: Uint8Array;
  /** Processed tile width in output pixels (typically `tile.width * scale`). */
  readonly width: number;
  /** Processed tile height in output pixels (typically `tile.height * scale`). */
  readonly height: number;
}

/** Deterministic half-open `[start, end)` shard range matching `tensa-cpu-kernels` partitioning. */
export interface ShardRange {
  readonly start: number;
  readonly end: number;
}

/** Incremental tile completion payload passed to {@link TiledRunOptions.onTileProgress}. */
export interface TileProgress {
  /** Number of tiles finished so far (`1..total`). */
  readonly completed: number;
  /** Total number of tiles for the image. */
  readonly total: number;
  /** Metadata of the tile that just completed. */
  readonly tile: ImageTile;
}

/** Options for {@link runTiledRgba}. */
export interface TiledRunOptions extends TileSplitOptions {
  /**
   * Maximum concurrent tiles in flight (defaults to `1` for main-thread WASM;
   * set to `pool.size` when backed by a {@link WasmWorkerPool}).
   */
  concurrency?: number;
  /**
   * Yield to the event loop between tiles when an image spans multiple tiles so browser UIs
   * remain responsive (defaults to `false`).
   */
  yieldBetweenTiles?: boolean;
  /** Optional callback invoked as each tile completes. */
  onTileProgress?: (progress: TileProgress) => void;
}

/** Return shape for {@link runTiledRgba} tile processors that attach extra metadata or dimensions. */
export interface TileProcessResult<T = undefined> {
  /** Processed RGBA8 pixel buffer for the tile. */
  readonly rgba: Uint8Array;
  /** Output tile width in pixels (defaults to `Math.round(tile.width * scale)`). */
  readonly width?: number;
  /** Output tile height in pixels (defaults to `Math.round(tile.height * scale)`). */
  readonly height?: number;
  /** Optional caller-defined per-tile metadata. */
  readonly meta?: T;
}

/** Merged result returned by {@link runTiledRgba}. */
export interface TiledRgbaResult<T = undefined> {
  /** Merged full-frame RGBA8 pixels (`width * height * 4` bytes). */
  readonly rgba: Uint8Array;
  /** Merged full-frame width in pixels (`Math.round(inputWidth * scale)`). */
  readonly width: number;
  /** Merged full-frame height in pixels (`Math.round(inputHeight * scale)`). */
  readonly height: number;
  /** Number of tiles processed. */
  readonly tileCount: number;
  /** Total wall-clock elapsed time (split + process + merge) in milliseconds. */
  readonly elapsedMs: number;
  /** Per-tile metadata in deterministic tile order `[0..tileCount - 1]`. */
  readonly tileMeta: Array<T | undefined>;
}

function asUint8View(rgba: Uint8Array | Uint8ClampedArray): Uint8Array {
  return rgba instanceof Uint8Array
    ? rgba
    : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
}

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof setTimeout === "function") {
      setTimeout(resolve, 0);
    } else {
      void Promise.resolve().then(resolve);
    }
  });
}

/**
 * Splits an RGBA8 image into overlapping tiles clamped cleanly to image bounds.
 *
 * When `tileSize <= 0` or the image already fits inside a single tile
 * (`width <= tileSize && height <= tileSize`), returns a single tile with zero padding.
 * Every returned tile owns its own tightly sized `Uint8Array` so its `ArrayBuffer` can be
 * transferred directly to a WebWorker without detaching the caller's source image.
 */
export function splitImageTilesRgba(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  options: TileSplitOptions = {},
): ImageTile[] {
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new RangeError(`Image dimensions must be positive integers (got ${width}x${height})`);
  }
  const expectedBytes = width * height * 4;
  if (rgba.length < expectedBytes) {
    throw new RangeError(
      `RGBA buffer length (${rgba.length}) is smaller than ${width}x${height}x4 (${expectedBytes})`,
    );
  }

  const tileSize = options.tileSize ?? DEFAULT_TILE_SIZE;
  const overlap = options.overlap ?? DEFAULT_TILE_OVERLAP;
  if (!Number.isInteger(tileSize)) {
    throw new RangeError(`tileSize must be an integer (got ${tileSize})`);
  }
  if (!Number.isInteger(overlap) || overlap < 0) {
    throw new RangeError(`overlap must be a non-negative integer (got ${overlap})`);
  }

  const src = asUint8View(rgba);

  // Fast single-tile bypass: zero padding, owned copy safe for Transferable postMessage.
  if (tileSize <= 0 || (width <= tileSize && height <= tileSize)) {
    const owned =
      src.length === expectedBytes ? src.slice() : src.subarray(0, expectedBytes).slice();
    return [
      {
        col: 0,
        row: 0,
        x0: 0,
        y0: 0,
        width,
        height,
        padLeft: 0,
        padTop: 0,
        padRight: 0,
        padBottom: 0,
        rgba: owned,
      },
    ];
  }

  const tiles: ImageTile[] = [];
  for (let row = 0, y0 = 0; y0 < height; row++, y0 += tileSize) {
    const y1 = Math.min(y0 + tileSize, height);
    const py0 = Math.max(0, y0 - overlap);
    const py1 = Math.min(height, y1 + overlap);
    const th = py1 - py0;
    const padTop = y0 - py0;
    const padBottom = py1 - y1;

    for (let col = 0, x0 = 0; x0 < width; col++, x0 += tileSize) {
      const x1 = Math.min(x0 + tileSize, width);
      const px0 = Math.max(0, x0 - overlap);
      const px1 = Math.min(width, x1 + overlap);
      const tw = px1 - px0;
      const padLeft = x0 - px0;
      const padRight = px1 - x1;

      const tileRgba = new Uint8Array(tw * th * 4);
      const rowBytes = tw * 4;
      for (let ly = 0; ly < th; ly++) {
        const srcOffset = ((py0 + ly) * width + px0) * 4;
        tileRgba.set(src.subarray(srcOffset, srcOffset + rowBytes), ly * rowBytes);
      }

      tiles.push({
        col,
        row,
        x0,
        y0,
        width: tw,
        height: th,
        padLeft,
        padTop,
        padRight,
        padBottom,
        rgba: tileRgba,
      });
    }
  }

  return tiles;
}

/**
 * Stitches processed RGBA8 tiles back into a single `[outWidth * outHeight * 4]` frame by
 * cropping each tile's scaled overlap margins (`padLeft * scale`, `padTop * scale`,
 * `padRight * scale`, `padBottom * scale`).
 *
 * Every output pixel comes from the interior of its owning tile where convolutions had full
 * overlap receptive-field context, avoiding border seam artifacts while preserving bit-exact
 * identity for spatial filters and upscalers.
 */
export function mergeImageTilesRgba(
  tiles: readonly ProcessedImageTile[],
  outWidth: number,
  outHeight: number,
  scale: number,
): Uint8Array {
  if (
    !Number.isInteger(outWidth) ||
    outWidth <= 0 ||
    !Number.isInteger(outHeight) ||
    outHeight <= 0
  ) {
    throw new RangeError(
      `Output dimensions must be positive integers (got ${outWidth}x${outHeight})`,
    );
  }
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new RangeError(`scale must be a positive finite number (got ${scale})`);
  }

  const outBytes = outWidth * outHeight * 4;

  // Single-tile zero-padding fast path.
  if (tiles.length === 1) {
    const only = tiles[0]!;
    const t = only.tile;
    if (
      t.x0 === 0 &&
      t.y0 === 0 &&
      t.padLeft === 0 &&
      t.padTop === 0 &&
      t.padRight === 0 &&
      t.padBottom === 0 &&
      only.width === outWidth &&
      only.height === outHeight
    ) {
      if (only.rgba.length < outBytes) {
        throw new RangeError(
          `Tile buffer length (${only.rgba.length}) is smaller than ${outBytes} bytes`,
        );
      }
      return only.rgba.length === outBytes
        ? only.rgba.slice()
        : only.rgba.subarray(0, outBytes).slice();
    }
  }

  const out = new Uint8Array(outBytes);

  for (const entry of tiles) {
    const { tile, rgba, width: tileOutW, height: tileOutH } = entry;
    const expectedTileBytes = tileOutW * tileOutH * 4;
    if (tileOutW <= 0 || tileOutH <= 0 || rgba.length < expectedTileBytes) {
      throw new RangeError(
        `Processed tile (${tile.col},${tile.row}) buffer (${rgba.length} bytes) does not match ${tileOutW}x${tileOutH} RGBA`,
      );
    }

    const cropLeft = Math.round(tile.padLeft * scale);
    const cropTop = Math.round(tile.padTop * scale);
    const cropRight = Math.round(tile.padRight * scale);
    const cropBottom = Math.round(tile.padBottom * scale);

    const coreOutW = tileOutW - cropLeft - cropRight;
    const coreOutH = tileOutH - cropTop - cropBottom;
    if (coreOutW <= 0 || coreOutH <= 0) {
      continue;
    }

    const dstX0 = Math.round(tile.x0 * scale);
    const dstY0 = Math.round(tile.y0 * scale);
    const copyW = Math.min(coreOutW, outWidth - dstX0);
    const copyH = Math.min(coreOutH, outHeight - dstY0);
    if (copyW <= 0 || copyH <= 0) {
      continue;
    }

    const rowBytes = copyW * 4;
    for (let ly = 0; ly < copyH; ly++) {
      const srcOffset = ((cropTop + ly) * tileOutW + cropLeft) * 4;
      const dstOffset = ((dstY0 + ly) * outWidth + dstX0) * 4;
      out.set(rgba.subarray(srcOffset, srcOffset + rowBytes), dstOffset);
    }
  }

  return out;
}

/**
 * Computes deterministic, load-balanced half-open `[start, end)` shard ranges for
 * `totalItems` partitioned across up to `numShards` workers/lanes.
 *
 * Matches `tensa-cpu-kernels` lock-free shard partitioning:
 * - Returns at most `min(totalItems, numShards)` strictly non-empty contiguous ranges.
 * - First `totalItems % shards` shards receive `floor(totalItems / shards) + 1` items;
 *   remaining shards receive `floor(totalItems / shards)` items.
 */
export function computeShardRanges(totalItems: number, numShards: number): ShardRange[] {
  if (!Number.isInteger(totalItems) || totalItems < 0) {
    throw new RangeError(`totalItems must be a non-negative integer (got ${totalItems})`);
  }
  if (!Number.isInteger(numShards) || numShards < 0) {
    throw new RangeError(`numShards must be a non-negative integer (got ${numShards})`);
  }
  if (totalItems === 0 || numShards === 0) {
    return [];
  }

  const shards = Math.min(numShards, totalItems);
  const base = Math.floor(totalItems / shards);
  const rem = totalItems % shards;
  const ranges: ShardRange[] = new Array(shards);
  let cursor = 0;
  for (let i = 0; i < shards; i++) {
    const len = base + (i < rem ? 1 : 0);
    const end = cursor + len;
    ranges[i] = { start: cursor, end };
    cursor = end;
  }
  return ranges;
}

/**
 * Splits an RGBA8 image into overlapping tiles, executes `processTile` across up to
 * `options.concurrency` lanes via {@link mapWithConcurrency} (compatible with
 * {@link WasmWorkerPool} or main-thread WASM), streams incremental `onTileProgress` updates,
 * and stitches the cropped outputs back into a full RGBA8 image.
 */
export async function runTiledRgba<T = undefined>(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  scale: number,
  options: TiledRunOptions | undefined,
  processTile: (
    tile: ImageTile,
    index: number,
    total: number,
  ) => Promise<Uint8Array | TileProcessResult<T>> | Uint8Array | TileProcessResult<T>,
): Promise<TiledRgbaResult<T>> {
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new RangeError(`scale must be a positive finite number (got ${scale})`);
  }

  const t0 = performance.now();
  const tiles = splitImageTilesRgba(rgba, width, height, options);
  const total = tiles.length;
  const concurrency = Math.max(1, Math.floor(options?.concurrency ?? 1));
  const shouldYield = Boolean(options?.yieldBetweenTiles) && total > 1;
  const onTileProgress = options?.onTileProgress;

  let completed = 0;
  const tileMeta: Array<T | undefined> = new Array(total);

  const processed = await mapWithConcurrency<ImageTile, ProcessedImageTile>(
    tiles,
    concurrency,
    async (tile, index) => {
      const raw = await processTile(tile, index, total);
      let tileOutRgba: Uint8Array;
      let tileOutW: number;
      let tileOutH: number;

      if (raw instanceof Uint8Array) {
        tileOutRgba = raw;
        tileOutW = Math.round(tile.width * scale);
        tileOutH = Math.round(tile.height * scale);
        tileMeta[index] = undefined;
      } else {
        tileOutRgba = raw.rgba;
        tileOutW = raw.width ?? Math.round(tile.width * scale);
        tileOutH = raw.height ?? Math.round(tile.height * scale);
        tileMeta[index] = raw.meta;
      }

      completed += 1;
      onTileProgress?.({ completed, total, tile });

      if (shouldYield && completed < total) {
        await yieldToEventLoop();
      }

      return {
        tile,
        rgba: tileOutRgba,
        width: tileOutW,
        height: tileOutH,
      };
    },
  );

  const outWidth = Math.round(width * scale);
  const outHeight = Math.round(height * scale);
  const merged = mergeImageTilesRgba(processed, outWidth, outHeight, scale);

  return {
    rgba: merged,
    width: outWidth,
    height: outHeight,
    tileCount: total,
    elapsedMs: performance.now() - t0,
    tileMeta,
  };
}
