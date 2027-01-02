import { describe, expect, test } from "bun:test";
import {
  computeShardRanges,
  mergeImageTilesRgba,
  runTiledRgba,
  splitImageTilesRgba,
  type ImageTile,
  type TileProgress,
} from "../index";

/** Generates a deterministic non-repeating synthetic RGBA pattern so any seam or offset bug stands out immediately. */
function makeSyntheticRgba(width: number, height: number): Uint8Array {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = (y * width + x) * 4;
      rgba[p] = (x * 7 + y * 13 + 17) & 0xff;
      rgba[p + 1] = (x * 19 + y * 3 + 71) & 0xff;
      rgba[p + 2] = (x * 5 + y * 29 + 113) & 0xff;
      rgba[p + 3] = ((x + y) & 1) === 0 ? 255 : 180;
    }
  }
  return rgba;
}

/** Exact integer nearest-neighbor scale× upscaler for bit-exact split+scale+merge verification. */
function upscaleNearestRgba(
  rgba: Uint8Array,
  width: number,
  height: number,
  scale: number,
): Uint8Array {
  const outW = width * scale;
  const outH = height * scale;
  const out = new Uint8Array(outW * outH * 4);
  for (let oy = 0; oy < outH; oy++) {
    const sy = Math.floor(oy / scale);
    for (let ox = 0; ox < outW; ox++) {
      const sx = Math.floor(ox / scale);
      const sp = (sy * width + sx) * 4;
      const dp = (oy * outW + ox) * 4;
      out[dp] = rgba[sp]!;
      out[dp + 1] = rgba[sp + 1]!;
      out[dp + 2] = rgba[sp + 2]!;
      out[dp + 3] = rgba[sp + 3]!;
    }
  }
  return out;
}

/**
 * 3x3 box-filter-like 4x upscaler whose interior pixels depend on a 1-pixel neighborhood
 * (so border pixels differ from interior pixels — proving overlap padding eliminates seam error).
 */
function neighborhoodFilter4x(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const filtered = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dp = (y * width + x) * 4;
      for (let c = 0; c < 4; c++) {
        let sum = 0;
        let count = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= width) continue;
            sum += rgba[(ny * width + nx) * 4 + c]!;
            count += 1;
          }
        }
        filtered[dp + c] = Math.round(sum / count);
      }
    }
  }
  return upscaleNearestRgba(filtered, width, height, 4);
}

describe("tile-pool: COOP/COEP-free image tiling & shard ranges", () => {
  test("single-tile bypass returns 1 tile with zero padding and owned buffer", () => {
    const src = makeSyntheticRgba(48, 32);
    const tiles = splitImageTilesRgba(src, 48, 32, { tileSize: 64, overlap: 8 });

    expect(tiles.length).toBe(1);
    const tile = tiles[0]!;
    expect(tile.col).toBe(0);
    expect(tile.row).toBe(0);
    expect(tile.x0).toBe(0);
    expect(tile.y0).toBe(0);
    expect(tile.width).toBe(48);
    expect(tile.height).toBe(32);
    expect(tile.padLeft).toBe(0);
    expect(tile.padTop).toBe(0);
    expect(tile.padRight).toBe(0);
    expect(tile.padBottom).toBe(0);
    expect(tile.rgba).toEqual(src);
    expect(tile.rgba.buffer).not.toBe(src.buffer);

    // tileSize <= 0 also bypasses tiling even on larger frames
    const disabled = splitImageTilesRgba(src, 48, 32, { tileSize: 0, overlap: 8 });
    expect(disabled.length).toBe(1);
    expect(disabled[0]!.rgba).toEqual(src);

    // Single-tile 4x merge roundtrip
    const up = upscaleNearestRgba(tile.rgba, tile.width, tile.height, 4);
    const merged = mergeImageTilesRgba(
      [{ tile, rgba: up, width: 48 * 4, height: 32 * 4 }],
      48 * 4,
      32 * 4,
      4,
    );
    expect(merged).toEqual(up);
  });

  test("2x2 overlapping tile split + 4x scaled merge is bit-exact on synthetic pattern", () => {
    const w = 100;
    const h = 90;
    const src = makeSyntheticRgba(w, h);
    const tiles = splitImageTilesRgba(src, w, h, { tileSize: 64, overlap: 8 });

    expect(tiles.length).toBe(4);
    // Verify tile geometry for 2x2 grid
    expect(tiles.map((t) => [t.col, t.row, t.x0, t.y0, t.width, t.height])).toEqual([
      [0, 0, 0, 0, 72, 72],
      [1, 0, 64, 0, 44, 72],
      [0, 1, 0, 64, 72, 34],
      [1, 1, 64, 64, 44, 34],
    ]);
    expect(tiles.map((t) => [t.padLeft, t.padTop, t.padRight, t.padBottom])).toEqual([
      [0, 0, 8, 8],
      [8, 0, 0, 8],
      [0, 8, 8, 0],
      [8, 8, 0, 0],
    ]);

    const expected = upscaleNearestRgba(src, w, h, 4);
    const processed = tiles.map((tile) => ({
      tile,
      rgba: upscaleNearestRgba(tile.rgba, tile.width, tile.height, 4),
      width: tile.width * 4,
      height: tile.height * 4,
    }));
    const merged = mergeImageTilesRgba(processed, w * 4, h * 4, 4);
    expect(merged).toEqual(expected);

    // Order-independent merge check (reversed tile order must still produce bit-exact output)
    const mergedReversed = mergeImageTilesRgba([...processed].reverse(), w * 4, h * 4, 4);
    expect(mergedReversed).toEqual(expected);
  });

  test("3x2 overlapping tile split + 4x neighborhood filter matches full-frame bit-exactly (zero seams)", () => {
    const w = 135;
    const h = 75;
    const src = makeSyntheticRgba(w, h);
    const tiles = splitImageTilesRgba(src, w, h, { tileSize: 50, overlap: 6 });

    expect(tiles.length).toBe(6); // 3 cols (50, 50, 35) x 2 rows (50, 25)
    expect(tiles.map((t) => `${t.col},${t.row}`)).toEqual([
      "0,0",
      "1,0",
      "2,0",
      "0,1",
      "1,1",
      "2,1",
    ]);

    // Because overlap=6 >= 1-pixel filter radius, cropped interior of every tile must match
    // full-frame filtering with ZERO seam discrepancy!
    const fullFrame = neighborhoodFilter4x(src, w, h);
    const processed = tiles.map((tile) => ({
      tile,
      rgba: neighborhoodFilter4x(tile.rgba, tile.width, tile.height),
      width: tile.width * 4,
      height: tile.height * 4,
    }));
    const merged = mergeImageTilesRgba(processed, w * 4, h * 4, 4);
    expect(merged).toEqual(fullFrame);
  });

  test("computeShardRanges returns deterministic, contiguous, load-balanced ranges", () => {
    expect(computeShardRanges(0, 4)).toEqual([]);
    expect(computeShardRanges(10, 0)).toEqual([]);
    expect(computeShardRanges(8, 1)).toEqual([{ start: 0, end: 8 }]);
    expect(computeShardRanges(8, 4)).toEqual([
      { start: 0, end: 2 },
      { start: 2, end: 4 },
      { start: 4, end: 6 },
      { start: 6, end: 8 },
    ]);
    expect(computeShardRanges(10, 3)).toEqual([
      { start: 0, end: 4 },
      { start: 4, end: 7 },
      { start: 7, end: 10 },
    ]);
    expect(computeShardRanges(3, 8)).toEqual([
      { start: 0, end: 1 },
      { start: 1, end: 2 },
      { start: 2, end: 3 },
    ]);

    // Exhaustive invariant check across awkward sizes
    for (const total of [1, 7, 13, 64, 100]) {
      for (const shards of [1, 2, 3, 5, 7, 16]) {
        const ranges = computeShardRanges(total, shards);
        expect(ranges.length).toBe(Math.min(total, shards));
        let cursor = 0;
        let minLen = Number.POSITIVE_INFINITY;
        let maxLen = 0;
        for (const r of ranges) {
          expect(r.start).toBe(cursor);
          expect(r.end).toBeGreaterThan(r.start);
          const len = r.end - r.start;
          minLen = Math.min(minLen, len);
          maxLen = Math.max(maxLen, len);
          cursor = r.end;
        }
        expect(cursor).toBe(total);
        expect(maxLen - minLen).toBeLessThanOrEqual(1);
      }
    }
  });

  test("runTiledRgba executes concurrently, streams progress callbacks, and preserves metadata order", async () => {
    const w = 130;
    const h = 80;
    const src = makeSyntheticRgba(w, h);
    const expected = neighborhoodFilter4x(src, w, h);

    const progressEvents: TileProgress[] = [];
    const seenIndices: number[] = [];

    const result = await runTiledRgba<{ key: string }>(
      src,
      w,
      h,
      4,
      {
        tileSize: 50,
        overlap: 4,
        concurrency: 3,
        yieldBetweenTiles: true,
        onTileProgress: (p) => progressEvents.push(p),
      },
      async (tile: ImageTile, index: number, total: number) => {
        expect(total).toBe(6);
        seenIndices.push(index);
        // Simulate staggered async worker completion times
        await new Promise((r) => setTimeout(r, (5 - index) * 2));
        return {
          rgba: neighborhoodFilter4x(tile.rgba, tile.width, tile.height),
          meta: { key: `${tile.col}x${tile.row}` },
        };
      },
    );

    expect(result.width).toBe(w * 4);
    expect(result.height).toBe(h * 4);
    expect(result.tileCount).toBe(6);
    expect(result.elapsedMs).toBeGreaterThanOrEqual(0);
    expect(result.rgba).toEqual(expected);

    // Progress must count monotonically 1..6 even when tiles finish out of order
    expect(progressEvents.map((e) => e.completed)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(progressEvents.every((e) => e.total === 6)).toBe(true);

    // tileMeta must remain in deterministic tile order regardless of completion order
    expect(result.tileMeta).toEqual([
      { key: "0x0" },
      { key: "1x0" },
      { key: "2x0" },
      { key: "0x1" },
      { key: "1x1" },
      { key: "2x1" },
    ]);
    expect(seenIndices.length).toBe(6);
  });

  test("runTiledRgba accepts plain Uint8Array return from processTile and Uint8ClampedArray input", async () => {
    const w = 96;
    const h = 64;
    const src = new Uint8ClampedArray(makeSyntheticRgba(w, h));
    const expected = upscaleNearestRgba(new Uint8Array(src.buffer), w, h, 2);

    const result = await runTiledRgba(
      src,
      w,
      h,
      2,
      { tileSize: 48, overlap: 4, concurrency: 2 },
      (tile) => upscaleNearestRgba(tile.rgba, tile.width, tile.height, 2),
    );

    expect(result.tileCount).toBe(4);
    expect(result.width).toBe(w * 2);
    expect(result.height).toBe(h * 2);
    expect(result.rgba).toEqual(expected);
  });
});
