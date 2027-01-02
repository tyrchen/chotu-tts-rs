export type DepthColormap = "inferno" | "viridis" | "turbo" | "grayscale";

type RgbStop = readonly [number, number, number];

const INFERNO_STOPS: readonly RgbStop[] = [
  [0, 0, 4],
  [27, 12, 65],
  [74, 12, 107],
  [120, 28, 109],
  [165, 44, 96],
  [207, 68, 70],
  [237, 105, 37],
  [251, 155, 6],
  [247, 209, 61],
  [252, 255, 164],
];

const VIRIDIS_STOPS: readonly RgbStop[] = [
  [68, 1, 84],
  [72, 36, 117],
  [65, 68, 135],
  [53, 95, 141],
  [42, 120, 142],
  [33, 145, 140],
  [34, 168, 132],
  [68, 191, 112],
  [122, 209, 81],
  [189, 223, 38],
  [253, 231, 37],
];

const TURBO_STOPS: readonly RgbStop[] = [
  [48, 18, 59],
  [69, 91, 205],
  [62, 155, 254],
  [24, 214, 203],
  [70, 247, 132],
  [162, 252, 60],
  [225, 221, 55],
  [254, 165, 49],
  [240, 91, 18],
  [196, 37, 3],
  [122, 4, 3],
];

function sampleStops(t: number, stops: readonly RgbStop[]): [number, number, number] {
  const clamped = t <= 0 ? 0 : t >= 1 ? 1 : t;
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = stops[idx]!;
  const b = stops[idx + 1]!;
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

/** Samples an RGB triplet in `[0..255]` for normalized depth `t` in `[0, 1]`. */
export function sampleColormap(t: number, map: DepthColormap): [number, number, number] {
  const clamped = t <= 0 ? 0 : t >= 1 ? 1 : t;
  switch (map) {
    case "inferno":
      return sampleStops(clamped, INFERNO_STOPS);
    case "viridis":
      return sampleStops(clamped, VIRIDIS_STOPS);
    case "turbo":
      return sampleStops(clamped, TURBO_STOPS);
    case "grayscale": {
      const g = Math.round(clamped * 255);
      return [g, g, g];
    }
  }
}

/**
 * Min-max normalizes a relative inverse-depth buffer into an RGBA `Uint8ClampedArray`
 * using the requested perceptual colormap (`inferno`, `viridis`, `turbo`, `grayscale`).
 */
export function colorizeDepthToRgba(
  depth: Float32Array,
  map: DepthColormap = "inferno",
  out?: Uint8ClampedArray,
): Uint8ClampedArray {
  const n = depth.length;
  const rgba = out && out.length >= n * 4 ? out : new Uint8ClampedArray(n * 4);
  if (n === 0) return rgba;

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = depth[i]!;
    if (Number.isFinite(v)) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  const span = maxV > minV ? maxV - minV : 1;
  const invSpan = 1 / span;

  // Build 256-entry LUT so colorizing 518x518 takes < 1 ms
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = sampleColormap(i / 255, map);
    lut[i * 3] = r;
    lut[i * 3 + 1] = g;
    lut[i * 3 + 2] = b;
  }

  for (let i = 0; i < n; i++) {
    const v = depth[i]!;
    const norm = Number.isFinite(v) ? (v - minV) * invSpan : 0;
    const bin = norm <= 0 ? 0 : norm >= 1 ? 255 : Math.round(norm * 255);
    const p = i * 4;
    const l = bin * 3;
    rgba[p] = lut[l]!;
    rgba[p + 1] = lut[l + 1]!;
    rgba[p + 2] = lut[l + 2]!;
    rgba[p + 3] = 255;
  }
  return rgba;
}
