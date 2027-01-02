import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { deflateSync } from "node:zlib";

const ROOT = import.meta.dir;
const DIST = resolve(ROOT, "dist");
const WASM_SRC = resolve(ROOT, "../web/wasm");

const REQUIRED_WASM_ASSETS = [
  "glossa_core.js",
  "glossa_core_bg.wasm",
  "glossa_core_relaxed_bg.wasm",
] as const;

function makeCrc32Table(): Uint32Array {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
}

const CRC_TABLE = makeCrc32Table();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    c = CRC_TABLE[(c ^ bytes[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const typeBytes = new TextEncoder().encode(type);
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length, false);
  out.set(typeBytes, 4);
  out.set(data, 8);
  const crcInput = out.subarray(4, 8 + data.length);
  view.setUint32(8 + data.length, crc32(crcInput), false);
  return out;
}

/** Generates a crisp rounded-square gradient PNG icon with a bilingual "G" emblem. */
function renderIconPng(size: number): Uint8Array {
  const raw = new Uint8Array(size * (1 + size * 4));
  const radius = size * 0.22;
  const cx = (size - 1) / 2;
  const cy = (size - 1) / 2;

  for (let y = 0; y < size; y += 1) {
    const rowOff = y * (1 + size * 4);
    raw[rowOff] = 0; // PNG filter type 0 (None)
    for (let x = 0; x < size; x += 1) {
      const px = rowOff + 1 + x * 4;
      // Signed distance to rounded square
      const dx = Math.abs(x - cx) - (size / 2 - radius);
      const dy = Math.abs(y - cy) - (size / 2 - radius);
      const dist = Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) - radius;
      const alpha = Math.max(0, Math.min(1, 0.5 - dist));
      if (alpha <= 0) {
        raw[px] = 0;
        raw[px + 1] = 0;
        raw[px + 2] = 0;
        raw[px + 3] = 0;
        continue;
      }

      // Indigo (#4f46e5) -> Sky (#0ea5e9) diagonal gradient
      const t = (x + y) / (2 * Math.max(1, size - 1));
      let r = Math.round(79 + (14 - 79) * t);
      let g = Math.round(70 + (165 - 70) * t);
      let b = Math.round(229 + (233 - 229) * t);

      // Minimal white bilingual glyph (two balanced strokes + G-bar accent)
      const nx = x / size;
      const ny = y / size;
      const inRing =
        Math.hypot(nx - 0.5, ny - 0.5) >= 0.2 &&
        Math.hypot(nx - 0.5, ny - 0.5) <= 0.33 &&
        !(nx > 0.54 && ny > 0.34 && ny < 0.5);
      const inBar = nx >= 0.49 && nx <= 0.81 && ny >= 0.47 && ny <= 0.58;
      const inStem = nx >= 0.69 && nx <= 0.81 && ny >= 0.47 && ny <= 0.72;
      if (inRing || inBar || inStem) {
        r = 255;
        g = 255;
        b = 255;
      }

      raw[px] = r;
      raw[px + 1] = g;
      raw[px + 2] = b;
      raw[px + 3] = Math.round(alpha * 255);
    }
  }

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, size, false);
  ihdrView.setUint32(4, size, false);
  ihdr[8] = 8; // 8-bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const compressed = new Uint8Array(deflateSync(raw, { level: 9 }));
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const chunks = [
    signature,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", compressed),
    pngChunk("IEND", new Uint8Array(0)),
  ];

  const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
  const png = new Uint8Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    png.set(c, off);
    off += c.length;
  }
  return png;
}

async function bundleEntry(
  entrypoint: string,
  format: "esm" | "iife",
  externalWasmGlue = false,
): Promise<void> {
  const result = await Bun.build({
    entrypoints: [resolve(ROOT, entrypoint)],
    outdir: DIST,
    target: "browser",
    format,
    minify: true,
    sourcemap: "none",
    plugins: externalWasmGlue
      ? [
          {
            name: "external-glossa-wasm-glue",
            setup(build) {
              build.onResolve({ filter: /^\.\/vendor\/glossa_core\.js$/ }, (args) => ({
                path: args.path,
                external: true,
              }));
            },
          },
        ]
      : [],
  });

  if (!result.success) {
    for (const log of result.logs) {
      console.error(log);
    }
    throw new Error(`Bun.build failed for ${entrypoint}`);
  }
}

function collectManifestPaths(manifest: Record<string, unknown>): string[] {
  const paths: string[] = [];
  const bg = manifest.background as { service_worker?: string } | undefined;
  if (bg?.service_worker) paths.push(bg.service_worker);

  const action = manifest.action as
    | { default_popup?: string; default_icon?: Record<string, string> | string }
    | undefined;
  if (action?.default_popup) paths.push(action.default_popup);
  if (typeof action?.default_icon === "string") {
    paths.push(action.default_icon);
  } else if (action?.default_icon && typeof action.default_icon === "object") {
    paths.push(...Object.values(action.default_icon));
  }

  const icons = manifest.icons as Record<string, string> | undefined;
  if (icons && typeof icons === "object") {
    paths.push(...Object.values(icons));
  }

  return Array.from(new Set(paths));
}

async function main(): Promise<void> {
  for (const asset of REQUIRED_WASM_ASSETS) {
    const p = join(WASM_SRC, asset);
    if (!existsSync(p)) {
      throw new Error(
        `Missing WASM asset ${p}. Run \`make build-glossa-wasm\` from the repository root first.`,
      );
    }
  }

  rmSync(DIST, { recursive: true, force: true });
  mkdirSync(join(DIST, "vendor"), { recursive: true });
  mkdirSync(join(DIST, "icons"), { recursive: true });

  // 1. Copy compiled pure-Rust Glossa WASM binaries and wasm-bindgen glue
  for (const asset of REQUIRED_WASM_ASSETS) {
    copyFileSync(join(WASM_SRC, asset), join(DIST, "vendor", asset));
  }

  // 2. Bundle TypeScript entrypoints
  await bundleEntry("src/background.ts", "esm");
  await bundleEntry("src/offscreen.ts", "esm");
  await bundleEntry("src/worker.ts", "esm", true);
  await bundleEntry("src/content.ts", "iife");
  await bundleEntry("src/popup.ts", "esm");

  // 3. Copy static HTML, CSS, and Manifest V3
  copyFileSync(resolve(ROOT, "manifest.json"), join(DIST, "manifest.json"));
  copyFileSync(resolve(ROOT, "src/offscreen.html"), join(DIST, "offscreen.html"));
  copyFileSync(resolve(ROOT, "src/popup.html"), join(DIST, "popup.html"));
  copyFileSync(resolve(ROOT, "src/popup.css"), join(DIST, "popup.css"));

  // 4. Generate extension toolbar & store PNG icons
  for (const size of [16, 32, 48, 128]) {
    const target = join(DIST, "icons", `icon${size}.png`);
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, renderIconPng(size));
  }

  // 5. Verify every file declared in dist/manifest.json and runtime entrypoints exists
  const manifest = JSON.parse(readFileSync(join(DIST, "manifest.json"), "utf8")) as Record<
    string,
    unknown
  >;
  const mustExist = [
    ...collectManifestPaths(manifest),
    "offscreen.html",
    "offscreen.js",
    "worker.js",
    "content.js",
    "popup.js",
    "popup.css",
    ...REQUIRED_WASM_ASSETS.map((a) => `vendor/${a}`),
  ];

  const missing: string[] = [];
  for (const rel of mustExist) {
    const abs = join(DIST, rel);
    if (!existsSync(abs) || statSync(abs).size === 0) {
      missing.push(rel);
    }
  }
  if (missing.length > 0) {
    throw new Error(`Build verification failed; missing dist files: ${missing.join(", ")}`);
  }

  console.log("Built Glossa Chrome Extension -> models/glossa/extension/dist");
  for (const rel of Array.from(new Set(["manifest.json", ...mustExist])).sort()) {
    const sz = statSync(join(DIST, rel)).size;
    const kb = (sz / 1024).toFixed(1).padStart(7);
    console.log(`  ${kb} KiB  ${rel}`);
  }
}

await main();
