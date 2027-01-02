#!/usr/bin/env bun
/**
 * Real Headless Chrome WebGPU + WASM E2E Test Suite & WGSL Tint/Dawn Audit for `tensa-zoo`.
 *
 * Zero Python, zero Playwright/Puppeteer: drives Chrome directly via Bun's built-in `WebSocket`
 * + Chrome DevTools Protocol (CDP) and `Bun.serve`.
 *
 * Usage:
 *   bun studio/tests/browser-e2e.ts
 *   TENSA_ZOO_MODELS_DIR=/path/to/studio/public/models bun studio/tests/browser-e2e.ts
 */

import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";

const STUDIO_ROOT = resolve(import.meta.dir, "..");
const REPO_ROOT = resolve(STUDIO_ROOT, "..");
const STUDIO_DIST = join(STUDIO_ROOT, "dist");
const STUDIO_PUBLIC = join(STUDIO_ROOT, "public");
const RT_WEB_DIST = join(REPO_ROOT, "crates/tensa-zoo-rt/web/dist");
const MODELS_ROOT = join(REPO_ROOT, "models");

const REQUIRED_CHECKPOINTS = [
  "modnet_i8.mnet",
  "realesrgan_general_x4v3_i8.esr",
  "depth_anything_v2_small_q4.dpt",
  "tinyclip_vit8m_q4.tclip",
  "smollm2_135m_instruct_q4.sllm",
] as const;

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".mnet": "application/octet-stream",
  ".esr": "application/octet-stream",
  ".dpt": "application/octet-stream",
  ".tclip": "application/octet-stream",
  ".sllm": "application/octet-stream",
  ".bin": "application/octet-stream",
};

function hasAllCheckpoints(dir: string): boolean {
  return REQUIRED_CHECKPOINTS.every((f) => existsSync(join(dir, f)));
}

function resolveModelsDir(): string {
  const candidates: string[] = [];
  if (process.env.TENSA_ZOO_MODELS_DIR) {
    candidates.push(resolve(process.env.TENSA_ZOO_MODELS_DIR));
  }
  candidates.push(join(STUDIO_PUBLIC, "models"));

  // In a git worktree, fall back to the main checkout's studio/public/models automatically.
  try {
    const proc = Bun.spawnSync(["git", "rev-parse", "--git-common-dir"], {
      cwd: REPO_ROOT,
      stdout: "pipe",
      stderr: "pipe",
    });
    if (proc.exitCode === 0) {
      const commonDir = new TextDecoder().decode(proc.stdout).trim();
      if (commonDir) {
        const mainCheckout = resolve(REPO_ROOT, commonDir, "..");
        candidates.push(join(mainCheckout, "studio/public/models"));
      }
    }
  } catch {
    // Ignore if git is unavailable
  }

  for (const dir of candidates) {
    if (hasAllCheckpoints(dir)) {
      return dir;
    }
  }

  const missing = REQUIRED_CHECKPOINTS.join(", ");
  throw new Error(
    `Could not find required checkpoints (${missing}) in any candidate directory:\n` +
      candidates.map((c) => `  - ${c}`).join("\n") +
      `\nSet TENSA_ZOO_MODELS_DIR to a directory containing these files.`,
  );
}

function resolveChromeBinary(): string {
  const candidates = [
    process.env.CHROME_PATH,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter((p): p is string => Boolean(p));

  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  throw new Error(
    `Chrome binary not found. Set CHROME_PATH or install Google Chrome. Checked:\n` +
      candidates.map((c) => `  - ${c}`).join("\n"),
  );
}

function resolveSafe(root: string, rel: string): string | null {
  const full = resolve(root, rel);
  if (!full.startsWith(root + "/") && full !== root) return null;
  return full;
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency Chrome DevTools Protocol (CDP) Client (~110 lines)
// ---------------------------------------------------------------------------

interface CdpPending {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

type CdpEventListener = (params: Record<string, unknown>) => void;

class CdpClient {
  private readonly ws: WebSocket;
  private nextId = 1;
  private readonly pending = new Map<number, CdpPending>();
  private readonly listeners = new Map<string, Set<CdpEventListener>>();

  private constructor(ws: WebSocket) {
    this.ws = ws;
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data)) as {
        id?: number;
        result?: unknown;
        error?: { code?: number; message?: string };
        method?: string;
        params?: Record<string, unknown>;
      };
      if (msg.id !== undefined) {
        const entry = this.pending.get(msg.id);
        if (entry) {
          this.pending.delete(msg.id);
          if (msg.error) {
            entry.reject(new Error(`CDP error ${msg.error.code}: ${msg.error.message}`));
          } else {
            entry.resolve(msg.result);
          }
        }
      } else if (msg.method) {
        const set = this.listeners.get(msg.method);
        if (set) {
          for (const fn of set) fn(msg.params ?? {});
        }
      }
    });
    ws.addEventListener("close", () => {
      for (const [, p] of this.pending) {
        p.reject(new Error("CDP WebSocket closed unexpectedly"));
      }
      this.pending.clear();
    });
  }

  static async connect(wsUrl: string): Promise<CdpClient> {
    const ws = new WebSocket(wsUrl);
    await new Promise<void>((res, rej) => {
      ws.addEventListener("open", () => res(), { once: true });
      ws.addEventListener("error", () => rej(new Error(`Failed to connect CDP WS: ${wsUrl}`)), {
        once: true,
      });
    });
    return new CdpClient(ws);
  }

  send<T = Record<string, unknown>>(
    method: string,
    params?: Record<string, unknown>,
    timeoutMs = 120_000,
  ): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        if (this.pending.delete(id)) {
          rejectPromise(new Error(`CDP command timed out after ${timeoutMs}ms: ${method}`));
        }
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (v) => {
          clearTimeout(timer);
          resolvePromise(v as T);
        },
        reject: (e) => {
          clearTimeout(timer);
          rejectPromise(e);
        },
      });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  on(event: string, listener: CdpEventListener): () => void {
    let set = this.listeners.get(event);
    if (!set) {
      set = new Set();
      this.listeners.set(event, set);
    }
    set.add(listener);
    return () => set?.delete(listener);
  }

  async navigateAndWait(url: string, timeoutMs = 30_000): Promise<void> {
    const loadPromise = new Promise<void>((res, rej) => {
      const timer = setTimeout(() => {
        off();
        rej(new Error(`Timed out waiting for Page.loadEventFired on ${url}`));
      }, timeoutMs);
      const off = this.on("Page.loadEventFired", () => {
        clearTimeout(timer);
        off();
        res();
      });
    });
    await this.send("Page.navigate", { url });
    await loadPromise;
  }

  async evaluate<T>(expression: string, timeoutMs = 180_000): Promise<T> {
    const res = await this.send<{
      result?: { type?: string; value?: T; description?: string };
      exceptionDetails?: { text?: string; exception?: { description?: string } };
    }>(
      "Runtime.evaluate",
      {
        expression,
        awaitPromise: true,
        returnByValue: true,
      },
      timeoutMs,
    );
    if (res.exceptionDetails) {
      const detail =
        res.exceptionDetails.exception?.description ??
        res.exceptionDetails.text ??
        "Unknown browser evaluation exception";
      throw new Error(`Browser exception: ${detail}`);
    }
    return res.result?.value as T;
  }

  close(): void {
    this.ws.close();
  }
}

async function launchChrome(chromePath: string, userDataDir: string, initialUrl: string) {
  const args = [
    chromePath,
    "--headless=new",
    "--enable-unsafe-webgpu",
    "--use-angle=metal",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-extensions",
    "--disable-sync",
    "--mute-audio",
    "--window-size=1440,900",
    `--user-data-dir=${userDataDir}`,
    "--remote-debugging-port=0",
    initialUrl,
  ];
  const proc = Bun.spawn(args, { stdout: "pipe", stderr: "pipe" });

  // Wait for Chrome to print `DevTools listening on ws://127.0.0.1:<port>/devtools/browser/...`
  const reader = proc.stderr.getReader();
  const decoder = new TextDecoder();
  let stderrTail = "";
  let debugPort = 0;
  const deadline = Date.now() + 20_000;

  while (Date.now() < deadline) {
    const { value, done } = await reader.read();
    if (done) break;
    stderrTail += decoder.decode(value, { stream: true });
    const match = stderrTail.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//);
    if (match) {
      debugPort = Number(match[1]);
      break;
    }
  }
  // Keep draining stderr in background so Chrome never blocks on a full pipe.
  void (async () => {
    try {
      while (true) {
        const { done } = await reader.read();
        if (done) break;
      }
    } catch {
      // ignore stream teardown
    }
  })();

  if (!debugPort) {
    proc.kill();
    throw new Error(`Chrome failed to expose DevTools port. stderr:\n${stderrTail}`);
  }

  let pageWsUrl = "";
  const targetDeadline = Date.now() + 10_000;
  while (Date.now() < targetDeadline) {
    const listResp = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
    const targets = (await listResp.json()) as Array<{
      type?: string;
      webSocketDebuggerUrl?: string;
    }>;
    const page = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
    if (page?.webSocketDebuggerUrl) {
      pageWsUrl = page.webSocketDebuggerUrl;
      break;
    }
    await Bun.sleep(50);
  }
  if (!pageWsUrl) {
    proc.kill();
    throw new Error(`No inspectable Chrome page target found on port ${debugPort}`);
  }

  return { proc, pageWsUrl };
}

// ---------------------------------------------------------------------------
// In-Browser Test Harness Page (served by Bun.serve at /__e2e__/harness.html)
// ---------------------------------------------------------------------------

const HARNESS_HTML = /* html */ `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>tensa-zoo Real Chrome WebGPU + WASM E2E Harness</title>
</head>
<body>
<pre id="log">initializing...</pre>
<script type="module">
import * as rt from "/__rt__/index.js";
import { ModnetMatter } from "/__models__/modnet/dist/index.js";
import { RealEsrganUpscaler } from "/__models__/realesrgan/dist/index.js";
import { DepthAnythingEstimator } from "/__models__/depth-anything/dist/index.js";
import { TinyClip } from "/__models__/tinyclip/dist/index.js";
import { SmolLm2 } from "/__models__/smollm2/dist/index.js";

function logLine(msg) {
  console.log("[e2e]", msg);
  const el = document.getElementById("log");
  if (el) el.textContent += "\\n" + msg;
}

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function compareFloatArrays(actual, expected) {
  if (actual.length !== expected.length) {
    throw new Error("length mismatch: " + actual.length + " vs " + expected.length);
  }
  let maxAbsErr = 0;
  let sumAbsErr = 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  let sumA = 0;
  let sumB = 0;
  let nonFinite = 0;
  const n = actual.length;
  for (let i = 0; i < n; i++) {
    const a = actual[i];
    const b = expected[i];
    if (!Number.isFinite(a) || !Number.isFinite(b)) nonFinite++;
    const err = Math.abs(a - b);
    if (err > maxAbsErr) maxAbsErr = err;
    sumAbsErr += err;
    dot += a * b;
    normA += a * a;
    normB += b * b;
    sumA += a;
    sumB += b;
  }
  const meanA = sumA / n;
  const meanB = sumB / n;
  let cov = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i++) {
    const da = actual[i] - meanA;
    const db = expected[i] - meanB;
    cov += da * db;
    varA += da * da;
    varB += db * db;
  }
  const cosine = normA > 0 && normB > 0 ? dot / (Math.sqrt(normA) * Math.sqrt(normB)) : 0;
  const pearson = varA > 0 && varB > 0 ? cov / (Math.sqrt(varA) * Math.sqrt(varB)) : 0;
  return {
    n,
    nonFinite,
    maxAbsErr,
    mae: sumAbsErr / n,
    cosine,
    pearson,
  };
}

function minMaxNormalize(arr) {
  let mn = Infinity;
  let mx = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] < mn) mn = arr[i];
    if (arr[i] > mx) mx = arr[i];
  }
  const span = mx - mn;
  const out = new Float32Array(arr.length);
  if (span > 1e-12) {
    for (let i = 0; i < arr.length; i++) {
      out[i] = (arr[i] - mn) / span;
    }
  }
  return { out, min: mn, max: mx };
}

function makeSyntheticPortraitRgba(w, h) {
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const ny = y / h;
    for (let x = 0; x < w; x++) {
      const nx = x / w;
      // Soft studio blue-gray background gradient
      let r = 36 + Math.round(40 * nx);
      let g = 62 + Math.round(55 * (1 - ny));
      let b = 110 + Math.round(70 * ny);

      // Shoulders ellipse
      const sx = (nx - 0.5) / 0.34;
      const sy = (ny - 0.92) / 0.28;
      if (sx * sx + sy * sy < 1.0) {
        r = 28;
        g = 34;
        b = 46;
      }

      // Neck
      if (Math.abs(nx - 0.5) < 0.08 && ny > 0.54 && ny < 0.72) {
        r = 206;
        g = 158;
        b = 128;
      }

      // Head oval (skin tone with subtle lighting)
      const hx = (nx - 0.5) / 0.16;
      const hy = (ny - 0.38) / 0.21;
      const hd2 = hx * hx + hy * hy;
      if (hd2 < 1.0) {
        const shade = 1.0 - 0.22 * hd2;
        r = Math.round(224 * shade);
        g = Math.round(176 * shade);
        b = Math.round(145 * shade);
        // Hair cap
        if (ny < 0.28 + 0.04 * Math.sin(nx * 20)) {
          r = 32;
          g = 24;
          b = 20;
        }
        // Eyes
        const le = Math.hypot((nx - 0.44) * 1.4, ny - 0.36);
        const re = Math.hypot((nx - 0.56) * 1.4, ny - 0.36);
        if (le < 0.022 || re < 0.022) {
          r = 25;
          g = 22;
          b = 22;
        }
      }

      const idx = (y * w + x) * 4;
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

function makeSyntheticTextureRgba(w, h) {
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const checker = (((x >> 3) + (y >> 3)) & 1) ? 42 : 0;
      const wave = Math.round(35 * Math.sin(x * 0.35) * Math.cos(y * 0.25));
      const diag = Math.abs(x - y) < 3 ? 80 : 0;
      const r = Math.max(0, Math.min(255, Math.round((x * 220) / w) + checker + diag));
      const g = Math.max(0, Math.min(255, Math.round((y * 220) / h) + wave + 20));
      const b = Math.max(0, Math.min(255, 180 - Math.round(((x + y) * 110) / (w + h)) + checker));
      // Varying alpha so bilinear alpha preservation is verified too
      const a = Math.max(32, Math.min(255, Math.round(64 + (191 * (x + y)) / (w + h))));
      const idx = (y * w + x) * 4;
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = a;
    }
  }
  return rgba;
}

function makeSyntheticDepthSceneRgba(w, h) {
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const ny = y / h;
    for (let x = 0; x < w; x++) {
      const nx = x / w;
      // Sky above horizon (y < 0.45), textured perspective floor below
      let r, g, b;
      if (ny < 0.45) {
        const t = ny / 0.45;
        r = Math.round(100 + 80 * t);
        g = Math.round(150 + 70 * t);
        b = Math.round(230 + 20 * t);
      } else {
        const t = (ny - 0.45) / 0.55;
        const stripe = Math.sin((nx - 0.5) * 30 / (t + 0.15)) > 0 ? 22 : -18;
        r = Math.max(0, Math.min(255, Math.round(125 + 60 * t + stripe)));
        g = Math.max(0, Math.min(255, Math.round(115 + 50 * t + stripe)));
        b = Math.max(0, Math.min(255, Math.round(95 + 40 * t + stripe)));
      }
      // Large foreground pillar on the left (close)
      if (nx > 0.15 && nx < 0.36 && ny > 0.22 && ny < 0.92) {
        const shade = 0.7 + 0.3 * Math.cos(((nx - 0.255) / 0.105) * Math.PI * 0.5);
        r = Math.round(195 * shade);
        g = Math.round(78 * shade);
        b = Math.round(64 * shade);
      }
      // Midground sphere on the right
      const dx = (nx - 0.72) / 0.14;
      const dy = (ny - 0.52) / 0.14;
      const d2 = dx * dx + dy * dy;
      if (d2 < 1.0) {
        const shade = 0.45 + 0.55 * Math.sqrt(1 - d2);
        r = Math.round(70 * shade);
        g = Math.round(180 * shade);
        b = Math.round(115 * shade);
      }
      const idx = (y * w + x) * 4;
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

async function withErrorScopes(device, fn) {
  device.pushErrorScope("validation");
  device.pushErrorScope("internal");
  device.pushErrorScope("out-of-memory");
  let result;
  let thrown = null;
  try {
    result = await fn();
  } catch (err) {
    thrown = err;
  }
  const oomErr = await device.popErrorScope();
  const intErr = await device.popErrorScope();
  const valErr = await device.popErrorScope();
  const errors = [];
  if (valErr) errors.push("validation: " + valErr.message);
  if (intErr) errors.push("internal: " + intErr.message);
  if (oomErr) errors.push("out-of-memory: " + oomErr.message);
  if (thrown) {
    throw new Error(
      (thrown instanceof Error ? thrown.message : String(thrown)) +
        (errors.length ? " | GPU errors: " + errors.join("; ") : ""),
    );
  }
  return { result, errors };
}

window.__runAllE2E = async () => {
  const report = {
    adapter: null,
    wgslAudit: null,
    kernelParity: null,
    models: {},
  };

  // =========================================================================
  // Suite 1: Live WebGPU Adapter & WGSL Compilation Audit
  // =========================================================================
  if (!navigator.gpu) {
    throw new Error("navigator.gpu is unavailable in Chrome");
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("navigator.gpu.requestAdapter() returned null");
  }
  const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
  report.adapter = {
    vendor: info.vendor || "",
    architecture: info.architecture || "",
    device: info.device || "",
    description: info.description || "",
  };
  logLine("Adapter: " + JSON.stringify(report.adapter));

  const device = await adapter.requestDevice();
  const uncaptured = [];
  device.addEventListener("uncapturederror", (ev) => {
    uncaptured.push(ev.error ? ev.error.message : String(ev));
  });

  const shaderGroups = [
    ["ALL_WGSL_SHADERS", rt.ALL_WGSL_SHADERS],
    ["REALESRGAN_WGSL_SHADERS", rt.REALESRGAN_WGSL_SHADERS],
    ["WEBGPU_Q4_WGSL_SHADERS", rt.WEBGPU_Q4_WGSL_SHADERS],
    ["WEBGPU_VIT_WGSL_SHADERS", rt.WEBGPU_VIT_WGSL_SHADERS],
    ["WEBGPU_SMOLLM2_WGSL_SHADERS", rt.WEBGPU_SMOLLM2_WGSL_SHADERS],
    ["WEBGPU_TINYCLIP_WGSL_SHADERS", rt.WEBGPU_TINYCLIP_WGSL_SHADERS],
  ];

  const shaderResults = [];
  let totalErrors = 0;
  for (const [groupName, group] of shaderGroups) {
    for (const [name, code] of Object.entries(group)) {
      const label = groupName + "." + name;
      const { result: messages, errors: scopeErrors } = await withErrorScopes(device, async () => {
        const mod = device.createShaderModule({ code, label });
        const compInfo = await mod.getCompilationInfo();
        const msgs = compInfo.messages.map((m) => ({
          type: m.type,
          lineNum: m.lineNum,
          linePos: m.linePos,
          message: m.message,
        }));
        const hasCompErr = msgs.some((m) => m.type === "error");
        if (!hasCompErr) {
          await device.createComputePipelineAsync({
            layout: "auto",
            compute: { module: mod, entryPoint: "main" },
            label,
          });
        }
        return msgs;
      });
      const compErrors = messages.filter((m) => m.type === "error");
      const warnings = messages.filter((m) => m.type === "warning");
      totalErrors += compErrors.length + scopeErrors.length;
      shaderResults.push({
        label,
        ok: compErrors.length === 0 && scopeErrors.length === 0,
        errors: [...compErrors.map((e) => "L" + e.lineNum + ":" + e.linePos + " " + e.message), ...scopeErrors],
        warnings: warnings.map((w) => "L" + w.lineNum + ":" + w.linePos + " " + w.message),
      });
    }
  }
  report.wgslAudit = {
    totalShaders: shaderResults.length,
    passed: shaderResults.filter((s) => s.ok).length,
    failed: shaderResults.filter((s) => !s.ok),
    totalErrors,
    warningsCount: shaderResults.reduce((acc, s) => acc + s.warnings.length, 0),
  };
  logLine(
    "WGSL Audit: " + report.wgslAudit.passed + "/" + report.wgslAudit.totalShaders + " compiled cleanly",
  );
  if (totalErrors > 0) {
    device.destroy();
    return report;
  }

  // =========================================================================
  // Suite 2: Live GPU Kernel Numerical Parity (Q4 GEMV/GEMM & Q8 GEMM)
  // =========================================================================
  const rand = lcg(20270102);
  const randF32 = (n, scale = 1.0) => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = (rand() * 2 - 1) * scale;
    return out;
  };

  const kernelCases = [];

  // 2a. WebGpuQ4Linear GEMV (m=1, aligned cols=192, with bias)
  {
    const rows = 96, cols = 192, groupSize = 64;
    const wF32 = randF32(rows * cols, 0.7);
    const bias = randF32(rows, 0.25);
    const x = randF32(cols, 1.0);
    const q4 = rt.quantizeGroupQ4(wF32, rows, cols, groupSize);
    const { words, wordsPerRow } = rt.unpackQ4Group64ToU32Words(q4.packed, rows, cols);
    const scalesF32 = rt.decodeF16ScalesToF32(q4.scaleBytes);
    const ref = rt.evalQ4Group64Reference(x, 1, rows, cols, words, wordsPerRow, scalesF32, groupSize, bias);

    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const layer = new rt.WebGpuQ4Linear(device, {
        rows, cols, packed: q4.packed, scales: q4.scaleBytes, groupSize, bias,
      });
      try {
        return await layer.forward(x, 1);
      } finally {
        layer.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "Q4_GEMV_96x192_bias", ...stats, gpuErrors: errors });
  }

  // 2b. WebGpuQ4Linear GEMV (m=1, unaligned tail cols=70, no bias)
  {
    const rows = 48, cols = 70, groupSize = 64;
    const wF32 = randF32(rows * cols, 0.8);
    const x = randF32(cols, 1.0);
    const q4 = rt.quantizeGroupQ4(wF32, rows, cols, groupSize);
    const { words, wordsPerRow } = rt.unpackQ4Group64ToU32Words(q4.packed, rows, cols);
    const scalesF32 = rt.decodeF16ScalesToF32(q4.scaleBytes);
    const ref = rt.evalQ4Group64Reference(x, 1, rows, cols, words, wordsPerRow, scalesF32, groupSize, null);

    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const layer = new rt.WebGpuQ4Linear(device, {
        rows, cols, packed: q4.packed, scales: q4.scaleBytes, groupSize, bias: null,
      });
      try {
        return await layer.forward(x, 1);
      } finally {
        layer.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "Q4_GEMV_48x70_tail", ...stats, gpuErrors: errors });
  }

  // 2c. WebGpuQ4Linear GEMM (m=17, cols=192, with bias)
  {
    const m = 17, rows = 96, cols = 192, groupSize = 64;
    const wF32 = randF32(rows * cols, 0.7);
    const bias = randF32(rows, 0.25);
    const x = randF32(m * cols, 1.0);
    const q4 = rt.quantizeGroupQ4(wF32, rows, cols, groupSize);
    const { words, wordsPerRow } = rt.unpackQ4Group64ToU32Words(q4.packed, rows, cols);
    const scalesF32 = rt.decodeF16ScalesToF32(q4.scaleBytes);
    const ref = rt.evalQ4Group64Reference(x, m, rows, cols, words, wordsPerRow, scalesF32, groupSize, bias);

    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const layer = new rt.WebGpuQ4Linear(device, {
        rows, cols, packed: q4.packed, scales: q4.scaleBytes, groupSize, bias,
      });
      try {
        return await layer.forward(x, m);
      } finally {
        layer.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "Q4_GEMM_17x96x192_bias", ...stats, gpuErrors: errors });
  }

  // 2d. WebGpuQ4Linear GEMM (m=9, unaligned tail cols=70, with bias)
  {
    const m = 9, rows = 53, cols = 70, groupSize = 64;
    const wF32 = randF32(rows * cols, 0.7);
    const bias = randF32(rows, 0.2);
    const x = randF32(m * cols, 1.0);
    const q4 = rt.quantizeGroupQ4(wF32, rows, cols, groupSize);
    const { words, wordsPerRow } = rt.unpackQ4Group64ToU32Words(q4.packed, rows, cols);
    const scalesF32 = rt.decodeF16ScalesToF32(q4.scaleBytes);
    const ref = rt.evalQ4Group64Reference(x, m, rows, cols, words, wordsPerRow, scalesF32, groupSize, bias);

    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const layer = new rt.WebGpuQ4Linear(device, {
        rows, cols, packed: q4.packed, scales: q4.scaleBytes, groupSize, bias,
      });
      try {
        return await layer.forward(x, m);
      } finally {
        layer.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "Q4_GEMM_9x53x70_tail", ...stats, gpuErrors: errors });
  }

  // 2e. WebGpuLinearKernel.fromQ8 GEMM (m=13, unaligned tail cols=130, with bias)
  {
    const m = 13, rows = 64, cols = 130;
    const wF32 = randF32(rows * cols, 0.75);
    const bias = randF32(rows, 0.3);
    const x = randF32(m * cols, 1.0);
    const q8 = rt.quantizePerChannelI8(wF32, rows, cols, "f16");
    const { words, wordsPerRow } = rt.packI8ToU32Words(q8.data, rows, cols);
    const scalesF32 = rt.decodeF16ScalesToF32(q8.scaleBytes);
    const ref = rt.evalQ8PerChannelReference(x, m, rows, cols, words, wordsPerRow, scalesF32, bias);

    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const layer = rt.WebGpuLinearKernel.fromQ8(device, {
        rows, cols, data: q8.data, scales: q8.scaleBytes, bias,
      });
      try {
        return await layer.forward(x, m);
      } finally {
        layer.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "Q8_GEMM_13x64x130_tail_bias", ...stats, gpuErrors: errors });
  }

  // 2f. WGSL_RMSNORM_F32 (rows=8, dim=384)
  {
    const rows = 8, dim = 384, eps = 1e-6;
    const inp = randF32(rows * dim, 1.2);
    const weight = randF32(dim, 0.9);
    const ref = new Float32Array(rows * dim);
    for (let r = 0; r < rows; r++) {
      let sq = 0;
      for (let i = 0; i < dim; i++) sq += inp[r * dim + i] * inp[r * dim + i];
      const invRms = 1 / Math.sqrt(sq / dim + eps);
      for (let i = 0; i < dim; i++) ref[r * dim + i] = inp[r * dim + i] * invRms * weight[i];
    }
    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const runner = new rt.WebGpuRunner(device, false);
      try {
        const pipe = runner.createComputePipeline(rt.WGSL_RMSNORM_F32, "e2e-rmsnorm");
        const uAb = new ArrayBuffer(16);
        const dv = new DataView(uAb);
        dv.setUint32(0, rows, true);
        dv.setUint32(4, dim, true);
        dv.setFloat32(8, eps, true);
        dv.setUint32(12, 0, true);
        const uBuf = runner.createUniformBuffer(new Uint32Array(uAb));
        const inBuf = runner.uploadStorageBuffer(inp);
        const wBuf = runner.uploadStorageBuffer(weight);
        const outBuf = runner.createStorageBuffer(rows * dim * 4, { usage: rt.GPU_COPY_SRC });
        const rbBuf = runner.createReadbackBuffer(rows * dim * 4);
        const enc = runner.createCommandEncoder();
        runner.dispatch(enc, pipe, [uBuf, inBuf, wBuf, outBuf], rows, 1, 1);
        const raw = await runner.submitAndReadback(enc, outBuf, rbBuf, rows * dim * 4);
        return new Float32Array(raw);
      } finally {
        runner.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "RMSNORM_8x384", ...stats, gpuErrors: errors });
  }

  // 2g. WGSL_SWIGLU_F32 (len=1024)
  {
    const len = 1024;
    const gate = randF32(len, 3.0);
    const up = randF32(len, 1.5);
    const ref = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      const g = gate[i];
      ref[i] = (g / (1 + Math.exp(-Math.max(-80, Math.min(80, g))))) * up[i];
    }
    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const runner = new rt.WebGpuRunner(device, false);
      try {
        const pipe = runner.createComputePipeline(rt.WGSL_SWIGLU_F32, "e2e-swiglu");
        const uBuf = runner.createUniformBuffer(new Uint32Array([len, 0, 0, 0]));
        const gBuf = runner.uploadStorageBuffer(gate);
        const upBuf = runner.uploadStorageBuffer(up);
        const outBuf = runner.createStorageBuffer(len * 4, { usage: rt.GPU_COPY_SRC });
        const rbBuf = runner.createReadbackBuffer(len * 4);
        const enc = runner.createCommandEncoder();
        runner.dispatch(enc, pipe, [uBuf, gBuf, upBuf, outBuf], Math.ceil(len / 256), 1, 1);
        const raw = await runner.submitAndReadback(enc, outBuf, rbBuf, len * 4);
        return new Float32Array(raw);
      } finally {
        runner.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "SWIGLU_1024", ...stats, gpuErrors: errors });
  }

  // 2h. WGSL_MHA_SDPA_F32 causal GQA mode (qLen=6, kvLen=10, numHeads=6, numKvHeads=2, headDim=64, offset=4)
  {
    const qLen = 6, kvLen = 10, numHeads = 6, numKvHeads = 2, headDim = 64, offset = 4;
    const scale = 1 / Math.sqrt(headDim);
    const q = randF32(qLen * numHeads * headDim, 0.8);
    const k = randF32(kvLen * numKvHeads * headDim, 0.8);
    const v = randF32(kvLen * numKvHeads * headDim, 0.8);
    const ref = new Float32Array(qLen * numHeads * headDim);
    for (let qp = 0; qp < qLen; qp++) {
      const maxKv = Math.min(kvLen, qp + offset + 1);
      for (let h = 0; h < numHeads; h++) {
        const kvh = Math.floor((h * numKvHeads) / numHeads);
        const qBase = qp * numHeads * headDim + h * headDim;
        const scores = new Float32Array(maxKv);
        let maxS = -Infinity;
        for (let kp = 0; kp < maxKv; kp++) {
          const kvBase = kp * numKvHeads * headDim + kvh * headDim;
          let dot = 0;
          for (let d = 0; d < headDim; d++) dot += q[qBase + d] * k[kvBase + d];
          scores[kp] = dot * scale;
          if (scores[kp] > maxS) maxS = scores[kp];
        }
        let sumW = 0;
        for (let kp = 0; kp < maxKv; kp++) {
          scores[kp] = Math.exp(scores[kp] - maxS);
          sumW += scores[kp];
        }
        for (let d = 0; d < headDim; d++) {
          let acc = 0;
          for (let kp = 0; kp < maxKv; kp++) {
            const kvBase = kp * numKvHeads * headDim + kvh * headDim;
            acc += (scores[kp] / sumW) * v[kvBase + d];
          }
          ref[qBase + d] = acc;
        }
      }
    }
    const { result: gpuOut, errors } = await withErrorScopes(device, async () => {
      const runner = new rt.WebGpuRunner(device, false);
      try {
        const pipe = runner.createComputePipeline(rt.WGSL_MHA_SDPA_F32, "e2e-gqa-sdpa");
        const uAb = new ArrayBuffer(32);
        const dv = new DataView(uAb);
        dv.setUint32(0, qLen, true);
        dv.setUint32(4, kvLen, true);
        dv.setUint32(8, numHeads, true);
        dv.setUint32(12, numKvHeads, true);
        dv.setUint32(16, headDim, true);
        dv.setUint32(20, 1, true); // causal=1
        dv.setUint32(24, offset, true);
        dv.setFloat32(28, scale, true);
        const uBuf = runner.createUniformBuffer(new Uint32Array(uAb));
        const qBuf = runner.uploadStorageBuffer(q);
        const kBuf = runner.uploadStorageBuffer(k);
        const vBuf = runner.uploadStorageBuffer(v);
        const outBytes = qLen * numHeads * headDim * 4;
        const outBuf = runner.createStorageBuffer(outBytes, { usage: rt.GPU_COPY_SRC });
        const rbBuf = runner.createReadbackBuffer(outBytes);
        const enc = runner.createCommandEncoder();
        runner.dispatch(enc, pipe, [uBuf, qBuf, kBuf, vBuf, outBuf], qLen, numHeads, 1);
        const raw = await runner.submitAndReadback(enc, outBuf, rbBuf, outBytes);
        return new Float32Array(raw);
      } finally {
        runner.dispose();
      }
    });
    const stats = compareFloatArrays(gpuOut, ref);
    kernelCases.push({ name: "GQA_SDPA_causal_6x10_hd64", ...stats, gpuErrors: errors });
  }

  report.kernelParity = kernelCases;
  logLine("Kernel parity complete: " + kernelCases.length + " cases");

  // =========================================================================
  // Suite 3: Live End-to-End Real Checkpoint WebGPU vs WASM CPU Parity & Speedup
  // =========================================================================

  // 3a. MODNet (modnet_i8.mnet, 256x256)
  {
    logLine("Running MODNet 256x256...");
    const bytes = new Uint8Array(await (await fetch("/__weights__/modnet_i8.mnet")).arrayBuffer());
    const rgba = makeSyntheticPortraitRgba(256, 256);

    const wasmModel = await ModnetMatter.create({
      backend: "wasm",
      modelBytes: bytes,
      wasmUrl: "/__models__/modnet/wasm/modnet_core_bg.wasm",
      relaxedWasmUrl: "/__models__/modnet/wasm/modnet_core_relaxed_bg.wasm",
    });
    // Warmup + timed WASM run
    wasmModel.predictRgba(rgba, 256, 256);
    const wasmRes = wasmModel.predictRgba(rgba, 256, 256);
    const wasmBackend = wasmModel.backend;
    wasmModel.dispose();

    const { result: gpuData, errors } = await withErrorScopes(device, async () => {
      const gpuEngine = await rt.WebGpuModnetEngine.create(device, bytes);
      try {
        const tCold0 = performance.now();
        await gpuEngine.predictRgba(rgba, 256, 256);
        const coldMs = performance.now() - tCold0;
        const tWarm0 = performance.now();
        const alpha = await gpuEngine.predictRgba(rgba, 256, 256);
        const warmMs = performance.now() - tWarm0;
        return { alpha, coldMs, warmMs };
      } finally {
        gpuEngine.dispose();
      }
    });

    const stats = compareFloatArrays(gpuData.alpha, wasmRes.alpha);
    let minVal = Infinity, maxVal = -Infinity;
    for (let i = 0; i < gpuData.alpha.length; i++) {
      if (gpuData.alpha[i] < minVal) minVal = gpuData.alpha[i];
      if (gpuData.alpha[i] > maxVal) maxVal = gpuData.alpha[i];
    }
    report.models.modnet = {
      shape: "256x256",
      wasmBackend,
      wasmMs: Number(wasmRes.elapsedMs.toFixed(2)),
      webgpuColdMs: Number(gpuData.coldMs.toFixed(2)),
      webgpuMs: Number(gpuData.warmMs.toFixed(2)),
      speedup: Number((wasmRes.elapsedMs / gpuData.warmMs).toFixed(2)),
      minVal: Number(minVal.toFixed(4)),
      maxVal: Number(maxVal.toFixed(4)),
      ...stats,
      gpuErrors: errors,
    };
    logLine("MODNet done: " + JSON.stringify(report.models.modnet));
  }

  // 3b. Real-ESRGAN x4v3 (realesrgan_general_x4v3_i8.esr, 64x64 -> 256x256)
  {
    logLine("Running Real-ESRGAN x4v3 64x64 -> 256x256...");
    const bytes = new Uint8Array(
      await (await fetch("/__weights__/realesrgan_general_x4v3_i8.esr")).arrayBuffer(),
    );
    const rgba = makeSyntheticTextureRgba(64, 64);

    const wasmModel = await RealEsrganUpscaler.create({
      preferredBackend: "wasm",
      modelBytes: bytes,
      wasmUrl: "/__models__/realesrgan/wasm/realesrgan_core_bg.wasm",
      relaxedWasmUrl: "/__models__/realesrgan/wasm/realesrgan_core_relaxed_bg.wasm",
    });
    wasmModel.upscaleRgba(rgba, 64, 64, { tileSize: 0 });
    const wasmRes = wasmModel.upscaleRgba(rgba, 64, 64, { tileSize: 0 });
    const wasmBackend = wasmModel.backend;
    wasmModel.dispose();

    const { result: gpuData, errors } = await withErrorScopes(device, async () => {
      const gpuEngine = await rt.WebGpuRealEsrganEngine.create(device, bytes);
      try {
        const tCold0 = performance.now();
        await gpuEngine.upscaleRgba(rgba, 64, 64);
        const coldMs = performance.now() - tCold0;
        const tWarm0 = performance.now();
        const outRgba = await gpuEngine.upscaleRgba(rgba, 64, 64);
        const warmMs = performance.now() - tWarm0;
        return { outRgba, coldMs, warmMs };
      } finally {
        gpuEngine.dispose();
      }
    });

    const gpuBytes = gpuData.outRgba;
    const cpuBytes = wasmRes.rgba;
    if (gpuBytes.length !== cpuBytes.length || gpuBytes.length !== 256 * 256 * 4) {
      throw new Error("Real-ESRGAN output length mismatch: " + gpuBytes.length + " vs " + cpuBytes.length);
    }
    let rgbSumAbs = 0;
    let rgbSumSq = 0;
    let rgbMaxAbs = 0;
    let alphaSumAbs = 0;
    let alphaMaxAbs = 0;
    const pixels = 256 * 256;
    for (let i = 0; i < pixels; i++) {
      for (let c = 0; c < 3; c++) {
        const diff = Math.abs(gpuBytes[i * 4 + c] - cpuBytes[i * 4 + c]);
        rgbSumAbs += diff;
        rgbSumSq += diff * diff;
        if (diff > rgbMaxAbs) rgbMaxAbs = diff;
      }
      const adiff = Math.abs(gpuBytes[i * 4 + 3] - cpuBytes[i * 4 + 3]);
      alphaSumAbs += adiff;
      if (adiff > alphaMaxAbs) alphaMaxAbs = adiff;
    }
    const rgbMae255 = rgbSumAbs / (pixels * 3);
    const rgbMse = rgbSumSq / (pixels * 3);
    const psnrDb = rgbMse > 0 ? 10 * Math.log10((255 * 255) / rgbMse) : 99.99;
    const alphaMae255 = alphaSumAbs / pixels;

    report.models.realesrgan = {
      shape: "64x64->256x256",
      wasmBackend,
      wasmMs: Number(wasmRes.elapsedMs.toFixed(2)),
      webgpuColdMs: Number(gpuData.coldMs.toFixed(2)),
      webgpuMs: Number(gpuData.warmMs.toFixed(2)),
      speedup: Number((wasmRes.elapsedMs / gpuData.warmMs).toFixed(2)),
      rgbMae255: Number(rgbMae255.toFixed(4)),
      rgbMaxAbs255: rgbMaxAbs,
      psnrDb: Number(psnrDb.toFixed(2)),
      alphaMae255: Number(alphaMae255.toFixed(4)),
      alphaMaxAbs255: alphaMaxAbs,
      gpuErrors: errors,
    };
    logLine("Real-ESRGAN done: " + JSON.stringify(report.models.realesrgan));
  }

  // 3c. Depth Anything V2 Small (depth_anything_v2_small_q4.dpt, 224x224)
  {
    logLine("Running Depth Anything V2 Small 224x224...");
    const bytes = new Uint8Array(
      await (await fetch("/__weights__/depth_anything_v2_small_q4.dpt")).arrayBuffer(),
    );
    const rgba = makeSyntheticDepthSceneRgba(224, 224);

    const wasmModel = await DepthAnythingEstimator.create({
      backend: "wasm",
      modelBytes: bytes,
      wasmUrl: "/__models__/depth-anything/wasm/depth_anything_core_bg.wasm",
      relaxedWasmUrl: "/__models__/depth-anything/wasm/depth_anything_core_relaxed_bg.wasm",
    });
    wasmModel.predictRgba(rgba, 224, 224);
    const wasmRes = wasmModel.predictRgba(rgba, 224, 224);
    const wasmBackend = wasmModel.backend;
    wasmModel.dispose();

    const { result: gpuData, errors } = await withErrorScopes(device, async () => {
      const gpuEngine = await rt.WebGpuDepthAnythingEngine.create(device, bytes);
      try {
        const tCold0 = performance.now();
        await gpuEngine.predictRgba(rgba, 224, 224);
        const coldMs = performance.now() - tCold0;
        const tWarm0 = performance.now();
        const depth = await gpuEngine.predictRgba(rgba, 224, 224);
        const warmMs = performance.now() - tWarm0;
        return { depth, coldMs, warmMs };
      } finally {
        gpuEngine.dispose();
      }
    });

    const rawStats = compareFloatArrays(gpuData.depth, wasmRes.depth);
    const gpuNorm = minMaxNormalize(gpuData.depth);
    const cpuNorm = minMaxNormalize(wasmRes.depth);
    const normStats = compareFloatArrays(gpuNorm.out, cpuNorm.out);

    report.models.depthAnything = {
      shape: "224x224",
      wasmBackend,
      wasmMs: Number(wasmRes.elapsedMs.toFixed(2)),
      webgpuColdMs: Number(gpuData.coldMs.toFixed(2)),
      webgpuMs: Number(gpuData.warmMs.toFixed(2)),
      speedup: Number((wasmRes.elapsedMs / gpuData.warmMs).toFixed(2)),
      gpuRange: [Number(gpuNorm.min.toFixed(4)), Number(gpuNorm.max.toFixed(4))],
      cpuRange: [Number(cpuNorm.min.toFixed(4)), Number(cpuNorm.max.toFixed(4))],
      rawMae: rawStats.mae,
      rawMaxAbsErr: rawStats.maxAbsErr,
      rawPearson: rawStats.pearson,
      normMae: normStats.mae,
      normMaxAbsErr: normStats.maxAbsErr,
      normPearson: normStats.pearson,
      nonFinite: rawStats.nonFinite,
      gpuErrors: errors,
    };
    logLine("Depth Anything done: " + JSON.stringify(report.models.depthAnything));
  }

  // 3d. TinyCLIP Vision Encoder (tinyclip_vit8m_q4.tclip, 224x224)
  {
    logLine("Running TinyCLIP Vision 224x224...");
    const bytes = new Uint8Array(
      await (await fetch("/__weights__/tinyclip_vit8m_q4.tclip")).arrayBuffer(),
    );
    const rgba = new Uint8Array(224 * 224 * 4);
    for (let y = 0; y < 224; y++) {
      for (let x = 0; x < 224; x++) {
        const i = (y * 224 + x) * 4;
        let r = 240, g = 240, b = 235;
        if ((x - 112) * (x - 112) + (y - 122) * (y - 122) < 58 * 58) {
          r = 205; g = 28; b = 28;
        }
        const ldx = (x - 128) / 22;
        const ldy = (y - 56) / 10;
        if (ldx * ldx + ldy * ldy < 1.0) {
          r = 45; g = 155; b = 55;
        }
        rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = 255;
      }
    }

    const wasmClip = await TinyClip.create({
      backend: "wasm",
      modelBytes: bytes,
      wasmUrl: "/__models__/tinyclip/wasm/tinyclip_core_bg.wasm",
      relaxedWasmUrl: "/__models__/tinyclip/wasm/tinyclip_core_relaxed_bg.wasm",
    });
    wasmClip.encodeImageRgba(rgba, 224, 224);
    const wasmRes = wasmClip.encodeImageRgba(rgba, 224, 224);
    const wasmBackend = wasmClip.backend;
    wasmClip.dispose();

    const { result: gpuData, errors } = await withErrorScopes(device, async () => {
      const gpuVision = await rt.WebGpuTinyClipVisionEngine.create(device, bytes);
      try {
        const tCold0 = performance.now();
        await gpuVision.encodeImageRgba(rgba, 224, 224);
        const coldMs = performance.now() - tCold0;
        const tWarm0 = performance.now();
        const emb = await gpuVision.encodeImageRgba(rgba, 224, 224);
        const warmMs = performance.now() - tWarm0;
        return { emb, coldMs, warmMs };
      } finally {
        gpuVision.dispose();
      }
    });

    const stats = compareFloatArrays(gpuData.emb, wasmRes.embedding);
    let normSq = 0;
    for (let i = 0; i < gpuData.emb.length; i++) normSq += gpuData.emb[i] * gpuData.emb[i];

    // Verify high-level TinyClip SDK auto-selects WebGPU and encodeImageRgbaAsync matches
    const autoClip = await TinyClip.create({
      backend: "auto",
      modelBytes: bytes,
      wasmUrl: "/__models__/tinyclip/wasm/tinyclip_core_bg.wasm",
      relaxedWasmUrl: "/__models__/tinyclip/wasm/tinyclip_core_relaxed_bg.wasm",
    });
    const sdkAutoBackend = autoClip.backend;
    const sdkRes = await autoClip.encodeImageRgbaAsync(rgba, 224, 224);
    autoClip.dispose();
    const sdkStats = compareFloatArrays(sdkRes.embedding, gpuData.emb);

    report.models.tinyclip = {
      shape: "224x224->512d",
      wasmBackend,
      sdkAutoBackend,
      sdkMatchCos: sdkStats.cosine,
      wasmMs: Number(wasmRes.elapsedMs.toFixed(2)),
      webgpuColdMs: Number(gpuData.coldMs.toFixed(2)),
      webgpuMs: Number(gpuData.warmMs.toFixed(2)),
      speedup: Number((wasmRes.elapsedMs / gpuData.warmMs).toFixed(2)),
      l2Norm: Number(Math.sqrt(normSq).toFixed(5)),
      ...stats,
      gpuErrors: errors,
    };
    logLine("TinyCLIP done: " + JSON.stringify(report.models.tinyclip));
  }

  // 3e. SmolLM2-135M-Instruct Full WebGPU Decode vs WASM (smollm2_135m_instruct_q4.sllm)
  {
    logLine("Running SmolLM2-135M-Instruct WebGPU vs WASM...");
    const bytes = new Uint8Array(
      await (await fetch("/__weights__/smollm2_135m_instruct_q4.sllm")).arrayBuffer(),
    );
    const prompt = "What is the capital of France?";
    const system = rt.DEFAULT_SMOLLM2_SYSTEM_PROMPT;

    // WASM baseline
    const wasmLlm = await SmolLm2.create({
      backend: "wasm",
      modelBytes: bytes,
      wasmUrl: "/__models__/smollm2/wasm/smollm2_core_bg.wasm",
      relaxedWasmUrl: "/__models__/smollm2/wasm/smollm2_core_relaxed_bg.wasm",
    });
    // Short warmup
    await wasmLlm.chatStream("Hi", { maxNewTokens: 4, temperature: 0, topK: 1, seed: 42 });
    const wasmChat = await wasmLlm.chatStream(prompt, {
      system,
      maxNewTokens: 32,
      temperature: 0,
      topK: 1,
      seed: 42,
    });
    const wasmBackend = wasmLlm.backend;
    wasmLlm.dispose();

    // Real Metal-3 WebGPU decode engine under strict GPU error scopes
    const { result: gpuData, errors } = await withErrorScopes(device, async () => {
      const gpuLlm = await rt.WebGpuSmolLm2Engine.create(device, bytes, { maxSeqLen: 512 });
      try {
        // Warmup 4 tokens + reset (zero realloc)
        await gpuLlm.chatStart(system, "Hi");
        for (let i = 0; i < 4; i++) {
          const t = await gpuLlm.generateNextToken(0, 1, 1, 0.5);
          if (t === gpuLlm.eosTokenId || t === 0) break;
        }
        gpuLlm.reset();

        const tPrefill0 = performance.now();
        const promptIds = await gpuLlm.chatStart(system, prompt);
        const prefillMs = performance.now() - tPrefill0;

        const genIds = [];
        const tDecode0 = performance.now();
        for (let step = 0; step < 32; step++) {
          const tok = await gpuLlm.generateNextToken(0, 1, 1, 0.5);
          if (tok === gpuLlm.eosTokenId || tok === 0) break;
          genIds.push(tok);
        }
        const decodeMs = performance.now() - tDecode0;
        const reply = gpuLlm.decodeIds(genIds);
        const tokPerSec = decodeMs > 0 ? (genIds.length * 1000) / decodeMs : 0;
        return {
          promptIdsCount: promptIds.length,
          promptIdsMatchWasm:
            promptIds.length === wasmChat.promptIds.length &&
            Array.from(promptIds).every((v, idx) => v === wasmChat.promptIds[idx]),
          generatedCount: genIds.length,
          prefillMs,
          decodeMs,
          tokPerSec,
          reply,
        };
      } finally {
        gpuLlm.dispose();
      }
    });

    // Also verify high-level SmolLm2 SDK auto-selects WebGPU and streams cleanly
    const autoLlm = await SmolLm2.create({
      backend: "auto",
      modelBytes: bytes,
      maxSeqLen: 512,
    });
    const sdkAutoBackend = autoLlm.backend;
    const sdkChat = await autoLlm.chatStream(prompt, {
      system,
      maxNewTokens: 16,
      temperature: 0,
      topK: 1,
      seed: 42,
    });
    autoLlm.dispose();

    report.models.smollm2 = {
      wasmBackend,
      sdkAutoBackend,
      sdkReply: sdkChat.reply,
      wasmPrefillMs: Number(wasmChat.prefillMs.toFixed(2)),
      wasmDecodeMs: Number(wasmChat.decodeMs.toFixed(2)),
      wasmTokPerSec: Number(wasmChat.tokensPerSec.toFixed(2)),
      wasmTokens: wasmChat.generatedIds.length,
      wasmReply: wasmChat.reply,
      webgpuPrefillMs: Number(gpuData.prefillMs.toFixed(2)),
      webgpuDecodeMs: Number(gpuData.decodeMs.toFixed(2)),
      webgpuTokPerSec: Number(gpuData.tokPerSec.toFixed(2)),
      webgpuTokens: gpuData.generatedCount,
      webgpuReply: gpuData.reply,
      promptIdsMatchWasm: gpuData.promptIdsMatchWasm,
      speedup: Number((gpuData.tokPerSec / Math.max(0.01, wasmChat.tokensPerSec)).toFixed(2)),
      gpuErrors: errors,
    };
    logLine("SmolLM2 done: " + JSON.stringify(report.models.smollm2));
  }

  report.uncapturedErrors = uncaptured;
  device.destroy();
  return report;
};
window.__harnessReady = true;
</script>
</body>
</html>`;

// ---------------------------------------------------------------------------
// Main Runner
// ---------------------------------------------------------------------------

interface ShaderAuditReport {
  totalShaders: number;
  passed: number;
  failed: Array<{ label: string; errors: string[]; warnings: string[] }>;
  totalErrors: number;
  warningsCount: number;
}

interface KernelCaseReport {
  name: string;
  n: number;
  nonFinite: number;
  maxAbsErr: number;
  mae: number;
  cosine: number;
  pearson: number;
  gpuErrors: string[];
}

interface E2EReport {
  adapter: { vendor: string; architecture: string; device: string; description: string };
  wgslAudit: ShaderAuditReport;
  kernelParity: KernelCaseReport[] | null;
  models: {
    modnet?: {
      shape: string;
      wasmBackend: string;
      wasmMs: number;
      webgpuColdMs: number;
      webgpuMs: number;
      speedup: number;
      minVal: number;
      maxVal: number;
      nonFinite: number;
      maxAbsErr: number;
      mae: number;
      cosine: number;
      pearson: number;
      gpuErrors: string[];
    };
    realesrgan?: {
      shape: string;
      wasmBackend: string;
      wasmMs: number;
      webgpuColdMs: number;
      webgpuMs: number;
      speedup: number;
      rgbMae255: number;
      rgbMaxAbs255: number;
      psnrDb: number;
      alphaMae255: number;
      alphaMaxAbs255: number;
      gpuErrors: string[];
    };
    depthAnything?: {
      shape: string;
      wasmBackend: string;
      wasmMs: number;
      webgpuColdMs: number;
      webgpuMs: number;
      speedup: number;
      gpuRange: [number, number];
      cpuRange: [number, number];
      rawMae: number;
      rawMaxAbsErr: number;
      rawPearson: number;
      normMae: number;
      normMaxAbsErr: number;
      normPearson: number;
      nonFinite: number;
      gpuErrors: string[];
    };
    tinyclip?: {
      shape: string;
      wasmBackend: string;
      sdkAutoBackend: string;
      sdkMatchCos: number;
      wasmMs: number;
      webgpuColdMs: number;
      webgpuMs: number;
      speedup: number;
      l2Norm: number;
      nonFinite: number;
      maxAbsErr: number;
      mae: number;
      cosine: number;
      pearson: number;
      gpuErrors: string[];
    };
    smollm2?: {
      wasmBackend: string;
      sdkAutoBackend: string;
      sdkReply: string;
      wasmPrefillMs: number;
      wasmDecodeMs: number;
      wasmTokPerSec: number;
      wasmTokens: number;
      wasmReply: string;
      webgpuPrefillMs: number;
      webgpuDecodeMs: number;
      webgpuTokPerSec: number;
      webgpuTokens: number;
      webgpuReply: string;
      promptIdsMatchWasm: boolean;
      speedup: number;
      gpuErrors: string[];
    };
  };
  uncapturedErrors?: string[];
}

function assert(cond: boolean, message: string): void {
  if (!cond) {
    throw new Error(`ASSERTION FAILED: ${message}`);
  }
}

async function main() {
  const modelsDir = resolveModelsDir();
  const chromePath = resolveChromeBinary();

  for (const required of [
    join(RT_WEB_DIST, "index.js"),
    join(MODELS_ROOT, "modnet/web/dist/index.js"),
    join(MODELS_ROOT, "modnet/web/wasm/modnet_core_bg.wasm"),
    join(MODELS_ROOT, "realesrgan/web/dist/index.js"),
    join(MODELS_ROOT, "realesrgan/web/wasm/realesrgan_core_bg.wasm"),
    join(MODELS_ROOT, "depth-anything/web/dist/index.js"),
    join(MODELS_ROOT, "depth-anything/web/wasm/depth_anything_core_bg.wasm"),
    join(MODELS_ROOT, "tinyclip/web/dist/index.js"),
    join(MODELS_ROOT, "tinyclip/web/wasm/tinyclip_core_bg.wasm"),
    join(MODELS_ROOT, "smollm2/web/dist/index.js"),
    join(MODELS_ROOT, "smollm2/web/wasm/smollm2_core_bg.wasm"),
    join(STUDIO_DIST, "index.html"),
  ]) {
    if (!existsSync(required)) {
      throw new Error(
        `Missing required build artifact: ${required}\n` +
          `Build first with: make build-rt-web build-modnet-wasm build-realesrgan-wasm build-depth-wasm build-studio`,
      );
    }
  }

  console.log("=== tensa-zoo Real Chrome WebGPU + WASM E2E Suite ===");
  console.log(`Chrome:     ${chromePath}`);
  console.log(`Models dir: ${modelsDir}`);

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(req) {
      const url = new URL(req.url);
      const pathname = decodeURIComponent(url.pathname);

      if (pathname === "/__e2e__/harness.html") {
        return new Response(HARNESS_HTML, {
          headers: {
            "Content-Type": "text/html; charset=utf-8",
            "Cache-Control": "no-cache",
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cross-Origin-Embedder-Policy": "require-corp",
          },
        });
      }

      let filePath: string | null = null;
      if (pathname.startsWith("/__rt__/")) {
        filePath = resolveSafe(RT_WEB_DIST, pathname.slice("/__rt__/".length));
      } else if (pathname.startsWith("/__weights__/")) {
        filePath = resolveSafe(modelsDir, pathname.slice("/__weights__/".length));
      } else if (pathname.startsWith("/__models__/")) {
        const rest = pathname.slice("/__models__/".length);
        const parts = rest.split("/");
        const modelName = parts[0];
        const sub = parts[1];
        const tail = parts.slice(2).join("/");
        if (modelName && (sub === "dist" || sub === "wasm") && tail) {
          filePath = resolveSafe(join(MODELS_ROOT, modelName, "web", sub), tail);
        }
      } else {
        const rel = (pathname === "/" || pathname.endsWith("/") ? `${pathname}index.html` : pathname).replace(
          /^\/+/,
          "",
        );
        const distCandidate = resolveSafe(STUDIO_DIST, rel);
        if (distCandidate && existsSync(distCandidate)) {
          filePath = distCandidate;
        } else {
          const pubCandidate = resolveSafe(STUDIO_PUBLIC, rel);
          if (pubCandidate && existsSync(pubCandidate)) {
            filePath = pubCandidate;
          }
        }
      }

      if (!filePath || !existsSync(filePath)) {
        return new Response(`Not Found: ${pathname}`, { status: 404 });
      }
      const ext = extname(filePath).toLowerCase();
      return new Response(Bun.file(filePath), {
        headers: {
          "Content-Type": MIME_TYPES[ext] ?? "application/octet-stream",
          "Cache-Control": "no-cache",
          "Cross-Origin-Opener-Policy": "same-origin",
          "Cross-Origin-Embedder-Policy": "require-corp",
        },
      });
    },
  });

  const baseUrl = `http://127.0.0.1:${server.port}`;
  const userDataDir = mkdtempSync(join(tmpdir(), "tensa-zoo-chrome-e2e-"));
  let chromeProc: ReturnType<typeof Bun.spawn> | null = null;
  let cdp: CdpClient | null = null;

  try {
    const launched = await launchChrome(chromePath, userDataDir, "about:blank");
    chromeProc = launched.proc;
    cdp = await CdpClient.connect(launched.pageWsUrl);

    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Log.enable");

    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    cdp.on("Runtime.exceptionThrown", (params) => {
      const details = params.exceptionDetails as
        | { text?: string; exception?: { description?: string } }
        | undefined;
      const msg = details?.exception?.description ?? details?.text ?? JSON.stringify(params);
      pageErrors.push(msg);
    });
    cdp.on("Runtime.consoleAPICalled", (params) => {
      const type = String(params.type ?? "");
      const args = (params.args as Array<{ value?: unknown; description?: string }> | undefined) ?? [];
      const text = args.map((a) => (a.value !== undefined ? String(a.value) : a.description ?? "")).join(" ");
      if (type === "error") {
        consoleErrors.push(text);
      } else if (process.env.DEBUG_E2E) {
        console.log(`  [chrome:${type}] ${text}`);
      }
    });

    // -----------------------------------------------------------------------
    // Run Suites 1, 2, 3 on /__e2e__/harness.html
    // -----------------------------------------------------------------------
    await cdp.navigateAndWait(`${baseUrl}/__e2e__/harness.html`);
    // Wait until module script finishes evaluating
    await cdp.evaluate<boolean>(`(async () => {
      for (let i = 0; i < 200; i++) {
        if (window.__harnessReady) return true;
        await new Promise((r) => setTimeout(r, 25));
      }
      throw new Error("Harness module failed to initialize");
    })()`);

    const report = await cdp.evaluate<E2EReport>(`window.__runAllE2E()`, 240_000);

    // Report & Assert Suite 1: WebGPU Adapter + WGSL Compilation Audit
    console.log("\n[1/4] WebGPU Adapter & WGSL Tint/Dawn Audit");
    console.log(
      `  Adapter: vendor=${report.adapter.vendor || "n/a"} arch=${report.adapter.architecture || "n/a"} device=${report.adapter.device || "n/a"}`,
    );
    console.log(
      `  WGSL:    ${report.wgslAudit.passed}/${report.wgslAudit.totalShaders} shaders compiled + pipeline validated (warnings=${report.wgslAudit.warningsCount})`,
    );
    if (report.wgslAudit.failed.length > 0) {
      for (const f of report.wgslAudit.failed) {
        console.error(`  FAIL ${f.label}: ${f.errors.join(" | ")}`);
      }
    }
    assert(
      report.wgslAudit.totalShaders === 29,
      `Expected 29 WGSL shaders audited, got ${report.wgslAudit.totalShaders}`,
    );
    assert(
      report.wgslAudit.totalErrors === 0 && report.wgslAudit.failed.length === 0,
      `WGSL audit had ${report.wgslAudit.totalErrors} compilation/validation errors`,
    );

    // Report & Assert Suite 2: Live GPU Kernel Numerical Parity
    console.log("\n[2/4] Live GPU Kernel Numerical Parity (Dawn/Metal vs CPU Reference)");
    assert(Array.isArray(report.kernelParity) && report.kernelParity.length === 8, "Missing kernel parity results");
    for (const c of report.kernelParity!) {
      console.log(
        `  ${c.name.padEnd(28)} maxAbsErr=${c.maxAbsErr.toExponential(2)} mae=${c.mae.toExponential(2)} cos=${c.cosine.toFixed(6)} gpuErrors=${c.gpuErrors.length}`,
      );
      assert(c.gpuErrors.length === 0, `${c.name}: GPU errors: ${c.gpuErrors.join("; ")}`);
      assert(c.nonFinite === 0, `${c.name}: found ${c.nonFinite} non-finite values`);
      assert(c.maxAbsErr < 1e-3, `${c.name}: maxAbsErr ${c.maxAbsErr} >= 1e-3`);
      assert(c.cosine > 0.9999, `${c.name}: cosine ${c.cosine} <= 0.9999`);
    }

    // Report & Assert Suite 3: End-to-End Real Checkpoint WebGPU vs WASM Parity & Speedup
    console.log("\n[3/4] Live End-to-End Real Checkpoint WebGPU vs WASM Parity & Speedup");
    const m = report.models.modnet;
    assert(Boolean(m), "Missing MODNet result");
    console.log(
      `  MODNet (${m!.shape}):             WASM(${m!.wasmBackend})=${m!.wasmMs}ms vs WebGPU=${m!.webgpuMs}ms (cold=${m!.webgpuColdMs}ms, ${m!.speedup}x) | pearson=${m!.pearson.toFixed(5)} mae=${m!.mae.toFixed(5)} maxErr=${m!.maxAbsErr.toFixed(5)} range=[${m!.minVal},${m!.maxVal}] gpuErrors=${m!.gpuErrors.length}`,
    );
    assert(m!.gpuErrors.length === 0, `MODNet GPU errors: ${m!.gpuErrors.join("; ")}`);
    assert(m!.nonFinite === 0, `MODNet non-finite values: ${m!.nonFinite}`);
    assert(m!.minVal >= 0 && m!.maxVal <= 1, `MODNet alpha out of [0,1]: [${m!.minVal}, ${m!.maxVal}]`);
    assert(m!.pearson > 0.995, `MODNet pearson ${m!.pearson} <= 0.995`);
    assert(m!.mae < 0.01, `MODNet mae ${m!.mae} >= 0.01`);

    const r = report.models.realesrgan;
    assert(Boolean(r), "Missing Real-ESRGAN result");
    console.log(
      `  Real-ESRGAN (${r!.shape}): WASM(${r!.wasmBackend})=${r!.wasmMs}ms vs WebGPU=${r!.webgpuMs}ms (cold=${r!.webgpuColdMs}ms, ${r!.speedup}x) | rgbMAE=${r!.rgbMae255}/255 maxDiff=${r!.rgbMaxAbs255} PSNR=${r!.psnrDb}dB alphaMAE=${r!.alphaMae255}/255 gpuErrors=${r!.gpuErrors.length}`,
    );
    assert(r!.gpuErrors.length === 0, `Real-ESRGAN GPU errors: ${r!.gpuErrors.join("; ")}`);
    assert(r!.rgbMae255 < 1.5, `Real-ESRGAN RGB MAE ${r!.rgbMae255} >= 1.5/255`);
    assert(r!.psnrDb > 45.0, `Real-ESRGAN PSNR ${r!.psnrDb} <= 45 dB`);
    assert(r!.alphaMae255 < 0.5, `Real-ESRGAN alpha MAE ${r!.alphaMae255} >= 0.5/255`);

    const d = report.models.depthAnything;
    assert(Boolean(d), "Missing Depth Anything result");
    console.log(
      `  DepthAnything (${d!.shape}):      WASM(${d!.wasmBackend})=${d!.wasmMs}ms vs WebGPU=${d!.webgpuMs}ms (cold=${d!.webgpuColdMs}ms, ${d!.speedup}x) | rawPearson=${d!.rawPearson.toFixed(5)} normPearson=${d!.normPearson.toFixed(5)} normMAE=${d!.normMae.toFixed(5)} rawMAE=${d!.rawMae.toFixed(5)} gpuErrors=${d!.gpuErrors.length}`,
    );
    assert(d!.gpuErrors.length === 0, `DepthAnything GPU errors: ${d!.gpuErrors.join("; ")}`);
    assert(d!.nonFinite === 0, `DepthAnything non-finite values: ${d!.nonFinite}`);
    assert(d!.normPearson > 0.995, `DepthAnything normalized pearson ${d!.normPearson} <= 0.995`);
    assert(d!.normMae < 0.02, `DepthAnything normalized MAE ${d!.normMae} >= 0.02`);

    const tc = report.models.tinyclip;
    assert(Boolean(tc), "Missing TinyCLIP result");
    console.log(
      `  TinyCLIP (${tc!.shape}):  WASM(${tc!.wasmBackend})=${tc!.wasmMs}ms vs WebGPU=${tc!.webgpuMs}ms (cold=${tc!.webgpuColdMs}ms, ${tc!.speedup}x) | cos=${tc!.cosine.toFixed(6)} mae=${tc!.mae.toFixed(5)} l2Norm=${tc!.l2Norm} gpuErrors=${tc!.gpuErrors.length}`,
    );
    assert(tc!.gpuErrors.length === 0, `TinyCLIP GPU errors: ${tc!.gpuErrors.join("; ")}`);
    assert(tc!.nonFinite === 0, `TinyCLIP non-finite values: ${tc!.nonFinite}`);
    assert(Math.abs(tc!.l2Norm - 1.0) < 1e-3, `TinyCLIP L2 norm ${tc!.l2Norm} not unit`);
    assert(tc!.cosine > 0.99, `TinyCLIP cosine ${tc!.cosine} <= 0.99`);
    assert(tc!.sdkAutoBackend === "webgpu", `TinyClip auto backend expected 'webgpu', got ${tc!.sdkAutoBackend}`);
    assert(tc!.sdkMatchCos > 0.9999, `TinyClip SDK WebGPU mismatch: cos=${tc!.sdkMatchCos}`);

    const sm = report.models.smollm2;
    assert(Boolean(sm), "Missing SmolLM2 result");
    console.log(
      `  SmolLM2-135M (30L Q4):        WASM(${sm!.wasmBackend})=${sm!.wasmTokPerSec} tok/s (prefill=${sm!.wasmPrefillMs}ms) vs WebGPU=${sm!.webgpuTokPerSec} tok/s (prefill=${sm!.webgpuPrefillMs}ms, ${sm!.speedup}x) | promptMatch=${sm!.promptIdsMatchWasm} sdk=${sm!.sdkAutoBackend} gpuErrors=${sm!.gpuErrors.length}`,
    );
    console.log(`    WebGPU reply: ${JSON.stringify(sm!.webgpuReply)}`);
    console.log(`    WASM reply:   ${JSON.stringify(sm!.wasmReply)}`);
    assert(sm!.gpuErrors.length === 0, `SmolLM2 GPU errors: ${sm!.gpuErrors.join("; ")}`);
    assert(sm!.promptIdsMatchWasm, "SmolLM2 TS tokenizer promptIds diverged from WASM tokenizer");
    assert(sm!.sdkAutoBackend === "webgpu", `SmolLm2 auto backend expected 'webgpu', got ${sm!.sdkAutoBackend}`);
    assert(sm!.sdkReply.includes("Paris"), `SmolLm2 SDK WebGPU reply missing 'Paris': ${JSON.stringify(sm!.sdkReply)}`);
    assert(sm!.webgpuTokens > 0, "SmolLM2 WebGPU generated 0 tokens");
    assert(
      sm!.webgpuReply.includes("Paris"),
      `SmolLM2 WebGPU reply did not contain 'Paris': ${JSON.stringify(sm!.webgpuReply)}`,
    );

    assert(
      !report.uncapturedErrors || report.uncapturedErrors.length === 0,
      `Uncaptured WebGPU errors: ${report.uncapturedErrors?.join("; ")}`,
    );
    assert(pageErrors.length === 0, `Harness page errors: ${pageErrors.join(" | ")}`);
    assert(consoleErrors.length === 0, `Harness console errors: ${consoleErrors.join(" | ")}`);

    // -----------------------------------------------------------------------
    // Suite 4: Studio Production Bundle Smoke Check
    // -----------------------------------------------------------------------
    console.log("\n[4/4] Studio Production Bundle Smoke Check");
    const studioPageErrors: string[] = [];
    const studioConsoleErrors: string[] = [];
    const offExc = cdp.on("Runtime.exceptionThrown", (params) => {
      const details = params.exceptionDetails as
        | { text?: string; exception?: { description?: string } }
        | undefined;
      studioPageErrors.push(details?.exception?.description ?? details?.text ?? JSON.stringify(params));
    });
    const offCon = cdp.on("Runtime.consoleAPICalled", (params) => {
      if (params.type === "error") {
        const args = (params.args as Array<{ value?: unknown; description?: string }> | undefined) ?? [];
        studioConsoleErrors.push(
          args.map((a) => (a.value !== undefined ? String(a.value) : a.description ?? "")).join(" "),
        );
      }
    });

    try {
      await cdp.navigateAndWait(`${baseUrl}/`);
      const landing = await cdp.evaluate<{
        rendered: boolean;
        h1: string;
        studioBtnFound: boolean;
      }>(`(async () => {
        for (let i = 0; i < 120; i++) {
          const h1 = document.querySelector("h1");
          if (h1 && h1.textContent && h1.textContent.trim().length > 0) {
            const buttons = Array.from(document.querySelectorAll("button"));
            const studioBtn = buttons.find((b) => /Open Studio|进入 Studio|^Studio$/.test((b.textContent || "").trim()));
            return {
              rendered: true,
              h1: h1.textContent.trim().slice(0, 80),
              studioBtnFound: Boolean(studioBtn),
            };
          }
          await new Promise((r) => setTimeout(r, 50));
        }
        return { rendered: false, h1: "", studioBtnFound: false };
      })()`);

      assert(landing.rendered, "Studio Landing Page failed to render <h1>");
      assert(landing.studioBtnFound, "Studio Landing Page missing 'Open Studio' button");

      const studioView = await cdp.evaluate<{
        hash: string;
        switched: boolean;
        pluginButtons: number;
      }>(`(async () => {
        const buttons = Array.from(document.querySelectorAll("button"));
        const studioBtn = buttons.find((b) => /Open Studio|进入 Studio|^Studio$/.test((b.textContent || "").trim()));
        if (studioBtn) studioBtn.click();
        for (let i = 0; i < 120; i++) {
          const text = document.body.textContent || "";
          const hasCatalog = text.includes("Model Catalog") || text.includes("模型目录");
          if (window.location.hash.includes("/studio") && hasCatalog) {
            const navBtns = document.querySelectorAll("nav button").length;
            return { hash: window.location.hash, switched: true, pluginButtons: navBtns };
          }
          await new Promise((r) => setTimeout(r, 50));
        }
        return { hash: window.location.hash, switched: false, pluginButtons: 0 };
      })()`);

      assert(studioView.switched, `Failed to switch from Landing Page into Studio (hash=${studioView.hash})`);
      assert(studioView.pluginButtons >= 10, `Expected >= 10 Studio sidebar buttons, found ${studioView.pluginButtons}`);
      assert(studioPageErrors.length === 0, `Studio page errors: ${studioPageErrors.join(" | ")}`);
      assert(studioConsoleErrors.length === 0, `Studio console errors: ${studioConsoleErrors.join(" | ")}`);

      console.log(`  Landing: "${landing.h1}..."`);
      console.log(`  Studio:  hash=${studioView.hash} sidebarButtons=${studioView.pluginButtons} pageErrors=0 consoleErrors=0`);
    } finally {
      offExc();
      offCon();
    }

    console.log("\nALL 4 REAL CHROME WEBGPU + WASM E2E SUITES PASSED!");
  } finally {
    if (cdp) {
      try {
        cdp.close();
      } catch {
        // ignore
      }
    }
    if (chromeProc) {
      try {
        chromeProc.kill();
        await chromeProc.exited;
      } catch {
        // ignore
      }
    }
    server.stop(true);
    rmSync(userDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error("\nE2E FAILED:", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
