#!/usr/bin/env bun
/**
 * Zero-Python static server for Tensa-Zoo Studio (serves `studio/dist` with proper WASM MIME
 * types, COOP/COEP headers for high-resolution timers, and optional live fallback to `public/`).
 *
 * Usage:
 *   bun studio/serve.ts [port]   (default: 8787)
 */

import { existsSync } from "node:fs";
import { extname, join, resolve } from "node:path";

const PORT = Number(process.argv[2] ?? process.env.PORT ?? 8787);
const STUDIO_ROOT = resolve(import.meta.dir);
const DIST_ROOT = join(STUDIO_ROOT, "dist");
const PUBLIC_ROOT = join(STUDIO_ROOT, "public");
const SERVE_ROOT = existsSync(join(DIST_ROOT, "index.html")) ? DIST_ROOT : PUBLIC_ROOT;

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
  ".wav": "audio/wav",
  ".ctts": "application/octet-stream",
  ".clex": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".tzf": "application/octet-stream",
  ".svad": "application/octet-stream",
  ".bge": "application/octet-stream",
  ".mnet": "application/octet-stream",
  ".gtcrn": "application/octet-stream",
  ".sturn": "application/octet-stream",
  ".yolox": "application/octet-stream",
  ".dpt": "application/octet-stream",
  ".tclip": "application/octet-stream",
  ".cbolt": "application/octet-stream",
  ".msam": "application/octet-stream",
  ".pocr": "application/octet-stream",
  ".tllm": "application/octet-stream",
  ".esr": "application/octet-stream",
  ".camp": "application/octet-stream",
  ".ynet": "application/octet-stream",
  ".rpose": "application/octet-stream",
  ".ced": "application/octet-stream",
  ".snac": "application/octet-stream",
  ".rerank": "application/octet-stream",
  ".ettin": "application/octet-stream",
  ".oww": "application/octet-stream",
  ".sllm": "application/octet-stream",
  ".omt": "application/octet-stream",
  ".gz": "application/gzip",
};

function resolveSafe(root: string, rel: string): string | null {
  const full = resolve(root, rel);
  if (!full.startsWith(root + "/") && full !== root) return null;
  return full;
}

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: PORT,
  async fetch(req) {
    const url = new URL(req.url);
    let pathname = decodeURIComponent(url.pathname);
    if (pathname === "/" || pathname.endsWith("/")) {
      pathname += "index.html";
    }
    const rel = pathname.replace(/^\/+/, "");

    let filePath = resolveSafe(SERVE_ROOT, rel);
    if (!filePath || !existsSync(filePath)) {
      // Fall back to studio/public for large local weights dropped after build
      const pubPath = resolveSafe(PUBLIC_ROOT, rel);
      if (pubPath && existsSync(pubPath)) {
        filePath = pubPath;
      } else {
        return new Response("Not Found", { status: 404 });
      }
    }

    const file = Bun.file(filePath);
    const ext = extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] ?? file.type ?? "application/octet-stream";

    return new Response(file, {
      headers: {
        "Content-Type": contentType,
        "Cache-Control": "no-cache",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
      },
    });
  },
});

console.log(`Tensa-Zoo Studio listening on http://${server.hostname}:${server.port}`);
console.log(`  Landing  → http://${server.hostname}:${server.port}/`);
console.log(`  Studio   → http://${server.hostname}:${server.port}/#/studio`);
console.log(`  ChotuTTS → http://${server.hostname}:${server.port}/#/studio/chotu-tts`);
console.log(`  TinyASR  → http://${server.hostname}:${server.port}/#/studio/tinyasr`);
