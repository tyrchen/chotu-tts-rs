import { describe, expect, it } from "bun:test";
import {
  DEFAULT_HF_MODELS_BASE,
  extractModelFileName,
  fetchModelBytes,
  formatByteSize,
  formatFetchProgress,
  type ModelFetchProgress,
} from "../model-cache";

describe("model-cache resilient weight fetcher", () => {
  it("extracts bare file names and formats byte sizes cleanly", () => {
    expect(extractModelFileName("./models/tinystories_33m_q4.tllm")).toBe(
      "tinystories_33m_q4.tllm",
    );
    expect(extractModelFileName("https://example.com/a/b/foo.bge?download=1#top")).toBe(
      "foo.bge",
    );
    expect(extractModelFileName("gtcrn_fp16.gtcrn")).toBe("gtcrn_fp16.gtcrn");
    expect(formatByteSize(512)).toBe("512 B");
    expect(formatByteSize(606 * 1024)).toBe("606 KiB");
    expect(formatByteSize(12.5 * 1024 * 1024)).toBe("12.5 MiB");
    expect(
      formatFetchProgress({ loaded: 5 * 1024 * 1024, total: 10 * 1024 * 1024, source: "remote" }),
    ).toBe("50% (5.0 MiB / 10.0 MiB · HF Hub)");
  });

  it("uses local file when present and binary", async () => {
    const payload = new Uint8Array([0x53, 0x56, 0x41, 0x44, 1, 2, 3, 4]);
    const requested: string[] = [];
    const fakeFetch: typeof fetch = (async (input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      requested.push(url);
      return new Response(payload, {
        status: 200,
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(payload.byteLength),
        },
      });
    }) as typeof fetch;

    const progress: ModelFetchProgress[] = [];
    const res = await fetchModelBytes("./models/silero_vad_v5_fp16.svad", {
      fetchImpl: fakeFetch,
      noCache: true,
      onProgress: (p) => progress.push(p),
    });

    expect(res.source).toBe("local");
    expect(res.bytes).toEqual(payload);
    expect(requested).toEqual(["./models/silero_vad_v5_fp16.svad"]);
    expect(progress.length).toBeGreaterThanOrEqual(1);
    expect(progress[progress.length - 1]?.loaded).toBe(payload.byteLength);
  });

  it("falls back to Hugging Face Hub CDN on local 404 or HTML SPA fallback", async () => {
    const payload = new Uint8Array([0x54, 0x4c, 0x4c, 0x4d, 9, 8, 7, 6]);
    const requested: string[] = [];
    const fakeFetch: typeof fetch = (async (input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      requested.push(url);
      if (url.startsWith("./models/")) {
        // Simulate GitHub Pages / Vite SPA HTML fallback returning 200 text/html
        return new Response("<!DOCTYPE html><html><body>SPA</body></html>", {
          status: 200,
          headers: { "content-type": "text/html; charset=utf-8" },
        });
      }
      return new Response(payload, {
        status: 200,
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(payload.byteLength),
        },
      });
    }) as typeof fetch;

    const res = await fetchModelBytes("./models/tinystories_33m_q4.tllm", {
      fetchImpl: fakeFetch,
      noCache: true,
    });

    expect(res.source).toBe("remote");
    expect(res.bytes).toEqual(payload);
    expect(res.url).toBe(`${DEFAULT_HF_MODELS_BASE}/tinystories_33m_q4.tllm`);
    expect(requested).toEqual([
      "./models/tinystories_33m_q4.tllm",
      `${DEFAULT_HF_MODELS_BASE}/tinystories_33m_q4.tllm`,
    ]);
  });
});
