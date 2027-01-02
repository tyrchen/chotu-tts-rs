import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { assembleStreamingOutput, Glossa, splitDocumentChunks } from "../src/index";

const SIMD_WASM = resolve(import.meta.dir, "../wasm/glossa_core_bg.wasm");
const RELAXED_WASM = resolve(import.meta.dir, "../wasm/glossa_core_relaxed_bg.wasm");

function findModelAsset(filename: string): string | null {
  const candidates = [
    resolve(import.meta.dir, `../../../../studio/public/models/${filename}`),
    resolve(import.meta.dir, `../../../../../tensa-zoo/studio/public/models/${filename}`),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

describe("Glossa chunker & streaming assembly", () => {
  it("preserves YAML frontmatter atomically, fenced code verbatim, and exact newlines", () => {
    const doc = [
      "---",
      "title: Local-First Translation",
      "date: 2026-01-01",
      "---",
      "",
      "First paragraph.",
      "",
      "```rust",
      "fn main() {}",
      "```",
      "",
      "Second paragraph.",
    ].join("\n");

    const segs = splitDocumentChunks(doc);
    expect(segs.map((s) => s.text).join("")).toBe(doc);

    const chunks = segs.filter((s) => s.kind === "chunk");
    expect(chunks.length).toBe(3);
    expect(chunks[0]!.text.startsWith("---\ntitle:")).toBe(true);
    expect(chunks[1]!.text).toBe("First paragraph.");
    expect(chunks[2]!.text).toBe("Second paragraph.");
  });

  it("assembles out-of-order multi-worker completions cleanly in document order", () => {
    const outParts: Array<string | null> = [null, "\n\n", "第二段", "\n\n", null];
    expect(assembleStreamingOutput(outParts, 2, false)).toBe("⋯\n\n第二段");

    outParts[0] = "第一段";
    outParts[4] = "第三段";
    expect(assembleStreamingOutput(outParts, 4, true)).toBe("第一段\n\n第二段\n\n第三段");
  });
});

describe("Glossa EN->ZH WASM Translator (6L+4L Pointer-SSRU Q4_Mixed)", () => {
  it("translates English prose, shields inline code, and enforces counterfactual overrides", async () => {
    const glmPath = findModelAsset("glossa_en2zh_v6_q4_mixed.glm");
    const glxPath = findModelAsset("glossa_en2zh_v5_6.glx");
    const vocabPath = findModelAsset("glossa_vocab_32k.json");
    if (!existsSync(SIMD_WASM) || !glmPath || !glxPath || !vocabPath) {
      return;
    }

    const translator = await Glossa.create({
      wasmUrl: new Uint8Array(readFileSync(SIMD_WASM)),
      relaxedWasmUrl: existsSync(RELAXED_WASM)
        ? new Uint8Array(readFileSync(RELAXED_WASM))
        : undefined,
      glmBytes: new Uint8Array(readFileSync(glmPath)),
      glxBytes: new Uint8Array(readFileSync(glxPath)),
      vocabJson: readFileSync(vocabPath, "utf8"),
    });

    expect(translator.vocabSize).toBe(32768);
    expect(translator.lexiconEntries).toBeGreaterThan(200);
    if (translator.backend === "wasm-relaxed-simd") {
      // Zero-unpack Q4_Mixed stays resident (~34 MiB vs ~51 MiB unpacked INT8).
      expect(translator.weightMemoryBytes).toBeLessThan(40 * 1024 * 1024);
    }

    const sample =
      "The simulation results show that the proposed solution significantly outperforms existing scheduling solutions.";
    const res = translator.translateWithStats(sample);
    expect(/[\u4e00-\u9fff]/.test(res.text)).toBe(true);
    expect(res.targetTokens).toBeGreaterThan(4);

    // Inline code shield check
    const mdRes = translator.translate(
      "Run `cargo test --release` inside `~/.config/glossa` to verify the build.",
    );
    expect(mdRes).toContain("`cargo test --release`");
    expect(mdRes).toContain("`~/.config/glossa`");

    // Hot-swappable counterfactual runtime override check
    translator.setTerm("kernel", "霜月内核");
    const cfRes = translator.translateWithStats(
      "The kernel schedules memory allocations at compile time.",
    );
    expect(cfRes.lockedTerms.some((t) => t.source === "kernel" && t.target === "霜月内核")).toBe(
      true,
    );
    expect(cfRes.text).toContain("霜月内核");

    translator.dispose();
  });
});
