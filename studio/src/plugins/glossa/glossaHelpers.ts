/** Shared presets, types, and Pass-1 highlight segmentation helpers for GlossaWorkspace. */

export interface LockedTerm {
  source: string;
  target: string;
  origin: "user" | "lexicon" | "entity";
}

export interface CustomTerm {
  source: string;
  target: string;
}

export type DecodeMode = "auto" | "greedy" | "beam2";

export interface GlossaPreset {
  label: { en: string; zh: string };
  text: string;
  glossary: readonly [string, string][];
  accent?: boolean;
}

export const PRESETS: Record<string, GlossaPreset> = {
  tech: {
    label: { en: "Tech Paper", zh: "技术论文" },
    text: "The simulation results show that the proposed solution significantly outperforms existing state-of-the-art scheduling solutions.",
    glossary: [],
  },
  markdown: {
    label: { en: "Long Markdown", zh: "长篇 Markdown" },
    text: [
      "## Local-First Neural Translation in WebAssembly",
      "",
      "Modern engineering teams read thousands of words of technical documentation, RFCs, and release notes every day. Shipping every paragraph to a remote cloud API introduces latency, recurring token costs, and privacy concerns for proprietary repositories.",
      "",
      "Glossa runs a compact 52.6M-parameter encoder-decoder model completely inside the browser using pure-Rust WebAssembly SIMD128. On startup, the runtime unpacks `Q4_Mixed` weights into aligned `int8` blocks in ~55 ms and distributes document paragraphs across a parallel Web Worker pool.",
      "",
      "```rust",
      "let translator = WasmGlossa::new(glm_bytes, glx_bytes, vocab_json)?;",
      'let zh = translator.translate_with_mode(paragraph, "auto", true);',
      "```",
      "",
      "### Key Guarantees for Technical Markdown",
      "",
      "- **Zero code corruption**: fenced code blocks, inline `code_spans`, URLs like `https://github.com/tyrchen/tensa-zoo`, and CLI flags such as `--release` pass through untouched.",
      "- **Deterministic terminology**: Pass-1 scans the full document in under 5 ms to lock product names, acronyms, and hot-swappable custom overrides before decoding begins.",
      "- **Multi-core throughput**: long posts and design docs automatically fan out across up to 4 Web Workers with work-stealing dispatch and instant cancellation while you type.",
    ].join("\n"),
    glossary: [],
  },
  un: {
    label: { en: "UN General", zh: "通用外交" },
    text: "The committee emphasized that international cooperation and transparent governance are essential to achieving sustainable economic development and long-term regional stability.",
    glossary: [],
  },
  counterfactual: {
    label: { en: "Counterfactual Stress", zh: "反事实术语锁定" },
    text: "The kernel schedules memory allocations at compile time, while the transformer achieved lower perplexity on the benchmark without violating the borrow checker.",
    glossary: [
      ["kernel", "霜月内核"],
      ["transformer", "蓝鲸协议"],
      ["borrow checker", "星纹矩阵"],
    ],
    accent: true,
  },
};

export const COUNTERFACTUAL_TRIO: readonly [string, string][] = [
  ["kernel", "霜月内核"],
  ["transformer", "蓝鲸协议"],
  ["borrow checker", "星纹矩阵"],
];

export interface HighlightSegment {
  text: string;
  term: LockedTerm | null;
}

/** Splits `outputText` into plain and Pass-1 locked `<mark>` highlight segments. */
export function buildHighlightSegments(
  outputText: string,
  lockedTerms: LockedTerm[],
): HighlightSegment[] {
  if (!outputText) return [];
  const targets = lockedTerms
    .filter((t) => t.target && t.target.length > 0)
    .sort((a, b) => {
      if (b.target.length !== a.target.length) return b.target.length - a.target.length;
      if (a.origin !== b.origin) return a.origin === "user" ? -1 : 1;
      return 0;
    });
  if (targets.length === 0) return [{ text: outputText, term: null }];

  const segments: HighlightSegment[] = [];
  let cursor = 0;
  while (cursor < outputText.length) {
    let bestIdx = -1;
    let bestTerm: LockedTerm | null = null;
    for (const term of targets) {
      const idx = outputText.indexOf(term.target, cursor);
      if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
        bestIdx = idx;
        bestTerm = term;
      }
    }
    if (bestIdx === -1 || !bestTerm) {
      segments.push({ text: outputText.slice(cursor), term: null });
      break;
    }
    if (bestIdx > cursor) {
      segments.push({ text: outputText.slice(cursor, bestIdx), term: null });
    }
    segments.push({ text: bestTerm.target, term: bestTerm });
    cursor = bestIdx + bestTerm.target.length;
  }
  return segments;
}
