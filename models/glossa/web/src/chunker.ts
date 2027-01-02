/** A single segment produced by {@link splitDocumentChunks}. */
export interface DocumentSegment {
  readonly kind: "chunk" | "sep";
  readonly text: string;
}

/**
 * Splits a multi-paragraph or Markdown document into translatable chunks while preserving:
 * - YAML frontmatter (`---\n...\n---`) as ONE atomic chunk so `WasmGlossa` keeps keys/metadata intact;
 * - Fenced code blocks (` ``` ` / ` ~~~ `) as verbatim passthrough chunks (`kind: "sep"`);
 * - Exact newline separators (`\n`, `\n\n`, etc.) so output keeps document structure and streams smoothly.
 */
export function splitDocumentChunks(text: string): DocumentSegment[] {
  const lines = text.split("\n");
  const segments: DocumentSegment[] = [];
  let i = 0;

  // 1. Atomic YAML frontmatter block if document starts with `---` and has a matching closing `---`.
  if (lines.length >= 2 && lines[0]!.replace(/\r$/, "") === "---") {
    let fmEnd = -1;
    for (let j = 1; j < lines.length; j += 1) {
      if (lines[j]!.replace(/\r$/, "") === "---") {
        fmEnd = j;
        break;
      }
    }
    if (fmEnd > 0) {
      segments.push({ kind: "chunk", text: lines.slice(0, fmEnd + 1).join("\n") });
      if (fmEnd + 1 < lines.length) {
        segments.push({ kind: "sep", text: "\n" });
      }
      i = fmEnd + 1;
    }
  }

  // 2. Remaining body lines: pass fenced code blocks verbatim and stream prose paragraphs/blocks.
  while (i < lines.length) {
    const raw = lines[i]!;
    const clean = raw.replace(/\r$/, "");
    const fenceMatch = clean.match(/^[ \t]*(`{3,}|~{3,})/);
    if (
      fenceMatch &&
      !(fenceMatch[1]![0] === "`" && clean.slice(fenceMatch[0]!.length).includes("`"))
    ) {
      const fChar = fenceMatch[1]![0]!;
      const fLen = fenceMatch[1]!.length;
      const start = i;
      i += 1;
      while (i < lines.length) {
        const t = lines[i]!.trim();
        i += 1;
        if (t.length >= fLen && [...t].every((c) => c === fChar)) {
          break;
        }
      }
      segments.push({ kind: "sep", text: lines.slice(start, i).join("\n") });
      if (i < lines.length) {
        segments.push({ kind: "sep", text: "\n" });
      }
      continue;
    }

    if (!clean.trim()) {
      segments.push({ kind: "sep", text: raw });
      if (i + 1 < lines.length) {
        segments.push({ kind: "sep", text: "\n" });
      }
      i += 1;
      continue;
    }

    segments.push({ kind: "chunk", text: raw });
    if (i + 1 < lines.length) {
      segments.push({ kind: "sep", text: "\n" });
    }
    i += 1;
  }

  return segments;
}

/**
 * Reassembles translated output in exact document order while streaming out-of-order
 * completions from a multi-worker pool.
 *
 * When `isFinal` is true, every segment is joined verbatim (bit-for-bit identical to
 * sequential translation). While streaming, segments up to the highest completed chunk
 * are rendered in order with a compact placeholder for any earlier chunk still in flight.
 */
export function assembleStreamingOutput(
  outParts: ReadonlyArray<string | null>,
  maxCompletedSegIdx: number,
  isFinal: boolean,
): string {
  if (isFinal) {
    return outParts.map((part) => part ?? "").join("");
  }
  if (maxCompletedSegIdx < 0) return "";
  const limit = Math.min(maxCompletedSegIdx, outParts.length - 1);
  const parts: string[] = [];
  for (let i = 0; i <= limit; i += 1) {
    const part = outParts[i];
    parts.push(part === null ? "⋯" : part);
  }
  return parts.join("");
}
