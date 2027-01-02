import { describe, expect, it } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Window } from "happy-dom";
import {
  ATTR_BLOCK_ID,
  ATTR_ORIG_STYLE,
  ATTR_TRANSLATED,
  countEnglishWords,
  extractShieldedText,
  extractTranslatableBlocks,
  hasTranslations,
  injectTranslation,
  restorePage,
  setPageDisplayMode,
  TRANSLATION_CLASS,
  wrapInlineCode,
} from "../src/dom";
import {
  DEFAULT_SETTINGS,
  HF_MODELS_BASE,
  MODEL_URLS,
  normalizeGlossary,
  normalizeSettings,
} from "../src/types";

const MANIFEST_PATH = resolve(import.meta.dir, "../manifest.json");

function createDoc(html: string): Document {
  const win = new Window({ url: "https://example.com/article" });
  win.document.write(`<!doctype html><html><body>${html}</body></html>`);
  return win.document as unknown as Document;
}

describe("Manifest V3 validation", () => {
  const manifest = JSON.parse(readFileSync(MANIFEST_PATH, "utf8")) as Record<string, unknown>;

  it("declares Manifest V3 with minimal permissions and strict HF host_permissions", () => {
    expect(manifest.manifest_version).toBe(3);
    expect(manifest.name).toBe("Glossa — Offline Bilingual Translator");

    const permissions = manifest.permissions as string[];
    expect(permissions).toEqual(["activeTab", "scripting", "storage", "offscreen"]);
    expect(permissions).not.toContain("<all_urls>");
    expect(permissions).not.toContain("tabs");

    const hostPermissions = manifest.host_permissions as string[];
    expect(hostPermissions).toEqual([
      "https://huggingface.co/mlpupil/tensa-zoo-models/*",
      "https://*.hf.co/*",
    ]);
    expect(hostPermissions).not.toContain("<all_urls>");
  });

  it("enables wasm-unsafe-eval CSP, module service worker, popup, and Alt+G command", () => {
    const csp = manifest.content_security_policy as { extension_pages: string };
    expect(csp.extension_pages).toBe("script-src 'self' 'wasm-unsafe-eval'; object-src 'self';");

    const bg = manifest.background as { service_worker: string; type: string };
    expect(bg.service_worker).toBe("background.js");
    expect(bg.type).toBe("module");

    const action = manifest.action as { default_popup: string };
    expect(action.default_popup).toBe("popup.html");

    const commands = manifest.commands as {
      "toggle-translate": { suggested_key: { default: string; mac: string } };
    };
    expect(commands["toggle-translate"].suggested_key.default).toBe("Alt+G");
    expect(commands["toggle-translate"].suggested_key.mac).toBe("Alt+G");
  });

  it("aligns HF weight URLs with glossa-web golden artifacts", () => {
    expect(MODEL_URLS.glm).toBe(`${HF_MODELS_BASE}/glossa_en2zh_v5_q4_mixed.glm`);
    expect(MODEL_URLS.glx).toBe(`${HF_MODELS_BASE}/glossa_en2zh_v5_6.glx`);
    expect(MODEL_URLS.vocab).toBe(`${HF_MODELS_BASE}/glossa_vocab_32k.json`);
  });
});

describe("DOM prose extraction & code shielding", () => {
  it("extracts article/main prose blocks with >= 3 English words and skips nav/footer/short blocks", () => {
    const doc = createDoc(`
      <nav><p>Navigation links should never be translated by the extension.</p></nav>
      <main>
        <article>
          <h1>Local-First Neural Machine Translation</h1>
          <p>OK</p>
          <p>Two words</p>
          <p>Glossa executes pure Rust WebAssembly SIMD128 kernels directly inside Chrome.</p>
          <blockquote><p>Zero backend servers are contacted after the initial weight cache.</p></blockquote>
          <ul>
            <li>Parallel Web Workers distribute long technical articles cleanly.</li>
            <li>Short</li>
          </ul>
          <figure>
            <figcaption>Figure 1 compares Q4_Mixed throughput across worker counts.</figcaption>
          </figure>
          <table>
            <tr><th>Metric Name Details</th><td>Throughput scales linearly with workers.</td></tr>
          </table>
        </article>
      </main>
      <footer><p>Copyright notice in footer must always be skipped cleanly.</p></footer>
    `);

    const blocks = extractTranslatableBlocks(doc);
    const texts = blocks.map((b) => b.text);

    expect(texts).toEqual([
      "Local-First Neural Machine Translation",
      "Glossa executes pure Rust WebAssembly SIMD128 kernels directly inside Chrome.",
      "Zero backend servers are contacted after the initial weight cache.",
      "Parallel Web Workers distribute long technical articles cleanly.",
      "Figure 1 compares Q4_Mixed throughput across worker counts.",
      "Metric Name Details",
      "Throughput scales linearly with workers.",
    ]);
    // Ensure blockquote itself wasn't duplicated alongside its inner <p>
    expect(blocks.every((b) => b.element.tagName !== "BLOCKQUOTE")).toBe(true);
  });

  it("falls back to document.body when no article/main/[role='main'] exists", () => {
    const doc = createDoc(`
      <section>
        <h2>Fallback Body Content Heading</h2>
        <p>This page has no semantic main landmark but still translates smoothly.</p>
      </section>
    `);

    const blocks = extractTranslatableBlocks(doc);
    expect(blocks.length).toBe(2);
    expect(blocks[0]!.text).toBe("Fallback Body Content Heading");
  });

  it("strictly skips pre, code, kbd, samp, svg, inputs, contenteditable, translate=no, and glossa-zh-block", () => {
    const doc = createDoc(`
      <article>
        <pre><code>let translator = WasmGlossa::new(glm, glx, vocab);</code></pre>
        <pre><p>Code inside pre should never be picked up for translation.</p></pre>
        <p><kbd>Alt+G</kbd> <samp>EXIT_SUCCESS</samp></p>
        <p contenteditable="true">User editable draft paragraphs must remain completely untouched.</p>
        <p translate="no">Explicitly non-translatable technical notice must be skipped.</p>
        <p class="${TRANSLATION_CLASS}">Existing translated Chinese block must be ignored.</p>
        <svg><text>SVG graphic text must not be extracted here.</text></svg>
        <textarea>Editable textarea content should never be translated.</textarea>
        <p><code>only_inline_code_without_prose_words</code></p>
        <p>Run <code>cargo test --release</code> inside <code>models/glossa/core</code> to verify everything.</p>
      </article>
    `);

    const blocks = extractTranslatableBlocks(doc);
    expect(blocks.length).toBe(1);
    expect(blocks[0]!.text).toBe(
      "Run `cargo test --release` inside `models/glossa/core` to verify everything.",
    );
  });

  it("shields inline code containing backticks safely and counts only prose words", () => {
    expect(wrapInlineCode("cargo test")).toBe("`cargo test`");
    expect(wrapInlineCode("echo `date`")).toBe("`` echo `date` ``");
    expect(countEnglishWords("Run `cargo build --release` right now")).toBe(3);
    expect(countEnglishWords("`one two three four`")).toBe(0);

    const doc = createDoc(
      `<p>Press <kbd>Alt+G</kbd> after running <code>bun run build</code> in your terminal.</p>`,
    );
    const p = doc.querySelector("p")!;
    // Inline <kbd> is skipped while inline <code> is wrapped in backticks
    expect(extractShieldedText(p)).toBe("Press after running `bun run build` in your terminal.");
  });
});

describe("Bilingual injection, display mode switch, and restorePage idempotency", () => {
  it("injects bilingual translation beneath blocks and restores DOM cleanly and idempotently", () => {
    const doc = createDoc(`
      <article>
        <h2 style="color: navy">Local Neural Translation</h2>
        <p>Run <code>cargo test --release</code> to verify the pure Rust engine.</p>
        <ul>
          <li>Parallel workers keep long pages responsive during translation.</li>
        </ul>
      </article>
    `);

    const originalHtml = doc.body.innerHTML;
    const blocks = extractTranslatableBlocks(doc);
    expect(blocks.length).toBe(3);

    injectTranslation(blocks[0]!.element, "本地神经机器翻译", "bilingual", doc);
    injectTranslation(
      blocks[1]!.element,
      "运行 `cargo test --release` 以验证纯 Rust 引擎。",
      "bilingual",
      doc,
    );
    injectTranslation(
      blocks[2]!.element,
      "并行工作线程在翻译期间保持长页面流畅响应。",
      "bilingual",
      doc,
    );

    expect(hasTranslations(doc)).toBe(true);
    expect(doc.querySelectorAll(`.${TRANSLATION_CLASS}`).length).toBe(3);

    // Inline backticks are rendered safely back into <code> nodes without innerHTML
    const pTranslation = blocks[1]!.element.nextElementSibling!;
    expect(pTranslation.classList.contains(TRANSLATION_CLASS)).toBe(true);
    expect(pTranslation.querySelector("code")?.textContent).toBe("cargo test --release");

    // Already-translated blocks are skipped on subsequent extraction passes
    expect(extractTranslatableBlocks(doc).length).toBe(0);

    // Switch live to "replace" mode: original block is hidden with data-glossa-orig preserved
    expect(setPageDisplayMode(doc, "replace")).toBe(3);
    const h2 = blocks[0]!.element as HTMLElement;
    expect(h2.getAttribute(ATTR_ORIG_STYLE)).toBe("color: navy");
    expect(h2.style.display).toBe("none");

    // Switch back to "bilingual" mode: original inline style is restored
    expect(setPageDisplayMode(doc, "bilingual")).toBe(3);
    expect(h2.getAttribute("style")).toBe("color: navy");

    // Full restore removes all injected spans & data attributes cleanly
    const removedFirst = restorePage(doc);
    expect(removedFirst).toBe(3);
    expect(hasTranslations(doc)).toBe(false);
    expect(doc.querySelectorAll(`[${ATTR_TRANSLATED}]`).length).toBe(0);
    expect(doc.querySelectorAll(`[${ATTR_ORIG_STYLE}]`).length).toBe(0);
    expect(doc.querySelectorAll(`[${ATTR_BLOCK_ID}]`).length).toBe(0);
    expect(doc.body.innerHTML).toBe(originalHtml);

    // Second call to restorePage is completely idempotent
    expect(restorePage(doc)).toBe(0);
    expect(doc.body.innerHTML).toBe(originalHtml);
  });
});

describe("Glossary & settings storage normalization", () => {
  it("trims, drops empty entries, and deduplicates case-insensitively with last-write-wins", () => {
    const normalized = normalizeGlossary([
      { source: "  borrow   checker ", target: " 借用检查器 " },
      { source: "", target: "无效" },
      { source: "kernel", target: "内核" },
      { source: "Kernel", target: "霜月内核" },
      { source: "missing-target", target: "   " },
      null,
      "invalid",
    ]);

    expect(normalized).toEqual([
      { source: "borrow checker", target: "借用检查器" },
      { source: "Kernel", target: "霜月内核" },
    ]);
  });

  it("clamps invalid stored settings back to safe defaults", () => {
    expect(normalizeSettings(null)).toEqual(DEFAULT_SETTINGS);
    expect(
      normalizeSettings({
        displayMode: "replace",
        workerCount: 99,
        uiLang: "zh",
        glossary: [{ source: "Glossa", target: "格洛萨" }],
      }),
    ).toEqual({
      displayMode: "replace",
      workerCount: 2,
      uiLang: "zh",
      glossary: [{ source: "Glossa", target: "格洛萨" }],
    });
  });
});
