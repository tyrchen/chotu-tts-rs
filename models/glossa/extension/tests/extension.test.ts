import { describe, expect, it } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { inflateRawSync } from "node:zlib";
import { Window } from "happy-dom";
import { crc32, createZipArchive, packageDistZip, ZIP_FILENAME } from "../build";
import {
  ATTR_BLOCK_ID,
  ATTR_ORIG_STYLE,
  ATTR_TRANSLATED,
  countEnglishWords,
  createViewportObserver,
  extractShieldedText,
  extractTranslatableBlocks,
  findMatchingTranslatedBlocks,
  hasTranslations,
  injectTranslation,
  prioritizeBlocksByViewport,
  restorePage,
  setPageDisplayMode,
  TRANSLATION_CLASS,
  wrapInlineCode,
} from "../src/dom";
import {
  computePopoverPosition,
  extractValidSelection,
  isEligibleSelectionText,
  isNodeInSelectionSkipZone,
  SELECTION_POPOVER_CLASS,
  SelectionPopoverController,
} from "../src/selection";
import {
  DEFAULT_SETTINGS,
  HF_MODELS_BASE,
  isAutoTranslateEnabled,
  MODEL_URLS,
  normalizeDomainPrefs,
  normalizeGlossary,
  normalizeHostname,
  normalizeSettings,
  resolveDomainDisplayMode,
  withDomainPref,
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
    expect(MODEL_URLS.glm).toBe(`${HF_MODELS_BASE}/glossa_en2zh_v6_q4_mixed.glm`);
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

  it("clamps invalid stored settings back to safe defaults and silently upgrades V1 settings", () => {
    expect(normalizeSettings(null)).toEqual(DEFAULT_SETTINGS);
    // V1 persisted payload (no domainPrefs field) silently normalizes with empty domainPrefs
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
      domainPrefs: {},
    });
  });

  it("normalizes per-domain settings, resolves displayMode overrides, and toggles autoTranslate cleanly", () => {
    expect(normalizeHostname("https://News.YCombinator.com/item?id=42")).toBe("news.ycombinator.com");
    expect(normalizeHostname("GitHub.com.")).toBe("github.com");
    expect(normalizeHostname("chrome://extensions")).toBeNull();
    expect(normalizeHostname("about:blank")).toBeNull();
    expect(normalizeHostname("invalid host/path")).toBeNull();

    const normalizedPrefs = normalizeDomainPrefs({
      "GitHub.com": { displayMode: "replace", autoTranslate: true },
      "https://docs.rs/crate": { displayMode: "bilingual", autoTranslate: false },
      "example.com": { displayMode: "bogus", autoTranslate: false },
      "chrome://settings": { autoTranslate: true },
    });
    expect(normalizedPrefs).toEqual({
      "github.com": { displayMode: "replace", autoTranslate: true },
      "docs.rs": { displayMode: "bilingual" },
    });

    let settings = normalizeSettings({
      displayMode: "bilingual",
      domainPrefs: normalizedPrefs,
    });
    expect(resolveDomainDisplayMode(settings, "https://github.com/tyrchen/tensa-zoo")).toBe("replace");
    expect(resolveDomainDisplayMode(settings, "https://rust-lang.org")).toBe("bilingual");
    expect(isAutoTranslateEnabled(settings, "https://github.com/pulls")).toBe(true);
    expect(isAutoTranslateEnabled(settings, "https://docs.rs")).toBe(false);

    settings = withDomainPref(settings, "news.ycombinator.com", { autoTranslate: true });
    expect(isAutoTranslateEnabled(settings, "news.ycombinator.com")).toBe(true);

    // Turning autoTranslate back off prunes empty host entry
    settings = withDomainPref(settings, "news.ycombinator.com", { autoTranslate: false });
    expect(isAutoTranslateEnabled(settings, "news.ycombinator.com")).toBe(false);
    expect(settings.domainPrefs["news.ycombinator.com"]).toBeUndefined();
  });
});

describe("Site-aware engineering DOM skip rules (GitHub, HN, time, notranslate, aria-hidden)", () => {
  it("skips .notranslate, [aria-hidden='true'], <time>, GitHub code/diff containers, and HN metadata", () => {
    const doc = createDoc(`
      <main>
        <p class="notranslate">Brand notice marked notranslate must never be translated.</p>
        <p aria-hidden="true">Screen-reader hidden decorative text should be skipped.</p>
        <p><time datetime="2027-01-02">Published January second twenty twenty seven</time></p>
        <table class="js-file-line-container">
          <tr>
            <td class="blob-num">Line number column text</td>
            <td class="blob-code">fn main() { println!("Rust source code line"); }</td>
          </tr>
        </table>
        <table>
          <tr>
            <td class="diff-line-number">Diff gutter line</td>
            <td class="react-code-text">const tensor = decodeQ4MixedBlock(weights);</td>
          </tr>
        </table>
        <table>
          <tr>
            <td class="rank">1.</td>
            <td class="votelinks">Upvote story link</td>
            <td><span class="sitebit">(github.com)</span></td>
            <td class="subtext"><span class="score">342 points</span> by author <time>2 hours ago</time></td>
          </tr>
        </table>
        <p>Posted <time>3 hours ago</time> with <span class="notranslate">Glossa</span>: Pure Rust SIMD runs smoothly in Chrome.</p>
      </main>
    `);

    const blocks = extractTranslatableBlocks(doc);
    expect(blocks.length).toBe(1);
    expect(blocks[0]!.text).toBe("Posted with : Pure Rust SIMD runs smoothly in Chrome.");
  });
});

describe("Viewport-priority lazy ordering & IntersectionObserver cleanup", () => {
  it("orders visible blocks ahead of below-viewport and above-viewport blocks, with graceful fallback", () => {
    const doc = createDoc(`
      <article>
        <p id="p-above">Paragraph scrolled far above the current viewport region.</p>
        <p id="p-vis-1">First paragraph currently visible inside the reader viewport.</p>
        <p id="p-vis-2">Second paragraph currently visible right below the first.</p>
        <p id="p-below">Paragraph sitting far below the viewport fold right now.</p>
      </article>
    `);

    const blocks = extractTranslatableBlocks(doc);
    expect(blocks.length).toBe(4);

    // Without mocked rects in happy-dom, falls back gracefully to DOM order
    const fallback = prioritizeBlocksByViewport(blocks, { innerHeight: 800 });
    expect(fallback.visible.map((b) => b.element.id)).toEqual([
      "p-above",
      "p-vis-1",
      "p-vis-2",
      "p-below",
    ]);
    expect(fallback.offscreen.length).toBe(0);

    // With mocked viewport rects, visible blocks come first, then below-viewport, then above-viewport
    const rectMap: Record<string, { top: number; bottom: number }> = {
      "p-above": { top: -900, bottom: -820 },
      "p-vis-1": { top: 80, bottom: 160 },
      "p-vis-2": { top: 200, bottom: 280 },
      "p-below": { top: 1500, bottom: 1580 },
    };
    for (const block of blocks) {
      const r = rectMap[block.element.id]!;
      block.element.getBoundingClientRect = () =>
        ({
          top: r.top,
          bottom: r.bottom,
          left: 0,
          right: 600,
          width: 600,
          height: r.bottom - r.top,
          x: 0,
          y: r.top,
          toJSON: () => ({}),
        }) as DOMRect;
    }

    const partitioned = prioritizeBlocksByViewport(blocks, { innerHeight: 800 }, 200);
    expect(partitioned.visible.map((b) => b.element.id)).toEqual(["p-vis-1", "p-vis-2"]);
    expect(partitioned.offscreen.map((b) => b.element.id)).toEqual(["p-below", "p-above"]);
    expect(partitioned.ordered.map((b) => b.element.id)).toEqual([
      "p-vis-1",
      "p-vis-2",
      "p-below",
      "p-above",
    ]);
  });

  it("promotes intersecting offscreen blocks and disconnects IntersectionObserver idempotently on restorePage", () => {
    const doc = createDoc(`
      <article>
        <p id="off-1">First offscreen paragraph waiting to scroll into view.</p>
        <p id="off-2">Second offscreen paragraph waiting below the viewport fold.</p>
      </article>
    `);
    const blocks = extractTranslatableBlocks(doc);

    let disconnectCalls = 0;
    const observed = new Set<Element>();
    let capturedCallback: IntersectionObserverCallback | null = null;

    class MockIntersectionObserver {
      constructor(cb: IntersectionObserverCallback) {
        capturedCallback = cb;
      }
      observe(el: Element): void {
        observed.add(el);
      }
      unobserve(el: Element): void {
        observed.delete(el);
      }
      disconnect(): void {
        disconnectCalls += 1;
        observed.clear();
      }
    }

    const promoted: string[][] = [];
    const handle = createViewportObserver(
      doc,
      blocks,
      (ids) => promoted.push(ids),
      { ObserverCtor: MockIntersectionObserver as unknown as typeof IntersectionObserver },
    );

    expect(handle.isActive()).toBe(true);
    expect(handle.pendingCount()).toBe(2);
    expect(observed.size).toBe(2);

    // Simulate scrolling off-1 into view
    capturedCallback!(
      [{ target: blocks[0]!.element, isIntersecting: true } as IntersectionObserverEntry],
      {} as IntersectionObserver,
    );
    expect(promoted).toEqual([[blocks[0]!.id]]);
    expect(handle.pendingCount()).toBe(1);

    // Inject translation and restorePage: observer must disconnect cleanly and idempotently
    injectTranslation(blocks[0]!.element, "第一段译文", "bilingual", doc);
    expect(restorePage(doc)).toBe(1);
    expect(handle.isActive()).toBe(false);
    expect(disconnectCalls).toBe(1);
    expect(observed.size).toBe(0);

    // Second restorePage call stays idempotent without double-disconnecting
    expect(restorePage(doc)).toBe(0);
    expect(disconnectCalls).toBe(1);
  });
});

describe("Selection floating popover & 1-click Lock Term", () => {
  it("validates 1..120 word English selections and skips code, inputs, CJK, and oversized ranges", () => {
    expect(isEligibleSelectionText("borrow checker")).toBe(true);
    expect(isEligibleSelectionText("SIMD128")).toBe(true);
    expect(isEligibleSelectionText("")).toBe(false);
    expect(isEligibleSelectionText("这是纯中文句子，不需要英译中浮窗")).toBe(false);
    expect(isEligibleSelectionText(Array(121).fill("word").join(" "))).toBe(false);
    expect(isEligibleSelectionText(Array(120).fill("word").join(" "))).toBe(true);

    const doc = createDoc(`
      <article>
        <p id="prose">The borrow checker prevents data races at compile time.</p>
        <pre><code id="code">let x = borrow_checker();</code></pre>
        <textarea id="ta">borrow checker inside textarea</textarea>
      </article>
    `);

    expect(isNodeInSelectionSkipZone(doc.getElementById("prose")!.firstChild)).toBe(false);
    expect(isNodeInSelectionSkipZone(doc.getElementById("code")!.firstChild)).toBe(true);
    expect(isNodeInSelectionSkipZone(doc.getElementById("ta"))).toBe(true);

    const proseNode = doc.getElementById("prose")!.firstChild!;
    const mockSel = {
      isCollapsed: false,
      rangeCount: 1,
      anchorNode: proseNode,
      focusNode: proseNode,
      toString: () => "  borrow checker  ",
      getRangeAt: () => ({
        commonAncestorContainer: proseNode,
        getBoundingClientRect: () => ({
          left: 100,
          top: 200,
          right: 220,
          bottom: 220,
          width: 120,
          height: 20,
        }),
      }),
    } as unknown as Selection;

    const valid = extractValidSelection(mockSel);
    expect(valid?.text).toBe("borrow checker");
    expect(valid?.wordCount).toBe(2);

    const pos = computePopoverPosition(valid!.rect, 1280, 800);
    expect(pos.left).toBeGreaterThanOrEqual(10);
    expect(pos.top).toBeGreaterThanOrEqual(10);

    // Selection inside <code> must be rejected
    const codeNode = doc.getElementById("code")!.firstChild!;
    const codeSel = {
      ...mockSel,
      anchorNode: codeNode,
      focusNode: codeNode,
      getRangeAt: () => ({
        commonAncestorContainer: codeNode,
        getBoundingClientRect: () => ({ left: 0, top: 0, right: 50, bottom: 20, width: 50, height: 20 }),
      }),
    } as unknown as Selection;
    expect(extractValidSelection(codeSel)).toBeNull();
  });

  it("translates selection, locks term to trigger matching block re-translation, and dismisses on Escape or outside click", async () => {
    const win = new Window({ url: "https://example.com/rust" });
    const doc = win.document as unknown as Document;
    doc.write(`
      <!doctype html>
      <html><body>
        <article>
          <p id="p1">The borrow checker guarantees memory safety without garbage collection.</p>
          <p id="p2">WebAssembly SIMD128 accelerates quantized matrix multiplication locally.</p>
        </article>
      </body></html>
    `);

    const blocks = extractTranslatableBlocks(doc);
    injectTranslation(blocks[0]!.element, "借用检查程序保证内存安全。", "bilingual", doc);
    injectTranslation(blocks[1]!.element, "WebAssembly SIMD128 在本地加速量化矩阵乘法。", "bilingual", doc);

    const lockedCalls: Array<{ source: string; target: string }> = [];
    const controller = new SelectionPopoverController(
      doc,
      win as unknown as globalThis.Window,
      {
      onTranslate: async (text) => ({
        ok: true,
        translated: text === "borrow checker" ? "借用检查器" : "译文",
        tokens: 5,
        elapsedMs: 14,
      }),
      onLockTerm: async (source, target) => {
        lockedCalls.push({ source, target });
        const matches = findMatchingTranslatedBlocks(doc, source);
        return { ok: true, retranslatedBlocks: matches.length };
      },
    });
    controller.attach();

    controller.showForSelection({
      text: "borrow checker",
      wordCount: 2,
      rect: { left: 40, top: 60, right: 160, bottom: 82, width: 120, height: 22 },
    });

    expect(controller.isOpen()).toBe(true);
    const host = controller.getHost()!;
    expect(host.classList.contains(SELECTION_POPOVER_CLASS)).toBe(true);
    expect(host.getAttribute("translate")).toBe("no");

    const translated = await controller.translateCurrent();
    expect(translated?.ok).toBe(true);
    expect(translated?.translated).toBe("借用检查器");

    controller.toggleLockForm(true);
    const lockRes = await controller.submitLockTerm("borrow checker", "借用检查器");
    expect(lockRes.ok).toBe(true);
    expect(lockRes.retranslatedBlocks).toBe(1);
    expect(lockedCalls).toEqual([{ source: "borrow checker", target: "借用检查器" }]);

    // Escape key dismisses popover cleanly
    doc.dispatchEvent(new win.KeyboardEvent("keydown", { key: "Escape", bubbles: true }) as unknown as Event);
    expect(controller.isOpen()).toBe(false);
    expect(doc.querySelector(`.${SELECTION_POPOVER_CLASS}`)).toBeNull();

    // Outside mousedown also dismisses popover cleanly
    controller.showForSelection({
      text: "memory safety",
      wordCount: 2,
      rect: { left: 40, top: 60, right: 160, bottom: 82, width: 120, height: 22 },
    });
    expect(controller.isOpen()).toBe(true);
    doc.body.dispatchEvent(new win.MouseEvent("mousedown", { bubbles: true }) as unknown as Event);
    expect(controller.isOpen()).toBe(false);

    controller.detach();
  });
});

describe("Pure-Bun ZIP release packager", () => {
  it("produces a valid spec-compliant ZIP archive with accurate CRC32 and manifest.json", () => {
    const tmp = mkdtempSync(join(tmpdir(), "glossa-zip-test-"));
    try {
      const manifestRaw = readFileSync(MANIFEST_PATH, "utf8");
      writeFileSync(join(tmp, "manifest.json"), manifestRaw);
      writeFileSync(join(tmp, "background.js"), "console.log('glossa');\n".repeat(40));

      const result = packageDistZip(tmp, ZIP_FILENAME);
      expect(result.fileCount).toBe(2);
      expect(result.bytes).toBeGreaterThan(100);

      const zipBytes = new Uint8Array(readFileSync(result.zipPath));
      const view = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);

      // Verify Local File Header signature (PK\x03\x04) and EOCD signature (PK\x05\x06)
      expect(view.getUint32(0, true)).toBe(0x04034b50);
      const eocdOff = zipBytes.length - 22;
      expect(view.getUint32(eocdOff, true)).toBe(0x06054b50);
      expect(view.getUint16(eocdOff + 10, true)).toBe(2);

      // Walk local entries and inflate manifest.json back to verify exact content & CRC32
      let off = 0;
      const decoded = new Map<string, Uint8Array>();
      while (off < view.getUint32(eocdOff + 16, true)) {
        expect(view.getUint32(off, true)).toBe(0x04034b50);
        const method = view.getUint16(off + 8, true);
        const expectedCrc = view.getUint32(off + 14, true);
        const compSize = view.getUint32(off + 18, true);
        const uncompSize = view.getUint32(off + 22, true);
        const nameLen = view.getUint16(off + 26, true);
        const extraLen = view.getUint16(off + 28, true);
        const name = new TextDecoder().decode(zipBytes.subarray(off + 30, off + 30 + nameLen));
        const dataStart = off + 30 + nameLen + extraLen;
        const rawPayload = zipBytes.subarray(dataStart, dataStart + compSize);
        const plain =
          method === 8 ? new Uint8Array(inflateRawSync(rawPayload)) : rawPayload;
        expect(plain.length).toBe(uncompSize);
        expect(crc32(plain)).toBe(expectedCrc);
        decoded.set(name, plain);
        off = dataStart + compSize;
      }

      expect(Array.from(decoded.keys()).sort()).toEqual(["background.js", "manifest.json"]);
      const parsedManifest = JSON.parse(
        new TextDecoder().decode(decoded.get("manifest.json")!),
      ) as Record<string, unknown>;
      expect(parsedManifest.manifest_version).toBe(3);

      // Verify createZipArchive handles empty and small binary entries cleanly
      const smallZip = createZipArchive([{ name: "tiny.bin", data: new Uint8Array([1, 2, 3]) }]);
      expect(new DataView(smallZip.buffer).getUint32(0, true)).toBe(0x04034b50);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
