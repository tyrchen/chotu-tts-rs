import type { DisplayMode } from "./types";

export const MAIN_CONTENT_SELECTOR = 'article, main, [role="main"]';

export const BLOCK_TAG_NAMES = new Set([
  "P",
  "LI",
  "H1",
  "H2",
  "H3",
  "H4",
  "BLOCKQUOTE",
  "FIGCAPTION",
  "TD",
  "TH",
]);

export const SKIP_TAG_NAMES = new Set([
  "PRE",
  "CODE",
  "KBD",
  "SAMP",
  "TIME",
  "SCRIPT",
  "STYLE",
  "NOSCRIPT",
  "SVG",
  "CANVAS",
  "TEXTAREA",
  "INPUT",
  "SELECT",
  "NAV",
  "FOOTER",
]);

export const INLINE_SKIP_TAG_NAMES = new Set([
  "PRE",
  "KBD",
  "SAMP",
  "TIME",
  "SCRIPT",
  "STYLE",
  "NOSCRIPT",
  "SVG",
  "CANVAS",
  "TEXTAREA",
  "INPUT",
  "SELECT",
  "NAV",
  "FOOTER",
]);

/**
 * Site-aware class exclusions: `.notranslate`, Glossa UI elements, GitHub code/diff
 * containers, and Hacker News metadata blocks.
 */
export const SKIP_CLASS_NAMES = new Set([
  "glossa-zh-block",
  "glossa-selection-popover",
  "notranslate",
  // GitHub code & diff containers
  "blob-code",
  "blob-num",
  "react-code-text",
  "diff-line-number",
  "js-file-line-container",
  // Hacker News metadata
  "subtext",
  "rank",
  "score",
  "sitebit",
  "votelinks",
]);

const NESTED_CONTAINER_TAGS = new Set([
  "P",
  "LI",
  "H1",
  "H2",
  "H3",
  "H4",
  "BLOCKQUOTE",
  "FIGCAPTION",
  "TD",
  "TH",
  "UL",
  "OL",
  "TABLE",
  "ARTICLE",
  "SECTION",
]);

/** Elements where inserting a sibling `<span>` would break HTML list/table structure. */
const INSIDE_PLACEMENT_TAGS = new Set(["LI", "TD", "TH"]);

export const TRANSLATION_CLASS = "glossa-zh-block";
export const ORIG_HIDDEN_CLASS = "glossa-orig-hidden";
export const REPLACE_HOST_CLASS = "glossa-replace-host";
export const STYLE_ELEMENT_ID = "glossa-extension-styles";

export const ATTR_BLOCK_ID = "data-glossa-id";
export const ATTR_ORIG_STYLE = "data-glossa-orig";
export const ATTR_MODE = "data-glossa-mode";
export const ATTR_TRANSLATED = "data-glossa-translated";
export const ATTR_FOR = "data-glossa-for";
export const ATTR_PLACEMENT = "data-glossa-placement";

export const MIN_ENGLISH_WORDS = 3;

export interface ExtractedBlock {
  readonly id: string;
  readonly element: Element;
  readonly text: string;
}

const ELEMENT_NODE = 1;
const TEXT_NODE = 3;

/** Wraps inline code content in Markdown backticks so Glossa's Markdown shield keeps it verbatim. */
export function wrapInlineCode(codeText: string): string {
  const normalized = codeText.replace(/\s+/g, " ").trim();
  if (!normalized) return "";
  // Choose a fence longer than any consecutive backtick run inside the code snippet.
  let maxRun = 0;
  let currentRun = 0;
  for (let i = 0; i < normalized.length; i += 1) {
    if (normalized.charCodeAt(i) === 96 /* '`' */) {
      currentRun += 1;
      if (currentRun > maxRun) maxRun = currentRun;
    } else {
      currentRun = 0;
    }
  }
  const fence = "`".repeat(maxRun + 1);
  const needsSpacePadding =
    normalized.startsWith("`") || normalized.endsWith("`");
  return needsSpacePadding
    ? `${fence} ${normalized} ${fence}`
    : `${fence}${normalized}${fence}`;
}

/** Strips Markdown inline backtick spans before counting natural-language English prose words. */
export function stripBacktickSpans(text: string): string {
  return text.replace(/(`+)([\s\S]*?)\1/g, " ");
}

/** Counts English words (ASCII Latin tokens) in prose outside inline code spans. */
export function countEnglishWords(text: string): number {
  const proseOnly = stripBacktickSpans(text);
  const matches = proseOnly.match(/\b[A-Za-z][A-Za-z0-9'-]*\b/g);
  return matches ? matches.length : 0;
}

/** Returns `true` if `text` is predominantly CJK (already Chinese/Japanese/Korean). */
export function isPredominantlyCjk(text: string): boolean {
  const proseOnly = stripBacktickSpans(text);
  const cjk = proseOnly.match(/[\u4e00-\u9fff\u3400-\u4dbf]/g)?.length ?? 0;
  const latin = proseOnly.match(/[A-Za-z]/g)?.length ?? 0;
  return cjk >= 6 && cjk * 2 > latin;
}

function hasSkipClass(el: Element): boolean {
  for (let i = 0; i < el.classList.length; i += 1) {
    if (SKIP_CLASS_NAMES.has(el.classList[i]!)) return true;
  }
  return false;
}

/** Checks whether an element itself is strictly excluded from translation. */
export function isExcludedElement(el: Element): boolean {
  const tag = el.tagName.toUpperCase();
  if (SKIP_TAG_NAMES.has(tag)) return true;
  if (hasSkipClass(el)) return true;
  if (el.getAttribute("translate")?.toLowerCase() === "no") return true;
  if (el.getAttribute("contenteditable")?.toLowerCase() === "true") return true;
  if (el.hasAttribute("hidden") || el.getAttribute("aria-hidden") === "true") return true;
  const styleAttr = el.getAttribute("style");
  if (styleAttr && /(?:^|;)\s*display\s*:\s*none\b/i.test(styleAttr)) return true;
  return false;
}

/** Checks whether `el` or any of its ancestors is strictly excluded. */
export function hasExcludedAncestor(el: Element, stopAt?: Element | null): boolean {
  let cur: Element | null = el;
  while (cur) {
    if (isExcludedElement(cur)) return true;
    if (stopAt && cur === stopAt) break;
    cur = cur.parentElement;
  }
  return false;
}

function isAlreadyTranslated(el: Element): boolean {
  if (el.hasAttribute(ATTR_TRANSLATED)) return true;
  const next = el.nextElementSibling;
  if (next && next.classList.contains(TRANSLATION_CLASS)) return true;
  if (INSIDE_PLACEMENT_TAGS.has(el.tagName.toUpperCase())) {
    for (let i = 0; i < el.children.length; i += 1) {
      if (el.children[i]?.classList.contains(TRANSLATION_CLASS)) return true;
    }
  }
  return false;
}

/**
 * Serializes a candidate prose element into shielded Markdown text:
 * - Preserves inline `<code>` spans wrapped in backticks for Glossa's Markdown shield.
 * - Strictly skips `<pre>`, `<kbd>`, `<samp>`, `<script>`, `<style>`, `<svg>`, `<nav>`,
 *   `<footer>`, `[contenteditable="true"]`, `[translate="no"]`, and `.glossa-zh-block`.
 * - Stops at nested block containers (`<p>`, `<ul>`, `<ol>`, `<blockquote>`, etc.) so parent
 *   `<li>`/`<blockquote>` nodes do not duplicate their child blocks.
 */
export function extractShieldedText(el: Element): string {
  const parts: string[] = [];

  const walk = (node: Node, isRoot: boolean): void => {
    if (node.nodeType === TEXT_NODE) {
      const val = node.nodeValue ?? "";
      if (val) parts.push(val);
      return;
    }
    if (node.nodeType !== ELEMENT_NODE) return;

    const childEl = node as Element;
    const tag = childEl.tagName.toUpperCase();

    if (!isRoot) {
      if (hasSkipClass(childEl)) return;
      if (childEl.getAttribute("translate")?.toLowerCase() === "no") return;
      if (childEl.getAttribute("contenteditable")?.toLowerCase() === "true") return;
      if (childEl.hasAttribute("hidden") || childEl.getAttribute("aria-hidden") === "true") {
        return;
      }

      if (tag === "CODE") {
        const shielded = wrapInlineCode(childEl.textContent ?? "");
        if (shielded) parts.push(shielded);
        return;
      }

      if (INLINE_SKIP_TAG_NAMES.has(tag)) return;

      if (NESTED_CONTAINER_TAGS.has(tag)) {
        return;
      }

      if (tag === "BR") {
        parts.push(" ");
        return;
      }
    }

    const children = childEl.childNodes;
    for (let i = 0; i < children.length; i += 1) {
      walk(children[i]!, false);
    }
  };

  walk(el, true);
  return parts.join("").replace(/\s+/g, " ").trim();
}

/**
 * Selects top-level content roots (`article, main, [role="main"]`), deduplicating
 * nested containers, and falls back to `doc.body` when none exist or contain prose.
 */
export function findContentRoots(root: Document | Element): Element[] {
  const matches = Array.from(root.querySelectorAll(MAIN_CONTENT_SELECTOR));
  const filtered = matches.filter((el) => {
    if (hasExcludedAncestor(el)) return false;
    // Drop nested matches (e.g., `<article>` inside `<main>`) so we traverse once.
    return !matches.some((other) => other !== el && other.contains(el));
  });
  if (filtered.length > 0) return filtered;

  if ("body" in root && root.body) {
    return [root.body];
  }
  return [root as Element];
}

function collectBlocksFromRoots(roots: readonly Element[]): ExtractedBlock[] {
  const blocks: ExtractedBlock[] = [];
  const seen = new Set<Element>();
  let nextIdx = 1;

  const visit = (el: Element): void => {
    if (seen.has(el)) return;
    if (isExcludedElement(el)) return;

    const tag = el.tagName.toUpperCase();
    if (BLOCK_TAG_NAMES.has(tag)) {
      if (!isAlreadyTranslated(el)) {
        const text = extractShieldedText(el);
        if (
          text.length > 0 &&
          countEnglishWords(text) >= MIN_ENGLISH_WORDS &&
          !isPredominantlyCjk(text)
        ) {
          seen.add(el);
          const existingId = el.getAttribute(ATTR_BLOCK_ID);
          const id = existingId || `glossa-b-${nextIdx++}`;
          el.setAttribute(ATTR_BLOCK_ID, id);
          blocks.push({ id, element: el, text });
        }
      }
    }

    const children = el.children;
    for (let i = 0; i < children.length; i += 1) {
      visit(children[i]!);
    }
  };

  for (const r of roots) {
    visit(r);
  }
  return blocks;
}

/**
 * Walks main/article content (falling back to `document.body`) and returns all
 * eligible untranslated English prose blocks (`>= 3` English words) with inline
 * `<code>` shielded as Markdown backtick spans.
 */
export function extractTranslatableBlocks(root: Document | Element): ExtractedBlock[] {
  const roots = findContentRoots(root);
  const blocks = collectBlocksFromRoots(roots);
  if (blocks.length > 0) return blocks;

  // Fallback to `document.body` when a semantic `<main>`/`<article>` exists but has no prose.
  if ("body" in root && root.body && !roots.includes(root.body)) {
    return collectBlocksFromRoots([root.body]);
  }
  return [];
}

export interface ViewportPartition {
  readonly visible: ExtractedBlock[];
  readonly offscreen: ExtractedBlock[];
  readonly ordered: ExtractedBlock[];
}

export interface ViewportMetrics {
  readonly innerHeight?: number;
  readonly innerWidth?: number;
}

/**
 * Partitions extracted blocks so elements currently inside or near the viewport translate
 * first, while offscreen blocks follow in reading order (below viewport first, then above).
 * Gracefully falls back to original DOM order when no layout geometry is available
 * (e.g., headless `happy-dom` without mocked bounding rects).
 */
export function prioritizeBlocksByViewport(
  blocks: readonly ExtractedBlock[],
  viewport?: ViewportMetrics | null,
  marginPx = 240,
): ViewportPartition {
  if (blocks.length === 0) {
    return { visible: [], offscreen: [], ordered: [] };
  }

  const vh =
    viewport && typeof viewport.innerHeight === "number" && viewport.innerHeight > 0
      ? viewport.innerHeight
      : 900;

  interface Measured {
    readonly block: ExtractedBlock;
    readonly index: number;
    readonly top: number;
    readonly bottom: number;
    readonly hasGeometry: boolean;
  }

  const measured: Measured[] = blocks.map((block, index) => {
    if (typeof block.element.getBoundingClientRect !== "function") {
      return { block, index, top: 0, bottom: 0, hasGeometry: false };
    }
    const r = block.element.getBoundingClientRect();
    const hasGeometry =
      r.width !== 0 || r.height !== 0 || r.top !== 0 || r.bottom !== 0;
    return { block, index, top: r.top, bottom: r.bottom, hasGeometry };
  });

  if (!measured.some((m) => m.hasGeometry)) {
    const ordered = [...blocks];
    return { visible: ordered, offscreen: [], ordered };
  }

  const visibleMeasured: Measured[] = [];
  const belowMeasured: Measured[] = [];
  const aboveMeasured: Measured[] = [];

  for (const m of measured) {
    if (!m.hasGeometry) {
      belowMeasured.push(m);
      continue;
    }
    if (m.bottom >= -marginPx && m.top <= vh + marginPx) {
      visibleMeasured.push(m);
    } else if (m.top > vh + marginPx) {
      belowMeasured.push(m);
    } else {
      aboveMeasured.push(m);
    }
  }

  visibleMeasured.sort((a, b) => a.top - b.top || a.index - b.index);
  belowMeasured.sort((a, b) => a.index - b.index);
  aboveMeasured.sort((a, b) => a.index - b.index);

  const visible = visibleMeasured.map((m) => m.block);
  const offscreen = [...belowMeasured, ...aboveMeasured].map((m) => m.block);
  return {
    visible,
    offscreen,
    ordered: [...visible, ...offscreen],
  };
}

const rootCleanups = new WeakMap<object, Set<() => void>>();

function cleanupKeyFor(root: Document | Element): object {
  if ("ownerDocument" in root && root.ownerDocument) {
    return root.ownerDocument;
  }
  return root;
}

/** Registers a cleanup callback (such as disconnecting an IntersectionObserver) for `root`. */
export function registerRootCleanup(root: Document | Element, cleanup: () => void): () => void {
  const key = cleanupKeyFor(root);
  let set = rootCleanups.get(key);
  if (!set) {
    set = new Set();
    rootCleanups.set(key, set);
  }
  set.add(cleanup);
  return () => {
    set?.delete(cleanup);
  };
}

/** Runs and clears all registered observer/resource cleanups associated with `root`. */
export function disconnectRootObservers(root: Document | Element): number {
  let ran = 0;
  const keys = new Set<object>([root, cleanupKeyFor(root)]);
  for (const key of keys) {
    const set = rootCleanups.get(key);
    if (!set || set.size === 0) continue;
    for (const fn of Array.from(set)) {
      try {
        fn();
      } catch {
        // Never break restorePage if a custom observer throws on disconnect.
      }
      ran += 1;
    }
    set.clear();
  }
  return ran;
}

export interface ViewportObserverHandle {
  readonly disconnect: () => void;
  readonly unobserveElement: (el: Element) => void;
  readonly pendingCount: () => number;
  readonly isActive: () => boolean;
}

export interface ViewportObserverOptions {
  readonly rootMargin?: string;
  readonly ObserverCtor?: typeof IntersectionObserver;
}

/**
 * Observes offscreen blocks with `IntersectionObserver` so scrolling immediately promotes
 * newly-visible blocks. Automatically registers disconnect cleanup with `restorePage(root)`.
 * Falls back gracefully to a no-op handle when `IntersectionObserver` is unavailable.
 */
export function createViewportObserver(
  root: Document | Element,
  offscreenBlocks: readonly ExtractedBlock[],
  onVisible: (blockIds: string[]) => void,
  options: ViewportObserverOptions = {},
): ViewportObserverHandle {
  const Ctor =
    options.ObserverCtor ??
    (typeof IntersectionObserver !== "undefined" ? IntersectionObserver : undefined);

  if (!Ctor || offscreenBlocks.length === 0) {
    return {
      disconnect: () => {},
      unobserveElement: () => {},
      pendingCount: () => 0,
      isActive: () => false,
    };
  }

  const elToId = new Map<Element, string>();
  let active = true;

  const observer = new Ctor(
    (entries) => {
      if (!active) return;
      const becameVisible: string[] = [];
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const id = elToId.get(entry.target);
        if (!id) continue;
        elToId.delete(entry.target);
        observer.unobserve(entry.target);
        becameVisible.push(id);
      }
      if (becameVisible.length > 0) {
        onVisible(becameVisible);
      }
      if (elToId.size === 0) {
        disconnect();
      }
    },
    { rootMargin: options.rootMargin ?? "300px 0px" },
  );

  let unregister: (() => void) | null = null;
  const disconnect = (): void => {
    if (!active) return;
    active = false;
    elToId.clear();
    observer.disconnect();
    unregister?.();
    unregister = null;
  };

  unregister = registerRootCleanup(root, disconnect);

  for (const block of offscreenBlocks) {
    elToId.set(block.element, block.id);
    observer.observe(block.element);
  }

  return {
    disconnect,
    unobserveElement: (el: Element) => {
      if (!active) return;
      if (elToId.delete(el)) {
        observer.unobserve(el);
        if (elToId.size === 0) {
          disconnect();
        }
      }
    },
    pendingCount: () => elToId.size,
    isActive: () => active,
  };
}

/**
 * Finds already-translated blocks inside `root` whose shielded source text matches `term`
 * (case-insensitive) so locking a glossary term can re-translate them immediately.
 */
export function findMatchingTranslatedBlocks(
  root: Document | Element,
  term: string,
): ExtractedBlock[] {
  const needle = term.replace(/\s+/g, " ").trim().toLowerCase();
  if (!needle) return [];

  const translatedEls = Array.from(root.querySelectorAll(`[${ATTR_TRANSLATED}]`));
  const matched: ExtractedBlock[] = [];
  for (const el of translatedEls) {
    const id = el.getAttribute(ATTR_BLOCK_ID);
    if (!id) continue;
    const text = extractShieldedText(el);
    if (text.toLowerCase().includes(needle)) {
      matched.push({ id, element: el, text });
    }
  }
  return matched;
}

/**
 * Safely populates a translation container from translated text, turning inline
 * backtick code spans back into `<code>` elements without using `innerHTML`.
 */
function populateTranslatedContent(container: Element, translatedText: string, doc: Document): void {
  while (container.firstChild) {
    container.removeChild(container.firstChild);
  }

  const codePattern = /(`+)([^`][\s\S]*?)\1/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = codePattern.exec(translatedText)) !== null) {
    if (match.index > lastIndex) {
      container.appendChild(doc.createTextNode(translatedText.slice(lastIndex, match.index)));
    }
    const codeEl = doc.createElement("code");
    codeEl.className = "glossa-inline-code";
    codeEl.textContent = match[2]!.trim();
    container.appendChild(codeEl);
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < translatedText.length) {
    container.appendChild(doc.createTextNode(translatedText.slice(lastIndex)));
  }
}

function findInjectedSpan(el: Element, blockId: string): Element | null {
  const next = el.nextElementSibling;
  if (
    next &&
    next.classList.contains(TRANSLATION_CLASS) &&
    next.getAttribute(ATTR_FOR) === blockId
  ) {
    return next;
  }
  for (let i = 0; i < el.children.length; i += 1) {
    const child = el.children[i]!;
    if (
      child.classList.contains(TRANSLATION_CLASS) &&
      child.getAttribute(ATTR_FOR) === blockId
    ) {
      return child;
    }
  }
  return null;
}

function removeGlossaClasses(el: Element): void {
  el.classList.remove(ORIG_HIDDEN_CLASS);
  el.classList.remove(REPLACE_HOST_CLASS);
  if (el.hasAttribute("class") && el.getAttribute("class")?.trim() === "") {
    el.removeAttribute("class");
  }
}

function applyModeToElement(
  el: Element,
  span: Element,
  mode: DisplayMode,
  placement: "after" | "inside",
): void {
  el.setAttribute(ATTR_MODE, mode);
  span.setAttribute(ATTR_MODE, mode);

  // Record the original inline `style` attribute once before any visibility mutation.
  if (!el.hasAttribute(ATTR_ORIG_STYLE)) {
    el.setAttribute(ATTR_ORIG_STYLE, el.getAttribute("style") ?? "");
  }

  if (mode === "replace") {
    span.classList.remove("glossa-zh-bilingual");
    span.classList.add("glossa-zh-replace");
    if (placement === "after") {
      el.classList.add(ORIG_HIDDEN_CLASS);
      (el as HTMLElement).style.display = "none";
    } else {
      el.classList.add(REPLACE_HOST_CLASS);
    }
  } else {
    span.classList.remove("glossa-zh-replace");
    span.classList.add("glossa-zh-bilingual");
    removeGlossaClasses(el);
    const origStyle = el.getAttribute(ATTR_ORIG_STYLE) ?? "";
    if (origStyle) {
      el.setAttribute("style", origStyle);
    } else {
      el.removeAttribute("style");
    }
  }
}

/**
 * Injects or updates a Chinese translation block for `el` in `"bilingual"` or `"replace"` mode.
 * Preserves original element visibility metadata in `data-glossa-orig` for 1-click restore.
 */
export function injectTranslation(
  el: Element,
  translatedText: string,
  mode: DisplayMode,
  doc?: Document,
): Element {
  const ownerDoc = doc ?? el.ownerDocument;
  if (!ownerDoc) {
    throw new Error("Element has no ownerDocument");
  }

  const blockId = el.getAttribute(ATTR_BLOCK_ID) || `glossa-b-${Math.random().toString(36).slice(2, 9)}`;
  el.setAttribute(ATTR_BLOCK_ID, blockId);
  el.setAttribute(ATTR_TRANSLATED, "1");

  const placement: "after" | "inside" = INSIDE_PLACEMENT_TAGS.has(el.tagName.toUpperCase())
    ? "inside"
    : "after";

  let span = findInjectedSpan(el, blockId);
  if (!span) {
    span = ownerDoc.createElement("span");
    span.className = TRANSLATION_CLASS;
    span.setAttribute(ATTR_FOR, blockId);
    span.setAttribute(ATTR_PLACEMENT, placement);
    span.setAttribute("data-glossa-tag", el.tagName.toLowerCase());
    span.setAttribute("translate", "no");
    span.setAttribute("lang", "zh-CN");

    if (placement === "after") {
      if (typeof el.insertAdjacentElement === "function") {
        el.insertAdjacentElement("afterend", span);
      } else if (el.parentNode) {
        el.parentNode.insertBefore(span, el.nextSibling);
      }
    } else {
      // Insert before any nested list inside `<li>` so sub-items stay below the parent's translation.
      let insertBeforeNode: Element | null = null;
      if (el.tagName.toUpperCase() === "LI") {
        for (let i = 0; i < el.children.length; i += 1) {
          const c = el.children[i]!;
          const ct = c.tagName.toUpperCase();
          if (ct === "UL" || ct === "OL") {
            insertBeforeNode = c;
            break;
          }
        }
      }
      if (insertBeforeNode) {
        el.insertBefore(span, insertBeforeNode);
      } else {
        el.appendChild(span);
      }
    }
  }

  populateTranslatedContent(span, translatedText, ownerDoc);
  applyModeToElement(el, span, mode, placement);
  return span;
}

/** Switches all already-translated blocks inside `root` between `"bilingual"` and `"replace"`. */
export function setPageDisplayMode(root: Document | Element, mode: DisplayMode): number {
  const translatedEls = Array.from(root.querySelectorAll(`[${ATTR_TRANSLATED}]`));
  let updated = 0;
  for (const el of translatedEls) {
    const blockId = el.getAttribute(ATTR_BLOCK_ID);
    if (!blockId) continue;
    const span = findInjectedSpan(el, blockId);
    if (!span) continue;
    const placement =
      span.getAttribute(ATTR_PLACEMENT) === "inside" ? "inside" : "after";
    applyModeToElement(el, span, mode, placement);
    updated += 1;
  }
  return updated;
}

/**
 * Idempotently removes all Glossa-injected translation nodes, disconnects any active
 * `IntersectionObserver` instances registered for `root`, removes any active selection
 * popover, and restores every element's original visibility, inline style, and attributes.
 */
export function restorePage(root: Document | Element): number {
  disconnectRootObservers(root);

  const popovers = Array.from(root.querySelectorAll(".glossa-selection-popover"));
  for (const popover of popovers) {
    popover.parentNode?.removeChild(popover);
  }

  const injected = Array.from(root.querySelectorAll(`.${TRANSLATION_CLASS}`));
  for (const node of injected) {
    node.parentNode?.removeChild(node);
  }

  const marked = Array.from(
    root.querySelectorAll(
      `[${ATTR_TRANSLATED}], [${ATTR_ORIG_STYLE}], [${ATTR_BLOCK_ID}], [${ATTR_MODE}]`,
    ),
  );
  for (const el of marked) {
    if (el.hasAttribute(ATTR_ORIG_STYLE)) {
      const origStyle = el.getAttribute(ATTR_ORIG_STYLE) ?? "";
      if (origStyle) {
        el.setAttribute("style", origStyle);
      } else {
        el.removeAttribute("style");
      }
    }
    removeGlossaClasses(el);
    el.removeAttribute(ATTR_ORIG_STYLE);
    el.removeAttribute(ATTR_TRANSLATED);
    el.removeAttribute(ATTR_MODE);
    el.removeAttribute(ATTR_BLOCK_ID);
  }

  return injected.length;
}

/** Returns `true` if the document/root currently contains any Glossa translation nodes. */
export function hasTranslations(root: Document | Element): boolean {
  return root.querySelector(`.${TRANSLATION_CLASS}`) !== null;
}

/** Minimal, theme-adaptive CSS injected once into translated pages. */
export const CONTENT_STYLES_CSS = `
.${TRANSLATION_CLASS} {
  display: block;
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
  line-height: 1.65;
  letter-spacing: 0.01em;
  word-break: break-word;
}

.${TRANSLATION_CLASS}.glossa-zh-bilingual {
  margin-top: 0.35em;
  margin-bottom: 0.75em;
  padding: 0.25em 0.75em;
  border-left: 2.5px solid rgba(79, 70, 229, 0.55);
  background: rgba(79, 70, 229, 0.045);
  border-radius: 0 6px 6px 0;
  font-size: 0.94em;
  opacity: 0.92;
}

.${TRANSLATION_CLASS}.glossa-zh-replace {
  margin-top: 0.2em;
  margin-bottom: 0.75em;
  padding: 0;
  border: none;
  background: transparent;
  font-size: inherit;
  opacity: 1;
}

.${TRANSLATION_CLASS}[data-glossa-tag="h1"] { font-size: 1.75em; font-weight: 700; line-height: 1.3; }
.${TRANSLATION_CLASS}[data-glossa-tag="h2"] { font-size: 1.4em; font-weight: 650; line-height: 1.35; }
.${TRANSLATION_CLASS}[data-glossa-tag="h3"] { font-size: 1.18em; font-weight: 600; line-height: 1.4; }
.${TRANSLATION_CLASS}[data-glossa-tag="h4"] { font-size: 1.05em; font-weight: 600; line-height: 1.45; }

.${TRANSLATION_CLASS}.glossa-zh-bilingual[data-glossa-tag="h1"],
.${TRANSLATION_CLASS}.glossa-zh-bilingual[data-glossa-tag="h2"],
.${TRANSLATION_CLASS}.glossa-zh-bilingual[data-glossa-tag="h3"],
.${TRANSLATION_CLASS}.glossa-zh-bilingual[data-glossa-tag="h4"] {
  font-size: 0.98em;
  font-weight: 550;
}

.${TRANSLATION_CLASS} .glossa-inline-code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.88em;
  padding: 0.1em 0.35em;
  border-radius: 4px;
  background: rgba(127, 127, 127, 0.14);
}

.${ORIG_HIDDEN_CLASS} {
  display: none !important;
}

.${REPLACE_HOST_CLASS} {
  font-size: 0 !important;
  line-height: 0 !important;
}

.${REPLACE_HOST_CLASS} > *:not(.${TRANSLATION_CLASS}):not(ul):not(ol) {
  display: none !important;
}

.${REPLACE_HOST_CLASS} > .${TRANSLATION_CLASS} {
  font-size: 1rem;
  line-height: 1.65;
}
`;
