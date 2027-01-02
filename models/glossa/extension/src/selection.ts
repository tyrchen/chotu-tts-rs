import { countEnglishWords, isPredominantlyCjk } from "./dom";

export const SELECTION_POPOVER_HOST_ID = "glossa-selection-popover-host";
export const SELECTION_POPOVER_CLASS = "glossa-selection-popover";

export const MIN_SELECTION_WORDS = 1;
export const MAX_SELECTION_WORDS = 120;

const SELECTION_SKIP_TAGS = new Set([
  "INPUT",
  "TEXTAREA",
  "SELECT",
  "OPTION",
  "PRE",
  "CODE",
  "KBD",
  "SAMP",
  "SCRIPT",
  "STYLE",
  "SVG",
]);

export interface SelectionRect {
  readonly left: number;
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
  readonly width: number;
  readonly height: number;
}

export interface ValidSelection {
  readonly text: string;
  readonly wordCount: number;
  readonly rect: SelectionRect;
}

export interface SelectionTranslateResult {
  readonly ok: boolean;
  readonly translated?: string;
  readonly tokens?: number;
  readonly elapsedMs?: number;
  readonly error?: string;
}

export interface LockTermResult {
  readonly ok: boolean;
  readonly retranslatedBlocks?: number;
  readonly error?: string;
}

export interface SelectionPopoverCallbacks {
  readonly onTranslate: (text: string) => Promise<SelectionTranslateResult>;
  readonly onLockTerm: (source: string, target: string) => Promise<LockTermResult>;
}

const ELEMENT_NODE = 1;

function toElement(node: Node | null): Element | null {
  if (!node) return null;
  if (node.nodeType === ELEMENT_NODE) return node as Element;
  return node.parentElement ?? null;
}

/**
 * Returns `true` if `node` sits inside an input, textarea, code block, contenteditable
 * region, or the Glossa popover itself.
 */
export function isNodeInSelectionSkipZone(node: Node | null): boolean {
  let el = toElement(node);
  while (el) {
    const tag = el.tagName.toUpperCase();
    if (SELECTION_SKIP_TAGS.has(tag)) return true;
    if (el.id === SELECTION_POPOVER_HOST_ID) return true;
    if (el.classList.contains(SELECTION_POPOVER_CLASS)) return true;
    if (el.getAttribute("contenteditable")?.toLowerCase() === "true") return true;
    el = el.parentElement;
  }
  return false;
}

/**
 * Checks whether selected text is eligible English prose (1..120 words, not predominantly CJK).
 */
export function isEligibleSelectionText(rawText: string): boolean {
  const text = rawText.replace(/\s+/g, " ").trim();
  if (!text) return false;
  const totalTokens = text.split(" ").length;
  if (totalTokens < MIN_SELECTION_WORDS || totalTokens > MAX_SELECTION_WORDS) {
    return false;
  }
  const enWords = countEnglishWords(text);
  if (enWords < MIN_SELECTION_WORDS || enWords > MAX_SELECTION_WORDS) {
    return false;
  }
  if (isPredominantlyCjk(text)) return false;
  return true;
}

/**
 * Validates the current DOM Selection and returns normalized text + bounding rect,
 * or `null` if the selection is empty, collapsed, inside an excluded container,
 * or outside the 1..120 word English range.
 */
export function extractValidSelection(selection: Selection | null): ValidSelection | null {
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return null;
  }

  const text = selection.toString().replace(/\s+/g, " ").trim();
  if (!isEligibleSelectionText(text)) return null;

  const range = selection.getRangeAt(0);
  if (
    isNodeInSelectionSkipZone(selection.anchorNode) ||
    isNodeInSelectionSkipZone(selection.focusNode) ||
    isNodeInSelectionSkipZone(range.commonAncestorContainer)
  ) {
    return null;
  }

  const rawRect =
    typeof range.getBoundingClientRect === "function"
      ? range.getBoundingClientRect()
      : { left: 16, top: 16, right: 120, bottom: 36, width: 104, height: 20 };

  return {
    text,
    wordCount: countEnglishWords(text),
    rect: {
      left: rawRect.left,
      top: rawRect.top,
      right: rawRect.right,
      bottom: rawRect.bottom,
      width: rawRect.width,
      height: rawRect.height,
    },
  };
}

/** Clamps the floating popover inside the visible viewport near the selection rect. */
export function computePopoverPosition(
  rect: SelectionRect,
  viewportWidth: number,
  viewportHeight: number,
  popoverWidth = 310,
  popoverHeight = 160,
): { readonly left: number; readonly top: number } {
  const margin = 10;
  const vw = Math.max(320, viewportWidth || 1024);
  const vh = Math.max(240, viewportHeight || 768);

  const preferredLeft = rect.left;
  const left = Math.max(margin, Math.min(preferredLeft, vw - popoverWidth - margin));

  const belowTop = rect.bottom + 8;
  const aboveTop = rect.top - popoverHeight - 8;
  const top =
    belowTop + popoverHeight <= vh - margin
      ? Math.max(margin, belowTop)
      : Math.max(margin, aboveTop);

  return { left: Math.round(left), top: Math.round(top) };
}

const POPOVER_SHADOW_CSS = `
:host {
  all: initial;
  position: fixed;
  z-index: 2147483646;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "PingFang SC", "Microsoft YaHei", sans-serif;
  font-size: 13px;
  line-height: 1.45;
  color-scheme: light dark;
}

.card {
  min-width: 196px;
  max-width: 340px;
  background: #ffffff;
  color: #0f172a;
  border: 1px solid rgba(15, 23, 42, 0.14);
  border-radius: 12px;
  box-shadow: 0 10px 30px rgba(15, 23, 42, 0.16), 0 2px 6px rgba(15, 23, 42, 0.08);
  padding: 8px 10px;
  box-sizing: border-box;
}

@media (prefers-color-scheme: dark) {
  .card {
    background: #171a23;
    color: #f1f5f9;
    border-color: rgba(255, 255, 255, 0.14);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5);
  }
}

.pill-row {
  display: flex;
  align-items: center;
  gap: 6px;
}

.brand-badge {
  width: 22px;
  height: 22px;
  border-radius: 6px;
  background: linear-gradient(135deg, #4f46e5, #0ea5e9);
  color: #ffffff;
  font-size: 12px;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.btn {
  border: 1px solid transparent;
  border-radius: 7px;
  padding: 4px 9px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  line-height: 1.3;
  transition: opacity 120ms ease, background 120ms ease;
}

.btn:disabled {
  opacity: 0.55;
  cursor: wait;
}

.btn-primary {
  background: #4f46e5;
  color: #ffffff;
}

.btn-primary:hover:not(:disabled) {
  background: #4338ca;
}

.btn-ghost {
  background: rgba(79, 70, 229, 0.1);
  color: #4f46e5;
}

@media (prefers-color-scheme: dark) {
  .btn-ghost {
    background: rgba(99, 102, 241, 0.2);
    color: #a5b4fc;
  }
}

.btn-close {
  margin-left: auto;
  border: none;
  background: transparent;
  color: #64748b;
  font-size: 15px;
  line-height: 1;
  padding: 2px 5px;
  border-radius: 5px;
  cursor: pointer;
}

.btn-close:hover {
  background: rgba(100, 116, 139, 0.16);
}

.result-box {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid rgba(100, 116, 139, 0.2);
}

.source-preview {
  font-size: 11px;
  color: #64748b;
  margin: 0 0 4px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.translation-text {
  margin: 0;
  font-size: 13px;
  font-weight: 500;
  word-break: break-word;
}

.meta-row {
  margin-top: 6px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 11px;
  color: #64748b;
}

.lock-form {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid rgba(100, 116, 139, 0.2);
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.input {
  width: 100%;
  box-sizing: border-box;
  padding: 5px 8px;
  border-radius: 7px;
  border: 1px solid rgba(100, 116, 139, 0.3);
  background: transparent;
  color: inherit;
  font-size: 12px;
}

.input:focus {
  outline: none;
  border-color: #4f46e5;
}

.status-note {
  margin: 6px 0 0;
  font-size: 11.5px;
  color: #10b981;
  font-weight: 600;
}

.error-note {
  margin: 6px 0 0;
  font-size: 11.5px;
  color: #ef4444;
}
`;

/** Removes any lingering Glossa selection popover host from `root`. */
export function removeSelectionPopover(root: Document | Element): boolean {
  const host = root.querySelector(`.${SELECTION_POPOVER_CLASS}`);
  if (host?.parentNode) {
    host.parentNode.removeChild(host);
    return true;
  }
  return false;
}

export interface SelectionWindow {
  readonly innerWidth: number;
  readonly innerHeight: number;
  getSelection(): Selection | null;
}

/**
 * Isolated Shadow-DOM floating popover for instant local selection translation
 * and 1-click "Lock Term / 锁定术语" glossary override.
 */
export class SelectionPopoverController {
  private readonly doc: Document;
  private readonly win: SelectionWindow;
  private readonly callbacks: SelectionPopoverCallbacks;

  private host: HTMLElement | null = null;
  private rootNode: ShadowRoot | HTMLElement | null = null;
  private currentSelection: ValidSelection | null = null;
  private currentTranslation = "";
  private lockFormOpen = false;
  private attached = false;

  private translateBtn: HTMLButtonElement | null = null;
  private lockToggleBtn: HTMLButtonElement | null = null;
  private resultBox: HTMLDivElement | null = null;
  private sourcePreview: HTMLParagraphElement | null = null;
  private translationText: HTMLParagraphElement | null = null;
  private metaLabel: HTMLSpanElement | null = null;
  private lockForm: HTMLFormElement | null = null;
  private lockSourceInput: HTMLInputElement | null = null;
  private lockTargetInput: HTMLInputElement | null = null;
  private lockSubmitBtn: HTMLButtonElement | null = null;
  private statusNote: HTMLParagraphElement | null = null;
  private errorNote: HTMLParagraphElement | null = null;

  constructor(doc: Document, win: SelectionWindow, callbacks: SelectionPopoverCallbacks) {
    this.doc = doc;
    this.win = win;
    this.callbacks = callbacks;
  }

  public isOpen(): boolean {
    return this.host !== null && this.host.isConnected;
  }

  public getHost(): HTMLElement | null {
    return this.host;
  }

  public getCurrentText(): string | null {
    return this.currentSelection?.text ?? null;
  }

  public attach(): void {
    if (this.attached) return;
    this.attached = true;
    this.doc.addEventListener("mouseup", this.handleMouseUp);
    this.doc.addEventListener("mousedown", this.handleMouseDown);
    this.doc.addEventListener("keydown", this.handleKeyDown);
  }

  public detach(): void {
    if (!this.attached) return;
    this.attached = false;
    this.doc.removeEventListener("mouseup", this.handleMouseUp);
    this.doc.removeEventListener("mousedown", this.handleMouseDown);
    this.doc.removeEventListener("keydown", this.handleKeyDown);
    this.dismiss();
  }

  public dismiss(): void {
    if (this.host?.parentNode) {
      this.host.parentNode.removeChild(this.host);
    }
    this.host = null;
    this.rootNode = null;
    this.currentSelection = null;
    this.currentTranslation = "";
    this.lockFormOpen = false;
    this.translateBtn = null;
    this.lockToggleBtn = null;
    this.resultBox = null;
    this.sourcePreview = null;
    this.translationText = null;
    this.metaLabel = null;
    this.lockForm = null;
    this.lockSourceInput = null;
    this.lockTargetInput = null;
    this.lockSubmitBtn = null;
    this.statusNote = null;
    this.errorNote = null;
  }

  public showForSelection(selection: ValidSelection): void {
    this.dismiss();
    this.currentSelection = selection;
    this.currentTranslation = "";
    this.lockFormOpen = false;

    const host = this.doc.createElement("div");
    host.id = SELECTION_POPOVER_HOST_ID;
    host.className = SELECTION_POPOVER_CLASS;
    host.setAttribute("translate", "no");

    const pos = computePopoverPosition(
      selection.rect,
      this.win.innerWidth,
      this.win.innerHeight,
    );
    host.style.position = "fixed";
    host.style.left = `${pos.left}px`;
    host.style.top = `${pos.top}px`;
    host.style.zIndex = "2147483646";

    const rootNode: ShadowRoot | HTMLElement =
      typeof host.attachShadow === "function"
        ? host.attachShadow({ mode: "open" })
        : host;

    const styleEl = this.doc.createElement("style");
    styleEl.textContent = POPOVER_SHADOW_CSS;
    rootNode.appendChild(styleEl);

    const card = this.doc.createElement("div");
    card.className = "card";
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-label", "Glossa Selection Translator");

    const pillRow = this.doc.createElement("div");
    pillRow.className = "pill-row";

    const badge = this.doc.createElement("span");
    badge.className = "brand-badge";
    badge.textContent = "译";

    const translateBtn = this.doc.createElement("button");
    translateBtn.type = "button";
    translateBtn.className = "btn btn-primary";
    translateBtn.dataset.action = "translate";
    translateBtn.textContent = "Translate · 翻译";
    translateBtn.addEventListener("click", () => {
      void this.translateCurrent();
    });

    const lockToggleBtn = this.doc.createElement("button");
    lockToggleBtn.type = "button";
    lockToggleBtn.className = "btn btn-ghost";
    lockToggleBtn.dataset.action = "toggle-lock";
    lockToggleBtn.textContent = "Lock Term / 锁定术语";
    lockToggleBtn.addEventListener("click", () => {
      this.toggleLockForm();
    });

    const closeBtn = this.doc.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "btn-close";
    closeBtn.dataset.action = "close";
    closeBtn.setAttribute("aria-label", "Dismiss");
    closeBtn.textContent = "×";
    closeBtn.addEventListener("click", () => this.dismiss());

    pillRow.append(badge, translateBtn, lockToggleBtn, closeBtn);
    card.appendChild(pillRow);

    const resultBox = this.doc.createElement("div");
    resultBox.className = "result-box";
    resultBox.hidden = true;

    const sourcePreview = this.doc.createElement("p");
    sourcePreview.className = "source-preview";
    sourcePreview.textContent = selection.text;

    const translationText = this.doc.createElement("p");
    translationText.className = "translation-text";

    const metaRow = this.doc.createElement("div");
    metaRow.className = "meta-row";
    const metaLabel = this.doc.createElement("span");
    metaLabel.textContent = "100% Local · Glossa";
    metaRow.appendChild(metaLabel);

    resultBox.append(sourcePreview, translationText, metaRow);
    card.appendChild(resultBox);

    const lockForm = this.doc.createElement("form");
    lockForm.className = "lock-form";
    lockForm.hidden = true;

    const lockSourceInput = this.doc.createElement("input");
    lockSourceInput.type = "text";
    lockSourceInput.className = "input";
    lockSourceInput.name = "source";
    lockSourceInput.placeholder = "English term";
    lockSourceInput.value = selection.text;

    const lockTargetInput = this.doc.createElement("input");
    lockTargetInput.type = "text";
    lockTargetInput.className = "input";
    lockTargetInput.name = "target";
    lockTargetInput.placeholder = "中文固定译法";

    const lockSubmitBtn = this.doc.createElement("button");
    lockSubmitBtn.type = "submit";
    lockSubmitBtn.className = "btn btn-primary";
    lockSubmitBtn.dataset.action = "submit-lock";
    lockSubmitBtn.textContent = "Lock Term & Retranslate / 锁定并重译";

    lockForm.append(lockSourceInput, lockTargetInput, lockSubmitBtn);
    lockForm.addEventListener("submit", (e) => {
      e.preventDefault();
      void this.submitLockTerm(lockSourceInput.value, lockTargetInput.value);
    });
    card.appendChild(lockForm);

    const statusNote = this.doc.createElement("p");
    statusNote.className = "status-note";
    statusNote.hidden = true;
    card.appendChild(statusNote);

    const errorNote = this.doc.createElement("p");
    errorNote.className = "error-note";
    errorNote.hidden = true;
    card.appendChild(errorNote);

    rootNode.appendChild(card);
    (this.doc.body ?? this.doc.documentElement).appendChild(host);

    this.host = host;
    this.rootNode = rootNode;
    this.translateBtn = translateBtn;
    this.lockToggleBtn = lockToggleBtn;
    this.resultBox = resultBox;
    this.sourcePreview = sourcePreview;
    this.translationText = translationText;
    this.metaLabel = metaLabel;
    this.lockForm = lockForm;
    this.lockSourceInput = lockSourceInput;
    this.lockTargetInput = lockTargetInput;
    this.lockSubmitBtn = lockSubmitBtn;
    this.statusNote = statusNote;
    this.errorNote = errorNote;
  }

  public toggleLockForm(forceOpen?: boolean): void {
    if (!this.lockForm) return;
    this.lockFormOpen = forceOpen ?? !this.lockFormOpen;
    this.lockForm.hidden = !this.lockFormOpen;
    if (this.lockFormOpen && this.lockTargetInput) {
      if (!this.lockTargetInput.value && this.currentTranslation) {
        this.lockTargetInput.value = this.currentTranslation;
      }
      this.lockTargetInput.focus();
    }
  }

  public async translateCurrent(): Promise<SelectionTranslateResult | null> {
    if (!this.currentSelection || !this.translateBtn) return null;
    const text = this.currentSelection.text;

    this.translateBtn.disabled = true;
    this.translateBtn.textContent = "Translating…";
    if (this.errorNote) {
      this.errorNote.hidden = true;
      this.errorNote.textContent = "";
    }

    try {
      const res = await this.callbacks.onTranslate(text);
      if (!this.isOpen() || this.currentSelection?.text !== text) return res;

      this.translateBtn.disabled = false;
      this.translateBtn.textContent = "Retranslate · 重译";

      if (res.ok && res.translated) {
        this.currentTranslation = res.translated;
        if (this.resultBox) this.resultBox.hidden = false;
        if (this.sourcePreview) this.sourcePreview.textContent = text;
        if (this.translationText) this.translationText.textContent = res.translated;
        if (this.metaLabel) {
          const ms =
            typeof res.elapsedMs === "number" ? ` · ${Math.round(res.elapsedMs)} ms` : "";
          this.metaLabel.textContent = `100% Local · Glossa${ms}`;
        }
        if (this.lockTargetInput && !this.lockTargetInput.value) {
          this.lockTargetInput.value = res.translated;
        }
      } else {
        if (this.errorNote) {
          this.errorNote.hidden = false;
          this.errorNote.textContent = res.error || "Translation failed.";
        }
      }
      return res;
    } catch (err) {
      if (this.translateBtn) {
        this.translateBtn.disabled = false;
        this.translateBtn.textContent = "Translate · 翻译";
      }
      const message = err instanceof Error ? err.message : String(err);
      if (this.errorNote) {
        this.errorNote.hidden = false;
        this.errorNote.textContent = message;
      }
      return { ok: false, error: message };
    }
  }

  public async submitLockTerm(source: string, target: string): Promise<LockTermResult> {
    const cleanSource = source.replace(/\s+/g, " ").trim();
    const cleanTarget = target.replace(/\s+/g, " ").trim();
    if (!cleanSource || !cleanTarget) {
      const msg = "Please enter both English term and Chinese gloss.";
      if (this.errorNote) {
        this.errorNote.hidden = false;
        this.errorNote.textContent = msg;
      }
      return { ok: false, error: msg };
    }

    if (this.lockSubmitBtn) this.lockSubmitBtn.disabled = true;
    if (this.errorNote) this.errorNote.hidden = true;

    try {
      const res = await this.callbacks.onLockTerm(cleanSource, cleanTarget);
      if (!this.isOpen()) return res;

      if (this.lockSubmitBtn) this.lockSubmitBtn.disabled = false;
      if (res.ok) {
        if (this.statusNote) {
          const count = res.retranslatedBlocks ?? 0;
          this.statusNote.hidden = false;
          this.statusNote.textContent =
            count > 0
              ? `Locked "${cleanSource}" → ${cleanTarget} (${count} blocks retranslating)`
              : `Locked "${cleanSource}" → ${cleanTarget}`;
        }
        if (this.lockForm) {
          this.lockForm.hidden = true;
          this.lockFormOpen = false;
        }
      } else if (this.errorNote) {
        this.errorNote.hidden = false;
        this.errorNote.textContent = res.error || "Failed to lock term.";
      }
      return res;
    } catch (err) {
      if (this.lockSubmitBtn) this.lockSubmitBtn.disabled = false;
      const message = err instanceof Error ? err.message : String(err);
      if (this.errorNote) {
        this.errorNote.hidden = false;
        this.errorNote.textContent = message;
      }
      return { ok: false, error: message };
    }
  }

  public getShadowRoot(): ShadowRoot | HTMLElement | null {
    return this.rootNode;
  }

  private readonly handleMouseUp = (event: MouseEvent): void => {
    if (this.isEventInsidePopover(event)) return;
    const valid = extractValidSelection(this.win.getSelection());
    if (valid) {
      this.showForSelection(valid);
    }
  };

  private readonly handleMouseDown = (event: MouseEvent): void => {
    if (!this.isOpen()) return;
    if (!this.isEventInsidePopover(event)) {
      this.dismiss();
    }
  };

  private readonly handleKeyDown = (event: KeyboardEvent): void => {
    if (event.key === "Escape" && this.isOpen()) {
      this.dismiss();
    }
  };

  private isEventInsidePopover(event: Event): boolean {
    if (!this.host) return false;
    if (typeof event.composedPath === "function") {
      if (event.composedPath().includes(this.host)) return true;
    }
    const target = event.target as Node | null;
    if (!target) return false;
    return target === this.host || this.host.contains(target);
  }
}
