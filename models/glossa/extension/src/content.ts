import {
  CONTENT_STYLES_CSS,
  createViewportObserver,
  extractTranslatableBlocks,
  findMatchingTranslatedBlocks,
  hasTranslations,
  injectTranslation,
  prioritizeBlocksByViewport,
  restorePage,
  setPageDisplayMode,
  STYLE_ELEMENT_ID,
  type ViewportObserverHandle,
} from "./dom";
import { SelectionPopoverController } from "./selection";
import type {
  BackgroundToContentMessage,
  ContentToBackgroundMessage,
  DisplayMode,
} from "./types";

declare global {
  interface Window {
    __GLOSSA_CONTENT_LOADED__?: boolean;
  }
}

if (!window.__GLOSSA_CONTENT_LOADED__) {
  window.__GLOSSA_CONTENT_LOADED__ = true;

  const blockElements = new Map<string, Element>();
  let currentMode: DisplayMode = "bilingual";
  let viewportObserver: ViewportObserverHandle | null = null;

  const ensureStyles = (): void => {
    if (document.getElementById(STYLE_ELEMENT_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ELEMENT_ID;
    style.textContent = CONTENT_STYLES_CSS;
    (document.head ?? document.documentElement).appendChild(style);
  };

  const popover = new SelectionPopoverController(document, window, {
    onTranslate: (text) =>
      chrome.runtime.sendMessage<
        ContentToBackgroundMessage,
        {
          ok: boolean;
          translated?: string;
          tokens?: number;
          elapsedMs?: number;
          error?: string;
        }
      >({
        target: "background",
        type: "translateSelection",
        text,
      }),
    onLockTerm: (source, targetTerm) =>
      chrome.runtime.sendMessage<
        ContentToBackgroundMessage,
        { ok: boolean; retranslatedBlocks?: number; error?: string }
      >({
        target: "background",
        type: "lockTerm",
        source,
        targetTerm,
      }),
  });
  popover.attach();

  chrome.runtime.onMessage.addListener((raw, _sender, sendResponse) => {
    if (!raw || typeof raw !== "object") return false;
    const msg = raw as BackgroundToContentMessage;
    if (msg.target !== "content") return false;

    if (msg.type === "ping") {
      sendResponse({
        ok: true,
        translated: hasTranslations(document),
        displayMode: currentMode,
      });
      return false;
    }

    if (msg.type === "extractBlocks") {
      ensureStyles();
      currentMode = msg.displayMode;
      viewportObserver?.disconnect();
      viewportObserver = null;

      const extracted = extractTranslatableBlocks(document);
      const { visible, offscreen, ordered } = prioritizeBlocksByViewport(
        extracted,
        window,
        240,
      );

      const payloads = ordered.map((block) => {
        blockElements.set(block.id, block.element);
        return { id: block.id, text: block.text };
      });

      if (offscreen.length > 0) {
        viewportObserver = createViewportObserver(
          document,
          offscreen,
          (blockIds) => {
            void chrome.runtime
              .sendMessage<ContentToBackgroundMessage>({
                target: "background",
                type: "prioritizeBlocks",
                blockIds,
              })
              .catch(() => {});
          },
          { rootMargin: "300px 0px" },
        );
      }

      sendResponse({
        ok: true,
        blocks: payloads,
        visibleCount: visible.length,
        displayMode: currentMode,
      });
      return false;
    }

    if (msg.type === "extractMatchingBlocks") {
      ensureStyles();
      const matched = findMatchingTranslatedBlocks(document, msg.term);
      const payloads = matched.map((block) => {
        blockElements.set(block.id, block.element);
        return { id: block.id, text: block.text };
      });
      sendResponse({
        ok: true,
        blocks: payloads,
      });
      return false;
    }

    if (msg.type === "applyBlock") {
      ensureStyles();
      currentMode = msg.displayMode;
      const el =
        blockElements.get(msg.blockId) ??
        document.querySelector(`[data-glossa-id="${msg.blockId}"]`);
      if (el) {
        viewportObserver?.unobserveElement(el);
        if (msg.translated.trim().length > 0) {
          injectTranslation(el, msg.translated, msg.displayMode, document);
        }
      }
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "setDisplayMode") {
      ensureStyles();
      currentMode = msg.displayMode;
      setPageDisplayMode(document, msg.displayMode);
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "restore") {
      viewportObserver?.disconnect();
      viewportObserver = null;
      popover.dismiss();
      restorePage(document);
      blockElements.clear();
      sendResponse({ ok: true });
      return false;
    }

    return false;
  });
}
