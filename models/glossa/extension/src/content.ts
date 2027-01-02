import {
  CONTENT_STYLES_CSS,
  extractTranslatableBlocks,
  hasTranslations,
  injectTranslation,
  restorePage,
  setPageDisplayMode,
  STYLE_ELEMENT_ID,
} from "./dom";
import type { BackgroundToContentMessage, DisplayMode } from "./types";

declare global {
  interface Window {
    __GLOSSA_CONTENT_LOADED__?: boolean;
  }
}

if (!window.__GLOSSA_CONTENT_LOADED__) {
  window.__GLOSSA_CONTENT_LOADED__ = true;

  const blockElements = new Map<string, Element>();
  let currentMode: DisplayMode = "bilingual";

  const ensureStyles = (): void => {
    if (document.getElementById(STYLE_ELEMENT_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ELEMENT_ID;
    style.textContent = CONTENT_STYLES_CSS;
    (document.head ?? document.documentElement).appendChild(style);
  };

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
      const extracted = extractTranslatableBlocks(document);
      const payloads = extracted.map((block) => {
        blockElements.set(block.id, block.element);
        return { id: block.id, text: block.text };
      });
      sendResponse({
        ok: true,
        blocks: payloads,
        displayMode: currentMode,
      });
      return false;
    }

    if (msg.type === "applyBlock") {
      ensureStyles();
      currentMode = msg.displayMode;
      const el =
        blockElements.get(msg.blockId) ??
        document.querySelector(`[data-glossa-id="${msg.blockId}"]`);
      if (el && msg.translated.trim().length > 0) {
        injectTranslation(el, msg.translated, msg.displayMode, document);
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
      restorePage(document);
      blockElements.clear();
      sendResponse({ ok: true });
      return false;
    }

    return false;
  });
}
