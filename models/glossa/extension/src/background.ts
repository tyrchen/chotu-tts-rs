import {
  createIdleTabState,
  createInitialModelStatus,
  DEFAULT_SETTINGS,
  isAutoTranslateEnabled,
  normalizeGlossary,
  normalizeHostname,
  normalizeSettings,
  OFFSCREEN_DOCUMENT_PATH,
  resolveDomainDisplayMode,
  SETTINGS_STORAGE_KEY,
  withDomainPref,
  type BackgroundToContentMessage,
  type BackgroundToOffscreenMessage,
  type BackgroundToPopupMessage,
  type ContentToBackgroundMessage,
  type DisplayMode,
  type ExtensionSettings,
  type ModelStatus,
  type OffscreenToBackgroundMessage,
  type PopupToBackgroundMessage,
  type TabTranslationState,
  type TranslationBlockPayload,
} from "./types";

let cachedSettings: ExtensionSettings = DEFAULT_SETTINGS;
let modelStatus: ModelStatus = createInitialModelStatus(DEFAULT_SETTINGS.workerCount);
const tabStates = new Map<number, TabTranslationState>();
const activeJobByTab = new Map<number, number>();
let nextJobId = 1;
let creatingOffscreen: Promise<void> | null = null;

async function loadSettings(): Promise<ExtensionSettings> {
  const stored = await chrome.storage.local.get(SETTINGS_STORAGE_KEY);
  cachedSettings = normalizeSettings(stored[SETTINGS_STORAGE_KEY]);
  return cachedSettings;
}

async function saveSettings(next: ExtensionSettings): Promise<ExtensionSettings> {
  cachedSettings = normalizeSettings(next);
  await chrome.storage.local.set({ [SETTINGS_STORAGE_KEY]: cachedSettings });
  return cachedSettings;
}

async function ensureOffscreenDocument(): Promise<void> {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_DOCUMENT_PATH);
  if (typeof chrome.runtime.getContexts === "function") {
    const existing = await chrome.runtime.getContexts({
      contextTypes: ["OFFSCREEN_DOCUMENT"],
      documentUrls: [offscreenUrl],
    });
    if (existing.length > 0) return;
  }

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = chrome.offscreen
    .createDocument({
      url: OFFSCREEN_DOCUMENT_PATH,
      reasons: ["WORKERS"],
      justification:
        "Run parallel Glossa WebAssembly SIMD128 translation workers and persist cached model weights offline.",
    })
    .catch((err) => {
      // Chrome throws if an offscreen document already exists in parallel races.
      const msg = err instanceof Error ? err.message : String(err);
      if (!msg.toLowerCase().includes("single offscreen")) {
        throw err;
      }
    })
    .finally(() => {
      creatingOffscreen = null;
    });

  await creatingOffscreen;
}

async function sendToOffscreen<R = unknown>(msg: BackgroundToOffscreenMessage): Promise<R> {
  await ensureOffscreenDocument();
  return chrome.runtime.sendMessage<BackgroundToOffscreenMessage, R>(msg);
}

async function getActiveTab(): Promise<chrome.tabs.Tab | null> {
  const tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  return tabs[0] ?? null;
}

async function updateBadge(tabId: number, text: string, color = "#4f46e5"): Promise<void> {
  try {
    await chrome.action.setBadgeText({ tabId, text });
    if (text) {
      await chrome.action.setBadgeBackgroundColor({ tabId, color });
    }
  } catch {
    // Tab may have closed.
  }
}

const tabHostnames = new Map<number, string | null>();

function getTabHostname(tab?: chrome.tabs.Tab | null): string | null {
  if (!tab) return null;
  const fromUrl = normalizeHostname(tab.url);
  if (fromUrl) {
    if (tab.id !== undefined) tabHostnames.set(tab.id, fromUrl);
    return fromUrl;
  }
  if (tab.id !== undefined) {
    return tabHostnames.get(tab.id) ?? null;
  }
  return null;
}

function broadcastState(tabId?: number, activeHostname?: string | null): void {
  const tabState = tabId !== undefined ? (tabStates.get(tabId) ?? null) : null;
  const resolvedHost =
    activeHostname !== undefined
      ? activeHostname
      : tabId !== undefined
        ? (tabHostnames.get(tabId) ?? null)
        : null;
  const payload: BackgroundToPopupMessage = {
    target: "popup",
    type: "stateUpdate",
    settings: cachedSettings,
    modelStatus,
    tabState,
    activeHostname: resolvedHost,
  };
  chrome.runtime.sendMessage(payload).catch(() => {
    // Popup is not open; expected in MV3.
  });
}

async function ensureContentScript(tabId: number): Promise<{
  translated: boolean;
  displayMode: DisplayMode;
}> {
  try {
    const pong = await chrome.tabs.sendMessage<
      BackgroundToContentMessage,
      { ok?: boolean; translated?: boolean; displayMode?: DisplayMode }
    >(tabId, { target: "content", type: "ping" });
    if (pong?.ok) {
      return {
        translated: Boolean(pong.translated),
        displayMode: pong.displayMode ?? cachedSettings.displayMode,
      };
    }
  } catch {
    // Content script not injected yet.
  }

  await chrome.scripting.executeScript({
    target: { tabId },
    files: ["content.js"],
  });

  const pong = await chrome.tabs.sendMessage<
    BackgroundToContentMessage,
    { ok?: boolean; translated?: boolean; displayMode?: DisplayMode }
  >(tabId, { target: "content", type: "ping" });

  return {
    translated: Boolean(pong?.translated),
    displayMode: pong?.displayMode ?? cachedSettings.displayMode,
  };
}

function assertTranslatableTabUrl(url?: string): void {
  if (!url) return;
  if (
    url.startsWith("chrome://") ||
    url.startsWith("chrome-extension://") ||
    url.startsWith("edge://") ||
    url.startsWith("about:") ||
    url.startsWith("https://chromewebstore.google.com/")
  ) {
    throw new Error("Chrome restricts extensions from modifying internal browser pages.");
  }
}

async function startTabTranslation(tabId: number, tabUrl?: string): Promise<TabTranslationState> {
  assertTranslatableTabUrl(tabUrl);
  const settings = await loadSettings();
  const hostname = normalizeHostname(tabUrl) ?? tabHostnames.get(tabId) ?? null;
  if (hostname) {
    tabHostnames.set(tabId, hostname);
  }
  const effectiveDisplayMode = resolveDomainDisplayMode(settings, hostname);

  const stateExtracting: TabTranslationState = {
    tabId,
    active: true,
    phase: "extracting",
    displayMode: effectiveDisplayMode,
    totalBlocks: 0,
    completedBlocks: 0,
    tokens: 0,
    elapsedMs: 0,
  };
  tabStates.set(tabId, stateExtracting);
  await updateBadge(tabId, "…", "#f59e0b");
  broadcastState(tabId, hostname);

  try {
    await ensureContentScript(tabId);
    const extracted = await chrome.tabs.sendMessage<
      BackgroundToContentMessage,
      { blocks?: TranslationBlockPayload[] }
    >(tabId, {
      target: "content",
      type: "extractBlocks",
      displayMode: effectiveDisplayMode,
    });

    const blocks = extracted?.blocks ?? [];
    if (blocks.length === 0) {
      const doneState: TabTranslationState = {
        ...stateExtracting,
        phase: "done",
        active: false,
        totalBlocks: 0,
        completedBlocks: 0,
        error: "No untranslated English prose blocks found on this page.",
      };
      tabStates.set(tabId, doneState);
      await updateBadge(tabId, "");
      broadcastState(tabId, hostname);
      return doneState;
    }

    const jobId = nextJobId++;
    activeJobByTab.set(tabId, jobId);

    const translatingState: TabTranslationState = {
      ...stateExtracting,
      phase: "translating",
      totalBlocks: blocks.length,
      completedBlocks: 0,
    };
    tabStates.set(tabId, translatingState);
    broadcastState(tabId, hostname);

    await sendToOffscreen({
      target: "offscreen",
      type: "translateBatch",
      jobId,
      tabId,
      blocks,
      workerCount: settings.workerCount,
      glossary: settings.glossary,
      mode: "auto",
    });

    return translatingState;
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const errState: TabTranslationState = {
      ...stateExtracting,
      active: false,
      phase: "error",
      error: message,
    };
    tabStates.set(tabId, errState);
    await updateBadge(tabId, "!", "#ef4444");
    broadcastState(tabId, hostname);
    return errState;
  }
}

async function retranslateMatchingTabBlocks(
  tabId: number,
  term: string,
  settings: ExtensionSettings,
): Promise<number> {
  try {
    const res = await chrome.tabs.sendMessage<
      BackgroundToContentMessage,
      { ok?: boolean; blocks?: TranslationBlockPayload[] }
    >(tabId, {
      target: "content",
      type: "extractMatchingBlocks",
      term,
    });
    const blocks = res?.blocks ?? [];
    if (blocks.length === 0) return 0;

    const hostname = tabHostnames.get(tabId) ?? null;
    const prev = tabStates.get(tabId);
    const displayMode = prev?.displayMode ?? resolveDomainDisplayMode(settings, hostname);

    const jobId = nextJobId++;
    activeJobByTab.set(tabId, jobId);
    tabStates.set(tabId, {
      tabId,
      active: true,
      phase: "translating",
      displayMode,
      totalBlocks: blocks.length,
      completedBlocks: 0,
      tokens: 0,
      elapsedMs: 0,
    });
    broadcastState(tabId, hostname);

    await sendToOffscreen({
      target: "offscreen",
      type: "translateBatch",
      jobId,
      tabId,
      blocks,
      workerCount: settings.workerCount,
      glossary: settings.glossary,
      mode: "auto",
    });
    return blocks.length;
  } catch {
    return 0;
  }
}

async function restoreTabTranslation(tabId: number): Promise<TabTranslationState> {
  const settings = await loadSettings();
  const prevJob = activeJobByTab.get(tabId);
  if (prevJob !== undefined) {
    activeJobByTab.delete(tabId);
    await sendToOffscreen({
      target: "offscreen",
      type: "cancelJob",
      jobId: prevJob,
    }).catch(() => {});
  }

  try {
    await chrome.tabs.sendMessage<BackgroundToContentMessage>(tabId, {
      target: "content",
      type: "restore",
    });
  } catch {
    // Content script was not injected or tab navigated away.
  }

  const idle = createIdleTabState(tabId, settings.displayMode);
  tabStates.set(tabId, idle);
  await updateBadge(tabId, "");
  broadcastState(tabId);
  return idle;
}

async function toggleTabTranslation(tab: chrome.tabs.Tab): Promise<void> {
  if (tab.id === undefined) return;
  const tabId = tab.id;
  const existing = tabStates.get(tabId);
  if (existing && (existing.active || existing.phase === "translating")) {
    await restoreTabTranslation(tabId);
    return;
  }
  try {
    const status = await ensureContentScript(tabId);
    if (status.translated) {
      await restoreTabTranslation(tabId);
      return;
    }
  } catch {
    // Will surface error cleanly in startTabTranslation.
  }
  await startTabTranslation(tabId, tab.url);
}

chrome.commands.onCommand.addListener((command, tab) => {
  if (command !== "toggle-translate") return;
  void (async () => {
    const targetTab = tab ?? (await getActiveTab());
    if (targetTab) {
      await toggleTabTranslation(targetTab);
    }
  })();
});

chrome.tabs.onRemoved.addListener((tabId) => {
  const jobId = activeJobByTab.get(tabId);
  if (jobId !== undefined) {
    activeJobByTab.delete(tabId);
    void sendToOffscreen({ target: "offscreen", type: "cancelJob", jobId }).catch(() => {});
  }
  tabStates.delete(tabId);
  tabHostnames.delete(tabId);
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status === "loading" && changeInfo.url) {
    const jobId = activeJobByTab.get(tabId);
    if (jobId !== undefined) {
      activeJobByTab.delete(tabId);
      void sendToOffscreen({ target: "offscreen", type: "cancelJob", jobId }).catch(() => {});
    }
    tabStates.delete(tabId);
    tabHostnames.set(tabId, normalizeHostname(changeInfo.url));
    void updateBadge(tabId, "");
    return;
  }

  if (changeInfo.status === "complete" && tab.url) {
    const host = normalizeHostname(tab.url);
    tabHostnames.set(tabId, host);
    if (!host) return;
    void (async () => {
      const settings = await loadSettings();
      if (!isAutoTranslateEnabled(settings, host)) return;
      const existing = tabStates.get(tabId);
      if (existing && (existing.active || existing.phase === "translating" || existing.phase === "extracting")) {
        return;
      }
      await startTabTranslation(tabId, tab.url);
    })();
  }
});

chrome.runtime.onMessage.addListener((raw, sender, sendResponse) => {
  if (!raw || typeof raw !== "object") return false;
  const msg = raw as
    | PopupToBackgroundMessage
    | ContentToBackgroundMessage
    | OffscreenToBackgroundMessage;
  if (msg.target !== "background") return false;

  // --- Events streamed back from the MV3 Offscreen worker pool ---
  if (msg.type === "modelStatus") {
    modelStatus = msg.status;
    void getActiveTab().then((tab) => broadcastState(tab?.id, getTabHostname(tab)));
    return false;
  }

  if (msg.type === "blockTranslated") {
    if (activeJobByTab.get(msg.tabId) !== msg.jobId) return false;
    const prev = tabStates.get(msg.tabId) ?? createIdleTabState(msg.tabId, cachedSettings.displayMode);
    const updated: TabTranslationState = {
      ...prev,
      active: true,
      phase: "translating",
      completedBlocks: msg.completedBlocks,
      totalBlocks: msg.totalBlocks,
      tokens: prev.tokens + msg.tokens,
    };
    tabStates.set(msg.tabId, updated);
    void chrome.tabs
      .sendMessage<BackgroundToContentMessage>(msg.tabId, {
        target: "content",
        type: "applyBlock",
        blockId: msg.blockId,
        translated: msg.translated,
        displayMode: updated.displayMode,
      })
      .catch(() => {});
    broadcastState(msg.tabId);
    return false;
  }

  // --- Messages from content script (viewport priority, selection popover, 1-click lock term) ---
  if (msg.type === "prioritizeBlocks") {
    const tabId = sender.tab?.id;
    if (tabId !== undefined && msg.blockIds.length > 0) {
      void sendToOffscreen({
        target: "offscreen",
        type: "prioritizeBlocks",
        tabId,
        blockIds: msg.blockIds,
      }).catch(() => {});
    }
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "translateSelection") {
    void (async () => {
      try {
        const settings = await loadSettings();
        const res = await sendToOffscreen<{
          ok?: boolean;
          translated?: string;
          tokens?: number;
          elapsedMs?: number;
          error?: string;
        }>({
          target: "offscreen",
          type: "translateSnippet",
          text: msg.text,
          workerCount: settings.workerCount,
          glossary: settings.glossary,
          mode: "auto",
        });
        sendResponse(res ?? { ok: false, error: "Offscreen worker did not respond." });
      } catch (err) {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    })();
    return true;
  }

  if (msg.type === "lockTerm") {
    void (async () => {
      try {
        const current = await loadSettings();
        const glossary = normalizeGlossary([
          ...current.glossary,
          { source: msg.source, target: msg.targetTerm },
        ]);
        const next = await saveSettings({ ...current, glossary });
        await sendToOffscreen({
          target: "offscreen",
          type: "setGlossary",
          glossary: next.glossary,
        }).catch(() => {});

        const tabId = sender.tab?.id;
        let retranslatedBlocks = 0;
        if (tabId !== undefined) {
          retranslatedBlocks = await retranslateMatchingTabBlocks(tabId, msg.source, next);
        }
        const activeTab = sender.tab ?? (await getActiveTab());
        broadcastState(activeTab?.id, getTabHostname(activeTab));
        sendResponse({ ok: true, retranslatedBlocks, settings: next });
      } catch (err) {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    })();
    return true;
  }

  if (msg.type === "jobDone") {
    if (activeJobByTab.get(msg.tabId) !== msg.jobId) return false;
    activeJobByTab.delete(msg.tabId);
    const prev = tabStates.get(msg.tabId) ?? createIdleTabState(msg.tabId, cachedSettings.displayMode);
    const done: TabTranslationState = {
      ...prev,
      active: msg.completedBlocks > 0,
      phase: "done",
      completedBlocks: msg.completedBlocks,
      totalBlocks: msg.totalBlocks,
      tokens: msg.totalTokens,
      elapsedMs: msg.elapsedMs,
      error: undefined,
    };
    tabStates.set(msg.tabId, done);
    void updateBadge(msg.tabId, msg.completedBlocks > 0 ? "中" : "", "#10b981");
    broadcastState(msg.tabId);
    return false;
  }

  if (msg.type === "jobError") {
    if (activeJobByTab.get(msg.tabId) !== msg.jobId) return false;
    activeJobByTab.delete(msg.tabId);
    const prev = tabStates.get(msg.tabId) ?? createIdleTabState(msg.tabId, cachedSettings.displayMode);
    const errored: TabTranslationState = {
      ...prev,
      active: false,
      phase: "error",
      error: msg.message,
    };
    tabStates.set(msg.tabId, errored);
    void updateBadge(msg.tabId, "!", "#ef4444");
    broadcastState(msg.tabId);
    return false;
  }

  // --- RPC requests from Popup UI ---
  if (msg.type === "getState") {
    void (async () => {
      const settings = await loadSettings();
      const tab = await getActiveTab();
      const activeHostname = getTabHostname(tab);
      const effectiveMode = resolveDomainDisplayMode(settings, activeHostname);
      let tabState: TabTranslationState | null = null;
      if (tab?.id !== undefined) {
        tabState = tabStates.get(tab.id) ?? createIdleTabState(tab.id, effectiveMode);
        // Probe live DOM in case the service worker restarted after an earlier translation.
        try {
          const pong = await chrome.tabs.sendMessage<
            BackgroundToContentMessage,
            { ok?: boolean; translated?: boolean; displayMode?: DisplayMode }
          >(tab.id, { target: "content", type: "ping" });
          if (pong?.ok && pong.translated && !tabState.active) {
            tabState = {
              ...tabState,
              active: true,
              phase: "done",
              displayMode: pong.displayMode ?? effectiveMode,
            };
            tabStates.set(tab.id, tabState);
          }
        } catch {
          // Page does not have content script injected yet.
        }
      }

      try {
        const res = await sendToOffscreen<{ ok?: boolean; status?: ModelStatus }>({
          target: "offscreen",
          type: "checkCache",
          workerCount: settings.workerCount,
        });
        if (res?.status) {
          modelStatus = res.status;
        }
      } catch {
        // Keep last known status if offscreen init failed.
      }

      sendResponse({
        ok: true,
        settings,
        modelStatus,
        tabState,
        activeHostname,
      });
    })();
    return true;
  }

  if (msg.type === "translateTab") {
    void (async () => {
      const tab = msg.tabId !== undefined ? { id: msg.tabId } : await getActiveTab();
      if (!tab?.id) {
        sendResponse({ ok: false, error: "No active browser tab found." });
        return;
      }
      const tabState = await startTabTranslation(tab.id, "url" in tab ? tab.url : undefined);
      sendResponse({ ok: tabState.phase !== "error", tabState, modelStatus });
    })();
    return true;
  }

  if (msg.type === "restoreTab") {
    void (async () => {
      const tab = msg.tabId !== undefined ? { id: msg.tabId } : await getActiveTab();
      if (!tab?.id) {
        sendResponse({ ok: false, error: "No active browser tab found." });
        return;
      }
      const tabState = await restoreTabTranslation(tab.id);
      sendResponse({ ok: true, tabState });
    })();
    return true;
  }

  if (msg.type === "setDisplayMode") {
    void (async () => {
      const current = await loadSettings();
      const tab = await getActiveTab();
      const host = normalizeHostname(msg.hostname) ?? getTabHostname(tab);
      let updated: ExtensionSettings = { ...current, displayMode: msg.displayMode };
      if (host) {
        updated = withDomainPref(updated, host, { displayMode: msg.displayMode });
      }
      const next = await saveSettings(updated);
      if (tab?.id !== undefined) {
        const prev = tabStates.get(tab.id);
        if (prev) {
          tabStates.set(tab.id, { ...prev, displayMode: msg.displayMode });
        }
        await chrome.tabs
          .sendMessage<BackgroundToContentMessage>(tab.id, {
            target: "content",
            type: "setDisplayMode",
            displayMode: msg.displayMode,
          })
          .catch(() => {});
      }
      broadcastState(tab?.id, host);
      sendResponse({ ok: true, settings: next, activeHostname: host });
    })();
    return true;
  }

  if (msg.type === "setDomainAutoTranslate") {
    void (async () => {
      const current = await loadSettings();
      const host = normalizeHostname(msg.hostname);
      if (!host) {
        sendResponse({ ok: false, error: "Invalid site hostname." });
        return;
      }
      const next = await saveSettings(
        withDomainPref(current, host, { autoTranslate: msg.enabled }),
      );
      const tab = await getActiveTab();
      const activeHost = getTabHostname(tab);
      let tabState: TabTranslationState | null =
        tab?.id !== undefined ? (tabStates.get(tab.id) ?? null) : null;

      if (
        msg.enabled &&
        tab?.id !== undefined &&
        activeHost === host &&
        (!tabState || (!tabState.active && tabState.phase !== "translating" && tabState.phase !== "extracting"))
      ) {
        tabState = await startTabTranslation(tab.id, tab.url);
      }

      broadcastState(tab?.id, activeHost);
      sendResponse({ ok: true, settings: next, tabState, activeHostname: activeHost });
    })();
    return true;
  }

  if (msg.type === "setWorkerCount") {
    void (async () => {
      const current = await loadSettings();
      const next = await saveSettings({ ...current, workerCount: msg.workerCount });
      await sendToOffscreen({
        target: "offscreen",
        type: "setWorkerCount",
        workerCount: next.workerCount,
      }).catch(() => {});
      const tab = await getActiveTab();
      broadcastState(tab?.id);
      sendResponse({ ok: true, settings: next, modelStatus });
    })();
    return true;
  }

  if (msg.type === "setGlossary") {
    void (async () => {
      const current = await loadSettings();
      const glossary = normalizeGlossary(msg.glossary);
      const next = await saveSettings({ ...current, glossary });
      await sendToOffscreen({
        target: "offscreen",
        type: "setGlossary",
        glossary: next.glossary,
      }).catch(() => {});
      const tab = await getActiveTab();
      broadcastState(tab?.id);
      sendResponse({ ok: true, settings: next });
    })();
    return true;
  }

  if (msg.type === "setUiLang") {
    void (async () => {
      const current = await loadSettings();
      const next = await saveSettings({ ...current, uiLang: msg.uiLang });
      const tab = await getActiveTab();
      broadcastState(tab?.id);
      sendResponse({ ok: true, settings: next });
    })();
    return true;
  }

  if (msg.type === "warmModel") {
    void (async () => {
      const settings = await loadSettings();
      const res = await sendToOffscreen<{ ok?: boolean; status?: ModelStatus; error?: string }>({
        target: "offscreen",
        type: "ensureReady",
        workerCount: settings.workerCount,
        glossary: settings.glossary,
      });
      if (res?.status) {
        modelStatus = res.status;
      }
      const tab = await getActiveTab();
      broadcastState(tab?.id);
      sendResponse(res);
    })();
    return true;
  }

  if (msg.type === "clearCache") {
    void (async () => {
      const res = await sendToOffscreen<{ ok?: boolean; status?: ModelStatus; error?: string }>({
        target: "offscreen",
        type: "clearCache",
      });
      if (res?.status) {
        modelStatus = res.status;
      }
      const tab = await getActiveTab();
      broadcastState(tab?.id);
      sendResponse(res);
    })();
    return true;
  }

  return false;
});
