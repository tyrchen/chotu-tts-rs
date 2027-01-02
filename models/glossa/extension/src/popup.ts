import {
  createInitialModelStatus,
  DEFAULT_SETTINGS,
  isAutoTranslateEnabled,
  normalizeGlossary,
  resolveDomainDisplayMode,
  withDomainPref,
  type BackgroundToPopupMessage,
  type DisplayMode,
  type ExtensionSettings,
  type GlossaryEntry,
  type ModelStatus,
  type PopupToBackgroundMessage,
  type TabTranslationState,
  type UiLang,
  type WorkerCount,
} from "./types";

const STRINGS: Record<
  UiLang,
  {
    subtitle: string;
    langToggle: string;
    translatePage: string;
    translating: string;
    retranslate: string;
    restoreOriginal: string;
    displayMode: string;
    bilingual: string;
    replace: string;
    workers: string;
    autoTranslateSite: string;
    siteUnavailable: string;
    glossaryTitle: string;
    glossarySourcePlaceholder: string;
    glossaryTargetPlaceholder: string;
    add: string;
    glossaryEmpty: string;
    shortcutHint: string;
    offlineBadge: string;
    cachedLabel: string;
    notCachedLabel: string;
    clearCache: string;
    preload: string;
    blocksDone: (done: number, total: number, elapsedMs: number) => string;
    blocksProgress: (done: number, total: number) => string;
    extracting: string;
  }
> = {
  en: {
    subtitle: "Offline EN→ZH Translator",
    langToggle: "中文",
    translatePage: "Translate Page",
    translating: "Translating…",
    retranslate: "Translate Remaining",
    restoreOriginal: "Restore Original",
    displayMode: "Display Mode",
    bilingual: "Bilingual",
    replace: "Chinese Only",
    workers: "Workers",
    autoTranslateSite: "Auto-translate this site",
    siteUnavailable: "Unavailable on browser pages",
    glossaryTitle: "Custom Glossary",
    glossarySourcePlaceholder: "English term",
    glossaryTargetPlaceholder: "中文译法",
    add: "Add",
    glossaryEmpty: "Lock domain terms (e.g. borrow checker → 借用检查器). Hot-swapped live.",
    shortcutHint: "Shortcut:",
    offlineBadge: "100% Local · Zero API",
    cachedLabel: "Cached offline · 0 network calls",
    notCachedLabel: "32.6 MiB Q4_Mixed · one-time HF download",
    clearCache: "Clear Cache",
    preload: "Preload",
    blocksDone: (done, total, ms) =>
      `Done · ${done}/${total} blocks (${(ms / 1000).toFixed(2)}s)`,
    blocksProgress: (done, total) => `Streaming ${done}/${total} blocks…`,
    extracting: "Scanning page blocks…",
  },
  zh: {
    subtitle: "离线双语网页翻译",
    langToggle: "EN",
    translatePage: "翻译当前页面",
    translating: "正在翻译…",
    retranslate: "翻译新增段落",
    restoreOriginal: "恢复原文",
    displayMode: "显示模式",
    bilingual: "双语对照",
    replace: "仅显示中文",
    workers: "并发线程",
    autoTranslateSite: "本站自动翻译",
    siteUnavailable: "浏览器内置页面不可用",
    glossaryTitle: "自定义术语表",
    glossarySourcePlaceholder: "英文术语",
    glossaryTargetPlaceholder: "中文译法",
    add: "添加",
    glossaryEmpty: "锁定领域专有名词（如 borrow checker → 借用检查器），实时热更新。",
    shortcutHint: "快捷键：",
    offlineBadge: "100% 本地 · 零云端 API",
    cachedLabel: "已离线缓存 · 后续 0 网络请求",
    notCachedLabel: "32.6 MiB Q4_Mixed · 首次从 HF 缓存",
    clearCache: "清除缓存",
    preload: "预下载",
    blocksDone: (done, total, ms) =>
      `已完成 · ${done}/${total} 段 (${(ms / 1000).toFixed(2)}s)`,
    blocksProgress: (done, total) => `流式翻译中 ${done}/${total} 段…`,
    extracting: "正在提取页面英文段落…",
  },
};

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing DOM element #${id}`);
  return el as T;
}

const elBackendBadge = $<HTMLSpanElement>("backendBadge");
const elLangToggle = $<HTMLButtonElement>("langToggle");
const elStatusDot = $<HTMLSpanElement>("statusDot");
const elModelMessage = $<HTMLSpanElement>("modelMessage");
const elModelProgressTrack = $<HTMLDivElement>("modelProgressTrack");
const elModelProgressFill = $<HTMLDivElement>("modelProgressFill");
const elCacheLabel = $<HTMLSpanElement>("cacheLabel");
const elCacheActionBtn = $<HTMLButtonElement>("cacheActionBtn");
const elTranslateBtn = $<HTMLButtonElement>("translateBtn");
const elRestoreBtn = $<HTMLButtonElement>("restoreBtn");
const elPageProgressBox = $<HTMLElement>("pageProgressBox");
const elPageProgressLabel = $<HTMLSpanElement>("pageProgressLabel");
const elPageProgressMeta = $<HTMLSpanElement>("pageProgressMeta");
const elPageProgressFill = $<HTMLDivElement>("pageProgressFill");
const elErrorBanner = $<HTMLParagraphElement>("errorBanner");
const elModeBilingual = $<HTMLButtonElement>("modeBilingual");
const elModeReplace = $<HTMLButtonElement>("modeReplace");
const elGlossaryCount = $<HTMLSpanElement>("glossaryCount");
const elGlossaryForm = $<HTMLFormElement>("glossaryForm");
const elGlossarySource = $<HTMLInputElement>("glossarySource");
const elGlossaryTarget = $<HTMLInputElement>("glossaryTarget");
const elGlossaryAddBtn = $<HTMLButtonElement>("glossaryAddBtn");
const elGlossaryList = $<HTMLUListElement>("glossaryList");
const elGlossaryEmpty = $<HTMLParagraphElement>("glossaryEmpty");
const elSiteHostname = $<HTMLSpanElement>("siteHostname");
const elAutoTranslateToggle = $<HTMLInputElement>("autoTranslateToggle");
const workerBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".worker-btn"));

let settings: ExtensionSettings = DEFAULT_SETTINGS;
let modelStatus: ModelStatus = createInitialModelStatus(DEFAULT_SETTINGS.workerCount);
let tabState: TabTranslationState | null = null;
let activeHostname: string | null = null;

function sendBg<R = unknown>(msg: PopupToBackgroundMessage): Promise<R> {
  return chrome.runtime.sendMessage<PopupToBackgroundMessage, R>(msg);
}

function renderI18n(): void {
  const s = STRINGS[settings.uiLang];
  elLangToggle.textContent = s.langToggle;
  elModeBilingual.textContent = s.bilingual;
  elModeReplace.textContent = s.replace;
  elGlossarySource.placeholder = s.glossarySourcePlaceholder;
  elGlossaryTarget.placeholder = s.glossaryTargetPlaceholder;
  elGlossaryAddBtn.textContent = s.add;
  elGlossaryEmpty.textContent = s.glossaryEmpty;

  const setByKey = (key: string, value: string): void => {
    const el = document.querySelector(`[data-i18n="${key}"]`);
    if (el) el.textContent = value;
  };
  setByKey("subtitle", s.subtitle);
  setByKey("displayMode", s.displayMode);
  setByKey("workers", s.workers);
  setByKey("autoTranslateSite", s.autoTranslateSite);
  setByKey("glossaryTitle", s.glossaryTitle);
  setByKey("offlineBadge", s.offlineBadge);

  const shortcutEl = document.querySelector('[data-i18n="shortcutHint"]');
  if (shortcutEl) {
    shortcutEl.textContent = "";
    shortcutEl.appendChild(document.createTextNode(`${s.shortcutHint} `));
    const kbd = document.createElement("kbd");
    kbd.textContent = "Alt+G";
    shortcutEl.appendChild(kbd);
  }
}

function renderGlossary(): void {
  elGlossaryCount.textContent = String(settings.glossary.length);
  elGlossaryList.textContent = "";
  elGlossaryEmpty.hidden = settings.glossary.length > 0;

  for (const entry of settings.glossary) {
    const li = document.createElement("li");
    li.className = "glossary-item";

    const pair = document.createElement("span");
    pair.className = "glossary-pair";
    const srcSpan = document.createElement("strong");
    srcSpan.textContent = entry.source;
    const arrow = document.createElement("span");
    arrow.className = "glossary-arrow";
    arrow.textContent = "→";
    const tgtSpan = document.createElement("span");
    tgtSpan.textContent = entry.target;
    pair.append(srcSpan, arrow, tgtSpan);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "glossary-remove";
    removeBtn.textContent = "×";
    removeBtn.title = "Remove";
    removeBtn.addEventListener("click", () => {
      const next = settings.glossary.filter(
        (g) => g.source.toLowerCase() !== entry.source.toLowerCase(),
      );
      void updateGlossary(next);
    });

    li.append(pair, removeBtn);
    elGlossaryList.appendChild(li);
  }
}

function render(): void {
  const s = STRINGS[settings.uiLang];
  renderI18n();

  // Backend pill
  if (modelStatus.backend === "wasm-relaxed-simd") {
    elBackendBadge.textContent = "Relaxed-SIMD";
  } else if (modelStatus.backend === "wasm-simd128") {
    elBackendBadge.textContent = "SIMD128";
  } else if (modelStatus.backend === "wasm-scalar") {
    elBackendBadge.textContent = "Scalar";
  } else {
    elBackendBadge.textContent = "WASM";
  }

  // Model status card
  elModelMessage.textContent = modelStatus.message;
  elStatusDot.className = "dot";
  if (modelStatus.stage === "ready") {
    elStatusDot.classList.add("dot-ready");
  } else if (modelStatus.stage === "downloading" || modelStatus.stage === "compiling" || modelStatus.stage === "checking") {
    elStatusDot.classList.add("dot-busy");
  } else if (modelStatus.stage === "error") {
    elStatusDot.classList.add("dot-error");
  } else {
    elStatusDot.classList.add("dot-idle");
  }

  const showModelBar =
    modelStatus.stage === "downloading" || modelStatus.stage === "compiling";
  elModelProgressTrack.hidden = !showModelBar;
  if (showModelBar) {
    elModelProgressFill.style.width = `${Math.max(4, Math.min(100, modelStatus.progressPct))}%`;
  }

  elCacheLabel.textContent = modelStatus.cached ? s.cachedLabel : s.notCachedLabel;
  elCacheActionBtn.hidden = showModelBar;
  elCacheActionBtn.textContent = modelStatus.cached ? s.clearCache : s.preload;

  // Primary action buttons & page progress
  const isBusy =
    tabState?.phase === "extracting" || tabState?.phase === "translating";
  const isTranslated = Boolean(tabState?.active);

  elTranslateBtn.disabled = isBusy;
  elTranslateBtn.textContent = isBusy
    ? s.translating
    : isTranslated
      ? s.retranslate
      : s.translatePage;
  elRestoreBtn.disabled = !isTranslated && !isBusy;
  elRestoreBtn.textContent = s.restoreOriginal;

  if (tabState && (tabState.phase === "extracting" || tabState.phase === "translating" || (tabState.phase === "done" && tabState.totalBlocks > 0))) {
    elPageProgressBox.hidden = false;
    const pct =
      tabState.totalBlocks > 0
        ? Math.round((tabState.completedBlocks / tabState.totalBlocks) * 100)
        : 0;
    elPageProgressFill.style.width = `${pct}%`;
    if (tabState.phase === "extracting") {
      elPageProgressLabel.textContent = s.extracting;
      elPageProgressMeta.textContent = "";
    } else if (tabState.phase === "translating") {
      elPageProgressLabel.textContent = s.blocksProgress(
        tabState.completedBlocks,
        tabState.totalBlocks,
      );
      elPageProgressMeta.textContent = `${pct}%`;
    } else {
      elPageProgressLabel.textContent = s.blocksDone(
        tabState.completedBlocks,
        tabState.totalBlocks,
        tabState.elapsedMs,
      );
      elPageProgressMeta.textContent = `${tabState.tokens} tok`;
    }
  } else {
    elPageProgressBox.hidden = true;
  }

  const errText = tabState?.error || modelStatus.error || "";
  elErrorBanner.hidden = !errText;
  elErrorBanner.textContent = errText;

  // Display mode toggle (domain-remembered with global fallback)
  const effectiveMode = resolveDomainDisplayMode(settings, activeHostname);
  elModeBilingual.classList.toggle("active", effectiveMode === "bilingual");
  elModeReplace.classList.toggle("active", effectiveMode === "replace");

  // Worker pool selector
  for (const btn of workerBtns) {
    const val = Number(btn.dataset.workers);
    btn.classList.toggle("active", val === settings.workerCount);
  }

  // Per-domain auto-translate toggle
  if (activeHostname) {
    elSiteHostname.textContent = activeHostname;
    elAutoTranslateToggle.disabled = false;
    elAutoTranslateToggle.checked = isAutoTranslateEnabled(settings, activeHostname);
  } else {
    elSiteHostname.textContent = s.siteUnavailable;
    elAutoTranslateToggle.disabled = true;
    elAutoTranslateToggle.checked = false;
  }

  renderGlossary();
}

async function updateGlossary(next: readonly GlossaryEntry[]): Promise<void> {
  const normalized = normalizeGlossary(next);
  settings = { ...settings, glossary: normalized };
  render();
  const res = await sendBg<{ settings?: ExtensionSettings }>({
    target: "background",
    type: "setGlossary",
    glossary: normalized,
  });
  if (res?.settings) {
    settings = res.settings;
    render();
  }
}

elTranslateBtn.addEventListener("click", () => {
  void sendBg<{ tabState?: TabTranslationState; modelStatus?: ModelStatus }>({
    target: "background",
    type: "translateTab",
  }).then((res) => {
    if (res?.tabState) tabState = res.tabState;
    if (res?.modelStatus) modelStatus = res.modelStatus;
    render();
  });
});

elRestoreBtn.addEventListener("click", () => {
  void sendBg<{ tabState?: TabTranslationState }>({
    target: "background",
    type: "restoreTab",
  }).then((res) => {
    if (res?.tabState) tabState = res.tabState;
    render();
  });
});

const handleModeClick = (mode: DisplayMode): void => {
  const effectiveMode = resolveDomainDisplayMode(settings, activeHostname);
  if (effectiveMode === mode) return;
  settings = activeHostname
    ? withDomainPref({ ...settings, displayMode: mode }, activeHostname, { displayMode: mode })
    : { ...settings, displayMode: mode };
  render();
  void sendBg<{ settings?: ExtensionSettings; activeHostname?: string | null }>({
    target: "background",
    type: "setDisplayMode",
    displayMode: mode,
    hostname: activeHostname,
  }).then((res) => {
    if (res?.settings) settings = res.settings;
    if (res?.activeHostname !== undefined) activeHostname = res.activeHostname;
    render();
  });
};

elModeBilingual.addEventListener("click", () => handleModeClick("bilingual"));
elModeReplace.addEventListener("click", () => handleModeClick("replace"));

elAutoTranslateToggle.addEventListener("change", () => {
  if (!activeHostname) return;
  const enabled = elAutoTranslateToggle.checked;
  settings = withDomainPref(settings, activeHostname, { autoTranslate: enabled });
  render();
  void sendBg<{
    settings?: ExtensionSettings;
    tabState?: TabTranslationState | null;
    activeHostname?: string | null;
  }>({
    target: "background",
    type: "setDomainAutoTranslate",
    hostname: activeHostname,
    enabled,
  }).then((res) => {
    if (res?.settings) settings = res.settings;
    if (res?.tabState !== undefined) tabState = res.tabState;
    if (res?.activeHostname !== undefined) activeHostname = res.activeHostname;
    render();
  });
});

for (const btn of workerBtns) {
  btn.addEventListener("click", () => {
    const count = Number(btn.dataset.workers) as WorkerCount;
    if (count !== 1 && count !== 2 && count !== 4) return;
    if (settings.workerCount === count) return;
    settings = { ...settings, workerCount: count };
    render();
    void sendBg<{ settings?: ExtensionSettings; modelStatus?: ModelStatus }>({
      target: "background",
      type: "setWorkerCount",
      workerCount: count,
    }).then((res) => {
      if (res?.settings) settings = res.settings;
      if (res?.modelStatus) modelStatus = res.modelStatus;
      render();
    });
  });
}

elLangToggle.addEventListener("click", () => {
  const nextLang: UiLang = settings.uiLang === "en" ? "zh" : "en";
  settings = { ...settings, uiLang: nextLang };
  render();
  void sendBg({
    target: "background",
    type: "setUiLang",
    uiLang: nextLang,
  });
});

elCacheActionBtn.addEventListener("click", () => {
  const type = modelStatus.cached ? "clearCache" : "warmModel";
  void sendBg<{ status?: ModelStatus }>({
    target: "background",
    type,
  }).then((res) => {
    if (res?.status) {
      modelStatus = res.status;
      render();
    }
  });
});

elGlossaryForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const source = elGlossarySource.value.trim();
  const target = elGlossaryTarget.value.trim();
  if (!source || !target) return;
  elGlossarySource.value = "";
  elGlossaryTarget.value = "";
  elGlossarySource.focus();
  void updateGlossary([...settings.glossary, { source, target }]);
});

chrome.runtime.onMessage.addListener((raw) => {
  if (!raw || typeof raw !== "object") return false;
  const msg = raw as BackgroundToPopupMessage;
  if (msg.target !== "popup" || msg.type !== "stateUpdate") return false;
  settings = msg.settings;
  modelStatus = msg.modelStatus;
  if (msg.tabState) {
    tabState = msg.tabState;
  }
  if (msg.activeHostname !== undefined) {
    activeHostname = msg.activeHostname;
  }
  render();
  return false;
});

// Hydrate state on popup open.
void sendBg<{
  settings?: ExtensionSettings;
  modelStatus?: ModelStatus;
  tabState?: TabTranslationState | null;
  activeHostname?: string | null;
}>({
  target: "background",
  type: "getState",
}).then((res) => {
  if (res?.settings) settings = res.settings;
  if (res?.modelStatus) modelStatus = res.modelStatus;
  if (res?.tabState !== undefined) tabState = res.tabState;
  if (res?.activeHostname !== undefined) activeHostname = res.activeHostname;
  render();
});
