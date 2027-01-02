# Glossa — Offline Bilingual Translator (Chrome Extension)

Zero-backend Manifest V3 Chrome Extension for offline English-to-Chinese bilingual web-page translation powered by pure-Rust WebAssembly SIMD128 (`glossa-core` + `glossa-web`).

## Highlights (V1.1)

- **100% Local & Private**: Runs the 52.6M-parameter Glossa V5 (`6L+4L Pointer-SSRU Q4_Mixed`) engine directly inside Chrome's MV3 Offscreen Document using a parallel `1×`/`2×`/`4×` Web Worker pool.
- **One-Time Cache, Zero API Keys**: Downloads the 3 golden weights (`glossa_en2zh_v6_q4_mixed.glm`, `glossa_en2zh_v5_6.glx`, `glossa_vocab_32k.json`) once from Hugging Face Hub into the browser Cache API (`tensa-zoo-models-v1`) and runs completely offline afterwards with **0 network calls**.
- **Minimal Permissions**: Only requests `activeTab`, `scripting`, `storage`, and `offscreen` (no `<all_urls>` host permission). Network access is strictly scoped to Hugging Face weight downloads.
- **Viewport-First `IntersectionObserver` Streaming**: Prioritizes paragraphs inside or near the visible viewport first (`< 150 ms` first-screen render), streams offscreen paragraphs behind them, and dynamically promotes scrolled-into-view blocks ahead of offscreen ones. `Restore Original` (`Alt+G`) disconnects all active observers and restores the DOM idempotently.
- **Selection Floating Popover & 1-Click Lock Term**: Highlight any English phrase (1–120 words outside code/inputs) to open an isolated Shadow-DOM floating popover for instant local translation via the warm worker pool, plus a 1-click **Lock Term / 锁定术语** mini-form that saves the override to `chrome.storage.local` and immediately re-translates matching blocks on the page. Click outside or press `Escape` to dismiss.
- **Per-Domain Preferences & Site-Aware DOM Rules**: Remembers per-site display mode and **Auto-translate this site / 本站自动翻译** right in the popup. Out-of-the-box engineering-site exclusions skip `<pre>`, `<code>`, `<kbd>`, `<samp>`, `<time>`, `<nav>`, `<footer>`, `.notranslate`, `[aria-hidden="true"]`, GitHub code/diff containers (`.blob-code`, `.blob-num`, `.react-code-text`, `.diff-line-number`, `.js-file-line-container`), and Hacker News metadata (`.subtext`, `.rank`, `.score`, `.sitebit`, `.votelinks`), while shielding inline `<code>` spans as Markdown backticks.
- **Hot-Swappable Custom Glossary**: Add/remove domain terminology overrides in the popup or directly from the selection popover (`chrome.storage.local`) and apply them live across all warm workers without reloading.
- **Pure-Bun Release Packaging**: Build and package a Chrome Web Store-ready archive (`dist/glossa-chrome-extension.zip`) with zero external dependencies via `bun run package`.

## Quick Start (3 Steps)

1. **Build the pure-Rust Glossa WASM engines** (from the repository root):

   ```bash
   make build-rt-web && make build-glossa-wasm
   ```

2. **Install dependencies and build the extension bundle**:

   ```bash
   cd models/glossa/extension
   bun install --frozen-lockfile
   bun run build
   ```

   To also create a distributable Chrome Web Store release archive (`dist/glossa-chrome-extension.zip`):

   ```bash
   bun run package
   ```

3. **Load into Chrome**:

   - Open `chrome://extensions`
   - Enable **Developer mode** (top-right toggle)
   - Click **Load unpacked** and select `models/glossa/extension/dist`
   - Visit any English article or documentation page and click the **Glossa** toolbar icon (or press `Alt+G`)

## Development & Verification

```bash
cd models/glossa/extension
bun run typecheck
bun test
bun run build
bun run package
```
