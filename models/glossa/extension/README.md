# Glossa — Offline Bilingual Translator (Chrome Extension)

Zero-backend Manifest V3 Chrome Extension for offline English-to-Chinese bilingual web-page translation powered by pure-Rust WebAssembly SIMD128 (`glossa-core` + `glossa-web`).

## Highlights

- **100% Local & Private**: Runs the 52.6M-parameter Glossa V5 (`6L+4L Pointer-SSRU Q4_Mixed`) engine directly inside Chrome's MV3 Offscreen Document using a parallel `1×`/`2×`/`4×` Web Worker pool.
- **One-Time Cache, Zero API Keys**: Downloads the 3 golden weights (`glossa_en2zh_v5_q4_mixed.glm`, `glossa_en2zh_v5_5.glx`, `glossa_vocab_32k.json`) once from Hugging Face Hub into the browser Cache API (`tensa-zoo-models-v1`) and runs completely offline afterwards with **0 network calls**.
- **Minimal Permissions**: Only requests `activeTab`, `scripting`, `storage`, and `offscreen` (no `<all_urls>` host permission). Network access is strictly scoped to Hugging Face weight downloads.
- **Code-Safe Bilingual DOM Engine**: Walks article/main prose blocks, strictly skips `<pre>`, `<code>`, `<kbd>`, `<samp>`, `<nav>`, `<footer>`, inputs, and `[translate="no"]`, shields inline `<code>` spans as Markdown backticks, streams translations into the DOM in real time, and supports instant switching between **Bilingual** and **Chinese Only** modes plus 1-click **Restore Original** (`Alt+G`).
- **Hot-Swappable Custom Glossary**: Add/remove domain terminology overrides in the popup (`chrome.storage.local`) and apply them live across all warm workers without reloading.

## Quick Start (3 Steps)

1. **Build the pure-Rust Glossa WASM engines** (from the repository root):

   ```bash
   make build-rt-web && make build-glossa-wasm
   ```

2. **Install dependencies and build the extension bundle**:

   ```bash
   cd models/glossa/extension
   bun install
   bun run build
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
```
