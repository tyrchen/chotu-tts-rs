# Glossa (`en -> zh`)

Zero-dependency pure-Rust (`#![forbid(unsafe_code)]`) English-to-Chinese neural machine translation engine trained end-to-end on [`tensa`](https://github.com/tyrchen/tensa) with:

- **Architecture**: `GlossaV5Deep` (`52.61M` params) — 6-layer Transformer encoder + 4-layer Pointer-SSRU decoder (`d=512`, `h=8`, `ffn=2048`, `32,768` factorized Unigram vocabulary, `max_seq_len=320`).
- **Dual-Channel Anchoring**: Pass-1 `DocumentAnalyzer` locks domain-scoped technical terms (`glossa_en2zh_v5_5.glx`, ~370 curated entries + 32K CSR lexical shortlist) and hot-swappable runtime user overrides via the Pointer-Copy Gate.
- **Markdown & Code Shielding**: Preserves YAML frontmatter, fenced code blocks, inline `` `code` ``, URLs, file paths, and CLI flags with 100% byte-exact fidelity and `0` placeholder leaks.
- **Quantization & Speed**: `32.6 MiB` raw `Q4_Mixed` `.glm` (`30.46 MB` `.zst`, 14.5% smaller than Firefox Bergamot v3.0), unpacked in ~55 ms to aligned `i8` for full WASM SIMD128 speed (`WMT24++ n=200 chrF = 32.84`, beating Firefox `32.77`), with parallel 4–6 Web Worker pooling (`~2,000–2,800 zh-chars/s`).

## Layout

- `core/` (`glossa-core`): Pure-Rust `#![forbid(unsafe_code)]` inference kernel, tokenizer, Markdown/code shield, and `.glm`/`.glx` binary readers (native + `wasm32-unknown-unknown`).
- `cli/` (`glossa-cli`, binary `glossa`): Zero-dependency pure-Rust Markdown translator (file/stdin/recursive directory, multi-threaded shared `GlossaEngine`), pure-Rust `.glx` v1 lexicon extender (`data/v5_6_idioms.tsv`), and `chrF` evaluator.
- `web/` (`glossa-web`): TypeScript browser SDK with lossless Markdown chunking and out-of-order streaming assembly.
- `train/` (`glossa-train`): Standalone pure-Rust GPU trainer powered by `tensa` (BF16 autocast, W4A8 QAT STE, offline `--mine-cpo-only`, and Stage-3 CPO).
