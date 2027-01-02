# glossa-web

[Live Studio (GitHub Pages)](https://tyrchen.github.io/tensa-zoo/#/studio/glossa) · [GitHub](https://github.com/tyrchen/tensa-zoo) · [Weights (HF)](https://huggingface.co/mlpupil/tensa-zoo-models)

**Zero-backend English → Chinese neural machine translation for browsers** powered by a pure-Rust `#![forbid(unsafe_code)]` `wasm32 + simd128` / `+relaxed-simd` engine with:

- **32.6 MiB `Q4_Mixed` `.glm` weights** (`52.6M` Looped Deep Encoder + Shallow Pointer-SSRU Decoder), unpacked on startup into aligned INT8 blocks in ~55 ms (`WMT24++ n=200 chrF = 32.84`, beating Firefox Translations' `32.77`)
- **Pass-1 Deterministic Glossary Locking** via `.glx` v2 domain-scoped lexicon (`370` technical terms, `0.00` WMT24++ regression) + hot-swappable runtime user overrides
- **Markdown & Code Shield** preserving fenced code blocks, inline code spans, URLs, file paths, and CLI flags verbatim (`0/20` leaks, `100%` structural fidelity)
- **Parallel Chunking Helpers** (`splitDocumentChunks`, `assembleStreamingOutput`) for multi-worker browser translation

## Install

```bash
npm install glossa-web
# or
bun add glossa-web
```

## Quick Start

```ts
import { Glossa } from "glossa-web";

const glossa = await Glossa.create({
  glmUrl: "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/glossa_en2zh_v6_q4_mixed.glm",
  glxUrl: "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/glossa_en2zh_v5_6.glx",
  vocabUrl: "https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/glossa_vocab_32k.json",
});

// Deterministic runtime glossary override (Pass-1 anchoring + Pointer-Copy Gate)
glossa.setTerm("kernel", "霜月内核");

const { text, tokens, elapsedMs, lockedTerms } = glossa.translateWithStats(
  "The kernel schedules memory allocations at compile time.",
  { mode: "auto", usePrevContext: true },
);

console.log(text, `${tokens} tok in ${elapsedMs.toFixed(1)} ms`, lockedTerms);
glossa.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
