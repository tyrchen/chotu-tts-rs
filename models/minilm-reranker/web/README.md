# minilm-reranker-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/minilm-reranker) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend browser cross-encoder semantic reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`)** powered by a pure-Rust `wasm32+simd128` / `relaxed-simd` 6-layer BERT engine with Q4 SDOT kernels and embedded WordPiece tokenization.

## Install

```bash
npm install minilm-reranker-web
```

## Quick Start

```ts
import { MiniLmReranker } from "minilm-reranker-web";

const reranker = await MiniLmReranker.create();
const ranked = reranker.rerank("How does WASM SIMD speed up inference?", [
  "WebAssembly SIMD128 vectorizes float32 and int8 dot products directly in browsers.",
  "How to brew pour-over coffee at home.",
]);
console.log(ranked);
reranker.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
