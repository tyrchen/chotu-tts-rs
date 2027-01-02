# opus-mt-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/opus-mt) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend offline English-to-Chinese neural machine translator (`Helsinki-NLP/opus-mt-en-zh`)** powered by a pure-Rust `wasm32+simd128` / `relaxed-simd` MarianMT 6+6 engine with Viterbi SentencePiece tokenization, Q4 SDOT kernels, and streaming chunked WASM loading.

## Install

```bash
npm install opus-mt-web
```

## Quick Start

```ts
import { OpusMt } from "opus-mt-web";

const mt = await OpusMt.create({
  onProgress: (p) => console.log(p.loaded, p.total, p.source),
});
const res = mt.translateWithStats("Machine learning runs directly in your browser.");
console.log(res.text, `${res.latencyMs.toFixed(1)} ms`);
mt.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
