# bge-zh-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/bge-zh) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend Chinese + English 512-dim semantic embeddings (`BAAI/bge-small-zh-v1.5`)** powered by a bundled `~60 KB` pure-Rust `wasm32+simd128` (+ `relaxed-simd` SDOT) engine with built-in 21K WordPiece tokenizer (`12.6 MiB` Q4 weights).

## Install

```bash
npm install bge-zh-web
```

## Quick Start

```ts
import { BgeZhEmbedder } from "bge-zh-web";

const embedder = await BgeZhEmbedder.create({ precision: "q4" });
const vec = embedder.embed("纯 Rust WebAssembly 端侧语义向量检索");
const ranked = embedder.rank("浏览器离线 AI", ["Rust WASM 端侧推理", "今日天气预报"]);
console.log(vec.length, ranked[0]);
embedder.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
