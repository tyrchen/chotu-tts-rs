# smollm2-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/smollm2) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend browser instruction-following chat LLM (`HuggingFaceTB/SmolLM2-135M-Instruct`)** powered by a pure-Rust `wasm32+simd128` / `relaxed-simd` engine with Group-64 Q4 4-row packed SDOT, RoPE, SwiGLU, GQA KV-Cache, and streaming chunked WASM loading.

## Install

```bash
npm install smollm2-web
```

## Quick Start

```ts
import { SmolLm2 } from "smollm2-web";

const llm = await SmolLm2.create({
  onProgress: (p) => console.log(p.loaded, p.total, p.source),
});
const res = await llm.chatStream("Explain what Rust is in one sentence.", {
  maxNewTokens: 64,
  temperature: 0.3,
});
console.log(res.reply, `${res.tokensPerSec.toFixed(1)} tok/s`);
llm.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
