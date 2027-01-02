# smolvlm-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/smolvlm) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend browser Visual Question Answering (VQA) Vision-Language Model (`HuggingFaceTB/SmolVLM-256M-Instruct`)** powered by a pure-Rust `wasm32+simd128` / `relaxed-simd` engine with a 12-layer SigLIP-512 ViT, 4×4 Pixel-Shuffle connector, 30-layer Llama-GQA decoder (Group-64 Q4 4-row packed SDOT), and 4 MiB chunked streaming WASM loading.

## Install

```bash
npm install smolvlm-web
```

## Quick Start

```ts
import { SmolVlmModel } from "smolvlm-web";

const vlm = await SmolVlmModel.create({
  onProgress: (p) => console.log(p.loaded, p.total, p.source),
});
const res = await vlm.askStream(
  rgba,
  width,
  height,
  "Describe this image in one sentence.",
  (ev) => console.log(ev.tokenText),
  { maxNewTokens: 64, temperature: 0 },
);
console.log(res.answer, `vision=${res.visionMs.toFixed(0)}ms`, `${res.tokensPerSec.toFixed(1)} tok/s`);
vlm.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
