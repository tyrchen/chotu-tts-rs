# silero-vad-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/silero-vad) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend streaming Silero VAD v5 for browsers & Bun** powered by a bundled pure-Rust `wasm32+simd128` engine (`~36 KB` WASM, `308 KB` INT8 / `606 KB` FP16 weights, zero ONNX Runtime).

## Install

```bash
npm install silero-vad-web
```

## Quick Start

```ts
import { SileroVAD } from "silero-vad-web";

const vad = await SileroVAD.create({ precision: "fp16" });
const prob = vad.processChunk(pcm512At16k); // 32 ms streaming frame -> [0, 1]
const { segments, realtimeFactor } = vad.analyze(fullPcm16k);
console.log(prob, segments, `${realtimeFactor.toFixed(0)}x RT`);
vad.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
