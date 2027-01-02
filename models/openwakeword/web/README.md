# openwakeword-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/openwakeword) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend streaming multi-wake-word OpenWakeWord KWS (`hey_jarvis`, `alexa`, `hey_mycroft`)** powered by a bundled pure-Rust `wasm32+simd128` (+ `relaxed-simd`) engine (`1.06 MiB` INT8 weights, zero ONNX Runtime).

## Install

```bash
npm install openwakeword-web
```

## Quick Start

```ts
import { OpenWakeWord } from "openwakeword-web";

const oww = await OpenWakeWord.create();
const scores = oww.processPcm(micChunk1280At16k, 0.5); // 80 ms streaming step
const { detected, elapsedMs } = oww.analyze(utterancePcm16k);
console.log(scores, detected, `${elapsedMs.toFixed(1)} ms`);
oww.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
