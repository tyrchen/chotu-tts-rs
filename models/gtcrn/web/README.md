# gtcrn-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/gtcrn) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend streaming GTCRN 16 kHz speech enhancement & noise suppression for browsers & Bun** powered by a bundled pure-Rust `wasm32+simd128` engine (`104 KB` FP16 weights, zero ONNX Runtime).

## Install

```bash
npm install gtcrn-web
```

## Quick Start

```ts
import { GtcrnDenoiser } from "gtcrn-web";

const denoiser = await GtcrnDenoiser.create();
const cleanFrame = denoiser.processFrame(noisyFrame256At16k); // 16 ms streaming hop
const { pcm, realtimeFactor } = denoiser.denoise(noisyPcm16k);
console.log(cleanFrame.length, pcm.length, `${realtimeFactor.toFixed(1)}x RT`);
denoiser.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
