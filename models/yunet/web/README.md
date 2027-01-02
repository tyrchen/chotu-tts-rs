# yunet-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/yunet) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Ultra-tiny browser real-time face detection + 5-point facial landmarks (OpenCV YuNet)** powered by a bundled pure-Rust `wasm32+simd128` engine (`107 KiB` FP16 weights, zero ONNX Runtime).

## Install

```bash
npm install yunet-web
```

## Quick Start

```ts
import { YuNetDetector } from "yunet-web";

const detector = await YuNetDetector.create();
const { faces, elapsedMs } = detector.detectRgba(imageData.data, imageData.width, imageData.height);
console.log(`Found ${faces.length} faces in ${elapsedMs.toFixed(1)} ms`, faces[0]?.landmarks);
detector.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
