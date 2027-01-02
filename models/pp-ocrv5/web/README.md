# pp-ocrv5-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/pp-ocrv5) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend browser bilingual OCR (PP-OCRv5 Mobile Det + Rec: Chinese, English, Digits)** powered by a bundled pure-Rust `wasm32+simd128` (+ `relaxed-simd`) engine (`5.70 MiB` INT8 weights + 18,385-char dictionary, zero ONNX Runtime).

## Install

```bash
npm install pp-ocrv5-web
```

## Quick Start

```ts
import { PpOcrRecognizer } from "pp-ocrv5-web";

const ocr = await PpOcrRecognizer.create({ precision: "i8" });
const { lines, fullText, elapsedMs } = ocr.recognizeRgba(imageData.data, imageData.width, imageData.height);
console.log(`${lines.length} lines in ${elapsedMs.toFixed(0)} ms:\n${fullText}`);
ocr.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
