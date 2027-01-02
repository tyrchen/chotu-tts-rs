# moonshine-tiny-web

Pure-Rust `#![forbid(unsafe_code)]` WebAssembly SIMD128 / Relaxed-SIMD browser & Bun SDK for [`UsefulSensors/moonshine-tiny`](https://huggingface.co/UsefulSensors/moonshine-tiny) (MIT License, 27.1M English ASR).

## Usage

```ts
import { MoonshineModel } from "moonshine-tiny-web";

const asr = await MoonshineModel.create({
  modelUrl: "./models/moonshine_tiny_q4.mshn",
});

const result = asr.transcribeWithStats(pcm16kFloat32);
console.log(result.text, `${result.rtf.toFixed(3)} RTF`);

asr.dispose();
```
