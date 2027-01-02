# openmed-pii-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/#/studio/openmed-pii) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-backend client-side PII redaction & 54-class NER engine (`OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1`, Apache-2.0)** powered by a pure-Rust `wasm32+simd128` / `relaxed-simd` 12-layer BERT token classifier with Group-64 Q4 SDOT kernels and embedded WordPiece tokenization. Sensitive text never leaves the browser.

## Install

```bash
npm install openmed-pii-web
```

## Quick Start

```ts
import { OpenMedPiiModel } from "openmed-pii-web";

const pii = await OpenMedPiiModel.create();
const { redacted, spans } = pii.redact(
  "Contact Maria Gonzalez at maria.gonzalez@example.com or SSN 123-45-6789.",
  { minScore: 0.5, maskStyle: "label" },
);
console.log(redacted);
// Contact [FIRST_NAME] [LAST_NAME] at [EMAIL] or SSN [SSN].
console.log(spans);
pii.dispose();
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
