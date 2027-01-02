import { ShieldCheck } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const openmedPiiPlugin: ZooModelPlugin = {
  id: "openmed-pii",
  category: "nlp",
  icon: ShieldCheck,
  name: { en: "OpenMed-PII 33M Redactor", zh: "OpenMed-PII 33M 隐私脱敏" },
  shortName: { en: "OpenMed-PII", zh: "OpenMed 脱敏" },
  tagline: {
    en: "Zero-Upload 54-Class PII Detection & Redaction in Browser (12L BERT · 17.7 MiB Q4)",
    zh: "零上传 54 类 PII 实体识别与实时脱敏（12 层 BERT · 17.7 MiB Q4 · 纯前端）",
  },
  description: {
    en: "Zero-dependency 12-layer BERT token classifier (OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1, Apache-2.0) built on tensa-cpu-kernels with embedded 30.5K WordPiece offset-preserving tokenizer, BIO span aggregation, and Group-64 Q4 SDOT kernels to detect and redact 54 PII classes (emails, SSNs, cards, names, addresses, API keys, IPs, medical IDs) with zero data leaving the browser.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust 12 层 BERT 词元分类脱敏引擎（OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1，Apache-2.0），内置 30.5K 偏移精确对齐 WordPiece 分词器、BIO 实体聚合与 Group-64 Q4 SDOT 内核，在浏览器本地实时检测并脱敏 54 类敏感信息（邮箱、社保号、银行卡、姓名、地址、API 密钥、IP、病历号等），数据绝不离端。",
  },
  badges: ["135 KB WASM", "17.7 MiB Q4", "54 PII Classes", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "135 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "17.7 MiB", accent: "metal" },
    { label: { en: "PII Classes", zh: "敏感实体类" }, value: "54", accent: "emerald" },
    { label: { en: "Params", zh: "参数量" }, value: "33.4M" },
  ],
  architecture: {
    en: "12-Layer BERT Token Classifier (384d, 12 Heads, 1536 FFN, 30.5K Offset WordPiece + 106-Class BIO Head + Sliding Window)",
    zh: "12 层 BERT 词元分类器（384 维、12 头、1536 FFN、偏移对齐 30.5K WordPiece + 106 类 BIO 分类头 + 长文本滑窗）",
  },
  coreCrate: "openmed-pii-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "openmed-pii-web",
  wasmArtifacts: [
    {
      label: "openmed_pii_core_bg.wasm (simd128)",
      path: "./vendor/openmed_pii_core_bg.wasm",
      sizeHint: "135 KB (55.3 KB gz)",
    },
    {
      label: "openmed_pii_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/openmed_pii_core_relaxed_bg.wasm",
      sizeHint: "148 KB (60.8 KB gz)",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/openmed_pii_33m_q4.pii -o studio/public/models/openmed_pii_33m_q4.pii",
  Component: lazyWorkspace(() => import("./OpenMedPiiWorkspace"), "OpenMedPiiWorkspace"),
};
