import { Languages } from "lucide-react";
import { lazyWorkspace, type ZooModelPlugin } from "../types";

export const opusMtPlugin: ZooModelPlugin = {
  id: "opus-mt",
  category: "nlp",
  icon: Languages,
  name: { en: "OPUS-MT EN→ZH", zh: "OPUS-MT 英译中翻译" },
  shortName: { en: "OPUS-MT EN→ZH", zh: "OPUS-MT 英译中" },
  tagline: {
    en: "Offline English-to-Chinese MarianMT Translator (41.4 MiB Q4 · Viterbi SentencePiece · KV-Cache)",
    zh: "浏览器纯离线英译中 MarianMT 翻译引擎（41.4 MiB Q4 · Viterbi SentencePiece · 交叉注意力缓存）",
  },
  description: {
    en: "Zero-dependency 6+6 MarianMT encoder-decoder neural machine translator (Helsinki-NLP/opus-mt-en-zh, Apache-2.0) built on tensa-cpu-kernels with pure-Rust Viterbi Unigram SentencePiece tokenizer, precomputed cross-attention KV-cache, Group-64 Q4 4-row packed SDOT decoder, and greedy / beam search decoding.",
    zh: "基于 tensa-cpu-kernels 的纯 Rust 6+6 MarianMT 编码器-解码器神经机器翻译引擎（Helsinki-NLP/opus-mt-en-zh，Apache-2.0），内置纯 Rust Viterbi Unigram SentencePiece 分词器、交叉注意力 KV 预计算缓存、Group-64 Q4 4 行打包 SDOT 解码器与贪心/束搜索解码。",
  },
  badges: ["6+6 MarianMT", "41.4 MiB Q4", "EN → ZH", "Relaxed-SIMD"],
  metrics: [
    { label: { en: "WASM Engine", zh: "WASM 引擎" }, value: "110.5 KB", accent: "accent" },
    { label: { en: "Weights (Q4)", zh: "模型权重" }, value: "41.4 MiB", accent: "metal" },
    { label: { en: "Translation", zh: "单句耗时" }, value: "22–50 ms", accent: "emerald" },
    { label: { en: "Vocab", zh: "共享词表" }, value: "65K SPM" },
  ],
  architecture: {
    en: "6+6 Post-LN MarianMT Encoder-Decoder (512d, 8 Heads, 2048 Swish FFN, Sinusoidal Pos, 65K Tied Unigram SPM)",
    zh: "6+6 Post-LN MarianMT 编码器-解码器（512 维、8 头、2048 Swish FFN、正弦位置编码、65K 共享 Unigram SentencePiece）",
  },
  coreCrate: "opus-mt-core",
  trainCrate: "tensa-cpu-kernels",
  npmPackage: "opus-mt-web",
  wasmArtifacts: [
    {
      label: "opus_mt_core_bg.wasm (simd128)",
      path: "./vendor/opus_mt_core_bg.wasm",
      sizeHint: "110.5 KB (47.4 KB gz)",
    },
    {
      label: "opus_mt_core_relaxed_bg.wasm (relaxed-simd SDOT)",
      path: "./vendor/opus_mt_core_relaxed_bg.wasm",
      sizeHint: "123.8 KB (52.9 KB gz)",
    },
  ],
  trainCommand:
    "curl -fsSL https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main/opus_mt_en_zh_q4.omt -o studio/public/models/opus_mt_en_zh_q4.omt",
  Component: lazyWorkspace(() => import("./OpusMtWorkspace"), "OpusMtWorkspace"),
};
