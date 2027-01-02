import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { BgeZhEmbedder } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/bge_zh_core_bg.wasm");
const Q4_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/bge_small_zh_v15_q4.bge");

describe("BGE-small-zh-v1.5 WASM SIMD128", () => {
  it("ranks semantically relevant Chinese & English passages highest", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(Q4_MODEL)) {
      return;
    }
    const embedder = await BgeZhEmbedder.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      modelBytes: new Uint8Array(readFileSync(Q4_MODEL)),
    });

    expect(embedder.embeddingDim).toBe(512);
    const ids = embedder.tokenize("浏览器端纯 Rust 推理", 64);
    expect(ids[0]).toBe(101); // [CLS]
    expect(ids[ids.length - 1]).toBe(102); // [SEP]

    const ranked = embedder.rank("浏览器端如何用 Rust 运行超轻量语音模型？", [
      "今天北京天气晴朗，最高气温 25 度。",
      "tensa-zoo 使用纯 Rust 编译 WebAssembly SIMD128 推理引擎，在浏览器离线运行小模型。",
      "番茄炒蛋的做法：先炒鸡蛋再加入西红柿。",
    ]);

    expect(ranked[0]!.index).toBe(1);
    expect(ranked[0]!.score).toBeGreaterThan(0.65);
    expect(ranked[0]!.score).toBeGreaterThan(ranked[1]!.score + 0.2);
    embedder.dispose();
  });
});
