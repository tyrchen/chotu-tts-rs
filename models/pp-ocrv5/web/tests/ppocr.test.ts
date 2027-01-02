import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { PpOcrRecognizer } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/pp_ocrv5_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/pp_ocrv5_core_relaxed_bg.wasm");
const I8_MODEL = resolve(
  import.meta.dir,
  "../../../../studio/public/models/pp_ocrv5_mobile_i8.pocr",
);
const FIXTURE_CARD = resolve(import.meta.dir, "fixtures/bilingual_card.rgba.gz");
const FIXTURE_LINE = resolve(import.meta.dir, "fixtures/bilingual_line.rgba.gz");
const FIXTURE_RECEIPT = resolve(import.meta.dir, "fixtures/bilingual_receipt.rgba.gz");

function loadRgbaFixture(path: string): { rgba: Uint8Array; width: number; height: number } {
  const gz = new Uint8Array(readFileSync(path));
  const raw = Bun.gunzipSync(gz);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const width = dv.getUint32(0, true);
  const height = dv.getUint32(4, true);
  return { rgba: raw.subarray(8), width, height };
}

describe("PP-OCRv5 Mobile binary & WASM SIMD128 / Relaxed-SIMD", () => {
  it("verifies converted POCR v1 INT8 checkpoint header and size", () => {
    if (!existsSync(I8_MODEL)) {
      return;
    }
    const bytes = new Uint8Array(readFileSync(I8_MODEL));
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(magic).toBe("POCR");
    expect(dv.getUint16(4, true)).toBe(1);
    expect(dv.getUint16(6, true)).toBe(2);
    expect(dv.getUint32(8, true)).toBe(18_385);
    expect(bytes.byteLength).toBe(5_975_068);
  });

  it("recognizes single-line and full-image bilingual Chinese + English + Digits in WASM", async () => {
    if (!existsSync(WASM_PATH) || !existsSync(I8_MODEL)) {
      return;
    }

    const ocr = await PpOcrRecognizer.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(I8_MODEL)),
    });
    expect(ocr.vocabSize).toBe(18_385);

    // 1. Direct single-line recognition (Rec only)
    const lineFx = loadRgbaFixture(FIXTURE_LINE);
    const lineRes = ocr.recognizeLineRgba(lineFx.rgba, lineFx.width, lineFx.height);
    expect(lineRes.text).toBe("Tensa Zoo 2027 端侧推理引擎");
    expect(lineRes.confidence).toBeGreaterThan(0.85);
    expect(lineRes.elapsedMs).toBeGreaterThan(0);

    // 2. Detection only + end-to-end Det + Rec on 640x160 bilingual card
    const cardFx = loadRgbaFixture(FIXTURE_CARD);
    const detRes = ocr.detectRgba(cardFx.rgba, cardFx.width, cardFx.height);
    expect(detRes.boxes.length).toBeGreaterThanOrEqual(1);
    expect(detRes.elapsedMs).toBeGreaterThan(0);

    const cardRes = ocr.recognizeRgba(cardFx.rgba, cardFx.width, cardFx.height);
    expect(cardRes.lines.length).toBeGreaterThanOrEqual(1);
    expect(cardRes.fullText.replace(/\n/g, "")).toBe("Tensa Zoo 2027 端侧推理引擎");
    expect(cardRes.lines[0]!.confidence).toBeGreaterThan(0.85);

    // 3. Multi-line bilingual receipt (640x320, 4 lines sorted in reading order)
    const rcptFx = loadRgbaFixture(FIXTURE_RECEIPT);
    const rcptRes = ocr.recognizeRgba(rcptFx.rgba, rcptFx.width, rcptFx.height);
    expect(rcptRes.lines.length).toBe(4);
    expect(rcptRes.lines[0]!.text).toContain("咖啡馆");
    expect(rcptRes.lines[1]!.text).toContain("手冲瑰夏咖啡");
    expect(rcptRes.lines[1]!.text).toContain("48.00");
    expect(rcptRes.lines[2]!.text).toBe("Rust WASM SIMD128");
    expect(rcptRes.lines[3]!.text).toContain("订单号");
    expect(rcptRes.lines[3]!.text).toContain("2027-01-01");

    console.info(
      `[PP-OCRv5 WASM ${ocr.backend}] det(640x160)=${detRes.elapsedMs.toFixed(1)}ms | rec(line)=${lineRes.elapsedMs.toFixed(1)}ms | e2e_card=${cardRes.elapsedMs.toFixed(1)}ms | e2e_receipt(4L)=${rcptRes.elapsedMs.toFixed(1)}ms`,
    );
    console.info(`[PP-OCRv5 Receipt Output]\n${rcptRes.fullText}`);
    ocr.dispose();
  });
});
