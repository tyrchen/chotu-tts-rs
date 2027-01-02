import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { OpenMedPiiModel } from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/openmed_pii_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/openmed_pii_core_relaxed_bg.wasm");
const Q4_CANDIDATES = [
  resolve(import.meta.dir, "../../../../studio/public/models/openmed_pii_33m_q4.pii"),
  resolve(import.meta.dir, "../../../../../tensa-zoo/studio/public/models/openmed_pii_33m_q4.pii"),
];

function findRealModel(): string | undefined {
  return Q4_CANDIDATES.find((p) => existsSync(p));
}

describe("OpenMed-PII 33M Privacy Redaction / NER WASM", () => {
  it("detects and redacts realistic PII spans with exact UTF-16 offsets", async () => {
    const modelPath = findRealModel();
    if (!existsSync(WASM_PATH) || !modelPath) {
      return;
    }

    const pii = await OpenMedPiiModel.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(modelPath)),
    });

    expect(pii.numLayers).toBe(12);
    expect(pii.hiddenSize).toBe(384);
    expect(pii.labels.length).toBe(54);
    expect(pii.labels).toContain("email");
    expect(pii.labels).toContain("ssn");
    expect(pii.labels).toContain("phone_number");
    expect(pii.labels).toContain("credit_debit_card");

    const medicalNote =
      "Patient Maria Gonzalez (DOB 04/18/1986, SSN 123-45-6789) resides at 742 Evergreen Terrace, Springfield. Email maria.gonzalez@example.com or call (415) 555-0199.";

    // Warmup
    pii.detect("Hello world", 0.5);

    const t0 = performance.now();
    const res = pii.redact(medicalNote, { minScore: 0.5, maskStyle: "label" });
    const elapsedMs = performance.now() - t0;

    expect(res.spans.length).toBeGreaterThanOrEqual(5);
    for (const span of res.spans) {
      expect(medicalNote.slice(span.start, span.end)).toBe(span.text);
      expect(span.score).toBeGreaterThanOrEqual(0.5);
    }

    const has = (label: string, needle: string) =>
      res.spans.some((s) => s.label === label && s.text.includes(needle));
    expect(has("first_name", "Maria")).toBe(true);
    expect(has("last_name", "Gonzalez")).toBe(true);
    expect(has("email", "maria.gonzalez@example.com")).toBe(true);
    expect(has("ssn", "123-45-6789")).toBe(true);
    expect(has("phone_number", "555-0199")).toBe(true);

    expect(res.redacted).not.toContain("maria.gonzalez@example.com");
    expect(res.redacted).not.toContain("123-45-6789");
    expect(res.redacted).toContain("[EMAIL]");
    expect(res.redacted).toContain("[SSN]");

    // Asterisks mode
    const masked = pii.redact(medicalNote, { minScore: 0.5, maskStyle: "asterisks" });
    expect(masked.redacted).toContain("***");
    expect(masked.redacted).not.toContain("123-45-6789");

    // Support ticket with credit card + address + account number
    const supportTicket =
      "Hi team, my name is Daniel Brooks (dan.brooks@northstar.io, 415-555-0148). I was double-charged on Visa card 4532 8910 2234 5678 for an order shipped to 742 Evergreen Terrace, Austin, TX 78701. Please refund account 90482155.";
    const ticketRes = pii.redact(supportTicket, { minScore: 0.5, maskStyle: "label" });
    expect(ticketRes.spans.some((s) => s.label === "credit_debit_card")).toBe(true);
    expect(ticketRes.spans.some((s) => s.label === "street_address")).toBe(true);
    expect(ticketRes.spans.some((s) => s.label === "account_number")).toBe(true);
    expect(ticketRes.redacted).toContain("[CREDIT_DEBIT_CARD]");
    expect(ticketRes.redacted).not.toContain("4532 8910 2234 5678");
    for (const span of ticketRes.spans) {
      expect(supportTicket.slice(span.start, span.end)).toBe(span.text);
    }

    // DevOps log with IPv4, MAC, password, URL
    const devopsLog =
      "2026-04-12 09:41:22 WARN auth_svc: User jchen_ops (jchen@acmecloud.com) from IP 192.168.14.88 (MAC 00:1A:2B:3C:4D:5E) failed login using password mySecretPass99! on https://internal.acmecloud.com/hook";
    const logRes = pii.redact(devopsLog, { minScore: 0.5, maskStyle: "label" });
    expect(logRes.spans.some((s) => s.label === "ipv4" && s.text === "192.168.14.88")).toBe(true);
    expect(logRes.spans.some((s) => s.label === "password")).toBe(true);
    expect(logRes.spans.some((s) => s.label === "url")).toBe(true);
    expect(logRes.redacted).not.toContain("192.168.14.88");
    expect(logRes.redacted).not.toContain("mySecretPass99!");

    // Verify Unicode / emoji UTF-16 offset alignment
    const unicodeText = "🔒 客户：John Carter，邮箱 john.carter@acme.io";
    const uniSpans = pii.detect(unicodeText, 0.5);
    expect(uniSpans.length).toBeGreaterThanOrEqual(1);
    for (const span of uniSpans) {
      expect(unicodeText.slice(span.start, span.end)).toBe(span.text);
    }

    console.info(
      `[openmed-pii-web] caps=${JSON.stringify(pii.capabilities)} spans=${res.spans.length} latency=${elapsedMs.toFixed(1)}ms redacted="${res.redacted}"`,
    );

    pii.dispose();
  });
});
