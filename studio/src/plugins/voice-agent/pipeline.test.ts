import { describe, expect, test } from "bun:test";
import {
  DEMO_AUDIO_PRESETS,
  QUICK_PROMPTS,
  STAGE_IDS,
  TOTAL_STAGES,
  buildDeterministicReply,
  countReadyStages,
  createEmptyEngines,
  createInitialStages,
  disposeVoiceEngines,
  formatAsrEngineLabel,
  formatPiiChipLabel,
  formatPrivacyTelemetryBadge,
  formatTurnTelemetry,
  inferLangFromVoice,
  piiCategoryForLabel,
  redactWithOpenMedPii,
  resolveAsrEngine,
  summarizePiiSpans,
  transcribeWithMoonshine,
  transcribeWithTinyAsr,
  type PiiSpan,
  type WasmMoonshineHandle,
  type WasmOpenMedPiiHandle,
  type WasmTinyAsrHandle,
} from "./pipeline";

describe("voice-agent 2.0 bilingual ASR routing & runners", () => {
  test("resolveAsrEngine routes auto, explicit moonshine/tinyasr, and off modes", () => {
    expect(resolveAsrEngine("auto", "en")).toBe("moonshine");
    expect(resolveAsrEngine("auto", "zh")).toBe("tinyasr");
    expect(resolveAsrEngine("moonshine", "zh")).toBe("moonshine");
    expect(resolveAsrEngine("tinyasr", "en")).toBe("tinyasr");
    expect(resolveAsrEngine("off", "en")).toBe("none");
    expect(resolveAsrEngine("off", "zh")).toBe("none");
  });

  test("inferLangFromVoice and formatAsrEngineLabel map voices and badges accurately", () => {
    expect(inferLangFromVoice("af_heart")).toBe("en");
    expect(inferLangFromVoice("am_adam")).toBe("en");
    expect(inferLangFromVoice("zf_wenjing")).toBe("zh");
    expect(inferLangFromVoice("zm_zheyuan")).toBe("zh");

    expect(formatAsrEngineLabel("moonshine")).toContain("Moonshine-Tiny 27M");
    expect(formatAsrEngineLabel("tinyasr")).toContain("TinyASR");
    expect(formatAsrEngineLabel("none")).toContain("0 MB");
  });

  test("transcribeWithMoonshine computes transcript, xRT, and fallback cleanly", () => {
    const pcm = new Float32Array(16_000).fill(0.2);
    const mockMoonshine: WasmMoonshineHandle = {
      sample_rate: 16_000,
      vocab_size: 32_768,
      max_pos: 192,
      transcribe: () => "Hello from Moonshine",
      transcribe_json: () =>
        JSON.stringify({
          text: "  Hello from Moonshine Tiny  ",
          tokenCount: 6,
          encoderFrames: 42,
          audioSec: 1.0,
        }),
      free() {},
    };

    const res = transcribeWithMoonshine(mockMoonshine, pcm, "fallback");
    expect(res.text).toBe("Hello from Moonshine Tiny");
    expect(res.tokenCount).toBe(6);
    expect(res.audioSec).toBe(1.0);
    expect(res.xrt).toBeGreaterThan(0);

    const emptyMoonshine: WasmMoonshineHandle = {
      ...mockMoonshine,
      transcribe_json: () => JSON.stringify({ text: "   ", tokenCount: 0, audioSec: 0 }),
    };
    const fallbackRes = transcribeWithMoonshine(emptyMoonshine, pcm, "fallback text");
    expect(fallbackRes.text).toBe("fallback text");
  });

  test("transcribeWithTinyAsr prefers transcribeJsonWithGain when available", () => {
    let usedGain = false;
    const mockTinyAsr: WasmTinyAsrHandle = {
      modelInfoJson: () => "{}",
      transcribeJson: () => JSON.stringify({ text: "plain" }),
      transcribeJsonWithGain: () => {
        usedGain = true;
        return JSON.stringify({ text: "你好世界" });
      },
      free() {},
    };
    const pcm = new Float32Array(8000).fill(0.15);
    const res = transcribeWithTinyAsr(mockTinyAsr, pcm, "fallback");
    expect(usedGain).toBe(true);
    expect(res.text).toBe("你好世界");
  });

  test("bilingual demo audio presets and quick utterances cover EN, ZH, and PII", () => {
    expect(DEMO_AUDIO_PRESETS.en.url).toBe("./samples/en_demo.wav");
    expect(DEMO_AUDIO_PRESETS.zh.url).toBe("./samples/zh_demo.wav");
    expect(QUICK_PROMPTS.some((p) => p.lang === "en" && p.containsPii)).toBe(true);
    expect(QUICK_PROMPTS.some((p) => p.lang === "zh" && p.containsPii)).toBe(true);
    expect(QUICK_PROMPTS.some((p) => p.lang === "zh" && !p.containsPii)).toBe(true);
  });
});

describe("voice-agent 2.0 OpenMed-PII privacy guard stage", () => {
  test("formatPiiChipLabel and piiCategoryForLabel classify PII tags", () => {
    expect(formatPiiChipLabel("first_name")).toBe("[FIRST_NAME]");
    expect(formatPiiChipLabel("email")).toBe("[EMAIL]");
    expect(formatPiiChipLabel("[ssn]")).toBe("[SSN]");
    expect(formatPiiChipLabel("")).toBe("[PII]");

    expect(piiCategoryForLabel("first_name")).toBe("identity");
    expect(piiCategoryForLabel("email")).toBe("contact");
    expect(piiCategoryForLabel("phone_number")).toBe("contact");
    expect(piiCategoryForLabel("ssn")).toBe("financial");
    expect(piiCategoryForLabel("api_key")).toBe("secret");
    expect(piiCategoryForLabel("company_name")).toBe("temporal");
  });

  test("summarizePiiSpans deduplicates labels while counting occurrences and keeping max score", () => {
    const spans: PiiSpan[] = [
      { start: 0, end: 6, label: "first_name", text: "Daniel", score: 0.91 },
      { start: 10, end: 25, label: "email", text: "dan@example.com", score: 0.99 },
      { start: 30, end: 36, label: "first_name", text: "Carlos", score: 0.96 },
      { start: 40, end: 51, label: "ssn", text: "123-45-6789", score: 0.98 },
    ];
    const chips = summarizePiiSpans(spans);
    expect(chips.map((c) => c.chip)).toEqual(["[FIRST_NAME]", "[EMAIL]", "[SSN]"]);
    expect(chips[0]?.count).toBe(2);
    expect(chips[0]?.maxScore).toBeCloseTo(0.96, 5);
    expect(chips[1]?.category).toBe("contact");
    expect(chips[2]?.category).toBe("financial");
  });

  test("redactWithOpenMedPii masks PII before LLM/history and never leaks raw text in report", () => {
    const rawUtterance =
      "Hi I am Daniel Brooks, email dan.brooks@northstar.io, phone 415-555-0148, SSN 123-45-6789.";
    let receivedStyle = "";
    const mockPii: WasmOpenMedPiiHandle = {
      detect_json: () => "[]",
      redact_json: (_text, _minScore, maskStyle) => {
        receivedStyle = maskStyle;
        return JSON.stringify({
          redacted:
            "Hi I am [FIRST_NAME] [LAST_NAME], email [EMAIL], phone [PHONE_NUMBER], SSN [SSN].",
          spans: [
            { start: 8, end: 14, label: "first_name", text: "Daniel", score: 0.97 },
            { start: 15, end: 21, label: "last_name", text: "Brooks", score: 0.95 },
            { start: 29, end: 52, label: "email", text: "dan.brooks@northstar.io", score: 0.99 },
            { start: 60, end: 72, label: "phone_number", text: "415-555-0148", score: 0.98 },
            { start: 78, end: 89, label: "ssn", text: "123-45-6789", score: 0.99 },
          ],
        });
      },
      labels_json: () => '["first_name","last_name","email","phone_number","ssn"]',
      num_layers: () => 12,
      hidden_size: () => 384,
      free() {},
    };

    const report = redactWithOpenMedPii(mockPii, rawUtterance, 0.5);
    expect(receivedStyle).toBe("label");
    expect(report.enabled).toBe(true);
    expect(report.redactedCount).toBe(5);
    expect(report.entityChips.map((c) => c.chip)).toEqual([
      "[FIRST_NAME]",
      "[LAST_NAME]",
      "[EMAIL]",
      "[PHONE_NUMBER]",
      "[SSN]",
    ]);
    expect(report.redactedPrompt).toContain("[EMAIL]");
    expect(report.redactedPrompt).toContain("[SSN]");
    expect(report.redactedPrompt).not.toContain("dan.brooks@northstar.io");
    expect(report.redactedPrompt).not.toContain("123-45-6789");
    expect(report.latencyMs).not.toBeNull();

    // Empty input short-circuits cleanly
    const emptyReport = redactWithOpenMedPii(mockPii, "   ");
    expect(emptyReport.redactedPrompt).toBe("");
    expect(emptyReport.redactedCount).toBe(0);
  });

  test("buildDeterministicReply acknowledges Privacy Guard redaction when redactedCount > 0", () => {
    const enReply = buildDeterministicReply("Hi [FIRST_NAME], check [EMAIL]", "en", {
      speechFrames: 20,
      snrGain: "+4.0 dB SNR",
      turnProb: 0.95,
      redactedCount: 2,
    });
    expect(enReply).toContain("OpenMed-PII");
    expect(enReply).toContain("2 sensitive items");
    expect(enReply).toContain("Zero PII");

    const zhReply = buildDeterministicReply("你好，我是 [FIRST_NAME]", "zh", {
      speechFrames: 18,
      snrGain: "+3.5 dB SNR",
      turnProb: 0.9,
      redactedCount: 1,
    });
    expect(zhReply).toContain("OpenMed-PII");
    expect(zhReply).toContain("1 处敏感信息");
  });
});

describe("voice-agent 2.0 telemetry & 8-stage lifecycle", () => {
  test("formatPrivacyTelemetryBadge and formatTurnTelemetry produce clean badges", () => {
    expect(formatPrivacyTelemetryBadge(null)).toBe("Off");
    expect(
      formatPrivacyTelemetryBadge({
        enabled: true,
        redactedPrompt: "Hello world",
        entityChips: [],
        redactedCount: 0,
        latencyMs: 6.4,
        engineLabel: "OpenMed-PII 33M",
      }),
    ).toBe("Clean (0 PII) · 6.4 ms");

    const report = {
      enabled: true,
      redactedPrompt: "Contact [EMAIL] or [PHONE_NUMBER]",
      entityChips: [
        { label: "email", chip: "[EMAIL]", count: 1, maxScore: 0.99, category: "contact" as const },
        {
          label: "phone_number",
          chip: "[PHONE_NUMBER]",
          count: 1,
          maxScore: 0.97,
          category: "contact" as const,
        },
      ],
      redactedCount: 2,
      latencyMs: 11.25,
      engineLabel: "OpenMed-PII 33M",
    };
    expect(formatPrivacyTelemetryBadge(report)).toBe("2 PII masked · 11.3 ms");

    const summary = formatTurnTelemetry({
      asrEngine: "moonshine",
      asrLatencyMs: 88,
      asrSpeedLabel: "28.5× RT",
      privacy: report,
      e2eMs: 312,
    });
    expect(summary.summaryLine).toContain("Moonshine-Tiny 27M (EN) (28.5× RT, 88 ms)");
    expect(summary.summaryLine).toContain("PII Guard: 2 masked [EMAIL] [PHONE_NUMBER] (11.3 ms)");
    expect(summary.summaryLine).toContain("E2E 312 ms");
  });

  test("8-stage initial state, ready counting, and full engine disposal (including moonshine & pii)", () => {
    expect(TOTAL_STAGES).toBe(8);
    const stages = createInitialStages();
    expect(Object.keys(stages)).toHaveLength(8);
    expect(countReadyStages(stages)).toBe(0);

    stages[STAGE_IDS.ASR] = { state: "done", latencyMs: 75, detail: "Moonshine" };
    stages[STAGE_IDS.PRIVACY_GUARD] = { state: "done", latencyMs: 12, detail: "2 PII masked" };
    stages[STAGE_IDS.TTS] = { state: "ready", latencyMs: null, detail: "Ready" };
    expect(countReadyStages(stages)).toBe(3);

    const engines = createEmptyEngines();
    let freed = 0;
    const mk = () => ({ free: () => { freed++; } });
    engines.asr = mk() as unknown as NonNullable<typeof engines.asr>;
    engines.moonshine = mk() as unknown as NonNullable<typeof engines.moonshine>;
    engines.pii = mk() as unknown as NonNullable<typeof engines.pii>;
    engines.smollm2 = mk() as unknown as NonNullable<typeof engines.smollm2>;
    disposeVoiceEngines(engines);

    expect(freed).toBe(4);
    expect(engines.asr).toBeNull();
    expect(engines.moonshine).toBeNull();
    expect(engines.pii).toBeNull();
    expect(engines.smollm2).toBeNull();
  });
});
