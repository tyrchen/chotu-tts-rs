import type {
  GlossaryEntry,
  OffscreenToWorkerMessage,
  WorkerToOffscreenMessage,
} from "./types";
import init, { WasmGlossa } from "./vendor/glossa_core.js";

let wasmInitialized = false;
let translator: WasmGlossa | null = null;
let workerId = 0;

function post(msg: WorkerToOffscreenMessage): void {
  self.postMessage(msg);
}

function applyTerms(termsList: readonly GlossaryEntry[]): void {
  if (!translator) return;
  translator.clear_terms();
  for (const { source, target } of termsList) {
    translator.set_term(source, target);
  }
}

self.addEventListener("message", async (e: MessageEvent<OffscreenToWorkerMessage>) => {
  const msg = e.data;
  try {
    if (msg.type === "init") {
      workerId = msg.workerId;
      if (!wasmInitialized) {
        await init({ module_or_path: msg.wasmModule });
        wasmInitialized = true;
      }
      const t0 = performance.now();
      if (translator) {
        translator.free();
        translator = null;
      }
      translator = new WasmGlossa(msg.glmBytes, msg.glxBytes, msg.vocabText);
      const initMs = performance.now() - t0;
      if (Array.isArray(msg.terms) && msg.terms.length > 0) {
        applyTerms(msg.terms);
      }
      post({
        type: "ready",
        requestId: msg.requestId,
        workerId,
        initMs,
        vocabSize: translator.vocab_size(),
        lexiconEntries: translator.lexicon_entries(),
        simd: WasmGlossa.is_simd_enabled(),
      });
      return;
    }

    if (msg.type === "setTerms") {
      applyTerms(msg.terms);
      return;
    }

    if (msg.type === "translateBlock") {
      if (!translator) {
        post({
          type: "error",
          workerId,
          jobId: msg.jobId,
          message: "Glossa worker is not initialized",
        });
        return;
      }
      const translated = translator.translate_with_mode(
        msg.text,
        msg.mode,
        msg.usePrevContext,
      );
      const tokens = translated ? Math.max(1, translator.token_count(translated)) : 0;
      post({
        type: "blockResult",
        workerId,
        jobId: msg.jobId,
        blockId: msg.blockId,
        translated,
        tokens,
      });
    }
  } catch (err) {
    post({
      type: "error",
      workerId,
      jobId: msg.type === "translateBlock" ? msg.jobId : undefined,
      requestId: msg.type === "init" ? msg.requestId : undefined,
      message: err instanceof Error ? err.message : String(err),
    });
  }
});
