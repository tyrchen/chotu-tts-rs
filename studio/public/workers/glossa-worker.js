import init, { WasmGlossa } from "../vendor/glossa_core.js";

let wasmInitialized = false;
let translator = null;
let workerId = 0;

function applyTerms(termsList) {
  if (!translator) return;
  translator.clear_terms();
  for (const { source, target } of termsList) {
    translator.set_term(source, target);
  }
}

self.addEventListener("message", async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "init") {
      workerId = msg.workerId ?? 0;
      if (!wasmInitialized) {
        await init({ module_or_path: msg.wasmModule || msg.wasmUrl });
        wasmInitialized = true;
      }
      const t0 = performance.now();
      if (translator) {
        translator.free();
        translator = null;
      }
      translator = new WasmGlossa(msg.glmBytes, msg.glxBytes, msg.vocabText);
      const initMs = performance.now() - t0;
      if (Array.isArray(msg.terms)) {
        applyTerms(msg.terms);
      }
      self.postMessage({
        type: "ready",
        requestId: msg.requestId,
        workerId,
        initMs,
        vocabSize: translator.vocab_size(),
        lexiconEntries: translator.lexicon_entries(),
        simd: WasmGlossa.is_simd_enabled(),
      });
    } else if (msg.type === "setTerms") {
      applyTerms(msg.terms || []);
    } else if (msg.type === "inspectTerms") {
      if (!translator) return;
      let lockedTerms = [];
      try {
        lockedTerms = JSON.parse(translator.inspect_terms(msg.text || ""));
      } catch {
        lockedTerms = [];
      }
      self.postMessage({
        type: "terms",
        workerId,
        jobId: msg.jobId,
        lockedTerms,
      });
    } else if (msg.type === "translateChunk") {
      if (!translator) {
        self.postMessage({
          type: "error",
          workerId,
          jobId: msg.jobId,
          message: "Glossa worker is not initialized",
        });
        return;
      }
      const mode = msg.mode || "auto";
      const usePrevContext = msg.usePrevContext ?? true;
      const translated = translator.translate_with_mode(msg.text || "", mode, usePrevContext);
      const tokens = Math.max(1, translator.token_count(translated));
      self.postMessage({
        type: "chunkResult",
        workerId,
        jobId: msg.jobId,
        chunkIdx: msg.chunkIdx,
        segIdx: msg.segIdx,
        translated,
        tokens,
      });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      workerId,
      jobId: msg.jobId,
      requestId: msg.requestId,
      message: err?.message || String(err),
    });
  }
});
