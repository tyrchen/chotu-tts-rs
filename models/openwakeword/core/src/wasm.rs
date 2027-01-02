//! WebAssembly (`wasm-bindgen`) bindings for streaming OpenWakeWord multi-wake-word KWS.

use wasm_bindgen::prelude::*;

use crate::engine::{CHUNK_SAMPLES, OpenWakeWordEngine, SAMPLE_RATE};

/// WebAssembly handle for streaming OpenWakeWord multi-wake-word detection (16 kHz, 80 ms steps).
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmOpenWakeWord {
    inner: OpenWakeWordEngine,
}

#[wasm_bindgen]
impl WasmOpenWakeWord {
    /// Instantiates an OpenWakeWord engine from an `OWW1` (`.oww`) binary buffer.
    #[wasm_bindgen(constructor)]
    pub fn new(oww_bytes: &[u8]) -> Result<Self, JsValue> {
        let inner =
            OpenWakeWordEngine::from_bytes(oww_bytes).map_err(tensa_zoo_rt::wasm::to_js_err)?;
        Ok(Self { inner })
    }

    /// Expected input sample rate (`16000`).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    /// Streaming step size in samples (`1280` = 80 ms at 16 kHz).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn chunk_samples(&self) -> usize {
        CHUNK_SAMPLES
    }

    /// Number of bundled wake-word models.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn wake_word_count(&self) -> usize {
        self.inner.wake_word_count()
    }

    /// Returns bundled wake-word names as a JSON string array (e.g. `["hey_jarvis","alexa","hey_mycroft"]`).
    #[wasm_bindgen]
    #[must_use]
    pub fn wake_word_names_json(&self) -> String {
        let names = self.inner.wake_word_names();
        let mut out = String::from("[");
        for (i, name) in names.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            for ch in name.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        out.push(']');
        out
    }

    /// Returns runtime SIMD capability metadata as JSON.
    #[wasm_bindgen]
    #[must_use]
    pub fn capabilities_json() -> String {
        tensa_zoo_rt::wasm::runtime_capabilities_json()
    }

    /// Resets the streaming PCM ring, Mel window, and embedding history buffers.
    #[wasm_bindgen]
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Processes an arbitrary 16 kHz mono PCM slice and returns the peak probability per wake word.
    #[wasm_bindgen]
    pub fn process_pcm(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.inner.process_pcm(pcm_16k)
    }

    /// Resets state, scores a full 16 kHz utterance, and returns the peak probability per wake word.
    #[wasm_bindgen]
    pub fn score_pcm(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.inner.score_pcm(pcm_16k)
    }

    /// Processes arbitrary 16 kHz PCM and returns flattened `[num_steps * wake_word_count]` scores.
    #[wasm_bindgen]
    pub fn process_pcm_timeline(&mut self, pcm_16k: &[f32]) -> Vec<f32> {
        self.inner.process_pcm_timeline(pcm_16k)
    }

    /// Returns the most recently computed per-wake-word probabilities `[0, 1]`.
    #[wasm_bindgen]
    #[must_use]
    pub fn last_scores(&self) -> Vec<f32> {
        self.inner.last_scores().to_vec()
    }
}
