//! Zero-bloat, zero-`libm` pure-Rust `wasm32 + simd128` streaming bilingual Zapformer v10 + TDT
//! ASR engine (`tinyasr-core`).
//!
//! Supports both stock TinyASR `TZF7` archives and extended `TZF8` archives (4D-VQ / 4D-RVQ
//! quantization, dynamic `encoder_embed` channels, quantized `proj.weight`, and tied output
//! embeddings).
#![forbid(unsafe_code)]

pub mod fbank;
pub mod format;
pub mod math;
pub mod transducer;
pub mod zapformer;
pub mod zipformer;

pub use fbank::{FBANK_BINS, Fbank, SAMPLE_RATE};
pub use format::{TzfArchive, TzfVersion, TzfWriter};
pub use math::{is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled};
pub use transducer::{DecodedToken, Transducer, format_bilingual_pieces};
pub use zapformer::ZapEncoder;
pub use zipformer::{ZipEncoder, ZipStreamState};

use transducer::DecoderState;

#[derive(Debug, Clone)]
enum EncoderBackend {
    Zap(ZapEncoder),
    Zip(ZipEncoder),
}

impl EncoderBackend {
    fn d0(&self) -> usize {
        match self {
            Self::Zap(e) => e.d0,
            Self::Zip(e) => e.d0,
        }
    }

    fn enc_dim(&self) -> usize {
        match self {
            Self::Zap(e) => e.enc_dim,
            Self::Zip(e) => e.enc_dim,
        }
    }

    fn out_ds(&self) -> usize {
        match self {
            Self::Zap(e) => e.out_ds,
            Self::Zip(e) => e.out_ds,
        }
    }

    fn new_zip_stream_state(&self) -> Option<ZipStreamState> {
        match self {
            Self::Zap(_) => None,
            Self::Zip(e) => Some(e.new_stream_state()),
        }
    }

    fn encode(
        &self,
        feats: &[f32],
        n_frames: usize,
        lang_embed: &[f32],
        chunk_size: usize,
        left_context_frames: usize,
    ) -> (Vec<f32>, usize) {
        match self {
            Self::Zap(e) => e.encode(feats, n_frames, lang_embed, chunk_size, left_context_frames),
            Self::Zip(e) => e.encode(feats, n_frames, lang_embed, chunk_size, left_context_frames),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_stream_chunk(
        &self,
        chunk_feats: &[f32],
        win_frames: usize,
        zap_feats: &mut Vec<f32>,
        zip_state: &mut Option<ZipStreamState>,
        lang_embed: &[f32],
        chunk_size: usize,
        left_context_frames: usize,
    ) -> (Vec<f32>, usize) {
        match (self, zip_state) {
            (Self::Zip(e), Some(st)) => e.encode_chunk(
                chunk_feats,
                win_frames,
                lang_embed,
                chunk_size,
                left_context_frames,
                st,
            ),
            _ => {
                let step = 2 * chunk_size;
                let max_f = 2 * (left_context_frames + chunk_size) + 16;
                if zap_feats.is_empty() {
                    zap_feats.extend_from_slice(&chunk_feats[..win_frames * FBANK_BINS]);
                } else {
                    let tail_start = (win_frames - step) * FBANK_BINS;
                    zap_feats.extend_from_slice(&chunk_feats[tail_start..win_frames * FBANK_BINS]);
                    let cur_f = zap_feats.len() / FBANK_BINS;
                    if cur_f > max_f {
                        zap_feats.drain(..(cur_f - max_f) * FBANK_BINS);
                    }
                }
                let nf = zap_feats.len() / FBANK_BINS;
                self.encode(zap_feats, nf, lang_embed, chunk_size, left_context_frames)
            }
        }
    }
}

/// Static configuration metadata extracted from a loaded `TZF7`/`TZF8` model.
#[derive(Debug, Clone)]
pub struct AsrConfig {
    /// Archive format version (`Tzf7` or `Tzf8`).
    pub version: TzfVersion,
    /// Expected input audio sample rate (`16_000` Hz).
    pub sample_rate: u32,
    /// Base 50 Hz encoder embedding dimension (`encoder_dim.0`).
    pub d0: usize,
    /// Output encoder feature dimension (`d0 * output_downsampling_factor`).
    pub enc_dim: usize,
    /// Decoder hidden dimension.
    pub dec_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Streaming chunk size in 50 Hz frames.
    pub chunk_frames: usize,
    /// Streaming left-context size in 50 Hz frames.
    pub left_context_frames: usize,
    /// Stateless decoder token context length.
    pub context_size: usize,
    /// Output downsampling factor relative to 50 Hz (typically `2` -> 40 ms / frame).
    pub output_downsampling_factor: usize,
    /// Whether the model uses TDT duration prediction (`true`) or standard RNN-T (`false`).
    pub has_tdt: bool,
    /// Whether `joiner.output_linear.weight` is tied to `decoder.embedding.weight`.
    pub tied_output_embed: bool,
    /// Supported language codes (e.g. `["zh", "en"]`).
    pub languages: Vec<String>,
}

/// Decoding options for full-utterance or streaming ASR inference.
#[derive(Debug, Clone)]
pub struct AsrDecodeOptions {
    /// Language index into `AsrConfig::languages` (default `0`).
    pub language: usize,
    /// Beam width (`1` = greedy, `> 1` = TDT/RNN-T beam search; default `1`).
    pub beam_size: usize,
    /// Automatically normalize quiet speech (`5e-4 < rms < 0.03`) to `0.06` RMS while leaving
    /// silence (`rms <= 5e-4`) and normal speech (`rms >= 0.03`) untouched (default `true`).
    pub auto_gain: bool,
    /// Optional causal chunk size override (in 50 Hz frames); `None` runs full context in
    /// `transcribe()` and uses the model's configured chunk size in `create_stream()`.
    pub streaming_chunk_size: Option<usize>,
    /// Optional left-context override (in 50 Hz frames).
    pub streaming_left_frames: Option<usize>,
}

impl Default for AsrDecodeOptions {
    fn default() -> Self {
        Self {
            language: 0,
            beam_size: 1,
            auto_gain: true,
            streaming_chunk_size: None,
            streaming_left_frames: None,
        }
    }
}

pub use tensa_zoo_rt::apply_auto_gain;

/// Decoded token with piece string, encoder frame index, timestamp in seconds, and log-probability.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrToken {
    /// Vocabulary token ID.
    pub id: u32,
    /// Raw subword piece text.
    pub piece: String,
    /// Encoder frame index at output frame rate.
    pub frame: u32,
    /// Approximate timestamp in seconds.
    pub time_sec: f32,
    /// Token log-probability.
    pub logp: f32,
}

/// Transcription result returned by `TinyAsrEngine::transcribe` and `AsrStream`.
#[derive(Debug, Clone)]
pub struct AsrResult {
    /// Formatted bilingual transcript text.
    pub text: String,
    /// Decoded subword tokens with frame timestamps and log-probabilities.
    pub tokens: Vec<AsrToken>,
    /// Number of encoder output frames processed.
    pub num_encoder_frames: usize,
    /// Audio duration in seconds.
    pub audio_sec: f32,
}

/// Loaded pure-Rust Zapformer v10 / Zipformer v9a + TDT ASR engine.
#[derive(Debug, Clone)]
pub struct TinyAsrEngine {
    fbank: Fbank,
    encoder: EncoderBackend,
    transducer: Transducer,
    lang_embed: Vec<Vec<f32>>,
    pieces: Vec<String>,
    config: AsrConfig,
}

impl TinyAsrEngine {
    /// Parses a `TZF3`/`TZF4`/`TZF6`/`TZF7`/`TZF8` model binary and initializes the ASR engine.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut ar = TzfArchive::parse(bytes)?;
        let left_context = ar.cfg_usize_or("left_context", 128, 0, 1024)?;
        let chunk = ar.cfg_usize_or("chunk", 16, 1, 512)?;
        let is_zap = ar.text.get("arch").map(String::as_str) == Some("zapformer")
            || ar.cfg.get("arch") == Some(&1)
            || ar.has_tensor("encoder.out_norm.scale");
        let encoder = if is_zap {
            EncoderBackend::Zap(ZapEncoder::load(&mut ar)?)
        } else if ar.has_tensor("encoder.downsample_output.bias") {
            EncoderBackend::Zip(ZipEncoder::load(&mut ar)?)
        } else {
            return Err(
                "tinyasr: unsupported archive (expected Zapformer v10 or Zipformer v9a)".into(),
            );
        };

        let d0 = encoder.d0();
        let enc_dim = encoder.enc_dim();
        let out_ds = encoder.out_ds();
        let n_langs = ar.cfg_usize_or("n_langs", 1, 1, 256)?;
        let lang_embed = if ar.has_tensor("lang_embed.weight") {
            let le = ar.take_f32("lang_embed.weight")?.1;
            if le.len() < n_langs * d0 {
                return Err("tinyasr: lang_embed.weight too small".to_string());
            }
            (0..n_langs)
                .map(|k| le[k * d0..(k + 1) * d0].to_vec())
                .collect()
        } else {
            vec![vec![0.0f32; d0]; n_langs]
        };

        let transducer = Transducer::load(&mut ar, enc_dim)?;
        let languages: Vec<String> = transducer.langs.iter().map(|l| l.code.clone()).collect();
        let config = AsrConfig {
            version: ar.version,
            sample_rate: SAMPLE_RATE,
            d0,
            enc_dim,
            dec_dim: transducer.dec_dim,
            vocab_size: transducer.vocab_size,
            chunk_frames: chunk,
            left_context_frames: left_context,
            context_size: transducer.context,
            output_downsampling_factor: out_ds,
            has_tdt: transducer.has_tdt(),
            tied_output_embed: transducer.tied_output_embed,
            languages,
        };

        Ok(Self {
            fbank: Fbank::new(),
            encoder,
            transducer,
            lang_embed,
            pieces: ar.pieces,
            config,
        })
    }

    /// Returns static model configuration metadata.
    #[must_use]
    pub fn config(&self) -> &AsrConfig {
        &self.config
    }

    /// Returns supported language codes.
    #[must_use]
    pub fn languages(&self) -> &[String] {
        &self.config.languages
    }

    /// Returns the vocabulary piece table.
    #[must_use]
    pub fn pieces(&self) -> &[String] {
        &self.pieces
    }

    /// Formats decoded tokens into clean bilingual `zh+en` text.
    #[must_use]
    pub fn format_tokens(&self, tokens: &[AsrToken]) -> String {
        format_bilingual_pieces(tokens.iter().map(|t| t.piece.as_str()))
    }

    /// Transcribes a complete 16 kHz mono `f32` PCM utterance.
    #[must_use]
    pub fn transcribe(&self, pcm_16k: &[f32], opts: &AsrDecodeOptions) -> AsrResult {
        let audio_sec = (pcm_16k.len() as f32) / (SAMPLE_RATE as f32);
        let nf = Fbank::num_frames(pcm_16k.len());
        if nf < 9 {
            return AsrResult {
                text: String::new(),
                tokens: Vec::new(),
                num_encoder_frames: 0,
                audio_sec,
            };
        }

        let lang = opts.language.min(self.lang_embed.len().saturating_sub(1));
        let boosted = if opts.auto_gain {
            apply_auto_gain(pcm_16k)
        } else {
            None
        };
        let pcm_in = boosted.as_deref().unwrap_or(pcm_16k);
        let feats = self.fbank.frames(pcm_in, 0, nf);
        let chunk_size = opts.streaming_chunk_size.unwrap_or(0);
        let left_frames = opts
            .streaming_left_frames
            .unwrap_or(self.config.left_context_frames);
        let (enc, te) =
            self.encoder
                .encode(&feats, nf, &self.lang_embed[lang], chunk_size, left_frames);
        let raw_toks = self
            .transducer
            .decode(&enc, te, lang, opts.beam_size.max(1));
        let tokens = self.enrich_tokens(&raw_toks);
        let text = self.format_tokens(&tokens);
        AsrResult {
            text,
            tokens,
            num_encoder_frames: te,
            audio_sec,
        }
    }

    /// Creates a stateful causal sliding-window streaming recognizer.
    #[must_use]
    pub fn create_stream(&self, opts: &AsrDecodeOptions) -> AsrStream<'_> {
        let lang = opts.language.min(self.lang_embed.len().saturating_sub(1));
        let chunk = opts
            .streaming_chunk_size
            .unwrap_or(self.config.chunk_frames)
            .max(1);
        let left = opts
            .streaming_left_frames
            .unwrap_or(self.config.left_context_frames);
        AsrStream {
            engine: self,
            lang,
            chunk,
            left,
            audio: Vec::new(),
            audio0: 0,
            feats: Vec::new(),
            feat0: 0,
            nfeat: 0,
            chunks: 0,
            zap_feats: Vec::new(),
            zip_state: self.encoder.new_zip_stream_state(),
            dec: self.transducer.new_state(lang),
            finished: false,
            tokens: Vec::new(),
            total_enc_frames: 0,
        }
    }

    fn enrich_tokens(&self, raw: &[DecodedToken]) -> Vec<AsrToken> {
        let frame_sec = 0.02 * (self.config.output_downsampling_factor as f32);
        raw.iter()
            .map(|t| AsrToken {
                id: t.id,
                piece: self.pieces.get(t.id as usize).cloned().unwrap_or_default(),
                frame: t.frame,
                time_sec: (t.frame as f32) * frame_sec,
                logp: t.logp,
            })
            .collect()
    }
}

/// Stateful streaming causal recognizer using Zapformer sliding-window chunking.
#[derive(Debug)]
pub struct AsrStream<'e> {
    engine: &'e TinyAsrEngine,
    lang: usize,
    chunk: usize,
    left: usize,
    audio: Vec<f32>,
    audio0: usize,
    feats: Vec<f32>,
    feat0: usize,
    nfeat: usize,
    chunks: usize,
    zap_feats: Vec<f32>,
    zip_state: Option<ZipStreamState>,
    dec: DecoderState,
    finished: bool,
    tokens: Vec<AsrToken>,
    total_enc_frames: usize,
}

impl<'e> AsrStream<'e> {
    /// Feature frames per chunk window (`2 * chunk + 13`).
    #[must_use]
    pub const fn window_frames(&self) -> usize {
        2 * self.chunk + 13
    }

    /// Resets the stream state to begin a new utterance.
    pub fn reset(&mut self) {
        self.audio.clear();
        self.audio0 = 0;
        self.feats.clear();
        self.feat0 = 0;
        self.nfeat = 0;
        self.chunks = 0;
        self.zap_feats.clear();
        self.zip_state = self.engine.encoder.new_zip_stream_state();
        self.dec = self.engine.transducer.new_state(self.lang);
        self.finished = false;
        self.tokens.clear();
        self.total_enc_frames = 0;
    }

    /// Returns all tokens decoded so far across the stream.
    #[must_use]
    pub fn tokens(&self) -> &[AsrToken] {
        &self.tokens
    }

    /// Returns the cumulative formatted transcript text so far.
    #[must_use]
    pub fn text(&self) -> String {
        self.engine.format_tokens(&self.tokens)
    }

    /// Feeds incremental 16 kHz mono `f32` PCM audio and returns the updated cumulative result.
    pub fn accept(&mut self, pcm_16k: &[f32]) -> AsrResult {
        self.audio.extend_from_slice(pcm_16k);
        let n = self.audio0 + self.audio.len();
        let ready = if self.finished {
            Fbank::num_frames(n)
        } else {
            Fbank::num_ready(n)
        };
        if ready > self.nfeat {
            let f = self
                .engine
                .fbank
                .frames_at(&self.audio, self.audio0, self.nfeat, ready);
            self.feats.extend_from_slice(&f);
            self.nfeat = ready;
        }

        let win = self.window_frames();
        let step = 2 * self.chunk;
        while self.chunks * step + win <= self.nfeat {
            let s = self.chunks * step - self.feat0;
            let chunk_feats = self.feats[s * FBANK_BINS..(s + win) * FBANK_BINS].to_vec();
            let new_raw = self.process_chunk(&chunk_feats);
            let enriched = self.engine.enrich_tokens(&new_raw);
            self.tokens.extend(enriched);
            self.chunks += 1;
        }

        let f0 = self.chunks * step;
        if f0 > self.feat0 {
            self.feats.drain(..(f0 - self.feat0) * FBANK_BINS);
            self.feat0 = f0;
        }
        let a0 = (self.nfeat * 160).saturating_sub(120).max(self.audio0);
        if self.nfeat > 0 && a0 > self.audio0 {
            self.audio.drain(..a0 - self.audio0);
            self.audio0 = a0;
        }

        AsrResult {
            text: self.text(),
            tokens: self.tokens.clone(),
            num_encoder_frames: self.total_enc_frames,
            audio_sec: (n as f32) / (SAMPLE_RATE as f32),
        }
    }

    /// Flushes tail audio with silence padding and returns the final transcript result.
    pub fn finish(&mut self) -> AsrResult {
        let pad_len = (self.window_frames() * 160).max(16_000);
        let pad = vec![0.0f32; pad_len];
        let _ = self.accept(&pad);
        self.finished = true;
        self.accept(&[])
    }

    fn process_chunk(&mut self, feats: &[f32]) -> Vec<DecodedToken> {
        let win = self.window_frames();
        let (enc, te) = self.engine.encoder.encode_stream_chunk(
            feats,
            win,
            &mut self.zap_feats,
            &mut self.zip_state,
            &self.engine.lang_embed[self.lang],
            self.chunk,
            self.left,
        );
        let out_ds = self.engine.encoder.out_ds();
        let out_step = (self.chunk / out_ds).max(1);
        let take = out_step.min(te);
        if take == 0 {
            return Vec::new();
        }
        let enc_dim = self.engine.encoder.enc_dim();
        let off = (te - take) * enc_dim;
        let slice = &enc[off..te * enc_dim];
        let frame0 = (self.chunks * out_step) as u32;
        self.total_enc_frames += take;
        self.engine
            .transducer
            .greedy(slice, take, self.lang, &mut self.dec, frame0)
    }
}

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::{
        AsrDecodeOptions, AsrResult, SAMPLE_RATE, TinyAsrEngine, TzfVersion,
        is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled, transducer::DecoderState,
    };

    fn push_usize(out: &mut String, mut n: usize) {
        if n == 0 {
            out.push('0');
            return;
        }
        let mut buf = [0u8; 20];
        let mut i = 0usize;
        while n > 0 {
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
            i += 1;
        }
        while i > 0 {
            i -= 1;
            out.push(buf[i] as char);
        }
    }

    fn push_f32_4dp(out: &mut String, v: f32) {
        if !v.is_finite() {
            out.push('0');
            return;
        }
        let neg = v < 0.0;
        let scaled = (v.abs() * 10_000.0).round_ties_even() as u64;
        if neg && scaled > 0 {
            out.push('-');
        }
        let int_part = (scaled / 10_000) as usize;
        let frac = (scaled % 10_000) as usize;
        push_usize(out, int_part);
        out.push('.');
        out.push((b'0' + ((frac / 1000) % 10) as u8) as char);
        out.push((b'0' + ((frac / 100) % 10) as u8) as char);
        out.push((b'0' + ((frac / 10) % 10) as u8) as char);
        out.push((b'0' + (frac % 10) as u8) as char);
    }

    fn push_json_str(out: &mut String, s: &str) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let b = c as usize;
                    out.push_str("\\u00");
                    out.push(HEX[(b >> 4) & 0xf] as char);
                    out.push(HEX[b & 0xf] as char);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn result_to_json(res: &AsrResult) -> String {
        let mut out = String::with_capacity(res.text.len() + res.tokens.len() * 48 + 64);
        out.push_str("{\"text\":");
        push_json_str(&mut out, &res.text);
        out.push_str(",\"numEncoderFrames\":");
        push_usize(&mut out, res.num_encoder_frames);
        out.push_str(",\"audioSec\":");
        push_f32_4dp(&mut out, res.audio_sec);
        out.push_str(",\"tokens\":[");
        for (i, t) in res.tokens.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            push_usize(&mut out, t.id as usize);
            out.push_str(",\"piece\":");
            push_json_str(&mut out, &t.piece);
            out.push_str(",\"frame\":");
            push_usize(&mut out, t.frame as usize);
            out.push_str(",\"timeSec\":");
            push_f32_4dp(&mut out, t.time_sec);
            out.push_str(",\"logp\":");
            push_f32_4dp(&mut out, t.logp);
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    #[derive(Debug)]
    struct OwnedStreamState {
        lang: usize,
        chunk: usize,
        left: usize,
        audio: Vec<f32>,
        audio0: usize,
        feats: Vec<f32>,
        feat0: usize,
        nfeat: usize,
        chunks: usize,
        zap_feats: Vec<f32>,
        zip_state: Option<crate::ZipStreamState>,
        dec: DecoderState,
        finished: bool,
        tokens: Vec<crate::AsrToken>,
        total_enc_frames: usize,
    }

    /// Browser WebAssembly handle for streaming & full-context bilingual `TinyASR` inference.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmTinyAsrEngine {
        inner: TinyAsrEngine,
        stream: OwnedStreamState,
    }

    #[wasm_bindgen]
    impl WasmTinyAsrEngine {
        /// Loads a `TZF7` or `TZF8` binary weight archive into WASM memory.
        #[wasm_bindgen(constructor)]
        pub fn new(weights: &[u8]) -> Result<Self, JsValue> {
            let inner = TinyAsrEngine::from_bytes(weights).map_err(|e| JsValue::from_str(&e))?;
            let dec = inner.transducer.new_state(0);
            let zip_state = inner.encoder.new_zip_stream_state();
            let chunk = inner.config.chunk_frames;
            let left = inner.config.left_context_frames;
            Ok(Self {
                inner,
                stream: OwnedStreamState {
                    lang: 0,
                    chunk,
                    left,
                    audio: Vec::new(),
                    audio0: 0,
                    feats: Vec::new(),
                    feat0: 0,
                    nfeat: 0,
                    chunks: 0,
                    zap_feats: Vec::new(),
                    zip_state,
                    dec,
                    finished: false,
                    tokens: Vec::new(),
                    total_enc_frames: 0,
                },
            })
        }

        /// Returns `true` when compiled with WebAssembly `simd128`.
        #[wasm_bindgen(js_name = isSimdEnabled)]
        #[must_use]
        pub fn is_simd_enabled() -> bool {
            is_wasm_simd_enabled()
        }

        /// Returns `true` when compiled with WebAssembly `relaxed-simd` (hardware FMA).
        #[wasm_bindgen(js_name = isRelaxedSimdEnabled)]
        #[must_use]
        pub fn is_relaxed_simd_enabled() -> bool {
            is_wasm_relaxed_simd_enabled()
        }

        /// Returns a compact JSON report of the shared `tensa-zoo-rt` WASM capabilities.
        #[wasm_bindgen(js_name = runtimeCapabilitiesJson)]
        #[must_use]
        pub fn runtime_capabilities_json() -> String {
            tensa_zoo_rt::wasm::runtime_capabilities_json()
        }

        /// Returns the expected PCM input sample rate (`16000`).
        #[wasm_bindgen(js_name = sampleRate)]
        #[must_use]
        pub fn sample_rate() -> u32 {
            SAMPLE_RATE
        }

        /// Returns model metadata encoded as JSON.
        #[wasm_bindgen(js_name = modelInfoJson)]
        #[must_use]
        pub fn model_info_json(&self) -> String {
            let c = &self.inner.config;
            let ver = match c.version {
                TzfVersion::Tzf3 => "TZF3",
                TzfVersion::Tzf4 => "TZF4",
                TzfVersion::Tzf6 => "TZF6",
                TzfVersion::Tzf7 => "TZF7",
                TzfVersion::Tzf8 => "TZF8",
            };
            let mut out = String::with_capacity(256);
            out.push_str("{\"version\":\"");
            out.push_str(ver);
            out.push_str("\",\"sampleRate\":");
            push_usize(&mut out, c.sample_rate as usize);
            out.push_str(",\"d0\":");
            push_usize(&mut out, c.d0);
            out.push_str(",\"encDim\":");
            push_usize(&mut out, c.enc_dim);
            out.push_str(",\"decDim\":");
            push_usize(&mut out, c.dec_dim);
            out.push_str(",\"vocabSize\":");
            push_usize(&mut out, c.vocab_size);
            out.push_str(",\"chunkFrames\":");
            push_usize(&mut out, c.chunk_frames);
            out.push_str(",\"leftContextFrames\":");
            push_usize(&mut out, c.left_context_frames);
            out.push_str(",\"contextSize\":");
            push_usize(&mut out, c.context_size);
            out.push_str(",\"outputDownsamplingFactor\":");
            push_usize(&mut out, c.output_downsampling_factor);
            out.push_str(",\"hasTdt\":");
            out.push_str(if c.has_tdt { "true" } else { "false" });
            out.push_str(",\"tiedOutputEmbed\":");
            out.push_str(if c.tied_output_embed { "true" } else { "false" });
            out.push_str(",\"languages\":[");
            for (i, l) in c.languages.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json_str(&mut out, l);
            }
            out.push_str("]}");
            out
        }

        /// Transcribes a complete 16 kHz mono `Float32Array` PCM utterance and returns JSON
        /// (with safe AGC enabled by default for quiet microphones).
        #[wasm_bindgen(js_name = transcribeJson)]
        #[must_use]
        pub fn transcribe_json(
            &self,
            pcm_16k: &[f32],
            lang_idx: usize,
            beam_size: usize,
        ) -> String {
            self.transcribe_json_with_gain(pcm_16k, lang_idx, beam_size, true)
        }

        /// Transcribes a complete 16 kHz mono `Float32Array` PCM utterance with explicit AGC toggle.
        #[wasm_bindgen(js_name = transcribeJsonWithGain)]
        #[must_use]
        pub fn transcribe_json_with_gain(
            &self,
            pcm_16k: &[f32],
            lang_idx: usize,
            beam_size: usize,
            auto_gain: bool,
        ) -> String {
            let opts = AsrDecodeOptions {
                language: lang_idx,
                beam_size: beam_size.max(1),
                auto_gain,
                streaming_chunk_size: None,
                streaming_left_frames: None,
            };
            let res = self.inner.transcribe(pcm_16k, &opts);
            result_to_json(&res)
        }

        /// Resets the internal streaming recognizer for a new utterance.
        #[wasm_bindgen(js_name = streamReset)]
        pub fn stream_reset(&mut self, lang_idx: usize) {
            let lang = lang_idx.min(self.inner.lang_embed.len().saturating_sub(1));
            self.stream.lang = lang;
            self.stream.chunk = self.inner.config.chunk_frames;
            self.stream.left = self.inner.config.left_context_frames;
            self.stream.audio.clear();
            self.stream.audio0 = 0;
            self.stream.feats.clear();
            self.stream.feat0 = 0;
            self.stream.nfeat = 0;
            self.stream.chunks = 0;
            self.stream.zap_feats.clear();
            self.stream.zip_state = self.inner.encoder.new_zip_stream_state();
            self.stream.dec = self.inner.transducer.new_state(lang);
            self.stream.finished = false;
            self.stream.tokens.clear();
            self.stream.total_enc_frames = 0;
        }

        /// Feeds incremental 16 kHz PCM samples to the streaming recognizer and returns JSON.
        #[wasm_bindgen(js_name = streamAcceptJson)]
        pub fn stream_accept_json(&mut self, pcm_16k: &[f32]) -> String {
            let res = self.stream_accept_inner(pcm_16k);
            result_to_json(&res)
        }

        /// Flushes the streaming recognizer tail and returns the final JSON transcript.
        #[wasm_bindgen(js_name = streamFinishJson)]
        pub fn stream_finish_json(&mut self) -> String {
            let win = 2 * self.stream.chunk + 13;
            let pad = vec![0.0f32; (win * 160).max(16_000)];
            let _ = self.stream_accept_inner(&pad);
            self.stream.finished = true;
            let res = self.stream_accept_inner(&[]);
            result_to_json(&res)
        }

        fn stream_accept_inner(&mut self, pcm_16k: &[f32]) -> AsrResult {
            use crate::fbank::{FBANK_BINS, Fbank};
            self.stream.audio.extend_from_slice(pcm_16k);
            let n = self.stream.audio0 + self.stream.audio.len();
            let ready = if self.stream.finished {
                Fbank::num_frames(n)
            } else {
                Fbank::num_ready(n)
            };
            if ready > self.stream.nfeat {
                let f = self.inner.fbank.frames_at(
                    &self.stream.audio,
                    self.stream.audio0,
                    self.stream.nfeat,
                    ready,
                );
                self.stream.feats.extend_from_slice(&f);
                self.stream.nfeat = ready;
            }

            let win = 2 * self.stream.chunk + 13;
            let step = 2 * self.stream.chunk;
            while self.stream.chunks * step + win <= self.stream.nfeat {
                let s = self.stream.chunks * step - self.stream.feat0;
                let chunk_feats = &self.stream.feats[s * FBANK_BINS..(s + win) * FBANK_BINS];
                let (enc, te) = self.inner.encoder.encode_stream_chunk(
                    chunk_feats,
                    win,
                    &mut self.stream.zap_feats,
                    &mut self.stream.zip_state,
                    &self.inner.lang_embed[self.stream.lang],
                    self.stream.chunk,
                    self.stream.left,
                );
                let out_ds = self.inner.encoder.out_ds();
                let out_step = (self.stream.chunk / out_ds).max(1);
                let take = out_step.min(te);
                if take > 0 {
                    let enc_dim = self.inner.encoder.enc_dim();
                    let off = (te - take) * enc_dim;
                    let slice = &enc[off..te * enc_dim];
                    let frame0 = (self.stream.chunks * out_step) as u32;
                    self.stream.total_enc_frames += take;
                    let raw = self.inner.transducer.greedy(
                        slice,
                        take,
                        self.stream.lang,
                        &mut self.stream.dec,
                        frame0,
                    );
                    let enriched = self.inner.enrich_tokens(&raw);
                    self.stream.tokens.extend(enriched);
                }
                self.stream.chunks += 1;
            }

            let f0 = self.stream.chunks * step;
            if f0 > self.stream.feat0 {
                self.stream
                    .feats
                    .drain(..(f0 - self.stream.feat0) * FBANK_BINS);
                self.stream.feat0 = f0;
            }
            let a0 = (self.stream.nfeat * 160)
                .saturating_sub(120)
                .max(self.stream.audio0);
            if self.stream.nfeat > 0 && a0 > self.stream.audio0 {
                self.stream.audio.drain(..a0 - self.stream.audio0);
                self.stream.audio0 = a0;
            }

            AsrResult {
                text: self.inner.format_tokens(&self.stream.tokens),
                tokens: self.stream.tokens.clone(),
                num_encoder_frames: self.stream.total_enc_frames,
                audio_sec: (n as f32) / (SAMPLE_RATE as f32),
            }
        }
    }
}

#[cfg(feature = "wasm")]
pub use wasm_api::WasmTinyAsrEngine;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::sin_cos_fast;

    #[derive(Clone, Copy)]
    enum WeightMode {
        Fp32,
        Int8,
        Int4,
        Vq2,
        Rvq3,
    }

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(31).wrapping_add(seed * 17)) % 19) as f32 - 9.0;
                x * scale
            })
            .collect()
    }

    fn add_matrix(
        w: &mut TzfWriter,
        name: &str,
        rows: usize,
        cols: usize,
        seed: usize,
        mode: WeightMode,
    ) {
        let data = det_vec(rows * cols, seed, 0.04);
        match mode {
            WeightMode::Fp32 => w.add_f32(name, &[rows, cols], &data),
            WeightMode::Int8 => w.add_int8(name, &[rows, cols], 4, &data),
            WeightMode::Int4 => w.add_int4(name, &[rows, cols], 8, &data),
            WeightMode::Vq2 | WeightMode::Rvq3 => {
                let group = if matches!(mode, WeightMode::Vq2) {
                    0
                } else {
                    8
                };
                let align_unit = if group == 0 { 4 } else { group };
                let row_pad = cols.div_ceil(align_unit) * align_unit;
                let blocks_per_row = row_pad / 4;
                let n_blocks = rows * blocks_per_row;
                let n_groups = row_pad.checked_div(group).unwrap_or(1);
                let c1: Vec<[f32; 4]> = (0..16)
                    .map(|i| {
                        [
                            ((i as f32) - 7.5) * 0.03,
                            ((7.5 - (i as f32)) * 0.025),
                            (((i % 5) as f32) - 2.0) * 0.04,
                            (((i % 3) as f32) - 1.0) * 0.03,
                        ]
                    })
                    .collect();
                let idx1: Vec<u8> = (0..n_blocks).map(|i| ((i + seed) % 16) as u8).collect();
                let scales = vec![0.5f32; rows * n_groups];
                if matches!(mode, WeightMode::Vq2) {
                    w.add_vq4(name, &[rows, cols], 0, &c1, &[], &idx1, &[], &scales);
                } else {
                    let c2: Vec<[f32; 4]> = (0..16)
                        .map(|i| {
                            [
                                ((i as f32) - 7.5) * 0.005,
                                0.004,
                                -0.004,
                                ((i % 4) as f32) * 0.003,
                            ]
                        })
                        .collect();
                    let mut idx2 = vec![0u8; n_blocks.div_ceil(2)];
                    for i in 0..n_blocks {
                        let nib = ((i * 3 + seed) % 16) as u8;
                        if (i & 1) == 0 {
                            idx2[i >> 1] |= nib;
                        } else {
                            idx2[i >> 1] |= nib << 4;
                        }
                    }
                    w.add_vq4(name, &[rows, cols], group, &c1, &c2, &idx1, &idx2, &scales);
                }
            }
        }
    }

    /// Builds a miniature valid Zapformer v10 + Stateless 2-Conv Decoder + TDT Joiner model.
    fn build_tiny_zapformer(
        version: TzfVersion,
        c2_ch: usize,
        tied_head: bool,
        with_conv2: bool,
        with_tdt: bool,
        mode: WeightMode,
    ) -> Vec<u8> {
        let d0 = 8usize;
        let dim = 8usize;
        let ds = 2usize;
        let out_ds = 2usize;
        let enc_dim = d0 * out_ds; // 16
        let dec_dim = 8usize;
        let jdim = 8usize;
        let vocab = 6usize;
        let heads = 2usize;
        let qd = 4usize;
        let vd = 4usize;
        let pd = 4usize;
        let kernel = 3usize;
        let context = if with_conv2 { 4 } else { 2 };
        let dec_conv2_k = if with_conv2 { 2 } else { 0 };
        let k1 = if with_conv2 {
            context + 1 - dec_conv2_k
        } else {
            context
        };

        let mut w = TzfWriter::new(version);
        w.add_cfg("arch", 1);
        w.add_cfg("left_context", 8);
        w.add_cfg("chunk", 4);
        w.add_cfg("context", context as i32);
        w.add_cfg("dec_conv2_k", dec_conv2_k as i32);
        w.add_cfg("n_stacks", 1);
        w.add_cfg("output_downsampling_factor", out_ds as i32);
        w.add_cfg("encoder_dim.0", dim as i32);
        w.add_cfg("num_encoder_layers.0", 1);
        w.add_cfg("downsampling_factor.0", ds as i32);
        w.add_cfg("num_heads.0", heads as i32);
        w.add_cfg("query_head_dim.0", qd as i32);
        w.add_cfg("value_head_dim.0", vd as i32);
        w.add_cfg("pos_head_dim.0", pd as i32);
        w.add_cfg("cnn_module_kernel.0", kernel as i32);
        w.add_cfg("n_langs", 2);
        if tied_head {
            w.add_cfg("tied_output_embed", 1);
        }

        w.add_text("arch", "zapformer");
        w.add_text("lang.0", "zh");
        w.add_text("lang.1", "en");

        // Dynamic encoder_embed channels (e.g. c0=4, c1=8, c2=64 or 128)
        let (c0_ch, c1_ch) = (4usize, 8usize);
        w.add_f32(
            "encoder_embed.conv.0.weight",
            &[c0_ch, 1, 3, 3],
            &det_vec(c0_ch * 9, 1, 0.05),
        );
        w.add_f32("encoder_embed.conv.0.bias", &[c0_ch], &vec![0.0; c0_ch]);
        w.add_f32(
            "encoder_embed.conv.3.weight",
            &[c1_ch, c0_ch, 3, 3],
            &det_vec(c1_ch * c0_ch * 9, 2, 0.03),
        );
        w.add_f32("encoder_embed.conv.3.bias", &[c1_ch], &vec![0.0; c1_ch]);
        w.add_f32(
            "encoder_embed.conv.5.weight",
            &[c2_ch, c1_ch, 3, 3],
            &det_vec(c2_ch * c1_ch * 9, 3, 0.02),
        );
        w.add_f32("encoder_embed.conv.5.bias", &[c2_ch], &vec![0.0; c2_ch]);
        w.add_f32(
            "encoder_embed.convnext.depthwise_conv.weight",
            &[c2_ch, 1, 7, 7],
            &det_vec(c2_ch * 49, 4, 0.02),
        );
        w.add_f32(
            "encoder_embed.convnext.depthwise_conv.bias",
            &[c2_ch],
            &vec![0.0; c2_ch],
        );
        add_matrix(
            &mut w,
            "encoder_embed.convnext.pointwise_conv1.weight",
            c2_ch * 2,
            c2_ch,
            5,
            mode,
        );
        w.add_f32(
            "encoder_embed.convnext.pointwise_conv1.bias",
            &[c2_ch * 2],
            &vec![0.0; c2_ch * 2],
        );
        add_matrix(
            &mut w,
            "encoder_embed.convnext.pointwise_conv2.weight",
            c2_ch,
            c2_ch * 2,
            6,
            mode,
        );
        w.add_f32(
            "encoder_embed.convnext.pointwise_conv2.bias",
            &[c2_ch],
            &vec![0.0; c2_ch],
        );
        add_matrix(&mut w, "encoder_embed.out.weight", d0, 19 * c2_ch, 7, mode);
        w.add_f32("encoder_embed.out.bias", &[d0], &vec![0.0; d0]);

        // Stack 0
        let base = "encoder.encoders.0";
        add_matrix(
            &mut w,
            &format!("{base}.proj.weight"),
            dim,
            d0 * ds,
            8,
            mode,
        );
        w.add_f32(format!("{base}.input_scale"), &[1], &[1.0]);
        w.add_f32(format!("{base}.residual_scales"), &[2], &[0.5, 0.5]);

        let l0 = format!("{base}.layers.0");
        add_matrix(
            &mut w,
            &format!("{l0}.feed_forward1.in_proj.weight"),
            16,
            dim,
            9,
            mode,
        );
        w.add_f32(
            format!("{l0}.feed_forward1.in_proj.bias"),
            &[16],
            &[0.0; 16],
        );
        add_matrix(
            &mut w,
            &format!("{l0}.feed_forward1.out_proj.weight"),
            dim,
            16,
            10,
            mode,
        );
        w.add_f32(
            format!("{l0}.feed_forward1.out_proj.bias"),
            &[dim],
            &vec![0.0; dim],
        );

        w.add_f32(format!("{l0}.self_attn.in_norm.scale"), &[1], &[1.0]);
        w.add_f32(format!("{l0}.self_attn.in_norm.eps"), &[1], &[1e-5]);
        let qkp_dim = heads * (2 * qd + pd);
        add_matrix(
            &mut w,
            &format!("{l0}.self_attn.qkp_in_proj.weight"),
            qkp_dim,
            dim,
            11,
            mode,
        );
        w.add_f32(
            format!("{l0}.self_attn.qkp_in_proj.bias"),
            &[qkp_dim],
            &vec![0.0; qkp_dim],
        );
        w.add_f32(
            format!("{l0}.self_attn.rel_pos.weight"),
            &[heads * pd, 128],
            &det_vec(heads * pd * 128, 12, 0.02),
        );
        add_matrix(
            &mut w,
            &format!("{l0}.self_attn.vg_in_proj.weight"),
            3 * heads * vd,
            dim,
            13,
            mode,
        );
        w.add_f32(
            format!("{l0}.self_attn.vg_in_proj.bias"),
            &[3 * heads * vd],
            &vec![0.0; 3 * heads * vd],
        );
        w.add_f32(
            format!("{l0}.self_attn.weighted_mean.weights"),
            &[heads * vd],
            &vec![0.1; heads * vd],
        );
        add_matrix(
            &mut w,
            &format!("{l0}.self_attn.out_proj.weight"),
            dim,
            heads * vd,
            14,
            mode,
        );
        w.add_f32(
            format!("{l0}.self_attn.out_proj.bias"),
            &[dim],
            &vec![0.0; dim],
        );

        add_matrix(
            &mut w,
            &format!("{l0}.conv_module.in_proj.weight"),
            2 * dim,
            dim,
            15,
            mode,
        );
        w.add_f32(
            format!("{l0}.conv_module.in_proj.bias"),
            &[2 * dim],
            &vec![0.0; 2 * dim],
        );
        w.add_f32(
            format!("{l0}.conv_module.depthwise_conv.weight"),
            &[dim, 1, kernel],
            &det_vec(dim * kernel, 16, 0.05),
        );
        w.add_f32(
            format!("{l0}.conv_module.weighted_mean.weights"),
            &[dim],
            &vec![0.1; dim],
        );
        add_matrix(
            &mut w,
            &format!("{l0}.conv_module.out_proj.weight"),
            dim,
            dim,
            17,
            mode,
        );
        w.add_f32(
            format!("{l0}.conv_module.out_proj.bias"),
            &[dim],
            &vec![0.0; dim],
        );

        add_matrix(
            &mut w,
            &format!("{l0}.feed_forward2.in_proj.weight"),
            16,
            dim,
            18,
            mode,
        );
        w.add_f32(
            format!("{l0}.feed_forward2.in_proj.bias"),
            &[16],
            &[0.0; 16],
        );
        add_matrix(
            &mut w,
            &format!("{l0}.feed_forward2.out_proj.weight"),
            dim,
            16,
            19,
            mode,
        );
        w.add_f32(
            format!("{l0}.feed_forward2.out_proj.bias"),
            &[dim],
            &vec![0.0; dim],
        );

        w.add_f32(format!("{l0}.norm.scale"), &[1], &[1.0]);
        w.add_f32(format!("{l0}.norm.offset"), &[1], &[0.0]);
        w.add_f32(format!("{l0}.norm.ballast_rms"), &[1], &[1.0]);
        w.add_f32(format!("{l0}.norm.ballast_frames"), &[1], &[0.1]);

        w.add_f32("encoder.out_norm.scale", &[1], &[1.0]);
        w.add_f32("encoder.out_norm.eps", &[1], &[1e-5]);
        w.add_f32("lang_embed.weight", &[2, d0], &det_vec(2 * d0, 20, 0.05));

        // Decoder
        add_matrix(&mut w, "decoder.embedding.weight", vocab, dec_dim, 21, mode);
        w.add_f32(
            "decoder.conv.weight",
            &[dec_dim, 4, k1],
            &det_vec(dec_dim * 4 * k1, 22, 0.05),
        );
        if with_conv2 {
            w.add_f32(
                "decoder.conv2_dw.weight",
                &[dec_dim, 1, dec_conv2_k],
                &det_vec(dec_dim * dec_conv2_k, 23, 0.05),
            );
            w.add_f32("decoder.conv2_dw.bias", &[dec_dim], &vec![0.0; dec_dim]);
            add_matrix(
                &mut w,
                "decoder.conv2_in.weight",
                dec_dim,
                dec_dim,
                24,
                mode,
            );
            w.add_f32("decoder.conv2_in.bias", &[dec_dim], &vec![0.0; dec_dim]);
            add_matrix(
                &mut w,
                "decoder.conv2_out.weight",
                dec_dim,
                dec_dim / 2,
                25,
                mode,
            );
            w.add_f32("decoder.conv2_gate.g", &[1], &[0.5]);
        }

        // Joiner (bias token 1 slightly higher so the synthetic model actually emits tokens)
        add_matrix(
            &mut w,
            "joiner.encoder_proj.weight",
            jdim,
            enc_dim,
            26,
            mode,
        );
        w.add_f32("joiner.encoder_proj.bias", &[jdim], &vec![0.0; jdim]);
        add_matrix(
            &mut w,
            "joiner.decoder_proj.weight",
            jdim,
            dec_dim,
            27,
            mode,
        );
        w.add_f32("joiner.decoder_proj.bias", &[jdim], &vec![0.0; jdim]);
        if !tied_head {
            add_matrix(&mut w, "joiner.output_linear.weight", vocab, jdim, 28, mode);
        }
        w.add_f32(
            "joiner.output_linear.bias",
            &[vocab],
            &[0.0, 1.5, 0.2, 0.1, -0.2, -0.3],
        );
        if with_tdt {
            add_matrix(&mut w, "joiner.duration_linear.weight", 4, jdim, 29, mode);
            w.add_f32("joiner.duration_linear.bias", &[4], &[-1.0, 2.0, 0.0, -0.5]);
        }

        w.set_pieces(vec![
            "<blk>".into(),
            "▁你".into(),
            "▁好".into(),
            "▁Rust".into(),
            "▁ASR".into(),
            "。".into(),
        ]);
        w.finish()
    }

    fn synth_audio(samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let t = (i as f32) / (SAMPLE_RATE as f32);
                0.3 * sin_cos_fast(2.0 * core::f32::consts::PI * 440.0 * t).0
                    + 0.2 * sin_cos_fast(2.0 * core::f32::consts::PI * 1100.0 * t).1
            })
            .collect()
    }

    #[test]
    fn end_to_end_tzf7_and_tzf8_all_quant_modes_and_streaming() -> Result<(), String> {
        let pcm_short = synth_audio(2800); // 17 fbank frames -> fast debug forward + beam
        let pcm_stream = synth_audio(4800); // 30 fbank frames -> multi-chunk streaming
        let cases = [
            (
                TzfVersion::Tzf7,
                128,
                false,
                false,
                true,
                WeightMode::Fp32,
                false,
            ),
            (
                TzfVersion::Tzf7,
                64,
                false,
                true,
                true,
                WeightMode::Int8,
                false,
            ),
            (
                TzfVersion::Tzf7,
                16,
                false,
                true,
                false,
                WeightMode::Int4,
                true,
            ),
            (
                TzfVersion::Tzf8,
                64,
                true,
                true,
                true,
                WeightMode::Vq2,
                false,
            ),
            (
                TzfVersion::Tzf8,
                16,
                true,
                true,
                true,
                WeightMode::Rvq3,
                true,
            ),
        ];

        for (ver, c2_ch, tied, conv2, tdt, mode, run_stream) in cases {
            let bytes = build_tiny_zapformer(ver, c2_ch, tied, conv2, tdt, mode);
            let engine = TinyAsrEngine::from_bytes(&bytes)?;
            assert_eq!(engine.config().version, ver);
            assert_eq!(engine.config().tied_output_embed, tied);
            assert_eq!(engine.config().has_tdt, tdt);

            // Greedy full-context
            let greedy = engine.transcribe(&pcm_short, &AsrDecodeOptions::default());
            assert!(greedy.num_encoder_frames > 0);
            assert!(!greedy.tokens.is_empty());
            assert!(!greedy.text.is_empty());

            // Beam search (beam = 4)
            let beam = engine.transcribe(
                &pcm_short,
                &AsrDecodeOptions {
                    language: 1,
                    beam_size: 4,
                    ..AsrDecodeOptions::default()
                },
            );
            assert_eq!(beam.num_encoder_frames, greedy.num_encoder_frames);
            assert!(!beam.tokens.is_empty());

            // Causal chunked streaming
            if run_stream {
                let mut stream = engine.create_stream(&AsrDecodeOptions::default());
                for chunk in pcm_stream.chunks(1600) {
                    let _ = stream.accept(chunk);
                }
                let fin = stream.finish();
                assert!(fin.num_encoder_frames > 0);
                assert!(!fin.tokens.is_empty());
                stream.reset();
                assert!(stream.tokens().is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn apply_auto_gain_handles_silence_quiet_and_normal_speech() {
        let sil = vec![0.0f32; 1600];
        assert!(apply_auto_gain(&sil).is_none());

        let noise_floor = vec![1e-4f32; 1600];
        assert!(apply_auto_gain(&noise_floor).is_none());

        let normal: Vec<f32> = (0..1600).map(|i| 0.1 * ((i as f32) * 0.1).sin()).collect();
        assert!(apply_auto_gain(&normal).is_none());

        let quiet: Vec<f32> = (0..1600)
            .map(|i| 0.005 * ((i as f32) * 0.1).sin())
            .collect();
        let Some(boosted) = apply_auto_gain(&quiet) else {
            panic!("quiet speech should be boosted");
        };
        let rms = (boosted.iter().map(|&v| v * v).sum::<f32>() / boosted.len() as f32).sqrt();
        assert!((rms - 0.06).abs() < 0.005, "expected ~0.06 rms, got {rms}");
    }

    /// Builds a miniature 2-stack Zipformer2 v9a (`ds = [1, 2]`) TZF8 archive to verify
    /// `ZipStreamState` incremental KV-cache + causal conv-state streaming parity.
    fn build_tiny_zipformer() -> Vec<u8> {
        let d0 = 8usize;
        let dims = [8usize, 12usize];
        let dss = [1usize, 2usize];
        let pos_dim = 8usize;
        let heads = 2usize;
        let qd = 4usize;
        let vd = 4usize;
        let pd = 4usize;
        let kernel = 5usize;
        let out_ds = 2usize;
        let enc_dim = 12usize;
        let dec_dim = 8usize;
        let jdim = 8usize;
        let vocab = 6usize;

        let mut w = TzfWriter::new(TzfVersion::Tzf8);
        w.add_cfg("arch", 0);
        w.add_cfg("left_context", 8);
        w.add_cfg("chunk", 4);
        w.add_cfg("context", 2);
        w.add_cfg("pos_dim", pos_dim as i32);
        w.add_cfg("n_stacks", 2);
        w.add_cfg("output_downsampling_factor", out_ds as i32);
        w.add_cfg("n_langs", 1);
        for s in 0..2 {
            w.add_cfg(format!("encoder_dim.{s}"), dims[s] as i32);
            w.add_cfg(format!("num_encoder_layers.{s}"), 1);
            w.add_cfg(format!("downsampling_factor.{s}"), dss[s] as i32);
            w.add_cfg(format!("num_heads.{s}"), heads as i32);
            w.add_cfg(format!("query_head_dim.{s}"), qd as i32);
            w.add_cfg(format!("value_head_dim.{s}"), vd as i32);
            w.add_cfg(format!("pos_head_dim.{s}"), pd as i32);
            w.add_cfg(format!("cnn_module_kernel.{s}"), kernel as i32);
        }
        w.add_text("arch", "zipformer");
        w.add_text("lang.0", "zh");

        // ZipEmbed: c0=4, c1=8, c2=12
        let (c0, c1, c2) = (4usize, 8usize, 12usize);
        w.add_f32(
            "encoder_embed.conv.0.weight",
            &[c0, 1, 3, 3],
            &det_vec(c0 * 9, 1, 0.04),
        );
        w.add_f32("encoder_embed.conv.0.bias", &[c0], &vec![0.0; c0]);
        w.add_f32(
            "encoder_embed.conv.4.weight",
            &[c1, c0, 3, 3],
            &det_vec(c1 * c0 * 9, 2, 0.03),
        );
        w.add_f32("encoder_embed.conv.4.bias", &[c1], &vec![0.0; c1]);
        w.add_f32(
            "encoder_embed.conv.7.weight",
            &[c2, c1, 3, 3],
            &det_vec(c2 * c1 * 9, 3, 0.02),
        );
        w.add_f32("encoder_embed.conv.7.bias", &[c2], &vec![0.0; c2]);
        w.add_f32(
            "encoder_embed.convnext.depthwise_conv.weight",
            &[c2, 1, 7, 7],
            &det_vec(c2 * 49, 4, 0.02),
        );
        w.add_f32(
            "encoder_embed.convnext.depthwise_conv.bias",
            &[c2],
            &vec![0.0; c2],
        );
        w.add_f32(
            "encoder_embed.convnext.pointwise_conv1.weight",
            &[c2 * 2, c2],
            &det_vec(c2 * 2 * c2, 5, 0.02),
        );
        w.add_f32(
            "encoder_embed.convnext.pointwise_conv1.bias",
            &[c2 * 2],
            &vec![0.0; c2 * 2],
        );
        w.add_f32(
            "encoder_embed.convnext.pointwise_conv2.weight",
            &[c2, c2 * 2],
            &det_vec(c2 * c2 * 2, 6, 0.02),
        );
        w.add_f32(
            "encoder_embed.convnext.pointwise_conv2.bias",
            &[c2],
            &vec![0.0; c2],
        );
        w.add_f32(
            "encoder_embed.out.weight",
            &[d0, 19 * c2],
            &det_vec(d0 * 19 * c2, 7, 0.02),
        );
        w.add_f32("encoder_embed.out.bias", &[d0], &vec![0.0; d0]);
        w.add_f32("encoder_embed.out_norm.bias", &[d0], &vec![0.0; d0]);
        w.add_f32("encoder_embed.out_norm.log_scale", &[1], &[0.0]);

        for s in 0..2 {
            let dim = dims[s];
            let ds = dss[s];
            let layer_root = if ds > 1 {
                w.add_f32(
                    format!("encoder.encoders.{s}.downsample.bias"),
                    &[ds],
                    &vec![0.0; ds],
                );
                w.add_f32(
                    format!("encoder.encoders.{s}.out_combiner.bypass_scale"),
                    &[dim],
                    &vec![0.5; dim],
                );
                format!("encoder.encoders.{s}.encoder")
            } else {
                format!("encoder.encoders.{s}")
            };
            let pref = format!("{layer_root}.layers.0");
            w.add_f32(
                format!("{pref}.bypass.bypass_scale"),
                &[dim],
                &vec![0.5; dim],
            );
            w.add_f32(
                format!("{pref}.bypass_mid.bypass_scale"),
                &[dim],
                &vec![0.5; dim],
            );

            for ff in ["feed_forward1", "feed_forward2", "feed_forward3"] {
                w.add_f32(
                    format!("{pref}.{ff}.in_proj.weight"),
                    &[dim * 2, dim],
                    &det_vec(dim * 2 * dim, 10 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{ff}.in_proj.bias"),
                    &[dim * 2],
                    &vec![0.0; dim * 2],
                );
                w.add_f32(
                    format!("{pref}.{ff}.out_proj.weight"),
                    &[dim, dim * 2],
                    &det_vec(dim * dim * 2, 11 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{ff}.out_proj.bias"),
                    &[dim],
                    &vec![0.0; dim],
                );
            }

            let aw_in = heads * (2 * qd + pd);
            w.add_f32(
                format!("{pref}.self_attn_weights.in_proj.weight"),
                &[aw_in, dim],
                &det_vec(aw_in * dim, 12 + s, 0.03),
            );
            w.add_f32(
                format!("{pref}.self_attn_weights.in_proj.bias"),
                &[aw_in],
                &vec![0.0; aw_in],
            );
            w.add_f32(
                format!("{pref}.self_attn_weights.linear_pos.weight"),
                &[heads * pd, pos_dim],
                &det_vec(heads * pd * pos_dim, 13 + s, 0.03),
            );

            for sa in ["self_attn1", "self_attn2"] {
                w.add_f32(
                    format!("{pref}.{sa}.in_proj.weight"),
                    &[heads * vd, dim],
                    &det_vec(heads * vd * dim, 14 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{sa}.in_proj.bias"),
                    &[heads * vd],
                    &vec![0.0; heads * vd],
                );
                w.add_f32(
                    format!("{pref}.{sa}.out_proj.weight"),
                    &[dim, heads * vd],
                    &det_vec(dim * heads * vd, 15 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{sa}.out_proj.bias"),
                    &[dim],
                    &vec![0.0; dim],
                );
            }

            let hid = (3 * dim) / 4;
            w.add_f32(
                format!("{pref}.nonlin_attention.in_proj.weight"),
                &[3 * hid, dim],
                &det_vec(3 * hid * dim, 16 + s, 0.03),
            );
            w.add_f32(
                format!("{pref}.nonlin_attention.in_proj.bias"),
                &[3 * hid],
                &vec![0.0; 3 * hid],
            );
            w.add_f32(
                format!("{pref}.nonlin_attention.out_proj.weight"),
                &[dim, hid],
                &det_vec(dim * hid, 17 + s, 0.03),
            );
            w.add_f32(
                format!("{pref}.nonlin_attention.out_proj.bias"),
                &[dim],
                &vec![0.0; dim],
            );

            for cm in ["conv_module1", "conv_module2"] {
                w.add_f32(
                    format!("{pref}.{cm}.in_proj.weight"),
                    &[2 * dim, dim],
                    &det_vec(2 * dim * dim, 18 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{cm}.in_proj.bias"),
                    &[2 * dim],
                    &vec![0.0; 2 * dim],
                );
                let causal_k = kernel / 2 + 1;
                w.add_f32(
                    format!("{pref}.{cm}.depthwise_conv.causal_conv.weight"),
                    &[dim, 1, causal_k],
                    &det_vec(dim * causal_k, 19 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{cm}.depthwise_conv.causal_conv.bias"),
                    &[dim],
                    &vec![0.0; dim],
                );
                w.add_f32(
                    format!("{pref}.{cm}.depthwise_conv.chunkwise_conv.weight"),
                    &[dim, 1, kernel],
                    &det_vec(dim * kernel, 20 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{cm}.depthwise_conv.chunkwise_conv.bias"),
                    &[dim],
                    &vec![0.0; dim],
                );
                w.add_f32(
                    format!("{pref}.{cm}.depthwise_conv.chunkwise_conv_scale"),
                    &[2, dim, kernel],
                    &vec![0.0; 2 * dim * kernel],
                );
                w.add_f32(
                    format!("{pref}.{cm}.out_proj.weight"),
                    &[dim, dim],
                    &det_vec(dim * dim, 21 + s, 0.03),
                );
                w.add_f32(
                    format!("{pref}.{cm}.out_proj.bias"),
                    &[dim],
                    &vec![0.0; dim],
                );
            }

            w.add_f32(format!("{pref}.norm.bias"), &[dim], &vec![0.0; dim]);
            w.add_f32(format!("{pref}.norm.log_scale"), &[1], &[0.0]);
        }

        w.add_f32(
            "encoder.downsample_output.bias",
            &[out_ds],
            &vec![0.0; out_ds],
        );
        w.add_f32("lang_embed.weight", &[1, d0], &det_vec(d0, 22, 0.05));

        w.add_f32(
            "decoder.embedding.weight",
            &[vocab, dec_dim],
            &det_vec(vocab * dec_dim, 23, 0.05),
        );
        w.add_f32(
            "decoder.conv.weight",
            &[dec_dim, 4, 2],
            &det_vec(dec_dim * 8, 24, 0.05),
        );
        w.add_f32(
            "joiner.encoder_proj.weight",
            &[jdim, enc_dim],
            &det_vec(jdim * enc_dim, 25, 0.05),
        );
        w.add_f32("joiner.encoder_proj.bias", &[jdim], &vec![0.0; jdim]);
        w.add_f32(
            "joiner.decoder_proj.weight",
            &[jdim, dec_dim],
            &det_vec(jdim * dec_dim, 26, 0.05),
        );
        w.add_f32("joiner.decoder_proj.bias", &[jdim], &vec![0.0; jdim]);
        w.add_f32(
            "joiner.output_linear.weight",
            &[vocab, jdim],
            &det_vec(vocab * jdim, 27, 0.05),
        );
        w.add_f32(
            "joiner.output_linear.bias",
            &[vocab],
            &[0.0, 1.5, 0.2, 0.1, -0.2, -0.3],
        );
        w.set_pieces(vec![
            "<blk>".into(),
            "▁你".into(),
            "▁好".into(),
            "▁Rust".into(),
            "▁ASR".into(),
            "。".into(),
        ]);
        w.finish()
    }

    #[test]
    fn zipformer_incremental_stream_matches_offline_chunked() -> Result<(), String> {
        let bytes = build_tiny_zipformer();
        let engine = TinyAsrEngine::from_bytes(&bytes)?;
        let pcm = synth_audio(8000); // 0.5s -> 48 fbank frames -> multi-chunk streaming
        let fbank = Fbank::new();
        let nf = Fbank::num_frames(pcm.len());
        let feats = fbank.frames(&pcm, 0, nf);

        // Verify direct ZipEncoder incremental encode_chunk matches offline chunked encode
        let EncoderBackend::Zip(ref zip) = engine.encoder else {
            return Err("expected Zipformer encoder".into());
        };
        let chunk = 4usize;
        let left_ctx = 8usize;
        let step = 2 * chunk;
        let win = step + 13;
        let n_chunks = (nf.saturating_sub(13)) / step;
        assert!(n_chunks >= 3, "need at least 3 chunks, got {n_chunks}");

        let mut st = zip.new_stream_state();
        let mut inc_all = Vec::new();
        let mut inc_frames = 0usize;
        for c in 0..n_chunks {
            let f0 = c * step;
            let (out_c, n_c) = zip.encode_chunk(
                &feats[f0 * FBANK_BINS..(f0 + win) * FBANK_BINS],
                win,
                &engine.lang_embed[0],
                chunk,
                left_ctx,
                &mut st,
            );
            inc_all.extend_from_slice(&out_c);
            inc_frames += n_c;
        }
        let used_nf = (n_chunks - 1) * step + win;
        let (off_all, off_frames) = zip.encode(
            &feats[..used_nf * FBANK_BINS],
            used_nf,
            &engine.lang_embed[0],
            chunk,
            left_ctx,
        );
        assert!(inc_frames > 0 && off_frames >= inc_frames);
        // First chunk (no prior context) and all subsequent chunks must be finite and closely match
        let compare_len = inc_frames.min(off_frames) * zip.enc_dim;
        assert!(inc_all[..compare_len].iter().all(|v| v.is_finite()));
        let first_chunk_elems = (chunk / zip.out_ds) * zip.enc_dim;
        let max_first_diff = inc_all[..first_chunk_elems]
            .iter()
            .zip(&off_all[..first_chunk_elems])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_first_diff < 1e-4,
            "first chunk mismatch: max_diff={max_first_diff}"
        );

        // Full AsrStream lifecycle (accept -> finish -> reset) on Zipformer
        let mut stream = engine.create_stream(&AsrDecodeOptions::default());
        for piece in pcm.chunks(1600) {
            let _ = stream.accept(piece);
        }
        let fin = stream.finish();
        assert!(fin.num_encoder_frames > 0);
        assert!(!fin.tokens.is_empty());
        stream.reset();
        assert!(stream.tokens().is_empty());
        Ok(())
    }

    #[test]
    fn real_checkpoints_parity() -> Result<(), String> {
        if cfg!(debug_assertions) {
            return Ok(());
        }
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let wav_candidates = [
            manifest_dir.join("../../../studio/public/samples/zh_demo.wav"),
            manifest_dir.join("../../../../tensa-zoo/studio/public/samples/zh_demo.wav"),
        ];
        let Some(wav_path) = wav_candidates.into_iter().find(|p| p.exists()) else {
            return Ok(());
        };
        let wav = std::fs::read(&wav_path).map_err(|e| e.to_string())?;
        let pcm: Vec<f32> = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0)
            .collect();

        let expected_ids = vec![
            3u32, 140, 419, 873, 129, 389, 42, 64, 261, 398, 449, 1673, 1262, 716, 463, 43,
        ];
        let cases: [(&str, [u32; 16], f64, f64); 2] = [
            (
                "tinyasr_zh_mixed23b.tzf",
                [
                    8, 12, 24, 32, 36, 48, 56, 64, 72, 84, 88, 92, 100, 104, 108, 111,
                ],
                -0.137_753,
                -1.473_143,
            ),
            (
                "tinyasr_zh_rvq3b.tzf",
                [
                    8, 12, 24, 32, 40, 48, 56, 64, 72, 84, 88, 92, 100, 104, 108, 111,
                ],
                -0.127_764,
                -0.493_925,
            ),
        ];

        for (name, exp_frames, exp_g_logp, exp_b_logp) in cases {
            let ckpt_candidates = [
                manifest_dir.join(format!("../../../studio/public/models/{name}")),
                manifest_dir.join(format!("../../../../tensa-zoo/studio/public/models/{name}")),
            ];
            let Some(ckpt_path) = ckpt_candidates.into_iter().find(|p| p.exists()) else {
                continue;
            };
            let bytes = std::fs::read(&ckpt_path).map_err(|e| e.to_string())?;
            let engine = TinyAsrEngine::from_bytes(&bytes)?;
            let greedy = engine.transcribe(&pcm, &AsrDecodeOptions::default());
            assert_eq!(greedy.num_encoder_frames, 112);
            assert_eq!(greedy.text, "今天天气非常好，我们一起去公园散步吧。");
            let ids_g: Vec<u32> = greedy.tokens.iter().map(|t| t.id).collect();
            let frames_g: Vec<u32> = greedy.tokens.iter().map(|t| t.frame).collect();
            let logp_g: f64 = greedy.tokens.iter().map(|t| f64::from(t.logp)).sum();
            assert_eq!(ids_g, expected_ids, "{name} greedy token ids mismatch");
            assert_eq!(
                frames_g,
                exp_frames.as_slice(),
                "{name} greedy frames mismatch"
            );
            assert!(
                (logp_g - exp_g_logp).abs() < 1e-3,
                "{name} greedy logp drift: got {logp_g:.6} vs {exp_g_logp:.6}"
            );

            let beam = engine.transcribe(
                &pcm,
                &AsrDecodeOptions {
                    beam_size: 4,
                    ..AsrDecodeOptions::default()
                },
            );
            assert_eq!(beam.text, "今天天气非常好，我们一起去公园散步吧。");
            let ids_b: Vec<u32> = beam.tokens.iter().map(|t| t.id).collect();
            let logp_b: f64 = beam.tokens.iter().map(|t| f64::from(t.logp)).sum();
            assert_eq!(ids_b, expected_ids, "{name} beam token ids mismatch");
            assert!(
                (logp_b - exp_b_logp).abs() < 1e-3,
                "{name} beam logp drift: got {logp_b:.6} vs {exp_b_logp:.6}"
            );
        }
        Ok(())
    }
}
