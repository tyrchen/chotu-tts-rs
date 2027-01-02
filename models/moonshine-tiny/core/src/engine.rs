//! Pure-Rust `#![forbid(unsafe_code)]` `UsefulSensors/moonshine-tiny` (27.1M) English ASR
//! encoder-decoder engine built directly on `tensa-zoo-rt` / `tensa-cpu-kernels`:
//!
//! - Raw 16 kHz PCM frontend: `Conv1d(1->288, k=127, s=64) -> tanh -> GroupNorm(1, 288) ->
//!   Conv1d(288->576, k=7, s=3) -> GELU -> Conv1d(576->288, k=3, s=2) -> GELU`
//! - 6-layer Pre-LN Transformer encoder (`hidden=288`, `heads=8`, `head_dim=36`, interleaved
//!   partial RoPE `rotary_dim=32`, bias-free `LayerNorm`, `intermediate=1152` GELU MLP)
//! - 6-layer Pre-LN Transformer decoder (causal interleaved partial-RoPE self-attention KV-cache,
//!   precomputed encoder cross-attention KV-cache, SwiGLU MLP `fc1: 288->2304` split `(val, gate)`
//!   -> `silu(gate) * val` -> `fc2: 1152->288`, tied `embed_tokens` Q4 Group-32 4-row packed SDOT
//!   LM head, and SentencePiece byte-fallback detokenizer).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{
    MhaSdpaParams, RopeMode, rope_inplace_f32, sdpa_mha_kv_cache_f32, sdpa_mha_strided_f32,
};
use tensa_zoo_rt::conv::{Conv1dParams, conv1d_f32_fused_with_scratch};
use tensa_zoo_rt::nn::{Q4Linear, prepare_q4_batch_activations_i8, push_json_escaped};
use tensa_zoo_rt::norm::{group_norm_inplace, layer_norm_inplace};
use tensa_zoo_rt::quant::{QuantizedActivationsI8, prepare_q4_activations_i8};
use tensa_zoo_rt::simd::{
    EpilogueAct, add_slice_f32, gelu_exact_inplace, swiglu_inplace_f32, tanh_inplace,
};

const MAGIC: &[u8; 4] = b"MSHN";
const FORMAT_VERSION: u16 = 1;
const PRECISION_Q4_GROUP64: u16 = 3;
const PRECISION_Q4_GROUP32: u16 = 4;
const SAMPLE_RATE_HZ: u32 = 16_000;
const MIN_PCM_SAMPLES: usize = 895; // Produces >= 1 frame after k127/s64 -> k7/s3 -> k3/s2
const SPM_SPACE: char = '\u{2581}';

/// Structured transcription output returned by [`MoonshineEngine::transcribe_detailed`].
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptOutput {
    /// Decoded English transcription text.
    pub text: String,
    /// Generated non-special token IDs (excluding `<s>` and `</s>`).
    pub token_ids: Vec<u32>,
    /// Number of compressed encoder frames (`~16000 / 384 = 41.7 Hz`).
    pub encoder_frames: usize,
    /// Input audio duration in seconds (`pcm.len() / 16000.0`).
    pub audio_sec: f32,
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    in_ln_w: Vec<f32>,
    q: Q4Linear,
    k: Q4Linear,
    v: Q4Linear,
    o: Q4Linear,
    post_ln_w: Vec<f32>,
    fc1_w: Q4Linear,
    fc1_b: Vec<f32>,
    fc2_w: Q4Linear,
    fc2_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    in_ln_w: Vec<f32>,
    self_q: Q4Linear,
    self_k: Q4Linear,
    self_v: Q4Linear,
    self_o: Q4Linear,
    post_ln_w: Vec<f32>,
    cross_q: Q4Linear,
    cross_k: Q4Linear,
    cross_v: Q4Linear,
    cross_o: Q4Linear,
    final_ln_w: Vec<f32>,
    fc1_w: Q4Linear,
    fc1_b: Vec<f32>,
    fc2_w: Q4Linear,
    fc2_b: Vec<f32>,
}

/// Pure-Rust SentencePiece BPE detokenizer with `<0xXX>` byte fallback and leading-space strip.
#[derive(Debug, Clone)]
struct MoonshineDecoderVocab {
    id_to_piece: Vec<String>,
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
}

impl MoonshineDecoderVocab {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        vocab_size: usize,
        bos_id: u32,
        eos_id: u32,
        pad_id: u32,
    ) -> Result<Self, &'static str> {
        let mut id_to_piece = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            let piece = r.string_u16()?;
            id_to_piece.push(piece);
        }
        Ok(Self {
            id_to_piece,
            bos_id,
            eos_id,
            pad_id,
        })
    }

    fn parse_byte_token(piece: &str) -> Option<u8> {
        let b = piece.as_bytes();
        if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
            let hi = hex_nibble(b[3])?;
            let lo = hex_nibble(b[4])?;
            return Some((hi << 4) | lo);
        }
        None
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes = Vec::with_capacity(ids.len() * 6);
        for &id in ids {
            if id == 0 || id == self.bos_id || id == self.eos_id || id == self.pad_id {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.is_empty() || (piece.starts_with("<<") && piece.ends_with(">>")) {
                continue;
            }
            if let Some(byte) = Self::parse_byte_token(piece) {
                raw_bytes.push(byte);
            } else {
                for ch in piece.chars() {
                    if ch == SPM_SPACE {
                        raw_bytes.push(b' ');
                    } else {
                        let mut tmp = [0u8; 4];
                        raw_bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
            }
        }
        let text = String::from_utf8_lossy(&raw_bytes);
        let stripped = text.strip_prefix(' ').unwrap_or(&text);
        stripped.trim().to_owned()
    }
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Pure-Rust `UsefulSensors/moonshine-tiny` (27.1M) English ASR encoder-decoder engine.
#[derive(Debug, Clone)]
pub struct MoonshineEngine {
    vocab_size: usize,
    max_pos: usize,
    hidden: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate: usize,
    rotary_dim: usize,
    q4_group_size: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    rope_theta: f32,
    norm_eps: f32,
    attn_scale: f32,
    vocab: MoonshineDecoderVocab,
    embed_tokens: Q4Linear,
    conv1_w: Vec<f32>,
    gn_w: Vec<f32>,
    gn_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    conv3_w: Vec<f32>,
    conv3_b: Vec<f32>,
    enc_layers: Vec<EncoderLayer>,
    enc_norm_w: Vec<f32>,
    dec_layers: Vec<DecoderLayer>,
    dec_norm_w: Vec<f32>,
}

impl MoonshineEngine {
    /// Parses an `MSHN` v1 `.mshn` compact binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("mshn: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("mshn: unsupported format version");
        }
        let prec = r.u16()?;
        if prec != PRECISION_Q4_GROUP32 && prec != PRECISION_Q4_GROUP64 {
            return Err("mshn: unsupported weight precision");
        }

        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let hidden = usize::from(r.u16()?);
        let num_enc = usize::from(r.u16()?);
        let num_dec = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let intermediate = usize::from(r.u16()?);
        let rotary_dim = usize::from(r.u16()?);
        let q4_group_size = usize::from(r.u16()?);
        let bos_token_id = r.u32()?;
        let eos_token_id = r.u32()?;
        let pad_token_id = r.u32()?;
        let rope_theta = r.f32()?;
        let norm_eps = r.f32()?;

        if vocab_size == 0
            || max_pos == 0
            || hidden == 0
            || num_enc == 0
            || num_dec == 0
            || num_heads == 0
            || intermediate == 0
            || q4_group_size == 0
            || !hidden.is_multiple_of(num_heads)
        {
            return Err("mshn: invalid model hyperparameters");
        }

        let head_dim = hidden / num_heads;
        if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err("mshn: invalid rotary_dim");
        }
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        let vocab = MoonshineDecoderVocab::from_reader(
            &mut r,
            vocab_size,
            bos_token_id,
            eos_token_id,
            pad_token_id,
        )?;
        let embed_tokens = Q4Linear::from_reader(&mut r, vocab_size, hidden, q4_group_size, true)?;

        // Encoder 3-layer Conv1d + GroupNorm raw-waveform frontend
        let conv1_w = r.vec_f16_as_f32(hidden * 127)?;
        let gn_w = r.vec_f32(hidden)?;
        let gn_b = r.vec_f32(hidden)?;
        let conv2_out = hidden * 2;
        let conv2_w = r.vec_f16_as_f32(conv2_out * hidden * 7)?;
        let conv2_b = r.vec_f32(conv2_out)?;
        let conv3_w = r.vec_f16_as_f32(hidden * conv2_out * 3)?;
        let conv3_b = r.vec_f32(hidden)?;

        // Encoder Transformer layers
        let mut enc_layers = Vec::with_capacity(num_enc);
        for _ in 0..num_enc {
            let in_ln_w = r.vec_f32(hidden)?;
            let q = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, false)?;
            let k = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, false)?;
            let v = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, false)?;
            let o = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, false)?;
            let post_ln_w = r.vec_f32(hidden)?;
            let fc1_w = Q4Linear::from_reader(&mut r, intermediate, hidden, q4_group_size, false)?;
            let fc1_b = r.vec_f32(intermediate)?;
            let fc2_w = Q4Linear::from_reader(&mut r, hidden, intermediate, q4_group_size, false)?;
            let fc2_b = r.vec_f32(hidden)?;
            enc_layers.push(EncoderLayer {
                in_ln_w,
                q,
                k,
                v,
                o,
                post_ln_w,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            });
        }
        let enc_norm_w = r.vec_f32(hidden)?;

        // Decoder Transformer layers
        let mut dec_layers = Vec::with_capacity(num_dec);
        for _ in 0..num_dec {
            let in_ln_w = r.vec_f32(hidden)?;
            let self_q = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, true)?;
            let self_k = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, true)?;
            let self_v = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, true)?;
            let self_o = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, true)?;
            let post_ln_w = r.vec_f32(hidden)?;
            let cross_q = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, true)?;
            let cross_k = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, false)?;
            let cross_v = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, false)?;
            let cross_o = Q4Linear::from_reader(&mut r, hidden, hidden, q4_group_size, true)?;
            let final_ln_w = r.vec_f32(hidden)?;
            let fc1_w =
                Q4Linear::from_reader(&mut r, intermediate * 2, hidden, q4_group_size, true)?;
            let fc1_b = r.vec_f32(intermediate * 2)?;
            let fc2_w = Q4Linear::from_reader(&mut r, hidden, intermediate, q4_group_size, true)?;
            let fc2_b = r.vec_f32(hidden)?;
            dec_layers.push(DecoderLayer {
                in_ln_w,
                self_q,
                self_k,
                self_v,
                self_o,
                post_ln_w,
                cross_q,
                cross_k,
                cross_v,
                cross_o,
                final_ln_w,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            });
        }
        let dec_norm_w = r.vec_f32(hidden)?;

        Ok(Self {
            vocab_size,
            max_pos,
            hidden,
            num_heads,
            head_dim,
            intermediate,
            rotary_dim,
            q4_group_size,
            bos_token_id,
            eos_token_id,
            rope_theta,
            norm_eps,
            attn_scale,
            vocab,
            embed_tokens,
            conv1_w,
            gn_w,
            gn_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            enc_layers,
            enc_norm_w,
            dec_layers,
            dec_norm_w,
        })
    }

    /// Expected input audio sample rate (`16000` Hz).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        SAMPLE_RATE_HZ
    }

    /// Decoder vocabulary size (`32768`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Maximum decoder sequence length (`194`).
    #[must_use]
    pub const fn max_position_embeddings(&self) -> usize {
        self.max_pos
    }

    /// Decodes a sequence of Moonshine token IDs into UTF-8 English text.
    #[must_use]
    pub fn decode_tokens(&self, ids: &[u32]) -> String {
        self.vocab.decode(ids)
    }

    /// Runs the 3-layer Conv1d + GroupNorm raw-waveform frontend and 6-layer RoPE encoder.
    /// Returns `(enc_hidden [enc_len, hidden], enc_len)`.
    fn encode_audio(&self, pcm_16khz: &[f32]) -> (Vec<f32>, usize) {
        let d = self.hidden;
        let conv2_ch = d * 2;
        let l0 = pcm_16khz.len();
        if l0 < MIN_PCM_SAMPLES {
            return (Vec::new(), 0);
        }

        let p1 = Conv1dParams {
            in_channels: 1,
            out_channels: d,
            in_len: l0,
            kernel_size: 127,
            stride: 64,
            padding: 0,
            dilation: 1,
            groups: 1,
        };
        let l1 = p1.out_len();
        let p2 = Conv1dParams {
            in_channels: d,
            out_channels: conv2_ch,
            in_len: l1,
            kernel_size: 7,
            stride: 3,
            padding: 0,
            dilation: 1,
            groups: 1,
        };
        let l2 = p2.out_len();
        let p3 = Conv1dParams {
            in_channels: conv2_ch,
            out_channels: d,
            in_len: l2,
            kernel_size: 3,
            stride: 2,
            padding: 0,
            dilation: 1,
            groups: 1,
        };
        let enc_len = p3.out_len();
        if enc_len == 0 {
            return (Vec::new(), 0);
        }

        let mut conv_scratch = Vec::new();
        let mut c1 = vec![0.0f32; d * l1];
        conv1d_f32_fused_with_scratch(
            pcm_16khz,
            &self.conv1_w,
            None,
            p1,
            EpilogueAct::None,
            &mut c1,
            &mut conv_scratch,
        );
        tanh_inplace(&mut c1);
        group_norm_inplace(
            &mut c1,
            d,
            l1,
            1,
            Some(&self.gn_w),
            Some(&self.gn_b),
            self.norm_eps,
        );

        let mut c2 = vec![0.0f32; conv2_ch * l2];
        conv1d_f32_fused_with_scratch(
            &c1,
            &self.conv2_w,
            Some(&self.conv2_b),
            p2,
            EpilogueAct::GeluExact,
            &mut c2,
            &mut conv_scratch,
        );
        drop(c1);

        let mut c3 = vec![0.0f32; d * enc_len];
        conv1d_f32_fused_with_scratch(
            &c2,
            &self.conv3_w,
            Some(&self.conv3_b),
            p3,
            EpilogueAct::GeluExact,
            &mut c3,
            &mut conv_scratch,
        );
        drop(c2);
        drop(conv_scratch);

        // Permute [d, enc_len] -> [enc_len, d]
        let mut h = vec![0.0f32; enc_len * d];
        for c in 0..d {
            let src = &c3[c * enc_len..(c + 1) * enc_len];
            for t in 0..enc_len {
                h[t * d + c] = src[t];
            }
        }
        drop(c3);

        let mut x_norm = vec![0.0f32; enc_len * d];
        let mut q = vec![0.0f32; enc_len * d];
        let mut k = vec![0.0f32; enc_len * d];
        let mut v = vec![0.0f32; enc_len * d];
        let mut ctx = vec![0.0f32; enc_len * d];
        let mut proj = vec![0.0f32; enc_len * d];
        let mut mid = vec![0.0f32; enc_len * self.intermediate];
        let mut scores = Vec::with_capacity(enc_len);
        let mut q_scratch = Vec::new();
        let mut xq = QuantizedActivationsI8::default();

        for layer in &self.enc_layers {
            x_norm.copy_from_slice(&h);
            for t in 0..enc_len {
                layer_norm_inplace(
                    &mut x_norm[t * d..(t + 1) * d],
                    Some(&layer.in_ln_w),
                    None,
                    self.norm_eps,
                );
            }

            prepare_q4_batch_activations_i8(&x_norm, d, enc_len, d, self.q4_group_size, &mut xq);
            layer
                .q
                .linear_batch_prequant(&x_norm, &xq, None, &mut q, &mut q_scratch);
            layer
                .k
                .linear_batch_prequant(&x_norm, &xq, None, &mut k, &mut q_scratch);
            layer
                .v
                .linear_batch_prequant(&x_norm, &xq, None, &mut v, &mut q_scratch);

            // Apply interleaved partial RoPE to Q and K per (t, head)
            for t in 0..enc_len {
                let q_row = &mut q[t * d..(t + 1) * d];
                let k_row = &mut k[t * d..(t + 1) * d];
                for hi in 0..self.num_heads {
                    let h0 = hi * self.head_dim;
                    let h1 = h0 + self.head_dim;
                    rope_inplace_f32(
                        &mut q_row[h0..h1],
                        self.rotary_dim,
                        t,
                        self.rope_theta,
                        RopeMode::Interleaved,
                    );
                    rope_inplace_f32(
                        &mut k_row[h0..h1],
                        self.rotary_dim,
                        t,
                        self.rope_theta,
                        RopeMode::Interleaved,
                    );
                }
            }

            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                None,
                MhaSdpaParams {
                    q_len: enc_len,
                    kv_len: enc_len,
                    num_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim: self.head_dim,
                    scale: self.attn_scale,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut ctx,
                &mut scores,
            );

            layer
                .o
                .linear_batch_with_xq(&ctx, enc_len, None, &mut proj, &mut xq, &mut q_scratch);
            add_slice_f32(&mut h, &proj);

            // Encoder MLP (Pre-LN + GELU)
            x_norm.copy_from_slice(&h);
            for t in 0..enc_len {
                layer_norm_inplace(
                    &mut x_norm[t * d..(t + 1) * d],
                    Some(&layer.post_ln_w),
                    None,
                    self.norm_eps,
                );
            }
            layer.fc1_w.linear_batch_with_xq(
                &x_norm,
                enc_len,
                Some(&layer.fc1_b),
                &mut mid,
                &mut xq,
                &mut q_scratch,
            );
            gelu_exact_inplace(&mut mid);
            layer.fc2_w.linear_batch_with_xq(
                &mid,
                enc_len,
                Some(&layer.fc2_b),
                &mut proj,
                &mut xq,
                &mut q_scratch,
            );
            add_slice_f32(&mut h, &proj);
        }

        for t in 0..enc_len {
            layer_norm_inplace(
                &mut h[t * d..(t + 1) * d],
                Some(&self.enc_norm_w),
                None,
                self.norm_eps,
            );
        }

        (h, enc_len)
    }

    /// Transcribes mono 16 kHz `f32` PCM (`[-1.0, 1.0]`) into English text.
    ///
    /// Pass `max_tokens = 0` to use Moonshine's duration-adaptive cap
    /// (`ceil(audio_sec * 6.5)` clamped to `[16, max_pos]`).
    #[must_use]
    pub fn transcribe_16khz(&self, pcm_16khz: &[f32], max_tokens: usize) -> String {
        self.transcribe_detailed(pcm_16khz, max_tokens).text
    }

    /// Transcribes mono 16 kHz `f32` PCM and returns detailed token and timing metadata.
    #[must_use]
    pub fn transcribe_detailed(&self, pcm_16khz: &[f32], max_tokens: usize) -> TranscriptOutput {
        let audio_sec = pcm_16khz.len() as f32 / SAMPLE_RATE_HZ as f32;
        let (enc_hidden, enc_len) = self.encode_audio(pcm_16khz);
        if enc_len == 0 {
            return TranscriptOutput {
                text: String::new(),
                token_ids: Vec::new(),
                encoder_frames: 0,
                audio_sec,
            };
        }

        let d = self.hidden;
        let num_dec = self.dec_layers.len();

        // Precompute cross-attention K and V once for all decoder layers (no RoPE)
        let mut xq_enc = QuantizedActivationsI8::default();
        let mut q_scratch = Vec::new();
        prepare_q4_batch_activations_i8(
            &enc_hidden,
            d,
            enc_len,
            d,
            self.q4_group_size,
            &mut xq_enc,
        );

        let mut cross_k: Vec<Vec<f32>> = Vec::with_capacity(num_dec);
        let mut cross_v: Vec<Vec<f32>> = Vec::with_capacity(num_dec);
        for layer in &self.dec_layers {
            let mut ck = vec![0.0f32; enc_len * d];
            let mut cv = vec![0.0f32; enc_len * d];
            layer.cross_k.linear_batch_prequant(
                &enc_hidden,
                &xq_enc,
                None,
                &mut ck,
                &mut q_scratch,
            );
            layer.cross_v.linear_batch_prequant(
                &enc_hidden,
                &xq_enc,
                None,
                &mut cv,
                &mut q_scratch,
            );
            cross_k.push(ck);
            cross_v.push(cv);
        }

        let adaptive_cap = ((audio_sec * 6.5).ceil() as usize).clamp(16, self.max_pos);
        let limit = if max_tokens == 0 {
            adaptive_cap
        } else {
            max_tokens.min(self.max_pos)
        };

        let mut self_k_cache: Vec<Vec<f32>> = (0..num_dec)
            .map(|_| Vec::with_capacity(limit * d))
            .collect();
        let mut self_v_cache: Vec<Vec<f32>> = (0..num_dec)
            .map(|_| Vec::with_capacity(limit * d))
            .collect();

        let mut h = vec![0.0f32; d];
        let mut x_norm = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; d];
        let mut v = vec![0.0f32; d];
        let mut ctx = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut mid = vec![0.0f32; self.intermediate * 2];
        let mut logits = vec![0.0f32; self.vocab_size];
        let mut scores = Vec::with_capacity(enc_len.max(limit));
        let mut xq_dec = QuantizedActivationsI8::default();

        let mut generated = Vec::with_capacity(limit.min(64));
        let mut cur_token = self.bos_token_id;

        for step in 0..limit {
            let tid = (cur_token as usize).min(self.vocab_size - 1);
            self.embed_tokens.dequant_row(tid, &mut h);

            for (l_idx, layer) in self.dec_layers.iter().enumerate() {
                // 1. Causal Self-Attention (Pre-LN + interleaved partial RoPE + KV-cache)
                x_norm.copy_from_slice(&h);
                layer_norm_inplace(&mut x_norm, Some(&layer.in_ln_w), None, self.norm_eps);

                prepare_q4_activations_i8(&x_norm, d, 1, d, self.q4_group_size, &mut xq_dec);
                layer
                    .self_q
                    .linear_vec_prequant(&x_norm, &xq_dec, None, &mut q);
                layer
                    .self_k
                    .linear_vec_prequant(&x_norm, &xq_dec, None, &mut k);
                layer
                    .self_v
                    .linear_vec_prequant(&x_norm, &xq_dec, None, &mut v);

                for hi in 0..self.num_heads {
                    let h0 = hi * self.head_dim;
                    let h1 = h0 + self.head_dim;
                    rope_inplace_f32(
                        &mut q[h0..h1],
                        self.rotary_dim,
                        step,
                        self.rope_theta,
                        RopeMode::Interleaved,
                    );
                    rope_inplace_f32(
                        &mut k[h0..h1],
                        self.rotary_dim,
                        step,
                        self.rope_theta,
                        RopeMode::Interleaved,
                    );
                }

                self_k_cache[l_idx].extend_from_slice(&k);
                self_v_cache[l_idx].extend_from_slice(&v);

                sdpa_mha_kv_cache_f32(
                    &q,
                    &self_k_cache[l_idx],
                    &self_v_cache[l_idx],
                    step + 1,
                    self.num_heads,
                    self.num_heads,
                    self.head_dim,
                    self.attn_scale,
                    0,
                    &mut ctx,
                    &mut scores,
                );
                layer.self_o.linear_vec(&ctx, None, &mut proj);
                add_slice_f32(&mut h, &proj);

                // 2. Encoder-Decoder Cross-Attention (Pre-LN + precomputed K/V, no RoPE)
                x_norm.copy_from_slice(&h);
                layer_norm_inplace(&mut x_norm, Some(&layer.post_ln_w), None, self.norm_eps);
                layer.cross_q.linear_vec(&x_norm, None, &mut q);

                sdpa_mha_kv_cache_f32(
                    &q,
                    &cross_k[l_idx],
                    &cross_v[l_idx],
                    enc_len,
                    self.num_heads,
                    self.num_heads,
                    self.head_dim,
                    self.attn_scale,
                    0,
                    &mut ctx,
                    &mut scores,
                );
                layer.cross_o.linear_vec(&ctx, None, &mut proj);
                add_slice_f32(&mut h, &proj);

                // 3. SwiGLU MLP: fc1 -> split(val, gate) -> silu(gate) * val -> fc2
                x_norm.copy_from_slice(&h);
                layer_norm_inplace(&mut x_norm, Some(&layer.final_ln_w), None, self.norm_eps);
                layer
                    .fc1_w
                    .linear_vec(&x_norm, Some(&layer.fc1_b), &mut mid);
                let (val, gate) = mid.split_at_mut(self.intermediate);
                swiglu_inplace_f32(gate, val);
                layer.fc2_w.linear_vec(gate, Some(&layer.fc2_b), &mut proj);
                add_slice_f32(&mut h, &proj);
            }

            // Final Decoder LayerNorm + tied LM head (`embed_tokens`)
            layer_norm_inplace(&mut h, Some(&self.dec_norm_w), None, self.norm_eps);
            self.embed_tokens.linear_vec(&h, None, &mut logits);

            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &lv) in logits.iter().enumerate() {
                if lv > best_val {
                    best_val = lv;
                    best_id = i;
                }
            }
            let next_id = best_id as u32;
            if next_id == self.eos_token_id {
                break;
            }
            generated.push(next_id);
            cur_token = next_id;
        }

        let text = self.vocab.decode(&generated);
        TranscriptOutput {
            text,
            token_ids: generated,
            encoder_frames: enc_len,
            audio_sec,
        }
    }

    /// Transcribes mono 16 kHz `f32` PCM and returns a compact RFC 8259 JSON string:
    /// `{"text":...,"tokenIds":[...],"tokenCount":...,"encoderFrames":...,"audioSec":...}`.
    #[must_use]
    pub fn transcribe_json(&self, pcm_16khz: &[f32], max_tokens: usize) -> String {
        let out = self.transcribe_detailed(pcm_16khz, max_tokens);
        let mut s = String::with_capacity(out.text.len() + out.token_ids.len() * 6 + 96);
        s.push_str("{\"text\":\"");
        push_json_escaped(&mut s, &out.text);
        s.push_str("\",\"tokenIds\":[");
        for (i, &id) in out.token_ids.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&id.to_string());
        }
        s.push_str("],\"tokenCount\":");
        s.push_str(&out.token_ids.len().to_string());
        s.push_str(",\"encoderFrames\":");
        s.push_str(&out.encoder_frames.to_string());
        s.push_str(",\"audioSec\":");
        let audio_ms = (out.audio_sec * 1000.0).round() as i64;
        let secs = audio_ms / 1000;
        let millis = (audio_ms % 1000).abs();
        s.push_str(&format!("{secs}.{millis:03}"));
        s.push('}');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_wav_mono_16k(path: &std::path::Path) -> Option<Vec<f32>> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return None;
        }
        let mut pos = 12usize;
        let mut bits_per_sample = 16u16;
        let mut channels = 1u16;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let len = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            pos += 8;
            if pos + len > bytes.len() {
                break;
            }
            if id == b"fmt " && len >= 16 {
                channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
                bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            } else if id == b"data" && bits_per_sample == 16 && channels >= 1 {
                let ch = usize::from(channels);
                let frames = len / (2 * ch);
                let mut pcm = Vec::with_capacity(frames);
                for f in 0..frames {
                    let off = pos + f * 2 * ch;
                    let s = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    pcm.push(f32::from(s) / 32768.0);
                }
                return Some(pcm);
            }
            pos += len + (len & 1);
        }
        None
    }

    #[test]
    fn detokenizer_handles_spm_space_byte_fallback_and_specials() {
        let vocab = MoonshineDecoderVocab {
            id_to_piece: vec![
                "<unk>".into(),
                "<s>".into(),
                "</s>".into(),
                "\u{2581}Hello".into(),
                ",".into(),
                "\u{2581}world".into(),
                "<0x21>".into(),
                "<<ST_0>>".into(),
            ],
            bos_id: 1,
            eos_id: 2,
            pad_id: 2,
        };
        assert_eq!(vocab.decode(&[1, 3, 4, 5, 6, 7, 2]), "Hello, world!");
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(MoonshineEngine::from_bytes(b"NOPE").is_err());
    }

    #[test]
    fn real_moonshine_tiny_transcribes_english_sample() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest_dir.join("../../../studio/public/models/moonshine_tiny_q4.mshn"),
            manifest_dir.join("../../../../tensa-zoo/studio/public/models/moonshine_tiny_q4.mshn"),
        ];
        let Some(model_path) = candidates.into_iter().find(|p| p.exists()) else {
            return;
        };
        let bytes = std::fs::read(&model_path).ok().unwrap_or_default();
        let engine = MoonshineEngine::from_bytes(&bytes).ok();
        assert!(engine.is_some(), "failed to parse moonshine_tiny_q4.mshn");
        let Some(engine) = engine else {
            return;
        };
        assert_eq!(engine.vocab_size(), 32_768);
        assert_eq!(engine.sample_rate(), 16_000);
        assert_eq!(engine.max_position_embeddings(), 194);

        // Short / silent audio should safely return empty output
        let short_out = engine.transcribe_detailed(&[0.0f32; 100], 0);
        assert_eq!(short_out.encoder_frames, 0);
        assert!(short_out.text.is_empty());

        // Real English sample included in studio/public/samples/en_demo.wav
        let sample_path = manifest_dir.join("../../../studio/public/samples/en_demo.wav");
        if let Some(pcm) = read_wav_mono_16k(&sample_path) {
            let out = engine.transcribe_detailed(&pcm, 0);
            assert!(out.encoder_frames > 0);
            assert!(
                !out.text.is_empty(),
                "expected non-empty English transcript"
            );
            let json = engine.transcribe_json(&pcm, 0);
            assert!(json.starts_with("{\"text\":\""));
            assert!(json.contains("\",\"tokenIds\":["));
        }

        // Optional generated speech verification WAV (/tmp/mshn_test.wav)
        let synth_path = std::path::Path::new("/tmp/mshn_test.wav");
        if let Some(pcm) = read_wav_mono_16k(synth_path) {
            let out = engine.transcribe_detailed(&pcm, 0);
            let lower = out.text.to_ascii_lowercase();
            assert!(
                lower.contains("quick")
                    && lower.contains("brown")
                    && lower.contains("fox")
                    && lower.contains("lazy")
                    && lower.contains("dog"),
                "unexpected Moonshine-Tiny transcript: {:?}",
                out.text
            );
        }
    }
}
