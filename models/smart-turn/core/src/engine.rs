//! Pure-Rust `#![forbid(unsafe_code)]` Smart Turn v3 conversational endpointing engine
//! (`pipecat-ai/smart-turn-v3`, BSD-2-Clause, 4-layer Whisper-Tiny encoder + attention pooling
//! + 3-layer MLP classifier) built directly on `tensa-zoo-rt` / `tensa-cpu-kernels`.

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::audio::{WHISPER_N_MELS, WhisperLogMel80};
use tensa_zoo_rt::conv::{Conv1dParams, conv1d_f32_fused_with_scratch};
use tensa_zoo_rt::math::sigmoid;
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, linear_q4_group_batch, linear_q4_group_batch_prequant,
    linear_q8_per_channel_batch_with_scratch, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    EpilogueAct, add_slice_f32, axpy_f32, gelu_exact_inplace, layer_norm_inplace, linear_batch,
    linear_vec, softmax_inplace, tanh_inplace,
};

use crate::WHISPER_MAX_FRAMES;

const MAGIC: &[u8; 4] = b"STRN";
const FORMAT_VERSION: u16 = 1;
const LN_EPS: f32 = 1e-5;
const Q4_GROUP_SIZE: usize = 64;

/// Weight quantization precision used for the 4 Transformer encoder blocks in `.sturn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartTurnPrecision {
    /// Symmetric per-channel INT8 encoder weights.
    Int8 = 2,
    /// Group-64 signed 4-bit nibble encoder weights (`~5.39 MiB` total `.sturn`).
    Q4Group64 = 3,
}

#[derive(Debug, Clone)]
enum QuantMatrix {
    Int8 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        data: Vec<i8>,
    },
    Q4 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        packed: Vec<u8>,
    },
}

impl QuantMatrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        precision: SmartTurnPrecision,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        match precision {
            SmartTurnPrecision::Int8 => {
                let scales = r.vec_f16_as_f32(rows)?;
                let raw = r.take(rows.checked_mul(cols).ok_or("sturn: matrix overflow")?)?;
                let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                Ok(Self::Int8 {
                    rows,
                    cols,
                    scales,
                    data,
                })
            }
            SmartTurnPrecision::Q4Group64 => {
                if !cols.is_multiple_of(Q4_GROUP_SIZE) {
                    return Err("sturn: q4 cols not divisible by group size");
                }
                let groups_per_row = cols / Q4_GROUP_SIZE;
                let scales = r.vec_f16_as_f32(
                    rows.checked_mul(groups_per_row)
                        .ok_or("sturn: scale overflow")?,
                )?;
                let bytes_per_row = cols / 2;
                let packed = r
                    .take(
                        rows.checked_mul(bytes_per_row)
                            .ok_or("sturn: q4 overflow")?,
                    )?
                    .to_vec();
                Ok(Self::Q4 {
                    rows,
                    cols,
                    scales,
                    packed,
                })
            }
        }
    }

    fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Int8 {
                rows,
                cols,
                scales,
                data,
            } => {
                linear_q8_per_channel_batch_with_scratch(
                    x, *cols, seq_len, *cols, data, scales, *rows, bias, out, false, scratch,
                );
            }
            Self::Q4 {
                rows,
                cols,
                scales,
                packed,
            } => {
                linear_q4_group_batch(
                    x,
                    *cols,
                    seq_len,
                    *cols,
                    packed,
                    scales,
                    Q4_GROUP_SIZE,
                    *rows,
                    bias,
                    out,
                    false,
                    scratch,
                );
            }
        }
    }

    fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Int8 {
                rows,
                cols,
                scales,
                data,
            } => {
                linear_q8_per_channel_batch_with_scratch(
                    x, *cols, seq_len, *cols, data, scales, *rows, bias, out, false, scratch,
                );
            }
            Self::Q4 {
                rows,
                cols,
                scales,
                packed,
            } => {
                linear_q4_group_batch_prequant(
                    x, *cols, xq, packed, scales, *rows, bias, out, false, scratch,
                );
            }
        }
    }
}

#[derive(Debug, Clone)]
struct WhisperLayer {
    self_attn_ln_w: Vec<f32>,
    self_attn_ln_b: Vec<f32>,
    q_w: QuantMatrix,
    q_b: Vec<f32>,
    k_w: QuantMatrix,
    v_w: QuantMatrix,
    v_b: Vec<f32>,
    o_w: QuantMatrix,
    o_b: Vec<f32>,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
    fc1_w: QuantMatrix,
    fc1_b: Vec<f32>,
    fc2_w: QuantMatrix,
    fc2_b: Vec<f32>,
}

/// Pure-Rust `pipecat-ai/smart-turn-v3` conversational end-of-turn detector.
#[derive(Debug, Clone)]
pub struct SmartTurnEngine {
    precision: SmartTurnPrecision,
    n_mels: usize,
    max_frames: usize,
    seq_len: usize,
    hidden: usize,
    num_heads: usize,
    intermediate: usize,
    pool_hidden: usize,
    cls_hidden: usize,
    mel_extractor: WhisperLogMel80,
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    embed_positions: Vec<f32>,
    layers: Vec<WhisperLayer>,
    encoder_ln_w: Vec<f32>,
    encoder_ln_b: Vec<f32>,
    pool_0_w: Vec<f32>,
    pool_0_b: Vec<f32>,
    pool_2_w: Vec<f32>,
    pool_2_b: Vec<f32>,
    cls_0_w: Vec<f32>,
    cls_0_b: Vec<f32>,
    cls_1_w: Vec<f32>,
    cls_1_b: Vec<f32>,
    cls_4_w: Vec<f32>,
    cls_4_b: Vec<f32>,
    cls_6_w: Vec<f32>,
    cls_6_b: Vec<f32>,
}

impl SmartTurnEngine {
    /// Parses a `.sturn` compact binary checkpoint (`STRN` v1).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("sturn: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("sturn: unsupported format version");
        }
        let precision = match r.u16()? {
            2 => SmartTurnPrecision::Int8,
            3 => SmartTurnPrecision::Q4Group64,
            _ => return Err("sturn: unknown weight precision"),
        };
        let n_mels = usize::from(r.u16()?);
        let max_frames = usize::from(r.u16()?);
        let hidden = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let intermediate = usize::from(r.u16()?);
        let pool_hidden = usize::from(r.u16()?);
        let cls_hidden = usize::from(r.u16()?);

        if n_mels != WHISPER_N_MELS
            || max_frames != WHISPER_MAX_FRAMES
            || hidden == 0
            || num_heads == 0
            || !hidden.is_multiple_of(num_heads)
            || pool_hidden == 0
            || cls_hidden == 0
        {
            return Err("sturn: invalid model dimensions");
        }
        let seq_len = max_frames / 2;

        let conv1_w = r.vec_f16_as_f32(hidden * n_mels * 3)?;
        let conv1_b = r.vec_f32(hidden)?;
        let conv2_w = r.vec_f16_as_f32(hidden * hidden * 3)?;
        let conv2_b = r.vec_f32(hidden)?;
        let embed_positions = r.vec_f16_as_f32(seq_len * hidden)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let self_attn_ln_w = r.vec_f32(hidden)?;
            let self_attn_ln_b = r.vec_f32(hidden)?;
            let q_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let q_b = r.vec_f32(hidden)?;
            let k_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let v_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let v_b = r.vec_f32(hidden)?;
            let o_w = QuantMatrix::from_reader(&mut r, precision, hidden, hidden)?;
            let o_b = r.vec_f32(hidden)?;
            let final_ln_w = r.vec_f32(hidden)?;
            let final_ln_b = r.vec_f32(hidden)?;
            let fc1_w = QuantMatrix::from_reader(&mut r, precision, intermediate, hidden)?;
            let fc1_b = r.vec_f32(intermediate)?;
            let fc2_w = QuantMatrix::from_reader(&mut r, precision, hidden, intermediate)?;
            let fc2_b = r.vec_f32(hidden)?;
            layers.push(WhisperLayer {
                self_attn_ln_w,
                self_attn_ln_b,
                q_w,
                q_b,
                k_w,
                v_w,
                v_b,
                o_w,
                o_b,
                final_ln_w,
                final_ln_b,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            });
        }

        let encoder_ln_w = r.vec_f32(hidden)?;
        let encoder_ln_b = r.vec_f32(hidden)?;

        let pool_0_w = r.vec_f16_as_f32(pool_hidden * hidden)?;
        let pool_0_b = r.vec_f32(pool_hidden)?;
        let pool_2_w = r.vec_f16_as_f32(pool_hidden)?;
        let pool_2_b = r.vec_f32(1)?;

        let cls_0_w = r.vec_f16_as_f32(pool_hidden * hidden)?;
        let cls_0_b = r.vec_f32(pool_hidden)?;
        let cls_1_w = r.vec_f32(pool_hidden)?;
        let cls_1_b = r.vec_f32(pool_hidden)?;
        let cls_4_w = r.vec_f16_as_f32(cls_hidden * pool_hidden)?;
        let cls_4_b = r.vec_f32(cls_hidden)?;
        let cls_6_w = r.vec_f16_as_f32(cls_hidden)?;
        let cls_6_b = r.vec_f32(1)?;

        if r.remaining() != 0 {
            return Err("sturn: unexpected trailing bytes");
        }

        Ok(Self {
            precision,
            n_mels,
            max_frames,
            seq_len,
            hidden,
            num_heads,
            intermediate,
            pool_hidden,
            cls_hidden,
            mel_extractor: WhisperLogMel80::new(),
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            embed_positions,
            layers,
            encoder_ln_w,
            encoder_ln_b,
            pool_0_w,
            pool_0_b,
            pool_2_w,
            pool_2_b,
            cls_0_w,
            cls_0_b,
            cls_1_w,
            cls_1_b,
            cls_4_w,
            cls_4_b,
            cls_6_w,
            cls_6_b,
        })
    }

    /// Returns the weight quantization precision of the loaded `.sturn` checkpoint.
    #[must_use]
    pub const fn precision(&self) -> SmartTurnPrecision {
        self.precision
    }

    /// Extracts the `[80, 800]` Whisper Log-Mel spectrogram from 16 kHz mono PCM.
    #[must_use]
    pub fn extract_mel(&self, pcm_16k: &[f32]) -> Vec<f32> {
        self.mel_extractor
            .extract_frames(pcm_16k, WHISPER_MAX_FRAMES, true)
    }

    /// Predicts end-of-turn completion probability in `[0.0, 1.0]` directly from 16 kHz mono PCM.
    #[must_use]
    pub fn predict_pcm(&self, pcm_16k: &[f32]) -> f32 {
        let mel = self.extract_mel(pcm_16k);
        self.predict_mel(&mel)
    }

    /// Predicts end-of-turn completion probability in `[0.0, 1.0]` from a precomputed `[80, 800]`
    /// Whisper Log-Mel spectrogram (`channels-first`, `64_000` `f32` values).
    #[must_use]
    pub fn predict_mel(&self, mel_80x800: &[f32]) -> f32 {
        let expected = self.n_mels * self.max_frames;
        if mel_80x800.len() < expected {
            return 0.0;
        }
        let mel = &mel_80x800[..expected];
        let d = self.hidden;
        let t_len = self.seq_len;
        let heads = self.num_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Whisper conv stem: conv1(80->384, k=3, s=1, p=1)+GELU -> conv2(384->384, k=3, s=2, p=1)+GELU
        let mut q_scratch = Vec::new();
        let mut c1_out = vec![0.0f32; d * self.max_frames];
        conv1d_f32_fused_with_scratch(
            mel,
            &self.conv1_w,
            Some(&self.conv1_b),
            Conv1dParams {
                in_channels: self.n_mels,
                out_channels: d,
                in_len: self.max_frames,
                kernel_size: 3,
                stride: 1,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            EpilogueAct::GeluExact,
            &mut c1_out,
            &mut q_scratch,
        );

        let mut c2_out = vec![0.0f32; d * t_len];
        conv1d_f32_fused_with_scratch(
            &c1_out,
            &self.conv2_w,
            Some(&self.conv2_b),
            Conv1dParams {
                in_channels: d,
                out_channels: d,
                in_len: self.max_frames,
                kernel_size: 3,
                stride: 2,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            EpilogueAct::GeluExact,
            &mut c2_out,
            &mut q_scratch,
        );
        drop(c1_out);

        // 2. Transpose [384, 400] -> [400, 384] and add embed_positions[400, 384]
        let mut h = vec![0.0f32; t_len * d];
        for c in 0..d {
            let src = &c2_out[c * t_len..(c + 1) * t_len];
            for t in 0..t_len {
                h[t * d + c] = src[t];
            }
        }
        drop(c2_out);
        add_slice_f32(&mut h, &self.embed_positions);

        // Reusable encoder workspaces
        let mut norm_buf = vec![0.0f32; t_len * d];
        let mut q = vec![0.0f32; t_len * d];
        let mut k = vec![0.0f32; t_len * d];
        let mut v = vec![0.0f32; t_len * d];
        let mut ctx = vec![0.0f32; t_len * d];
        let mut proj = vec![0.0f32; t_len * d];
        let mut mid = vec![0.0f32; t_len * self.intermediate];
        let mut scores = Vec::with_capacity(t_len);
        let mut xq_buf = QuantizedActivationsI8::default();

        // 3. 4x Pre-LN Whisper Transformer Encoder blocks
        for layer in &self.layers {
            norm_buf.copy_from_slice(&h);
            for t in 0..t_len {
                layer_norm_inplace(
                    &mut norm_buf[t * d..(t + 1) * d],
                    &layer.self_attn_ln_w,
                    &layer.self_attn_ln_b,
                    LN_EPS,
                );
            }

            prepare_q4_activations_i8(&norm_buf, d, t_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            layer.q_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                t_len,
                Some(&layer.q_b),
                &mut q,
                &mut q_scratch,
            );
            layer.k_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                t_len,
                None,
                &mut k,
                &mut q_scratch,
            );
            layer.v_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                t_len,
                Some(&layer.v_b),
                &mut v,
                &mut q_scratch,
            );

            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                None,
                MhaSdpaParams {
                    q_len: t_len,
                    kv_len: t_len,
                    num_heads: heads,
                    num_kv_heads: heads,
                    head_dim: hd,
                    scale,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut ctx,
                &mut scores,
            );

            layer
                .o_w
                .linear_batch(&ctx, t_len, Some(&layer.o_b), &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);

            norm_buf.copy_from_slice(&h);
            for t in 0..t_len {
                layer_norm_inplace(
                    &mut norm_buf[t * d..(t + 1) * d],
                    &layer.final_ln_w,
                    &layer.final_ln_b,
                    LN_EPS,
                );
            }

            layer.fc1_w.linear_batch(
                &norm_buf,
                t_len,
                Some(&layer.fc1_b),
                &mut mid,
                &mut q_scratch,
            );
            gelu_exact_inplace(&mut mid);
            layer
                .fc2_w
                .linear_batch(&mid, t_len, Some(&layer.fc2_b), &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);
        }

        // 4. Final encoder LayerNorm
        for t in 0..t_len {
            layer_norm_inplace(
                &mut h[t * d..(t + 1) * d],
                &self.encoder_ln_w,
                &self.encoder_ln_b,
                LN_EPS,
            );
        }

        // 5. Attention pooling: 384 -> 256 -> tanh -> 256 -> 1 -> softmax(400) -> weighted sum [384]
        let mut pool_mid = vec![0.0f32; t_len * self.pool_hidden];
        linear_batch(
            &h,
            d,
            t_len,
            d,
            &self.pool_0_w,
            self.pool_hidden,
            &self.pool_0_b,
            &mut pool_mid,
            false,
        );
        tanh_inplace(&mut pool_mid);
        let mut pool_weights = vec![0.0f32; t_len];
        linear_batch(
            &pool_mid,
            self.pool_hidden,
            t_len,
            self.pool_hidden,
            &self.pool_2_w,
            1,
            &self.pool_2_b,
            &mut pool_weights,
            false,
        );
        softmax_inplace(&mut pool_weights);

        let mut pooled = vec![0.0f32; d];
        for (t, &w) in pool_weights.iter().enumerate() {
            if w != 0.0 {
                axpy_f32(&mut pooled, &h[t * d..(t + 1) * d], w);
            }
        }

        // 6. Classifier MLP: 384 -> 256 -> LN -> GELU -> 64 -> GELU -> 1 -> Sigmoid
        let mut cls0 = vec![0.0f32; self.pool_hidden];
        linear_vec(
            &pooled,
            d,
            &self.cls_0_w,
            self.pool_hidden,
            &self.cls_0_b,
            &mut cls0,
        );
        layer_norm_inplace(&mut cls0, &self.cls_1_w, &self.cls_1_b, LN_EPS);
        gelu_exact_inplace(&mut cls0);

        let mut cls4 = vec![0.0f32; self.cls_hidden];
        linear_vec(
            &cls0,
            self.pool_hidden,
            &self.cls_4_w,
            self.cls_hidden,
            &self.cls_4_b,
            &mut cls4,
        );
        gelu_exact_inplace(&mut cls4);

        let mut logit = [0.0f32; 1];
        linear_vec(
            &cls4,
            self.cls_hidden,
            &self.cls_6_w,
            1,
            &self.cls_6_b,
            &mut logit,
        );
        sigmoid(logit[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_header() {
        assert!(SmartTurnEngine::from_bytes(b"NOPE").is_err());
        assert!(SmartTurnEngine::from_bytes(b"STRN\x02\x00\x03\x00").is_err());
        assert!(SmartTurnEngine::from_bytes(b"STRN\x01\x00\x99\x00").is_err());
        // Valid header prefix but truncated weight payload
        let mut truncated = Vec::new();
        truncated.extend_from_slice(b"STRN");
        for v in [1u16, 3, 80, 800, 384, 4, 6, 1536, 256, 64] {
            truncated.extend_from_slice(&v.to_le_bytes());
        }
        assert!(SmartTurnEngine::from_bytes(&truncated).is_err());
    }
}
