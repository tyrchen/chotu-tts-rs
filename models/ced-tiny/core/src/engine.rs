//! Pure-Rust `#![forbid(unsafe_code)]` **CED-Tiny** (`mispeech/ced-tiny`, Apache-2.0, `5.5M`
//! params, 527-class AudioSet general audio event tagging) inference engine built on
//! `tensa-zoo-rt` / `tensa-cpu-kernels`.

use core::fmt::Write as _;

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, sdpa_mha_strided_f32};
use tensa_zoo_rt::audio::{LogMel512, LogMel512Config};
use tensa_zoo_rt::conv::{Conv2dParams, conv2d_f32};
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, linear_q4_group_batch, linear_q4_group_batch_prequant,
    linear_q8_per_channel_batch_with_scratch, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{
    gelu_exact_inplace, layer_norm_inplace, linear_vec, scale_slice_f32, sigmoid_inplace,
};

/// 4-byte binary checkpoint magic header (`CED1`).
pub const CED_MAGIC: &[u8; 4] = b"CED1";
/// Supported `CED1` binary checkpoint format version.
pub const CED_VERSION: u16 = 1;
/// Expected mono input sample rate (`16_000` Hz).
pub const CED_SAMPLE_RATE: u32 = 16_000;
/// Number of HTK Mel frequency bins (`64`).
pub const CED_N_MELS: usize = 64;
/// Default number of AudioSet event classes (`527`).
pub const CED_NUM_CLASSES: usize = 527;

const ENCODER_LN_EPS: f32 = 1e-6;
const HEAD_LN_EPS: f32 = 1e-5;
const MEL_DB_FLOOR: f32 = 1.0e-10;
const MEL_DB_SCALE: f32 = 10.0;

/// Weight quantization precision used for the 12 ViT encoder blocks in `.ced`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CedPrecision {
    /// Symmetric per-channel INT8 encoder weights.
    Int8 = 2,
    /// Group-64 signed 4-bit nibble encoder weights (`~3.13 MiB` total `.ced`).
    Q4Group64 = 3,
}

/// One ranked AudioSet event classification prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct CedPrediction {
    /// AudioSet class index in `0..num_classes`.
    pub id: usize,
    /// Human-readable AudioSet label (e.g. `"Speech"`, `"Music"`, `"Sine wave"`).
    pub label: String,
    /// Multi-label Sigmoid probability in `[0.0, 1.0]`.
    pub score: f32,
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
        group_size: usize,
        scales: Vec<f32>,
        packed: Vec<u8>,
    },
}

impl QuantMatrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        precision: CedPrecision,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<Self, &'static str> {
        match precision {
            CedPrecision::Int8 => {
                let scales = r.vec_f16_as_f32(rows)?;
                let raw = r.take(rows.checked_mul(cols).ok_or("ced: matrix overflow")?)?;
                let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                Ok(Self::Int8 {
                    rows,
                    cols,
                    scales,
                    data,
                })
            }
            CedPrecision::Q4Group64 => {
                if group_size == 0 || !cols.is_multiple_of(group_size) || !cols.is_multiple_of(2) {
                    return Err("ced: q4 cols not divisible by group size");
                }
                let groups_per_row = cols / group_size;
                let scales = r.vec_f16_as_f32(
                    rows.checked_mul(groups_per_row)
                        .ok_or("ced: scale overflow")?,
                )?;
                let bytes_per_row = cols / 2;
                let packed = r
                    .take(
                        rows.checked_mul(bytes_per_row)
                            .ok_or("ced: q4 weight overflow")?,
                    )?
                    .to_vec();
                Ok(Self::Q4 {
                    rows,
                    cols,
                    group_size,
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
        accumulate: bool,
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
                    x, *cols, seq_len, *cols, data, scales, *rows, bias, out, accumulate, scratch,
                );
            }
            Self::Q4 {
                rows,
                cols,
                group_size,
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
                    *group_size,
                    *rows,
                    bias,
                    out,
                    accumulate,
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
                ..
            } => {
                linear_q4_group_batch_prequant(
                    x, *cols, xq, packed, scales, *rows, bias, out, false, scratch,
                );
            }
        }
    }
}

#[derive(Debug, Clone)]
struct VitBlock {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    q_w: QuantMatrix,
    q_b: Vec<f32>,
    k_w: QuantMatrix,
    k_b: Vec<f32>,
    v_w: QuantMatrix,
    v_b: Vec<f32>,
    proj_w: QuantMatrix,
    proj_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    fc1_w: QuantMatrix,
    fc1_b: Vec<f32>,
    fc2_w: QuantMatrix,
    fc2_b: Vec<f32>,
}

/// Pure-Rust `mispeech/ced-tiny` 527-class AudioSet general audio event tagging engine.
#[derive(Debug, Clone)]
pub struct CedTinyEngine {
    precision: CedPrecision,
    n_mels: usize,
    patch_size: usize,
    patch_stride: usize,
    embed_dim: usize,
    num_heads: usize,
    mlp_dim: usize,
    num_classes: usize,
    max_frames: usize,
    max_time_patches: usize,
    freq_patches: usize,
    q4_group_size: usize,
    labels: Vec<String>,
    mel_extractor: LogMel512,
    bn_scale: Vec<f32>,
    bn_shift: Vec<f32>,
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    time_pos_embed: Vec<f32>,
    freq_pos_embed: Vec<f32>,
    blocks: Vec<VitBlock>,
    enc_norm_w: Vec<f32>,
    enc_norm_b: Vec<f32>,
    head_norm_w: Vec<f32>,
    head_norm_b: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

impl CedTinyEngine {
    /// Parses a `.ced` compact binary checkpoint (`CED1` v1).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != CED_MAGIC {
            return Err("ced: invalid magic header");
        }
        if r.u16()? != CED_VERSION {
            return Err("ced: unsupported format version");
        }
        let precision = match r.u16()? {
            2 => CedPrecision::Int8,
            3 => CedPrecision::Q4Group64,
            _ => return Err("ced: unknown weight precision"),
        };
        let n_mels = usize::from(r.u16()?);
        let patch_size = usize::from(r.u16()?);
        let patch_stride = usize::from(r.u16()?);
        let embed_dim = usize::from(r.u16()?);
        let num_layers = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let mlp_dim = usize::from(r.u16()?);
        let num_classes = usize::from(r.u16()?);
        let max_frames = usize::from(r.u16()?);
        let max_time_patches = usize::from(r.u16()?);
        let freq_patches = usize::from(r.u16()?);
        let q4_group_size = usize::from(r.u16()?);

        if n_mels == 0
            || patch_size == 0
            || patch_stride == 0
            || embed_dim == 0
            || num_layers == 0
            || num_heads == 0
            || !embed_dim.is_multiple_of(num_heads)
            || mlp_dim == 0
            || num_classes == 0
            || max_frames < patch_size
            || freq_patches == 0
            || max_time_patches == 0
            || n_mels / patch_stride != freq_patches
            || max_frames / patch_stride != max_time_patches
        {
            return Err("ced: invalid model dimensions");
        }

        let mut labels = Vec::with_capacity(num_classes);
        for _ in 0..num_classes {
            labels.push(r.string_u16()?);
        }
        r.align4()?;

        let bn_scale = r.vec_f32(n_mels)?;
        let bn_shift = r.vec_f32(n_mels)?;

        let patch_elems = embed_dim
            .checked_mul(patch_size)
            .and_then(|v| v.checked_mul(patch_size))
            .ok_or("ced: patch weight overflow")?;
        let patch_w = r.vec_f16_as_f32(patch_elems)?;
        let patch_b = r.vec_f32(embed_dim)?;

        let time_pos_embed = r.vec_f16_as_f32(
            max_time_patches
                .checked_mul(embed_dim)
                .ok_or("ced: time pos overflow")?,
        )?;
        let freq_pos_embed = r.vec_f16_as_f32(
            freq_patches
                .checked_mul(embed_dim)
                .ok_or("ced: freq pos overflow")?,
        )?;

        let mut blocks = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let norm1_w = r.vec_f32(embed_dim)?;
            let norm1_b = r.vec_f32(embed_dim)?;
            let q_w =
                QuantMatrix::from_reader(&mut r, precision, embed_dim, embed_dim, q4_group_size)?;
            let q_b = r.vec_f32(embed_dim)?;
            let k_w =
                QuantMatrix::from_reader(&mut r, precision, embed_dim, embed_dim, q4_group_size)?;
            let k_b = r.vec_f32(embed_dim)?;
            let v_w =
                QuantMatrix::from_reader(&mut r, precision, embed_dim, embed_dim, q4_group_size)?;
            let v_b = r.vec_f32(embed_dim)?;
            let proj_w =
                QuantMatrix::from_reader(&mut r, precision, embed_dim, embed_dim, q4_group_size)?;
            let proj_b = r.vec_f32(embed_dim)?;
            let norm2_w = r.vec_f32(embed_dim)?;
            let norm2_b = r.vec_f32(embed_dim)?;
            let fc1_w =
                QuantMatrix::from_reader(&mut r, precision, mlp_dim, embed_dim, q4_group_size)?;
            let fc1_b = r.vec_f32(mlp_dim)?;
            let fc2_w =
                QuantMatrix::from_reader(&mut r, precision, embed_dim, mlp_dim, q4_group_size)?;
            let fc2_b = r.vec_f32(embed_dim)?;
            blocks.push(VitBlock {
                norm1_w,
                norm1_b,
                q_w,
                q_b,
                k_w,
                k_b,
                v_w,
                v_b,
                proj_w,
                proj_b,
                norm2_w,
                norm2_b,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            });
        }

        let enc_norm_w = r.vec_f32(embed_dim)?;
        let enc_norm_b = r.vec_f32(embed_dim)?;

        let head_norm_w = r.vec_f32(embed_dim)?;
        let head_norm_b = r.vec_f32(embed_dim)?;
        let head_w = r.vec_f16_as_f32(
            num_classes
                .checked_mul(embed_dim)
                .ok_or("ced: head weight overflow")?,
        )?;
        let head_b = r.vec_f32(num_classes)?;

        if r.remaining() != 0 {
            return Err("ced: unexpected trailing bytes");
        }

        let mut mel_cfg = LogMel512Config::ced_64();
        mel_cfg.n_mels = n_mels;
        mel_cfg.use_log10 = true;
        mel_cfg.log_floor = MEL_DB_FLOOR;

        Ok(Self {
            precision,
            n_mels,
            patch_size,
            patch_stride,
            embed_dim,
            num_heads,
            mlp_dim,
            num_classes,
            max_frames,
            max_time_patches,
            freq_patches,
            q4_group_size,
            labels,
            mel_extractor: LogMel512::new(mel_cfg),
            bn_scale,
            bn_shift,
            patch_w,
            patch_b,
            time_pos_embed,
            freq_pos_embed,
            blocks,
            enc_norm_w,
            enc_norm_b,
            head_norm_w,
            head_norm_b,
            head_w,
            head_b,
        })
    }

    /// Returns the weight quantization precision of the loaded `.ced` checkpoint.
    #[must_use]
    pub const fn precision(&self) -> CedPrecision {
        self.precision
    }

    /// Expected mono audio sample rate (`16_000` Hz).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        CED_SAMPLE_RATE
    }

    /// Number of AudioSet classes (`527`).
    #[must_use]
    pub const fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Number of Mel spectrogram frequency bins (`64`).
    #[must_use]
    pub const fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Returns all embedded AudioSet class labels in class-ID order.
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Looks up the human-readable AudioSet label for `class_id`.
    #[must_use]
    pub fn label(&self, class_id: usize) -> Option<&str> {
        self.labels.get(class_id).map(String::as_str)
    }

    /// Extracts a `[64, n_frames]` channels-first dB Log-Mel spectrogram
    /// (`10 * log10(max(energy, 1e-10))`) from 16 kHz mono PCM.
    #[must_use]
    pub fn extract_mel(&self, pcm_16k: &[f32]) -> (Vec<f32>, usize) {
        if pcm_16k.is_empty() {
            return (Vec::new(), 0);
        }
        let (mut mel, n_frames) = if pcm_16k.iter().all(|s| s.is_finite()) {
            self.mel_extractor.extract(pcm_16k)
        } else {
            let clean: Vec<f32> = pcm_16k
                .iter()
                .map(|&s| if s.is_finite() { s } else { 0.0 })
                .collect();
            self.mel_extractor.extract(&clean)
        };
        if n_frames > 0 {
            scale_slice_f32(&mut mel, MEL_DB_SCALE);
        }
        (mel, n_frames)
    }

    /// Runs full AudioSet 527-class inference directly on 16 kHz mono PCM and returns all
    /// multi-label Sigmoid probabilities in `[0.0, 1.0]`.
    #[must_use]
    pub fn predict_probs(&self, pcm_16k: &[f32]) -> Vec<f32> {
        let (mel, n_frames) = self.extract_mel(pcm_16k);
        self.predict_probs_from_mel(&mel, n_frames)
    }

    /// Runs full AudioSet 527-class inference on a precomputed `[64, n_frames]` dB Log-Mel
    /// spectrogram (`10 * log10(max(energy, 1e-10))`, channels-first).
    #[must_use]
    pub fn predict_probs_from_mel(&self, mel_db: &[f32], n_frames: usize) -> Vec<f32> {
        if n_frames == 0 || mel_db.len() < self.n_mels * n_frames {
            return vec![0.0f32; self.num_classes];
        }

        // Apply folded init_bn over the 64 frequency bins: y = mel_db * bn_scale + bn_shift
        let mut bn_mel = vec![0.0f32; self.n_mels * n_frames];
        for m in 0..self.n_mels {
            let sc = self.bn_scale[m];
            let sh = self.bn_shift[m];
            let src = &mel_db[m * n_frames..(m + 1) * n_frames];
            let dst = &mut bn_mel[m * n_frames..(m + 1) * n_frames];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v.mul_add(sc, sh);
            }
        }

        let d = self.embed_dim;
        let mut pooled_sum = vec![0.0f32; d];
        let mut total_tokens = 0usize;
        let mut scratch = Vec::new();
        let mut xq_buf = QuantizedActivationsI8::default();

        if n_frames <= self.max_frames {
            if n_frames < self.patch_size {
                // Zero-pad short clip in post-BN space to one time patch (16 frames)
                let pad_frames = self.patch_size;
                let mut padded = vec![0.0f32; self.n_mels * pad_frames];
                for m in 0..self.n_mels {
                    padded[m * pad_frames..m * pad_frames + n_frames]
                        .copy_from_slice(&bn_mel[m * n_frames..(m + 1) * n_frames]);
                }
                total_tokens += self.encode_chunk_accumulate(
                    &padded,
                    pad_frames,
                    &mut pooled_sum,
                    &mut scratch,
                    &mut xq_buf,
                );
            } else {
                total_tokens += self.encode_chunk_accumulate(
                    &bn_mel,
                    n_frames,
                    &mut pooled_sum,
                    &mut scratch,
                    &mut xq_buf,
                );
            }
        } else {
            // Split long audio into max_frames (1012) chunks, zero-padding the trailing chunk
            // in post-BN space (matches CedModel pad_last = true).
            let chunk_w = self.max_frames;
            let mut chunk_buf = vec![0.0f32; self.n_mels * chunk_w];
            let mut start = 0usize;
            while start < n_frames {
                let len = (n_frames - start).min(chunk_w);
                if len < chunk_w {
                    chunk_buf.fill(0.0);
                }
                for m in 0..self.n_mels {
                    let src_off = m * n_frames + start;
                    let dst_off = m * chunk_w;
                    chunk_buf[dst_off..dst_off + len]
                        .copy_from_slice(&bn_mel[src_off..src_off + len]);
                }
                total_tokens += self.encode_chunk_accumulate(
                    &chunk_buf,
                    chunk_w,
                    &mut pooled_sum,
                    &mut scratch,
                    &mut xq_buf,
                );
                start += chunk_w;
            }
        }

        if total_tokens == 0 {
            return vec![0.0f32; self.num_classes];
        }

        let inv_tokens = 1.0 / (total_tokens as f32);
        scale_slice_f32(&mut pooled_sum, inv_tokens);

        // Classifier head: LayerNorm(eps=1e-5) -> Linear(192 -> 527) -> Sigmoid
        layer_norm_inplace(
            &mut pooled_sum,
            &self.head_norm_w,
            &self.head_norm_b,
            HEAD_LN_EPS,
        );
        let mut probs = vec![0.0f32; self.num_classes];
        linear_vec(
            &pooled_sum,
            d,
            &self.head_w,
            self.num_classes,
            &self.head_b,
            &mut probs,
        );
        sigmoid_inplace(&mut probs);
        probs
    }

    fn encode_chunk_accumulate(
        &self,
        bn_mel: &[f32],
        chunk_frames: usize,
        pooled_sum: &mut [f32],
        scratch: &mut Vec<f32>,
        xq_buf: &mut QuantizedActivationsI8,
    ) -> usize {
        let p = Conv2dParams {
            in_channels: 1,
            out_channels: self.embed_dim,
            in_h: self.n_mels,
            in_w: chunk_frames,
            kernel_h: self.patch_size,
            kernel_w: self.patch_size,
            stride_h: self.patch_stride,
            stride_w: self.patch_stride,
            pad_h: 0,
            pad_w: 0,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let (f_patches, t_patches) = p.out_hw();
        if f_patches == 0
            || t_patches == 0
            || f_patches != self.freq_patches
            || t_patches > self.max_time_patches
        {
            return 0;
        }

        let d = self.embed_dim;
        let n_tokens = f_patches * t_patches;
        let mut conv_out = vec![0.0f32; d * n_tokens];
        conv2d_f32(
            bn_mel,
            &self.patch_w,
            Some(&self.patch_b),
            p,
            &mut conv_out,
            scratch,
        );

        // Rearrange [D, F_p, T_p] -> [(F_p * T_p), D] and add 2D factorized pos embeddings
        let mut h = vec![0.0f32; n_tokens * d];
        for f in 0..f_patches {
            let fpe = &self.freq_pos_embed[f * d..(f + 1) * d];
            for t in 0..t_patches {
                let tok = f * t_patches + t;
                let tpe = &self.time_pos_embed[t * d..(t + 1) * d];
                let dst = &mut h[tok * d..(tok + 1) * d];
                for c in 0..d {
                    dst[c] = conv_out[c * n_tokens + tok] + fpe[c] + tpe[c];
                }
            }
        }
        drop(conv_out);

        let heads = self.num_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut norm_buf = vec![0.0f32; n_tokens * d];
        let mut q = vec![0.0f32; n_tokens * d];
        let mut k = vec![0.0f32; n_tokens * d];
        let mut v = vec![0.0f32; n_tokens * d];
        let mut ctx = vec![0.0f32; n_tokens * d];
        let mut mid = vec![0.0f32; n_tokens * self.mlp_dim];
        let mut scores = Vec::with_capacity(n_tokens);

        for block in &self.blocks {
            // Pre-LN Attention
            norm_buf.copy_from_slice(&h);
            for tok in 0..n_tokens {
                layer_norm_inplace(
                    &mut norm_buf[tok * d..(tok + 1) * d],
                    &block.norm1_w,
                    &block.norm1_b,
                    ENCODER_LN_EPS,
                );
            }

            prepare_q4_activations_i8(&norm_buf, d, n_tokens, d, self.q4_group_size, xq_buf);
            block.q_w.linear_batch_prequant(
                &norm_buf,
                xq_buf,
                n_tokens,
                Some(&block.q_b),
                &mut q,
                scratch,
            );
            block.k_w.linear_batch_prequant(
                &norm_buf,
                xq_buf,
                n_tokens,
                Some(&block.k_b),
                &mut k,
                scratch,
            );
            block.v_w.linear_batch_prequant(
                &norm_buf,
                xq_buf,
                n_tokens,
                Some(&block.v_b),
                &mut v,
                scratch,
            );

            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                None,
                MhaSdpaParams {
                    q_len: n_tokens,
                    kv_len: n_tokens,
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

            // Output projection accumulated directly into residual stream h
            block
                .proj_w
                .linear_batch(&ctx, n_tokens, Some(&block.proj_b), &mut h, true, scratch);

            // Pre-LN MLP (fc1 -> exact GELU -> fc2 + residual)
            norm_buf.copy_from_slice(&h);
            for tok in 0..n_tokens {
                layer_norm_inplace(
                    &mut norm_buf[tok * d..(tok + 1) * d],
                    &block.norm2_w,
                    &block.norm2_b,
                    ENCODER_LN_EPS,
                );
            }
            block.fc1_w.linear_batch(
                &norm_buf,
                n_tokens,
                Some(&block.fc1_b),
                &mut mid,
                false,
                scratch,
            );
            gelu_exact_inplace(&mut mid);
            block
                .fc2_w
                .linear_batch(&mid, n_tokens, Some(&block.fc2_b), &mut h, true, scratch);
        }

        // Final encoder LayerNorm (eps=1e-6) + accumulate for mean pooling
        for tok in 0..n_tokens {
            let row = &mut h[tok * d..(tok + 1) * d];
            layer_norm_inplace(row, &self.enc_norm_w, &self.enc_norm_b, ENCODER_LN_EPS);
            for (acc, &val) in pooled_sum.iter_mut().zip(row.iter()) {
                *acc += val;
            }
        }
        n_tokens
    }

    /// Classifies 16 kHz mono PCM and returns the top-`top_k` AudioSet events sorted by
    /// descending probability.
    #[must_use]
    pub fn classify_pcm(&self, pcm_16k: &[f32], top_k: usize) -> Vec<CedPrediction> {
        if top_k == 0 || pcm_16k.is_empty() {
            return Vec::new();
        }
        let probs = self.predict_probs(pcm_16k);
        self.rank_top_k(&probs, top_k)
    }

    /// Ranks the top-`top_k` predictions from a `num_classes`-length probability slice.
    #[must_use]
    pub fn rank_top_k(&self, probs: &[f32], top_k: usize) -> Vec<CedPrediction> {
        let k = top_k.min(probs.len()).min(self.labels.len());
        if k == 0 {
            return Vec::new();
        }
        let mut indices: Vec<usize> = (0..probs.len().min(self.labels.len())).collect();
        indices.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
        indices
            .into_iter()
            .take(k)
            .map(|id| CedPrediction {
                id,
                label: self.labels[id].clone(),
                score: probs[id],
            })
            .collect()
    }

    /// Classifies 16 kHz mono PCM and serializes the top-`top_k` AudioSet predictions as a JSON
    /// array of `{"id":number,"label":string,"score":number}` objects.
    #[must_use]
    pub fn classify_pcm_json(&self, pcm_16k: &[f32], top_k: usize) -> String {
        let preds = self.classify_pcm(pcm_16k, top_k);
        predictions_to_json(&preds)
    }
}

/// Serializes a slice of [`CedPrediction`] items into a compact JSON array.
#[must_use]
pub fn predictions_to_json(preds: &[CedPrediction]) -> String {
    let mut out = String::with_capacity(preds.len().saturating_mul(48) + 2);
    out.push('[');
    for (idx, p) in preds.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let score = if p.score.is_finite() { p.score } else { 0.0 };
        let _ = write!(out, "{{\"id\":{},\"label\":\"", p.id);
        push_json_escaped(&mut out, &p.label);
        let _ = write!(out, "\",\"score\":{score:.6}}}");
    }
    out.push(']');
    out
}

fn push_json_escaped(dst: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => dst.push_str("\\\""),
            '\\' => dst.push_str("\\\\"),
            '\n' => dst.push_str("\\n"),
            '\r' => dst.push_str("\\r"),
            '\t' => dst.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(dst, "\\u{:04x}", c as u32);
            }
            c => dst.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_or_truncated_headers() {
        assert!(CedTinyEngine::from_bytes(b"NOPE").is_err());
        assert!(CedTinyEngine::from_bytes(b"CED1\x02\x00\x03\x00").is_err());
        assert!(CedTinyEngine::from_bytes(b"CED1\x01\x00\x99\x00").is_err());

        let mut truncated = Vec::new();
        truncated.extend_from_slice(CED_MAGIC);
        for v in [1u16, 3, 64, 16, 16, 192, 12, 3, 768, 527, 1012, 63, 4, 64] {
            truncated.extend_from_slice(&v.to_le_bytes());
        }
        assert!(CedTinyEngine::from_bytes(&truncated).is_err());
    }

    #[test]
    fn formats_predictions_as_valid_json() {
        let json = predictions_to_json(&[
            CedPrediction {
                id: 0,
                label: "Speech".to_owned(),
                score: 0.875,
            },
            CedPrediction {
                id: 42,
                label: "Bell \"ding\"\\ring".to_owned(),
                score: 0.125,
            },
        ]);
        assert_eq!(
            json,
            "[{\"id\":0,\"label\":\"Speech\",\"score\":0.875000},{\"id\":42,\"label\":\"Bell \\\"ding\\\"\\\\ring\",\"score\":0.125000}]"
        );
    }

    #[test]
    fn classifies_sine_and_speech_when_checkpoint_present() {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/ced_tiny_q4.ced");
        let Ok(bytes) = std::fs::read(&model_path) else {
            return;
        };
        let Ok(engine) = CedTinyEngine::from_bytes(&bytes) else {
            panic!("failed to load ced_tiny_q4.ced");
        };
        assert_eq!(engine.sample_rate(), 16_000);
        assert_eq!(engine.num_classes(), 527);
        assert_eq!(engine.label(0), Some("Speech"));
        assert_eq!(engine.label(501), Some("Sine wave"));

        // 2 seconds of 440 Hz sine wave
        let sine: Vec<f32> = (0..32_000)
            .map(|i| 0.3 * (2.0 * core::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let top_sine = engine.classify_pcm(&sine, 5);
        assert_eq!(top_sine.len(), 5);
        assert_eq!(top_sine[0].label, "Sine wave");
        assert!(top_sine[0].score > 0.75, "score={}", top_sine[0].score);

        // Real speech sample if present
        let wav_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/samples/en_demo.wav");
        if let Ok(raw) = std::fs::read(&wav_path)
            && raw.len() > 44
        {
            let pcm: Vec<f32> = raw[44..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from(i16::from_le_bytes(c)) / 32_768.0)
                .collect();
            let top_speech = engine.classify_pcm(&pcm, 5);
            assert_eq!(top_speech.len(), 5);
            let has_speech = top_speech
                .iter()
                .take(2)
                .any(|p| p.label == "Speech" || p.label == "Speech synthesizer");
            assert!(has_speech, "unexpected speech top5: {top_speech:?}");
        }
    }
}
