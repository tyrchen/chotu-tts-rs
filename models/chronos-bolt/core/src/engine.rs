//! Pure-Rust `#![forbid(unsafe_code)]` T5 Encoder-Decoder time-series forecasting engine
//! (`amazon/chronos-bolt-tiny`, ~8.65M params) built directly on `tensa-cpu-kernels`
//! (`rms_norm_inplace`, `fill_t5_rel_pos_bias_f32`, `sdpa_mha_strided_f32`,
//! `prepare_q4_activations_i8`, `linear_q4_group_batch_prequant`, `relu_inplace`,
//! `add_slice_f32`, `linear_vec`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{MhaSdpaParams, fill_t5_rel_pos_bias_f32, sdpa_mha_strided_f32};
use tensa_zoo_rt::norm::{rms_norm_inplace, rms_norm_into};
use tensa_zoo_rt::quant::{
    QuantizedActivationsI8, linear_q4_group_batch, linear_q4_group_batch_prequant,
    linear_q4_group_vec, prepare_q4_activations_i8,
};
use tensa_zoo_rt::simd::{add_slice_f32, linear_batch, linear_vec, relu_inplace};

const MAGIC: &[u8; 4] = b"CBLT";
const FORMAT_VERSION: u16 = 1;
const Q4_GROUP_SIZE: usize = 64;
const INSTANCE_NORM_EPS: f32 = 1e-5;
const MASK_NEG_INF: f32 = -1e9;

#[derive(Debug, Clone)]
struct Q4Matrix {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    packed: Vec<u8>,
}

impl Q4Matrix {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        if cols == 0 || !cols.is_multiple_of(2) {
            return Err("cbolt: q4 cols must be positive even");
        }
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let scale_len = rows
            .checked_mul(groups_per_row)
            .ok_or("cbolt: q4 scale size overflow")?;
        let scales = r.vec_f16_as_f32(scale_len)?;
        let packed_len = rows
            .checked_mul(cols / 2)
            .ok_or("cbolt: q4 packed size overflow")?;
        let packed = r.take(packed_len)?.to_vec();
        Ok(Self {
            rows,
            cols,
            scales,
            packed,
        })
    }

    fn linear_vec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        linear_q4_group_vec(
            x,
            self.cols,
            &self.packed,
            &self.scales,
            Q4_GROUP_SIZE,
            self.rows,
            bias,
            out,
        );
    }

    fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        linear_q4_group_batch(
            x,
            self.cols,
            seq_len,
            self.cols,
            &self.packed,
            &self.scales,
            Q4_GROUP_SIZE,
            self.rows,
            bias,
            out,
            false,
            scratch,
        );
    }

    fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        linear_q4_group_batch_prequant(
            x,
            self.cols,
            xq,
            &self.packed,
            &self.scales,
            self.rows,
            bias,
            out,
            false,
            scratch,
        );
    }
}

#[derive(Debug, Clone)]
enum OutputWeight {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Q4(Q4Matrix),
}

impl OutputWeight {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        is_q4: bool,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        if is_q4 {
            Ok(Self::Q4(Q4Matrix::from_reader(r, rows, cols)?))
        } else {
            let n = rows.checked_mul(cols).ok_or("cbolt: f16 matrix overflow")?;
            let data = r.vec_f16_as_f32(n)?;
            Ok(Self::F32 { rows, cols, data })
        }
    }

    fn linear_vec(&self, x: &[f32], bias: &[f32], out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                linear_vec(x, *cols, data, *rows, bias, out);
            }
            Self::Q4(q4) => {
                q4.linear_vec(x, Some(bias), out);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct EncoderBlock {
    self_attn_ln: Vec<f32>,
    q: Q4Matrix,
    k: Q4Matrix,
    v: Q4Matrix,
    o: Q4Matrix,
    ff_ln: Vec<f32>,
    wi: Q4Matrix,
    wo: Q4Matrix,
}

#[derive(Debug, Clone)]
struct DecoderBlock {
    self_attn_ln: Vec<f32>,
    self_q: Q4Matrix,
    self_k: Q4Matrix,
    self_v: Q4Matrix,
    self_o: Q4Matrix,
    cross_attn_ln: Vec<f32>,
    cross_q: Q4Matrix,
    cross_k: Q4Matrix,
    cross_v: Q4Matrix,
    cross_o: Q4Matrix,
    ff_ln: Vec<f32>,
    wi: Q4Matrix,
    wo: Q4Matrix,
}

/// Pure-Rust `amazon/chronos-bolt-tiny` zero-shot probabilistic time-series forecasting engine.
#[derive(Debug, Clone)]
pub struct ChronosBoltEngine {
    d_model: usize,
    d_ff: usize,
    d_kv: usize,
    num_heads: usize,
    patch_size: usize,
    patch_stride: usize,
    context_length: usize,
    prediction_length: usize,
    num_quantiles: usize,
    rel_num_buckets: usize,
    rel_max_distance: usize,
    use_reg_token: bool,
    ln_eps: f32,
    quantiles: Vec<f32>,
    shared_weight: Vec<f32>,
    // Input patch embedding ResidualBlock
    in_hidden_w: Vec<f32>,
    in_hidden_b: Vec<f32>,
    in_output_w: Q4Matrix,
    in_output_b: Vec<f32>,
    in_residual_w: Vec<f32>,
    in_residual_b: Vec<f32>,
    // Encoder
    enc_rel_bias: Vec<f32>,
    enc_blocks: Vec<EncoderBlock>,
    enc_final_ln: Vec<f32>,
    // Decoder
    dec_rel_bias: Vec<f32>,
    dec_blocks: Vec<DecoderBlock>,
    dec_final_ln: Vec<f32>,
    // Output patch embedding ResidualBlock
    out_hidden_w: OutputWeight,
    out_hidden_b: Vec<f32>,
    out_output_w: OutputWeight,
    out_output_b: Vec<f32>,
    out_residual_w: OutputWeight,
    out_residual_b: Vec<f32>,
}

impl ChronosBoltEngine {
    /// Parses a `CBLT` v1 `.cbolt` binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("cbolt: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("cbolt: unsupported format version");
        }
        let quant_flags = r.u16()?;
        if (quant_flags & 1) == 0 {
            return Err("cbolt: unsupported quantization mode");
        }
        let out_head_q4 = (quant_flags & 2) != 0;

        let d_model = usize::from(r.u16()?);
        let d_ff = usize::from(r.u16()?);
        let d_kv = usize::from(r.u16()?);
        let num_heads = usize::from(r.u16()?);
        let num_enc_layers = usize::from(r.u16()?);
        let num_dec_layers = usize::from(r.u16()?);
        let patch_size = usize::from(r.u16()?);
        let patch_stride = usize::from(r.u16()?);
        let context_length = usize::from(r.u16()?);
        let prediction_length = usize::from(r.u16()?);
        let num_quantiles = usize::from(r.u16()?);
        let rel_num_buckets = usize::from(r.u16()?);
        let rel_max_distance = usize::from(r.u16()?);
        let model_flags = r.u16()?;
        let ln_eps = r.f32()?;

        let use_reg_token = (model_flags & 1) != 0;
        let is_gated_act = (model_flags & 2) != 0;
        if is_gated_act {
            return Err("cbolt: gated FFN activation is not supported in v1");
        }

        if d_model == 0
            || d_ff == 0
            || d_kv == 0
            || num_heads == 0
            || num_heads * d_kv != d_model
            || patch_size == 0
            || patch_stride == 0
            || context_length == 0
            || prediction_length == 0
            || num_quantiles == 0
            || rel_num_buckets == 0
        {
            return Err("cbolt: invalid model dimensions");
        }

        let quantiles = r.vec_f32(num_quantiles)?;
        let vocab_size = if use_reg_token { 2 } else { 1 };
        let shared_weight = r.vec_f32(vocab_size * d_model)?;

        let patch_in_dim = patch_size * 2;
        let in_hidden_w = r.vec_f16_as_f32(d_ff * patch_in_dim)?;
        let in_hidden_b = r.vec_f32(d_ff)?;
        let in_output_w = Q4Matrix::from_reader(&mut r, d_model, d_ff)?;
        let in_output_b = r.vec_f32(d_model)?;
        let in_residual_w = r.vec_f16_as_f32(d_model * patch_in_dim)?;
        let in_residual_b = r.vec_f32(d_model)?;

        let enc_rel_bias = r.vec_f32(rel_num_buckets * num_heads)?;
        let mut enc_blocks = Vec::with_capacity(num_enc_layers);
        for _ in 0..num_enc_layers {
            let self_attn_ln = r.vec_f32(d_model)?;
            let q = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let k = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let v = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let o = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let ff_ln = r.vec_f32(d_model)?;
            let wi = Q4Matrix::from_reader(&mut r, d_ff, d_model)?;
            let wo = Q4Matrix::from_reader(&mut r, d_model, d_ff)?;
            enc_blocks.push(EncoderBlock {
                self_attn_ln,
                q,
                k,
                v,
                o,
                ff_ln,
                wi,
                wo,
            });
        }
        let enc_final_ln = r.vec_f32(d_model)?;

        let dec_rel_bias = r.vec_f32(rel_num_buckets * num_heads)?;
        let mut dec_blocks = Vec::with_capacity(num_dec_layers);
        for _ in 0..num_dec_layers {
            let self_attn_ln = r.vec_f32(d_model)?;
            let self_q = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let self_k = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let self_v = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let self_o = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let cross_attn_ln = r.vec_f32(d_model)?;
            let cross_q = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let cross_k = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let cross_v = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let cross_o = Q4Matrix::from_reader(&mut r, d_model, d_model)?;
            let ff_ln = r.vec_f32(d_model)?;
            let wi = Q4Matrix::from_reader(&mut r, d_ff, d_model)?;
            let wo = Q4Matrix::from_reader(&mut r, d_model, d_ff)?;
            dec_blocks.push(DecoderBlock {
                self_attn_ln,
                self_q,
                self_k,
                self_v,
                self_o,
                cross_attn_ln,
                cross_q,
                cross_k,
                cross_v,
                cross_o,
                ff_ln,
                wi,
                wo,
            });
        }
        let dec_final_ln = r.vec_f32(d_model)?;

        let out_dim = num_quantiles
            .checked_mul(prediction_length)
            .ok_or("cbolt: output dim overflow")?;
        let out_hidden_w = OutputWeight::from_reader(&mut r, out_head_q4, d_ff, d_model)?;
        let out_hidden_b = r.vec_f32(d_ff)?;
        let out_output_w = OutputWeight::from_reader(&mut r, out_head_q4, out_dim, d_ff)?;
        let out_output_b = r.vec_f32(out_dim)?;
        let out_residual_w = OutputWeight::from_reader(&mut r, out_head_q4, out_dim, d_model)?;
        let out_residual_b = r.vec_f32(out_dim)?;

        Ok(Self {
            d_model,
            d_ff,
            d_kv,
            num_heads,
            patch_size,
            patch_stride,
            context_length,
            prediction_length,
            num_quantiles,
            rel_num_buckets,
            rel_max_distance,
            use_reg_token,
            ln_eps,
            quantiles,
            shared_weight,
            in_hidden_w,
            in_hidden_b,
            in_output_w,
            in_output_b,
            in_residual_w,
            in_residual_b,
            enc_rel_bias,
            enc_blocks,
            enc_final_ln,
            dec_rel_bias,
            dec_blocks,
            dec_final_ln,
            out_hidden_w,
            out_hidden_b,
            out_output_w,
            out_output_b,
            out_residual_w,
            out_residual_b,
        })
    }

    /// Forecast horizon length (`64`).
    #[must_use]
    pub const fn prediction_length(&self) -> usize {
        self.prediction_length
    }

    /// Number of predicted quantiles (`9`).
    #[must_use]
    pub const fn num_quantiles(&self) -> usize {
        self.num_quantiles
    }

    /// Maximum supported input context length (`2048`).
    #[must_use]
    pub const fn context_length(&self) -> usize {
        self.context_length
    }

    /// Predicted quantile levels (e.g. `[0.1, 0.2, ..., 0.9]`).
    #[must_use]
    pub fn quantiles(&self) -> &[f32] {
        &self.quantiles
    }

    /// Runs zero-shot probabilistic forecasting for the next `prediction_length` steps.
    ///
    /// Returns a flat `Vec<f32>` of length `num_quantiles * prediction_length` (`9 * 64 = 576`),
    /// stored in row-major `[quantile_idx * prediction_length + step]` order.
    /// Non-finite (`NaN`/`Inf`) entries in `series` are treated as missing observations.
    #[must_use]
    pub fn forecast(&self, series: &[f32]) -> Vec<f32> {
        let out_dim = self.num_quantiles * self.prediction_length;
        if series.is_empty() {
            return vec![0.0f32; out_dim];
        }

        // 1. Truncate to context_length and compute InstanceNorm (loc, scale)
        let ctx = if series.len() > self.context_length {
            &series[series.len() - self.context_length..]
        } else {
            series
        };
        let (loc, scale) = instance_norm_stats(ctx);
        let inv_scale = 1.0 / scale;

        // 2. Left-pad with NaN to a multiple of patch_size and patchify [values, mask]
        let rem = ctx.len() % self.patch_size;
        let pad = if rem == 0 { 0 } else { self.patch_size - rem };
        let padded_len = ctx.len() + pad;
        let num_patches = (padded_len - self.patch_size) / self.patch_stride + 1;
        let patch_in_dim = self.patch_size * 2;

        let mut patched = vec![0.0f32; num_patches * patch_in_dim];
        let mut attn_mask = Vec::with_capacity(num_patches + usize::from(self.use_reg_token));
        let mut has_masked_patch = false;

        for p in 0..num_patches {
            let base = p * self.patch_stride;
            let row = &mut patched[p * patch_in_dim..(p + 1) * patch_in_dim];
            let mut any_valid = false;
            for j in 0..self.patch_size {
                let idx = base + j;
                if idx >= pad {
                    let v = ctx[idx - pad];
                    if v.is_finite() {
                        row[j] = (v - loc) * inv_scale;
                        row[self.patch_size + j] = 1.0;
                        any_valid = true;
                    }
                }
            }
            attn_mask.push(any_valid);
            if !any_valid {
                has_masked_patch = true;
            }
        }

        // 3. input_patch_embedding ResidualBlock -> [enc_len, d_model]
        let d = self.d_model;
        let d_ff = self.d_ff;
        let enc_len = num_patches + usize::from(self.use_reg_token);

        let mut hid_in = vec![0.0f32; num_patches * d_ff];
        linear_batch(
            &patched,
            patch_in_dim,
            num_patches,
            patch_in_dim,
            &self.in_hidden_w,
            d_ff,
            &self.in_hidden_b,
            &mut hid_in,
            false,
        );
        relu_inplace(&mut hid_in);

        let mut h = vec![0.0f32; enc_len * d];
        let mut q_scratch = Vec::new();
        self.in_output_w.linear_batch(
            &hid_in,
            num_patches,
            Some(&self.in_output_b),
            &mut h[..num_patches * d],
            &mut q_scratch,
        );
        linear_batch(
            &patched,
            patch_in_dim,
            num_patches,
            patch_in_dim,
            &self.in_residual_w,
            d,
            &self.in_residual_b,
            &mut h[..num_patches * d],
            true,
        );

        if self.use_reg_token {
            h[num_patches * d..enc_len * d].copy_from_slice(&self.shared_weight[d..2 * d]);
            attn_mask.push(true);
        }

        // 4. T5 Encoder relative position bias [num_heads, enc_len, enc_len]
        let mut enc_bias = vec![0.0f32; self.num_heads * enc_len * enc_len];
        fill_t5_rel_pos_bias_f32(
            &self.enc_rel_bias,
            self.rel_num_buckets,
            self.num_heads,
            enc_len,
            enc_len,
            true,
            self.rel_max_distance,
            &mut enc_bias,
        );
        if has_masked_patch {
            let plane = enc_len * enc_len;
            for head in 0..self.num_heads {
                let h_off = head * plane;
                for qi in 0..enc_len {
                    let row_off = h_off + qi * enc_len;
                    for (ki, &valid) in attn_mask.iter().enumerate() {
                        if !valid {
                            enc_bias[row_off + ki] += MASK_NEG_INF;
                        }
                    }
                }
            }
        }

        // Reusable encoder workspaces
        let mut normed = vec![0.0f32; enc_len * d];
        let mut q = vec![0.0f32; enc_len * d];
        let mut k = vec![0.0f32; enc_len * d];
        let mut v = vec![0.0f32; enc_len * d];
        let mut attn_out = vec![0.0f32; enc_len * d];
        let mut proj = vec![0.0f32; enc_len * d];
        let mut ff_mid = vec![0.0f32; enc_len * d_ff];
        let mut attn_scratch = Vec::new();
        let mut xq_buf = QuantizedActivationsI8::default();

        // 5. 4-layer T5 Encoder (note: T5 attention uses scale = 1.0, no 1/sqrt(d_kv))
        for block in &self.enc_blocks {
            for t in 0..enc_len {
                rms_norm_into(
                    &h[t * d..(t + 1) * d],
                    &mut normed[t * d..(t + 1) * d],
                    Some(&block.self_attn_ln),
                    self.ln_eps,
                );
            }
            prepare_q4_activations_i8(&normed, d, enc_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            block
                .q
                .linear_batch_prequant(&normed, &xq_buf, None, &mut q, &mut q_scratch);
            block
                .k
                .linear_batch_prequant(&normed, &xq_buf, None, &mut k, &mut q_scratch);
            block
                .v
                .linear_batch_prequant(&normed, &xq_buf, None, &mut v, &mut q_scratch);

            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                Some(&enc_bias),
                MhaSdpaParams {
                    q_len: enc_len,
                    kv_len: enc_len,
                    num_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim: self.d_kv,
                    scale: 1.0,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut attn_out,
                &mut attn_scratch,
            );

            block
                .o
                .linear_batch(&attn_out, enc_len, None, &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);

            for t in 0..enc_len {
                rms_norm_into(
                    &h[t * d..(t + 1) * d],
                    &mut normed[t * d..(t + 1) * d],
                    Some(&block.ff_ln),
                    self.ln_eps,
                );
            }
            block
                .wi
                .linear_batch(&normed, enc_len, None, &mut ff_mid, &mut q_scratch);
            relu_inplace(&mut ff_mid);
            block
                .wo
                .linear_batch(&ff_mid, enc_len, None, &mut proj, &mut q_scratch);
            add_slice_f32(&mut h, &proj);
        }

        for t in 0..enc_len {
            rms_norm_inplace(
                &mut h[t * d..(t + 1) * d],
                Some(&self.enc_final_ln),
                self.ln_eps,
            );
        }

        // 6. 4-layer T5 Decoder (single decoder start token: id = 0)
        let mut dec_h = self.shared_weight[..d].to_vec();
        let mut dec_norm = vec![0.0f32; d];
        let mut dec_q = vec![0.0f32; d];
        let mut dec_k = vec![0.0f32; d];
        let mut dec_v = vec![0.0f32; d];
        let mut dec_ctx = vec![0.0f32; d];
        let mut dec_proj = vec![0.0f32; d];
        let mut dec_ff = vec![0.0f32; d_ff];

        let mut dec_self_bias = vec![0.0f32; self.num_heads];
        fill_t5_rel_pos_bias_f32(
            &self.dec_rel_bias,
            self.rel_num_buckets,
            self.num_heads,
            1,
            1,
            false,
            self.rel_max_distance,
            &mut dec_self_bias,
        );

        let cross_bias: Option<Vec<f32>> = if has_masked_patch {
            Some(
                attn_mask
                    .iter()
                    .map(|&valid| if valid { 0.0 } else { MASK_NEG_INF })
                    .collect(),
            )
        } else {
            None
        };

        // Pre-quantize encoder hidden states once and reuse across all decoder cross-attn K/V layers.
        prepare_q4_activations_i8(&h, d, enc_len, d, Q4_GROUP_SIZE, &mut xq_buf);

        for block in &self.dec_blocks {
            // Self-Attention (q_len = 1, kv_len = 1)
            rms_norm_into(
                &dec_h,
                &mut dec_norm,
                Some(&block.self_attn_ln),
                self.ln_eps,
            );
            block.self_q.linear_vec(&dec_norm, None, &mut dec_q);
            block.self_k.linear_vec(&dec_norm, None, &mut dec_k);
            block.self_v.linear_vec(&dec_norm, None, &mut dec_v);
            sdpa_mha_strided_f32(
                &dec_q,
                &dec_k,
                &dec_v,
                Some(&dec_self_bias),
                MhaSdpaParams {
                    q_len: 1,
                    kv_len: 1,
                    num_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim: self.d_kv,
                    scale: 1.0,
                    causal: true,
                    query_pos_offset: 0,
                },
                &mut dec_ctx,
                &mut attn_scratch,
            );
            block.self_o.linear_vec(&dec_ctx, None, &mut dec_proj);
            add_slice_f32(&mut dec_h, &dec_proj);

            // Cross-Attention (q_len = 1, kv_len = enc_len)
            rms_norm_into(
                &dec_h,
                &mut dec_norm,
                Some(&block.cross_attn_ln),
                self.ln_eps,
            );
            block.cross_q.linear_vec(&dec_norm, None, &mut dec_q);
            block
                .cross_k
                .linear_batch_prequant(&h, &xq_buf, None, &mut k, &mut q_scratch);
            block
                .cross_v
                .linear_batch_prequant(&h, &xq_buf, None, &mut v, &mut q_scratch);
            sdpa_mha_strided_f32(
                &dec_q,
                &k,
                &v,
                cross_bias.as_deref(),
                MhaSdpaParams {
                    q_len: 1,
                    kv_len: enc_len,
                    num_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim: self.d_kv,
                    scale: 1.0,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut dec_ctx,
                &mut attn_scratch,
            );
            block.cross_o.linear_vec(&dec_ctx, None, &mut dec_proj);
            add_slice_f32(&mut dec_h, &dec_proj);

            // FFN (q_len = 1)
            rms_norm_into(&dec_h, &mut dec_norm, Some(&block.ff_ln), self.ln_eps);
            block.wi.linear_vec(&dec_norm, None, &mut dec_ff);
            relu_inplace(&mut dec_ff);
            block.wo.linear_vec(&dec_ff, None, &mut dec_proj);
            add_slice_f32(&mut dec_h, &dec_proj);
        }

        rms_norm_inplace(&mut dec_h, Some(&self.dec_final_ln), self.ln_eps);

        // 7. output_patch_embedding ResidualBlock -> [num_quantiles * prediction_length]
        self.out_hidden_w
            .linear_vec(&dec_h, &self.out_hidden_b, &mut dec_ff);
        relu_inplace(&mut dec_ff);

        let mut preds = vec![0.0f32; out_dim];
        let mut res = vec![0.0f32; out_dim];
        self.out_output_w
            .linear_vec(&dec_ff, &self.out_output_b, &mut preds);
        self.out_residual_w
            .linear_vec(&dec_h, &self.out_residual_b, &mut res);
        add_slice_f32(&mut preds, &res);

        // 8. InstanceNorm inverse + enforce non-crossing quantile monotonicity per step
        for p in &mut preds {
            *p = p.mul_add(scale, loc);
        }
        enforce_quantile_monotonicity(&mut preds, self.num_quantiles, self.prediction_length);
        preds
    }
}

fn instance_norm_stats(series: &[f32]) -> (f32, f32) {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for &v in series {
        if v.is_finite() {
            sum += f64::from(v);
            count += 1;
        }
    }
    if count == 0 {
        return (0.0, 1.0);
    }
    let loc = sum / (count as f64);
    let mut var_sum = 0.0f64;
    for &v in series {
        if v.is_finite() {
            let diff = f64::from(v) - loc;
            var_sum += diff * diff;
        }
    }
    let scale = (var_sum / (count as f64)).sqrt() as f32;
    let safe_scale = if scale == 0.0 || !scale.is_finite() {
        INSTANCE_NORM_EPS
    } else {
        scale
    };
    (loc as f32, safe_scale)
}

fn enforce_quantile_monotonicity(preds: &mut [f32], num_quantiles: usize, pred_len: usize) {
    if num_quantiles <= 1 {
        return;
    }
    let mut col = vec![0.0f32; num_quantiles];
    for step in 0..pred_len {
        for (q, slot) in col.iter_mut().enumerate() {
            *slot = preds[q * pred_len + step];
        }
        col.sort_by(f32::total_cmp);
        for (q, &val) in col.iter().enumerate() {
            preds[q * pred_len + step] = val;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_magic_and_truncated_header() {
        assert!(ChronosBoltEngine::from_bytes(b"NOPE").is_err());
        assert!(ChronosBoltEngine::from_bytes(b"CBLT").is_err());
    }

    #[test]
    fn instance_norm_handles_nans_and_constant_series() {
        let (loc, scale) = instance_norm_stats(&[10.0, f32::NAN, 20.0, 30.0]);
        assert!((loc - 20.0).abs() < 1e-5);
        assert!((scale - (200.0f32 / 3.0).sqrt()).abs() < 1e-4);

        let (c_loc, c_scale) = instance_norm_stats(&[5.0, 5.0, 5.0]);
        assert!((c_loc - 5.0).abs() < 1e-6);
        assert!((c_scale - INSTANCE_NORM_EPS).abs() < 1e-9);

        let (n_loc, n_scale) = instance_norm_stats(&[f32::NAN, f32::INFINITY]);
        assert!((n_loc - 0.0).abs() < 1e-6);
        assert!((n_scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn real_checkpoint_forecasts_sine_plus_trend() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../studio/public/models/chronos_bolt_tiny_q4.cbolt"
        );
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let Ok(engine) = ChronosBoltEngine::from_bytes(&bytes) else {
            panic!("failed to parse chronos_bolt_tiny_q4.cbolt");
        };
        assert_eq!(engine.prediction_length(), 64);
        assert_eq!(engine.num_quantiles(), 9);
        assert_eq!(engine.context_length(), 2048);

        let mut full = Vec::with_capacity(192);
        for t in 0..192 {
            let tf = t as f32;
            let v = 50.0
                + 0.25 * tf
                + 12.0 * (core::f32::consts::TAU * tf / 24.0).sin()
                + 4.0 * (core::f32::consts::TAU * tf / 12.0).cos();
            full.push(v);
        }
        let history = &full[..128];
        let gt = &full[128..];
        let preds = engine.forecast(history);
        assert_eq!(preds.len(), 9 * 64);
        assert!(preds.iter().all(|v| v.is_finite()));

        // Monotonicity across quantiles at every forecast step
        for step in 0..64 {
            for q in 1..9 {
                let lo = preds[(q - 1) * 64 + step];
                let hi = preds[q * 64 + step];
                assert!(lo <= hi, "non-monotonic at step {step} q={q}: {lo} > {hi}");
            }
        }

        // P50 tracks synthetic sine + trend closely
        let p50 = &preds[4 * 64..5 * 64];
        let mae: f32 = p50
            .iter()
            .zip(gt.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / 64.0;
        assert!(mae < 6.0, "P50 MAE too high: {mae}");

        // Also handles NaNs and non-multiple-of-16 lengths cleanly
        let mut with_nan = history[..73].to_vec();
        with_nan[10] = f32::NAN;
        with_nan[11] = f32::NAN;
        let preds_nan = engine.forecast(&with_nan);
        assert_eq!(preds_nan.len(), 9 * 64);
        assert!(preds_nan.iter().all(|v| v.is_finite()));
    }
}
