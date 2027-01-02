//! Thin facade over [`tensa_zoo_rt`] (`tensa-cpu-kernels >= 0.20.1`, `clade:DES-605`).
//!
//! Every math, FP16, FP32 SIMD, pre-quantized INT8 (`extmul`), split-16 `Q4_G64`,
//! indexed row-subset GEMV, `axpy4`, RMSNorm, SwiGLU, SSRU gated recurrence, softmax,
//! and half-split RoPE kernel lives in `tensa-cpu-kernels`.

pub use tensa_zoo_rt::math::{
    exp_fast, f16_to_f32, ln_fast, powf_fast, sigmoid as sigmoid_fast, silu as silu_fast,
    sin_cos_fast,
};
pub use tensa_zoo_rt::quant::{
    dequant_row_q4_split16_g64 as dequant_row_q4_g64, dot_i8,
    dot_q4_split16_g64_i8 as dot_q4_g64_i8,
    linear_q4_split16_g64_batch_prequant as matmul_batch_q4_g64_prequant,
    linear_q4_split16_g64_vec_prequant as matvec_q4_g64_prequant,
    linear_q8_i8_batch_prequant as matmul_batch_i8_prequant, linear_q8_i8_vec as matvec_i8,
    linear_q8_i8_vec_prequant as matvec_i8_prequant, quantize_vec_i8,
};
pub use tensa_zoo_rt::rnn::gated_lerp_step_inplace_f32 as ssru_step_inplace;
pub use tensa_zoo_rt::simd::{
    add_slice_f32, axpy_f32, axpy4_f32, dot_f32, dot4_f32, fma_slice as add_scaled_slice_f32,
    is_wasm_simd_enabled, softmax_inplace, swiglu_inplace_f32 as silu_mul_inplace,
};

/// IEEE-754 `f32 -> f16` clamping overflow / `±Inf` to max finite `f16` (`±65504.0`).
#[inline]
#[must_use]
pub fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        tensa_zoo_rt::math::f32_to_f16(v)
    } else {
        tensa_zoo_rt::math::f32_to_f16(v.clamp(-65_504.0, 65_504.0))
    }
}

/// 4-row-tiled FP32 matrix-vector product backed by `tensa_zoo_rt::simd::{dot4_f32, dot_f32}`.
#[inline]
pub fn matvec_f32(
    w: &[f32],
    x: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let r_lim = rows.min(out.len());
    let x_slice = &x[..cols];
    let mut r = 0usize;
    while r + 4 <= r_lim {
        let base = r * cols;
        let dots = dot4_f32(
            &w[base..base + cols],
            &w[base + cols..base + 2 * cols],
            &w[base + 2 * cols..base + 3 * cols],
            &w[base + 3 * cols..base + 4 * cols],
            x_slice,
        );
        if let Some(b) = bias
            && r + 4 <= b.len()
        {
            out[r] = dots[0] + b[r];
            out[r + 1] = dots[1] + b[r + 1];
            out[r + 2] = dots[2] + b[r + 2];
            out[r + 3] = dots[3] + b[r + 3];
        } else {
            out[r..r + 4].copy_from_slice(&dots);
        }
        r += 4;
    }
    while r < r_lim {
        let b = bias.and_then(|bs| bs.get(r).copied()).unwrap_or(0.0);
        out[r] = dot_f32(&w[r * cols..(r + 1) * cols], x_slice) + b;
        r += 1;
    }
}

/// 4-token-tiled FP32 GEMM (`out[t, r] = dot(w[r], x[t])`) backed by `tensa_zoo_rt::simd::dot4_f32`.
#[inline]
pub fn matmul_batch_f32(
    w: &[f32],
    x: &[f32],
    seq: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let mut t = 0usize;
    while t + 4 <= seq {
        let x0 = &x[t * cols..(t + 1) * cols];
        let x1 = &x[(t + 1) * cols..(t + 2) * cols];
        let x2 = &x[(t + 2) * cols..(t + 3) * cols];
        let x3 = &x[(t + 3) * cols..(t + 4) * cols];
        for r in 0..rows {
            let dots = dot4_f32(x0, x1, x2, x3, &w[r * cols..(r + 1) * cols]);
            out[t * rows + r] = dots[0];
            out[(t + 1) * rows + r] = dots[1];
            out[(t + 2) * rows + r] = dots[2];
            out[(t + 3) * rows + r] = dots[3];
        }
        t += 4;
    }
    while t < seq {
        matvec_f32(
            w,
            &x[t * cols..(t + 1) * cols],
            None,
            rows,
            cols,
            &mut out[t * rows..(t + 1) * rows],
        );
        t += 1;
    }
}

/// Indexed row-subset INT8 shortlist projection backed by `tensa_zoo_rt::quant::linear_q8_i8_subset`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn shortlist_logits_i8(
    embed_data: &[i8],
    embed_scales: &[f32],
    out_bias: &[f32],
    u_q: &[i8],
    u_scale: f32,
    r: usize,
    active_vocab: &[u16],
    out: &mut [f32],
) {
    tensa_zoo_rt::quant::linear_q8_i8_subset(
        embed_data,
        embed_scales,
        Some(out_bias),
        u_q,
        u_scale,
        r,
        active_vocab,
        out,
    );
}

/// Paired 2-beam INT8 shortlist projection backed by `tensa_zoo_rt::quant::linear_q8_i8_subset_pair`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn shortlist_logits_pair_i8(
    embed_data: &[i8],
    embed_scales: &[f32],
    out_bias: &[f32],
    u_q0: &[i8],
    u_scale0: f32,
    u_q1: &[i8],
    u_scale1: f32,
    r: usize,
    active_vocab: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    tensa_zoo_rt::quant::linear_q8_i8_subset_pair(
        embed_data,
        embed_scales,
        Some(out_bias),
        u_q0,
        u_scale0,
        u_q1,
        u_scale1,
        r,
        active_vocab,
        out0,
        out1,
    );
}

/// Indexed row-subset `Q4_G64` shortlist projection backed by `tensa_zoo_rt::quant::linear_q4_split16_g64_subset`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn shortlist_logits_q4_g64(
    embed_q4: &[u8],
    embed_scales: &[f32],
    out_bias: &[f32],
    u_q: &[i8],
    u_scale: f32,
    r: usize,
    active_vocab: &[u16],
    out: &mut [f32],
) {
    tensa_zoo_rt::quant::linear_q4_split16_g64_subset(
        embed_q4,
        embed_scales,
        Some(out_bias),
        u_q,
        u_scale,
        r,
        active_vocab,
        out,
    );
}

/// Paired 2-beam `Q4_G64` shortlist projection backed by `tensa_zoo_rt::quant::linear_q4_split16_g64_subset_pair`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn shortlist_logits_pair_q4_g64(
    embed_q4: &[u8],
    embed_scales: &[f32],
    out_bias: &[f32],
    u_q0: &[i8],
    u_scale0: f32,
    u_q1: &[i8],
    u_scale1: f32,
    r: usize,
    active_vocab: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    tensa_zoo_rt::quant::linear_q4_split16_g64_subset_pair(
        embed_q4,
        embed_scales,
        Some(out_bias),
        u_q0,
        u_scale0,
        u_q1,
        u_scale1,
        r,
        active_vocab,
        out0,
        out1,
    );
}

/// Indexed row-subset FP32 shortlist projection backed by `tensa_zoo_rt::simd::linear_subset_f32`.
#[inline]
pub fn shortlist_logits_f32(
    embed_data: &[f32],
    out_bias: &[f32],
    u: &[f32],
    r: usize,
    active_vocab: &[u16],
    out: &mut [f32],
) {
    tensa_zoo_rt::simd::linear_subset_f32(embed_data, Some(out_bias), u, r, active_vocab, out);
}

/// RMSNorm backed by `tensa_zoo_rt::norm::rms_norm_into`.
#[inline]
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(weight.len()).min(out.len());
    if n > 0 {
        tensa_zoo_rt::norm::rms_norm_into(&x[..n], &mut out[..n], Some(&weight[..n]), eps);
    }
}

/// Half-split RoPE using precomputed `(cos, sin)` tables backed by `tensa_zoo_rt::attn`.
#[inline]
pub fn apply_rope_head_table(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    tensa_zoo_rt::attn::rope_apply_cos_sin_half_split_f32(head, cos, sin, false);
}

/// Half-split RoPE for a single head vector backed by `tensa_zoo_rt::attn::rope_inplace_f32`.
#[inline]
pub fn apply_rope_head_inplace(head: &mut [f32], pos: usize, theta_base: f32) {
    let dim = head.len();
    tensa_zoo_rt::attn::rope_inplace_f32(
        head,
        dim,
        pos,
        theta_base,
        tensa_zoo_rt::attn::RopeMode::HalfSplit,
    );
}
