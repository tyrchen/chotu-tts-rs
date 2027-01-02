//! Thin compatibility re-exports over [`tensa_cpu_kernels::simd`] and [`tensa_cpu_kernels::norm`]
//! for `tensa-zoo` model engines (`clade:DES-605`).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use tensa_cpu_kernels::simd::{exp_fast_x4, fma_x4, softplus_x4};

pub use tensa_cpu_kernels::simd::{
    EpilogueAct, add_slice_f32, axpy4_f32, channel_shuffle_2d_f32, clamp_inplace,
    ctc_greedy_decode_f32, dot_f32, dot4_f32, fma_slice_f32 as fma_slice, geglu_f32,
    gelu_exact_inplace, gelu_tanh_inplace, hard_sigmoid_inplace, hard_swish_inplace,
    is_wasm_relaxed_simd_enabled, is_wasm_simd_enabled, l2_normalize_inplace,
    layer_scale_add_residual_f32, layer_scale_inplace, linear_batch_packed, linear_subset_f32,
    log_sum_exp, pack_rhs_f32, packed_rhs_len, prelu_inplace, prelu_per_channel_2d_inplace,
    quick_gelu_inplace, relu_inplace, relu6_inplace, sample_top_k_top_p, scale_slice_f32,
    sigmoid_inplace, silu_inplace, snake_1d_inplace, softmax_inplace, squared_relu_inplace,
    stats_pool_1d_f32, sum_sq_diff_f32, sum_sq_f32 as sum_sq, swash_inplace, swiglu_f32,
    swiglu_inplace_f32, swoosh_l_inplace, swoosh_r_inplace, tanh_inplace,
};

/// 4-frame × 4-row register-tiled SIMD batch GEMM with bias:
/// `out[t, r] = dot(x[t], w[r]) + bias[r]` (or `+=` when `accumulate = true`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn linear_batch(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: &[f32],
    out: &mut [f32],
    accumulate: bool,
) {
    tensa_cpu_kernels::simd::linear_batch(
        x,
        x_stride,
        t_len,
        in_dim,
        w,
        out_dim,
        Some(bias),
        out,
        accumulate,
    );
}

/// 4-frame × 4-row register-tiled SIMD batch GEMM with optional bias:
/// `out[t, r] = dot(x[t], w[r]) + bias[r]` (or `+=` when `accumulate = true`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn linear_batch_opt(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
) {
    tensa_cpu_kernels::simd::linear_batch(
        x, x_stride, t_len, in_dim, w, out_dim, bias, out, accumulate,
    );
}

/// Single-vector linear layer: `out[r] = dot(w[r], x) + bias[r]`.
#[inline(always)]
pub fn linear_vec(
    x: &[f32],
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: &[f32],
    out: &mut [f32],
) {
    tensa_cpu_kernels::simd::linear_vec(x, in_dim, w, out_dim, Some(bias), out);
}

/// Single-vector linear layer with optional bias: `out[r] = dot(w[r], x) + bias.unwrap_or(0)`.
#[inline(always)]
pub fn linear_vec_opt(
    x: &[f32],
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    tensa_cpu_kernels::simd::linear_vec(x, in_dim, w, out_dim, bias, out);
}

/// Vector fused multiply-add: `dst[i] += alpha * src[i]`.
#[inline(always)]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    tensa_cpu_kernels::simd::axpy_f32(alpha, src, dst);
}

/// In-place LayerNorm (`mean` + `var`, `eps`) matching `torch.nn.LayerNorm` and `ChannelNorm1d`.
#[inline(always)]
pub fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    tensa_cpu_kernels::norm::layer_norm_inplace(x, Some(w), Some(b), eps);
}
