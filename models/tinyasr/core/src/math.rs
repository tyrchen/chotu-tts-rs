//! TinyASR quantized linear kernels (FP32, group-quantized INT8/INT4, and TZF8 4D-VQ/4D-RVQ)
//! built directly on [`tensa_zoo_rt`] (`tensa-cpu-kernels`) SIMD128 / packed GEMM primitives.

pub use tensa_zoo_rt::math::{
    atan_f64, exp_f64, exp_fast, f16_to_f32, f32_to_f16, ln_f64, ln_fast, powf_f64, powf_fast,
    sigmoid, silu, sin_cos_f64, sin_cos_fast, softplus, swash, swoosh_l, swoosh_r, tanh_fast,
};
use tensa_zoo_rt::quant::{dequant_row_q4_group, dequant_row_q8, dot_f32_i8};
use tensa_zoo_rt::simd::{
    EpilogueAct, dot4_f32, linear_batch_opt, linear_batch_packed, linear_vec_opt, pack_rhs_f32,
    packed_rhs_len, tanh_inplace,
};
pub use tensa_zoo_rt::simd::{
    add_slice_f32, axpy_f32, dot_f32, fma_slice as fma_slice_f32, is_wasm_relaxed_simd_enabled,
    is_wasm_simd_enabled, log_sum_exp, scale_slice_f32, sigmoid_inplace, silu_inplace,
    softmax_inplace, sum_sq, sum_sq_diff_f32, swash_inplace, swoosh_l_inplace, swoosh_r_inplace,
};

/// Computes `dst[i] = tanh(a[i] + b[i])` using `tensa-cpu-kernels` SIMD128 `tanh_inplace`.
#[inline]
pub fn tanh_add_f32(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    for ((d, &av), &bv) in dst[..n].iter_mut().zip(&a[..n]).zip(&b[..n]) {
        *d = av + bv;
    }
    tanh_inplace(&mut dst[..n]);
}

/// Zipformer bypass blend in place: `src[i] = orig[i] + (src[i] - orig[i]) * scale[i]`.
#[inline]
pub fn bypass_inplace_f32(src: &mut [f32], orig: &[f32], scale: &[f32]) {
    let n = src.len().min(orig.len()).min(scale.len());
    for ((s, &o), &k) in src[..n].iter_mut().zip(&orig[..n]).zip(&scale[..n]) {
        *s = o + (*s - o) * k;
    }
}

/// Matrix multiply `A (m x k) @ B^T (k x n)` where `b_rows` is stored row-major as `n x k`.
#[inline(never)]
#[must_use]
pub fn gemm_nt_f32(a: &[f32], m: usize, k: usize, b_rows: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    linear_f32_into(a, m, k, b_rows, n, None, &mut out);
    out
}

/// Matrix multiply `A (m x k) @ B^T (k x n)` into caller-provided `out (m x n)`.
#[inline(never)]
pub fn gemm_nt_f32_into(a: &[f32], m: usize, k: usize, b_rows: &[f32], n: usize, out: &mut [f32]) {
    linear_f32_into(a, m, k, b_rows, n, None, out);
}

/// Computes attention QK^T: `Q (tq x d) @ K^T (d x tk)` where `k_buf` has row stride `k_stride`
/// and head offset `k_off`.
#[inline(never)]
#[must_use]
pub fn gemm_attn_qk(
    q: &[f32],
    tq: usize,
    k_buf: &[f32],
    tk: usize,
    d: usize,
    k_stride: usize,
    k_off: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tq * tk];
    if k_stride == d && k_off == 0 {
        linear_f32_into(q, tq, d, k_buf, tk, None, &mut out);
        return out;
    }
    for i in 0..tq {
        let qi = &q[i * d..(i + 1) * d];
        let orow = &mut out[i * tk..(i + 1) * tk];
        let mut j = 0usize;
        while j + 4 <= tk {
            let k0 = &k_buf[j * k_stride + k_off..j * k_stride + k_off + d];
            let k1 = &k_buf[(j + 1) * k_stride + k_off..(j + 1) * k_stride + k_off + d];
            let k2 = &k_buf[(j + 2) * k_stride + k_off..(j + 2) * k_stride + k_off + d];
            let k3 = &k_buf[(j + 3) * k_stride + k_off..(j + 3) * k_stride + k_off + d];
            let s = dot4_f32(k0, k1, k2, k3, qi);
            orow[j..j + 4].copy_from_slice(&s);
            j += 4;
        }
        while j < tk {
            let kj = &k_buf[j * k_stride + k_off..j * k_stride + k_off + d];
            orow[j] = dot_f32(qi, kj);
            j += 1;
        }
    }
    out
}

/// Computes attention WV: `weights (tq x tk) @ V (tk x vd)` where `v_buf` has row stride
/// `v_stride` and head offset `v_off`.
#[inline(never)]
#[must_use]
pub fn gemm_attn_wv(
    weights: &[f32],
    tq: usize,
    tk: usize,
    v_buf: &[f32],
    vd: usize,
    v_stride: usize,
    v_off: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tq * vd];
    for i in 0..tq {
        let wrow = &weights[i * tk..(i + 1) * tk];
        let orow = &mut out[i * vd..(i + 1) * vd];
        for (j, &w) in wrow.iter().enumerate() {
            if w != 0.0 {
                let vj = &v_buf[j * v_stride + v_off..j * v_stride + v_off + vd];
                axpy_f32(orow, vj, w);
            }
        }
    }
    out
}

// --------------------------------------------------------------------------- Linear & Quantized Weights

/// Native weight storage supporting FP32 (`kind = 0`), INT8/INT4 group-quantized (`kind = 1`),
/// and 4D-VQ / 4D-RVQ (`kind = 2`).
#[derive(Debug, Clone)]
pub enum Weight {
    /// Dense FP32 row-major matrix (`rows x cols`).
    F32 {
        /// Row-major FP32 weights (`rows * cols`).
        data: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Input columns.
        cols: usize,
    },
    /// Group-quantized INT8 row-major matrix (`kind = 1, bits = 8`).
    Int8 {
        /// Signed INT8 codes (`rows * row_pad`).
        q: Vec<i8>,
        /// Per-group scales (`rows * (row_pad / group)`).
        scales: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Unpadded input columns.
        cols: usize,
        /// Padded row width (multiple of `group`).
        row_pad: usize,
        /// Quantization group size.
        group: usize,
    },
    /// Group-quantized INT4 row-major matrix (`kind = 1, bits = 4`, `(q + 8)` lo/hi nibbles).
    Int4 {
        /// Packed 4-bit codes (`(rows * row_pad + 1) / 2`).
        packed: Vec<u8>,
        /// Per-group scales (`rows * (row_pad / group)`).
        scales: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Unpadded input columns.
        cols: usize,
        /// Padded row width (multiple of `group`).
        row_pad: usize,
        /// Quantization group size.
        group: usize,
    },
    /// 4D-VQ (`k2 = 0`, 2.0-bit) or 4D-RVQ (`k2 > 0`, 3.0-bit) matrix (`kind = 2`, TZF8).
    Vq4 {
        /// Primary 4D codebook (`k1` entries of `[f32; 4]`).
        c1: Vec<[f32; 4]>,
        /// Residual 4D codebook (`k2` entries of `[f32; 4]`, empty when `k2 == 0`).
        c2: Vec<[f32; 4]>,
        /// Primary indices (`rows * (row_pad / 4)` bytes).
        idx1: Vec<u8>,
        /// Packed 4-bit residual indices (empty when `k2 == 0`).
        idx2: Vec<u8>,
        /// Per-row (`group == 0`) or per-group scales (`rows * n_groups`).
        scales: Vec<f32>,
        /// Output rows.
        rows: usize,
        /// Unpadded input columns.
        cols: usize,
        /// Padded row width (multiple of `4` and `group`).
        row_pad: usize,
        /// Group size (`0` means per-row scaling).
        group: usize,
    },
}

impl Weight {
    /// Number of output rows.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::Int8 { rows, .. }
            | Self::Int4 { rows, .. }
            | Self::Vq4 { rows, .. } => *rows,
        }
    }

    /// Number of input columns.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::Int8 { cols, .. }
            | Self::Int4 { cols, .. }
            | Self::Vq4 { cols, .. } => *cols,
        }
    }

    /// Decodes the entire weight matrix into dense FP32 storage (`Weight::F32`). Used at model
    /// load time for high-reuse projections (e.g. `joiner.output_linear` or small front-end convs)
    /// to eliminate repeated per-frame dequantization without increasing on-disk `.tzf` size.
    #[must_use]
    pub fn into_dense_f32(self) -> Self {
        match self {
            Self::F32 { .. } => self,
            other => {
                let rows = other.rows();
                let cols = other.cols();
                let mut data = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    other.decode_row_into(r, &mut data[r * cols..(r + 1) * cols]);
                }
                Self::F32 { data, rows, cols }
            }
        }
    }

    /// Decodes a single row `r` into `dst[..self.cols()]`.
    #[inline]
    pub fn decode_row_into(&self, r: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { data, cols, .. } => {
                let c = *cols;
                dst[..c].copy_from_slice(&data[r * c..(r + 1) * c]);
            }
            Self::Int8 {
                q,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => {
                let n_groups = *row_pad / *group;
                let q_row = &q[r * *row_pad..r * *row_pad + *cols];
                let s_row = &scales[r * n_groups..(r + 1) * n_groups];
                let mut c0 = 0usize;
                for &s in s_row {
                    if c0 >= *cols {
                        break;
                    }
                    let c1 = (c0 + *group).min(*cols);
                    dequant_row_q8(&q_row[c0..c1], s, &mut dst[c0..c1]);
                    c0 = c1;
                }
            }
            Self::Int4 {
                packed,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => {
                decode_row_i4(packed, scales, r, *cols, *row_pad, *group, dst);
            }
            Self::Vq4 {
                c1,
                c2,
                idx1,
                idx2,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => {
                decode_row_vq4(c1, c2, idx1, idx2, scales, r, *cols, *row_pad, *group, dst);
            }
        }
    }

    /// Computes `out (t x rows) = x (t x cols) @ W^T + bias`.
    #[inline(never)]
    pub fn apply_into(&self, x: &[f32], t: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let rows = self.rows();
        let cols = self.cols();
        if t == 0 || rows == 0 {
            return;
        }
        match self {
            Self::F32 { data, .. } => {
                linear_f32_into(x, t, cols, data, rows, bias, out);
            }
            _ => {
                self.apply_tiled_rows_into(x, t, rows, |r| r, bias, out);
            }
        }
    }

    /// Computes `out (t x subset.len()) = x (t x cols) @ W[subset]^T + bias` without duplicating
    /// the underlying weight matrix (used for tied output embeddings + per-language vocab masks).
    #[inline(never)]
    pub fn apply_subset_into(
        &self,
        x: &[f32],
        t: usize,
        subset: &[u32],
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        self.apply_tiled_rows_into(x, t, subset.len(), |oi| subset[oi] as usize, bias, out);
    }

    /// Computes `out (t x cols) = x (t x rows) @ W` (transposed linear, zero extra weight copy).
    /// Used by `ZapStack::proj_t` so quantized `proj.weight` serves both downsample and upsample.
    #[inline(never)]
    pub fn apply_transposed_into(&self, x: &[f32], t: usize, out: &mut [f32]) {
        let rows = self.rows();
        let cols = self.cols();
        out[..t * cols].fill(0.0);
        if let Self::F32 { data, .. } = self {
            for frame in 0..t {
                let xf = &x[frame * rows..(frame + 1) * rows];
                let of = &mut out[frame * cols..(frame + 1) * cols];
                for (r, &alpha) in xf.iter().enumerate() {
                    if alpha != 0.0 {
                        axpy_f32(of, &data[r * cols..(r + 1) * cols], alpha);
                    }
                }
            }
            return;
        }
        // Decode each quantized row once and accumulate across all `t` frames via SIMD `axpy_f32`.
        let mut row_buf = vec![0.0f32; cols];
        for r in 0..rows {
            self.decode_row_into(r, &mut row_buf);
            for frame in 0..t {
                let alpha = x[frame * rows + r];
                if alpha != 0.0 {
                    axpy_f32(&mut out[frame * cols..(frame + 1) * cols], &row_buf, alpha);
                }
            }
        }
    }

    /// Dot product of a single weight row `r` against input vector `x`.
    #[inline]
    #[must_use]
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        match self {
            Self::F32 { data, cols, .. } => dot_f32(&data[r * *cols..(r + 1) * *cols], x),
            Self::Int8 {
                q,
                scales,
                cols,
                row_pad,
                group,
                ..
            } => {
                let n_groups = *row_pad / *group;
                let q_row = &q[r * *row_pad..r * *row_pad + *cols];
                let s_row = &scales[r * n_groups..(r + 1) * n_groups];
                let mut sum = 0.0f32;
                for (gi, (qc, xc)) in q_row
                    .chunks(*group)
                    .zip(x[..*cols].chunks(*group))
                    .enumerate()
                {
                    sum += dot_f32_i8(xc, qc) * s_row[gi];
                }
                sum
            }
            Self::Int4 { .. } | Self::Vq4 { .. } => {
                let cols = self.cols();
                let mut row_buf = vec![0.0f32; cols];
                self.decode_row_into(r, &mut row_buf);
                dot_f32(&row_buf, &x[..cols])
            }
        }
    }

    /// Tiled decode + `tensa-cpu-kernels` SIMD GEMM over `out_n` rows selected by `row_index`.
    #[inline(never)]
    fn apply_tiled_rows_into(
        &self,
        x: &[f32],
        t_len: usize,
        out_n: usize,
        row_index: impl Fn(usize) -> usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let cols = self.cols();
        if t_len == 0 || out_n == 0 {
            return;
        }
        if t_len == 1 {
            let xf = &x[..cols];
            let mut w_tile = vec![0.0f32; 4 * cols];
            let mut oi = 0usize;
            while oi + 4 <= out_n {
                let (w01, w23) = w_tile.split_at_mut(2 * cols);
                let (w0, w1) = w01.split_at_mut(cols);
                let (w2, w3) = w23.split_at_mut(cols);
                self.decode_row_into(row_index(oi), w0);
                self.decode_row_into(row_index(oi + 1), w1);
                self.decode_row_into(row_index(oi + 2), w2);
                self.decode_row_into(row_index(oi + 3), w3);
                let s = dot4_f32(w0, w1, w2, w3, xf);
                for (dr, &sr) in s.iter().enumerate() {
                    let b = bias.map_or(0.0, |bv| bv[oi + dr]);
                    out[oi + dr] = sr + b;
                }
                oi += 4;
            }
            while oi < out_n {
                let b = bias.map_or(0.0, |bv| bv[oi]);
                out[oi] = self.dot_row(row_index(oi), xf) + b;
                oi += 1;
            }
            return;
        }

        // Decode L2-resident 16-row tiles once and dispatch to `tensa-cpu-kernels` 4×8 packed GEMM.
        const TILE_ROWS: usize = 16;
        let mut w_tile = vec![0.0f32; TILE_ROWS * cols];
        let mut w_pack = vec![0.0f32; packed_rhs_len(TILE_ROWS, cols)];
        let mut o_tile = vec![0.0f32; t_len * TILE_ROWS];
        let mut r0 = 0usize;
        while r0 < out_n {
            let nr = (out_n - r0).min(TILE_ROWS);
            for dr in 0..nr {
                self.decode_row_into(row_index(r0 + dr), &mut w_tile[dr * cols..(dr + 1) * cols]);
            }
            let p_len = packed_rhs_len(nr, cols);
            pack_rhs_f32(&w_tile[..nr * cols], nr, cols, &mut w_pack[..p_len]);
            let b_slice = bias.map(|bv| &bv[r0..r0 + nr]);
            let tile_out = &mut o_tile[..t_len * nr];
            linear_batch_packed(
                x,
                cols,
                t_len,
                cols,
                &w_pack[..p_len],
                nr,
                b_slice,
                tile_out,
                false,
                EpilogueAct::None,
            );
            for frame in 0..t_len {
                out[frame * out_n + r0..frame * out_n + r0 + nr]
                    .copy_from_slice(&tile_out[frame * nr..(frame + 1) * nr]);
            }
            r0 += nr;
        }
    }
}

/// Linear layer (`W x + b`) supporting FP32, INT8, INT4, and 4D-VQ/4D-RVQ weights.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight matrix (`out_dim x in_dim`).
    pub w: Weight,
    /// Optional bias vector (`out_dim`).
    pub b: Option<Vec<f32>>,
}

impl Linear {
    /// Output dimension.
    #[inline]
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.w.rows()
    }

    /// Input dimension.
    #[inline]
    #[must_use]
    pub fn in_dim(&self) -> usize {
        self.w.cols()
    }

    /// Computes `out (t x out_dim) = x (t x in_dim) @ W^T + b`.
    #[inline]
    #[must_use]
    pub fn apply(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * self.out_dim()];
        self.w.apply_into(x, t, self.b.as_deref(), &mut out);
        out
    }

    /// Computes `out (t x out_dim) = x (t x in_dim) @ W^T + b` into a caller-provided buffer.
    #[inline]
    pub fn apply_into(&self, x: &[f32], t: usize, out: &mut [f32]) {
        self.w.apply_into(x, t, self.b.as_deref(), out);
    }
}

// --------------------------------------------------------------------------- Inner Helpers

fn linear_f32_into(
    x: &[f32],
    t_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if t_len == 0 || out_dim == 0 {
        return;
    }
    if t_len == 1 {
        linear_vec_opt(x, in_dim, w, out_dim, bias, out);
        return;
    }
    const T_BLOCK: usize = 64;
    let mut t0 = 0usize;
    while t0 < t_len {
        let tb = (t_len - t0).min(T_BLOCK);
        linear_batch_opt(
            &x[t0 * in_dim..(t0 + tb) * in_dim],
            in_dim,
            tb,
            in_dim,
            w,
            out_dim,
            bias,
            &mut out[t0 * out_dim..(t0 + tb) * out_dim],
            false,
        );
        t0 += tb;
    }
}

#[inline]
fn decode_row_i4(
    packed: &[u8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    dst: &mut [f32],
) {
    let n_groups = row_pad / group;
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let row_off = r * row_pad;
    if (row_off & 1) == 0 && (group & 1) == 0 {
        let even_cols = cols & !1;
        let row_bytes = &packed[row_off >> 1..];
        if even_cols > 0 {
            dequant_row_q4_group(row_bytes, s_row, even_cols, group, dst);
        }
        if (cols & 1) == 1 {
            let last = cols - 1;
            let b = row_bytes[last >> 1];
            dst[last] = ((i32::from(b & 0x0f) - 8) as f32) * s_row[last / group];
        }
        return;
    }
    for (col, d) in dst[..cols].iter_mut().enumerate() {
        let idx = row_off + col;
        let byte = packed[idx >> 1];
        let nib = if (idx & 1) == 0 {
            i32::from(byte & 0x0f) - 8
        } else {
            i32::from(byte >> 4) - 8
        };
        *d = (nib as f32) * s_row[col / group];
    }
}

/// Decodes a single TZF8 4D-VQ (`c2` empty) or 4D-RVQ (`c2` 4-bit packed residual) weight row.
#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_row_vq4(
    c1: &[[f32; 4]],
    c2: &[[f32; 4]],
    idx1: &[u8],
    idx2: &[u8],
    scales: &[f32],
    r: usize,
    cols: usize,
    row_pad: usize,
    group: usize,
    dst: &mut [f32],
) {
    let blocks_per_row = row_pad / 4;
    let n_groups = row_pad.checked_div(group).unwrap_or(1);
    let s_row = &scales[r * n_groups..(r + 1) * n_groups];
    let b_off = r * blocks_per_row;
    let has_c2 = !c2.is_empty();
    let full_blocks = cols / 4;

    let decode_block = |blk: usize, scale: f32| -> [f32; 4] {
        let gi = b_off + blk;
        let v1 = c1[usize::from(idx1[gi])];
        if has_c2 {
            let byte = idx2[gi >> 1];
            let i2 = if (gi & 1) == 0 {
                usize::from(byte & 0x0f)
            } else {
                usize::from(byte >> 4)
            };
            let v2 = c2[i2];
            [
                (v1[0] + v2[0]) * scale,
                (v1[1] + v2[1]) * scale,
                (v1[2] + v2[2]) * scale,
                (v1[3] + v2[3]) * scale,
            ]
        } else {
            [v1[0] * scale, v1[1] * scale, v1[2] * scale, v1[3] * scale]
        }
    };

    let (dc, dr) = dst[..cols].as_chunks_mut::<4>();
    if group == 0 {
        let s = s_row[0];
        for (blk, d) in dc.iter_mut().enumerate() {
            *d = decode_block(blk, s);
        }
        if !dr.is_empty() {
            let w = decode_block(full_blocks, s);
            dr.copy_from_slice(&w[..dr.len()]);
        }
        return;
    }

    let blocks_per_group = group / 4;
    for (blk, d) in dc.iter_mut().enumerate() {
        *d = decode_block(blk, s_row[blk / blocks_per_group]);
    }
    if !dr.is_empty() {
        let w = decode_block(full_blocks, s_row[full_blocks / blocks_per_group]);
        dr.copy_from_slice(&w[..dr.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_parity() {
        for i in -300..=300 {
            let x = (i as f32) * 0.041;
            let (s, c) = sin_cos_fast(x);
            assert!((s - x.sin()).abs() < 2e-6, "sin({x}): {s} vs {}", x.sin());
            assert!((c - x.cos()).abs() < 2e-6, "cos({x}): {c} vs {}", x.cos());
        }
        for i in -120..=120 {
            let x = (i as f32) * 0.1;
            let e = exp_fast(x);
            let er = (e - x.exp()).abs() / x.exp().max(1e-30);
            assert!(er < 2e-6, "exp({x}): rel_err={er}");
            assert!((tanh_fast(x) - x.tanh()).abs() < 2e-6, "tanh({x})");
            let sig_ref = 1.0 / (1.0 + (-x).exp());
            assert!((sigmoid(x) - sig_ref).abs() < 2e-6);
            assert!((silu(x) - x * sig_ref).abs() < 5e-6);
            let sp_ref = x.max(0.0) + (1.0 + (-x.abs()).exp()).ln();
            let sw_ref = 0.25
                * ((4.0 * x - 1.0).max(0.0) + (1.0 + (-(4.0 * x - 1.0).abs()).exp()).ln())
                - 0.08 * x
                - 0.078_315_42;
            assert!((softplus(x) - sp_ref).abs() < 3e-6);
            assert!((swash(x) - sw_ref).abs() < 3e-6);
        }
        for i in 1..=200 {
            let x = (i as f32) * 0.37;
            assert!((ln_fast(x) - x.ln()).abs() < 2e-6, "ln({x})");
            let p = powf_fast(x, 0.85);
            let pr = x.powf(0.85);
            assert!((p - pr).abs() / pr < 5e-6, "powf({x}, 0.85): {p} vs {pr}");
        }
        for i in -200..=200 {
            let x = (i as f64) * 0.13;
            let (s, c) = sin_cos_f64(x);
            assert!((s - x.sin()).abs() < 1e-13);
            assert!((c - x.cos()).abs() < 1e-13);
        }
        for i in 1..=100 {
            let x = (i as f64) * 0.73;
            assert!((ln_f64(x) - x.ln()).abs() < 1e-13);
            assert!(
                (exp_f64((i as f64) * 0.1 - 5.0) - ((i as f64) * 0.1 - 5.0).exp()).abs() < 1e-12
            );
        }
    }

    #[test]
    fn f16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 0.15, 3.25, -42.5, 0.0005] {
            let h = f32_to_f16(v);
            let d = f16_to_f32(h);
            assert!((d - v).abs() <= v.abs() * 1e-3 + 1e-5, "v={v} d={d}");
        }
    }

    #[test]
    fn quantized_and_transposed_kernels_match_dense_f32() {
        let rows = 6usize;
        let cols = 13usize; // intentionally non-multiple of 4 to test tails
        let t = 5usize;
        let x: Vec<f32> = (0..t * cols)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.13)
            .collect();
        let x_t: Vec<f32> = (0..t * rows)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.21)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.1 - 0.2).collect();

        // INT8 group=4
        let group = 4;
        let row_pad = cols.div_ceil(group) * group;
        let q: Vec<i8> = (0..rows * row_pad)
            .map(|i| ((i * 7) % 21) as i8 - 10)
            .collect();
        let scales: Vec<f32> = (0..rows * (row_pad / group))
            .map(|i| 0.02 * ((i % 5) as f32 + 1.0))
            .collect();
        let w_i8 = Weight::Int8 {
            q,
            scales,
            rows,
            cols,
            row_pad,
            group,
        };
        verify_weight_against_dense(&w_i8, &x, &x_t, &bias, t);

        // INT4 group=8
        let group4 = 8;
        let row_pad4 = cols.div_ceil(group4) * group4;
        let mut packed = vec![0u8; (rows * row_pad4).div_ceil(2)];
        for idx in 0..rows * row_pad4 {
            let v = ((idx * 5) % 15) as u8;
            if (idx & 1) == 0 {
                packed[idx >> 1] |= v & 0x0f;
            } else {
                packed[idx >> 1] |= (v & 0x0f) << 4;
            }
        }
        let scales4: Vec<f32> = (0..rows * (row_pad4 / group4))
            .map(|i| 0.05 * ((i % 4) as f32 + 1.0))
            .collect();
        let w_i4 = Weight::Int4 {
            packed,
            scales: scales4,
            rows,
            cols,
            row_pad: row_pad4,
            group: group4,
        };
        verify_weight_against_dense(&w_i4, &x, &x_t, &bias, t);

        // 4D-VQ (per-row, k2=0) and 4D-RVQ (group=8, k2=16)
        let c1: Vec<[f32; 4]> = (0..16)
            .map(|i| {
                [
                    (i as f32) * 0.1 - 0.8,
                    (i as f32) * -0.07 + 0.4,
                    ((i % 5) as f32) * 0.2 - 0.3,
                    ((i % 3) as f32) * 0.15,
                ]
            })
            .collect();
        let c2: Vec<[f32; 4]> = (0..16)
            .map(|i| {
                [
                    (i as f32) * 0.01 - 0.08,
                    (i as f32) * 0.02 - 0.15,
                    (i as f32) * -0.01,
                    0.03,
                ]
            })
            .collect();
        let blocks = rows * (row_pad4 / 4);
        let idx1: Vec<u8> = (0..blocks).map(|i| (i % 16) as u8).collect();
        let mut idx2 = vec![0u8; blocks.div_ceil(2)];
        for i in 0..blocks {
            let v = ((i * 3) % 16) as u8;
            if (i & 1) == 0 {
                idx2[i >> 1] |= v;
            } else {
                idx2[i >> 1] |= v << 4;
            }
        }
        let w_vq = Weight::Vq4 {
            c1: c1.clone(),
            c2: Vec::new(),
            idx1: idx1.clone(),
            idx2: Vec::new(),
            scales: vec![0.5; rows],
            rows,
            cols,
            row_pad: row_pad4,
            group: 0,
        };
        verify_weight_against_dense(&w_vq, &x, &x_t, &bias, t);

        let w_rvq = Weight::Vq4 {
            c1,
            c2,
            idx1,
            idx2,
            scales: (0..rows * (row_pad4 / group4))
                .map(|i| 0.3 + 0.1 * (i % 3) as f32)
                .collect(),
            rows,
            cols,
            row_pad: row_pad4,
            group: group4,
        };
        verify_weight_against_dense(&w_rvq, &x, &x_t, &bias, t);
    }

    #[test]
    fn fastlut_vq4_matches_dense_f32() {
        let rows = 300usize;
        let cols = 68usize;
        let row_pad = 68usize;
        let blocks_per_row = row_pad / 4;
        let c1: Vec<[f32; 4]> = (0..32)
            .map(|i| {
                [
                    (i as f32) * 0.05 - 0.8,
                    (i as f32) * -0.04 + 0.5,
                    ((i % 7) as f32) * 0.12 - 0.3,
                    ((i % 5) as f32) * 0.09 - 0.2,
                ]
            })
            .collect();
        let c2: Vec<[f32; 4]> = (0..16)
            .map(|i| {
                [
                    (i as f32) * 0.01 - 0.07,
                    (i as f32) * -0.01 + 0.06,
                    0.02,
                    -0.015,
                ]
            })
            .collect();
        let total_blocks = rows * blocks_per_row;
        let idx1: Vec<u8> = (0..total_blocks)
            .map(|i| ((i * 13 + 5) % 32) as u8)
            .collect();
        let mut idx2 = vec![0u8; total_blocks.div_ceil(2)];
        for i in 0..total_blocks {
            let v = ((i * 7 + 3) % 16) as u8;
            if (i & 1) == 0 {
                idx2[i >> 1] |= v;
            } else {
                idx2[i >> 1] |= v << 4;
            }
        }
        let scales: Vec<f32> = (0..rows).map(|r| 0.2 + 0.01 * (r % 17) as f32).collect();
        let bias: Vec<f32> = (0..rows).map(|r| -0.5 + 0.003 * r as f32).collect();
        let w = Weight::Vq4 {
            c1,
            c2,
            idx1,
            idx2,
            scales,
            rows,
            cols,
            row_pad,
            group: 0,
        };
        for t in [1usize, 2, 5] {
            let x: Vec<f32> = (0..t * cols)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
                .collect();
            let x_t: Vec<f32> = (0..t * rows)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                .collect();
            verify_weight_against_dense(&w, &x, &x_t, &bias, t);
        }
    }

    fn verify_weight_against_dense(w: &Weight, x: &[f32], x_t: &[f32], bias: &[f32], t: usize) {
        let rows = w.rows();
        let cols = w.cols();
        let mut dense = vec![0.0f32; rows * cols];
        for r in 0..rows {
            w.decode_row_into(r, &mut dense[r * cols..(r + 1) * cols]);
        }
        let w_f32 = Weight::F32 {
            data: dense,
            rows,
            cols,
        };

        let mut out_q = vec![0.0f32; t * rows];
        let mut out_d = vec![0.0f32; t * rows];
        w.apply_into(x, t, Some(bias), &mut out_q);
        w_f32.apply_into(x, t, Some(bias), &mut out_d);
        for (a, b) in out_q.iter().zip(&out_d) {
            assert!((a - b).abs() < 1e-4, "forward mismatch: {a} vs {b}");
        }

        let mut out_tq = vec![0.0f32; t * cols];
        let mut out_td = vec![0.0f32; t * cols];
        w.apply_transposed_into(x_t, t, &mut out_tq);
        w_f32.apply_transposed_into(x_t, t, &mut out_td);
        for (a, b) in out_tq.iter().zip(&out_td) {
            assert!((a - b).abs() < 1e-4, "transposed mismatch: {a} vs {b}");
        }
    }
}
