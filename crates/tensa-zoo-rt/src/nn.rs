//! Shared `#![forbid(unsafe_code)]` neural network layer and sampling primitives
//! built on [`tensa_cpu_kernels`] for `tensa-zoo` model engines:
//!
//! - [`Q4Linear`] — Group-quantized signed 4-bit linear projection backed by zero-duplicate
//!   4-row pre-packed RHS ([`PackedQ4Rhs`]) for both single-token decode and batched GEMM.
//! - [`Q8Linear`] — Symmetric per-channel signed 8-bit linear projection backed by W8A8
//!   `i8 × i8 -> i32` SDOT/SIMD128 microkernels with automatic per-channel FP32×INT8 fallback.
//! - [`QuantLinear`] — Unified [`Q4Linear`] / [`Q8Linear`] projection enum with shared
//!   pre-quantized activation reuse across `Q/K/V` and `Gate/Up` linear projections.
//! - [`Conv2dLayer`] — 2D convolution layer with automatic load-time `1×1` pointwise and
//!   Winograd `F(2×2, 3×3)` filter prepacking.
//! - [`SplitMix64`], [`SampleParams`], and [`sample_logits`] — Deterministic Top-K / Top-P
//!   token sampling.
//! - [`push_json_escaped`] — Zero-dependency RFC 8259 JSON string escaping helper.

use crate::binary::BinaryReader;
use crate::conv::{
    Conv2dParams, conv2d_1x1_prepacked_fused, conv2d_f32_fused, conv2d_winograd_3x3_prepacked,
    prepack_conv2d_1x1_weight, prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
};
use crate::quant::{
    PackedQ4Rhs, QuantizedActivationsI8, dequant_row_q4_group, dequant_row_q4_packed,
    dequant_row_q8, linear_q4_group_batch, linear_q4_group_batch_prequant, linear_q4_group_vec,
    linear_q4_group_vec_prequant, linear_q4_packed_batch, linear_q4_packed_batch_prequant,
    linear_q4_packed_vec, linear_q4_packed_vec_prequant, linear_q8_i8_batch_prequant,
    linear_q8_i8_vec, linear_q8_i8_vec_prequant, linear_q8_per_channel_batch_with_scratch,
    linear_q8_per_channel_vec, pack_q4_rhs_4row, quantize_activations_group_i8, quantize_vec_i8,
};
use crate::simd::{EpilogueAct, add_slice_f32, packed_rhs_len, sample_top_k_top_p};

// --------------------------------------------------------------------------- Q4Linear

/// Prepares [`QuantizedActivationsI8`] for shared batched Q4 projections
/// ([`Q4Linear::linear_batch_prequant`]) across all targets (native, baseline
/// `wasm32+simd128`, and `wasm32+relaxed-simd`).
///
/// When `in_dim` is a positive multiple of `group_size` and `group_size` is a positive multiple
/// of `16`, quantizes `x[t_len, in_dim]` once into `dst` so all packed Q4 projections sharing `x`
/// (e.g. `Q`, `K`, `V` or `Gate`, `Up`) reuse it with zero redundant quantization. Otherwise
/// records shape metadata for the raw Q4 fallback path and clears stale quantized buffers.
#[inline]
pub fn prepare_q4_batch_activations_i8(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    group_size: usize,
    dst: &mut QuantizedActivationsI8,
) {
    if t_len >= 1
        && in_dim > 0
        && group_size > 0
        && in_dim.is_multiple_of(group_size)
        && group_size.is_multiple_of(16)
    {
        quantize_activations_group_i8(x, x_stride, t_len, in_dim, group_size, dst);
    } else {
        dst.t_len = t_len;
        dst.in_dim = in_dim;
        dst.group_size = group_size;
        dst.data.clear();
        dst.scales.clear();
        dst.sums8.clear();
    }
}

#[derive(Debug, Clone)]
enum Q4Storage {
    Packed(PackedQ4Rhs),
    Raw { scales: Vec<f32>, packed: Vec<u8> },
}

/// Group-quantized signed 4-bit linear weight matrix (`val = (nibble - 8) * scale`).
///
/// Automatically pre-packs weights into a single 4-row interleaved [`PackedQ4Rhs`] representation
/// at load time whenever dimensions are supported (`cols % group_size == 0` and
/// `group_size % 16 == 0`), immediately dropping row-major weight copies for zero duplicate RAM
/// while accelerating single-token decode, batched GEMM, and single-row dequantization.
#[derive(Debug, Clone)]
pub struct Q4Linear {
    rows: usize,
    cols: usize,
    group_size: usize,
    storage: Q4Storage,
}

impl Q4Linear {
    /// Reads a group-quantized Q4 matrix (`f16` scales followed by packed nibble bytes) from `r`.
    ///
    /// Always pre-packs into a single zero-duplicate 4-row interleaved [`PackedQ4Rhs`] whenever
    /// dimensions are supported by the packed microkernel (`cols % group_size == 0` and
    /// `group_size % 16 == 0`), falling back to raw row-major storage otherwise. The `_pack_decode`
    /// flag is retained for call-site compatibility.
    pub fn from_reader(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
        group_size: usize,
        _pack_decode: bool,
    ) -> Result<Self, &'static str> {
        if cols == 0 || !cols.is_multiple_of(2) {
            return Err("q4: cols must be positive and even");
        }
        if group_size == 0 || !group_size.is_multiple_of(2) {
            return Err("q4: group_size must be positive and even");
        }
        let groups_per_row = cols.div_ceil(group_size);
        let scale_count = rows
            .checked_mul(groups_per_row)
            .ok_or("q4: scale count overflow")?;
        let scales = r.vec_f16_as_f32(scale_count)?;
        let bytes_per_row = cols / 2;
        let packed_len = rows
            .checked_mul(bytes_per_row)
            .ok_or("q4: packed byte length overflow")?;
        let packed_slice = r.take(packed_len)?;
        let p = pack_q4_rhs_4row(packed_slice, &scales, rows, cols, group_size);
        let storage = if p.out_dim == rows {
            Q4Storage::Packed(p)
        } else {
            Q4Storage::Raw {
                scales,
                packed: packed_slice.to_vec(),
            }
        };
        Ok(Self {
            rows,
            cols,
            group_size,
            storage,
        })
    }

    /// Output dimension (number of weight rows).
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input dimension (number of weight columns).
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Quantization group size (number of columns per scale).
    #[inline]
    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.group_size
    }

    /// Returns `true` if weights are stored in zero-duplicate 4-row interleaved [`PackedQ4Rhs`].
    #[inline]
    #[must_use]
    pub const fn is_packed(&self) -> bool {
        matches!(self.storage, Q4Storage::Packed(_))
    }

    /// Dequantizes a single row `row` into `dst[..self.cols()]`.
    #[inline]
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        match &self.storage {
            Q4Storage::Packed(p4) => dequant_row_q4_packed(p4, row, dst),
            Q4Storage::Raw { scales, packed } => {
                let groups_per_row = self.cols.div_ceil(self.group_size);
                let bytes_per_row = self.cols / 2;
                dequant_row_q4_group(
                    &packed[row * bytes_per_row..(row + 1) * bytes_per_row],
                    &scales[row * groups_per_row..(row + 1) * groups_per_row],
                    self.cols,
                    self.group_size,
                    dst,
                );
            }
        }
    }

    /// Single-vector linear projection: `out[r] = dot(x, W[r]) + bias[r]`.
    #[inline]
    pub fn linear_vec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        match &self.storage {
            Q4Storage::Packed(p4) => linear_q4_packed_vec(x, p4, bias, out),
            Q4Storage::Raw { scales, packed } => {
                linear_q4_group_vec(
                    x,
                    self.cols,
                    packed,
                    scales,
                    self.group_size,
                    self.rows,
                    bias,
                    out,
                );
            }
        }
    }

    /// Single-vector linear projection reusing pre-quantized activations `xq`.
    #[inline]
    pub fn linear_vec_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        match &self.storage {
            Q4Storage::Packed(p4) => linear_q4_packed_vec_prequant(x, xq, p4, bias, out),
            Q4Storage::Raw { scales, packed } => {
                linear_q4_group_vec_prequant(x, xq, packed, scales, self.rows, bias, out);
            }
        }
    }

    /// Batched linear projection over `seq_len` rows with caller-reused `scratch`.
    #[inline]
    pub fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match &self.storage {
            Q4Storage::Packed(p4) => {
                let mut xq = QuantizedActivationsI8::default();
                linear_q4_packed_batch(x, seq_len, p4, bias, out, &mut xq);
            }
            Q4Storage::Raw { scales, packed } => {
                linear_q4_group_batch(
                    x,
                    self.cols,
                    seq_len,
                    self.cols,
                    packed,
                    scales,
                    self.group_size,
                    self.rows,
                    bias,
                    out,
                    false,
                    scratch,
                );
            }
        }
    }

    /// Batched linear projection over `seq_len` rows reusing caller-owned `xq_scratch`
    /// (zero per-call activation buffer allocation on packed weights) and `scratch`.
    #[inline]
    pub fn linear_batch_with_xq(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        xq_scratch: &mut QuantizedActivationsI8,
        scratch: &mut Vec<f32>,
    ) {
        match &self.storage {
            Q4Storage::Packed(p4) => {
                linear_q4_packed_batch(x, seq_len, p4, bias, out, xq_scratch);
            }
            Q4Storage::Raw { scales, packed } => {
                linear_q4_group_batch(
                    x,
                    self.cols,
                    seq_len,
                    self.cols,
                    packed,
                    scales,
                    self.group_size,
                    self.rows,
                    bias,
                    out,
                    false,
                    scratch,
                );
            }
        }
    }

    /// Batched linear projection reusing pre-quantized activations `xq` and caller-reused `scratch`.
    ///
    /// For packed weights, dispatches directly to [`linear_q4_packed_batch_prequant`] when `xq`
    /// carries quantized INT8 activations (populated by [`prepare_q4_batch_activations_i8`] /
    /// [`quantize_activations_group_i8`], or [`crate::quant::prepare_q4_activations_i8`] under
    /// `wasm32+relaxed-simd`), and transparently quantizes `x` on demand otherwise.
    #[inline]
    pub fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match &self.storage {
            Q4Storage::Packed(p4) => {
                let seq_len = xq.t_len;
                let groups = self.cols / self.group_size;
                if seq_len > 0
                    && xq.in_dim == self.cols
                    && xq.group_size == self.group_size
                    && xq.data.len() >= seq_len * self.cols
                    && xq.scales.len() >= seq_len * groups
                    && xq.sums8.len() >= seq_len * groups
                {
                    linear_q4_packed_batch_prequant(xq, p4, bias, out);
                } else {
                    let mut xq_tmp = QuantizedActivationsI8::default();
                    linear_q4_packed_batch(x, seq_len, p4, bias, out, &mut xq_tmp);
                }
            }
            Q4Storage::Raw { scales, packed } => {
                linear_q4_group_batch_prequant(
                    x, self.cols, xq, packed, scales, self.rows, bias, out, false, scratch,
                );
            }
        }
    }
}

// --------------------------------------------------------------------------- Q8Linear & QuantLinear

/// Maximum column width quantized on the stack during [`Q8Linear::linear_vec`] before falling
/// back to a temporary heap vector (avoids heap allocations for all standard edge layers).
const Q8_STACK_BUF: usize = 4096;

/// Prepares per-token symmetric INT8 activations in [`QuantizedActivationsI8`] for shared
/// batched W8A8 [`Q8Linear::linear_batch_prequant`] projections (`Q`/`K`/`V`, `Gate`/`Up`).
///
/// Stores `group_size = in_dim`, `data` (`[seq_len, in_dim]`), and `scales` (`[seq_len]`) when
/// `in_dim >= 16 && in_dim % 16 == 0`, otherwise records shape metadata and clears quantized
/// buffers for the FP32×INT8 fallback path.
#[inline]
pub fn prepare_q8_batch_activations_i8(
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
    dst: &mut QuantizedActivationsI8,
) {
    dst.t_len = seq_len;
    dst.in_dim = in_dim;
    dst.group_size = in_dim;
    dst.sums8.clear();
    if seq_len >= 1 && in_dim >= 16 && in_dim.is_multiple_of(16) {
        dst.data.resize(seq_len * in_dim, 0);
        dst.scales.resize(seq_len, 0.0);
        for t in 0..seq_len {
            let x_row = &x[t * in_dim..(t + 1) * in_dim];
            let q_row = &mut dst.data[t * in_dim..(t + 1) * in_dim];
            dst.scales[t] = quantize_vec_i8(x_row, q_row);
        }
    } else {
        dst.data.clear();
        dst.scales.clear();
    }
}

/// Symmetric per-channel signed 8-bit linear weight matrix (`val = q * scale`).
///
/// Automatically dispatches to W8A8 dynamic `i8 × i8 -> i32` microkernels
/// ([`linear_q8_i8_vec`] / [`linear_q8_i8_batch_prequant`]) whenever `cols >= 16` and
/// `cols % 16 == 0`, accelerating both native CPUs (ARM64 SDOT / x86 AVX2) and baseline
/// `wasm32+simd128` (`i16x8_extmul`), and falls back cleanly to per-channel FP32×INT8
/// ([`linear_q8_per_channel_vec`] / [`linear_q8_per_channel_batch_with_scratch`]) otherwise.
#[derive(Debug, Clone)]
pub struct Q8Linear {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    data: Vec<i8>,
}

impl Q8Linear {
    /// Reads a symmetric per-channel INT8 matrix with `f16` scales (`[rows]`) followed by
    /// row-major signed `i8` weights (`[rows, cols]`) from `r`.
    pub fn from_reader_f16_scales(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        let len = rows.checked_mul(cols).ok_or("q8: matrix length overflow")?;
        let scales = r.vec_f16_as_f32(rows)?;
        let raw = r.take(len)?;
        let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
        Ok(Self {
            rows,
            cols,
            scales,
            data,
        })
    }

    /// Reads a symmetric per-channel INT8 matrix with `f32` scales (`[rows]`) followed by
    /// row-major signed `i8` weights (`[rows, cols]`) from `r`.
    pub fn from_reader_f32_scales(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        let len = rows.checked_mul(cols).ok_or("q8: matrix length overflow")?;
        let scales = r.vec_f32(rows)?;
        let raw = r.take(len)?;
        let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
        Ok(Self {
            rows,
            cols,
            scales,
            data,
        })
    }

    /// Constructs a [`Q8Linear`] from validated in-memory per-channel `scales` and `data`.
    pub fn from_parts(
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        data: Vec<i8>,
    ) -> Result<Self, &'static str> {
        let expected = rows.checked_mul(cols).ok_or("q8: matrix length overflow")?;
        if scales.len() != rows || data.len() != expected {
            return Err("q8: weight or scale length mismatch");
        }
        Ok(Self {
            rows,
            cols,
            scales,
            data,
        })
    }

    /// Output dimension (number of weight rows).
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input dimension (number of weight columns).
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns `true` when this matrix uses the W8A8 dynamic INT8×INT8 kernel
    /// (`cols >= 16 && cols % 16 == 0`).
    #[inline]
    #[must_use]
    pub const fn uses_w8a8(&self) -> bool {
        self.cols >= 16 && self.cols.is_multiple_of(16)
    }

    /// Per-row dequantization scales (`[rows]`).
    #[inline]
    #[must_use]
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Row-major quantized INT8 weights (`[rows, cols]`).
    #[inline]
    #[must_use]
    pub fn data(&self) -> &[i8] {
        &self.data
    }

    /// Dequantizes a single row `row` into `dst[..self.cols()]`.
    #[inline]
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        dequant_row_q8(
            &self.data[row * self.cols..(row + 1) * self.cols],
            self.scales[row],
            dst,
        );
    }

    /// Pre-quantizes `x[seq_len, cols]` into `dst` for reuse across multiple W8A8 projections.
    #[inline]
    pub fn prepare_batch_activations_i8(
        &self,
        x: &[f32],
        seq_len: usize,
        dst: &mut QuantizedActivationsI8,
    ) {
        prepare_q8_batch_activations_i8(x, seq_len, self.cols, dst);
    }

    /// Single-vector linear projection: `out[r] = dot(x, W[r]) + bias[r]`.
    #[inline]
    pub fn linear_vec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        if self.uses_w8a8() {
            if self.cols <= Q8_STACK_BUF {
                let mut x_q = [0i8; Q8_STACK_BUF];
                linear_q8_i8_vec(
                    &self.data,
                    &self.scales,
                    x,
                    &mut x_q[..self.cols],
                    bias,
                    self.rows,
                    self.cols,
                    out,
                );
            } else {
                let mut x_q = vec![0i8; self.cols];
                linear_q8_i8_vec(
                    &self.data,
                    &self.scales,
                    x,
                    &mut x_q,
                    bias,
                    self.rows,
                    self.cols,
                    out,
                );
            }
        } else {
            linear_q8_per_channel_vec(x, self.cols, &self.data, &self.scales, self.rows, bias, out);
        }
    }

    /// Single-vector linear projection reusing pre-quantized per-token activations `xq`.
    #[inline]
    pub fn linear_vec_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        if self.uses_w8a8()
            && xq.t_len >= 1
            && xq.in_dim == self.cols
            && xq.group_size == self.cols
            && xq.data.len() >= self.cols
            && !xq.scales.is_empty()
        {
            linear_q8_i8_vec_prequant(
                &self.data,
                &self.scales,
                &xq.data[..self.cols],
                xq.scales[0],
                bias,
                self.rows,
                self.cols,
                out,
            );
        } else {
            self.linear_vec(x, bias, out);
        }
    }

    /// Batched linear projection over `seq_len` rows with caller-reused `scratch`.
    #[inline]
    pub fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        if seq_len == 0 || self.rows == 0 || self.cols == 0 {
            return;
        }
        if seq_len == 1 {
            self.linear_vec(x, bias, out);
            return;
        }
        if self.uses_w8a8() {
            let mut xq = QuantizedActivationsI8::default();
            self.linear_batch_with_xq(x, seq_len, bias, out, &mut xq, scratch);
        } else {
            linear_q8_per_channel_batch_with_scratch(
                x,
                self.cols,
                seq_len,
                self.cols,
                &self.data,
                &self.scales,
                self.rows,
                bias,
                out,
                false,
                scratch,
            );
        }
    }

    /// Batched linear projection over `seq_len` rows reusing caller-owned `xq_scratch`
    /// (zero per-call activation buffer allocation on W8A8 weights) and `scratch`.
    #[inline]
    pub fn linear_batch_with_xq(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        xq_scratch: &mut QuantizedActivationsI8,
        scratch: &mut Vec<f32>,
    ) {
        if seq_len == 0 || self.rows == 0 || self.cols == 0 {
            return;
        }
        if seq_len == 1 {
            self.linear_vec(x, bias, out);
            return;
        }
        if self.uses_w8a8() {
            prepare_q8_batch_activations_i8(x, seq_len, self.cols, xq_scratch);
            linear_q8_i8_batch_prequant(
                &self.data,
                &self.scales,
                &xq_scratch.data[..seq_len * self.cols],
                &xq_scratch.scales[..seq_len],
                seq_len,
                self.rows,
                self.cols,
                out,
            );
            if let Some(b) = bias {
                let b_row = &b[..self.rows];
                for t in 0..seq_len {
                    add_slice_f32(&mut out[t * self.rows..(t + 1) * self.rows], b_row);
                }
            }
        } else {
            linear_q8_per_channel_batch_with_scratch(
                x,
                self.cols,
                seq_len,
                self.cols,
                &self.data,
                &self.scales,
                self.rows,
                bias,
                out,
                false,
                scratch,
            );
        }
    }

    /// Batched linear projection reusing pre-quantized activations `xq` (populated by
    /// [`prepare_q8_batch_activations_i8`] / [`QuantLinear::prepare_batch_activations_i8`])
    /// and caller-reused `scratch`.
    #[inline]
    pub fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        let seq_len = xq.t_len;
        if seq_len == 0 || self.rows == 0 || self.cols == 0 {
            return;
        }
        if self.uses_w8a8() {
            if xq.in_dim == self.cols
                && xq.group_size == self.cols
                && xq.data.len() >= seq_len * self.cols
                && xq.scales.len() >= seq_len
            {
                if seq_len == 1 {
                    linear_q8_i8_vec_prequant(
                        &self.data,
                        &self.scales,
                        &xq.data[..self.cols],
                        xq.scales[0],
                        bias,
                        self.rows,
                        self.cols,
                        out,
                    );
                } else {
                    linear_q8_i8_batch_prequant(
                        &self.data,
                        &self.scales,
                        &xq.data[..seq_len * self.cols],
                        &xq.scales[..seq_len],
                        seq_len,
                        self.rows,
                        self.cols,
                        out,
                    );
                    if let Some(b) = bias {
                        let b_row = &b[..self.rows];
                        for t in 0..seq_len {
                            add_slice_f32(&mut out[t * self.rows..(t + 1) * self.rows], b_row);
                        }
                    }
                }
            } else {
                let mut xq_tmp = QuantizedActivationsI8::default();
                self.linear_batch_with_xq(x, seq_len, bias, out, &mut xq_tmp, scratch);
            }
        } else {
            linear_q8_per_channel_batch_with_scratch(
                x,
                self.cols,
                seq_len,
                self.cols,
                &self.data,
                &self.scales,
                self.rows,
                bias,
                out,
                false,
                scratch,
            );
        }
    }

    /// Single-vector FP32-activation × INT8-weight projection (bypasses dynamic INT8 activation
    /// quantization for outlier-heavy inputs such as GeGLU/SwiGLU down-projections).
    #[inline]
    pub fn linear_vec_f32_act(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        linear_q8_per_channel_vec(x, self.cols, &self.data, &self.scales, self.rows, bias, out);
    }

    /// Batched FP32-activation × INT8-weight projection (bypasses dynamic INT8 activation
    /// quantization for outlier-heavy inputs such as GeGLU/SwiGLU down-projections).
    #[inline]
    pub fn linear_batch_f32_act(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        if seq_len == 0 || self.rows == 0 || self.cols == 0 {
            return;
        }
        if seq_len == 1 {
            self.linear_vec_f32_act(x, bias, out);
            return;
        }
        linear_q8_per_channel_batch_with_scratch(
            x,
            self.cols,
            seq_len,
            self.cols,
            &self.data,
            &self.scales,
            self.rows,
            bias,
            out,
            false,
            scratch,
        );
    }
}

/// Unified quantized linear weight matrix supporting both group-quantized 4-bit
/// ([`Q4Linear`]) and symmetric per-channel 8-bit ([`Q8Linear`]) storage.
#[derive(Debug, Clone)]
pub enum QuantLinear {
    /// Group-quantized signed 4-bit linear weights.
    Q4(Q4Linear),
    /// Symmetric per-channel signed 8-bit linear weights.
    Q8(Q8Linear),
}

impl QuantLinear {
    /// Reads a group-quantized Q4 linear weight matrix from `r`.
    #[inline]
    pub fn from_reader_q4(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
        group_size: usize,
        pack_decode: bool,
    ) -> Result<Self, &'static str> {
        Ok(Self::Q4(Q4Linear::from_reader(
            r,
            rows,
            cols,
            group_size,
            pack_decode,
        )?))
    }

    /// Reads a symmetric per-channel Q8 linear weight matrix (`f16` scales) from `r`.
    #[inline]
    pub fn from_reader_q8_f16(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        Ok(Self::Q8(Q8Linear::from_reader_f16_scales(r, rows, cols)?))
    }

    /// Reads a symmetric per-channel Q8 linear weight matrix (`f32` scales) from `r`.
    #[inline]
    pub fn from_reader_q8_f32(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        Ok(Self::Q8(Q8Linear::from_reader_f32_scales(r, rows, cols)?))
    }

    /// Output dimension (number of weight rows).
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            Self::Q4(m) => m.rows(),
            Self::Q8(m) => m.rows(),
        }
    }

    /// Input dimension (number of weight columns).
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            Self::Q4(m) => m.cols(),
            Self::Q8(m) => m.cols(),
        }
    }

    /// Returns `true` if backed by [`Q4Linear`].
    #[inline]
    #[must_use]
    pub const fn is_q4(&self) -> bool {
        matches!(self, Self::Q4(_))
    }

    /// Returns `true` if backed by [`Q8Linear`].
    #[inline]
    #[must_use]
    pub const fn is_q8(&self) -> bool {
        matches!(self, Self::Q8(_))
    }

    /// Dequantizes a single row `row` into `dst[..self.cols()]`.
    #[inline]
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Q4(m) => m.dequant_row(row, dst),
            Self::Q8(m) => m.dequant_row(row, dst),
        }
    }

    /// Pre-quantizes batched activations `x[seq_len, cols]` into `dst` matching this matrix's
    /// quantization scheme (group-quantized for Q4, per-token symmetric INT8 for W8A8 Q8) so
    /// shared projections (`Q`/`K`/`V`, `Gate`/`Up`) quantize `x` only once.
    #[inline]
    pub fn prepare_batch_activations_i8(
        &self,
        x: &[f32],
        seq_len: usize,
        dst: &mut QuantizedActivationsI8,
    ) {
        match self {
            Self::Q4(m) => {
                prepare_q4_batch_activations_i8(x, m.cols(), seq_len, m.cols(), m.group_size(), dst)
            }
            Self::Q8(m) => m.prepare_batch_activations_i8(x, seq_len, dst),
        }
    }

    /// Single-vector linear projection: `out[r] = dot(x, W[r]) + bias[r]`.
    #[inline]
    pub fn linear_vec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        match self {
            Self::Q4(m) => m.linear_vec(x, bias, out),
            Self::Q8(m) => m.linear_vec(x, bias, out),
        }
    }

    /// Single-vector linear projection reusing pre-quantized activations `xq`.
    #[inline]
    pub fn linear_vec_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        match self {
            Self::Q4(m) => m.linear_vec_prequant(x, xq, bias, out),
            Self::Q8(m) => m.linear_vec_prequant(x, xq, bias, out),
        }
    }

    /// Batched linear projection over `seq_len` rows with caller-reused `scratch`.
    #[inline]
    pub fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Q4(m) => m.linear_batch(x, seq_len, bias, out, scratch),
            Self::Q8(m) => m.linear_batch(x, seq_len, bias, out, scratch),
        }
    }

    /// Batched linear projection over `seq_len` rows reusing caller-owned `xq_scratch`
    /// and `scratch`.
    #[inline]
    pub fn linear_batch_with_xq(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        xq_scratch: &mut QuantizedActivationsI8,
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Q4(m) => m.linear_batch_with_xq(x, seq_len, bias, out, xq_scratch, scratch),
            Self::Q8(m) => m.linear_batch_with_xq(x, seq_len, bias, out, xq_scratch, scratch),
        }
    }

    /// Batched linear projection reusing pre-quantized activations `xq` and caller-reused
    /// `scratch`.
    #[inline]
    pub fn linear_batch_prequant(
        &self,
        x: &[f32],
        xq: &QuantizedActivationsI8,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Q4(m) => m.linear_batch_prequant(x, xq, bias, out, scratch),
            Self::Q8(m) => m.linear_batch_prequant(x, xq, bias, out, scratch),
        }
    }

    /// Single-vector linear projection preserving FP32 activations on [`QuantLinear::Q8`]
    /// weights (useful for outlier-heavy inputs such as GeGLU/SwiGLU down-projections).
    #[inline]
    pub fn linear_vec_f32_act(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        match self {
            Self::Q4(m) => m.linear_vec(x, bias, out),
            Self::Q8(m) => m.linear_vec_f32_act(x, bias, out),
        }
    }

    /// Batched linear projection preserving FP32 activations on [`QuantLinear::Q8`] weights
    /// (useful for outlier-heavy inputs such as GeGLU/SwiGLU down-projections).
    #[inline]
    pub fn linear_batch_f32_act(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        xq_scratch: &mut QuantizedActivationsI8,
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Q4(m) => m.linear_batch_with_xq(x, seq_len, bias, out, xq_scratch, scratch),
            Self::Q8(m) => m.linear_batch_f32_act(x, seq_len, bias, out, scratch),
        }
    }
}

// --------------------------------------------------------------------------- Conv2dLayer

/// Pre-packed or raw FP32 convolution weight storage for [`Conv2dLayer`].
#[derive(Debug, Clone)]
pub enum ConvWeight {
    /// Raw OIHW FP32 weights (`[out_c, in_c / groups, k_h, k_w]`).
    Unpacked(Vec<f32>),
    /// Pre-packed 8-wide RHS panels for `1×1` pointwise convolution (`s=1, p=0, d=1, g=1`).
    Pointwise1x1(Vec<f32>),
    /// Pre-packed Winograd `F(2×2, 3×3)` filter tiles (`s=1, p=1, d=1, g=1`, `in_c >= 8`, `out_c >= 8`).
    Winograd3x3(Vec<f32>),
}

/// 2D convolution layer with automatic load-time `1×1` pointwise and Winograd `3×3` filter
/// prepacking and fused epilogue activations.
#[derive(Debug, Clone)]
pub struct Conv2dLayer {
    weight: ConvWeight,
    bias: Option<Vec<f32>>,
    params: Conv2dParams,
}

impl Conv2dLayer {
    /// Builds a [`Conv2dLayer`] from raw OIHW FP32 weights, optional bias, and static
    /// [`Conv2dParams`] (`in_h` and `in_w` may be `0` and are supplied at inference time).
    ///
    /// Automatically prepacks:
    /// - `1×1`, stride `1`, pad `0`, dilation `1`, groups `1` -> [`ConvWeight::Pointwise1x1`]
    /// - `3×3`, stride `1`, pad `1`, dilation `1`, groups `1`, `in_c >= 8`, `out_c >= 8`
    ///   -> [`ConvWeight::Winograd3x3`]
    #[must_use]
    pub fn new(raw_weight: Vec<f32>, bias: Option<Vec<f32>>, params: Conv2dParams) -> Self {
        let in_c = params.in_channels;
        let out_c = params.out_channels;
        let unit_dilation = params.dilation_h == 1 && params.dilation_w == 1;
        let unit_stride = params.stride_h == 1 && params.stride_w == 1;
        let weight = if params.groups == 1
            && unit_dilation
            && unit_stride
            && params.kernel_h == 1
            && params.kernel_w == 1
            && params.pad_h == 0
            && params.pad_w == 0
        {
            let mut packed = vec![0.0f32; packed_rhs_len(out_c, in_c)];
            prepack_conv2d_1x1_weight(&raw_weight, out_c, in_c, &mut packed);
            ConvWeight::Pointwise1x1(packed)
        } else if params.groups == 1
            && unit_dilation
            && unit_stride
            && params.kernel_h == 3
            && params.kernel_w == 3
            && params.pad_h == 1
            && params.pad_w == 1
            && in_c >= 8
            && out_c >= 8
        {
            let mut packed = vec![0.0f32; winograd_3x3_packed_filter_len(out_c, in_c)];
            prepack_winograd_3x3_filter(&raw_weight, out_c, in_c, &mut packed);
            ConvWeight::Winograd3x3(packed)
        } else {
            ConvWeight::Unpacked(raw_weight)
        };
        Self {
            weight,
            bias,
            params,
        }
    }

    /// Convenience constructor for symmetric square-kernel convolutions with unit dilation.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_square(
        raw_weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        groups: usize,
    ) -> Self {
        Self::new(
            raw_weight,
            bias,
            Conv2dParams {
                in_channels,
                out_channels,
                in_h: 0,
                in_w: 0,
                kernel_h: kernel,
                kernel_w: kernel,
                stride_h: stride,
                stride_w: stride,
                pad_h: pad,
                pad_w: pad,
                dilation_h: 1,
                dilation_w: 1,
                groups,
            },
        )
    }

    /// Input channels.
    #[inline]
    #[must_use]
    pub const fn in_channels(&self) -> usize {
        self.params.in_channels
    }

    /// Output channels.
    #[inline]
    #[must_use]
    pub const fn out_channels(&self) -> usize {
        self.params.out_channels
    }

    /// Returns a [`Conv2dParams`] copy populated with the given spatial input dimensions.
    #[inline]
    #[must_use]
    pub const fn params_for(&self, in_h: usize, in_w: usize) -> Conv2dParams {
        Conv2dParams {
            in_h,
            in_w,
            ..self.params
        }
    }

    /// Runs the convolution into caller-owned `out` (resized to `out_c * oh * ow`) using
    /// caller-reused `scratch`, returning `(out_h, out_w)`.
    pub fn forward_into(
        &self,
        x: &[f32],
        in_h: usize,
        in_w: usize,
        act: EpilogueAct,
        out: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> (usize, usize) {
        let p = self.params_for(in_h, in_w);
        let (oh, ow) = p.out_hw();
        let need = p.out_channels * oh * ow;
        out.resize(need, 0.0);
        match &self.weight {
            ConvWeight::Pointwise1x1(pw) => {
                conv2d_1x1_prepacked_fused(
                    x,
                    pw,
                    self.bias.as_deref(),
                    p.in_channels,
                    p.out_channels,
                    oh * ow,
                    act,
                    &mut out[..need],
                    scratch,
                );
            }
            ConvWeight::Winograd3x3(pw) => {
                conv2d_winograd_3x3_prepacked(
                    x,
                    pw,
                    self.bias.as_deref(),
                    p.in_channels,
                    p.out_channels,
                    in_h,
                    in_w,
                    act,
                    &mut out[..need],
                    scratch,
                );
            }
            ConvWeight::Unpacked(w) => {
                conv2d_f32_fused(
                    x,
                    w,
                    self.bias.as_deref(),
                    p,
                    act,
                    &mut out[..need],
                    scratch,
                );
            }
        }
        (oh, ow)
    }

    /// Runs the convolution into a newly allocated buffer, returning `(out, out_h, out_w)`.
    #[must_use]
    pub fn forward(
        &self,
        x: &[f32],
        in_h: usize,
        in_w: usize,
        act: EpilogueAct,
        scratch: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (oh, ow) = self.forward_into(x, in_h, in_w, act, &mut out, scratch);
        (out, oh, ow)
    }
}

// --------------------------------------------------------------------------- Sampling & PRNG

/// Deterministic SplitMix64 PRNG producing uniform `f32` values in `[0.0, 1.0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new SplitMix64 generator initialized from `seed`.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    /// Advances the state and returns the next pseudorandom `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)` with 24-bit mantissa precision.
    #[inline]
    pub fn next_u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
    }
}

/// Top-K / Top-P nucleus sampling hyperparameters for [`sample_logits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleParams {
    /// Softmax temperature (`<= 1e-6` selects greedy argmax).
    pub temperature: f32,
    /// Top-K truncation (`0` disables top-k truncation; `1` selects greedy argmax).
    pub top_k: usize,
    /// Nucleus cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
        }
    }
}

/// Samples a token index from `logits` using [`SampleParams`] and [`SplitMix64`].
#[inline]
#[must_use]
pub fn sample_logits(logits: &[f32], params: &SampleParams, rng: &mut SplitMix64) -> usize {
    sample_top_k_top_p(
        logits,
        params.temperature,
        params.top_k,
        params.top_p,
        rng.next_u01(),
    )
}

// --------------------------------------------------------------------------- JSON Escaping

/// Appends `s` to `out` with RFC 8259 JSON string escaping (without surrounding quotes).
pub fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let code = c as usize;
                out.push_str("\\u00");
                out.push(HEX[(code >> 4) & 0xF] as char);
                out.push(HEX[code & 0xF] as char);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::f32_to_f16;
    use crate::quant::prepare_q4_activations_i8;

    #[test]
    fn q4_linear_from_reader_and_forward_match_reference() -> Result<(), &'static str> {
        let rows = 7usize; // exercises non-multiple-of-4 tail block
        let cols = 64usize;
        let group = 64usize;
        let mut buf = Vec::new();
        for r in 0..rows {
            let sc = 0.05 * (r as f32 + 1.0);
            buf.extend_from_slice(&f32_to_f16(sc).to_le_bytes());
        }
        for r in 0..rows {
            for b in 0..(cols / 2) {
                let lo = ((r * 3 + b * 2) % 15) as u8;
                let hi = ((r * 5 + b * 2 + 1) % 15) as u8;
                buf.push(lo | (hi << 4));
            }
        }
        let mut rdr = BinaryReader::new(&buf);
        // Even with pack_decode=false, Q4Linear always uses zero-duplicate PackedQ4Rhs when valid.
        let q4 = Q4Linear::from_reader(&mut rdr, rows, cols, group, false)?;
        assert!(q4.is_packed());
        assert_eq!(q4.rows(), rows);
        assert_eq!(q4.cols(), cols);
        assert_eq!(q4.group_size(), group);

        let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.1 - 0.3).collect();
        let seq_len = 5usize;
        let x_batch: Vec<f32> = (0..seq_len * cols)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.17)
            .collect();
        let x = &x_batch[..cols];

        let mut xq_vec = QuantizedActivationsI8::default();
        prepare_q4_activations_i8(x, cols, 1, cols, group, &mut xq_vec);

        let mut out_vec = vec![0.0f32; rows];
        let mut out_pre = vec![0.0f32; rows];
        let mut out_batch1 = vec![0.0f32; rows];
        let mut scratch = Vec::new();
        q4.linear_vec(x, Some(&bias), &mut out_vec);
        q4.linear_vec_prequant(x, &xq_vec, Some(&bias), &mut out_pre);
        q4.linear_batch(x, 1, Some(&bias), &mut out_batch1, &mut scratch);

        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            q4.dequant_row(r, &mut row_f32);
            let ref_val: f32 = row_f32.iter().zip(x).map(|(w, xv)| w * xv).sum::<f32>() + bias[r];
            assert!((out_vec[r] - ref_val).abs() < 1e-4);
            assert!((out_pre[r] - ref_val).abs() < 1e-4);
            assert!((out_batch1[r] - ref_val).abs() < 1e-4);
        }

        // Batched parity across linear_batch, linear_batch_with_xq, and linear_batch_prequant
        // with BOTH prepare_q4_batch_activations_i8 (quantize_activations_group_i8) and
        // legacy prepare_q4_activations_i8.
        let mut xq_batch = QuantizedActivationsI8::default();
        prepare_q4_batch_activations_i8(&x_batch, cols, seq_len, cols, group, &mut xq_batch);
        let mut xq_legacy = QuantizedActivationsI8::default();
        prepare_q4_activations_i8(&x_batch, cols, seq_len, cols, group, &mut xq_legacy);

        let mut out_b = vec![0.0f32; seq_len * rows];
        let mut out_bxq = vec![0.0f32; seq_len * rows];
        let mut out_bp = vec![0.0f32; seq_len * rows];
        let mut out_bl = vec![0.0f32; seq_len * rows];
        let mut xq_scratch = QuantizedActivationsI8::default();
        q4.linear_batch(&x_batch, seq_len, Some(&bias), &mut out_b, &mut scratch);
        q4.linear_batch_with_xq(
            &x_batch,
            seq_len,
            Some(&bias),
            &mut out_bxq,
            &mut xq_scratch,
            &mut scratch,
        );
        q4.linear_batch_prequant(&x_batch, &xq_batch, Some(&bias), &mut out_bp, &mut scratch);
        q4.linear_batch_prequant(&x_batch, &xq_legacy, Some(&bias), &mut out_bl, &mut scratch);

        assert_eq!(out_b, out_bxq);
        assert_eq!(out_b, out_bp);
        assert_eq!(out_b, out_bl);

        let mut ref_batch = vec![0.0f32; seq_len * rows];
        for t in 0..seq_len {
            let xt = &x_batch[t * cols..(t + 1) * cols];
            for r in 0..rows {
                q4.dequant_row(r, &mut row_f32);
                ref_batch[t * rows + r] =
                    row_f32.iter().zip(xt).map(|(w, xv)| w * xv).sum::<f32>() + bias[r];
            }
        }
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in out_bp.iter().zip(&ref_batch) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos > 0.999, "packed Q4 batch cosine too low: {cos}");

        // Raw fallback mode (cols not divisible by group_size)
        let (r_raw, c_raw, g_raw) = (5usize, 20usize, 64usize);
        let mut raw_buf = Vec::new();
        for r in 0..r_raw {
            raw_buf.extend_from_slice(&f32_to_f16(0.1 * (r as f32 + 1.0)).to_le_bytes());
        }
        raw_buf.extend(std::iter::repeat_n(0x97u8, r_raw * (c_raw / 2)));
        let mut rdr_raw = BinaryReader::new(&raw_buf);
        let q4_raw = Q4Linear::from_reader(&mut rdr_raw, r_raw, c_raw, g_raw, true)?;
        assert!(!q4_raw.is_packed());
        let x_raw: Vec<f32> = (0..3 * c_raw).map(|i| (i as f32 - 20.0) * 0.05).collect();
        let mut xq_raw = QuantizedActivationsI8::default();
        prepare_q4_batch_activations_i8(&x_raw, c_raw, 3, c_raw, g_raw, &mut xq_raw);
        let mut out_raw_b = vec![0.0f32; 3 * r_raw];
        let mut out_raw_p = vec![0.0f32; 3 * r_raw];
        q4_raw.linear_batch(&x_raw, 3, None, &mut out_raw_b, &mut scratch);
        q4_raw.linear_batch_prequant(&x_raw, &xq_raw, None, &mut out_raw_p, &mut scratch);
        assert_eq!(out_raw_b, out_raw_p);
        Ok(())
    }

    #[test]
    fn conv2d_layer_auto_prepacks_1x1_and_winograd_3x3() {
        let mut scratch = Vec::new();
        // 1x1 pointwise -> Pointwise1x1
        let w1: Vec<f32> = (0..8 * 8).map(|i| (i as f32) * 0.01 - 0.2).collect();
        let b1 = vec![0.1f32; 8];
        let c1 = Conv2dLayer::from_square(w1.clone(), Some(b1.clone()), 8, 8, 1, 1, 0, 1);
        assert!(matches!(c1.weight, ConvWeight::Pointwise1x1(_)));
        let x: Vec<f32> = (0..8 * 4 * 4).map(|i| (i % 9) as f32 * 0.1).collect();
        let (y1, oh1, ow1) = c1.forward(&x, 4, 4, EpilogueAct::Relu, &mut scratch);
        assert_eq!((oh1, ow1), (4, 4));
        let mut ref1 = vec![0.0f32; y1.len()];
        conv2d_f32_fused(
            &x,
            &w1,
            Some(&b1),
            c1.params_for(4, 4),
            EpilogueAct::Relu,
            &mut ref1,
            &mut scratch,
        );
        for (a, b) in y1.iter().zip(&ref1) {
            assert!((a - b).abs() < 1e-4);
        }

        // 3x3 s1 p1 in_c>=8 out_c>=8 -> Winograd3x3
        let w3: Vec<f32> = (0..8 * 8 * 9)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();
        let b3 = vec![0.05f32; 8];
        let c3 = Conv2dLayer::from_square(w3.clone(), Some(b3.clone()), 8, 8, 3, 1, 1, 1);
        assert!(matches!(c3.weight, ConvWeight::Winograd3x3(_)));
        let (y3, oh3, ow3) = c3.forward(&x, 4, 4, EpilogueAct::None, &mut scratch);
        assert_eq!((oh3, ow3), (4, 4));
        let mut ref3 = vec![0.0f32; y3.len()];
        conv2d_f32_fused(
            &x,
            &w3,
            Some(&b3),
            c3.params_for(4, 4),
            EpilogueAct::None,
            &mut ref3,
            &mut scratch,
        );
        for (a, b) in y3.iter().zip(&ref3) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn splitmix_sampling_and_json_escape() {
        let mut rng = SplitMix64::new(42);
        for _ in 0..64 {
            let u = rng.next_u01();
            assert!((0.0..1.0).contains(&u));
        }
        let greedy = SampleParams::default();
        assert_eq!(sample_logits(&[-1.0, 4.5, 2.0], &greedy, &mut rng), 1);

        let mut s = String::new();
        push_json_escaped(&mut s, "a\"b\\c\n\r\t\x01");
        assert_eq!(s, "a\\\"b\\\\c\\n\\r\\t\\u0001");
    }

    #[test]
    fn q8_and_quant_linear_w8a8_sdot_and_fallback_parity() -> Result<(), &'static str> {
        let rows = 13usize;
        let cols = 64usize;
        let seq_len = 7usize;

        // Build binary buffer with f16 scales + i8 payload
        let mut buf_f16 = Vec::new();
        let mut buf_f32 = Vec::new();
        for r in 0..rows {
            let sc = 0.02 * (r as f32 + 1.0);
            buf_f16.extend_from_slice(&f32_to_f16(sc).to_le_bytes());
            buf_f32.extend_from_slice(&sc.to_le_bytes());
        }
        let mut raw_i8 = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let q = (((r * 17 + c * 11) % 241) as i32 - 120) as i8;
                raw_i8.push(q);
                buf_f16.push(q as u8);
                buf_f32.push(q as u8);
            }
        }

        let mut r16 = BinaryReader::new(&buf_f16);
        let q8 = Q8Linear::from_reader_f16_scales(&mut r16, rows, cols)?;
        assert!(q8.uses_w8a8());
        assert_eq!(q8.rows(), rows);
        assert_eq!(q8.cols(), cols);

        let mut r32 = BinaryReader::new(&buf_f32);
        let q8_f32 = Q8Linear::from_reader_f32_scales(&mut r32, rows, cols)?;
        assert_eq!(q8_f32.data(), &raw_i8);

        let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.15 - 0.5).collect();
        let x_batch: Vec<f32> = (0..seq_len * cols)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.13)
            .collect();
        let x0 = &x_batch[..cols];

        let mut scratch = Vec::new();
        let mut ref_batch = vec![0.0f32; seq_len * rows];
        linear_q8_per_channel_batch_with_scratch(
            &x_batch,
            cols,
            seq_len,
            cols,
            q8.data(),
            q8.scales(),
            rows,
            Some(&bias),
            &mut ref_batch,
            false,
            &mut scratch,
        );

        let ql = QuantLinear::Q8(q8);
        assert!(ql.is_q8());
        assert!(!ql.is_q4());

        let mut out_vec = vec![0.0f32; rows];
        let mut out_vec_pre = vec![0.0f32; rows];
        let mut out_b = vec![0.0f32; seq_len * rows];
        let mut out_bxq = vec![0.0f32; seq_len * rows];
        let mut out_bp = vec![0.0f32; seq_len * rows];
        let mut xq_scratch = QuantizedActivationsI8::default();
        let mut xq_pre = QuantizedActivationsI8::default();

        ql.prepare_batch_activations_i8(&x_batch, seq_len, &mut xq_pre);
        ql.linear_vec(x0, Some(&bias), &mut out_vec);
        ql.linear_vec_prequant(x0, &xq_pre, Some(&bias), &mut out_vec_pre);
        ql.linear_batch(&x_batch, seq_len, Some(&bias), &mut out_b, &mut scratch);
        ql.linear_batch_with_xq(
            &x_batch,
            seq_len,
            Some(&bias),
            &mut out_bxq,
            &mut xq_scratch,
            &mut scratch,
        );
        ql.linear_batch_prequant(&x_batch, &xq_pre, Some(&bias), &mut out_bp, &mut scratch);

        assert_eq!(out_vec, out_vec_pre);
        assert_eq!(out_b, out_bxq);
        assert_eq!(out_b, out_bp);
        for r in 0..rows {
            assert!((out_vec[r] - out_b[r]).abs() < 1e-5);
        }

        // Verify W8A8 SDOT cosine > 0.999 vs FP32xINT8 reference
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in out_bp.iter().zip(&ref_batch) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            cos > 0.999,
            "W8A8 SDOT Q8Linear batch cosine too low: {cos}"
        );

        // dequant_row parity
        let mut row_f32 = vec![0.0f32; cols];
        ql.dequant_row(3, &mut row_f32);
        let dot_ref: f32 = row_f32.iter().zip(x0).map(|(w, xv)| w * xv).sum::<f32>() + bias[3];
        assert!((dot_ref - ref_batch[3]).abs() < 1e-4);

        // Fallback path when cols % 16 != 0
        let (r_fb, c_fb) = (5usize, 12usize);
        let mut fb_buf = Vec::new();
        for r in 0..r_fb {
            fb_buf.extend_from_slice(&(0.05 * (r as f32 + 1.0)).to_le_bytes());
        }
        for i in 0..r_fb * c_fb {
            fb_buf.push((((i * 7) % 200) as i32 - 100) as i8 as u8);
        }
        let mut r_fb_rdr = BinaryReader::new(&fb_buf);
        let q8_fb = Q8Linear::from_reader_f32_scales(&mut r_fb_rdr, r_fb, c_fb)?;
        assert!(!q8_fb.uses_w8a8());
        let x_fb: Vec<f32> = (0..4 * c_fb).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let mut out_fb = vec![0.0f32; 4 * r_fb];
        let mut ref_fb = vec![0.0f32; 4 * r_fb];
        q8_fb.linear_batch(&x_fb, 4, None, &mut out_fb, &mut scratch);
        linear_q8_per_channel_batch_with_scratch(
            &x_fb,
            c_fb,
            4,
            c_fb,
            q8_fb.data(),
            q8_fb.scales(),
            r_fb,
            None,
            &mut ref_fb,
            false,
            &mut scratch,
        );
        assert_eq!(out_fb, ref_fb);

        // FP32-activation bypass matches FP32xINT8 reference exactly even under severe outliers
        let q8_ref = match &ql {
            QuantLinear::Q8(m) => m,
            QuantLinear::Q4(_) => return Err("expected Q8Linear"),
        };
        let mut x_outlier = x_batch.clone();
        x_outlier[0] = 250.0;
        x_outlier[cols + 3] = -300.0;
        let mut ref_out_vec = vec![0.0f32; rows];
        let mut f32_out_vec = vec![0.0f32; rows];
        let mut ref_out_batch = vec![0.0f32; seq_len * rows];
        let mut f32_out_batch = vec![0.0f32; seq_len * rows];
        linear_q8_per_channel_vec(
            &x_outlier[..cols],
            cols,
            q8_ref.data(),
            q8_ref.scales(),
            rows,
            Some(&bias),
            &mut ref_out_vec,
        );
        ql.linear_vec_f32_act(&x_outlier[..cols], Some(&bias), &mut f32_out_vec);
        assert_eq!(f32_out_vec, ref_out_vec);

        linear_q8_per_channel_batch_with_scratch(
            &x_outlier,
            cols,
            seq_len,
            cols,
            q8_ref.data(),
            q8_ref.scales(),
            rows,
            Some(&bias),
            &mut ref_out_batch,
            false,
            &mut scratch,
        );
        ql.linear_batch_f32_act(
            &x_outlier,
            seq_len,
            Some(&bias),
            &mut f32_out_batch,
            &mut xq_scratch,
            &mut scratch,
        );
        assert_eq!(f32_out_batch, ref_out_batch);
        Ok(())
    }
}
