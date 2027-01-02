//! Shared `#![forbid(unsafe_code)]` neural network layer and sampling primitives
//! built on [`tensa_cpu_kernels`] for `tensa-zoo` model engines:
//!
//! - [`Q4Linear`] — Group-quantized signed 4-bit linear projection with optional 4-row
//!   pre-packed RHS ([`PackedQ4Rhs`]) for single-token decode acceleration.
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
    PackedQ4Rhs, QuantizedActivationsI8, dequant_row_q4_group, linear_q4_group_batch,
    linear_q4_group_batch_prequant, linear_q4_group_vec, linear_q4_group_vec_prequant,
    linear_q4_packed_vec, linear_q4_packed_vec_prequant, pack_q4_rhs_4row,
};
use crate::simd::{EpilogueAct, packed_rhs_len, sample_top_k_top_p};

// --------------------------------------------------------------------------- Q4Linear

/// Group-quantized signed 4-bit linear weight matrix (`val = (nibble - 8) * scale`) with
/// optional 4-row pre-packed RHS ([`PackedQ4Rhs`]) for single-token decode acceleration.
#[derive(Debug, Clone)]
pub struct Q4Linear {
    rows: usize,
    cols: usize,
    group_size: usize,
    scales: Vec<f32>,
    packed: Vec<u8>,
    packed_4row: Option<PackedQ4Rhs>,
}

impl Q4Linear {
    /// Reads a group-quantized Q4 matrix (`f16` scales followed by packed nibble bytes) from `r`.
    ///
    /// When `pack_decode` is `true`, pre-packs a 4-row interleaved [`PackedQ4Rhs`] representation
    /// for faster single-token decode (`linear_vec` / `linear_vec_prequant`) when dimensions are
    /// supported by the packed microkernel.
    pub fn from_reader(
        r: &mut BinaryReader<'_>,
        rows: usize,
        cols: usize,
        group_size: usize,
        pack_decode: bool,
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
        let packed = r.take(packed_len)?.to_vec();
        let packed_4row = if pack_decode {
            let p = pack_q4_rhs_4row(&packed, &scales, rows, cols, group_size);
            (p.out_dim == rows).then_some(p)
        } else {
            None
        };
        Ok(Self {
            rows,
            cols,
            group_size,
            scales,
            packed,
            packed_4row,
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

    /// Dequantizes a single row `row` into `dst[..self.cols()]`.
    #[inline]
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        let groups_per_row = self.cols.div_ceil(self.group_size);
        let bytes_per_row = self.cols / 2;
        dequant_row_q4_group(
            &self.packed[row * bytes_per_row..(row + 1) * bytes_per_row],
            &self.scales[row * groups_per_row..(row + 1) * groups_per_row],
            self.cols,
            self.group_size,
            dst,
        );
    }

    /// Single-vector linear projection: `out[r] = dot(x, W[r]) + bias[r]`.
    #[inline]
    pub fn linear_vec(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        if let Some(ref p4) = self.packed_4row {
            linear_q4_packed_vec(x, p4, bias, out);
        } else {
            linear_q4_group_vec(
                x,
                self.cols,
                &self.packed,
                &self.scales,
                self.group_size,
                self.rows,
                bias,
                out,
            );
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
        if let Some(ref p4) = self.packed_4row {
            linear_q4_packed_vec_prequant(x, xq, p4, bias, out);
        } else {
            linear_q4_group_vec_prequant(x, xq, &self.packed, &self.scales, self.rows, bias, out);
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
        linear_q4_group_batch(
            x,
            self.cols,
            seq_len,
            self.cols,
            &self.packed,
            &self.scales,
            self.group_size,
            self.rows,
            bias,
            out,
            false,
            scratch,
        );
    }

    /// Batched linear projection reusing pre-quantized activations `xq` and caller-reused `scratch`.
    #[inline]
    pub fn linear_batch_prequant(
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
        let rows = 8usize;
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
        let q4 = Q4Linear::from_reader(&mut rdr, rows, cols, group, true)?;
        assert_eq!(q4.rows(), rows);
        assert_eq!(q4.cols(), cols);
        assert_eq!(q4.group_size(), group);

        let x: Vec<f32> = (0..cols).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.1 - 0.3).collect();

        let mut xq = QuantizedActivationsI8::default();
        prepare_q4_activations_i8(&x, cols, 1, cols, group, &mut xq);

        let mut out_vec = vec![0.0f32; rows];
        let mut out_pre = vec![0.0f32; rows];
        let mut out_batch = vec![0.0f32; rows];
        let mut scratch = Vec::new();
        q4.linear_vec(&x, Some(&bias), &mut out_vec);
        q4.linear_vec_prequant(&x, &xq, Some(&bias), &mut out_pre);
        q4.linear_batch(&x, 1, Some(&bias), &mut out_batch, &mut scratch);

        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            q4.dequant_row(r, &mut row_f32);
            let ref_val: f32 = row_f32.iter().zip(&x).map(|(w, xv)| w * xv).sum::<f32>() + bias[r];
            assert!((out_vec[r] - ref_val).abs() < 1e-4);
            assert!((out_pre[r] - ref_val).abs() < 1e-4);
            assert!((out_batch[r] - ref_val).abs() < 1e-4);
        }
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
}
