//! Pure-Rust weight quantization and Conv+BatchNorm fusion helpers matching `tensa-cpu-kernels`
//! bit-for-bit.

use tensa_zoo_rt::math::f16_to_f32;

/// Converts an IEEE-754 `f32` value to IEEE-754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            // Preserve quiet NaN with non-zero payload.
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }

    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Subnormal binary16 with exact round-to-nearest-even (guard + sticky bits).
        let sig = mant | 0x0080_0000;
        let shift = (14 - e) as u32; // 14..=24
        let half = 1u32 << (shift - 1);
        let remainder = sig & ((1u32 << shift) - 1);
        let truncated = sig >> shift;
        let round_up = remainder > half || (remainder == half && (truncated & 1) != 0);
        return sign | ((truncated as u16) + u16::from(round_up));
    }

    let rounded = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

/// Quantizes a `[rows, cols]` row-major `f32` matrix into symmetric per-channel INT8 with `f32`
/// scales matching [`tensa_zoo_rt::quant::dequant_row_q8`].
#[must_use]
pub fn quantize_per_channel_i8(weights: &[f32], rows: usize, cols: usize) -> (Vec<f32>, Vec<i8>) {
    let total = rows.saturating_mul(cols);
    if total == 0 || weights.len() < total {
        return (Vec::new(), Vec::new());
    }
    let mut scales = Vec::with_capacity(rows);
    let mut q = vec![0i8; total];

    for r in 0..rows {
        let base = r * cols;
        let row = &weights[base..base + cols];
        let mut max_abs = 0.0f32;
        for &v in row {
            max_abs = max_abs.max(v.abs());
        }
        let scale = if max_abs > 1e-8 {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        };
        let inv = if max_abs > 1e-8 { 127.0 / max_abs } else { 0.0 };
        scales.push(scale);
        for c in 0..cols {
            q[base + c] = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    (scales, q)
}

/// Quantizes a `[rows, cols]` row-major `f32` matrix into symmetric per-channel INT8 with
/// IEEE-754 `f16` scales (used by `BGE1` INT8 checkpoints).
#[must_use]
pub fn quantize_per_channel_i8_f16_scales(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u16>, Vec<i8>) {
    let total = rows.saturating_mul(cols);
    if total == 0 || weights.len() < total {
        return (Vec::new(), Vec::new());
    }
    let mut scales = Vec::with_capacity(rows);
    let mut q = vec![0i8; total];

    for r in 0..rows {
        let base = r * cols;
        let row = &weights[base..base + cols];
        let mut max_abs = 0.0f32;
        for &v in row {
            max_abs = max_abs.max(v.abs());
        }
        let raw_scale = if max_abs > 1e-8 {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        };
        let scale_bits = f32_to_f16_bits(raw_scale);
        let eff_scale = f16_to_f32(scale_bits);
        let inv = if max_abs > 1e-8 && eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };
        scales.push(scale_bits);
        for c in 0..cols {
            q[base + c] = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    (scales, q)
}

/// Quantizes a `[rows, cols]` row-major `f32` matrix into symmetric per-group INT8 with `f16`
/// scales matching `realesrgan-core` (`RealEsrganPrecision::Int8Group`).
#[must_use]
pub fn quantize_group_i8(
    weights: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> (Vec<u16>, Vec<i8>) {
    let total = rows.saturating_mul(cols);
    if total == 0 || group_size == 0 || weights.len() < total {
        return (Vec::new(), Vec::new());
    }
    let groups_per_row = cols.div_ceil(group_size);
    let mut scales = Vec::with_capacity(rows.saturating_mul(groups_per_row));
    let mut q = vec![0i8; total];

    for r in 0..rows {
        let row_base = r * cols;
        for g in 0..groups_per_row {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let mut max_abs = 0.0f32;
            for c in start..end {
                max_abs = max_abs.max(weights[row_base + c].abs());
            }
            let raw_scale = if max_abs > 1e-8 {
                max_abs / 127.0
            } else {
                1.0 / 127.0
            };
            let scale_bits = f32_to_f16_bits(raw_scale);
            let eff_scale = f16_to_f32(scale_bits);
            let inv = if max_abs > 1e-8 && eff_scale > 0.0 {
                1.0 / eff_scale
            } else {
                0.0
            };
            scales.push(scale_bits);
            for c in start..end {
                q[row_base + c] = (weights[row_base + c] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    (scales, q)
}

/// Quantizes a `[rows, cols]` row-major `f32` matrix into offset-binary (`+8`) group-quantized
/// 4-bit nibbles with `f16` scales matching [`tensa_zoo_rt::quant::dequant_row_q4_group`]
/// bit-for-bit (`low nibble = even col`, `high nibble = odd col`, `val = (nibble - 8) * scale`).
#[must_use]
pub fn quantize_group_q4(
    weights: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> (Vec<u16>, Vec<u8>) {
    let total = rows.saturating_mul(cols);
    if total == 0 || group_size == 0 || weights.len() < total {
        return (Vec::new(), Vec::new());
    }
    let groups_per_row = cols.div_ceil(group_size);
    let bytes_per_row = cols.div_ceil(2);
    let mut scales = Vec::with_capacity(rows.saturating_mul(groups_per_row));
    let mut packed = vec![0x88u8; rows.saturating_mul(bytes_per_row)];

    for r in 0..rows {
        let row_base = r * cols;
        let pack_base = r * bytes_per_row;
        for g in 0..groups_per_row {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let mut max_abs = 0.0f32;
            for c in start..end {
                max_abs = max_abs.max(weights[row_base + c].abs());
            }
            let raw_scale = if max_abs > 1e-8 {
                max_abs / 7.0
            } else {
                1.0 / 7.0
            };
            let scale_bits = f32_to_f16_bits(raw_scale);
            let eff_scale = f16_to_f32(scale_bits);
            let inv = if max_abs > 1e-8 && eff_scale > 0.0 {
                1.0 / eff_scale
            } else {
                0.0
            };
            scales.push(scale_bits);

            let mut k = start;
            while k < end {
                let q0 = ((weights[row_base + k] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                let q1 = if k + 1 < end {
                    ((weights[row_base + k + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8
                } else {
                    8u8
                };
                if (k & 1) == 0 {
                    packed[pack_base + (k >> 1)] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
                    k += 2;
                } else {
                    // Odd group boundary: write high nibble of previous byte.
                    let byte_idx = pack_base + (k >> 1);
                    packed[byte_idx] = (packed[byte_idx] & 0x0f) | ((q0 & 0x0f) << 4);
                    k += 1;
                }
            }
        }
    }

    (scales, packed)
}

/// Fuses a `Conv2d`/`Conv1d` weight tensor (`[out_c, ...]`) and optional bias with an immediately
/// following inference-mode `BatchNorm` (`weight`, `bias`, `running_mean`, `running_var`, `eps`).
///
/// Returns `(fused_weight, fused_bias)`.
#[must_use]
pub fn fuse_conv_bn(
    weight: &[f32],
    bias: Option<&[f32]>,
    bn_weight: &[f32],
    bn_bias: &[f32],
    bn_mean: &[f32],
    bn_var: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let out_c = bn_weight.len();
    if out_c == 0
        || bn_bias.len() != out_c
        || bn_mean.len() != out_c
        || bn_var.len() != out_c
        || !weight.len().is_multiple_of(out_c)
    {
        return (Vec::new(), Vec::new());
    }
    let per_channel = weight.len() / out_c;
    let mut fused_w = vec![0.0f32; weight.len()];
    let mut fused_b = vec![0.0f32; out_c];

    for oc in 0..out_c {
        let scale = bn_weight[oc] / (bn_var[oc] + eps).sqrt();
        let base = oc * per_channel;
        for i in 0..per_channel {
            fused_w[base + i] = weight[base + i] * scale;
        }
        let b = bias.and_then(|bs| bs.get(oc).copied()).unwrap_or(0.0);
        fused_b[oc] = (b - bn_mean[oc]) * scale + bn_bias[oc];
    }

    (fused_w, fused_b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensa_zoo_rt::quant::{dequant_row_q4_group, dequant_row_q8};

    #[test]
    fn f16_roundtrip_accuracy_against_rt() {
        let cases = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            0.0625,
            3.140_625,
            -42.5,
            65504.0,
            1e-4,
            6.0e-5,
            1e-6,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for &v in &cases {
            let bits = f32_to_f16_bits(v);
            let back = f16_to_f32(bits);
            if v.is_infinite() {
                assert!(back.is_infinite());
                assert_eq!(back.is_sign_negative(), v.is_sign_negative());
            } else {
                assert!(
                    (back - v).abs() <= v.abs() * 1e-3 + 1e-6,
                    "f16 mismatch for {v}: bits=0x{bits:04x}, back={back}"
                );
            }
        }
        assert!(f16_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn q8_and_q4_roundtrip_match_rt_kernels() {
        let rows = 4usize;
        let cols = 128usize;
        let mut weights = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let x = ((r * 31 + c * 17) as f32 * 0.13).sin() * (0.5 + r as f32 * 0.25);
                weights.push(x);
            }
        }

        // Per-channel INT8 vs dequant_row_q8
        let (scales_i8, q_i8) = quantize_per_channel_i8(&weights, rows, cols);
        let mut row_out = vec![0.0f32; cols];
        for r in 0..rows {
            dequant_row_q8(&q_i8[r * cols..(r + 1) * cols], scales_i8[r], &mut row_out);
            let max_err = row_out
                .iter()
                .zip(&weights[r * cols..(r + 1) * cols])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= scales_i8[r] * 0.51 + 1e-6,
                "q8 row {r} err {max_err} > half-step {}",
                scales_i8[r] * 0.5
            );
        }

        // Group-64 Q4 vs dequant_row_q4_group
        let group_size = 64usize;
        let (scales_q4_bits, packed_q4) = quantize_group_q4(&weights, rows, cols, group_size);
        let scales_q4: Vec<f32> = scales_q4_bits.iter().map(|&b| f16_to_f32(b)).collect();
        let groups_per_row = cols.div_ceil(group_size);
        let half_cols = cols / 2;
        for r in 0..rows {
            dequant_row_q4_group(
                &packed_q4[r * half_cols..(r + 1) * half_cols],
                &scales_q4[r * groups_per_row..(r + 1) * groups_per_row],
                cols,
                group_size,
                &mut row_out,
            );
            for g in 0..groups_per_row {
                let sc = scales_q4[r * groups_per_row + g];
                for c in (g * group_size)..((g + 1) * group_size).min(cols) {
                    let err = (row_out[c] - weights[r * cols + c]).abs();
                    assert!(
                        err <= sc * 0.55 + 1e-5,
                        "q4 row {r} col {c} err {err} > half-step {}",
                        sc * 0.5
                    );
                }
            }
        }
    }

    #[test]
    fn group_i8_roundtrip_accuracy() {
        let rows = 3usize;
        let cols = 72usize;
        let group_size = 36usize;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.21).cos() * 1.7)
            .collect();
        let (scale_bits, q) = quantize_group_i8(&weights, rows, cols, group_size);
        let ng = cols.div_ceil(group_size);
        assert_eq!(scale_bits.len(), rows * ng);
        assert_eq!(q.len(), rows * cols);
        for r in 0..rows {
            for g in 0..ng {
                let s = f16_to_f32(scale_bits[r * ng + g]);
                for c in (g * group_size)..((g + 1) * group_size).min(cols) {
                    let recon = f32::from(q[r * cols + c]) * s;
                    let err = (recon - weights[r * cols + c]).abs();
                    assert!(err <= s * 0.55 + 1e-5, "group i8 err {err}");
                }
            }
        }
    }

    #[test]
    fn conv_bn_fusion_is_exact() {
        let w = [1.0f32, 2.0, -3.0, 4.0];
        let b = [0.5f32, -1.0];
        let gamma = [2.0f32, 0.5];
        let beta = [0.25f32, -0.75];
        let mean = [0.1f32, -0.2];
        let var = [0.99f32, 3.99];
        let eps = 0.01f32;
        let (fw, fb) = fuse_conv_bn(&w, Some(&b), &gamma, &beta, &mean, &var, eps);

        let x = [0.7f32, -1.3];
        for oc in 0..2 {
            let conv_out = w[oc * 2] * x[0] + w[oc * 2 + 1] * x[1] + b[oc];
            let expected = gamma[oc] * (conv_out - mean[oc]) / (var[oc] + eps).sqrt() + beta[oc];
            let fused_out = fw[oc * 2] * x[0] + fw[oc * 2 + 1] * x[1] + fb[oc];
            assert!((expected - fused_out).abs() < 1e-6);
        }
    }
}
