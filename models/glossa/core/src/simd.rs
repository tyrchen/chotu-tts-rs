//! Pure-Rust SIMD math kernels (`wasm32` `simd128` `i8x16`/`i32x4_dot_i16x8` + `f32x4`
//! acceleration, 4-row-tiled GEMV, 2x4-tiled Encoder GEMM, and zero-`libm` transcendental
//! approximations accurate to `< 5e-7`). Strictly `#![forbid(unsafe_code)]`.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_convert_i32x4, f32x4_div, f32x4_extract_lane, f32x4_mul,
    f32x4_nearest, f32x4_neg, f32x4_pmax, f32x4_pmin, f32x4_splat, f32x4_sub, i8x16_narrow_i16x8,
    i16x8_add, i16x8_extadd_pairwise_i8x16, i16x8_extmul_high_i8x16, i16x8_extmul_low_i8x16,
    i16x8_narrow_i32x4, i32x4, i32x4_add, i32x4_extadd_pairwise_i16x8, i32x4_extract_lane,
    i32x4_shl, i32x4_splat, i32x4_sub, i32x4_trunc_sat_f32x4, u8x16_shr, u8x16_splat, u64x2,
    u64x2_extract_lane, v128, v128_and,
};
use core::f32::consts::{FRAC_2_PI, LN_2, LOG2_E};

/// Returns `true` when compiled with WebAssembly `simd128` enabled.
#[must_use]
pub const fn is_wasm_simd_enabled() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// Compact `exp(x)` accurate to `< 5e-7` without linking `libm::expf`.
#[inline]
#[must_use]
pub fn exp_fast(x: f32) -> f32 {
    let xc = x.clamp(-88.0, 88.0);
    let kf = (xc * LOG2_E).round_ties_even();
    let k = kf as i32;
    let r = (xc - kf * 0.693_115_23) - kf * 3.194_618_3e-5;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    poly * pow2
}

/// Compact `ln(x)` for `x > 0` accurate to `< 2e-7` without linking `libm::logf`.
#[inline]
#[must_use]
pub fn ln_fast(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m > core::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 2.0
        * t
        * (1.0 + t2 * (0.333_333_34 + t2 * (0.2 + t2 * (0.142_857_15 + t2 * 0.111_111_11))));
    (e as f32) * LN_2 + poly
}

/// Compact logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn sigmoid_fast(x: f32) -> f32 {
    1.0 / (1.0 + exp_fast(-x))
}

/// Compact SiLU activation `x * sigmoid(x)`.
#[inline]
#[must_use]
pub fn silu_fast(x: f32) -> f32 {
    x * sigmoid_fast(x)
}

/// Compact `(sin(x), cos(x))` accurate to `< 2e-7` without linking `libm`.
#[inline]
#[must_use]
pub fn sin_cos_fast(x: f32) -> (f32, f32) {
    let qf = (x * FRAC_2_PI).round_ties_even();
    let q = qf as i32;
    let r = (x - qf * 1.570_796_4) + qf * 4.371_139e-8;
    let r2 = r * r;
    let s = r * (1.0 + r2 * (-0.166_666_67 + r2 * (0.008_333_334 - r2 * 0.000_198_412_7)));
    let c =
        1.0 + r2 * (-0.5 + r2 * (0.041_666_668 + r2 * (-0.001_388_888_9 + r2 * 2.480_158_7e-5)));
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Fast `base^exp` for arbitrary float exponent via `exp_fast(exp * ln_fast(base))`.
#[inline]
#[must_use]
pub fn powf_fast(base: f32, exp: f32) -> f32 {
    if base <= 0.0 {
        return 0.0;
    }
    exp_fast(exp * ln_fast(base))
}

/// Pure-Rust IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even.
/// Handles normal, subnormal, and zero values; clamps overflow / ±Inf to max finite f16 (`±65504.0`).
#[inline]
#[must_use]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            // Preserve quiet NaN.
            return sign | 0x7E00;
        }
        // Clamp ±Inf to max finite f16 (±65504.0).
        return sign | 0x7BFF;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7BFF;
    }
    if unbiased >= -14 {
        let mut f16_exp = (unbiased + 15) as u32;
        let half_mant = mant >> 13;
        let round_bit = mant & 0x1000;
        let sticky = mant & 0x0FFF;
        let round_up = round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0);
        let mut rounded = half_mant + u32::from(round_up);
        if rounded == 0x0400 {
            rounded = 0;
            f16_exp += 1;
        }
        if f16_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((f16_exp as u16) << 10) | (rounded as u16);
    }
    if unbiased >= -25 {
        let full = mant | 0x0080_0000;
        let shift = (-1 - unbiased) as u32; // 14..=24
        let half_mant = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half_mant & 1) != 0);
        let rounded = half_mant + u32::from(round_up);
        return sign | (rounded as u16);
    }
    sign
}

/// Pure-Rust IEEE-754 binary16 -> binary32 conversion (normal, subnormal, zero, Inf, NaN).
#[inline]
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Branchless subnormal normalization: `mant` is in 1..=0x3FF, so `leading_zeros` is in 22..=31.
        let shift = mant.leading_zeros() - 21;
        let f32_exp = (113 - shift) << 23;
        let f32_mant = ((mant << shift) & 0x03FF) << 13;
        return f32::from_bits(sign | f32_exp | f32_mant);
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }
    let f32_exp = (exp + 112) << 23;
    let f32_mant = mant << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_u8x16(c: &[u8; 16]) -> v128 {
    let lo = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
    let hi = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
    u64x2(lo, hi)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_i8x16(c: &[i8; 16]) -> v128 {
    let v = u128::from_le_bytes([
        c[0] as u8,
        c[1] as u8,
        c[2] as u8,
        c[3] as u8,
        c[4] as u8,
        c[5] as u8,
        c[6] as u8,
        c[7] as u8,
        c[8] as u8,
        c[9] as u8,
        c[10] as u8,
        c[11] as u8,
        c[12] as u8,
        c[13] as u8,
        c[14] as u8,
        c[15] as u8,
    ]);
    u64x2(v as u64, (v >> 64) as u64)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn store_i8x16(dst: &mut [i8; 16], v: v128) {
    let lo = u64x2_extract_lane::<0>(v).to_le_bytes();
    let hi = u64x2_extract_lane::<1>(v).to_le_bytes();
    dst[0] = lo[0] as i8;
    dst[1] = lo[1] as i8;
    dst[2] = lo[2] as i8;
    dst[3] = lo[3] as i8;
    dst[4] = lo[4] as i8;
    dst[5] = lo[5] as i8;
    dst[6] = lo[6] as i8;
    dst[7] = lo[7] as i8;
    dst[8] = hi[0] as i8;
    dst[9] = hi[1] as i8;
    dst[10] = hi[2] as i8;
    dst[11] = hi[3] as i8;
    dst[12] = hi[4] as i8;
    dst[13] = hi[5] as i8;
    dst[14] = hi[6] as i8;
    dst[15] = hi[7] as i8;
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_f32x4(c: &[f32; 4]) -> v128 {
    let lo = u64::from(c[0].to_bits()) | (u64::from(c[1].to_bits()) << 32);
    let hi = u64::from(c[2].to_bits()) | (u64::from(c[3].to_bits()) << 32);
    u64x2(lo, hi)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn store_f32x4(dst: &mut [f32; 4], v: v128) {
    dst[0] = f32x4_extract_lane::<0>(v);
    dst[1] = f32x4_extract_lane::<1>(v);
    dst[2] = f32x4_extract_lane::<2>(v);
    dst[3] = f32x4_extract_lane::<3>(v);
}

/// 16-wide signed INT8 dot product accumulate via `i16x8_extmul_{low,high}` + `i16x8_add` +
/// `i32x4_extadd_pairwise_i16x8`. Exact (overflow-free) whenever at least one operand is
/// symmetrically quantized in `[-127, 127]` (`|-128 * 127| * 2 = 32512 <= i16::MAX`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn dot_i8x16_extmul(acc: v128, a: v128, b: v128) -> v128 {
    let p_lo = i16x8_extmul_low_i8x16(a, b);
    let p_hi = i16x8_extmul_high_i8x16(a, b);
    i32x4_add(acc, i32x4_extadd_pairwise_i16x8(i16x8_add(p_lo, p_hi)))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn exp_fast_f32x4(x: v128) -> v128 {
    let xc = f32x4_pmin(f32x4_pmax(x, f32x4_splat(-88.0)), f32x4_splat(88.0));
    let kf = f32x4_nearest(f32x4_mul(xc, f32x4_splat(LOG2_E)));
    let k = i32x4_trunc_sat_f32x4(kf);
    let r = f32x4_sub(
        f32x4_sub(xc, f32x4_mul(kf, f32x4_splat(0.693_115_23))),
        f32x4_mul(kf, f32x4_splat(3.194_618_3e-5)),
    );
    let mut poly = f32x4_add(
        f32x4_splat(0.008_333_334),
        f32x4_mul(r, f32x4_splat(0.001_388_888_9)),
    );
    poly = f32x4_add(f32x4_splat(0.041_666_668), f32x4_mul(r, poly));
    poly = f32x4_add(f32x4_splat(0.166_666_67), f32x4_mul(r, poly));
    poly = f32x4_add(f32x4_splat(0.5), f32x4_mul(r, poly));
    poly = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, poly));
    poly = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, poly));
    let pow2 = i32x4_shl(i32x4_add(k, i32x4_splat(127)), 23);
    f32x4_mul(poly, pow2)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn hsum_i32x4(v: v128) -> i32 {
    (i32x4_extract_lane::<0>(v) + i32x4_extract_lane::<1>(v))
        + (i32x4_extract_lane::<2>(v) + i32x4_extract_lane::<3>(v))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn hsum_f32x4(v: v128) -> f32 {
    (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
        + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot_i8_chunk16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    s0 += i32::from(a[0]) * i32::from(b[0]) + i32::from(a[4]) * i32::from(b[4]);
    s1 += i32::from(a[1]) * i32::from(b[1]) + i32::from(a[5]) * i32::from(b[5]);
    s2 += i32::from(a[2]) * i32::from(b[2]) + i32::from(a[6]) * i32::from(b[6]);
    s3 += i32::from(a[3]) * i32::from(b[3]) + i32::from(a[7]) * i32::from(b[7]);
    s0 += i32::from(a[8]) * i32::from(b[8]) + i32::from(a[12]) * i32::from(b[12]);
    s1 += i32::from(a[9]) * i32::from(b[9]) + i32::from(a[13]) * i32::from(b[13]);
    s2 += i32::from(a[10]) * i32::from(b[10]) + i32::from(a[14]) * i32::from(b[14]);
    s3 += i32::from(a[11]) * i32::from(b[11]) + i32::from(a[15]) * i32::from(b[15]);
    (s0 + s1) + (s2 + s3)
}

/// Symmetrically quantizes `x` into `out_q` (`[-127, 127]`) and returns `scale = max(|x|) / 127.0`.
#[inline(never)]
pub fn quantize_vec_i8(x: &[f32], out_q: &mut [i8]) -> f32 {
    let n = x.len().min(out_q.len());
    let xs = &x[..n];
    let qs = &mut out_q[..n];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (xc, xr) = xs.as_chunks::<4>();
        let mut vmax = f32x4_splat(0.0);
        for c in xc {
            vmax = f32x4_pmax(vmax, f32x4_abs(load_f32x4(c)));
        }
        let mut max_abs = f32x4_extract_lane::<0>(vmax)
            .max(f32x4_extract_lane::<1>(vmax))
            .max(f32x4_extract_lane::<2>(vmax).max(f32x4_extract_lane::<3>(vmax)));
        for &v in xr {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs <= 1e-12 {
            qs.fill(0);
            return 1.0;
        }
        let scale = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        let vinv = f32x4_splat(inv);
        let vmin = f32x4_splat(-127.0);
        let vmax_c = f32x4_splat(127.0);

        let (x16, x16_rem) = xs.as_chunks::<16>();
        let (q16, q16_rem) = qs.as_chunks_mut::<16>();
        for (src, dst) in x16.iter().zip(q16.iter_mut()) {
            let (s4, _) = src.as_chunks::<4>();
            let i0 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(f32x4_nearest(f32x4_mul(load_f32x4(&s4[0]), vinv)), vmin),
                vmax_c,
            ));
            let i1 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(f32x4_nearest(f32x4_mul(load_f32x4(&s4[1]), vinv)), vmin),
                vmax_c,
            ));
            let i2 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(f32x4_nearest(f32x4_mul(load_f32x4(&s4[2]), vinv)), vmin),
                vmax_c,
            ));
            let i3 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(f32x4_nearest(f32x4_mul(load_f32x4(&s4[3]), vinv)), vmin),
                vmax_c,
            ));
            let h0 = i16x8_narrow_i32x4(i0, i1);
            let h1 = i16x8_narrow_i32x4(i2, i3);
            store_i8x16(dst, i8x16_narrow_i16x8(h0, h1));
        }
        for (slot, &v) in q16_rem.iter_mut().zip(x16_rem.iter()) {
            *slot = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        scale
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (xc, xr) = xs.as_chunks::<4>();
        let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for &c in xc {
            m0 = m0.max(c[0].abs());
            m1 = m1.max(c[1].abs());
            m2 = m2.max(c[2].abs());
            m3 = m3.max(c[3].abs());
        }
        let mut max_abs = m0.max(m1).max(m2.max(m3));
        for &v in xr {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs <= 1e-12 {
            qs.fill(0);
            return 1.0;
        }
        let scale = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        for (slot, &v) in qs.iter_mut().zip(xs.iter()) {
            *slot = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        scale
    }
}

/// Quantized `i8 × i8 -> i32` dot product (16-wide SIMD on `wasm32+simd128`).
#[inline]
#[must_use]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<16>();
    let (bc, br) = b[..n].as_chunks::<16>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = i32x4_splat(0);
        for (av, bv) in ac.iter().zip(bc.iter()) {
            acc = dot_i8x16_extmul(acc, load_i8x16(av), load_i8x16(bv));
        }
        let mut sum = hsum_i32x4(acc);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += i32::from(x) * i32::from(y);
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0i32;
        for (av, bv) in ac.iter().zip(bc.iter()) {
            sum += dot_i8_chunk16(av, bv);
        }
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += i32::from(x) * i32::from(y);
        }
        sum
    }
}

/// Computes 4 simultaneous `i8 × i8 -> i32` dot products sharing one `x_q` vector.
#[inline(always)]
fn dot4_i8(r0: &[i8], r1: &[i8], r2: &[i8], r3: &[i8], x: &[i8]) -> [i32; 4] {
    let n = x.len();
    let (xc, xr) = x.as_chunks::<16>();
    let (c0, t0) = r0[..n].as_chunks::<16>();
    let (c1, t1) = r1[..n].as_chunks::<16>();
    let (c2, t2) = r2[..n].as_chunks::<16>();
    let (c3, t3) = r3[..n].as_chunks::<16>();
    let m = xc
        .len()
        .min(c0.len())
        .min(c1.len())
        .min(c2.len())
        .min(c3.len());
    let xc = &xc[..m];
    let c0 = &c0[..m];
    let c1 = &c1[..m];
    let c2 = &c2[..m];
    let c3 = &c3[..m];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut a0 = i32x4_splat(0);
        let mut a1 = i32x4_splat(0);
        let mut a2 = i32x4_splat(0);
        let mut a3 = i32x4_splat(0);
        for ((((xv, v0), v1), v2), v3) in xc
            .iter()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            let vx = load_i8x16(xv);
            a0 = dot_i8x16_extmul(a0, vx, load_i8x16(v0));
            a1 = dot_i8x16_extmul(a1, vx, load_i8x16(v1));
            a2 = dot_i8x16_extmul(a2, vx, load_i8x16(v2));
            a3 = dot_i8x16_extmul(a3, vx, load_i8x16(v3));
        }
        let mut s0 = hsum_i32x4(a0);
        let mut s1 = hsum_i32x4(a1);
        let mut s2 = hsum_i32x4(a2);
        let mut s3 = hsum_i32x4(a3);
        let rem = xr
            .len()
            .min(t0.len())
            .min(t1.len())
            .min(t2.len())
            .min(t3.len());
        for k in 0..rem {
            let xv = i32::from(xr[k]);
            s0 += i32::from(t0[k]) * xv;
            s1 += i32::from(t1[k]) * xv;
            s2 += i32::from(t2[k]) * xv;
            s3 += i32::from(t3[k]) * xv;
        }
        [s0, s1, s2, s3]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        for k in 0..m {
            let xv = &xc[k];
            s0 += dot_i8_chunk16(&c0[k], xv);
            s1 += dot_i8_chunk16(&c1[k], xv);
            s2 += dot_i8_chunk16(&c2[k], xv);
            s3 += dot_i8_chunk16(&c3[k], xv);
        }
        let rem = xr
            .len()
            .min(t0.len())
            .min(t1.len())
            .min(t2.len())
            .min(t3.len());
        for k in 0..rem {
            let xv = i32::from(xr[k]);
            s0 += i32::from(t0[k]) * xv;
            s1 += i32::from(t1[k]) * xv;
            s2 += i32::from(t2[k]) * xv;
            s3 += i32::from(t3[k]) * xv;
        }
        [s0, s1, s2, s3]
    }
}

/// 4-row-tiled INT8 matrix-vector product with pre-quantized input `(x_q, x_scale)`.
/// `w_data` is row-major `[rows, cols]`, `w_scales` is `[rows]`.
#[allow(clippy::too_many_arguments)]
pub fn matvec_i8_prequant(
    w_data: &[i8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scale: f32,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let r_lim = rows.min(out.len()).min(w_scales.len());
    let x_slice = &x_q[..cols];
    let mut r = 0usize;
    while r + 4 <= r_lim {
        let base = r * cols;
        let r0 = &w_data[base..base + cols];
        let r1 = &w_data[base + cols..base + 2 * cols];
        let r2 = &w_data[base + 2 * cols..base + 3 * cols];
        let r3 = &w_data[base + 3 * cols..base + 4 * cols];
        let dots = dot4_i8(r0, r1, r2, r3, x_slice);
        let mut v0 = (dots[0] as f32) * (w_scales[r] * x_scale);
        let mut v1 = (dots[1] as f32) * (w_scales[r + 1] * x_scale);
        let mut v2 = (dots[2] as f32) * (w_scales[r + 2] * x_scale);
        let mut v3 = (dots[3] as f32) * (w_scales[r + 3] * x_scale);
        if let Some(b) = bias
            && r + 4 <= b.len()
        {
            v0 += b[r];
            v1 += b[r + 1];
            v2 += b[r + 2];
            v3 += b[r + 3];
        }
        out[r] = v0;
        out[r + 1] = v1;
        out[r + 2] = v2;
        out[r + 3] = v3;
        r += 4;
    }
    while r < r_lim {
        let row = &w_data[r * cols..(r + 1) * cols];
        let mut v = (dot_i8(row, x_slice) as f32) * (w_scales[r] * x_scale);
        if let Some(b) = bias
            && let Some(&bv) = b.get(r)
        {
            v += bv;
        }
        out[r] = v;
        r += 1;
    }
}

/// 4-row-tiled INT8 matrix-vector product dynamically quantizing `x` into `x_q_buf`.
#[allow(clippy::too_many_arguments)]
pub fn matvec_i8(
    w_data: &[i8],
    w_scales: &[f32],
    x: &[f32],
    x_q_buf: &mut [i8],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let x_scale = quantize_vec_i8(&x[..cols], &mut x_q_buf[..cols]);
    matvec_i8_prequant(
        w_data,
        w_scales,
        &x_q_buf[..cols],
        x_scale,
        bias,
        rows,
        cols,
        out,
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot2x4_i8_wasm(
    w0: &[i8],
    w1: &[i8],
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    x3: &[i8],
) -> ([i32; 4], [i32; 4]) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let (x1c, x1r) = x1[..n].as_chunks::<16>();
    let (x2c, x2r) = x2[..n].as_chunks::<16>();
    let (x3c, x3r) = x3[..n].as_chunks::<16>();
    let m = w0c
        .len()
        .min(w1c.len())
        .min(x0c.len())
        .min(x1c.len())
        .min(x2c.len())
        .min(x3c.len());
    let (w0c, w1c) = (&w0c[..m], &w1c[..m]);
    let (x0c, x1c, x2c, x3c) = (&x0c[..m], &x1c[..m], &x2c[..m], &x3c[..m]);

    let (mut a00, mut a01, mut a02, mut a03) = (
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
    );
    let (mut a10, mut a11, mut a12, mut a13) = (
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
    );
    for k in 0..m {
        let vw0 = load_i8x16(&w0c[k]);
        let vw1 = load_i8x16(&w1c[k]);

        let vx0 = load_i8x16(&x0c[k]);
        a00 = dot_i8x16_extmul(a00, vw0, vx0);
        a10 = dot_i8x16_extmul(a10, vw1, vx0);

        let vx1 = load_i8x16(&x1c[k]);
        a01 = dot_i8x16_extmul(a01, vw0, vx1);
        a11 = dot_i8x16_extmul(a11, vw1, vx1);

        let vx2 = load_i8x16(&x2c[k]);
        a02 = dot_i8x16_extmul(a02, vw0, vx2);
        a12 = dot_i8x16_extmul(a12, vw1, vx2);

        let vx3 = load_i8x16(&x3c[k]);
        a03 = dot_i8x16_extmul(a03, vw0, vx3);
        a13 = dot_i8x16_extmul(a13, vw1, vx3);
    }
    let mut d0 = [
        hsum_i32x4(a00),
        hsum_i32x4(a01),
        hsum_i32x4(a02),
        hsum_i32x4(a03),
    ];
    let mut d1 = [
        hsum_i32x4(a10),
        hsum_i32x4(a11),
        hsum_i32x4(a12),
        hsum_i32x4(a13),
    ];
    let rem = w0r
        .len()
        .min(w1r.len())
        .min(x0r.len())
        .min(x1r.len())
        .min(x2r.len())
        .min(x3r.len());
    for k in 0..rem {
        let w0v = i32::from(w0r[k]);
        let w1v = i32::from(w1r[k]);
        let xv = [
            i32::from(x0r[k]),
            i32::from(x1r[k]),
            i32::from(x2r[k]),
            i32::from(x3r[k]),
        ];
        for j in 0..4 {
            d0[j] += w0v * xv[j];
            d1[j] += w1v * xv[j];
        }
    }
    (d0, d1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot2x3_i8_wasm(w0: &[i8], w1: &[i8], x0: &[i8], x1: &[i8], x2: &[i8]) -> ([i32; 3], [i32; 3]) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let (x1c, x1r) = x1[..n].as_chunks::<16>();
    let (x2c, x2r) = x2[..n].as_chunks::<16>();
    let m = w0c
        .len()
        .min(w1c.len())
        .min(x0c.len())
        .min(x1c.len())
        .min(x2c.len());
    let (mut a00, mut a01, mut a02) = (i32x4_splat(0), i32x4_splat(0), i32x4_splat(0));
    let (mut a10, mut a11, mut a12) = (i32x4_splat(0), i32x4_splat(0), i32x4_splat(0));
    for k in 0..m {
        let vw0 = load_i8x16(&w0c[k]);
        let vw1 = load_i8x16(&w1c[k]);
        let vx0 = load_i8x16(&x0c[k]);
        a00 = dot_i8x16_extmul(a00, vw0, vx0);
        a10 = dot_i8x16_extmul(a10, vw1, vx0);
        let vx1 = load_i8x16(&x1c[k]);
        a01 = dot_i8x16_extmul(a01, vw0, vx1);
        a11 = dot_i8x16_extmul(a11, vw1, vx1);
        let vx2 = load_i8x16(&x2c[k]);
        a02 = dot_i8x16_extmul(a02, vw0, vx2);
        a12 = dot_i8x16_extmul(a12, vw1, vx2);
    }
    let mut d0 = [hsum_i32x4(a00), hsum_i32x4(a01), hsum_i32x4(a02)];
    let mut d1 = [hsum_i32x4(a10), hsum_i32x4(a11), hsum_i32x4(a12)];
    let rem = w0r
        .len()
        .min(w1r.len())
        .min(x0r.len())
        .min(x1r.len())
        .min(x2r.len());
    for k in 0..rem {
        let w0v = i32::from(w0r[k]);
        let w1v = i32::from(w1r[k]);
        let xv = [i32::from(x0r[k]), i32::from(x1r[k]), i32::from(x2r[k])];
        for j in 0..3 {
            d0[j] += w0v * xv[j];
            d1[j] += w1v * xv[j];
        }
    }
    (d0, d1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot2x2_i8_wasm(w0: &[i8], w1: &[i8], x0: &[i8], x1: &[i8]) -> ([i32; 2], [i32; 2]) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let (x1c, x1r) = x1[..n].as_chunks::<16>();
    let m = w0c.len().min(w1c.len()).min(x0c.len()).min(x1c.len());
    let (mut a00, mut a01) = (i32x4_splat(0), i32x4_splat(0));
    let (mut a10, mut a11) = (i32x4_splat(0), i32x4_splat(0));
    for k in 0..m {
        let vw0 = load_i8x16(&w0c[k]);
        let vw1 = load_i8x16(&w1c[k]);
        let vx0 = load_i8x16(&x0c[k]);
        a00 = dot_i8x16_extmul(a00, vw0, vx0);
        a10 = dot_i8x16_extmul(a10, vw1, vx0);
        let vx1 = load_i8x16(&x1c[k]);
        a01 = dot_i8x16_extmul(a01, vw0, vx1);
        a11 = dot_i8x16_extmul(a11, vw1, vx1);
    }
    let mut d0 = [hsum_i32x4(a00), hsum_i32x4(a01)];
    let mut d1 = [hsum_i32x4(a10), hsum_i32x4(a11)];
    let rem = w0r.len().min(w1r.len()).min(x0r.len()).min(x1r.len());
    for k in 0..rem {
        let w0v = i32::from(w0r[k]);
        let w1v = i32::from(w1r[k]);
        let x0v = i32::from(x0r[k]);
        let x1v = i32::from(x1r[k]);
        d0[0] += w0v * x0v;
        d0[1] += w0v * x1v;
        d1[0] += w1v * x0v;
        d1[1] += w1v * x1v;
    }
    (d0, d1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot2x1_i8_wasm(w0: &[i8], w1: &[i8], x0: &[i8]) -> (i32, i32) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let m = w0c.len().min(w1c.len()).min(x0c.len());
    let (mut a0, mut a1) = (i32x4_splat(0), i32x4_splat(0));
    for k in 0..m {
        let vx0 = load_i8x16(&x0c[k]);
        a0 = dot_i8x16_extmul(a0, load_i8x16(&w0c[k]), vx0);
        a1 = dot_i8x16_extmul(a1, load_i8x16(&w1c[k]), vx0);
    }
    let mut d0 = hsum_i32x4(a0);
    let mut d1 = hsum_i32x4(a1);
    let rem = w0r.len().min(w1r.len()).min(x0r.len());
    for k in 0..rem {
        let xv = i32::from(x0r[k]);
        d0 += i32::from(w0r[k]) * xv;
        d1 += i32::from(w1r[k]) * xv;
    }
    (d0, d1)
}

/// 4-token-tiled INT8 GEMM (`out[t, r] = dot(w[r], x[t])`) with pre-quantized `x_q[seq, cols]`.
/// Uses row-outer 2x4 `extmul` tiling on `wasm32+simd128` (streams weights from RAM once per
/// matrix across all tokens, including 1..3 remainder tokens, with zero register spills) and
/// 1x4 `dot4_i8` on native CPU.
#[allow(clippy::too_many_arguments)]
pub fn matmul_batch_i8_prequant(
    w_data: &[i8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scales: &[f32],
    seq: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if seq == 1 {
            matvec_i8_prequant(
                w_data,
                w_scales,
                &x_q[..cols],
                x_scales[0],
                None,
                rows,
                cols,
                &mut out[..rows],
            );
            return;
        }
        let mut r = 0usize;
        while r + 2 <= rows {
            let w0 = &w_data[r * cols..(r + 1) * cols];
            let w1 = &w_data[(r + 1) * cols..(r + 2) * cols];
            let ws0 = w_scales[r];
            let ws1 = w_scales[r + 1];

            let mut t = 0usize;
            while t + 4 <= seq {
                let x0 = &x_q[t * cols..(t + 1) * cols];
                let x1 = &x_q[(t + 1) * cols..(t + 2) * cols];
                let x2 = &x_q[(t + 2) * cols..(t + 3) * cols];
                let x3 = &x_q[(t + 3) * cols..(t + 4) * cols];
                let (d0, d1) = dot2x4_i8_wasm(w0, w1, x0, x1, x2, x3);
                let xs0 = x_scales[t];
                let xs1 = x_scales[t + 1];
                let xs2 = x_scales[t + 2];
                let xs3 = x_scales[t + 3];
                let o0 = t * rows + r;
                let o1 = (t + 1) * rows + r;
                let o2 = (t + 2) * rows + r;
                let o3 = (t + 3) * rows + r;
                out[o0] = (d0[0] as f32) * (ws0 * xs0);
                out[o0 + 1] = (d1[0] as f32) * (ws1 * xs0);
                out[o1] = (d0[1] as f32) * (ws0 * xs1);
                out[o1 + 1] = (d1[1] as f32) * (ws1 * xs1);
                out[o2] = (d0[2] as f32) * (ws0 * xs2);
                out[o2 + 1] = (d1[2] as f32) * (ws1 * xs2);
                out[o3] = (d0[3] as f32) * (ws0 * xs3);
                out[o3 + 1] = (d1[3] as f32) * (ws1 * xs3);
                t += 4;
            }
            match seq - t {
                3 => {
                    let x0 = &x_q[t * cols..(t + 1) * cols];
                    let x1 = &x_q[(t + 1) * cols..(t + 2) * cols];
                    let x2 = &x_q[(t + 2) * cols..(t + 3) * cols];
                    let (d0, d1) = dot2x3_i8_wasm(w0, w1, x0, x1, x2);
                    for j in 0..3 {
                        let xs = x_scales[t + j];
                        let o = (t + j) * rows + r;
                        out[o] = (d0[j] as f32) * (ws0 * xs);
                        out[o + 1] = (d1[j] as f32) * (ws1 * xs);
                    }
                }
                2 => {
                    let x0 = &x_q[t * cols..(t + 1) * cols];
                    let x1 = &x_q[(t + 1) * cols..(t + 2) * cols];
                    let (d0, d1) = dot2x2_i8_wasm(w0, w1, x0, x1);
                    for j in 0..2 {
                        let xs = x_scales[t + j];
                        let o = (t + j) * rows + r;
                        out[o] = (d0[j] as f32) * (ws0 * xs);
                        out[o + 1] = (d1[j] as f32) * (ws1 * xs);
                    }
                }
                1 => {
                    let x0 = &x_q[t * cols..(t + 1) * cols];
                    let (d0, d1) = dot2x1_i8_wasm(w0, w1, x0);
                    let xs = x_scales[t];
                    let o = t * rows + r;
                    out[o] = (d0 as f32) * (ws0 * xs);
                    out[o + 1] = (d1 as f32) * (ws1 * xs);
                }
                _ => {}
            }
            r += 2;
        }
        if r < rows {
            let w_row = &w_data[r * cols..(r + 1) * cols];
            let ws = w_scales[r];
            let mut t = 0usize;
            while t + 4 <= seq {
                let dots = dot4_i8(
                    &x_q[t * cols..(t + 1) * cols],
                    &x_q[(t + 1) * cols..(t + 2) * cols],
                    &x_q[(t + 2) * cols..(t + 3) * cols],
                    &x_q[(t + 3) * cols..(t + 4) * cols],
                    w_row,
                );
                for j in 0..4 {
                    out[(t + j) * rows + r] = (dots[j] as f32) * (ws * x_scales[t + j]);
                }
                t += 4;
            }
            while t < seq {
                let x_row = &x_q[t * cols..(t + 1) * cols];
                out[t * rows + r] = (dot_i8(w_row, x_row) as f32) * (ws * x_scales[t]);
                t += 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        if seq == 1 {
            matvec_i8_prequant(
                w_data,
                w_scales,
                &x_q[..cols],
                x_scales[0],
                None,
                rows,
                cols,
                &mut out[..rows],
            );
            return;
        }
        // Row-outer tiling so each weight row is read from L2/RAM ONCE across all `seq` tokens!
        for (r, &ws) in w_scales.iter().enumerate().take(rows) {
            let w_row = &w_data[r * cols..(r + 1) * cols];
            let mut t = 0usize;
            while t + 4 <= seq {
                let x0 = &x_q[t * cols..(t + 1) * cols];
                let x1 = &x_q[(t + 1) * cols..(t + 2) * cols];
                let x2 = &x_q[(t + 2) * cols..(t + 3) * cols];
                let x3 = &x_q[(t + 3) * cols..(t + 4) * cols];
                let dots = dot4_i8(x0, x1, x2, x3, w_row);
                out[t * rows + r] = (dots[0] as f32) * (ws * x_scales[t]);
                out[(t + 1) * rows + r] = (dots[1] as f32) * (ws * x_scales[t + 1]);
                out[(t + 2) * rows + r] = (dots[2] as f32) * (ws * x_scales[t + 2]);
                out[(t + 3) * rows + r] = (dots[3] as f32) * (ws * x_scales[t + 3]);
                t += 4;
            }
            while t < seq {
                let xt = &x_q[t * cols..(t + 1) * cols];
                out[t * rows + r] = (dot_i8(w_row, xt) as f32) * (ws * x_scales[t]);
                t += 1;
            }
        }
    }
}

/// 4-row-tiled INT8 shortlist output projection:
/// `out[i] = dot_i8(embed[active_vocab[i]], u_q) * (embed_scale * u_scale) + out_bias[tok]`.
#[allow(clippy::too_many_arguments)]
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
    let n = active_vocab.len().min(out.len());
    let u_slice = &u_q[..r];
    let mut i = 0usize;
    while i + 4 <= n {
        let t0 = usize::from(active_vocab[i]);
        let t1 = usize::from(active_vocab[i + 1]);
        let t2 = usize::from(active_vocab[i + 2]);
        let t3 = usize::from(active_vocab[i + 3]);
        let dots = dot4_i8(
            &embed_data[t0 * r..(t0 + 1) * r],
            &embed_data[t1 * r..(t1 + 1) * r],
            &embed_data[t2 * r..(t2 + 1) * r],
            &embed_data[t3 * r..(t3 + 1) * r],
            u_slice,
        );
        out[i] = (dots[0] as f32) * (embed_scales[t0] * u_scale) + out_bias[t0];
        out[i + 1] = (dots[1] as f32) * (embed_scales[t1] * u_scale) + out_bias[t1];
        out[i + 2] = (dots[2] as f32) * (embed_scales[t2] * u_scale) + out_bias[t2];
        out[i + 3] = (dots[3] as f32) * (embed_scales[t3] * u_scale) + out_bias[t3];
        i += 4;
    }
    while i < n {
        let tid = usize::from(active_vocab[i]);
        let row = &embed_data[tid * r..(tid + 1) * r];
        out[i] = (dot_i8(row, u_slice) as f32) * (embed_scales[tid] * u_scale) + out_bias[tid];
        i += 1;
    }
}

/// Paired 2-beam INT8 shortlist output projection sharing one `active_vocab` stream:
/// computes `out0[i]` for `(u_q0, u_scale0)` and `out1[i]` for `(u_q1, u_scale1)` simultaneously,
/// cutting `embed_low` memory bandwidth in half for `beam = 2`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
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
    let n = active_vocab.len().min(out0.len()).min(out1.len());
    let u0 = &u_q0[..r];
    let u1 = &u_q1[..r];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut i = 0usize;
        while i + 2 <= n {
            let t0 = usize::from(active_vocab[i]);
            let t1 = usize::from(active_vocab[i + 1]);
            let (d0, d1) = dot2x2_i8_wasm(
                &embed_data[t0 * r..(t0 + 1) * r],
                &embed_data[t1 * r..(t1 + 1) * r],
                u0,
                u1,
            );
            let s0 = embed_scales[t0];
            let s1 = embed_scales[t1];
            let b0 = out_bias[t0];
            let b1 = out_bias[t1];
            out0[i] = (d0[0] as f32) * (s0 * u_scale0) + b0;
            out1[i] = (d0[1] as f32) * (s0 * u_scale1) + b0;
            out0[i + 1] = (d1[0] as f32) * (s1 * u_scale0) + b1;
            out1[i + 1] = (d1[1] as f32) * (s1 * u_scale1) + b1;
            i += 2;
        }
        if i < n {
            let tid = usize::from(active_vocab[i]);
            let row = &embed_data[tid * r..(tid + 1) * r];
            let s = embed_scales[tid];
            let b = out_bias[tid];
            out0[i] = (dot_i8(row, u0) as f32) * (s * u_scale0) + b;
            out1[i] = (dot_i8(row, u1) as f32) * (s * u_scale1) + b;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        shortlist_logits_i8(
            embed_data,
            embed_scales,
            out_bias,
            u0,
            u_scale0,
            r,
            &active_vocab[..n],
            &mut out0[..n],
        );
        shortlist_logits_i8(
            embed_data,
            embed_scales,
            out_bias,
            u1,
            u_scale1,
            r,
            &active_vocab[..n],
            &mut out1[..n],
        );
    }
}

/// Dequantizes one Q4_G64 row (`cols` must be a multiple of 64) using pre-expanded `f32` scales
/// and the split-half nibble layout into `out[..cols]`.
#[inline(never)]
pub fn dequant_row_q4_g64(w_q4_row: &[u8], w_scales_row: &[f32], cols: usize, out: &mut [f32]) {
    let groups = (cols / 64)
        .min(w_scales_row.len())
        .min(w_q4_row.len() / 32)
        .min(out.len() / 64);
    for g in 0..groups {
        let scale = w_scales_row[g];
        let wb = &w_q4_row[g * 32..(g + 1) * 32];
        let base = g * 64;
        for k in 0..16 {
            let b0 = wb[k];
            let b1 = wb[16 + k];
            out[base + k] = f32::from((b0 & 0x0F) as i8 - 8) * scale;
            out[base + 16 + k] = f32::from((b0 >> 4) as i8 - 8) * scale;
            out[base + 32 + k] = f32::from((b1 & 0x0F) as i8 - 8) * scale;
            out[base + 48 + k] = f32::from((b1 >> 4) as i8 - 8) * scale;
        }
    }
}

const MAX_STACK_Q4_GROUPS: usize = 128;

/// Computes `8 * sum(x_q[g*64..(g+1)*64])` per 64-element group so Q4_G64 kernels can use the
/// zero-bias identity `sum((q - 8) * x) = sum(q * x) - 8 * sum(x)` with zero `i8x16_sub` ops
/// and exact 64-element `i16x8` accumulation (`|4 * 2 * 15 * 127| = 15240 <= i16::MAX`).
#[inline]
fn compute_group_sums_x8(x_q: &[i8], groups: usize, out_g8: &mut [i32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for (g, slot) in out_g8.iter_mut().enumerate().take(groups) {
            let (x16, _) = x_q[g * 64..(g + 1) * 64].as_chunks::<16>();
            let s0 = i16x8_extadd_pairwise_i8x16(load_i8x16(&x16[0]));
            let s1 = i16x8_extadd_pairwise_i8x16(load_i8x16(&x16[1]));
            let s2 = i16x8_extadd_pairwise_i8x16(load_i8x16(&x16[2]));
            let s3 = i16x8_extadd_pairwise_i8x16(load_i8x16(&x16[3]));
            let sum16 = i16x8_add(i16x8_add(s0, s1), i16x8_add(s2, s3));
            *slot = hsum_i32x4(i32x4_extadd_pairwise_i16x8(sum16)) << 3;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (g, slot) in out_g8.iter_mut().enumerate().take(groups) {
            let xb = &x_q[g * 64..(g + 1) * 64];
            let mut s = 0i32;
            for &v in xb {
                s += i32::from(v);
            }
            *slot = s << 3;
        }
    }
}

/// Exact zero-bias 64-element Q4_G64 dot product `sum(q * x)` accumulated in `i16x8` before a
/// single `i32x4_extadd_pairwise_i16x8` (`max |sum| = 4 * 2 * 15 * 127 = 15240 <= i16::MAX`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dot64_q4_u_i8_wasm(
    lo0: v128,
    hi0: v128,
    lo1: v128,
    hi1: v128,
    vx0: v128,
    vx1: v128,
    vx2: v128,
    vx3: v128,
) -> i32 {
    let p0 = i16x8_add(
        i16x8_extmul_low_i8x16(lo0, vx0),
        i16x8_extmul_high_i8x16(lo0, vx0),
    );
    let p1 = i16x8_add(
        i16x8_extmul_low_i8x16(hi0, vx1),
        i16x8_extmul_high_i8x16(hi0, vx1),
    );
    let p2 = i16x8_add(
        i16x8_extmul_low_i8x16(lo1, vx2),
        i16x8_extmul_high_i8x16(lo1, vx2),
    );
    let p3 = i16x8_add(
        i16x8_extmul_low_i8x16(hi1, vx3),
        i16x8_extmul_high_i8x16(hi1, vx3),
    );
    let acc16 = i16x8_add(i16x8_add(p0, p1), i16x8_add(p2, p3));
    hsum_i32x4(i32x4_extadd_pairwise_i16x8(acc16))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot64_q4_u_i8_native(wb: &[u8; 32], xb: &[i8; 64]) -> i32 {
    let mut lo0 = [0i8; 16];
    let mut hi0 = [0i8; 16];
    let mut lo1 = [0i8; 16];
    let mut hi1 = [0i8; 16];
    for k in 0..16 {
        let b0 = wb[k];
        let b1 = wb[16 + k];
        lo0[k] = (b0 & 0x0F) as i8;
        hi0[k] = (b0 >> 4) as i8;
        lo1[k] = (b1 & 0x0F) as i8;
        hi1[k] = (b1 >> 4) as i8;
    }
    let (x16, _) = xb.as_chunks::<16>();
    (dot_i8_chunk16(&lo0, &x16[0]) + dot_i8_chunk16(&hi0, &x16[1]))
        + (dot_i8_chunk16(&lo1, &x16[2]) + dot_i8_chunk16(&hi1, &x16[3]))
}

/// Computes `sum_g (dot_i8(w_g, x_g) as f32) * w_scales[g]` for one Q4_G64 row against a
/// pre-quantized INT8 vector `x_q` (`cols` must be a multiple of 64).
/// Caller multiplies the returned value by `x_scale`.
#[inline]
#[must_use]
pub fn dot_q4_g64_i8(w_q4: &[u8], w_scales: &[f32], x_q: &[i8], cols: usize) -> f32 {
    let groups = (cols / 64)
        .min(w_scales.len())
        .min(w_q4.len() / 32)
        .min(x_q.len() / 64);
    let mut g8_stack = [0i32; MAX_STACK_Q4_GROUPS];
    let mut g8_heap = alloc::vec::Vec::new();
    let x_g8: &[i32] = if groups <= MAX_STACK_Q4_GROUPS {
        compute_group_sums_x8(x_q, groups, &mut g8_stack[..groups]);
        &g8_stack[..groups]
    } else {
        g8_heap.resize(groups, 0);
        compute_group_sums_x8(x_q, groups, &mut g8_heap);
        &g8_heap
    };
    dot_q4_g64_i8_with_g8(w_q4, w_scales, x_q, x_g8, groups)
}

#[inline(always)]
fn dot_q4_g64_i8_with_g8(
    w_q4: &[u8],
    w_scales: &[f32],
    x_q: &[i8],
    x_g8: &[i32],
    groups: usize,
) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mask = u8x16_splat(0x0F);
        let mut total = 0.0f32;
        for g in 0..groups {
            let (w16, _) = w_q4[g * 32..(g + 1) * 32].as_chunks::<16>();
            let (x16, _) = x_q[g * 64..(g + 1) * 64].as_chunks::<16>();
            let b0 = load_u8x16(&w16[0]);
            let b1 = load_u8x16(&w16[1]);
            let dot_u = dot64_q4_u_i8_wasm(
                v128_and(b0, mask),
                u8x16_shr(b0, 4),
                v128_and(b1, mask),
                u8x16_shr(b1, 4),
                load_i8x16(&x16[0]),
                load_i8x16(&x16[1]),
                load_i8x16(&x16[2]),
                load_i8x16(&x16[3]),
            );
            total += ((dot_u - x_g8[g]) as f32) * w_scales[g];
        }
        total
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (wc, _) = w_q4.as_chunks::<32>();
        let (xc, _) = x_q.as_chunks::<64>();
        let mut total = 0.0f32;
        for g in 0..groups {
            let dot_u = dot64_q4_u_i8_native(&wc[g], &xc[g]);
            total += ((dot_u - x_g8[g]) as f32) * w_scales[g];
        }
        total
    }
}

/// Computes 4 simultaneous Q4_G64 dot products sharing one `x_q` vector and precomputed `x_g8`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dot4_q4_g64_i8_with_g8(
    r0: &[u8],
    s0: &[f32],
    r1: &[u8],
    s1: &[f32],
    r2: &[u8],
    s2: &[f32],
    r3: &[u8],
    s3: &[f32],
    x_q: &[i8],
    x_g8: &[i32],
    groups: usize,
) -> [f32; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mask = u8x16_splat(0x0F);
        let mut vacc = f32x4_splat(0.0);
        for g in 0..groups {
            let off_b = g * 32;
            let (x16, _) = x_q[g * 64..(g + 1) * 64].as_chunks::<16>();
            let vx0 = load_i8x16(&x16[0]);
            let vx1 = load_i8x16(&x16[1]);
            let vx2 = load_i8x16(&x16[2]);
            let vx3 = load_i8x16(&x16[3]);

            let (w0, _) = r0[off_b..off_b + 32].as_chunks::<16>();
            let b00 = load_u8x16(&w0[0]);
            let b01 = load_u8x16(&w0[1]);
            let d0 = dot64_q4_u_i8_wasm(
                v128_and(b00, mask),
                u8x16_shr(b00, 4),
                v128_and(b01, mask),
                u8x16_shr(b01, 4),
                vx0,
                vx1,
                vx2,
                vx3,
            );

            let (w1, _) = r1[off_b..off_b + 32].as_chunks::<16>();
            let b10 = load_u8x16(&w1[0]);
            let b11 = load_u8x16(&w1[1]);
            let d1 = dot64_q4_u_i8_wasm(
                v128_and(b10, mask),
                u8x16_shr(b10, 4),
                v128_and(b11, mask),
                u8x16_shr(b11, 4),
                vx0,
                vx1,
                vx2,
                vx3,
            );

            let (w2, _) = r2[off_b..off_b + 32].as_chunks::<16>();
            let b20 = load_u8x16(&w2[0]);
            let b21 = load_u8x16(&w2[1]);
            let d2 = dot64_q4_u_i8_wasm(
                v128_and(b20, mask),
                u8x16_shr(b20, 4),
                v128_and(b21, mask),
                u8x16_shr(b21, 4),
                vx0,
                vx1,
                vx2,
                vx3,
            );

            let (w3, _) = r3[off_b..off_b + 32].as_chunks::<16>();
            let b30 = load_u8x16(&w3[0]);
            let b31 = load_u8x16(&w3[1]);
            let d3 = dot64_q4_u_i8_wasm(
                v128_and(b30, mask),
                u8x16_shr(b30, 4),
                v128_and(b31, mask),
                u8x16_shr(b31, 4),
                vx0,
                vx1,
                vx2,
                vx3,
            );

            let vd = i32x4_sub(i32x4(d0, d1, d2, d3), i32x4_splat(x_g8[g]));
            let vs = f32x4(s0[g], s1[g], s2[g], s3[g]);
            vacc = f32x4_add(vacc, f32x4_mul(f32x4_convert_i32x4(vd), vs));
        }
        [
            f32x4_extract_lane::<0>(vacc),
            f32x4_extract_lane::<1>(vacc),
            f32x4_extract_lane::<2>(vacc),
            f32x4_extract_lane::<3>(vacc),
        ]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (w0c, _) = r0.as_chunks::<32>();
        let (w1c, _) = r1.as_chunks::<32>();
        let (w2c, _) = r2.as_chunks::<32>();
        let (w3c, _) = r3.as_chunks::<32>();
        let (xc, _) = x_q.as_chunks::<64>();
        let (mut t0, mut t1, mut t2, mut t3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for g in 0..groups {
            let xg = x_g8[g];
            let xb = &xc[g];
            t0 += ((dot64_q4_u_i8_native(&w0c[g], xb) - xg) as f32) * s0[g];
            t1 += ((dot64_q4_u_i8_native(&w1c[g], xb) - xg) as f32) * s1[g];
            t2 += ((dot64_q4_u_i8_native(&w2c[g], xb) - xg) as f32) * s2[g];
            t3 += ((dot64_q4_u_i8_native(&w3c[g], xb) - xg) as f32) * s3[g];
        }
        [t0, t1, t2, t3]
    }
}

/// 4-row-tiled Q4_G64 matrix-vector product with pre-quantized INT8 input `(x_q, x_scale)`.
/// `w_q4` has `[rows * (cols / 2)]` bytes, `w_scales` has `[rows * (cols / 64)]` `f32` scales.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn matvec_q4_g64_prequant(
    w_q4: &[u8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scale: f32,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let groups = cols / 64;
    let row_bytes = cols / 2;
    if groups == 0 || row_bytes == 0 {
        return;
    }
    let r_lim = rows
        .min(out.len())
        .min(w_q4.len() / row_bytes)
        .min(w_scales.len() / groups);
    let x_slice = &x_q[..cols];
    let mut g8_stack = [0i32; MAX_STACK_Q4_GROUPS];
    let mut g8_heap = alloc::vec::Vec::new();
    let x_g8: &[i32] = if groups <= MAX_STACK_Q4_GROUPS {
        compute_group_sums_x8(x_slice, groups, &mut g8_stack[..groups]);
        &g8_stack[..groups]
    } else {
        g8_heap.resize(groups, 0);
        compute_group_sums_x8(x_slice, groups, &mut g8_heap);
        &g8_heap
    };

    let mut r = 0usize;
    while r + 4 <= r_lim {
        let rb = r * row_bytes;
        let sb = r * groups;
        let dots = dot4_q4_g64_i8_with_g8(
            &w_q4[rb..rb + row_bytes],
            &w_scales[sb..sb + groups],
            &w_q4[rb + row_bytes..rb + 2 * row_bytes],
            &w_scales[sb + groups..sb + 2 * groups],
            &w_q4[rb + 2 * row_bytes..rb + 3 * row_bytes],
            &w_scales[sb + 2 * groups..sb + 3 * groups],
            &w_q4[rb + 3 * row_bytes..rb + 4 * row_bytes],
            &w_scales[sb + 3 * groups..sb + 4 * groups],
            x_slice,
            x_g8,
            groups,
        );
        let mut v0 = dots[0] * x_scale;
        let mut v1 = dots[1] * x_scale;
        let mut v2 = dots[2] * x_scale;
        let mut v3 = dots[3] * x_scale;
        if let Some(b) = bias
            && r + 4 <= b.len()
        {
            v0 += b[r];
            v1 += b[r + 1];
            v2 += b[r + 2];
            v3 += b[r + 3];
        }
        out[r] = v0;
        out[r + 1] = v1;
        out[r + 2] = v2;
        out[r + 3] = v3;
        r += 4;
    }
    while r < r_lim {
        let rb = r * row_bytes;
        let sb = r * groups;
        let mut v = dot_q4_g64_i8_with_g8(
            &w_q4[rb..rb + row_bytes],
            &w_scales[sb..sb + groups],
            x_slice,
            x_g8,
            groups,
        ) * x_scale;
        if let Some(b) = bias
            && let Some(&bv) = b.get(r)
        {
            v += bv;
        }
        out[r] = v;
        r += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot2x4_q4_g64_wasm(
    w0: &[u8],
    s0: &[f32],
    w1: &[u8],
    s1: &[f32],
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    x3: &[i8],
    g8_0: &[i32],
    g8_1: &[i32],
    g8_2: &[i32],
    g8_3: &[i32],
    groups: usize,
) -> ([f32; 4], [f32; 4]) {
    let mask = u8x16_splat(0x0F);
    let mut vf0 = f32x4_splat(0.0);
    let mut vf1 = f32x4_splat(0.0);
    for g in 0..groups {
        let off_b = g * 32;
        let off_x = g * 64;
        let (w0c, _) = w0[off_b..off_b + 32].as_chunks::<16>();
        let (w1c, _) = w1[off_b..off_b + 32].as_chunks::<16>();
        let (x0c, _) = x0[off_x..off_x + 64].as_chunks::<16>();
        let (x1c, _) = x1[off_x..off_x + 64].as_chunks::<16>();
        let (x2c, _) = x2[off_x..off_x + 64].as_chunks::<16>();
        let (x3c, _) = x3[off_x..off_x + 64].as_chunks::<16>();

        let b00 = load_u8x16(&w0c[0]);
        let b01 = load_u8x16(&w0c[1]);
        let w0_l0 = v128_and(b00, mask);
        let w0_h0 = u8x16_shr(b00, 4);
        let w0_l1 = v128_and(b01, mask);
        let w0_h1 = u8x16_shr(b01, 4);

        let b10 = load_u8x16(&w1c[0]);
        let b11 = load_u8x16(&w1c[1]);
        let w1_l0 = v128_and(b10, mask);
        let w1_h0 = u8x16_shr(b10, 4);
        let w1_l1 = v128_and(b11, mask);
        let w1_h1 = u8x16_shr(b11, 4);

        let (vx00, vx01, vx02, vx03) = (
            load_i8x16(&x0c[0]),
            load_i8x16(&x0c[1]),
            load_i8x16(&x0c[2]),
            load_i8x16(&x0c[3]),
        );
        let d00 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx00, vx01, vx02, vx03);
        let d10 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx00, vx01, vx02, vx03);

        let (vx10, vx11, vx12, vx13) = (
            load_i8x16(&x1c[0]),
            load_i8x16(&x1c[1]),
            load_i8x16(&x1c[2]),
            load_i8x16(&x1c[3]),
        );
        let d01 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx10, vx11, vx12, vx13);
        let d11 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx10, vx11, vx12, vx13);

        let (vx20, vx21, vx22, vx23) = (
            load_i8x16(&x2c[0]),
            load_i8x16(&x2c[1]),
            load_i8x16(&x2c[2]),
            load_i8x16(&x2c[3]),
        );
        let d02 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx20, vx21, vx22, vx23);
        let d12 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx20, vx21, vx22, vx23);

        let (vx30, vx31, vx32, vx33) = (
            load_i8x16(&x3c[0]),
            load_i8x16(&x3c[1]),
            load_i8x16(&x3c[2]),
            load_i8x16(&x3c[3]),
        );
        let d03 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx30, vx31, vx32, vx33);
        let d13 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx30, vx31, vx32, vx33);

        let vg8 = i32x4(g8_0[g], g8_1[g], g8_2[g], g8_3[g]);
        vf0 = f32x4_add(
            vf0,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d00, d01, d02, d03), vg8)),
                f32x4_splat(s0[g]),
            ),
        );
        vf1 = f32x4_add(
            vf1,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d10, d11, d12, d13), vg8)),
                f32x4_splat(s1[g]),
            ),
        );
    }
    (
        [
            f32x4_extract_lane::<0>(vf0),
            f32x4_extract_lane::<1>(vf0),
            f32x4_extract_lane::<2>(vf0),
            f32x4_extract_lane::<3>(vf0),
        ],
        [
            f32x4_extract_lane::<0>(vf1),
            f32x4_extract_lane::<1>(vf1),
            f32x4_extract_lane::<2>(vf1),
            f32x4_extract_lane::<3>(vf1),
        ],
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot2x3_q4_g64_wasm(
    w0: &[u8],
    s0: &[f32],
    w1: &[u8],
    s1: &[f32],
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    g8_0: &[i32],
    g8_1: &[i32],
    g8_2: &[i32],
    groups: usize,
) -> ([f32; 3], [f32; 3]) {
    let mask = u8x16_splat(0x0F);
    let mut vf0 = f32x4_splat(0.0);
    let mut vf1 = f32x4_splat(0.0);
    for g in 0..groups {
        let off_b = g * 32;
        let off_x = g * 64;
        let (w0c, _) = w0[off_b..off_b + 32].as_chunks::<16>();
        let (w1c, _) = w1[off_b..off_b + 32].as_chunks::<16>();
        let (x0c, _) = x0[off_x..off_x + 64].as_chunks::<16>();
        let (x1c, _) = x1[off_x..off_x + 64].as_chunks::<16>();
        let (x2c, _) = x2[off_x..off_x + 64].as_chunks::<16>();

        let b00 = load_u8x16(&w0c[0]);
        let b01 = load_u8x16(&w0c[1]);
        let (w0_l0, w0_h0, w0_l1, w0_h1) = (
            v128_and(b00, mask),
            u8x16_shr(b00, 4),
            v128_and(b01, mask),
            u8x16_shr(b01, 4),
        );
        let b10 = load_u8x16(&w1c[0]);
        let b11 = load_u8x16(&w1c[1]);
        let (w1_l0, w1_h0, w1_l1, w1_h1) = (
            v128_and(b10, mask),
            u8x16_shr(b10, 4),
            v128_and(b11, mask),
            u8x16_shr(b11, 4),
        );

        let (vx00, vx01, vx02, vx03) = (
            load_i8x16(&x0c[0]),
            load_i8x16(&x0c[1]),
            load_i8x16(&x0c[2]),
            load_i8x16(&x0c[3]),
        );
        let d00 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx00, vx01, vx02, vx03);
        let d10 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx00, vx01, vx02, vx03);

        let (vx10, vx11, vx12, vx13) = (
            load_i8x16(&x1c[0]),
            load_i8x16(&x1c[1]),
            load_i8x16(&x1c[2]),
            load_i8x16(&x1c[3]),
        );
        let d01 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx10, vx11, vx12, vx13);
        let d11 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx10, vx11, vx12, vx13);

        let (vx20, vx21, vx22, vx23) = (
            load_i8x16(&x2c[0]),
            load_i8x16(&x2c[1]),
            load_i8x16(&x2c[2]),
            load_i8x16(&x2c[3]),
        );
        let d02 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx20, vx21, vx22, vx23);
        let d12 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx20, vx21, vx22, vx23);

        let vg8 = i32x4(g8_0[g], g8_1[g], g8_2[g], 0);
        vf0 = f32x4_add(
            vf0,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d00, d01, d02, 0), vg8)),
                f32x4_splat(s0[g]),
            ),
        );
        vf1 = f32x4_add(
            vf1,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d10, d11, d12, 0), vg8)),
                f32x4_splat(s1[g]),
            ),
        );
    }
    (
        [
            f32x4_extract_lane::<0>(vf0),
            f32x4_extract_lane::<1>(vf0),
            f32x4_extract_lane::<2>(vf0),
        ],
        [
            f32x4_extract_lane::<0>(vf1),
            f32x4_extract_lane::<1>(vf1),
            f32x4_extract_lane::<2>(vf1),
        ],
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot2x2_q4_g64_wasm(
    w0: &[u8],
    s0: &[f32],
    w1: &[u8],
    s1: &[f32],
    x0: &[i8],
    x1: &[i8],
    g8_0: &[i32],
    g8_1: &[i32],
    groups: usize,
) -> ([f32; 2], [f32; 2]) {
    let mask = u8x16_splat(0x0F);
    let mut vf = f32x4_splat(0.0);
    for g in 0..groups {
        let off_b = g * 32;
        let off_x = g * 64;
        let (w0c, _) = w0[off_b..off_b + 32].as_chunks::<16>();
        let (w1c, _) = w1[off_b..off_b + 32].as_chunks::<16>();
        let (x0c, _) = x0[off_x..off_x + 64].as_chunks::<16>();
        let (x1c, _) = x1[off_x..off_x + 64].as_chunks::<16>();

        let b00 = load_u8x16(&w0c[0]);
        let b01 = load_u8x16(&w0c[1]);
        let (w0_l0, w0_h0, w0_l1, w0_h1) = (
            v128_and(b00, mask),
            u8x16_shr(b00, 4),
            v128_and(b01, mask),
            u8x16_shr(b01, 4),
        );
        let b10 = load_u8x16(&w1c[0]);
        let b11 = load_u8x16(&w1c[1]);
        let (w1_l0, w1_h0, w1_l1, w1_h1) = (
            v128_and(b10, mask),
            u8x16_shr(b10, 4),
            v128_and(b11, mask),
            u8x16_shr(b11, 4),
        );

        let (vx00, vx01, vx02, vx03) = (
            load_i8x16(&x0c[0]),
            load_i8x16(&x0c[1]),
            load_i8x16(&x0c[2]),
            load_i8x16(&x0c[3]),
        );
        let d00 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx00, vx01, vx02, vx03);
        let d10 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx00, vx01, vx02, vx03);

        let (vx10, vx11, vx12, vx13) = (
            load_i8x16(&x1c[0]),
            load_i8x16(&x1c[1]),
            load_i8x16(&x1c[2]),
            load_i8x16(&x1c[3]),
        );
        let d01 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx10, vx11, vx12, vx13);
        let d11 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx10, vx11, vx12, vx13);

        let vg8 = i32x4(g8_0[g], g8_1[g], g8_0[g], g8_1[g]);
        let vs = f32x4(s0[g], s0[g], s1[g], s1[g]);
        vf = f32x4_add(
            vf,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d00, d01, d10, d11), vg8)),
                vs,
            ),
        );
    }
    (
        [f32x4_extract_lane::<0>(vf), f32x4_extract_lane::<1>(vf)],
        [f32x4_extract_lane::<2>(vf), f32x4_extract_lane::<3>(vf)],
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot2x1_q4_g64_wasm(
    w0: &[u8],
    s0: &[f32],
    w1: &[u8],
    s1: &[f32],
    x0: &[i8],
    g8_0: &[i32],
    groups: usize,
) -> (f32, f32) {
    let mask = u8x16_splat(0x0F);
    let (mut f0, mut f1) = (0.0f32, 0.0f32);
    for g in 0..groups {
        let off_b = g * 32;
        let off_x = g * 64;
        let (w0c, _) = w0[off_b..off_b + 32].as_chunks::<16>();
        let (w1c, _) = w1[off_b..off_b + 32].as_chunks::<16>();
        let (x0c, _) = x0[off_x..off_x + 64].as_chunks::<16>();
        let (vx0, vx1, vx2, vx3) = (
            load_i8x16(&x0c[0]),
            load_i8x16(&x0c[1]),
            load_i8x16(&x0c[2]),
            load_i8x16(&x0c[3]),
        );
        let b00 = load_u8x16(&w0c[0]);
        let b01 = load_u8x16(&w0c[1]);
        let d0 = dot64_q4_u_i8_wasm(
            v128_and(b00, mask),
            u8x16_shr(b00, 4),
            v128_and(b01, mask),
            u8x16_shr(b01, 4),
            vx0,
            vx1,
            vx2,
            vx3,
        );
        let b10 = load_u8x16(&w1c[0]);
        let b11 = load_u8x16(&w1c[1]);
        let d1 = dot64_q4_u_i8_wasm(
            v128_and(b10, mask),
            u8x16_shr(b10, 4),
            v128_and(b11, mask),
            u8x16_shr(b11, 4),
            vx0,
            vx1,
            vx2,
            vx3,
        );
        let xg = g8_0[g];
        f0 += ((d0 - xg) as f32) * s0[g];
        f1 += ((d1 - xg) as f32) * s1[g];
    }
    (f0, f1)
}

/// Batched Q4_G64 GEMM (`out[t, r] = dot(w[r], x[t])`) with pre-quantized INT8 `x_q[seq, cols]`.
/// Uses row-outer 2x4 tiling + zero-bias `i16x8` accumulation on `wasm32+simd128` (amortizing
/// nibble unpack across 4 tokens) and auto-vectorized chunked unpack on native CPU.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn matmul_batch_q4_g64_prequant(
    w_q4: &[u8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scales: &[f32],
    seq: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let groups = cols / 64;
    let row_bytes = cols / 2;
    if groups == 0 || row_bytes == 0 || seq == 0 || rows == 0 {
        return;
    }

    if seq == 1 {
        matvec_q4_g64_prequant(
            w_q4,
            w_scales,
            &x_q[..cols],
            x_scales[0],
            None,
            rows,
            cols,
            &mut out[..rows],
        );
        return;
    }

    // Precompute `8 * sum(x_q[t, g])` once across all `seq` tokens!
    let mut g8_all = alloc::vec![0i32; seq * groups];
    for t in 0..seq {
        compute_group_sums_x8(
            &x_q[t * cols..(t + 1) * cols],
            groups,
            &mut g8_all[t * groups..(t + 1) * groups],
        );
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut r = 0usize;
        while r + 2 <= rows {
            let w0 = &w_q4[r * row_bytes..(r + 1) * row_bytes];
            let s0 = &w_scales[r * groups..(r + 1) * groups];
            let w1 = &w_q4[(r + 1) * row_bytes..(r + 2) * row_bytes];
            let s1 = &w_scales[(r + 1) * groups..(r + 2) * groups];

            let mut t = 0usize;
            while t + 4 <= seq {
                let x0 = &x_q[t * cols..(t + 1) * cols];
                let x1 = &x_q[(t + 1) * cols..(t + 2) * cols];
                let x2 = &x_q[(t + 2) * cols..(t + 3) * cols];
                let x3 = &x_q[(t + 3) * cols..(t + 4) * cols];
                let (d0, d1) = dot2x4_q4_g64_wasm(
                    w0,
                    s0,
                    w1,
                    s1,
                    x0,
                    x1,
                    x2,
                    x3,
                    &g8_all[t * groups..(t + 1) * groups],
                    &g8_all[(t + 1) * groups..(t + 2) * groups],
                    &g8_all[(t + 2) * groups..(t + 3) * groups],
                    &g8_all[(t + 3) * groups..(t + 4) * groups],
                    groups,
                );
                for j in 0..4 {
                    let xs = x_scales[t + j];
                    let o = (t + j) * rows + r;
                    out[o] = d0[j] * xs;
                    out[o + 1] = d1[j] * xs;
                }
                t += 4;
            }
            match seq - t {
                3 => {
                    let x0 = &x_q[t * cols..(t + 1) * cols];
                    let x1 = &x_q[(t + 1) * cols..(t + 2) * cols];
                    let x2 = &x_q[(t + 2) * cols..(t + 3) * cols];
                    let (d0, d1) = dot2x3_q4_g64_wasm(
                        w0,
                        s0,
                        w1,
                        s1,
                        x0,
                        x1,
                        x2,
                        &g8_all[t * groups..(t + 1) * groups],
                        &g8_all[(t + 1) * groups..(t + 2) * groups],
                        &g8_all[(t + 2) * groups..(t + 3) * groups],
                        groups,
                    );
                    for j in 0..3 {
                        let xs = x_scales[t + j];
                        let o = (t + j) * rows + r;
                        out[o] = d0[j] * xs;
                        out[o + 1] = d1[j] * xs;
                    }
                }
                2 => {
                    let x0 = &x_q[t * cols..(t + 1) * cols];
                    let x1 = &x_q[(t + 1) * cols..(t + 2) * cols];
                    let (d0, d1) = dot2x2_q4_g64_wasm(
                        w0,
                        s0,
                        w1,
                        s1,
                        x0,
                        x1,
                        &g8_all[t * groups..(t + 1) * groups],
                        &g8_all[(t + 1) * groups..(t + 2) * groups],
                        groups,
                    );
                    for j in 0..2 {
                        let xs = x_scales[t + j];
                        let o = (t + j) * rows + r;
                        out[o] = d0[j] * xs;
                        out[o + 1] = d1[j] * xs;
                    }
                }
                1 => {
                    let x0 = &x_q[t * cols..(t + 1) * cols];
                    let (d0, d1) = dot2x1_q4_g64_wasm(
                        w0,
                        s0,
                        w1,
                        s1,
                        x0,
                        &g8_all[t * groups..(t + 1) * groups],
                        groups,
                    );
                    let xs = x_scales[t];
                    let o = t * rows + r;
                    out[o] = d0 * xs;
                    out[o + 1] = d1 * xs;
                }
                _ => {}
            }
            r += 2;
        }
        if r < rows {
            let w_row = &w_q4[r * row_bytes..(r + 1) * row_bytes];
            let s_row = &w_scales[r * groups..(r + 1) * groups];
            for t in 0..seq {
                let x_row = &x_q[t * cols..(t + 1) * cols];
                out[t * rows + r] = dot_q4_g64_i8_with_g8(
                    w_row,
                    s_row,
                    x_row,
                    &g8_all[t * groups..(t + 1) * groups],
                    groups,
                ) * x_scales[t];
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut t = 0usize;
        while t + 4 <= seq {
            let (x0c, _) = x_q[t * cols..(t + 1) * cols].as_chunks::<64>();
            let (x1c, _) = x_q[(t + 1) * cols..(t + 2) * cols].as_chunks::<64>();
            let (x2c, _) = x_q[(t + 2) * cols..(t + 3) * cols].as_chunks::<64>();
            let (x3c, _) = x_q[(t + 3) * cols..(t + 4) * cols].as_chunks::<64>();
            let g8_0 = &g8_all[t * groups..(t + 1) * groups];
            let g8_1 = &g8_all[(t + 1) * groups..(t + 2) * groups];
            let g8_2 = &g8_all[(t + 2) * groups..(t + 3) * groups];
            let g8_3 = &g8_all[(t + 3) * groups..(t + 4) * groups];
            let xs0 = x_scales[t];
            let xs1 = x_scales[t + 1];
            let xs2 = x_scales[t + 2];
            let xs3 = x_scales[t + 3];
            let o0 = t * rows;
            let o1 = (t + 1) * rows;
            let o2 = (t + 2) * rows;
            let o3 = (t + 3) * rows;

            for r in 0..rows {
                let (wc, _) = w_q4[r * row_bytes..(r + 1) * row_bytes].as_chunks::<32>();
                let s_row = &w_scales[r * groups..(r + 1) * groups];
                let (mut f0, mut f1, mut f2, mut f3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for g in 0..groups {
                    let wb = &wc[g];
                    let mut lo0 = [0i8; 16];
                    let mut hi0 = [0i8; 16];
                    let mut lo1 = [0i8; 16];
                    let mut hi1 = [0i8; 16];
                    for k in 0..16 {
                        let b0 = wb[k];
                        let b1 = wb[16 + k];
                        lo0[k] = (b0 & 0x0F) as i8;
                        hi0[k] = (b0 >> 4) as i8;
                        lo1[k] = (b1 & 0x0F) as i8;
                        hi1[k] = (b1 >> 4) as i8;
                    }
                    let (c0, _) = x0c[g].as_chunks::<16>();
                    let (c1, _) = x1c[g].as_chunks::<16>();
                    let (c2, _) = x2c[g].as_chunks::<16>();
                    let (c3, _) = x3c[g].as_chunks::<16>();
                    let a0 = (dot_i8_chunk16(&lo0, &c0[0]) + dot_i8_chunk16(&hi0, &c0[1]))
                        + (dot_i8_chunk16(&lo1, &c0[2]) + dot_i8_chunk16(&hi1, &c0[3]))
                        - g8_0[g];
                    let a1 = (dot_i8_chunk16(&lo0, &c1[0]) + dot_i8_chunk16(&hi0, &c1[1]))
                        + (dot_i8_chunk16(&lo1, &c1[2]) + dot_i8_chunk16(&hi1, &c1[3]))
                        - g8_1[g];
                    let a2 = (dot_i8_chunk16(&lo0, &c2[0]) + dot_i8_chunk16(&hi0, &c2[1]))
                        + (dot_i8_chunk16(&lo1, &c2[2]) + dot_i8_chunk16(&hi1, &c2[3]))
                        - g8_2[g];
                    let a3 = (dot_i8_chunk16(&lo0, &c3[0]) + dot_i8_chunk16(&hi0, &c3[1]))
                        + (dot_i8_chunk16(&lo1, &c3[2]) + dot_i8_chunk16(&hi1, &c3[3]))
                        - g8_3[g];
                    let ws = s_row[g];
                    f0 += (a0 as f32) * ws;
                    f1 += (a1 as f32) * ws;
                    f2 += (a2 as f32) * ws;
                    f3 += (a3 as f32) * ws;
                }
                out[o0 + r] = f0 * xs0;
                out[o1 + r] = f1 * xs1;
                out[o2 + r] = f2 * xs2;
                out[o3 + r] = f3 * xs3;
            }
            t += 4;
        }
        while t < seq {
            matvec_q4_g64_prequant(
                w_q4,
                w_scales,
                &x_q[t * cols..(t + 1) * cols],
                x_scales[t],
                None,
                rows,
                cols,
                &mut out[t * rows..(t + 1) * rows],
            );
            t += 1;
        }
    }
}

/// 4-row-tiled Q4_G64 shortlist output projection:
/// `out[i] = dot_q4_g64_i8(embed[active_vocab[i]], u_q) * u_scale + out_bias[tok]`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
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
    let groups = r / 64;
    let row_bytes = r / 2;
    if groups == 0 || row_bytes == 0 {
        return;
    }
    let n = active_vocab.len().min(out.len());
    let u_slice = &u_q[..r];
    let mut g8_stack = [0i32; MAX_STACK_Q4_GROUPS];
    let mut g8_heap = alloc::vec::Vec::new();
    let u_g8: &[i32] = if groups <= MAX_STACK_Q4_GROUPS {
        compute_group_sums_x8(u_slice, groups, &mut g8_stack[..groups]);
        &g8_stack[..groups]
    } else {
        g8_heap.resize(groups, 0);
        compute_group_sums_x8(u_slice, groups, &mut g8_heap);
        &g8_heap
    };

    let mut i = 0usize;
    while i + 4 <= n {
        let t0 = usize::from(active_vocab[i]);
        let t1 = usize::from(active_vocab[i + 1]);
        let t2 = usize::from(active_vocab[i + 2]);
        let t3 = usize::from(active_vocab[i + 3]);
        let dots = dot4_q4_g64_i8_with_g8(
            &embed_q4[t0 * row_bytes..(t0 + 1) * row_bytes],
            &embed_scales[t0 * groups..(t0 + 1) * groups],
            &embed_q4[t1 * row_bytes..(t1 + 1) * row_bytes],
            &embed_scales[t1 * groups..(t1 + 1) * groups],
            &embed_q4[t2 * row_bytes..(t2 + 1) * row_bytes],
            &embed_scales[t2 * groups..(t2 + 1) * groups],
            &embed_q4[t3 * row_bytes..(t3 + 1) * row_bytes],
            &embed_scales[t3 * groups..(t3 + 1) * groups],
            u_slice,
            u_g8,
            groups,
        );
        out[i] = dots[0] * u_scale + out_bias[t0];
        out[i + 1] = dots[1] * u_scale + out_bias[t1];
        out[i + 2] = dots[2] * u_scale + out_bias[t2];
        out[i + 3] = dots[3] * u_scale + out_bias[t3];
        i += 4;
    }
    while i < n {
        let tid = usize::from(active_vocab[i]);
        let rb = tid * row_bytes;
        let sb = tid * groups;
        out[i] = dot_q4_g64_i8_with_g8(
            &embed_q4[rb..rb + row_bytes],
            &embed_scales[sb..sb + groups],
            u_slice,
            u_g8,
            groups,
        ) * u_scale
            + out_bias[tid];
        i += 1;
    }
}

/// Paired 2-beam Q4_G64 shortlist output projection sharing one `active_vocab` stream:
/// unpacks each Q4 embedding nibble row ONCE for both beams (`dot2x2_q4_g64_wasm`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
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
    let groups = r / 64;
    let row_bytes = r / 2;
    if groups == 0 || row_bytes == 0 {
        return;
    }
    let n = active_vocab.len().min(out0.len()).min(out1.len());
    let u0 = &u_q0[..r];
    let u1 = &u_q1[..r];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut g8_0 = [0i32; MAX_STACK_Q4_GROUPS];
        let mut g8_1 = [0i32; MAX_STACK_Q4_GROUPS];
        let mut g8_0_h = alloc::vec::Vec::new();
        let mut g8_1_h = alloc::vec::Vec::new();
        let (ug0, ug1): (&[i32], &[i32]) = if groups <= MAX_STACK_Q4_GROUPS {
            compute_group_sums_x8(u0, groups, &mut g8_0[..groups]);
            compute_group_sums_x8(u1, groups, &mut g8_1[..groups]);
            (&g8_0[..groups], &g8_1[..groups])
        } else {
            g8_0_h.resize(groups, 0);
            g8_1_h.resize(groups, 0);
            compute_group_sums_x8(u0, groups, &mut g8_0_h);
            compute_group_sums_x8(u1, groups, &mut g8_1_h);
            (&g8_0_h, &g8_1_h)
        };

        let mut i = 0usize;
        while i + 2 <= n {
            let t0 = usize::from(active_vocab[i]);
            let t1 = usize::from(active_vocab[i + 1]);
            let (d0, d1) = dot2x2_q4_g64_wasm(
                &embed_q4[t0 * row_bytes..(t0 + 1) * row_bytes],
                &embed_scales[t0 * groups..(t0 + 1) * groups],
                &embed_q4[t1 * row_bytes..(t1 + 1) * row_bytes],
                &embed_scales[t1 * groups..(t1 + 1) * groups],
                u0,
                u1,
                ug0,
                ug1,
                groups,
            );
            let b0 = out_bias[t0];
            let b1 = out_bias[t1];
            out0[i] = d0[0] * u_scale0 + b0;
            out1[i] = d0[1] * u_scale1 + b0;
            out0[i + 1] = d1[0] * u_scale0 + b1;
            out1[i + 1] = d1[1] * u_scale1 + b1;
            i += 2;
        }
        if i < n {
            let tid = usize::from(active_vocab[i]);
            let rb = tid * row_bytes;
            let sb = tid * groups;
            let b = out_bias[tid];
            out0[i] = dot_q4_g64_i8_with_g8(
                &embed_q4[rb..rb + row_bytes],
                &embed_scales[sb..sb + groups],
                u0,
                ug0,
                groups,
            ) * u_scale0
                + b;
            out1[i] = dot_q4_g64_i8_with_g8(
                &embed_q4[rb..rb + row_bytes],
                &embed_scales[sb..sb + groups],
                u1,
                ug1,
                groups,
            ) * u_scale1
                + b;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        shortlist_logits_q4_g64(
            embed_q4,
            embed_scales,
            out_bias,
            u0,
            u_scale0,
            r,
            &active_vocab[..n],
            &mut out0[..n],
        );
        shortlist_logits_q4_g64(
            embed_q4,
            embed_scales,
            out_bias,
            u1,
            u_scale1,
            r,
            &active_vocab[..n],
            &mut out1[..n],
        );
    }
}

/// 4-wide SIMD dot product of two `f32` slices.
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = f32x4_splat(0.0);
        for (av, bv) in ac.iter().zip(bc.iter()) {
            acc = f32x4_add(acc, f32x4_mul(load_f32x4(av), load_f32x4(bv)));
        }
        let mut sum = hsum_f32x4(acc);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += x * y;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for (&av, &bv) in ac.iter().zip(bc.iter()) {
            s0 += av[0] * bv[0];
            s1 += av[1] * bv[1];
            s2 += av[2] * bv[2];
            s3 += av[3] * bv[3];
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += x * y;
        }
        sum
    }
}

/// Computes 4 simultaneous `f32` dot products sharing one `x` vector (4-way unrolled accumulators).
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
#[must_use]
pub fn dot4_f32(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], x: &[f32]) -> [f32; 4] {
    let n = x.len();
    let (xc, xr) = x.as_chunks::<4>();
    let (c0, t0) = r0[..n].as_chunks::<4>();
    let (c1, t1) = r1[..n].as_chunks::<4>();
    let (c2, t2) = r2[..n].as_chunks::<4>();
    let (c3, t3) = r3[..n].as_chunks::<4>();
    let m = xc
        .len()
        .min(c0.len())
        .min(c1.len())
        .min(c2.len())
        .min(c3.len());
    let xc = &xc[..m];
    let c0 = &c0[..m];
    let c1 = &c1[..m];
    let c2 = &c2[..m];
    let c3 = &c3[..m];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        for k in 0..m {
            let vx = load_f32x4(&xc[k]);
            a0 = f32x4_add(a0, f32x4_mul(load_f32x4(&c0[k]), vx));
            a1 = f32x4_add(a1, f32x4_mul(load_f32x4(&c1[k]), vx));
            a2 = f32x4_add(a2, f32x4_mul(load_f32x4(&c2[k]), vx));
            a3 = f32x4_add(a3, f32x4_mul(load_f32x4(&c3[k]), vx));
        }
        let mut s0 = hsum_f32x4(a0);
        let mut s1 = hsum_f32x4(a1);
        let mut s2 = hsum_f32x4(a2);
        let mut s3 = hsum_f32x4(a3);
        let rem = xr
            .len()
            .min(t0.len())
            .min(t1.len())
            .min(t2.len())
            .min(t3.len());
        for k in 0..rem {
            let xv = xr[k];
            s0 += t0[k] * xv;
            s1 += t1[k] * xv;
            s2 += t2[k] * xv;
            s3 += t3[k] * xv;
        }
        [s0, s1, s2, s3]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (mut a00, mut a01, mut a02, mut a03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a10, mut a11, mut a12, mut a13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a20, mut a21, mut a22, mut a23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a30, mut a31, mut a32, mut a33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for k in 0..m {
            let xv = xc[k];
            let v0 = c0[k];
            let v1 = c1[k];
            let v2 = c2[k];
            let v3 = c3[k];
            a00 += v0[0] * xv[0];
            a01 += v0[1] * xv[1];
            a02 += v0[2] * xv[2];
            a03 += v0[3] * xv[3];
            a10 += v1[0] * xv[0];
            a11 += v1[1] * xv[1];
            a12 += v1[2] * xv[2];
            a13 += v1[3] * xv[3];
            a20 += v2[0] * xv[0];
            a21 += v2[1] * xv[1];
            a22 += v2[2] * xv[2];
            a23 += v2[3] * xv[3];
            a30 += v3[0] * xv[0];
            a31 += v3[1] * xv[1];
            a32 += v3[2] * xv[2];
            a33 += v3[3] * xv[3];
        }
        let mut s0 = (a00 + a01) + (a02 + a03);
        let mut s1 = (a10 + a11) + (a12 + a13);
        let mut s2 = (a20 + a21) + (a22 + a23);
        let mut s3 = (a30 + a31) + (a32 + a33);
        let rem = xr
            .len()
            .min(t0.len())
            .min(t1.len())
            .min(t2.len())
            .min(t3.len());
        for k in 0..rem {
            let xv = xr[k];
            s0 += t0[k] * xv;
            s1 += t1[k] * xv;
            s2 += t2[k] * xv;
            s3 += t3[k] * xv;
        }
        [s0, s1, s2, s3]
    }
}

/// 4-row-tiled matrix-vector product `out[r] = dot(w[r, ..], x) + bias[r]`.
/// `w` is row-major `[rows, cols]`.
#[inline(never)]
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
        let mut v0 = dots[0];
        let mut v1 = dots[1];
        let mut v2 = dots[2];
        let mut v3 = dots[3];
        if let Some(b) = bias
            && r + 4 <= b.len()
        {
            v0 += b[r];
            v1 += b[r + 1];
            v2 += b[r + 2];
            v3 += b[r + 3];
        }
        out[r] = v0;
        out[r + 1] = v1;
        out[r + 2] = v2;
        out[r + 3] = v3;
        r += 4;
    }
    while r < r_lim {
        let row_start = r * cols;
        let row = &w[row_start..row_start + cols];
        let mut val = dot_f32(row, x_slice);
        if let Some(b) = bias
            && let Some(&bv) = b.get(r)
        {
            val += bv;
        }
        out[r] = val;
        r += 1;
    }
}

/// 4-token-tiled FP32 GEMM (`out[t, r] = dot(w[r], x[t])`).
/// `x` is `[seq, cols]`, `w` is `[rows, cols]`, `out` is `[seq, rows]`.
#[inline(never)]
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
        let o0 = t * rows;
        let o1 = (t + 1) * rows;
        let o2 = (t + 2) * rows;
        let o3 = (t + 3) * rows;

        for r in 0..rows {
            let w_row = &w[r * cols..(r + 1) * cols];
            let dots = dot4_f32(x0, x1, x2, x3, w_row);
            out[o0 + r] = dots[0];
            out[o1 + r] = dots[1];
            out[o2 + r] = dots[2];
            out[o3 + r] = dots[3];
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

/// 4-row-tiled FP32 shortlist output projection.
#[inline(never)]
pub fn shortlist_logits_f32(
    embed_data: &[f32],
    out_bias: &[f32],
    u: &[f32],
    r: usize,
    active_vocab: &[u16],
    out: &mut [f32],
) {
    let n = active_vocab.len().min(out.len());
    let u_slice = &u[..r];
    let mut i = 0usize;
    while i + 4 <= n {
        let t0 = usize::from(active_vocab[i]);
        let t1 = usize::from(active_vocab[i + 1]);
        let t2 = usize::from(active_vocab[i + 2]);
        let t3 = usize::from(active_vocab[i + 3]);
        let dots = dot4_f32(
            &embed_data[t0 * r..(t0 + 1) * r],
            &embed_data[t1 * r..(t1 + 1) * r],
            &embed_data[t2 * r..(t2 + 1) * r],
            &embed_data[t3 * r..(t3 + 1) * r],
            u_slice,
        );
        out[i] = dots[0] + out_bias[t0];
        out[i + 1] = dots[1] + out_bias[t1];
        out[i + 2] = dots[2] + out_bias[t2];
        out[i + 3] = dots[3] + out_bias[t3];
        i += 4;
    }
    while i < n {
        let tid = usize::from(active_vocab[i]);
        let row = &embed_data[tid * r..(tid + 1) * r];
        out[i] = dot_f32(row, u_slice) + out_bias[tid];
        i += 1;
    }
}

/// Vectorized `dst[i] += alpha * src[i]`.
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let va = f32x4_splat(alpha);
        for (dv, sv) in dc.iter_mut().zip(sc.iter()) {
            store_f32x4(dv, f32x4_add(load_f32x4(dv), f32x4_mul(load_f32x4(sv), va)));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (dv, sv) in dc.iter_mut().zip(sc.iter()) {
            dv[0] += alpha * sv[0];
            dv[1] += alpha * sv[1];
            dv[2] += alpha * sv[2];
            dv[3] += alpha * sv[3];
        }
    }
    for (d, &s) in dr.iter_mut().zip(sr.iter()) {
        *d += alpha * s;
    }
}

/// 4-way fused attention value accumulation (cuts `dst` loads/stores by 4x):
/// `dst[i] += w0 * v0[i] + w1 * v1[i] + w2 * v2[i] + w3 * v3[i]`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn axpy4_f32(
    dst: &mut [f32],
    v0: &[f32],
    w0: f32,
    v1: &[f32],
    w1: f32,
    v2: &[f32],
    w2: f32,
    v3: &[f32],
    w3: f32,
) {
    let n = dst
        .len()
        .min(v0.len())
        .min(v1.len())
        .min(v2.len())
        .min(v3.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (c0, r0) = v0[..n].as_chunks::<4>();
    let (c1, r1) = v1[..n].as_chunks::<4>();
    let (c2, r2) = v2[..n].as_chunks::<4>();
    let (c3, r3) = v3[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vw0 = f32x4_splat(w0);
        let vw1 = f32x4_splat(w1);
        let vw2 = f32x4_splat(w2);
        let vw3 = f32x4_splat(w3);
        for ((((dv, s0), s1), s2), s3) in dc
            .iter_mut()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            let mut acc = f32x4_add(load_f32x4(dv), f32x4_mul(load_f32x4(s0), vw0));
            acc = f32x4_add(acc, f32x4_mul(load_f32x4(s1), vw1));
            acc = f32x4_add(acc, f32x4_mul(load_f32x4(s2), vw2));
            acc = f32x4_add(acc, f32x4_mul(load_f32x4(s3), vw3));
            store_f32x4(dv, acc);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((((dv, s0), s1), s2), s3) in dc
            .iter_mut()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            for j in 0..4 {
                dv[j] = (((dv[j] + w0 * s0[j]) + w1 * s1[j]) + w2 * s2[j]) + w3 * s3[j];
            }
        }
    }
    for k in 0..dr.len() {
        dr[k] = (((dr[k] + w0 * r0[k]) + w1 * r1[k]) + w2 * r2[k]) + w3 * r3[k];
    }
}

/// Vectorized in-place slice addition: `dst[i] += src[i]`.
#[inline(never)]
pub fn add_slice_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for (dv, sv) in dc.iter_mut().zip(sc.iter()) {
            store_f32x4(dv, f32x4_add(load_f32x4(dv), load_f32x4(sv)));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (dv, sv) in dc.iter_mut().zip(sc.iter()) {
            dv[0] += sv[0];
            dv[1] += sv[1];
            dv[2] += sv[2];
            dv[3] += sv[3];
        }
    }
    for (d, &s) in dr.iter_mut().zip(sr.iter()) {
        *d += s;
    }
}

/// Vectorized in-place scaled residual addition: `dst[i] += scale[i] * src[i]`.
#[inline(never)]
pub fn add_scaled_slice_f32(dst: &mut [f32], scale: &[f32], src: &[f32]) {
    let n = dst.len().min(scale.len()).min(src.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (kc, kr) = scale[..n].as_chunks::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for ((dv, kv), sv) in dc.iter_mut().zip(kc.iter()).zip(sc.iter()) {
            store_f32x4(
                dv,
                f32x4_add(load_f32x4(dv), f32x4_mul(load_f32x4(kv), load_f32x4(sv))),
            );
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((dv, kv), sv) in dc.iter_mut().zip(kc.iter()).zip(sc.iter()) {
            dv[0] += kv[0] * sv[0];
            dv[1] += kv[1] * sv[1];
            dv[2] += kv[2] * sv[2];
            dv[3] += kv[3] * sv[3];
        }
    }
    for ((d, &k), &s) in dr.iter_mut().zip(kr.iter()).zip(sr.iter()) {
        *d += k * s;
    }
}

/// RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
#[inline(never)]
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(weight.len()).min(out.len());
    if n == 0 {
        return;
    }
    let ms = dot_f32(&x[..n], &x[..n]) / (n as f32);
    let inv_rms = 1.0 / (ms + eps).sqrt();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vinv = f32x4_splat(inv_rms);
        let (xc, xr) = x[..n].as_chunks::<4>();
        let (wc, wr) = weight[..n].as_chunks::<4>();
        let (oc, or) = out[..n].as_chunks_mut::<4>();
        for ((xv, wv), ov) in xc.iter().zip(wc.iter()).zip(oc.iter_mut()) {
            store_f32x4(
                ov,
                f32x4_mul(f32x4_mul(load_f32x4(xv), vinv), load_f32x4(wv)),
            );
        }
        for ((&xv, &wv), ov) in xr.iter().zip(wr.iter()).zip(or.iter_mut()) {
            *ov = xv * inv_rms * wv;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..n {
            out[i] = x[i] * inv_rms * weight[i];
        }
    }
}

/// Vectorized SwiGLU activation: `gate[i] = silu(gate[i]) * up[i]`.
#[inline(never)]
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    let n = gate.len().min(up.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let one = f32x4_splat(1.0);
        let (gc, gr) = gate[..n].as_chunks_mut::<4>();
        let (uc, ur) = up[..n].as_chunks::<4>();
        for (gv, uv) in gc.iter_mut().zip(uc.iter()) {
            let g = load_f32x4(gv);
            let sig = f32x4_div(one, f32x4_add(one, exp_fast_f32x4(f32x4_neg(g))));
            store_f32x4(gv, f32x4_mul(f32x4_mul(g, sig), load_f32x4(uv)));
        }
        for (g, &u) in gr.iter_mut().zip(ur.iter()) {
            *g = silu_fast(*g) * u;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (g, &u) in gate[..n].iter_mut().zip(up[..n].iter()) {
            *g = silu_fast(*g) * u;
        }
    }
}

/// Vectorized SSRU recurrence step:
/// `fg = sigmoid(f_gate[i]); state[i] = fg * state[i] + (1 - fg) * c_cand[i]; x[i] += state[i]`.
#[inline(never)]
pub fn ssru_step_inplace(f_gate: &[f32], c_cand: &[f32], state: &mut [f32], x: &mut [f32]) {
    let n = f_gate.len().min(c_cand.len()).min(state.len()).min(x.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let one = f32x4_splat(1.0);
        let (fc, fr) = f_gate[..n].as_chunks::<4>();
        let (cc, cr) = c_cand[..n].as_chunks::<4>();
        let (sc, sr) = state[..n].as_chunks_mut::<4>();
        let (xc, xr) = x[..n].as_chunks_mut::<4>();
        for (((fv, cv), sv), xv) in fc
            .iter()
            .zip(cc.iter())
            .zip(sc.iter_mut())
            .zip(xc.iter_mut())
        {
            let fg = f32x4_div(
                one,
                f32x4_add(one, exp_fast_f32x4(f32x4_neg(load_f32x4(fv)))),
            );
            let st = f32x4_add(
                f32x4_mul(fg, load_f32x4(sv)),
                f32x4_mul(f32x4_sub(one, fg), load_f32x4(cv)),
            );
            store_f32x4(sv, st);
            store_f32x4(xv, f32x4_add(load_f32x4(xv), st));
        }
        for (((&fv, &cv), sv), xv) in fr
            .iter()
            .zip(cr.iter())
            .zip(sr.iter_mut())
            .zip(xr.iter_mut())
        {
            let fg = sigmoid_fast(fv);
            *sv = fg * *sv + (1.0 - fg) * cv;
            *xv += *sv;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..n {
            let fg = sigmoid_fast(f_gate[i]);
            state[i] = fg * state[i] + (1.0 - fg) * c_cand[i];
            x[i] += state[i];
        }
    }
}

/// Numerically stable in-place softmax over `logits`.
#[inline(never)]
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (lc, lr) = logits.as_chunks::<4>();
        let mut vmax = f32x4_splat(f32::NEG_INFINITY);
        for c in lc {
            vmax = f32x4_pmax(vmax, load_f32x4(c));
        }
        let mut max_v = f32x4_extract_lane::<0>(vmax)
            .max(f32x4_extract_lane::<1>(vmax))
            .max(f32x4_extract_lane::<2>(vmax).max(f32x4_extract_lane::<3>(vmax)));
        for &v in lr {
            if v > max_v {
                max_v = v;
            }
        }

        let vmax_s = f32x4_splat(max_v);
        let mut sum = 0.0f32;
        let (lcm, lrm) = logits.as_chunks_mut::<4>();
        for c in lcm.iter_mut() {
            let e = exp_fast_f32x4(f32x4_sub(load_f32x4(c), vmax_s));
            store_f32x4(c, e);
            sum = (((sum + c[0]) + c[1]) + c[2]) + c[3];
        }
        for v in lrm.iter_mut() {
            let e = exp_fast(*v - max_v);
            *v = e;
            sum += e;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            let vinv = f32x4_splat(inv);
            let (lcm2, lrm2) = logits.as_chunks_mut::<4>();
            for c in lcm2.iter_mut() {
                store_f32x4(c, f32x4_mul(load_f32x4(c), vinv));
            }
            for v in lrm2.iter_mut() {
                *v *= inv;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut max_v = f32::NEG_INFINITY;
        for &v in logits.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum = 0.0f32;
        for v in logits.iter_mut() {
            let e = exp_fast(*v - max_v);
            *v = e;
            sum += e;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in logits.iter_mut() {
                *v *= inv;
            }
        }
    }
}

/// Applies rotary positional embedding (RoPE) in-place using precomputed `(cos, sin)` slices of length `head.len() / 2`.
#[inline]
pub fn apply_rope_head_table(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let (h0, h1) = head.split_at_mut(half);
    let (h0c, h0r) = h0.as_chunks_mut::<4>();
    let (h1c, h1r) = h1[..half].as_chunks_mut::<4>();
    let (cc, cr) = cos[..half].as_chunks::<4>();
    let (sc, sr) = sin[..half].as_chunks::<4>();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for k in 0..h0c.len() {
            let x0 = load_f32x4(&h0c[k]);
            let x1 = load_f32x4(&h1c[k]);
            let c = load_f32x4(&cc[k]);
            let s = load_f32x4(&sc[k]);
            let y0 = f32x4_sub(f32x4_mul(x0, c), f32x4_mul(x1, s));
            let y1 = f32x4_add(f32x4_mul(x0, s), f32x4_mul(x1, c));
            h0c[k] = [
                f32x4_extract_lane::<0>(y0),
                f32x4_extract_lane::<1>(y0),
                f32x4_extract_lane::<2>(y0),
                f32x4_extract_lane::<3>(y0),
            ];
            h1c[k] = [
                f32x4_extract_lane::<0>(y1),
                f32x4_extract_lane::<1>(y1),
                f32x4_extract_lane::<2>(y1),
                f32x4_extract_lane::<3>(y1),
            ];
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for k in 0..h0c.len() {
            for j in 0..4 {
                let x0 = h0c[k][j];
                let x1 = h1c[k][j];
                let c = cc[k][j];
                let s = sc[k][j];
                h0c[k][j] = x0 * c - x1 * s;
                h1c[k][j] = x0 * s + x1 * c;
            }
        }
    }
    for k in 0..h0r.len() {
        let x0 = h0r[k];
        let x1 = h1r[k];
        let c = cr[k];
        let s = sr[k];
        h0r[k] = x0 * c - x1 * s;
        h1r[k] = x0 * s + x1 * c;
    }
}

/// Applies rotary positional embedding (RoPE, base 10000.0) in-place to a single head vector.
pub fn apply_rope_head_inplace(head: &mut [f32], pos: usize, theta_base: f32) {
    let half = head.len() / 2;
    let d_f = (half * 2) as f32;
    let p_f = pos as f32;
    for i in 0..half {
        let inv_freq = powf_fast(theta_base, -((2 * i) as f32) / d_f);
        let angle = p_f * inv_freq;
        let (s, c) = sin_cos_fast(angle);
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::quantize_row_i8;
    use alloc::vec;

    #[test]
    fn fast_transcendentals_match_std() {
        for i in -40..=40 {
            let x = i as f32 * 0.25;
            let e_err = (exp_fast(x) - x.exp()).abs() / x.exp().max(1e-6);
            assert!(e_err < 2e-6, "exp error {e_err} at {x}");
            let (s, c) = sin_cos_fast(x);
            assert!((s - x.sin()).abs() < 2e-6);
            assert!((c - x.cos()).abs() < 2e-6);
        }
        for i in 1..=50 {
            let x = i as f32 * 0.37;
            assert!((ln_fast(x) - x.ln()).abs() < 2e-6);
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v = [1.0, 2.0, -3.0, 4.5];
        softmax_inplace(&mut v);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
        assert!(v[3] > v[1] && v[1] > v[0] && v[0] > v[2]);
    }

    #[test]
    fn tiled_i8_and_f32_kernels_match_reference() {
        let rows = 13;
        let cols = 37;
        let seq = 7;
        let mut w_f32 = vec![0.0f32; rows * cols];
        let mut x_f32 = vec![0.0f32; seq * cols];
        for (i, v) in w_f32.iter_mut().enumerate() {
            *v = (((i * 31) % 97) as f32 - 48.0) * 0.02;
        }
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = (((i * 17) % 89) as f32 - 44.0) * 0.03;
        }

        // Quantize weights per row.
        let mut w_q = alloc::vec::Vec::with_capacity(rows * cols);
        let mut w_s = alloc::vec::Vec::with_capacity(rows);
        for r in 0..rows {
            let (s, q) = quantize_row_i8(&w_f32[r * cols..(r + 1) * cols]);
            w_s.push(s);
            w_q.extend_from_slice(&q);
        }

        // Reference via scalar dot_f32.
        let mut ref_out = vec![0.0f32; seq * rows];
        for t in 0..seq {
            for r in 0..rows {
                ref_out[t * rows + r] = dot_f32(
                    &w_f32[r * cols..(r + 1) * cols],
                    &x_f32[t * cols..(t + 1) * cols],
                );
            }
        }

        // Tiled FP32 GEMM must match reference to < 1e-5.
        let mut f32_out = vec![0.0f32; seq * rows];
        matmul_batch_f32(&w_f32, &x_f32, seq, rows, cols, &mut f32_out);
        for (a, b) in ref_out.iter().zip(f32_out.iter()) {
            assert!((a - b).abs() < 1e-5, "f32 gemm mismatch: {a} vs {b}");
        }

        // Tiled INT8 GEMM vs FP32 reference.
        let mut x_q = vec![0i8; seq * cols];
        let mut x_s = vec![0.0f32; seq];
        for t in 0..seq {
            x_s[t] = quantize_vec_i8(
                &x_f32[t * cols..(t + 1) * cols],
                &mut x_q[t * cols..(t + 1) * cols],
            );
        }
        let mut i8_out = vec![0.0f32; seq * rows];
        matmul_batch_i8_prequant(&w_q, &w_s, &x_q, &x_s, seq, rows, cols, &mut i8_out);
        for (a, b) in ref_out.iter().zip(i8_out.iter()) {
            assert!((a - b).abs() < 0.08, "i8 gemm mismatch: {a} vs {b}");
        }

        // Single-vector matvec_i8 must match matmul_batch_i8_prequant row 0 bit-identically.
        let mut mv_out = vec![0.0f32; rows];
        let mut q_buf = vec![0i8; cols];
        matvec_i8(
            &w_q,
            &w_s,
            &x_f32[0..cols],
            &mut q_buf,
            None,
            rows,
            cols,
            &mut mv_out,
        );
        assert_eq!(&mv_out[..], &i8_out[0..rows]);
    }

    #[test]
    fn f32_f16_roundtrip_and_edge_cases() {
        // Exhaustive bit-exact roundtrip for every finite f16 bit pattern.
        for h in 0u16..=u16::MAX {
            let exp = (h >> 10) & 0x1F;
            if exp == 31 {
                continue;
            }
            let f = f16_to_f32(h);
            assert!(f.is_finite(), "expected finite f32 for f16 0x{h:04x}");
            assert_eq!(f32_to_f16(f), h, "f16 roundtrip failed for 0x{h:04x} ({f})");
        }

        // Exact landmark values.
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x7BFF), 65_504.0);
        assert_eq!(f16_to_f32(0xFBFF), -65_504.0);
        // Smallest positive subnormal = 2^-24, smallest normal = 2^-14.
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(2.0f32.powi(-14)), 0x0400);

        // Overflow / Inf clamping to max finite f16 (±65504.0).
        assert_eq!(f16_to_f32(f32_to_f16(1.0e8)), 65_504.0);
        assert_eq!(f16_to_f32(f32_to_f16(-1.0e8)), -65_504.0);
        assert_eq!(f16_to_f32(f32_to_f16(f32::INFINITY)), 65_504.0);
        assert_eq!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)), -65_504.0);

        // Underflow to signed zero.
        assert_eq!(f32_to_f16(1.0e-10), 0x0000);
        assert_eq!(f32_to_f16(-1.0e-10), 0x8000);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn q4_g64_kernels_match_scalar_reference() {
        use crate::weights::WeightMatrix;

        let rows = 13;
        let cols = 192; // 3 groups of 64
        let max_seq = 7;
        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, v) in w_f32.iter_mut().enumerate() {
            // Leave row 5 group 1 all-zero to test zero-scale safety.
            let r = i / cols;
            let c = i % cols;
            if r == 5 && (64..128).contains(&c) {
                *v = 0.0;
            } else {
                *v = (((i * 37) % 101) as f32 - 50.0) * 0.015;
            }
        }
        let mut x_f32 = vec![0.0f32; max_seq * cols];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = (((i * 19) % 89) as f32 - 44.0) * 0.025;
        }
        let bias: alloc::vec::Vec<f32> = (0..rows).map(|r| (r as f32 - 6.0) * 0.05).collect();

        let q4 = WeightMatrix::quantize_q4_g64_from_f32(&w_f32, rows, cols);
        let WeightMatrix::Q4G64 {
            data: w_q4,
            scales: w_s16,
            ..
        } = q4
        else {
            panic!("expected Q4G64 for cols={cols}");
        };

        // Dequantize all rows to verify dequant_row_q4_g64 and build exact scalar reference.
        let mut w_deq = vec![0.0f32; rows * cols];
        let row_bytes = cols / 2;
        let groups = cols / 64;
        for r in 0..rows {
            dequant_row_q4_g64(
                &w_q4[r * row_bytes..(r + 1) * row_bytes],
                &w_s16[r * groups..(r + 1) * groups],
                cols,
                &mut w_deq[r * cols..(r + 1) * cols],
            );
        }
        for (a, b) in w_f32.iter().zip(w_deq.iter()) {
            assert!((a - b).abs() < 0.12, "q4 dequant err too large: {a} vs {b}");
        }

        let mut x_q = vec![0i8; max_seq * cols];
        let mut x_s = vec![0.0f32; max_seq];
        for t in 0..max_seq {
            x_s[t] = quantize_vec_i8(
                &x_f32[t * cols..(t + 1) * cols],
                &mut x_q[t * cols..(t + 1) * cols],
            );
        }

        // Exact scalar reference on dequantized Q4 weights against quantized x_q * x_s.
        let mut ref_out = vec![0.0f32; max_seq * rows];
        for t in 0..max_seq {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_deq[r * cols + c] * (f32::from(x_q[t * cols + c]) * x_s[t]);
                }
                ref_out[t * rows + r] = acc;
            }
        }

        // 1. dot_q4_g64_i8 and matvec_q4_g64_prequant (with and without bias).
        let mut mv_out = vec![0.0f32; rows];
        let mut mv_bias = vec![0.0f32; rows];
        matvec_q4_g64_prequant(
            &w_q4,
            &w_s16,
            &x_q[..cols],
            x_s[0],
            None,
            rows,
            cols,
            &mut mv_out,
        );
        matvec_q4_g64_prequant(
            &w_q4,
            &w_s16,
            &x_q[..cols],
            x_s[0],
            Some(&bias),
            rows,
            cols,
            &mut mv_bias,
        );
        for r in 0..rows {
            let dot_single = dot_q4_g64_i8(
                &w_q4[r * row_bytes..(r + 1) * row_bytes],
                &w_s16[r * groups..(r + 1) * groups],
                &x_q[..cols],
                cols,
            ) * x_s[0];
            assert!(
                (mv_out[r] - ref_out[r]).abs() < 1e-4,
                "matvec mismatch row {r}"
            );
            assert!(
                (dot_single - mv_out[r]).abs() < 1e-6,
                "dot mismatch row {r}"
            );
            assert!(
                (mv_bias[r] - (ref_out[r] + bias[r])).abs() < 1e-4,
                "matvec bias mismatch row {r}"
            );
        }

        // 2. matmul_batch_q4_g64_prequant across seq = 1..=7 (all remainder paths).
        for seq in 1..=max_seq {
            let mut batch_out = vec![0.0f32; seq * rows];
            matmul_batch_q4_g64_prequant(
                &w_q4,
                &w_s16,
                &x_q[..seq * cols],
                &x_s[..seq],
                seq,
                rows,
                cols,
                &mut batch_out,
            );
            for i in 0..seq * rows {
                assert!(
                    (batch_out[i] - ref_out[i]).abs() < 1e-4,
                    "batch q4 mismatch at seq={seq} idx={i}: {} vs {}",
                    batch_out[i],
                    ref_out[i]
                );
            }
        }

        // 3. shortlist_logits_q4_g64 with non-contiguous active_vocab indices (len 9 = 4*2 + 1).
        let active: [u16; 9] = [0, 2, 5, 6, 7, 9, 10, 11, 12];
        let mut sl_out = vec![0.0f32; active.len()];
        shortlist_logits_q4_g64(
            &w_q4,
            &w_s16,
            &bias,
            &x_q[..cols],
            x_s[0],
            cols,
            &active,
            &mut sl_out,
        );
        for (i, &tok) in active.iter().enumerate() {
            let expected = ref_out[usize::from(tok)] + bias[usize::from(tok)];
            assert!(
                (sl_out[i] - expected).abs() < 1e-4,
                "shortlist q4 mismatch at {i}: {} vs {expected}",
                sl_out[i]
            );
        }
    }
}
