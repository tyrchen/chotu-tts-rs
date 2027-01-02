//! Pure-Rust `#![forbid(unsafe_code)]` `SRVGGNetCompact` (Real-ESRGAN General x4v3) 4×
//! super-resolution engine built on `tensa-cpu-kernels` (`conv2d_f32` with automatic Winograd
//! `F(2×2, 3×3)`, `prelu_per_channel_2d_inplace`, `pixel_shuffle_2d_f32`,
//! `nearest_resize_2d_f32`, `add_slice_f32`, `clamp_inplace`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::conv::{
    Conv2dParams, conv2d_f32, conv2d_winograd_3x3_prepacked_tile_range,
    prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
};
use tensa_zoo_rt::simd::{EpilogueAct, add_slice_f32, clamp_inplace, prelu_per_channel_2d_inplace};
use tensa_zoo_rt::vision::{
    ResizeMode, bilinear_resize_2d_f32, nearest_resize_2d_f32, pixel_shuffle_2d_f32,
};

/// Computes deterministic, load-balanced half-open `[start, end)` Winograd 2×2 tile shard
/// ranges over `h.div_ceil(2) * w.div_ceil(2)` tiles across up to `num_shards` lanes.
#[must_use]
pub fn compute_winograd_shard_ranges(h: usize, w: usize, num_shards: usize) -> Vec<(usize, usize)> {
    let total_tiles = h.div_ceil(2).saturating_mul(w.div_ceil(2));
    if total_tiles == 0 || num_shards == 0 {
        return Vec::new();
    }
    let shards = num_shards.min(total_tiles);
    let base = total_tiles / shards;
    let rem = total_tiles % shards;
    let mut ranges = Vec::with_capacity(shards);
    let mut cursor = 0usize;
    for idx in 0..shards {
        let len = base + usize::from(idx < rem);
        let end = cursor + len;
        ranges.push((cursor, end));
        cursor = end;
    }
    ranges
}

/// Lock-free tile-sharded Winograd `F(2×2, 3×3)` convolution over `num_shards` disjoint 2×2
/// tile slices using [`conv2d_winograd_3x3_prepacked_tile_range`].
///
/// On native targets with `num_shards > 1`, executes every shard concurrently in
/// `std::thread::scope` with zero shared mutable state and zero `unsafe` code, scattering each
/// shard's disjoint 2×2 output tiles into `out`. On `wasm32` (or `num_shards <= 1`), runs all
/// shard ranges directly into `out` without allocating per-shard output buffers.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_3x3_prepacked_sharded(
    input: &[f32],
    packed_filter: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    h: usize,
    w: usize,
    num_shards: usize,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let ranges = compute_winograd_shard_ranges(h, w, num_shards.max(1));
    if in_channels == 0 || out_channels == 0 || ranges.is_empty() {
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    if ranges.len() > 1 {
        let hw = h * w;
        let tw = w.div_ceil(2);
        let out_len = out_channels * hw;
        let shard_results: Vec<(usize, usize, Option<Vec<f32>>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter()
                .copied()
                .map(|(t_start, t_end)| {
                    scope.spawn(move || {
                        let mut local_out = vec![0.0f32; out_len];
                        let mut local_scratch = Vec::new();
                        conv2d_winograd_3x3_prepacked_tile_range(
                            input,
                            packed_filter,
                            bias,
                            in_channels,
                            out_channels,
                            h,
                            w,
                            t_start,
                            t_end,
                            act,
                            &mut local_out,
                            &mut local_scratch,
                        );
                        (t_start, t_end, local_out)
                    })
                })
                .collect();

            handles
                .into_iter()
                .zip(ranges.iter().copied())
                .map(|(handle, (t_start, t_end))| match handle.join() {
                    Ok((s, e, buf)) => (s, e, Some(buf)),
                    Err(_) => (t_start, t_end, None),
                })
                .collect()
        });

        for (t_start, t_end, maybe_buf) in shard_results {
            if let Some(local_out) = maybe_buf {
                for oc in 0..out_channels {
                    let src_c = &local_out[oc * hw..(oc + 1) * hw];
                    let dst_c = &mut out[oc * hw..(oc + 1) * hw];
                    for tile_idx in t_start..t_end {
                        let ty = tile_idx / tw;
                        let tx = tile_idx % tw;
                        let oy = ty * 2;
                        let ox = tx * 2;
                        dst_c[oy * w + ox] = src_c[oy * w + ox];
                        if ox + 1 < w {
                            dst_c[oy * w + ox + 1] = src_c[oy * w + ox + 1];
                        }
                        if oy + 1 < h {
                            dst_c[(oy + 1) * w + ox] = src_c[(oy + 1) * w + ox];
                            if ox + 1 < w {
                                dst_c[(oy + 1) * w + ox + 1] = src_c[(oy + 1) * w + ox + 1];
                            }
                        }
                    }
                }
            } else {
                conv2d_winograd_3x3_prepacked_tile_range(
                    input,
                    packed_filter,
                    bias,
                    in_channels,
                    out_channels,
                    h,
                    w,
                    t_start,
                    t_end,
                    act,
                    out,
                    scratch,
                );
            }
        }
        return;
    }

    for (t_start, t_end) in ranges {
        conv2d_winograd_3x3_prepacked_tile_range(
            input,
            packed_filter,
            bias,
            in_channels,
            out_channels,
            h,
            w,
            t_start,
            t_end,
            act,
            out,
            scratch,
        );
    }
}

const MAGIC: &[u8; 4] = b"ESRG";
const FORMAT_VERSION: u16 = 1;

/// Default tile core width/height (in LR pixels) for memory-bounded tiled inference.
pub const DEFAULT_TILE_SIZE: usize = 64;
/// Default overlap context padding (in LR pixels) around interior tile edges.
pub const DEFAULT_TILE_PAD: usize = 8;

/// Compact `.esr` weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealEsrganPrecision {
    /// IEEE-754 FP16 weights (`~2.32 MiB`).
    Fp16 = 1,
    /// Per-output-channel symmetric INT8 with FP32 scales (`~1.17 MiB`).
    Int8PerChannel = 2,
    /// Per-group symmetric INT8 with FP16 scales (`~1.23 MiB`, `~46 dB` parity PSNR).
    Int8Group = 3,
}

#[derive(Debug, Clone)]
struct Conv3x3Layer {
    in_c: usize,
    out_c: usize,
    weight: Vec<f32>,
    packed_winograd: Option<Vec<f32>>,
    bias: Vec<f32>,
}

impl Conv3x3Layer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: RealEsrganPrecision,
        group_size: usize,
        out_c: usize,
        in_c: usize,
    ) -> Result<Self, &'static str> {
        let cols = in_c.checked_mul(9).ok_or("esrg: channel size overflow")?;
        let weight = read_weight_matrix(r, prec, group_size, out_c, cols)?;
        let bias = r.vec_f32(out_c)?;
        let packed_winograd = if in_c >= 8 && out_c >= 16 {
            let mut packed = vec![0.0f32; winograd_3x3_packed_filter_len(out_c, in_c)];
            prepack_winograd_3x3_filter(&weight, out_c, in_c, &mut packed);
            Some(packed)
        } else {
            None
        };
        Ok(Self {
            in_c,
            out_c,
            weight,
            packed_winograd,
            bias,
        })
    }

    fn forward_into_sharded(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        num_shards: usize,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        if h >= 4
            && w >= 4
            && let Some(packed) = &self.packed_winograd
        {
            conv2d_3x3_prepacked_sharded(
                input,
                packed,
                Some(&self.bias),
                self.in_c,
                self.out_c,
                h,
                w,
                num_shards,
                EpilogueAct::None,
                out,
                scratch,
            );
            return;
        }
        let p = Conv2dParams {
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_h: h,
            in_w: w,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        conv2d_f32(input, &self.weight, Some(&self.bias), p, out, scratch);
    }
}

/// Pure-Rust `SRVGGNetCompact` (Real-ESRGAN General x4v3) super-resolution engine.
#[derive(Debug, Clone)]
pub struct RealEsrganEngine {
    precision: RealEsrganPrecision,
    upscale: usize,
    num_feat: usize,
    num_conv: usize,
    first_conv: Conv3x3Layer,
    first_prelu: Vec<f32>,
    body_convs: Vec<Conv3x3Layer>,
    body_prelus: Vec<Vec<f32>>,
    last_conv: Conv3x3Layer,
}

/// Reusable 2-buffer ping-pong arena so all 32 `64->64` layers allocate zero extra buffers.
struct PingPongArena {
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    scratch: Vec<f32>,
    tile_out: Vec<f32>,
    base_up: Vec<f32>,
}

impl PingPongArena {
    fn new(max_channels: usize, max_tile_hw: usize, upscale: usize) -> Self {
        let feat_len = max_channels * max_tile_hw;
        let out_hw = max_tile_hw * upscale * upscale;
        Self {
            buf_a: vec![0.0f32; feat_len],
            buf_b: vec![0.0f32; feat_len],
            scratch: Vec::new(),
            tile_out: vec![0.0f32; 3 * out_hw],
            base_up: vec![0.0f32; 3 * out_hw],
        }
    }
}

impl RealEsrganEngine {
    /// Loads a `.esr` (`ESRG` v1) compact binary checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("esrg: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("esrg: unsupported format version");
        }
        let prec = match r.u16()? {
            1 => RealEsrganPrecision::Fp16,
            2 => RealEsrganPrecision::Int8PerChannel,
            3 => RealEsrganPrecision::Int8Group,
            _ => return Err("esrg: unknown weight precision"),
        };
        let upscale = usize::from(r.u16()?);
        let num_feat = usize::from(r.u16()?);
        let num_conv = usize::from(r.u16()?);
        let group_size = usize::from(r.u16()?);

        if upscale == 0 || upscale > 8 {
            return Err("esrg: invalid upscale factor");
        }
        if num_feat == 0 || num_feat > 256 {
            return Err("esrg: invalid num_feat");
        }
        if num_conv > 128 {
            return Err("esrg: invalid num_conv");
        }
        if prec == RealEsrganPrecision::Int8Group && group_size == 0 {
            return Err("esrg: group_size must be positive for Int8Group");
        }

        let first_conv = Conv3x3Layer::from_reader(&mut r, prec, group_size, num_feat, 3)?;
        let first_prelu = r.vec_f32(num_feat)?;

        let mut body_convs = Vec::with_capacity(num_conv);
        let mut body_prelus = Vec::with_capacity(num_conv);
        for _ in 0..num_conv {
            body_convs.push(Conv3x3Layer::from_reader(
                &mut r, prec, group_size, num_feat, num_feat,
            )?);
            body_prelus.push(r.vec_f32(num_feat)?);
        }

        let last_out_c = 3usize
            .checked_mul(upscale)
            .and_then(|v| v.checked_mul(upscale))
            .ok_or("esrg: output channel overflow")?;
        let last_conv = Conv3x3Layer::from_reader(&mut r, prec, group_size, last_out_c, num_feat)?;

        if r.remaining() != 0 {
            return Err("esrg: unexpected trailing bytes");
        }

        Ok(Self {
            precision: prec,
            upscale,
            num_feat,
            num_conv,
            first_conv,
            first_prelu,
            body_convs,
            body_prelus,
            last_conv,
        })
    }

    /// Returns the loaded weight precision.
    #[must_use]
    pub const fn precision(&self) -> RealEsrganPrecision {
        self.precision
    }

    /// Returns the spatial upscaling factor (`4` for General x4v3).
    #[must_use]
    pub const fn upscale_factor(&self) -> usize {
        self.upscale
    }

    /// Returns the feature channel count (`64` for General x4v3).
    #[must_use]
    pub const fn num_feat(&self) -> usize {
        self.num_feat
    }

    /// Returns the number of middle `num_feat -> num_feat` conv layers (`32` for General x4v3).
    #[must_use]
    pub const fn num_conv(&self) -> usize {
        self.num_conv
    }

    /// Runs `SRVGGNetCompact` on one contiguous RGB CHW patch `[3, h, w]` in `[0.0, 1.0]`,
    /// writing the clamped `[3, h * upscale, w * upscale]` result into `arena.tile_out`,
    /// partitioning Winograd `F(2×2, 3×3)` layers across `num_shards` disjoint tile slices.
    fn run_patch_sharded(
        &self,
        input_chw: &[f32],
        h: usize,
        w: usize,
        num_shards: usize,
        arena: &mut PingPongArena,
    ) {
        let hw = h * w;
        let feat_len = self.num_feat * hw;
        let last_out_c = 3 * self.upscale * self.upscale;
        let last_len = last_out_c * hw;
        let out_h = h * self.upscale;
        let out_w = w * self.upscale;
        let out_rgb_len = 3 * out_h * out_w;

        // First conv: 3 -> num_feat + PReLU into buf_a
        self.first_conv.forward_into_sharded(
            input_chw,
            h,
            w,
            num_shards,
            &mut arena.buf_a[..feat_len],
            &mut arena.scratch,
        );
        prelu_per_channel_2d_inplace(
            &mut arena.buf_a[..feat_len],
            &self.first_prelu,
            self.num_feat,
            hw,
        );

        // 32 middle 64->64 3x3 convs using 2-buffer ping-pong (zero allocations!)
        // Every layer automatically hits Winograd F(2x2, 3x3) when h >= 4 && w >= 4.
        for (conv, prelu) in self.body_convs.iter().zip(self.body_prelus.iter()) {
            conv.forward_into_sharded(
                &arena.buf_a[..feat_len],
                h,
                w,
                num_shards,
                &mut arena.buf_b[..feat_len],
                &mut arena.scratch,
            );
            prelu_per_channel_2d_inplace(&mut arena.buf_b[..feat_len], prelu, self.num_feat, hw);
            core::mem::swap(&mut arena.buf_a, &mut arena.buf_b);
        }

        // Final conv: num_feat -> 3 * r^2 (48 <= 64, fits directly inside buf_b!)
        self.last_conv.forward_into_sharded(
            &arena.buf_a[..feat_len],
            h,
            w,
            num_shards,
            &mut arena.buf_b[..last_len],
            &mut arena.scratch,
        );

        // PixelShuffle(r) + nearest-neighbor residual skip + clamp [0, 1]
        pixel_shuffle_2d_f32(
            &arena.buf_b[..last_len],
            3,
            h,
            w,
            self.upscale,
            &mut arena.tile_out[..out_rgb_len],
        );
        nearest_resize_2d_f32(
            input_chw,
            3,
            h,
            w,
            out_h,
            out_w,
            &mut arena.base_up[..out_rgb_len],
        );
        add_slice_f32(
            &mut arena.tile_out[..out_rgb_len],
            &arena.base_up[..out_rgb_len],
        );
        clamp_inplace(&mut arena.tile_out[..out_rgb_len], 0.0, 1.0);
    }

    /// Upscales an RGB CHW `[3, height, width]` tensor in `[0.0, 1.0]` by `upscale_factor()`,
    /// returning a `[3, height * r, width * r]` tensor in `[0.0, 1.0]`.
    ///
    /// When `tile_size > 0` and `(width > tile_size || height > tile_size)`, runs overlapping
    /// tiled inference with `tile_pad` pixels of interior context per side.
    pub fn upscale_chw(
        &self,
        rgb_chw: &[f32],
        width: usize,
        height: usize,
        tile_size: usize,
        tile_pad: usize,
    ) -> Result<Vec<f32>, &'static str> {
        self.upscale_chw_sharded(rgb_chw, width, height, tile_size, tile_pad, 1)
    }

    /// Upscales an RGB CHW `[3, height, width]` tensor with lock-free Winograd tile-range
    /// sharding across `num_shards` disjoint slices (bit-identical to `num_shards == 1`).
    pub fn upscale_chw_sharded(
        &self,
        rgb_chw: &[f32],
        width: usize,
        height: usize,
        tile_size: usize,
        tile_pad: usize,
        num_shards: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if num_shards == 0 {
            return Err("esrg: num_shards must be positive");
        }
        if width == 0 || height == 0 {
            return Err("esrg: width and height must be positive");
        }
        let hw = width
            .checked_mul(height)
            .ok_or("esrg: image size overflow")?;
        let in_len = hw
            .checked_mul(3)
            .ok_or("esrg: input buffer size overflow")?;
        if rgb_chw.len() < in_len {
            return Err("esrg: rgb_chw buffer shorter than 3 * width * height");
        }

        let r = self.upscale;
        let out_w = width.checked_mul(r).ok_or("esrg: output width overflow")?;
        let out_h = height
            .checked_mul(r)
            .ok_or("esrg: output height overflow")?;
        let out_hw = out_w
            .checked_mul(out_h)
            .ok_or("esrg: output area overflow")?;
        let out_len = out_hw.checked_mul(3).ok_or("esrg: output size overflow")?;

        let last_out_c = 3 * r * r;
        let max_c = self.num_feat.max(last_out_c);

        // Fast single-tile path when tiling is disabled or image fits in one tile
        if tile_size == 0 || (width <= tile_size && height <= tile_size) {
            let mut arena = PingPongArena::new(max_c, hw, r);
            self.run_patch_sharded(&rgb_chw[..in_len], height, width, num_shards, &mut arena);
            return Ok(arena.tile_out);
        }

        // Compute maximum padded tile area once so PingPongArena never reallocates
        let max_tw = (tile_size + 2 * tile_pad).min(width);
        let max_th = (tile_size + 2 * tile_pad).min(height);
        let max_tile_hw = max_tw
            .checked_mul(max_th)
            .ok_or("esrg: tile area overflow")?;
        let mut arena = PingPongArena::new(max_c, max_tile_hw, r);
        let mut tile_in = vec![0.0f32; 3 * max_tile_hw];
        let mut full_out = vec![0.0f32; out_len];

        let mut y0 = 0usize;
        while y0 < height {
            let y1 = (y0 + tile_size).min(height);
            let py0 = y0.saturating_sub(tile_pad);
            let py1 = (y1 + tile_pad).min(height);
            let th = py1 - py0;

            let mut x0 = 0usize;
            while x0 < width {
                let x1 = (x0 + tile_size).min(width);
                let px0 = x0.saturating_sub(tile_pad);
                let px1 = (x1 + tile_pad).min(width);
                let tw = px1 - px0;
                let tile_hw = th * tw;

                // Gather padded RGB patch into tile_in[3, th, tw] (zero per-tile allocation)
                for c in 0..3 {
                    let src_c = &rgb_chw[c * hw..(c + 1) * hw];
                    let dst_c = &mut tile_in[c * tile_hw..(c + 1) * tile_hw];
                    for ly in 0..th {
                        let sy = py0 + ly;
                        dst_c[ly * tw..(ly + 1) * tw]
                            .copy_from_slice(&src_c[sy * width + px0..sy * width + px1]);
                    }
                }

                // Run SRVGGNetCompact on padded tile
                self.run_patch_sharded(&tile_in[..3 * tile_hw], th, tw, num_shards, &mut arena);

                // Scatter valid interior crop back into full_out
                let crop_y0 = (y0 - py0) * r;
                let crop_x0 = (x0 - px0) * r;
                let core_oh = (y1 - y0) * r;
                let core_ow = (x1 - x0) * r;
                let tile_ow = tw * r;
                let tile_oh = th * r;
                let tile_out_hw = tile_oh * tile_ow;

                for c in 0..3 {
                    let src_c = &arena.tile_out[c * tile_out_hw..(c + 1) * tile_out_hw];
                    let dst_c = &mut full_out[c * out_hw..(c + 1) * out_hw];
                    for ly in 0..core_oh {
                        let sy = crop_y0 + ly;
                        let dy = y0 * r + ly;
                        let src_row =
                            &src_c[sy * tile_ow + crop_x0..sy * tile_ow + crop_x0 + core_ow];
                        let dst_row =
                            &mut dst_c[dy * out_w + x0 * r..dy * out_w + x0 * r + core_ow];
                        dst_row.copy_from_slice(src_row);
                    }
                }

                x0 = x1;
            }
            y0 = y1;
        }

        Ok(full_out)
    }

    /// Upscales an RGBA8 image (`width × height × 4`) by `upscale_factor()` (`4×`) using
    /// default tiled settings (`DEFAULT_TILE_SIZE = 64`, `DEFAULT_TILE_PAD = 8`).
    pub fn upscale_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<u8>, &'static str> {
        self.upscale_rgba_tiled_sharded(rgba, width, height, DEFAULT_TILE_SIZE, DEFAULT_TILE_PAD, 1)
    }

    /// Upscales an RGBA8 image (`width × height × 4`) by `upscale_factor()` (`4×`) using
    /// lock-free Winograd tile-range sharding across `num_shards` disjoint slices
    /// (bit-identical to `upscale_rgba`).
    pub fn upscale_rgba_sharded(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        num_shards: usize,
    ) -> Result<Vec<u8>, &'static str> {
        self.upscale_rgba_tiled_sharded(
            rgba,
            width,
            height,
            DEFAULT_TILE_SIZE,
            DEFAULT_TILE_PAD,
            num_shards,
        )
    }

    /// Upscales an RGBA8 image (`width × height × 4`) with explicit `tile_size` and `tile_pad`.
    /// Opaque images use a zero-overhead `255` alpha fill; images with transparency upscale
    /// alpha smoothly via bilinear interpolation.
    pub fn upscale_rgba_tiled(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        tile_size: usize,
        tile_pad: usize,
    ) -> Result<Vec<u8>, &'static str> {
        self.upscale_rgba_tiled_sharded(rgba, width, height, tile_size, tile_pad, 1)
    }

    /// Upscales an RGBA8 image with explicit `tile_size`, `tile_pad`, and Winograd `num_shards`.
    pub fn upscale_rgba_tiled_sharded(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
        tile_size: usize,
        tile_pad: usize,
        num_shards: usize,
    ) -> Result<Vec<u8>, &'static str> {
        if num_shards == 0 {
            return Err("esrg: num_shards must be positive");
        }
        if width == 0 || height == 0 {
            return Err("esrg: width and height must be positive");
        }
        let hw = width
            .checked_mul(height)
            .ok_or("esrg: image size overflow")?;
        let rgba_len = hw.checked_mul(4).ok_or("esrg: rgba buffer size overflow")?;
        if rgba.len() < rgba_len {
            return Err("esrg: rgba buffer shorter than width * height * 4");
        }

        let inv255 = 1.0f32 / 255.0;
        let mut rgb_chw = vec![0.0f32; 3 * hw];
        let mut has_alpha = false;
        for i in 0..hw {
            let p = i * 4;
            rgb_chw[i] = f32::from(rgba[p]) * inv255;
            rgb_chw[hw + i] = f32::from(rgba[p + 1]) * inv255;
            rgb_chw[2 * hw + i] = f32::from(rgba[p + 2]) * inv255;
            if rgba[p + 3] != 255 {
                has_alpha = true;
            }
        }

        let out_chw =
            self.upscale_chw_sharded(&rgb_chw, width, height, tile_size, tile_pad, num_shards)?;
        let out_w = width * self.upscale;
        let out_h = height * self.upscale;
        let out_hw = out_w * out_h;

        let alpha_up = if has_alpha {
            let mut alpha_in = vec![0.0f32; hw];
            for i in 0..hw {
                alpha_in[i] = f32::from(rgba[i * 4 + 3]) * inv255;
            }
            let mut alpha_out = vec![0.0f32; out_hw];
            bilinear_resize_2d_f32(
                &alpha_in,
                1,
                height,
                width,
                out_h,
                out_w,
                ResizeMode::PytorchHalfPixel,
                &mut alpha_out,
            );
            Some(alpha_out)
        } else {
            None
        };

        let mut out_rgba = vec![0u8; out_hw * 4];
        for i in 0..out_hw {
            let p = i * 4;
            out_rgba[p] = (out_chw[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out_rgba[p + 1] = (out_chw[out_hw + i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out_rgba[p + 2] = (out_chw[2 * out_hw + i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out_rgba[p + 3] = match &alpha_up {
                Some(a) => (a[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                None => 255,
            };
        }
        Ok(out_rgba)
    }
}

fn read_weight_matrix(
    r: &mut BinaryReader<'_>,
    prec: RealEsrganPrecision,
    group_size: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, &'static str> {
    let n = rows.checked_mul(cols).ok_or("esrg: matrix size overflow")?;
    match prec {
        RealEsrganPrecision::Fp16 => r.vec_f16_as_f32(n),
        RealEsrganPrecision::Int8PerChannel => {
            let scales = r.vec_f32(rows)?;
            let q = r.take(n)?;
            let mut out = vec![0.0f32; n];
            for (row, &s) in scales.iter().enumerate() {
                let base = row * cols;
                for c in 0..cols {
                    out[base + c] = f32::from(q[base + c] as i8) * s;
                }
            }
            Ok(out)
        }
        RealEsrganPrecision::Int8Group => {
            let n_groups = cols.div_ceil(group_size);
            let total_scales = rows
                .checked_mul(n_groups)
                .ok_or("esrg: scale count overflow")?;
            let scales = r.vec_f16_as_f32(total_scales)?;
            let q = r.take(n)?;
            let mut out = vec![0.0f32; n];
            for row in 0..rows {
                let row_base = row * cols;
                let sc_base = row * n_groups;
                for g in 0..n_groups {
                    let s = scales[sc_base + g];
                    let start = g * group_size;
                    let end = (start + group_size).min(cols);
                    for c in start..end {
                        out[row_base + c] = f32::from(q[row_base + c] as i8) * s;
                    }
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensa_zoo_rt::math::f32_to_f16;

    fn build_synthetic_esrg(
        prec: RealEsrganPrecision,
        num_feat: usize,
        num_conv: usize,
    ) -> Vec<u8> {
        let upscale = 4usize;
        let group_size = if prec == RealEsrganPrecision::Int8Group {
            9usize
        } else {
            0usize
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&(prec as u16).to_le_bytes());
        buf.extend_from_slice(&(upscale as u16).to_le_bytes());
        buf.extend_from_slice(&(num_feat as u16).to_le_bytes());
        buf.extend_from_slice(&(num_conv as u16).to_le_bytes());
        buf.extend_from_slice(&(group_size as u16).to_le_bytes());

        let write_zero_layer =
            |buf: &mut Vec<u8>, out_c: usize, in_c: usize, bias_val: f32, has_prelu: bool| {
                let cols = in_c * 9;
                match prec {
                    RealEsrganPrecision::Fp16 => {
                        for _ in 0..(out_c * cols) {
                            buf.extend_from_slice(&f32_to_f16(0.0).to_le_bytes());
                        }
                    }
                    RealEsrganPrecision::Int8PerChannel => {
                        for _ in 0..out_c {
                            buf.extend_from_slice(&1.0f32.to_le_bytes());
                        }
                        buf.extend(core::iter::repeat_n(0u8, out_c * cols));
                    }
                    RealEsrganPrecision::Int8Group => {
                        let ng = cols.div_ceil(group_size);
                        for _ in 0..(out_c * ng) {
                            buf.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
                        }
                        buf.extend(core::iter::repeat_n(0u8, out_c * cols));
                    }
                }
                for _ in 0..out_c {
                    buf.extend_from_slice(&bias_val.to_le_bytes());
                }
                if has_prelu {
                    for _ in 0..out_c {
                        buf.extend_from_slice(&0.25f32.to_le_bytes());
                    }
                }
            };

        // First conv + PReLU
        write_zero_layer(&mut buf, num_feat, 3, 0.0, true);
        // Middle convs + PReLUs
        for _ in 0..num_conv {
            write_zero_layer(&mut buf, num_feat, num_feat, 0.0, true);
        }
        // Last conv with constant residual bias +0.1
        write_zero_layer(&mut buf, 3 * upscale * upscale, num_feat, 0.1, false);
        buf
    }

    #[test]
    fn synthetic_all_precisions_add_nearest_residual() -> Result<(), &'static str> {
        for prec in [
            RealEsrganPrecision::Fp16,
            RealEsrganPrecision::Int8PerChannel,
            RealEsrganPrecision::Int8Group,
        ] {
            let bytes = build_synthetic_esrg(prec, 16, 2);
            let eng = RealEsrganEngine::from_bytes(&bytes)?;
            assert_eq!(eng.precision(), prec);
            assert_eq!(eng.upscale_factor(), 4);
            assert_eq!(eng.num_feat(), 16);
            assert_eq!(eng.num_conv(), 2);

            let rgba = vec![
                100u8, 150, 200, 128, 50, 60, 70, 255, 20, 40, 80, 200, 240, 10, 0, 255,
            ];
            let out = eng.upscale_rgba(&rgba, 2, 2)?;
            assert_eq!(out.len(), 8 * 8 * 4);
            // Pixel (0, 0) comes from LR (0, 0) = (100/255 + 0.1) * 255 ≈ 126
            assert!((i32::from(out[0]) - 126).abs() <= 1, "r={}", out[0]);
            assert!((i32::from(out[1]) - 176).abs() <= 1, "g={}", out[1]);
            assert!((i32::from(out[2]) - 226).abs() <= 1, "b={}", out[2]);
            // Alpha was preserved & upscaled cleanly (not clamped to 255)
            assert!(out[3] < 160, "alpha should be ~128, got {}", out[3]);
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_headers_and_buffers() -> Result<(), &'static str> {
        assert!(RealEsrganEngine::from_bytes(b"NOPE").is_err());
        let mut bad = build_synthetic_esrg(RealEsrganPrecision::Int8Group, 16, 1);
        bad.push(0); // trailing byte
        assert!(RealEsrganEngine::from_bytes(&bad).is_err());

        let valid = build_synthetic_esrg(RealEsrganPrecision::Fp16, 16, 1);
        let eng = RealEsrganEngine::from_bytes(&valid)?;
        assert!(eng.upscale_rgba(&[0u8; 4], 0, 1).is_err());
        assert!(eng.upscale_rgba(&[0u8; 4], 2, 2).is_err());
        Ok(())
    }

    #[test]
    fn real_checkpoint_loads_and_matches_tiled_vs_untiled() -> Result<(), Box<dyn std::error::Error>>
    {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../studio/public/models/realesrgan_general_x4v3_i8.esr");
        if !model_path.exists() {
            return Ok(());
        }
        let bytes = std::fs::read(&model_path)?;
        let eng = RealEsrganEngine::from_bytes(&bytes)?;
        assert_eq!(eng.upscale_factor(), 4);
        assert_eq!(eng.num_feat(), 64);
        assert_eq!(eng.num_conv(), 32);

        // Create a 20x20 test image and compare untiled vs tiled (tile_size=12, tile_pad=8)
        let w = 20usize;
        let h = 20usize;
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                rgba[p] = ((x * 12) % 256) as u8;
                rgba[p + 1] = ((y * 12) % 256) as u8;
                rgba[p + 2] = if (x + y) % 5 == 0 { 230 } else { 40 };
                rgba[p + 3] = 255;
            }
        }

        let untiled = eng.upscale_rgba_tiled(&rgba, w, h, 0, 0)?;
        let tiled = eng.upscale_rgba_tiled(&rgba, w, h, 12, 8)?;
        assert_eq!(untiled.len(), (w * 4) * (h * 4) * 4);
        assert_eq!(tiled.len(), untiled.len());

        // Check PSNR between tiled (pad=8) and untiled is high (> 38 dB)
        let mut mse = 0.0f64;
        for (&a, &b) in untiled.iter().zip(tiled.iter()) {
            let d = (f64::from(a) - f64::from(b)) / 255.0;
            mse += d * d;
        }
        mse /= untiled.len() as f64;
        let psnr = if mse < 1e-12 {
            100.0
        } else {
            10.0 * (1.0 / mse).log10()
        };
        assert!(psnr > 38.0, "tiled vs untiled PSNR too low: {psnr:.2} dB");

        // Verify 4-shard == 1-shard bit-exact parity on the real 34-layer checkpoint
        let one_shard = eng.upscale_rgba_sharded(&rgba, w, h, 1)?;
        let four_shard = eng.upscale_rgba_sharded(&rgba, w, h, 4)?;
        assert_eq!(one_shard, four_shard);
        Ok(())
    }

    #[test]
    fn conv2d_winograd_sharded_4_equals_1_bit_exact() {
        for &(h, w) in &[(16usize, 16usize), (13usize, 11usize), (8usize, 10usize)] {
            let in_c = 16usize;
            let out_c = 24usize;
            let input: Vec<f32> = (0..(in_c * h * w))
                .map(|i| ((i as f32 * 0.137).sin()) * 0.5)
                .collect();
            let weight: Vec<f32> = (0..(out_c * in_c * 9))
                .map(|i| ((i as f32 * 0.271).cos()) * 0.15)
                .collect();
            let bias: Vec<f32> = (0..out_c).map(|i| (i as f32 - 12.0) * 0.02).collect();
            let mut packed = vec![0.0f32; winograd_3x3_packed_filter_len(out_c, in_c)];
            prepack_winograd_3x3_filter(&weight, out_c, in_c, &mut packed);

            let mut out_1 = vec![0.0f32; out_c * h * w];
            let mut out_4 = vec![0.0f32; out_c * h * w];
            let mut scratch_1 = Vec::new();
            let mut scratch_4 = Vec::new();

            conv2d_3x3_prepacked_sharded(
                &input,
                &packed,
                Some(&bias),
                in_c,
                out_c,
                h,
                w,
                1,
                EpilogueAct::None,
                &mut out_1,
                &mut scratch_1,
            );
            conv2d_3x3_prepacked_sharded(
                &input,
                &packed,
                Some(&bias),
                in_c,
                out_c,
                h,
                w,
                4,
                EpilogueAct::None,
                &mut out_4,
                &mut scratch_4,
            );

            let max_abs_diff = out_1
                .iter()
                .zip(out_4.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                max_abs_diff, 0.0,
                "4-shard vs 1-shard Winograd mismatch on {h}x{w}: max_abs_diff={max_abs_diff}"
            );
        }
    }

    #[test]
    fn upscale_sharded_4_equals_1_bit_exact_on_nonzero_network() -> Result<(), &'static str> {
        let num_feat = 16usize;
        let num_conv = 2usize;
        let upscale = 4usize;
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&(RealEsrganPrecision::Fp16 as u16).to_le_bytes());
        buf.extend_from_slice(&(upscale as u16).to_le_bytes());
        buf.extend_from_slice(&(num_feat as u16).to_le_bytes());
        buf.extend_from_slice(&(num_conv as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());

        let mut seed = 1usize;
        let mut write_layer = |out_c: usize, in_c: usize, has_prelu: bool| {
            let total = out_c * in_c * 9;
            for _ in 0..total {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let val = (((seed >> 16) & 0xff) as f32 / 255.0 - 0.5) * 0.08;
                buf.extend_from_slice(&f32_to_f16(val).to_le_bytes());
            }
            for oc in 0..out_c {
                let b = ((oc as f32) * 0.01) - 0.05;
                buf.extend_from_slice(&b.to_le_bytes());
            }
            if has_prelu {
                for oc in 0..out_c {
                    let slope = 0.1 + (oc as f32) * 0.015;
                    buf.extend_from_slice(&slope.to_le_bytes());
                }
            }
        };

        write_layer(num_feat, 3, true);
        for _ in 0..num_conv {
            write_layer(num_feat, num_feat, true);
        }
        write_layer(3 * upscale * upscale, num_feat, false);

        let eng = RealEsrganEngine::from_bytes(&buf)?;
        let w = 16usize;
        let h = 14usize;
        let rgb_chw: Vec<f32> = (0..(3 * w * h))
            .map(|i| ((i * 37) % 256) as f32 / 255.0)
            .collect();
        let chw_1 = eng.upscale_chw_sharded(&rgb_chw, w, h, 0, 0, 1)?;
        let chw_4 = eng.upscale_chw_sharded(&rgb_chw, w, h, 0, 0, 4)?;
        let max_abs_diff = chw_1
            .iter()
            .zip(chw_4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_abs_diff, 0.0);

        let rgba: Vec<u8> = (0..(w * h * 4)).map(|i| ((i * 53) % 256) as u8).collect();
        let rgba_1 = eng.upscale_rgba_sharded(&rgba, w, h, 1)?;
        let rgba_4 = eng.upscale_rgba_sharded(&rgba, w, h, 4)?;
        assert_eq!(rgba_1, rgba_4);
        assert!(eng.upscale_rgba_sharded(&rgba, w, h, 0).is_err());
        Ok(())
    }
}
