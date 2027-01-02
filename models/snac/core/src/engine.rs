//! Pure-Rust SNAC 24kHz multi-scale neural audio codec engine (`SNAC` v1 binary checkpoint).
//!
//! Architecture (`hubertsiuzdak/snac_24khz`, MIT, 19.8M params):
//! - Encoder: stem Conv1d (`1 -> 48, k=7`), 4 strided stages (`rates = [2, 4, 8, 8]`,
//!   each with 3 dilated depthwise ResidualUnits `dil = 1, 3, 9` + `Snake1d` + strided Conv1d),
//!   and tail depthwise Conv1d (`768 -> 768, k=7`). Total hop length = `512` samples.
//! - Multi-scale Residual Vector Quantizer (`vq_strides = [4, 2, 1]`, `codebook_size = 4096`,
//!   `codebook_dim = 8`): factorized L2-normalized nearest-neighbor lookup (`12 / 24 / 48 Hz`,
//!   `0.984 kbps`).
//! - Decoder: depthwise Conv1d (`768, k=7`) + pointwise Conv1d (`768 -> 1024`), 4 upsampling
//!   stages (`rates = [8, 8, 4, 2]`, each with `Snake1d` + GEMM-accelerated `ConvTranspose1d` +
//!   3 dilated depthwise ResidualUnits), `Snake1d(64)`, Conv1d (`64 -> 1, k=7`), and `Tanh`.

use tensa_zoo_rt::{
    BinaryReader,
    conv::{
        Conv1dParams, ConvTranspose1dParams, conv_transpose_1d_packed_weight_len,
        conv_transpose_1d_prepacked, conv1d_packed_weight_len, conv1d_prepacked_fused,
        depthwise_conv1d_f32, prepack_conv_transpose_1d_weight, prepack_conv1d_weight,
    },
    quant::vq_encode_nearest_l2_f32,
    simd::{
        EpilogueAct, add_slice_f32, l2_normalize_inplace, snake_1d_inplace, sum_sq, tanh_inplace,
    },
};

/// Native SNAC 24kHz sample rate in Hz.
pub const SAMPLE_RATE: u32 = 24_000;
/// Encoder/decoder total temporal hop length (`2 * 4 * 8 * 8 = 512`).
pub const HOP_LENGTH: usize = 512;
/// Multi-scale RVQ temporal strides (`[4, 2, 1]` -> ~11.7 Hz, ~23.4 Hz, ~46.9 Hz).
pub const VQ_STRIDES: [usize; 3] = [4, 2, 1];
/// Input audio length alignment multiple (`HOP_LENGTH * VQ_STRIDES[0] = 2048`).
pub const PAD_MULTIPLE: usize = HOP_LENGTH * VQ_STRIDES[0];
/// Codebook entries per RVQ level (`4096` -> 12 bits/token).
pub const CODEBOOK_SIZE: usize = 4096;
/// Factorized VQ codebook vector dimension (`8`).
pub const CODEBOOK_DIM: usize = 8;

const MAGIC: [u8; 4] = *b"SNAC";
const VERSION: u16 = 1;
const FLAG_DEPTHWISE: u8 = 1 << 0;
const RES_DILATIONS: [usize; 3] = [1, 3, 9];

/// Checkpoint quantization mode stored in the `SNAC` v1 binary header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    /// Full 32-bit IEEE-754 floating-point weights.
    Fp32,
    /// Per-channel symmetric INT8 dense Conv1d/ConvTranspose1d + FP16 small/VQ/Snake tensors.
    MixedI8F16,
}

/// Model hyperparameters parsed from the 32-byte `SNAC` v1 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnacConfig {
    /// Audio sample rate in Hz (`24000`).
    pub sample_rate: u32,
    /// Base encoder channel width (`48`).
    pub encoder_dim: usize,
    /// Latent bottleneck dimension (`encoder_dim * 16 = 768`).
    pub latent_dim: usize,
    /// Initial decoder channel width (`1024`).
    pub decoder_dim: usize,
    /// Codebook size per RVQ level (`4096`).
    pub codebook_size: usize,
    /// Factorized codebook vector dimension (`8`).
    pub codebook_dim: usize,
    /// Encoder downsampling strides (`[2, 4, 8, 8]`).
    pub encoder_rates: [usize; 4],
    /// Decoder upsampling strides (`[8, 8, 4, 2]`).
    pub decoder_rates: [usize; 4],
    /// Multi-scale RVQ strides (`[4, 2, 1]`).
    pub vq_strides: [usize; 3],
    /// Stored weight precision.
    pub precision: WeightPrecision,
}

impl SnacConfig {
    /// Total hop length across all 4 encoder/decoder stages.
    #[must_use]
    pub const fn hop_length(&self) -> usize {
        self.encoder_rates[0]
            * self.encoder_rates[1]
            * self.encoder_rates[2]
            * self.encoder_rates[3]
    }

    /// Required audio alignment multiple (`hop_length * vq_strides[0]`).
    #[must_use]
    pub const fn pad_multiple(&self) -> usize {
        self.hop_length() * self.vq_strides[0]
    }
}

fn read_dense_f32_into(
    r: &mut BinaryReader<'_>,
    rows: usize,
    cols: usize,
    precision: WeightPrecision,
    scratch: &mut Vec<f32>,
) -> Result<(), &'static str> {
    let numel = rows.checked_mul(cols).ok_or("snac: weight size overflow")?;
    match precision {
        WeightPrecision::Fp32 => {
            let byte_len = numel
                .checked_mul(4)
                .ok_or("snac: weight byte size overflow")?;
            let raw = r.take(byte_len)?;
            let (chunks, _) = raw.as_chunks::<4>();
            scratch.resize(numel, 0.0);
            for (dst, chunk) in scratch.iter_mut().zip(chunks.iter()) {
                *dst = f32::from_le_bytes(*chunk);
            }
            Ok(())
        }
        WeightPrecision::MixedI8F16 => {
            let scales = r.vec_f32(rows)?;
            let raw = r.take(numel)?;
            r.align4()?;
            scratch.resize(numel, 0.0);
            for (row, &scale) in scales.iter().enumerate() {
                let off = row * cols;
                let src = &raw[off..off + cols];
                let dst = &mut scratch[off..off + cols];
                for (d, &b) in dst.iter_mut().zip(src.iter()) {
                    *d = f32::from(b as i8) * scale;
                }
            }
            Ok(())
        }
    }
}

fn read_prepacked_conv1d_dense(
    r: &mut BinaryReader<'_>,
    out_c: usize,
    in_c: usize,
    k: usize,
    precision: WeightPrecision,
    scratch: &mut Vec<f32>,
) -> Result<Vec<f32>, &'static str> {
    let cols = in_c.checked_mul(k).ok_or("snac: weight size overflow")?;
    let numel = out_c
        .checked_mul(cols)
        .ok_or("snac: weight size overflow")?;
    read_dense_f32_into(r, out_c, cols, precision, scratch)?;
    let mut packed = vec![0.0f32; conv1d_packed_weight_len(out_c, in_c, k)];
    prepack_conv1d_weight(&scratch[..numel], out_c, in_c, k, &mut packed);
    Ok(packed)
}

fn read_prepacked_conv1d_small(
    r: &mut BinaryReader<'_>,
    out_c: usize,
    in_c: usize,
    k: usize,
    precision: WeightPrecision,
) -> Result<Vec<f32>, &'static str> {
    let numel = out_c
        .checked_mul(in_c)
        .and_then(|v| v.checked_mul(k))
        .ok_or("snac: weight size overflow")?;
    let raw = read_small_vec(r, numel, precision)?;
    let mut packed = vec![0.0f32; conv1d_packed_weight_len(out_c, in_c, k)];
    prepack_conv1d_weight(&raw, out_c, in_c, k, &mut packed);
    Ok(packed)
}

fn read_prepacked_conv_transpose_1d_dense(
    r: &mut BinaryReader<'_>,
    in_c: usize,
    out_c: usize,
    k: usize,
    precision: WeightPrecision,
    scratch: &mut Vec<f32>,
) -> Result<Vec<f32>, &'static str> {
    let cols = out_c.checked_mul(k).ok_or("snac: weight size overflow")?;
    let numel = in_c.checked_mul(cols).ok_or("snac: weight size overflow")?;
    read_dense_f32_into(r, in_c, cols, precision, scratch)?;
    let mut packed = vec![0.0f32; conv_transpose_1d_packed_weight_len(in_c, out_c, k)];
    prepack_conv_transpose_1d_weight(&scratch[..numel], in_c, out_c, k, &mut packed);
    Ok(packed)
}

#[derive(Debug, Clone)]
struct ResidualUnitWeights {
    alpha1: Vec<f32>,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    alpha2: Vec<f32>,
    pw_w: Vec<f32>,
    pw_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct EncoderStageWeights {
    in_dim: usize,
    out_dim: usize,
    stride: usize,
    res_units: [ResidualUnitWeights; 3],
    down_alpha: Vec<f32>,
    down_w: Vec<f32>,
    down_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct VqLevelWeights {
    stride: usize,
    in_proj_w: Vec<f32>,
    in_proj_b: Vec<f32>,
    out_proj_w: Vec<f32>,
    out_proj_b: Vec<f32>,
    codebook: Vec<f32>,
    codebook_norm: Vec<f32>,
    codebook_norm_sq: Vec<f32>,
}

#[derive(Debug, Clone)]
struct DecoderStageWeights {
    in_dim: usize,
    out_dim: usize,
    stride: usize,
    up_alpha: Vec<f32>,
    up_w: Vec<f32>,
    up_b: Vec<f32>,
    res_units: [ResidualUnitWeights; 3],
}

/// Complete parsed SNAC 24kHz model weights with load-time pre-packed convolution kernels.
#[derive(Debug, Clone)]
pub struct SnacWeights {
    /// Parsed model configuration.
    pub config: SnacConfig,
    enc_stem_w: Vec<f32>,
    enc_stem_b: Vec<f32>,
    enc_stages: [EncoderStageWeights; 4],
    enc_out_dw_w: Vec<f32>,
    enc_out_dw_b: Vec<f32>,
    vq_levels: [VqLevelWeights; 3],
    dec_in_dw_w: Vec<f32>,
    dec_in_dw_b: Vec<f32>,
    dec_in_pw_w: Vec<f32>,
    dec_in_pw_b: Vec<f32>,
    dec_stages: [DecoderStageWeights; 4],
    dec_out_alpha: Vec<f32>,
    dec_head_w: Vec<f32>,
    dec_head_b: Vec<f32>,
}

fn read_small_vec(
    r: &mut BinaryReader<'_>,
    n: usize,
    precision: WeightPrecision,
) -> Result<Vec<f32>, &'static str> {
    match precision {
        WeightPrecision::Fp32 => r.vec_f32(n),
        WeightPrecision::MixedI8F16 => {
            let v = r.vec_f16_as_f32(n)?;
            r.align4()?;
            Ok(v)
        }
    }
}

fn read_residual_unit(
    r: &mut BinaryReader<'_>,
    dim: usize,
    precision: WeightPrecision,
    dequant_buf: &mut Vec<f32>,
) -> Result<ResidualUnitWeights, &'static str> {
    let alpha1 = read_small_vec(r, dim, precision)?;
    let dw_w = read_small_vec(r, dim * 7, precision)?;
    let dw_b = r.vec_f32(dim)?;
    let alpha2 = read_small_vec(r, dim, precision)?;
    let pw_w = read_prepacked_conv1d_dense(r, dim, dim, 1, precision, dequant_buf)?;
    let pw_b = r.vec_f32(dim)?;
    Ok(ResidualUnitWeights {
        alpha1,
        dw_w,
        dw_b,
        alpha2,
        pw_w,
        pw_b,
    })
}

impl SnacWeights {
    /// Parses a `SNAC` v1 binary checkpoint from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        let magic = r.take(4)?;
        if magic != MAGIC {
            return Err("snac: invalid magic header (expected SNAC)");
        }
        let version = r.u16()?;
        if version != VERSION {
            return Err("snac: unsupported checkpoint version");
        }
        let prec_code = r.u16()?;
        let precision = match prec_code {
            0 => WeightPrecision::Fp32,
            1 => WeightPrecision::MixedI8F16,
            _ => return Err("snac: unsupported precision code"),
        };
        let sample_rate = r.u32()?;
        let encoder_dim = usize::from(r.u16()?);
        let decoder_dim = usize::from(r.u16()?);
        let codebook_size = usize::from(r.u16()?);
        let codebook_dim = usize::from(r.u16()?);

        let er = r.take(4)?;
        let encoder_rates = [
            usize::from(er[0]),
            usize::from(er[1]),
            usize::from(er[2]),
            usize::from(er[3]),
        ];
        let dr = r.take(4)?;
        let decoder_rates = [
            usize::from(dr[0]),
            usize::from(dr[1]),
            usize::from(dr[2]),
            usize::from(dr[3]),
        ];
        let vs = r.take(3)?;
        let vq_strides = [usize::from(vs[0]), usize::from(vs[1]), usize::from(vs[2])];
        let flags = r.u8()?;

        if encoder_dim == 0
            || decoder_dim < 16
            || !decoder_dim.is_multiple_of(16)
            || codebook_size == 0
            || codebook_dim == 0
            || encoder_rates.contains(&0)
            || decoder_rates.contains(&0)
            || vq_strides.contains(&0)
        {
            return Err("snac: invalid zero or unaligned dimensions in header");
        }
        if (flags & FLAG_DEPTHWISE) == 0 {
            return Err("snac: non-depthwise checkpoints are unsupported");
        }
        if !vq_strides[0].is_multiple_of(vq_strides[1])
            || !vq_strides[1].is_multiple_of(vq_strides[2])
        {
            return Err("snac: vq_strides must be nested multiples");
        }

        let latent_dim = encoder_dim
            .checked_mul(16)
            .ok_or("snac: latent_dim overflow")?;
        let config = SnacConfig {
            sample_rate,
            encoder_dim,
            latent_dim,
            decoder_dim,
            codebook_size,
            codebook_dim,
            encoder_rates,
            decoder_rates,
            vq_strides,
            precision,
        };

        let mut dequant_buf = Vec::new();

        // 1. Encoder
        let enc_stem_w = read_prepacked_conv1d_small(&mut r, encoder_dim, 1, 7, precision)?;
        let enc_stem_b = r.vec_f32(encoder_dim)?;

        let mut enc_stages_vec = Vec::with_capacity(4);
        let mut dim = encoder_dim;
        for &stride in &encoder_rates {
            let res0 = read_residual_unit(&mut r, dim, precision, &mut dequant_buf)?;
            let res1 = read_residual_unit(&mut r, dim, precision, &mut dequant_buf)?;
            let res2 = read_residual_unit(&mut r, dim, precision, &mut dequant_buf)?;
            let down_alpha = read_small_vec(&mut r, dim, precision)?;
            let out_dim = dim * 2;
            let down_w = read_prepacked_conv1d_dense(
                &mut r,
                out_dim,
                dim,
                2 * stride,
                precision,
                &mut dequant_buf,
            )?;
            let down_b = r.vec_f32(out_dim)?;
            enc_stages_vec.push(EncoderStageWeights {
                in_dim: dim,
                out_dim,
                stride,
                res_units: [res0, res1, res2],
                down_alpha,
                down_w,
                down_b,
            });
            dim = out_dim;
        }
        let enc_stages: [EncoderStageWeights; 4] = enc_stages_vec
            .try_into()
            .map_err(|_| "snac: encoder stage count mismatch")?;

        let enc_out_dw_w = read_small_vec(&mut r, latent_dim * 7, precision)?;
        let enc_out_dw_b = r.vec_f32(latent_dim)?;

        // 2. Residual Vector Quantizer (3 levels)
        let mut vq_vec = Vec::with_capacity(3);
        for &stride in &vq_strides {
            let in_proj_w =
                read_prepacked_conv1d_small(&mut r, codebook_dim, latent_dim, 1, precision)?;
            let in_proj_b = r.vec_f32(codebook_dim)?;
            let out_proj_w =
                read_prepacked_conv1d_small(&mut r, latent_dim, codebook_dim, 1, precision)?;
            let out_proj_b = r.vec_f32(latent_dim)?;
            let codebook = read_small_vec(&mut r, codebook_size * codebook_dim, precision)?;

            let mut codebook_norm = codebook.clone();
            let mut codebook_norm_sq = Vec::with_capacity(codebook_size);
            for entry in 0..codebook_size {
                let row = &mut codebook_norm[entry * codebook_dim..(entry + 1) * codebook_dim];
                l2_normalize_inplace(row, 1e-12);
                codebook_norm_sq.push(sum_sq(row));
            }

            vq_vec.push(VqLevelWeights {
                stride,
                in_proj_w,
                in_proj_b,
                out_proj_w,
                out_proj_b,
                codebook,
                codebook_norm,
                codebook_norm_sq,
            });
        }
        let vq_levels: [VqLevelWeights; 3] = vq_vec
            .try_into()
            .map_err(|_| "snac: vq level count mismatch")?;

        // 3. Decoder
        let dec_in_dw_w = read_small_vec(&mut r, latent_dim * 7, precision)?;
        let dec_in_dw_b = r.vec_f32(latent_dim)?;
        let dec_in_pw_w = read_prepacked_conv1d_dense(
            &mut r,
            decoder_dim,
            latent_dim,
            1,
            precision,
            &mut dequant_buf,
        )?;
        let dec_in_pw_b = r.vec_f32(decoder_dim)?;

        let mut dec_stages_vec = Vec::with_capacity(4);
        let mut dec_c = decoder_dim;
        for &stride in &decoder_rates {
            let out_c = dec_c / 2;
            let up_alpha = read_small_vec(&mut r, dec_c, precision)?;
            let up_w = read_prepacked_conv_transpose_1d_dense(
                &mut r,
                dec_c,
                out_c,
                2 * stride,
                precision,
                &mut dequant_buf,
            )?;
            let up_b = r.vec_f32(out_c)?;
            let res0 = read_residual_unit(&mut r, out_c, precision, &mut dequant_buf)?;
            let res1 = read_residual_unit(&mut r, out_c, precision, &mut dequant_buf)?;
            let res2 = read_residual_unit(&mut r, out_c, precision, &mut dequant_buf)?;
            dec_stages_vec.push(DecoderStageWeights {
                in_dim: dec_c,
                out_dim: out_c,
                stride,
                up_alpha,
                up_w,
                up_b,
                res_units: [res0, res1, res2],
            });
            dec_c = out_c;
        }
        let dec_stages: [DecoderStageWeights; 4] = dec_stages_vec
            .try_into()
            .map_err(|_| "snac: decoder stage count mismatch")?;

        let dec_out_alpha = read_small_vec(&mut r, dec_c, precision)?;
        let dec_head_w = read_prepacked_conv1d_small(&mut r, 1, dec_c, 7, precision)?;
        let dec_head_b = r.vec_f32(1)?;

        if r.remaining() != 0 {
            return Err("snac: trailing unread bytes in checkpoint");
        }

        Ok(Self {
            config,
            enc_stem_w,
            enc_stem_b,
            enc_stages,
            enc_out_dw_w,
            enc_out_dw_b,
            vq_levels,
            dec_in_dw_w,
            dec_in_dw_b,
            dec_in_pw_w,
            dec_in_pw_b,
            dec_stages,
            dec_out_alpha,
            dec_head_w,
            dec_head_b,
        })
    }
}

/// Packs 3 multi-scale RVQ code levels into `[n0, c0..., n1, c1..., n2, c2...]`.
#[must_use]
pub fn pack_codes(levels: &[Vec<u32>; 3]) -> Vec<u32> {
    let total = 3 + levels[0].len() + levels[1].len() + levels[2].len();
    let mut out = Vec::with_capacity(total);
    for lvl in levels {
        out.push(lvl.len() as u32);
        out.extend_from_slice(lvl);
    }
    out
}

/// Unpacks `[n0, c0..., n1, c1..., n2, c2...]` into 3 borrowed code level slices.
#[must_use]
pub fn unpack_codes(packed: &[u32]) -> Option<[&[u32]; 3]> {
    let mut pos = 0usize;
    let mut slices: [&[u32]; 3] = [&[], &[], &[]];
    for slot in &mut slices {
        let len = usize::try_from(*packed.get(pos)?).ok()?;
        pos = pos.checked_add(1)?;
        let end = pos.checked_add(len)?;
        *slot = packed.get(pos..end)?;
        pos = end;
    }
    if pos != packed.len() {
        return None;
    }
    Some(slices)
}

/// Pure-Rust SNAC 24kHz encoder + multi-scale RVQ + GEMM-accelerated decoder engine.
#[derive(Debug)]
pub struct SnacEngine {
    weights: SnacWeights,
    conv_scratch: Vec<f32>,
}

impl SnacEngine {
    /// Constructs an engine from a parsed [`SnacWeights`] instance.
    #[must_use]
    pub fn new(weights: SnacWeights) -> Self {
        Self {
            weights,
            conv_scratch: Vec::new(),
        }
    }

    /// Parses a `.snac` binary buffer and constructs an inference engine.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        Ok(Self::new(SnacWeights::from_bytes(bytes)?))
    }

    /// Returns the parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &SnacConfig {
        &self.weights.config
    }

    /// Encodes 24 kHz mono PCM into packed 3-level multi-scale RVQ tokens:
    /// `[n0, c0_0..c0_{n0-1}, n1, c1_0..c1_{n1-1}, n2, c2_0..c2_{n2-1}]`.
    pub fn encode_pcm(&mut self, pcm_24k: &[f32]) -> Vec<u32> {
        if pcm_24k.is_empty() {
            return vec![0, 0, 0];
        }
        let (z, t_z) = self.encode_latent(pcm_24k);
        let levels = self.quantize_latent(&z, t_z);
        pack_codes(&levels)
    }

    /// Decodes packed 3-level multi-scale RVQ tokens back into 24 kHz mono PCM.
    pub fn decode_codes(&mut self, packed_codes: &[u32]) -> Vec<f32> {
        let Some(levels) = unpack_codes(packed_codes) else {
            return Vec::new();
        };
        if levels[0].is_empty() || levels[1].is_empty() || levels[2].is_empty() {
            return Vec::new();
        }
        let strides = self.weights.config.vq_strides;
        let t_z = levels[2].len() * strides[2];
        if levels[0].len() * strides[0] != t_z || levels[1].len() * strides[1] != t_z {
            return Vec::new();
        }
        let z_q = self.dequantize_codes(&levels, t_z);
        self.decode_latent(&z_q, t_z)
    }

    /// Runs full encode -> multi-scale RVQ -> decode roundtrip and trims output to `pcm_24k.len()`.
    pub fn roundtrip_pcm(&mut self, pcm_24k: &[f32]) -> Vec<f32> {
        if pcm_24k.is_empty() {
            return Vec::new();
        }
        let packed = self.encode_pcm(pcm_24k);
        let mut decoded = self.decode_codes(&packed);
        decoded.truncate(pcm_24k.len());
        decoded
    }

    fn encode_latent(&mut self, pcm_24k: &[f32]) -> (Vec<f32>, usize) {
        let pad_to = self.weights.config.pad_multiple();
        let padded_len = pcm_24k.len().div_ceil(pad_to) * pad_to;
        let mut padded = vec![0.0f32; padded_len];
        padded[..pcm_24k.len()].copy_from_slice(pcm_24k);

        let enc_dim = self.weights.config.encoder_dim;
        let mut cur_len = padded_len;
        let mut cur = vec![0.0f32; enc_dim * cur_len];

        let stem_p = Conv1dParams {
            in_channels: 1,
            out_channels: enc_dim,
            in_len: cur_len,
            kernel_size: 7,
            stride: 1,
            padding: 3,
            dilation: 1,
            groups: 1,
        };
        conv1d_prepacked_fused(
            &padded,
            &self.weights.enc_stem_w,
            Some(&self.weights.enc_stem_b),
            stem_p,
            EpilogueAct::None,
            &mut cur,
            &mut self.conv_scratch,
        );
        drop(padded);

        let mut res_a = Vec::new();
        let mut res_b = Vec::new();

        for stage_idx in 0..4 {
            let (in_dim, out_dim, stride) = {
                let st = &self.weights.enc_stages[stage_idx];
                (st.in_dim, st.out_dim, st.stride)
            };

            for (res_idx, &dil) in RES_DILATIONS.iter().enumerate() {
                run_residual_unit_indexed(
                    &self.weights.enc_stages[stage_idx].res_units[res_idx],
                    &mut cur,
                    in_dim,
                    cur_len,
                    dil,
                    &mut res_a,
                    &mut res_b,
                    &mut self.conv_scratch,
                );
            }

            snake_1d_inplace(
                &mut cur,
                &self.weights.enc_stages[stage_idx].down_alpha,
                in_dim,
                cur_len,
            );

            let down_p = Conv1dParams {
                in_channels: in_dim,
                out_channels: out_dim,
                in_len: cur_len,
                kernel_size: 2 * stride,
                stride,
                padding: stride.div_ceil(2),
                dilation: 1,
                groups: 1,
            };
            let next_len = down_p.out_len();
            let mut next = vec![0.0f32; out_dim * next_len];
            conv1d_prepacked_fused(
                &cur,
                &self.weights.enc_stages[stage_idx].down_w,
                Some(&self.weights.enc_stages[stage_idx].down_b),
                down_p,
                EpilogueAct::None,
                &mut next,
                &mut self.conv_scratch,
            );
            cur = next;
            cur_len = next_len;
        }

        let latent_dim = self.weights.config.latent_dim;
        let mut z = vec![0.0f32; latent_dim * cur_len];
        let tail_p = Conv1dParams {
            in_channels: latent_dim,
            out_channels: latent_dim,
            in_len: cur_len,
            kernel_size: 7,
            stride: 1,
            padding: 3,
            dilation: 1,
            groups: latent_dim,
        };
        depthwise_conv1d_f32(
            &cur,
            &self.weights.enc_out_dw_w,
            Some(&self.weights.enc_out_dw_b),
            tail_p,
            &mut z,
        );
        (z, cur_len)
    }

    fn quantize_latent(&mut self, z: &[f32], t_z: usize) -> [Vec<u32>; 3] {
        let latent_dim = self.weights.config.latent_dim;
        let cb_dim = self.weights.config.codebook_dim;
        let cb_size = self.weights.config.codebook_size;

        let mut residual = z.to_vec();
        let mut out_codes: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut z_ds = Vec::new();
        let mut z_e = Vec::new();
        let mut z_q_embed = Vec::new();
        let mut z_q_proj = Vec::new();
        let mut frame_vec = vec![0.0f32; cb_dim];

        for (q_idx, slot) in out_codes.iter_mut().enumerate() {
            let stride = self.weights.vq_levels[q_idx].stride;
            let t_i = t_z / stride;
            let in_buf: &[f32] = if stride > 1 {
                z_ds.resize(latent_dim * t_i, 0.0);
                let inv_s = 1.0 / (stride as f32);
                for c in 0..latent_dim {
                    let src = &residual[c * t_z..(c + 1) * t_z];
                    let dst = &mut z_ds[c * t_i..(c + 1) * t_i];
                    for (t, dst_slot) in dst.iter_mut().enumerate() {
                        let base = t * stride;
                        let mut acc = 0.0f32;
                        for k in 0..stride {
                            acc += src[base + k];
                        }
                        *dst_slot = acc * inv_s;
                    }
                }
                &z_ds[..latent_dim * t_i]
            } else {
                &residual[..latent_dim * t_z]
            };

            z_e.resize(cb_dim * t_i, 0.0);
            let in_p = Conv1dParams {
                in_channels: latent_dim,
                out_channels: cb_dim,
                in_len: t_i,
                kernel_size: 1,
                stride: 1,
                padding: 0,
                dilation: 1,
                groups: 1,
            };
            conv1d_prepacked_fused(
                in_buf,
                &self.weights.vq_levels[q_idx].in_proj_w,
                Some(&self.weights.vq_levels[q_idx].in_proj_b),
                in_p,
                EpilogueAct::None,
                &mut z_e[..cb_dim * t_i],
                &mut self.conv_scratch,
            );

            let mut codes = Vec::with_capacity(t_i);
            z_q_embed.resize(cb_dim * t_i, 0.0);
            let lvl = &self.weights.vq_levels[q_idx];
            for t in 0..t_i {
                for (d, fv) in frame_vec.iter_mut().enumerate() {
                    *fv = z_e[d * t_i + t];
                }
                l2_normalize_inplace(&mut frame_vec, 1e-12);
                let (best_idx, _) = vq_encode_nearest_l2_f32(
                    &frame_vec,
                    &lvl.codebook_norm,
                    Some(&lvl.codebook_norm_sq),
                    cb_dim,
                    cb_size,
                );
                codes.push(best_idx as u32);
                let cb_row = &lvl.codebook[best_idx * cb_dim..(best_idx + 1) * cb_dim];
                for (d, &cv) in cb_row.iter().enumerate() {
                    z_q_embed[d * t_i + t] = cv;
                }
            }
            *slot = codes;

            // Only subtract quantized residual for levels 0 and 1
            if q_idx + 1 < 3 {
                z_q_proj.resize(latent_dim * t_i, 0.0);
                let out_p = Conv1dParams {
                    in_channels: cb_dim,
                    out_channels: latent_dim,
                    in_len: t_i,
                    kernel_size: 1,
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: 1,
                };
                conv1d_prepacked_fused(
                    &z_q_embed[..cb_dim * t_i],
                    &self.weights.vq_levels[q_idx].out_proj_w,
                    Some(&self.weights.vq_levels[q_idx].out_proj_b),
                    out_p,
                    EpilogueAct::None,
                    &mut z_q_proj[..latent_dim * t_i],
                    &mut self.conv_scratch,
                );

                for c in 0..latent_dim {
                    let src = &z_q_proj[c * t_i..(c + 1) * t_i];
                    let dst = &mut residual[c * t_z..(c + 1) * t_z];
                    if stride > 1 {
                        for (t, &sv) in src.iter().enumerate() {
                            let base = t * stride;
                            for k in 0..stride {
                                dst[base + k] -= sv;
                            }
                        }
                    } else {
                        for (d, &sv) in dst.iter_mut().zip(src.iter()) {
                            *d -= sv;
                        }
                    }
                }
            }
        }

        out_codes
    }

    fn dequantize_codes(&mut self, levels: &[&[u32]; 3], t_z: usize) -> Vec<f32> {
        let latent_dim = self.weights.config.latent_dim;
        let cb_dim = self.weights.config.codebook_dim;
        let cb_size = self.weights.config.codebook_size;

        let mut z_q = vec![0.0f32; latent_dim * t_z];
        let mut z_embed = Vec::new();
        let mut z_proj = Vec::new();

        for (q_idx, &codes) in levels.iter().enumerate() {
            let stride = self.weights.vq_levels[q_idx].stride;
            let t_i = codes.len();
            z_embed.resize(cb_dim * t_i, 0.0);
            let cb = &self.weights.vq_levels[q_idx].codebook;
            for (t, &raw_code) in codes.iter().enumerate() {
                let code = (raw_code as usize).min(cb_size - 1);
                let row = &cb[code * cb_dim..(code + 1) * cb_dim];
                for (d, &cv) in row.iter().enumerate() {
                    z_embed[d * t_i + t] = cv;
                }
            }

            z_proj.resize(latent_dim * t_i, 0.0);
            let out_p = Conv1dParams {
                in_channels: cb_dim,
                out_channels: latent_dim,
                in_len: t_i,
                kernel_size: 1,
                stride: 1,
                padding: 0,
                dilation: 1,
                groups: 1,
            };
            conv1d_prepacked_fused(
                &z_embed[..cb_dim * t_i],
                &self.weights.vq_levels[q_idx].out_proj_w,
                Some(&self.weights.vq_levels[q_idx].out_proj_b),
                out_p,
                EpilogueAct::None,
                &mut z_proj[..latent_dim * t_i],
                &mut self.conv_scratch,
            );

            for c in 0..latent_dim {
                let src = &z_proj[c * t_i..(c + 1) * t_i];
                let dst = &mut z_q[c * t_z..(c + 1) * t_z];
                if stride > 1 {
                    for (t, &sv) in src.iter().enumerate() {
                        let base = t * stride;
                        for k in 0..stride {
                            dst[base + k] += sv;
                        }
                    }
                } else {
                    add_slice_f32(dst, src);
                }
            }
        }

        z_q
    }

    fn decode_latent(&mut self, z_q: &[f32], t_z: usize) -> Vec<f32> {
        let latent_dim = self.weights.config.latent_dim;
        let dec_dim = self.weights.config.decoder_dim;

        // decoder.model.0: depthwise Conv1d(768 -> 768, k=7, pad=3)
        let mut h_dw = vec![0.0f32; latent_dim * t_z];
        let dw_p = Conv1dParams {
            in_channels: latent_dim,
            out_channels: latent_dim,
            in_len: t_z,
            kernel_size: 7,
            stride: 1,
            padding: 3,
            dilation: 1,
            groups: latent_dim,
        };
        depthwise_conv1d_f32(
            z_q,
            &self.weights.dec_in_dw_w,
            Some(&self.weights.dec_in_dw_b),
            dw_p,
            &mut h_dw,
        );

        // decoder.model.1: pointwise Conv1d(768 -> 1024, k=1)
        let mut cur = vec![0.0f32; dec_dim * t_z];
        run_pointwise_1x1_prepacked(
            &h_dw,
            latent_dim,
            dec_dim,
            t_z,
            &self.weights.dec_in_pw_w,
            &self.weights.dec_in_pw_b,
            &mut cur,
            &mut self.conv_scratch,
        );
        drop(h_dw);

        let mut cur_len = t_z;
        let mut res_a = Vec::new();
        let mut res_b = Vec::new();

        for stage_idx in 0..4 {
            let (in_dim, out_dim, stride) = {
                let st = &self.weights.dec_stages[stage_idx];
                (st.in_dim, st.out_dim, st.stride)
            };

            snake_1d_inplace(
                &mut cur,
                &self.weights.dec_stages[stage_idx].up_alpha,
                in_dim,
                cur_len,
            );

            let up_p = ConvTranspose1dParams {
                in_channels: in_dim,
                out_channels: out_dim,
                in_len: cur_len,
                kernel_size: 2 * stride,
                stride,
                padding: stride.div_ceil(2),
                output_padding: stride % 2,
                dilation: 1,
                groups: 1,
            };
            let next_len = up_p.out_len();
            let mut next = vec![0.0f32; out_dim * next_len];
            conv_transpose_1d_prepacked(
                &cur,
                &self.weights.dec_stages[stage_idx].up_w,
                Some(&self.weights.dec_stages[stage_idx].up_b),
                up_p,
                &mut next,
                &mut self.conv_scratch,
            );
            cur = next;
            cur_len = next_len;

            for (res_idx, &dil) in RES_DILATIONS.iter().enumerate() {
                run_residual_unit_indexed(
                    &self.weights.dec_stages[stage_idx].res_units[res_idx],
                    &mut cur,
                    out_dim,
                    cur_len,
                    dil,
                    &mut res_a,
                    &mut res_b,
                    &mut self.conv_scratch,
                );
            }
        }

        let final_c = self.weights.dec_stages[3].out_dim;
        snake_1d_inplace(&mut cur, &self.weights.dec_out_alpha, final_c, cur_len);

        let mut pcm = vec![0.0f32; cur_len];
        let head_p = Conv1dParams {
            in_channels: final_c,
            out_channels: 1,
            in_len: cur_len,
            kernel_size: 7,
            stride: 1,
            padding: 3,
            dilation: 1,
            groups: 1,
        };
        conv1d_prepacked_fused(
            &cur,
            &self.weights.dec_head_w,
            Some(&self.weights.dec_head_b),
            head_p,
            EpilogueAct::None,
            &mut pcm,
            &mut self.conv_scratch,
        );
        tanh_inplace(&mut pcm);
        pcm
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pointwise_1x1_prepacked(
    input: &[f32],
    in_c: usize,
    out_c: usize,
    len: usize,
    packed_weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    conv_scratch: &mut Vec<f32>,
) {
    if len == 0 || in_c == 0 || out_c == 0 {
        return;
    }
    let p = Conv1dParams {
        in_channels: in_c,
        out_channels: out_c,
        in_len: len,
        kernel_size: 1,
        stride: 1,
        padding: 0,
        dilation: 1,
        groups: 1,
    };
    conv1d_prepacked_fused(
        input,
        packed_weight,
        Some(bias),
        p,
        EpilogueAct::None,
        out,
        conv_scratch,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_residual_unit_indexed(
    unit: &ResidualUnitWeights,
    x: &mut [f32],
    dim: usize,
    len: usize,
    dilation: usize,
    buf_a: &mut Vec<f32>,
    buf_b: &mut Vec<f32>,
    conv_scratch: &mut Vec<f32>,
) {
    let total = dim * len;
    buf_a.resize(total, 0.0);
    buf_b.resize(total, 0.0);

    buf_a[..total].copy_from_slice(&x[..total]);
    snake_1d_inplace(&mut buf_a[..total], &unit.alpha1, dim, len);

    let dw_p = Conv1dParams {
        in_channels: dim,
        out_channels: dim,
        in_len: len,
        kernel_size: 7,
        stride: 1,
        padding: 3 * dilation,
        dilation,
        groups: dim,
    };
    depthwise_conv1d_f32(
        &buf_a[..total],
        &unit.dw_w,
        Some(&unit.dw_b),
        dw_p,
        &mut buf_b[..total],
    );

    snake_1d_inplace(&mut buf_b[..total], &unit.alpha2, dim, len);
    run_pointwise_1x1_prepacked(
        &buf_b[..total],
        dim,
        dim,
        len,
        &unit.pw_w,
        &unit.pw_b,
        &mut buf_a[..total],
        conv_scratch,
    );
    add_slice_f32(&mut x[..total], &buf_a[..total]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_f32s(buf: &mut Vec<u8>, vals: &[f32]) {
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_small_fp32(buf: &mut Vec<u8>, n: usize, fill: f32) {
        for i in 0..n {
            let v = fill + ((i % 7) as f32 - 3.0) * 0.01;
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn build_tiny_fp32_checkpoint() -> Vec<u8> {
        let enc_dim: usize = 2;
        let latent_dim: usize = enc_dim * 16; // 32
        let dec_dim: usize = 16;
        let cb_size: usize = 8;
        let cb_dim: usize = 4;
        let enc_rates = [2usize, 2, 2, 2];
        let dec_rates = [2usize, 2, 2, 2];
        let vq_strides = [4usize, 2, 1];

        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // FP32
        buf.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        buf.extend_from_slice(&(enc_dim as u16).to_le_bytes());
        buf.extend_from_slice(&(dec_dim as u16).to_le_bytes());
        buf.extend_from_slice(&(cb_size as u16).to_le_bytes());
        buf.extend_from_slice(&(cb_dim as u16).to_le_bytes());
        for &r in &enc_rates {
            buf.push(r as u8);
        }
        for &r in &dec_rates {
            buf.push(r as u8);
        }
        for &s in &vq_strides {
            buf.push(s as u8);
        }
        buf.push(FLAG_DEPTHWISE);
        assert_eq!(buf.len(), 32);

        // Encoder stem
        push_small_fp32(&mut buf, enc_dim * 7, 0.05);
        push_f32s(&mut buf, &vec![0.0; enc_dim]);

        let mut dim = enc_dim;
        for &s in &enc_rates {
            for _ in 0..3 {
                push_f32s(&mut buf, &vec![1.0; dim]); // alpha1
                push_small_fp32(&mut buf, dim * 7, 0.02);
                push_f32s(&mut buf, &vec![0.0; dim]);
                push_f32s(&mut buf, &vec![1.0; dim]); // alpha2
                push_small_fp32(&mut buf, dim * dim, 0.02);
                push_f32s(&mut buf, &vec![0.0; dim]);
            }
            push_f32s(&mut buf, &vec![1.0; dim]); // down_alpha
            let out_dim = dim * 2;
            push_small_fp32(&mut buf, out_dim * dim * (2 * s), 0.01);
            push_f32s(&mut buf, &vec![0.0; out_dim]);
            dim = out_dim;
        }
        push_small_fp32(&mut buf, latent_dim * 7, 0.02);
        push_f32s(&mut buf, &vec![0.0; latent_dim]);

        // VQ
        for _ in 0..3 {
            push_small_fp32(&mut buf, cb_dim * latent_dim, 0.03);
            push_f32s(&mut buf, &vec![0.0; cb_dim]);
            push_small_fp32(&mut buf, latent_dim * cb_dim, 0.03);
            push_f32s(&mut buf, &vec![0.0; latent_dim]);
            push_small_fp32(&mut buf, cb_size * cb_dim, 0.1);
        }

        // Decoder
        push_small_fp32(&mut buf, latent_dim * 7, 0.02);
        push_f32s(&mut buf, &vec![0.0; latent_dim]);
        push_small_fp32(&mut buf, dec_dim * latent_dim, 0.02);
        push_f32s(&mut buf, &vec![0.0; dec_dim]);

        let mut dc = dec_dim;
        for &s in &dec_rates {
            let oc = dc / 2;
            push_f32s(&mut buf, &vec![1.0; dc]); // up_alpha
            push_small_fp32(&mut buf, dc * oc * (2 * s), 0.02);
            push_f32s(&mut buf, &vec![0.0; oc]);
            for _ in 0..3 {
                push_f32s(&mut buf, &vec![1.0; oc]);
                push_small_fp32(&mut buf, oc * 7, 0.02);
                push_f32s(&mut buf, &vec![0.0; oc]);
                push_f32s(&mut buf, &vec![1.0; oc]);
                push_small_fp32(&mut buf, oc * oc, 0.02);
                push_f32s(&mut buf, &vec![0.0; oc]);
            }
            dc = oc;
        }
        push_f32s(&mut buf, &vec![1.0; dc]);
        push_small_fp32(&mut buf, dc * 7, 0.05);
        push_f32s(&mut buf, &[0.0]);
        buf
    }

    #[test]
    fn pack_and_unpack_codes_roundtrip_and_reject_malformed() {
        let levels = [
            vec![1, 2],
            vec![3, 4, 5, 6],
            vec![7, 8, 9, 10, 11, 12, 13, 14],
        ];
        let packed = pack_codes(&levels);
        let unpacked = unpack_codes(&packed);
        assert!(unpacked.is_some());
        if let Some([c0, c1, c2]) = unpacked {
            assert_eq!(c0, levels[0].as_slice());
            assert_eq!(c1, levels[1].as_slice());
            assert_eq!(c2, levels[2].as_slice());
        }
        assert!(unpack_codes(&[]).is_none());
        assert!(unpack_codes(&[5, 1, 2]).is_none());
        assert!(unpack_codes(&[0, 0, 0, 99]).is_none());
    }

    #[test]
    fn tiny_snac_roundtrip_and_error_guards() {
        assert!(SnacEngine::from_bytes(b"NOPE").is_err());

        let bytes = build_tiny_fp32_checkpoint();
        let Ok(mut engine) = SnacEngine::from_bytes(&bytes) else {
            panic!("tiny checkpoint must parse");
        };
        assert_eq!(engine.config().hop_length(), 16);
        assert_eq!(engine.config().pad_multiple(), 64);

        let pcm: Vec<f32> = (0..100).map(|i| (i as f32 * 0.1).sin() * 0.4).collect();
        let packed = engine.encode_pcm(&pcm);
        let Some([c0, c1, c2]) = unpack_codes(&packed) else {
            panic!("encoded packed codes must unpack");
        };
        // 100 samples padded to 128 -> T_z = 128 / 16 = 8 -> [2, 4, 8]
        assert_eq!(c0.len(), 2);
        assert_eq!(c1.len(), 4);
        assert_eq!(c2.len(), 8);

        let decoded = engine.decode_codes(&packed);
        assert_eq!(decoded.len(), 128);
        assert!(decoded.iter().all(|v| v.is_finite() && v.abs() <= 1.0));

        let rt = engine.roundtrip_pcm(&pcm);
        assert_eq!(rt.len(), pcm.len());
        assert!(rt.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(engine.decode_codes(&[0, 0, 0]).is_empty());
        assert!(engine.roundtrip_pcm(&[]).is_empty());
    }
}
