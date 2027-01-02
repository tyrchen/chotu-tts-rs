//! `.glm` v1/v2 compact binary weights container, architectural presets (`Baseline-Pure`,
//! `Abl-Vocab`, `Abl-LoopSSRU`, `Glossa-Full`, `Glossa-V2..V5Deep`), exact parameter counting,
//! per-row symmetric INT8, and zero-shuffle split-half Q4_G64 mixed quantization.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

pub use crate::simd::{f16_to_f32, f32_to_f16};

/// Magic bytes identifying a `.glm` v1 Glossa model binary.
pub const GLM_MAGIC: [u8; 4] = *b"GLM1";
/// Supported `.glm` v1 binary version.
pub const GLM_VERSION: u32 = 1;
/// Magic bytes identifying a `.glm` v2 Glossa model binary (self-describing per-matrix tags).
pub const GLM2_MAGIC: [u8; 4] = *b"GLM2";
/// Supported `.glm` v2 binary version.
pub const GLM2_VERSION: u32 = 2;
/// Number of weights per Q4_G64 quantization group (32 packed bytes + 1 `f16` scale = 4.25 bits/param).
pub const Q4_GROUP_SIZE: usize = 64;

/// Flag bit: 2D matrices stored as per-row symmetric INT8 + `f32` row scales.
pub const FLAG_MATRIX_I8: u32 = 1 << 0;
/// Flag bit: model includes Pointer-Copy Gate weights.
pub const FLAG_HAS_COPY_GATE: u32 = 1 << 1;
/// Flag bit: encoder reuses physical layers across `enc_loops` iterations.
pub const FLAG_LOOPED_ENC: u32 = 1 << 2;
/// Flag bit: decoder uses SSRU recurrence instead of causal self-attention.
pub const FLAG_SSRU_DEC: u32 = 1 << 3;
/// Flag bit: GLM2 payload uses Q4_G64 quantized 2D weight matrices.
pub const FLAG_MATRIX_Q4_G64: u32 = 1 << 4;
/// Flag bit: GLM2 payload uses mixed Q4_G64 (FFN + embed_low) and INT8 (Attention/SSRU/embed_proj).
pub const FLAG_MIXED_Q4_INT8: u32 = 1 << 5;

const MAT_TAG_F32: u8 = 0;
const MAT_TAG_I8: u8 = 1;
const MAT_TAG_Q4_G64: u8 = 2;

/// GLM2 Q4_G64 mixed-precision quantization policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4QuantMode {
    /// Quantizes `embed_low` + all Encoder/Decoder SwiGLU FFN matrices (`ffn_gate_w`,
    /// `ffn_up_w`, `ffn_down_w`) to `Q4G64`; Attention (`qkv_w`, `out_w`), Decoder
    /// SSRU/CrossAttn, and `embed_proj` stay in `I8`; norms/biases/copy_gate in `F32`.
    MixedFfnEmbed,
    /// Quantizes all 2D matrices except `embed_proj` to `Q4G64`; `embed_proj` stays in `I8`;
    /// norms/biases/copy_gate in `F32`.
    All2D,
}

/// Translation direction encoded in `.glm` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Direction {
    /// English -> Chinese (`en2zh`).
    En2Zh = 0,
    /// Chinese -> English (`zh2en`).
    Zh2En = 1,
}

impl Direction {
    /// Converts a raw header byte into `Direction`.
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::En2Zh),
            1 => Some(Self::Zh2En),
            _ => None,
        }
    }
}

/// Phase-0 four-way ablation preset identifier (all aligned around ~8M parameters).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AblationPreset {
    /// Traditional 32K non-factorized BPE + narrow 6+2 encoder-decoder (~8.0M).
    BaselinePure,
    /// 16K factorized vocab (`r=128`) + 6 independent encoder layers + 2 decoder layers (~8.0M).
    AblVocab,
    /// 16K factorized vocab + 2x3 looped encoder + 2-layer SSRU decoder, no copy gate (~8.0M).
    AblLoopSsru,
    /// Full Glossa architecture: 16K factorized vocab + 2x3 looped encoder + 2-layer Pointer-SSRU (~9.79M).
    GlossaFull,
    /// Glossa V2 compact architecture: 16K factorized vocab (`r=128`) + 2x4 looped encoder
    /// (8 effective layers) + 4-layer Pointer-SSRU decoder (Mozilla base-memory depth, ~13.92M / 13.5 MB INT8).
    GlossaV2,
    /// Glossa V3 Bergamot-gold architecture: 24,576 balanced Unigram vocab (`r=192`) +
    /// 6 independent encoder layers + 2 shallow Pointer-SSRU decoder layers (`d=512`, `h=8`,
    /// `ffn=1024`, ~26.88M params / ~25.7 MB INT8, all dims 64-aligned).
    GlossaV3,
    /// Glossa V4 high-capacity architecture: 32,768 vocab (`r=256`) + 6 independent encoder
    /// layers + 2 shallow Pointer-SSRU decoder layers (`d=512`, `h=8`, `ffn=2048`, ~43.17M
    /// params / ~41.5 MB INT8, all dims 64-aligned).
    GlossaV4,
    /// Glossa V5 deep-decoder architecture: 32,768 vocab (`r=256`) + 6 independent encoder
    /// layers + 4 Pointer-SSRU decoder layers (`d=512`, `h=8`, `ffn=2048`, `max_seq_len=320`,
    /// ~52.61M params, all dims 64-aligned for GLM2 Q4_G64).
    GlossaV5Deep,
    /// Tiny smoke-test configuration (~110K params) for `<10s` CPU/Metal verification.
    TinySmoke,
}

/// Architectural configuration of a Glossa translation model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelConfig {
    /// Single-direction model target (`En2Zh` or `Zh2En`).
    pub direction: Direction,
    /// Total vocabulary size (`16_000` for Glossa, `32_000` for BaselinePure).
    pub vocab_size: usize,
    /// Low-rank shared embedding bottleneck (`128` when factorized; `== d_model` when unfactorized).
    pub embed_rank: usize,
    /// Transformer hidden dimension (`384` for Glossa-Full).
    pub d_model: usize,
    /// Number of unique physical encoder layers (`2` for `2x3` Looped).
    pub enc_phys_layers: usize,
    /// Number of loop iterations over the physical encoder stack (`3` for `2x3` = 6 effective layers).
    pub enc_loops: usize,
    /// Number of shallow decoder layers (`2`).
    pub dec_layers: usize,
    /// Attention head count (`d_model % n_heads == 0`).
    pub n_heads: usize,
    /// SwiGLU feed-forward intermediate dimension (`1024` for Glossa-Full).
    pub d_ff: usize,
    /// Hard upper bound on sliding-window sequence length (`256`).
    pub max_seq_len: usize,
    /// Whether decoder includes explicit Pointer-Copy Gate over `<G>...</T>` gloss spans.
    pub has_copy_gate: bool,
    /// Whether decoder uses SSRU recurrence (`true`) vs causal self-attention (`false`).
    pub use_ssru_decoder: bool,
}

impl ModelConfig {
    /// Constructs one of the standardized Phase-0 ablation presets.
    #[must_use]
    pub const fn from_preset(preset: AblationPreset, direction: Direction) -> Self {
        match preset {
            AblationPreset::BaselinePure => Self {
                direction,
                vocab_size: 32_000,
                embed_rank: 192,
                d_model: 192,
                enc_phys_layers: 6,
                enc_loops: 1,
                dec_layers: 2,
                n_heads: 4,
                d_ff: 384,
                max_seq_len: 256,
                has_copy_gate: false,
                use_ssru_decoder: false,
            },
            AblationPreset::AblVocab => Self {
                direction,
                vocab_size: 16_000,
                embed_rank: 128,
                d_model: 288,
                enc_phys_layers: 6,
                enc_loops: 1,
                dec_layers: 2,
                n_heads: 6,
                d_ff: 576,
                max_seq_len: 256,
                has_copy_gate: false,
                use_ssru_decoder: false,
            },
            AblationPreset::AblLoopSsru => Self {
                direction,
                vocab_size: 16_000,
                embed_rank: 128,
                d_model: 384,
                enc_phys_layers: 2,
                enc_loops: 3,
                dec_layers: 2,
                n_heads: 6,
                d_ff: 1024,
                max_seq_len: 256,
                has_copy_gate: false,
                use_ssru_decoder: true,
            },
            AblationPreset::GlossaFull => Self {
                direction,
                vocab_size: 16_000,
                embed_rank: 128,
                d_model: 384,
                enc_phys_layers: 2,
                enc_loops: 3,
                dec_layers: 2,
                n_heads: 6,
                d_ff: 1024,
                max_seq_len: 256,
                has_copy_gate: true,
                use_ssru_decoder: true,
            },
            AblationPreset::GlossaV2 => Self {
                direction,
                vocab_size: 16_000,
                embed_rank: 128,
                d_model: 384,
                enc_phys_layers: 2,
                enc_loops: 4,
                dec_layers: 4,
                n_heads: 6,
                d_ff: 1024,
                max_seq_len: 256,
                has_copy_gate: true,
                use_ssru_decoder: true,
            },
            AblationPreset::GlossaV3 => Self {
                direction,
                vocab_size: 24_576,
                embed_rank: 192,
                d_model: 512,
                enc_phys_layers: 6,
                enc_loops: 1,
                dec_layers: 2,
                n_heads: 8,
                d_ff: 1024,
                max_seq_len: 256,
                has_copy_gate: true,
                use_ssru_decoder: true,
            },
            AblationPreset::GlossaV4 => Self {
                direction,
                vocab_size: 32_768,
                embed_rank: 256,
                d_model: 512,
                enc_phys_layers: 6,
                enc_loops: 1,
                dec_layers: 2,
                n_heads: 8,
                d_ff: 2048,
                max_seq_len: 256,
                has_copy_gate: true,
                use_ssru_decoder: true,
            },
            AblationPreset::GlossaV5Deep => Self {
                direction,
                vocab_size: 32_768,
                embed_rank: 256,
                d_model: 512,
                enc_phys_layers: 6,
                enc_loops: 1,
                dec_layers: 4,
                n_heads: 8,
                d_ff: 2048,
                max_seq_len: 320,
                has_copy_gate: true,
                use_ssru_decoder: true,
            },
            AblationPreset::TinySmoke => Self {
                direction,
                vocab_size: 512,
                embed_rank: 32,
                d_model: 64,
                enc_phys_layers: 2,
                enc_loops: 2,
                dec_layers: 2,
                n_heads: 4,
                d_ff: 128,
                max_seq_len: 128,
                has_copy_gate: true,
                use_ssru_decoder: true,
            },
        }
    }

    /// Head dimension (`d_model / n_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Exact parameter count across embedding, encoder, decoder, and optional copy gate.
    #[must_use]
    pub const fn exact_param_count(&self) -> usize {
        let d = self.d_model;
        let r = self.embed_rank;
        let ff = self.d_ff;

        // Shared factorized embedding + output bias.
        let embed_params = self.vocab_size * r + r * d + self.vocab_size;

        // Each physical encoder layer:
        // norm1(d) + qkv(3d*d) + o(d*d) + norm2(d) + gate/up/down SwiGLU(3*d*ff)
        let enc_layer = 2 * d + 4 * d * d + 3 * d * ff;
        // Looped modulation: step_emb[loops, d] + step_scale[loops, d] + final_norm(d)
        let enc_total = self.enc_phys_layers * enc_layer + 2 * self.enc_loops * d + d;

        // Each decoder layer:
        // norm1(d) + SSRU(w_f: d*d, b_f: d, w_c: d*d) or causal attn(4d*d)
        // + norm2(d) + cross_attn(q,k,v,o: 4d*d) + norm3(d) + SwiGLU(3*d*ff)
        let dec_temporal = if self.use_ssru_decoder {
            2 * d * d + d
        } else {
            4 * d * d
        };
        let dec_layer = 3 * d + dec_temporal + 4 * d * d + 3 * d * ff;
        let copy_gate = if self.has_copy_gate { 3 * d + 1 } else { 0 };
        let dec_total = self.dec_layers * dec_layer + d + copy_gate;

        embed_params + enc_total + dec_total
    }

    /// Returns `.glm` v1 feature flag bits matching this config.
    #[must_use]
    pub const fn feature_flags(&self, quantized_i8: bool) -> u32 {
        let mut f = 0u32;
        if quantized_i8 {
            f |= FLAG_MATRIX_I8;
        }
        if self.has_copy_gate {
            f |= FLAG_HAS_COPY_GATE;
        }
        if self.enc_loops > 1 {
            f |= FLAG_LOOPED_ENC;
        }
        if self.use_ssru_decoder {
            f |= FLAG_SSRU_DEC;
        }
        f
    }

    /// Returns `.glm` v2 feature flag bits matching this config and `Q4QuantMode`.
    #[must_use]
    pub const fn feature_flags_glm2(&self, mode: Q4QuantMode) -> u32 {
        let mut f = self.feature_flags(false) | FLAG_MATRIX_Q4_G64;
        if matches!(mode, Q4QuantMode::MixedFfnEmbed) {
            f |= FLAG_MIXED_Q4_INT8;
        }
        f
    }
}

/// Error returned while decoding a `.glm` v1 binary file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightsError {
    /// Input buffer truncated.
    Truncated,
    /// Invalid `GLM1` header magic.
    BadMagic,
    /// Unsupported `.glm` version.
    UnsupportedVersion(u32),
    /// Invalid header configuration field.
    InvalidHeader(&'static str),
    /// CRC32 mismatch on payload verification.
    ChecksumMismatch,
    /// Tensor count or element count mismatch against `ModelConfig`.
    ShapeMismatch(String),
}

impl fmt::Display for WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "glm buffer truncated"),
            Self::BadMagic => write!(f, "invalid glm magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported glm version {v}"),
            Self::InvalidHeader(msg) => write!(f, "invalid glm header: {msg}"),
            Self::ChecksumMismatch => write!(f, "glm payload crc32 mismatch"),
            Self::ShapeMismatch(msg) => write!(f, "glm shape mismatch: {msg}"),
        }
    }
}

/// Compact 2D weight matrix for inference: lossless `f32`, per-row symmetric INT8,
/// or zero-shuffle split-half Q4_G64 (4.25 bits/param).
#[derive(Debug, Clone)]
pub enum WeightMatrix {
    /// Lossless row-major `f32` matrix `[rows, cols]`.
    F32 {
        /// Row-major `f32` elements (`len == rows * cols`).
        data: Vec<f32>,
        /// Number of output rows.
        rows: usize,
        /// Number of input columns.
        cols: usize,
    },
    /// True per-row symmetric INT8 matrix `[rows, cols]` + `f32` row scales `[rows]`.
    /// Uses ~4x less RAM and memory bandwidth than `F32`.
    I8 {
        /// Row-major quantized `i8` elements (`len == rows * cols`).
        data: Vec<i8>,
        /// Per-row symmetric dequantization scales (`len == rows`).
        scales: Vec<f32>,
        /// Number of output rows.
        rows: usize,
        /// Number of input columns.
        cols: usize,
    },
    /// Zero-shuffle split-half Q4_G64 matrix `[rows, cols]` (`cols % 64 == 0`).
    /// Stored on disk as 32 nibble bytes + 1 IEEE-754 `f16` scale per 64-element group
    /// (4.25 bits/param); scales are pre-expanded to `f32` once at load time for branchless SIMD.
    Q4G64 {
        /// Packed split-half nibbles (`len == rows * (cols / 2)`).
        data: Vec<u8>,
        /// Pre-expanded per-group `f32` scales (`len == rows * (cols / 64)`).
        scales: Vec<f32>,
        /// Number of output rows.
        rows: usize,
        /// Number of input columns (multiple of 64).
        cols: usize,
    },
}

impl WeightMatrix {
    /// Wraps an existing row-major `Vec<f32>` as a lossless `F32` matrix.
    #[must_use]
    pub const fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        Self::F32 { data, rows, cols }
    }

    /// Quantizes a row-major `f32` matrix `[rows, cols]` into per-row symmetric `I8`.
    #[must_use]
    pub fn quantize_from_f32(data: &[f32], rows: usize, cols: usize) -> Self {
        let mut q_data = Vec::with_capacity(rows * cols);
        let mut scales = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let (scale, q_row) = quantize_row_i8(row);
            scales.push(scale);
            q_data.extend_from_slice(&q_row);
        }
        Self::I8 {
            data: q_data,
            scales,
            rows,
            cols,
        }
    }

    /// Quantizes a row-major `f32` matrix `[rows, cols]` into split-half `Q4G64`.
    /// Transparently falls back to `I8` when `cols == 0` or `cols % 64 != 0`.
    #[must_use]
    pub fn quantize_q4_g64_from_f32(data: &[f32], rows: usize, cols: usize) -> Self {
        if cols == 0 || !cols.is_multiple_of(Q4_GROUP_SIZE) {
            return Self::quantize_from_f32(data, rows, cols);
        }
        let groups = cols / Q4_GROUP_SIZE;
        let mut q_data = Vec::with_capacity(rows * (cols / 2));
        let mut scales_f16 = Vec::with_capacity(rows * groups);
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            quantize_row_q4_g64_into(row, &mut q_data, &mut scales_f16);
        }
        let scales = scales_f16.into_iter().map(f16_to_f32).collect();
        Self::Q4G64 {
            data: q_data,
            scales,
            rows,
            cols,
        }
    }

    /// Number of output rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::I8 { rows, .. } | Self::Q4G64 { rows, .. } => *rows,
        }
    }

    /// Number of input columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::I8 { cols, .. } | Self::Q4G64 { cols, .. } => *cols,
        }
    }

    /// Returns `true` if stored as compact per-row symmetric INT8.
    #[must_use]
    pub const fn is_i8(&self) -> bool {
        matches!(self, Self::I8 { .. })
    }

    /// Returns `true` if stored as compact Q4_G64.
    #[must_use]
    pub const fn is_q4(&self) -> bool {
        matches!(self, Self::Q4G64 { .. })
    }

    /// Returns `true` when multiplying this matrix expects pre-quantized INT8 activations (`I8` or `Q4G64`).
    #[must_use]
    pub const fn needs_i8_input(&self) -> bool {
        matches!(self, Self::I8 { .. } | Self::Q4G64 { .. })
    }

    /// Heap bytes occupied by this matrix's storage buffers.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * core::mem::size_of::<f32>(),
            Self::I8 { data, scales, .. } => {
                data.len() * core::mem::size_of::<i8>() + scales.len() * core::mem::size_of::<f32>()
            }
            Self::Q4G64 { data, scales, .. } => {
                data.len() + scales.len() * core::mem::size_of::<f32>()
            }
        }
    }

    /// Expands a `Q4G64` matrix into per-row symmetric `I8` in RAM using a branchless 16-entry
    /// per-group LUT so compact 4-bit `.glm` downloads execute on the fastest `I8` SIMD kernels
    /// with zero nibble-unpack or per-group scale overhead during inference.
    pub fn unpack_q4_to_i8(&mut self) {
        let Self::Q4G64 {
            data,
            scales,
            rows,
            cols,
        } = self
        else {
            return;
        };
        let rows = *rows;
        let cols = *cols;
        let row_bytes = cols / 2;
        let groups = cols / Q4_GROUP_SIZE;
        let mut q_data = alloc::vec![0i8; rows * cols];
        let mut row_scales = Vec::with_capacity(rows);

        for r in 0..rows {
            let s_row = &scales[r * groups..(r + 1) * groups];
            let mut max_scale = 0.0f32;
            for &s in s_row {
                if s > max_scale {
                    max_scale = s;
                }
            }
            // Exact upper bound on `|w|` in this row: Q4 values lie in `[-8, +7] * scale`.
            let row_max = max_scale * 8.0;
            if row_max <= 1e-12 {
                row_scales.push(1.0);
                continue;
            }
            let row_scale = row_max / 127.0;
            let inv_row_scale = 127.0 / row_max;
            row_scales.push(row_scale);

            let w_row = &data[r * row_bytes..(r + 1) * row_bytes];
            let dst_row = &mut q_data[r * cols..(r + 1) * cols];
            for g in 0..groups {
                let ratio = s_row[g] * inv_row_scale;
                let mut lut = [0i8; 16];
                for (q, slot) in lut.iter_mut().enumerate() {
                    let v = ((q as i8 - 8) as f32 * ratio)
                        .round_ties_even()
                        .clamp(-127.0, 127.0);
                    *slot = v as i8;
                }
                let wb = &w_row[g * 32..(g + 1) * 32];
                let base = g * 64;
                for k in 0..16 {
                    let b0 = wb[k];
                    let b1 = wb[16 + k];
                    dst_row[base + k] = lut[(b0 & 0x0F) as usize];
                    dst_row[base + 16 + k] = lut[(b0 >> 4) as usize];
                    dst_row[base + 32 + k] = lut[(b1 & 0x0F) as usize];
                    dst_row[base + 48 + k] = lut[(b1 >> 4) as usize];
                }
            }
        }

        *self = Self::I8 {
            data: q_data,
            scales: row_scales,
            rows,
            cols,
        };
    }

    /// Produces a transposed matrix `[cols, rows]`, preserving quantization family where valid.
    #[must_use]
    pub fn transpose(&self) -> Self {
        match self {
            Self::F32 { data, rows, cols } => {
                let mut out = alloc::vec![0.0f32; rows * cols];
                for r in 0..*rows {
                    for c in 0..*cols {
                        out[c * *rows + r] = data[r * *cols + c];
                    }
                }
                Self::F32 {
                    data: out,
                    rows: *cols,
                    cols: *rows,
                }
            }
            Self::I8 {
                data,
                scales,
                rows,
                cols,
            } => {
                let mut tmp = alloc::vec![0.0f32; rows * cols];
                for r in 0..*rows {
                    let s = scales[r];
                    let base = r * *cols;
                    for c in 0..*cols {
                        tmp[c * *rows + r] = f32::from(data[base + c]) * s;
                    }
                }
                Self::quantize_from_f32(&tmp, *cols, *rows)
            }
            Self::Q4G64 {
                data,
                scales,
                rows,
                cols,
            } => {
                let mut tmp = alloc::vec![0.0f32; rows * cols];
                let mut row_buf = alloc::vec![0.0f32; *cols];
                let row_bytes = *cols / 2;
                let groups = *cols / Q4_GROUP_SIZE;
                for r in 0..*rows {
                    crate::simd::dequant_row_q4_g64(
                        &data[r * row_bytes..(r + 1) * row_bytes],
                        &scales[r * groups..(r + 1) * groups],
                        *cols,
                        &mut row_buf,
                    );
                    for c in 0..*cols {
                        tmp[c * *rows + r] = row_buf[c];
                    }
                }
                Self::quantize_q4_g64_from_f32(&tmp, *cols, *rows)
            }
        }
    }
}

/// Compact inference weights of one physical encoder Transformer layer.
#[derive(Debug, Clone)]
pub struct PackedEncoderLayerWeights {
    /// Pre-attention RMSNorm `[d]`.
    pub norm1_w: Vec<f32>,
    /// QKV projection `[3*d, d]`.
    pub qkv_w: WeightMatrix,
    /// Output projection `[d, d]`.
    pub out_w: WeightMatrix,
    /// Pre-FFN RMSNorm `[d]`.
    pub norm2_w: Vec<f32>,
    /// SwiGLU gate projection `[d_ff, d]`.
    pub ffn_gate_w: WeightMatrix,
    /// SwiGLU up projection `[d_ff, d]`.
    pub ffn_up_w: WeightMatrix,
    /// SwiGLU down projection `[d, d_ff]`.
    pub ffn_down_w: WeightMatrix,
}

impl PackedEncoderLayerWeights {
    fn memory_bytes(&self) -> usize {
        vec_f32_bytes(&self.norm1_w)
            + self.qkv_w.memory_bytes()
            + self.out_w.memory_bytes()
            + vec_f32_bytes(&self.norm2_w)
            + self.ffn_gate_w.memory_bytes()
            + self.ffn_up_w.memory_bytes()
            + self.ffn_down_w.memory_bytes()
    }
}

/// Compact inference weights of one shallow Pointer-SSRU decoder layer.
#[derive(Debug, Clone)]
pub struct PackedDecoderLayerWeights {
    /// Pre-SSRU RMSNorm `[d]`.
    pub norm1_w: Vec<f32>,
    /// SSRU forget gate matrix `[d, d]`.
    pub ssru_wf: WeightMatrix,
    /// SSRU forget gate bias `[d]`.
    pub ssru_bf: Vec<f32>,
    /// SSRU candidate projection `[d, d]`.
    pub ssru_wc: WeightMatrix,
    /// Pre-cross-attention RMSNorm `[d]`.
    pub norm2_w: Vec<f32>,
    /// Cross-attention Q projection `[d, d]`.
    pub cross_q_w: WeightMatrix,
    /// Cross-attention K projection `[d, d]`.
    pub cross_k_w: WeightMatrix,
    /// Cross-attention V projection `[d, d]`.
    pub cross_v_w: WeightMatrix,
    /// Cross-attention output projection `[d, d]`.
    pub cross_o_w: WeightMatrix,
    /// Pre-FFN RMSNorm `[d]`.
    pub norm3_w: Vec<f32>,
    /// SwiGLU gate projection `[d_ff, d]`.
    pub ffn_gate_w: WeightMatrix,
    /// SwiGLU up projection `[d_ff, d]`.
    pub ffn_up_w: WeightMatrix,
    /// SwiGLU down projection `[d, d_ff]`.
    pub ffn_down_w: WeightMatrix,
}

impl PackedDecoderLayerWeights {
    fn memory_bytes(&self) -> usize {
        vec_f32_bytes(&self.norm1_w)
            + self.ssru_wf.memory_bytes()
            + vec_f32_bytes(&self.ssru_bf)
            + self.ssru_wc.memory_bytes()
            + vec_f32_bytes(&self.norm2_w)
            + self.cross_q_w.memory_bytes()
            + self.cross_k_w.memory_bytes()
            + self.cross_v_w.memory_bytes()
            + self.cross_o_w.memory_bytes()
            + vec_f32_bytes(&self.norm3_w)
            + self.ffn_gate_w.memory_bytes()
            + self.ffn_up_w.memory_bytes()
            + self.ffn_down_w.memory_bytes()
    }
}

/// Compact inference weights container for `GlossaEngine` supporting true INT8 residency
/// (zero 4x FP32 dequantization mirror) and precomputed `embed_proj_t` (`[embed_rank, d_model]`).
#[derive(Debug, Clone)]
pub struct PackedGlossaWeights {
    /// Architecture configuration.
    pub config: ModelConfig,
    /// Shared low-rank token embedding `[vocab_size, embed_rank]`.
    pub embed_low: WeightMatrix,
    /// Shared projection `[d_model, embed_rank]`.
    pub embed_proj: WeightMatrix,
    /// Precomputed transposed projection `[embed_rank, d_model]` for contiguous decode `u = W_proj^T * h`.
    pub embed_proj_t: WeightMatrix,
    /// Output logits bias `[vocab_size]`.
    pub out_bias: Vec<f32>,
    /// Looped encoder step embeddings `[enc_loops, d_model]`.
    pub enc_step_emb: Vec<f32>,
    /// Looped encoder residual scales `[enc_loops, d_model]`.
    pub enc_step_scale: Vec<f32>,
    /// Physical encoder layers (`enc_phys_layers`).
    pub enc_layers: Vec<PackedEncoderLayerWeights>,
    /// Final encoder RMSNorm `[d_model]`.
    pub enc_final_norm: Vec<f32>,
    /// Shallow decoder layers (`dec_layers`).
    pub dec_layers: Vec<PackedDecoderLayerWeights>,
    /// Final decoder RMSNorm `[d_model]`.
    pub dec_final_norm: Vec<f32>,
    /// Optional Pointer-Copy Gate weights `[3 * d_model]`.
    pub copy_gate_w: Vec<f32>,
    /// Optional Pointer-Copy Gate scalar bias `[1]`.
    pub copy_gate_b: f32,
}

impl PackedGlossaWeights {
    /// Loads a `.glm` v1 or v2 binary buffer directly into compact `PackedGlossaWeights`.
    /// Keeps INT8 and Q4_G64 matrices resident without ever allocating a 4x FP32 mirror.
    pub fn from_glm_bytes(bytes: &[u8]) -> Result<Self, WeightsError> {
        let (config, fmt, payload) = parse_glm_header(bytes)?;
        let d = config.d_model;
        let r = config.embed_rank;
        let ff = config.d_ff;

        let mut cur = 0usize;
        let embed_low = read_weight_matrix_fmt(payload, &mut cur, config.vocab_size, r, fmt)?;
        let embed_proj = read_weight_matrix_fmt(payload, &mut cur, d, r, fmt)?;
        let embed_proj_t = embed_proj.transpose();
        let out_bias = read_vec_f32(payload, &mut cur, config.vocab_size)?;
        let enc_step_emb = read_vec_f32(payload, &mut cur, config.enc_loops * d)?;
        let enc_step_scale = read_vec_f32(payload, &mut cur, config.enc_loops * d)?;

        let mut enc_layers = Vec::with_capacity(config.enc_phys_layers);
        for _ in 0..config.enc_phys_layers {
            enc_layers.push(PackedEncoderLayerWeights {
                norm1_w: read_vec_f32(payload, &mut cur, d)?,
                qkv_w: read_weight_matrix_fmt(payload, &mut cur, 3 * d, d, fmt)?,
                out_w: read_weight_matrix_fmt(payload, &mut cur, d, d, fmt)?,
                norm2_w: read_vec_f32(payload, &mut cur, d)?,
                ffn_gate_w: read_weight_matrix_fmt(payload, &mut cur, ff, d, fmt)?,
                ffn_up_w: read_weight_matrix_fmt(payload, &mut cur, ff, d, fmt)?,
                ffn_down_w: read_weight_matrix_fmt(payload, &mut cur, d, ff, fmt)?,
            });
        }
        let enc_final_norm = read_vec_f32(payload, &mut cur, d)?;

        let mut dec_layers = Vec::with_capacity(config.dec_layers);
        for _ in 0..config.dec_layers {
            dec_layers.push(PackedDecoderLayerWeights {
                norm1_w: read_vec_f32(payload, &mut cur, d)?,
                ssru_wf: read_weight_matrix_fmt(payload, &mut cur, d, d, fmt)?,
                ssru_bf: read_vec_f32(payload, &mut cur, d)?,
                ssru_wc: read_weight_matrix_fmt(payload, &mut cur, d, d, fmt)?,
                norm2_w: read_vec_f32(payload, &mut cur, d)?,
                cross_q_w: read_weight_matrix_fmt(payload, &mut cur, d, d, fmt)?,
                cross_k_w: read_weight_matrix_fmt(payload, &mut cur, d, d, fmt)?,
                cross_v_w: read_weight_matrix_fmt(payload, &mut cur, d, d, fmt)?,
                cross_o_w: read_weight_matrix_fmt(payload, &mut cur, d, d, fmt)?,
                norm3_w: read_vec_f32(payload, &mut cur, d)?,
                ffn_gate_w: read_weight_matrix_fmt(payload, &mut cur, ff, d, fmt)?,
                ffn_up_w: read_weight_matrix_fmt(payload, &mut cur, ff, d, fmt)?,
                ffn_down_w: read_weight_matrix_fmt(payload, &mut cur, d, ff, fmt)?,
            });
        }
        let dec_final_norm = read_vec_f32(payload, &mut cur, d)?;

        let (copy_gate_w, copy_gate_b) = if config.has_copy_gate {
            let w = read_vec_f32(payload, &mut cur, 3 * d)?;
            let b_slice = payload.get(cur..cur + 4).ok_or(WeightsError::Truncated)?;
            cur += 4;
            let b = f32::from_le_bytes([b_slice[0], b_slice[1], b_slice[2], b_slice[3]]);
            (w, b)
        } else {
            (Vec::new(), 0.0)
        };

        if matches!(fmt, GlmFormat::V2) && cur != payload.len() {
            return Err(WeightsError::ShapeMismatch(alloc::format!(
                "glm2 trailing payload bytes: read {cur}, len {}",
                payload.len()
            )));
        }

        Ok(Self {
            config,
            embed_low,
            embed_proj,
            embed_proj_t,
            out_bias,
            enc_step_emb,
            enc_step_scale,
            enc_layers,
            enc_final_norm,
            dec_layers,
            dec_final_norm,
            copy_gate_w,
            copy_gate_b,
        })
    }

    /// Converts an in-memory FP32 `GlossaWeights` into `PackedGlossaWeights` with zero copies
    /// of the 2D `Vec<f32>` weight buffers.
    #[must_use]
    pub fn from_f32_weights(w: GlossaWeights) -> Self {
        let cfg = w.config;
        let d = cfg.d_model;
        let r = cfg.embed_rank;
        let ff = cfg.d_ff;

        let embed_low = WeightMatrix::from_f32(w.embed_low, cfg.vocab_size, r);
        let embed_proj = WeightMatrix::from_f32(w.embed_proj, d, r);
        let embed_proj_t = embed_proj.transpose();

        let enc_layers = w
            .enc_layers
            .into_iter()
            .map(|l| PackedEncoderLayerWeights {
                norm1_w: l.norm1_w,
                qkv_w: WeightMatrix::from_f32(l.qkv_w, 3 * d, d),
                out_w: WeightMatrix::from_f32(l.out_w, d, d),
                norm2_w: l.norm2_w,
                ffn_gate_w: WeightMatrix::from_f32(l.ffn_gate_w, ff, d),
                ffn_up_w: WeightMatrix::from_f32(l.ffn_up_w, ff, d),
                ffn_down_w: WeightMatrix::from_f32(l.ffn_down_w, d, ff),
            })
            .collect();

        let dec_layers = w
            .dec_layers
            .into_iter()
            .map(|l| PackedDecoderLayerWeights {
                norm1_w: l.norm1_w,
                ssru_wf: WeightMatrix::from_f32(l.ssru_wf, d, d),
                ssru_bf: l.ssru_bf,
                ssru_wc: WeightMatrix::from_f32(l.ssru_wc, d, d),
                norm2_w: l.norm2_w,
                cross_q_w: WeightMatrix::from_f32(l.cross_q_w, d, d),
                cross_k_w: WeightMatrix::from_f32(l.cross_k_w, d, d),
                cross_v_w: WeightMatrix::from_f32(l.cross_v_w, d, d),
                cross_o_w: WeightMatrix::from_f32(l.cross_o_w, d, d),
                norm3_w: l.norm3_w,
                ffn_gate_w: WeightMatrix::from_f32(l.ffn_gate_w, ff, d),
                ffn_up_w: WeightMatrix::from_f32(l.ffn_up_w, ff, d),
                ffn_down_w: WeightMatrix::from_f32(l.ffn_down_w, d, ff),
            })
            .collect();

        Self {
            config: cfg,
            embed_low,
            embed_proj,
            embed_proj_t,
            out_bias: w.out_bias,
            enc_step_emb: w.enc_step_emb,
            enc_step_scale: w.enc_step_scale,
            enc_layers,
            enc_final_norm: w.enc_final_norm,
            dec_layers,
            dec_final_norm: w.dec_final_norm,
            copy_gate_w: w.copy_gate_w,
            copy_gate_b: w.copy_gate_b,
        }
    }

    /// Quantizes an in-memory FP32 `GlossaWeights` directly into true-INT8 `PackedGlossaWeights`.
    #[must_use]
    pub fn quantize_from_f32_weights(w: &GlossaWeights) -> Self {
        let cfg = w.config;
        let d = cfg.d_model;
        let r = cfg.embed_rank;
        let ff = cfg.d_ff;

        let embed_low = WeightMatrix::quantize_from_f32(&w.embed_low, cfg.vocab_size, r);
        let embed_proj = WeightMatrix::quantize_from_f32(&w.embed_proj, d, r);
        let embed_proj_t = embed_proj.transpose();

        let enc_layers = w
            .enc_layers
            .iter()
            .map(|l| PackedEncoderLayerWeights {
                norm1_w: l.norm1_w.clone(),
                qkv_w: WeightMatrix::quantize_from_f32(&l.qkv_w, 3 * d, d),
                out_w: WeightMatrix::quantize_from_f32(&l.out_w, d, d),
                norm2_w: l.norm2_w.clone(),
                ffn_gate_w: WeightMatrix::quantize_from_f32(&l.ffn_gate_w, ff, d),
                ffn_up_w: WeightMatrix::quantize_from_f32(&l.ffn_up_w, ff, d),
                ffn_down_w: WeightMatrix::quantize_from_f32(&l.ffn_down_w, d, ff),
            })
            .collect();

        let dec_layers = w
            .dec_layers
            .iter()
            .map(|l| PackedDecoderLayerWeights {
                norm1_w: l.norm1_w.clone(),
                ssru_wf: WeightMatrix::quantize_from_f32(&l.ssru_wf, d, d),
                ssru_bf: l.ssru_bf.clone(),
                ssru_wc: WeightMatrix::quantize_from_f32(&l.ssru_wc, d, d),
                norm2_w: l.norm2_w.clone(),
                cross_q_w: WeightMatrix::quantize_from_f32(&l.cross_q_w, d, d),
                cross_k_w: WeightMatrix::quantize_from_f32(&l.cross_k_w, d, d),
                cross_v_w: WeightMatrix::quantize_from_f32(&l.cross_v_w, d, d),
                cross_o_w: WeightMatrix::quantize_from_f32(&l.cross_o_w, d, d),
                norm3_w: l.norm3_w.clone(),
                ffn_gate_w: WeightMatrix::quantize_from_f32(&l.ffn_gate_w, ff, d),
                ffn_up_w: WeightMatrix::quantize_from_f32(&l.ffn_up_w, ff, d),
                ffn_down_w: WeightMatrix::quantize_from_f32(&l.ffn_down_w, d, ff),
            })
            .collect();

        Self {
            config: cfg,
            embed_low,
            embed_proj,
            embed_proj_t,
            out_bias: w.out_bias.clone(),
            enc_step_emb: w.enc_step_emb.clone(),
            enc_step_scale: w.enc_step_scale.clone(),
            enc_layers,
            enc_final_norm: w.enc_final_norm.clone(),
            dec_layers,
            dec_final_norm: w.dec_final_norm.clone(),
            copy_gate_w: w.copy_gate_w.clone(),
            copy_gate_b: w.copy_gate_b,
        }
    }

    /// Expands all `Q4G64` 2D weight matrices in RAM into per-row `I8` for maximum SIMD inference
    /// throughput while keeping the compact 4-bit `.glm` download size unchanged.
    pub fn unpack_q4_to_i8(&mut self) {
        self.embed_low.unpack_q4_to_i8();
        self.embed_proj.unpack_q4_to_i8();
        self.embed_proj_t.unpack_q4_to_i8();
        for l in &mut self.enc_layers {
            l.qkv_w.unpack_q4_to_i8();
            l.out_w.unpack_q4_to_i8();
            l.ffn_gate_w.unpack_q4_to_i8();
            l.ffn_up_w.unpack_q4_to_i8();
            l.ffn_down_w.unpack_q4_to_i8();
        }
        for l in &mut self.dec_layers {
            l.ssru_wf.unpack_q4_to_i8();
            l.ssru_wc.unpack_q4_to_i8();
            l.cross_q_w.unpack_q4_to_i8();
            l.cross_k_w.unpack_q4_to_i8();
            l.cross_v_w.unpack_q4_to_i8();
            l.cross_o_w.unpack_q4_to_i8();
            l.ffn_gate_w.unpack_q4_to_i8();
            l.ffn_up_w.unpack_q4_to_i8();
            l.ffn_down_w.unpack_q4_to_i8();
        }
    }

    /// Returns `true` when 2D weight matrices are resident as compact INT8.
    #[must_use]
    pub const fn is_quantized_i8(&self) -> bool {
        self.embed_low.is_i8()
    }

    /// Returns `true` if any 2D weight matrix is stored as `Q4G64`.
    #[must_use]
    pub fn is_quantized_q4(&self) -> bool {
        self.embed_low.is_q4()
            || self.embed_proj.is_q4()
            || self.enc_layers.iter().any(|l| {
                l.qkv_w.is_q4()
                    || l.out_w.is_q4()
                    || l.ffn_gate_w.is_q4()
                    || l.ffn_up_w.is_q4()
                    || l.ffn_down_w.is_q4()
            })
            || self.dec_layers.iter().any(|l| {
                l.ssru_wf.is_q4()
                    || l.ssru_wc.is_q4()
                    || l.cross_q_w.is_q4()
                    || l.cross_k_w.is_q4()
                    || l.cross_v_w.is_q4()
                    || l.cross_o_w.is_q4()
                    || l.ffn_gate_w.is_q4()
                    || l.ffn_up_w.is_q4()
                    || l.ffn_down_w.is_q4()
            })
    }

    /// Returns `true` if any 2D weight matrix uses INT8 or Q4_G64 (requiring `x_q` scratch).
    #[must_use]
    pub fn has_quantized_matrices(&self) -> bool {
        self.embed_low.needs_i8_input()
            || self.embed_proj.needs_i8_input()
            || self.enc_layers.iter().any(|l| {
                l.qkv_w.needs_i8_input()
                    || l.out_w.needs_i8_input()
                    || l.ffn_gate_w.needs_i8_input()
                    || l.ffn_up_w.needs_i8_input()
                    || l.ffn_down_w.needs_i8_input()
            })
            || self.dec_layers.iter().any(|l| {
                l.ssru_wf.needs_i8_input()
                    || l.ssru_wc.needs_i8_input()
                    || l.cross_q_w.needs_i8_input()
                    || l.cross_k_w.needs_i8_input()
                    || l.cross_v_w.needs_i8_input()
                    || l.cross_o_w.needs_i8_input()
                    || l.ffn_gate_w.needs_i8_input()
                    || l.ffn_up_w.needs_i8_input()
                    || l.ffn_down_w.needs_i8_input()
            })
    }

    /// Total heap bytes occupied by all weight buffers in this container.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.embed_low.memory_bytes()
            + self.embed_proj.memory_bytes()
            + self.embed_proj_t.memory_bytes()
            + vec_f32_bytes(&self.out_bias)
            + vec_f32_bytes(&self.enc_step_emb)
            + vec_f32_bytes(&self.enc_step_scale)
            + vec_f32_bytes(&self.enc_final_norm)
            + vec_f32_bytes(&self.dec_final_norm)
            + vec_f32_bytes(&self.copy_gate_w);
        for l in &self.enc_layers {
            total += l.memory_bytes();
        }
        for l in &self.dec_layers {
            total += l.memory_bytes();
        }
        total
    }
}

/// Weights of one physical encoder Transformer layer.
#[derive(Debug, Clone)]
pub struct EncoderLayerWeights {
    /// Pre-attention RMSNorm `[d]`.
    pub norm1_w: Vec<f32>,
    /// QKV projection `[3*d, d]`.
    pub qkv_w: Vec<f32>,
    /// Output projection `[d, d]`.
    pub out_w: Vec<f32>,
    /// Pre-FFN RMSNorm `[d]`.
    pub norm2_w: Vec<f32>,
    /// SwiGLU gate projection `[d_ff, d]`.
    pub ffn_gate_w: Vec<f32>,
    /// SwiGLU up projection `[d_ff, d]`.
    pub ffn_up_w: Vec<f32>,
    /// SwiGLU down projection `[d, d_ff]`.
    pub ffn_down_w: Vec<f32>,
}

/// Weights of one shallow Pointer-SSRU decoder layer.
#[derive(Debug, Clone)]
pub struct DecoderLayerWeights {
    /// Pre-SSRU RMSNorm `[d]`.
    pub norm1_w: Vec<f32>,
    /// SSRU forget gate matrix `[d, d]`.
    pub ssru_wf: Vec<f32>,
    /// SSRU forget gate bias `[d]` (initialized around `+1.5`).
    pub ssru_bf: Vec<f32>,
    /// SSRU candidate projection `[d, d]`.
    pub ssru_wc: Vec<f32>,
    /// Pre-cross-attention RMSNorm `[d]`.
    pub norm2_w: Vec<f32>,
    /// Cross-attention Q projection `[d, d]`.
    pub cross_q_w: Vec<f32>,
    /// Cross-attention K projection `[d, d]`.
    pub cross_k_w: Vec<f32>,
    /// Cross-attention V projection `[d, d]`.
    pub cross_v_w: Vec<f32>,
    /// Cross-attention output projection `[d, d]`.
    pub cross_o_w: Vec<f32>,
    /// Pre-FFN RMSNorm `[d]`.
    pub norm3_w: Vec<f32>,
    /// SwiGLU gate projection `[d_ff, d]`.
    pub ffn_gate_w: Vec<f32>,
    /// SwiGLU up projection `[d_ff, d]`.
    pub ffn_up_w: Vec<f32>,
    /// SwiGLU down projection `[d, d_ff]`.
    pub ffn_down_w: Vec<f32>,
}

/// Full in-memory `f32` model weights for `GlossaEngine`.
#[derive(Debug, Clone)]
pub struct GlossaWeights {
    /// Architecture configuration.
    pub config: ModelConfig,
    /// Shared low-rank token embedding `[vocab_size, embed_rank]`.
    pub embed_low: Vec<f32>,
    /// Shared projection `[d_model, embed_rank]` (row-major `[d_model, r]` for fast `h * W^T` and `e * W`).
    pub embed_proj: Vec<f32>,
    /// Output logits bias `[vocab_size]`.
    pub out_bias: Vec<f32>,
    /// Looped encoder step embeddings `[enc_loops, d_model]`.
    pub enc_step_emb: Vec<f32>,
    /// Looped encoder residual scales `[enc_loops, d_model]`.
    pub enc_step_scale: Vec<f32>,
    /// Physical encoder layers (`enc_phys_layers`).
    pub enc_layers: Vec<EncoderLayerWeights>,
    /// Final encoder RMSNorm `[d_model]`.
    pub enc_final_norm: Vec<f32>,
    /// Shallow decoder layers (`dec_layers`).
    pub dec_layers: Vec<DecoderLayerWeights>,
    /// Final decoder RMSNorm `[d_model]`.
    pub dec_final_norm: Vec<f32>,
    /// Optional Pointer-Copy Gate weights `[3 * d_model]` (`[h_t; ctx_t; prev_emb]`).
    pub copy_gate_w: Vec<f32>,
    /// Optional Pointer-Copy Gate scalar bias `[1]`.
    pub copy_gate_b: f32,
}

impl GlossaWeights {
    /// Creates deterministic pseudo-random weights for unit tests, benchmarks, and smoke checks.
    #[must_use]
    pub fn deterministic_init(config: ModelConfig, seed: u64) -> Self {
        let mut rng = SplitMix64(seed);
        let d = config.d_model;
        let r = config.embed_rank;
        let ff = config.d_ff;

        let mut make_mat = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
            (0..rows * cols)
                .map(|_| rng.next_signed() * scale)
                .collect()
        };

        let embed_low = make_mat(config.vocab_size, r, 0.05);
        let embed_proj = make_mat(d, r, 0.05);
        let out_bias = alloc::vec![0.0f32; config.vocab_size];
        let enc_step_emb = make_mat(config.enc_loops, d, 0.02);
        let enc_step_scale = alloc::vec![1.0f32; config.enc_loops * d];

        let mut enc_layers = Vec::with_capacity(config.enc_phys_layers);
        for _ in 0..config.enc_phys_layers {
            enc_layers.push(EncoderLayerWeights {
                norm1_w: alloc::vec![1.0f32; d],
                qkv_w: make_mat(3 * d, d, 0.04),
                out_w: make_mat(d, d, 0.04),
                norm2_w: alloc::vec![1.0f32; d],
                ffn_gate_w: make_mat(ff, d, 0.04),
                ffn_up_w: make_mat(ff, d, 0.04),
                ffn_down_w: make_mat(d, ff, 0.04),
            });
        }
        let enc_final_norm = alloc::vec![1.0f32; d];

        let mut dec_layers = Vec::with_capacity(config.dec_layers);
        for _ in 0..config.dec_layers {
            dec_layers.push(DecoderLayerWeights {
                norm1_w: alloc::vec![1.0f32; d],
                ssru_wf: make_mat(d, d, 0.04),
                ssru_bf: alloc::vec![1.5f32; d],
                ssru_wc: make_mat(d, d, 0.04),
                norm2_w: alloc::vec![1.0f32; d],
                cross_q_w: make_mat(d, d, 0.04),
                cross_k_w: make_mat(d, d, 0.04),
                cross_v_w: make_mat(d, d, 0.04),
                cross_o_w: make_mat(d, d, 0.04),
                norm3_w: alloc::vec![1.0f32; d],
                ffn_gate_w: make_mat(ff, d, 0.04),
                ffn_up_w: make_mat(ff, d, 0.04),
                ffn_down_w: make_mat(d, ff, 0.04),
            });
        }
        let dec_final_norm = alloc::vec![1.0f32; d];
        let copy_gate_w = if config.has_copy_gate {
            make_mat(1, 3 * d, 0.03)
        } else {
            Vec::new()
        };

        Self {
            config,
            embed_low,
            embed_proj,
            out_bias,
            enc_step_emb,
            enc_step_scale,
            enc_layers,
            enc_final_norm,
            dec_layers,
            dec_final_norm,
            copy_gate_w,
            copy_gate_b: -0.5,
        }
    }

    /// Serializes weights into `.glm` v1 binary format (either per-row symmetric INT8 or lossless FP32).
    #[must_use]
    pub fn to_glm_bytes(&self, quantize_i8: bool) -> Vec<u8> {
        let mut payload = Vec::new();
        let d = self.config.d_model;
        let r = self.config.embed_rank;
        let ff = self.config.d_ff;

        write_matrix(
            &mut payload,
            &self.embed_low,
            self.config.vocab_size,
            r,
            quantize_i8,
        );
        write_matrix(&mut payload, &self.embed_proj, d, r, quantize_i8);
        write_vec_f32(&mut payload, &self.out_bias);
        write_vec_f32(&mut payload, &self.enc_step_emb);
        write_vec_f32(&mut payload, &self.enc_step_scale);

        for l in &self.enc_layers {
            write_vec_f32(&mut payload, &l.norm1_w);
            write_matrix(&mut payload, &l.qkv_w, 3 * d, d, quantize_i8);
            write_matrix(&mut payload, &l.out_w, d, d, quantize_i8);
            write_vec_f32(&mut payload, &l.norm2_w);
            write_matrix(&mut payload, &l.ffn_gate_w, ff, d, quantize_i8);
            write_matrix(&mut payload, &l.ffn_up_w, ff, d, quantize_i8);
            write_matrix(&mut payload, &l.ffn_down_w, d, ff, quantize_i8);
        }
        write_vec_f32(&mut payload, &self.enc_final_norm);

        for l in &self.dec_layers {
            write_vec_f32(&mut payload, &l.norm1_w);
            write_matrix(&mut payload, &l.ssru_wf, d, d, quantize_i8);
            write_vec_f32(&mut payload, &l.ssru_bf);
            write_matrix(&mut payload, &l.ssru_wc, d, d, quantize_i8);
            write_vec_f32(&mut payload, &l.norm2_w);
            write_matrix(&mut payload, &l.cross_q_w, d, d, quantize_i8);
            write_matrix(&mut payload, &l.cross_k_w, d, d, quantize_i8);
            write_matrix(&mut payload, &l.cross_v_w, d, d, quantize_i8);
            write_matrix(&mut payload, &l.cross_o_w, d, d, quantize_i8);
            write_vec_f32(&mut payload, &l.norm3_w);
            write_matrix(&mut payload, &l.ffn_gate_w, ff, d, quantize_i8);
            write_matrix(&mut payload, &l.ffn_up_w, ff, d, quantize_i8);
            write_matrix(&mut payload, &l.ffn_down_w, d, ff, quantize_i8);
        }
        write_vec_f32(&mut payload, &self.dec_final_norm);

        if self.config.has_copy_gate {
            write_vec_f32(&mut payload, &self.copy_gate_w);
            payload.extend_from_slice(&self.copy_gate_b.to_le_bytes());
        }

        let crc = crc32_ieee(&payload);
        let mut out = Vec::with_capacity(64 + payload.len());
        out.extend_from_slice(&GLM_MAGIC);
        out.extend_from_slice(&GLM_VERSION.to_le_bytes());
        out.extend_from_slice(&self.config.feature_flags(quantize_i8).to_le_bytes());
        out.push(self.config.direction as u8);
        out.extend_from_slice(&[0u8; 3]); // padding
        out.extend_from_slice(&(self.config.vocab_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.embed_rank as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.d_model as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.enc_phys_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.enc_loops as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.dec_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.n_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.d_ff as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.max_seq_len as u32).to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        // Pad header to 64 bytes.
        while out.len() < 64 {
            out.push(0);
        }
        out.extend_from_slice(&payload);
        out
    }

    /// Serializes weights into `.glm` v2 (`GLM2`) binary format using self-describing per-matrix
    /// encoding tags (`0 = F32`, `1 = I8`, `2 = Q4G64`) according to `mode`.
    /// Any matrix whose `cols % 64 != 0` is transparently stored as `I8`.
    #[must_use]
    pub fn to_glm2_q4_bytes(&self, mode: Q4QuantMode) -> Vec<u8> {
        let mut payload = Vec::new();
        let d = self.config.d_model;
        let r = self.config.embed_rank;
        let ff = self.config.d_ff;
        let q4_attn = matches!(mode, Q4QuantMode::All2D);

        // `embed_low` -> Q4G64 (falls back to I8 if r % 64 != 0); `embed_proj` -> always I8.
        write_matrix_v2(
            &mut payload,
            &self.embed_low,
            self.config.vocab_size,
            r,
            true,
        );
        write_matrix_v2(&mut payload, &self.embed_proj, d, r, false);
        write_vec_f32(&mut payload, &self.out_bias);
        write_vec_f32(&mut payload, &self.enc_step_emb);
        write_vec_f32(&mut payload, &self.enc_step_scale);

        for l in &self.enc_layers {
            write_vec_f32(&mut payload, &l.norm1_w);
            write_matrix_v2(&mut payload, &l.qkv_w, 3 * d, d, q4_attn);
            write_matrix_v2(&mut payload, &l.out_w, d, d, q4_attn);
            write_vec_f32(&mut payload, &l.norm2_w);
            write_matrix_v2(&mut payload, &l.ffn_gate_w, ff, d, true);
            write_matrix_v2(&mut payload, &l.ffn_up_w, ff, d, true);
            write_matrix_v2(&mut payload, &l.ffn_down_w, d, ff, true);
        }
        write_vec_f32(&mut payload, &self.enc_final_norm);

        for l in &self.dec_layers {
            write_vec_f32(&mut payload, &l.norm1_w);
            write_matrix_v2(&mut payload, &l.ssru_wf, d, d, q4_attn);
            write_vec_f32(&mut payload, &l.ssru_bf);
            write_matrix_v2(&mut payload, &l.ssru_wc, d, d, q4_attn);
            write_vec_f32(&mut payload, &l.norm2_w);
            write_matrix_v2(&mut payload, &l.cross_q_w, d, d, q4_attn);
            write_matrix_v2(&mut payload, &l.cross_k_w, d, d, q4_attn);
            write_matrix_v2(&mut payload, &l.cross_v_w, d, d, q4_attn);
            write_matrix_v2(&mut payload, &l.cross_o_w, d, d, q4_attn);
            write_vec_f32(&mut payload, &l.norm3_w);
            write_matrix_v2(&mut payload, &l.ffn_gate_w, ff, d, true);
            write_matrix_v2(&mut payload, &l.ffn_up_w, ff, d, true);
            write_matrix_v2(&mut payload, &l.ffn_down_w, d, ff, true);
        }
        write_vec_f32(&mut payload, &self.dec_final_norm);

        if self.config.has_copy_gate {
            write_vec_f32(&mut payload, &self.copy_gate_w);
            payload.extend_from_slice(&self.copy_gate_b.to_le_bytes());
        }

        let crc = crc32_ieee(&payload);
        let mut out = Vec::with_capacity(64 + payload.len());
        out.extend_from_slice(&GLM2_MAGIC);
        out.extend_from_slice(&GLM2_VERSION.to_le_bytes());
        out.extend_from_slice(&self.config.feature_flags_glm2(mode).to_le_bytes());
        out.push(self.config.direction as u8);
        out.extend_from_slice(&[0u8; 3]); // padding
        out.extend_from_slice(&(self.config.vocab_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.embed_rank as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.d_model as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.enc_phys_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.enc_loops as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.dec_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.n_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.d_ff as u32).to_le_bytes());
        out.extend_from_slice(&(self.config.max_seq_len as u32).to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        while out.len() < 64 {
            out.push(0);
        }
        out.extend_from_slice(&payload);
        out
    }

    /// Total heap bytes occupied by this FP32 `GlossaWeights` instance.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = vec_f32_bytes(&self.embed_low)
            + vec_f32_bytes(&self.embed_proj)
            + vec_f32_bytes(&self.out_bias)
            + vec_f32_bytes(&self.enc_step_emb)
            + vec_f32_bytes(&self.enc_step_scale)
            + vec_f32_bytes(&self.enc_final_norm)
            + vec_f32_bytes(&self.dec_final_norm)
            + vec_f32_bytes(&self.copy_gate_w);
        for l in &self.enc_layers {
            total += vec_f32_bytes(&l.norm1_w)
                + vec_f32_bytes(&l.qkv_w)
                + vec_f32_bytes(&l.out_w)
                + vec_f32_bytes(&l.norm2_w)
                + vec_f32_bytes(&l.ffn_gate_w)
                + vec_f32_bytes(&l.ffn_up_w)
                + vec_f32_bytes(&l.ffn_down_w);
        }
        for l in &self.dec_layers {
            total += vec_f32_bytes(&l.norm1_w)
                + vec_f32_bytes(&l.ssru_wf)
                + vec_f32_bytes(&l.ssru_bf)
                + vec_f32_bytes(&l.ssru_wc)
                + vec_f32_bytes(&l.norm2_w)
                + vec_f32_bytes(&l.cross_q_w)
                + vec_f32_bytes(&l.cross_k_w)
                + vec_f32_bytes(&l.cross_v_w)
                + vec_f32_bytes(&l.cross_o_w)
                + vec_f32_bytes(&l.norm3_w)
                + vec_f32_bytes(&l.ffn_gate_w)
                + vec_f32_bytes(&l.ffn_up_w)
                + vec_f32_bytes(&l.ffn_down_w);
        }
        total
    }

    /// Loads and validates a `.glm` v1 or v2 binary buffer, dequantizing quantized matrices into `f32`.
    pub fn from_glm_bytes(bytes: &[u8]) -> Result<Self, WeightsError> {
        let (config, fmt, payload) = parse_glm_header(bytes)?;
        let vocab_size = config.vocab_size;
        let embed_rank = config.embed_rank;
        let d_model = config.d_model;
        let enc_phys_layers = config.enc_phys_layers;
        let enc_loops = config.enc_loops;
        let dec_layers = config.dec_layers;
        let d_ff = config.d_ff;
        let has_copy_gate = config.has_copy_gate;

        let mut cur = 0usize;
        let embed_low = read_matrix_fmt(payload, &mut cur, vocab_size, embed_rank, fmt)?;
        let embed_proj = read_matrix_fmt(payload, &mut cur, d_model, embed_rank, fmt)?;
        let out_bias = read_vec_f32(payload, &mut cur, vocab_size)?;
        let enc_step_emb = read_vec_f32(payload, &mut cur, enc_loops * d_model)?;
        let enc_step_scale = read_vec_f32(payload, &mut cur, enc_loops * d_model)?;

        let mut enc_vec = Vec::with_capacity(enc_phys_layers);
        for _ in 0..enc_phys_layers {
            enc_vec.push(EncoderLayerWeights {
                norm1_w: read_vec_f32(payload, &mut cur, d_model)?,
                qkv_w: read_matrix_fmt(payload, &mut cur, 3 * d_model, d_model, fmt)?,
                out_w: read_matrix_fmt(payload, &mut cur, d_model, d_model, fmt)?,
                norm2_w: read_vec_f32(payload, &mut cur, d_model)?,
                ffn_gate_w: read_matrix_fmt(payload, &mut cur, d_ff, d_model, fmt)?,
                ffn_up_w: read_matrix_fmt(payload, &mut cur, d_ff, d_model, fmt)?,
                ffn_down_w: read_matrix_fmt(payload, &mut cur, d_model, d_ff, fmt)?,
            });
        }
        let enc_final_norm = read_vec_f32(payload, &mut cur, d_model)?;

        let mut dec_vec = Vec::with_capacity(dec_layers);
        for _ in 0..dec_layers {
            dec_vec.push(DecoderLayerWeights {
                norm1_w: read_vec_f32(payload, &mut cur, d_model)?,
                ssru_wf: read_matrix_fmt(payload, &mut cur, d_model, d_model, fmt)?,
                ssru_bf: read_vec_f32(payload, &mut cur, d_model)?,
                ssru_wc: read_matrix_fmt(payload, &mut cur, d_model, d_model, fmt)?,
                norm2_w: read_vec_f32(payload, &mut cur, d_model)?,
                cross_q_w: read_matrix_fmt(payload, &mut cur, d_model, d_model, fmt)?,
                cross_k_w: read_matrix_fmt(payload, &mut cur, d_model, d_model, fmt)?,
                cross_v_w: read_matrix_fmt(payload, &mut cur, d_model, d_model, fmt)?,
                cross_o_w: read_matrix_fmt(payload, &mut cur, d_model, d_model, fmt)?,
                norm3_w: read_vec_f32(payload, &mut cur, d_model)?,
                ffn_gate_w: read_matrix_fmt(payload, &mut cur, d_ff, d_model, fmt)?,
                ffn_up_w: read_matrix_fmt(payload, &mut cur, d_ff, d_model, fmt)?,
                ffn_down_w: read_matrix_fmt(payload, &mut cur, d_model, d_ff, fmt)?,
            });
        }
        let dec_final_norm = read_vec_f32(payload, &mut cur, d_model)?;

        let (copy_gate_w, copy_gate_b) = if has_copy_gate {
            let w = read_vec_f32(payload, &mut cur, 3 * d_model)?;
            let b_slice = payload.get(cur..cur + 4).ok_or(WeightsError::Truncated)?;
            cur += 4;
            let b = f32::from_le_bytes([b_slice[0], b_slice[1], b_slice[2], b_slice[3]]);
            (w, b)
        } else {
            (Vec::new(), 0.0)
        };

        if matches!(fmt, GlmFormat::V2) && cur != payload.len() {
            return Err(WeightsError::ShapeMismatch(alloc::format!(
                "glm2 trailing payload bytes: read {cur}, len {}",
                payload.len()
            )));
        }

        Ok(Self {
            config,
            embed_low,
            embed_proj,
            out_bias,
            enc_step_emb,
            enc_step_scale,
            enc_layers: enc_vec,
            enc_final_norm,
            dec_layers: dec_vec,
            dec_final_norm,
            copy_gate_w,
            copy_gate_b,
        })
    }
}

#[derive(Clone, Copy)]
enum GlmFormat {
    V1 { quant_i8: bool },
    V2,
}

fn parse_glm_header(bytes: &[u8]) -> Result<(ModelConfig, GlmFormat, &[u8]), WeightsError> {
    if bytes.len() < 64 {
        return Err(WeightsError::Truncated);
    }
    let magic = &bytes[0..4];
    let version = read_u32(bytes, 4)?;
    let fmt = if magic == GLM_MAGIC {
        if version != GLM_VERSION {
            return Err(WeightsError::UnsupportedVersion(version));
        }
        let flags = read_u32(bytes, 8)?;
        GlmFormat::V1 {
            quant_i8: (flags & FLAG_MATRIX_I8) != 0,
        }
    } else if magic == GLM2_MAGIC {
        if version != GLM2_VERSION {
            return Err(WeightsError::UnsupportedVersion(version));
        }
        GlmFormat::V2
    } else {
        return Err(WeightsError::BadMagic);
    };

    let flags = read_u32(bytes, 8)?;
    let direction =
        Direction::from_u8(bytes[12]).ok_or(WeightsError::InvalidHeader("unknown direction"))?;
    let vocab_size = read_u32(bytes, 16)? as usize;
    let embed_rank = read_u32(bytes, 20)? as usize;
    let d_model = read_u32(bytes, 24)? as usize;
    let enc_phys_layers = read_u32(bytes, 28)? as usize;
    let enc_loops = read_u32(bytes, 32)? as usize;
    let dec_layers = read_u32(bytes, 36)? as usize;
    let n_heads = read_u32(bytes, 40)? as usize;
    let d_ff = read_u32(bytes, 44)? as usize;
    let max_seq_len = read_u32(bytes, 48)? as usize;
    let expected_crc = read_u32(bytes, 52)?;

    if n_heads == 0
        || d_model == 0
        || !d_model.is_multiple_of(n_heads)
        || embed_rank == 0
        || vocab_size == 0
        || d_ff == 0
        || enc_loops == 0
        || max_seq_len == 0
    {
        return Err(WeightsError::InvalidHeader("invalid model dimensions"));
    }

    let payload = &bytes[64..];
    if crc32_ieee(payload) != expected_crc {
        return Err(WeightsError::ChecksumMismatch);
    }

    let has_copy_gate = (flags & FLAG_HAS_COPY_GATE) != 0;
    let use_ssru_decoder = (flags & FLAG_SSRU_DEC) != 0;

    let config = ModelConfig {
        direction,
        vocab_size,
        embed_rank,
        d_model,
        enc_phys_layers,
        enc_loops,
        dec_layers,
        n_heads,
        d_ff,
        max_seq_len,
        has_copy_gate,
        use_ssru_decoder,
    };

    Ok((config, fmt, payload))
}

const fn vec_f32_bytes(v: &[f32]) -> usize {
    core::mem::size_of_val(v)
}

/// Quantizes one row symmetrically into `i8` with scale `max(|row|) / 127.0` (matches training QAT).
#[must_use]
pub fn quantize_row_i8(row: &[f32]) -> (f32, Vec<i8>) {
    let mut max_abs = 0.0f32;
    for &v in row {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs > 1e-12 {
        max_abs / 127.0
    } else {
        1.0
    };
    let inv = 1.0 / scale;
    let q = row
        .iter()
        .map(|&v| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8)
        .collect();
    (scale, q)
}

/// Quantizes one row (`row.len() % 64 == 0`) into zero-shuffle split-half Q4_G64 nibbles
/// (`data_out` appended with `cols / 2` bytes) and `f16` group scales (`scales_out` appended
/// with `cols / 64` `u16` values).
pub fn quantize_row_q4_g64_into(row: &[f32], data_out: &mut Vec<u8>, scales_out: &mut Vec<u16>) {
    let groups = row.len() / Q4_GROUP_SIZE;
    for g in 0..groups {
        let grp = &row[g * Q4_GROUP_SIZE..(g + 1) * Q4_GROUP_SIZE];
        let mut max_abs = 0.0f32;
        for &v in grp {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale_f32 = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
        let scale_f16 = f32_to_f16(scale_f32);
        scales_out.push(scale_f16);
        let eff_scale = f16_to_f32(scale_f16);
        let inv = if eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };

        let mut u = [8u8; Q4_GROUP_SIZE];
        if inv > 0.0 {
            for (dst, &v) in u.iter_mut().zip(grp.iter()) {
                let q = (v * inv).round_ties_even().clamp(-7.0, 7.0) as i8;
                *dst = (q + 8) as u8;
            }
        }
        // Split-half nibble packing:
        // bytes 0..16:  lo = u[0..16],  hi = u[16..32]
        // bytes 16..32: lo = u[32..48], hi = u[48..64]
        for k in 0..16 {
            data_out.push((u[k] & 0x0F) | ((u[k + 16] & 0x0F) << 4));
        }
        for k in 0..16 {
            data_out.push((u[32 + k] & 0x0F) | ((u[48 + k] & 0x0F) << 4));
        }
    }
}

fn write_vec_f32(out: &mut Vec<u8>, data: &[f32]) {
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_matrix(out: &mut Vec<u8>, data: &[f32], rows: usize, cols: usize, quant_i8: bool) {
    if !quant_i8 {
        write_vec_f32(out, data);
        return;
    }
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let (scale, q) = quantize_row_i8(row);
        out.extend_from_slice(&scale.to_le_bytes());
        for qv in q {
            out.push(qv as u8);
        }
    }
}

fn write_matrix_v2(out: &mut Vec<u8>, data: &[f32], rows: usize, cols: usize, want_q4: bool) {
    if want_q4 && cols > 0 && cols.is_multiple_of(Q4_GROUP_SIZE) {
        out.push(MAT_TAG_Q4_G64);
        let groups = cols / Q4_GROUP_SIZE;
        let mut q_data = Vec::with_capacity(rows * (cols / 2));
        let mut scales_f16 = Vec::with_capacity(rows * groups);
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            quantize_row_q4_g64_into(row, &mut q_data, &mut scales_f16);
        }
        for &s in &scales_f16 {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&q_data);
    } else {
        out.push(MAT_TAG_I8);
        write_matrix(out, data, rows, cols, true);
    }
}

fn read_vec_f32(buf: &[u8], cur: &mut usize, len: usize) -> Result<Vec<f32>, WeightsError> {
    let nbytes = len.checked_mul(4).ok_or(WeightsError::Truncated)?;
    let slice = buf
        .get(*cur..*cur + nbytes)
        .ok_or(WeightsError::Truncated)?;
    *cur += nbytes;
    let (chunks, _) = slice.as_chunks::<4>();
    let mut out = Vec::with_capacity(len);
    out.extend(chunks.iter().map(|&c| f32::from_le_bytes(c)));
    Ok(out)
}

fn read_weight_matrix_fmt(
    buf: &[u8],
    cur: &mut usize,
    rows: usize,
    cols: usize,
    fmt: GlmFormat,
) -> Result<WeightMatrix, WeightsError> {
    match fmt {
        GlmFormat::V1 { quant_i8 } => read_weight_matrix(buf, cur, rows, cols, quant_i8),
        GlmFormat::V2 => {
            let &tag = buf.get(*cur).ok_or(WeightsError::Truncated)?;
            *cur += 1;
            match tag {
                MAT_TAG_F32 => read_weight_matrix(buf, cur, rows, cols, false),
                MAT_TAG_I8 => read_weight_matrix(buf, cur, rows, cols, true),
                MAT_TAG_Q4_G64 => read_weight_matrix_q4(buf, cur, rows, cols),
                _ => Err(WeightsError::InvalidHeader("unknown matrix encoding tag")),
            }
        }
    }
}

fn read_weight_matrix_q4(
    buf: &[u8],
    cur: &mut usize,
    rows: usize,
    cols: usize,
) -> Result<WeightMatrix, WeightsError> {
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP_SIZE) {
        return Err(WeightsError::ShapeMismatch(alloc::format!(
            "Q4_G64 requires cols % {Q4_GROUP_SIZE} == 0, got {cols}"
        )));
    }
    let groups = cols / Q4_GROUP_SIZE;
    let num_scales = rows.checked_mul(groups).ok_or(WeightsError::Truncated)?;
    let scales_bytes = num_scales.checked_mul(2).ok_or(WeightsError::Truncated)?;
    let data_bytes = rows.checked_mul(cols / 2).ok_or(WeightsError::Truncated)?;

    let s_slice = buf
        .get(*cur..*cur + scales_bytes)
        .ok_or(WeightsError::Truncated)?;
    *cur += scales_bytes;
    let (s_chunks, _) = s_slice.as_chunks::<2>();
    let mut scales = Vec::with_capacity(num_scales);
    scales.extend(s_chunks.iter().map(|&c| f16_to_f32(u16::from_le_bytes(c))));

    let d_slice = buf
        .get(*cur..*cur + data_bytes)
        .ok_or(WeightsError::Truncated)?;
    *cur += data_bytes;
    let data = d_slice.to_vec();

    Ok(WeightMatrix::Q4G64 {
        data,
        scales,
        rows,
        cols,
    })
}

fn read_matrix_fmt(
    buf: &[u8],
    cur: &mut usize,
    rows: usize,
    cols: usize,
    fmt: GlmFormat,
) -> Result<Vec<f32>, WeightsError> {
    match fmt {
        GlmFormat::V1 { quant_i8 } => read_matrix(buf, cur, rows, cols, quant_i8),
        GlmFormat::V2 => {
            let &tag = buf.get(*cur).ok_or(WeightsError::Truncated)?;
            *cur += 1;
            match tag {
                MAT_TAG_F32 => read_matrix(buf, cur, rows, cols, false),
                MAT_TAG_I8 => read_matrix(buf, cur, rows, cols, true),
                MAT_TAG_Q4_G64 => {
                    let wm = read_weight_matrix_q4(buf, cur, rows, cols)?;
                    let WeightMatrix::Q4G64 { data, scales, .. } = wm else {
                        return Err(WeightsError::InvalidHeader("expected Q4G64 matrix"));
                    };
                    let mut out = alloc::vec![0.0f32; rows * cols];
                    let row_bytes = cols / 2;
                    let groups = cols / Q4_GROUP_SIZE;
                    for r in 0..rows {
                        crate::simd::dequant_row_q4_g64(
                            &data[r * row_bytes..(r + 1) * row_bytes],
                            &scales[r * groups..(r + 1) * groups],
                            cols,
                            &mut out[r * cols..(r + 1) * cols],
                        );
                    }
                    Ok(out)
                }
                _ => Err(WeightsError::InvalidHeader("unknown matrix encoding tag")),
            }
        }
    }
}

fn read_weight_matrix(
    buf: &[u8],
    cur: &mut usize,
    rows: usize,
    cols: usize,
    quant_i8: bool,
) -> Result<WeightMatrix, WeightsError> {
    if !quant_i8 {
        let data = read_vec_f32(buf, cur, rows * cols)?;
        return Ok(WeightMatrix::F32 { data, rows, cols });
    }
    let row_stride = 4 + cols;
    let total_bytes = rows
        .checked_mul(row_stride)
        .ok_or(WeightsError::Truncated)?;
    let slice = buf
        .get(*cur..*cur + total_bytes)
        .ok_or(WeightsError::Truncated)?;
    *cur += total_bytes;

    let mut data = alloc::vec![0i8; rows * cols];
    let mut scales = Vec::with_capacity(rows);
    for (r, dst_row) in data.chunks_exact_mut(cols).enumerate() {
        let base = r * row_stride;
        let s_bytes = &slice[base..base + 4];
        scales.push(f32::from_le_bytes([
            s_bytes[0], s_bytes[1], s_bytes[2], s_bytes[3],
        ]));
        let q_slice = &slice[base + 4..base + row_stride];
        for (d, &b) in dst_row.iter_mut().zip(q_slice.iter()) {
            *d = b as i8;
        }
    }
    Ok(WeightMatrix::I8 {
        data,
        scales,
        rows,
        cols,
    })
}

fn read_matrix(
    buf: &[u8],
    cur: &mut usize,
    rows: usize,
    cols: usize,
    quant_i8: bool,
) -> Result<Vec<f32>, WeightsError> {
    if !quant_i8 {
        return read_vec_f32(buf, cur, rows * cols);
    }
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        let s_slice = buf.get(*cur..*cur + 4).ok_or(WeightsError::Truncated)?;
        *cur += 4;
        let scale = f32::from_le_bytes([s_slice[0], s_slice[1], s_slice[2], s_slice[3]]);
        let q_slice = buf.get(*cur..*cur + cols).ok_or(WeightsError::Truncated)?;
        *cur += cols;
        for &b in q_slice {
            out.push(f32::from(b as i8) * scale);
        }
    }
    Ok(out)
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, WeightsError> {
    let s = bytes.get(off..off + 4).ok_or(WeightsError::Truncated)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Pure-Rust IEEE CRC32 using compile-time slicing-by-4 tables (4 KB ROM, ~8x faster than nibble).
const CRC32_TABLES: [[u32; 256]; 4] = {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1usize;
    while s < 4 {
        let mut j = 0usize;
        while j < 256 {
            let prev = t[s - 1][j];
            t[s][j] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            j += 1;
        }
        s += 1;
    }
    t
};

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    let (chunks, rem) = data.as_chunks::<4>();
    for &c in chunks {
        let w = u32::from_le_bytes(c) ^ crc;
        crc = CRC32_TABLES[3][(w & 0xff) as usize]
            ^ CRC32_TABLES[2][((w >> 8) & 0xff) as usize]
            ^ CRC32_TABLES[1][((w >> 16) & 0xff) as usize]
            ^ CRC32_TABLES[0][(w >> 24) as usize];
    }
    for &b in rem {
        crc = (crc >> 8) ^ CRC32_TABLES[0][((crc ^ u32::from(b)) & 0xff) as usize];
    }
    !crc
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_budgets_match_8m_spec() {
        let full = ModelConfig::from_preset(AblationPreset::GlossaFull, Direction::En2Zh);
        let params = full.exact_param_count();
        assert!(
            (8_000_000..=11_500_000).contains(&params),
            "GlossaFull params={params}"
        );

        let base = ModelConfig::from_preset(AblationPreset::BaselinePure, Direction::En2Zh);
        let base_params = base.exact_param_count();
        assert!(
            (7_500_000..=10_500_000).contains(&base_params),
            "BaselinePure params={base_params}"
        );
    }

    #[test]
    fn glm_fp32_and_i8_roundtrip() -> Result<(), WeightsError> {
        let cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        let w = GlossaWeights::deterministic_init(cfg, 42);

        let raw_f32 = w.to_glm_bytes(false);
        let w_f32 = GlossaWeights::from_glm_bytes(&raw_f32)?;
        assert_eq!(w_f32.embed_low, w.embed_low);
        assert_eq!(w_f32.copy_gate_b, w.copy_gate_b);

        let raw_i8 = w.to_glm_bytes(true);
        assert!(
            raw_i8.len() < raw_f32.len() / 3,
            "expected ~3.5-4x compression"
        );
        let w_i8 = GlossaWeights::from_glm_bytes(&raw_i8)?;
        for (a, b) in w.embed_low.iter().zip(w_i8.embed_low.iter()) {
            assert!((a - b).abs() < 1e-3, "quant diff too large: {a} vs {b}");
        }

        // PackedGlossaWeights true-INT8 residency check (zero 4x FP32 mirror).
        let packed_f32 = PackedGlossaWeights::from_glm_bytes(&raw_f32)?;
        let packed_i8 = PackedGlossaWeights::from_glm_bytes(&raw_i8)?;
        assert!(!packed_f32.is_quantized_i8());
        assert!(packed_i8.is_quantized_i8());
        assert!(
            packed_i8.memory_bytes() * 3 < packed_f32.memory_bytes(),
            "expected >3x RAM reduction: i8={} vs f32={}",
            packed_i8.memory_bytes(),
            packed_f32.memory_bytes()
        );
        Ok(())
    }

    #[test]
    fn glossa_v4_preset_and_glm_roundtrip() -> Result<(), WeightsError> {
        let cfg = ModelConfig::from_preset(AblationPreset::GlossaV4, Direction::En2Zh);
        assert_eq!(cfg.vocab_size, 32_768);
        assert_eq!(cfg.embed_rank, 256);
        assert_eq!(cfg.d_model, 512);
        assert_eq!(cfg.enc_phys_layers, 6);
        assert_eq!(cfg.enc_loops, 1);
        assert_eq!(cfg.dec_layers, 2);
        assert_eq!(cfg.n_heads, 8);
        assert_eq!(cfg.d_ff, 2048);
        assert_eq!(cfg.max_seq_len, 256);
        assert!(cfg.has_copy_gate);
        assert!(cfg.use_ssru_decoder);
        assert_eq!(cfg.exact_param_count(), 43_169_281);

        // Verify full FP32 + INT8 .glm header/payload roundtrip on a proportional GlossaV4-shape
        // config with smaller vocab_size to keep debug unit tests fast, plus header/shape check
        // on full GlossaV4 config.
        let mut small_v4 = cfg;
        small_v4.vocab_size = 512;
        small_v4.d_model = 64;
        small_v4.embed_rank = 32;
        small_v4.d_ff = 256;
        let w = GlossaWeights::deterministic_init(small_v4, 404);
        let raw_f32 = w.to_glm_bytes(false);
        let raw_i8 = w.to_glm_bytes(true);
        let loaded_f32 = GlossaWeights::from_glm_bytes(&raw_f32)?;
        let loaded_i8 = PackedGlossaWeights::from_glm_bytes(&raw_i8)?;
        assert_eq!(loaded_f32.config, small_v4);
        assert_eq!(loaded_i8.config, small_v4);
        assert!(loaded_i8.is_quantized_i8());
        assert_eq!(loaded_f32.embed_low, w.embed_low);
        Ok(())
    }

    #[test]
    fn glossa_v5_deep_preset_and_param_count() {
        let cfg = ModelConfig::from_preset(AblationPreset::GlossaV5Deep, Direction::En2Zh);
        assert_eq!(cfg.vocab_size, 32_768);
        assert_eq!(cfg.embed_rank, 256);
        assert_eq!(cfg.d_model, 512);
        assert_eq!(cfg.enc_phys_layers, 6);
        assert_eq!(cfg.enc_loops, 1);
        assert_eq!(cfg.dec_layers, 4);
        assert_eq!(cfg.n_heads, 8);
        assert_eq!(cfg.d_ff, 2048);
        assert_eq!(cfg.max_seq_len, 320);
        assert!(cfg.has_copy_gate);
        assert!(cfg.use_ssru_decoder);
        assert_eq!(cfg.exact_param_count(), 52_610_561);
    }

    #[test]
    fn glm2_q4_mixed_and_all2d_roundtrip() -> Result<(), WeightsError> {
        let cfg = ModelConfig {
            direction: Direction::En2Zh,
            vocab_size: 256,
            embed_rank: 64,
            d_model: 128,
            enc_phys_layers: 2,
            enc_loops: 1,
            dec_layers: 2,
            n_heads: 4,
            d_ff: 256,
            max_seq_len: 128,
            has_copy_gate: true,
            use_ssru_decoder: true,
        };
        let w = GlossaWeights::deterministic_init(cfg, 2026);
        let raw_i8 = w.to_glm_bytes(true);
        let raw_mixed = w.to_glm2_q4_bytes(Q4QuantMode::MixedFfnEmbed);
        let raw_all2d = w.to_glm2_q4_bytes(Q4QuantMode::All2D);

        assert_eq!(&raw_mixed[0..4], &GLM2_MAGIC);
        assert_eq!(&raw_all2d[0..4], &GLM2_MAGIC);
        assert_eq!(
            u32::from_le_bytes([raw_mixed[4], raw_mixed[5], raw_mixed[6], raw_mixed[7]]),
            GLM2_VERSION
        );
        let mixed_flags =
            u32::from_le_bytes([raw_mixed[8], raw_mixed[9], raw_mixed[10], raw_mixed[11]]);
        let all2d_flags =
            u32::from_le_bytes([raw_all2d[8], raw_all2d[9], raw_all2d[10], raw_all2d[11]]);
        assert_ne!(mixed_flags & FLAG_MATRIX_Q4_G64, 0);
        assert_ne!(mixed_flags & FLAG_MIXED_Q4_INT8, 0);
        assert_ne!(all2d_flags & FLAG_MATRIX_Q4_G64, 0);
        assert_eq!(all2d_flags & FLAG_MIXED_Q4_INT8, 0);

        // Size monotonicity: All2D < MixedFfnEmbed < GLM1 I8.
        assert!(
            raw_all2d.len() < raw_mixed.len() && raw_mixed.len() < raw_i8.len(),
            "expected all2d({}) < mixed({}) < i8({})",
            raw_all2d.len(),
            raw_mixed.len(),
            raw_i8.len()
        );

        // Verify PackedGlossaWeights matrix types for MixedFfnEmbed.
        let p_mixed = PackedGlossaWeights::from_glm_bytes(&raw_mixed)?;
        assert_eq!(p_mixed.config, cfg);
        assert!(p_mixed.is_quantized_q4());
        assert!(p_mixed.has_quantized_matrices());
        assert!(p_mixed.embed_low.is_q4());
        assert!(p_mixed.embed_proj.is_i8());
        assert!(p_mixed.embed_proj_t.is_i8());
        for l in &p_mixed.enc_layers {
            assert!(l.qkv_w.is_i8());
            assert!(l.out_w.is_i8());
            assert!(l.ffn_gate_w.is_q4());
            assert!(l.ffn_up_w.is_q4());
            assert!(l.ffn_down_w.is_q4());
        }
        for l in &p_mixed.dec_layers {
            assert!(l.ssru_wf.is_i8());
            assert!(l.ssru_wc.is_i8());
            assert!(l.cross_q_w.is_i8());
            assert!(l.cross_k_w.is_i8());
            assert!(l.cross_v_w.is_i8());
            assert!(l.cross_o_w.is_i8());
            assert!(l.ffn_gate_w.is_q4());
            assert!(l.ffn_up_w.is_q4());
            assert!(l.ffn_down_w.is_q4());
        }

        // Verify PackedGlossaWeights matrix types for All2D.
        let p_all = PackedGlossaWeights::from_glm_bytes(&raw_all2d)?;
        assert!(p_all.embed_low.is_q4());
        assert!(p_all.embed_proj.is_i8());
        for l in &p_all.enc_layers {
            assert!(l.qkv_w.is_q4());
            assert!(l.out_w.is_q4());
            assert!(l.ffn_gate_w.is_q4());
        }
        for l in &p_all.dec_layers {
            assert!(l.ssru_wf.is_q4());
            assert!(l.cross_q_w.is_q4());
            assert!(l.ffn_down_w.is_q4());
        }
        assert!(p_all.memory_bytes() < p_mixed.memory_bytes());

        // Verify GlossaWeights::from_glm_bytes dequantizes GLM2 accurately.
        let w_mixed = GlossaWeights::from_glm_bytes(&raw_mixed)?;
        let w_all = GlossaWeights::from_glm_bytes(&raw_all2d)?;
        assert_eq!(w_mixed.copy_gate_b, w.copy_gate_b);
        assert_eq!(w_all.copy_gate_w, w.copy_gate_w);
        for (a, b) in w.embed_low.iter().zip(w_mixed.embed_low.iter()) {
            assert!(
                (a - b).abs() < 0.015,
                "embed_low q4 diff too large: {a} vs {b}"
            );
        }
        for (a, b) in w.enc_layers[0]
            .qkv_w
            .iter()
            .zip(w_all.enc_layers[0].qkv_w.iter())
        {
            assert!((a - b).abs() < 0.015, "qkv_w q4 diff too large: {a} vs {b}");
        }

        // CRC32 corruption & truncation detection.
        let mut corrupted = raw_mixed.clone();
        if let Some(last) = corrupted.last_mut() {
            *last ^= 0x5A;
        }
        assert_eq!(
            PackedGlossaWeights::from_glm_bytes(&corrupted).err(),
            Some(WeightsError::ChecksumMismatch)
        );
        assert_eq!(
            PackedGlossaWeights::from_glm_bytes(&raw_mixed[..40]).err(),
            Some(WeightsError::Truncated)
        );

        // Non-64-aligned cols fallback (TinySmoke has embed_rank = 32 -> transparent I8).
        let tiny_cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        let tiny_w = GlossaWeights::deterministic_init(tiny_cfg, 99);
        let tiny_glm2 = tiny_w.to_glm2_q4_bytes(Q4QuantMode::All2D);
        let tiny_packed = PackedGlossaWeights::from_glm_bytes(&tiny_glm2)?;
        assert!(
            tiny_packed.embed_low.is_i8(),
            "r=32 must transparently fall back to I8"
        );
        assert!(
            tiny_packed.enc_layers[0].ffn_gate_w.is_q4(),
            "d=64 must use Q4G64"
        );
        assert!(
            tiny_packed.enc_layers[0].ffn_down_w.is_q4(),
            "ff=128 must use Q4G64"
        );
        Ok(())
    }
}
