//! Binary checkpoint inspector for all Tensa-Zoo model formats and manifest verifier for
//! `mlpupil/tensa-zoo-models` `manifest.json`.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use tensa_zoo_rt::BinaryReader;

use crate::error::PackError;
use crate::json::{JsonValue, parse_json};
use crate::sha256::{sha256_hex, sha256_reader_hex};

/// Parsed header summary for a Tensa-Zoo binary checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointInfo {
    /// Four-byte format magic or container tag (e.g. `"TLLM"`, `"ESRG"`, `"GZIP"`).
    pub format: String,
    /// Tensa-Zoo model identifier (e.g. `"tinystories"`, `"realesrgan"`, `"tinyasr"`).
    pub model: String,
    /// Binary format version (`0` for formats that encode version inside the magic, e.g. `TZF8`).
    pub version: u32,
    /// Human-readable weight precision label (e.g. `"Q4Group64"`, `"Int8Group"`).
    pub precision: String,
    /// Total size of the inspected byte buffer.
    pub byte_len: usize,
    /// Lowercase hexadecimal SHA-256 digest of the inspected bytes.
    pub sha256: String,
    /// Format-specific header metadata fields ordered by key.
    pub fields: BTreeMap<String, String>,
}

/// Verification outcome for a single file listed in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestFileStatus {
    /// File exists and matches both exact byte size and SHA-256 digest.
    Ok,
    /// File was not found under the target directory.
    Missing,
    /// File exists but has a different byte length than declared in the manifest.
    SizeMismatch {
        /// Expected byte length from `manifest.json`.
        expected: u64,
        /// Actual byte length on disk.
        actual: u64,
    },
    /// File matches byte length but has a different SHA-256 digest.
    HashMismatch {
        /// Expected lowercase hex SHA-256 digest.
        expected: String,
        /// Actual lowercase hex SHA-256 digest.
        actual: String,
    },
}

/// Per-file report entry returned by [`verify_manifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestFileReport {
    /// Relative checkpoint filename in `manifest.json`.
    pub filename: String,
    /// Optional model ID from `manifest.json` (`modelId`).
    pub model_id: Option<String>,
    /// Optional format tag from `manifest.json` (`format`).
    pub format: Option<String>,
    /// Expected byte count declared in `manifest.json`.
    pub expected_bytes: u64,
    /// Expected lowercase SHA-256 digest declared in `manifest.json`.
    pub expected_sha256: String,
    /// Verification result for this file.
    pub status: ManifestFileStatus,
}

/// Aggregated result of [`verify_manifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestReport {
    /// Manifest schema version.
    pub version: u64,
    /// HuggingFace / release repository name if present.
    pub repo: Option<String>,
    /// Per-file verification entries ordered by filename.
    pub entries: Vec<ManifestFileReport>,
    /// Number of verified files that passed size and SHA-256 checks.
    pub ok_count: usize,
    /// Number of manifest files missing from disk.
    pub missing_count: usize,
    /// Number of manifest files that failed size or SHA-256 checks.
    pub mismatch_count: usize,
}

impl ManifestReport {
    /// Returns `true` if every manifest entry exists and matches size and SHA-256.
    #[must_use]
    pub const fn is_all_ok(&self) -> bool {
        self.missing_count == 0 && self.mismatch_count == 0
    }
}

/// Inspects a Tensa-Zoo binary checkpoint buffer by its magic header across all supported
/// model formats (plus RFC 1952 gzipped `.tzf.gz` archives).
pub fn inspect_bytes(bytes: &[u8]) -> Result<CheckpointInfo, PackError> {
    if bytes.len() < 4 {
        return Err(PackError::Format(
            "checkpoint shorter than 4-byte magic header".into(),
        ));
    }

    let sha256 = sha256_hex(bytes);
    if bytes[0] == 0x1f && bytes[1] == 0x8b {
        return inspect_gzip(bytes, sha256);
    }

    let mut r = BinaryReader::new(bytes);
    let magic = r.take(4)?;
    let mut fields = BTreeMap::new();

    match magic {
        b"CTTS" => {
            let version = r.u32()?;
            let flags = r.u32()?;
            let mat_i8 = (flags & 1) != 0;
            let small_f16 = (flags & 2) != 0;
            let creak_32 = (flags & 4) != 0;
            let noise_i8 = (flags & 8) != 0;
            let lf0_mean = r.f32()?;
            let lf0_std = r.f32()?;
            fields.insert("flags".into(), format!("0x{flags:02x}"));
            fields.insert("matrix_i8".into(), mat_i8.to_string());
            fields.insert("small_f16".into(), small_f16.to_string());
            fields.insert(
                "creak_frames".into(),
                if creak_32 { "32" } else { "64" }.into(),
            );
            fields.insert("noise_i8".into(), noise_i8.to_string());
            fields.insert("lf0_mean".into(), format!("{lf0_mean:.4}"));
            fields.insert("lf0_std".into(), format!("{lf0_std:.4}"));
            let precision = match (mat_i8, small_f16) {
                (true, true) => "INT8+FP16",
                (true, false) => "INT8",
                (false, true) => "FP32+FP16",
                (false, false) => "FP32",
            };
            Ok(CheckpointInfo {
                format: "CTTS".into(),
                model: "chotu-tts".into(),
                version,
                precision: precision.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"TZF3" | b"TZF4" | b"TZF6" | b"TZF7" | b"TZF8" | b"TZF\0" => {
            let fmt_str = match magic {
                b"TZF\0" => "TZF0".to_owned(),
                _ => core::str::from_utf8(magic).unwrap_or("TZF").to_owned(),
            };
            let version = match magic[3] {
                b'0'..=b'9' => u32::from(magic[3] - b'0'),
                _ => 0,
            };
            let n_cfg = r.u32()? as usize;
            let mut cfg = BTreeMap::new();
            for _ in 0..n_cfg {
                let k = r.string_u16()?;
                let v = r.i32()?;
                cfg.insert(k, v);
            }
            let n_text = r.u32()? as usize;
            let mut text = BTreeMap::new();
            for _ in 0..n_text {
                let k = r.string_u16()?;
                let v = r.string_u16()?;
                text.insert(k, v);
            }
            let n_tensors = r.u32()?;
            fields.insert("n_cfg".into(), n_cfg.to_string());
            fields.insert("n_text".into(), n_text.to_string());
            fields.insert("n_tensors".into(), n_tensors.to_string());
            if let Some(arch) = text.get("arch") {
                fields.insert("arch".into(), arch.clone());
            }
            for key in [
                "n_stacks",
                "encoder_dim.0",
                "n_langs",
                "chunk",
                "left_context",
            ] {
                if let Some(val) = cfg.get(key) {
                    fields.insert(key.into(), val.to_string());
                }
            }
            if let Some(lang0) = text.get("lang.0") {
                fields.insert("lang.0".into(), lang0.clone());
            }
            Ok(CheckpointInfo {
                format: fmt_str,
                model: "tinyasr".into(),
                version,
                precision: "TZF-Mixed".into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"SVAD" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                0 => "FP32",
                1 => "FP16",
                2 => "INT8",
                other => {
                    return Err(PackError::Format(format!(
                        "svad: unknown precision {other}"
                    )));
                }
            };
            let sr = r.u32()?;
            let chunk = r.u16()?;
            let ctx = r.u16()?;
            fields.insert("sample_rate".into(), sr.to_string());
            fields.insert("chunk_samples".into(), chunk.to_string());
            fields.insert("context_samples".into(), ctx.to_string());
            Ok(CheckpointInfo {
                format: "SVAD".into(),
                model: "silero-vad".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"GTCR" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                0 => "FP32",
                1 => "FP16",
                other => {
                    return Err(PackError::Format(format!(
                        "gtcr: unknown precision {other}"
                    )));
                }
            };
            let sr = r.u32()?;
            let n_fft = r.u16()?;
            let hop = r.u16()?;
            fields.insert("sample_rate".into(), sr.to_string());
            fields.insert("n_fft".into(), n_fft.to_string());
            fields.insert("hop".into(), hop.to_string());
            Ok(CheckpointInfo {
                format: "GTCR".into(),
                model: "gtcrn".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"STRN" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "strn: unknown precision {other}"
                    )));
                }
            };
            let n_mels = r.u16()?;
            let max_frames = r.u16()?;
            let hidden = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let intermediate = r.u16()?;
            let pool_hidden = r.u16()?;
            let cls_hidden = r.u16()?;
            fields.insert("n_mels".into(), n_mels.to_string());
            fields.insert("max_frames".into(), max_frames.to_string());
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("intermediate".into(), intermediate.to_string());
            fields.insert("pool_hidden".into(), pool_hidden.to_string());
            fields.insert("cls_hidden".into(), cls_hidden.to_string());
            Ok(CheckpointInfo {
                format: "STRN".into(),
                model: "smart-turn".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"CAMP" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                0 => "FP32",
                1 => "PerChannelI8",
                other => {
                    return Err(PackError::Format(format!(
                        "camp: unknown precision {other}"
                    )));
                }
            };
            let feat_dim = r.u16()?;
            let emb_dim = r.u16()?;
            let m_channels = r.u16()?;
            let init_channels = r.u16()?;
            let growth_rate = r.u16()?;
            let bn_channels = r.u16()?;
            let seg_len = r.u16()?;
            let bl = r.take(3)?;
            let bk = r.take(3)?;
            let bd = r.take(3)?;
            let flags = r.u8()?;
            fields.insert("feat_dim".into(), feat_dim.to_string());
            fields.insert("emb_dim".into(), emb_dim.to_string());
            fields.insert("m_channels".into(), m_channels.to_string());
            fields.insert("init_channels".into(), init_channels.to_string());
            fields.insert("growth_rate".into(), growth_rate.to_string());
            fields.insert("bn_channels".into(), bn_channels.to_string());
            fields.insert("seg_len".into(), seg_len.to_string());
            fields.insert(
                "block_layers".into(),
                format!("[{}, {}, {}]", bl[0], bl[1], bl[2]),
            );
            fields.insert(
                "block_kernels".into(),
                format!("[{}, {}, {}]", bk[0], bk[1], bk[2]),
            );
            fields.insert(
                "block_dilations".into(),
                format!("[{}, {}, {}]", bd[0], bd[1], bd[2]),
            );
            fields.insert("flags".into(), format!("0x{flags:02x}"));
            Ok(CheckpointInfo {
                format: "CAMP".into(),
                model: "campplus".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"CED1" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "ced1: unknown precision {other}"
                    )));
                }
            };
            let n_mels = r.u16()?;
            let patch_size = r.u16()?;
            let patch_stride = r.u16()?;
            let embed_dim = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let mlp_dim = r.u16()?;
            let num_classes = r.u16()?;
            let max_frames = r.u16()?;
            let max_time_patches = r.u16()?;
            let freq_patches = r.u16()?;
            let q4_group_size = r.u16()?;
            fields.insert("n_mels".into(), n_mels.to_string());
            fields.insert("patch_size".into(), patch_size.to_string());
            fields.insert("patch_stride".into(), patch_stride.to_string());
            fields.insert("embed_dim".into(), embed_dim.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("mlp_dim".into(), mlp_dim.to_string());
            fields.insert("num_classes".into(), num_classes.to_string());
            fields.insert("max_frames".into(), max_frames.to_string());
            fields.insert("max_time_patches".into(), max_time_patches.to_string());
            fields.insert("freq_patches".into(), freq_patches.to_string());
            fields.insert("q4_group_size".into(), q4_group_size.to_string());
            Ok(CheckpointInfo {
                format: "CED1".into(),
                model: "ced-tiny".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"SNAC" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                0 => "FP32",
                1 => "MixedI8F16",
                other => {
                    return Err(PackError::Format(format!(
                        "snac: unknown precision {other}"
                    )));
                }
            };
            let sample_rate = r.u32()?;
            let encoder_dim = r.u16()?;
            let decoder_dim = r.u16()?;
            let codebook_size = r.u16()?;
            let codebook_dim = r.u16()?;
            let er = r.take(4)?;
            let dr = r.take(4)?;
            let vs = r.take(3)?;
            let flags = r.u8()?;
            fields.insert("sample_rate".into(), sample_rate.to_string());
            fields.insert("encoder_dim".into(), encoder_dim.to_string());
            fields.insert("decoder_dim".into(), decoder_dim.to_string());
            fields.insert("codebook_size".into(), codebook_size.to_string());
            fields.insert("codebook_dim".into(), codebook_dim.to_string());
            fields.insert(
                "encoder_rates".into(),
                format!("[{}, {}, {}, {}]", er[0], er[1], er[2], er[3]),
            );
            fields.insert(
                "decoder_rates".into(),
                format!("[{}, {}, {}, {}]", dr[0], dr[1], dr[2], dr[3]),
            );
            fields.insert(
                "vq_strides".into(),
                format!("[{}, {}, {}]", vs[0], vs[1], vs[2]),
            );
            fields.insert("flags".into(), format!("0x{flags:02x}"));
            Ok(CheckpointInfo {
                format: "SNAC".into(),
                model: "snac".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"BGE1" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "bge1: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let hidden = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let intermediate = r.u16()?;
            let _reserved = r.u16()?;
            let vocab_byte_len = r.u32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("intermediate".into(), intermediate.to_string());
            fields.insert("vocab_bytes".into(), vocab_byte_len.to_string());
            Ok(CheckpointInfo {
                format: "BGE1".into(),
                model: "bge-zh".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"PII1" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "pii1: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let hidden = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let intermediate = r.u16()?;
            let num_labels = r.u16()?;
            let flags = r.u16()?;
            let _reserved = r.u16()?;
            let ln_eps = r.f32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("intermediate".into(), intermediate.to_string());
            fields.insert("num_labels".into(), num_labels.to_string());
            fields.insert("flags".into(), format!("0x{flags:04x}"));
            fields.insert("ln_eps".into(), format!("{ln_eps:e}"));
            Ok(CheckpointInfo {
                format: "PII1".into(),
                model: "openmed-pii".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"RRK1" | b"RRNK" => {
            let fmt_str = core::str::from_utf8(magic).unwrap_or("RRK1").to_owned();
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "rrk1: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let hidden = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let intermediate = r.u16()?;
            let _reserved = r.u16()?;
            let vocab_byte_len = r.u32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("intermediate".into(), intermediate.to_string());
            fields.insert("vocab_bytes".into(), vocab_byte_len.to_string());
            Ok(CheckpointInfo {
                format: fmt_str,
                model: "minilm-reranker".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"ETIN" | b"ETTN" => {
            let fmt_str = core::str::from_utf8(magic).unwrap_or("ETIN").to_owned();
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                4 => "Q4Hybrid",
                other => {
                    return Err(PackError::Format(format!(
                        "etin: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let hidden_size = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let intermediate_size = r.u16()?;
            let global_attn_every_n = r.u16()?;
            let local_attention = r.u16()?;
            let cls_id = r.u32()?;
            let sep_id = r.u32()?;
            let mask_id = r.u32()?;
            let pad_id = r.u32()?;
            let global_rope_theta = r.f32()?;
            let local_rope_theta = r.f32()?;
            let norm_eps = r.f32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("hidden_size".into(), hidden_size.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("intermediate_size".into(), intermediate_size.to_string());
            fields.insert(
                "global_attn_every_n".into(),
                global_attn_every_n.to_string(),
            );
            fields.insert("local_attention".into(), local_attention.to_string());
            fields.insert(
                "special_tokens".into(),
                format!("cls={cls_id} sep={sep_id} mask={mask_id} pad={pad_id}"),
            );
            fields.insert(
                "rope_theta".into(),
                format!("global={global_rope_theta} local={local_rope_theta}"),
            );
            fields.insert("norm_eps".into(), format!("{norm_eps:e}"));
            Ok(CheckpointInfo {
                format: fmt_str,
                model: "ettin".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"TLLM" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "tllm: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let hidden = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let intermediate = r.u16()?;
            let window_size = r.u16()?;
            let eos_token_id = r.u32()?;
            let ln_eps = r.f32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("intermediate".into(), intermediate.to_string());
            fields.insert("window_size".into(), window_size.to_string());
            fields.insert("eos_token_id".into(), eos_token_id.to_string());
            fields.insert("ln_eps".into(), format!("{ln_eps:e}"));
            Ok(CheckpointInfo {
                format: "TLLM".into(),
                model: "tinystories".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"SLLM" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "sllm: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let hidden = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let num_kv_heads = r.u16()?;
            let intermediate = r.u16()?;
            let bos_token_id = r.u32()?;
            let eos_token_id = r.u32()?;
            let eot_token_id = r.u32()?;
            let rope_theta = r.f32()?;
            let rms_norm_eps = r.f32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("num_kv_heads".into(), num_kv_heads.to_string());
            fields.insert("intermediate".into(), intermediate.to_string());
            fields.insert(
                "special_tokens".into(),
                format!("bos={bos_token_id} eos={eos_token_id} eot={eot_token_id}"),
            );
            fields.insert("rope_theta".into(), format!("{rope_theta}"));
            fields.insert("rms_norm_eps".into(), format!("{rms_norm_eps:e}"));
            Ok(CheckpointInfo {
                format: "SLLM".into(),
                model: "smollm2".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"SVLM" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "svlm: unknown precision {other}"
                    )));
                }
            };
            let image_size = r.u16()?;
            let patch_size = r.u16()?;
            let vision_hidden = r.u16()?;
            let vision_layers = r.u16()?;
            let vision_heads = r.u16()?;
            let vision_inter = r.u16()?;
            let scale_factor = r.u16()?;
            let vision_ln_eps = r.f32()?;
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let text_hidden = r.u16()?;
            let text_layers = r.u16()?;
            let text_heads = r.u16()?;
            let text_kv_heads = r.u16()?;
            let text_inter = r.u16()?;
            let bos_token_id = r.u32()?;
            let eos_token_id = r.u32()?;
            let eot_token_id = r.u32()?;
            let im_end_token_id = r.u32()?;
            let image_token_id = r.u32()?;
            let fake_image_token_id = r.u32()?;
            let global_img_token_id = r.u32()?;
            let rope_theta = r.f32()?;
            let rms_norm_eps = r.f32()?;
            fields.insert("image_size".into(), image_size.to_string());
            fields.insert("patch_size".into(), patch_size.to_string());
            fields.insert(
                "vision".into(),
                format!("d={vision_hidden} L={vision_layers} H={vision_heads} mlp={vision_inter} sf={scale_factor} eps={vision_ln_eps:e}"),
            );
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert(
                "text".into(),
                format!("d={text_hidden} L={text_layers} H={text_heads}/{text_kv_heads} mlp={text_inter}"),
            );
            fields.insert(
                "special_tokens".into(),
                format!(
                    "bos={bos_token_id} eos={eos_token_id} eot={eot_token_id} im_end={im_end_token_id} img={image_token_id} fake={fake_image_token_id} global={global_img_token_id}"
                ),
            );
            fields.insert("rope_theta".into(), format!("{rope_theta}"));
            fields.insert("rms_norm_eps".into(), format!("{rms_norm_eps:e}"));
            Ok(CheckpointInfo {
                format: "SVLM".into(),
                model: "smolvlm".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"MSHN" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                3 => "Q4Group64+FP16Conv",
                4 => "Q4Group32+FP16Conv",
                other => {
                    return Err(PackError::Format(format!(
                        "mshn: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let hidden = r.u16()?;
            let enc_layers = r.u16()?;
            let dec_layers = r.u16()?;
            let num_heads = r.u16()?;
            let intermediate = r.u16()?;
            let rotary_dim = r.u16()?;
            let q4_group_size = r.u16()?;
            let bos_token_id = r.u32()?;
            let eos_token_id = r.u32()?;
            let pad_token_id = r.u32()?;
            let rope_theta = r.f32()?;
            let norm_eps = r.f32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("enc_layers".into(), enc_layers.to_string());
            fields.insert("dec_layers".into(), dec_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("intermediate".into(), intermediate.to_string());
            fields.insert("rotary_dim".into(), rotary_dim.to_string());
            fields.insert("q4_group_size".into(), q4_group_size.to_string());
            fields.insert(
                "special_tokens".into(),
                format!("bos={bos_token_id} eos={eos_token_id} pad={pad_token_id}"),
            );
            fields.insert("rope_theta".into(), format!("{rope_theta}"));
            fields.insert("norm_eps".into(), format!("{norm_eps:e}"));
            Ok(CheckpointInfo {
                format: "MSHN".into(),
                model: "moonshine-tiny".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"OMT1" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "omt1: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let max_pos = r.u16()?;
            let d_model = r.u16()?;
            let enc_layers = r.u16()?;
            let dec_layers = r.u16()?;
            let num_heads = r.u16()?;
            let ffn_dim = r.u16()?;
            let eos_token_id = r.u32()?;
            let unk_token_id = r.u32()?;
            let pad_token_id = r.u32()?;
            let dec_start_id = r.u32()?;
            let flags = r.u16()?;
            let _reserved = r.u16()?;
            let ln_eps = r.f32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("max_pos".into(), max_pos.to_string());
            fields.insert("d_model".into(), d_model.to_string());
            fields.insert("enc_layers".into(), enc_layers.to_string());
            fields.insert("dec_layers".into(), dec_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("ffn_dim".into(), ffn_dim.to_string());
            fields.insert(
                "special_tokens".into(),
                format!("eos={eos_token_id} unk={unk_token_id} pad={pad_token_id} dec_start={dec_start_id}"),
            );
            fields.insert("flags".into(), format!("0x{flags:04x}"));
            fields.insert("ln_eps".into(), format!("{ln_eps:e}"));
            Ok(CheckpointInfo {
                format: "OMT1".into(),
                model: "opus-mt".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"CBLT" => {
            let version = u32::from(r.u16()?);
            let quant_flags = r.u16()?;
            let prec = if (quant_flags & 2) != 0 {
                "Q4Group64 (out_head=Q4)"
            } else {
                "Q4Group64"
            };
            let d_model = r.u16()?;
            let d_ff = r.u16()?;
            let d_kv = r.u16()?;
            let num_heads = r.u16()?;
            let num_enc_layers = r.u16()?;
            let num_dec_layers = r.u16()?;
            let patch_size = r.u16()?;
            let patch_stride = r.u16()?;
            let context_length = r.u16()?;
            let prediction_length = r.u16()?;
            let num_quantiles = r.u16()?;
            let rel_num_buckets = r.u16()?;
            let rel_max_distance = r.u16()?;
            let model_flags = r.u16()?;
            let ln_eps = r.f32()?;
            fields.insert("d_model".into(), d_model.to_string());
            fields.insert("d_ff".into(), d_ff.to_string());
            fields.insert("d_kv".into(), d_kv.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("num_enc_layers".into(), num_enc_layers.to_string());
            fields.insert("num_dec_layers".into(), num_dec_layers.to_string());
            fields.insert("patch_size".into(), patch_size.to_string());
            fields.insert("patch_stride".into(), patch_stride.to_string());
            fields.insert("context_length".into(), context_length.to_string());
            fields.insert("prediction_length".into(), prediction_length.to_string());
            fields.insert("num_quantiles".into(), num_quantiles.to_string());
            fields.insert("rel_num_buckets".into(), rel_num_buckets.to_string());
            fields.insert("rel_max_distance".into(), rel_max_distance.to_string());
            fields.insert("model_flags".into(), format!("0x{model_flags:04x}"));
            fields.insert("ln_eps".into(), format!("{ln_eps:e}"));
            Ok(CheckpointInfo {
                format: "CBLT".into(),
                model: "chronos-bolt".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"OWW1" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                0 => "FP32",
                1 => "FP16",
                2 => "INT8",
                other => {
                    return Err(PackError::Format(format!(
                        "openwakeword: unknown precision {other}"
                    )));
                }
            };
            let sample_rate = r.u32()?;
            let num_heads = r.u16()?;
            let flags = r.u16()?;
            fields.insert("sample_rate".into(), sample_rate.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("flags".into(), format!("0x{flags:04x}"));
            Ok(CheckpointInfo {
                format: "OWW1".into(),
                model: "openwakeword".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"MNET" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                1 => "FP16",
                2 => "INT8",
                other => {
                    return Err(PackError::Format(format!(
                        "mnet: unknown precision {other}"
                    )));
                }
            };
            fields.insert("architecture".into(), "MODNet (MobileNetV2)".into());
            Ok(CheckpointInfo {
                format: "MNET".into(),
                model: "modnet".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"YLOX" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                1 => "FP16",
                2 => "INT8",
                other => {
                    return Err(PackError::Format(format!(
                        "ylox: unknown precision {other}"
                    )));
                }
            };
            fields.insert(
                "architecture".into(),
                "YOLOX-Nano (CSPDarknet+PAFPN)".into(),
            );
            Ok(CheckpointInfo {
                format: "YLOX".into(),
                model: "yolox-nano".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"YNET" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                1 => "FP16",
                2 => "FP32",
                other => {
                    return Err(PackError::Format(format!(
                        "ynet: unknown precision {other}"
                    )));
                }
            };
            fields.insert("architecture".into(), "YuNet-2023mar".into());
            Ok(CheckpointInfo {
                format: "YNET".into(),
                model: "yunet".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"RPOS" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                1 => "FP16",
                2 => "INT8",
                3 => "HybridInt8",
                other => {
                    return Err(PackError::Format(format!(
                        "rpos: unknown precision {other}"
                    )));
                }
            };
            let input_width = r.u16()?;
            let input_height = r.u16()?;
            let num_keypoints = r.u16()?;
            let split_x10 = r.u16()?;
            let gau_hidden = r.u16()?;
            let gau_s = r.u16()?;
            let gau_exp = r.u16()?;
            let flags = r.u16()?;
            fields.insert("input_size".into(), format!("{input_width}x{input_height}"));
            fields.insert("num_keypoints".into(), num_keypoints.to_string());
            fields.insert(
                "simcc_split_ratio".into(),
                format!("{:.1}", f32::from(split_x10) / 10.0),
            );
            fields.insert("gau_hidden".into(), gau_hidden.to_string());
            fields.insert("gau_s".into(), gau_s.to_string());
            fields.insert("gau_exp".into(), gau_exp.to_string());
            fields.insert("flags".into(), format!("0x{flags:04x}"));
            Ok(CheckpointInfo {
                format: "RPOS".into(),
                model: "rtmpose".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"DPT2" | b"DPT1" => {
            let fmt_str = core::str::from_utf8(magic).unwrap_or("DPT2").to_owned();
            let version = u32::from(r.u16()?);
            let vit_prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group64",
                other => {
                    return Err(PackError::Format(format!(
                        "dpt: unknown ViT precision {other}"
                    )));
                }
            };
            let conv_prec = match r.u16()? {
                1 => "FP16",
                2 => "INT8",
                other => {
                    return Err(PackError::Format(format!(
                        "dpt: unknown conv precision {other}"
                    )));
                }
            };
            let hidden = r.u16()?;
            let num_layers = r.u16()?;
            let num_heads = r.u16()?;
            let mlp_dim = r.u16()?;
            let patch_size = r.u16()?;
            let pos_grid = r.u16()?;
            let fusion_hidden = r.u16()?;
            let head_hidden = r.u16()?;
            let _reserved = r.u16()?;
            fields.insert("hidden".into(), hidden.to_string());
            fields.insert("num_layers".into(), num_layers.to_string());
            fields.insert("num_heads".into(), num_heads.to_string());
            fields.insert("mlp_dim".into(), mlp_dim.to_string());
            fields.insert("patch_size".into(), patch_size.to_string());
            fields.insert("pos_grid".into(), pos_grid.to_string());
            fields.insert("fusion_hidden".into(), fusion_hidden.to_string());
            fields.insert("head_hidden".into(), head_hidden.to_string());
            Ok(CheckpointInfo {
                format: fmt_str,
                model: "depth-anything".into(),
                version,
                precision: format!("ViT={vit_prec} Conv={conv_prec}"),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"TCLP" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                3 => "Q4Group64",
                4 => "Q4Hybrid",
                other => {
                    return Err(PackError::Format(format!(
                        "tclp: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let context_len = r.u16()?;
            let image_size = r.u16()?;
            let patch_size = r.u16()?;
            let vision_hidden = r.u16()?;
            let vision_layers = r.u16()?;
            let vision_heads = r.u16()?;
            let vision_inter = r.u16()?;
            let text_hidden = r.u16()?;
            let text_layers = r.u16()?;
            let text_heads = r.u16()?;
            let text_inter = r.u16()?;
            let projection_dim = r.u16()?;
            let activation = match r.u16()? {
                0 => "gelu",
                1 => "quick_gelu",
                other => {
                    return Err(PackError::Format(format!(
                        "tclp: unknown activation {other}"
                    )));
                }
            };
            let logit_scale = r.f32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("context_len".into(), context_len.to_string());
            fields.insert("image_size".into(), image_size.to_string());
            fields.insert("patch_size".into(), patch_size.to_string());
            fields.insert(
                "vision".into(),
                format!("d={vision_hidden} L={vision_layers} H={vision_heads} mlp={vision_inter}"),
            );
            fields.insert(
                "text".into(),
                format!("d={text_hidden} L={text_layers} H={text_heads} mlp={text_inter}"),
            );
            fields.insert("projection_dim".into(), projection_dim.to_string());
            fields.insert("activation".into(), activation.into());
            fields.insert("logit_scale".into(), format!("{logit_scale:.4}"));
            Ok(CheckpointInfo {
                format: "TCLP".into(),
                model: "tinyclip".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"MSAM" => {
            let version = u32::from(r.u16()?);
            let lin_prec = match r.u16()? {
                2 => "INT8",
                3 => "Q4Group",
                other => {
                    return Err(PackError::Format(format!(
                        "msam: unknown linear precision {other}"
                    )));
                }
            };
            let conv_prec = match r.u16()? {
                1 => "FP16",
                2 => "INT8",
                other => {
                    return Err(PackError::Format(format!(
                        "msam: unknown conv precision {other}"
                    )));
                }
            };
            let input_size = r.u16()?;
            let q4_group_size = r.u16()?;
            let prompt_dim = r.u16()?;
            let num_multimask = r.u16()?;
            let embed_dims = [r.u16()?, r.u16()?, r.u16()?, r.u16()?];
            let depths = [r.u16()?, r.u16()?, r.u16()?, r.u16()?];
            let num_heads = [r.u16()?, r.u16()?, r.u16()?, r.u16()?];
            let window_sizes = [r.u16()?, r.u16()?, r.u16()?, r.u16()?];
            fields.insert("input_size".into(), input_size.to_string());
            fields.insert("q4_group_size".into(), q4_group_size.to_string());
            fields.insert("prompt_dim".into(), prompt_dim.to_string());
            fields.insert("num_multimask".into(), num_multimask.to_string());
            fields.insert("embed_dims".into(), format!("{embed_dims:?}"));
            fields.insert("depths".into(), format!("{depths:?}"));
            fields.insert("num_heads".into(), format!("{num_heads:?}"));
            fields.insert("window_sizes".into(), format!("{window_sizes:?}"));
            Ok(CheckpointInfo {
                format: "MSAM".into(),
                model: "mobilesam".into(),
                version,
                precision: format!("Linear={lin_prec} Conv={conv_prec}"),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"ESRG" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                1 => "FP16",
                2 => "Int8PerChannel",
                3 => "Int8Group",
                other => {
                    return Err(PackError::Format(format!(
                        "esrg: unknown precision {other}"
                    )));
                }
            };
            let upscale = r.u16()?;
            let num_feat = r.u16()?;
            let num_conv = r.u16()?;
            let group_size = r.u16()?;
            fields.insert("upscale".into(), upscale.to_string());
            fields.insert("num_feat".into(), num_feat.to_string());
            fields.insert("num_conv".into(), num_conv.to_string());
            fields.insert("group_size".into(), group_size.to_string());
            Ok(CheckpointInfo {
                format: "ESRG".into(),
                model: "realesrgan".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"POCR" => {
            let version = u32::from(r.u16()?);
            let prec = match r.u16()? {
                1 => "FP16",
                2 => "INT8",
                other => {
                    return Err(PackError::Format(format!(
                        "pocr: unknown precision {other}"
                    )));
                }
            };
            let vocab_size = r.u32()?;
            let flags = r.u32()?;
            let dict_byte_len = r.u32()?;
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("flags".into(), format!("0x{flags:08x}"));
            fields.insert("dict_bytes".into(), dict_byte_len.to_string());
            Ok(CheckpointInfo {
                format: "POCR".into(),
                model: "pp-ocrv5".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"GLM1" | b"GLM2" => {
            let fmt_str = core::str::from_utf8(magic).unwrap_or("GLM2").to_owned();
            let version = r.u32()?;
            let flags = r.u32()?;
            let dir_byte = r.u8()?;
            let _pad = r.take(3)?;
            let direction = match dir_byte {
                0 => "en2zh",
                1 => "zh2en",
                other => {
                    return Err(PackError::Format(format!("glm: unknown direction {other}")));
                }
            };
            let vocab_size = r.u32()?;
            let embed_rank = r.u32()?;
            let d_model = r.u32()?;
            let enc_phys_layers = r.u32()?;
            let enc_loops = r.u32()?;
            let dec_layers = r.u32()?;
            let n_heads = r.u32()?;
            let d_ff = r.u32()?;
            let max_seq_len = r.u32()?;
            let crc32 = r.u32()?;
            let prec = if (flags & (1 << 4)) != 0 && (flags & (1 << 5)) != 0 {
                "MixedQ4G64+INT8"
            } else if (flags & (1 << 4)) != 0 {
                "Q4G64"
            } else if (flags & (1 << 0)) != 0 {
                "INT8"
            } else {
                "FP32"
            };
            fields.insert("direction".into(), direction.into());
            fields.insert("flags".into(), format!("0x{flags:08x}"));
            fields.insert("vocab_size".into(), vocab_size.to_string());
            fields.insert("embed_rank".into(), embed_rank.to_string());
            fields.insert("d_model".into(), d_model.to_string());
            fields.insert("enc_phys_layers".into(), enc_phys_layers.to_string());
            fields.insert("enc_loops".into(), enc_loops.to_string());
            fields.insert("dec_layers".into(), dec_layers.to_string());
            fields.insert("n_heads".into(), n_heads.to_string());
            fields.insert("d_ff".into(), d_ff.to_string());
            fields.insert("max_seq_len".into(), max_seq_len.to_string());
            fields.insert("crc32".into(), format!("0x{crc32:08x}"));
            Ok(CheckpointInfo {
                format: fmt_str,
                model: "glossa".into(),
                version,
                precision: prec.into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        b"GLX1" => {
            let version = r.u32()?;
            let num_entries = r.u32()?;
            let src_vocab_count = r.u32()?;
            let core_vocab_len = r.u32()?;
            let shortlist_targets_len = r.u32()?;
            fields.insert("num_entries".into(), num_entries.to_string());
            fields.insert("src_vocab_count".into(), src_vocab_count.to_string());
            fields.insert("core_vocab_len".into(), core_vocab_len.to_string());
            fields.insert(
                "shortlist_targets_len".into(),
                shortlist_targets_len.to_string(),
            );
            Ok(CheckpointInfo {
                format: "GLX1".into(),
                model: "glossa-lexicon".into(),
                version,
                precision: "Lexicon".into(),
                byte_len: bytes.len(),
                sha256,
                fields,
            })
        }
        other => Err(PackError::Format(format!(
            "unrecognized checkpoint magic bytes: {:02x} {:02x} {:02x} {:02x}",
            other[0], other[1], other[2], other[3]
        ))),
    }
}

fn inspect_gzip(bytes: &[u8], sha256: String) -> Result<CheckpointInfo, PackError> {
    if bytes.len() < 18 {
        return Err(PackError::Format(
            "gzip stream shorter than minimum 18-byte RFC 1952 envelope".into(),
        ));
    }
    let method = bytes[2];
    let flg = bytes[3];
    let mtime = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let mut pos = 10usize;

    // FEXTRA
    if (flg & 0x04) != 0 {
        let xlen_bytes = bytes
            .get(pos..pos + 2)
            .ok_or_else(|| PackError::Format("gzip: truncated FEXTRA length".into()))?;
        let xlen = usize::from(u16::from_le_bytes([xlen_bytes[0], xlen_bytes[1]]));
        pos = pos
            .checked_add(2 + xlen)
            .ok_or_else(|| PackError::Format("gzip: FEXTRA overflow".into()))?;
    }

    // FNAME (null-terminated original filename)
    let mut original_name = None;
    if (flg & 0x08) != 0 {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != 0 {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(PackError::Format("gzip: unterminated FNAME field".into()));
        }
        if let Ok(name) = core::str::from_utf8(&bytes[start..pos]) {
            original_name = Some(name.to_owned());
        }
        pos += 1;
    }

    // FCOMMENT
    if (flg & 0x10) != 0 {
        while pos < bytes.len() && bytes[pos] != 0 {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(PackError::Format(
                "gzip: unterminated FCOMMENT field".into(),
            ));
        }
        pos += 1;
    }

    // FHCRC
    if (flg & 0x02) != 0 {
        pos = pos
            .checked_add(2)
            .ok_or_else(|| PackError::Format("gzip: FHCRC overflow".into()))?;
    }
    if pos > bytes.len().saturating_sub(8) {
        return Err(PackError::Format("gzip: truncated header/trailer".into()));
    }

    let n = bytes.len();
    let isize_mod32 = u32::from_le_bytes([bytes[n - 4], bytes[n - 3], bytes[n - 2], bytes[n - 1]]);

    let mut fields = BTreeMap::new();
    fields.insert(
        "compression".into(),
        if method == 8 {
            "deflate".into()
        } else {
            format!("method-{method}")
        },
    );
    fields.insert("mtime".into(), mtime.to_string());
    fields.insert("uncompressed_isize".into(), isize_mod32.to_string());
    let model = if let Some(ref name) = original_name {
        fields.insert("original_filename".into(), name.clone());
        if name.ends_with(".tzf") {
            "tinyasr".to_owned()
        } else {
            "gzip-archive".to_owned()
        }
    } else {
        "tinyasr".to_owned()
    };

    Ok(CheckpointInfo {
        format: "GZIP".into(),
        model,
        version: 1,
        precision: "Compressed".into(),
        byte_len: bytes.len(),
        sha256,
        fields,
    })
}

/// Single file descriptor parsed from a `mlpupil/tensa-zoo-models` `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEntry {
    /// Relative checkpoint filename in `manifest.json`.
    pub filename: String,
    /// Optional model ID from `manifest.json` (`modelId`).
    pub model_id: Option<String>,
    /// Optional format tag from `manifest.json` (`format`).
    pub format: Option<String>,
    /// Expected byte count declared in `manifest.json`.
    pub expected_bytes: u64,
    /// Expected lowercase SHA-256 digest declared in `manifest.json`.
    pub expected_sha256: String,
}

/// Parsed `mlpupil/tensa-zoo-models` `manifest.json` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedManifest {
    /// Manifest schema version.
    pub version: u64,
    /// HuggingFace / release repository name if present.
    pub repo: Option<String>,
    /// Manifest file entries ordered by filename.
    pub entries: Vec<ManifestEntry>,
}

/// Parses a `mlpupil/tensa-zoo-models` `manifest.json` buffer into structured entries.
pub fn parse_manifest(manifest_bytes: &[u8]) -> Result<ParsedManifest, PackError> {
    let text = core::str::from_utf8(manifest_bytes)
        .map_err(|_| PackError::Manifest("manifest.json is not valid UTF-8".into()))?;
    let root = parse_json(text)?;
    let obj = root
        .as_object()
        .ok_or_else(|| PackError::Manifest("manifest.json root must be a JSON object".into()))?;

    let version = obj.get("version").and_then(JsonValue::as_u64).unwrap_or(1);
    let repo = obj
        .get("repo")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);

    let files_obj = obj
        .get("files")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| PackError::Manifest("manifest.json missing 'files' object".into()))?;

    let mut entries = Vec::with_capacity(files_obj.len());
    for (filename, entry_val) in files_obj {
        let entry = entry_val.as_object().ok_or_else(|| {
            PackError::Manifest(format!("manifest entry '{filename}' must be a JSON object"))
        })?;
        let expected_bytes = entry
            .get("bytes")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| {
                PackError::Manifest(format!(
                    "manifest entry '{filename}' missing integer 'bytes'"
                ))
            })?;
        let expected_sha256 = entry
            .get("sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                PackError::Manifest(format!(
                    "manifest entry '{filename}' missing string 'sha256'"
                ))
            })?
            .to_ascii_lowercase();
        let model_id = entry
            .get("modelId")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        let format = entry
            .get("format")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);

        entries.push(ManifestEntry {
            filename: filename.clone(),
            model_id,
            format,
            expected_bytes,
            expected_sha256,
        });
    }

    Ok(ParsedManifest {
        version,
        repo,
        entries,
    })
}

/// Verifies every file listed in a `mlpupil/tensa-zoo-models` `manifest.json` against local files
/// inside `models_dir`, checking both exact byte length and FIPS 180-4 SHA-256 digest.
pub fn verify_manifest(
    manifest_bytes: &[u8],
    models_dir: &Path,
) -> Result<ManifestReport, PackError> {
    let parsed = parse_manifest(manifest_bytes)?;
    let mut entries = Vec::with_capacity(parsed.entries.len());
    let mut ok_count = 0usize;
    let mut missing_count = 0usize;
    let mut mismatch_count = 0usize;

    for item in parsed.entries {
        let path = models_dir.join(&item.filename);
        let status = if !path.exists() {
            missing_count += 1;
            ManifestFileStatus::Missing
        } else {
            let mut f = File::open(&path)?;
            let (actual_bytes, actual_sha256) = sha256_reader_hex(&mut f)?;
            if actual_bytes != item.expected_bytes {
                mismatch_count += 1;
                ManifestFileStatus::SizeMismatch {
                    expected: item.expected_bytes,
                    actual: actual_bytes,
                }
            } else if actual_sha256 != item.expected_sha256 {
                mismatch_count += 1;
                ManifestFileStatus::HashMismatch {
                    expected: item.expected_sha256.clone(),
                    actual: actual_sha256,
                }
            } else {
                ok_count += 1;
                ManifestFileStatus::Ok
            }
        };

        entries.push(ManifestFileReport {
            filename: item.filename,
            model_id: item.model_id,
            format: item.format,
            expected_bytes: item.expected_bytes,
            expected_sha256: item.expected_sha256,
            status,
        });
    }

    Ok(ManifestReport {
        version: parsed.version,
        repo: parsed.repo,
        entries,
        ok_count,
        missing_count,
        mismatch_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspects_synthetic_headers_for_major_formats() -> Result<(), PackError> {
        // ESRG header
        let mut esrg = Vec::new();
        esrg.extend_from_slice(b"ESRG");
        for v in [1u16, 3, 4, 64, 32, 36] {
            esrg.extend_from_slice(&v.to_le_bytes());
        }
        let info = inspect_bytes(&esrg)?;
        assert_eq!(info.format, "ESRG");
        assert_eq!(info.model, "realesrgan");
        assert_eq!(info.precision, "Int8Group");
        assert_eq!(
            info.fields.get("group_size").map(String::as_str),
            Some("36")
        );

        // TLLM header
        let mut tllm = Vec::new();
        tllm.extend_from_slice(b"TLLM");
        tllm.extend_from_slice(&1u16.to_le_bytes());
        tllm.extend_from_slice(&3u16.to_le_bytes());
        tllm.extend_from_slice(&50257u32.to_le_bytes());
        for v in [2048u16, 768, 4, 16, 3072, 256] {
            tllm.extend_from_slice(&v.to_le_bytes());
        }
        tllm.extend_from_slice(&50256u32.to_le_bytes());
        tllm.extend_from_slice(&1e-5f32.to_le_bytes());
        let info = inspect_bytes(&tllm)?;
        assert_eq!(info.format, "TLLM");
        assert_eq!(info.model, "tinystories");
        assert_eq!(info.fields.get("hidden").map(String::as_str), Some("768"));

        // SLLM header
        let mut sllm = Vec::new();
        sllm.extend_from_slice(b"SLLM");
        sllm.extend_from_slice(&1u16.to_le_bytes());
        sllm.extend_from_slice(&3u16.to_le_bytes());
        sllm.extend_from_slice(&49152u32.to_le_bytes());
        for v in [8192u16, 576, 30, 9, 3, 1536] {
            sllm.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1u32, 2, 0] {
            sllm.extend_from_slice(&v.to_le_bytes());
        }
        sllm.extend_from_slice(&100_000.0f32.to_le_bytes());
        sllm.extend_from_slice(&1e-5f32.to_le_bytes());
        let info = inspect_bytes(&sllm)?;
        assert_eq!(info.format, "SLLM");
        assert_eq!(info.model, "smollm2");
        assert_eq!(
            info.fields.get("num_kv_heads").map(String::as_str),
            Some("3")
        );

        // SVLM header
        let mut svlm = Vec::new();
        svlm.extend_from_slice(b"SVLM");
        svlm.extend_from_slice(&1u16.to_le_bytes());
        svlm.extend_from_slice(&3u16.to_le_bytes());
        for v in [512u16, 16, 768, 12, 12, 3072, 4] {
            svlm.extend_from_slice(&v.to_le_bytes());
        }
        svlm.extend_from_slice(&1e-6f32.to_le_bytes());
        svlm.extend_from_slice(&49280u32.to_le_bytes());
        for v in [8192u16, 576, 30, 9, 3, 1536] {
            svlm.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1u32, 49279, 0, 2, 49190, 49189, 49152] {
            svlm.extend_from_slice(&v.to_le_bytes());
        }
        svlm.extend_from_slice(&100_000.0f32.to_le_bytes());
        svlm.extend_from_slice(&1e-5f32.to_le_bytes());
        let info = inspect_bytes(&svlm)?;
        assert_eq!(info.format, "SVLM");
        assert_eq!(info.model, "smolvlm");
        assert_eq!(info.precision, "Q4Group64");
        assert_eq!(
            info.fields.get("image_size").map(String::as_str),
            Some("512")
        );
        assert_eq!(
            info.fields.get("vocab_size").map(String::as_str),
            Some("49280")
        );

        // OMT1 header
        let mut omt1 = Vec::new();
        omt1.extend_from_slice(b"OMT1");
        omt1.extend_from_slice(&1u16.to_le_bytes());
        omt1.extend_from_slice(&3u16.to_le_bytes());
        omt1.extend_from_slice(&65001u32.to_le_bytes());
        for v in [512u16, 512, 6, 6, 8, 2048] {
            omt1.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0u32, 1, 65000, 65000] {
            omt1.extend_from_slice(&v.to_le_bytes());
        }
        omt1.extend_from_slice(&3u16.to_le_bytes());
        omt1.extend_from_slice(&0u16.to_le_bytes());
        omt1.extend_from_slice(&1e-5f32.to_le_bytes());
        let info = inspect_bytes(&omt1)?;
        assert_eq!(info.format, "OMT1");
        assert_eq!(info.model, "opus-mt");
        assert_eq!(info.fields.get("d_model").map(String::as_str), Some("512"));

        // MSHN header
        let mut mshn = Vec::new();
        mshn.extend_from_slice(b"MSHN");
        mshn.extend_from_slice(&1u16.to_le_bytes());
        mshn.extend_from_slice(&4u16.to_le_bytes());
        mshn.extend_from_slice(&32768u32.to_le_bytes());
        for v in [194u16, 288, 6, 6, 8, 1152, 32, 32] {
            mshn.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1u32, 2, 2] {
            mshn.extend_from_slice(&v.to_le_bytes());
        }
        mshn.extend_from_slice(&10000.0f32.to_le_bytes());
        mshn.extend_from_slice(&1e-5f32.to_le_bytes());
        let info = inspect_bytes(&mshn)?;
        assert_eq!(info.format, "MSHN");
        assert_eq!(info.model, "moonshine-tiny");
        assert_eq!(info.precision, "Q4Group32+FP16Conv");
        assert_eq!(info.fields.get("hidden").map(String::as_str), Some("288"));
        assert_eq!(
            info.fields.get("rotary_dim").map(String::as_str),
            Some("32")
        );

        // GLM2 header
        let mut glm2 = Vec::new();
        glm2.extend_from_slice(b"GLM2");
        glm2.extend_from_slice(&2u32.to_le_bytes());
        glm2.extend_from_slice(&0x3au32.to_le_bytes());
        glm2.extend_from_slice(&[0u8, 0, 0, 0]);
        for v in [32768u32, 256, 512, 6, 1, 4, 8, 2048, 320, 0x1234_5678] {
            glm2.extend_from_slice(&v.to_le_bytes());
        }
        let info = inspect_bytes(&glm2)?;
        assert_eq!(info.format, "GLM2");
        assert_eq!(info.model, "glossa");
        assert_eq!(info.version, 2);
        assert_eq!(info.precision, "MixedQ4G64+INT8");
        assert_eq!(info.fields.get("d_model").map(String::as_str), Some("512"));

        // PII1 header
        let mut pii1 = Vec::new();
        pii1.extend_from_slice(b"PII1");
        pii1.extend_from_slice(&1u16.to_le_bytes());
        pii1.extend_from_slice(&3u16.to_le_bytes());
        pii1.extend_from_slice(&30522u32.to_le_bytes());
        for v in [512u16, 384, 12, 12, 1536, 106, 1, 0] {
            pii1.extend_from_slice(&v.to_le_bytes());
        }
        pii1.extend_from_slice(&1e-12f32.to_le_bytes());
        let info = inspect_bytes(&pii1)?;
        assert_eq!(info.format, "PII1");
        assert_eq!(info.model, "openmed-pii");
        assert_eq!(info.precision, "Q4Group64");
        assert_eq!(
            info.fields.get("num_labels").map(String::as_str),
            Some("106")
        );

        // GLX1 header
        let mut glx1 = Vec::new();
        glx1.extend_from_slice(b"GLX1");
        for v in [1u32, 494, 32768, 2048, 65536] {
            glx1.extend_from_slice(&v.to_le_bytes());
        }
        let info = inspect_bytes(&glx1)?;
        assert_eq!(info.format, "GLX1");
        assert_eq!(info.model, "glossa-lexicon");
        assert_eq!(
            info.fields.get("num_entries").map(String::as_str),
            Some("494")
        );

        // Minimal GZIP envelope with FNAME
        let mut gz = vec![0x1f, 0x8b, 0x08, 0x08, 0, 0, 0, 0, 0, 0xff];
        gz.extend_from_slice(b"demo.tzf\0");
        gz.extend_from_slice(&[0u8; 4]); // crc32
        gz.extend_from_slice(&12345u32.to_le_bytes()); // isize
        let info = inspect_bytes(&gz)?;
        assert_eq!(info.format, "GZIP");
        assert_eq!(info.model, "tinyasr");
        assert_eq!(
            info.fields.get("original_filename").map(String::as_str),
            Some("demo.tzf")
        );
        assert_eq!(
            info.fields.get("uncompressed_isize").map(String::as_str),
            Some("12345")
        );
        Ok(())
    }

    #[test]
    fn verify_manifest_detects_ok_missing_size_and_hash_mismatch()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = std::env::temp_dir().join(format!(
            "tensa_zoo_pack_manifest_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp)?;

        let ok_data = b"hello tensa-zoo";
        let ok_hash = sha256_hex(ok_data);
        std::fs::write(tmp.join("ok.bin"), ok_data)?;
        std::fs::write(tmp.join("bad_size.bin"), b"short")?;
        std::fs::write(tmp.join("bad_hash.bin"), b"12345678")?;

        let manifest = format!(
            r#"{{
              "version": 1,
              "repo": "mlpupil/tensa-zoo-models",
              "files": {{
                "ok.bin": {{ "modelId": "demo", "format": "ESRG", "bytes": {}, "sha256": "{}" }},
                "missing.bin": {{ "modelId": "demo", "format": "ESRG", "bytes": 10, "sha256": "{}" }},
                "bad_size.bin": {{ "modelId": "demo", "format": "ESRG", "bytes": 100, "sha256": "{}" }},
                "bad_hash.bin": {{ "modelId": "demo", "format": "ESRG", "bytes": 8, "sha256": "{}" }}
              }}
            }}"#,
            ok_data.len(),
            ok_hash,
            ok_hash,
            ok_hash,
            ok_hash
        );

        let report = verify_manifest(manifest.as_bytes(), &tmp)?;
        let _ = std::fs::remove_dir_all(&tmp);

        assert!(!report.is_all_ok());
        assert_eq!(report.ok_count, 1);
        assert_eq!(report.missing_count, 1);
        assert_eq!(report.mismatch_count, 2);
        Ok(())
    }

    #[test]
    fn inspects_all_real_studio_checkpoints_if_present() -> Result<(), Box<dyn std::error::Error>> {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest_dir.join("../../studio/public/models"),
            manifest_dir.join("../../../tensa-zoo/studio/public/models"),
        ];

        for models_dir in candidates {
            if !models_dir.is_dir() {
                continue;
            }
            let mut inspected = 0usize;
            for entry in std::fs::read_dir(&models_dir)? {
                let entry = entry?;
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.ends_with(".json") || name.starts_with('.') {
                    continue;
                }
                let bytes = std::fs::read(&path)?;
                let info = inspect_bytes(&bytes)?;
                assert!(!info.format.is_empty(), "empty format for {name}");
                assert!(!info.model.is_empty(), "empty model for {name}");
                assert_eq!(info.byte_len, bytes.len(), "byte_len mismatch for {name}");
                assert_eq!(info.sha256.len(), 64, "sha256 len mismatch for {name}");
                inspected += 1;
            }
            if inspected > 0 {
                return Ok(());
            }
        }
        // Clean checkout without downloaded checkpoints: skip cleanly.
        Ok(())
    }
}
