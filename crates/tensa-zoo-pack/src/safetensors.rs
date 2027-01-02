//! Pure-Rust Safetensors reader and writer with zero third-party dependencies.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use tensa_zoo_rt::math::{bf16_bits_to_f32, f16_to_f32};

use crate::error::PackError;
use crate::json::{JsonValue, escape_json_string, parse_json};

/// Supported Safetensors scalar element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// 32-bit IEEE-754 floating point (`"F32"`).
    F32,
    /// 16-bit IEEE-754 floating point (`"F16"`).
    F16,
    /// 16-bit Brain floating point (`"BF16"`).
    BF16,
    /// Signed 8-bit integer (`"I8"`).
    I8,
    /// Unsigned 8-bit integer (`"U8"`).
    U8,
    /// Signed 32-bit integer (`"I32"`).
    I32,
    /// Signed 64-bit integer (`"I64"`).
    I64,
    /// 64-bit IEEE-754 floating point (`"F64"`).
    F64,
}

impl Dtype {
    /// Parses a Safetensors dtype string code (e.g. `"F32"`, `"BF16"`).
    pub fn from_code(code: &str) -> Result<Self, PackError> {
        match code {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            "F64" => Ok(Self::F64),
            other => Err(PackError::Safetensors(format!(
                "unsupported safetensors dtype '{other}'"
            ))),
        }
    }

    /// Returns the canonical Safetensors dtype string code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
        }
    }

    /// Returns the byte width of one scalar element.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

/// Metadata descriptor for a single tensor inside a Safetensors archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor key name.
    pub name: String,
    /// Element data type.
    pub dtype: Dtype,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
    /// Inclusive start and exclusive end byte offsets relative to the data payload start.
    pub data_offsets: (usize, usize),
}

impl TensorInfo {
    /// Total number of scalar elements in this tensor.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// Byte length of the tensor payload.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }
}

/// Zero-copy parsed Safetensors archive referencing an immutable byte buffer.
#[derive(Debug)]
pub struct SafetensorsFile<'a> {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorInfo>,
    data: &'a [u8],
}

impl<'a> SafetensorsFile<'a> {
    /// Parses and validates a Safetensors binary buffer.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, PackError> {
        let len_bytes: [u8; 8] = bytes
            .get(0..8)
            .ok_or_else(|| PackError::Safetensors("file shorter than 8-byte header length".into()))?
            .try_into()
            .map_err(|_| PackError::Safetensors("invalid header length slice".into()))?;
        let header_len_u64 = u64::from_le_bytes(len_bytes);
        let header_len = usize::try_from(header_len_u64).map_err(|_| {
            PackError::Safetensors("header length exceeds addressable memory".into())
        })?;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| PackError::Safetensors("header length overflow".into()))?;
        let header_bytes = bytes
            .get(8..data_start)
            .ok_or_else(|| PackError::Safetensors("truncated safetensors JSON header".into()))?;
        let header_str = core::str::from_utf8(header_bytes)
            .map_err(|_| PackError::Safetensors("safetensors header is not valid UTF-8".into()))?;
        let root = parse_json(header_str)?;
        let obj = root.as_object().ok_or_else(|| {
            PackError::Safetensors("safetensors header must be a JSON object".into())
        })?;

        let data = &bytes[data_start..];
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (key, val) in obj {
            if key == "__metadata__" {
                if let Some(meta_obj) = val.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(ms) = mv.as_str() {
                            metadata.insert(mk.clone(), ms.to_owned());
                        }
                    }
                }
                continue;
            }

            let entry = val.as_object().ok_or_else(|| {
                PackError::Safetensors(format!("tensor '{key}' entry must be a JSON object"))
            })?;
            let dtype_str = entry
                .get("dtype")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| PackError::Safetensors(format!("tensor '{key}' missing dtype")))?;
            let dtype = Dtype::from_code(dtype_str)?;

            let shape_arr = entry
                .get("shape")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| PackError::Safetensors(format!("tensor '{key}' missing shape")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim_val in shape_arr {
                let d = dim_val.as_usize().ok_or_else(|| {
                    PackError::Safetensors(format!("tensor '{key}' has invalid shape dimension"))
                })?;
                shape.push(d);
            }

            let offsets_arr = entry
                .get("data_offsets")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    PackError::Safetensors(format!("tensor '{key}' missing data_offsets"))
                })?;
            if offsets_arr.len() != 2 {
                return Err(PackError::Safetensors(format!(
                    "tensor '{key}' data_offsets must have length 2"
                )));
            }
            let start = offsets_arr[0].as_usize().ok_or_else(|| {
                PackError::Safetensors(format!("tensor '{key}' invalid start offset"))
            })?;
            let end = offsets_arr[1].as_usize().ok_or_else(|| {
                PackError::Safetensors(format!("tensor '{key}' invalid end offset"))
            })?;
            if start > end || end > data.len() {
                return Err(PackError::Safetensors(format!(
                    "tensor '{key}' offsets [{start}, {end}) out of bounds (data len {})",
                    data.len()
                )));
            }

            let numel = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| PackError::Safetensors(format!("tensor '{key}' numel overflow")))?;
            let expected_bytes = numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
                PackError::Safetensors(format!("tensor '{key}' byte size overflow"))
            })?;
            if end - start != expected_bytes {
                return Err(PackError::Safetensors(format!(
                    "tensor '{key}' byte length {} does not match shape {:?} * {} ({expected_bytes})",
                    end - start,
                    shape,
                    dtype.as_str()
                )));
            }

            tensors.insert(
                key.clone(),
                TensorInfo {
                    name: key.clone(),
                    dtype,
                    shape,
                    data_offsets: (start, end),
                },
            );
        }

        Ok(Self {
            metadata,
            tensors,
            data,
        })
    }

    /// Returns the optional `__metadata__` key-value pairs.
    #[must_use]
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Returns all parsed tensor descriptors ordered by key name.
    #[must_use]
    pub const fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    /// Looks up metadata for a single tensor by name.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Returns true if a tensor with `name` exists in this archive.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns the raw little-endian bytes for tensor `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&'a [u8], PackError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| PackError::Safetensors(format!("missing tensor '{name}'")))?;
        Ok(&self.data[info.data_offsets.0..info.data_offsets.1])
    }

    /// Decodes tensor `name` (`F32`, `F16`, `BF16`, `I8`, `U8`, `I32`, `I64`, or `F64`) into `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, PackError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| PackError::Safetensors(format!("missing tensor '{name}'")))?;
        let raw = &self.data[info.data_offsets.0..info.data_offsets.1];
        let numel = info.numel();
        let mut out = Vec::with_capacity(numel);

        match info.dtype {
            Dtype::F32 => {
                for &c in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(c));
                }
            }
            Dtype::F16 => {
                for &c in raw.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(c)));
                }
            }
            Dtype::BF16 => {
                for &c in raw.as_chunks::<2>().0 {
                    out.push(bf16_bits_to_f32(u16::from_le_bytes(c)));
                }
            }
            Dtype::I8 => {
                for &b in raw {
                    out.push(f32::from(b as i8));
                }
            }
            Dtype::U8 => {
                for &b in raw {
                    out.push(f32::from(b));
                }
            }
            Dtype::I32 => {
                for &c in raw.as_chunks::<4>().0 {
                    out.push(i32::from_le_bytes(c) as f32);
                }
            }
            Dtype::I64 => {
                for &c in raw.as_chunks::<8>().0 {
                    out.push(i64::from_le_bytes(c) as f32);
                }
            }
            Dtype::F64 => {
                for &c in raw.as_chunks::<8>().0 {
                    out.push(f64::from_le_bytes(c) as f32);
                }
            }
        }
        Ok(out)
    }
}

/// Borrowed tensor view for [`write_safetensors`].
#[derive(Debug, Clone, Copy)]
pub struct TensorInput<'a> {
    /// Tensor name.
    pub name: &'a str,
    /// Scalar element type.
    pub dtype: Dtype,
    /// Shape dimensions.
    pub shape: &'a [usize],
    /// Raw little-endian tensor bytes (`numel * dtype.byte_size()`).
    pub data: &'a [u8],
}

/// Serializes tensors and optional `__metadata__` into a valid Safetensors binary buffer.
pub fn write_safetensors(
    tensors: &[TensorInput<'_>],
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<Vec<u8>, PackError> {
    let mut header = String::from("{");
    let mut first = true;

    if let Some(meta) = metadata
        && !meta.is_empty()
    {
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in meta.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&escape_json_string(k));
            header.push(':');
            header.push_str(&escape_json_string(v));
        }
        header.push('}');
        first = false;
    }

    let mut payload = Vec::new();
    for t in tensors {
        let numel = t
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| PackError::Safetensors(format!("tensor '{}' numel overflow", t.name)))?;
        let expected_len = numel
            .checked_mul(t.dtype.byte_size())
            .ok_or_else(|| PackError::Safetensors(format!("tensor '{}' byte overflow", t.name)))?;
        if t.data.len() != expected_len {
            return Err(PackError::Safetensors(format!(
                "tensor '{}' data len {} != expected {expected_len}",
                t.name,
                t.data.len()
            )));
        }

        let start = payload.len();
        payload.extend_from_slice(t.data);
        let end = payload.len();

        if !first {
            header.push(',');
        }
        first = false;

        header.push_str(&escape_json_string(t.name));
        header.push_str(":{\"dtype\":\"");
        header.push_str(t.dtype.as_str());
        header.push_str("\",\"shape\":[");
        for (i, &dim) in t.shape.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let _ = write!(header, "{dim}");
        }
        let _ = write!(header, "],\"data_offsets\":[{start},{end}]}}");
    }
    header.push('}');

    let header_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Convenience helper that writes `f32` tensors into a Safetensors buffer.
pub fn write_safetensors_f32(
    tensors: &[(&str, &[usize], &[f32])],
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<Vec<u8>, PackError> {
    let raw_bufs: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, vals)| {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in *vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        })
        .collect();
    let inputs: Vec<TensorInput<'_>> = tensors
        .iter()
        .zip(raw_bufs.iter())
        .map(|((name, shape, _), buf)| TensorInput {
            name,
            dtype: Dtype::F32,
            shape,
            data: buf,
        })
        .collect();
    write_safetensors(&inputs, metadata)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensa_zoo_rt::math::{f32_to_bf16_bits, f32_to_f16};

    #[test]
    fn roundtrips_all_supported_dtypes() -> Result<(), PackError> {
        let f32_bytes: Vec<u8> = [1.5f32, -2.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f16_bytes: Vec<u8> = [0.5f32, -3.0]
            .iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect();
        let bf16_bytes: Vec<u8> = [2.0f32, -4.5]
            .iter()
            .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
            .collect();
        let i8_bytes: Vec<u8> = vec![(-12i8) as u8, 42u8];
        let u8_bytes: Vec<u8> = vec![0u8, 255u8];
        let i32_bytes: Vec<u8> = [-100i32, 200]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let i64_bytes: Vec<u8> = [-7i64, 99].iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut meta = BTreeMap::new();
        meta.insert("format".to_owned(), "pt".to_owned());

        let blob = write_safetensors(
            &[
                TensorInput {
                    name: "t_f32",
                    dtype: Dtype::F32,
                    shape: &[2],
                    data: &f32_bytes,
                },
                TensorInput {
                    name: "t_f16",
                    dtype: Dtype::F16,
                    shape: &[2],
                    data: &f16_bytes,
                },
                TensorInput {
                    name: "t_bf16",
                    dtype: Dtype::BF16,
                    shape: &[2],
                    data: &bf16_bytes,
                },
                TensorInput {
                    name: "t_i8",
                    dtype: Dtype::I8,
                    shape: &[2],
                    data: &i8_bytes,
                },
                TensorInput {
                    name: "t_u8",
                    dtype: Dtype::U8,
                    shape: &[2],
                    data: &u8_bytes,
                },
                TensorInput {
                    name: "t_i32",
                    dtype: Dtype::I32,
                    shape: &[2],
                    data: &i32_bytes,
                },
                TensorInput {
                    name: "t_i64",
                    dtype: Dtype::I64,
                    shape: &[2],
                    data: &i64_bytes,
                },
            ],
            Some(&meta),
        )?;

        let st = SafetensorsFile::parse(&blob)?;
        assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt"));
        assert_eq!(st.tensors().len(), 7);
        assert_eq!(st.tensor_f32("t_f32")?, vec![1.5, -2.25]);
        assert_eq!(st.tensor_f32("t_f16")?, vec![0.5, -3.0]);
        assert_eq!(st.tensor_f32("t_bf16")?, vec![2.0, -4.5]);
        assert_eq!(st.tensor_f32("t_i8")?, vec![-12.0, 42.0]);
        assert_eq!(st.tensor_f32("t_u8")?, vec![0.0, 255.0]);
        assert_eq!(st.tensor_f32("t_i32")?, vec![-100.0, 200.0]);
        assert_eq!(st.tensor_f32("t_i64")?, vec![-7.0, 99.0]);
        Ok(())
    }
}
