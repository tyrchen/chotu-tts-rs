//! Pure-Rust, zero-dependency RIFF WAV decoder (PCM16 and IEEE Float32, mono or multi-channel)
//! with deterministic linear resampling to mono 16 kHz `Vec<f32>`.

/// Target speech sample rate expected by `moonshine-tiny-core` and `tinyasr-core`.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Decoded mono 16 kHz PCM audio together with original stream metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedWav {
    /// Mono 16 kHz `f32` PCM samples in approximately `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Original WAV sample rate in Hz before resampling.
    pub orig_sample_rate: u32,
    /// Original channel count before mono downmix.
    pub orig_channels: u16,
    /// Original bits per sample (`16` or `32`).
    pub bits_per_sample: u16,
}

impl DecodedWav {
    /// Audio duration in seconds at 16 kHz.
    #[must_use]
    pub fn duration_sec(&self) -> f32 {
        self.samples.len() as f32 / TARGET_SAMPLE_RATE as f32
    }
}

#[derive(Debug, Clone, Copy)]
struct FmtChunk {
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
}

/// Decodes an uncompressed RIFF WAV byte buffer (PCM16 or IEEE Float32, mono/stereo/multi-channel)
/// into mono 16 kHz `Vec<f32>` samples.
pub fn decode_wav_mono_16khz(bytes: &[u8]) -> Result<DecodedWav, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(
            "wav: missing RIFF/WAVE header (only uncompressed WAV files are supported)".into(),
        );
    }

    let mut pos = 12usize;
    let mut fmt: Option<FmtChunk> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;

        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| String::from("wav: chunk length overflow"))?;
        if end > bytes.len() {
            return Err(format!(
                "wav: truncated chunk '{}' (declared {chunk_len} bytes, {} available)",
                String::from_utf8_lossy(id),
                bytes.len().saturating_sub(pos)
            ));
        }

        let payload = &bytes[pos..end];
        if id == b"fmt " {
            if payload.len() < 16 {
                return Err("wav: fmt chunk shorter than 16 bytes".into());
            }
            let raw_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            let audio_format = if raw_format == 0xFFFE {
                if payload.len() < 26 {
                    return Err("wav: extensible fmt chunk shorter than 26 bytes".into());
                }
                u16::from_le_bytes([payload[24], payload[25]])
            } else {
                raw_format
            };
            fmt = Some(FmtChunk {
                audio_format,
                channels,
                sample_rate,
                bits_per_sample,
            });
        } else if id == b"data" {
            data_slice = Some(payload);
        }

        // RIFF chunks are padded to even byte boundaries.
        pos = end.saturating_add(chunk_len & 1);
    }

    let fmt = fmt.ok_or_else(|| String::from("wav: missing 'fmt ' chunk"))?;
    let data = data_slice.ok_or_else(|| String::from("wav: missing 'data' chunk"))?;

    if fmt.channels == 0 {
        return Err("wav: invalid channel count 0".into());
    }
    if fmt.sample_rate == 0 {
        return Err("wav: invalid sample rate 0 Hz".into());
    }

    let channels = usize::from(fmt.channels);
    let mono = match (fmt.audio_format, fmt.bits_per_sample) {
        (1, 16) => decode_pcm16_mono(data, channels),
        (3, 32) => decode_pcm32f_mono(data, channels),
        (format_tag, bps) => {
            return Err(format!(
                "wav: unsupported format tag {format_tag} with {bps} bits/sample (expected PCM16 [tag=1, 16-bit] or IEEE Float32 [tag=3, 32-bit])"
            ));
        }
    };

    let samples = if fmt.sample_rate == TARGET_SAMPLE_RATE {
        mono
    } else {
        resample_linear(&mono, fmt.sample_rate, TARGET_SAMPLE_RATE)
    };

    Ok(DecodedWav {
        samples,
        orig_sample_rate: fmt.sample_rate,
        orig_channels: fmt.channels,
        bits_per_sample: fmt.bits_per_sample,
    })
}

fn decode_pcm16_mono(data: &[u8], channels: usize) -> Vec<f32> {
    let frame_bytes = channels * 2;
    if frame_bytes == 0 {
        return Vec::new();
    }
    let frames = data.len() / frame_bytes;
    let inv_scale = 1.0 / (32768.0 * channels as f32);
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let base = f * frame_bytes;
        let mut acc = 0.0f32;
        for c in 0..channels {
            let off = base + c * 2;
            let sample = i16::from_le_bytes([data[off], data[off + 1]]);
            acc += f32::from(sample);
        }
        out.push(acc * inv_scale);
    }
    out
}

fn decode_pcm32f_mono(data: &[u8], channels: usize) -> Vec<f32> {
    let frame_bytes = channels * 4;
    if frame_bytes == 0 {
        return Vec::new();
    }
    let frames = data.len() / frame_bytes;
    let inv_ch = 1.0 / channels as f32;
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let base = f * frame_bytes;
        let mut acc = 0.0f32;
        for c in 0..channels {
            let off = base + c * 4;
            let raw = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            if raw.is_finite() {
                acc += raw;
            }
        }
        out.push(acc * inv_ch);
    }
    out
}

/// Linearly resamples mono PCM from `src_rate` Hz to `dst_rate` Hz.
#[must_use]
pub fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }
    if input.len() == 1 {
        let out_len = ((u64::from(dst_rate)) / u64::from(src_rate)).max(1) as usize;
        return vec![input[0]; out_len];
    }

    let out_len =
        ((input.len() as u64 * u64::from(dst_rate)) / u64::from(src_rate)).max(1) as usize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let last_idx = input.len() - 1;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(last_idx);
        let next = (idx + 1).min(last_idx);
        let frac = (pos - idx as f64).clamp(0.0, 1.0) as f32;
        let s0 = input[idx];
        let s1 = input[next];
        out.push(s0 + (s1 - s0) * frac);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_wav(
        audio_format: u16,
        channels: u16,
        sample_rate: u32,
        bps: u16,
        data: &[u8],
    ) -> Vec<u8> {
        let byte_rate = sample_rate * u32::from(channels) * u32::from(bps / 8);
        let block_align = channels * (bps / 8);
        let riff_size = 36u32 + data.len() as u32;
        let mut out = Vec::with_capacity(44 + data.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&audio_format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bps.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn decodes_pcm16_stereo_and_downmixes_to_mono() -> Result<(), String> {
        let mut pcm = Vec::new();
        // Frame 0: L=+16384 (+0.5), R=-16384 (-0.5) => avg 0.0
        // Frame 1: L=+16384 (+0.5), R=+16384 (+0.5) => avg +0.5
        for s in [16384i16, -16384i16, 16384i16, 16384i16] {
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let wav = build_wav(1, 2, 16_000, 16, &pcm);
        let decoded = decode_wav_mono_16khz(&wav)?;
        assert_eq!(decoded.orig_sample_rate, 16_000);
        assert_eq!(decoded.orig_channels, 2);
        assert_eq!(decoded.samples.len(), 2);
        assert!(decoded.samples[0].abs() < 1e-6);
        assert!((decoded.samples[1] - 0.5).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn decodes_pcm32f_and_resamples_48k_to_16k() -> Result<(), String> {
        let n_48k = 480usize;
        let mut pcm = Vec::with_capacity(n_48k * 4);
        for i in 0..n_48k {
            // Linear ramp from 0.0 to 1.0
            let v = i as f32 / (n_48k - 1) as f32;
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let wav = build_wav(3, 1, 48_000, 32, &pcm);
        let decoded = decode_wav_mono_16khz(&wav)?;
        assert_eq!(decoded.orig_sample_rate, 48_000);
        assert_eq!(decoded.bits_per_sample, 32);
        assert_eq!(decoded.samples.len(), 160);
        assert!(decoded.samples[0].abs() < 1e-6);
        // Sample 80 at 16 kHz corresponds to index 240 at 48 kHz
        let expected_mid = 240.0 / (n_48k - 1) as f32;
        assert!((decoded.samples[80] - expected_mid).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn rejects_invalid_wav_and_unsupported_format() {
        assert!(decode_wav_mono_16khz(b"NOT_A_WAV").is_err());
        let pcm24 = build_wav(1, 1, 16_000, 24, &[0u8; 6]);
        let err = decode_wav_mono_16khz(&pcm24).err().unwrap_or_default();
        assert!(err.contains("unsupported format"));
    }
}
