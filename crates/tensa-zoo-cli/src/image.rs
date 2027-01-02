//! Pure-Rust, zero-dependency minimal image decoder for uncompressed 24/32-bit BMP, binary P6 PPM,
//! and binary P5 PGM images -> RGBA8 `(Vec<u8>, u32, u32)`.

const MAX_IMAGE_PIXELS: usize = 64_000_000;

/// Decoded RGBA8 image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    /// Tightly packed row-major `RGBA8` pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

/// Decodes a binary P6 PPM, binary P5 PGM, or uncompressed 24/32-bit BMP buffer into RGBA8.
pub fn decode_image_rgba(bytes: &[u8]) -> Result<RgbaImage, String> {
    if bytes.len() < 4 {
        return Err("image: input file is too small to identify format".into());
    }
    if bytes.starts_with(b"BM") {
        return decode_bmp(bytes);
    }
    if bytes.starts_with(b"P6") && bytes.get(2).is_some_and(u8::is_ascii_whitespace) {
        return decode_netpbm(bytes, 3);
    }
    if bytes.starts_with(b"P5") && bytes.get(2).is_some_and(u8::is_ascii_whitespace) {
        return decode_netpbm(bytes, 1);
    }

    let detected = if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        "PNG"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "JPEG"
    } else if bytes.starts_with(b"GIF8") {
        "GIF"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "WebP"
    } else {
        "unknown"
    };

    Err(format!(
        "image: unsupported format ({detected}); tz ocr's zero-dependency decoder supports uncompressed 24/32-bit BMP, binary P6 PPM, and binary P5 PGM (convert via e.g. `ffmpeg -i input.png input.ppm`)"
    ))
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbaImage, String> {
    if bytes.len() < 54 {
        return Err("bmp: file shorter than 54-byte BMP+DIB header".into());
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) as usize;
    if dib_size < 40 || 14 + dib_size > bytes.len() {
        return Err(format!("bmp: unsupported DIB header size {dib_size}"));
    }

    let raw_w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let raw_h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    if raw_w <= 0 || raw_h == 0 {
        return Err(format!("bmp: invalid dimensions {raw_w}x{raw_h}"));
    }
    let width = raw_w as usize;
    let top_down = raw_h < 0;
    let height = raw_h.unsigned_abs() as usize;
    let pixels = checked_pixel_count(width, height)?;

    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if planes != 1 {
        return Err(format!("bmp: unsupported plane count {planes}"));
    }
    if compression != 0 {
        return Err(format!(
            "bmp: unsupported compression mode {compression} (only uncompressed BI_RGB=0 is supported)"
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "bmp: unsupported bits-per-pixel {bpp} (only 24-bit and 32-bit BMP are supported)"
        ));
    }

    let bytes_per_px = usize::from(bpp / 8);
    let raw_row = width
        .checked_mul(bytes_per_px)
        .ok_or_else(|| String::from("bmp: row stride overflow"))?;
    let stride = (raw_row + 3) & !3;
    let needed = stride
        .checked_mul(height)
        .and_then(|n| pixel_offset.checked_add(n))
        .ok_or_else(|| String::from("bmp: pixel buffer size overflow"))?;
    if needed > bytes.len() {
        return Err(format!(
            "bmp: truncated pixel array (need {needed} bytes, have {})",
            bytes.len()
        ));
    }

    let mut rgba = vec![0u8; pixels * 4];
    let mut any_nonzero_alpha = false;
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        let row = &bytes[pixel_offset + src_y * stride..pixel_offset + src_y * stride + raw_row];
        let dst_row = &mut rgba[y * width * 4..(y + 1) * width * 4];
        for x in 0..width {
            let s = x * bytes_per_px;
            let d = x * 4;
            dst_row[d] = row[s + 2];
            dst_row[d + 1] = row[s + 1];
            dst_row[d + 2] = row[s];
            let a = if bytes_per_px == 4 { row[s + 3] } else { 255 };
            if a != 0 {
                any_nonzero_alpha = true;
            }
            dst_row[d + 3] = a;
        }
    }

    // Many 32-bit BI_RGB BMP writers leave the alpha byte zeroed for opaque images.
    if bytes_per_px == 4 && !any_nonzero_alpha {
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
    }

    Ok(RgbaImage {
        rgba,
        width: width as u32,
        height: height as u32,
    })
}

fn decode_netpbm(bytes: &[u8], channels: usize) -> Result<RgbaImage, String> {
    let mut pos = 2usize;
    let width = next_netpbm_usize(bytes, &mut pos, "width")?;
    let height = next_netpbm_usize(bytes, &mut pos, "height")?;
    let maxval = next_netpbm_usize(bytes, &mut pos, "maxval")?;
    if width == 0 || height == 0 {
        return Err(format!("netpbm: invalid dimensions {width}x{height}"));
    }
    if maxval == 0 || maxval > 255 {
        return Err(format!(
            "netpbm: unsupported maxval {maxval} (only 8-bit maxval 1..=255 is supported)"
        ));
    }
    // Netpbm binary raster begins immediately after one single whitespace byte.
    if !bytes.get(pos).is_some_and(u8::is_ascii_whitespace) {
        return Err("netpbm: expected single whitespace delimiter before raster payload".into());
    }
    pos += 1;

    let pixels = checked_pixel_count(width, height)?;
    let raster_len = pixels
        .checked_mul(channels)
        .ok_or_else(|| String::from("netpbm: raster length overflow"))?;
    let raster = bytes.get(pos..pos + raster_len).ok_or_else(|| {
        format!(
            "netpbm: truncated pixel payload (need {raster_len} bytes, have {})",
            bytes.len().saturating_sub(pos)
        )
    })?;

    let mut rgba = Vec::with_capacity(pixels * 4);
    let scale = |v: u8| -> u8 {
        if maxval == 255 {
            v
        } else {
            ((u32::from(v) * 255 + (maxval as u32 / 2)) / maxval as u32).min(255) as u8
        }
    };

    if channels == 3 {
        for rgb in raster.as_chunks::<3>().0 {
            rgba.push(scale(rgb[0]));
            rgba.push(scale(rgb[1]));
            rgba.push(scale(rgb[2]));
            rgba.push(255);
        }
    } else {
        for &g in raster {
            let v = scale(g);
            rgba.push(v);
            rgba.push(v);
            rgba.push(v);
            rgba.push(255);
        }
    }

    Ok(RgbaImage {
        rgba,
        width: width as u32,
        height: height as u32,
    })
}

fn next_netpbm_usize(bytes: &[u8], pos: &mut usize, field: &str) -> Result<usize, String> {
    loop {
        while bytes.get(*pos).is_some_and(u8::is_ascii_whitespace) {
            *pos += 1;
        }
        if bytes.get(*pos) == Some(&b'#') {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
        *pos += 1;
    }
    if *pos == start {
        return Err(format!("netpbm: missing integer {field} in header"));
    }
    let token = core::str::from_utf8(&bytes[start..*pos])
        .map_err(|_| format!("netpbm: invalid UTF-8 in {field}"))?;
    token
        .parse::<usize>()
        .map_err(|_| format!("netpbm: invalid {field} '{token}'"))
}

fn checked_pixel_count(width: usize, height: usize) -> Result<usize, String> {
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| String::from("image: dimension overflow"))?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "image: {width}x{height} exceeds safety limit of {MAX_IMAGE_PIXELS} pixels"
        ));
    }
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_bmp(width: i32, height: i32, bpp: u16, pixel_rows: &[u8]) -> Vec<u8> {
        let file_size = (54 + pixel_rows.len()) as u32;
        let mut out = vec![0u8; 54];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&file_size.to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&width.to_le_bytes());
        out[22..26].copy_from_slice(&height.to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&bpp.to_le_bytes());
        out.extend_from_slice(pixel_rows);
        out
    }

    #[test]
    fn decodes_ppm_p6_with_comments() -> Result<(), String> {
        let mut buf = b"P6\n# test comment\n2 1\n255\n".to_vec();
        buf.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let img = decode_image_rgba(&buf)?;
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 1);
        assert_eq!(img.rgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
        Ok(())
    }

    #[test]
    fn decodes_pgm_p5() -> Result<(), String> {
        let mut buf = b"P5 2 1 255 ".to_vec();
        buf.extend_from_slice(&[0, 200]);
        let img = decode_image_rgba(&buf)?;
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 1);
        assert_eq!(img.rgba, vec![0, 0, 0, 255, 200, 200, 200, 255]);
        Ok(())
    }

    #[test]
    fn decodes_bottom_up_24bit_bmp_with_row_padding() -> Result<(), String> {
        // 2x2 image: 2*3 = 6 bytes per row -> padded to 8 bytes (+2 padding bytes).
        // Bottom row (y=1): blue=(0,0,255), green=(0,255,0) -> BGR: [255,0,0], [0,255,0]
        // Top row    (y=0): red=(255,0,0), white=(255,255,255) -> BGR: [0,0,255], [255,255,255]
        let rows = [
            255, 0, 0, 0, 255, 0, 0, 0, // bottom row + 2 pad bytes
            0, 0, 255, 255, 255, 255, 0, 0, // top row + 2 pad bytes
        ];
        let bmp = build_bmp(2, 2, 24, &rows);
        let img = decode_image_rgba(&bmp)?;
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(
            img.rgba,
            vec![
                255, 0, 0, 255, 255, 255, 255, 255, // y=0 (red, white)
                0, 0, 255, 255, 0, 255, 0, 255, // y=1 (blue, green)
            ]
        );
        Ok(())
    }

    #[test]
    fn decodes_top_down_32bit_bmp_with_zero_alpha() -> Result<(), String> {
        // Negative height => top-down; zeroed alpha channel promoted to 255.
        let rows = [10, 20, 30, 0]; // BGR0 -> R=30, G=20, B=10, A=255
        let bmp = build_bmp(1, -1, 32, &rows);
        let img = decode_image_rgba(&bmp)?;
        assert_eq!(img.width, 1);
        assert_eq!(img.height, 1);
        assert_eq!(img.rgba, vec![30, 20, 10, 255]);
        Ok(())
    }

    #[test]
    fn gives_clear_error_for_png() {
        let png = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let err = decode_image_rgba(&png).err().unwrap_or_default();
        assert!(err.contains("PNG"));
        assert!(err.contains("BMP"));
        assert!(err.contains("PPM"));
    }
}
