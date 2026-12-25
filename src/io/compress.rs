//! `no_std + alloc` block decompression codecs (`UNCOMPRESSED`, `SNAPPY`, `LZ4_RAW`, `GZIP`, `ZSTD`).
//!
//! Snappy and LZ4_RAW are implemented natively in pure `no_std` Rust with zero external
//! dependencies and strict bounds checks. Gzip and Zstd are enabled when the corresponding
//! feature gates are active. Every codec enforces `expected_len <= max_bytes`, and Zstd
//! additionally enforces `window_log_max(25)` (32 MiB max window) across both C `zstd` and
//! pure-Rust `ruzstd` to block Zstd window-bomb DoS attacks.

use alloc::vec::Vec;
use core::fmt;

/// Default maximum allowed decompressed block/page size (`256 MiB`).
pub const DEFAULT_MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// Default maximum Zstandard window log (`25` => `32 MiB` window) guarding against window bombs.
pub const DEFAULT_ZSTD_WINDOW_LOG_MAX: u32 = 25;

/// Compression codec identifier shared across Layer-4 I/O and format readers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Codec {
    /// Uncompressed raw bytes.
    Uncompressed,
    /// Snappy raw block format.
    Snappy,
    /// Raw LZ4 block format (`LZ4_RAW`).
    Lz4Raw,
    /// RFC 1952 Gzip format.
    Gzip,
    /// RFC 8878 Zstandard frame format.
    Zstd,
}

/// Error returned while decompressing a compressed block or frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompressError {
    /// Malformed, truncated, checksum-failing, or window-limit-exceeding compressed stream.
    Corrupt(&'static str),
    /// Requested codec is disabled in the current Cargo feature configuration or unsupported.
    Unsupported(&'static str),
    /// Allocation failed or declared uncompressed length exceeded `max_bytes`.
    OutOfMemory,
}

impl fmt::Display for CompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Corrupt(msg) => write!(f, "corrupt compressed data: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported compression codec: {msg}"),
            Self::OutOfMemory => f.write_str("decompression exceeded memory limit"),
        }
    }
}

impl core::error::Error for CompressError {}

/// Copies an overlapping or non-overlapping back-reference match of length `len` into
/// `dst_base[out_pos..out_pos + len]` from `dst_base[out_pos - offset..]`.
///
/// # Safety
/// - `dst_base` must point to a valid writable allocation of at least `expected` bytes.
/// - `dst_base[..out_pos]` must be fully initialized.
/// - `out_pos <= expected`.
#[inline(always)]
unsafe fn copy_match_raw(
    dst_base: *mut u8,
    out_pos: &mut usize,
    offset: usize,
    len: usize,
    expected: usize,
) -> Result<(), CompressError> {
    let cur = *out_pos;
    if offset == 0 || offset > cur {
        return Err(CompressError::Corrupt(
            "back-reference offset out of bounds",
        ));
    }
    let Some(new_pos) = cur.checked_add(len) else {
        return Err(CompressError::Corrupt("decompressed size overflow"));
    };
    if new_pos > expected {
        return Err(CompressError::Corrupt(
            "decompressed block exceeds declared uncompressed size",
        ));
    }

    // SAFETY: Caller guarantees `dst_base` is valid for `expected` bytes and `..cur` is
    // initialized; bounds checks above guarantee `cur - offset < cur` and `new_pos <= expected`.
    unsafe {
        if offset >= 8 {
            if len <= 16 && cur + 16 <= expected {
                let src = dst_base.add(cur - offset);
                let dst = dst_base.add(cur);
                core::ptr::copy_nonoverlapping(src, dst, 8);
                if len > 8 {
                    core::ptr::copy_nonoverlapping(src.add(8), dst.add(8), 8);
                }
            } else if offset >= len {
                core::ptr::copy_nonoverlapping(dst_base.add(cur - offset), dst_base.add(cur), len);
            } else {
                let mut written = 0usize;
                while written < len {
                    let chunk = (len - written).min(offset);
                    core::ptr::copy_nonoverlapping(
                        dst_base.add(cur + written - offset),
                        dst_base.add(cur + written),
                        chunk,
                    );
                    written += chunk;
                }
            }
        } else if offset == 1 {
            let b = *dst_base.add(cur - 1);
            core::ptr::write_bytes(dst_base.add(cur), b, len);
        } else {
            // Overlapping small offset (2..=7): double the copied pattern progressively.
            let mut written = 0usize;
            let first = len.min(offset);
            core::ptr::copy_nonoverlapping(dst_base.add(cur - offset), dst_base.add(cur), first);
            written += first;
            while written < len {
                let chunk = (len - written).min(written);
                core::ptr::copy_nonoverlapping(
                    dst_base.add(cur),
                    dst_base.add(cur + written),
                    chunk,
                );
                written += chunk;
            }
        }
    }
    *out_pos = new_pos;
    Ok(())
}

/// Decompresses a Snappy raw block into `out`, enforcing `max_bytes` against zip bombs.
pub fn decompress_snappy(
    src: &[u8],
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    let src_len = src.len();
    let mut pos = 0usize;
    let mut uncompressed_len = 0u32;
    let mut shift = 0u32;
    loop {
        let Some(&b) = src.get(pos) else {
            return Err(CompressError::Corrupt("truncated Snappy length varint"));
        };
        pos += 1;
        if shift == 28 && (b & 0xF0) != 0 {
            return Err(CompressError::Corrupt("Snappy length varint overflow"));
        }
        uncompressed_len |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift >= 35 {
            return Err(CompressError::Corrupt("Snappy length varint too long"));
        }
    }
    let expected = uncompressed_len as usize;
    if expected > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    out.clear();
    if out.capacity() < expected {
        out.try_reserve(expected)
            .map_err(|_| CompressError::OutOfMemory)?;
    }

    let src_ptr = src.as_ptr();
    let dst_base = out.as_mut_ptr();
    let mut out_pos = 0usize;

    while pos < src_len {
        // SAFETY: `pos < src_len` is checked by the loop condition.
        let tag = unsafe { *src_ptr.add(pos) };
        pos += 1;
        match tag & 0x03 {
            0 => {
                // Literal
                let len_code = (tag >> 2) as usize;
                let lit_len = if len_code < 60 {
                    len_code + 1
                } else {
                    let nb = len_code - 59; // 1..=4
                    let Some(end) = pos.checked_add(nb) else {
                        return Err(CompressError::Corrupt("Snappy literal len overflow"));
                    };
                    if end > src_len {
                        return Err(CompressError::Corrupt("truncated Snappy literal length"));
                    }
                    let mut v = 0usize;
                    for i in 0..nb {
                        // SAFETY: `pos + i < end <= src_len`.
                        v |= (unsafe { *src_ptr.add(pos + i) } as usize) << (i * 8);
                    }
                    pos = end;
                    v.checked_add(1)
                        .ok_or(CompressError::Corrupt("Snappy literal length overflow"))?
                };
                if lit_len <= 16 && pos + 16 <= src_len && out_pos + 16 <= expected {
                    // SAFETY: Both `src[pos..pos+16]` and `dst[out_pos..out_pos+16]` are in bounds.
                    unsafe {
                        core::ptr::copy_nonoverlapping(src_ptr.add(pos), dst_base.add(out_pos), 16);
                    }
                    pos += lit_len;
                    out_pos += lit_len;
                } else {
                    let Some(lit_end) = pos.checked_add(lit_len) else {
                        return Err(CompressError::Corrupt("Snappy literal slice overflow"));
                    };
                    if lit_end > src_len {
                        return Err(CompressError::Corrupt("truncated Snappy literal bytes"));
                    }
                    let Some(next_out) = out_pos.checked_add(lit_len) else {
                        return Err(CompressError::Corrupt("Snappy output overflow"));
                    };
                    if next_out > expected {
                        return Err(CompressError::Corrupt(
                            "Snappy literal exceeds uncompressed length",
                        ));
                    }
                    // SAFETY: `pos..lit_end <= src_len` and `out_pos..next_out <= expected`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src_ptr.add(pos),
                            dst_base.add(out_pos),
                            lit_len,
                        );
                    }
                    pos = lit_end;
                    out_pos = next_out;
                }
            }
            1 => {
                // Copy with 1-byte offset (len in 4..=11)
                let len = (((tag >> 2) & 0x07) as usize) + 4;
                if pos >= src_len {
                    return Err(CompressError::Corrupt(
                        "truncated Snappy 1-byte copy offset",
                    ));
                }
                // SAFETY: `pos < src_len` verified above.
                let lo = unsafe { *src_ptr.add(pos) } as usize;
                pos += 1;
                let offset = (((tag >> 5) as usize) << 8) | lo;
                // SAFETY: `dst_base` has capacity >= `expected` and `..out_pos` is initialized.
                unsafe { copy_match_raw(dst_base, &mut out_pos, offset, len, expected)? };
            }
            2 => {
                // Copy with 2-byte offset (len in 1..=64)
                let len = ((tag >> 2) as usize) + 1;
                if pos + 2 > src_len {
                    return Err(CompressError::Corrupt(
                        "truncated Snappy 2-byte copy offset",
                    ));
                }
                // SAFETY: `pos + 2 <= src_len` verified above.
                let offset = unsafe {
                    u16::from_le(core::ptr::read_unaligned(src_ptr.add(pos).cast::<u16>())) as usize
                };
                pos += 2;
                // SAFETY: `dst_base` has capacity >= `expected` and `..out_pos` is initialized.
                unsafe { copy_match_raw(dst_base, &mut out_pos, offset, len, expected)? };
            }
            _ => {
                // Copy with 4-byte offset (len in 1..=64)
                let len = ((tag >> 2) as usize) + 1;
                if pos + 4 > src_len {
                    return Err(CompressError::Corrupt(
                        "truncated Snappy 4-byte copy offset",
                    ));
                }
                // SAFETY: `pos + 4 <= src_len` verified above.
                let offset = unsafe {
                    u32::from_le(core::ptr::read_unaligned(src_ptr.add(pos).cast::<u32>())) as usize
                };
                pos += 4;
                // SAFETY: `dst_base` has capacity >= `expected` and `..out_pos` is initialized.
                unsafe { copy_match_raw(dst_base, &mut out_pos, offset, len, expected)? };
            }
        }
    }

    if out_pos != expected {
        return Err(CompressError::Corrupt(
            "Snappy decompressed length mismatch",
        ));
    }
    // SAFETY: Every byte in `0..expected` has been initialized and `out.capacity() >= expected`.
    unsafe {
        out.set_len(expected);
    }
    Ok(())
}

/// Decompresses an `LZ4_RAW` block into `out`, verifying `expected_len <= max_bytes`.
pub fn decompress_lz4_raw(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    if expected_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    out.clear();
    if out.capacity() < expected_len {
        out.try_reserve(expected_len)
            .map_err(|_| CompressError::OutOfMemory)?;
    }
    if expected_len == 0 {
        if src.is_empty() {
            return Ok(());
        }
        return Err(CompressError::Corrupt("non-empty LZ4_RAW for 0-byte page"));
    }

    let src_len = src.len();
    let src_ptr = src.as_ptr();
    let dst_base = out.as_mut_ptr();
    let mut pos = 0usize;
    let mut out_pos = 0usize;

    while pos < src_len {
        // SAFETY: `pos < src_len` checked by loop condition.
        let token = unsafe { *src_ptr.add(pos) };
        pos += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if pos >= src_len {
                    return Err(CompressError::Corrupt("truncated LZ4_RAW literal length"));
                }
                // SAFETY: `pos < src_len` verified above.
                let extra = unsafe { *src_ptr.add(pos) };
                pos += 1;
                lit_len = lit_len
                    .checked_add(extra as usize)
                    .ok_or(CompressError::Corrupt("LZ4_RAW literal length overflow"))?;
                if lit_len > expected_len {
                    return Err(CompressError::Corrupt("LZ4_RAW literal exceeds output"));
                }
                if extra != 255 {
                    break;
                }
            }
        }
        let lit_end = pos
            .checked_add(lit_len)
            .ok_or(CompressError::Corrupt("LZ4_RAW literal slice overflow"))?;
        if lit_end > src_len {
            return Err(CompressError::Corrupt("truncated LZ4_RAW literals"));
        }
        let next_out = out_pos
            .checked_add(lit_len)
            .ok_or(CompressError::Corrupt("LZ4_RAW output overflow"))?;
        if next_out > expected_len {
            return Err(CompressError::Corrupt(
                "LZ4_RAW literals exceed uncompressed size",
            ));
        }
        // SAFETY: `pos..lit_end <= src_len` and `out_pos..next_out <= expected_len`.
        unsafe {
            core::ptr::copy_nonoverlapping(src_ptr.add(pos), dst_base.add(out_pos), lit_len);
        }
        pos = lit_end;
        out_pos = next_out;

        // The final sequence in an LZ4 block ends right after its literal run.
        if pos == src_len {
            break;
        }

        if pos + 2 > src_len {
            return Err(CompressError::Corrupt("truncated LZ4_RAW match offset"));
        }
        // SAFETY: `pos + 2 <= src_len` verified above.
        let offset = unsafe {
            u16::from_le(core::ptr::read_unaligned(src_ptr.add(pos).cast::<u16>())) as usize
        };
        pos += 2;

        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            loop {
                if pos >= src_len {
                    return Err(CompressError::Corrupt("truncated LZ4_RAW match length"));
                }
                // SAFETY: `pos < src_len` verified above.
                let extra = unsafe { *src_ptr.add(pos) };
                pos += 1;
                match_len = match_len
                    .checked_add(extra as usize)
                    .ok_or(CompressError::Corrupt("LZ4_RAW match length overflow"))?;
                if match_len > expected_len {
                    return Err(CompressError::Corrupt("LZ4_RAW match exceeds output"));
                }
                if extra != 255 {
                    break;
                }
            }
        }
        // SAFETY: `dst_base` has capacity >= `expected_len` and `..out_pos` is initialized.
        unsafe { copy_match_raw(dst_base, &mut out_pos, offset, match_len, expected_len)? };
    }

    if out_pos != expected_len {
        return Err(CompressError::Corrupt(
            "LZ4_RAW decompressed length mismatch",
        ));
    }
    // SAFETY: Every byte in `0..expected_len` has been initialized and capacity >= `expected_len`.
    unsafe {
        out.set_len(expected_len);
    }
    Ok(())
}

/// Computes IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`) for RFC 1952 Gzip trailer verification.
#[cfg(all(feature = "fmt-parquet", any(target_family = "wasm", miri, test)))]
fn crc32_ieee(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut tbl = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut j = 0;
            while j < 8 {
                c = if (c & 1) != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                j += 1;
            }
            tbl[i] = c;
            i += 1;
        }
        tbl
    };
    let mut crc = !0u32;
    for &b in data {
        crc = TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Strips an RFC 1952 Gzip header and 8-byte trailer, returning `(deflate_stream, crc32, isize)`.
#[cfg(all(feature = "fmt-parquet", any(target_family = "wasm", miri, test)))]
fn strip_gzip_wrapper(src: &[u8]) -> Result<(&[u8], u32, u32), CompressError> {
    if src.len() < 18 || src[0] != 0x1F || src[1] != 0x8B || src[2] != 8 {
        return Err(CompressError::Corrupt("invalid Gzip header"));
    }
    let flg = src[3];
    if (flg & 0xE0) != 0 {
        return Err(CompressError::Corrupt("invalid Gzip reserved flags"));
    }
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        let xlen_bytes = src
            .get(pos..pos + 2)
            .ok_or(CompressError::Corrupt("truncated Gzip FEXTRA length"))?;
        let xlen = u16::from_le_bytes([xlen_bytes[0], xlen_bytes[1]]) as usize;
        pos = pos
            .checked_add(2 + xlen)
            .ok_or(CompressError::Corrupt("Gzip FEXTRA overflow"))?;
    }
    if (flg & 0x08) != 0 {
        while *src
            .get(pos)
            .ok_or(CompressError::Corrupt("unterminated Gzip FNAME"))?
            != 0
        {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        while *src
            .get(pos)
            .ok_or(CompressError::Corrupt("unterminated Gzip FCOMMENT"))?
            != 0
        {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        pos = pos
            .checked_add(2)
            .ok_or(CompressError::Corrupt("Gzip FHCRC overflow"))?;
    }
    if pos + 8 > src.len() {
        return Err(CompressError::Corrupt("truncated Gzip stream"));
    }
    let trailer = &src[src.len() - 8..];
    let crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let isize_val = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    Ok((&src[pos..src.len() - 8], crc, isize_val))
}

#[cfg(all(feature = "fmt-parquet", any(target_family = "wasm", miri, test)))]
fn decompress_gzip_portable(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    if expected_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    let (deflate, expected_crc, expected_isize) = strip_gzip_wrapper(src)?;
    let limit = expected_len.min(max_bytes);
    let decoded = miniz_oxide::inflate::decompress_to_vec_with_limit(deflate, limit)
        .map_err(|_| CompressError::Corrupt("Gzip inflate failed"))?;
    if decoded.len() != expected_len || (decoded.len() as u32) != expected_isize {
        return Err(CompressError::Corrupt("Gzip decompressed length mismatch"));
    }
    if crc32_ieee(&decoded) != expected_crc {
        return Err(CompressError::Corrupt("Gzip CRC32 mismatch"));
    }
    *out = decoded;
    Ok(())
}

/// Decompresses a Gzip block into `out`, using `zlib-rs` on native targets and `miniz_oxide` on
/// WebAssembly / Miri.
pub fn decompress_gzip(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    if expected_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    #[cfg(feature = "fmt-parquet")]
    {
        #[cfg(all(not(target_family = "wasm"), not(miri)))]
        {
            out.clear();
            out.try_reserve_exact(expected_len)
                .map_err(|_| CompressError::OutOfMemory)?;
            out.resize(expected_len, 0);
            let (written, rc) = zlib_rs::decompress_slice(
                out,
                src,
                zlib_rs::InflateConfig {
                    window_bits: 16 + 15,
                },
            );
            if rc != zlib_rs::ReturnCode::Ok || written.len() != expected_len {
                return Err(CompressError::Corrupt("Gzip decompression failed"));
            }
            Ok(())
        }
        #[cfg(any(target_family = "wasm", miri))]
        {
            decompress_gzip_portable(src, expected_len, out, max_bytes)
        }
    }
    #[cfg(not(feature = "fmt-parquet"))]
    {
        let _ = (src, out);
        Err(CompressError::Unsupported(
            "Gzip decompression requires the `fmt-parquet` feature",
        ))
    }
}

/// Verifies that every RFC 8878 Zstandard frame in `src` (including `Single_Segment` frames and
/// concatenated multi-frame streams) does not request a window larger than `1 << window_log_max`
/// bytes (closing window-bomb DoS across both C `zstd` and `ruzstd`).
#[cfg(feature = "fmt-parquet")]
fn check_zstd_frame_window_limit(src: &[u8], window_log_max: u32) -> Result<(), CompressError> {
    const ZSTD_MAGIC: u32 = 0xFD2F_B528;
    const SKIPPABLE_MAGIC_MASK: u32 = 0xFFFF_FFF0;
    const SKIPPABLE_MAGIC_BASE: u32 = 0x184D_2A50;

    let max_window = 1u64.checked_shl(window_log_max).unwrap_or(u64::MAX);
    let mut pos = 0usize;
    let mut saw_zstd_frame = false;
    while pos < src.len() {
        if pos + 4 > src.len() {
            return Err(CompressError::Corrupt("truncated Zstd frame"));
        }
        let magic = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        if (magic & SKIPPABLE_MAGIC_MASK) == SKIPPABLE_MAGIC_BASE {
            if pos + 8 > src.len() {
                return Err(CompressError::Corrupt("truncated Zstd skippable frame"));
            }
            let frame_sz =
                u32::from_le_bytes([src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]])
                    as usize;
            pos = pos
                .checked_add(8)
                .and_then(|p| p.checked_add(frame_sz))
                .ok_or(CompressError::Corrupt("Zstd skippable frame overflow"))?;
            if pos > src.len() {
                return Err(CompressError::Corrupt("truncated Zstd skippable frame"));
            }
            continue;
        }
        if magic != ZSTD_MAGIC {
            return Err(CompressError::Corrupt("invalid Zstd frame magic"));
        }
        let &fhd = src
            .get(pos + 4)
            .ok_or(CompressError::Corrupt("truncated Zstd frame header"))?;
        let fcs_flag = fhd >> 6;
        let single_segment = (fhd & 0x20) != 0;
        let has_checksum = (fhd & 0x04) != 0;
        let dict_id_len = match fhd & 0x03 {
            0 => 0usize,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        let mut cursor = pos + 5;
        if !single_segment {
            let &wd = src
                .get(cursor)
                .ok_or(CompressError::Corrupt("truncated Zstd window descriptor"))?;
            cursor += 1;
            let exponent = u32::from(wd >> 3);
            let mantissa = u64::from(wd & 0x07);
            let window_log = 10u32 + exponent;
            let Some(window_base) = 1u64.checked_shl(window_log) else {
                return Err(CompressError::Corrupt("Zstd window size exceeds limit"));
            };
            let window_size =
                window_base.saturating_add((window_base >> 3).saturating_mul(mantissa));
            if window_size > max_window {
                return Err(CompressError::Corrupt("Zstd window size exceeds limit"));
            }
        }
        cursor = cursor
            .checked_add(dict_id_len)
            .ok_or(CompressError::Corrupt("Zstd frame header overflow"))?;
        if cursor > src.len() {
            return Err(CompressError::Corrupt("truncated Zstd frame header"));
        }
        // RFC 8878 §3.1.1.1.1.2 `FCS_Field_Size`.
        let fcs_len = match (fcs_flag, single_segment) {
            (0, false) => 0usize,
            (0, true) => 1,
            (1, _) => 2,
            (2, _) => 4,
            _ => 8,
        };
        let fcs_end = cursor
            .checked_add(fcs_len)
            .ok_or(CompressError::Corrupt("Zstd frame header overflow"))?;
        if fcs_end > src.len() {
            return Err(CompressError::Corrupt("truncated Zstd frame content size"));
        }
        if single_segment {
            let fcs: u64 = match fcs_len {
                1 => u64::from(src[cursor]),
                2 => u64::from(u16::from_le_bytes([src[cursor], src[cursor + 1]])) + 256,
                4 => u64::from(u32::from_le_bytes([
                    src[cursor],
                    src[cursor + 1],
                    src[cursor + 2],
                    src[cursor + 3],
                ])),
                _ => u64::from_le_bytes([
                    src[cursor],
                    src[cursor + 1],
                    src[cursor + 2],
                    src[cursor + 3],
                    src[cursor + 4],
                    src[cursor + 5],
                    src[cursor + 6],
                    src[cursor + 7],
                ]),
            };
            if fcs > max_window {
                return Err(CompressError::Corrupt("Zstd window size exceeds limit"));
            }
        }
        cursor = fcs_end;

        // Walk blocks so subsequent concatenated frames in multi-frame streams are validated too.
        loop {
            if cursor + 3 > src.len() {
                return Err(CompressError::Corrupt("truncated Zstd block header"));
            }
            let hdr = u32::from(src[cursor])
                | (u32::from(src[cursor + 1]) << 8)
                | (u32::from(src[cursor + 2]) << 16);
            cursor += 3;
            let last_block = (hdr & 1) != 0;
            let block_type = (hdr >> 1) & 3;
            let block_size = (hdr >> 3) as usize;
            let payload_len = match block_type {
                0 | 2 => block_size,
                1 => 1,
                _ => return Err(CompressError::Corrupt("reserved Zstd block type")),
            };
            cursor = cursor
                .checked_add(payload_len)
                .ok_or(CompressError::Corrupt("Zstd block size overflow"))?;
            if cursor > src.len() {
                return Err(CompressError::Corrupt("truncated Zstd block payload"));
            }
            if last_block {
                break;
            }
        }
        if has_checksum {
            cursor = cursor
                .checked_add(4)
                .ok_or(CompressError::Corrupt("Zstd checksum overflow"))?;
            if cursor > src.len() {
                return Err(CompressError::Corrupt("truncated Zstd content checksum"));
            }
        }
        saw_zstd_frame = true;
        pos = cursor;
    }
    if saw_zstd_frame {
        Ok(())
    } else {
        Err(CompressError::Corrupt("truncated Zstd frame"))
    }
}

/// Decompresses a Zstandard frame into `out` enforcing [`DEFAULT_ZSTD_WINDOW_LOG_MAX`] (`25` =>
/// `32 MiB` max window) and `expected_len <= max_bytes`.
pub fn decompress_zstd(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    decompress_zstd_with_window_log_max(
        src,
        expected_len,
        out,
        max_bytes,
        DEFAULT_ZSTD_WINDOW_LOG_MAX,
    )
}

/// Decompresses a Zstandard frame into `out` with an explicit `window_log_max` cap.
pub fn decompress_zstd_with_window_log_max(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
    window_log_max: u32,
) -> Result<(), CompressError> {
    if expected_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    #[cfg(feature = "fmt-parquet")]
    {
        check_zstd_frame_window_limit(src, window_log_max)?;
        out.clear();
        out.try_reserve_exact(expected_len)
            .map_err(|_| CompressError::OutOfMemory)?;
        out.resize(expected_len, 0);

        #[cfg(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri)))]
        {
            let mut dec = zstd::bulk::Decompressor::new()
                .map_err(|_| CompressError::Corrupt("Zstd decompressor init failed"))?;
            dec.window_log_max(window_log_max)
                .map_err(|_| CompressError::Corrupt("Zstd window_log_max rejected"))?;
            let written = dec
                .decompress_to_buffer(src, out)
                .map_err(|_| CompressError::Corrupt("Zstd decompression failed"))?;
            if written != expected_len {
                return Err(CompressError::Corrupt("Zstd decompressed length mismatch"));
            }
            Ok(())
        }
        #[cfg(not(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri))))]
        {
            let mut decoder = ruzstd::decoding::FrameDecoder::new();
            let written = decoder
                .decode_all(src, out)
                .map_err(|_| CompressError::Corrupt("ruzstd decompression failed"))?;
            if written != expected_len {
                return Err(CompressError::Corrupt(
                    "ruzstd decompressed length mismatch",
                ));
            }
            Ok(())
        }
    }
    #[cfg(not(feature = "fmt-parquet"))]
    {
        let _ = (src, out, window_log_max);
        Err(CompressError::Unsupported(
            "Zstd decompression requires the `fmt-parquet` feature",
        ))
    }
}

/// Reusable block decompressor holding a persistent Zstandard decompression context
/// (`window_log_max(25)` = 32 MiB) when native C `zstd` is enabled, avoiding per-page context
/// allocation across multi-page streams.
#[derive(Default)]
pub struct BlockDecompressor {
    #[cfg(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri)))]
    zstd_ctx: Option<zstd::bulk::Decompressor<'static>>,
}

impl fmt::Debug for BlockDecompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockDecompressor").finish()
    }
}

impl BlockDecompressor {
    /// Creates a new reusable [`BlockDecompressor`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            #[cfg(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri)))]
            zstd_ctx: None,
        }
    }

    /// Decompresses a Zstandard frame reusing the cached decompression context with
    /// [`DEFAULT_ZSTD_WINDOW_LOG_MAX`] (`25` => `32 MiB`) enforced.
    pub fn decompress_zstd(
        &mut self,
        src: &[u8],
        expected_len: usize,
        out: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<(), CompressError> {
        #[cfg(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri)))]
        {
            if expected_len > max_bytes {
                return Err(CompressError::OutOfMemory);
            }
            check_zstd_frame_window_limit(src, DEFAULT_ZSTD_WINDOW_LOG_MAX)?;
            out.clear();
            out.try_reserve_exact(expected_len)
                .map_err(|_| CompressError::OutOfMemory)?;
            out.resize(expected_len, 0);
            let dec = match self.zstd_ctx.as_mut() {
                Some(d) => d,
                None => {
                    let mut d = zstd::bulk::Decompressor::new()
                        .map_err(|_| CompressError::Corrupt("Zstd decompressor init failed"))?;
                    d.window_log_max(DEFAULT_ZSTD_WINDOW_LOG_MAX)
                        .map_err(|_| CompressError::Corrupt("Zstd window_log_max rejected"))?;
                    self.zstd_ctx.insert(d)
                }
            };
            let written = dec
                .decompress_to_buffer(src, out)
                .map_err(|_| CompressError::Corrupt("Zstd decompression failed"))?;
            if written != expected_len {
                return Err(CompressError::Corrupt("Zstd decompressed length mismatch"));
            }
            Ok(())
        }
        #[cfg(not(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri))))]
        {
            decompress_zstd(src, expected_len, out, max_bytes)
        }
    }

    /// Decompresses a block payload into `out` according to `codec`, reusing cached decoder state.
    pub fn decompress_block(
        &mut self,
        codec: Codec,
        src: &[u8],
        expected_uncompressed_len: usize,
        out: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<(), CompressError> {
        match codec {
            Codec::Zstd => self.decompress_zstd(src, expected_uncompressed_len, out, max_bytes),
            other => decompress_block(other, src, expected_uncompressed_len, out, max_bytes),
        }
    }
}

/// Decompresses a block payload into `out` according to `codec`, enforcing `max_bytes`.
pub fn decompress_block(
    codec: Codec,
    src: &[u8],
    expected_uncompressed_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    if expected_uncompressed_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    match codec {
        Codec::Uncompressed => {
            if src.len() != expected_uncompressed_len {
                return Err(CompressError::Corrupt("uncompressed block length mismatch"));
            }
            out.clear();
            out.try_reserve_exact(src.len())
                .map_err(|_| CompressError::OutOfMemory)?;
            out.extend_from_slice(src);
            Ok(())
        }
        Codec::Snappy => {
            decompress_snappy(src, out, max_bytes)?;
            if out.len() != expected_uncompressed_len {
                return Err(CompressError::Corrupt("Snappy block length mismatch"));
            }
            Ok(())
        }
        Codec::Lz4Raw => decompress_lz4_raw(src, expected_uncompressed_len, out, max_bytes),
        Codec::Gzip => decompress_gzip(src, expected_uncompressed_len, out, max_bytes),
        Codec::Zstd => decompress_zstd(src, expected_uncompressed_len, out, max_bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snappy_literals_and_overlapping_copies() {
        let mut encoded = Vec::new();
        encoded.push(20);
        encoded.push(8);
        encoded.extend_from_slice(b"abc");
        encoded.push(21);
        encoded.push(3);
        encoded.push(30);
        encoded.extend_from_slice(&1u16.to_le_bytes());

        let mut out = Vec::new();
        decompress_snappy(&encoded, &mut out, 1024).unwrap();
        assert_eq!(&out, b"abcabcabcabccccccccc");

        assert_eq!(
            decompress_snappy(&encoded, &mut out, 19),
            Err(CompressError::OutOfMemory)
        );
    }

    #[test]
    fn lz4_raw_literals_and_overlap_rle() {
        let mut encoded = Vec::new();
        encoded.push(0x44);
        encoded.extend_from_slice(b"abcd");
        encoded.extend_from_slice(&4u16.to_le_bytes());
        encoded.push(0x1F);
        encoded.push(b'Z');
        encoded.extend_from_slice(&1u16.to_le_bytes());
        encoded.push(0);
        encoded.push(0x20);
        encoded.extend_from_slice(b"!!");

        let mut out = Vec::new();
        decompress_lz4_raw(&encoded, 34, &mut out, 1024).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(b"abcdabcdabcd");
        expected.extend_from_slice(&[b'Z'; 20]);
        expected.extend_from_slice(b"!!");
        assert_eq!(out, expected);

        assert_eq!(
            decompress_lz4_raw(&encoded, 34, &mut out, 33),
            Err(CompressError::OutOfMemory)
        );
    }

    #[test]
    fn corrupt_inputs_fail_safely() {
        let mut out = Vec::new();
        let bad_snappy: &[&[u8]] = &[
            b"",
            &[0x80, 0x80, 0x80, 0x80, 0x80],
            &[10, 0x01, 0x00],
            &[10, 0x00, b'a', 0x01, 0x05],
            &[4, 0xF0, 0x01],
            &[2, 0x08, b'a', b'b', b'c'],
            &[10, 0x00, b'a'],
        ];
        for &inp in bad_snappy {
            assert!(decompress_snappy(inp, &mut out, 1024).is_err());
        }

        let bad_lz4: &[&[u8]] = &[
            &[0x50, b'a', b'b'],
            &[0x10, b'a', 0x00, 0x00],
            &[0x10, b'a', 0x05, 0x00],
            &[0xF0, 0xFF],
            &[0x1F, b'a', 0x01, 0x00],
        ];
        for &inp in bad_lz4 {
            assert!(decompress_lz4_raw(inp, 16, &mut out, 1024).is_err());
        }

        assert!(decompress_gzip(b"not gzip", 10, &mut out, 1024).is_err());
        assert!(decompress_zstd(b"not zstd", 10, &mut out, 1024).is_err());
    }

    #[cfg(feature = "fmt-parquet")]
    #[test]
    fn gzip_wrapper_parses_optional_headers_and_verifies_trailer() {
        use alloc::vec;
        let mut gz = vec![0x1F, 0x8B, 8, 0x1E, 0, 0, 0, 0, 0, 255];
        gz.extend_from_slice(&[2, 0, b'x', b'y']);
        gz.extend_from_slice(b"file.bin\0");
        gz.extend_from_slice(b"comment\0");
        gz.extend_from_slice(&[0x12, 0x34]);
        gz.extend_from_slice(b"DEFLATE");
        gz.extend_from_slice(&[0u8; 8]);
        assert_eq!(strip_gzip_wrapper(&gz).unwrap().0, b"DEFLATE");

        let payload = b"hello";
        let crc = crc32_ieee(payload);
        let mut valid_gz = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
        valid_gz.push(0x01);
        valid_gz.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        valid_gz.extend_from_slice(&(!(payload.len() as u16)).to_le_bytes());
        valid_gz.extend_from_slice(payload);
        valid_gz.extend_from_slice(&crc.to_le_bytes());
        valid_gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());

        let mut out = Vec::new();
        decompress_gzip(&valid_gz, payload.len(), &mut out, 1024).unwrap();
        assert_eq!(&out, payload);
        decompress_gzip_portable(&valid_gz, payload.len(), &mut out, 1024).unwrap();
        assert_eq!(&out, payload);

        let mut bad_crc = valid_gz.clone();
        let n = bad_crc.len();
        bad_crc[n - 8] ^= 0xFF;
        assert!(decompress_gzip(&bad_crc, payload.len(), &mut out, 1024).is_err());
        assert!(decompress_gzip_portable(&bad_crc, payload.len(), &mut out, 1024).is_err());

        let mut bad_isize = valid_gz;
        bad_isize[n - 4] ^= 0x01;
        assert!(decompress_gzip(&bad_isize, payload.len(), &mut out, 1024).is_err());
        assert!(decompress_gzip_portable(&bad_isize, payload.len(), &mut out, 1024).is_err());
    }

    #[cfg(feature = "fmt-parquet")]
    #[test]
    fn zstd_window_bomb_exceeding_32_mib_is_rejected() {
        // Construct a valid RFC 8878 Zstd frame containing raw literal "hello" whose
        // Window_Descriptor demands a 64 MiB window (exponent = 16 -> window_log = 26).
        let mut frame = Vec::new();
        frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes()); // Zstd magic
        frame.push(0x00); // FHD: single_segment = 0, no dict, no FCS, no checksum
        frame.push(16u8 << 3); // Window_Descriptor: exponent=16, mantissa=0 => 1 << 26 (64 MiB)
        // Block_Header (24-bit LE): Last_Block=1, Block_Type=0 (Raw), Block_Size=5 -> (5 << 3) | 1 = 41
        let blk_hdr: u32 = (5 << 3) | 1;
        frame.push((blk_hdr & 0xFF) as u8);
        frame.push(((blk_hdr >> 8) & 0xFF) as u8);
        frame.push(((blk_hdr >> 16) & 0xFF) as u8);
        frame.extend_from_slice(b"hello");

        let mut out = Vec::new();
        // Default `window_log_max(25)` (32 MiB) MUST reject the 64 MiB window frame.
        assert_eq!(
            decompress_zstd(&frame, 5, &mut out, 1024),
            Err(CompressError::Corrupt("Zstd window size exceeds limit"))
        );
        // Under native C `zstd` (non-Miri), verify the exact frame decompresses cleanly when
        // window_log_max is raised to 26 (skip under Miri/ruzstd to avoid allocating a 64 MiB
        // ring buffer in Miri).
        #[cfg(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri)))]
        {
            decompress_zstd_with_window_log_max(&frame, 5, &mut out, 1024, 26).unwrap();
            assert_eq!(&out, b"hello");
        }
        // A valid frame within the 32 MiB window cap (window_log = 10 -> 1 KiB) always succeeds.
        let mut small_frame = frame.clone();
        small_frame[5] = 0; // exponent = 0 => 1 << 10 = 1 KiB
        decompress_zstd(&small_frame, 5, &mut out, 1024).unwrap();
        assert_eq!(&out, b"hello");

        // Multi-frame stream: benign 1 KiB Frame 1 followed by 64 MiB Frame 2 must be rejected.
        let mut multi_frame = small_frame;
        multi_frame.extend_from_slice(&frame);
        assert_eq!(
            decompress_zstd(&multi_frame, 10, &mut out, 1024),
            Err(CompressError::Corrupt("Zstd window size exceeds limit"))
        );
    }

    #[cfg(feature = "fmt-parquet")]
    #[test]
    fn zstd_single_segment_window_exceeding_32_mib_is_rejected() {
        // RFC 8878 Single_Segment=1, FCS_Flag=2 (4-byte FCS) claiming 64 MiB uncompressed size.
        let mut frame_4b = Vec::new();
        frame_4b.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        frame_4b.push(0x80 | 0x20); // fcs_flag = 2 (4 bytes), single_segment = 1
        frame_4b.extend_from_slice(&(64u32 * 1024 * 1024).to_le_bytes());
        let blk_hdr: u32 = (5 << 3) | 1;
        frame_4b.extend_from_slice(&blk_hdr.to_le_bytes()[..3]);
        frame_4b.extend_from_slice(b"hello");

        let mut out = Vec::new();
        assert_eq!(
            decompress_zstd(&frame_4b, 5, &mut out, 1024),
            Err(CompressError::Corrupt("Zstd window size exceeds limit"))
        );

        // RFC 8878 Single_Segment=1, FCS_Flag=3 (8-byte FCS) claiming 64 MiB uncompressed size.
        let mut frame_8b = Vec::new();
        frame_8b.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        frame_8b.push(0xC0 | 0x20); // fcs_flag = 3 (8 bytes), single_segment = 1
        frame_8b.extend_from_slice(&(64u64 * 1024 * 1024).to_le_bytes());
        frame_8b.extend_from_slice(&blk_hdr.to_le_bytes()[..3]);
        frame_8b.extend_from_slice(b"hello");
        assert_eq!(
            decompress_zstd(&frame_8b, 5, &mut out, 1024),
            Err(CompressError::Corrupt("Zstd window size exceeds limit"))
        );

        // RFC 8878 2-byte FCS adds 256: raw 769 + 256 = 1025 > 1024 (window_log_max = 10).
        let mut frame_2b = Vec::new();
        frame_2b.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        frame_2b.push(0x40 | 0x20); // fcs_flag = 1 (2 bytes, +256), single_segment = 1
        frame_2b.extend_from_slice(&769u16.to_le_bytes());
        frame_2b.extend_from_slice(&blk_hdr.to_le_bytes()[..3]);
        frame_2b.extend_from_slice(b"hello");
        assert_eq!(
            decompress_zstd_with_window_log_max(&frame_2b, 5, &mut out, 2048, 10),
            Err(CompressError::Corrupt("Zstd window size exceeds limit"))
        );

        // Valid Single_Segment=1 frame with 1-byte FCS = 5 succeeds under default window cap.
        let mut valid_ss = Vec::new();
        valid_ss.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        valid_ss.push(0x20); // fcs_flag = 0, single_segment = 1 => 1-byte FCS
        valid_ss.push(5);
        valid_ss.extend_from_slice(&blk_hdr.to_le_bytes()[..3]);
        valid_ss.extend_from_slice(b"hello");
        decompress_zstd(&valid_ss, 5, &mut out, 1024).unwrap();
        assert_eq!(&out, b"hello");
    }
}
