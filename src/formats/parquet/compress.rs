//! Parquet page decompression codecs (`UNCOMPRESSED`, `SNAPPY`, `LZ4_RAW`, `GZIP`, `ZSTD`).
//!
//! Snappy and LZ4_RAW are implemented natively in `no_std` Rust with zero external
//! dependencies and strict bounds checks. Every codec enforces `expected_uncompressed_len <=
//! max_page_bytes` to block decompression / zip bombs.

use alloc::vec::Vec;

use super::ParquetError;
use super::thrift::CompressionCodec;

/// Default maximum allowed decompressed page size (256 MiB) to guard against decompression bombs.
pub const DEFAULT_MAX_PAGE_BYTES: usize = 256 * 1024 * 1024;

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
) -> Result<(), ParquetError> {
    let cur = *out_pos;
    if offset == 0 || offset > cur {
        return Err(ParquetError::Corrupt("back-reference offset out of bounds"));
    }
    let Some(new_pos) = cur.checked_add(len) else {
        return Err(ParquetError::Corrupt("decompressed size overflow"));
    };
    if new_pos > expected {
        return Err(ParquetError::Corrupt(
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
pub(crate) fn decompress_snappy(
    src: &[u8],
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
    let src_len = src.len();
    let mut pos = 0usize;
    let mut uncompressed_len = 0u32;
    let mut shift = 0u32;
    loop {
        let Some(&b) = src.get(pos) else {
            return Err(ParquetError::Corrupt("truncated Snappy length varint"));
        };
        pos += 1;
        if shift == 28 && (b & 0xF0) != 0 {
            return Err(ParquetError::Corrupt("Snappy length varint overflow"));
        }
        uncompressed_len |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift >= 35 {
            return Err(ParquetError::Corrupt("Snappy length varint too long"));
        }
    }
    let expected = uncompressed_len as usize;
    if expected > max_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    out.clear();
    if out.capacity() < expected {
        out.try_reserve(expected)
            .map_err(|_| ParquetError::OutOfMemory)?;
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
                        return Err(ParquetError::Corrupt("Snappy literal len overflow"));
                    };
                    if end > src_len {
                        return Err(ParquetError::Corrupt("truncated Snappy literal length"));
                    }
                    let mut v = 0usize;
                    for i in 0..nb {
                        // SAFETY: `pos + i < end <= src_len`.
                        v |= (unsafe { *src_ptr.add(pos + i) } as usize) << (i * 8);
                    }
                    pos = end;
                    v.checked_add(1)
                        .ok_or(ParquetError::Corrupt("Snappy literal length overflow"))?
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
                        return Err(ParquetError::Corrupt("Snappy literal slice overflow"));
                    };
                    if lit_end > src_len {
                        return Err(ParquetError::Corrupt("truncated Snappy literal bytes"));
                    }
                    let Some(next_out) = out_pos.checked_add(lit_len) else {
                        return Err(ParquetError::Corrupt("Snappy output overflow"));
                    };
                    if next_out > expected {
                        return Err(ParquetError::Corrupt(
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
                    return Err(ParquetError::Corrupt("truncated Snappy 1-byte copy offset"));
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
                    return Err(ParquetError::Corrupt("truncated Snappy 2-byte copy offset"));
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
                    return Err(ParquetError::Corrupt("truncated Snappy 4-byte copy offset"));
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
        return Err(ParquetError::Corrupt("Snappy decompressed length mismatch"));
    }
    // SAFETY: Every byte in `0..expected` has been initialized and `out.capacity() >= expected`.
    unsafe {
        out.set_len(expected);
    }
    Ok(())
}

/// Decompresses a Parquet `LZ4_RAW` block into `out`, verifying `expected_len <= max_bytes`.
pub(crate) fn decompress_lz4_raw(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    out.clear();
    if out.capacity() < expected_len {
        out.try_reserve(expected_len)
            .map_err(|_| ParquetError::OutOfMemory)?;
    }
    if expected_len == 0 {
        if src.is_empty() {
            return Ok(());
        }
        return Err(ParquetError::Corrupt("non-empty LZ4_RAW for 0-byte page"));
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
                    return Err(ParquetError::Corrupt("truncated LZ4_RAW literal length"));
                }
                // SAFETY: `pos < src_len` verified above.
                let extra = unsafe { *src_ptr.add(pos) };
                pos += 1;
                lit_len = lit_len
                    .checked_add(extra as usize)
                    .ok_or(ParquetError::Corrupt("LZ4_RAW literal length overflow"))?;
                if lit_len > expected_len {
                    return Err(ParquetError::Corrupt("LZ4_RAW literal exceeds output"));
                }
                if extra != 255 {
                    break;
                }
            }
        }
        let lit_end = pos
            .checked_add(lit_len)
            .ok_or(ParquetError::Corrupt("LZ4_RAW literal slice overflow"))?;
        if lit_end > src_len {
            return Err(ParquetError::Corrupt("truncated LZ4_RAW literals"));
        }
        let next_out = out_pos
            .checked_add(lit_len)
            .ok_or(ParquetError::Corrupt("LZ4_RAW output overflow"))?;
        if next_out > expected_len {
            return Err(ParquetError::Corrupt(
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
            return Err(ParquetError::Corrupt("truncated LZ4_RAW match offset"));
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
                    return Err(ParquetError::Corrupt("truncated LZ4_RAW match length"));
                }
                // SAFETY: `pos < src_len` verified above.
                let extra = unsafe { *src_ptr.add(pos) };
                pos += 1;
                match_len = match_len
                    .checked_add(extra as usize)
                    .ok_or(ParquetError::Corrupt("LZ4_RAW match length overflow"))?;
                if match_len > expected_len {
                    return Err(ParquetError::Corrupt("LZ4_RAW match exceeds output"));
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
        return Err(ParquetError::Corrupt(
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
#[cfg(any(target_family = "wasm", miri, test))]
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
#[cfg(any(target_family = "wasm", miri, test))]
fn strip_gzip_wrapper(src: &[u8]) -> Result<(&[u8], u32, u32), ParquetError> {
    if src.len() < 18 || src[0] != 0x1F || src[1] != 0x8B || src[2] != 8 {
        return Err(ParquetError::Corrupt("invalid Gzip header"));
    }
    let flg = src[3];
    if (flg & 0xE0) != 0 {
        return Err(ParquetError::Corrupt("invalid Gzip reserved flags"));
    }
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        // FEXTRA
        let xlen_bytes = src
            .get(pos..pos + 2)
            .ok_or(ParquetError::Corrupt("truncated Gzip FEXTRA length"))?;
        let xlen = u16::from_le_bytes([xlen_bytes[0], xlen_bytes[1]]) as usize;
        pos = pos
            .checked_add(2 + xlen)
            .ok_or(ParquetError::Corrupt("Gzip FEXTRA overflow"))?;
    }
    if (flg & 0x08) != 0 {
        // FNAME (NUL-terminated)
        while *src
            .get(pos)
            .ok_or(ParquetError::Corrupt("unterminated Gzip FNAME"))?
            != 0
        {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        // FCOMMENT (NUL-terminated)
        while *src
            .get(pos)
            .ok_or(ParquetError::Corrupt("unterminated Gzip FCOMMENT"))?
            != 0
        {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        // FHCRC
        pos = pos
            .checked_add(2)
            .ok_or(ParquetError::Corrupt("Gzip FHCRC overflow"))?;
    }
    if pos + 8 > src.len() {
        return Err(ParquetError::Corrupt("truncated Gzip stream"));
    }
    let trailer = &src[src.len() - 8..];
    let crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let isize_val = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    Ok((&src[pos..src.len() - 8], crc, isize_val))
}

#[cfg(any(target_family = "wasm", miri, test))]
fn decompress_gzip_portable(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    let (deflate, expected_crc, expected_isize) = strip_gzip_wrapper(src)?;
    let limit = expected_len.min(max_bytes);
    let decoded = miniz_oxide::inflate::decompress_to_vec_with_limit(deflate, limit)
        .map_err(|_| ParquetError::Corrupt("Gzip inflate failed"))?;
    if decoded.len() != expected_len || (decoded.len() as u32) != expected_isize {
        return Err(ParquetError::Corrupt("Gzip decompressed length mismatch"));
    }
    if crc32_ieee(&decoded) != expected_crc {
        return Err(ParquetError::Corrupt("Gzip CRC32 mismatch"));
    }
    *out = decoded;
    Ok(())
}

/// Decompresses a Gzip page into `out`, using `zlib-rs` on native targets and `miniz_oxide` on
/// WebAssembly / Miri.
pub(crate) fn decompress_gzip(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    #[cfg(all(not(target_family = "wasm"), not(miri)))]
    {
        out.clear();
        out.try_reserve_exact(expected_len)
            .map_err(|_| ParquetError::OutOfMemory)?;
        out.resize(expected_len, 0);
        let (written, rc) = zlib_rs::decompress_slice(
            out,
            src,
            zlib_rs::InflateConfig {
                window_bits: 16 + 15,
            },
        );
        if rc != zlib_rs::ReturnCode::Ok || written.len() != expected_len {
            return Err(ParquetError::Corrupt("Gzip decompression failed"));
        }
        Ok(())
    }
    #[cfg(any(target_family = "wasm", miri))]
    {
        decompress_gzip_portable(src, expected_len, out, max_bytes)
    }
}

/// Decompresses a Zstd page into `out`, using native C `zstd` when `fmt-parquet-zstd-c` is active
/// on native targets and pure-Rust `ruzstd` on `no_std` / WebAssembly / Miri.
pub(crate) fn decompress_zstd(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    out.clear();
    out.try_reserve_exact(expected_len)
        .map_err(|_| ParquetError::OutOfMemory)?;
    out.resize(expected_len, 0);

    #[cfg(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri)))]
    {
        let written = zstd::bulk::decompress_to_buffer(src, out)
            .map_err(|_| ParquetError::Corrupt("Zstd decompression failed"))?;
        if written != expected_len {
            return Err(ParquetError::Corrupt("Zstd decompressed length mismatch"));
        }
        Ok(())
    }
    #[cfg(not(all(feature = "fmt-parquet-zstd-c", not(target_family = "wasm"), not(miri))))]
    {
        let mut decoder = ruzstd::decoding::FrameDecoder::new();
        let written = decoder
            .decode_all(src, out)
            .map_err(|_| ParquetError::Corrupt("ruzstd decompression failed"))?;
        if written != expected_len {
            return Err(ParquetError::Corrupt("ruzstd decompressed length mismatch"));
        }
        Ok(())
    }
}

/// Decompresses a compressed Parquet page payload into `out` according to `codec`.
///
/// For `CompressionCodec::Uncompressed`, callers should borrow `src` directly to avoid copying;
/// calling this helper with `Uncompressed` copies `src` into `out` after verifying length bounds.
pub(crate) fn decompress_page(
    codec: CompressionCodec,
    src: &[u8],
    expected_uncompressed_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
    if expected_uncompressed_len > max_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    match codec {
        CompressionCodec::Uncompressed => {
            if src.len() != expected_uncompressed_len {
                return Err(ParquetError::Corrupt("uncompressed page length mismatch"));
            }
            out.clear();
            out.try_reserve_exact(src.len())
                .map_err(|_| ParquetError::OutOfMemory)?;
            out.extend_from_slice(src);
            Ok(())
        }
        CompressionCodec::Snappy => {
            decompress_snappy(src, out, max_bytes)?;
            if out.len() != expected_uncompressed_len {
                return Err(ParquetError::Corrupt("Snappy page length mismatch"));
            }
            Ok(())
        }
        CompressionCodec::Lz4Raw => {
            decompress_lz4_raw(src, expected_uncompressed_len, out, max_bytes)
        }
        CompressionCodec::Gzip => decompress_gzip(src, expected_uncompressed_len, out, max_bytes),
        CompressionCodec::Zstd => decompress_zstd(src, expected_uncompressed_len, out, max_bytes),
        CompressionCodec::Lzo => Err(ParquetError::Unsupported("LZO compression is unsupported")),
        CompressionCodec::Brotli => Err(ParquetError::Unsupported(
            "BROTLI compression is unsupported",
        )),
        CompressionCodec::Lz4 => Err(ParquetError::Unsupported(
            "legacy Hadoop LZ4 framing is unsupported (use LZ4_RAW)",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn snappy_literals_and_overlapping_copies() {
        // Encode: uncompressed_len = 20 ("abc" literal, then 1-byte copy offset=3 len=9 -> "abcabcabcabc",
        // then 2-byte copy offset=1 len=8 -> "cccccccc").
        // Wait: after "abc" + 9 bytes of "abc" = 12 bytes ("abcabcabcabc"), last byte is 'c'.
        // 8 copies at offset 1 -> 8 'c's -> total 20 bytes.
        let mut encoded = Vec::new();
        encoded.push(20); // varint length
        // Literal of 3 bytes: len_code = 2 -> tag = (2 << 2) | 0 = 8
        encoded.push(8);
        encoded.extend_from_slice(b"abc");
        // Copy 1-byte offset: len = 9 => ((len - 4) << 2) | 1 = (5 << 2) | 1 = 21, offset = 3
        encoded.push(21);
        encoded.push(3);
        // Copy 2-byte offset: len = 8 => ((8 - 1) << 2) | 2 = (7 << 2) | 2 = 30, offset = 1u16 LE
        encoded.push(30);
        encoded.extend_from_slice(&1u16.to_le_bytes());

        let mut out = Vec::new();
        decompress_snappy(&encoded, &mut out, 1024).unwrap();
        assert_eq!(&out, b"abcabcabcabccccccccc");

        // Zip-bomb limit enforced.
        assert_eq!(
            decompress_snappy(&encoded, &mut out, 19),
            Err(ParquetError::OutOfMemory)
        );
    }

    #[test]
    fn lz4_raw_literals_and_overlap_rle() {
        // Sequence 1: lit_len = 4 ("abcd"), match offset = 4, match_len = 8 ("abcdabcd") -> 12 bytes
        // Sequence 2: lit_len = 1 ("Z"), match offset = 1, match_len = 19 (15 + 4 -> extra 0) -> 20 bytes
        // Sequence 3 (final): lit_len = 2 ("!!") -> 34 bytes total
        let mut encoded = Vec::new();
        // Seq 1: token = (4 << 4) | (8 - 4) = 0x44
        encoded.push(0x44);
        encoded.extend_from_slice(b"abcd");
        encoded.extend_from_slice(&4u16.to_le_bytes());
        // Seq 2: token = (1 << 4) | 15 = 0x1F, lit "Z", offset = 1, extra = 0 (match_len = 19)
        encoded.push(0x1F);
        encoded.push(b'Z');
        encoded.extend_from_slice(&1u16.to_le_bytes());
        encoded.push(0);
        // Seq 3: token = (2 << 4) | 0 = 0x20, lit "!!"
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
            Err(ParquetError::OutOfMemory)
        );
    }

    #[test]
    fn corrupt_inputs_fail_safely() {
        let mut out = Vec::new();
        let bad_snappy: &[&[u8]] = &[
            b"",
            &[0x80, 0x80, 0x80, 0x80, 0x80], // varint overflow
            &[10, 0x01, 0x00],               // copy offset 0
            &[10, 0x00, b'a', 0x01, 0x05],   // copy offset > out.len()
            &[4, 0xF0, 0x01],                // truncated multi-byte literal len
            &[2, 0x08, b'a', b'b', b'c'],    // literal exceeds declared len
            &[10, 0x00, b'a'],               // short output
        ];
        for &inp in bad_snappy {
            assert!(decompress_snappy(inp, &mut out, 1024).is_err());
        }

        let bad_lz4: &[&[u8]] = &[
            &[0x50, b'a', b'b'],       // truncated literals
            &[0x10, b'a', 0x00, 0x00], // offset 0
            &[0x10, b'a', 0x05, 0x00], // offset > out.len()
            &[0xF0, 0xFF],             // truncated extra lit len
            &[0x1F, b'a', 0x01, 0x00], // truncated extra match len
        ];
        for &inp in bad_lz4 {
            assert!(decompress_lz4_raw(inp, 16, &mut out, 1024).is_err());
        }

        assert!(strip_gzip_wrapper(b"not gzip").is_err());
        assert!(decompress_gzip(b"not gzip", 10, &mut out, 1024).is_err());
        assert!(decompress_zstd(b"not zstd", 10, &mut out, 1024).is_err());
        assert!(matches!(
            decompress_page(CompressionCodec::Brotli, b"", 0, &mut out, 1024),
            Err(ParquetError::Unsupported(_))
        ));
        assert!(matches!(
            decompress_page(CompressionCodec::Lzo, b"", 0, &mut out, 1024),
            Err(ParquetError::Unsupported(_))
        ));
    }

    #[test]
    fn gzip_wrapper_parses_optional_headers_and_verifies_trailer() {
        let mut gz = vec![0x1F, 0x8B, 8, 0x1E, 0, 0, 0, 0, 0, 255];
        // FEXTRA (len 2)
        gz.extend_from_slice(&[2, 0, b'x', b'y']);
        // FNAME
        gz.extend_from_slice(b"file.bin\0");
        // FCOMMENT
        gz.extend_from_slice(b"comment\0");
        // FHCRC
        gz.extend_from_slice(&[0x12, 0x34]);
        // Deflate payload + 8-byte trailer
        gz.extend_from_slice(b"DEFLATE");
        gz.extend_from_slice(&[0u8; 8]);
        assert_eq!(strip_gzip_wrapper(&gz).unwrap().0, b"DEFLATE");

        // Build a valid stored-block RFC 1952 Gzip stream for `b"hello"`.
        let payload = b"hello";
        let crc = crc32_ieee(payload);
        let mut valid_gz = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
        // Final stored deflate block: BFINAL=1, BTYPE=00 -> 0x01, LEN=5, NLEN=!5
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

        // Corrupt CRC32 must fail cleanly.
        let mut bad_crc = valid_gz.clone();
        let n = bad_crc.len();
        bad_crc[n - 8] ^= 0xFF;
        assert!(decompress_gzip(&bad_crc, payload.len(), &mut out, 1024).is_err());
        assert!(decompress_gzip_portable(&bad_crc, payload.len(), &mut out, 1024).is_err());

        // Corrupt ISIZE must fail cleanly.
        let mut bad_isize = valid_gz;
        bad_isize[n - 4] ^= 0x01;
        assert!(decompress_gzip(&bad_isize, payload.len(), &mut out, 1024).is_err());
        assert!(decompress_gzip_portable(&bad_isize, payload.len(), &mut out, 1024).is_err());
    }
}
