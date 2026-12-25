//! `no_std + alloc` block decompression codecs (`UNCOMPRESSED`, `SNAPPY`, `LZ4_RAW`, `GZIP`, `ZSTD`).
//!
//! Snappy and LZ4_RAW are implemented natively in pure `no_std` Rust with zero external
//! dependencies and strict bounds checks. Gzip and Zstd are enabled when the corresponding
//! feature gates are active. Every codec enforces `expected_len <= max_bytes`, and Zstd
//! additionally enforces `window_log_max(25)` (32 MiB max window) across both C `zstd` and
//! pure-Rust `ruzstd` to block Zstd window-bomb DoS attacks.

#![cfg_attr(not(feature = "fmt-parquet"), allow(dead_code))]

use alloc::vec::Vec;
use core::fmt;

/// Default maximum allowed decompressed block/page size (`256 MiB`).
pub const DEFAULT_MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// Default maximum Zstandard window log (`25` => `32 MiB` window) guarding against window bombs.
pub(crate) const DEFAULT_ZSTD_WINDOW_LOG_MAX: u32 = 25;

/// Compression codec identifier shared across Layer-4 I/O and format readers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Codec {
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

/// Output capacity slack (`16` bytes) reserved past `expected` so 16-byte SIMD wild-copies in
/// Snappy and `LZ4_RAW` never write out of bounds.
const WILD_COPY_SLACK: usize = 16;

/// Periodic shuffle index LUT for overlapping back-references with `offset in 2..16`, reading
/// from the initialized 16-byte window `dst[cur - 16..cur]` (`cur >= 16`).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon", not(miri)),
    all(target_arch = "x86_64", not(miri)),
    test
))]
const PERIODIC_SHUFFLE_LUT: [[u8; 16]; 16] = {
    let mut lut = [[0u8; 16]; 16];
    let mut off = 2usize;
    while off < 16 {
        let base = 16 - off;
        let mut i = 0usize;
        while i < 16 {
            lut[off][i] = (base + (i % off)) as u8;
            i += 1;
        }
        off += 1;
    }
    lut
};

/// Largest multiple of `offset` fitting within a 16-byte SIMD store (`(16 / offset) * offset`).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon", not(miri)),
    all(target_arch = "x86_64", not(miri)),
    test
))]
const PERIODIC_STEP_LUT: [usize; 16] = {
    let mut steps = [1usize; 16];
    let mut off = 2usize;
    while off < 16 {
        steps[off] = (16 / off) * off;
        off += 1;
    }
    steps
};

fn prepare_out(
    out: &mut Vec<u8>,
    expected: usize,
    max_bytes: usize,
    resize: bool,
    slack: usize,
) -> Result<(), CompressError> {
    if expected > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    let cap = expected
        .checked_add(slack)
        .ok_or(CompressError::OutOfMemory)?;
    out.clear();
    if out.capacity() < cap {
        out.try_reserve_exact(cap)
            .map_err(|_| CompressError::OutOfMemory)?;
    }
    if resize {
        out.resize(expected, 0);
    }
    Ok(())
}

/// SIMD periodic-shuffle overlapping match copy for `offset in 2..16` and `cur >= 16`.
///
/// # Safety
/// - `cur >= 16`, `2 <= offset < 16`, `len >= 1`.
/// - `dst_base[..cur]` must be fully initialized.
/// - `dst_base` must be writable up to `cur + len + 15` bytes (`< expected + WILD_COPY_SLACK`).
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline(always)]
unsafe fn copy_match_periodic_neon(dst_base: *mut u8, cur: usize, offset: usize, len: usize) {
    use core::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
    // SAFETY: Preconditions guarantee `dst_base[cur - 16..cur]` is initialized and every 16-byte
    // store at `cur + written` (`written < len`) writes strictly within `cur + len + 15`.
    unsafe {
        let prev = vld1q_u8(dst_base.add(cur - 16));
        let mask = vld1q_u8(PERIODIC_SHUFFLE_LUT[offset].as_ptr());
        let pat = vqtbl1q_u8(prev, mask);
        let step = PERIODIC_STEP_LUT[offset];
        let mut written = 0usize;
        while written < len {
            vst1q_u8(dst_base.add(cur + written), pat);
            written += step;
        }
    }
}

/// SSSE3 periodic-shuffle overlapping match copy for `offset in 2..16` and `cur >= 16`.
///
/// # Safety
/// - Caller must verify CPU supports SSSE3.
/// - `cur >= 16`, `2 <= offset < 16`, `len >= 1`.
/// - `dst_base[..cur]` must be fully initialized.
/// - `dst_base` must be writable up to `cur + len + 15` bytes (`< expected + WILD_COPY_SLACK`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "ssse3")]
unsafe fn copy_match_periodic_ssse3(dst_base: *mut u8, cur: usize, offset: usize, len: usize) {
    use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128};
    // SAFETY: Preconditions guarantee SSSE3, `dst_base[cur - 16..cur]` initialized, and every
    // 16-byte store at `cur + written` (`written < len`) writes strictly within `cur + len + 15`.
    unsafe {
        let prev = _mm_loadu_si128(dst_base.add(cur - 16).cast::<__m128i>());
        let mask = _mm_loadu_si128(PERIODIC_SHUFFLE_LUT[offset].as_ptr().cast::<__m128i>());
        let pat = _mm_shuffle_epi8(prev, mask);
        let step = PERIODIC_STEP_LUT[offset];
        let mut written = 0usize;
        while written < len {
            _mm_storeu_si128(dst_base.add(cur + written).cast::<__m128i>(), pat);
            written += step;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
fn has_ssse3() -> bool {
    #[cfg(target_feature = "ssse3")]
    {
        true
    }
    #[cfg(not(target_feature = "ssse3"))]
    {
        matches!(
            crate::kern::detect_tier(),
            crate::kern::IsaTier::X86V2 | crate::kern::IsaTier::X86V3 | crate::kern::IsaTier::X86V4
        )
    }
}

/// Copies an overlapping or non-overlapping back-reference match of length `len` into
/// `dst_base[out_pos..out_pos + len]` from `dst_base[out_pos - offset..]`.
///
/// # Safety
/// - `dst_base` must point to a valid writable allocation of at least `expected + WILD_COPY_SLACK`
///   bytes.
/// - `dst_base[..out_pos]` must be fully initialized.
/// - `out_pos <= expected`.
#[inline(always)]
unsafe fn copy_match_raw(
    dst_base: *mut u8,
    out_pos: &mut usize,
    offset: usize,
    len: usize,
    expected: usize,
    #[cfg(all(target_arch = "x86_64", not(miri)))] ssse3: bool,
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
    if len == 0 {
        return Ok(());
    }

    // SAFETY: Caller guarantees `dst_base` is writable for `expected + 16` bytes and `..cur` is
    // initialized; bounds checks above guarantee `cur - offset < cur` and `new_pos <= expected`,
    // so every 16-byte wild-copy store at `cur + written` (`written < len`) ends at or before
    // `new_pos + 15 < expected + 16`.
    unsafe {
        if offset >= 16 {
            let (src, dst) = (dst_base.add(cur - offset), dst_base.add(cur));
            if len <= 16 {
                core::ptr::copy_nonoverlapping(src, dst, 16);
            } else {
                let mut written = 0usize;
                while written < len {
                    core::ptr::copy_nonoverlapping(src.add(written), dst.add(written), 16);
                    written += 16;
                }
            }
        } else if offset == 1 {
            let b = *dst_base.add(cur - 1);
            if len <= 16 {
                let splat = [b; 16];
                core::ptr::copy_nonoverlapping(splat.as_ptr(), dst_base.add(cur), 16);
            } else {
                core::ptr::write_bytes(dst_base.add(cur), b, len);
            }
        } else {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            if cur >= 16 {
                copy_match_periodic_neon(dst_base, cur, offset, len);
                *out_pos = new_pos;
                return Ok(());
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if ssse3 && cur >= 16 {
                copy_match_periodic_ssse3(dst_base, cur, offset, len);
                *out_pos = new_pos;
                return Ok(());
            }
            let mut written = len.min(offset);
            core::ptr::copy_nonoverlapping(dst_base.add(cur - offset), dst_base.add(cur), written);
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
) -> Result<(), CompressError> {
    let mut pos = 0usize;
    let (mut uncompressed_len, mut shift) = (0u32, 0u32);
    loop {
        let &b = src
            .get(pos)
            .ok_or(CompressError::Corrupt("truncated Snappy length varint"))?;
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
    prepare_out(out, expected, max_bytes, false, WILD_COPY_SLACK)?;

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let ssse3 = has_ssse3();

    let (src_len, src_ptr, dst_base) = (src.len(), src.as_ptr(), out.as_mut_ptr());
    let mut out_pos = 0usize;

    while pos < src_len {
        // SAFETY: `pos < src_len` is checked by the loop condition.
        let tag = unsafe { *src_ptr.add(pos) };
        pos += 1;
        let (len, offset) = match tag & 0x03 {
            0 => {
                let len_code = (tag >> 2) as usize;
                let lit_len = if len_code < 60 {
                    len_code + 1
                } else {
                    let nb = len_code - 59; // 1..=4
                    let end = pos
                        .checked_add(nb)
                        .filter(|&e| e <= src_len)
                        .ok_or(CompressError::Corrupt("truncated Snappy literal length"))?;
                    let mut v = 0usize;
                    for i in 0..nb {
                        // SAFETY: `pos + i < end <= src_len`.
                        v |= (unsafe { *src_ptr.add(pos + i) } as usize) << (i * 8);
                    }
                    pos = end;
                    v.checked_add(1)
                        .ok_or(CompressError::Corrupt("Snappy literal length overflow"))?
                };
                if lit_len <= 16 && src_len - pos >= 16 && expected - out_pos >= lit_len {
                    // SAFETY: `pos + 16 <= src_len` and `out_pos + 16 <= expected + 16`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(src_ptr.add(pos), dst_base.add(out_pos), 16);
                    }
                    pos += lit_len;
                    out_pos += lit_len;
                } else {
                    let lit_end = pos
                        .checked_add(lit_len)
                        .filter(|&e| e <= src_len)
                        .ok_or(CompressError::Corrupt("truncated Snappy literal bytes"))?;
                    let next_out = out_pos
                        .checked_add(lit_len)
                        .filter(|&e| e <= expected)
                        .ok_or(CompressError::Corrupt("Snappy literal exceeds output"))?;
                    // SAFETY: `pos..lit_end <= src_len` and `out_pos..next_out <= expected`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src_ptr.add(pos),
                            dst_base.add(out_pos),
                            lit_len,
                        );
                    }
                    (pos, out_pos) = (lit_end, next_out);
                }
                continue;
            }
            1 => {
                if pos >= src_len {
                    return Err(CompressError::Corrupt("truncated Snappy 1-byte offset"));
                }
                // SAFETY: `pos < src_len` verified above.
                let off = (((tag >> 5) as usize) << 8) | (unsafe { *src_ptr.add(pos) } as usize);
                pos += 1;
                ((((tag >> 2) & 0x07) as usize) + 4, off)
            }
            2 => {
                if pos + 2 > src_len {
                    return Err(CompressError::Corrupt("truncated Snappy 2-byte offset"));
                }
                // SAFETY: `pos + 2 <= src_len` verified above.
                let off = unsafe {
                    u16::from_le(core::ptr::read_unaligned(src_ptr.add(pos).cast::<u16>())) as usize
                };
                pos += 2;
                (((tag >> 2) as usize) + 1, off)
            }
            _ => {
                if pos + 4 > src_len {
                    return Err(CompressError::Corrupt("truncated Snappy 4-byte offset"));
                }
                // SAFETY: `pos + 4 <= src_len` verified above.
                let off = unsafe {
                    u32::from_le(core::ptr::read_unaligned(src_ptr.add(pos).cast::<u32>())) as usize
                };
                pos += 4;
                (((tag >> 2) as usize) + 1, off)
            }
        };
        // SAFETY: `dst_base` has capacity >= `expected + WILD_COPY_SLACK` and `..out_pos` is initialized.
        unsafe {
            copy_match_raw(
                dst_base,
                &mut out_pos,
                offset,
                len,
                expected,
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                ssse3,
            )?;
        }
    }

    if out_pos != expected {
        return Err(CompressError::Corrupt(
            "Snappy decompressed length mismatch",
        ));
    }
    // SAFETY: Every byte in `0..expected` has been initialized and `out.capacity() >= expected`.
    unsafe { out.set_len(expected) };
    Ok(())
}

#[inline]
fn read_lz4_extra(
    src_ptr: *const u8,
    src_len: usize,
    pos: &mut usize,
    mut len: usize,
    expected_len: usize,
) -> Result<usize, CompressError> {
    loop {
        if *pos >= src_len {
            return Err(CompressError::Corrupt("truncated LZ4_RAW length"));
        }
        // SAFETY: `*pos < src_len` verified above.
        let extra = unsafe { *src_ptr.add(*pos) };
        *pos += 1;
        len = len
            .checked_add(extra as usize)
            .filter(|&l| l <= expected_len)
            .ok_or(CompressError::Corrupt("LZ4_RAW length exceeds output"))?;
        if extra != 255 {
            return Ok(len);
        }
    }
}

/// Decompresses an `LZ4_RAW` block into `out`, verifying `expected_len <= max_bytes`.
pub(crate) fn decompress_lz4_raw(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    prepare_out(out, expected_len, max_bytes, false, WILD_COPY_SLACK)?;
    if expected_len == 0 {
        return if src.is_empty() {
            Ok(())
        } else {
            Err(CompressError::Corrupt("non-empty LZ4_RAW for 0-byte page"))
        };
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let ssse3 = has_ssse3();

    let (src_len, src_ptr, dst_base) = (src.len(), src.as_ptr(), out.as_mut_ptr());
    let (mut pos, mut out_pos) = (0usize, 0usize);

    while pos < src_len {
        // SAFETY: `pos < src_len` checked by loop condition.
        let token = unsafe { *src_ptr.add(pos) };
        pos += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            lit_len = read_lz4_extra(src_ptr, src_len, &mut pos, lit_len, expected_len)?;
        }
        if lit_len > 0 {
            if lit_len <= 16 && src_len - pos >= 16 && expected_len - out_pos >= lit_len {
                // SAFETY: `pos + 16 <= src_len` and `out_pos + 16 <= expected_len + 16`.
                unsafe {
                    core::ptr::copy_nonoverlapping(src_ptr.add(pos), dst_base.add(out_pos), 16);
                }
                pos += lit_len;
                out_pos += lit_len;
            } else {
                let lit_end = pos
                    .checked_add(lit_len)
                    .filter(|&e| e <= src_len)
                    .ok_or(CompressError::Corrupt("truncated LZ4_RAW literals"))?;
                let next_out = out_pos
                    .checked_add(lit_len)
                    .filter(|&e| e <= expected_len)
                    .ok_or(CompressError::Corrupt("LZ4_RAW literals exceed output"))?;
                // SAFETY: `pos..lit_end <= src_len` and `out_pos..next_out <= expected_len`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src_ptr.add(pos),
                        dst_base.add(out_pos),
                        lit_len,
                    );
                }
                (pos, out_pos) = (lit_end, next_out);
            }
        }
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
            match_len = read_lz4_extra(src_ptr, src_len, &mut pos, match_len, expected_len)?;
        }
        // SAFETY: `dst_base` has capacity >= `expected_len + WILD_COPY_SLACK` and `..out_pos` is initialized.
        unsafe {
            copy_match_raw(
                dst_base,
                &mut out_pos,
                offset,
                match_len,
                expected_len,
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                ssse3,
            )?;
        }
    }

    if out_pos != expected_len {
        return Err(CompressError::Corrupt(
            "LZ4_RAW decompressed length mismatch",
        ));
    }
    // SAFETY: Every byte in `0..expected_len` has been initialized and capacity >= `expected_len`.
    unsafe { out.set_len(expected_len) };
    Ok(())
}

/// Computes IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`) for RFC 1952 Gzip trailer verification.
#[cfg(all(feature = "io-gzip", any(target_family = "wasm", miri, test)))]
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

#[cfg(all(feature = "io-gzip", any(target_family = "wasm", miri, test)))]
fn strip_gzip_wrapper(src: &[u8]) -> Result<(&[u8], u32, u32), CompressError> {
    if src.len() < 18 || src[0] != 0x1F || src[1] != 0x8B || src[2] != 8 || (src[3] & 0xE0) != 0 {
        return Err(CompressError::Corrupt("invalid Gzip header"));
    }
    let (flg, mut pos) = (src[3], 10usize);
    if (flg & 0x04) != 0 {
        let xb = src
            .get(pos..pos + 2)
            .ok_or(CompressError::Corrupt("truncated Gzip FEXTRA"))?;
        pos = pos
            .checked_add(2 + u16::from_le_bytes([xb[0], xb[1]]) as usize)
            .ok_or(CompressError::Corrupt("Gzip FEXTRA overflow"))?;
    }
    for bit in [0x08u8, 0x10] {
        if (flg & bit) != 0 {
            let rel = src
                .get(pos..)
                .and_then(|s| s.iter().position(|&b| b == 0))
                .ok_or(CompressError::Corrupt("unterminated Gzip header string"))?;
            pos += rel + 1;
        }
    }
    if (flg & 0x02) != 0 {
        pos = pos
            .checked_add(2)
            .ok_or(CompressError::Corrupt("Gzip FHCRC overflow"))?;
    }
    if pos + 8 > src.len() {
        return Err(CompressError::Corrupt("truncated Gzip stream"));
    }
    let t = &src[src.len() - 8..];
    Ok((
        &src[pos..src.len() - 8],
        u32::from_le_bytes(t[..4].try_into().unwrap()),
        u32::from_le_bytes(t[4..].try_into().unwrap()),
    ))
}

#[cfg(all(feature = "io-gzip", any(target_family = "wasm", miri, test)))]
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
pub(crate) fn decompress_gzip(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    if expected_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    #[cfg(feature = "io-gzip")]
    {
        #[cfg(all(not(target_family = "wasm"), not(miri)))]
        {
            prepare_out(out, expected_len, max_bytes, true, 0)?;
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
    #[cfg(not(feature = "io-gzip"))]
    {
        let _ = (src, out);
        Err(CompressError::Unsupported(
            "Gzip decompression requires the `io-gzip` feature",
        ))
    }
}

#[cfg(feature = "io-zstd")]
fn check_zstd_frame_window_limit(src: &[u8], window_log_max: u32) -> Result<(), CompressError> {
    let read_u32 = |off: usize, msg| -> Result<u32, CompressError> {
        let b: [u8; 4] = src
            .get(off..off + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or(CompressError::Corrupt(msg))?;
        Ok(u32::from_le_bytes(b))
    };
    let max_window = 1u64.checked_shl(window_log_max).unwrap_or(u64::MAX);
    let (mut pos, mut saw_frame) = (0usize, false);
    while pos < src.len() {
        let magic = read_u32(pos, "truncated Zstd frame")?;
        if (magic & 0xFFFF_FFF0) == 0x184D_2A50 {
            let skip = read_u32(pos + 4, "truncated Zstd skippable frame")? as usize;
            pos = pos
                .checked_add(8)
                .and_then(|p| p.checked_add(skip))
                .filter(|&p| p <= src.len())
                .ok_or(CompressError::Corrupt("truncated Zstd skippable frame"))?;
            continue;
        }
        if magic != 0xFD2F_B528 {
            return Err(CompressError::Corrupt("invalid Zstd frame magic"));
        }
        let &fhd = src
            .get(pos + 4)
            .ok_or(CompressError::Corrupt("truncated Zstd frame header"))?;
        let (fcs_flag, single_segment, has_checksum) =
            (fhd >> 6, (fhd & 0x20) != 0, (fhd & 0x04) != 0);
        let mut cursor = pos + 5;
        if !single_segment {
            let &wd = src
                .get(cursor)
                .ok_or(CompressError::Corrupt("truncated Zstd window descriptor"))?;
            cursor += 1;
            let base = 1u64
                .checked_shl(10 + u32::from(wd >> 3))
                .ok_or(CompressError::Corrupt("Zstd window size exceeds limit"))?;
            if base.saturating_add((base >> 3).saturating_mul(u64::from(wd & 0x07))) > max_window {
                return Err(CompressError::Corrupt("Zstd window size exceeds limit"));
            }
        }
        cursor = cursor
            .checked_add([0usize, 1, 2, 4][(fhd & 0x03) as usize])
            .filter(|&c| c <= src.len())
            .ok_or(CompressError::Corrupt("truncated Zstd frame header"))?;
        let fcs_len = match (fcs_flag, single_segment) {
            (0, false) => 0usize,
            (0, true) => 1,
            (1, _) => 2,
            (2, _) => 4,
            _ => 8,
        };
        let fcs_slice = src
            .get(cursor..cursor.saturating_add(fcs_len))
            .ok_or(CompressError::Corrupt("truncated Zstd frame content size"))?;
        if single_segment {
            let fcs = match fcs_len {
                1 => u64::from(fcs_slice[0]),
                2 => u64::from(u16::from_le_bytes([fcs_slice[0], fcs_slice[1]])) + 256,
                4 => u64::from(u32::from_le_bytes(fcs_slice.try_into().unwrap())),
                _ => u64::from_le_bytes(fcs_slice.try_into().unwrap()),
            };
            if fcs > max_window {
                return Err(CompressError::Corrupt("Zstd window size exceeds limit"));
            }
        }
        cursor += fcs_len;
        loop {
            let hb = src
                .get(cursor..cursor + 3)
                .ok_or(CompressError::Corrupt("truncated Zstd block header"))?;
            let hdr = u32::from(hb[0]) | (u32::from(hb[1]) << 8) | (u32::from(hb[2]) << 16);
            let payload_len = match (hdr >> 1) & 3 {
                0 | 2 => (hdr >> 3) as usize,
                1 => 1,
                _ => return Err(CompressError::Corrupt("reserved Zstd block type")),
            };
            cursor = (cursor + 3)
                .checked_add(payload_len)
                .filter(|&c| c <= src.len())
                .ok_or(CompressError::Corrupt("truncated Zstd block payload"))?;
            if (hdr & 1) != 0 {
                break;
            }
        }
        if has_checksum {
            cursor = cursor
                .checked_add(4)
                .filter(|&c| c <= src.len())
                .ok_or(CompressError::Corrupt("truncated Zstd content checksum"))?;
        }
        (saw_frame, pos) = (true, cursor);
    }
    saw_frame
        .then_some(())
        .ok_or(CompressError::Corrupt("truncated Zstd frame"))
}

#[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
fn decompress_zstd_c_with(
    dec: &mut zstd::bulk::Decompressor<'_>,
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
    window_log_max: u32,
) -> Result<(), CompressError> {
    prepare_out(out, expected_len, max_bytes, true, 0)?;
    check_zstd_frame_window_limit(src, window_log_max)?;
    let written = dec
        .decompress_to_buffer(src, out)
        .map_err(|_| CompressError::Corrupt("Zstd decompression failed"))?;
    if written != expected_len {
        return Err(CompressError::Corrupt("Zstd decompressed length mismatch"));
    }
    Ok(())
}

#[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
fn new_zstd_dec(window_log_max: u32) -> Result<zstd::bulk::Decompressor<'static>, CompressError> {
    let mut dec = zstd::bulk::Decompressor::new()
        .map_err(|_| CompressError::Corrupt("Zstd decompressor init failed"))?;
    dec.window_log_max(window_log_max)
        .map_err(|_| CompressError::Corrupt("Zstd window_log_max rejected"))?;
    Ok(dec)
}

/// Decompresses a Zstandard frame into `out` enforcing [`DEFAULT_ZSTD_WINDOW_LOG_MAX`] (`25` =>
/// `32 MiB` max window) and `expected_len <= max_bytes`.
pub(crate) fn decompress_zstd(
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
pub(crate) fn decompress_zstd_with_window_log_max(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
    window_log_max: u32,
) -> Result<(), CompressError> {
    if expected_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    #[cfg(feature = "io-zstd")]
    {
        #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
        {
            let mut dec = new_zstd_dec(window_log_max)?;
            decompress_zstd_c_with(&mut dec, src, expected_len, out, max_bytes, window_log_max)
        }
        #[cfg(not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri))))]
        {
            prepare_out(out, expected_len, max_bytes, true, 0)?;
            check_zstd_frame_window_limit(src, window_log_max)?;
            let written = ruzstd::decoding::FrameDecoder::new()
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
    #[cfg(not(feature = "io-zstd"))]
    {
        let _ = (src, out, window_log_max);
        Err(CompressError::Unsupported(
            "Zstd decompression requires the `io-zstd` feature",
        ))
    }
}

/// Reusable block decompressor caching a Zstandard context (`window_log_max(25)` = 32 MiB) when
/// native C `zstd` is enabled.
#[derive(Default)]
pub(crate) struct BlockDecompressor {
    #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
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
            #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
            zstd_ctx: None,
        }
    }

    /// Decompresses a Zstandard frame reusing the cached context with
    /// [`DEFAULT_ZSTD_WINDOW_LOG_MAX`] enforced.
    pub(crate) fn decompress_zstd(
        &mut self,
        src: &[u8],
        expected_len: usize,
        out: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<(), CompressError> {
        #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
        {
            let dec = match self.zstd_ctx.as_mut() {
                Some(d) => d,
                None => self
                    .zstd_ctx
                    .insert(new_zstd_dec(DEFAULT_ZSTD_WINDOW_LOG_MAX)?),
            };
            decompress_zstd_c_with(
                dec,
                src,
                expected_len,
                out,
                max_bytes,
                DEFAULT_ZSTD_WINDOW_LOG_MAX,
            )
        }
        #[cfg(not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri))))]
        {
            decompress_zstd(src, expected_len, out, max_bytes)
        }
    }

    /// Decompresses a block payload into `out` according to `codec`, reusing cached decoder state.
    pub(crate) fn decompress_block(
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
pub(crate) fn decompress_block(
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
            prepare_out(out, src.len(), max_bytes, false, 0)?;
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

    #[test]
    fn periodic_shuffle_lut_exact_for_all_offsets_and_lens() {
        let seed_window: [u8; 16] = core::array::from_fn(|i| 0x41u8 + i as u8);
        for offset in 2..16usize {
            let lut = PERIODIC_SHUFFLE_LUT[offset];
            let step = PERIODIC_STEP_LUT[offset];
            assert!(step >= offset && step <= 16 && step.is_multiple_of(offset));
            let mut pat = [0u8; 16];
            for i in 0..16 {
                let idx = lut[i] as usize;
                assert!((16 - offset..16).contains(&idx));
                pat[i] = seed_window[idx];
            }
            for len in 1..=64usize {
                let mut buf = Vec::with_capacity(16 + len + WILD_COPY_SLACK);
                buf.extend_from_slice(&seed_window);
                buf.resize(16 + len + WILD_COPY_SLACK, 0xCC);
                let mut written = 0usize;
                while written < len {
                    buf[16 + written..16 + written + 16].copy_from_slice(&pat);
                    written += step;
                }
                let mut expected = seed_window.to_vec();
                for _ in 0..len {
                    let b = expected[expected.len() - offset];
                    expected.push(b);
                }
                assert_eq!(
                    &buf[..16 + len],
                    expected.as_slice(),
                    "LUT mismatch for offset={offset} len={len}"
                );
            }
        }
    }

    #[test]
    fn snappy_and_lz4_exhaustive_offsets_1_to_20_and_lens_1_to_64() {
        let mut out = Vec::new();
        for prefix_len in [1usize, 3, 7, 15, 16, 20, 24] {
            let prefix: Vec<u8> = (0..prefix_len).map(|i| b'a' + (i as u8 % 26)).collect();
            for offset in 1..=20usize {
                if offset > prefix_len {
                    continue;
                }
                for len in 1..=64usize {
                    let mut expected = prefix.clone();
                    for _ in 0..len {
                        let b = expected[expected.len() - offset];
                        expected.push(b);
                    }
                    // Snappy: varint(total_len) + literal(prefix) + copy-2(len, offset)
                    let total = expected.len();
                    let mut sn = Vec::new();
                    let mut v = total;
                    loop {
                        let mut b = (v & 0x7F) as u8;
                        v >>= 7;
                        if v != 0 {
                            b |= 0x80;
                        }
                        sn.push(b);
                        if v == 0 {
                            break;
                        }
                    }
                    sn.push(((prefix_len - 1) as u8) << 2);
                    sn.extend_from_slice(&prefix);
                    sn.push((((len - 1) as u8) << 2) | 0x02);
                    sn.extend_from_slice(&(offset as u16).to_le_bytes());

                    decompress_snappy(&sn, &mut out, total).unwrap();
                    assert_eq!(
                        out, expected,
                        "Snappy mismatch prefix={prefix_len} offset={offset} len={len}"
                    );
                    assert_eq!(
                        decompress_snappy(&sn, &mut out, total - 1),
                        Err(CompressError::OutOfMemory)
                    );

                    // LZ4_RAW supports match_len >= 4.
                    if len >= 4 {
                        let mut lz = Vec::new();
                        let lit_tok = prefix_len.min(15) as u8;
                        let m_base = len - 4;
                        let m_tok = m_base.min(15) as u8;
                        lz.push((lit_tok << 4) | m_tok);
                        if prefix_len >= 15 {
                            lz.push((prefix_len - 15) as u8);
                        }
                        lz.extend_from_slice(&prefix);
                        lz.extend_from_slice(&(offset as u16).to_le_bytes());
                        if m_base >= 15 {
                            lz.push((m_base - 15) as u8);
                        }
                        decompress_lz4_raw(&lz, total, &mut out, total).unwrap();
                        assert_eq!(
                            out, expected,
                            "LZ4_RAW mismatch prefix={prefix_len} offset={offset} len={len}"
                        );
                        // Truncated/overshoot malformed variants must fail safely without OOB.
                        assert!(decompress_lz4_raw(&lz, total - 1, &mut out, total).is_err());
                        assert!(decompress_lz4_raw(&lz, total + 1, &mut out, total + 1).is_err());
                        assert!(
                            decompress_lz4_raw(&lz[..lz.len() - 1], total, &mut out, total)
                                .is_err()
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "io-gzip")]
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

    #[cfg(feature = "io-zstd")]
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
        #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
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

    #[cfg(feature = "io-zstd")]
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
