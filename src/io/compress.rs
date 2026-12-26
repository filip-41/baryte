//! `no_std + alloc` block and frame compression codecs (`UNCOMPRESSED`, `SNAPPY`, `LZ4_RAW`,
//! `LZ4_FRAME`, `GZIP`, `ZSTD`).
//!
//! Snappy, `LZ4_RAW`, and `LZ4_FRAME` (including streaming [`Lz4FrameReader`]) are implemented
//! natively in pure `no_std` Rust with SIMD match-copy acceleration, zero external dependencies,
//! and strict bounds/checksum checks. Gzip uses `zlib-rs` on native targets (falling back to
//! `miniz_oxide` on WebAssembly and Miri), and Zstd enforces `window_log_max(25)` (`32 MiB`)
//! across both C `zstd` and pure-Rust `ruzstd` to block window-bomb DoS attacks.

use alloc::vec::Vec;
use core::fmt;

use crate::host::{ByteRead, IoError};
use crate::io::checksum::{Xxh32, xxh32_seed0};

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
/// `dst_base[out_pos..out_pos + len]` from `dst_base[out_pos - offset..]`, enforcing
/// `offset > 0 && offset <= *out_pos - history_start`.
///
/// # Safety
/// - `dst_base` must point to a valid writable allocation of at least `expected + WILD_COPY_SLACK`
///   bytes.
/// - `dst_base[..*out_pos]` must be fully initialized.
/// - `history_start <= *out_pos <= expected`.
#[inline(always)]
unsafe fn copy_match_raw(
    dst_base: *mut u8,
    out_pos: &mut usize,
    history_start: usize,
    offset: usize,
    len: usize,
    expected: usize,
    #[cfg(all(target_arch = "x86_64", not(miri)))] ssse3: bool,
) -> Result<(), CompressError> {
    let cur = *out_pos;
    if offset == 0 || offset > cur - history_start {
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

fn validate_snappy_bounds(src: &[u8], expected: usize) -> Result<(), CompressError> {
    let (mut pos, mut out_pos) = (0usize, 0usize);
    while pos < src.len() {
        let tag = src[pos];
        pos += 1;
        if (tag & 0x03) == 0 {
            let lc = (tag >> 2) as usize;
            let lit = if lc < 60 {
                lc + 1
            } else {
                let nb = lc - 59;
                let s = src
                    .get(pos..pos + nb)
                    .ok_or(CompressError::Corrupt("truncated Snappy literal length"))?;
                pos += nb;
                s.iter()
                    .enumerate()
                    .fold(0usize, |v, (i, &b)| v | ((b as usize) << (i * 8)))
                    .checked_add(1)
                    .ok_or(CompressError::Corrupt("Snappy literal length overflow"))?
            };
            pos = pos
                .checked_add(lit)
                .filter(|&e| e <= src.len())
                .ok_or(CompressError::Corrupt("truncated Snappy literal bytes"))?;
            out_pos = out_pos
                .checked_add(lit)
                .filter(|&e| e <= expected)
                .ok_or(CompressError::Corrupt("Snappy literal exceeds output"))?;
            continue;
        }
        let (len, off) = match tag & 0x03 {
            1 => {
                let &b = src
                    .get(pos)
                    .ok_or(CompressError::Corrupt("truncated Snappy 1-byte offset"))?;
                pos += 1;
                (
                    (((tag >> 2) & 0x07) as usize) + 4,
                    (((tag >> 5) as usize) << 8) | b as usize,
                )
            }
            2 => {
                let b: [u8; 2] = src
                    .get(pos..pos + 2)
                    .and_then(|s| s.try_into().ok())
                    .ok_or(CompressError::Corrupt("truncated Snappy 2-byte offset"))?;
                pos += 2;
                (((tag >> 2) as usize) + 1, u16::from_le_bytes(b) as usize)
            }
            _ => {
                let b: [u8; 4] = src
                    .get(pos..pos + 4)
                    .and_then(|s| s.try_into().ok())
                    .ok_or(CompressError::Corrupt("truncated Snappy 4-byte offset"))?;
                pos += 4;
                (((tag >> 2) as usize) + 1, u32::from_le_bytes(b) as usize)
            }
        };
        if off == 0 || off > out_pos {
            return Err(CompressError::Corrupt(
                "back-reference offset out of bounds",
            ));
        }
        out_pos =
            out_pos
                .checked_add(len)
                .filter(|&e| e <= expected)
                .ok_or(CompressError::Corrupt(
                    "decompressed block exceeds declared uncompressed size",
                ))?;
    }
    (out_pos == expected)
        .then_some(())
        .ok_or(CompressError::Corrupt(
            "Snappy decompressed length mismatch",
        ))
}

/// Decompresses a Snappy raw block into `out`, enforcing `max_bytes` against zip bombs.
pub fn decompress_snappy(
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
    if expected > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    let rem = src.len() - pos;
    if expected > rem.saturating_mul(22) || (expected > 0 && rem < 2) {
        return Err(CompressError::Corrupt(
            "Snappy declared length exceeds maximum expansion",
        ));
    }
    if expected > 65_536 && expected > rem.saturating_mul(8) {
        validate_snappy_bounds(&src[pos..], expected)?;
    }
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
                0,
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

/// Reads LZ4 variable-length extension bytes (`0xFF` continuation) from a raw source pointer.
///
/// # Safety
/// - `src_ptr` must be valid for reads of `src_len` bytes.
#[inline]
unsafe fn read_lz4_extra(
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
        // SAFETY: Caller guarantees `src_ptr` is readable for `src_len` bytes and `*pos < src_len`.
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

fn validate_lz4_raw_bounds(src: &[u8], expected_len: usize) -> Result<(), CompressError> {
    let (mut pos, mut out_pos) = (0usize, 0usize);
    while pos < src.len() {
        let tok = src[pos];
        pos += 1;
        let mut lit = (tok >> 4) as usize;
        if lit == 15 {
            // SAFETY: `src.as_ptr()` is valid for reads of `src.len()` bytes.
            lit = unsafe { read_lz4_extra(src.as_ptr(), src.len(), &mut pos, lit, expected_len)? };
        }
        pos = pos
            .checked_add(lit)
            .filter(|&e| e <= src.len())
            .ok_or(CompressError::Corrupt("truncated LZ4_RAW literals"))?;
        out_pos = out_pos
            .checked_add(lit)
            .filter(|&e| e <= expected_len)
            .ok_or(CompressError::Corrupt("LZ4_RAW literals exceed output"))?;
        if pos == src.len() {
            break;
        }
        let off = u16::from_le_bytes(
            src.get(pos..pos + 2)
                .and_then(|s| s.try_into().ok())
                .ok_or(CompressError::Corrupt("truncated LZ4_RAW match offset"))?,
        ) as usize;
        pos += 2;
        if off == 0 || off > out_pos {
            return Err(CompressError::Corrupt(
                "back-reference offset out of bounds",
            ));
        }
        let mut mlen = ((tok & 0x0F) as usize) + 4;
        if (tok & 0x0F) == 15 {
            // SAFETY: `src.as_ptr()` is valid for reads of `src.len()` bytes.
            mlen =
                unsafe { read_lz4_extra(src.as_ptr(), src.len(), &mut pos, mlen, expected_len)? };
        }
        out_pos = out_pos
            .checked_add(mlen)
            .filter(|&e| e <= expected_len)
            .ok_or(CompressError::Corrupt(
                "decompressed block exceeds declared uncompressed size",
            ))?;
    }
    (out_pos == expected_len)
        .then_some(())
        .ok_or(CompressError::Corrupt(
            "LZ4_RAW decompressed length mismatch",
        ))
}

/// Ensures `out` has capacity for at least `need_end + WILD_COPY_SLACK` bytes without exceeding
/// `cap_limit + WILD_COPY_SLACK`, preserving initialized bytes `0..out_pos`.
///
/// # Safety
/// - `out[..out_pos]` must be fully initialized and `out_pos <= out.capacity()`.
#[inline]
unsafe fn grow_lz4_out(
    out: &mut Vec<u8>,
    out_pos: usize,
    need_end: usize,
    cap_limit: usize,
) -> Result<(*mut u8, usize), CompressError> {
    if need_end > cap_limit {
        return Err(CompressError::Corrupt(
            "decompressed block exceeds declared uncompressed size",
        ));
    }
    let min_cap = need_end
        .checked_add(WILD_COPY_SLACK)
        .ok_or(CompressError::OutOfMemory)?;
    if out.capacity() < min_cap {
        // SAFETY: Caller guarantees `0..out_pos` is initialized and `<= capacity()`.
        unsafe { out.set_len(out_pos) };
        let grown = out
            .capacity()
            .max(1024)
            .saturating_mul(2)
            .max(min_cap)
            .min(cap_limit.saturating_add(WILD_COPY_SLACK));
        let add = grown.saturating_sub(out_pos);
        out.try_reserve(add)
            .map_err(|_| CompressError::OutOfMemory)?;
    }
    let buf_limit = out
        .capacity()
        .saturating_sub(WILD_COPY_SLACK)
        .min(cap_limit);
    Ok((out.as_mut_ptr(), buf_limit))
}

/// Decompresses a single LZ4 block from `src` appending into `out` (which may already contain
/// prior history bytes), enforcing `offset <= cur - history_start` and writing at most
/// `max_block_out` bytes using SIMD match copying. Returns the number of bytes appended.
pub fn decompress_lz4_block(
    src: &[u8],
    out: &mut Vec<u8>,
    history_start: usize,
    max_block_out: usize,
) -> Result<usize, CompressError> {
    let start_len = out.len();
    if history_start > start_len {
        return Err(CompressError::Corrupt("LZ4 history offset out of bounds"));
    }
    if src.is_empty() {
        return Ok(0);
    }
    let cap_limit = start_len
        .checked_add(max_block_out)
        .ok_or(CompressError::OutOfMemory)?;
    let init_extra = max_block_out.min(src.len().saturating_mul(4).max(256));
    let init_cap = start_len
        .checked_add(init_extra)
        .and_then(|n| n.checked_add(WILD_COPY_SLACK))
        .ok_or(CompressError::OutOfMemory)?;
    if out.capacity() < init_cap {
        out.try_reserve(init_cap - start_len)
            .map_err(|_| CompressError::OutOfMemory)?;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let ssse3 = has_ssse3();

    let (src_len, src_ptr) = (src.len(), src.as_ptr());
    let mut dst_base = out.as_mut_ptr();
    let mut buf_limit = out
        .capacity()
        .saturating_sub(WILD_COPY_SLACK)
        .min(cap_limit);
    let (mut pos, mut out_pos) = (0usize, start_len);

    while pos < src_len {
        // SAFETY: `pos < src_len` checked by loop condition.
        let token = unsafe { *src_ptr.add(pos) };
        pos += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            // SAFETY: `src_ptr` is valid for reads of `src_len` bytes.
            lit_len = unsafe {
                read_lz4_extra(src_ptr, src_len, &mut pos, lit_len, cap_limit - out_pos)?
            };
        }
        if lit_len > 0 {
            let next_out = out_pos
                .checked_add(lit_len)
                .filter(|&e| e <= cap_limit)
                .ok_or(CompressError::Corrupt("LZ4 literals exceed output"))?;
            if next_out > buf_limit {
                // SAFETY: `0..out_pos` is initialized.
                (dst_base, buf_limit) = unsafe { grow_lz4_out(out, out_pos, next_out, cap_limit)? };
            }
            if lit_len <= 16 && src_len - pos >= 16 {
                // SAFETY: `pos + 16 <= src_len` and `out_pos + 16 <= buf_limit + 16 <= capacity`.
                unsafe {
                    core::ptr::copy_nonoverlapping(src_ptr.add(pos), dst_base.add(out_pos), 16);
                }
                pos += lit_len;
                out_pos = next_out;
            } else {
                let lit_end = pos
                    .checked_add(lit_len)
                    .filter(|&e| e <= src_len)
                    .ok_or(CompressError::Corrupt("truncated LZ4 literals"))?;
                // SAFETY: `pos..lit_end <= src_len` and `out_pos..next_out <= buf_limit`.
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
            return Err(CompressError::Corrupt("truncated LZ4 match offset"));
        }
        // SAFETY: `pos + 2 <= src_len` verified above.
        let offset = unsafe {
            u16::from_le(core::ptr::read_unaligned(src_ptr.add(pos).cast::<u16>())) as usize
        };
        pos += 2;
        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            // SAFETY: `src_ptr` is valid for reads of `src_len` bytes.
            match_len = unsafe {
                read_lz4_extra(src_ptr, src_len, &mut pos, match_len, cap_limit - out_pos)?
            };
        }
        let next_out = out_pos
            .checked_add(match_len)
            .filter(|&e| e <= cap_limit)
            .ok_or(CompressError::Corrupt(
                "decompressed block exceeds declared uncompressed size",
            ))?;
        if next_out > buf_limit {
            // SAFETY: `0..out_pos` is initialized.
            (dst_base, buf_limit) = unsafe { grow_lz4_out(out, out_pos, next_out, cap_limit)? };
        }
        // SAFETY: `dst_base` has capacity >= `buf_limit + WILD_COPY_SLACK` and `0..out_pos` is initialized.
        unsafe {
            copy_match_raw(
                dst_base,
                &mut out_pos,
                history_start,
                offset,
                match_len,
                buf_limit,
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                ssse3,
            )?;
        }
    }

    // SAFETY: Every byte in `0..out_pos` has been initialized and `out_pos <= out.capacity()`.
    unsafe { out.set_len(out_pos) };
    Ok(out_pos - start_len)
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
    if expected_len == 0 {
        out.clear();
        return if src.is_empty() {
            Ok(())
        } else {
            Err(CompressError::Corrupt("non-empty LZ4_RAW for 0-byte page"))
        };
    }
    if src.len() < 2 || expected_len > src.len().saturating_mul(255) {
        return Err(CompressError::Corrupt(
            "LZ4_RAW declared length exceeds maximum expansion",
        ));
    }
    if (src[0] >> 4) == 0 {
        return Err(CompressError::Corrupt(
            "back-reference offset out of bounds",
        ));
    }
    if expected_len > 65_536 && expected_len > src.len().saturating_mul(16) {
        validate_lz4_raw_bounds(src, expected_len)?;
    }
    prepare_out(out, expected_len, max_bytes, false, WILD_COPY_SLACK)?;
    let written = decompress_lz4_block(src, out, 0, expected_len)?;
    if written != expected_len {
        return Err(CompressError::Corrupt(
            "LZ4_RAW decompressed length mismatch",
        ));
    }
    Ok(())
}

/// Standard LZ4 Frame magic number (`0x184D2204`, little-endian).
const LZ4_FRAME_MAGIC: u32 = 0x184D_2204;
/// Maximum sliding-window history bytes retained across dependent LZ4 frame blocks (`64 KiB`).
const LZ4_MAX_HISTORY: usize = 64 * 1024;

#[derive(Debug, Clone, Copy)]
struct Lz4FrameDesc {
    block_independent: bool,
    block_checksum: bool,
    content_checksum: bool,
    content_size: Option<u64>,
    block_max_size: usize,
}

fn parse_lz4_frame_desc(
    flg: u8,
    bd: u8,
    rest: &[u8],
) -> Result<(Lz4FrameDesc, usize), CompressError> {
    if (flg >> 6) != 1 || (flg & 0x02) != 0 || (bd & 0x8F) != 0 {
        return Err(CompressError::Corrupt("invalid LZ4 frame descriptor"));
    }
    if (flg & 0x01) != 0 {
        return Err(CompressError::Unsupported("LZ4 frame DictID unsupported"));
    }
    let block_max_size = match (bd >> 4) & 7 {
        4 => 64 << 10,
        5 => 256 << 10,
        6 => 1 << 20,
        7 => 4 << 20,
        _ => return Err(CompressError::Corrupt("invalid LZ4 block max size")),
    };
    let mut hdr = [0u8; 10];
    hdr[0] = flg;
    hdr[1] = bd;
    let mut hlen = 2usize;
    let mut pos = 0usize;
    let content_size = if (flg & 0x08) != 0 {
        let s = rest
            .get(pos..pos + 8)
            .ok_or(CompressError::Corrupt("truncated LZ4 content size"))?;
        hdr[2..10].copy_from_slice(s);
        hlen = 10;
        pos += 8;
        Some(u64::from_le_bytes(s.try_into().unwrap()))
    } else {
        None
    };
    let &hchk = rest
        .get(pos)
        .ok_or(CompressError::Corrupt("truncated LZ4 header checksum"))?;
    pos += 1;
    if hchk != ((xxh32_seed0(&hdr[..hlen]) >> 8) as u8) {
        return Err(CompressError::Corrupt("LZ4 header checksum mismatch"));
    }
    Ok((
        Lz4FrameDesc {
            block_independent: (flg & 0x20) != 0,
            block_checksum: (flg & 0x10) != 0,
            content_checksum: (flg & 0x04) != 0,
            content_size,
            block_max_size,
        },
        pos,
    ))
}

/// Decompresses an LZ4 Frame payload (`0x184D2204`, supporting independent & dependent blocks,
/// optional block/content xxHash32 checksums, content size, and skippable frames) into `out`.
///
/// When `expected_len` is `Some(exp)`, enforces exact decoded length `== exp` and rejects
/// declared content-size mismatches before decoding.
pub fn decompress_lz4_frame(
    src: &[u8],
    expected_len: Option<usize>,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), CompressError> {
    let limit = match expected_len {
        Some(exp) if exp > max_bytes => return Err(CompressError::OutOfMemory),
        Some(exp) => exp,
        None => max_bytes,
    };
    out.clear();
    let mut reader = Lz4FrameReader::new(src).with_max_output_bytes(limit as u64);
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                out.try_reserve(n).map_err(|_| CompressError::OutOfMemory)?;
                out.extend_from_slice(&buf[..n]);
            }
            Err(IoError::Unsupported) => {
                return Err(CompressError::Unsupported("LZ4 frame DictID unsupported"));
            }
            Err(IoError::OutOfMemory) => {
                return Err(if expected_len.is_some() {
                    CompressError::Corrupt("LZ4 output exceeds expected length")
                } else {
                    CompressError::OutOfMemory
                });
            }
            Err(_) => return Err(CompressError::Corrupt("invalid LZ4 frame")),
        }
    }
    if let Some(exp) = expected_len
        && out.len() != exp
    {
        return Err(CompressError::Corrupt(
            "LZ4 frame decompressed length mismatch",
        ));
    }
    Ok(())
}

/// Streaming LZ4 Frame (`0x184D2204`) reader implementing [`ByteRead`] in bounded
/// `O(block_max_size)` RAM (`no_std + alloc`).
///
/// Validates header, optional block, and streaming content `xxHash32` checksums, supports both
/// independent and 64 KiB sliding-window dependent blocks, skippable frames, and concatenated
/// LZ4 frames.
pub struct Lz4FrameReader<R> {
    reader: R,
    in_buf: Vec<u8>,
    out_buf: Vec<u8>,
    out_pos: usize,
    frame: Option<Lz4StreamFrame>,
    total_out: u64,
    max_output_bytes: Option<u64>,
    saw_frame: bool,
    eof: bool,
}

struct Lz4StreamFrame {
    desc: Lz4FrameDesc,
    frame_out: u64,
    hasher: Option<Xxh32>,
}

impl<R> fmt::Debug for Lz4FrameReader<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lz4FrameReader")
            .field("total_out", &self.total_out)
            .field("eof", &self.eof)
            .finish()
    }
}

impl<R> Lz4FrameReader<R> {
    /// Wraps `reader` in a streaming [`Lz4FrameReader`].
    #[inline]
    #[must_use]
    pub const fn new(reader: R) -> Self {
        Self {
            reader,
            in_buf: Vec::new(),
            out_buf: Vec::new(),
            out_pos: 0,
            frame: None,
            total_out: 0,
            max_output_bytes: None,
            saw_frame: false,
            eof: false,
        }
    }

    /// Enforces a hard upper bound on total decompressed bytes yielded across the stream.
    #[inline]
    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_bytes: u64) -> Self {
        self.max_output_bytes = Some(max_bytes);
        self
    }

    /// Consumes this reader and returns the underlying byte stream.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

fn map_comp_to_io(e: CompressError) -> IoError {
    match e {
        CompressError::OutOfMemory => IoError::OutOfMemory,
        CompressError::Unsupported(_) => IoError::Unsupported,
        CompressError::Corrupt(_) => IoError::Corrupt,
    }
}

impl<R: ByteRead> Lz4FrameReader<R> {
    fn read_exact_inner(&mut self, mut dst: &mut [u8]) -> Result<(), IoError> {
        while !dst.is_empty() {
            let n = self.reader.read(dst)?;
            if n == 0 {
                return Err(IoError::UnexpectedEof);
            }
            dst = &mut dst[n..];
        }
        Ok(())
    }

    fn read_u32_le(&mut self) -> Result<u32, IoError> {
        let mut b = [0u8; 4];
        self.read_exact_inner(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// Reads 4 magic bytes; returns `Ok(None)` on clean EOF at a frame boundary.
    fn read_magic_or_eof(&mut self) -> Result<Option<u32>, IoError> {
        let mut b = [0u8; 4];
        let mut got = 0usize;
        while got < 4 {
            let n = self.reader.read(&mut b[got..])?;
            if n == 0 {
                return if got == 0 {
                    Ok(None)
                } else {
                    Err(IoError::UnexpectedEof)
                };
            }
            got += n;
        }
        Ok(Some(u32::from_le_bytes(b)))
    }

    fn skip_bytes(&mut self, mut n: u64) -> Result<(), IoError> {
        let mut scratch = [0u8; 256];
        while n > 0 {
            let want = (n as usize).min(scratch.len());
            let got = self.reader.read(&mut scratch[..want])?;
            if got == 0 {
                return Err(IoError::UnexpectedEof);
            }
            n -= got as u64;
        }
        Ok(())
    }

    fn start_next_frame(&mut self) -> Result<bool, IoError> {
        loop {
            let Some(magic) = self.read_magic_or_eof()? else {
                self.eof = true;
                return if self.saw_frame {
                    Ok(false)
                } else {
                    Err(IoError::Corrupt)
                };
            };
            if (magic & 0xFFFF_FFF0) == 0x184D_2A50 {
                let skip = u64::from(self.read_u32_le()?);
                self.skip_bytes(skip)?;
                self.saw_frame = true;
                continue;
            }
            if magic != LZ4_FRAME_MAGIC {
                return Err(IoError::Corrupt);
            }
            let mut fb = [0u8; 2];
            self.read_exact_inner(&mut fb)?;
            let rest_len = if (fb[0] & 0x08) != 0 { 9 } else { 1 };
            let mut rest = [0u8; 9];
            self.read_exact_inner(&mut rest[..rest_len])?;
            let (desc, _) =
                parse_lz4_frame_desc(fb[0], fb[1], &rest[..rest_len]).map_err(map_comp_to_io)?;
            if let (Some(cs), Some(max_out)) = (desc.content_size, self.max_output_bytes)
                && self.total_out.saturating_add(cs) > max_out
            {
                return Err(IoError::OutOfMemory);
            }
            self.out_buf.clear();
            self.out_pos = 0;
            self.saw_frame = true;
            self.frame = Some(Lz4StreamFrame {
                hasher: desc.content_checksum.then(|| Xxh32::new(0)),
                desc,
                frame_out: 0,
            });
            return Ok(true);
        }
    }

    fn decode_next_block(&mut self) -> Result<bool, IoError> {
        let rsz = self.read_u32_le()?;
        if rsz == 0 {
            let frame = self.frame.take().ok_or(IoError::Corrupt)?;
            if let Some(hasher) = frame.hasher {
                let want = self.read_u32_le()?;
                if want != hasher.finalize() {
                    return Err(IoError::Corrupt);
                }
            }
            if let Some(cs) = frame.desc.content_size
                && frame.frame_out != cs
            {
                return Err(IoError::Corrupt);
            }
            self.out_buf.clear();
            self.out_pos = 0;
            return Ok(false);
        }

        let desc = self.frame.as_ref().ok_or(IoError::Corrupt)?.desc;
        let bsz = (rsz & 0x7FFF_FFFF) as usize;
        if bsz > desc.block_max_size {
            return Err(IoError::Corrupt);
        }
        self.in_buf.clear();
        self.in_buf
            .try_reserve(bsz)
            .map_err(|_| IoError::OutOfMemory)?;
        self.in_buf.resize(bsz, 0);
        let mut filled = 0usize;
        while filled < bsz {
            let n = self.reader.read(&mut self.in_buf[filled..])?;
            if n == 0 {
                return Err(IoError::UnexpectedEof);
            }
            filled += n;
        }
        if desc.block_checksum {
            let want = self.read_u32_le()?;
            if want != xxh32_seed0(&self.in_buf) {
                return Err(IoError::Corrupt);
            }
        }
        if desc.block_independent {
            self.out_buf.clear();
        } else if self.out_buf.len() > LZ4_MAX_HISTORY {
            let keep_start = self.out_buf.len() - LZ4_MAX_HISTORY;
            self.out_buf.copy_within(keep_start.., 0);
            self.out_buf.truncate(LZ4_MAX_HISTORY);
        }
        let block_start = self.out_buf.len();
        let produced = if (rsz & 0x8000_0000) != 0 {
            self.out_buf
                .try_reserve(bsz)
                .map_err(|_| IoError::OutOfMemory)?;
            self.out_buf.extend_from_slice(&self.in_buf);
            bsz
        } else {
            let hist = if desc.block_independent {
                block_start
            } else {
                0
            };
            decompress_lz4_block(&self.in_buf, &mut self.out_buf, hist, desc.block_max_size)
                .map_err(map_comp_to_io)?
        };
        let next_total = self
            .total_out
            .checked_add(produced as u64)
            .ok_or(IoError::OutOfMemory)?;
        if self.max_output_bytes.is_some_and(|m| next_total > m) {
            return Err(IoError::OutOfMemory);
        }
        self.total_out = next_total;
        if let Some(frame) = self.frame.as_mut() {
            frame.frame_out = frame.frame_out.saturating_add(produced as u64);
            if let Some(hasher) = frame.hasher.as_mut() {
                hasher.update(&self.out_buf[block_start..]);
            }
        }
        self.out_pos = block_start;
        Ok(true)
    }
}

impl<R: ByteRead> ByteRead for Lz4FrameReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.out_pos < self.out_buf.len() {
                let n = buf.len().min(self.out_buf.len() - self.out_pos);
                buf[..n].copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + n]);
                self.out_pos += n;
                return Ok(n);
            }
            if self.eof {
                return Ok(0);
            }
            if self.frame.is_none() {
                if !self.start_next_frame()? {
                    return Ok(0);
                }
            } else {
                let _ = self.decode_next_block()?;
            }
        }
    }
}

#[cfg(feature = "io-gzip")]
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
    if crate::io::checksum::crc32_ieee(&decoded) != expected_crc {
        return Err(CompressError::Corrupt("Gzip CRC32 mismatch"));
    }
    *out = decoded;
    Ok(())
}

#[cfg(all(feature = "io-gzip", not(target_family = "wasm"), not(miri)))]
fn decompress_gzip_incremental(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), CompressError> {
    out.clear();
    let init = expected_len.min(65_536);
    if out.capacity() < init {
        out.try_reserve_exact(init)
            .map_err(|_| CompressError::OutOfMemory)?;
    }
    out.resize(init, 0);
    let (mut in_pos, mut total) = (0usize, 0usize);
    while in_pos < src.len() {
        let member_start = in_pos;
        let mut inf = zlib_rs::Inflate::new(true, 16 + 15);
        loop {
            if total == out.len() && total < expected_len {
                let next_len = out.len().max(4096).saturating_mul(2).min(expected_len);
                let add = next_len - out.len();
                out.try_reserve(add)
                    .map_err(|_| CompressError::OutOfMemory)?;
                out.resize(next_len, 0);
            }
            let (bi, bo) = (inf.total_in() as usize, inf.total_out() as usize);
            let avail = expected_len - total;
            let mut probe = [0u8; 1];
            let (dst, probing) = if avail == 0 {
                (&mut probe[..], true)
            } else {
                let chunk_end = out.len().min(total + avail);
                (&mut out[total..chunk_end], false)
            };
            let status = inf
                .decompress(&src[in_pos..], dst, zlib_rs::InflateFlush::NoFlush)
                .map_err(|_| CompressError::Corrupt("Gzip decompression failed"))?;
            let (prod, cons) = (inf.total_out() as usize - bo, inf.total_in() as usize - bi);
            in_pos += cons;
            if prod > 0 {
                if probing {
                    return Err(CompressError::Corrupt("Gzip decompressed length mismatch"));
                }
                total += prod;
            }
            if status == zlib_rs::Status::StreamEnd {
                break;
            }
            if (prod == 0 && cons == 0)
                || (status == zlib_rs::Status::BufError && in_pos >= src.len())
            {
                return Err(CompressError::Corrupt("Gzip decompression failed"));
            }
        }
        if in_pos == member_start {
            return Err(CompressError::Corrupt("Gzip decompression failed"));
        }
    }
    out.truncate(total);
    if total != expected_len {
        return Err(CompressError::Corrupt("Gzip decompressed length mismatch"));
    }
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
    #[cfg(feature = "io-gzip")]
    {
        let (deflate, _, _) = strip_gzip_wrapper(src)?;
        if expected_len > deflate.len().saturating_mul(1032).saturating_add(258) {
            return Err(CompressError::Corrupt(
                "Gzip declared length exceeds maximum expansion",
            ));
        }
        #[cfg(all(not(target_family = "wasm"), not(miri)))]
        {
            if expected_len > 65_536 && expected_len > deflate.len().saturating_mul(16) {
                return decompress_gzip_incremental(src, expected_len, out);
            }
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
            let _ = deflate;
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

/// Validates RFC 8878 Zstandard frame framing, reserved bits, window size (`<= 1 << window_log_max`),
/// block headers, and declared uncompressed size bounds without allocating.
pub fn validate_zstd_frames(
    src: &[u8],
    window_log_max: u32,
    expected_len: usize,
) -> Result<(), CompressError> {
    let read_u32 = |off: usize, msg| -> Result<u32, CompressError> {
        let b: [u8; 4] = src
            .get(off..off + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or(CompressError::Corrupt(msg))?;
        Ok(u32::from_le_bytes(b))
    };
    let max_window = 1u64.checked_shl(window_log_max).unwrap_or(u64::MAX);
    let (mut pos, mut saw_frame, mut all_fcs, mut fcs_sum, mut saw_comp, mut raw_sum, mut max_out) =
        (0usize, false, true, 0u64, false, 0usize, 0usize);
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
        if (fhd & 0x08) != 0 {
            return Err(CompressError::Corrupt("invalid Zstd frame header"));
        }
        let (fcs_flag, single_segment, has_checksum) =
            (fhd >> 6, (fhd & 0x20) != 0, (fhd & 0x04) != 0);
        let mut cursor = pos + 5;
        let mut frame_win = 0u64;
        if !single_segment {
            let &wd = src
                .get(cursor)
                .ok_or(CompressError::Corrupt("truncated Zstd window descriptor"))?;
            cursor += 1;
            let base = 1u64
                .checked_shl(10 + u32::from(wd >> 3))
                .ok_or(CompressError::Corrupt("Zstd window size exceeds limit"))?;
            frame_win = base.saturating_add((base >> 3).saturating_mul(u64::from(wd & 0x07)));
            if frame_win > max_window {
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
        let mut frame_fcs = None;
        if fcs_len > 0 {
            let fcs = match fcs_len {
                1 => u64::from(fcs_slice[0]),
                2 => u64::from(u16::from_le_bytes([fcs_slice[0], fcs_slice[1]])) + 256,
                4 => u64::from(u32::from_le_bytes(fcs_slice.try_into().unwrap())),
                _ => u64::from_le_bytes(fcs_slice.try_into().unwrap()),
            };
            if single_segment {
                if fcs > max_window {
                    return Err(CompressError::Corrupt("Zstd window size exceeds limit"));
                }
                frame_win = fcs;
            }
            frame_fcs = Some(fcs);
            fcs_sum = fcs_sum.saturating_add(fcs);
        } else {
            all_fcs = false;
        }
        cursor += fcs_len;
        let blk_max = usize::try_from(frame_win)
            .unwrap_or(usize::MAX)
            .min(128 << 10);
        let mut frame_max = 0usize;
        loop {
            let hb = src
                .get(cursor..cursor + 3)
                .ok_or(CompressError::Corrupt("truncated Zstd block header"))?;
            let hdr = u32::from(hb[0]) | (u32::from(hb[1]) << 8) | (u32::from(hb[2]) << 16);
            let bt = (hdr >> 1) & 3;
            let bsz = (hdr >> 3) as usize;
            if bt == 3 || bsz > (128 << 10) || (bt == 2 && bsz == 0) {
                return Err(CompressError::Corrupt("invalid Zstd block header"));
            }
            let payload_len = if bt == 1 { 1 } else { bsz };
            cursor = (cursor + 3)
                .checked_add(payload_len)
                .filter(|&c| c <= src.len())
                .ok_or(CompressError::Corrupt("truncated Zstd block payload"))?;
            saw_comp |= bt == 2;
            if bt <= 1 {
                raw_sum = raw_sum.saturating_add(bsz);
            }
            frame_max = frame_max.saturating_add(if bt == 2 { blk_max } else { bsz });
            if (hdr & 1) != 0 {
                break;
            }
        }
        if let Some(fcs) = frame_fcs {
            frame_max = frame_max.min(usize::try_from(fcs).unwrap_or(usize::MAX));
        }
        max_out = max_out.saturating_add(frame_max);
        if has_checksum {
            cursor = cursor
                .checked_add(4)
                .filter(|&c| c <= src.len())
                .ok_or(CompressError::Corrupt("truncated Zstd content checksum"))?;
        }
        (saw_frame, pos) = (true, cursor);
    }
    if !saw_frame {
        return Err(CompressError::Corrupt("truncated Zstd frame"));
    }
    if (all_fcs && fcs_sum != expected_len as u64)
        || (!saw_comp && raw_sum != expected_len)
        || expected_len > max_out
    {
        return Err(CompressError::Corrupt("Zstd decompressed length mismatch"));
    }
    Ok(())
}

#[cfg(feature = "io-zstd")]
#[inline]
fn zstd_should_stream(src_len: usize, expected_len: usize) -> bool {
    expected_len > src_len.saturating_mul(16).max(1 << 20)
}

#[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
fn decompress_zstd_c_incremental(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
    window_log_max: u32,
) -> Result<(), CompressError> {
    use zstd::stream::raw::{DParameter, Decoder, InBuffer, Operation, OutBuffer};
    let mut dec =
        Decoder::new().map_err(|_| CompressError::Corrupt("Zstd decompressor init failed"))?;
    dec.set_parameter(DParameter::WindowLogMax(window_log_max))
        .map_err(|_| CompressError::Corrupt("Zstd window_log_max rejected"))?;
    out.clear();
    let init = expected_len.min(65_536);
    if out.capacity() < init {
        out.try_reserve_exact(init)
            .map_err(|_| CompressError::OutOfMemory)?;
    }
    out.resize(init, 0);
    let (mut in_pos, mut total, mut in_frame) = (0usize, 0usize, false);
    while in_pos < src.len() || in_frame {
        if total == out.len() && total < expected_len {
            let next_len = out.len().max(4096).saturating_mul(2).min(expected_len);
            let add = next_len - out.len();
            out.try_reserve(add)
                .map_err(|_| CompressError::OutOfMemory)?;
            out.resize(next_len, 0);
        }
        let avail = expected_len - total;
        let mut probe = [0u8; 1];
        let (dst, probing) = if avail == 0 {
            (&mut probe[..], true)
        } else {
            let chunk_end = out.len().min(total + avail);
            (&mut out[total..chunk_end], false)
        };
        let mut ibuf = InBuffer::around(&src[in_pos..]);
        let mut obuf = OutBuffer::around(dst);
        let hint = dec
            .run(&mut ibuf, &mut obuf)
            .map_err(|_| CompressError::Corrupt("Zstd decompression failed"))?;
        let (cons, prod) = (ibuf.pos(), obuf.pos());
        in_pos += cons;
        if prod > 0 {
            if probing {
                return Err(CompressError::Corrupt("Zstd decompressed length mismatch"));
            }
            total += prod;
        }
        in_frame = hint != 0;
        if cons == 0 && prod == 0 {
            if !in_frame && in_pos >= src.len() {
                break;
            }
            return Err(CompressError::Corrupt("Zstd decompression failed"));
        }
    }
    out.truncate(total);
    if total != expected_len {
        return Err(CompressError::Corrupt("Zstd decompressed length mismatch"));
    }
    Ok(())
}

#[cfg(all(
    feature = "io-zstd",
    any(
        test,
        not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))
    )
))]
fn decompress_zstd_ruzstd_incremental(
    src: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), CompressError> {
    use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    use ruzstd::io::Read as _;

    out.clear();
    let mut dec = FrameDecoder::new();
    let mut input = src;
    let mut total = 0usize;
    while !input.is_empty() {
        match dec.init(&mut input) {
            Ok(()) => {}
            Err(FrameDecoderError::ReadFrameHeaderError(ReadFrameHeaderError::SkipFrame {
                length,
                ..
            })) => {
                input = input
                    .get(length as usize..)
                    .ok_or(CompressError::Corrupt("ruzstd skip frame failed"))?;
                continue;
            }
            Err(_) => return Err(CompressError::Corrupt("ruzstd decompression failed")),
        }
        loop {
            dec.decode_blocks(&mut input, BlockDecodingStrategy::UptoBytes(65_536))
                .map_err(|_| CompressError::Corrupt("ruzstd decompression failed"))?;
            loop {
                let avail = dec.can_collect();
                if avail == 0 {
                    break;
                }
                let next_total = total
                    .checked_add(avail)
                    .filter(|&n| n <= expected_len)
                    .ok_or(CompressError::Corrupt(
                        "ruzstd decompressed length mismatch",
                    ))?;
                if out.len() < next_total {
                    let target = out
                        .len()
                        .max(65_536)
                        .saturating_mul(2)
                        .max(next_total)
                        .min(expected_len);
                    out.try_reserve(target - out.len())
                        .map_err(|_| CompressError::OutOfMemory)?;
                    out.resize(target, 0);
                }
                let n = dec
                    .read(&mut out[total..next_total])
                    .map_err(|_| CompressError::Corrupt("ruzstd decompression failed"))?;
                if n == 0 {
                    return Err(CompressError::Corrupt("ruzstd decompression failed"));
                }
                total += n;
            }
            if dec.is_finished() {
                break;
            }
        }
    }
    out.truncate(total);
    if total != expected_len {
        return Err(CompressError::Corrupt(
            "ruzstd decompressed length mismatch",
        ));
    }
    Ok(())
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
    if expected_len > max_bytes {
        return Err(CompressError::OutOfMemory);
    }
    validate_zstd_frames(src, window_log_max, expected_len)?;
    if zstd_should_stream(src.len(), expected_len) {
        return decompress_zstd_c_incremental(src, expected_len, out, window_log_max);
    }
    prepare_out(out, expected_len, max_bytes, true, 0)?;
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
    #[cfg(feature = "io-zstd")]
    {
        #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
        {
            let mut dec = new_zstd_dec(window_log_max)?;
            decompress_zstd_c_with(&mut dec, src, expected_len, out, max_bytes, window_log_max)
        }
        #[cfg(not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri))))]
        {
            validate_zstd_frames(src, window_log_max, expected_len)?;
            if zstd_should_stream(src.len(), expected_len) {
                return decompress_zstd_ruzstd_incremental(src, expected_len, out);
            }
            prepare_out(out, expected_len, max_bytes, true, 0)?;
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
pub struct BlockDecompressor {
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
    pub fn decompress_zstd(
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

const SNAPPY_HM: u32 = 0x1e35_a7bd;
const SNAPPY_SHIFT: u32 = 20;

#[inline(always)]
fn snappy_ld32(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}

#[inline(always)]
fn snappy_ld64(b: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(b[p..p + 8].try_into().unwrap())
}

#[inline(always)]
fn snappy_prep(total: usize, out: &mut Vec<u8>) -> (&mut [u8], usize) {
    let max_len = 96 + total + total / 6;
    if out.len() < max_len {
        out.resize(max_len, 0);
    }
    let (dst, mut op, mut rem) = (&mut out[..max_len], 0usize, total as u64);
    while rem >= 0x80 {
        (dst[op], rem, op) = ((rem as u8) | 0x80, rem >> 7, op + 1);
    }
    (dst[op], op) = (rem as u8, op + 1);
    (dst, op)
}

#[inline(always)]
fn emit_snappy_lit(blk: &[u8], start: usize, len: usize, dst: &mut [u8], op: &mut usize) {
    let p = *op;
    if len <= 16 && start + 16 <= blk.len() && p + 17 <= dst.len() {
        dst[p] = ((len - 1) as u8) << 2;
        dst[p + 1..p + 17].copy_from_slice(&blk[start..start + 16]);
        *op = p + 1 + len;
        return;
    }
    let n = len - 1;
    let hdr = if n < 60 {
        dst[p] = (n as u8) << 2;
        1
    } else {
        let k = (32 - (n as u32).leading_zeros()).div_ceil(8) as usize;
        dst[p] = (59 + k as u8) << 2;
        dst[p + 1..p + 1 + k].copy_from_slice(&(n as u32).to_le_bytes()[..k]);
        1 + k
    };
    dst[p + hdr..p + hdr + len].copy_from_slice(&blk[start..start + len]);
    *op = p + hdr + len;
}

#[inline(always)]
fn emit_snappy_copy(off: usize, mut len: usize, dst: &mut [u8], op: &mut usize) {
    let mut p = *op;
    if len > 64 {
        let o16 = (off as u16).to_le_bytes();
        while len > 64 {
            let s = if len >= 68 { 64 } else { 60 };
            dst[p..p + 3].copy_from_slice(&[(((s - 1) as u8) << 2) | 2, o16[0], o16[1]]);
            (p, len) = (p + 3, len - s);
        }
    }
    let short = len <= 11 && off < 2048;
    if p + 4 <= dst.len() {
        let t1 = ((((off >> 8) as u32) << 5) | (((len - 4) as u32) << 2) | 1)
            | (((off & 0xFF) as u32) << 8);
        let t2 = ((((len - 1) as u32) << 2) | 2) | ((off as u32) << 8);
        dst[p..p + 4].copy_from_slice(&(if short { t1 } else { t2 }).to_le_bytes());
        *op = p + 2 + usize::from(!short);
    } else if short {
        dst[p] = (((off >> 8) as u8) << 5) | (((len - 4) as u8) << 2) | 1;
        dst[p + 1] = off as u8;
        *op = p + 2;
    } else {
        let o16 = (off as u16).to_le_bytes();
        dst[p..p + 3].copy_from_slice(&[(((len - 1) as u8) << 2) | 2, o16[0], o16[1]]);
        *op = p + 3;
    }
}

#[inline(always)]
fn snappy_extend_match(blk: &[u8], cand: usize, ip: usize, end: usize, mut m: usize) -> usize {
    if ip + m + 8 <= end && cand + m + 8 <= end {
        let d0 = snappy_ld64(blk, cand + m) ^ snappy_ld64(blk, ip + m);
        if d0 != 0 {
            return m + (d0.trailing_zeros() >> 3) as usize;
        }
        m += 8;
        while ip + m + 8 <= end && cand + m + 8 <= end {
            let diff = snappy_ld64(blk, cand + m) ^ snappy_ld64(blk, ip + m);
            if diff != 0 {
                return m + (diff.trailing_zeros() >> 3) as usize;
            }
            m += 8;
        }
    }
    while ip + m < end && cand + m < end && blk[cand + m] == blk[ip + m] {
        m += 1;
    }
    m
}

fn compress_snappy_chunk<const STRIDE: usize>(
    blk: &[u8],
    table: &mut [u16; 1 << (32 - SNAPPY_SHIFT)],
    table_dirty: &mut bool,
    dst: &mut [u8],
    op: &mut usize,
) {
    let blk = &blk[..blk.len().min(65536)];
    let len = blk.len();
    if len < 20 {
        if len > 0 {
            emit_snappy_lit(blk, 0, len, dst, op);
        }
        return;
    }
    if *table_dirty {
        table.fill(0);
    }
    *table_dirty = true;
    let limit = len - 16;
    let (mut next_emit, mut ip) = (0usize, STRIDE);
    if ip > limit {
        emit_snappy_lit(blk, 0, len, dst, op);
        return;
    }
    let mut next_v = snappy_ld32(blk, ip);
    let mut next_hash = (next_v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
    'outer: loop {
        let (mut skip, mut next_ip) = (32usize, ip);
        let mut cand;
        loop {
            let (v, h) = (next_v, next_hash);
            let step = if STRIDE == 1 { skip >> 5 } else { STRIDE };
            (ip, next_ip, skip) = (
                next_ip,
                next_ip + step,
                skip + if STRIDE == 1 { 2 } else { 0 },
            );
            if next_ip > limit {
                break 'outer;
            }
            next_v = snappy_ld32(blk, next_ip);
            next_hash = (next_v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
            cand = usize::from(table[h]);
            table[h] = ip as u16;
            if v == snappy_ld32(blk, cand) {
                break;
            }
        }
        if ip > next_emit {
            emit_snappy_lit(blk, next_emit, ip - next_emit, dst, op);
        }
        let m = snappy_extend_match(blk, cand, ip, len, 4);
        emit_snappy_copy(ip - cand, m, dst, op);
        next_emit = ip + m;
        ip = if STRIDE == 1 {
            next_emit
        } else {
            (next_emit + (STRIDE - 1)) & !(STRIDE - 1)
        };
        if ip >= limit {
            break 'outer;
        }
        next_v = snappy_ld32(blk, ip);
        next_hash = (next_v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
    }
    if len > next_emit {
        emit_snappy_lit(blk, next_emit, len - next_emit, dst, op);
    }
}

/// Compresses `hdr || body` into `out` as a single raw Snappy stream, returning written byte count.
pub(crate) fn compress_snappy_parts<const BODY_STRIDE: usize>(
    hdr: &[u8],
    body: &[u8],
    out: &mut Vec<u8>,
) -> usize {
    let (dst, mut op) = snappy_prep(hdr.len() + body.len(), out);
    let mut table = [0u16; 1 << (32 - SNAPPY_SHIFT)];
    let mut table_dirty = false;
    for blk in hdr.chunks(64 * 1024) {
        compress_snappy_chunk::<1>(blk, &mut table, &mut table_dirty, dst, &mut op);
    }
    for blk in body.chunks(64 * 1024) {
        compress_snappy_chunk::<BODY_STRIDE>(blk, &mut table, &mut table_dirty, dst, &mut op);
    }
    op
}

/// Fast-path Snappy compressor for 8-byte integer slices whose values share the high 32 bits.
#[cfg(feature = "fmt-parquet")]
pub(crate) fn compress_snappy_fixed8(hdr: &[u8], body: &[u8], out: &mut Vec<u8>) -> usize {
    debug_assert!(body.len().is_multiple_of(8));
    let (dst, mut op) = snappy_prep(hdr.len() + body.len(), out);
    if !hdr.is_empty() {
        emit_snappy_lit(hdr, 0, hdr.len(), dst, &mut op);
    }
    let chunks = body.as_chunks::<8>().0;
    if chunks.is_empty() {
        return op;
    }
    dst[op] = 7 << 2;
    dst[op + 1..op + 9].copy_from_slice(&chunks[0]);
    op += 9;
    let mut prev = u64::from_le_bytes(chunks[0]);
    for &ch in &chunks[1..] {
        let cur = u64::from_le_bytes(ch);
        let diff = cur ^ prev;
        prev = cur;
        if diff == 0 {
            dst[op] = 0x11;
            dst[op + 1] = 0x08;
            op += 2;
        } else {
            let m = (diff.leading_zeros() >> 3) as usize;
            if m >= 4 {
                let l = 8 - m;
                let mask = (1u64 << (l * 8)) - 1;
                let lit = ((l as u64 - 1) << 2) | ((cur & mask) << 8);
                let cp = ((((m as u64 - 4) << 2) | 1) | (8u64 << 8)) << ((1 + l) * 8);
                dst[op..op + 8].copy_from_slice(&(lit | cp).to_le_bytes());
                op += 3 + l;
            } else {
                dst[op] = 7 << 2;
                dst[op + 1..op + 9].copy_from_slice(&ch);
                op += 9;
            }
        }
    }
    op
}

/// Record-boundary Snappy compressor for prefix-sharing short `VarBytes` pages.
/// Returns `None` if the first 32 records do not share 4-byte prefixes (caller falls back).
#[cfg(feature = "fmt-parquet")]
pub(crate) fn compress_snappy_varbytes(
    hdr: &[u8],
    data: &[u8],
    offsets: &[u32],
    out: &mut Vec<u8>,
) -> Option<usize> {
    let nv = offsets.len().saturating_sub(1);
    if nv < 64 {
        return None;
    }
    let (base, end) = (offsets[0] as usize, offsets[nv] as usize);
    if end - base > nv.saturating_mul(52) {
        return None;
    }
    let mut table = [0u16; 1 << (32 - SNAPPY_SHIFT)];
    let (mut hits, mut base_pref) = (0usize, usize::MAX);
    for w in offsets[..33].windows(2) {
        let (s, e) = (w[0] as usize, w[1] as usize);
        if e - s < 8 {
            continue;
        }
        let p4 = s + 4;
        if p4 - base >= 65_536 {
            return None;
        }
        let v = snappy_ld32(data, p4);
        let h = (v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
        let prev = usize::from(table[h]);
        table[h] = (p4 - base) as u16;
        if prev != 0 && base + prev < p4 && snappy_ld32(data, base + prev) == v {
            hits += 1;
            let m = snappy_extend_match(data, base + prev, p4, e, 4);
            base_pref = base_pref.min(m);
        }
    }
    if hits < 8 {
        return None;
    }
    let ext_off = base_pref.saturating_sub(1);
    let (dst, mut op) = snappy_prep(hdr.len() + (end - base), out);
    let mut table_dirty = true;
    for blk in hdr.chunks(64 * 1024) {
        compress_snappy_chunk::<1>(blk, &mut table, &mut table_dirty, dst, &mut op);
    }
    let mut r = 0usize;
    while r < nv {
        let c_start = offsets[r] as usize;
        if (offsets[r + 1] as usize) - c_start > 65_536 {
            let rec = &data[c_start..offsets[r + 1] as usize];
            for blk in rec.chunks(64 * 1024) {
                compress_snappy_chunk::<1>(blk, &mut table, &mut table_dirty, dst, &mut op);
            }
            r += 1;
            continue;
        }
        let r0 = r;
        while r < nv && (offsets[r + 1] as usize) - c_start <= 65_536 {
            r += 1;
        }
        let blk = &data[c_start..offsets[r] as usize];
        if table_dirty {
            table.fill(0);
        }
        table_dirty = true;
        let mut next_emit = 0usize;
        for w in offsets[r0..=r].windows(2) {
            let (rec_pos, rec_end) = ((w[0] as usize) - c_start, (w[1] as usize) - c_start);
            if rec_end - rec_pos < 8 {
                continue;
            }
            let p4 = rec_pos + 4;
            let v = snappy_ld32(blk, p4);
            let mut cand = 0usize;
            if ext_off >= 3 && p4 + ext_off + 4 <= rec_end {
                let h2 = (snappy_ld32(blk, p4 + ext_off).wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT)
                    as usize;
                let c2 = usize::from(table[h2]);
                table[h2] = p4 as u16;
                if c2 != 0 && c2 < p4 && v == snappy_ld32(blk, c2) {
                    cand = c2;
                }
            }
            let h1 = (v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
            let c1 = usize::from(table[h1]);
            table[h1] = p4 as u16;
            if cand == 0 {
                if c1 == 0 || c1 >= p4 || v != snappy_ld32(blk, c1) {
                    continue;
                }
                cand = c1;
            }
            let (mut ip, mut init_m) = (p4, 4usize);
            if ip >= next_emit + 4 && snappy_ld32(blk, cand - 4) == snappy_ld32(blk, ip - 4) {
                ip -= 4;
                cand -= 4;
                init_m = 8;
            }
            if ip > next_emit {
                emit_snappy_lit(blk, next_emit, ip - next_emit, dst, &mut op);
            }
            let m = snappy_extend_match(blk, cand, ip, rec_end, init_m);
            emit_snappy_copy(ip - cand, m, dst, &mut op);
            next_emit = ip + m;
        }
        if blk.len() > next_emit {
            emit_snappy_lit(blk, next_emit, blk.len() - next_emit, dst, &mut op);
        }
    }
    Some(op)
}

fn compress_snappy_raw(src: &[u8], dst: &mut Vec<u8>) -> Result<(), CompressError> {
    let _ = u32::try_from(src.len()).map_err(|_| CompressError::OutOfMemory)?;
    let max_len = src
        .len()
        .checked_add(src.len() / 6)
        .and_then(|n| n.checked_add(96))
        .ok_or(CompressError::OutOfMemory)?;
    dst.clear();
    dst.try_reserve(max_len)
        .map_err(|_| CompressError::OutOfMemory)?;
    let n = compress_snappy_parts::<1>(&[], src, dst);
    dst.truncate(n);
    Ok(())
}

/// Compresses `src` as a raw LZ4 block into `dst` (clearing `dst` first).
pub fn compress_lz4_raw(src: &[u8], dst: &mut Vec<u8>) -> Result<(), CompressError> {
    dst.clear();
    if src.is_empty() {
        return Ok(());
    }
    let _ = u32::try_from(src.len()).map_err(|_| CompressError::OutOfMemory)?;
    let reserve = src
        .len()
        .checked_add(src.len() / 255)
        .and_then(|n| n.checked_add(16))
        .ok_or(CompressError::OutOfMemory)?;
    dst.try_reserve(reserve)
        .map_err(|_| CompressError::OutOfMemory)?;

    #[inline(always)]
    fn push_ext(n: usize, out: &mut Vec<u8>) {
        if n < 15 {
            return;
        }
        let mut rem = n - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    #[inline(always)]
    fn ld32(b: &[u8], p: usize) -> u32 {
        u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
    }

    let mut tab = [u32::MAX; 1 << 12];
    let (mut anchor, mut ip) = (0usize, 0usize);
    let len = src.len();
    while ip + 12 < len {
        let h = (ld32(src, ip).wrapping_mul(2_654_435_761) >> 20) as usize;
        let cand = core::mem::replace(&mut tab[h], ip as u32) as usize;
        if cand == u32::MAX as usize || ip - cand > 65_535 || src[cand..cand + 4] != src[ip..ip + 4]
        {
            ip += 1;
            continue;
        }
        let mut m = 4usize;
        while ip + m + 5 < len && src[cand + m] == src[ip + m] {
            m += 1;
        }
        let lit = ip - anchor;
        let mex = m - 4;
        dst.push(((lit.min(15) as u8) << 4) | (mex.min(15) as u8));
        push_ext(lit, dst);
        dst.extend_from_slice(&src[anchor..ip]);
        dst.extend_from_slice(&((ip - cand) as u16).to_le_bytes());
        push_ext(mex, dst);
        ip += m;
        anchor = ip;
    }
    let rem = &src[anchor..];
    dst.push((rem.len().min(15) as u8) << 4);
    push_ext(rem.len(), dst);
    dst.extend_from_slice(rem);
    Ok(())
}

/// Appends a standard LZ4 Frame (`0x184D2204`, independent 64 KiB blocks) encoding `src` to `dst`.
pub fn append_lz4_frame(src: &[u8], dst: &mut Vec<u8>) -> Result<(), CompressError> {
    dst.try_reserve(15)
        .map_err(|_| CompressError::OutOfMemory)?;
    dst.extend_from_slice(&LZ4_FRAME_MAGIC.to_le_bytes());
    dst.extend_from_slice(&[0x60, 0x40, (xxh32_seed0(&[0x60, 0x40]) >> 8) as u8]);
    let mut blk = Vec::new();
    for ch in src.chunks(64 << 10) {
        compress_lz4_raw(ch, &mut blk)?;
        let (hdr, payload) = if blk.len() < ch.len() {
            (blk.len() as u32, blk.as_slice())
        } else {
            ((ch.len() as u32) | 0x8000_0000, ch)
        };
        dst.try_reserve(4 + payload.len())
            .map_err(|_| CompressError::OutOfMemory)?;
        dst.extend_from_slice(&hdr.to_le_bytes());
        dst.extend_from_slice(payload);
    }
    dst.extend_from_slice(&0u32.to_le_bytes());
    Ok(())
}

/// Compresses `src` as a standard LZ4 Frame (`0x184D2204`, independent 64 KiB blocks) into `dst`.
pub fn compress_lz4_frame(src: &[u8], dst: &mut Vec<u8>) -> Result<(), CompressError> {
    dst.clear();
    append_lz4_frame(src, dst)
}

/// Compresses `src` with Zstandard at `level`, appending the frame to `dst`.
pub fn append_zstd_level(src: &[u8], level: i32, dst: &mut Vec<u8>) -> Result<(), CompressError> {
    #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
    {
        let compressed = zstd::bulk::compress(src, level)
            .map_err(|_| CompressError::Corrupt("Zstd compression failed"))?;
        dst.try_reserve(compressed.len())
            .map_err(|_| CompressError::OutOfMemory)?;
        dst.extend_from_slice(&compressed);
        Ok(())
    }
    #[cfg(not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri))))]
    {
        let _ = (src, level, dst);
        Err(CompressError::Unsupported(
            "Zstd compression requires native `io-zstd-c`",
        ))
    }
}

/// Compresses `src` into `dst` according to `codec` (`Uncompressed`, pure-Rust `Snappy` &
/// `Lz4Raw`, `Gzip` via `zlib-rs` on native or `miniz_oxide` on Wasm/Miri when `io-gzip` is
/// enabled, and native `Zstd` when `io-zstd-c` is active).
///
/// Returns [`CompressError::Unsupported`] when the requested codec is unavailable on the current
/// target or Cargo feature set (for example `Zstd` on non-C WebAssembly builds).
pub fn compress_block(codec: Codec, src: &[u8], dst: &mut Vec<u8>) -> Result<(), CompressError> {
    match codec {
        Codec::Uncompressed => {
            dst.clear();
            dst.try_reserve(src.len())
                .map_err(|_| CompressError::OutOfMemory)?;
            dst.extend_from_slice(src);
            Ok(())
        }
        Codec::Snappy => compress_snappy_raw(src, dst),
        Codec::Lz4Raw => compress_lz4_raw(src, dst),
        Codec::Gzip => {
            #[cfg(all(feature = "io-gzip", not(target_family = "wasm"), not(miri)))]
            {
                let bound = zlib_rs::compress_bound(src.len()).saturating_add(32);
                dst.clear();
                dst.try_reserve(bound)
                    .map_err(|_| CompressError::OutOfMemory)?;
                dst.resize(bound, 0);
                let cfg = zlib_rs::DeflateConfig {
                    window_bits: 16 + 15,
                    ..zlib_rs::DeflateConfig::new(6)
                };
                let (written, rc) = zlib_rs::compress_slice(dst, src, cfg);
                if rc != zlib_rs::ReturnCode::Ok {
                    return Err(CompressError::Corrupt("Gzip compression failed"));
                }
                let n = written.len();
                dst.truncate(n);
                Ok(())
            }
            #[cfg(all(feature = "io-gzip", any(target_family = "wasm", miri)))]
            {
                let crc = crate::io::checksum::crc32_ieee(src);
                let def = miniz_oxide::deflate::compress_to_vec(src, 6);
                dst.clear();
                dst.try_reserve(18usize.saturating_add(def.len()))
                    .map_err(|_| CompressError::OutOfMemory)?;
                dst.extend_from_slice(&[0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255]);
                dst.extend_from_slice(&def);
                dst.extend_from_slice(&crc.to_le_bytes());
                dst.extend_from_slice(&(src.len() as u32).to_le_bytes());
                Ok(())
            }
            #[cfg(not(feature = "io-gzip"))]
            {
                let _ = (src, dst);
                Err(CompressError::Unsupported(
                    "Gzip compression requires the `io-gzip` feature",
                ))
            }
        }
        Codec::Zstd => {
            dst.clear();
            append_zstd_level(src, 3, dst)
        }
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
        let prefixes: &[usize] = if cfg!(miri) {
            &[1, 7, 16, 20]
        } else {
            &[1, 3, 7, 15, 16, 20, 24]
        };
        let miri_offsets: &[usize] = &[1, 2, 3, 4, 7, 15, 16, 20];
        let miri_lens: &[usize] = &[1, 4, 7, 15, 16, 17, 32, 64];
        for &prefix_len in prefixes {
            let prefix: Vec<u8> = (0..prefix_len).map(|i| b'a' + (i as u8 % 26)).collect();
            for offset in 1..=20usize {
                if offset > prefix_len || (cfg!(miri) && !miri_offsets.contains(&offset)) {
                    continue;
                }
                for len in 1..=64usize {
                    if cfg!(miri) && !miri_lens.contains(&len) {
                        continue;
                    }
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
        let crc = crate::io::checksum::crc32_ieee(payload);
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

    #[cfg(feature = "io-zstd")]
    #[test]
    fn zstd_corrupt_high_expansion_streams_without_eager_allocation() {
        let fake_blocks: usize = if cfg!(miri) { 12 } else { 2048 };
        let claimed: usize = fake_blocks * (128 << 10);
        // Corrupt Zstd frame: valid 128 KiB window header + fake 1-byte compressed blocks whose
        // static upper bound reaches `claimed` (> 1 MiB and > 16x expansion).
        let build_corrupt = |with_fcs: bool| {
            let mut frame = Vec::new();
            frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
            frame.push(if with_fcs { 0xC0 } else { 0x00 }); // 8-byte FCS or none; single_segment=0
            frame.push(7u8 << 3); // window = 1 << 17 = 128 KiB
            if with_fcs {
                frame.extend_from_slice(&(claimed as u64).to_le_bytes());
            }
            for i in 0..fake_blocks {
                let last = u32::from(i + 1 == fake_blocks);
                let hdr: u32 = (1u32 << 3) | (2u32 << 1) | last; // compressed block, 1 byte
                frame.extend_from_slice(&hdr.to_le_bytes()[..3]);
                frame.push(0xFF); // invalid compressed block byte
            }
            frame
        };

        for with_fcs in [false, true] {
            let corrupt = build_corrupt(with_fcs);
            let mut out = Vec::new();
            assert!(matches!(
                decompress_zstd(&corrupt, claimed, &mut out, claimed),
                Err(CompressError::Corrupt(_))
            ));
            assert!(
                out.capacity() <= 128 * 1024,
                "corrupt Zstd frame eagerly allocated {} bytes",
                out.capacity()
            );

            let mut out_rust = Vec::new();
            assert!(matches!(
                decompress_zstd_ruzstd_incremental(&corrupt, claimed, &mut out_rust),
                Err(CompressError::Corrupt(_))
            ));
            assert!(
                out_rust.capacity() <= 128 * 1024,
                "ruzstd incremental path eagerly allocated {} bytes",
                out_rust.capacity()
            );
        }

        // Valid multi-frame Zstd stream via RLE blocks succeeds identically through both native
        // and pure-Rust incremental paths (sized > 1 MiB on native to exercise streaming trigger).
        let (blk_sz, n_a, n_b): (usize, usize, usize) = if cfg!(miri) {
            (8 << 10, 2, 1)
        } else {
            (128 << 10, 8, 4)
        };
        let mut valid = Vec::new();
        for (byte, blocks) in [(b'A', n_a), (b'B', n_b)] {
            valid.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
            valid.push(0x00); // no FCS, single_segment = 0
            valid.push(7u8 << 3); // 128 KiB window
            for i in 0..blocks {
                let last = u32::from(i + 1 == blocks);
                let hdr: u32 = ((blk_sz as u32) << 3) | (1u32 << 1) | last; // RLE block
                valid.extend_from_slice(&hdr.to_le_bytes()[..3]);
                valid.push(byte);
            }
        }
        let expected_len = (n_a + n_b) * blk_sz;
        let mut out_native = Vec::new();
        decompress_zstd(&valid, expected_len, &mut out_native, expected_len).unwrap();
        assert_eq!(out_native.len(), expected_len);
        assert!(out_native[..n_a * blk_sz].iter().all(|&b| b == b'A'));
        assert!(out_native[n_a * blk_sz..].iter().all(|&b| b == b'B'));

        let mut out_rust = Vec::new();
        decompress_zstd_ruzstd_incremental(&valid, expected_len, &mut out_rust).unwrap();
        assert_eq!(out_rust, out_native);
    }

    #[cfg(all(feature = "io-gzip", not(target_family = "wasm"), not(miri)))]
    #[test]
    fn gzip_multi_member_incremental_handles_valid_and_corrupt_trailing_without_eager_alloc() {
        let make_gzip_member = |payload: &[u8]| {
            let deflated = miniz_oxide::deflate::compress_to_vec(payload, 6);
            let mut gz = alloc::vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
            gz.extend_from_slice(&deflated);
            gz.extend_from_slice(&crate::io::checksum::crc32_ieee(payload).to_le_bytes());
            gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            gz
        };

        // 1. Valid member followed by corrupt trailing bytes claiming 256 MiB must fail
        //    incrementally without eagerly allocating 256 MiB.
        const CLAIMED: usize = 256 * 1024 * 1024;
        let part_a = alloc::vec![b'A'; 100 * 1024];
        let mut corrupt_big = make_gzip_member(&part_a);
        // 260 KiB of corrupt trailing bytes passes RFC 1951's 1032x expansion cap for 256 MiB.
        corrupt_big.extend(core::iter::repeat_n(0xDEu8, 260 * 1024));
        let mut out = Vec::new();
        assert!(matches!(
            decompress_gzip(&corrupt_big, CLAIMED, &mut out, CLAIMED),
            Err(CompressError::Corrupt(_))
        ));
        assert!(
            out.capacity() <= 512 * 1024,
            "corrupt trailing gzip eagerly allocated {} bytes",
            out.capacity()
        );
        // Also verify small trailing-garbage payload fails cleanly.
        let mut corrupt_trailing = make_gzip_member(&part_a);
        corrupt_trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11, 0x22, 0x33]);
        let mut out_small = Vec::new();
        assert!(matches!(
            decompress_gzip(&corrupt_trailing, 150 * 1024, &mut out_small, 1024 * 1024),
            Err(CompressError::Corrupt(_))
        ));

        // 2. Valid two-member gzip stream (> 64 KiB and > 16x expansion) decodes both members.
        let part_b = alloc::vec![b'B'; 100 * 1024];
        let mut two_member = make_gzip_member(&part_a);
        two_member.extend_from_slice(&make_gzip_member(&part_b));
        let mut out_multi = Vec::new();
        decompress_gzip(
            &two_member,
            part_a.len() + part_b.len(),
            &mut out_multi,
            1024 * 1024,
        )
        .unwrap();
        assert_eq!(out_multi.len(), part_a.len() + part_b.len());
        assert!(out_multi[..part_a.len()].iter().all(|&b| b == b'A'));
        assert!(out_multi[part_a.len()..].iter().all(|&b| b == b'B'));
    }

    #[test]
    fn compress_block_roundtrips_all_enabled_codecs() {
        let mut big = Vec::with_capacity(if cfg!(miri) { 2048 } else { 80 * 1024 });
        let n_recs = if cfg!(miri) { 32u32 } else { 2048u32 };
        for i in 0..n_recs {
            big.extend_from_slice(b"{\"key\":\"stury-columnar-page\",\"n\":");
            big.extend_from_slice(&i.to_le_bytes());
            big.extend_from_slice(b",\"pad\":\"aaaaaaaaaaaaaaaa\"}\n");
        }
        let samples: &[&[u8]] = &[
            b"",
            b"a",
            b"hello world",
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            b"abcabcabcabcabcabcxyz1234567890abcabcabcabc",
            &big,
        ];

        let mut comp = Vec::new();
        let mut decomp = Vec::new();
        for &codec in &[
            Codec::Uncompressed,
            Codec::Snappy,
            Codec::Lz4Raw,
            Codec::Gzip,
            Codec::Zstd,
        ] {
            for &sample in samples {
                let res = compress_block(codec, sample, &mut comp);
                match codec {
                    Codec::Gzip if !cfg!(feature = "io-gzip") => {
                        assert!(matches!(res, Err(CompressError::Unsupported(_))));
                        continue;
                    }
                    Codec::Zstd
                        if !cfg!(all(
                            feature = "io-zstd-c",
                            not(target_family = "wasm"),
                            not(miri)
                        )) =>
                    {
                        assert!(matches!(res, Err(CompressError::Unsupported(_))));
                        continue;
                    }
                    _ => res.unwrap(),
                }
                if sample.len() > 1024 && codec != Codec::Uncompressed {
                    assert!(
                        comp.len() < sample.len(),
                        "{codec:?} failed to shrink repetitive block ({} vs {})",
                        comp.len(),
                        sample.len()
                    );
                }
                decompress_block(codec, &comp, sample.len(), &mut decomp, 1 << 20).unwrap();
                assert_eq!(
                    decomp.as_slice(),
                    sample,
                    "round-trip mismatch for {codec:?} len={}",
                    sample.len()
                );
            }
        }
    }

    #[test]
    fn lz4_frame_dependent_blocks_checksums_and_streaming_reader() {
        let mut payload = Vec::new();
        let reps = if cfg!(miri) { 16u32 } else { 4096u32 };
        for i in 0..reps {
            payload.extend_from_slice(b"{\"id\":");
            payload.extend_from_slice(&i.to_le_bytes());
            payload.extend_from_slice(b",\"msg\":\"stury-lz4-stream-test-payload\"}\n");
        }
        let mut frame = Vec::new();
        compress_lz4_frame(&payload, &mut frame).unwrap();
        assert!(frame.len() < payload.len());

        let mut oneshot = Vec::new();
        decompress_lz4_frame(&frame, Some(payload.len()), &mut oneshot, payload.len()).unwrap();
        assert_eq!(oneshot, payload);

        let mut multi = Vec::new();
        multi.extend_from_slice(&0x184D_2A53u32.to_le_bytes());
        multi.extend_from_slice(&3u32.to_le_bytes());
        multi.extend_from_slice(b"XYZ");
        multi.extend_from_slice(&frame);
        multi.extend_from_slice(&frame);

        let mut reader = Lz4FrameReader::new(multi.as_slice());
        let mut streamed = Vec::new();
        let mut chunk = [0u8; 7];
        loop {
            let n = reader.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            streamed.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(streamed.len(), payload.len() * 2);
        assert_eq!(&streamed[..payload.len()], payload.as_slice());
        assert_eq!(&streamed[payload.len()..], payload.as_slice());

        // Dependent multi-block frame with block checksum + content size + content checksum.
        let mut dep = Vec::new();
        dep.extend_from_slice(&LZ4_FRAME_MAGIC.to_le_bytes());
        let mut hdr = [0u8; 10];
        hdr[0] = 0x5C;
        hdr[1] = 0x40;
        hdr[2..10].copy_from_slice(&16u64.to_le_bytes());
        dep.extend_from_slice(&hdr);
        dep.push((xxh32_seed0(&hdr) >> 8) as u8);
        let b1 = b"abcdefgh";
        dep.extend_from_slice(&(8u32 | 0x8000_0000).to_le_bytes());
        dep.extend_from_slice(b1);
        dep.extend_from_slice(&xxh32_seed0(b1).to_le_bytes());
        let b2: [u8; 3] = [0x04, 8, 0];
        dep.extend_from_slice(&(b2.len() as u32).to_le_bytes());
        dep.extend_from_slice(&b2);
        dep.extend_from_slice(&xxh32_seed0(&b2).to_le_bytes());
        dep.extend_from_slice(&0u32.to_le_bytes());
        dep.extend_from_slice(&xxh32_seed0(b"abcdefghabcdefgh").to_le_bytes());

        let mut dep_out = Vec::new();
        decompress_lz4_frame(&dep, Some(16), &mut dep_out, 64).unwrap();
        assert_eq!(&dep_out, b"abcdefghabcdefgh");

        let mut dep_reader = Lz4FrameReader::new(dep.as_slice());
        let mut dep_stream = [0u8; 32];
        let mut total = 0;
        loop {
            let n = dep_reader.read(&mut dep_stream[total..]).unwrap();
            if n == 0 {
                break;
            }
            total += n;
        }
        assert_eq!(&dep_stream[..total], b"abcdefghabcdefgh");

        // Corrupt content checksum rejected by both one-shot and streaming readers.
        let mut bad_cchk = dep.clone();
        *bad_cchk.last_mut().unwrap() ^= 0xFF;
        assert!(decompress_lz4_frame(&bad_cchk, Some(16), &mut dep_out, 64).is_err());
        let mut bad_reader = Lz4FrameReader::new(bad_cchk.as_slice());
        let mut sink = [0u8; 32];
        let mut saw_err = false;
        loop {
            match bad_reader.read(&mut sink) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(e) => {
                    assert_eq!(e, IoError::Corrupt);
                    saw_err = true;
                    break;
                }
            }
        }
        assert!(saw_err);

        // Max output limit enforcement in streaming reader.
        let mut capped = Lz4FrameReader::new(dep.as_slice()).with_max_output_bytes(8);
        assert_eq!(capped.read(&mut sink), Err(IoError::OutOfMemory));
    }
}
