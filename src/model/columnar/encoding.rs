//! Codec-neutral columnar integer encodings (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Provides shared bit-width calculation, ULEB128 varints, ZigZag signed coding, compile-time
//! unrolled 32-lane LSB bit-packing/unpacking (`0..=32` and `0..=64` bits), Hybrid RLE /
//! Bit-Packed streaming encode/decode, and `DELTA_BINARY_PACKED` streaming encode/decode for
//! reuse across Parquet, `.sty`, and other Layer-5 columnar formats.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use alloc::vec::Vec;
use core::fmt;

/// Maximum permitted `DELTA_BINARY_PACKED` block size (`1 Mi` values per block).
const MAX_DELTA_BLOCK_SIZE: usize = 1 << 20;

/// Error returned while decoding bit-packed, varint, RLE, or delta-encoded streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum EncodingError {
    /// Input stream ended before a complete varint, header, or block was read.
    UnexpectedEof(&'static str),
    /// Encoded bit width, varint, or block geometry was invalid or overflowed.
    Corrupt(&'static str),
    /// Heap allocation failed while reserving decoding state.
    OutOfMemory,
}

impl fmt::Display for EncodingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof(msg) => write!(f, "unexpected EOF in encoded stream: {msg}"),
            Self::Corrupt(msg) => write!(f, "corrupt encoded stream: {msg}"),
            Self::OutOfMemory => f.write_str("out of memory while decoding stream"),
        }
    }
}

impl core::error::Error for EncodingError {}

/// Returns the minimum number of bits required to represent `max_val` (`0..=64`).
#[inline]
#[must_use]
pub(crate) const fn bit_width(max_val: u64) -> u8 {
    (64 - max_val.leading_zeros()) as u8
}

/// Returns the minimum number of bits required to represent a 32-bit unsigned `max_val` (`0..=32`).
#[inline]
#[must_use]
pub(crate) const fn bit_width_u32(max_val: u32) -> u8 {
    (32 - max_val.leading_zeros()) as u8
}

/// Encodes a signed 64-bit integer into an unsigned 64-bit integer using ZigZag coding.
#[inline]
#[must_use]
pub(crate) const fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Decodes a ZigZag-encoded unsigned 64-bit integer back into a signed 64-bit integer.
#[inline]
#[must_use]
pub(crate) const fn zigzag_decode(n: u64) -> i64 {
    ((n >> 1) as i64) ^ -((n & 1) as i64)
}

/// Decodes a ZigZag-encoded unsigned 32-bit integer back into a signed 32-bit integer.
#[inline]
#[must_use]
pub(crate) const fn zigzag_decode_i32(n: u32) -> i32 {
    ((n >> 1) as i32) ^ -((n & 1) as i32)
}

/// Writes an unsigned 64-bit integer in ULEB128 varint encoding to `out`.
#[inline]
pub(crate) fn write_uleb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        out.push(if v != 0 { b | 0x80 } else { b });
        if v == 0 {
            break;
        }
    }
}

/// Reads an unsigned LEB128 varint (`u64`) from `src` starting at `*pos`.
#[inline]
pub(crate) fn read_uleb128(src: &[u8], pos: &mut usize) -> Result<u64, EncodingError> {
    let mut out = 0u64;
    let mut shift = 0u32;
    loop {
        let Some(&b) = src.get(*pos) else {
            return Err(EncodingError::UnexpectedEof("truncated varint"));
        };
        *pos += 1;
        if shift == 63 && (b & 0xFE) != 0 {
            return Err(EncodingError::Corrupt("varint64 overflow"));
        }
        out |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift >= 70 {
            return Err(EncodingError::Corrupt("varint64 too long"));
        }
    }
}

/// Writes a ZigZag-encoded signed 64-bit varint to `out`.
#[inline]
pub(crate) fn write_zigzag_i64(v: i64, out: &mut Vec<u8>) {
    write_uleb128(zigzag_encode(v), out);
}

/// Reads a ZigZag-encoded signed 64-bit varint from `src` starting at `*pos`.
#[inline]
pub(crate) fn read_zigzag_i64(src: &[u8], pos: &mut usize) -> Result<i64, EncodingError> {
    Ok(zigzag_decode(read_uleb128(src, pos)?))
}

/// Unpacks a single `BW`-bit value at lane `LANE` from `src` (length `BW * 4`).
#[inline(always)]
fn extract_lane<const BW: usize, const LANE: usize>(src: &[u8]) -> u32 {
    const {
        assert!(BW >= 1 && BW <= 31);
        assert!(LANE < 32);
    }
    let bit_pos = LANE * BW;
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let mask = (1u32 << BW) - 1;
    let block_bytes = BW * 4;
    if byte_idx + 8 <= block_bytes {
        let w = u64::from_le_bytes(src[byte_idx..byte_idx + 8].try_into().unwrap());
        ((w >> bit_off) as u32) & mask
    } else if byte_idx + 4 <= block_bytes && bit_off + BW <= 32 {
        let w = u32::from_le_bytes(src[byte_idx..byte_idx + 4].try_into().unwrap());
        (w >> bit_off) & mask
    } else {
        let mut tmp = [0u8; 8];
        let rem = block_bytes - byte_idx;
        tmp[..rem].copy_from_slice(&src[byte_idx..block_bytes]);
        let w = u64::from_le_bytes(tmp);
        ((w >> bit_off) as u32) & mask
    }
}

macro_rules! unpack32_lanes {
    ($src:expr, $out:expr, $bw:ident, $($lane:literal),+ $(,)?) => {
        $(
            $out[$lane] = extract_lane::<$bw, $lane>($src);
        )+
    };
}

/// Compile-time specialized 32-value bit-unpacker for `1 <= BW <= 31`.
#[inline]
fn unpack32_const<const BW: usize>(src: &[u8], out: &mut [u32; 32]) {
    let block = &src[..BW * 4];
    unpack32_lanes!(
        block, out, BW, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    );
}

macro_rules! dispatch_unpack32 {
    ($bw:expr, $src:expr, $out:expr; $($w:literal),+ $(,)?) => {
        match $bw {
            0 => *$out = [0; 32],
            $($w => unpack32_const::<$w>($src, $out),)+
            32 => {
                let (chunks, _) = $src.as_chunks::<4>();
                for (dst, &chunk) in $out.iter_mut().zip(chunks) {
                    *dst = u32::from_le_bytes(chunk);
                }
            }
            _ => unreachable!("bit_width > 32"),
        }
    };
}

/// Unpacks 32 LSB-packed `bit_width`-bit unsigned integers (`bit_width <= 32`) from `src` into
/// `out`.
///
/// # Panics
/// Panics if `bit_width > 32` or `src.len() < (bit_width as usize) * 4`.
#[inline]
pub(crate) fn unpack32_u32(src: &[u8], bit_width: u8, out: &mut [u32; 32]) {
    debug_assert!(bit_width <= 32);
    debug_assert!(src.len() >= (bit_width as usize) * 4);
    dispatch_unpack32!(
        bit_width, src, out;
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    );
}

/// Packs 32 unsigned integers at `bit_width` (`0..=32`) bits per lane (LSB-first) into the first
/// `(bit_width as usize) * 4` bytes of `out`.
///
/// # Panics
/// Panics if `bit_width > 32` or `out.len() < (bit_width as usize) * 4`.
#[inline]
pub(crate) fn pack32_u32(vals: &[u32; 32], bit_width: u8, out: &mut [u8]) {
    assert!(bit_width <= 32, "bit_width > 32");
    let bytes = usize::from(bit_width) * 4;
    assert!(out.len() >= bytes, "pack32_u32 output buffer too small");
    if bit_width == 0 {
        return;
    }
    if bit_width == 32 {
        let (chunks, _) = out[..128].as_chunks_mut::<4>();
        for (&v, dst) in vals.iter().zip(chunks) {
            *dst = v.to_le_bytes();
        }
        return;
    }
    let mask = (1u64 << bit_width) - 1;
    let (mut acc, mut bits, mut pos) = (0u64, 0u32, 0usize);
    for &v in vals {
        acc |= (u64::from(v) & mask) << bits;
        bits += u32::from(bit_width);
        while bits >= 8 {
            out[pos] = acc as u8;
            pos += 1;
            acc >>= 8;
            bits -= 8;
        }
    }
}

/// Unpacks 32 LSB-packed `bit_width`-bit unsigned integers (`bit_width <= 64`) from `src` into
/// `out`.
///
/// # Panics
/// Panics if `bit_width > 64` or `src.len() < (bit_width as usize) * 4`.
#[inline]
pub(crate) fn unpack32_u64(src: &[u8], bit_width: u8, out: &mut [u64; 32]) {
    if bit_width <= 32 {
        let mut tmp = [0u32; 32];
        unpack32_u32(src, bit_width, &mut tmp);
        for i in 0..32 {
            out[i] = u64::from(tmp[i]);
        }
        return;
    }
    if bit_width == 64 {
        let (chunks, _) = src.as_chunks::<8>();
        for (dst, &chunk) in out.iter_mut().zip(chunks) {
            *dst = u64::from_le_bytes(chunk);
        }
        return;
    }
    let bw = bit_width as usize;
    let mask = (1u64 << bw) - 1;
    let block_bytes = bw * 4;
    for (lane, dst) in out.iter_mut().enumerate() {
        let bit_pos = lane * bw;
        let byte_idx = bit_pos >> 3;
        let bit_off = bit_pos & 7;
        // Up to 9 bytes may be spanned for bw in 57..=63 when bit_off > 0.
        let mut lo_bytes = [0u8; 8];
        let avail = (block_bytes - byte_idx).min(8);
        lo_bytes[..avail].copy_from_slice(&src[byte_idx..byte_idx + avail]);
        let mut v = u64::from_le_bytes(lo_bytes) >> bit_off;
        if bit_off + bw > 64 {
            let hi = u64::from(src[byte_idx + 8]);
            v |= hi << (64 - bit_off);
        }
        *dst = v & mask;
    }
}

/// Packs 32 unsigned 64-bit integers at `bit_width` (`0..=64`) bits per lane (LSB-first) into the
/// first `(bit_width as usize) * 4` bytes of `out`.
///
/// # Panics
/// Panics if `bit_width > 64` or `out.len() < (bit_width as usize) * 4`.
#[inline]
pub(crate) fn pack32_u64(vals: &[u64; 32], bit_width: u8, out: &mut [u8]) {
    assert!(bit_width <= 64, "bit_width > 64");
    let bytes = usize::from(bit_width) * 4;
    assert!(out.len() >= bytes, "pack32_u64 output buffer too small");
    if bit_width == 0 {
        return;
    }
    if bit_width == 64 {
        let (chunks, _) = out[..256].as_chunks_mut::<8>();
        for (&v, dst) in vals.iter().zip(chunks) {
            *dst = v.to_le_bytes();
        }
        return;
    }
    let mask = (1u128 << bit_width) - 1;
    let (mut acc, mut bits, mut pos) = (0u128, 0u32, 0usize);
    for &v in vals {
        acc |= (u128::from(v) & mask) << bits;
        bits += u32::from(bit_width);
        while bits >= 8 {
            out[pos] = acc as u8;
            pos += 1;
            acc >>= 8;
            bits -= 8;
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
enum RleRun {
    #[default]
    Empty,
    /// Repeated scalar value for `rem` remaining entries.
    Repeat { value: u32, rem: usize },
    /// Bit-packed run with `rem_groups` remaining 8-value groups in `data[pos..]`,
    /// plus `buf_pos..buf_len` buffered decoded values in `buf`.
    BitPacked { rem_groups: usize },
}

/// Lifetime-free streaming Hybrid RLE / Bit-Packed decoder cursor (`bit_width <= 32`) that borrows
/// its backing slice per call, enabling bounded-chunk streaming decode and `O(runs)` skips.
#[derive(Debug, Clone, Default)]
pub(crate) struct RleStreamState {
    pos: usize,
    bit_width: u8,
    run: RleRun,
    buf: [u32; 32],
    buf_pos: usize,
    buf_len: usize,
}

impl RleStreamState {
    /// Creates a new Hybrid RLE / Bit-Packed decoder state for element width `bit_width`
    /// (`0..=32`).
    #[inline]
    pub(crate) fn new(bit_width: u8) -> Result<Self, EncodingError> {
        if bit_width > 32 {
            return Err(EncodingError::Corrupt("RLE bit_width exceeds 32"));
        }
        Ok(Self {
            pos: 0,
            bit_width,
            run: RleRun::Empty,
            buf: [0; 32],
            buf_pos: 0,
            buf_len: 0,
        })
    }

    #[inline]
    const fn set_repeat(&mut self, value: u32, rem: usize) {
        self.run = if rem == 0 {
            RleRun::Empty
        } else {
            RleRun::Repeat { value, rem }
        };
    }

    #[inline]
    const fn set_bitpacked(&mut self, rem_groups: usize) {
        self.run = if rem_groups == 0 {
            RleRun::Empty
        } else {
            RleRun::BitPacked { rem_groups }
        };
    }

    fn load_next_run(&mut self, data: &[u8]) -> Result<(), EncodingError> {
        let header = read_uleb128(data, &mut self.pos)?;
        let header_u32 =
            u32::try_from(header).map_err(|_| EncodingError::Corrupt("RLE run header overflow"))?;
        if (header_u32 & 1) == 0 {
            let count = (header_u32 >> 1) as usize;
            let byte_w = usize::from(self.bit_width).div_ceil(8);
            let end = self
                .pos
                .checked_add(byte_w)
                .ok_or(EncodingError::Corrupt("RLE value slice overflow"))?;
            let bytes = data
                .get(self.pos..end)
                .ok_or(EncodingError::UnexpectedEof("truncated RLE run value"))?;
            self.pos = end;
            let mut value = 0u32;
            for (i, &b) in bytes.iter().enumerate() {
                value |= u32::from(b) << (i * 8);
            }
            if self.bit_width < 32 {
                value &= (1u32 << self.bit_width) - 1;
            }
            self.set_repeat(value, count);
        } else {
            let groups = (header_u32 >> 1) as usize;
            let needed =
                groups
                    .checked_mul(usize::from(self.bit_width))
                    .ok_or(EncodingError::Corrupt(
                        "RLE bit-packed byte length overflow",
                    ))?;
            if self.pos.checked_add(needed).is_none_or(|e| e > data.len()) {
                return Err(EncodingError::UnexpectedEof("truncated RLE bit-packed run"));
            }
            self.set_bitpacked(groups);
        }
        Ok(())
    }

    fn refill_bitpacked_buf(&mut self, data: &[u8], rem_groups: usize) {
        let bw = usize::from(self.bit_width);
        let (take_groups, bytes) = if rem_groups >= 4 {
            let bytes = bw * 4;
            unpack32_u32(
                &data[self.pos..self.pos + bytes],
                self.bit_width,
                &mut self.buf,
            );
            (4, bytes)
        } else {
            // 1..=3 trailing groups (8, 16, or 24 values): pad into a 128 B stack buffer.
            let bytes = rem_groups * bw;
            let mut pad = [0u8; 128];
            pad[..bytes].copy_from_slice(&data[self.pos..self.pos + bytes]);
            unpack32_u32(&pad[..bw * 4], self.bit_width, &mut self.buf);
            (rem_groups, bytes)
        };
        self.pos += bytes;
        self.buf_pos = 0;
        self.buf_len = take_groups * 8;
        self.set_bitpacked(rem_groups - take_groups);
    }

    /// If a single RLE repeat run covers all `n` requested values, consumes `n` and returns
    /// `Some(value)` so callers can take constant / all-valid / all-null fast paths.
    pub(crate) fn try_take_constant(
        &mut self,
        data: &[u8],
        n: usize,
    ) -> Result<Option<u32>, EncodingError> {
        if n == 0 || self.bit_width == 0 {
            return Ok(Some(0));
        }
        if self.buf_pos < self.buf_len {
            return Ok(None);
        }
        if matches!(self.run, RleRun::Empty) {
            if self.pos >= data.len() {
                return Err(EncodingError::UnexpectedEof("unexpected EOF in RLE stream"));
            }
            self.load_next_run(data)?;
        }
        if let RleRun::Repeat { value, rem } = self.run
            && rem >= n
        {
            self.set_repeat(value, rem - n);
            return Ok(Some(value));
        }
        Ok(None)
    }

    /// Decodes exactly `dst.len()` values from `data` into `dst`.
    pub(crate) fn read_u32(&mut self, data: &[u8], dst: &mut [u32]) -> Result<(), EncodingError> {
        if self.bit_width == 0 {
            dst.fill(0);
            return Ok(());
        }
        let mut out_idx = 0usize;
        let total = dst.len();
        while out_idx < total {
            if self.buf_pos < self.buf_len {
                let take = (self.buf_len - self.buf_pos).min(total - out_idx);
                dst[out_idx..out_idx + take]
                    .copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
                self.buf_pos += take;
                out_idx += take;
                continue;
            }
            match self.run {
                RleRun::Empty => self.load_next_run(data)?,
                RleRun::Repeat { value, rem } => {
                    let take = rem.min(total - out_idx);
                    dst[out_idx..out_idx + take].fill(value);
                    out_idx += take;
                    self.set_repeat(value, rem - take);
                }
                RleRun::BitPacked { rem_groups } => {
                    let need = total - out_idx;
                    let bw = usize::from(self.bit_width);
                    // Direct 32-value fast path straight into `dst` without staging through `self.buf`.
                    if need >= 32 && rem_groups >= 4 {
                        let full_32 = (need / 32).min(rem_groups / 4);
                        for _ in 0..full_32 {
                            let chunk: &mut [u32; 32] =
                                (&mut dst[out_idx..out_idx + 32]).try_into().unwrap();
                            unpack32_u32(&data[self.pos..self.pos + bw * 4], self.bit_width, chunk);
                            self.pos += bw * 4;
                            out_idx += 32;
                        }
                        self.set_bitpacked(rem_groups - full_32 * 4);
                    } else {
                        self.refill_bitpacked_buf(data, rem_groups);
                    }
                }
            }
        }
        Ok(())
    }

    /// Advances past `n` values in `data` in `O(runs)` time without unpacking full bit-packed
    /// groups.
    pub(crate) fn skip(&mut self, data: &[u8], mut n: usize) -> Result<(), EncodingError> {
        if self.bit_width == 0 || n == 0 {
            return Ok(());
        }
        while n > 0 {
            if self.buf_pos < self.buf_len {
                let take = (self.buf_len - self.buf_pos).min(n);
                self.buf_pos += take;
                n -= take;
                continue;
            }
            match self.run {
                RleRun::Empty => self.load_next_run(data)?,
                RleRun::Repeat { value, rem } => {
                    let take = rem.min(n);
                    self.set_repeat(value, rem - take);
                    n -= take;
                }
                RleRun::BitPacked { rem_groups } => {
                    let full_groups = (n / 8).min(rem_groups);
                    if full_groups > 0 {
                        self.pos += full_groups * usize::from(self.bit_width);
                        self.set_bitpacked(rem_groups - full_groups);
                        n -= full_groups * 8;
                    } else {
                        self.refill_bitpacked_buf(data, rem_groups);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Encodes `values` (`bit_width <= 32`) using Hybrid RLE / Bit-Packed encoding into `out`.
///
/// # Panics
/// Panics if `bit_width > 32`.
pub(crate) fn encode_rle_hybrid(values: &[u32], bit_width: u8, out: &mut Vec<u8>) {
    assert!(bit_width <= 32, "RLE bit_width > 32");
    if values.is_empty() || bit_width == 0 {
        return;
    }
    let (bw, byte_w, n) = (
        usize::from(bit_width),
        usize::from(bit_width).div_ceil(8),
        values.len(),
    );
    macro_rules! pack_w {
        ($t:ty, $w:expr, $sl:expr, $buf:expr) => {{
            let ((chunks, rem), mut p) = ($sl.as_chunks::<8>(), 0usize);
            for g in chunks {
                let acc = <$t>::from(g[0])
                    | (<$t>::from(g[1]) << bw)
                    | (<$t>::from(g[2]) << (bw * 2))
                    | (<$t>::from(g[3]) << (bw * 3))
                    | (<$t>::from(g[4]) << (bw * 4))
                    | (<$t>::from(g[5]) << (bw * 5))
                    | (<$t>::from(g[6]) << (bw * 6))
                    | (<$t>::from(g[7]) << (bw * 7));
                $buf[p..p + $w].copy_from_slice(&acc.to_le_bytes());
                p += bw;
            }
            if !rem.is_empty() {
                let acc = rem
                    .iter()
                    .enumerate()
                    .fold(0 as $t, |a, (k, &v)| a | (<$t>::from(v) << (bw * k)));
                $buf[p..p + $w].copy_from_slice(&acc.to_le_bytes());
            }
        }};
    }
    let pack = |sl: &[u32], dst: &mut Vec<u8>| {
        if sl.is_empty() {
            return;
        }
        let groups = sl.len().div_ceil(8);
        write_uleb128(((groups as u64) << 1) | 1, dst);
        if bw <= 16 {
            let mut buf = [0u8; 1024];
            if bw <= 8 {
                pack_w!(u64, 8, sl, buf);
            } else {
                pack_w!(u128, 16, sl, buf);
            }
            dst.extend_from_slice(&buf[..groups * bw]);
            return;
        }
        let mask = if bit_width == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << bit_width) - 1
        };
        dst.reserve(groups * bw);
        let (mut acc, mut bits) = (0u64, 0u32);
        for grp in sl.chunks(8) {
            for k in 0..8 {
                acc |= (u64::from(grp.get(k).copied().unwrap_or(0)) & mask) << bits;
                bits += u32::from(bit_width);
                while bits >= 8 {
                    dst.push(acc as u8);
                    (acc, bits) = (acc >> 8, bits - 8);
                }
            }
        }
    };
    let (chunks8, tail) = values.as_chunks::<8>();
    let (n8, mut g, mut bp_start) = (chunks8.len(), 0usize, 0usize);
    while g < n8 {
        let v = chunks8[g][0];
        if chunks8[g] == [v; 8] {
            if bp_start < g {
                pack(&values[bp_start * 8..g * 8], out);
            }
            let mut run_g = 1usize;
            while g + run_g < n8 && chunks8[g + run_g] == [v; 8] {
                run_g += 1;
            }
            let (mut run, mut pos) = (run_g * 8, (g + run_g) * 8);
            if g + run_g == n8 {
                while pos < n && values[pos] == v {
                    (run, pos) = (run + 1, pos + 1);
                }
            }
            write_uleb128((run as u64) << 1, out);
            out.extend_from_slice(&v.to_le_bytes()[..byte_w]);
            if g + run_g == n8 {
                if pos < n {
                    pack(&values[pos..n], out);
                }
                return;
            }
            (g, bp_start) = (g + run_g, g + run_g);
            continue;
        }
        g += 1;
        if g - bp_start == 63 {
            pack(&values[bp_start * 8..g * 8], out);
            bp_start = g;
        }
    }
    if bp_start < n8 || !tail.is_empty() {
        pack(&values[bp_start * 8..n], out);
    }
}

/// Streaming `DELTA_BINARY_PACKED` decoder for signed 64-bit integer sequences.
#[derive(Debug, Clone)]
pub(crate) struct DeltaBinaryPackedDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    miniblocks_per_block: usize,
    values_per_miniblock: usize,
    remaining_values: usize,
    first_emitted: bool,
    cur_value: i64,
    min_delta: i64,
    bit_widths: Vec<u8>,
    cur_miniblock: usize,
    miniblock_rem: usize,
    delta_buf: [u64; 32],
    delta_pos: usize,
    delta_len: usize,
}

impl<'a> DeltaBinaryPackedDecoder<'a> {
    /// Initializes a `DELTA_BINARY_PACKED` decoder from its encoded header.
    pub(crate) fn new(data: &'a [u8]) -> Result<Self, EncodingError> {
        let mut pos = 0usize;
        let block_size = usize::try_from(read_uleb128(data, &mut pos)?)
            .map_err(|_| EncodingError::Corrupt("DELTA_BINARY_PACKED block_size overflow"))?;
        let miniblocks_per_block = usize::try_from(read_uleb128(data, &mut pos)?)
            .map_err(|_| EncodingError::Corrupt("DELTA_BINARY_PACKED miniblock count overflow"))?;
        let total_values = usize::try_from(read_uleb128(data, &mut pos)?)
            .map_err(|_| EncodingError::Corrupt("DELTA_BINARY_PACKED value count overflow"))?;
        let first_value = read_zigzag_i64(data, &mut pos)?;

        if block_size == 0
            || block_size > MAX_DELTA_BLOCK_SIZE
            || miniblocks_per_block == 0
            || !block_size.is_multiple_of(128)
            || !block_size.is_multiple_of(miniblocks_per_block)
        {
            return Err(EncodingError::Corrupt(
                "invalid DELTA_BINARY_PACKED block geometry",
            ));
        }
        let values_per_miniblock = block_size / miniblocks_per_block;
        if !values_per_miniblock.is_multiple_of(32) {
            return Err(EncodingError::Corrupt(
                "DELTA_BINARY_PACKED values_per_miniblock must be multiple of 32",
            ));
        }
        let mut bit_widths = Vec::new();
        if total_values > 1 {
            let rem_input = data.len() - pos;
            let blocks_needed = (total_values - 1).div_ceil(block_size);
            let min_bytes = 1usize
                .checked_add(miniblocks_per_block)
                .and_then(|per_blk| blocks_needed.checked_mul(per_blk));
            if min_bytes.is_none_or(|need| need > rem_input) {
                return Err(EncodingError::UnexpectedEof(
                    "DELTA_BINARY_PACKED truncated blocks",
                ));
            }
            bit_widths
                .try_reserve_exact(miniblocks_per_block)
                .map_err(|_| EncodingError::OutOfMemory)?;
        }

        Ok(Self {
            data,
            pos,
            miniblocks_per_block,
            values_per_miniblock,
            remaining_values: total_values,
            first_emitted: total_values == 0,
            cur_value: first_value,
            min_delta: 0,
            bit_widths,
            cur_miniblock: miniblocks_per_block,
            miniblock_rem: 0,
            delta_buf: [0; 32],
            delta_pos: 0,
            delta_len: 0,
        })
    }

    #[inline]
    fn take(&mut self, n: usize, err: &'static str) -> Result<&'a [u8], EncodingError> {
        let end = self.pos.checked_add(n).ok_or(EncodingError::Corrupt(err))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(EncodingError::UnexpectedEof(err))?;
        self.pos = end;
        Ok(slice)
    }

    /// Returns total encoded values remaining in this stream.
    #[inline]
    #[must_use]
    pub(crate) const fn remaining_values(&self) -> usize {
        self.remaining_values
    }

    /// Returns total bytes consumed from the backing slice so far.
    #[inline]
    #[must_use]
    pub(crate) const fn consumed_bytes(&self) -> usize {
        self.pos
    }

    fn start_next_block(&mut self) -> Result<(), EncodingError> {
        self.min_delta = read_zigzag_i64(self.data, &mut self.pos)?;
        let bw_slice = self.take(
            self.miniblocks_per_block,
            "truncated DELTA_BINARY_PACKED bit_widths",
        )?;
        self.bit_widths.clear();
        self.bit_widths.extend_from_slice(bw_slice);
        self.cur_miniblock = 0;
        self.miniblock_rem = self.values_per_miniblock;
        Ok(())
    }

    fn refill_deltas(&mut self) -> Result<(), EncodingError> {
        if self.miniblock_rem == 0 {
            if self.cur_miniblock >= self.miniblocks_per_block {
                self.start_next_block()?;
            } else {
                self.miniblock_rem = self.values_per_miniblock;
            }
        }
        let bw = self.bit_widths[self.cur_miniblock];
        if bw > 64 {
            return Err(EncodingError::Corrupt(
                "DELTA_BINARY_PACKED bit width exceeds 64",
            ));
        }
        let slice = self.take(
            usize::from(bw) * 4,
            "truncated DELTA_BINARY_PACKED miniblock",
        )?;
        unpack32_u64(slice, bw, &mut self.delta_buf);
        (self.delta_pos, self.delta_len) = (0, 32);
        self.miniblock_rem -= 32;
        if self.miniblock_rem == 0 {
            self.cur_miniblock += 1;
        }
        Ok(())
    }

    fn finish_final_miniblock_padding(&mut self) -> Result<(), EncodingError> {
        if self.remaining_values == 0 && self.miniblock_rem > 0 {
            let bw = self.bit_widths[self.cur_miniblock];
            if bw > 64 {
                return Err(EncodingError::Corrupt(
                    "DELTA_BINARY_PACKED invalid padding bw",
                ));
            }
            let _ = self.take(
                (self.miniblock_rem / 32) * usize::from(bw) * 4,
                "truncated DELTA_BINARY_PACKED padding",
            )?;
            self.miniblock_rem = 0;
            self.cur_miniblock += 1;
        }
        Ok(())
    }

    /// Decodes the next signed 64-bit integer from the stream.
    #[inline]
    pub(crate) fn next_i64(&mut self) -> Result<i64, EncodingError> {
        if self.remaining_values == 0 {
            return Err(EncodingError::UnexpectedEof(
                "DELTA_BINARY_PACKED exhausted",
            ));
        }
        if !self.first_emitted {
            self.first_emitted = true;
            self.remaining_values -= 1;
            return Ok(self.cur_value);
        }
        if self.delta_pos >= self.delta_len {
            self.refill_deltas()?;
        }
        let d = self.delta_buf[self.delta_pos];
        self.delta_pos += 1;
        self.cur_value = self
            .cur_value
            .wrapping_add(self.min_delta)
            .wrapping_add(d as i64);
        self.remaining_values -= 1;
        if self.remaining_values == 0 {
            self.finish_final_miniblock_padding()?;
        }
        Ok(self.cur_value)
    }

    /// Decodes `n` signed 64-bit integers and appends them to `out`.
    pub(crate) fn read_i64(&mut self, n: usize, out: &mut Vec<i64>) -> Result<(), EncodingError> {
        out.try_reserve(n.min(4096))
            .map_err(|_| EncodingError::OutOfMemory)?;
        for _ in 0..n {
            out.push(self.next_i64()?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const fn zigzag_encode_i32(v: i32) -> u32 {
        ((v << 1) ^ (v >> 31)) as u32
    }

    fn encode_delta_binary_packed(values: &[i64], out: &mut Vec<u8>) {
        const BLOCK_SIZE: usize = 128;
        const MINIBLOCKS: usize = 4;
        const MINI_SIZE: usize = 32;

        write_uleb128(BLOCK_SIZE as u64, out);
        write_uleb128(MINIBLOCKS as u64, out);
        write_uleb128(values.len() as u64, out);
        write_zigzag_i64(values.first().copied().unwrap_or(0), out);
        if values.len() <= 1 {
            return;
        }

        let mut deltas = [0i64; BLOCK_SIZE];
        let mut adj = [0u64; MINI_SIZE];
        let mut packed = [0u8; 256];
        let mut prev = values[0];
        for chunk in values[1..].chunks(BLOCK_SIZE) {
            let count = chunk.len();
            let mut min_delta = i64::MAX;
            for (i, &v) in chunk.iter().enumerate() {
                let d = v.wrapping_sub(prev);
                prev = v;
                deltas[i] = d;
                if d < min_delta {
                    min_delta = d;
                }
            }
            write_zigzag_i64(min_delta, out);
            let used_minis = count.div_ceil(MINI_SIZE);
            let mut bws = [0u8; MINIBLOCKS];
            for (m, bw_slot) in bws.iter_mut().enumerate().take(used_minis) {
                let start = m * MINI_SIZE;
                let end = (start + MINI_SIZE).min(count);
                let mut max_adj = 0u64;
                for &d in &deltas[start..end] {
                    max_adj |= d.wrapping_sub(min_delta) as u64;
                }
                *bw_slot = bit_width(max_adj);
            }
            out.extend_from_slice(&bws);
            for (m, &bw) in bws.iter().enumerate().take(used_minis) {
                let start = m * MINI_SIZE;
                let end = (start + MINI_SIZE).min(count);
                adj.fill(0);
                for (j, &d) in deltas[start..end].iter().enumerate() {
                    adj[j] = d.wrapping_sub(min_delta) as u64;
                }
                let bytes = usize::from(bw) * 4;
                pack32_u64(&adj, bw, &mut packed[..bytes]);
                out.extend_from_slice(&packed[..bytes]);
            }
        }
    }

    #[test]
    fn bit_width_uleb128_and_zigzag_roundtrips() {
        assert_eq!(bit_width(0), 0);
        assert_eq!(bit_width(1), 1);
        assert_eq!(bit_width(2), 2);
        assert_eq!(bit_width(255), 8);
        assert_eq!(bit_width(256), 9);
        assert_eq!(bit_width(u64::MAX), 64);
        assert_eq!(bit_width_u32(0), 0);
        assert_eq!(bit_width_u32(u32::MAX), 32);

        for v in [0i32, -1, 1, -2, 2, i32::MIN, i32::MAX] {
            assert_eq!(zigzag_decode_i32(zigzag_encode_i32(v)), v);
        }
        for v in [0i64, -1, 1, -2, 2, -123_456_789, i64::MIN, i64::MAX] {
            assert_eq!(zigzag_decode(zigzag_encode(v)), v);
            let mut buf = Vec::new();
            write_zigzag_i64(v, &mut buf);
            let mut pos = 0;
            assert_eq!(read_zigzag_i64(&buf, &mut pos).unwrap(), v);
            assert_eq!(pos, buf.len());
        }
        for u in [0u64, 1, 127, 128, 16_384, u32::MAX as u64, u64::MAX] {
            let mut buf = Vec::new();
            write_uleb128(u, &mut buf);
            let mut pos = 0;
            assert_eq!(read_uleb128(&buf, &mut pos).unwrap(), u);
            assert_eq!(pos, buf.len());
        }
        let mut pos = 0;
        assert!(matches!(
            read_uleb128(&[0x80; 10], &mut pos),
            Err(EncodingError::Corrupt(_))
        ));
    }

    #[test]
    fn pack_and_unpack32_all_widths() {
        let mut buf = [0u8; 256];
        for bw in 0u8..=32 {
            let mask = if bw == 32 {
                u32::MAX
            } else if bw == 0 {
                0
            } else {
                (1u32 << bw) - 1
            };
            let vals: [u32; 32] = core::array::from_fn(|i| {
                ((i as u32)
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add(0xA5A5_1234))
                    & mask
            });
            let bytes = usize::from(bw) * 4;
            pack32_u32(&vals, bw, &mut buf[..bytes]);
            let mut out = [0u32; 32];
            unpack32_u32(&buf[..bytes], bw, &mut out);
            assert_eq!(out, vals, "u32 mismatch at bw={bw}");
        }
        for bw in 0u8..=64 {
            let mask = if bw == 64 {
                u64::MAX
            } else if bw == 0 {
                0
            } else {
                (1u64 << bw) - 1
            };
            let vals: [u64; 32] = core::array::from_fn(|i| {
                ((i as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0x1234_5678_9ABC_DEF0))
                    & mask
            });
            let bytes = usize::from(bw) * 4;
            pack32_u64(&vals, bw, &mut buf[..bytes]);
            let mut out = [0u64; 32];
            unpack32_u64(&buf[..bytes], bw, &mut out);
            assert_eq!(out, vals, "u64 mismatch at bw={bw}");
        }
    }

    #[test]
    fn rle_hybrid_and_delta_binary_packed_roundtrips() {
        // Hybrid RLE across repeat + bit-packed + skip for narrow and wide bit widths.
        for bw in [1u8, 3, 7, 13, 21, 32] {
            let mask = if bw == 32 { u32::MAX } else { (1u32 << bw) - 1 };
            let mut vals = Vec::new();
            vals.extend(core::iter::repeat_n(5u32 & mask, 40));
            for i in 0..75u32 {
                vals.push(i.wrapping_mul(17) & mask);
            }
            vals.extend(core::iter::repeat_n(0xDEAD_BEEFu32 & mask, 25));

            let mut encoded = Vec::new();
            encode_rle_hybrid(&vals, bw, &mut encoded);

            let mut dec = RleStreamState::new(bw).unwrap();
            let mut decoded = vec![0u32; vals.len()];
            dec.read_u32(&encoded, &mut decoded).unwrap();
            assert_eq!(decoded, vals, "RLE round-trip failed at bw={bw}");

            // Verify O(runs) skip matches slice tail.
            let mut skip_dec = RleStreamState::new(bw).unwrap();
            skip_dec.skip(&encoded, 53).unwrap();
            let mut tail = vec![0u32; vals.len() - 53];
            skip_dec.read_u32(&encoded, &mut tail).unwrap();
            assert_eq!(tail.as_slice(), &vals[53..]);
        }

        // Delta binary packed across empty, single, multi-miniblock, multi-block, and negative deltas.
        let cases: Vec<Vec<i64>> = vec![
            vec![],
            vec![42],
            vec![-100, -100, -100, -100],
            (0..300)
                .map(|i| 10_000 + i * 13 - if i % 7 == 0 { 97 } else { 0 })
                .collect(),
            vec![i64::MIN, i64::MAX, i64::MIN / 2, 0, i64::MAX / 2, -1],
        ];
        for vals in cases {
            let mut encoded = Vec::new();
            encode_delta_binary_packed(&vals, &mut encoded);
            let mut dec = DeltaBinaryPackedDecoder::new(&encoded).unwrap();
            assert_eq!(dec.remaining_values(), vals.len());
            let mut out = Vec::new();
            dec.read_i64(vals.len(), &mut out).unwrap();
            assert_eq!(out, vals);
            assert_eq!(dec.consumed_bytes(), encoded.len());
        }
    }
}
