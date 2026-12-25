//! Parquet value, level, and dictionary encodings.
//!
//! Includes compile-time unrolled 32-value bit-unpackers for all bit widths `0..=32`, a Hybrid
//! RLE / Bit-Packed decoder with single-run `Constant` fast paths, `PLAIN` fixed/variable-length
//! decoders emitting zero-copy [`StringView`]s, `DELTA_BINARY_PACKED`, and
//! `DELTA_LENGTH_BYTE_ARRAY`.

use alloc::vec::Vec;

use crate::model::columnar::StringView;

use super::{ParquetError, read_uleb128_u64, read_zigzag_i64};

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
        let w = u64::from_le_bytes([
            src[byte_idx],
            src[byte_idx + 1],
            src[byte_idx + 2],
            src[byte_idx + 3],
            src[byte_idx + 4],
            src[byte_idx + 5],
            src[byte_idx + 6],
            src[byte_idx + 7],
        ]);
        ((w >> bit_off) as u32) & mask
    } else if byte_idx + 4 <= block_bytes && bit_off + BW <= 32 {
        let w = u32::from_le_bytes([
            src[byte_idx],
            src[byte_idx + 1],
            src[byte_idx + 2],
            src[byte_idx + 3],
        ]);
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

/// Unpacks 32 LSB-packed `bit_width`-bit unsigned integers (`bit_width <= 32`) from `src` into
/// `out`.
///
/// # Panics
/// Panics if `bit_width > 32` or `src.len() < (bit_width as usize) * 4`.
#[inline]
pub(crate) fn unpack32_u32(src: &[u8], bit_width: u8, out: &mut [u32; 32]) {
    debug_assert!(bit_width <= 32);
    debug_assert!(src.len() >= (bit_width as usize) * 4);
    match bit_width {
        0 => *out = [0; 32],
        1 => unpack32_const::<1>(src, out),
        2 => unpack32_const::<2>(src, out),
        3 => unpack32_const::<3>(src, out),
        4 => unpack32_const::<4>(src, out),
        5 => unpack32_const::<5>(src, out),
        6 => unpack32_const::<6>(src, out),
        7 => unpack32_const::<7>(src, out),
        8 => unpack32_const::<8>(src, out),
        9 => unpack32_const::<9>(src, out),
        10 => unpack32_const::<10>(src, out),
        11 => unpack32_const::<11>(src, out),
        12 => unpack32_const::<12>(src, out),
        13 => unpack32_const::<13>(src, out),
        14 => unpack32_const::<14>(src, out),
        15 => unpack32_const::<15>(src, out),
        16 => unpack32_const::<16>(src, out),
        17 => unpack32_const::<17>(src, out),
        18 => unpack32_const::<18>(src, out),
        19 => unpack32_const::<19>(src, out),
        20 => unpack32_const::<20>(src, out),
        21 => unpack32_const::<21>(src, out),
        22 => unpack32_const::<22>(src, out),
        23 => unpack32_const::<23>(src, out),
        24 => unpack32_const::<24>(src, out),
        25 => unpack32_const::<25>(src, out),
        26 => unpack32_const::<26>(src, out),
        27 => unpack32_const::<27>(src, out),
        28 => unpack32_const::<28>(src, out),
        29 => unpack32_const::<29>(src, out),
        30 => unpack32_const::<30>(src, out),
        31 => unpack32_const::<31>(src, out),
        32 => {
            let (chunks, _) = src.as_chunks::<4>();
            for (dst, &chunk) in out.iter_mut().zip(chunks) {
                *dst = u32::from_le_bytes(chunk);
            }
        }
        _ => unreachable!("bit_width > 32"),
    }
}

/// Unpacks 32 `bit_width`-bit unsigned integers (`bit_width <= 64`) into `out`.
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

#[derive(Debug, Clone, Copy)]
enum RleRun {
    Empty,
    /// Repeated scalar value for `rem` remaining entries.
    Repeat {
        value: u32,
        rem: usize,
    },
    /// Bit-packed run with `rem_groups` remaining 8-value groups in `data[pos..]`,
    /// plus `buf_pos..buf_len` buffered decoded values in `buf`.
    BitPacked {
        rem_groups: usize,
    },
}

/// Streaming Parquet Hybrid RLE / Bit-Packed decoder for definition levels, booleans, and
/// dictionary indices (`bit_width <= 32`).
#[derive(Debug, Clone)]
pub(crate) struct RleDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    bit_width: u8,
    run: RleRun,
    buf: [u32; 32],
    buf_pos: usize,
    buf_len: usize,
}

impl<'a> RleDecoder<'a> {
    /// Creates a new Hybrid RLE decoder over `data` with element width `bit_width` (`0..=32`).
    #[inline]
    pub(crate) fn new(data: &'a [u8], bit_width: u8) -> Result<Self, ParquetError> {
        if bit_width > 32 {
            return Err(ParquetError::Corrupt("RLE bit_width exceeds 32"));
        }
        Ok(Self {
            data,
            pos: 0,
            bit_width,
            run: RleRun::Empty,
            buf: [0; 32],
            buf_pos: 0,
            buf_len: 0,
        })
    }

    fn load_next_run(&mut self) -> Result<(), ParquetError> {
        let header = read_uleb128_u64(self.data, &mut self.pos)?;
        let header_u32 =
            u32::try_from(header).map_err(|_| ParquetError::Corrupt("RLE run header overflow"))?;
        if (header_u32 & 1) == 0 {
            let count = (header_u32 >> 1) as usize;
            let byte_w = usize::from(self.bit_width).div_ceil(8);
            let end = self
                .pos
                .checked_add(byte_w)
                .ok_or(ParquetError::Corrupt("RLE value slice overflow"))?;
            let bytes = self
                .data
                .get(self.pos..end)
                .ok_or(ParquetError::Corrupt("truncated RLE run value"))?;
            self.pos = end;
            let mut value = 0u32;
            for (i, &b) in bytes.iter().enumerate() {
                value |= u32::from(b) << (i * 8);
            }
            if self.bit_width < 32 {
                value &= (1u32 << self.bit_width) - 1;
            }
            self.run = if count == 0 {
                RleRun::Empty
            } else {
                RleRun::Repeat { value, rem: count }
            };
        } else {
            let groups = (header_u32 >> 1) as usize;
            let needed = groups
                .checked_mul(usize::from(self.bit_width))
                .ok_or(ParquetError::Corrupt("RLE bit-packed byte length overflow"))?;
            if self
                .pos
                .checked_add(needed)
                .is_none_or(|e| e > self.data.len())
            {
                return Err(ParquetError::Corrupt("truncated RLE bit-packed run"));
            }
            self.run = if groups == 0 {
                RleRun::Empty
            } else {
                RleRun::BitPacked { rem_groups: groups }
            };
        }
        Ok(())
    }

    fn refill_bitpacked_buf(&mut self, rem_groups: usize) {
        let bw = usize::from(self.bit_width);
        if rem_groups >= 4 {
            let bytes = bw * 4;
            unpack32_u32(
                &self.data[self.pos..self.pos + bytes],
                self.bit_width,
                &mut self.buf,
            );
            self.pos += bytes;
            self.buf_pos = 0;
            self.buf_len = 32;
            let left = rem_groups - 4;
            self.run = if left == 0 {
                RleRun::Empty
            } else {
                RleRun::BitPacked { rem_groups: left }
            };
        } else {
            // 1..=3 trailing groups (8, 16, or 24 values): pad into a 128 B stack buffer.
            let bytes = rem_groups * bw;
            let mut pad = [0u8; 128];
            pad[..bytes].copy_from_slice(&self.data[self.pos..self.pos + bytes]);
            unpack32_u32(&pad[..bw * 4], self.bit_width, &mut self.buf);
            self.pos += bytes;
            self.buf_pos = 0;
            self.buf_len = rem_groups * 8;
            self.run = RleRun::Empty;
        }
    }

    /// If a single RLE repeat run covers all `n` requested values, consumes `n` and returns
    /// `Some(value)` so callers can take the `Constant` / all-valid / all-null fast path.
    pub(crate) fn try_take_constant(&mut self, n: usize) -> Result<Option<u32>, ParquetError> {
        if n == 0 {
            return Ok(Some(0));
        }
        if self.bit_width == 0 {
            return Ok(Some(0));
        }
        if self.buf_pos < self.buf_len {
            return Ok(None);
        }
        if matches!(self.run, RleRun::Empty) {
            if self.pos >= self.data.len() {
                return Err(ParquetError::Corrupt("unexpected EOF in RLE stream"));
            }
            self.load_next_run()?;
        }
        if let RleRun::Repeat { value, rem } = self.run
            && rem >= n
        {
            self.run = if rem == n {
                RleRun::Empty
            } else {
                RleRun::Repeat {
                    value,
                    rem: rem - n,
                }
            };
            return Ok(Some(value));
        }
        Ok(None)
    }

    /// Decodes exactly `dst.len()` values into `dst`.
    pub(crate) fn read_u32(&mut self, dst: &mut [u32]) -> Result<(), ParquetError> {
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
                RleRun::Empty => self.load_next_run()?,
                RleRun::Repeat { value, rem } => {
                    let take = rem.min(total - out_idx);
                    dst[out_idx..out_idx + take].fill(value);
                    out_idx += take;
                    self.run = if rem == take {
                        RleRun::Empty
                    } else {
                        RleRun::Repeat {
                            value,
                            rem: rem - take,
                        }
                    };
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
                            unpack32_u32(
                                &self.data[self.pos..self.pos + bw * 4],
                                self.bit_width,
                                chunk,
                            );
                            self.pos += bw * 4;
                            out_idx += 32;
                        }
                        let left = rem_groups - full_32 * 4;
                        self.run = if left == 0 {
                            RleRun::Empty
                        } else {
                            RleRun::BitPacked { rem_groups: left }
                        };
                    } else {
                        self.refill_bitpacked_buf(rem_groups);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Decodes a Parquet big-endian two's-complement `Decimal` byte slice (`1..=16` bytes) into `i128`.
#[inline]
pub(crate) fn decode_be_decimal_i128(bytes: &[u8]) -> Result<i128, ParquetError> {
    if bytes.is_empty() || bytes.len() > 16 {
        return Err(ParquetError::Corrupt(
            "FIXED_LEN_BYTE_ARRAY decimal width must be 1..=16",
        ));
    }
    let sign_byte = if (bytes[0] & 0x80) != 0 { 0xFF } else { 0x00 };
    let mut buf = [sign_byte; 16];
    buf[16 - bytes.len()..].copy_from_slice(bytes);
    Ok(i128::from_be_bytes(buf))
}

/// Cursor over a Parquet `PLAIN`-encoded value stream.
#[derive(Debug, Clone)]
pub(crate) struct PlainDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bit offset within `data` for `PLAIN` `BOOLEAN` values (LSB-first).
    bit_pos: usize,
}

impl<'a> PlainDecoder<'a> {
    #[inline]
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    pub(crate) const fn byte_pos(&self) -> usize {
        self.pos
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], ParquetError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(ParquetError::Corrupt("PLAIN offset overflow"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(ParquetError::Corrupt("unexpected EOF in PLAIN values"))?;
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_bools(&mut self, n: usize, out: &mut Vec<u8>) -> Result<(), ParquetError> {
        let end_bit = self
            .bit_pos
            .checked_add(n)
            .ok_or(ParquetError::Corrupt("PLAIN boolean bit overflow"))?;
        if end_bit.div_ceil(8) > self.data.len() {
            return Err(ParquetError::Corrupt("truncated PLAIN boolean values"));
        }
        out.reserve(n);
        for b in self.bit_pos..end_bit {
            out.push((self.data[b >> 3] >> (b & 7)) & 1);
        }
        self.bit_pos = end_bit;
        Ok(())
    }

    pub(crate) fn skip_bools(&mut self, n: usize) -> Result<(), ParquetError> {
        let end_bit = self
            .bit_pos
            .checked_add(n)
            .ok_or(ParquetError::Corrupt("PLAIN boolean skip overflow"))?;
        if end_bit.div_ceil(8) > self.data.len() {
            return Err(ParquetError::Corrupt("truncated PLAIN boolean skip"));
        }
        self.bit_pos = end_bit;
        Ok(())
    }

    pub(crate) fn read_i32(&mut self, n: usize, out: &mut Vec<i32>) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or(ParquetError::Corrupt("PLAIN i32 length overflow"))?,
        )?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<4>();
        for &chunk in chunks {
            out.push(i32::from_le_bytes(chunk));
        }
        Ok(())
    }

    pub(crate) fn read_u32_as_i64(
        &mut self,
        n: usize,
        out: &mut Vec<i64>,
    ) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or(ParquetError::Corrupt("PLAIN u32 length overflow"))?,
        )?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<4>();
        for &chunk in chunks {
            let v = u32::from_le_bytes(chunk);
            out.push(i64::from(v));
        }
        Ok(())
    }

    pub(crate) fn read_i64(&mut self, n: usize, out: &mut Vec<i64>) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(8)
                .ok_or(ParquetError::Corrupt("PLAIN i64 length overflow"))?,
        )?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            out.push(i64::from_le_bytes(chunk));
        }
        Ok(())
    }

    pub(crate) fn read_u64(&mut self, n: usize, out: &mut Vec<u64>) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(8)
                .ok_or(ParquetError::Corrupt("PLAIN u64 length overflow"))?,
        )?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            out.push(u64::from_le_bytes(chunk));
        }
        Ok(())
    }

    pub(crate) fn read_f32_as_f64(
        &mut self,
        n: usize,
        out: &mut Vec<f64>,
    ) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or(ParquetError::Corrupt("PLAIN f32 length overflow"))?,
        )?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<4>();
        for &chunk in chunks {
            out.push(f64::from(f32::from_le_bytes(chunk)));
        }
        Ok(())
    }

    pub(crate) fn read_f64(&mut self, n: usize, out: &mut Vec<f64>) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(8)
                .ok_or(ParquetError::Corrupt("PLAIN f64 length overflow"))?,
        )?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            out.push(f64::from_le_bytes(chunk));
        }
        Ok(())
    }

    pub(crate) fn read_fixed_decimal_i32(
        &mut self,
        n: usize,
        type_len: usize,
        out: &mut Vec<i32>,
    ) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(type_len)
                .ok_or(ParquetError::Corrupt("PLAIN decimal length overflow"))?,
        )?;
        out.reserve(n);
        for chunk in bytes.chunks_exact(type_len) {
            let v = decode_be_decimal_i128(chunk)?;
            let narrow =
                i32::try_from(v).map_err(|_| ParquetError::Corrupt("decimal overflows i32"))?;
            out.push(narrow);
        }
        Ok(())
    }

    pub(crate) fn read_fixed_decimal_i64(
        &mut self,
        n: usize,
        type_len: usize,
        out: &mut Vec<i64>,
    ) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(type_len)
                .ok_or(ParquetError::Corrupt("PLAIN decimal length overflow"))?,
        )?;
        out.reserve(n);
        for chunk in bytes.chunks_exact(type_len) {
            let v = decode_be_decimal_i128(chunk)?;
            let narrow =
                i64::try_from(v).map_err(|_| ParquetError::Corrupt("decimal overflows i64"))?;
            out.push(narrow);
        }
        Ok(())
    }

    pub(crate) fn read_fixed_decimal_i128(
        &mut self,
        n: usize,
        type_len: usize,
        out: &mut Vec<i128>,
    ) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(type_len)
                .ok_or(ParquetError::Corrupt("PLAIN decimal length overflow"))?,
        )?;
        out.reserve(n);
        for chunk in bytes.chunks_exact(type_len) {
            out.push(decode_be_decimal_i128(chunk)?);
        }
        Ok(())
    }

    pub(crate) fn skip_fixed(&mut self, n: usize, elem_bytes: usize) -> Result<(), ParquetError> {
        let bytes = n
            .checked_mul(elem_bytes)
            .ok_or(ParquetError::Corrupt("PLAIN fixed skip overflow"))?;
        let _ = self.take(bytes)?;
        Ok(())
    }

    /// Reads `n` `PLAIN` `BYTE_ARRAY` values into `out` as zero-copy [`StringView`]s referencing
    /// `buf_idx` at `base_offset + self.pos`. Returns `true` if any out-of-line view was emitted.
    /// When `check_utf8` is `true`, validates every value with SIMD [`crate::kern::utf8::validate_utf8`].
    pub(crate) fn read_byte_array_views(
        &mut self,
        n: usize,
        base_offset: usize,
        buf_idx: u32,
        check_utf8: bool,
        out: &mut Vec<StringView>,
    ) -> Result<bool, ParquetError> {
        out.reserve(n);
        let mut used_buf = false;
        for _ in 0..n {
            let len_bytes = self.take(4)?;
            let len = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                as usize;
            let start_in_buf = base_offset
                .checked_add(self.pos)
                .ok_or(ParquetError::Corrupt("BYTE_ARRAY offset overflow"))?;
            let bytes = self.take(len)?;
            if check_utf8 && !crate::kern::utf8::validate_utf8(bytes) {
                return Err(ParquetError::Corrupt(
                    "invalid UTF-8 in Parquet BYTE_ARRAY column",
                ));
            }
            if let Some(inline) = StringView::try_new_inline(bytes) {
                out.push(inline);
            } else {
                let off_u32 = u32::try_from(start_in_buf)
                    .map_err(|_| ParquetError::Corrupt("StringView offset exceeds u32"))?;
                let sv = StringView::try_new_outline(bytes, buf_idx, off_u32)
                    .ok_or(ParquetError::Corrupt("StringView exceeds i32::MAX limit"))?;
                out.push(sv);
                used_buf = true;
            }
        }
        Ok(used_buf)
    }

    pub(crate) fn skip_byte_arrays(&mut self, n: usize) -> Result<(), ParquetError> {
        for _ in 0..n {
            let len_bytes = self.take(4)?;
            let len = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                as usize;
            let _ = self.take(len)?;
        }
        Ok(())
    }

    pub(crate) fn read_fixed_len_views(
        &mut self,
        n: usize,
        type_len: usize,
        base_offset: usize,
        buf_idx: u32,
        check_utf8: bool,
        out: &mut Vec<StringView>,
    ) -> Result<bool, ParquetError> {
        out.reserve(n);
        let mut used_buf = false;
        for _ in 0..n {
            let start_in_buf = base_offset
                .checked_add(self.pos)
                .ok_or(ParquetError::Corrupt(
                    "FIXED_LEN_BYTE_ARRAY offset overflow",
                ))?;
            let bytes = self.take(type_len)?;
            if check_utf8 && !crate::kern::utf8::validate_utf8(bytes) {
                return Err(ParquetError::Corrupt(
                    "invalid UTF-8 in Parquet FIXED_LEN_BYTE_ARRAY column",
                ));
            }
            if let Some(inline) = StringView::try_new_inline(bytes) {
                out.push(inline);
            } else {
                let off_u32 = u32::try_from(start_in_buf)
                    .map_err(|_| ParquetError::Corrupt("StringView offset exceeds u32"))?;
                let sv = StringView::try_new_outline(bytes, buf_idx, off_u32)
                    .ok_or(ParquetError::Corrupt("StringView exceeds i32::MAX limit"))?;
                out.push(sv);
                used_buf = true;
            }
        }
        Ok(used_buf)
    }
}

/// Streaming Parquet `DELTA_BINARY_PACKED` decoder for `INT32` and `INT64` pages.
#[derive(Debug, Clone)]
pub(crate) struct DeltaBinaryPackedDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    miniblocks_per_block: usize,
    values_per_miniblock: usize,
    remaining_values: usize,
    first_emitted: bool,
    cur_value: i64,
    // Current block state
    min_delta: i64,
    bit_widths: Vec<u8>,
    cur_miniblock: usize,
    miniblock_rem: usize,
    // Buffered 32-value unpacked deltas
    delta_buf: [u64; 32],
    delta_pos: usize,
    delta_len: usize,
}

impl<'a> DeltaBinaryPackedDecoder<'a> {
    /// Initializes a `DELTA_BINARY_PACKED` decoder from its encoded header.
    pub(crate) fn new(data: &'a [u8]) -> Result<Self, ParquetError> {
        let mut pos = 0usize;
        let block_size = usize::try_from(read_uleb128_u64(data, &mut pos)?)
            .map_err(|_| ParquetError::Corrupt("DELTA_BINARY_PACKED block_size overflow"))?;
        let miniblocks_per_block = usize::try_from(read_uleb128_u64(data, &mut pos)?)
            .map_err(|_| ParquetError::Corrupt("DELTA_BINARY_PACKED miniblock count overflow"))?;
        let total_values = usize::try_from(read_uleb128_u64(data, &mut pos)?)
            .map_err(|_| ParquetError::Corrupt("DELTA_BINARY_PACKED value count overflow"))?;
        let first_value = read_zigzag_i64(data, &mut pos)?;

        if block_size == 0
            || miniblocks_per_block == 0
            || !block_size.is_multiple_of(128)
            || !block_size.is_multiple_of(miniblocks_per_block)
        {
            return Err(ParquetError::Corrupt(
                "invalid DELTA_BINARY_PACKED block geometry",
            ));
        }
        let values_per_miniblock = block_size / miniblocks_per_block;
        if !values_per_miniblock.is_multiple_of(32) {
            return Err(ParquetError::Corrupt(
                "DELTA_BINARY_PACKED values_per_miniblock must be multiple of 32",
            ));
        }
        if total_values == 0 {
            return Ok(Self {
                data,
                pos,
                miniblocks_per_block,
                values_per_miniblock,
                remaining_values: 0,
                first_emitted: true,
                cur_value: first_value,
                min_delta: 0,
                bit_widths: Vec::new(),
                cur_miniblock: miniblocks_per_block,
                miniblock_rem: 0,
                delta_buf: [0; 32],
                delta_pos: 0,
                delta_len: 0,
            });
        }
        if miniblocks_per_block > data.len() {
            return Err(ParquetError::Corrupt(
                "DELTA_BINARY_PACKED miniblock count exceeds input",
            ));
        }
        let mut bit_widths = Vec::new();
        bit_widths
            .try_reserve_exact(miniblocks_per_block)
            .map_err(|_| ParquetError::OutOfMemory)?;

        Ok(Self {
            data,
            pos,
            miniblocks_per_block,
            values_per_miniblock,
            remaining_values: total_values,
            first_emitted: false,
            cur_value: first_value,
            min_delta: 0,
            bit_widths,
            cur_miniblock: miniblocks_per_block, // forces first block header read
            miniblock_rem: 0,
            delta_buf: [0; 32],
            delta_pos: 0,
            delta_len: 0,
        })
    }

    /// Returns total encoded values remaining in this stream.
    #[inline]
    pub(crate) const fn remaining_values(&self) -> usize {
        self.remaining_values
    }

    /// Returns bytes consumed from `data` so far (exact start of string bytes in
    /// `DELTA_LENGTH_BYTE_ARRAY` after all lengths are decoded).
    #[inline]
    pub(crate) const fn consumed_bytes(&self) -> usize {
        self.pos
    }

    fn start_next_block(&mut self) -> Result<(), ParquetError> {
        self.min_delta = read_zigzag_i64(self.data, &mut self.pos)?;
        let end = self
            .pos
            .checked_add(self.miniblocks_per_block)
            .ok_or(ParquetError::Corrupt(
                "DELTA_BINARY_PACKED bit_widths overflow",
            ))?;
        let bw_slice = self.data.get(self.pos..end).ok_or(ParquetError::Corrupt(
            "truncated DELTA_BINARY_PACKED bit_widths",
        ))?;
        self.pos = end;
        self.bit_widths.clear();
        self.bit_widths.extend_from_slice(bw_slice);
        self.cur_miniblock = 0;
        self.miniblock_rem = self.values_per_miniblock;
        Ok(())
    }

    fn refill_deltas(&mut self) -> Result<(), ParquetError> {
        if self.miniblock_rem == 0 {
            if self.cur_miniblock >= self.miniblocks_per_block {
                self.start_next_block()?;
            } else {
                self.miniblock_rem = self.values_per_miniblock;
            }
        }
        let bw = self.bit_widths[self.cur_miniblock];
        if bw > 64 {
            return Err(ParquetError::Corrupt(
                "DELTA_BINARY_PACKED bit width exceeds 64",
            ));
        }
        let bytes = usize::from(bw) * 4;
        let end = self
            .pos
            .checked_add(bytes)
            .ok_or(ParquetError::Corrupt("DELTA_BINARY_PACKED slice overflow"))?;
        let slice = self.data.get(self.pos..end).ok_or(ParquetError::Corrupt(
            "truncated DELTA_BINARY_PACKED miniblock",
        ))?;
        self.pos = end;
        unpack32_u64(slice, bw, &mut self.delta_buf);
        self.delta_pos = 0;
        self.delta_len = 32;
        self.miniblock_rem -= 32;
        if self.miniblock_rem == 0 {
            self.cur_miniblock += 1;
        }
        Ok(())
    }

    /// Consumes any padding bytes remaining in the final partially used miniblock once
    /// `remaining_values == 0` so `consumed_bytes()` points to the exact end of the stream.
    fn finish_final_miniblock_padding(&mut self) -> Result<(), ParquetError> {
        if self.remaining_values == 0 && self.miniblock_rem > 0 {
            let bw = self.bit_widths[self.cur_miniblock];
            if bw > 64 {
                return Err(ParquetError::Corrupt(
                    "DELTA_BINARY_PACKED invalid padding bw",
                ));
            }
            let pad_bytes = (self.miniblock_rem / 32) * usize::from(bw) * 4;
            let end = self
                .pos
                .checked_add(pad_bytes)
                .ok_or(ParquetError::Corrupt(
                    "DELTA_BINARY_PACKED padding overflow",
                ))?;
            if end > self.data.len() {
                return Err(ParquetError::Corrupt(
                    "truncated DELTA_BINARY_PACKED padding",
                ));
            }
            self.pos = end;
            self.miniblock_rem = 0;
            self.cur_miniblock += 1;
        }
        Ok(())
    }

    /// Decodes the next `i64` value.
    #[inline]
    pub(crate) fn next_i64(&mut self) -> Result<i64, ParquetError> {
        if self.remaining_values == 0 {
            return Err(ParquetError::Corrupt("DELTA_BINARY_PACKED exhausted"));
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

    pub(crate) fn read_i64(&mut self, n: usize, out: &mut Vec<i64>) -> Result<(), ParquetError> {
        out.try_reserve(n.min(4096))
            .map_err(|_| ParquetError::OutOfMemory)?;
        for _ in 0..n {
            out.push(self.next_i64()?);
        }
        Ok(())
    }
}

/// Decoded `DELTA_LENGTH_BYTE_ARRAY` page cursor emitting zero-copy [`StringView`]s directly from
/// the page's backing buffer.
#[derive(Debug, Clone)]
pub(crate) struct DeltaLengthByteArrayState {
    lengths: Vec<u32>,
    idx: usize,
    /// Byte offset inside the page backing buffer where the next string payload begins.
    byte_offset: usize,
    /// When `true`, per-value SIMD UTF-8 validation runs (false for `Binary` or pure-ASCII pages).
    needs_utf8_check: bool,
}

impl DeltaLengthByteArrayState {
    /// Parses the leading `DELTA_BINARY_PACKED` length stream and positions `byte_offset` at the
    /// start of the concatenated raw string bytes, enforcing `max_page_bytes`.
    pub(crate) fn new(
        page_buf: &[u8],
        values_start: usize,
        max_page_bytes: usize,
        check_utf8: bool,
    ) -> Result<Self, ParquetError> {
        if values_start >= page_buf.len() {
            return Ok(Self {
                lengths: Vec::new(),
                idx: 0,
                byte_offset: page_buf.len(),
                needs_utf8_check: false,
            });
        }
        let mut len_dec = DeltaBinaryPackedDecoder::new(&page_buf[values_start..])?;
        let count = len_dec.remaining_values();
        if count.saturating_mul(core::mem::size_of::<u32>()) > max_page_bytes {
            return Err(ParquetError::OutOfMemory);
        }
        let mut lengths = Vec::new();
        lengths
            .try_reserve_exact(count.min(4096))
            .map_err(|_| ParquetError::OutOfMemory)?;
        let mut total_bytes = 0usize;
        for _ in 0..count {
            let v = len_dec.next_i64()?;
            let len_u32 = u32::try_from(v)
                .map_err(|_| ParquetError::Corrupt("negative DELTA_LENGTH_BYTE_ARRAY length"))?;
            total_bytes =
                total_bytes
                    .checked_add(len_u32 as usize)
                    .ok_or(ParquetError::Corrupt(
                        "DELTA_LENGTH_BYTE_ARRAY total overflow",
                    ))?;
            lengths.push(len_u32);
        }
        let byte_offset = values_start + len_dec.consumed_bytes();
        let Some(data_end) = byte_offset.checked_add(total_bytes) else {
            return Err(ParquetError::Corrupt(
                "DELTA_LENGTH_BYTE_ARRAY bytes truncated",
            ));
        };
        if data_end > page_buf.len() {
            return Err(ParquetError::Corrupt(
                "DELTA_LENGTH_BYTE_ARRAY bytes truncated",
            ));
        }
        // Pure-ASCII contiguous payloads guarantee every sub-slice is valid UTF-8 without per-cell
        // validation; non-ASCII UTF-8 pages validate each value individually to catch split chars.
        let needs_utf8_check = check_utf8 && !page_buf[byte_offset..data_end].is_ascii();
        Ok(Self {
            lengths,
            idx: 0,
            byte_offset,
            needs_utf8_check,
        })
    }

    pub(crate) fn read_views(
        &mut self,
        n: usize,
        page_buf: &[u8],
        buf_idx: u32,
        out: &mut Vec<StringView>,
    ) -> Result<bool, ParquetError> {
        if self.idx + n > self.lengths.len() {
            return Err(ParquetError::Corrupt("DELTA_LENGTH_BYTE_ARRAY exhausted"));
        }
        out.reserve(n);
        let mut used_buf = false;
        for _ in 0..n {
            let len = self.lengths[self.idx] as usize;
            self.idx += 1;
            let start = self.byte_offset;
            let end = start + len;
            self.byte_offset = end;
            let slice = &page_buf[start..end];
            if self.needs_utf8_check && !crate::kern::utf8::validate_utf8(slice) {
                return Err(ParquetError::Corrupt(
                    "invalid UTF-8 in Parquet DELTA_LENGTH_BYTE_ARRAY column",
                ));
            }
            if let Some(inline) = StringView::try_new_inline(slice) {
                out.push(inline);
            } else {
                let off_u32 = u32::try_from(start)
                    .map_err(|_| ParquetError::Corrupt("StringView offset exceeds u32"))?;
                let sv = StringView::try_new_outline(slice, buf_idx, off_u32)
                    .ok_or(ParquetError::Corrupt("StringView exceeds i32::MAX"))?;
                out.push(sv);
                used_buf = true;
            }
        }
        Ok(used_buf)
    }

    pub(crate) fn skip(&mut self, n: usize) -> Result<(), ParquetError> {
        if self.idx + n > self.lengths.len() {
            return Err(ParquetError::Corrupt("DELTA_LENGTH_BYTE_ARRAY skip OOB"));
        }
        for _ in 0..n {
            self.byte_offset += self.lengths[self.idx] as usize;
            self.idx += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn pack32_u32(vals: &[u32; 32], bw: u8) -> Vec<u8> {
        let mut out = vec![0u8; usize::from(bw) * 4];
        if bw == 0 {
            return out;
        }
        for (i, &v) in vals.iter().enumerate() {
            for b in 0..usize::from(bw) {
                if ((v >> b) & 1) != 0 {
                    let bit = i * usize::from(bw) + b;
                    out[bit >> 3] |= 1u8 << (bit & 7);
                }
            }
        }
        out
    }

    fn encode_uleb(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn encode_zigzag(v: i64, out: &mut Vec<u8>) {
        encode_uleb(((v << 1) ^ (v >> 63)) as u64, out);
    }

    #[test]
    fn unpack32_u32_all_widths_0_to_32() {
        for bw in 0u8..=32 {
            let mask = if bw == 32 {
                u32::MAX
            } else if bw == 0 {
                0
            } else {
                (1u32 << bw) - 1
            };
            let mut expected = [0u32; 32];
            for (i, slot) in expected.iter_mut().enumerate() {
                let raw = (i as u32)
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add(0xA5A5_1234);
                *slot = raw & mask;
            }
            let packed = pack32_u32(&expected, bw);
            let mut decoded = [0u32; 32];
            unpack32_u32(&packed, bw, &mut decoded);
            assert_eq!(decoded, expected, "mismatch for bit_width={bw}");
        }
    }

    #[test]
    fn rle_decoder_repeat_and_bitpacked() {
        // Build mixed RLE stream (bw = 3):
        // - RLE repeat of 5 x 100
        // - Bit-packed 5 groups (40 values = 32 + 8)
        // - RLE repeat of 2 x 12
        let mut data = Vec::new();
        encode_uleb(100 << 1, &mut data);
        data.push(5);

        let mut bp40 = [0u32; 40];
        for (i, slot) in bp40.iter_mut().enumerate() {
            *slot = (i as u32) & 7;
        }
        encode_uleb((5 << 1) | 1, &mut data);
        let p0 = pack32_u32(&bp40[..32].try_into().unwrap(), 3);
        data.extend_from_slice(&p0);
        let mut tail32 = [0u32; 32];
        tail32[..8].copy_from_slice(&bp40[32..40]);
        let p1 = pack32_u32(&tail32, 3);
        data.extend_from_slice(&p1[..3]); // 1 group of 8 * 3 bits = 3 bytes

        encode_uleb(12 << 1, &mut data);
        data.push(2);

        let mut dec = RleDecoder::new(&data, 3).unwrap();
        // Constant fast path on first 60 values of the 100-run.
        assert_eq!(dec.try_take_constant(60).unwrap(), Some(5));
        let mut rest = vec![0u32; 92];
        dec.read_u32(&mut rest).unwrap();
        assert!(rest[..40].iter().all(|&v| v == 5));
        assert_eq!(&rest[40..80], &bp40);
        assert!(rest[80..92].iter().all(|&v| v == 2));
    }

    #[test]
    fn delta_binary_packed_roundtrip_multi_miniblock() {
        // Encode 45 values (first_value + 44 deltas across 2 miniblocks of 32 in a 128-block).
        let vals: Vec<i64> = (0..45)
            .map(|i| 1000 + i * 7 - if i % 5 == 0 { 3 } else { 0 })
            .collect();
        let mut buf = Vec::new();
        encode_uleb(128, &mut buf); // block_size
        encode_uleb(4, &mut buf); // miniblocks_per_block -> 32 vals/miniblock
        encode_uleb(vals.len() as u64, &mut buf);
        encode_zigzag(vals[0], &mut buf);

        let deltas: Vec<i64> = vals.windows(2).map(|w| w[1] - w[0]).collect();
        let min_delta = *deltas.iter().min().unwrap();
        encode_zigzag(min_delta, &mut buf);
        // 4 bit_widths: first 2 miniblocks use bw=4, trailing 2 unused miniblocks have 0.
        buf.extend_from_slice(&[4, 4, 0, 0]);
        let mut mb0 = [0u32; 32];
        for i in 0..32 {
            mb0[i] = (deltas[i] - min_delta) as u32;
        }
        buf.extend_from_slice(&pack32_u32(&mb0, 4));
        let mut mb1 = [0u32; 32];
        for i in 0..12 {
            mb1[i] = (deltas[32 + i] - min_delta) as u32;
        }
        buf.extend_from_slice(&pack32_u32(&mb1, 4));

        let mut dec = DeltaBinaryPackedDecoder::new(&buf).unwrap();
        let mut out = Vec::new();
        dec.read_i64(45, &mut out).unwrap();
        assert_eq!(out, vals);
        assert_eq!(dec.consumed_bytes(), buf.len());
    }

    #[test]
    fn be_decimal_sign_extension() {
        assert_eq!(decode_be_decimal_i128(&[0x00, 0x7B]).unwrap(), 123);
        assert_eq!(decode_be_decimal_i128(&[0xFF, 0x85]).unwrap(), -123);
        assert_eq!(decode_be_decimal_i128(&[0xFF]).unwrap(), -1);
        assert_eq!(decode_be_decimal_i128(&[0x00]).unwrap(), 0);
        assert!(decode_be_decimal_i128(&[]).is_err());
    }

    #[test]
    fn delta_length_byte_array_rejects_huge_total_values() {
        // Header claims block_size=128, miniblocks=4, total_values=500_000_000, first_value=1.
        let mut buf = Vec::new();
        encode_uleb(128, &mut buf);
        encode_uleb(4, &mut buf);
        encode_uleb(500_000_000, &mut buf);
        encode_zigzag(1, &mut buf);
        assert_eq!(
            DeltaLengthByteArrayState::new(&buf, 0, 1024 * 1024, false).unwrap_err(),
            ParquetError::OutOfMemory
        );
    }
}
