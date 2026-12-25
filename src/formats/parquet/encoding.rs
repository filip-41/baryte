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
/// its backing page slice per call, enabling bounded-chunk streaming decode and O(runs) skips.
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
    #[inline]
    pub(crate) fn new(bit_width: u8) -> Result<Self, ParquetError> {
        if bit_width > 32 {
            return Err(ParquetError::Corrupt("RLE bit_width exceeds 32"));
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

    fn load_next_run(&mut self, data: &[u8]) -> Result<(), ParquetError> {
        let header = read_uleb128_u64(data, &mut self.pos)?;
        let header_u32 =
            u32::try_from(header).map_err(|_| ParquetError::Corrupt("RLE run header overflow"))?;
        if (header_u32 & 1) == 0 {
            let count = (header_u32 >> 1) as usize;
            let byte_w = usize::from(self.bit_width).div_ceil(8);
            let end = self
                .pos
                .checked_add(byte_w)
                .ok_or(ParquetError::Corrupt("RLE value slice overflow"))?;
            let bytes = data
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
            self.set_repeat(value, count);
        } else {
            let groups = (header_u32 >> 1) as usize;
            let needed = groups
                .checked_mul(usize::from(self.bit_width))
                .ok_or(ParquetError::Corrupt("RLE bit-packed byte length overflow"))?;
            if self.pos.checked_add(needed).is_none_or(|e| e > data.len()) {
                return Err(ParquetError::Corrupt("truncated RLE bit-packed run"));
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

    pub(crate) fn try_take_constant(
        &mut self,
        data: &[u8],
        n: usize,
    ) -> Result<Option<u32>, ParquetError> {
        if n == 0 || self.bit_width == 0 {
            return Ok(Some(0));
        }
        if self.buf_pos < self.buf_len {
            return Ok(None);
        }
        if matches!(self.run, RleRun::Empty) {
            if self.pos >= data.len() {
                return Err(ParquetError::Corrupt("unexpected EOF in RLE stream"));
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
    pub(crate) fn read_u32(&mut self, data: &[u8], dst: &mut [u32]) -> Result<(), ParquetError> {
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

    /// Advances past `n` values in `data` in `O(runs)` time without unpacking full bit-packed groups.
    pub(crate) fn skip(&mut self, data: &[u8], mut n: usize) -> Result<(), ParquetError> {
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

/// Streaming Parquet Hybrid RLE / Bit-Packed decoder for definition levels, booleans, and
/// dictionary indices (`bit_width <= 32`).
#[derive(Debug, Clone)]
pub(crate) struct RleDecoder<'a> {
    data: &'a [u8],
    state: RleStreamState,
}

impl<'a> RleDecoder<'a> {
    /// Creates a new Hybrid RLE decoder over `data` with element width `bit_width` (`0..=32`).
    #[inline]
    pub(crate) fn new(data: &'a [u8], bit_width: u8) -> Result<Self, ParquetError> {
        Ok(Self {
            data,
            state: RleStreamState::new(bit_width)?,
        })
    }

    /// If a single RLE repeat run covers all `n` requested values, consumes `n` and returns
    /// `Some(value)` so callers can take the `Constant` / all-valid / all-null fast path.
    #[inline]
    pub(crate) fn try_take_constant(&mut self, n: usize) -> Result<Option<u32>, ParquetError> {
        self.state.try_take_constant(self.data, n)
    }

    /// Decodes exactly `dst.len()` values into `dst`.
    #[inline]
    pub(crate) fn read_u32(&mut self, dst: &mut [u32]) -> Result<(), ParquetError> {
        self.state.read_u32(self.data, dst)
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

#[inline(always)]
fn push_string_view(
    bytes: &[u8],
    start_in_buf: usize,
    buf_idx: u32,
    check_utf8: bool,
    utf8_err: &'static str,
    out: &mut Vec<StringView>,
) -> Result<(), ParquetError> {
    if check_utf8 && !crate::kern::utf8::validate_utf8(bytes) {
        return Err(ParquetError::Corrupt(utf8_err));
    }
    if let Some(inline) = StringView::try_new_inline(bytes) {
        out.push(inline);
    } else {
        let off_u32 = u32::try_from(start_in_buf)
            .map_err(|_| ParquetError::Corrupt("StringView offset exceeds u32"))?;
        let sv = StringView::try_new_outline(bytes, buf_idx, off_u32)
            .ok_or(ParquetError::Corrupt("StringView exceeds i32::MAX limit"))?;
        out.push(sv);
    }
    Ok(())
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

    #[inline]
    fn take_u32_le(&mut self) -> Result<usize, ParquetError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }

    fn advance_bool_bits(
        &mut self,
        n: usize,
        err: &'static str,
    ) -> Result<(usize, usize), ParquetError> {
        let start = self.bit_pos;
        let end = start.checked_add(n).ok_or(ParquetError::Corrupt(err))?;
        if end.div_ceil(8) > self.data.len() {
            return Err(ParquetError::Corrupt(err));
        }
        self.bit_pos = end;
        Ok((start, end))
    }

    pub(crate) fn read_bools(&mut self, n: usize, out: &mut Vec<u8>) -> Result<(), ParquetError> {
        let (start, end) = self.advance_bool_bits(n, "truncated PLAIN boolean values")?;
        out.reserve(n);
        out.extend((start..end).map(|b| (self.data[b >> 3] >> (b & 7)) & 1));
        Ok(())
    }

    pub(crate) fn skip_bools(&mut self, n: usize) -> Result<(), ParquetError> {
        let _ = self.advance_bool_bits(n, "truncated PLAIN boolean skip")?;
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn read_fixed<const W: usize, T>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        err: &'static str,
        f: impl Fn([u8; W]) -> T,
    ) -> Result<(), ParquetError> {
        let bytes = self.take(n.checked_mul(W).ok_or(ParquetError::Corrupt(err))?)?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<W>();
        for &chunk in chunks {
            out.push(f(chunk));
        }
        Ok(())
    }

    pub(crate) fn read_i64_as_i32(
        &mut self,
        n: usize,
        out: &mut Vec<i32>,
    ) -> Result<(), ParquetError> {
        let bytes = self.take(
            n.checked_mul(8)
                .ok_or(ParquetError::Corrupt("PLAIN i64 length overflow"))?,
        )?;
        out.reserve(n);
        let (chunks, _) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            let narrow = i32::try_from(i64::from_le_bytes(chunk))
                .map_err(|_| ParquetError::Corrupt("decimal overflows i32"))?;
            out.push(narrow);
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn read_decimal<T>(
        &mut self,
        n: usize,
        fixed_len: Option<usize>,
        out: &mut Vec<T>,
        err: &'static str,
        conv: impl Fn(i128) -> Option<T>,
    ) -> Result<(), ParquetError> {
        out.reserve(n);
        if let Some(tl) = fixed_len {
            let bytes = self.take(
                n.checked_mul(tl)
                    .ok_or(ParquetError::Corrupt("PLAIN decimal length overflow"))?,
            )?;
            for chunk in bytes.chunks_exact(tl) {
                let v = decode_be_decimal_i128(chunk)?;
                out.push(conv(v).ok_or(ParquetError::Corrupt(err))?);
            }
        } else {
            for _ in 0..n {
                let len = self.take_u32_le()?;
                let v = decode_be_decimal_i128(self.take(len)?)?;
                out.push(conv(v).ok_or(ParquetError::Corrupt(err))?);
            }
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

    /// Reads `n` `PLAIN` `BYTE_ARRAY` (`fixed_len == None`) or `FIXED_LEN_BYTE_ARRAY`
    /// (`fixed_len == Some(len)`) values as zero-copy [`StringView`]s referencing `buf_idx`.
    #[inline(always)]
    pub(crate) fn read_views(
        &mut self,
        n: usize,
        fixed_len: Option<usize>,
        base_offset: usize,
        buf_idx: u32,
        check_utf8: bool,
        out: &mut Vec<StringView>,
    ) -> Result<(), ParquetError> {
        let utf8_err = if fixed_len.is_some() {
            "invalid UTF-8 in Parquet FIXED_LEN_BYTE_ARRAY column"
        } else {
            "invalid UTF-8 in Parquet BYTE_ARRAY column"
        };
        out.reserve(n);
        if check_utf8 && fixed_len.is_none() {
            // Contiguous runs of `< 128 B` BYTE_ARRAY entries have 4-byte LE length prefixes
            // `[len, 0, 0, 0]` whose bytes are all ASCII (`< 0x80`). Because ASCII bytes cannot
            // start or continue a multi-byte UTF-8 sequence, validating the contiguous raw slice
            // in one SIMD `validate_utf8` call is exact iff every string in the run is valid UTF-8.
            let orig_out_len = out.len();
            let res: Result<(), ParquetError> = (|| {
                let mut run_start = self.pos;
                for _ in 0..n {
                    let hdr_start = self.pos;
                    let len = self.take_u32_le()?;
                    let start_in_buf = base_offset
                        .checked_add(self.pos)
                        .ok_or(ParquetError::Corrupt("BYTE_ARRAY offset overflow"))?;
                    let bytes = self.take(len)?;
                    if len >= 128 {
                        if run_start < hdr_start
                            && !crate::kern::utf8::validate_utf8(&self.data[run_start..hdr_start])
                        {
                            return Err(ParquetError::Corrupt(utf8_err));
                        }
                        if !crate::kern::utf8::validate_utf8(bytes) {
                            return Err(ParquetError::Corrupt(utf8_err));
                        }
                        run_start = self.pos;
                    }
                    push_string_view(bytes, start_in_buf, buf_idx, false, utf8_err, out)?;
                }
                if run_start < self.pos
                    && !crate::kern::utf8::validate_utf8(&self.data[run_start..self.pos])
                {
                    return Err(ParquetError::Corrupt(utf8_err));
                }
                Ok(())
            })();
            if res.is_err() {
                out.truncate(orig_out_len);
            }
            return res;
        }
        if check_utf8 {
            for _ in 0..n {
                let len = match fixed_len {
                    Some(l) => l,
                    None => self.take_u32_le()?,
                };
                let start_in_buf = base_offset
                    .checked_add(self.pos)
                    .ok_or(ParquetError::Corrupt("BYTE_ARRAY offset overflow"))?;
                let bytes = self.take(len)?;
                push_string_view(bytes, start_in_buf, buf_idx, true, utf8_err, out)?;
            }
        } else {
            for _ in 0..n {
                let len = match fixed_len {
                    Some(l) => l,
                    None => self.take_u32_le()?,
                };
                let start_in_buf = base_offset
                    .checked_add(self.pos)
                    .ok_or(ParquetError::Corrupt("BYTE_ARRAY offset overflow"))?;
                let bytes = self.take(len)?;
                push_string_view(bytes, start_in_buf, buf_idx, false, utf8_err, out)?;
            }
        }
        Ok(())
    }

    pub(crate) fn skip_byte_arrays(&mut self, n: usize) -> Result<(), ParquetError> {
        for _ in 0..n {
            let len = self.take_u32_le()?;
            let _ = self.take(len)?;
        }
        Ok(())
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

/// Maximum permitted `DELTA_BINARY_PACKED` block size (1 Mi values per block).
const MAX_DELTA_BLOCK_SIZE: usize = 1 << 20;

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
            || block_size > MAX_DELTA_BLOCK_SIZE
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
        let mut bit_widths = Vec::new();
        if total_values > 1 {
            let rem_input = data.len() - pos;
            let blocks_needed = (total_values - 1).div_ceil(block_size);
            let min_bytes = 1usize
                .checked_add(miniblocks_per_block)
                .and_then(|per_blk| blocks_needed.checked_mul(per_blk));
            if min_bytes.is_none_or(|need| need > rem_input) {
                return Err(ParquetError::Corrupt(
                    "DELTA_BINARY_PACKED truncated blocks",
                ));
            }
            bit_widths
                .try_reserve_exact(miniblocks_per_block)
                .map_err(|_| ParquetError::OutOfMemory)?;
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
    fn take(&mut self, n: usize, err: &'static str) -> Result<&'a [u8], ParquetError> {
        let end = self.pos.checked_add(n).ok_or(ParquetError::Corrupt(err))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(ParquetError::Corrupt(err))?;
        self.pos = end;
        Ok(slice)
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
            let _ = self.take(
                (self.miniblock_rem / 32) * usize::from(bw) * 4,
                "truncated DELTA_BINARY_PACKED padding",
            )?;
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
        max_values: usize,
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
        if count > max_values {
            return Err(ParquetError::Corrupt(
                "DELTA_LENGTH_BYTE_ARRAY value count exceeds page num_rows",
            ));
        }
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
        let data_end = byte_offset
            .checked_add(total_bytes)
            .filter(|&e| e <= page_buf.len())
            .ok_or(ParquetError::Corrupt(
                "DELTA_LENGTH_BYTE_ARRAY bytes truncated",
            ))?;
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
    ) -> Result<(), ParquetError> {
        if self.idx + n > self.lengths.len() {
            return Err(ParquetError::Corrupt("DELTA_LENGTH_BYTE_ARRAY exhausted"));
        }
        out.reserve(n);
        for _ in 0..n {
            let len = self.lengths[self.idx] as usize;
            self.idx += 1;
            let start = self.byte_offset;
            let end = start + len;
            self.byte_offset = end;
            push_string_view(
                &page_buf[start..end],
                start,
                buf_idx,
                self.needs_utf8_check,
                "invalid UTF-8 in Parquet DELTA_LENGTH_BYTE_ARRAY column",
                out,
            )?;
        }
        Ok(())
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
        assert!(matches!(
            DeltaLengthByteArrayState::new(&buf, 0, usize::MAX, 1024 * 1024, false),
            Err(ParquetError::Corrupt(_) | ParquetError::OutOfMemory)
        ));
    }

    #[test]
    fn plain_read_views_continuous_utf8_and_error_edges() {
        use crate::model::columnar::BufferBacking;

        let encode = |items: &[&[u8]]| -> Vec<u8> {
            let mut raw = Vec::new();
            for &s in items {
                raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
                raw.extend_from_slice(s);
            }
            raw
        };

        // Valid mixed <128B (empty, inline, outline, multi-byte UTF-8) and >=128B strings.
        let long_ok = alloc::format!("東京_{}", "é".repeat(80));
        let valid_items: Vec<&[u8]> = vec![
            b"",
            "a".as_bytes(),
            "café".as_bytes(),
            "über_0123456789".as_bytes(),
            long_ok.as_bytes(),
            "日本語テスト".as_bytes(),
        ];
        let raw = encode(&valid_items);
        let mut dec = PlainDecoder::new(&raw);
        let mut views = Vec::new();
        dec.read_views(valid_items.len(), None, 0, 0, true, &mut views)
            .unwrap();
        let bufs = [BufferBacking::Borrowed(&raw)];
        for (sv, &exp) in views.iter().zip(&valid_items) {
            assert_eq!(sv.as_bytes(&bufs), exp);
        }

        // Invalid UTF-8 cases that must all be rejected (and roll back `out`).
        let long_bad: Vec<u8> = [b"x".repeat(130).as_slice(), &[0xFF]].concat();
        let bad_cases: Vec<Vec<&[u8]>> = vec![
            // Truncated lead byte before next string's ASCII length prefix
            vec![b"ok", &[0xC3], b"next"],
            // Orphan continuation byte at start of string
            vec![b"ok", &[0x80, b'a']],
            // Invalid UTF-8 in final string of <128B run
            vec![b"caf\xC3\xA9", &[0xE0, 0x80, 0x80]],
            // Invalid UTF-8 in <128B run before a valid >=128B string
            vec![&[0xC3], long_ok.as_bytes()],
            // Valid <128B run followed by invalid >=128B string
            vec![b"hello", long_bad.as_slice()],
        ];
        for case in bad_cases {
            let raw_bad = encode(&case);
            let mut dec = PlainDecoder::new(&raw_bad);
            let mut out = vec![StringView::EMPTY];
            assert!(
                dec.read_views(case.len(), None, 0, 0, true, &mut out)
                    .is_err(),
                "expected invalid UTF-8 error for {case:?}"
            );
            assert_eq!(out.len(), 1, "out must be rolled back on UTF-8 error");
        }
    }
}
