//! Parquet value, level, and dictionary encodings.
//!
//! Reuses codec-neutral 32-value bit-unpackers, Hybrid RLE / Bit-Packed streaming state, and
//! `DELTA_BINARY_PACKED` decoders from [`crate::model::columnar::encoding`], adding Parquet
//! `PLAIN` fixed/variable-length decoders emitting zero-copy [`StringView`]s and
//! `DELTA_LENGTH_BYTE_ARRAY`.

use alloc::vec::Vec;

use crate::model::columnar::StringView;
use crate::model::columnar::encoding::{self as col_enc, EncodingError};

use super::ParquetError;

#[inline]
fn map_enc_err(err: EncodingError) -> ParquetError {
    match err {
        EncodingError::UnexpectedEof(msg) | EncodingError::Corrupt(msg) => {
            ParquetError::Corrupt(msg)
        }
        EncodingError::OutOfMemory => ParquetError::OutOfMemory,
    }
}

/// Lifetime-free streaming Hybrid RLE / Bit-Packed decoder cursor (`bit_width <= 32`) that borrows
/// its backing page slice per call, enabling bounded-chunk streaming decode and O(runs) skips.
#[derive(Debug, Clone, Default)]
pub(crate) struct RleStreamState(col_enc::RleStreamState);

impl RleStreamState {
    #[inline]
    pub(crate) fn new(bit_width: u8) -> Result<Self, ParquetError> {
        col_enc::RleStreamState::new(bit_width)
            .map(Self)
            .map_err(map_enc_err)
    }

    #[inline]
    pub(crate) fn try_take_constant(
        &mut self,
        data: &[u8],
        n: usize,
    ) -> Result<Option<u32>, ParquetError> {
        self.0.try_take_constant(data, n).map_err(map_enc_err)
    }

    /// Decodes exactly `dst.len()` values from `data` into `dst`.
    #[inline]
    pub(crate) fn read_u32(&mut self, data: &[u8], dst: &mut [u32]) -> Result<(), ParquetError> {
        self.0.read_u32(data, dst).map_err(map_enc_err)
    }

    /// Advances past `n` values in `data` in `O(runs)` time without unpacking full bit-packed groups.
    #[inline]
    pub(crate) fn skip(&mut self, data: &[u8], n: usize) -> Result<(), ParquetError> {
        self.0.skip(data, n).map_err(map_enc_err)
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
pub(crate) struct DeltaBinaryPackedDecoder<'a>(col_enc::DeltaBinaryPackedDecoder<'a>);

impl<'a> DeltaBinaryPackedDecoder<'a> {
    /// Initializes a `DELTA_BINARY_PACKED` decoder from its encoded header.
    #[inline]
    pub(crate) fn new(data: &'a [u8]) -> Result<Self, ParquetError> {
        col_enc::DeltaBinaryPackedDecoder::new(data)
            .map(Self)
            .map_err(map_enc_err)
    }

    /// Returns total encoded values remaining in this stream.
    #[inline]
    pub(crate) const fn remaining_values(&self) -> usize {
        self.0.remaining_values()
    }

    /// Returns bytes consumed from `data` so far (exact start of string bytes in
    /// `DELTA_LENGTH_BYTE_ARRAY` after all lengths are decoded).
    #[inline]
    pub(crate) const fn consumed_bytes(&self) -> usize {
        self.0.consumed_bytes()
    }

    /// Decodes the next `i64` value.
    #[inline]
    pub(crate) fn next_i64(&mut self) -> Result<i64, ParquetError> {
        self.0.next_i64().map_err(map_enc_err)
    }

    #[inline]
    pub(crate) fn read_i64(&mut self, n: usize, out: &mut Vec<i64>) -> Result<(), ParquetError> {
        self.0.read_i64(n, out).map_err(map_enc_err)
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
    use crate::model::columnar::encoding::unpack32_u32;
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
