//! Streaming Apache Parquet 2.x writer implementing [`crate::model::write::FormatBatchWriter`]
//! directly over [`crate::host::ByteWrite`] in bounded `O(row_group)` RAM
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`, zero global state).
//!
//! Emits standard `PAR1`-framed Parquet files with Thrift `TCompactProtocol` metadata, DataPage v1,
//! `PLAIN` and `RLE_DICTIONARY` encodings, Hybrid RLE definition levels, NaN-safe column & page
//! Min/Max statistics, Page Index (`ColumnIndex` + `OffsetIndex`), and `UNCOMPRESSED` / `SNAPPY` /
//! `GZIP` / `ZSTD` page compression.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::ByteWrite;
use crate::model::columnar::hash::hash_bytes;
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, TimeUnit, VectorBatch, frame_variant_into,
};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;
use crate::model::write::{
    DEFAULT_MAX_ROW_GROUP_BYTES, FormatBatchWriter, WriteError, WriteOptions, WriteReport,
};

use super::thrift::{CompressionCodec, Encoding, PageType, PhysicalType, RepetitionType};

const DEFAULT_ROW_GROUP_ROWS: usize = 65_536;
const DEFAULT_PAGE_ROWS: usize = 20_000;
const MAX_DICT_ENTRIES: usize = 65_536;
const MAX_DICT_BYTES: usize = 1024 * 1024;
const DICT_HASH_SEED: u64 = 0x5041_5251_5545_5431;

/// Configuration options for [`ParquetBatchWriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParquetWriteOptions {
    /// Maximum rows buffered per row group before flushing (default `65_536`).
    pub row_group_rows: usize,
    /// Target rows per data page within a row group (default `20_000`).
    pub page_rows: usize,
    /// Page compression codec (`Uncompressed`, `Snappy`, `Gzip`, or `Zstd`; default `Snappy`).
    pub compression: CompressionCodec,
    /// Enable automatic `RLE_DICTIONARY` encoding with fallback to `PLAIN` (default `true`).
    pub dictionary_encoding: bool,
    /// Emit Parquet Page Index (`ColumnIndex` and `OffsetIndex`) for page-level pruning (default `true`).
    pub write_page_index: bool,
    /// Maximum approximate buffered row-group memory before early flush (`64 MiB` default).
    pub max_row_group_bytes: usize,
    /// Optional zero-based column indices whose [`LogicalType::Float64`] values should be stored
    /// physically as 32-bit IEEE-754 `FLOAT` (`PhysicalType::Float`) instead of `DOUBLE`.
    pub float32_columns: Vec<usize>,
}

impl Default for ParquetWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            row_group_rows: DEFAULT_ROW_GROUP_ROWS,
            page_rows: DEFAULT_PAGE_ROWS,
            compression: CompressionCodec::Snappy,
            dictionary_encoding: true,
            write_page_index: true,
            max_row_group_bytes: DEFAULT_MAX_ROW_GROUP_BYTES,
            float32_columns: Vec::new(),
        }
    }
}

// ============================================================================
// Minimal Thrift Compact Protocol (TCompactProtocol) Encoder
// ============================================================================

const CT_BOOL_TRUE: u8 = 1;
const CT_BOOL_FALSE: u8 = 2;
const CT_BYTE: u8 = 3;
const CT_I16: u8 = 4;
const CT_I32: u8 = 5;
const CT_I64: u8 = 6;
const CT_BINARY: u8 = 8;
const CT_LIST: u8 = 9;
const CT_STRUCT: u8 = 12;

struct CompactWriter {
    buf: Vec<u8>,
}

impl CompactWriter {
    #[inline]
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn write_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    fn write_uleb128(&mut self, mut v: u64) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            self.buf.push(b);
            if v == 0 {
                break;
            }
        }
    }

    #[inline]
    fn write_zigzag_i16(&mut self, v: i16) {
        let zz = ((v << 1) ^ (v >> 15)) as u16;
        self.write_uleb128(u64::from(zz));
    }

    #[inline]
    fn write_zigzag_i32(&mut self, v: i32) {
        let zz = ((v << 1) ^ (v >> 31)) as u32;
        self.write_uleb128(u64::from(zz));
    }

    #[inline]
    fn write_zigzag_i64(&mut self, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        self.write_uleb128(zz);
    }

    #[inline]
    fn field_header(&mut self, last_id: &mut i16, fid: i16, ct: u8) {
        let delta = fid - *last_id;
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | ct);
        } else {
            self.buf.push(ct);
            self.write_zigzag_i16(fid);
        }
        *last_id = fid;
    }

    #[inline]
    fn write_bool_field(&mut self, last_id: &mut i16, fid: i16, v: bool) {
        self.field_header(last_id, fid, if v { CT_BOOL_TRUE } else { CT_BOOL_FALSE });
    }

    #[inline]
    fn write_byte_field(&mut self, last_id: &mut i16, fid: i16, v: i8) {
        self.field_header(last_id, fid, CT_BYTE);
        self.buf.push(v as u8);
    }

    #[inline]
    fn write_i16_field(&mut self, last_id: &mut i16, fid: i16, v: i16) {
        self.field_header(last_id, fid, CT_I16);
        self.write_zigzag_i16(v);
    }

    #[inline]
    fn write_i32_field(&mut self, last_id: &mut i16, fid: i16, v: i32) {
        self.field_header(last_id, fid, CT_I32);
        self.write_zigzag_i32(v);
    }

    #[inline]
    fn write_i64_field(&mut self, last_id: &mut i16, fid: i16, v: i64) {
        self.field_header(last_id, fid, CT_I64);
        self.write_zigzag_i64(v);
    }

    #[inline]
    fn write_binary_raw(&mut self, b: &[u8]) {
        self.write_uleb128(b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    #[inline]
    fn write_binary_field(&mut self, last_id: &mut i16, fid: i16, b: &[u8]) {
        self.field_header(last_id, fid, CT_BINARY);
        self.write_binary_raw(b);
    }

    #[inline]
    fn write_list_header(&mut self, elem_ct: u8, len: usize) {
        if len < 15 {
            self.buf.push(((len as u8) << 4) | elem_ct);
        } else {
            self.buf.push(0xF0 | elem_ct);
            self.write_uleb128(len as u64);
        }
    }

    #[inline]
    fn write_list_field_header(&mut self, last_id: &mut i16, fid: i16, elem_ct: u8, len: usize) {
        self.field_header(last_id, fid, CT_LIST);
        self.write_list_header(elem_ct, len);
    }

    #[inline]
    fn write_struct_field(&mut self, last_id: &mut i16, fid: i16, f: impl FnOnce(&mut Self)) {
        self.field_header(last_id, fid, CT_STRUCT);
        f(self);
        self.buf.push(0);
    }

    #[inline]
    fn finish_struct(&mut self) {
        self.buf.push(0);
    }
}

// ============================================================================
// Hybrid RLE / Bit-Packed Encoder (Definition Levels + Dictionary Indices)
// ============================================================================

#[inline]
fn write_uleb128_vec(mut v: u64, out: &mut Vec<u8>) {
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

/// Encodes `values` (`0 <= v < (1 << bit_width)`, `1 <= bit_width <= 32`) using Parquet Hybrid
/// RLE / Bit-Packed encoding into `out`.
fn encode_rle_hybrid(values: &[u32], bit_width: u8, out: &mut Vec<u8>) {
    debug_assert!((1..=32).contains(&bit_width));
    let bw = usize::from(bit_width);
    let byte_w = bw.div_ceil(8);
    let mut i = 0usize;
    let n = values.len();
    let mut bp_buf: Vec<u32> = Vec::new();

    let flush_bp = |bp: &mut Vec<u32>, dst: &mut Vec<u8>| {
        if bp.is_empty() {
            return;
        }
        let rem = bp.len() % 8;
        if rem != 0 {
            bp.resize(bp.len() + (8 - rem), 0);
        }
        let groups = bp.len() / 8;
        // Max groups per bit-packed run header is `(1 << 30) - 1`; split cleanly in chunks of 64 groups.
        for chunk in bp.chunks(64 * 8) {
            let g = chunk.len() / 8;
            write_uleb128_vec(((g as u64) << 1) | 1, dst);
            let mut packed = [0u8; 32];
            for grp in chunk.chunks_exact(8) {
                packed[..bw].fill(0);
                for (lane, &val) in grp.iter().enumerate() {
                    let mut bit_pos = lane * bw;
                    let mut left = bw;
                    let mut v = val;
                    while left > 0 {
                        let byte_idx = bit_pos >> 3;
                        let bit_off = bit_pos & 7;
                        let take = (8 - bit_off).min(left);
                        let mask = if take == 32 {
                            u32::MAX
                        } else {
                            (1u32 << take) - 1
                        };
                        packed[byte_idx] |= ((v & mask) as u8) << bit_off;
                        v >>= take;
                        bit_pos += take;
                        left -= take;
                    }
                }
                dst.extend_from_slice(&packed[..bw]);
            }
        }
        let _ = groups;
        bp.clear();
    };

    while i < n {
        let v = values[i];
        let mut run = 1usize;
        while i + run < n && values[i + run] == v {
            run += 1;
        }
        if run >= 8 {
            flush_bp(&mut bp_buf, out);
            write_uleb128_vec((run as u64) << 1, out);
            let le = v.to_le_bytes();
            out.extend_from_slice(&le[..byte_w]);
            i += run;
        } else {
            bp_buf.extend_from_slice(&values[i..i + run]);
            i += run;
            if bp_buf.len() >= 64 * 8 {
                let aligned = (bp_buf.len() / 8) * 8;
                let tail: Vec<u32> = bp_buf.split_off(aligned);
                flush_bp(&mut bp_buf, out);
                bp_buf = tail;
            }
        }
    }
    flush_bp(&mut bp_buf, out);
}

// ============================================================================
// Pure no_std + alloc Compression Codecs (UNCOMPRESSED, SNAPPY, GZIP, ZSTD)
// ============================================================================

fn compress_snappy_raw(src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(src.len() + 32);
    write_uleb128_vec(src.len() as u64, out);
    if src.is_empty() {
        return;
    }

    fn emit_literal(lit: &[u8], out: &mut Vec<u8>) {
        if lit.is_empty() {
            return;
        }
        let n = lit.len() - 1;
        if n < 60 {
            out.push((n as u8) << 2);
        } else if n < 256 {
            out.push(60 << 2);
            out.push(n as u8);
        } else if n < 65_536 {
            out.push(61 << 2);
            out.extend_from_slice(&(n as u16).to_le_bytes());
        } else if n < (1 << 24) {
            out.push(62 << 2);
            let b = (n as u32).to_le_bytes();
            out.extend_from_slice(&b[..3]);
        } else {
            out.push(63 << 2);
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        out.extend_from_slice(lit);
    }

    fn emit_copy(offset: usize, mut len: usize, out: &mut Vec<u8>) {
        while len > 0 {
            if len >= 68 {
                // Emit 64-byte Copy-2 chunk while keeping >= 4 bytes for the next copy.
                out.push((63u8 << 2) | 0x02);
                out.extend_from_slice(&(offset as u16).to_le_bytes());
                len -= 64;
            } else if len > 64 {
                out.push((59u8 << 2) | 0x02);
                out.extend_from_slice(&(offset as u16).to_le_bytes());
                len -= 60;
            } else if len <= 11 && offset < 2048 && len >= 4 {
                let tag = (((offset >> 8) as u8) << 5) | (((len - 4) as u8) << 2) | 0x01;
                out.push(tag);
                out.push((offset & 0xFF) as u8);
                len = 0;
            } else {
                out.push((((len - 1) as u8) << 2) | 0x02);
                out.extend_from_slice(&(offset as u16).to_le_bytes());
                len = 0;
            }
        }
    }

    // Process in 32 KiB blocks so `u16` hash offsets always fit without overflow.
    const BLOCK: usize = 32 * 1024;
    const TABLE_BITS: u32 = 12;
    const TABLE_SIZE: usize = 1 << TABLE_BITS;
    let mut table = [0u16; TABLE_SIZE];

    for block in src.chunks(BLOCK) {
        table.fill(0);
        let len = block.len();
        if len < 15 {
            emit_literal(block, out);
            continue;
        }
        let limit = len - 4;
        let mut next_emit = 0usize;
        let mut ip = 1usize;

        while ip <= limit {
            let word = u32::from_le_bytes(block[ip..ip + 4].try_into().unwrap());
            let h = (word.wrapping_mul(0x1e35_a7bd) >> (32 - TABLE_BITS)) as usize;
            let cand = usize::from(table[h]);
            table[h] = ip as u16;

            if cand < ip && ip - cand <= 65_535 && block[cand..cand + 4] == block[ip..ip + 4] {
                emit_literal(&block[next_emit..ip], out);
                let offset = ip - cand;
                let mut matched = 4usize;
                while ip + matched < len && block[cand + matched] == block[ip + matched] {
                    matched += 1;
                }
                emit_copy(offset, matched, out);
                ip += matched;
                next_emit = ip;
                if ip <= limit {
                    let prev_word = u32::from_le_bytes(block[ip - 1..ip + 3].try_into().unwrap());
                    let ph = (prev_word.wrapping_mul(0x1e35_a7bd) >> (32 - TABLE_BITS)) as usize;
                    table[ph] = (ip - 1) as u16;
                }
            } else {
                ip += 1;
            }
        }
        if next_emit < len {
            emit_literal(&block[next_emit..], out);
        }
    }
}

#[cfg(feature = "io-gzip")]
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

#[cfg(feature = "io-gzip")]
fn compress_gzip_raw(src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let deflated = miniz_oxide::deflate::compress_to_vec(src, 6);
    out.reserve(18 + deflated.len());
    out.extend_from_slice(&[0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255]);
    out.extend_from_slice(&deflated);
    out.extend_from_slice(&crc32_ieee(src).to_le_bytes());
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
}

#[cfg(all(
    feature = "io-zstd",
    not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))
))]
fn compress_zstd_raw_frame(src: &[u8], out: &mut Vec<u8>) {
    // Valid RFC 8878 Zstandard frame using Raw_Block chunks (<= 128 KiB each), `no_std + alloc`.
    const MAX_RAW_BLK: usize = 128 * 1024;
    out.clear();
    out.reserve(src.len() + 32);
    out.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    // Frame_Header_Descriptor: Single_Segment=1 (0x20), FCS_Flag=2 (0x80 -> 4-byte FCS).
    out.push(0xA0);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    if src.is_empty() {
        // Empty last raw block: Last_Block=1, Block_Type=0 (Raw), Block_Size=0.
        out.extend_from_slice(&[0x01, 0x00, 0x00]);
        return;
    }
    let mut pos = 0usize;
    while pos < src.len() {
        let end = (pos + MAX_RAW_BLK).min(src.len());
        let last = u32::from(end == src.len());
        let chunk = &src[pos..end];
        let hdr = ((chunk.len() as u32) << 3) | last;
        out.push((hdr & 0xFF) as u8);
        out.push(((hdr >> 8) & 0xFF) as u8);
        out.push(((hdr >> 16) & 0xFF) as u8);
        out.extend_from_slice(chunk);
        pos = end;
    }
}

fn compress_page(codec: CompressionCodec, src: &[u8], out: &mut Vec<u8>) -> Result<(), WriteError> {
    match codec {
        CompressionCodec::Uncompressed => {
            out.clear();
            out.extend_from_slice(src);
            Ok(())
        }
        CompressionCodec::Snappy => {
            compress_snappy_raw(src, out);
            Ok(())
        }
        CompressionCodec::Gzip => {
            #[cfg(feature = "io-gzip")]
            {
                compress_gzip_raw(src, out);
                Ok(())
            }
            #[cfg(not(feature = "io-gzip"))]
            {
                let _ = (src, out);
                Err(WriteError::BadOption(
                    "Parquet Gzip compression requires the `io-gzip` feature",
                ))
            }
        }
        CompressionCodec::Zstd => {
            #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
            {
                let compressed = zstd::bulk::compress(src, 3)
                    .map_err(|_| WriteError::UnsupportedValue("Zstd compression failed"))?;
                *out = compressed;
                Ok(())
            }
            #[cfg(all(
                feature = "io-zstd",
                not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))
            ))]
            {
                compress_zstd_raw_frame(src, out);
                Ok(())
            }
            #[cfg(not(feature = "io-zstd"))]
            {
                let _ = (src, out);
                Err(WriteError::BadOption(
                    "Parquet Zstd compression requires the `io-zstd` feature",
                ))
            }
        }
        _ => Err(WriteError::BadOption(
            "Parquet writer supports Uncompressed, Snappy, Gzip, or Zstd",
        )),
    }
}

// ============================================================================
// Column Schema Mapping, Statistics, and Page Accumulator
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColKind {
    Bool,
    Int32,
    Int64,
    UInt64,
    Float32,
    Float64,
    Date32,
    Timestamp64 { unit: TimeUnit, tz_id: u16 },
    Decimal32 { precision: u8, scale: i8 },
    Decimal64 { precision: u8, scale: i8 },
    Decimal128 { precision: u8, scale: i8 },
    Utf8,
    Binary,
    Variant,
    Null,
}

impl ColKind {
    fn from_logical(lt: &LogicalType, as_f32: bool) -> Result<Self, WriteError> {
        match lt.unwrap_dict() {
            LogicalType::Null => Ok(Self::Null),
            LogicalType::Bool => Ok(Self::Bool),
            LogicalType::Int32 => Ok(Self::Int32),
            LogicalType::Int64 => Ok(Self::Int64),
            LogicalType::UInt64 => Ok(Self::UInt64),
            LogicalType::Float64 => Ok(if as_f32 { Self::Float32 } else { Self::Float64 }),
            LogicalType::Date32 => Ok(Self::Date32),
            LogicalType::Timestamp64 { unit, tz_id } => Ok(Self::Timestamp64 {
                unit: *unit,
                tz_id: *tz_id,
            }),
            LogicalType::Decimal { precision, scale } => {
                if *precision <= 9 {
                    Ok(Self::Decimal32 {
                        precision: *precision,
                        scale: *scale,
                    })
                } else if *precision <= 18 {
                    Ok(Self::Decimal64 {
                        precision: *precision,
                        scale: *scale,
                    })
                } else {
                    Ok(Self::Decimal128 {
                        precision: *precision,
                        scale: *scale,
                    })
                }
            }
            LogicalType::Utf8 => Ok(Self::Utf8),
            LogicalType::Binary => Ok(Self::Binary),
            LogicalType::Variant => Ok(Self::Variant),
            _ => Err(WriteError::UnsupportedValue(
                "Parquet writer supports flat scalar and Variant columns",
            )),
        }
    }

    const fn physical(self) -> PhysicalType {
        match self {
            Self::Bool => PhysicalType::Boolean,
            Self::Int32 | Self::Date32 | Self::Decimal32 { .. } | Self::Null => PhysicalType::Int32,
            Self::Int64 | Self::UInt64 | Self::Timestamp64 { .. } | Self::Decimal64 { .. } => {
                PhysicalType::Int64
            }
            Self::Float32 => PhysicalType::Float,
            Self::Float64 => PhysicalType::Double,
            Self::Decimal128 { .. } => PhysicalType::FixedLenByteArray,
            Self::Utf8 | Self::Binary | Self::Variant => PhysicalType::ByteArray,
        }
    }

    const fn type_length(self) -> Option<i32> {
        match self {
            Self::Decimal128 { .. } => Some(16),
            _ => None,
        }
    }

    const fn supports_dict(self) -> bool {
        !matches!(self, Self::Bool | Self::Null)
    }

    fn cmp_stat_bytes(self, a: &[u8], b: &[u8]) -> Ordering {
        match self {
            Self::Bool => a[0].cmp(&b[0]),
            Self::Int32 | Self::Date32 | Self::Decimal32 { .. } | Self::Null => {
                let va = i32::from_le_bytes(a.try_into().unwrap());
                let vb = i32::from_le_bytes(b.try_into().unwrap());
                va.cmp(&vb)
            }
            Self::Int64 | Self::Timestamp64 { .. } | Self::Decimal64 { .. } => {
                let va = i64::from_le_bytes(a.try_into().unwrap());
                let vb = i64::from_le_bytes(b.try_into().unwrap());
                va.cmp(&vb)
            }
            Self::UInt64 => {
                let va = u64::from_le_bytes(a.try_into().unwrap());
                let vb = u64::from_le_bytes(b.try_into().unwrap());
                va.cmp(&vb)
            }
            Self::Float32 => {
                let va = f32::from_le_bytes(a.try_into().unwrap());
                let vb = f32::from_le_bytes(b.try_into().unwrap());
                va.total_cmp(&vb)
            }
            Self::Float64 => {
                let va = f64::from_le_bytes(a.try_into().unwrap());
                let vb = f64::from_le_bytes(b.try_into().unwrap());
                va.total_cmp(&vb)
            }
            Self::Decimal128 { .. } => {
                let va = i128::from_be_bytes(a.try_into().unwrap());
                let vb = i128::from_be_bytes(b.try_into().unwrap());
                va.cmp(&vb)
            }
            Self::Utf8 | Self::Binary | Self::Variant => a.cmp(b),
        }
    }
}

#[derive(Debug, Clone)]
struct ColSpec {
    name: String,
    kind: ColKind,
}

#[derive(Debug, Clone, Default)]
struct StatTracker {
    min: Option<Vec<u8>>,
    max: Option<Vec<u8>>,
    null_count: i64,
    non_null_count: i64,
    had_only_nan: bool,
}

impl StatTracker {
    fn observe(&mut self, kind: ColKind, raw: &[u8]) {
        self.non_null_count += 1;
        match kind {
            ColKind::Float32 => {
                let f = f32::from_le_bytes(raw.try_into().unwrap());
                if f.is_nan() {
                    if self.min.is_none() {
                        self.had_only_nan = true;
                    }
                    return;
                }
                self.had_only_nan = false;
                let lo_b = if f == 0.0 {
                    (-0.0f32).to_le_bytes()
                } else {
                    f.to_le_bytes()
                };
                let hi_b = if f == 0.0 {
                    0.0f32.to_le_bytes()
                } else {
                    f.to_le_bytes()
                };
                self.update_bounds(kind, &lo_b, &hi_b);
            }
            ColKind::Float64 => {
                let f = f64::from_le_bytes(raw.try_into().unwrap());
                if f.is_nan() {
                    if self.min.is_none() {
                        self.had_only_nan = true;
                    }
                    return;
                }
                self.had_only_nan = false;
                let lo_b = if f == 0.0 {
                    (-0.0f64).to_le_bytes()
                } else {
                    f.to_le_bytes()
                };
                let hi_b = if f == 0.0 {
                    0.0f64.to_le_bytes()
                } else {
                    f.to_le_bytes()
                };
                self.update_bounds(kind, &lo_b, &hi_b);
            }
            _ => self.update_bounds(kind, raw, raw),
        }
    }

    fn update_bounds(&mut self, kind: ColKind, lo: &[u8], hi: &[u8]) {
        match &mut self.min {
            None => self.min = Some(lo.to_vec()),
            Some(cur) if kind.cmp_stat_bytes(lo, cur) == Ordering::Less => {
                cur.clear();
                cur.extend_from_slice(lo);
            }
            _ => {}
        }
        match &mut self.max {
            None => self.max = Some(hi.to_vec()),
            Some(cur) if kind.cmp_stat_bytes(hi, cur) == Ordering::Greater => {
                cur.clear();
                cur.extend_from_slice(hi);
            }
            _ => {}
        }
    }

    fn merge_from(&mut self, kind: ColKind, other: &StatTracker) {
        self.null_count += other.null_count;
        self.non_null_count += other.non_null_count;
        if let Some(lo) = &other.min {
            let hi = other.max.as_deref().unwrap_or(lo);
            self.update_bounds(kind, lo, hi);
            self.had_only_nan = false;
        } else if other.had_only_nan && self.min.is_none() {
            self.had_only_nan = true;
        }
    }
}

/// Per-column buffered values for the active row group (`O(row_group)` RAM, cleared on flush).
#[derive(Debug, Clone)]
enum ColBuffer {
    Bool(Vec<u8>),
    Fixed4(Vec<[u8; 4]>),
    Fixed8(Vec<[u8; 8]>),
    Fixed16(Vec<[u8; 16]>),
    VarBytes { data: Vec<u8>, offsets: Vec<u32> },
    AllNull,
}

impl ColBuffer {
    fn for_kind(kind: ColKind) -> Self {
        match kind {
            ColKind::Bool => Self::Bool(Vec::new()),
            ColKind::Int32 | ColKind::Date32 | ColKind::Decimal32 { .. } | ColKind::Float32 => {
                Self::Fixed4(Vec::new())
            }
            ColKind::Int64
            | ColKind::UInt64
            | ColKind::Timestamp64 { .. }
            | ColKind::Decimal64 { .. }
            | ColKind::Float64 => Self::Fixed8(Vec::new()),
            ColKind::Decimal128 { .. } => Self::Fixed16(Vec::new()),
            ColKind::Utf8 | ColKind::Binary | ColKind::Variant => Self::VarBytes {
                data: Vec::new(),
                offsets: vec![0],
            },
            ColKind::Null => Self::AllNull,
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Bool(v) => v.clear(),
            Self::Fixed4(v) => v.clear(),
            Self::Fixed8(v) => v.clear(),
            Self::Fixed16(v) => v.clear(),
            Self::VarBytes { data, offsets } => {
                data.clear();
                offsets.clear();
                offsets.push(0);
            }
            Self::AllNull => {}
        }
    }

    fn non_null_len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Fixed4(v) => v.len(),
            Self::Fixed8(v) => v.len(),
            Self::Fixed16(v) => v.len(),
            Self::VarBytes { offsets, .. } => offsets.len().saturating_sub(1),
            Self::AllNull => 0,
        }
    }

    fn value_bytes(&self, idx: usize) -> &[u8] {
        match self {
            Self::Bool(v) => &v[idx..idx + 1],
            Self::Fixed4(v) => &v[idx],
            Self::Fixed8(v) => &v[idx],
            Self::Fixed16(v) => &v[idx],
            Self::VarBytes { data, offsets } => {
                &data[offsets[idx] as usize..offsets[idx + 1] as usize]
            }
            Self::AllNull => &[],
        }
    }

    fn approx_bytes(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Fixed4(v) => v.len() * 4,
            Self::Fixed8(v) => v.len() * 8,
            Self::Fixed16(v) => v.len() * 16,
            Self::VarBytes { data, offsets } => data.len() + offsets.len() * 4,
            Self::AllNull => 0,
        }
    }
}

#[derive(Debug, Clone)]
struct ColAccumulator {
    spec: ColSpec,
    def_levels: Vec<u32>,
    values: ColBuffer,
}

impl ColAccumulator {
    fn new(spec: ColSpec) -> Self {
        let values = ColBuffer::for_kind(spec.kind);
        Self {
            spec,
            def_levels: Vec::new(),
            values,
        }
    }

    fn clear(&mut self) {
        self.def_levels.clear();
        self.values.clear();
    }

    fn approx_bytes(&self) -> usize {
        self.def_levels.len() * 4 + self.values.approx_bytes()
    }

    fn push_null(&mut self) {
        self.def_levels.push(0);
    }

    fn push_raw_fixed4(&mut self, b: [u8; 4]) {
        self.def_levels.push(1);
        if let ColBuffer::Fixed4(v) = &mut self.values {
            v.push(b);
        }
    }

    fn push_raw_fixed8(&mut self, b: [u8; 8]) {
        self.def_levels.push(1);
        if let ColBuffer::Fixed8(v) = &mut self.values {
            v.push(b);
        }
    }

    fn push_raw_fixed16(&mut self, b: [u8; 16]) {
        self.def_levels.push(1);
        if let ColBuffer::Fixed16(v) = &mut self.values {
            v.push(b);
        }
    }

    fn push_raw_bool(&mut self, b: bool) {
        self.def_levels.push(1);
        if let ColBuffer::Bool(v) = &mut self.values {
            v.push(u8::from(b));
        }
    }

    fn push_raw_bytes(&mut self, b: &[u8]) -> Result<(), WriteError> {
        self.def_levels.push(1);
        if let ColBuffer::VarBytes { data, offsets } = &mut self.values {
            data.extend_from_slice(b);
            let next = u32::try_from(data.len())
                .map_err(|_| WriteError::UnsupportedValue("row group byte buffer exceeds 4 GiB"))?;
            offsets.push(next);
        }
        Ok(())
    }

    fn append_column_row(
        &mut self,
        col: &ColumnVector<'_>,
        phys: usize,
        scratch: &mut Vec<u8>,
    ) -> Result<(), WriteError> {
        if !col.is_valid(phys) || self.spec.kind == ColKind::Null {
            self.push_null();
            return Ok(());
        }
        match &col.data {
            ColumnData::Dictionary { keys, values } => {
                self.append_column_row(values, keys.get(phys), scratch)
            }
            ColumnData::FlatBool(v) => {
                self.push_raw_bool(v[phys] != 0);
                Ok(())
            }
            ColumnData::FlatI32(v) => {
                let x = v[phys];
                match self.spec.kind {
                    ColKind::Int32 | ColKind::Date32 | ColKind::Decimal32 { .. } => {
                        self.push_raw_fixed4(x.to_le_bytes());
                    }
                    ColKind::Int64 | ColKind::Decimal64 { .. } => {
                        self.push_raw_fixed8(i64::from(x).to_le_bytes());
                    }
                    ColKind::Decimal128 { .. } => {
                        self.push_raw_fixed16(i128::from(x).to_be_bytes());
                    }
                    _ => self.push_null(),
                }
                Ok(())
            }
            ColumnData::FlatI64(v) => {
                let x = v[phys];
                match self.spec.kind {
                    ColKind::Timestamp64 { unit, .. } => {
                        let ticks = if unit == TimeUnit::Second {
                            x.saturating_mul(1_000)
                        } else {
                            x
                        };
                        self.push_raw_fixed8(ticks.to_le_bytes());
                    }
                    ColKind::Int64 | ColKind::Decimal64 { .. } => {
                        self.push_raw_fixed8(x.to_le_bytes());
                    }
                    ColKind::UInt64 => self.push_raw_fixed8((x as u64).to_le_bytes()),
                    ColKind::Decimal128 { .. } => {
                        self.push_raw_fixed16(i128::from(x).to_be_bytes());
                    }
                    _ => self.push_null(),
                }
                Ok(())
            }
            ColumnData::FlatU64(v) => {
                self.push_raw_fixed8(v[phys].to_le_bytes());
                Ok(())
            }
            ColumnData::FlatI128(v) => {
                self.push_raw_fixed16(v[phys].to_be_bytes());
                Ok(())
            }
            ColumnData::FlatF64(v) => {
                let f = v[phys];
                match self.spec.kind {
                    ColKind::Float32 => self.push_raw_fixed4((f as f32).to_le_bytes()),
                    _ => self.push_raw_fixed8(f.to_le_bytes()),
                }
                Ok(())
            }
            ColumnData::StringView { views, buffers } => {
                let raw = views[phys].as_bytes(buffers.as_slice());
                self.push_raw_bytes(raw)
            }
            ColumnData::Variant(vc) => {
                scratch.clear();
                frame_variant_into(vc.meta_for_row(phys), vc.raw_value(phys), scratch);
                self.push_raw_bytes(scratch)
            }
            ColumnData::Constant { value, .. } => self.append_scalar(value),
            _ => self.append_scalar(&col.slice_row_typed_scalar(phys)),
        }
    }

    fn append_scalar(&mut self, val: &ScalarValue) -> Result<(), WriteError> {
        if val.is_null_or_absent() || self.spec.kind == ColKind::Null {
            self.push_null();
            return Ok(());
        }
        match val {
            ScalarValue::Bool(b) => {
                self.push_raw_bool(*b);
                Ok(())
            }
            ScalarValue::Int32(x) => {
                self.push_raw_fixed4(x.to_le_bytes());
                Ok(())
            }
            ScalarValue::Int64(x) => {
                self.push_raw_fixed8(x.to_le_bytes());
                Ok(())
            }
            ScalarValue::UInt64(x) => {
                self.push_raw_fixed8(x.to_le_bytes());
                Ok(())
            }
            ScalarValue::Int128(x) => {
                self.push_raw_fixed16(x.to_be_bytes());
                Ok(())
            }
            ScalarValue::Decimal128 { value, .. } => {
                match self.spec.kind {
                    ColKind::Decimal32 { .. } => {
                        self.push_raw_fixed4((*value as i32).to_le_bytes())
                    }
                    ColKind::Decimal64 { .. } => {
                        self.push_raw_fixed8((*value as i64).to_le_bytes())
                    }
                    _ => self.push_raw_fixed16(value.to_be_bytes()),
                }
                Ok(())
            }
            ScalarValue::Date32(d) => {
                self.push_raw_fixed4(d.to_le_bytes());
                Ok(())
            }
            ScalarValue::Timestamp64 { ticks, unit, .. } => {
                let t = if *unit == TimeUnit::Second {
                    ticks.saturating_mul(1_000)
                } else {
                    *ticks
                };
                self.push_raw_fixed8(t.to_le_bytes());
                Ok(())
            }
            ScalarValue::Float64(f) => {
                match self.spec.kind {
                    ColKind::Float32 => self.push_raw_fixed4((*f as f32).to_le_bytes()),
                    _ => self.push_raw_fixed8(f.to_le_bytes()),
                }
                Ok(())
            }
            ScalarValue::Utf8(s) => self.push_raw_bytes(s.as_bytes()),
            ScalarValue::Binary(b) | ScalarValue::Variant(b) => self.push_raw_bytes(b),
            _ => {
                self.push_null();
                Ok(())
            }
        }
    }
}

// ============================================================================
// Dictionary Builder for RLE_DICTIONARY Encoding
// ============================================================================

struct BuiltDict {
    plain_dict_bytes: Vec<u8>,
    num_entries: usize,
    indices: Vec<u32>,
}

fn try_build_dictionary(buf: &ColBuffer, kind: ColKind) -> Option<BuiltDict> {
    let total = buf.non_null_len();
    if total == 0 || !kind.supports_dict() {
        return None;
    }
    let init_cap = (total.min(4096) * 2).next_power_of_two().max(64);
    let mut slots: Vec<u32> = vec![u32::MAX; init_cap];
    let mut unique_src_idx: Vec<usize> = Vec::with_capacity(total.min(1024));
    let mut indices: Vec<u32> = Vec::with_capacity(total);
    let mut dict_bytes: usize = 0;

    for i in 0..total {
        let raw = buf.value_bytes(i);
        let h = hash_bytes(raw, DICT_HASH_SEED);
        let mask = slots.len() - 1;
        let mut pos = (h as usize) & mask;
        let found = loop {
            let entry = slots[pos];
            if entry == u32::MAX {
                break None;
            }
            if buf.value_bytes(unique_src_idx[entry as usize]) == raw {
                break Some(entry);
            }
            pos = (pos + 1) & mask;
        };
        if let Some(code) = found {
            indices.push(code);
        } else {
            let code = unique_src_idx.len() as u32;
            let entry_wire_bytes = match kind.physical() {
                PhysicalType::ByteArray => 4 + raw.len(),
                _ => raw.len(),
            };
            dict_bytes += entry_wire_bytes;
            if unique_src_idx.len() >= MAX_DICT_ENTRIES || dict_bytes > MAX_DICT_BYTES {
                return None;
            }
            unique_src_idx.push(i);
            slots[pos] = code;
            indices.push(code);

            // Fall back early if cardinality is too high to benefit from dictionary encoding.
            if i >= 1024 && unique_src_idx.len() * 4 > (i + 1) * 3 {
                return None;
            }
            if unique_src_idx.len() * 2 >= slots.len() {
                let new_cap = slots.len() * 2;
                slots.clear();
                slots.resize(new_cap, u32::MAX);
                let new_mask = new_cap - 1;
                for (c, &src_i) in unique_src_idx.iter().enumerate() {
                    let rh = hash_bytes(buf.value_bytes(src_i), DICT_HASH_SEED);
                    let mut p = (rh as usize) & new_mask;
                    while slots[p] != u32::MAX {
                        p = (p + 1) & new_mask;
                    }
                    slots[p] = c as u32;
                }
            }
        }
    }

    let mut plain_dict_bytes = Vec::with_capacity(dict_bytes);
    let is_byte_array = kind.physical() == PhysicalType::ByteArray;
    for &src_i in &unique_src_idx {
        let raw = buf.value_bytes(src_i);
        if is_byte_array {
            plain_dict_bytes.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        }
        plain_dict_bytes.extend_from_slice(raw);
    }
    Some(BuiltDict {
        plain_dict_bytes,
        num_entries: unique_src_idx.len(),
        indices,
    })
}

fn encode_plain_values(
    buf: &ColBuffer,
    kind: ColKind,
    start: usize,
    count: usize,
    out: &mut Vec<u8>,
) {
    if count == 0 {
        return;
    }
    match buf {
        ColBuffer::Bool(v) => {
            let mut byte = 0u8;
            for (k, &b) in v[start..start + count].iter().enumerate() {
                if b != 0 {
                    byte |= 1u8 << (k & 7);
                }
                if (k & 7) == 7 {
                    out.push(byte);
                    byte = 0;
                }
            }
            if (count & 7) != 0 {
                out.push(byte);
            }
        }
        ColBuffer::Fixed4(v) => {
            for b in &v[start..start + count] {
                out.extend_from_slice(b);
            }
        }
        ColBuffer::Fixed8(v) => {
            for b in &v[start..start + count] {
                out.extend_from_slice(b);
            }
        }
        ColBuffer::Fixed16(v) => {
            for b in &v[start..start + count] {
                out.extend_from_slice(b);
            }
        }
        ColBuffer::VarBytes { data, offsets } => {
            debug_assert_eq!(kind.physical(), PhysicalType::ByteArray);
            for i in start..start + count {
                let s = &data[offsets[i] as usize..offsets[i + 1] as usize];
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s);
            }
        }
        ColBuffer::AllNull => {}
    }
}

// ============================================================================
// Metadata Records Held Across Row Groups (O(row_groups * pages) tiny metadata)
// ============================================================================

#[derive(Debug, Clone)]
struct PageIndexEntry {
    offset: i64,
    total_page_size: i32,
    first_row_index: i64,
    is_null_page: bool,
    min_value: Vec<u8>,
    max_value: Vec<u8>,
    null_count: i64,
}

#[derive(Debug, Clone)]
struct ColumnChunkRecord {
    col_idx: usize,
    codec: CompressionCodec,
    encodings: Vec<Encoding>,
    num_values: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    data_page_offset: i64,
    dictionary_page_offset: Option<i64>,
    stats: StatTracker,
    pages: Vec<PageIndexEntry>,
    has_valid_page_stats: bool,
    offset_index_offset: Option<i64>,
    offset_index_length: Option<i32>,
    column_index_offset: Option<i64>,
    column_index_length: Option<i32>,
}

#[derive(Debug, Clone)]
struct RowGroupRecord {
    columns: Vec<ColumnChunkRecord>,
    total_byte_size: i64,
    total_compressed_size: i64,
    num_rows: i64,
    file_offset: i64,
    ordinal: i16,
}

fn encode_page_header_data(
    uncomp_size: i32,
    comp_size: i32,
    num_values: i32,
    encoding: Encoding,
) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    w.write_i32_field(&mut last, 1, PageType::DataPage as i32);
    w.write_i32_field(&mut last, 2, uncomp_size);
    w.write_i32_field(&mut last, 3, comp_size);
    w.write_struct_field(&mut last, 5, |sw| {
        let mut sl = 0i16;
        sw.write_i32_field(&mut sl, 1, num_values);
        sw.write_i32_field(&mut sl, 2, encoding as i32);
        sw.write_i32_field(&mut sl, 3, Encoding::Rle as i32);
        sw.write_i32_field(&mut sl, 4, Encoding::Rle as i32);
    });
    w.finish_struct();
    w.buf
}

fn encode_page_header_dict(uncomp_size: i32, comp_size: i32, num_values: i32) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    w.write_i32_field(&mut last, 1, PageType::DictionaryPage as i32);
    w.write_i32_field(&mut last, 2, uncomp_size);
    w.write_i32_field(&mut last, 3, comp_size);
    w.write_struct_field(&mut last, 7, |sw| {
        let mut sl = 0i16;
        sw.write_i32_field(&mut sl, 1, num_values);
        sw.write_i32_field(&mut sl, 2, Encoding::Plain as i32);
    });
    w.finish_struct();
    w.buf
}

fn compute_boundary_order(kind: ColKind, pages: &[PageIndexEntry]) -> i32 {
    let mut prev: Option<(&[u8], &[u8])> = None;
    let (mut asc, mut desc) = (true, true);
    let mut non_null_pages = 0usize;
    for p in pages {
        if p.is_null_page {
            continue;
        }
        non_null_pages += 1;
        if let Some((plo, phi)) = prev {
            if kind.cmp_stat_bytes(plo, &p.min_value) == Ordering::Greater
                || kind.cmp_stat_bytes(phi, &p.max_value) == Ordering::Greater
            {
                asc = false;
            }
            if kind.cmp_stat_bytes(plo, &p.min_value) == Ordering::Less
                || kind.cmp_stat_bytes(phi, &p.max_value) == Ordering::Less
            {
                desc = false;
            }
        }
        prev = Some((&p.min_value, &p.max_value));
    }
    if non_null_pages <= 1 {
        0 // UNORDERED
    } else if asc {
        1 // ASCENDING
    } else if desc {
        2 // DESCENDING
    } else {
        0 // UNORDERED
    }
}

fn encode_column_index(kind: ColKind, pages: &[PageIndexEntry]) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    w.write_list_field_header(&mut last, 1, CT_BOOL_TRUE, pages.len());
    for p in pages {
        w.write_u8(u8::from(p.is_null_page));
    }
    w.write_list_field_header(&mut last, 2, CT_BINARY, pages.len());
    for p in pages {
        w.write_binary_raw(&p.min_value);
    }
    w.write_list_field_header(&mut last, 3, CT_BINARY, pages.len());
    for p in pages {
        w.write_binary_raw(&p.max_value);
    }
    w.write_i32_field(&mut last, 4, compute_boundary_order(kind, pages));
    w.write_list_field_header(&mut last, 5, CT_I64, pages.len());
    for p in pages {
        w.write_zigzag_i64(p.null_count);
    }
    w.finish_struct();
    w.buf
}

fn encode_offset_index(pages: &[PageIndexEntry]) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    w.write_list_field_header(&mut last, 1, CT_STRUCT, pages.len());
    for p in pages {
        let mut sl = 0i16;
        w.write_i64_field(&mut sl, 1, p.offset);
        w.write_i32_field(&mut sl, 2, p.total_page_size);
        w.write_i64_field(&mut sl, 3, p.first_row_index);
        w.finish_struct();
    }
    w.finish_struct();
    w.buf
}

fn write_schema_element(w: &mut CompactWriter, spec: &ColSpec) {
    let mut last = 0i16;
    w.write_i32_field(&mut last, 1, spec.kind.physical() as i32);
    if let Some(tl) = spec.kind.type_length() {
        w.write_i32_field(&mut last, 2, tl);
    }
    w.write_i32_field(&mut last, 3, RepetitionType::Optional as i32);
    w.write_binary_field(&mut last, 4, spec.name.as_bytes());
    // Legacy ConvertedType (field 6) + scale (7) + precision (8) for maximum reader compatibility.
    match spec.kind {
        ColKind::Utf8 => w.write_i32_field(&mut last, 6, 0),
        ColKind::Decimal32 { precision, scale }
        | ColKind::Decimal64 { precision, scale }
        | ColKind::Decimal128 { precision, scale } => {
            w.write_i32_field(&mut last, 6, 5);
            w.write_i32_field(&mut last, 7, i32::from(scale));
            w.write_i32_field(&mut last, 8, i32::from(precision));
        }
        ColKind::Date32 => w.write_i32_field(&mut last, 6, 6),
        ColKind::Timestamp64 { unit, tz_id } if tz_id != 0 => match unit {
            TimeUnit::Second | TimeUnit::Millisecond => w.write_i32_field(&mut last, 6, 9),
            TimeUnit::Microsecond => w.write_i32_field(&mut last, 6, 10),
            TimeUnit::Nanosecond => {}
        },
        ColKind::UInt64 => w.write_i32_field(&mut last, 6, 14),
        _ => {}
    }
    // Modern LogicalType union (field 10).
    match spec.kind {
        ColKind::Utf8 => w.write_struct_field(&mut last, 10, |lw| {
            let mut ll = 0i16;
            lw.write_struct_field(&mut ll, 1, |_| {});
        }),
        ColKind::Decimal32 { precision, scale }
        | ColKind::Decimal64 { precision, scale }
        | ColKind::Decimal128 { precision, scale } => {
            w.write_struct_field(&mut last, 10, |lw| {
                let mut ll = 0i16;
                lw.write_struct_field(&mut ll, 5, |dw| {
                    let mut dl = 0i16;
                    dw.write_i32_field(&mut dl, 1, i32::from(scale));
                    dw.write_i32_field(&mut dl, 2, i32::from(precision));
                });
            });
        }
        ColKind::Date32 => w.write_struct_field(&mut last, 10, |lw| {
            let mut ll = 0i16;
            lw.write_struct_field(&mut ll, 6, |_| {});
        }),
        ColKind::Timestamp64 { unit, tz_id } => {
            let unit_fid = match unit {
                TimeUnit::Second | TimeUnit::Millisecond => 1i16,
                TimeUnit::Microsecond => 2i16,
                TimeUnit::Nanosecond => 3i16,
            };
            w.write_struct_field(&mut last, 10, |lw| {
                let mut ll = 0i16;
                lw.write_struct_field(&mut ll, 8, |tw| {
                    let mut tl = 0i16;
                    tw.write_bool_field(&mut tl, 1, tz_id != 0);
                    tw.write_struct_field(&mut tl, 2, |uw| {
                        let mut ul = 0i16;
                        uw.write_struct_field(&mut ul, unit_fid, |_| {});
                    });
                });
            });
        }
        ColKind::UInt64 => w.write_struct_field(&mut last, 10, |lw| {
            let mut ll = 0i16;
            lw.write_struct_field(&mut ll, 10, |iw| {
                let mut il = 0i16;
                iw.write_byte_field(&mut il, 1, 64);
                iw.write_bool_field(&mut il, 2, false);
            });
        }),
        ColKind::Null => w.write_struct_field(&mut last, 10, |lw| {
            let mut ll = 0i16;
            lw.write_struct_field(&mut ll, 11, |_| {});
        }),
        _ => {}
    }
    w.finish_struct();
}

fn encode_file_metadata(
    specs: &[ColSpec],
    total_rows: i64,
    row_groups: &[RowGroupRecord],
) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    // 1: version = 2
    w.write_i32_field(&mut last, 1, 2);
    // 2: schema (root message + leaf columns)
    w.write_list_field_header(&mut last, 2, CT_STRUCT, 1 + specs.len());
    {
        let mut rl = 0i16;
        w.write_binary_field(&mut rl, 4, b"schema");
        w.write_i32_field(&mut rl, 5, specs.len() as i32);
        w.finish_struct();
    }
    for spec in specs {
        write_schema_element(&mut w, spec);
    }
    // 3: num_rows
    w.write_i64_field(&mut last, 3, total_rows);
    // 4: row_groups
    w.write_list_field_header(&mut last, 4, CT_STRUCT, row_groups.len());
    for rg in row_groups {
        let mut rgl = 0i16;
        w.write_list_field_header(&mut rgl, 1, CT_STRUCT, rg.columns.len());
        for cc in &rg.columns {
            let spec = &specs[cc.col_idx];
            let mut ccl = 0i16;
            let file_off = cc.dictionary_page_offset.unwrap_or(cc.data_page_offset);
            w.write_i64_field(&mut ccl, 2, file_off);
            w.write_struct_field(&mut ccl, 3, |mw| {
                let mut ml = 0i16;
                mw.write_i32_field(&mut ml, 1, spec.kind.physical() as i32);
                mw.write_list_field_header(&mut ml, 2, CT_I32, cc.encodings.len());
                for &enc in &cc.encodings {
                    mw.write_zigzag_i32(enc as i32);
                }
                mw.write_list_field_header(&mut ml, 3, CT_BINARY, 1);
                mw.write_binary_raw(spec.name.as_bytes());
                mw.write_i32_field(&mut ml, 4, cc.codec as i32);
                mw.write_i64_field(&mut ml, 5, cc.num_values);
                mw.write_i64_field(&mut ml, 6, cc.total_uncompressed_size);
                mw.write_i64_field(&mut ml, 7, cc.total_compressed_size);
                mw.write_i64_field(&mut ml, 9, cc.data_page_offset);
                if let Some(doff) = cc.dictionary_page_offset {
                    mw.write_i64_field(&mut ml, 11, doff);
                }
                mw.write_struct_field(&mut ml, 12, |sw| {
                    let mut sl = 0i16;
                    sw.write_i64_field(&mut sl, 3, cc.stats.null_count);
                    if let (Some(lo), Some(hi)) = (&cc.stats.min, &cc.stats.max) {
                        sw.write_binary_field(&mut sl, 5, hi);
                        sw.write_binary_field(&mut sl, 6, lo);
                    }
                });
            });
            if let (Some(off), Some(len)) = (cc.offset_index_offset, cc.offset_index_length) {
                w.write_i64_field(&mut ccl, 4, off);
                w.write_i32_field(&mut ccl, 5, len);
            }
            if let (Some(off), Some(len)) = (cc.column_index_offset, cc.column_index_length) {
                w.write_i64_field(&mut ccl, 6, off);
                w.write_i32_field(&mut ccl, 7, len);
            }
            w.finish_struct();
        }
        w.write_i64_field(&mut rgl, 2, rg.total_byte_size);
        w.write_i64_field(&mut rgl, 3, rg.num_rows);
        w.write_i64_field(&mut rgl, 5, rg.file_offset);
        w.write_i64_field(&mut rgl, 6, rg.total_compressed_size);
        w.write_i16_field(&mut rgl, 7, rg.ordinal);
        w.finish_struct();
    }
    // 6: created_by
    w.write_binary_field(&mut last, 6, b"stury-rs");
    w.finish_struct();
    w.buf
}

// ============================================================================
// Streaming Apache Parquet FormatBatchWriter
// ============================================================================

/// Streaming Apache Parquet [`FormatBatchWriter`] flushing row groups in bounded `O(row_group)`
/// RAM directly to [`ByteWrite`].
#[derive(Debug, Clone)]
pub struct ParquetBatchWriter {
    opts: ParquetWriteOptions,
    col_names: Vec<String>,
    cols: Vec<ColAccumulator>,
    row_groups: Vec<RowGroupRecord>,
    rg_rows: usize,
    total_rows: i64,
    bytes_written: u64,
    header_written: bool,
    finished: bool,
    scratch: Vec<u8>,
    page_buf: Vec<u8>,
    comp_buf: Vec<u8>,
}

impl ParquetBatchWriter {
    /// Creates a new [`ParquetBatchWriter`] from shared [`WriteOptions`].
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Self::with_options(ParquetWriteOptions {
            max_row_group_bytes: opts.max_row_group_bytes.max(1024),
            ..ParquetWriteOptions::default()
        })
    }

    /// Creates a new [`ParquetBatchWriter`] with explicit [`ParquetWriteOptions`].
    pub fn with_options(opts: ParquetWriteOptions) -> Result<Self, WriteError> {
        if opts.row_group_rows == 0 || opts.page_rows == 0 {
            return Err(WriteError::BadOption(
                "Parquet row_group_rows and page_rows must be >= 1",
            ));
        }
        if !matches!(
            opts.compression,
            CompressionCodec::Uncompressed
                | CompressionCodec::Snappy
                | CompressionCodec::Gzip
                | CompressionCodec::Zstd
        ) {
            return Err(WriteError::BadOption(
                "Parquet writer supports only Uncompressed, Snappy, Gzip, or Zstd",
            ));
        }
        Ok(Self {
            opts,
            col_names: Vec::new(),
            cols: Vec::new(),
            row_groups: Vec::new(),
            rg_rows: 0,
            total_rows: 0,
            bytes_written: 0,
            header_written: false,
            finished: false,
            scratch: Vec::new(),
            page_buf: Vec::new(),
            comp_buf: Vec::new(),
        })
    }

    fn write_raw(&mut self, out: &mut dyn ByteWrite, bytes: &[u8]) -> Result<(), WriteError> {
        if !bytes.is_empty() {
            out.write_all(bytes)?;
            self.bytes_written += bytes.len() as u64;
        }
        Ok(())
    }

    fn ensure_header(&mut self, out: &mut dyn ByteWrite) -> Result<(), WriteError> {
        if !self.header_written {
            self.write_raw(out, b"PAR1")?;
            self.header_written = true;
        }
        Ok(())
    }

    fn init_columns_from_types(&mut self, schema: &[LogicalType]) -> Result<(), WriteError> {
        if !self.cols.is_empty() {
            return Ok(());
        }
        for (i, lt) in schema.iter().enumerate() {
            let name = self
                .col_names
                .get(i)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| alloc::format!("col_{i}"));
            let as_f32 = self.opts.float32_columns.contains(&i);
            let kind = ColKind::from_logical(lt, as_f32)?;
            self.cols.push(ColAccumulator::new(ColSpec { name, kind }));
        }
        Ok(())
    }

    fn flush_row_group(&mut self, out: &mut dyn ByteWrite) -> Result<(), WriteError> {
        if self.rg_rows == 0 {
            return Ok(());
        }
        self.ensure_header(out)?;
        let rg_file_offset = self.bytes_written as i64;
        let rg_rows = self.rg_rows;
        let codec = self.opts.compression;
        let page_rows = self.opts.page_rows;
        let use_dict_opt = self.opts.dictionary_encoding;

        let mut col_records = Vec::with_capacity(self.cols.len());
        let mut rg_uncomp = 0i64;
        let mut rg_comp = 0i64;

        for ci in 0..self.cols.len() {
            let kind = self.cols[ci].spec.kind;
            let dict = if use_dict_opt {
                try_build_dictionary(&self.cols[ci].values, kind)
            } else {
                None
            };

            let mut dict_offset = None;
            let mut col_uncomp = 0i64;
            let mut col_comp = 0i64;

            if let Some(d) = &dict {
                dict_offset = Some(self.bytes_written as i64);
                compress_page(codec, &d.plain_dict_bytes, &mut self.comp_buf)?;
                let hdr = encode_page_header_dict(
                    d.plain_dict_bytes.len() as i32,
                    self.comp_buf.len() as i32,
                    d.num_entries as i32,
                );
                col_uncomp += (hdr.len() + d.plain_dict_bytes.len()) as i64;
                col_comp += (hdr.len() + self.comp_buf.len()) as i64;
                let comp_bytes = core::mem::take(&mut self.comp_buf);
                self.write_raw(out, &hdr)?;
                self.write_raw(out, &comp_bytes)?;
                self.comp_buf = comp_bytes;
            }

            let data_page_offset = self.bytes_written as i64;
            let mut col_stats = StatTracker::default();
            let mut page_entries = Vec::new();
            let mut has_valid_page_stats = true;
            let mut non_null_cursor = 0usize;
            let mut row_start = 0usize;

            let dict_bw = dict.as_ref().map_or(0u8, |d| {
                let max_id = d.num_entries.saturating_sub(1) as u32;
                (32 - max_id.leading_zeros()).max(1) as u8
            });

            while row_start < rg_rows {
                let row_end = (row_start + page_rows).min(rg_rows);
                let n_rows = row_end - row_start;
                let page_defs = &self.cols[ci].def_levels[row_start..row_end];
                let mut page_stats = StatTracker::default();
                let mut n_valid = 0usize;
                for &d in page_defs {
                    if d != 0 {
                        let raw = self.cols[ci].values.value_bytes(non_null_cursor + n_valid);
                        page_stats.observe(kind, raw);
                        n_valid += 1;
                    } else {
                        page_stats.null_count += 1;
                    }
                }
                col_stats.merge_from(kind, &page_stats);
                if page_stats.had_only_nan {
                    has_valid_page_stats = false;
                }

                // Assemble DataPage v1 uncompressed payload: [u32 LE def_len][RLE def levels][values]
                self.page_buf.clear();
                let def_len_pos = self.page_buf.len();
                self.page_buf.extend_from_slice(&0u32.to_le_bytes());
                let def_start = self.page_buf.len();
                encode_rle_hybrid(page_defs, 1, &mut self.page_buf);
                let def_len = (self.page_buf.len() - def_start) as u32;
                self.page_buf[def_len_pos..def_len_pos + 4].copy_from_slice(&def_len.to_le_bytes());

                let encoding = if let Some(d) = &dict {
                    if n_valid > 0 {
                        self.page_buf.push(dict_bw);
                        encode_rle_hybrid(
                            &d.indices[non_null_cursor..non_null_cursor + n_valid],
                            dict_bw,
                            &mut self.page_buf,
                        );
                    }
                    Encoding::RleDictionary
                } else {
                    encode_plain_values(
                        &self.cols[ci].values,
                        kind,
                        non_null_cursor,
                        n_valid,
                        &mut self.page_buf,
                    );
                    Encoding::Plain
                };

                compress_page(codec, &self.page_buf, &mut self.comp_buf)?;
                let hdr = encode_page_header_data(
                    self.page_buf.len() as i32,
                    self.comp_buf.len() as i32,
                    n_rows as i32,
                    encoding,
                );
                let page_off = self.bytes_written as i64;
                let total_page_comp = (hdr.len() + self.comp_buf.len()) as i32;
                col_uncomp += (hdr.len() + self.page_buf.len()) as i64;
                col_comp += i64::from(total_page_comp);

                let comp_bytes = core::mem::take(&mut self.comp_buf);
                self.write_raw(out, &hdr)?;
                self.write_raw(out, &comp_bytes)?;
                self.comp_buf = comp_bytes;

                let is_null_page = n_valid == 0;
                page_entries.push(PageIndexEntry {
                    offset: page_off,
                    total_page_size: total_page_comp,
                    first_row_index: row_start as i64,
                    is_null_page,
                    min_value: page_stats.min.unwrap_or_default(),
                    max_value: page_stats.max.unwrap_or_default(),
                    null_count: page_stats.null_count,
                });

                non_null_cursor += n_valid;
                row_start = row_end;
            }

            let encodings = if dict.is_some() {
                vec![Encoding::Rle, Encoding::Plain, Encoding::RleDictionary]
            } else {
                vec![Encoding::Rle, Encoding::Plain]
            };

            rg_uncomp += col_uncomp;
            rg_comp += col_comp;
            col_records.push(ColumnChunkRecord {
                col_idx: ci,
                codec,
                encodings,
                num_values: rg_rows as i64,
                total_uncompressed_size: col_uncomp,
                total_compressed_size: col_comp,
                data_page_offset,
                dictionary_page_offset: dict_offset,
                stats: col_stats,
                pages: page_entries,
                has_valid_page_stats,
                offset_index_offset: None,
                offset_index_length: None,
                column_index_offset: None,
                column_index_length: None,
            });
            // Free column buffers immediately so RAM stays strictly O(row_group).
            self.cols[ci].clear();
        }

        let ordinal = self.row_groups.len() as i16;
        self.row_groups.push(RowGroupRecord {
            columns: col_records,
            total_byte_size: rg_uncomp,
            total_compressed_size: rg_comp,
            num_rows: rg_rows as i64,
            file_offset: rg_file_offset,
            ordinal,
        });
        self.total_rows += rg_rows as i64;
        self.rg_rows = 0;
        Ok(())
    }
}

impl FormatBatchWriter for ParquetBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Parquet
    }

    fn begin(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        self.col_names = column_names.iter().map(|&s| String::from(s)).collect();
        if !schema.is_empty() {
            self.init_columns_from_types(schema)?;
        }
        self.ensure_header(out)
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if self.finished {
            return Err(WriteError::BadOption(
                "cannot write to finished ParquetBatchWriter",
            ));
        }
        self.ensure_header(out)?;
        if self.cols.is_empty() && !batch.columns.is_empty() {
            let inferred: Vec<LogicalType> = batch
                .columns
                .iter()
                .map(|c| c.logical_type.clone())
                .collect();
            self.init_columns_from_types(&inferred)?;
        }
        if batch.columns.len() != self.cols.len() {
            return Err(WriteError::BadOption(
                "batch column count does not match Parquet schema",
            ));
        }
        if batch.is_empty() {
            return Ok(());
        }

        let sel = batch.sel.as_deref();
        let mut scratch = core::mem::take(&mut self.scratch);
        for row in 0..batch.len() {
            let phys = sel.map_or(row, |s| s[row] as usize);
            for (ci, col) in batch.columns.iter().enumerate() {
                self.cols[ci].append_column_row(col, phys, &mut scratch)?;
            }
            self.rg_rows += 1;
            let approx: usize = self.cols.iter().map(ColAccumulator::approx_bytes).sum();
            if self.rg_rows >= self.opts.row_group_rows || approx >= self.opts.max_row_group_bytes {
                self.scratch = scratch;
                self.flush_row_group(out)?;
                scratch = core::mem::take(&mut self.scratch);
            }
        }
        self.scratch = scratch;
        Ok(())
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        if self.finished {
            return Ok(WriteReport {
                bytes_written: self.bytes_written,
                dropped_facts: FactMask::NONE,
            });
        }
        self.ensure_header(out)?;
        self.flush_row_group(out)?;

        // Write Page Indexes (ColumnIndex + OffsetIndex) contiguously before the FileMetaData footer.
        if self.opts.write_page_index {
            let specs: Vec<ColKind> = self.cols.iter().map(|c| c.spec.kind).collect();
            for rg_i in 0..self.row_groups.len() {
                for cc_i in 0..self.row_groups[rg_i].columns.len() {
                    let (ci_bytes, oi_bytes) = {
                        let cc = &self.row_groups[rg_i].columns[cc_i];
                        if cc.pages.is_empty() {
                            continue;
                        }
                        let ci = cc
                            .has_valid_page_stats
                            .then(|| encode_column_index(specs[cc.col_idx], &cc.pages));
                        let oi = encode_offset_index(&cc.pages);
                        (ci, oi)
                    };
                    if let Some(ci) = ci_bytes {
                        let off = self.bytes_written as i64;
                        let len = ci.len() as i32;
                        self.write_raw(out, &ci)?;
                        let cc = &mut self.row_groups[rg_i].columns[cc_i];
                        cc.column_index_offset = Some(off);
                        cc.column_index_length = Some(len);
                    }
                    let off = self.bytes_written as i64;
                    let len = oi_bytes.len() as i32;
                    self.write_raw(out, &oi_bytes)?;
                    let cc = &mut self.row_groups[rg_i].columns[cc_i];
                    cc.offset_index_offset = Some(off);
                    cc.offset_index_length = Some(len);
                }
            }
        }

        let specs: Vec<ColSpec> = self.cols.iter().map(|c| c.spec.clone()).collect();
        let footer = encode_file_metadata(&specs, self.total_rows, &self.row_groups);
        let footer_len = u32::try_from(footer.len())
            .map_err(|_| WriteError::UnsupportedValue("Parquet footer exceeds 4 GiB"))?;
        self.write_raw(out, &footer)?;
        self.write_raw(out, &footer_len.to_le_bytes())?;
        self.write_raw(out, b"PAR1")?;
        out.flush()?;
        self.finished = true;

        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
