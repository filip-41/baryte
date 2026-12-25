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

#[inline]
fn to_i32(v: usize, msg: &'static str) -> Result<i32, WriteError> {
    i32::try_from(v).map_err(|_| WriteError::UnsupportedValue(msg))
}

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

// Minimal Thrift Compact Protocol (TCompactProtocol) encoder.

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
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    fn write_uleb128(&mut self, v: u64) {
        write_uleb128_vec(v, &mut self.buf);
    }

    fn write_zigzag(&mut self, v: i64) {
        self.write_uleb128(((v << 1) ^ (v >> 63)) as u64);
    }

    fn field_header(&mut self, last_id: &mut i16, fid: i16, ct: u8) {
        let delta = fid - *last_id;
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | ct);
        } else {
            self.buf.push(ct);
            self.write_zigzag(i64::from(fid));
        }
        *last_id = fid;
    }

    fn write_int_field(&mut self, last_id: &mut i16, fid: i16, ct: u8, v: i64) {
        self.field_header(last_id, fid, ct);
        self.write_zigzag(v);
    }

    fn write_bool_field(&mut self, last_id: &mut i16, fid: i16, v: bool) {
        self.field_header(last_id, fid, if v { CT_BOOL_TRUE } else { CT_BOOL_FALSE });
    }

    fn write_byte_field(&mut self, last_id: &mut i16, fid: i16, v: i8) {
        self.field_header(last_id, fid, CT_BYTE);
        self.buf.push(v as u8);
    }

    fn write_i32_field(&mut self, last_id: &mut i16, fid: i16, v: i32) {
        self.write_int_field(last_id, fid, CT_I32, i64::from(v));
    }

    fn write_i64_field(&mut self, last_id: &mut i16, fid: i16, v: i64) {
        self.write_int_field(last_id, fid, CT_I64, v);
    }

    fn write_binary_raw(&mut self, b: &[u8]) {
        self.write_uleb128(b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    fn write_binary_field(&mut self, last_id: &mut i16, fid: i16, b: &[u8]) {
        self.field_header(last_id, fid, CT_BINARY);
        self.write_binary_raw(b);
    }

    fn write_list_field_header(&mut self, last_id: &mut i16, fid: i16, elem_ct: u8, len: usize) {
        self.field_header(last_id, fid, CT_LIST);
        if len < 15 {
            self.buf.push(((len as u8) << 4) | elem_ct);
        } else {
            self.buf.push(0xF0 | elem_ct);
            self.write_uleb128(len as u64);
        }
    }

    fn write_struct_field(&mut self, last_id: &mut i16, fid: i16, f: impl FnOnce(&mut Self)) {
        self.field_header(last_id, fid, CT_STRUCT);
        f(self);
        self.buf.push(0);
    }

    fn write_union_struct(
        &mut self,
        last_id: &mut i16,
        fid: i16,
        inner_fid: i16,
        f: impl FnOnce(&mut Self),
    ) {
        self.write_struct_field(last_id, fid, |lw| {
            let mut ll = 0i16;
            lw.write_struct_field(&mut ll, inner_fid, f);
        });
    }

    fn finish_struct(&mut self) {
        self.buf.push(0);
    }
}

// Hybrid RLE / Bit-Packed encoder (definition levels + dictionary indices).

fn write_uleb128_vec(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        out.push(if v != 0 { b | 0x80 } else { b });
        if v == 0 {
            break;
        }
    }
}

/// Encodes `values` (`0 <= v < (1 << bit_width)`, `1 <= bit_width <= 32`) using Parquet Hybrid
/// RLE / Bit-Packed encoding into `out`.
fn encode_rle_hybrid(values: &[u32], bit_width: u8, out: &mut Vec<u8>) {
    debug_assert!((1..=32).contains(&bit_width));
    let (bw, byte_w, n) = (
        usize::from(bit_width),
        usize::from(bit_width).div_ceil(8),
        values.len(),
    );
    let (mut i, mut bp_buf) = (0usize, Vec::<u32>::new());

    let flush_bp = |bp: &mut Vec<u32>, dst: &mut Vec<u8>, pad_final: bool| {
        if bp.is_empty() {
            return;
        }
        let rem = bp.len() % 8;
        if rem != 0 {
            debug_assert!(pad_final, "mid-stream bit-packed flush must be 8-aligned");
            bp.resize(bp.len() + (8 - rem), 0);
        }
        // Max groups per bit-packed run header is `(1 << 30) - 1`; split cleanly in chunks of 64 groups.
        for chunk in bp.chunks(64 * 8) {
            write_uleb128_vec((((chunk.len() / 8) as u64) << 1) | 1, dst);
            let mut packed = [0u8; 32];
            for grp in chunk.chunks_exact(8) {
                packed[..bw].fill(0);
                for (lane, &val) in grp.iter().enumerate() {
                    let (mut bit_pos, mut left, mut v) = (lane * bw, bw, val);
                    while left > 0 {
                        let (byte_idx, bit_off) = (bit_pos >> 3, bit_pos & 7);
                        let take = (8 - bit_off).min(left);
                        let mask = (1u32 << take) - 1;
                        packed[byte_idx] |= ((v & mask) as u8) << bit_off;
                        v >>= take;
                        bit_pos += take;
                        left -= take;
                    }
                }
                dst.extend_from_slice(&packed[..bw]);
            }
        }
        bp.clear();
    };

    while i < n {
        let v = values[i];
        let mut run = 1usize;
        while i + run < n && values[i + run] == v {
            run += 1;
        }
        let need = (8 - (bp_buf.len() % 8)) % 8;
        if run >= 8 + need {
            if need > 0 {
                bp_buf.resize(bp_buf.len() + need, v);
            }
            flush_bp(&mut bp_buf, out, false);
            write_uleb128_vec(((run - need) as u64) << 1, out);
            out.extend_from_slice(&v.to_le_bytes()[..byte_w]);
        } else {
            bp_buf.extend_from_slice(&values[i..i + run]);
            if bp_buf.len() >= 64 * 8 {
                let tail = bp_buf.split_off((bp_buf.len() / 8) * 8);
                flush_bp(&mut bp_buf, out, false);
                bp_buf = tail;
            }
        }
        i += run;
    }
    flush_bp(&mut bp_buf, out, true);
}

// Pure no_std + alloc compression codecs (UNCOMPRESSED, SNAPPY, GZIP, ZSTD).

fn compress_snappy_raw(src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(src.len() + 32);
    write_uleb128_vec(src.len() as u64, out);
    if src.is_empty() {
        return;
    }

    fn emit_literal(lit: &[u8], out: &mut Vec<u8>) {
        let Some(n) = lit.len().checked_sub(1) else {
            return;
        };
        if n < 60 {
            out.push((n as u8) << 2);
        } else {
            let bytes = (n as u32).to_le_bytes();
            let k = if n < 256 {
                1
            } else if n < 65_536 {
                2
            } else if n < (1 << 24) {
                3
            } else {
                4
            };
            out.push((59 + k as u8) << 2);
            out.extend_from_slice(&bytes[..k]);
        }
        out.extend_from_slice(lit);
    }

    fn emit_copy(offset: usize, mut len: usize, out: &mut Vec<u8>) {
        let off16 = (offset as u16).to_le_bytes();
        while len > 0 {
            if len >= 68 {
                out.push((63u8 << 2) | 0x02);
                out.extend_from_slice(&off16);
                len -= 64;
            } else if len > 64 {
                out.push((59u8 << 2) | 0x02);
                out.extend_from_slice(&off16);
                len -= 60;
            } else if (4..=11).contains(&len) && offset < 2048 {
                out.push((((offset >> 8) as u8) << 5) | (((len - 4) as u8) << 2) | 0x01);
                out.push((offset & 0xFF) as u8);
                len = 0;
            } else {
                out.push((((len - 1) as u8) << 2) | 0x02);
                out.extend_from_slice(&off16);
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
        let (mut next_emit, mut ip) = (0usize, 1usize);
        while ip <= len - 4 {
            let hash = |p: usize| {
                (u32::from_le_bytes(block[p..p + 4].try_into().unwrap()).wrapping_mul(0x1e35_a7bd)
                    >> (32 - TABLE_BITS)) as usize
            };
            let h = hash(ip);
            let cand = usize::from(table[h]);
            table[h] = ip as u16;
            if cand < ip && ip - cand <= 65_535 && block[cand..cand + 4] == block[ip..ip + 4] {
                emit_literal(&block[next_emit..ip], out);
                let mut m = 4usize;
                while ip + m < len && block[cand + m] == block[ip + m] {
                    m += 1;
                }
                emit_copy(ip - cand, m, out);
                ip += m;
                next_emit = ip;
                if ip <= len - 4 {
                    table[hash(ip - 1)] = (ip - 1) as u16;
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
        let (mut tbl, mut i) = ([0u32; 256], 0usize);
        while i < 256 {
            let (mut c, mut j) = (i as u32, 0);
            while j < 8 {
                c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
                j += 1;
            }
            tbl[i] = c;
            i += 1;
        }
        tbl
    };
    !data.iter().fold(!0u32, |crc, &b| {
        TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8)
    })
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
        out.extend_from_slice(&[0x01, 0x00, 0x00]);
        return;
    }
    let mut pos = 0usize;
    while pos < src.len() {
        let end = (pos + MAX_RAW_BLK).min(src.len());
        let hdr = (((end - pos) as u32) << 3) | u32::from(end == src.len());
        out.extend_from_slice(&hdr.to_le_bytes()[..3]);
        out.extend_from_slice(&src[pos..end]);
        pos = end;
    }
}

fn compress_page(codec: CompressionCodec, src: &[u8], out: &mut Vec<u8>) -> Result<(), WriteError> {
    match codec {
        CompressionCodec::Uncompressed => {
            out.clear();
            out.extend_from_slice(src);
        }
        CompressionCodec::Snappy => compress_snappy_raw(src, out),
        #[cfg(feature = "io-gzip")]
        CompressionCodec::Gzip => compress_gzip_raw(src, out),
        #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
        CompressionCodec::Zstd => {
            *out = zstd::bulk::compress(src, 3)
                .map_err(|_| WriteError::UnsupportedValue("Zstd compression failed"))?;
        }
        #[cfg(all(
            feature = "io-zstd",
            not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))
        ))]
        CompressionCodec::Zstd => compress_zstd_raw_frame(src, out),
        _ => {
            return Err(WriteError::BadOption(
                "Parquet compression codec is unsupported or feature-disabled",
            ));
        }
    }
    Ok(())
}

// Column schema mapping, statistics, and page accumulator.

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
                let (p, s) = (*precision, *scale);
                if p == 0 || p > 38 || s < 0 || (s as u8) > p {
                    return Err(WriteError::UnsupportedValue(
                        "invalid Parquet Decimal scale/precision",
                    ));
                }
                Ok(if p <= 9 {
                    Self::Decimal32 {
                        precision: p,
                        scale: s,
                    }
                } else if p <= 18 {
                    Self::Decimal64 {
                        precision: p,
                        scale: s,
                    }
                } else {
                    Self::Decimal128 {
                        precision: p,
                        scale: s,
                    }
                })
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

    fn type_length(self) -> Option<i32> {
        matches!(self, Self::Decimal128 { .. }).then_some(16)
    }

    const fn supports_dict(self) -> bool {
        !matches!(self, Self::Bool | Self::Null)
    }

    fn cmp_stat_bytes(self, a: &[u8], b: &[u8]) -> Ordering {
        macro_rules! cmp_le {
            ($t:ty) => {
                <$t>::from_le_bytes(a.try_into().unwrap())
                    .cmp(&<$t>::from_le_bytes(b.try_into().unwrap()))
            };
        }
        match self {
            Self::Bool => a[0].cmp(&b[0]),
            Self::Int32 | Self::Date32 | Self::Decimal32 { .. } | Self::Null => cmp_le!(i32),
            Self::Int64 | Self::Timestamp64 { .. } | Self::Decimal64 { .. } => cmp_le!(i64),
            Self::UInt64 => cmp_le!(u64),
            Self::Float32 => f32::from_le_bytes(a.try_into().unwrap())
                .total_cmp(&f32::from_le_bytes(b.try_into().unwrap())),
            Self::Float64 => f64::from_le_bytes(a.try_into().unwrap())
                .total_cmp(&f64::from_le_bytes(b.try_into().unwrap())),
            Self::Decimal128 { .. } => i128::from_be_bytes(a.try_into().unwrap())
                .cmp(&i128::from_be_bytes(b.try_into().unwrap())),
            Self::Utf8 | Self::Binary | Self::Variant => a.cmp(b),
        }
    }
}

#[derive(Debug, Clone)]
struct ColSpec {
    name: String,
    kind: ColKind,
}

const MAX_STAT_BYTES: usize = 64;

fn stat_prefix_len(kind: ColKind, raw: &[u8]) -> usize {
    let mut end = raw.len().min(MAX_STAT_BYTES);
    if kind == ColKind::Utf8 && end < raw.len() {
        while end > 0 && (raw[end] & 0xC0) == 0x80 {
            end -= 1;
        }
    }
    end
}

fn truncate_max_stat(kind: ColKind, raw: &[u8]) -> Option<Vec<u8>> {
    let end = stat_prefix_len(kind, raw);
    if kind == ColKind::Utf8 {
        let mut cbuf = [0u8; 4];
        for (pos, ch) in core::str::from_utf8(&raw[..end]).ok()?.char_indices().rev() {
            let next = if ch as u32 == 0xD7FF {
                0xE000
            } else {
                ch as u32 + 1
            };
            let Some(nc) = char::from_u32(next) else {
                continue;
            };
            let enc = nc.encode_utf8(&mut cbuf).as_bytes();
            if pos + enc.len() <= MAX_STAT_BYTES {
                let mut out = Vec::with_capacity(pos + enc.len());
                out.extend_from_slice(&raw[..pos]);
                out.extend_from_slice(enc);
                return Some(out);
            }
        }
        return None;
    }
    let mut out = raw[..end].to_vec();
    let i = out.iter().rposition(|&b| b < 0xFF)?;
    out[i] += 1;
    out.truncate(i + 1);
    Some(out)
}

#[derive(Debug, Clone, Default)]
struct StatTracker {
    min: Option<Vec<u8>>,
    max: Option<Vec<u8>>,
    null_count: i64,
    bounds_invalid: bool,
    has_nan: bool,
}

impl StatTracker {
    fn observe(&mut self, kind: ColKind, raw: &[u8]) {
        match kind {
            ColKind::Float32 | ColKind::Float64 => {
                let (nan, zero, n, neg0, pos0) = if kind == ColKind::Float32 {
                    let f = f32::from_le_bytes(raw.try_into().unwrap());
                    let (mut a, mut b) = ([0u8; 8], [0u8; 8]);
                    a[..4].copy_from_slice(&(-0.0f32).to_le_bytes());
                    b[..4].copy_from_slice(&0.0f32.to_le_bytes());
                    (f.is_nan(), f == 0.0, 4, a, b)
                } else {
                    let f = f64::from_le_bytes(raw.try_into().unwrap());
                    (
                        f.is_nan(),
                        f == 0.0,
                        8,
                        (-0.0f64).to_le_bytes(),
                        0.0f64.to_le_bytes(),
                    )
                };
                if nan {
                    self.has_nan = true;
                    self.bounds_invalid |= self.min.is_none();
                    return;
                }
                self.bounds_invalid = false;
                let (lo, hi) = if zero {
                    (&neg0[..n], &pos0[..n])
                } else {
                    (raw, raw)
                };
                self.update_bounds(kind, lo, hi);
            }
            ColKind::Utf8 | ColKind::Binary | ColKind::Variant if raw.len() > MAX_STAT_BYTES => {
                if self.bounds_invalid {
                    return;
                }
                let lo = &raw[..stat_prefix_len(kind, raw)];
                match truncate_max_stat(kind, raw) {
                    Some(hi) => self.update_bounds(kind, lo, &hi),
                    None => (self.min, self.max, self.bounds_invalid) = (None, None, true),
                }
            }
            _ if self.bounds_invalid
                && matches!(kind, ColKind::Utf8 | ColKind::Binary | ColKind::Variant) => {}
            _ => self.update_bounds(kind, raw, raw),
        }
    }

    fn update_bounds(&mut self, kind: ColKind, lo: &[u8], hi: &[u8]) {
        if self
            .min
            .as_deref()
            .is_none_or(|c| kind.cmp_stat_bytes(lo, c) == Ordering::Less)
        {
            self.min = Some(lo.to_vec());
        }
        if self
            .max
            .as_deref()
            .is_none_or(|c| kind.cmp_stat_bytes(hi, c) == Ordering::Greater)
        {
            self.max = Some(hi.to_vec());
        }
    }

    fn merge_from(&mut self, kind: ColKind, other: &StatTracker) {
        self.null_count += other.null_count;
        self.has_nan |= other.has_nan;
        if matches!(kind, ColKind::Utf8 | ColKind::Binary | ColKind::Variant)
            && (self.bounds_invalid || other.bounds_invalid)
        {
            (self.min, self.max, self.bounds_invalid) = (None, None, true);
            return;
        }
        if let Some(lo) = &other.min {
            self.update_bounds(kind, lo, other.max.as_deref().unwrap_or(lo));
            self.bounds_invalid = false;
        } else if other.bounds_invalid && self.min.is_none() {
            self.bounds_invalid = true;
        }
    }
}

/// Per-column buffered values for the active row group (`O(row_group)` RAM, cleared on flush).
#[derive(Debug, Clone)]
enum ColBuffer {
    Bool(Vec<u8>),
    Fixed { width: usize, data: Vec<u8> },
    VarBytes { data: Vec<u8>, offsets: Vec<u32> },
    AllNull,
}

impl ColBuffer {
    fn for_kind(kind: ColKind) -> Self {
        match kind.physical() {
            PhysicalType::Boolean => Self::Bool(Vec::new()),
            PhysicalType::Int32 | PhysicalType::Float if kind != ColKind::Null => Self::Fixed {
                width: 4,
                data: Vec::new(),
            },
            PhysicalType::Int64 | PhysicalType::Double => Self::Fixed {
                width: 8,
                data: Vec::new(),
            },
            PhysicalType::FixedLenByteArray => Self::Fixed {
                width: 16,
                data: Vec::new(),
            },
            PhysicalType::ByteArray => Self::VarBytes {
                data: Vec::new(),
                offsets: vec![0],
            },
            _ => Self::AllNull,
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Bool(v) | Self::Fixed { data: v, .. } => v.clear(),
            Self::VarBytes { data, offsets } => {
                data.clear();
                offsets.truncate(1);
            }
            Self::AllNull => {}
        }
    }

    fn non_null_len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Fixed { width, data } => data.len() / *width,
            Self::VarBytes { offsets, .. } => offsets.len().saturating_sub(1),
            Self::AllNull => 0,
        }
    }

    fn value_bytes(&self, idx: usize) -> &[u8] {
        match self {
            Self::Bool(v) => &v[idx..idx + 1],
            Self::Fixed { width, data } => &data[idx * *width..(idx + 1) * *width],
            Self::VarBytes { data, offsets } => {
                &data[offsets[idx] as usize..offsets[idx + 1] as usize]
            }
            Self::AllNull => &[],
        }
    }

    fn approx_bytes(&self) -> usize {
        match self {
            Self::Bool(v) | Self::Fixed { data: v, .. } => v.len(),
            Self::VarBytes { data, offsets } => data.len() + offsets.len() * 4,
            Self::AllNull => 0,
        }
    }
}

enum RawVal<'a> {
    Bool(bool),
    Fixed(&'a [u8]),
    Bytes(&'a [u8]),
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

    fn push_raw(&mut self, val: RawVal<'_>) -> Result<(), WriteError> {
        match (&mut self.values, val) {
            (ColBuffer::Bool(v), RawVal::Bool(b)) => v.push(u8::from(b)),
            (ColBuffer::Fixed { width, data }, RawVal::Fixed(b)) if b.len() == *width => {
                data.extend_from_slice(b);
            }
            (ColBuffer::VarBytes { data, offsets }, RawVal::Bytes(b)) => {
                let next = data
                    .len()
                    .checked_add(b.len())
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or(WriteError::UnsupportedValue("row group exceeds 4 GiB"))?;
                data.extend_from_slice(b);
                offsets.push(next);
            }
            _ => return Err(WriteError::UnsupportedValue("Parquet column type mismatch")),
        }
        self.def_levels.push(1);
        Ok(())
    }

    fn push_i32(&mut self, x: i32) -> Result<(), WriteError> {
        match self.spec.kind {
            ColKind::Int32 | ColKind::Date32 | ColKind::Decimal32 { .. } => {
                self.push_raw(RawVal::Fixed(&x.to_le_bytes()))
            }
            ColKind::Int64 | ColKind::Decimal64 { .. } => {
                self.push_raw(RawVal::Fixed(&i64::from(x).to_le_bytes()))
            }
            ColKind::Decimal128 { .. } => {
                self.push_raw(RawVal::Fixed(&i128::from(x).to_be_bytes()))
            }
            _ => Err(WriteError::UnsupportedValue("Parquet column type mismatch")),
        }
    }

    fn push_i64(&mut self, x: i64) -> Result<(), WriteError> {
        match self.spec.kind {
            ColKind::Timestamp64 { unit, .. } => self.push_ts64(x, unit),
            ColKind::Int64 | ColKind::Decimal64 { .. } => {
                self.push_raw(RawVal::Fixed(&x.to_le_bytes()))
            }
            ColKind::UInt64 => self.push_raw(RawVal::Fixed(&(x as u64).to_le_bytes())),
            ColKind::Decimal128 { .. } => {
                self.push_raw(RawVal::Fixed(&i128::from(x).to_be_bytes()))
            }
            _ => Err(WriteError::UnsupportedValue("Parquet column type mismatch")),
        }
    }

    fn push_ts64(&mut self, ticks: i64, unit: TimeUnit) -> Result<(), WriteError> {
        let t = if unit == TimeUnit::Second {
            ticks.saturating_mul(1_000)
        } else {
            ticks
        };
        self.push_raw(RawVal::Fixed(&t.to_le_bytes()))
    }

    fn push_f64(&mut self, f: f64) -> Result<(), WriteError> {
        match self.spec.kind {
            ColKind::Float32 => self.push_raw(RawVal::Fixed(&(f as f32).to_le_bytes())),
            ColKind::Float64 => self.push_raw(RawVal::Fixed(&f.to_le_bytes())),
            _ => Err(WriteError::UnsupportedValue("Parquet column type mismatch")),
        }
    }

    fn push_decimal_i128(&mut self, x: i128) -> Result<(), WriteError> {
        match self.spec.kind {
            ColKind::Decimal32 { .. } => {
                let v = i32::try_from(x)
                    .map_err(|_| WriteError::UnsupportedValue("Decimal32 overflows i32"))?;
                self.push_raw(RawVal::Fixed(&v.to_le_bytes()))
            }
            ColKind::Decimal64 { .. } => {
                let v = i64::try_from(x)
                    .map_err(|_| WriteError::UnsupportedValue("Decimal64 overflows i64"))?;
                self.push_raw(RawVal::Fixed(&v.to_le_bytes()))
            }
            ColKind::Decimal128 { .. } => self.push_raw(RawVal::Fixed(&x.to_be_bytes())),
            _ => Err(WriteError::UnsupportedValue("Parquet column type mismatch")),
        }
    }

    fn push_raw_if(&mut self, ok: bool, val: RawVal<'_>) -> Result<(), WriteError> {
        if !ok {
            return Err(WriteError::UnsupportedValue("Parquet column type mismatch"));
        }
        self.push_raw(val)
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
            ColumnData::FlatBool(v) => self.push_raw(RawVal::Bool(v[phys] != 0)),
            ColumnData::FlatI32(v) => self.push_i32(v[phys]),
            ColumnData::FlatI64(v) => self.push_i64(v[phys]),
            ColumnData::FlatU64(v) => self.push_raw_if(
                self.spec.kind == ColKind::UInt64,
                RawVal::Fixed(&v[phys].to_le_bytes()),
            ),
            ColumnData::FlatI128(v) => self.push_decimal_i128(v[phys]),
            ColumnData::FlatF64(v) => self.push_f64(v[phys]),
            ColumnData::StringView { views, buffers } => self.push_raw_if(
                matches!(self.spec.kind, ColKind::Utf8 | ColKind::Binary),
                RawVal::Bytes(views[phys].as_bytes(buffers.as_slice())),
            ),
            ColumnData::Variant(vc) => {
                if self.spec.kind != ColKind::Variant {
                    return Err(WriteError::UnsupportedValue("Parquet column type mismatch"));
                }
                scratch.clear();
                frame_variant_into(vc.meta_for_row(phys), vc.raw_value(phys), scratch);
                self.push_raw(RawVal::Bytes(scratch))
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
            ScalarValue::Bool(b) => self.push_raw(RawVal::Bool(*b)),
            ScalarValue::Int32(x) => self.push_i32(*x),
            ScalarValue::Int64(x) => self.push_i64(*x),
            ScalarValue::UInt64(x) => self.push_raw_if(
                self.spec.kind == ColKind::UInt64,
                RawVal::Fixed(&x.to_le_bytes()),
            ),
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => {
                self.push_decimal_i128(*x)
            }
            ScalarValue::Date32(d) => self.push_raw_if(
                self.spec.kind == ColKind::Date32,
                RawVal::Fixed(&d.to_le_bytes()),
            ),
            ScalarValue::Timestamp64 { ticks, unit, .. } => {
                if matches!(self.spec.kind, ColKind::Timestamp64 { unit: u, .. } if u == *unit) {
                    self.push_ts64(*ticks, *unit)
                } else {
                    Err(WriteError::UnsupportedValue("Parquet column type mismatch"))
                }
            }
            ScalarValue::Float64(f) => self.push_f64(*f),
            ScalarValue::Utf8(s) => {
                self.push_raw_if(self.spec.kind == ColKind::Utf8, RawVal::Bytes(s.as_bytes()))
            }
            ScalarValue::Binary(b) => {
                self.push_raw_if(self.spec.kind == ColKind::Binary, RawVal::Bytes(b))
            }
            ScalarValue::Variant(b) => {
                self.push_raw_if(self.spec.kind == ColKind::Variant, RawVal::Bytes(b))
            }
            _ => Err(WriteError::UnsupportedValue("Parquet column type mismatch")),
        }
    }
}

// Dictionary builder for RLE_DICTIONARY encoding.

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
    let mut slots = vec![u32::MAX; (total.min(4096) * 2).next_power_of_two().max(64)];
    let (mut unique_src_idx, mut indices, mut dict_bytes) = (
        Vec::with_capacity(total.min(1024)),
        Vec::with_capacity(total),
        0usize,
    );
    let is_byte_array = kind.physical() == PhysicalType::ByteArray;

    for i in 0..total {
        let raw = buf.value_bytes(i);
        let mask = slots.len() - 1;
        let mut pos = (hash_bytes(raw, DICT_HASH_SEED) as usize) & mask;
        let code = loop {
            let e = slots[pos];
            if e == u32::MAX {
                dict_bytes += raw.len() + if is_byte_array { 4 } else { 0 };
                let c = unique_src_idx.len();
                if c >= MAX_DICT_ENTRIES
                    || dict_bytes > MAX_DICT_BYTES
                    || (i >= 1024 && c * 4 > (i + 1) * 3)
                {
                    return None;
                }
                unique_src_idx.push(i);
                slots[pos] = c as u32;
                if unique_src_idx.len() * 2 >= slots.len() {
                    let new_cap = slots.len() * 2;
                    slots.clear();
                    slots.resize(new_cap, u32::MAX);
                    for (idx, &src_i) in unique_src_idx.iter().enumerate() {
                        let mut p = (hash_bytes(buf.value_bytes(src_i), DICT_HASH_SEED) as usize)
                            & (new_cap - 1);
                        while slots[p] != u32::MAX {
                            p = (p + 1) & (new_cap - 1);
                        }
                        slots[p] = idx as u32;
                    }
                }
                break c as u32;
            }
            if buf.value_bytes(unique_src_idx[e as usize]) == raw {
                break e;
            }
            pos = (pos + 1) & mask;
        };
        indices.push(code);
    }

    let mut plain_dict_bytes = Vec::with_capacity(dict_bytes);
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
            for chunk in v[start..start + count].chunks(8) {
                let mut byte = 0u8;
                for (k, &b) in chunk.iter().enumerate() {
                    byte |= u8::from(b != 0) << k;
                }
                out.push(byte);
            }
        }
        ColBuffer::Fixed { width, data } => {
            out.extend_from_slice(&data[start * *width..(start + count) * *width]);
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

// Metadata records held across row groups (`O(row_groups * pages)` metadata).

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
    offset_index: Option<(i64, i32)>,
    column_index: Option<(i64, i32)>,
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

fn encode_page_header(
    pt: PageType,
    uncomp: i32,
    comp: i32,
    body_fid: i16,
    f: impl FnOnce(&mut CompactWriter),
) -> Vec<u8> {
    let (mut w, mut last) = (CompactWriter::new(), 0i16);
    w.write_i32_field(&mut last, 1, pt as i32);
    w.write_i32_field(&mut last, 2, uncomp);
    w.write_i32_field(&mut last, 3, comp);
    w.write_struct_field(&mut last, body_fid, f);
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
        0
    } else if asc {
        1
    } else {
        i32::from(desc) * 2
    }
}

fn encode_column_index(kind: ColKind, pages: &[PageIndexEntry]) -> Vec<u8> {
    let (mut w, mut last) = (CompactWriter::new(), 0i16);
    w.write_list_field_header(&mut last, 1, CT_BOOL_TRUE, pages.len());
    pages
        .iter()
        .for_each(|p| w.buf.push(u8::from(p.is_null_page)));
    w.write_list_field_header(&mut last, 2, CT_BINARY, pages.len());
    pages.iter().for_each(|p| w.write_binary_raw(&p.min_value));
    w.write_list_field_header(&mut last, 3, CT_BINARY, pages.len());
    pages.iter().for_each(|p| w.write_binary_raw(&p.max_value));
    w.write_i32_field(&mut last, 4, compute_boundary_order(kind, pages));
    w.write_list_field_header(&mut last, 5, CT_I64, pages.len());
    pages.iter().for_each(|p| w.write_zigzag(p.null_count));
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
        ColKind::Utf8 => w.write_union_struct(&mut last, 10, 1, |_| {}),
        ColKind::Decimal32 { precision, scale }
        | ColKind::Decimal64 { precision, scale }
        | ColKind::Decimal128 { precision, scale } => {
            w.write_union_struct(&mut last, 10, 5, |dw| {
                let mut dl = 0i16;
                dw.write_i32_field(&mut dl, 1, i32::from(scale));
                dw.write_i32_field(&mut dl, 2, i32::from(precision));
            });
        }
        ColKind::Date32 => w.write_union_struct(&mut last, 10, 6, |_| {}),
        ColKind::Timestamp64 { unit, tz_id } => {
            let unit_fid = match unit {
                TimeUnit::Second | TimeUnit::Millisecond => 1i16,
                TimeUnit::Microsecond => 2i16,
                TimeUnit::Nanosecond => 3i16,
            };
            w.write_union_struct(&mut last, 10, 8, |tw| {
                let mut tl = 0i16;
                tw.write_bool_field(&mut tl, 1, tz_id != 0);
                tw.write_union_struct(&mut tl, 2, unit_fid, |_| {});
            });
        }
        ColKind::UInt64 => w.write_union_struct(&mut last, 10, 10, |iw| {
            let mut il = 0i16;
            iw.write_byte_field(&mut il, 1, 64);
            iw.write_bool_field(&mut il, 2, false);
        }),
        ColKind::Null => w.write_union_struct(&mut last, 10, 11, |_| {}),
        _ => {}
    }
    w.finish_struct();
}

fn encode_file_metadata(
    specs: &[ColSpec],
    total_rows: i64,
    row_groups: &[RowGroupRecord],
) -> Vec<u8> {
    let (mut w, mut last) = (CompactWriter::new(), 0i16);
    w.write_i32_field(&mut last, 1, 2);
    w.write_list_field_header(&mut last, 2, CT_STRUCT, 1 + specs.len());
    let mut rl = 0i16;
    w.write_binary_field(&mut rl, 4, b"schema");
    w.write_i32_field(&mut rl, 5, specs.len() as i32);
    w.finish_struct();
    for spec in specs {
        write_schema_element(&mut w, spec);
    }
    w.write_i64_field(&mut last, 3, total_rows);
    w.write_list_field_header(&mut last, 4, CT_STRUCT, row_groups.len());
    for rg in row_groups {
        let mut rgl = 0i16;
        w.write_list_field_header(&mut rgl, 1, CT_STRUCT, rg.columns.len());
        for cc in &rg.columns {
            let spec = &specs[cc.col_idx];
            let mut ccl = 0i16;
            w.write_i64_field(
                &mut ccl,
                2,
                cc.dictionary_page_offset.unwrap_or(cc.data_page_offset),
            );
            w.write_struct_field(&mut ccl, 3, |mw| {
                let mut ml = 0i16;
                mw.write_i32_field(&mut ml, 1, spec.kind.physical() as i32);
                mw.write_list_field_header(&mut ml, 2, CT_I32, cc.encodings.len());
                cc.encodings
                    .iter()
                    .for_each(|&e| mw.write_zigzag(i64::from(e as i32)));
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
                    if !cc.stats.has_nan
                        && let (Some(lo), Some(hi)) = (&cc.stats.min, &cc.stats.max)
                    {
                        sw.write_binary_field(&mut sl, 5, hi);
                        sw.write_binary_field(&mut sl, 6, lo);
                    }
                });
            });
            if let Some((off, len)) = cc.offset_index {
                w.write_i64_field(&mut ccl, 4, off);
                w.write_i32_field(&mut ccl, 5, len);
            }
            if let Some((off, len)) = cc.column_index {
                w.write_i64_field(&mut ccl, 6, off);
                w.write_i32_field(&mut ccl, 7, len);
            }
            w.finish_struct();
        }
        w.write_i64_field(&mut rgl, 2, rg.total_byte_size);
        w.write_i64_field(&mut rgl, 3, rg.num_rows);
        w.write_i64_field(&mut rgl, 5, rg.file_offset);
        w.write_i64_field(&mut rgl, 6, rg.total_compressed_size);
        w.write_int_field(&mut rgl, 7, CT_I16, i64::from(rg.ordinal));
        w.finish_struct();
    }
    w.write_binary_field(&mut last, 6, b"stury-rs");
    w.finish_struct();
    w.buf
}

// Streaming Apache Parquet FormatBatchWriter.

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
        use CompressionCodec as C;
        if opts.row_group_rows == 0 || opts.page_rows == 0 {
            return Err(WriteError::BadOption(
                "Parquet row_group_rows and page_rows must be >= 1",
            ));
        }
        if !matches!(
            opts.compression,
            C::Uncompressed | C::Snappy | C::Gzip | C::Zstd
        ) {
            return Err(WriteError::BadOption(
                "Parquet supports Uncompressed/Snappy/Gzip/Zstd",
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

    fn write_page_blob(&mut self, out: &mut dyn ByteWrite, hdr: &[u8]) -> Result<(), WriteError> {
        let comp = core::mem::take(&mut self.comp_buf);
        let res = self
            .write_raw(out, hdr)
            .and_then(|()| self.write_raw(out, &comp));
        self.comp_buf = comp;
        res
    }

    fn write_index_blob(
        &mut self,
        out: &mut dyn ByteWrite,
        bytes: &[u8],
    ) -> Result<(i64, i32), WriteError> {
        let off = self.bytes_written as i64;
        let len = to_i32(bytes.len(), "Parquet PageIndex exceeds 2 GiB")?;
        self.write_raw(out, bytes)?;
        Ok((off, len))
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
            let kind = ColKind::from_logical(lt, self.opts.float32_columns.contains(&i))?;
            self.cols.push(ColAccumulator::new(ColSpec { name, kind }));
        }
        Ok(())
    }

    fn flush_row_group(&mut self, out: &mut dyn ByteWrite) -> Result<(), WriteError> {
        if self.rg_rows == 0 {
            return Ok(());
        }
        self.ensure_header(out)?;
        let (rg_file_offset, rg_rows, codec, page_rows, use_dict_opt) = (
            self.bytes_written as i64,
            self.rg_rows,
            self.opts.compression,
            self.opts.page_rows,
            self.opts.dictionary_encoding,
        );
        let (mut col_records, mut rg_uncomp, mut rg_comp) =
            (Vec::with_capacity(self.cols.len()), 0i64, 0i64);

        for ci in 0..self.cols.len() {
            let kind = self.cols[ci].spec.kind;
            let dict = use_dict_opt
                .then(|| try_build_dictionary(&self.cols[ci].values, kind))
                .flatten();
            let (mut dict_offset, mut col_uncomp, mut col_comp) = (None, 0i64, 0i64);

            if let Some(d) = &dict {
                dict_offset = Some(self.bytes_written as i64);
                compress_page(codec, &d.plain_dict_bytes, &mut self.comp_buf)?;
                let n_ent = to_i32(d.num_entries, "Parquet dict entries > i32::MAX")?;
                let hdr = encode_page_header(
                    PageType::DictionaryPage,
                    to_i32(d.plain_dict_bytes.len(), "Parquet dict page > 2 GiB")?,
                    to_i32(self.comp_buf.len(), "Parquet dict page > 2 GiB")?,
                    7,
                    |sw| {
                        let mut sl = 0i16;
                        sw.write_i32_field(&mut sl, 1, n_ent);
                        sw.write_i32_field(&mut sl, 2, Encoding::Plain as i32);
                    },
                );
                col_uncomp += (hdr.len() + d.plain_dict_bytes.len()) as i64;
                col_comp += (hdr.len() + self.comp_buf.len()) as i64;
                self.write_page_blob(out, &hdr)?;
            }

            let data_page_offset = self.bytes_written as i64;
            let (mut col_stats, mut page_entries, mut has_valid_page_stats) =
                (StatTracker::default(), Vec::new(), true);
            let (mut non_null_cursor, mut row_start) = (0usize, 0usize);
            let dict_bw = dict.as_ref().map_or(0u8, |d| {
                (32 - (d.num_entries.saturating_sub(1) as u32).leading_zeros()).max(1) as u8
            });

            while row_start < rg_rows {
                let row_end = (row_start + page_rows).min(rg_rows);
                let page_defs = &self.cols[ci].def_levels[row_start..row_end];
                let (mut page_stats, mut n_valid) = (StatTracker::default(), 0usize);
                for &d in page_defs {
                    if d != 0 {
                        page_stats.observe(
                            kind,
                            self.cols[ci].values.value_bytes(non_null_cursor + n_valid),
                        );
                        n_valid += 1;
                    } else {
                        page_stats.null_count += 1;
                    }
                }
                col_stats.merge_from(kind, &page_stats);
                has_valid_page_stats &= !page_stats.bounds_invalid;

                // Assemble DataPage v1 payload: [u32 LE def_len][RLE def levels][values]
                self.page_buf.clear();
                self.page_buf.extend_from_slice(&0u32.to_le_bytes());
                encode_rle_hybrid(page_defs, 1, &mut self.page_buf);
                let def_len = u32::try_from(self.page_buf.len() - 4)
                    .map_err(|_| WriteError::UnsupportedValue("Parquet def levels > 4 GiB"))?;
                self.page_buf[..4].copy_from_slice(&def_len.to_le_bytes());

                let encoding = if let Some(d) = &dict {
                    self.page_buf.push(dict_bw);
                    if n_valid > 0 {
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
                let n_rows = to_i32(row_end - row_start, "Parquet page rows > i32::MAX")?;
                let hdr = encode_page_header(
                    PageType::DataPage,
                    to_i32(self.page_buf.len(), "Parquet data page > 2 GiB")?,
                    to_i32(self.comp_buf.len(), "Parquet data page > 2 GiB")?,
                    5,
                    |sw| {
                        let mut sl = 0i16;
                        sw.write_i32_field(&mut sl, 1, n_rows);
                        sw.write_i32_field(&mut sl, 2, encoding as i32);
                        sw.write_i32_field(&mut sl, 3, Encoding::Rle as i32);
                        sw.write_i32_field(&mut sl, 4, Encoding::Rle as i32);
                    },
                );
                let page_off = self.bytes_written as i64;
                let total_page_comp =
                    to_i32(hdr.len() + self.comp_buf.len(), "Parquet page > 2 GiB")?;
                col_uncomp += (hdr.len() + self.page_buf.len()) as i64;
                col_comp += i64::from(total_page_comp);
                self.write_page_blob(out, &hdr)?;

                page_entries.push(PageIndexEntry {
                    offset: page_off,
                    total_page_size: total_page_comp,
                    first_row_index: row_start as i64,
                    is_null_page: n_valid == 0,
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
                offset_index: None,
                column_index: None,
            });
            // Free column buffers immediately so RAM stays strictly O(row_group).
            self.cols[ci].clear();
        }

        let ordinal = i16::try_from(self.row_groups.len()).map_err(|_| {
            WriteError::UnsupportedValue("Parquet row group count exceeds i16::MAX")
        })?;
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
            let inferred: Vec<_> = batch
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
        for (ci, col) in batch.columns.iter().enumerate() {
            if ColKind::from_logical(&col.logical_type, self.opts.float32_columns.contains(&ci))?
                != self.cols[ci].spec.kind
            {
                return Err(WriteError::BadOption("batch column logical type mismatch"));
            }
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

        if self.opts.write_page_index {
            let kinds: Vec<ColKind> = self.cols.iter().map(|c| c.spec.kind).collect();
            for rg_i in 0..self.row_groups.len() {
                for cc_i in 0..self.row_groups[rg_i].columns.len() {
                    let cc = &self.row_groups[rg_i].columns[cc_i];
                    if cc.pages.is_empty() {
                        continue;
                    }
                    let ci = cc
                        .has_valid_page_stats
                        .then(|| encode_column_index(kinds[cc.col_idx], &cc.pages));
                    let oi = encode_offset_index(&cc.pages);
                    if let Some(ci) = ci {
                        self.row_groups[rg_i].columns[cc_i].column_index =
                            Some(self.write_index_blob(out, &ci)?);
                    }
                    self.row_groups[rg_i].columns[cc_i].offset_index =
                        Some(self.write_index_blob(out, &oi)?);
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
