//! Streaming Apache Parquet 2.x writer implementing [`crate::model::write::FormatBatchWriter`]
//! directly over [`crate::host::ByteWrite`] in bounded `O(row_group)` RAM
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`, zero global state).
//!
//! Emits standard `PAR1`-framed Parquet files with Thrift `TCompactProtocol` metadata, DataPage v1,
//! `PLAIN` and `RLE_DICTIONARY` encodings, Hybrid RLE definition levels, NaN-safe column & page
//! Min/Max statistics, Page Index (`ColumnIndex` + `OffsetIndex`), and `UNCOMPRESSED` / `SNAPPY` /
//! `GZIP` / `ZSTD` page compression.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::ByteWrite;
use crate::model::columnar::encoding::{encode_rle_hybrid, write_uleb128, write_zigzag_i64};
use crate::model::columnar::hash::hash_bytes;
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, TimeUnit, VectorBatch, frame_variant_into,
};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;
use crate::model::write::{
    BatchChunkBuilder, DEFAULT_MAX_ROW_GROUP_BYTES, EncodedChunk, FormatBatchWriter, WriteError,
    WriteOptions, WriteReport,
};

use super::thrift::{CompressionCodec, Encoding, PageType, PhysicalType, RepetitionType};

const MAX_DICT_ENTRIES: usize = 65_536;
const MAX_DICT_BYTES: usize = 1024 * 1024;
const MAX_STAT_BYTES: usize = 64;
const DICT_HASH_SEED: u64 = 0x5041_5251_5545_5431;
const MISMATCH: WriteError = WriteError::UnsupportedValue("Parquet column type mismatch");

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
            row_group_rows: 65_536,
            page_rows: 20_000,
            compression: CompressionCodec::Snappy,
            dictionary_encoding: true,
            write_page_index: true,
            max_row_group_bytes: DEFAULT_MAX_ROW_GROUP_BYTES,
            float32_columns: Vec::new(),
        }
    }
}

// Minimal Thrift Compact Protocol (TCompactProtocol) encoder tracking `last_field_id`.

const CT_TRUE: u8 = 1;
const CT_FALSE: u8 = 2;
const CT_BYTE: u8 = 3;
const CT_I16: u8 = 4;
const CT_I32: u8 = 5;
const CT_I64: u8 = 6;
const CT_BIN: u8 = 8;
const CT_LIST: u8 = 9;
const CT_STRUCT: u8 = 12;

#[derive(Default)]
struct Cw(Vec<u8>, i16);

impl Cw {
    fn zz(&mut self, v: i64) {
        write_zigzag_i64(v, &mut self.0);
    }
    fn hdr(&mut self, fid: i16, ct: u8) {
        let d = fid - self.1;
        if (1..=15).contains(&d) {
            self.0.push(((d as u8) << 4) | ct);
        } else {
            self.0.push(ct);
            self.zz(i64::from(fid));
        }
        self.1 = fid;
    }
    fn fi(&mut self, fid: i16, ct: u8, v: i64) {
        self.hdr(fid, ct);
        self.zz(v);
    }
    fn f32(&mut self, fid: i16, v: i32) {
        self.fi(fid, CT_I32, i64::from(v));
    }
    fn f64(&mut self, fid: i16, v: i64) {
        self.fi(fid, CT_I64, v);
    }
    fn bin(&mut self, b: &[u8]) {
        write_uleb128(b.len() as u64, &mut self.0);
        self.0.extend_from_slice(b);
    }
    fn fbin(&mut self, fid: i16, b: &[u8]) {
        self.hdr(fid, CT_BIN);
        self.bin(b);
    }
    fn flist(&mut self, fid: i16, ct: u8, n: usize) {
        self.hdr(fid, CT_LIST);
        self.0
            .push((if n < 15 { (n as u8) << 4 } else { 0xF0 }) | ct);
        if n >= 15 {
            write_uleb128(n as u64, &mut self.0);
        }
    }
    fn elem(&mut self, f: impl FnOnce(&mut Self)) {
        let saved = core::mem::replace(&mut self.1, 0);
        f(self);
        self.0.push(0);
        self.1 = saved;
    }
    fn fstruct(&mut self, fid: i16, f: impl FnOnce(&mut Self)) {
        self.hdr(fid, CT_STRUCT);
        self.elem(f);
    }
    fn finish(mut self) -> Vec<u8> {
        self.0.push(0);
        self.0
    }
}

// Pure no_std + alloc compression codecs (UNCOMPRESSED, SNAPPY, GZIP, ZSTD).

const SNAPPY_HM: u32 = 0x1e35_a7bd;
const SNAPPY_SHIFT: u32 = 20;

#[inline(always)]
fn ld32(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}

#[inline(always)]
fn ld64(b: &[u8], p: usize) -> u64 {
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
fn extend_match(blk: &[u8], cand: usize, ip: usize, end: usize, mut m: usize) -> usize {
    if ip + m + 8 <= end && cand + m + 8 <= end {
        let d0 = ld64(blk, cand + m) ^ ld64(blk, ip + m);
        if d0 != 0 {
            return m + (d0.trailing_zeros() >> 3) as usize;
        }
        m += 8;
        while ip + m + 8 <= end && cand + m + 8 <= end {
            let diff = ld64(blk, cand + m) ^ ld64(blk, ip + m);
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
    let mut next_v = ld32(blk, ip);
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
            next_v = ld32(blk, next_ip);
            next_hash = (next_v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
            cand = usize::from(table[h]);
            table[h] = ip as u16;
            if v == ld32(blk, cand) {
                break;
            }
        }
        if ip > next_emit {
            emit_snappy_lit(blk, next_emit, ip - next_emit, dst, op);
        }
        let m = extend_match(blk, cand, ip, len, 4);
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
        next_v = ld32(blk, ip);
        next_hash = (next_v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
    }
    if len > next_emit {
        emit_snappy_lit(blk, next_emit, len - next_emit, dst, op);
    }
}

fn compress_snappy_parts<const BODY_STRIDE: usize>(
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
fn compress_snappy_fixed8(hdr: &[u8], body: &[u8], out: &mut Vec<u8>) -> usize {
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
fn compress_snappy_varbytes(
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
        let v = ld32(data, p4);
        let h = (v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
        let prev = usize::from(table[h]);
        table[h] = (p4 - base) as u16;
        if prev != 0 && base + prev < p4 && ld32(data, base + prev) == v {
            hits += 1;
            let m = extend_match(data, base + prev, p4, e, 4);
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
            let v = ld32(blk, p4);
            let mut cand = 0usize;
            if ext_off >= 3 && p4 + ext_off + 4 <= rec_end {
                let h2 = (ld32(blk, p4 + ext_off).wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
                let c2 = usize::from(table[h2]);
                table[h2] = p4 as u16;
                if c2 != 0 && c2 < p4 && v == ld32(blk, c2) {
                    cand = c2;
                }
            }
            let h1 = (v.wrapping_mul(SNAPPY_HM) >> SNAPPY_SHIFT) as usize;
            let c1 = usize::from(table[h1]);
            table[h1] = p4 as u16;
            if cand == 0 {
                if c1 == 0 || c1 >= p4 || v != ld32(blk, c1) {
                    continue;
                }
                cand = c1;
            }
            let (mut ip, mut init_m) = (p4, 4usize);
            if ip >= next_emit + 4 && ld32(blk, cand - 4) == ld32(blk, ip - 4) {
                ip -= 4;
                cand -= 4;
                init_m = 8;
            }
            if ip > next_emit {
                emit_snappy_lit(blk, next_emit, ip - next_emit, dst, &mut op);
            }
            let m = extend_match(blk, cand, ip, rec_end, init_m);
            emit_snappy_copy(ip - cand, m, dst, &mut op);
            next_emit = ip + m;
        }
        if blk.len() > next_emit {
            emit_snappy_lit(blk, next_emit, blk.len() - next_emit, dst, &mut op);
        }
    }
    Some(op)
}

#[cfg(all(
    feature = "io-zstd",
    not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))
))]
fn compress_zstd_raw_frame(src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(src.len() + 32);
    out.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    out.push(0xA0);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    if src.is_empty() {
        out.extend_from_slice(&[1, 0, 0]);
    }
    for (i, ch) in src.chunks(128 * 1024).enumerate() {
        let hdr = ((ch.len() as u32) << 3) | u32::from((i + 1) * (128 * 1024) >= src.len());
        out.extend_from_slice(&hdr.to_le_bytes()[..3]);
        out.extend_from_slice(ch);
    }
}

fn compress_page<'a>(
    codec: CompressionCodec,
    src: &'a [u8],
    out: &'a mut Vec<u8>,
) -> Result<&'a [u8], WriteError> {
    to_i32(src.len(), "Parquet page > 2 GiB")?;
    match codec {
        CompressionCodec::Uncompressed => return Ok(src),
        CompressionCodec::Snappy => {
            let n = compress_snappy_parts::<1>(&[], src, out);
            return Ok(&out[..n]);
        }
        #[cfg(feature = "io-gzip")]
        CompressionCodec::Gzip => {
            crate::io::compress::compress_block(crate::io::compress::Codec::Gzip, src, out)
                .map_err(|_| WriteError::UnsupportedValue("Gzip compression failed"))?;
        }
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
        _ => return Err(WriteError::BadOption("unsupported Parquet codec")),
    }
    Ok(out)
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
    Decimal { w: u8, p: u8, s: i8 },
    Utf8,
    Binary,
    Variant,
    Null,
}

impl ColKind {
    fn from_logical(lt: &LogicalType, as_f32: bool) -> Result<Self, WriteError> {
        use LogicalType as L;
        Ok(match *lt.unwrap_dict() {
            L::Null => Self::Null,
            L::Bool => Self::Bool,
            L::Int32 => Self::Int32,
            L::Int64 => Self::Int64,
            L::UInt64 => Self::UInt64,
            L::Float64 if as_f32 => Self::Float32,
            L::Float64 => Self::Float64,
            L::Date32 => Self::Date32,
            L::Timestamp64 { unit, tz_id } => Self::Timestamp64 { unit, tz_id },
            L::Decimal {
                precision: p,
                scale: s,
            } if p > 0 && p <= 38 && s >= 0 && (s as u8) <= p => Self::Decimal {
                w: if p <= 9 {
                    4
                } else if p <= 18 {
                    8
                } else {
                    16
                },
                p,
                s,
            },
            L::Utf8 => Self::Utf8,
            L::Binary => Self::Binary,
            L::Variant => Self::Variant,
            _ => {
                return Err(WriteError::UnsupportedValue(
                    "unsupported Parquet column type",
                ));
            }
        })
    }

    const fn physical(self) -> PhysicalType {
        match self {
            Self::Bool => PhysicalType::Boolean,
            Self::Int32 | Self::Date32 | Self::Decimal { w: 4, .. } | Self::Null => {
                PhysicalType::Int32
            }
            Self::Int64 | Self::UInt64 | Self::Timestamp64 { .. } | Self::Decimal { w: 8, .. } => {
                PhysicalType::Int64
            }
            Self::Float32 => PhysicalType::Float,
            Self::Float64 => PhysicalType::Double,
            Self::Decimal { .. } => PhysicalType::FixedLenByteArray,
            Self::Utf8 | Self::Binary | Self::Variant => PhysicalType::ByteArray,
        }
    }

    fn cmp_stat(self, a: &[u8], b: &[u8]) -> Ordering {
        macro_rules! c {
            ($t:ty, $f:ident, $m:ident) => {
                <$t>::$f(a.try_into().unwrap()).$m(&<$t>::$f(b.try_into().unwrap()))
            };
        }
        match self {
            Self::Bool => a[0].cmp(&b[0]),
            Self::Int32 | Self::Date32 | Self::Decimal { w: 4, .. } | Self::Null => {
                c!(i32, from_le_bytes, cmp)
            }
            Self::Int64 | Self::Timestamp64 { .. } | Self::Decimal { w: 8, .. } => {
                c!(i64, from_le_bytes, cmp)
            }
            Self::UInt64 => c!(u64, from_le_bytes, cmp),
            Self::Float32 => c!(f32, from_le_bytes, total_cmp),
            Self::Float64 => c!(f64, from_le_bytes, total_cmp),
            Self::Decimal { .. } => c!(i128, from_be_bytes, cmp),
            Self::Utf8 | Self::Binary | Self::Variant => a.cmp(b),
        }
    }
}

fn truncate_var(kind: ColKind, raw: &[u8]) -> Option<(&[u8], Vec<u8>)> {
    let mut end = raw.len().min(MAX_STAT_BYTES);
    if kind == ColKind::Utf8 && end < raw.len() {
        while end > 0 && (raw[end] & 0xC0) == 0x80 {
            end -= 1;
        }
    }
    let lo = &raw[..end];
    if kind == ColKind::Utf8 {
        let mut cb = [0u8; 4];
        for (pos, ch) in core::str::from_utf8(lo).ok()?.char_indices().rev() {
            let next = ch as u32 + 1 + u32::from(ch as u32 == 0xD7FF) * 0x800;
            if let Some(nc) = char::from_u32(next) {
                let enc = nc.encode_utf8(&mut cb).as_bytes();
                if pos + enc.len() <= MAX_STAT_BYTES {
                    return Some((lo, [&raw[..pos], enc].concat()));
                }
            }
        }
        return None;
    }
    let mut out = lo.to_vec();
    let i = out.iter().rposition(|&b| b < 0xFF)?;
    out[i] += 1;
    out.truncate(i + 1);
    Some((lo, out))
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
    fn set(&mut self, lo: &[u8], hi: &[u8]) {
        (self.min, self.max) = (Some(lo.to_vec()), Some(hi.to_vec()));
    }
    fn update(&mut self, kind: ColKind, lo: &[u8], hi: &[u8]) {
        for (slot, val, want) in [
            (&mut self.min, lo, Ordering::Less),
            (&mut self.max, hi, Ordering::Greater),
        ] {
            if slot
                .as_deref()
                .is_none_or(|c| kind.cmp_stat(val, c) == want)
            {
                let b = slot.get_or_insert_with(Vec::new);
                b.clear();
                b.extend_from_slice(val);
            }
        }
    }
    fn merge_from(&mut self, kind: ColKind, o: &StatTracker) {
        self.null_count += o.null_count;
        self.has_nan |= o.has_nan;
        if matches!(kind, ColKind::Utf8 | ColKind::Binary | ColKind::Variant)
            && (self.bounds_invalid || o.bounds_invalid)
        {
            (self.min, self.max, self.bounds_invalid) = (None, None, true);
        } else if let Some(lo) = &o.min {
            self.update(kind, lo, o.max.as_deref().unwrap_or(lo));
            self.bounds_invalid = false;
        } else {
            self.bounds_invalid |= o.bounds_invalid && self.min.is_none();
        }
    }
}

#[inline(always)]
fn cmp_short_bytes(a: &[u8], b: &[u8]) -> Ordering {
    let mut i = 0usize;
    let m = a.len().min(b.len());
    while i + 8 <= m {
        let wa = u64::from_be_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_be_bytes(b[i..i + 8].try_into().unwrap());
        if wa != wb {
            return wa.cmp(&wb);
        }
        i += 8;
    }
    while i < m {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
        i += 1;
    }
    a.len().cmp(&b.len())
}

/// Column-major zero-allocation page statistics over `buf[start..start + n_valid]`.
fn compute_page_stats(
    buf: &ColBuffer,
    kind: ColKind,
    start: usize,
    n_valid: usize,
    null_count: i64,
) -> StatTracker {
    use ColKind as K;
    let mut st = StatTracker {
        null_count,
        ..StatTracker::default()
    };
    if n_valid == 0 {
        return st;
    }
    macro_rules! scan_i {
        ($s:expr, $n:expr, $t:ty, $f:ident, $to:ident) => {{
            let mut it = $s.as_chunks::<$n>().0.iter();
            let x0 = <$t>::$f(*it.next().unwrap());
            let (l, h) = it.fold((x0, x0), |(l, h), &c| {
                let v = <$t>::$f(c);
                (l.min(v), h.max(v))
            });
            st.set(&l.$to(), &h.$to());
        }};
    }
    macro_rules! scan_f {
        ($s:expr, $w:expr, $t:ty) => {{
            let (mut lo, mut hi, mut has_nan) = (<$t>::INFINITY, <$t>::NEG_INFINITY, false);
            for &ch in $s.as_chunks::<$w>().0 {
                let f = <$t>::from_le_bytes(ch);
                (has_nan, lo, hi) = (has_nan | f.is_nan(), lo.min(f), hi.max(f));
            }
            st.has_nan = has_nan;
            if lo <= hi {
                st.set(
                    &(if lo == 0.0 { -0.0 } else { lo }).to_le_bytes(),
                    &(if hi == 0.0 { 0.0 } else { hi }).to_le_bytes(),
                );
            } else {
                st.bounds_invalid = has_nan;
            }
        }};
    }
    match buf {
        ColBuffer::Fixed { width: w, data } => {
            let s = &data[start * *w..(start + n_valid) * *w];
            match kind {
                K::Bool => st.set(
                    &[u8::from(!s.contains(&0))],
                    &[u8::from(s.iter().any(|&b| b != 0))],
                ),
                K::Int32 | K::Date32 | K::Decimal { w: 4, .. } => {
                    scan_i!(s, 4, i32, from_le_bytes, to_le_bytes)
                }
                K::Int64 | K::Timestamp64 { .. } | K::Decimal { w: 8, .. } => {
                    scan_i!(s, 8, i64, from_le_bytes, to_le_bytes)
                }
                K::UInt64 => scan_i!(s, 8, u64, from_le_bytes, to_le_bytes),
                K::Float32 => scan_f!(s, 4, f32),
                K::Float64 => scan_f!(s, 8, f64),
                K::Decimal { .. } => scan_i!(s, 16, i128, from_be_bytes, to_be_bytes),
                _ => {}
            }
        }
        ColBuffer::VarBytes { data, offsets } => {
            let mut prev = offsets[start] as usize;
            let (mut lo, mut hi) = (
                &data[prev + 4..offsets[start + 1] as usize],
                &data[prev + 4..offsets[start + 1] as usize],
            );
            for (k, &end_u32) in offsets[start + 1..=start + n_valid].iter().enumerate() {
                let s = &data[prev + 4..end_u32 as usize];
                prev = end_u32 as usize;
                if s.len() > MAX_STAT_BYTES {
                    if k > 0 {
                        st.set(lo, hi);
                    }
                    for w in offsets[start + k..=start + n_valid].windows(2) {
                        let raw = &data[w[0] as usize + 4..w[1] as usize];
                        if raw.len() <= MAX_STAT_BYTES {
                            st.update(kind, raw, raw);
                        } else if let Some((l, h)) = truncate_var(kind, raw) {
                            st.update(kind, l, &h);
                        } else {
                            (st.min, st.max, st.bounds_invalid) = (None, None, true);
                            break;
                        }
                    }
                    return st;
                }
                if cmp_short_bytes(s, lo) == Ordering::Less {
                    lo = s;
                } else if cmp_short_bytes(s, hi) == Ordering::Greater {
                    hi = s;
                }
            }
            st.set(lo, hi);
        }
    }
    st
}

#[derive(Debug, Clone)]
enum ColBuffer {
    Fixed { width: usize, data: Vec<u8> },
    VarBytes { data: Vec<u8>, offsets: Vec<u32> },
}

#[inline]
fn cf<T: Copy, const N: usize>(dst: &mut Vec<u8>, src: &[T], conv: impl Fn(T) -> [u8; N]) {
    dst.reserve(src.len() * N);
    let mut tmp = [0u8; 512];
    let step = 512 / N;
    for chunk in src.chunks(step) {
        for (slot, &x) in tmp.as_chunks_mut::<N>().0.iter_mut().zip(chunk) {
            *slot = conv(x);
        }
        dst.extend_from_slice(&tmp[..chunk.len() * N]);
    }
}

#[derive(Debug, Clone)]
struct ColAccumulator {
    name: String,
    kind: ColKind,
    len: usize,
    def_levels: Option<Vec<u8>>, // None => all `len` rows valid (`1`); allocated lazily on first null.
    values: ColBuffer,
}

impl ColAccumulator {
    fn new(name: String, kind: ColKind) -> Self {
        let values = match kind.physical() {
            PhysicalType::ByteArray => ColBuffer::VarBytes {
                data: Vec::new(),
                offsets: vec![0],
            },
            p => ColBuffer::Fixed {
                width: match p {
                    PhysicalType::Boolean => 1,
                    PhysicalType::Int32 | PhysicalType::Float => 4,
                    PhysicalType::Int64 | PhysicalType::Double => 8,
                    _ => 16,
                },
                data: Vec::new(),
            },
        };
        Self {
            name,
            kind,
            len: 0,
            def_levels: None,
            values,
        }
    }
    fn clear(&mut self) {
        (self.len, self.def_levels) = (0, None);
        match &mut self.values {
            ColBuffer::Fixed { data, .. } => data.clear(),
            ColBuffer::VarBytes { data, offsets } => {
                data.clear();
                offsets.truncate(1);
            }
        }
    }
    fn approx_bytes(&self) -> usize {
        self.def_levels.as_ref().map_or(0, Vec::len)
            + match &self.values {
                ColBuffer::Fixed { data, .. } => data.len(),
                ColBuffer::VarBytes { data, offsets } => data.len() + offsets.len() * 4,
            }
    }
    #[inline]
    fn push_null(&mut self) {
        self.def_levels
            .get_or_insert_with(|| vec![1u8; self.len])
            .push(0);
        self.len += 1;
    }
    #[inline]
    fn push_valid_n(&mut self, n: usize) {
        if let Some(d) = &mut self.def_levels {
            d.resize(d.len() + n, 1);
        }
        self.len += n;
    }
    fn push_bytes(&mut self, b: &[u8]) -> Result<(), WriteError> {
        let ColBuffer::VarBytes { data, offsets } = &mut self.values else {
            return Err(MISMATCH);
        };
        let next = b
            .len()
            .checked_add(4)
            .and_then(|n| data.len().checked_add(n))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(WriteError::UnsupportedValue("row group exceeds 4 GiB"))?;
        data.extend_from_slice(&(b.len() as u32).to_le_bytes());
        data.extend_from_slice(b);
        offsets.push(next);
        self.push_valid_n(1);
        Ok(())
    }

    fn append_batch(
        &mut self,
        col: &ColumnVector<'_>,
        sel: Option<&[u32]>,
        start: usize,
        count: usize,
        scratch: &mut Vec<u8>,
    ) -> Result<(), WriteError> {
        use {ColKind as K, ColumnData as D};
        if count == 0 {
            return Ok(());
        }
        let (k, end) = (self.kind, start + count);
        if k == K::Null {
            self.def_levels
                .get_or_insert_with(|| vec![1u8; self.len])
                .resize(self.len + count, 0);
            self.len += count;
            return Ok(());
        }
        if sel.is_none() && col.validity().is_none() {
            let mut bulk = true;
            let r = start..end;
            match &mut self.values {
                ColBuffer::Fixed { data: d, .. } => match (&col.data, k) {
                    (D::FlatBool(v), K::Bool) => d.extend(v[r].iter().map(|&b| u8::from(b != 0))),
                    (D::FlatI32(v), K::Int32 | K::Date32 | K::Decimal { w: 4, .. }) => {
                        cf(d, &v[r], i32::to_le_bytes)
                    }
                    (D::FlatI64(v), K::Int64 | K::Decimal { w: 8, .. } | K::UInt64) => {
                        cf(d, &v[r], i64::to_le_bytes)
                    }
                    (D::FlatI64(v), K::Timestamp64 { unit, .. }) => {
                        if unit == TimeUnit::Second {
                            cf(d, &v[r], |x: i64| x.saturating_mul(1_000).to_le_bytes());
                        } else {
                            cf(d, &v[r], i64::to_le_bytes);
                        }
                    }
                    (D::FlatU64(v), K::UInt64) => cf(d, &v[r], u64::to_le_bytes),
                    (D::FlatF64(v), K::Float64) => cf(d, &v[r], f64::to_le_bytes),
                    (D::FlatF64(v), K::Float32) => cf(d, &v[r], |x: f64| (x as f32).to_le_bytes()),
                    (D::FlatI128(v), K::Decimal { w: 16, .. }) => cf(d, &v[r], i128::to_be_bytes),
                    _ => bulk = false,
                },
                ColBuffer::VarBytes { data, offsets } => match (&col.data, k) {
                    (D::StringView { views, buffers }, K::Utf8 | K::Binary) => {
                        let sl = &views[r];
                        let add = sl
                            .iter()
                            .try_fold(0usize, |acc, v| {
                                v.len().checked_add(4).and_then(|n| acc.checked_add(n))
                            })
                            .and_then(|a| data.len().checked_add(a))
                            .and_then(|n| u32::try_from(n).ok())
                            .map(|n| n as usize - data.len())
                            .ok_or(WriteError::UnsupportedValue("row group exceeds 4 GiB"))?;
                        data.reserve(add);
                        let (bufs, mut cur) = (buffers.as_slice(), data.len() as u32);
                        offsets.extend(sl.iter().map(|v| {
                            cur += 4 + v.len() as u32;
                            cur
                        }));
                        let b0 = (bufs.len() == 1).then(|| bufs[0].as_slice());
                        let mut stage = [0u8; 1024];
                        let mut sp = 0usize;
                        for &v in sl {
                            let len = v.len();
                            if v.is_inline() {
                                if sp + 16 > stage.len() {
                                    data.extend_from_slice(&stage[..sp]);
                                    sp = 0;
                                }
                                let (lo, hi) = v.words_u64();
                                stage[sp..sp + 8].copy_from_slice(&lo.to_le_bytes());
                                stage[sp + 8..sp + 16].copy_from_slice(&hi.to_le_bytes());
                                sp += 4 + len;
                            } else if let Some(raw) = b0
                                && len <= 16
                                && let Some(off) = v.offset()
                                && (off as usize) + 16 <= raw.len()
                            {
                                if sp + 20 > stage.len() {
                                    data.extend_from_slice(&stage[..sp]);
                                    sp = 0;
                                }
                                let o = off as usize;
                                stage[sp..sp + 4].copy_from_slice(&(len as u32).to_le_bytes());
                                stage[sp + 4..sp + 20].copy_from_slice(&raw[o..o + 16]);
                                sp += 4 + len;
                            } else {
                                let b = v.as_bytes(bufs);
                                if sp + 4 + len <= stage.len() {
                                    stage[sp..sp + 4].copy_from_slice(&(len as u32).to_le_bytes());
                                    stage[sp + 4..sp + 4 + len].copy_from_slice(b);
                                    sp += 4 + len;
                                } else {
                                    if sp > 0 {
                                        data.extend_from_slice(&stage[..sp]);
                                        sp = 0;
                                    }
                                    data.extend_from_slice(&(len as u32).to_le_bytes());
                                    data.extend_from_slice(b);
                                }
                            }
                        }
                        if sp > 0 {
                            data.extend_from_slice(&stage[..sp]);
                        }
                    }
                    _ => bulk = false,
                },
            }
            if bulk {
                self.push_valid_n(count);
                return Ok(());
            }
        }
        for row in start..end {
            self.append_row(col, sel.map_or(row, |s| s[row] as usize), scratch)?;
        }
        Ok(())
    }

    fn append_row(
        &mut self,
        col: &ColumnVector<'_>,
        phys: usize,
        scratch: &mut Vec<u8>,
    ) -> Result<(), WriteError> {
        if !col.is_valid(phys) || self.kind == ColKind::Null {
            self.push_null();
            return Ok(());
        }
        match &col.data {
            ColumnData::Dictionary { keys, values } => {
                self.append_row(values, keys.get(phys), scratch)
            }
            ColumnData::StringView { views, buffers }
                if matches!(self.kind, ColKind::Utf8 | ColKind::Binary) =>
            {
                self.push_bytes(views[phys].as_bytes(buffers.as_slice()))
            }
            ColumnData::Variant(vc) if self.kind == ColKind::Variant => {
                scratch.clear();
                frame_variant_into(vc.meta_for_row(phys), vc.raw_value(phys), scratch);
                self.push_bytes(scratch)
            }
            ColumnData::Constant { value, .. } => self.append_scalar(value),
            _ => self.append_scalar(&col.slice_row_typed_scalar(phys)),
        }
    }

    fn append_scalar(&mut self, val: &ScalarValue) -> Result<(), WriteError> {
        use {ColKind as K, ScalarValue as S};
        let k = self.kind;
        if val.is_null_or_absent() || k == K::Null {
            self.push_null();
            return Ok(());
        }
        match &mut self.values {
            ColBuffer::Fixed { data: d, .. } => match (k, val) {
                (K::Bool, S::Bool(b)) => d.push(u8::from(*b)),
                (K::Int32 | K::Date32, S::Int32(x)) | (K::Date32, S::Date32(x)) => {
                    d.extend_from_slice(&x.to_le_bytes())
                }
                (K::Int64, S::Int32(x)) => d.extend_from_slice(&i64::from(*x).to_le_bytes()),
                (K::Int64, S::Int64(x)) => d.extend_from_slice(&x.to_le_bytes()),
                (K::UInt64, S::Int64(x)) => d.extend_from_slice(&(*x as u64).to_le_bytes()),
                (K::UInt64, S::UInt64(x)) => d.extend_from_slice(&x.to_le_bytes()),
                (K::Timestamp64 { unit: u, .. }, S::Timestamp64 { ticks, unit, .. })
                    if u == *unit =>
                {
                    let t = if u == TimeUnit::Second {
                        ticks.saturating_mul(1_000)
                    } else {
                        *ticks
                    };
                    d.extend_from_slice(&t.to_le_bytes());
                }
                (
                    K::Decimal { w, .. },
                    S::Int32(_) | S::Int64(_) | S::Int128(_) | S::Decimal128 { .. },
                ) => {
                    const OVF: WriteError = WriteError::UnsupportedValue("Decimal overflows width");
                    let x = match *val {
                        S::Int32(v) => i128::from(v),
                        S::Int64(v) => i128::from(v),
                        S::Int128(v) | S::Decimal128 { value: v, .. } => v,
                        _ => unreachable!(),
                    };
                    match w {
                        4 => d.extend_from_slice(&i32::try_from(x).map_err(|_| OVF)?.to_le_bytes()),
                        8 => d.extend_from_slice(&i64::try_from(x).map_err(|_| OVF)?.to_le_bytes()),
                        _ => d.extend_from_slice(&x.to_be_bytes()),
                    }
                }
                (K::Float32, S::Float64(f)) => d.extend_from_slice(&(*f as f32).to_le_bytes()),
                (K::Float64, S::Float64(f)) => d.extend_from_slice(&f.to_le_bytes()),
                _ => return Err(MISMATCH),
            },
            ColBuffer::VarBytes { .. } => match (k, val) {
                (K::Utf8, S::Utf8(s)) => return self.push_bytes(s.as_bytes()),
                (K::Binary, S::Binary(b)) | (K::Variant, S::Variant(b)) => {
                    return self.push_bytes(b);
                }
                _ => return Err(MISMATCH),
            },
        }
        self.push_valid_n(1);
        Ok(())
    }
}

// Dictionary builder for RLE_DICTIONARY encoding (specialized open-addressed hash tables).

type VarRank = (Vec<u32>, Vec<(u32, u32)>);

struct BuiltDict {
    plain_dict_bytes: Vec<u8>,
    num_entries: usize,
    var_rank: Option<VarRank>,
}

#[derive(Debug, Clone, Default)]
struct EncodeScratch {
    page_buf: Vec<u8>,
    comp_buf: Vec<u8>,
    dict_indices: Vec<u32>,
    dict_slots: Vec<u32>,
}

fn build_dict<K: Copy>(
    total: usize,
    sc: &mut EncodeScratch,
    at: impl Fn(usize) -> K,
    eb: impl Fn(K) -> usize,
    hash: impl Fn(K) -> u64,
    eq: impl Fn(K, K) -> bool,
    emit: impl Fn(K, &mut Vec<u8>),
) -> Option<BuiltDict> {
    const PROBE_ROWS: usize = 256;
    let (indices, slots) = (&mut sc.dict_indices, &mut sc.dict_slots);
    let init_slots = (total.min(256) * 2).next_power_of_two().max(64);
    slots.clear();
    slots.resize(init_slots, u32::MAX);
    let (mut uniq, mut bytes) = (Vec::with_capacity(total.min(256)), 0usize);
    indices.clear();
    indices.reserve(total.min(PROBE_ROWS));
    for i in 0..total {
        if i == PROBE_ROWS {
            if uniq.len() * 4 > PROBE_ROWS * 3 {
                return None;
            }
            indices.reserve(total - PROBE_ROWS);
        }
        let (k, mask) = (at(i), slots.len() - 1);
        let mut p = (hash(k) as usize) & mask;
        let code = loop {
            let e = slots[p];
            if e == u32::MAX {
                bytes += eb(k);
                let c = uniq.len();
                if c >= MAX_DICT_ENTRIES
                    || bytes > MAX_DICT_BYTES
                    || (i >= 1024 && c * 4 > (i + 1) * 3)
                {
                    return None;
                }
                uniq.push(k);
                slots[p] = c as u32;
                if uniq.len() * 2 >= slots.len() {
                    let nc = slots.len() * 2;
                    slots.clear();
                    slots.resize(nc, u32::MAX);
                    for (idx, &uk) in uniq.iter().enumerate() {
                        let mut q = (hash(uk) as usize) & (nc - 1);
                        while slots[q] != u32::MAX {
                            q = (q + 1) & (nc - 1);
                        }
                        slots[q] = idx as u32;
                    }
                }
                break c as u32;
            }
            if eq(uniq[e as usize], k) {
                break e;
            }
            p = (p + 1) & mask;
        };
        indices.push(code);
    }
    let mut plain_dict_bytes = Vec::with_capacity(bytes);
    uniq.iter().for_each(|&uk| emit(uk, &mut plain_dict_bytes));
    Some(BuiltDict {
        plain_dict_bytes,
        num_entries: uniq.len(),
        var_rank: None,
    })
}

fn try_build_dictionary(
    buf: &ColBuffer,
    kind: ColKind,
    sc: &mut EncodeScratch,
) -> Option<BuiltDict> {
    let n = match buf {
        ColBuffer::Fixed { width, data } => data.len() / *width,
        ColBuffer::VarBytes { offsets, .. } => offsets.len().saturating_sub(1),
    };
    if n == 0 || matches!(kind, ColKind::Bool | ColKind::Null) {
        return None;
    }
    const FIB: u64 = 0x9E37_79B9_7F4A_7C15;
    match buf {
        ColBuffer::Fixed { width: 8, data: d } => {
            let chunks = d.as_chunks::<8>().0;
            build_dict(
                n,
                sc,
                |i| u64::from_le_bytes(chunks[i]),
                |_| 8,
                |v| v.wrapping_mul(FIB) >> 32,
                |a, b| a == b,
                |v, o| o.extend_from_slice(&v.to_le_bytes()),
            )
        }
        ColBuffer::VarBytes {
            data: d,
            offsets: o,
        } => {
            let ld4 = |b: &[u8]| u64::from(u32::from_le_bytes(b.try_into().unwrap()));
            let ld8 = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
            let mut bd = build_dict(
                n,
                sc,
                |i| {
                    let (s, e) = (o[i] + 4, o[i + 1]);
                    let b = &d[s as usize..e as usize];
                    let n = b.len();
                    let tag = if (4..=8).contains(&n) {
                        ld4(&b[..4]) | (ld4(&b[n - 4..]) << 32)
                    } else if n > 16 {
                        ld8(&b[..8])
                            ^ ld8(&b[n - 8..]).rotate_left(17)
                            ^ ld8(&b[(n >> 1) - 4..(n >> 1) + 4]).rotate_left(33)
                    } else if n > 8 {
                        ld8(&b[..8]) ^ ld8(&b[n - 8..]).rotate_left(17)
                    } else {
                        b.iter()
                            .enumerate()
                            .fold(0u64, |a, (k, &c)| a | (u64::from(c) << (k * 8)))
                    };
                    (s, e, tag)
                },
                |(s, e, _)| (e - s) as usize + 4,
                |(s, e, tag)| {
                    (tag.rotate_left(32) ^ tag ^ u64::from(e - s)).wrapping_mul(FIB) >> 32
                },
                |(a, b, ta), (c, e, tc)| {
                    ta == tc
                        && (b - a) == (e - c)
                        && ((b - a) <= 8 || d[a as usize..b as usize] == d[c as usize..e as usize])
                },
                |(s, e, _), out| {
                    out.extend_from_slice(&d[s as usize - 4..e as usize]);
                },
            )?;
            let (mut spans, mut off, mut all_short) =
                (Vec::with_capacity(bd.num_entries), 0usize, true);
            while off + 4 <= bd.plain_dict_bytes.len() {
                let l = ld4(&bd.plain_dict_bytes[off..off + 4]) as usize;
                all_short &= l <= MAX_STAT_BYTES;
                spans.push(((off + 4) as u32, (off + 4 + l) as u32));
                off += 4 + l;
            }
            if all_short && spans.len() == bd.num_entries {
                let mut order: Vec<u32> = (0..bd.num_entries as u32).collect();
                order.sort_unstable_by(|&a, &b| {
                    let ((sa, ea), (sb, eb)) = (spans[a as usize], spans[b as usize]);
                    bd.plain_dict_bytes[sa as usize..ea as usize]
                        .cmp(&bd.plain_dict_bytes[sb as usize..eb as usize])
                });
                let mut rank = vec![0u32; bd.num_entries];
                for (r, &c) in order.iter().enumerate() {
                    rank[c as usize] = r as u32;
                }
                bd.var_rank = Some((rank, order.iter().map(|&c| spans[c as usize]).collect()));
            }
            Some(bd)
        }
        ColBuffer::Fixed { width: w, data: d } => build_dict(
            n,
            sc,
            |i| i,
            |_| *w,
            |i| hash_bytes(&d[i * *w..(i + 1) * *w], DICT_HASH_SEED),
            |a, b| d[a * *w..(a + 1) * *w] == d[b * *w..(b + 1) * *w],
            |i, out| out.extend_from_slice(&d[i * *w..(i + 1) * *w]),
        ),
    }
}

fn encode_plain_values(buf: &ColBuffer, start: usize, count: usize, out: &mut Vec<u8>) {
    if count == 0 {
        return;
    }
    match buf {
        ColBuffer::Fixed { width: 1, data } => {
            out.reserve(count.div_ceil(8));
            for ch in data[start..start + count].chunks(8) {
                out.push(
                    ch.iter()
                        .enumerate()
                        .fold(0u8, |b, (k, &x)| b | (u8::from(x != 0) << k)),
                );
            }
        }
        ColBuffer::Fixed { width, data } => {
            out.extend_from_slice(&data[start * *width..(start + count) * *width]);
        }
        ColBuffer::VarBytes { data, offsets } => {
            out.extend_from_slice(&data[offsets[start] as usize..offsets[start + count] as usize]);
        }
    }
}

fn plain_slice(buf: &ColBuffer, start: usize, count: usize) -> Option<&[u8]> {
    if count == 0 {
        return Some(&[]);
    }
    match buf {
        ColBuffer::Fixed { width: 1, .. } => None,
        ColBuffer::Fixed { width, data } => Some(&data[start * *width..(start + count) * *width]),
        ColBuffer::VarBytes { data, offsets } => {
            Some(&data[offsets[start] as usize..offsets[start + count] as usize])
        }
    }
}

// Metadata records & Thrift encoding.

#[derive(Debug, Clone)]
struct PageIdx((i64, i32, i64), bool, Vec<u8>, Vec<u8>, i64);

#[derive(Debug, Clone)]
struct ColumnChunkRecord {
    sizes: (i64, i64),
    data_off: i64,
    dict_off: Option<i64>,
    stats: StatTracker,
    pages: Vec<PageIdx>,
    valid_page_stats: bool,
    idx: [Option<(i64, i32)>; 2],
}

#[derive(Debug, Clone)]
struct RowGroupRecord {
    columns: Vec<ColumnChunkRecord>,
    num_rows: i64,
    file_offset: i64,
}

fn push_page(
    pt: PageType,
    raw_len: usize,
    payload: &[u8],
    body: (i16, &[i32]),
    bytes: &mut Vec<u8>,
    tots: &mut (i64, i64),
) -> Result<(i64, i32), WriteError> {
    let mut w = Cw::default();
    w.f32(1, pt as i32);
    w.f32(2, to_i32(raw_len, "Parquet page > 2 GiB")?);
    w.f32(3, to_i32(payload.len(), "Parquet page > 2 GiB")?);
    w.fstruct(body.0, |s| {
        for (i, &v) in body.1.iter().enumerate() {
            s.f32((i + 1) as i16, v);
        }
    });
    let hdr = w.finish();
    let (off, comp) = (
        bytes.len() as i64,
        to_i32(hdr.len() + payload.len(), "Parquet page > 2 GiB")?,
    );
    tots.0 += (hdr.len() + raw_len) as i64;
    tots.1 += i64::from(comp);
    bytes.extend_from_slice(&hdr);
    bytes.extend_from_slice(payload);
    Ok((off, comp))
}

fn encode_column_index(kind: ColKind, pages: &[PageIdx]) -> Vec<u8> {
    let (mut prev, mut asc, mut desc, mut nn) = (None::<(&[u8], &[u8])>, true, true, 0usize);
    for p in pages.iter().filter(|p| !p.1) {
        nn += 1;
        if let Some((plo, phi)) = prev {
            asc &= kind.cmp_stat(plo, &p.2) != Ordering::Greater
                && kind.cmp_stat(phi, &p.3) != Ordering::Greater;
            desc &= kind.cmp_stat(plo, &p.2) != Ordering::Less
                && kind.cmp_stat(phi, &p.3) != Ordering::Less;
        }
        prev = Some((&p.2, &p.3));
    }
    let ord = if nn <= 1 {
        0
    } else if asc {
        1
    } else {
        i32::from(desc) * 2
    };
    let mut w = Cw::default();
    w.flist(1, CT_TRUE, pages.len());
    pages.iter().for_each(|p| w.0.push(u8::from(p.1)));
    w.flist(2, CT_BIN, pages.len());
    pages.iter().for_each(|p| w.bin(&p.2));
    w.flist(3, CT_BIN, pages.len());
    pages.iter().for_each(|p| w.bin(&p.3));
    w.f32(4, ord);
    w.flist(5, CT_I64, pages.len());
    pages.iter().for_each(|p| w.zz(p.4));
    w.finish()
}

fn write_schema_element(w: &mut Cw, name: &str, kind: ColKind) {
    w.elem(|w| {
        w.f32(1, kind.physical() as i32);
        if matches!(kind, ColKind::Decimal { w: 16, .. }) {
            w.f32(2, 16);
        }
        w.f32(3, RepetitionType::Optional as i32);
        w.fbin(4, name.as_bytes());
        let lt = |w: &mut Cw, u: i16, f: &dyn Fn(&mut Cw)| w.fstruct(10, |w| w.fstruct(u, f));
        match kind {
            ColKind::Utf8 => {
                w.f32(6, 0);
                lt(w, 1, &|_| {});
            }
            ColKind::Decimal { p, s, .. } => {
                w.f32(6, 5);
                w.f32(7, i32::from(s));
                w.f32(8, i32::from(p));
                lt(w, 5, &|dw| {
                    dw.f32(1, i32::from(s));
                    dw.f32(2, i32::from(p));
                });
            }
            ColKind::Date32 => {
                w.f32(6, 6);
                lt(w, 6, &|_| {});
            }
            ColKind::Timestamp64 { unit, tz_id } => {
                let (ct, uf) = match unit {
                    TimeUnit::Second | TimeUnit::Millisecond => (Some(9), 1),
                    TimeUnit::Microsecond => (Some(10), 2),
                    TimeUnit::Nanosecond => (None, 3),
                };
                if let Some(c) = ct.filter(|_| tz_id != 0) {
                    w.f32(6, c);
                }
                lt(w, 8, &|tw| {
                    tw.hdr(1, if tz_id != 0 { CT_TRUE } else { CT_FALSE });
                    tw.fstruct(2, |uw| uw.fstruct(uf, |_| {}));
                });
            }
            ColKind::UInt64 => {
                w.f32(6, 14);
                lt(w, 10, &|iw| {
                    iw.hdr(1, CT_BYTE);
                    iw.0.push(64);
                    iw.hdr(2, CT_FALSE);
                });
            }
            ColKind::Null => lt(w, 11, &|_| {}),
            _ => {}
        }
    });
}

fn encode_file_metadata(
    cols: &[ColAccumulator],
    codec: CompressionCodec,
    total_rows: i64,
    rgs: &[RowGroupRecord],
) -> Vec<u8> {
    let mut w = Cw::default();
    w.f32(1, 2);
    w.flist(2, CT_STRUCT, 1 + cols.len());
    w.elem(|w| {
        w.fbin(4, b"schema");
        w.f32(5, cols.len() as i32);
    });
    for c in cols {
        write_schema_element(&mut w, &c.name, c.kind);
    }
    w.f64(3, total_rows);
    w.flist(4, CT_STRUCT, rgs.len());
    for (ord, rg) in rgs.iter().enumerate() {
        w.elem(|w| {
            w.flist(1, CT_STRUCT, rg.columns.len());
            for (ci, cc) in rg.columns.iter().enumerate() {
                let col = &cols[ci];
                let encs: &[Encoding] = if cc.dict_off.is_some() {
                    &[Encoding::Rle, Encoding::Plain, Encoding::RleDictionary]
                } else {
                    &[Encoding::Rle, Encoding::Plain]
                };
                w.elem(|w| {
                    w.f64(2, cc.dict_off.unwrap_or(cc.data_off));
                    w.fstruct(3, |m| {
                        m.f32(1, col.kind.physical() as i32);
                        m.flist(2, CT_I32, encs.len());
                        encs.iter().for_each(|&e| m.zz(i64::from(e as i32)));
                        m.flist(3, CT_BIN, 1);
                        m.bin(col.name.as_bytes());
                        m.f32(4, codec as i32);
                        m.f64(5, rg.num_rows);
                        m.f64(6, cc.sizes.0);
                        m.f64(7, cc.sizes.1);
                        m.f64(9, cc.data_off);
                        if let Some(d) = cc.dict_off {
                            m.f64(11, d);
                        }
                        m.fstruct(12, |s| {
                            s.f64(3, cc.stats.null_count);
                            if !cc.stats.has_nan
                                && let (Some(lo), Some(hi)) = (&cc.stats.min, &cc.stats.max)
                            {
                                s.fbin(5, hi);
                                s.fbin(6, lo);
                            }
                        });
                    });
                    for (fid, loc) in [(4, cc.idx[0]), (6, cc.idx[1])] {
                        if let Some((o, n)) = loc {
                            w.f64(fid, o);
                            w.f32(fid + 1, n);
                        }
                    }
                });
            }
            w.f64(2, rg.columns.iter().map(|c| c.sizes.0).sum());
            w.f64(3, rg.num_rows);
            w.f64(5, rg.file_offset);
            w.f64(6, rg.columns.iter().map(|c| c.sizes.1).sum());
            w.fi(7, CT_I16, ord as i64);
        });
    }
    w.fbin(6, b"stury-rs");
    w.finish()
}

// Column-chunk encoder + worker-local parallel BatchChunkBuilder.

struct EncodedRg(usize, Vec<u8>, Vec<ColumnChunkRecord>);

fn encode_column_into(
    col: &ColAccumulator,
    rg_rows: usize,
    opts: &ParquetWriteOptions,
    sc: &mut EncodeScratch,
    bytes: &mut Vec<u8>,
) -> Result<ColumnChunkRecord, WriteError> {
    let (kind, codec) = (col.kind, opts.compression);
    let dict = opts
        .dictionary_encoding
        .then(|| try_build_dictionary(&col.values, kind, sc))
        .flatten();
    let (page_buf, comp_buf, dict_indices) =
        (&mut sc.page_buf, &mut sc.comp_buf, &mut sc.dict_indices);
    let (mut dict_off, mut sizes) = (None, (0i64, 0i64));
    if let Some(d) = &dict {
        dict_off = Some(bytes.len() as i64);
        let p = compress_page(codec, &d.plain_dict_bytes, comp_buf)?;
        let n = to_i32(d.num_entries, "Parquet dict > i32::MAX")?;
        push_page(
            PageType::DictionaryPage,
            d.plain_dict_bytes.len(),
            p,
            (7, &[n, Encoding::Plain as i32]),
            bytes,
            &mut sizes,
        )?;
    }
    let (data_off, mut stats, mut pages, mut valid_page_stats) =
        (bytes.len() as i64, StatTracker::default(), Vec::new(), true);
    let (mut nn, mut row) = (0usize, 0usize);
    let dbw = dict.as_ref().map_or(0u8, |d| {
        (32 - (d.num_entries.saturating_sub(1) as u32).leading_zeros()).max(1) as u8
    });
    while row < rg_rows {
        let end = (row + opts.page_rows).min(rg_rows);
        let cnt = end - row;
        let (defs, nv) = match col.def_levels.as_deref() {
            None => (None, cnt),
            Some(all) => {
                let s = &all[row..end];
                (Some(s), s.iter().filter(|&&d| d != 0).count())
            }
        };
        let ps = if nv > 0
            && let Some(d) = &dict
            && let Some((rank, by_rank)) = &d.var_rank
        {
            let (lo_r, hi_r) =
                dict_indices[nn..nn + nv]
                    .iter()
                    .fold((u32::MAX, 0u32), |(lo, hi), &c| {
                        let r = rank[c as usize];
                        (lo.min(r), hi.max(r))
                    });
            let ((ls, le), (hs, he)) = (by_rank[lo_r as usize], by_rank[hi_r as usize]);
            let mut st = StatTracker {
                null_count: (cnt - nv) as i64,
                ..Default::default()
            };
            st.set(
                &d.plain_dict_bytes[ls as usize..le as usize],
                &d.plain_dict_bytes[hs as usize..he as usize],
            );
            st
        } else {
            compute_page_stats(&col.values, kind, nn, nv, (cnt - nv) as i64)
        };
        stats.merge_from(kind, &ps);
        valid_page_stats &= !ps.bounds_invalid;
        page_buf.clear();
        page_buf.extend_from_slice(&[0; 4]);
        if let Some(vals) = defs {
            let tmp: Vec<u32> = vals.iter().map(|&b| u32::from(b)).collect();
            encode_rle_hybrid(&tmp, 1, page_buf);
        } else {
            write_uleb128((cnt as u64) << 1, page_buf);
            page_buf.push(1);
        }
        let dl = u32::try_from(page_buf.len() - 4)
            .map_err(|_| WriteError::UnsupportedValue("Parquet def levels > 4 GiB"))?;
        page_buf[..4].copy_from_slice(&dl.to_le_bytes());
        let (enc, raw_len, p) = if dict.is_some() {
            page_buf.push(dbw);
            if nv > 0 {
                encode_rle_hybrid(&dict_indices[nn..nn + nv], dbw, page_buf);
            }
            (
                Encoding::RleDictionary,
                page_buf.len(),
                compress_page(codec, page_buf, comp_buf)?,
            )
        } else if codec == CompressionCodec::Snappy
            && let Some(plain) = plain_slice(&col.values, nn, nv)
        {
            let raw_len = page_buf
                .len()
                .checked_add(plain.len())
                .ok_or(WriteError::UnsupportedValue("Parquet page > 2 GiB"))?;
            to_i32(raw_len, "Parquet page > 2 GiB")?;
            let n = match &col.values {
                ColBuffer::Fixed { width, .. } if *width >= 4 => {
                    let fast8 = *width == 8
                        && matches!(
                            kind,
                            ColKind::Int64
                                | ColKind::UInt64
                                | ColKind::Timestamp64 { .. }
                                | ColKind::Decimal { w: 8, .. }
                        )
                        && plain.len() >= 16
                        && ps.min.as_deref().is_some_and(|lo| {
                            ps.max.as_deref().is_some_and(|hi| {
                                lo.len() == 8 && hi.len() == 8 && lo[4..8] == hi[4..8]
                            })
                        });
                    if fast8 {
                        compress_snappy_fixed8(page_buf, plain, comp_buf)
                    } else if *width == 8 {
                        compress_snappy_parts::<8>(page_buf, plain, comp_buf)
                    } else {
                        compress_snappy_parts::<4>(page_buf, plain, comp_buf)
                    }
                }
                ColBuffer::VarBytes { data, offsets } if nv >= 64 => {
                    compress_snappy_varbytes(page_buf, data, &offsets[nn..=nn + nv], comp_buf)
                        .unwrap_or_else(|| compress_snappy_parts::<1>(page_buf, plain, comp_buf))
                }
                _ => compress_snappy_parts::<1>(page_buf, plain, comp_buf),
            };
            (Encoding::Plain, raw_len, &comp_buf[..n])
        } else {
            encode_plain_values(&col.values, nn, nv, page_buf);
            (
                Encoding::Plain,
                page_buf.len(),
                compress_page(codec, page_buf, comp_buf)?,
            )
        };
        let nr = to_i32(cnt, "Parquet page rows > i32::MAX")?;
        let rle = Encoding::Rle as i32;
        let (off, size) = push_page(
            PageType::DataPage,
            raw_len,
            p,
            (5, &[nr, enc as i32, rle, rle]),
            bytes,
            &mut sizes,
        )?;
        pages.push(PageIdx(
            (off, size, row as i64),
            nv == 0,
            ps.min.unwrap_or_default(),
            ps.max.unwrap_or_default(),
            ps.null_count,
        ));
        nn += nv;
        row = end;
    }
    Ok(ColumnChunkRecord {
        sizes,
        data_off,
        dict_off,
        stats,
        pages,
        valid_page_stats,
        idx: [None, None],
    })
}

#[derive(Debug, Clone, Default)]
struct ParquetChunkBuilder {
    opts: ParquetWriteOptions,
    cols: Vec<ColAccumulator>,
    rg_rows: usize,
    scratch: Vec<u8>,
    enc: EncodeScratch,
}

impl ParquetChunkBuilder {
    fn encode_rg_into(
        &mut self,
        rg_bytes: &mut Vec<u8>,
    ) -> Result<(usize, Vec<ColumnChunkRecord>), WriteError> {
        rg_bytes.clear();
        let (rg_rows, mut cols) = (self.rg_rows, Vec::with_capacity(self.cols.len()));
        for col in &self.cols {
            let rec = encode_column_into(col, rg_rows, &self.opts, &mut self.enc, rg_bytes)?;
            cols.push(rec);
        }
        self.cols.iter_mut().for_each(ColAccumulator::clear);
        self.rg_rows = 0;
        Ok((rg_rows, cols))
    }

    fn encode_chunk(&mut self) -> Result<EncodedChunk, WriteError> {
        let est: usize = self.cols.iter().map(ColAccumulator::approx_bytes).sum();
        let mut rg_bytes = Vec::with_capacity(est.min(4 << 20));
        let (rg_rows, cols) = self.encode_rg_into(&mut rg_bytes)?;
        Ok(EncodedChunk {
            rows: rg_rows,
            payload: Box::new(EncodedRg(rg_rows, rg_bytes, cols)),
        })
    }
    fn push_batch_with(
        &mut self,
        batch: &VectorBatch<'_>,
        mut on_full: impl FnMut(&mut Self) -> Result<(), WriteError>,
    ) -> Result<(), WriteError> {
        if batch.columns.len() != self.cols.len() {
            return Err(WriteError::BadOption("batch column count mismatch"));
        }
        for (ci, col) in batch.columns.iter().enumerate() {
            if ColKind::from_logical(&col.logical_type, self.opts.float32_columns.contains(&ci))?
                != self.cols[ci].kind
            {
                return Err(WriteError::BadOption("batch column logical type mismatch"));
            }
        }
        let mut off = 0usize;
        while off < batch.len() {
            let take = (batch.len() - off)
                .min(self.opts.row_group_rows.saturating_sub(self.rg_rows).max(1));
            for (ci, col) in batch.columns.iter().enumerate() {
                self.cols[ci].append_batch(
                    col,
                    batch.sel.as_deref(),
                    off,
                    take,
                    &mut self.scratch,
                )?;
            }
            self.rg_rows += take;
            off += take;
            let bytes: usize = self.cols.iter().map(ColAccumulator::approx_bytes).sum();
            if self.rg_rows >= self.opts.row_group_rows || bytes >= self.opts.max_row_group_bytes {
                on_full(self)?;
            }
        }
        Ok(())
    }
}

impl BatchChunkBuilder for ParquetChunkBuilder {
    fn push_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        done: &mut Vec<EncodedChunk>,
    ) -> Result<(), WriteError> {
        self.push_batch_with(batch, |b| {
            done.push(b.encode_chunk()?);
            Ok(())
        })
    }
    fn finish_chunk(&mut self) -> Result<Option<EncodedChunk>, WriteError> {
        (self.rg_rows > 0).then(|| self.encode_chunk()).transpose()
    }
}

/// Streaming Apache Parquet [`FormatBatchWriter`] flushing row groups in bounded `O(row_group)`
/// RAM directly to [`ByteWrite`].
#[derive(Debug, Clone)]
pub struct ParquetBatchWriter {
    builder: ParquetChunkBuilder,
    rg_buf: Vec<u8>,
    col_names: Vec<String>,
    row_groups: Vec<RowGroupRecord>,
    total_rows: i64,
    bytes_written: u64,
    finished: bool,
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
        if opts.row_group_rows == 0
            || opts.page_rows == 0
            || !matches!(
                opts.compression,
                C::Uncompressed | C::Snappy | C::Gzip | C::Zstd
            )
        {
            return Err(WriteError::BadOption("invalid ParquetWriteOptions"));
        }
        Ok(Self {
            builder: ParquetChunkBuilder {
                opts,
                ..ParquetChunkBuilder::default()
            },
            rg_buf: Vec::new(),
            col_names: Vec::new(),
            row_groups: Vec::new(),
            total_rows: 0,
            bytes_written: 0,
            finished: false,
        })
    }

    fn write_raw(&mut self, out: &mut dyn ByteWrite, b: &[u8]) -> Result<(), WriteError> {
        if self.bytes_written == 0 {
            out.write_all(b"PAR1")?;
            self.bytes_written = 4;
        }
        if !b.is_empty() {
            out.write_all(b)?;
            self.bytes_written += b.len() as u64;
        }
        Ok(())
    }

    fn init_columns(&mut self, schema: &[LogicalType]) -> Result<(), WriteError> {
        if self.builder.cols.is_empty() {
            for (i, lt) in schema.iter().enumerate() {
                let name = self.col_names.get(i).filter(|s| !s.is_empty()).cloned();
                let name = name.unwrap_or_else(|| alloc::format!("col_{i}"));
                let f32c = self.builder.opts.float32_columns.contains(&i);
                self.builder
                    .cols
                    .push(ColAccumulator::new(name, ColKind::from_logical(lt, f32c)?));
            }
        }
        Ok(())
    }

    fn commit_rg_parts(
        &mut self,
        rg_rows: usize,
        rg_bytes: &[u8],
        mut columns: Vec<ColumnChunkRecord>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if rg_rows == 0 {
            return Ok(());
        }
        if self.row_groups.len() >= i16::MAX as usize {
            return Err(WriteError::UnsupportedValue(
                "Parquet row groups > i16::MAX",
            ));
        }
        self.write_raw(out, &[])?;
        let file_offset = self.bytes_written as i64;
        for rec in &mut columns {
            rec.data_off += file_offset;
            if let Some(ref mut d) = rec.dict_off {
                *d += file_offset;
            }
            rec.pages.iter_mut().for_each(|p| p.0.0 += file_offset);
        }
        self.write_raw(out, rg_bytes)?;
        self.row_groups.push(RowGroupRecord {
            columns,
            num_rows: rg_rows as i64,
            file_offset,
        });
        self.total_rows += rg_rows as i64;
        Ok(())
    }

    fn flush_buffered_rg(&mut self, out: &mut dyn ByteWrite) -> Result<(), WriteError> {
        if self.builder.rg_rows == 0 {
            return Ok(());
        }
        let mut buf = core::mem::take(&mut self.rg_buf);
        let res = self.builder.encode_rg_into(&mut buf);
        let commit = res.and_then(|(rows, cols)| self.commit_rg_parts(rows, &buf, cols, out));
        self.rg_buf = buf;
        commit
    }

    fn commit_rg(&mut self, ch: EncodedChunk, out: &mut dyn ByteWrite) -> Result<(), WriteError> {
        let Ok(rg) = ch.payload.downcast::<EncodedRg>() else {
            return Err(WriteError::BadOption("invalid Parquet EncodedChunk"));
        };
        self.commit_rg_parts(rg.0, &rg.1, rg.2, out)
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
            self.init_columns(schema)?;
        }
        self.write_raw(out, &[])
    }
    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if self.finished {
            return Err(WriteError::BadOption("ParquetBatchWriter finished"));
        }
        self.write_raw(out, &[])?;
        if self.builder.cols.is_empty() && !batch.columns.is_empty() {
            let inferred: Vec<_> = batch
                .columns
                .iter()
                .map(|c| c.logical_type.clone())
                .collect();
            self.init_columns(&inferred)?;
        }
        let mut builder = core::mem::take(&mut self.builder);
        let res = builder.push_batch_with(batch, |b| {
            let mut buf = core::mem::take(&mut self.rg_buf);
            let r = b.encode_rg_into(&mut buf);
            let c = r.and_then(|(rows, cols)| self.commit_rg_parts(rows, &buf, cols, out));
            self.rg_buf = buf;
            c
        });
        self.builder = builder;
        res
    }
    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        if !self.finished {
            self.write_raw(out, &[])?;
            self.flush_buffered_rg(out)?;
            if self.builder.opts.write_page_index {
                let mut off = self.bytes_written;
                let mut emit = |b: &[u8]| -> Result<(i64, i32), WriteError> {
                    let m = (off as i64, to_i32(b.len(), "Parquet PageIndex > 2 GiB")?);
                    out.write_all(b)?;
                    off += b.len() as u64;
                    Ok(m)
                };
                for rg in &mut self.row_groups {
                    for (ci, cc) in rg.columns.iter_mut().enumerate() {
                        if cc.pages.is_empty() {
                            continue;
                        }
                        if cc.valid_page_stats {
                            let ci_b = encode_column_index(self.builder.cols[ci].kind, &cc.pages);
                            cc.idx[1] = Some(emit(&ci_b)?);
                        }
                        let mut ow = Cw::default();
                        ow.flist(1, CT_STRUCT, cc.pages.len());
                        for p in &cc.pages {
                            ow.elem(|s| {
                                s.f64(1, p.0.0);
                                s.f32(2, p.0.1);
                                s.f64(3, p.0.2);
                            });
                        }
                        cc.idx[0] = Some(emit(&ow.finish())?);
                    }
                }
                self.bytes_written = off;
            }
            let mut footer = encode_file_metadata(
                &self.builder.cols,
                self.builder.opts.compression,
                self.total_rows,
                &self.row_groups,
            );
            let flen = u32::try_from(footer.len())
                .map_err(|_| WriteError::UnsupportedValue("Parquet footer > 4 GiB"))?;
            footer.extend_from_slice(&flen.to_le_bytes());
            footer.extend_from_slice(b"PAR1");
            self.write_raw(out, &footer)?;
            out.flush()?;
            self.finished = true;
        }
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
    fn new_chunk_builder(&self) -> Option<Box<dyn BatchChunkBuilder>> {
        (!self.builder.cols.is_empty()).then(|| {
            let cols = self
                .builder
                .cols
                .iter()
                .map(|c| ColAccumulator::new(c.name.clone(), c.kind))
                .collect();
            Box::new(ParquetChunkBuilder {
                opts: self.builder.opts.clone(),
                cols,
                ..ParquetChunkBuilder::default()
            }) as Box<dyn BatchChunkBuilder>
        })
    }
    fn commit_chunk(
        &mut self,
        chunk: EncodedChunk,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if self.finished {
            return Err(WriteError::BadOption("ParquetBatchWriter finished"));
        }
        self.flush_buffered_rg(out)?;
        self.commit_rg(chunk, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::parquet::{ParquetReadOptions, ParquetSource};
    use crate::host::OwnedReadAt;
    use crate::io::compress::decompress_snappy;
    use crate::model::columnar::{BufferBacking, BufferBackingList, StringView, TrackedBuf};
    use alloc::sync::Arc;

    #[test]
    fn snappy_fixed8_roundtrips_all_branches() {
        let vals: &[u64] = &[
            0x1234_5678_9ABC_0000,
            0x1234_5678_9ABC_0000, // diff == 0
            0x1234_5678_9ABC_00FF, // m == 7
            0x1234_5678_9ABC_55FF, // m == 6
            0x1234_5678_9A11_55FF, // m == 5
            0x1234_5678_2211_55FF, // m == 4
            0x1234_5699_2211_55FF, // m == 3 (< 4)
            0x1234_AA99_2211_55FF, // m == 2 (< 4)
            0x8834_AA99_2211_55FF, // m == 0 (< 4)
            0x8834_AA99_2211_55FF, // diff == 0 again
        ];
        let mut body = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for (hdr, slice) in [
            (&b""[..], &body[..]),
            (&b"\x04\x00\x00\x00\x14\x01"[..], &body[..]),
            (&b"\x01\x02\x03"[..], &b""[..]),
        ] {
            let mut comp = Vec::new();
            let n = compress_snappy_fixed8(hdr, slice, &mut comp);
            let mut expected = Vec::with_capacity(hdr.len() + slice.len());
            expected.extend_from_slice(hdr);
            expected.extend_from_slice(slice);
            let mut dec = Vec::new();
            decompress_snappy(&comp[..n], &mut dec, expected.len()).unwrap();
            assert_eq!(dec, expected);
        }
    }

    #[test]
    fn snappy_varbytes_roundtrips_prefixes_short_long_and_multipage() {
        let mut data = Vec::new();
        let mut offsets = vec![0u32];
        let mut push_rec = |s: &[u8]| {
            data.extend_from_slice(&(s.len() as u32).to_le_bytes());
            data.extend_from_slice(s);
            offsets.push(data.len() as u32);
        };
        // Page 1 (offsets[0] == 0): shared prefixes (ext_off >= 3), 0/1..=3B strings, >65536B record.
        // Keep average record size <= 52B so the prefix compressor's size heuristic triggers.
        for i in 0..2400usize {
            let s = alloc::format!("pfx_us_east_{i:04}");
            push_rec(s.as_bytes());
        }
        for short in [&b""[..], b"a", b"ab", b"abc"] {
            push_rec(short);
        }
        let huge = vec![b'Z'; 70_000];
        push_rec(&huge);
        let p1_count = 2400 + 4 + 1;

        // Page 2 (offsets[0] > 0): second page with shorter shared prefix.
        for i in 0..72usize {
            let s = alloc::format!("item_{i:03}_tail");
            push_rec(s.as_bytes());
        }

        let hdr = b"\x02\x00\x00\x00\xA0\x01";
        for (slice_offs, label) in [(&offsets[..=p1_count], "p1"), (&offsets[p1_count..], "p2")] {
            let mut comp = Vec::new();
            let n = compress_snappy_varbytes(hdr, &data, slice_offs, &mut comp)
                .expect("varbytes compressor must trigger for shared prefixes");
            let mut expected = Vec::from(&hdr[..]);
            let (base, end) = (slice_offs[0] as usize, *slice_offs.last().unwrap() as usize);
            expected.extend_from_slice(&data[base..end]);
            let mut dec = Vec::new();
            decompress_snappy(&comp[..n], &mut dec, expected.len()).unwrap();
            assert_eq!(dec, expected, "mismatch on {label}");
        }
    }

    #[test]
    fn string_view_outline_13_to_16_staging_single_tail_and_multi_buf() {
        // Single-buffer batch with inline (0..=12B), 13..=16B fast-copy, 13B exact-tail
        // (off + 16 > raw.len()), and >1024B string.
        let mut raw0 = Vec::new();
        let s_fast13 = b"thirteen_char"; // 13B
        let s_fast16 = b"sixteen_char_str"; // 16B
        let s_long = vec![b'L'; 1200];
        let s_tail13 = b"tail_thirteen"; // 13B at very end of raw0 => off + 16 > raw0.len()
        let off_fast13 = raw0.len() as u32;
        raw0.extend_from_slice(s_fast13);
        let off_fast16 = raw0.len() as u32;
        raw0.extend_from_slice(s_fast16);
        let off_long = raw0.len() as u32;
        raw0.extend_from_slice(&s_long);
        let off_tail13 = raw0.len() as u32;
        raw0.extend_from_slice(s_tail13);
        assert!(off_tail13 as usize + 16 > raw0.len());

        let views0 = vec![
            StringView::new_inline(b""),
            StringView::new_inline(b"inline_12_by"),
            StringView::new_outline(s_fast13, 0, off_fast13),
            StringView::new_outline(s_fast16, 0, off_fast16),
            StringView::new_outline(&s_long, 0, off_long),
            StringView::new_outline(s_tail13, 0, off_tail13),
        ];
        let b0 = VectorBatch::dense(
            vec![ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: views0,
                    buffers: BufferBackingList::One(BufferBacking::from_tracked(Arc::new(
                        TrackedBuf::new(raw0),
                    ))),
                },
            )],
            6,
            0,
        );

        // Multi-buffer batch with 14B and 16B outline strings across 2 buffers.
        let raw_a = b"fourteen_bytes".to_vec();
        let raw_b = b"sixteen_bytes_b2".to_vec();
        let views1 = vec![
            StringView::new_outline(&raw_a, 0, 0),
            StringView::new_outline(&raw_b, 1, 0),
        ];
        let b1 = VectorBatch::dense(
            vec![ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: views1,
                    buffers: BufferBackingList::Many(vec![
                        BufferBacking::from_tracked(Arc::new(TrackedBuf::new(raw_a.clone()))),
                        BufferBacking::from_tracked(Arc::new(TrackedBuf::new(raw_b.clone()))),
                    ]),
                },
            )],
            2,
            1,
        );

        let expected: Vec<String> = vec![
            String::new(),
            String::from("inline_12_by"),
            String::from_utf8(s_fast13.to_vec()).unwrap(),
            String::from_utf8(s_fast16.to_vec()).unwrap(),
            String::from_utf8(s_long).unwrap(),
            String::from_utf8(s_tail13.to_vec()).unwrap(),
            String::from_utf8(raw_a).unwrap(),
            String::from_utf8(raw_b).unwrap(),
        ];

        for dict_enc in [false, true] {
            let mut out = Vec::new();
            let mut w = ParquetBatchWriter::with_options(ParquetWriteOptions {
                compression: CompressionCodec::Snappy,
                dictionary_encoding: dict_enc,
                ..ParquetWriteOptions::default()
            })
            .unwrap();
            w.begin(&["s"], &[LogicalType::Utf8], &mut out).unwrap();
            w.write_batch(&b0, &mut out).unwrap();
            w.write_batch(&b1, &mut out).unwrap();
            w.finish(&mut out).unwrap();

            let src = ParquetSource::with_options(
                Arc::new(OwnedReadAt::from_vec(out)),
                ParquetReadOptions::default(),
            )
            .unwrap();
            let mut got = Vec::new();
            let mut st = src.new_worker_state();
            while let Some(mut m) = src.claim_morsel() {
                let mut batch = VectorBatch::new_with_schema(&[LogicalType::Utf8], 0);
                while src.next_batch(&mut m, &mut st, &mut batch).unwrap() {
                    for r in 0..batch.len() {
                        let ScalarValue::Utf8(s) = batch.columns[0].slice_row_typed_scalar(r)
                        else {
                            panic!("expected Utf8");
                        };
                        got.push(s);
                    }
                }
            }
            assert_eq!(got, expected, "mismatch with dict_enc={dict_enc}");
        }
    }
}
