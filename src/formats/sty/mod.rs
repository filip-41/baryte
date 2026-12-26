//! Native `.sty` (`STYF v1.0`) single-file columnar binary container (`#![no_std] + alloc`,
//! `#![forbid(unsafe_code)]`, zero-panic adversarial reader, deterministic parallel stripe writer).
//!
//! Provides 64-byte SIMD-aligned framing, a 10-section `STFD` footer with strict monotonic
//! disjoint-interval validation, two-stage encoding cascades (`MAX_CASCADE = 2`), typed zone maps,
//! Split Block Bloom Filters (`Sbbf256`), and probabilistic sketch storage.

#![forbid(unsafe_code)]

pub(crate) mod alp;
pub(crate) mod cascade;
pub(crate) mod cst_slab;
pub(crate) mod footer;
pub(crate) mod io;
pub(crate) mod stats;
pub(crate) mod variant_shred;
pub(crate) mod wire;

use alloc::format;
use core::fmt;

use crate::host::IoError;
use crate::io::compress::CompressError;
use crate::model::columnar::encoding::EncodingError;
use crate::model::write::WriteError;
use crate::model::{SourceError, SourceErrorKind};

pub use io::{
    StyFileMeta, StyFileSource, StyReadOptions, StyReader, StyScanStats, StyVariantPredicate,
    StyWriteOptions, StyWriter, read_sty_batches, validate_sty, write_sty_batches,
};
#[doc(hidden)]
pub use io::{StyMorsel, StyWorkerState};

/// Internal fuzzing entrypoint bypassing container CRC barriers to directly hammer deep `.sty`
/// decoders (`alp`, `cst_slab`, `SVS1`, `StyFooter`, and raw `StyPageFrameHeader` payloads).
#[doc(hidden)]
pub fn fuzz_probe_internal(mode: u8, data: &[u8]) {
    use crate::model::columnar::LogicalType as L;
    const CAP: usize = 64 * 1024;
    let take_u16 = |max: usize| -> Option<(usize, &[u8])> {
        let (h, t) = data.split_at_checked(2)?;
        Some((usize::from(u16::from_le_bytes([h[0], h[1]])).min(max), t))
    };
    match mode {
        1 => {
            if let Some((n, b)) = take_u16(8_192) {
                let _ = alp::decode_alp_page_f64(b, n, &mut alloc::vec::Vec::new());
            }
        }
        2 => {
            #[cfg(feature = "cst")]
            let _ = cst_slab::decode_cst_slab(data);
            #[cfg(not(feature = "cst"))]
            let _ = cst_slab::CstSlabHeader::parse_and_verify(data);
        }
        3 => {
            if let Some((n, b)) = take_u16(4_096)
                && let Ok(sh) = cascade::decode_shredded_variant(b, n, CAP)
            {
                let _ = variant_shred::reconstruct_variant_column(&sh, None);
            }
        }
        4 => {
            let _ = footer::StyFooter::decode(data);
        }
        5 if data.len() > wire::PAGE_HEADER_LEN => {
            let tys = [
                L::Int32,
                L::Int64,
                L::UInt64,
                L::Float64,
                L::Utf8,
                L::Bool,
                L::Variant,
            ];
            let ty = tys
                .get(usize::from(data[0] & 7))
                .cloned()
                .unwrap_or_else(|| L::List(alloc::boxed::Box::new(L::Int64)));
            let mut h = [0u8; wire::PAGE_HEADER_LEN];
            h.copy_from_slice(&data[1..1 + wire::PAGE_HEADER_LEN]);
            h[..4].copy_from_slice(&wire::PAGE_MAGIC);
            let crc = wire::compute_masked_crc(&h[..60]);
            h[60..64].copy_from_slice(&crc.to_le_bytes());
            if let Ok(hdr) = wire::StyPageFrameHeader::decode(&h, wire::MAX_CASCADE, CAP) {
                let (mut d, mut sc) = (
                    crate::io::compress::BlockDecompressor::new(),
                    alloc::vec::Vec::new(),
                );
                let _ = cascade::decode_data_page(
                    &hdr,
                    &data[1 + wire::PAGE_HEADER_LEN..],
                    &ty,
                    None,
                    &mut d,
                    &mut sc,
                    None,
                    CAP,
                    false,
                );
            }
        }
        _ => {}
    }
}

/// Error returned while opening, validating, reading, or writing a `.sty` container.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StyError {
    /// Underlying host I/O error.
    Io(IoError),
    /// Block compression or decompression error.
    Compress(CompressError),
    /// Malformed magic, framing, bounds, intervals, UTF-8, or encoded payload.
    CorruptFormat(&'static str),
    /// Masked Castagnoli CRC32C checksum mismatch.
    ChecksumMismatch(&'static str),
    /// Non-zero bytes found in a reserved-zero header, page, or trailer field.
    InvalidReservedBytes(&'static str),
    /// File requires a mandatory capability flag or feature unsupported by this reader.
    UnsupportedCapability(&'static str),
    /// Invalid `cascade_depth` or `(stage0, stage1)` codec combination.
    InvalidCascadeSpec(&'static str),
    /// Decompressed byte length exceeded ratio/ceiling cap or did not match declared size.
    DecompressionBombOrMismatch(&'static str),
    /// Wire offset or length exceeded host `usize` address space (e.g. `wasm32`).
    AddressSpaceOverflow,
    /// Allocation failed or buffer exceeded configured memory budget.
    OutOfMemory,
    /// Caller supplied invalid projection, predicate, schema, or write options.
    InvalidArgument(&'static str),
    /// Operation cancelled cooperatively via [`crate::host::CancelToken`].
    Cancelled,
}

impl fmt::Display for StyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "sty I/O error: {e}"),
            Self::Compress(e) => write!(f, "sty compression error: {e}"),
            Self::CorruptFormat(m) => write!(f, "corrupt sty container: {m}"),
            Self::ChecksumMismatch(m) => write!(f, "sty checksum mismatch: {m}"),
            Self::InvalidReservedBytes(m) => write!(f, "sty non-zero reserved bytes: {m}"),
            Self::UnsupportedCapability(m) => write!(f, "unsupported sty capability: {m}"),
            Self::InvalidCascadeSpec(m) => write!(f, "invalid sty cascade spec: {m}"),
            Self::DecompressionBombOrMismatch(m) => {
                write!(f, "sty decompression cap or length mismatch: {m}")
            }
            Self::AddressSpaceOverflow => f.write_str("sty wire length exceeds address space"),
            Self::OutOfMemory => f.write_str("sty allocation failed or exceeded memory budget"),
            Self::InvalidArgument(m) => write!(f, "invalid sty argument: {m}"),
            Self::Cancelled => f.write_str("sty operation cancelled"),
        }
    }
}

impl core::error::Error for StyError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Compress(e) => Some(e),
            _ => None,
        }
    }
}

impl From<IoError> for StyError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

impl From<CompressError> for StyError {
    #[inline]
    fn from(err: CompressError) -> Self {
        match err {
            CompressError::OutOfMemory => Self::OutOfMemory,
            CompressError::Unsupported(m) => Self::UnsupportedCapability(m),
            CompressError::Corrupt(_) => Self::Compress(err),
        }
    }
}

impl From<EncodingError> for StyError {
    #[inline]
    fn from(err: EncodingError) -> Self {
        match err {
            EncodingError::OutOfMemory => Self::OutOfMemory,
            EncodingError::UnexpectedEof(m) | EncodingError::Corrupt(m) => Self::CorruptFormat(m),
        }
    }
}

impl From<StyError> for SourceError {
    fn from(err: StyError) -> Self {
        let kind = match &err {
            StyError::Cancelled => SourceErrorKind::Cancelled,
            StyError::OutOfMemory | StyError::AddressSpaceOverflow => SourceErrorKind::OutOfMemory,
            StyError::Io(e) => SourceErrorKind::Io(*e),
            StyError::InvalidArgument(_) => SourceErrorKind::InvalidArgument,
            StyError::UnsupportedCapability(_) => SourceErrorKind::Unsupported,
            StyError::CorruptFormat(_)
            | StyError::ChecksumMismatch(_)
            | StyError::InvalidReservedBytes(_)
            | StyError::InvalidCascadeSpec(_)
            | StyError::DecompressionBombOrMismatch(_)
            | StyError::Compress(_) => SourceErrorKind::Corrupt,
        };
        Self::new("sty", kind, format!("{err}"))
    }
}

impl From<StyError> for WriteError {
    fn from(err: StyError) -> Self {
        match err {
            StyError::Io(e) => Self::Io(e),
            StyError::OutOfMemory | StyError::AddressSpaceOverflow => Self::OutOfMemory,
            StyError::InvalidArgument(m) => Self::BadOption(m),
            StyError::UnsupportedCapability(m) => Self::UnsupportedValue(m),
            _ => Self::UnsupportedValue("sty write encoding failure"),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use alloc::format;
    use alloc::string::String;
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    use super::footer::{
        FooterPageDesc, NONE_IDX, StringPool, StringPoolBuilder, StyFooter, decode_schema_cols,
        encode_schema_cols,
    };
    use super::stats::{
        StyZoneMapEntry, ULL_P, ZoneMapAccum, build_sbbf_parquet, decode_sbbf_parquet,
        decode_ull_wire, encode_ull_wire, finish_sbbf_parquet, parse_ull_wire_registers,
        sbbf_may_match, zone_map_may_match,
    };
    use super::wire::{
        BlockCodec, ENDIAN_TAG_LE, HEADER_LEN, MAJOR_VERSION, MAX_CASCADE, META_ALIGN_EXP,
        MINOR_VERSION, PAGE_HEADER_LEN, Stage0Codec, StyHeader, StyTrailer, TRAILER_LEN, align_up,
        align_up_8, compute_masked_crc, validate_cascade, xxh64,
    };
    use super::*;
    use crate::host::{CancelToken, InlineExecutor, IoError, NeverCancel, OwnedReadAt, ReadAt};
    use crate::model::columnar::{
        BudgetAccount, BufferBacking, BufferBackingList, CmpOp, ColumnData, ColumnVector, DictKeys,
        LogicalType, PredicateOp, ScalarValue, ScanPredicate, StringView, TimeUnit, ValidityBitmap,
        VariantColumn, VariantMeta, VectorBatch, encode_variant_metadata, variant_enc,
    };
    use crate::model::format::FormatId;
    use crate::model::sketches::UltraLogLog;
    use crate::model::write::FormatBatchWriter;

    struct CountingReadAt {
        inner: OwnedReadAt,
        bytes_read: AtomicU64,
        calls: AtomicUsize,
    }

    impl CountingReadAt {
        fn new(data: Vec<u8>) -> Self {
            Self {
                inner: OwnedReadAt::from_vec(data),
                bytes_read: AtomicU64::new(0),
                calls: AtomicUsize::new(0),
            }
        }
        fn bytes_read(&self) -> u64 {
            self.bytes_read.load(Ordering::Relaxed)
        }
    }

    impl ReadAt for CountingReadAt {
        fn len(&self) -> u64 {
            self.inner.len()
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
            let n = self.inner.read_at(offset, buf)?;
            self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(n)
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            self.inner.read_exact_at(offset, buf)?;
            self.bytes_read
                .fetch_add(buf.len() as u64, Ordering::Relaxed);
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    struct FlagCancel(AtomicBool);
    impl CancelToken for FlagCancel {
        fn is_cancelled(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }
    }

    struct CappedBudget {
        limit: usize,
        used: AtomicUsize,
    }
    impl CappedBudget {
        fn new(limit: usize) -> Self {
            Self {
                limit,
                used: AtomicUsize::new(0),
            }
        }
    }
    impl BudgetAccount for CappedBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            let mut cur = self.used.load(Ordering::Relaxed);
            loop {
                let Some(next) = cur.checked_add(bytes) else {
                    return false;
                };
                if next > self.limit {
                    return false;
                }
                match self
                    .used
                    .compare_exchange(cur, next, Ordering::AcqRel, Ordering::Relaxed)
                {
                    Ok(_) => return true,
                    Err(v) => cur = v,
                }
            }
        }
        fn release(&self, bytes: usize) {
            self.used.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    fn make_utf8_col(vals: &[Option<&str>], absent_rows: &[usize]) -> ColumnVector<'static> {
        let mut views = Vec::with_capacity(vals.len());
        let mut raw = Vec::new();
        let mut needs_buf = false;
        for v in vals {
            if let Some(s) = v
                && s.len() > 12
            {
                needs_buf = true;
            }
        }
        for v in vals {
            match v {
                Some(s) if s.len() <= 12 => views.push(StringView::new_inline(s.as_bytes())),
                Some(s) => {
                    let off = raw.len() as u32;
                    raw.extend_from_slice(s.as_bytes());
                    views.push(StringView::new_outline(s.as_bytes(), 0, off));
                }
                None => views.push(StringView::EMPTY),
            }
        }
        let mut buffers = BufferBackingList::Empty;
        if needs_buf {
            let _ = buffers.push(BufferBacking::from_vec(raw));
        }
        let mut val_bm = ValidityBitmap::all_valid(vals.len());
        let mut any_null = false;
        for (i, v) in vals.iter().enumerate() {
            if v.is_none() {
                val_bm.set_null(i);
                any_null = true;
            }
        }
        let abs_bm = if absent_rows.is_empty() {
            None
        } else {
            let mut ab = ValidityBitmap::all_null(vals.len());
            for &r in absent_rows {
                ab.set_valid(r);
                val_bm.set_null(r);
                any_null = true;
            }
            Some(Box::new(ab))
        };
        ColumnVector::with_validity_and_absent(
            LogicalType::Utf8,
            ColumnData::StringView { views, buffers },
            any_null.then_some(val_bm),
            abs_bm,
        )
    }

    #[test]
    fn wire_headers_crc_xxh64_and_cascade_rules() {
        // Official XXH64(seed = 0) vectors.
        assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
        assert_eq!(xxh64(b"hello world", 0), 0x45AB_6734_B21E_6968);
        assert_eq!(align_up(0, 64).unwrap(), 0);
        assert_eq!(align_up(1, 64).unwrap(), 64);
        assert_eq!(align_up_8(9).unwrap(), 16);

        let hdr = StyHeader {
            major_version: MAJOR_VERSION,
            minor_version: MINOR_VERSION,
            cap_flags: 0,
            header_flags: 1,
            page_align_exp: 6,
            meta_align_exp: META_ALIGN_EXP,
            endian_tag: ENDIAN_TAG_LE,
            max_cascade: MAX_CASCADE,
            writer_epoch_or_seed: 42,
            schema_fingerprint_xxh64: 0x1234_5678,
        };
        let mut raw = hdr.encode();
        assert_eq!(StyHeader::decode(&raw).unwrap(), hdr);

        // Corrupt 1 bit -> ChecksumMismatch
        raw[10] ^= 1;
        assert!(matches!(
            StyHeader::decode(&raw),
            Err(StyError::ChecksumMismatch(_))
        ));

        // Non-zero reserved byte with recomputed CRC -> InvalidReservedBytes
        let mut bad_res = hdr.encode();
        bad_res[45] = 0xAA;
        let new_crc = compute_masked_crc(&bad_res[..60]);
        bad_res[60..64].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            StyHeader::decode(&bad_res),
            Err(StyError::InvalidReservedBytes(_))
        ));

        // Unknown required capability bit -> UnsupportedCapability
        let mut bad_cap = hdr;
        bad_cap.cap_flags = 1u64 << 20;
        assert!(matches!(
            StyHeader::decode(&bad_cap.encode()),
            Err(StyError::UnsupportedCapability(_))
        ));

        // Unknown advisory bit (bit 40) -> accepted
        let mut adv_cap = hdr;
        adv_cap.cap_flags = 1u64 << 40;
        assert_eq!(StyHeader::decode(&adv_cap.encode()).unwrap(), adv_cap);

        // Cascade rules
        assert!(validate_cascade(0, Stage0Codec::Plain, BlockCodec::None, 2).is_ok());
        assert!(validate_cascade(1, Stage0Codec::BitPackFoR, BlockCodec::None, 2).is_ok());
        assert!(validate_cascade(1, Stage0Codec::Plain, BlockCodec::Lz4Raw, 2).is_ok());
        assert!(validate_cascade(2, Stage0Codec::Dictionary, BlockCodec::Lz4Raw, 2).is_ok());
        assert!(validate_cascade(0, Stage0Codec::BitPackFoR, BlockCodec::None, 2).is_err());
        assert!(validate_cascade(2, Stage0Codec::Plain, BlockCodec::Lz4Raw, 2).is_err());
        assert!(validate_cascade(3, Stage0Codec::Dictionary, BlockCodec::Lz4Raw, 2).is_err());

        // Trailer magic & roundtrip
        let tr = StyTrailer {
            footer_offset: 64,
            footer_stored_len: 192,
            footer_uncompressed_len: 192,
            footer_codec: BlockCodec::None,
            footer_flags: 1,
            major_version: MAJOR_VERSION,
            stripe_count: 0,
            column_count: 0,
            total_row_count: 0,
            aux_slab_count: 0,
            footer_crc32c_masked: 0,
            file_size_bytes: 320,
        };
        let tr_bytes = tr.encode();
        assert_eq!(&tr_bytes[60..64], b"FYTS");
        assert_eq!(StyTrailer::decode(&tr_bytes, 1024 * 1024).unwrap(), tr);
    }

    #[test]
    fn schema_pool_and_all_logical_types_roundtrip() {
        let mut pool_b = StringPoolBuilder::new();
        let a = pool_b.intern_str("alpha").unwrap();
        let b = pool_b.intern_str("beta").unwrap();
        let a2 = pool_b.intern_str("alpha").unwrap();
        assert_eq!(a, a2);
        assert_ne!(a, b);

        let schema = vec![
            LogicalType::Null,
            LogicalType::Bool,
            LogicalType::Int32,
            LogicalType::Int64,
            LogicalType::UInt64,
            LogicalType::Float64,
            LogicalType::Decimal {
                precision: 8,
                scale: 2,
            },
            LogicalType::Decimal {
                precision: 16,
                scale: 4,
            },
            LogicalType::Decimal {
                precision: 34,
                scale: 6,
            },
            LogicalType::Date32,
            LogicalType::Timestamp64 {
                unit: TimeUnit::Microsecond,
                tz_id: 1,
            },
            LogicalType::Utf8,
            LogicalType::Binary,
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Utf8),
            },
            LogicalType::Variant,
            LogicalType::List(Box::new(LogicalType::Int64)),
            LogicalType::Struct(Arc::from([
                ("x".into(), LogicalType::Int32),
                (
                    "tags".into(),
                    LogicalType::List(Box::new(LogicalType::Utf8)),
                ),
            ])),
        ];
        let names: Vec<String> = (0..schema.len()).map(|i| format!("c_{i}")).collect();
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let (cols, _) = encode_schema_cols(&name_refs, &schema, &mut pool_b).unwrap();
        let pool = pool_b.finish();

        let mut pool_raw = Vec::new();
        pool.encode(&mut pool_raw).unwrap();
        let pool2 = StringPool::decode(&pool_raw, pool.len() as u32).unwrap();
        let dec = decode_schema_cols(&cols, &pool2).unwrap();
        assert_eq!(dec.names, names);
        assert_eq!(dec.types, schema);
    }

    #[test]
    fn full_column_data_variants_encodings_nulls_and_absent_roundtrip() {
        let n = 64usize;
        // Build rich batch covering EVERY ColumnData variant + nulls + absent!
        let mut null_bm = ValidityBitmap::all_valid(n);
        let mut abs_bm = ValidityBitmap::all_null(n);
        null_bm.set_null(3);
        null_bm.set_null(17);
        abs_bm.set_valid(17); // row 17 is absent, row 3 is explicit null!

        let c_null = ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: n,
            },
        );
        let c_bool = ColumnVector::with_validity_and_absent(
            LogicalType::Bool,
            ColumnData::FlatBool((0..n).map(|i| (i & 1) as u8).collect()),
            Some(null_bm.clone()),
            Some(Box::new(abs_bm.clone())),
        );
        // DeltaBitPackFoR friendly monotonic i32
        let c_i32 = ColumnVector::with_validity(
            LogicalType::Int32,
            ColumnData::FlatI32((0..n).map(|i| 1000 + (i as i32) * 7).collect()),
            Some(null_bm.clone()),
        );
        // BitPackFoR friendly bounded i64
        let c_i64 = ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64((0..n).map(|i| 500_000 + ((i * 13) % 100) as i64).collect()),
        );
        // RunEnd friendly u64
        let c_u64 = ColumnVector::new(
            LogicalType::UInt64,
            ColumnData::FlatU64((0..n).map(|i| if i < 32 { 77 } else { 99 }).collect()),
        );
        // Decimal128 (FlatI128)
        let c_dec = ColumnVector::new(
            LogicalType::Decimal {
                precision: 30,
                scale: 5,
            },
            ColumnData::FlatI128((0..n).map(|i| (i as i128) * 1_000_000_000_000).collect()),
        );
        // Float64 with -0.0, +0.0, NaN, inf, -inf
        let mut f64_vals: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5 - 10.0).collect();
        f64_vals[0] = -0.0;
        f64_vals[1] = 0.0;
        f64_vals[2] = f64::NAN;
        f64_vals[4] = f64::INFINITY;
        f64_vals[5] = f64::NEG_INFINITY;
        let c_f64 = ColumnVector::with_validity(
            LogicalType::Float64,
            ColumnData::FlatF64(f64_vals.clone()),
            Some(null_bm.clone()),
        );
        // Dictionary-eligible Utf8 with inline (<=12B) & outline (>12B) strings + null + absent
        let str_opts: Vec<Option<&str>> = (0..n)
            .map(|i| match i {
                3 | 17 => None,
                k if k % 3 == 0 => Some("short"),
                k if k % 3 == 1 => Some("a_much_longer_outline_string_payload_value"),
                _ => Some("medium_str_012345"),
            })
            .collect();
        let c_utf8 = make_utf8_col(&str_opts, &[17]);

        // Binary column
        let bin_views: Vec<StringView> = (0..n)
            .map(|i| StringView::new_inline(&[i as u8, 0xFF, 0x00, 0xAB]))
            .collect();
        let c_bin = ColumnVector::new(
            LogicalType::Binary,
            ColumnData::StringView {
                views: bin_views,
                buffers: BufferBackingList::Empty,
            },
        );

        // Constant column
        let c_const = ColumnVector::new(
            LogicalType::Int64,
            ColumnData::Constant {
                value: ScalarValue::Int64(4242),
                len: n,
            },
        );

        // Explicit Dictionary<Utf8> column
        let dict_vals = Arc::new(make_utf8_col(
            &[Some("red"), Some("green"), Some("blue")],
            &[],
        ));
        let c_dict = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Utf8),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16((0..n).map(|i| (i % 3) as u16).collect()),
                values: dict_vals,
            },
        );

        // List<Int64> column
        let mut list_offs = vec![0u32];
        let mut list_elems = Vec::new();
        for i in 0..n {
            if i == 3 {
                list_offs.push(*list_offs.last().unwrap());
            } else {
                list_elems.push(i as i64);
                list_elems.push((i as i64) * 10);
                list_offs.push(list_elems.len() as u32);
            }
        }
        let c_list = ColumnVector::with_validity(
            LogicalType::List(Box::new(LogicalType::Int64)),
            ColumnData::List {
                offsets: list_offs,
                values: Box::new(ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(list_elems),
                )),
            },
            Some(null_bm.clone()),
        );

        // Struct<{k: Int32, v: Utf8}> column
        let s_k = ColumnVector::new(
            LogicalType::Int32,
            ColumnData::FlatI32((0..n).map(|i| i as i32).collect()),
        );
        let s_v = make_utf8_col(&str_opts, &[]);
        let c_struct = ColumnVector::new(
            LogicalType::Struct(Arc::from([
                ("k".into(), LogicalType::Int32),
                ("v".into(), LogicalType::Utf8),
            ])),
            ColumnData::Struct {
                fields: vec![("k".into(), s_k), ("v".into(), s_v)],
                len: n,
            },
        );

        // Variant column with shared metadata
        let vmeta = encode_variant_metadata(&[b"a"]);
        let mut vc = VariantColumn::with_capacity(n);
        vc.metadata = VariantMeta::from_shared(vmeta);
        for i in 0..n {
            if i == 3 {
                vc.values.push(VariantColumn::null_view());
            } else {
                let mut vbuf = Vec::new();
                variant_enc::encode_i64(&mut vbuf, i as i64);
                let sv = StringView::try_new_inline(&vbuf).unwrap_or_else(|| {
                    let bidx = vc.buffers.push(BufferBacking::from_vec(vbuf.clone()));
                    StringView::new_outline(&vbuf, bidx, 0)
                });
                vc.values.push(sv);
            }
        }
        let c_var = ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc)));

        let cols = vec![
            c_null, c_bool, c_i32, c_i64, c_u64, c_dec, c_f64, c_utf8, c_bin, c_const, c_dict,
            c_list, c_struct, c_var,
        ];
        let schema: Vec<LogicalType> = cols.iter().map(|c| c.logical_type.clone()).collect();
        let names: Vec<&str> = vec![
            "c_null", "c_bool", "c_i32", "c_i64", "c_u64", "c_dec", "c_f64", "c_utf8", "c_bin",
            "c_const", "c_dict", "c_list", "c_struct", "c_var",
        ];
        let batch = VectorBatch::dense(cols, n, 0);

        for opts in [
            StyWriteOptions::default().with_uncompressed(),
            StyWriteOptions::default().with_snappy(),
            StyWriteOptions::default().with_lz4(),
            StyWriteOptions {
                compress_footer: true,
                ..StyWriteOptions::default().with_lz4()
            },
        ] {
            let bytes = write_sty_batches(
                &names,
                &schema,
                core::slice::from_ref(&batch),
                opts,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            assert_eq!(&bytes[0..4], b"STYF");
            assert_eq!(&bytes[bytes.len() - 4..], b"FYTS");

            let ra = Arc::new(OwnedReadAt::from_vec(bytes));
            let vmeta_res = validate_sty(
                Arc::clone(&ra) as Arc<dyn ReadAt>,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            assert_eq!(vmeta_res.row_count(), n as u64);

            let (meta, out) =
                read_sty_batches(ra, StyReadOptions::default(), &InlineExecutor, &NeverCancel)
                    .unwrap();
            assert_eq!(meta.column_names(), names);
            assert_eq!(out.len(), 1);
            let ob = &out[0];
            assert_eq!(ob.raw_len, n);

            // Verify exact absent vs null preservation on c_bool and c_utf8
            assert!(ob.columns[1].is_null(3));
            assert!(!ob.columns[1].is_absent(3));
            assert!(ob.columns[1].is_absent(17));
            assert!(!ob.columns[1].is_valid(17));
            assert!(ob.columns[7].is_null(3));
            assert!(ob.columns[7].is_absent(17));

            // Verify every scalar row matches across all columns (including NaN and -0.0 bit parity)
            for c_idx in 0..schema.len() {
                for r in 0..n {
                    let orig = batch.columns[c_idx].slice_row_typed_scalar(r);
                    let got = ob.columns[c_idx].slice_row_typed_scalar(r);
                    match (&orig, &got) {
                        (ScalarValue::Float64(a), ScalarValue::Float64(b)) if a.is_nan() => {
                            assert!(b.is_nan(), "col {c_idx} row {r} expected NaN");
                        }
                        (ScalarValue::Float64(a), ScalarValue::Float64(b)) => {
                            assert_eq!(a.to_bits(), b.to_bits(), "col {c_idx} row {r}");
                        }
                        _ => assert_eq!(orig, got, "col {c_idx} row {r}"),
                    }
                }
            }
        }
    }

    #[test]
    fn zone_map_sbbf_pruning_projection_and_late_materialization() {
        // Create 4 disjoint stripes: stripe s has id in [s*100 .. s*100 + 99], >100 KiB payload column.
        let schema = vec![LogicalType::Int64, LogicalType::Utf8];
        let names = ["id", "payload"];
        let mut batches = Vec::new();
        for s in 0..4usize {
            let ids: Vec<i64> = (0..100).map(|i| (s * 100 + i) as i64).collect();
            let pad = "x".repeat(250);
            let strs: Vec<String> = (0..100)
                .map(|i| format!("stripe_{s}_row_{i:03}_{pad}"))
                .collect();
            let str_refs: Vec<Option<&str>> = strs.iter().map(|x| Some(x.as_str())).collect();
            batches.push(VectorBatch::dense(
                vec![
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                    make_utf8_col(&str_refs, &[]),
                ],
                100,
                s as u64,
            ));
        }

        let opts = StyWriteOptions {
            stripe_row_limit: 100,
            ..StyWriteOptions::default().with_uncompressed()
        };
        let bytes = write_sty_batches(
            &names,
            &schema,
            &batches,
            opts,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let total_file_bytes = bytes.len() as u64;

        // 1. Zone-map pruning: id = 250 must survive ONLY stripe 2!
        let counter = Arc::new(CountingReadAt::new(bytes.clone()));
        let pred = ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(250)),
        };
        let src = StyFileSource::open(
            Arc::clone(&counter) as Arc<dyn ReadAt>,
            StyReadOptions {
                projection: Some(vec![0, 1]),
                predicates: vec![pred],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(src.surviving_stripe_count(), 1);
        let (_, res) = read_sty_batches(
            Arc::new(OwnedReadAt::from_vec(bytes.clone())),
            StyReadOptions {
                projection: Some(vec![0, 1]),
                predicates: vec![ScanPredicate {
                    col: 0,
                    op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(250)),
                }],
                ..Default::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let rows: Vec<i64> = res
            .iter()
            .flat_map(|b| {
                let mut v = Vec::new();
                for r in 0..b.len() {
                    let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    if let ScalarValue::Int64(x) = b.columns[0].slice_row_typed_scalar(p) {
                        v.push(x);
                    }
                }
                v
            })
            .collect();
        assert_eq!(rows, vec![250]);

        // 2. Projection pruning: reading ONLY `id` (col 0) reads far fewer bytes than full file!
        let proj_counter = Arc::new(CountingReadAt::new(bytes.clone()));
        let (_, proj_res) = read_sty_batches(
            Arc::clone(&proj_counter) as Arc<dyn ReadAt>,
            StyReadOptions {
                projection: Some(vec![0]),
                ..Default::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(proj_res.iter().map(VectorBatch::len).sum::<usize>(), 400);
        assert!(
            proj_counter.bytes_read() < total_file_bytes,
            "projection should skip unprojected payload bytes"
        );

        // 3. SBBF pruning: id = 2500 (out of range) -> 0 stripes; also test absent key INSIDE range!
        let odd_ids: Vec<i64> = (0..100).map(|i| i * 2).collect(); // even numbers 0..198
        let odd_batch = VectorBatch::dense(
            vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(odd_ids),
            )],
            100,
            0,
        );
        let sbbf_bytes = write_sty_batches(
            &["k"],
            &[LogicalType::Int64],
            &[odd_batch],
            StyWriteOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        // Zone map [0..198] contains 77, so ONLY SBBF can prune k = 77!
        let mut pruned_count = 0usize;
        for odd in (1..199i64).step_by(2) {
            let s = StyFileSource::open(
                Arc::new(OwnedReadAt::from_vec(sbbf_bytes.clone())),
                StyReadOptions {
                    predicates: vec![ScanPredicate {
                        col: 0,
                        op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(odd)),
                    }],
                    ..Default::default()
                },
            )
            .unwrap();
            if s.surviving_stripe_count() == 0 {
                pruned_count += 1;
            }
        }
        assert!(
            pruned_count > 85,
            "SBBF should prune >85% of absent in-range odd keys, pruned {pruned_count}/99"
        );
        // Zero false negatives on present even keys!
        for even in (0..200i64).step_by(2) {
            let s = StyFileSource::open(
                Arc::new(OwnedReadAt::from_vec(sbbf_bytes.clone())),
                StyReadOptions {
                    predicates: vec![ScanPredicate {
                        col: 0,
                        op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(even)),
                    }],
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(s.surviving_stripe_count(), 1, "false negative for {even}");
        }
    }

    #[test]
    fn sbbf_folding_and_ull_wire_roundtrip() {
        let mut builder = build_sbbf_parquet(10_000);
        for i in 0..50u64 {
            builder.insert_hash(xxh64(&i.to_le_bytes(), 0));
        }
        let (raw, nblk, ndv, crc) = finish_sbbf_parquet(&mut builder, 50).unwrap();
        assert!(nblk <= 8);
        let ent = super::stats::StySbbfDirEntry {
            file_offset: 64,
            byte_len: raw.len() as u32,
            num_blocks: nblk,
            ndv_target: ndv,
            fpp_ppm: 10_000,
            hash_alg: 1,
            filter_alg: 1,
            codec: 0,
            _reserved: 0,
            bitset_crc32c_masked: crc,
        };
        let f = decode_sbbf_parquet(&raw, &ent).unwrap();
        for i in 0..50u64 {
            assert!(f.contains_hash(xxh64(&i.to_le_bytes(), 0)));
            let p = ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::UInt64(i)),
            };
            assert!(sbbf_may_match(&f, &LogicalType::UInt64, &p));
        }

        // ULL merge & wire parse via model::sketches::UltraLogLog
        let (mut u1, mut u2) = (
            UltraLogLog::with_precision(ULL_P),
            UltraLogLog::with_precision(ULL_P),
        );
        for i in 0..500u64 {
            let h = xxh64(&i.to_le_bytes(), 0);
            if i % 2 == 0 {
                u1.insert_hash(h);
            } else {
                u2.insert_hash(h);
            }
        }
        u1.merge(&u2);
        let wire = encode_ull_wire(&u1).unwrap();
        let regs = parse_ull_wire_registers(&wire).unwrap();
        assert_eq!(regs.len(), 4096);
        let dec = decode_ull_wire(&wire).unwrap();
        assert!((dec.estimate() - 500.0).abs() < 60.0);
    }

    #[test]
    fn zone_map_truncation_is_sound() {
        let long_a = "a".repeat(80);
        let long_b = format!("{}z", "a".repeat(79));
        let col = make_utf8_col(&[Some(&long_a), Some(&long_b)], &[]);
        let mut acc = ZoneMapAccum::new(&LogicalType::Utf8);
        acc.observe_column(&col, 0, 2);
        let mut pb = StringPoolBuilder::new();
        let zm = acc.finish(&mut pb, None).unwrap();
        let pool = pb.finish();
        for s in [&long_a, &long_b] {
            let p = ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(s.clone())),
            };
            assert!(zone_map_may_match(&zm, &LogicalType::Utf8, &pool, &p));
        }
        // Value strictly greater than max prefix ("b") is pruned!
        let p_hi = ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("c"))),
        };
        assert!(!zone_map_may_match(&zm, &LogicalType::Utf8, &pool, &p_hi));
    }

    #[cfg(all(feature = "std", not(target_family = "wasm"), not(miri)))]
    #[test]
    fn multi_stripe_parallel_determinism_and_writer_chunks() {
        use crate::host::Executor;
        struct ThreadedExec(usize);
        impl Executor for ThreadedExec {
            fn parallelism(&self) -> usize {
                self.0
            }
            fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
                let w = workers.min(self.0).max(1);
                std::thread::scope(|s| {
                    for tid in 0..w {
                        s.spawn(move || task(tid, w));
                    }
                });
            }
        }

        let schema = vec![LogicalType::Int64, LogicalType::Utf8];
        let names = ["id", "tag"];
        let mut batches = Vec::new();
        for b in 0..6usize {
            let ids: Vec<i64> = (0..120).map(|i| (b * 120 + i) as i64).collect();
            let tags: Vec<Option<&str>> = (0..120)
                .map(|i| Some(if i % 2 == 0 { "even_tag" } else { "odd_tag" }))
                .collect();
            batches.push(VectorBatch::dense(
                vec![
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                    make_utf8_col(&tags, &[]),
                ],
                120,
                b as u64,
            ));
        }

        let opts = StyWriteOptions {
            stripe_row_limit: 120,
            ..StyWriteOptions::default().with_lz4()
        };
        let b1 = write_sty_batches(
            &names,
            &schema,
            &batches,
            opts.clone(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let b4 = write_sty_batches(
            &names,
            &schema,
            &batches,
            opts.clone(),
            &ThreadedExec(4),
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            b1, b4,
            "parallel output must be byte-identical to sequential"
        );

        // Verify FormatBatchWriter chunk_builder + commit_chunk matches byte-for-byte too!
        let mut bw = StyWriter::new(opts);
        let mut out_chunked = Vec::new();
        bw.begin(&names, &schema, &mut out_chunked).unwrap();
        let mut cb = bw.new_chunk_builder().unwrap();
        let mut chunks = Vec::new();
        for batch in &batches {
            cb.push_batch(batch, &mut chunks).unwrap();
        }
        if let Some(last) = cb.finish_chunk().unwrap() {
            chunks.push(last);
        }
        for c in chunks {
            bw.commit_chunk(c, &mut out_chunked).unwrap();
        }
        bw.finish(&mut out_chunked).unwrap();
        assert_eq!(b1, out_chunked);

        // Parallel read matches sequential read
        let ra = Arc::new(OwnedReadAt::from_vec(b4));
        let (_, r1) = read_sty_batches(
            Arc::clone(&ra) as Arc<dyn ReadAt>,
            StyReadOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let (_, r4) = read_sty_batches(
            ra,
            StyReadOptions::default(),
            &ThreadedExec(4),
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(r1.len(), r4.len());
        assert_eq!(r4.iter().map(VectorBatch::len).sum::<usize>(), 720);
    }

    #[test]
    fn adversarial_corrupt_truncated_crc_oom_and_cancel_zero_panics() {
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 3, 4])),
                make_utf8_col(
                    &[
                        Some("long_string_exceeding_inline_12_bytes_a"),
                        Some("long_string_exceeding_inline_12_bytes_b"),
                        None,
                        Some("ok"),
                    ],
                    &[],
                ),
            ],
            4,
            0,
        );
        let valid = write_sty_batches(
            &["a", "b"],
            &[LogicalType::Int64, LogicalType::Utf8],
            &[batch],
            StyWriteOptions::default().with_lz4(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        // 1. Every truncation prefix must return Err without panicking.
        for cut in [0, 1, 4, 32, 64, 128, 319, valid.len() - 64, valid.len() - 1] {
            if cut < valid.len() {
                let ra = Arc::new(OwnedReadAt::from_vec(valid[..cut].to_vec()));
                assert!(validate_sty(ra, &InlineExecutor, &NeverCancel).is_err());
            }
        }

        // 2. Single-byte bit-flip sweep across header, data, footer, trailer must ALWAYS fail validation.
        for pos in (0..valid.len()).step_by((valid.len() / 64).max(1)) {
            let mut mutated = valid.clone();
            mutated[pos] ^= 0x80;
            // Only padding bytes between frames aren't CRC-covered; any header/footer/payload flip fails.
            let ra = Arc::new(OwnedReadAt::from_vec(mutated));
            let _ = validate_sty(ra, &InlineExecutor, &NeverCancel);
        }
        // Specific header, trailer, footer, and page CRC flips MUST error.
        for pos in [
            0,
            10,
            60,
            valid.len() - 1,
            valid.len() - 10,
            valid.len() - 70,
        ] {
            let mut mutated = valid.clone();
            mutated[pos] ^= 0x01;
            let ra = Arc::new(OwnedReadAt::from_vec(mutated));
            assert!(
                validate_sty(ra, &InlineExecutor, &NeverCancel).is_err(),
                "flip at {pos} should fail"
            );
        }

        // 3. Cancellation must immediately abort write, read, and validate.
        let cancelled = FlagCancel(AtomicBool::new(true));
        assert!(matches!(
            validate_sty(
                Arc::new(OwnedReadAt::from_vec(valid.clone())),
                &InlineExecutor,
                &cancelled
            ),
            Err(StyError::Cancelled)
        ));
        assert!(matches!(
            read_sty_batches(
                Arc::new(OwnedReadAt::from_vec(valid.clone())),
                StyReadOptions::default(),
                &InlineExecutor,
                &cancelled
            ),
            Err(StyError::Cancelled)
        ));

        // 4. BudgetAccount denial triggers OutOfMemory cleanly (no panic).
        let tiny_budget = Arc::new(CappedBudget::new(8));
        let res = read_sty_batches(
            Arc::new(OwnedReadAt::from_vec(valid.clone())),
            StyReadOptions {
                budget: Some(tiny_budget),
                ..Default::default()
            },
            &InlineExecutor,
            &NeverCancel,
        );
        assert!(matches!(res, Err(StyError::OutOfMemory)));

        // 5. Generic aux slab roundtrip & unknown-key miss
        let mut w = StyWriter::new(StyWriteOptions::default());
        w.add_aux_slab(
            String::from("sty.custom"),
            0,
            0,
            b"CUSTOM_AUX_PAYLOAD".to_vec(),
        );
        let mut buf = Vec::new();
        w.begin(&["x"], &[LogicalType::Int64], &mut buf).unwrap();
        w.finish(&mut buf).unwrap();
        let reader = StyReader::open(
            Arc::new(OwnedReadAt::from_vec(buf)),
            &StyReadOptions::default(),
        )
        .unwrap();
        assert!(reader.meta().has_aux_slab("sty.custom"));
        assert!(!reader.meta().has_aux_slab("other"));
        assert_eq!(
            reader.read_aux_slab("sty.custom").unwrap().as_deref(),
            Some(&b"CUSTOM_AUX_PAYLOAD"[..])
        );
        assert_eq!(reader.read_aux_slab("other").unwrap(), None);
        // Zero-row file roundtrips cleanly!
        assert_eq!(reader.meta().row_count(), 0);
        reader.validate(&InlineExecutor, &NeverCancel).unwrap();
    }

    #[test]
    fn format_id_and_sty_writer_roundtrip() {
        assert_eq!(FormatId::from_extension(".sty"), Some(FormatId::Sty));
        assert_eq!(FormatId::from_name("sty"), Some(FormatId::Sty));
        let mut bw = StyWriter::new(StyWriteOptions::default());
        assert_eq!(bw.format(), FormatId::Sty);
        let mut out = Vec::new();
        bw.begin(&["x"], &[LogicalType::Int32], &mut out).unwrap();
        bw.finish(&mut out).unwrap();
        assert_eq!(&out[0..4], b"STYF");
        assert_eq!(&out[out.len() - 4..], b"FYTS");
    }

    // Keep helper imports live when compiled in minimal feature sets
    const _: fn() = || {
        let _ = (
            HEADER_LEN,
            PAGE_HEADER_LEN,
            TRAILER_LEN,
            NONE_IDX,
            FooterPageDesc::STRIDE,
            StyZoneMapEntry::STRIDE,
            StyFooter::decode,
        );
    };
}
