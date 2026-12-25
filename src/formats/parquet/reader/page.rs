//! Parquet page opening, dictionary decoding, skipping, and value materialization.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::io::compress::{BlockDecompressor, Codec};
use crate::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, DynamicFilter,
    LogicalType, PredicateOp, ScanPredicate, StringView, TrackedBuf, ValidityBitmap,
    eval_column_predicate, intersect_dict_bitset,
};

use super::super::ParquetError;
use super::super::encoding::{
    DeltaBinaryPackedDecoder, DeltaLengthByteArrayState, PlainDecoder, RleDecoder, RleStreamState,
};
use super::super::prune::ColumnMeta;
use super::super::thrift::{CompressionCodec, Encoding, PageHeader, PageType, PhysicalType};
use super::cursor::{DataPageDesc, DictPredicateFilter, DictionaryState};
use super::metadata::MorselBytes;

pub(super) struct PageReadCtx<'a, 'v> {
    pub(super) view: &'a MorselBytes<'v>,
    pub(super) scratch: &'a mut Vec<u8>,
    pub(super) decompressor: &'a mut BlockDecompressor,
    pub(super) budget: &'a Option<Arc<dyn BudgetAccount>>,
    pub(super) max_page_bytes: usize,
}

#[inline]
fn pos_usize(v: i32, msg: &'static str) -> Result<usize, ParquetError> {
    usize::try_from(v).map_err(|_| ParquetError::Corrupt(msg))
}

#[derive(Debug)]
pub(super) enum PageStorage {
    Scratch(Vec<u8>),
    Shared(Arc<TrackedBuf>),
}

impl PageStorage {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Scratch(v) => v.as_slice(),
            Self::Shared(arc) => arc.as_slice(),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub(super) fn shared_buf_idx(
        &self,
        buffers: &mut BufferBackingList<'static>,
        msg: &'static str,
    ) -> Result<u32, ParquetError> {
        let Self::Shared(arc) = self else {
            return Err(ParquetError::Corrupt(msg));
        };
        Ok(buffers.ensure_tracked(arc))
    }

    #[inline]
    pub(super) fn recycle_into(self, scratch: &mut Vec<u8>) {
        if let Self::Scratch(mut v) = self
            && v.capacity() > scratch.capacity()
        {
            v.clear();
            *scratch = v;
        }
    }
}

fn parse_u32_len_prefix(slice: &[u8], msg: &'static str) -> Result<usize, ParquetError> {
    let lb: [u8; 4] = slice
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or(ParquetError::Corrupt(msg))?;
    Ok(u32::from_le_bytes(lb) as usize)
}

#[derive(Debug)]
pub(super) enum ActivePageValues {
    Plain {
        values_start: usize,
        byte_pos: usize,
        bit_pos: usize,
        needs_utf8_check: bool,
    },
    RleDict {
        bit_width: u8,
        rle_offset: usize,
        run_state: SavedRleState,
        all_null_page: bool,
    },
    RleBool {
        values_start: usize,
        values_end: usize,
        run_state: SavedRleState,
    },
    DeltaBinaryPacked {
        decoded: Vec<i64>,
        idx: usize,
    },
    DeltaLengthByteArray(DeltaLengthByteArrayState),
}

const RLE_STREAM_CHUNK: usize = 2048;

/// Hard upper bound on rows declared in a single Parquet data page (`4 Mi` rows) preventing tiny
/// RLE / `RLE_DICTIONARY` / `DELTA_*` pages from amplifying into hundreds of millions of rows.
const MAX_ROWS_PER_PAGE: usize = 4 * 1024 * 1024;

/// SIMD-accelerated pure-ASCII (`all bytes < 0x80`) page pre-check.
#[inline]
fn is_all_ascii_simd(bytes: &[u8]) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe {
            use core::arch::aarch64::*;
            let (ptr, len) = (bytes.as_ptr(), bytes.len());
            let mut i = 0usize;
            while i + 64 <= len {
                let mut acc = vdupq_n_u8(0);
                let stop = (i + 512).min(len - (len - i) % 64);
                while i < stop {
                    let a = vorrq_u8(vld1q_u8(ptr.add(i)), vld1q_u8(ptr.add(i + 16)));
                    let b = vorrq_u8(vld1q_u8(ptr.add(i + 32)), vld1q_u8(ptr.add(i + 48)));
                    acc = vorrq_u8(acc, vorrq_u8(a, b));
                    i += 64;
                }
                if vmaxvq_u8(acc) >= 0x80 {
                    return false;
                }
            }
            return bytes[i..].is_ascii();
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        use crate::kern::{IsaTier, detect_tier};
        match detect_tier() {
            IsaTier::X86V3 | IsaTier::X86V4 => {
                #[target_feature(enable = "avx2")]
                unsafe fn check_avx2(bytes: &[u8]) -> bool {
                    use core::arch::x86_64::*;
                    let (ptr, len) = (bytes.as_ptr(), bytes.len());
                    let mut i = 0usize;
                    while i + 64 <= len {
                        let mut acc = _mm256_setzero_si256();
                        let stop = (i + 512).min(len - (len - i) % 64);
                        while i < stop {
                            // SAFETY: `i + 64 <= len` guards both 32-byte unaligned loads.
                            let (v0, v1) = unsafe {
                                (
                                    _mm256_loadu_si256(ptr.add(i).cast()),
                                    _mm256_loadu_si256(ptr.add(i + 32).cast()),
                                )
                            };
                            acc = _mm256_or_si256(acc, _mm256_or_si256(v0, v1));
                            i += 64;
                        }
                        if _mm256_movemask_epi8(acc) != 0 {
                            return false;
                        }
                    }
                    bytes[i..].is_ascii()
                }
                // SAFETY: `detect_tier()` verified AVX2 support.
                return unsafe { check_avx2(bytes) };
            }
            IsaTier::X86V2 => {
                // SAFETY: SSE2 is baseline on x86_64.
                unsafe {
                    use core::arch::x86_64::*;
                    let (ptr, len) = (bytes.as_ptr(), bytes.len());
                    let mut i = 0usize;
                    while i + 32 <= len {
                        let mut acc = _mm_setzero_si128();
                        let stop = (i + 512).min(len - (len - i) % 32);
                        while i < stop {
                            let v0 = _mm_loadu_si128(ptr.add(i).cast());
                            let v1 = _mm_loadu_si128(ptr.add(i + 16).cast());
                            acc = _mm_or_si128(acc, _mm_or_si128(v0, v1));
                            i += 32;
                        }
                        if _mm_movemask_epi8(acc) != 0 {
                            return false;
                        }
                    }
                    return bytes[i..].is_ascii();
                }
            }
            _ => {}
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::*;
        let (ptr, len) = (bytes.as_ptr(), bytes.len());
        let mut i = 0usize;
        // SAFETY: Every load is bounds-checked by `i + 32 <= len`.
        unsafe {
            while i + 32 <= len {
                let mut acc = u8x16_splat(0);
                let stop = (i + 512).min(len - (len - i) % 32);
                while i < stop {
                    let v0 = v128_load(ptr.add(i).cast());
                    let v1 = v128_load(ptr.add(i + 16).cast());
                    acc = v128_or(acc, v128_or(v0, v1));
                    i += 32;
                }
                if i8x16_bitmask(acc) != 0 {
                    return false;
                }
            }
        }
        return bytes[i..].is_ascii();
    }
    #[allow(unreachable_code)]
    bytes.is_ascii()
}

#[derive(Debug, Clone, Default)]
pub(super) struct SavedRleState {
    pub(super) initialized: bool,
    pub(super) decoder: RleStreamState,
    pub(super) remaining: usize,
    pub(super) buf: Vec<u32>,
    pub(super) buf_pos: usize,
    pub(super) buf_len: usize,
}

#[derive(Debug)]
pub(super) struct ActivePage {
    pub(super) page_buf: PageStorage,
    pub(super) def_bitmap: Option<ValidityBitmap>,
    pub(super) def_pos: usize,
    pub(super) rows_remaining: usize,
    pub(super) values: ActivePageValues,
}

fn load_page_buf(
    ctx: &mut PageReadCtx<'_, '_>,
    codec: CompressionCodec,
    src: &[u8],
    uncomp_len: usize,
    needs_shared: bool,
) -> Result<Vec<u8>, ParquetError> {
    let mut buf = if needs_shared {
        Vec::new()
    } else {
        core::mem::take(ctx.scratch)
    };
    let io_codec = match codec {
        CompressionCodec::Uncompressed => Codec::Uncompressed,
        CompressionCodec::Snappy => Codec::Snappy,
        CompressionCodec::Lz4Raw => Codec::Lz4Raw,
        CompressionCodec::Gzip => Codec::Gzip,
        CompressionCodec::Zstd => Codec::Zstd,
        CompressionCodec::Lzo => return Err(ParquetError::Unsupported("LZO unsupported")),
        CompressionCodec::Brotli => return Err(ParquetError::Unsupported("BROTLI unsupported")),
        CompressionCodec::Lz4 => {
            return Err(ParquetError::Unsupported(
                "legacy Hadoop LZ4 unsupported (use LZ4_RAW)",
            ));
        }
    };
    ctx.decompressor
        .decompress_block(io_codec, src, uncomp_len, &mut buf, ctx.max_page_bytes)?;
    Ok(buf)
}

#[inline]
const fn tail_mask(len: usize) -> u64 {
    if (len & 63) == 0 {
        !0u64
    } else {
        (1u64 << (len & 63)) - 1
    }
}

#[inline]
fn count_bitmap_valid_range(bm: &ValidityBitmap, start: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let (words, end) = (bm.words(), start + len);
    let (first_w, last_w) = (start >> 6, (end - 1) >> 6);
    let (first_mask, last_mask) = (!0u64 << (start & 63), tail_mask(end));
    if first_w == last_w {
        return (words[first_w] & first_mask & last_mask).count_ones() as usize;
    }
    let mid: usize = words[first_w + 1..last_w]
        .iter()
        .map(|&w| w.count_ones() as usize)
        .sum();
    (words[first_w] & first_mask).count_ones() as usize
        + (words[last_w] & last_mask).count_ones() as usize
        + mid
}

fn extract_bitmap_slice(
    bm: &ValidityBitmap,
    start: usize,
    len: usize,
) -> (Option<ValidityBitmap>, usize) {
    if len == 0 {
        return (None, 0);
    }
    let (words, n_out, base_w, bit_off, last_mask) = (
        bm.words(),
        len.div_ceil(64),
        start >> 6,
        start & 63,
        tail_mask(len),
    );
    let (mut out_words, mut valid_count) = (Vec::with_capacity(n_out), 0usize);
    for i in 0..n_out {
        let mut w = if bit_off == 0 {
            words[base_w + i]
        } else {
            (words[base_w + i] >> bit_off)
                | words
                    .get(base_w + i + 1)
                    .map_or(0, |&n| n << (64 - bit_off))
        };
        if i + 1 == n_out {
            w &= last_mask;
        }
        valid_count += w.count_ones() as usize;
        out_words.push(w);
    }
    (
        (valid_count != len).then(|| ValidityBitmap::from_words(out_words, len)),
        valid_count,
    )
}

fn wrap_tracked(
    data: Vec<u8>,
    budget: &Option<Arc<dyn BudgetAccount>>,
) -> Result<Arc<TrackedBuf>, ParquetError> {
    match budget {
        Some(acct) => {
            let len = data.len();
            if !acct.try_reserve(len) {
                return Err(ParquetError::OutOfMemory);
            }
            Ok(Arc::new(TrackedBuf::with_budget(
                data,
                len,
                Arc::clone(acct),
            )))
        }
        None => Ok(Arc::new(TrackedBuf::new(data))),
    }
}

fn data_page_info(hdr: &PageHeader) -> Result<(usize, Encoding), ParquetError> {
    let (raw, enc) = match hdr.page_type {
        PageType::DataPage => {
            let h1 = hdr
                .data_page_header
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeader"))?;
            (h1.num_values, h1.encoding)
        }
        PageType::DataPageV2 => {
            let h2 = hdr
                .data_page_header_v2
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeaderV2"))?;
            (
                if h2.num_rows > 0 {
                    h2.num_rows
                } else {
                    h2.num_values
                },
                h2.encoding,
            )
        }
        _ => return Err(ParquetError::Corrupt("expected data page header")),
    };
    Ok((pos_usize(raw, "negative page num_values")?, enc))
}

pub(super) fn page_num_rows(hdr: &PageHeader) -> Result<usize, ParquetError> {
    Ok(data_page_info(hdr)?.0)
}

pub(super) fn page_encoding(hdr: &PageHeader) -> Result<Encoding, ParquetError> {
    Ok(data_page_info(hdr)?.1)
}

fn require_flba_len(meta: &ColumnMeta, max_len: Option<usize>) -> Result<usize, ParquetError> {
    let tl = meta
        .type_length
        .and_then(|r| usize::try_from(r).ok())
        .filter(|&n| n > 0)
        .ok_or(ParquetError::Corrupt(
            "invalid FixedLenByteArray type_length",
        ))?;
    if max_len.is_some_and(|max| tl > max) {
        return Err(ParquetError::Corrupt(
            "FixedLenByteArray type_length exceeds maximum",
        ));
    }
    Ok(tl)
}

fn validate_plain_dict_count(
    meta: &ColumnMeta,
    num_values: usize,
    payload_len: usize,
    max_page_bytes: usize,
) -> Result<(), ParquetError> {
    if num_values > max_page_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    let elem = match meta.physical_type {
        PhysicalType::Boolean => {
            return if num_values.div_ceil(8) <= payload_len {
                Ok(())
            } else {
                Err(ParquetError::Corrupt(
                    "dictionary num_values exceeds payload",
                ))
            };
        }
        PhysicalType::Int96 => return Err(ParquetError::Unsupported("INT96 unsupported")),
        PhysicalType::Int32 | PhysicalType::Float | PhysicalType::ByteArray => 4,
        PhysicalType::Int64 | PhysicalType::Double => 8,
        PhysicalType::FixedLenByteArray => require_flba_len(
            meta,
            matches!(meta.logical_type, LogicalType::Decimal { .. }).then_some(16),
        )?,
    };
    if num_values
        .checked_mul(elem)
        .ok_or(ParquetError::Corrupt("dictionary num_values overflow"))?
        > payload_len
    {
        return Err(ParquetError::Corrupt(
            "dictionary num_values exceeds payload",
        ));
    }
    Ok(())
}

pub(super) fn decode_dictionary_page(
    meta: &ColumnMeta,
    codec: CompressionCodec,
    hdr: &PageHeader,
    compressed_payload: &[u8],
    col_preds: &[&ScanPredicate],
    col_dyn_filters: &[&DynamicFilter],
    ctx: &mut PageReadCtx<'_, '_>,
) -> Result<DictionaryState, ParquetError> {
    let dh = hdr
        .dictionary_page_header
        .as_ref()
        .ok_or(ParquetError::Corrupt("missing DictionaryPageHeader"))?;
    if !matches!(dh.encoding, Encoding::Plain | Encoding::PlainDictionary) {
        return Err(ParquetError::Unsupported("unsupported dictionary encoding"));
    }
    let num_values = pos_usize(dh.num_values, "negative dictionary num_values")?;
    let uncomp_len = pos_usize(
        hdr.uncompressed_page_size,
        "negative dictionary uncompressed size",
    )?;
    if uncomp_len > ctx.max_page_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    validate_plain_dict_count(meta, num_values, uncomp_len, ctx.max_page_bytes)?;

    let needs_owned = matches!(meta.logical_type, LogicalType::Utf8 | LogicalType::Binary);
    let (dict_owned, backing_arc) = if !needs_owned && codec == CompressionCodec::Uncompressed {
        if compressed_payload.len() != uncomp_len {
            return Err(ParquetError::Corrupt("uncompressed dict size mismatch"));
        }
        (None, None)
    } else {
        let buf = load_page_buf(ctx, codec, compressed_payload, uncomp_len, needs_owned)?;
        if needs_owned {
            (None, Some(wrap_tracked(buf, ctx.budget)?))
        } else {
            (Some(buf), None)
        }
    };
    let bytes = backing_arc
        .as_deref()
        .map(TrackedBuf::as_slice)
        .or(dict_owned.as_deref())
        .unwrap_or(compressed_payload);

    let mut dict_vec = ColumnVector::new_empty(meta.logical_type.clone(), 0);
    try_reserve_col_vec(&mut dict_vec, num_values)?;
    let mut plain = PlainDecoder::new(bytes);
    let dict_needs_utf8 = meta.logical_type == LogicalType::Utf8 && !is_all_ascii_simd(bytes);
    decode_plain_non_null(
        meta,
        &mut plain,
        num_values,
        0,
        0,
        dict_needs_utf8,
        &mut dict_vec,
    )?;
    if let Some(owned) = dict_owned {
        *ctx.scratch = owned;
    }

    if let Some(ref arc) = backing_arc
        && let ColumnData::StringView { buffers, .. } = &mut dict_vec.data
    {
        let _ = buffers.push(BufferBacking::from_tracked(Arc::clone(arc)));
    }
    let filter = (!col_preds.is_empty() || !col_dyn_filters.is_empty())
        .then(|| build_dict_filter(&dict_vec, col_preds, col_dyn_filters));
    Ok(DictionaryState {
        values: Arc::new(dict_vec),
        filter,
    })
}

fn try_reserve_col_vec(col: &mut ColumnVector<'_>, n: usize) -> Result<(), ParquetError> {
    macro_rules! res {
        ($($var:ident),*) => {
            match &mut col.data {
                $(ColumnData::$var(v) => v.try_reserve_exact(n),)*
                ColumnData::StringView { views, .. } => views.try_reserve_exact(n),
                _ => Ok(()),
            }
        };
    }
    res!(FlatBool, FlatI32, FlatI64, FlatU64, FlatI128, FlatF64)
        .map_err(|_| ParquetError::OutOfMemory)
}

fn build_dict_filter(
    dict_vec: &ColumnVector<'_>,
    col_preds: &[&ScanPredicate],
    col_dyn_filters: &[&DynamicFilter],
) -> DictPredicateFilter {
    let dict_len = dict_vec.len();
    let n_words = dict_len.div_ceil(64);
    let mut match_bits = vec![u64::MAX; n_words];
    if (dict_len & 63) != 0
        && let Some(last) = match_bits.last_mut()
    {
        *last = (1u64 << (dict_len & 63)) - 1;
    }
    let (mut req_null, mut req_not_null, mut tmp_sel, mut tmp_bits) =
        (false, false, Vec::new(), vec![0u64; n_words]);
    for pred in col_preds {
        match &pred.op {
            PredicateOp::IsNull => req_null = true,
            PredicateOp::IsNotNull => req_not_null = true,
            op => {
                req_not_null = true;
                eval_column_predicate(dict_vec, op, None, dict_len, &mut tmp_sel);
                tmp_bits.fill(0);
                for &id in &tmp_sel {
                    tmp_bits[(id as usize) >> 6] |= 1u64 << (id & 63);
                }
                for (dst, &src) in match_bits.iter_mut().zip(&tmp_bits) {
                    *dst &= src;
                }
            }
        }
    }
    for df in col_dyn_filters {
        req_not_null = true;
        if df.is_always_false() {
            match_bits.fill(0);
        } else {
            intersect_dict_bitset(&mut match_bits, df, dict_vec);
        }
    }
    let always_false = req_null && req_not_null;
    let any_dict_match = !always_false && match_bits.iter().any(|&w| w != 0);
    DictPredicateFilter {
        match_bits,
        requires_null: req_null,
        any_dict_match,
        always_false,
    }
}

pub(super) fn open_data_page(
    meta: &ColumnMeta,
    codec: CompressionCodec,
    desc: &DataPageDesc,
    ctx: &mut PageReadCtx<'_, '_>,
) -> Result<ActivePage, ParquetError> {
    let comp_len = pos_usize(
        desc.header.compressed_page_size,
        "negative compressed_page_size",
    )?;
    let uncomp_len = pos_usize(
        desc.header.uncompressed_page_size,
        "negative uncompressed_page_size",
    )?;
    if uncomp_len > ctx.max_page_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    let raw_payload = ctx.view.exact_at(desc.payload_offset, comp_len)?;
    let (num_rows, page_enc) = data_page_info(&desc.header)?;
    let max_page_rows = MAX_ROWS_PER_PAGE.min(ctx.max_page_bytes);
    if num_rows > max_page_rows {
        return Err(ParquetError::OutOfMemory);
    }
    let needs_shared = matches!(meta.logical_type, LogicalType::Utf8 | LogicalType::Binary)
        && !matches!(
            page_enc,
            Encoding::RleDictionary | Encoding::PlainDictionary
        );

    let (raw_buf, v2_def, v1_def, values_start, encoding) = match desc.header.page_type {
        PageType::DataPage => {
            let h1 = desc
                .header
                .data_page_header
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeader"))?;
            let uncomp = load_page_buf(ctx, codec, raw_payload, uncomp_len, needs_shared)?;
            let (mut pos, mut v1_def) = (0usize, None);
            if meta.max_def_level == 1 {
                if h1.definition_level_encoding != Encoding::Rle {
                    return Err(ParquetError::Unsupported("only RLE def levels supported"));
                }
                let def_end = 4usize
                    .checked_add(parse_u32_len_prefix(&uncomp, "truncated V1 def level len")?)
                    .filter(|&e| e <= uncomp.len())
                    .ok_or(ParquetError::Corrupt("V1 def levels exceed page"))?;
                (v1_def, pos) = (Some((4, def_end)), def_end);
            }
            (uncomp, None, v1_def, pos, h1.encoding)
        }
        PageType::DataPageV2 => {
            let h2 = desc
                .header
                .data_page_header_v2
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeaderV2"))?;
            let num_nulls = pos_usize(h2.num_nulls, "negative V2 num_nulls")?;
            let rep_len = pos_usize(
                h2.repetition_levels_byte_length,
                "negative V2 rep levels len",
            )?;
            let def_len = pos_usize(
                h2.definition_levels_byte_length,
                "negative V2 def levels len",
            )?;
            let levels_len = rep_len
                .checked_add(def_len)
                .filter(|&l| l <= raw_payload.len() && l <= uncomp_len && num_nulls <= num_rows)
                .ok_or(ParquetError::Corrupt("invalid V2 levels or num_nulls"))?;
            if meta.max_def_level > 0 && def_len == 0 && num_nulls > 0 {
                return Err(ParquetError::Corrupt(
                    "V2 num_nulls > 0 with empty definition levels",
                ));
            }
            let v2_def = (meta.max_def_level > 0 && def_len > 0)
                .then_some(&raw_payload[rep_len..levels_len]);
            let val_buf = if uncomp_len == levels_len && raw_payload.len() == levels_len {
                Vec::new()
            } else {
                let eff_codec = if h2.is_compressed {
                    codec
                } else {
                    CompressionCodec::Uncompressed
                };
                load_page_buf(
                    ctx,
                    eff_codec,
                    &raw_payload[levels_len..],
                    uncomp_len - levels_len,
                    needs_shared,
                )?
            };
            (val_buf, v2_def, None, 0, h2.encoding)
        }
        _ => return Err(ParquetError::Corrupt("expected DATA_PAGE or DATA_PAGE_V2")),
    };
    let page_buf = if needs_shared {
        PageStorage::Shared(wrap_tracked(raw_buf, ctx.budget)?)
    } else {
        PageStorage::Scratch(raw_buf)
    };

    let def_bitmap = if let Some(def_bytes) =
        v2_def.or_else(|| v1_def.map(|(s, e)| &page_buf.as_slice()[s..e]))
    {
        decode_def_bitmap(def_bytes, num_rows)?
    } else {
        None
    };

    let values_slice = &page_buf.as_slice()[values_start..];
    let values = match encoding {
        Encoding::Plain => ActivePageValues::Plain {
            values_start,
            byte_pos: 0,
            bit_pos: 0,
            needs_utf8_check: meta.logical_type == LogicalType::Utf8
                && !is_all_ascii_simd(values_slice),
        },
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            let (bit_width, rle_offset, all_null_page) = if values_slice.is_empty() {
                (0, values_start, true)
            } else if values_slice[0] > 32 {
                return Err(ParquetError::Corrupt("RLE_DICTIONARY bit_width > 32"));
            } else {
                (values_slice[0], values_start + 1, false)
            };
            ActivePageValues::RleDict {
                bit_width,
                rle_offset,
                run_state: SavedRleState::default(),
                all_null_page,
            }
        }
        Encoding::Rle if meta.physical_type == PhysicalType::Boolean => {
            let (vs, ve) = if values_slice.is_empty() {
                (values_start, values_start)
            } else {
                let len = parse_u32_len_prefix(values_slice, "truncated RLE boolean length")?;
                let start = values_start
                    .checked_add(4)
                    .ok_or(ParquetError::Corrupt("RLE boolean offset overflow"))?;
                let end = start
                    .checked_add(len)
                    .filter(|&e| e <= page_buf.len())
                    .ok_or(ParquetError::Corrupt("RLE boolean exceeds page"))?;
                (start, end)
            };
            ActivePageValues::RleBool {
                values_start: vs,
                values_end: ve,
                run_state: SavedRleState::default(),
            }
        }
        Encoding::DeltaBinaryPacked
            if matches!(
                meta.physical_type,
                PhysicalType::Int32 | PhysicalType::Int64
            ) =>
        {
            let mut decoded = Vec::new();
            if !values_slice.is_empty() {
                let mut dec = DeltaBinaryPackedDecoder::new(values_slice)?;
                let count = dec.remaining_values();
                if count > num_rows {
                    return Err(ParquetError::Corrupt(
                        "DELTA_BINARY_PACKED value count exceeds page num_rows",
                    ));
                }
                if count.saturating_mul(8) > ctx.max_page_bytes {
                    return Err(ParquetError::OutOfMemory);
                }
                decoded
                    .try_reserve_exact(count.min(4096))
                    .map_err(|_| ParquetError::OutOfMemory)?;
                dec.read_i64(count, &mut decoded)?;
            }
            ActivePageValues::DeltaBinaryPacked { decoded, idx: 0 }
        }
        Encoding::DeltaLengthByteArray if meta.physical_type == PhysicalType::ByteArray => {
            ActivePageValues::DeltaLengthByteArray(DeltaLengthByteArrayState::new(
                page_buf.as_slice(),
                values_start,
                num_rows,
                ctx.max_page_bytes,
                meta.logical_type == LogicalType::Utf8,
            )?)
        }
        _ => {
            return Err(ParquetError::Unsupported(
                "unsupported Parquet page encoding",
            ));
        }
    };

    Ok(ActivePage {
        page_buf,
        def_bitmap,
        def_pos: 0,
        rows_remaining: num_rows,
        values,
    })
}

fn decode_def_bitmap(
    def_bytes: &[u8],
    num_rows: usize,
) -> Result<Option<ValidityBitmap>, ParquetError> {
    let mut rle = RleDecoder::new(def_bytes, 1)?;
    let n_words = num_rows.div_ceil(64);
    let mut words = Vec::new();
    let const_val = rle.try_take_constant(num_rows)?;
    if const_val.is_some_and(|c| c != 0) {
        return Ok(None);
    }
    words
        .try_reserve_exact(n_words)
        .map_err(|_| ParquetError::OutOfMemory)?;
    if const_val == Some(0) {
        words.resize(n_words, 0);
        return Ok(Some(ValidityBitmap::from_words(words, num_rows)));
    }
    let (mut chunk, mut any_null, mut rem) = ([0u32; 256], false, num_rows);
    while rem > 0 {
        let take = rem.min(chunk.len());
        rle.read_u32(&mut chunk[..take])?;
        for grp in chunk[..take].chunks(64) {
            let mut w = 0u64;
            for (b, &v) in grp.iter().enumerate() {
                if v != 0 {
                    w |= 1u64 << b;
                }
            }
            any_null |= w != tail_mask(grp.len());
            words.push(w);
        }
        rem -= take;
    }
    Ok(any_null.then(|| ValidityBitmap::from_words(words, num_rows)))
}

pub(super) fn read_page_validity(
    ap: &mut ActivePage,
    n: usize,
    out: &mut Option<ValidityBitmap>,
) -> Result<usize, ParquetError> {
    let Some(bm) = &ap.def_bitmap else {
        *out = None;
        return Ok(n);
    };
    let end = ap
        .def_pos
        .checked_add(n)
        .filter(|&e| e <= bm.len())
        .ok_or(ParquetError::Corrupt("def levels exhausted"))?;
    let (slice_bm, valid) = extract_bitmap_slice(bm, ap.def_pos, n);
    ap.def_pos = end;
    *out = slice_bm;
    Ok(valid)
}

impl SavedRleState {
    fn ensure_init(&mut self, bit_width: u8, hint: usize) -> Result<(), ParquetError> {
        if !self.initialized {
            self.decoder = RleStreamState::new(bit_width)?;
            self.remaining = hint;
            self.buf_pos = 0;
            self.buf_len = 0;
            self.initialized = true;
        }
        Ok(())
    }

    fn take(
        &mut self,
        rle_slice: &[u8],
        bit_width: u8,
        hint: usize,
        dict_len: Option<usize>,
        count: usize,
        err_msg: &'static str,
    ) -> Result<&[u32], ParquetError> {
        self.ensure_init(bit_width, hint)?;
        let avail = self.buf_len - self.buf_pos;
        if avail < count {
            let total_avail = avail
                .checked_add(self.remaining)
                .ok_or(ParquetError::Corrupt(err_msg))?;
            if count > total_avail {
                return Err(ParquetError::Corrupt(err_msg));
            }
            if avail > 0 && self.buf_pos > 0 {
                self.buf.copy_within(self.buf_pos..self.buf_len, 0);
            }
            self.buf_pos = 0;

            let target = count.max(RLE_STREAM_CHUNK).min(total_avail);
            let to_decode = target - avail;
            if self.buf.len() < target {
                self.buf
                    .try_reserve_exact(target - self.buf.len())
                    .map_err(|_| ParquetError::OutOfMemory)?;
                self.buf.resize(target, 0);
            }
            self.decoder
                .read_u32(rle_slice, &mut self.buf[avail..target])?;
            self.buf_len = target;
            self.remaining -= to_decode;
            if let Some(dl) = dict_len {
                let newly = &self.buf[avail..target];
                if !newly.is_empty() && (newly.iter().copied().fold(0u32, u32::max) as usize) >= dl
                {
                    return Err(ParquetError::Corrupt("dictionary index out of bounds"));
                }
            }
        }
        let start = self.buf_pos;
        let end = start + count;
        self.buf_pos = end;
        Ok(&self.buf[start..end])
    }

    fn skip(
        &mut self,
        rle_slice: &[u8],
        bit_width: u8,
        hint: usize,
        dict_len: Option<usize>,
        mut count: usize,
        err_msg: &'static str,
    ) -> Result<(), ParquetError> {
        if count == 0 {
            return Ok(());
        }
        if dict_len == Some(0) {
            return Err(ParquetError::Corrupt("dictionary index out of bounds"));
        }
        self.ensure_init(bit_width, hint)?;
        let avail = self.buf_len - self.buf_pos;
        let from_buf = avail.min(count);
        self.buf_pos += from_buf;
        count -= from_buf;
        if count > 0 {
            if count > self.remaining {
                return Err(ParquetError::Corrupt(err_msg));
            }
            self.decoder.skip(rle_slice, count)?;
            self.remaining -= count;
        }
        Ok(())
    }
}

#[inline]
fn remaining_non_null_hint(ap: &ActivePage, already_counted: usize) -> usize {
    match &ap.def_bitmap {
        None => ap.rows_remaining,
        Some(bm) => {
            already_counted + count_bitmap_valid_range(bm, ap.def_pos, bm.len() - ap.def_pos)
        }
    }
}

impl ActivePage {
    pub(super) fn take_rle_dict_codes(
        &mut self,
        dict_len: usize,
        hint: usize,
        count: usize,
        err_msg: &'static str,
    ) -> Result<&[u32], ParquetError> {
        let page_bytes = self.page_buf.as_slice();
        let ActivePageValues::RleDict {
            bit_width,
            rle_offset,
            run_state,
            all_null_page,
        } = &mut self.values
        else {
            return Err(ParquetError::Corrupt("expected RleDict active page"));
        };
        if *all_null_page {
            return Err(ParquetError::Corrupt(
                "non-null in empty RLE_DICTIONARY page",
            ));
        }
        run_state.take(
            &page_bytes[*rle_offset..],
            *bit_width,
            hint,
            Some(dict_len),
            count,
            err_msg,
        )
    }

    pub(super) fn skip_rle_dict_codes(
        &mut self,
        dict_len: usize,
        hint: usize,
        count: usize,
        err_msg: &'static str,
    ) -> Result<(), ParquetError> {
        let page_bytes = self.page_buf.as_slice();
        let ActivePageValues::RleDict {
            bit_width,
            rle_offset,
            run_state,
            all_null_page,
        } = &mut self.values
        else {
            return Err(ParquetError::Corrupt("expected RleDict active page"));
        };
        if *all_null_page {
            return Err(ParquetError::Corrupt(
                "non-null in empty RLE_DICTIONARY page",
            ));
        }
        run_state.skip(
            &page_bytes[*rle_offset..],
            *bit_width,
            hint,
            Some(dict_len),
            count,
            err_msg,
        )
    }
}

pub(super) fn read_rle_dict_codes(
    ap: &mut ActivePage,
    dict_len: usize,
    out: &mut [u32],
) -> Result<(), ParquetError> {
    if out.is_empty() {
        return Ok(());
    }
    let hint = remaining_non_null_hint(ap, out.len());
    let slice =
        ap.take_rle_dict_codes(dict_len, hint, out.len(), "RLE_DICTIONARY codes exhausted")?;
    out.copy_from_slice(slice);
    Ok(())
}

pub(super) fn skip_rows_in_page(
    meta: &ColumnMeta,
    dict_len: Option<usize>,
    ap: &mut ActivePage,
    n: usize,
) -> Result<(), ParquetError> {
    let (total_before, non_null) = match &ap.def_bitmap {
        None => (ap.rows_remaining, n),
        Some(bm) => {
            let total = count_bitmap_valid_range(bm, ap.def_pos, ap.rows_remaining);
            let end = ap
                .def_pos
                .checked_add(n)
                .filter(|&e| e <= bm.len())
                .ok_or(ParquetError::Corrupt("def levels exhausted on skip"))?;
            let valid = count_bitmap_valid_range(bm, ap.def_pos, n);
            ap.def_pos = end;
            (total, valid)
        }
    };
    if matches!(ap.values, ActivePageValues::RleDict { .. }) {
        if non_null > 0 {
            let dl = dict_len.ok_or(ParquetError::Corrupt("RLE_DICTIONARY without dictionary"))?;
            ap.skip_rle_dict_codes(dl, total_before, non_null, "RLE_DICTIONARY skip OOB")?;
        }
        ap.rows_remaining -= n;
        return Ok(());
    }
    let page_bytes = ap.page_buf.as_slice();
    match &mut ap.values {
        ActivePageValues::Plain {
            values_start,
            bit_pos,
            ..
        } if meta.physical_type == PhysicalType::Boolean => {
            PlainDecoder::new(&page_bytes[*values_start..]).skip_bools(*bit_pos + non_null)?;
            *bit_pos += non_null;
        }
        ActivePageValues::Plain {
            values_start,
            byte_pos,
            ..
        } => {
            let mut dec = PlainDecoder::new(&page_bytes[*values_start + *byte_pos..]);
            match meta.physical_type {
                PhysicalType::Int32 | PhysicalType::Float => dec.skip_fixed(non_null, 4)?,
                PhysicalType::Int64 | PhysicalType::Double => dec.skip_fixed(non_null, 8)?,
                PhysicalType::ByteArray => dec.skip_byte_arrays(non_null)?,
                PhysicalType::FixedLenByteArray => {
                    dec.skip_fixed(non_null, require_flba_len(meta, None)?)?
                }
                PhysicalType::Int96 => return Err(ParquetError::Unsupported("INT96 unsupported")),
                PhysicalType::Boolean => unreachable!(),
            }
            *byte_pos += dec.byte_pos();
        }
        ActivePageValues::RleBool {
            values_start,
            values_end,
            run_state,
        } if non_null > 0 => {
            run_state.skip(
                &page_bytes[*values_start..*values_end],
                1,
                total_before,
                None,
                non_null,
                "RLE boolean skip OOB",
            )?;
        }
        ActivePageValues::RleDict { .. } | ActivePageValues::RleBool { .. } => {}
        ActivePageValues::DeltaBinaryPacked { decoded, idx } => {
            *idx = idx
                .checked_add(non_null)
                .filter(|&e| e <= decoded.len())
                .ok_or(ParquetError::Corrupt("DELTA_BINARY_PACKED skip OOB"))?;
        }
        ActivePageValues::DeltaLengthByteArray(st) => st.skip(non_null)?,
    }
    ap.rows_remaining -= n;
    Ok(())
}

fn decode_plain_non_null(
    meta: &ColumnMeta,
    dec: &mut PlainDecoder<'_>,
    n: usize,
    base_offset: usize,
    buf_idx: u32,
    check_utf8: bool,
    out_col: &mut ColumnVector,
) -> Result<(), ParquetError> {
    if n == 0 {
        return Ok(());
    }
    let flba_len = |max_len| {
        (meta.physical_type == PhysicalType::FixedLenByteArray)
            .then(|| require_flba_len(meta, max_len))
            .transpose()
    };
    match (&mut out_col.data, meta.physical_type) {
        (ColumnData::FlatBool(v), _) => dec.read_bools(n, v)?,
        (ColumnData::FlatI32(v), PhysicalType::Int32) => {
            dec.read_fixed(n, v, "PLAIN i32 length overflow", i32::from_le_bytes)?
        }
        (ColumnData::FlatI32(v), PhysicalType::Int64) => dec.read_i64_as_i32(n, v)?,
        (ColumnData::FlatI32(v), PhysicalType::FixedLenByteArray | PhysicalType::ByteArray) => dec
            .read_decimal(n, flba_len(Some(16))?, v, "decimal overflows i32", |x| {
                i32::try_from(x).ok()
            })?,
        (ColumnData::FlatI64(v), PhysicalType::Int64) => {
            dec.read_fixed(n, v, "PLAIN i64 length overflow", i64::from_le_bytes)?
        }
        (ColumnData::FlatU64(v), PhysicalType::Int64) => {
            dec.read_fixed(n, v, "PLAIN u64 length overflow", u64::from_le_bytes)?
        }
        (ColumnData::FlatI64(v), PhysicalType::Int32) if meta.is_uint32 => {
            dec.read_fixed(n, v, "PLAIN u32 length overflow", |c| {
                i64::from(u32::from_le_bytes(c))
            })?
        }
        (ColumnData::FlatI64(v), PhysicalType::FixedLenByteArray | PhysicalType::ByteArray) => dec
            .read_decimal(n, flba_len(Some(16))?, v, "decimal overflows i64", |x| {
                i64::try_from(x).ok()
            })?,
        (ColumnData::FlatI128(v), PhysicalType::FixedLenByteArray | PhysicalType::ByteArray) => {
            dec.read_decimal(n, flba_len(Some(16))?, v, "decimal overflow", Some)?
        }
        (ColumnData::FlatF64(v), PhysicalType::Float) => {
            dec.read_fixed(n, v, "PLAIN f32 length overflow", |c| {
                f64::from(f32::from_le_bytes(c))
            })?
        }
        (ColumnData::FlatF64(v), PhysicalType::Double) => {
            dec.read_fixed(n, v, "PLAIN f64 length overflow", f64::from_le_bytes)?
        }
        (
            ColumnData::StringView { views, .. },
            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray,
        ) => dec.read_views(n, flba_len(None)?, base_offset, buf_idx, check_utf8, views)?,
        (ColumnData::Constant { len, .. }, _) => *len += n,
        _ => return Err(ParquetError::Corrupt("physical/logical type mismatch")),
    }
    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn gather_slice<T: Copy>(
    dst: &mut Vec<T>,
    src: &[T],
    codes: &[u32],
    validity: Option<&ValidityBitmap>,
    raw_len: usize,
    sel: Option<&[u32]>,
    zero: T,
    map: impl Fn(T) -> T,
) {
    dst.reserve(sel.map_or(raw_len, <[u32]>::len));
    match (sel, validity) {
        (None, None) => dst.extend(codes[..raw_len].iter().map(|&c| map(src[c as usize]))),
        (None, Some(bm)) => dst.extend((0..raw_len).map(|r| {
            if bm.is_valid(r) {
                map(src[codes[r] as usize])
            } else {
                zero
            }
        })),
        (Some(ix), None) => dst.extend(ix.iter().map(|&r| map(src[codes[r as usize] as usize]))),
        (Some(ix), Some(bm)) => dst.extend(ix.iter().map(|&r| {
            let i = r as usize;
            if bm.is_valid(i) {
                map(src[codes[i] as usize])
            } else {
                zero
            }
        })),
    }
}

pub(super) fn gather_from_dict(
    dict: &DictionaryState,
    codes: &[u32],
    validity: Option<&ValidityBitmap>,
    raw_len: usize,
    sel: Option<&[u32]>,
    out_col: &mut ColumnVector<'static>,
) -> Result<(), ParquetError> {
    let count = sel.map_or(raw_len, <[u32]>::len);
    if count == 0 {
        return Ok(());
    }
    if let Some(bm_in) = validity {
        let mut bm = ValidityBitmap::with_capacity(count);
        match sel {
            None => (0..raw_len).for_each(|r| bm.push(bm_in.is_valid(r))),
            Some(ix) => ix.iter().for_each(|&r| bm.push(bm_in.is_valid(r as usize))),
        }
        out_col.set_arrow_validity((!bm.all_are_valid()).then_some(bm));
    }

    macro_rules! gather_flat {
        ($($var:ident => $zero:expr),*) => {
            match (&mut out_col.data, &dict.values.data) {
                $((ColumnData::$var(d), ColumnData::$var(s)) => {
                    gather_slice(d, s, codes, validity, raw_len, sel, $zero, |v| v);
                })*
                (
                    ColumnData::StringView { views: d, buffers: d_bufs },
                    ColumnData::StringView { views: s, buffers: s_bufs },
                ) => {
                    let dict_buf_idx = match s_bufs.as_slice().first() {
                        Some(BufferBacking::Owned { buf, .. }) => d_bufs.ensure_tracked(buf),
                        Some(b) => d_bufs.push(b.clone()),
                        None => 0,
                    };
                    if dict_buf_idx == 0 {
                        gather_slice(d, s, codes, validity, raw_len, sel, StringView::EMPTY, |sv| sv);
                    } else {
                        gather_slice(d, s, codes, validity, raw_len, sel, StringView::EMPTY, |sv| {
                            if sv.is_inline() {
                                sv
                            } else {
                                sv.with_loc(dict_buf_idx, sv.offset().unwrap_or(0))
                            }
                        });
                    }
                }
                (ColumnData::Constant { len, .. }, _) => *len += count,
                _ => return Err(ParquetError::Corrupt("dictionary column type mismatch")),
            }
        };
    }
    gather_flat!(FlatI32 => 0, FlatI64 => 0, FlatU64 => 0, FlatI128 => 0, FlatF64 => 0.0, FlatBool => 0);
    Ok(())
}

fn scatter_nulls_in_place<T: Copy>(
    vec: &mut Vec<T>,
    start_idx: usize,
    total_rows: usize,
    valid_count: usize,
    bm: &ValidityBitmap,
    zero: T,
) {
    vec.resize(start_idx + total_rows, zero);
    let mut read = start_idx + valid_count;
    for r in (0..total_rows).rev() {
        vec[start_idx + r] = if bm.is_valid(r) {
            read -= 1;
            vec[read]
        } else {
            zero
        };
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_page_values_chunk(
    meta: &ColumnMeta,
    dict: Option<&DictionaryState>,
    ap: &mut ActivePage,
    total_rows: usize,
    valid_count: usize,
    page_bm: Option<&ValidityBitmap>,
    out_col: &mut ColumnVector<'static>,
) -> Result<(), ParquetError> {
    let start_len = out_col.len();
    let hint = remaining_non_null_hint(ap, valid_count);

    if matches!(ap.values, ActivePageValues::RleDict { .. }) {
        let dict = dict.ok_or(ParquetError::Corrupt("RLE_DICTIONARY without dictionary"))?;
        if valid_count > 0 {
            let slice = ap.take_rle_dict_codes(
                dict.values.len(),
                hint,
                valid_count,
                "RLE_DICTIONARY codes exhausted",
            )?;
            gather_from_dict(dict, slice, None, valid_count, None, out_col)?;
        }
    } else {
        match &mut ap.values {
            ActivePageValues::Plain {
                values_start,
                byte_pos,
                bit_pos,
                needs_utf8_check,
            } => {
                let buf_idx = if valid_count > 0
                    && let ColumnData::StringView { buffers, .. } = &mut out_col.data
                {
                    ap.page_buf
                        .shared_buf_idx(buffers, "StringView page missing Shared backing")?
                } else {
                    0
                };
                let page_bytes = ap.page_buf.as_slice();
                if meta.physical_type == PhysicalType::Boolean {
                    let mut dec = PlainDecoder::new(&page_bytes[*values_start..]);
                    dec.skip_bools(*bit_pos)?;
                    decode_plain_non_null(meta, &mut dec, valid_count, 0, 0, false, out_col)?;
                    *bit_pos += valid_count;
                } else {
                    let base_off = *values_start + *byte_pos;
                    let mut dec = PlainDecoder::new(&page_bytes[base_off..]);
                    decode_plain_non_null(
                        meta,
                        &mut dec,
                        valid_count,
                        base_off,
                        buf_idx,
                        *needs_utf8_check,
                        out_col,
                    )?;
                    *byte_pos += dec.byte_pos();
                }
            }
            ActivePageValues::RleDict { .. } => unreachable!(),
            ActivePageValues::RleBool {
                values_start,
                values_end,
                run_state,
            } if valid_count > 0 => {
                let slice = run_state.take(
                    &ap.page_buf.as_slice()[*values_start..*values_end],
                    1,
                    hint,
                    None,
                    valid_count,
                    "RLE boolean values exhausted",
                )?;
                if let ColumnData::FlatBool(dst) = &mut out_col.data {
                    dst.reserve(valid_count);
                    dst.extend(slice.iter().map(|&v| u8::from(v != 0)));
                }
            }
            ActivePageValues::RleBool { .. } => {}
            ActivePageValues::DeltaBinaryPacked { decoded, idx } => {
                let end = *idx + valid_count;
                let slice = decoded
                    .get(*idx..end)
                    .ok_or(ParquetError::Corrupt("DELTA_BINARY_PACKED exhausted"))?;
                *idx = end;
                match &mut out_col.data {
                    ColumnData::FlatI32(dst) => dst.extend(slice.iter().map(|&v| v as i32)),
                    ColumnData::FlatI64(dst) if meta.is_uint32 => {
                        dst.extend(slice.iter().map(|&v| i64::from(v as u32)))
                    }
                    ColumnData::FlatI64(dst) => dst.extend_from_slice(slice),
                    ColumnData::FlatU64(dst) => dst.extend(slice.iter().map(|&v| v as u64)),
                    _ => return Err(ParquetError::Corrupt("bad vector for DELTA_BINARY_PACKED")),
                }
            }
            ActivePageValues::DeltaLengthByteArray(st) => {
                let ColumnData::StringView { views, buffers } = &mut out_col.data else {
                    return Err(ParquetError::Corrupt(
                        "bad vector for DELTA_LENGTH_BYTE_ARRAY",
                    ));
                };
                let buf_idx = if valid_count > 0 {
                    ap.page_buf
                        .shared_buf_idx(buffers, "DELTA_LENGTH page missing Shared backing")?
                } else {
                    0
                };
                st.read_views(valid_count, ap.page_buf.as_slice(), buf_idx, views)?;
            }
        }
    }

    if let Some(bm) = page_bm {
        macro_rules! scatter {
            ($($var:ident => $z:expr),*) => {
                match &mut out_col.data {
                    $(ColumnData::$var(v) => scatter_nulls_in_place(v, start_len, total_rows, valid_count, bm, $z),)*
                    ColumnData::StringView { views, .. } => scatter_nulls_in_place(views, start_len, total_rows, valid_count, bm, StringView::EMPTY),
                    ColumnData::Constant { len, .. } => *len = start_len + total_rows,
                    _ => {}
                }
            };
        }
        scatter!(FlatI32 => 0, FlatI64 => 0, FlatU64 => 0, FlatI128 => 0, FlatF64 => 0.0, FlatBool => 0);
    }
    Ok(())
}

/// Fast-path gather for heavily filtered batches on non-null single-page PLAIN fixed-width
/// payload columns (`f64`/`f32`/`i64`/`u64`/`i32`/`u32`), avoiding full-batch decode + compact.
pub(super) fn try_gather_plain_selected(
    meta: &ColumnMeta,
    ap: &mut ActivePage,
    total_rows: usize,
    sel: &[u32],
    out_col: &mut ColumnVector<'static>,
) -> Result<bool, ParquetError> {
    if ap.def_bitmap.is_some() || ap.rows_remaining < total_rows {
        return Ok(false);
    }
    let ActivePageValues::Plain {
        values_start,
        byte_pos,
        ..
    } = &mut ap.values
    else {
        return Ok(false);
    };
    let page_bytes = ap.page_buf.as_slice();
    macro_rules! gather_fixed {
        ($dst:expr, $w:literal, $conv:expr) => {{
            let byte_len = total_rows
                .checked_mul($w)
                .ok_or(ParquetError::Corrupt("PLAIN gather length overflow"))?;
            let base = *values_start + *byte_pos;
            let end = base
                .checked_add(byte_len)
                .ok_or(ParquetError::Corrupt("PLAIN gather offset overflow"))?;
            let raw = page_bytes
                .get(base..end)
                .ok_or(ParquetError::Corrupt("truncated PLAIN page"))?;
            let (chunks, _) = raw.as_chunks::<$w>();
            $dst.reserve(sel.len());
            for &r in sel {
                $dst.push(($conv)(chunks[r as usize]));
            }
            *byte_pos += byte_len;
        }};
    }
    match (&mut out_col.data, meta.physical_type) {
        (ColumnData::FlatF64(dst), PhysicalType::Double) => {
            gather_fixed!(dst, 8, f64::from_le_bytes);
        }
        (ColumnData::FlatI64(dst), PhysicalType::Int64) => {
            gather_fixed!(dst, 8, i64::from_le_bytes);
        }
        (ColumnData::FlatU64(dst), PhysicalType::Int64) => {
            gather_fixed!(dst, 8, u64::from_le_bytes);
        }
        (ColumnData::FlatI32(dst), PhysicalType::Int32) => {
            gather_fixed!(dst, 4, i32::from_le_bytes);
        }
        (ColumnData::FlatI64(dst), PhysicalType::Int32) if meta.is_uint32 => {
            gather_fixed!(dst, 4, |c| i64::from(u32::from_le_bytes(c)));
        }
        (ColumnData::FlatF64(dst), PhysicalType::Float) => {
            gather_fixed!(dst, 4, |c| f64::from(f32::from_le_bytes(c)));
        }
        _ => return Ok(false),
    }
    ap.rows_remaining -= total_rows;
    out_col.set_arrow_validity(None);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    fn flba_meta(logical_type: LogicalType, type_length: Option<i32>) -> ColumnMeta {
        ColumnMeta {
            name: String::from("c"),
            file_col_idx: 0,
            physical_type: PhysicalType::FixedLenByteArray,
            logical_type,
            type_length,
            max_def_level: 0,
            is_uint32: false,
            is_uint64: false,
        }
    }

    #[test]
    fn flba_zero_missing_and_oversized_decimal_rejected_without_panic() {
        let zero = flba_meta(LogicalType::Binary, Some(0));
        let none = flba_meta(LogicalType::Binary, None);
        let big_dec = flba_meta(
            LogicalType::Decimal {
                precision: 20,
                scale: 2,
            },
            Some(20),
        );

        assert!(matches!(
            validate_plain_dict_count(&zero, 4, 16, 1024),
            Err(ParquetError::Corrupt(_))
        ));
        assert!(matches!(
            validate_plain_dict_count(&none, 4, 16, 1024),
            Err(ParquetError::Corrupt(_))
        ));
        assert!(matches!(
            validate_plain_dict_count(&big_dec, 1, 20, 1024),
            Err(ParquetError::Corrupt(_))
        ));

        let mut col = ColumnVector::new_empty(
            LogicalType::Decimal {
                precision: 12,
                scale: 2,
            },
            4,
        );
        let zero_dec = flba_meta(
            LogicalType::Decimal {
                precision: 12,
                scale: 2,
            },
            Some(0),
        );
        let mut plain = PlainDecoder::new(&[0u8; 16]);
        assert!(matches!(
            decode_plain_non_null(&zero_dec, &mut plain, 2, 0, 0, false, &mut col),
            Err(ParquetError::Corrupt(_))
        ));
    }
}
