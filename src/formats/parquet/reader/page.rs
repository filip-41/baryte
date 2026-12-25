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
    DeltaBinaryPackedDecoder, DeltaLengthByteArrayState, PlainDecoder, RleDecoder,
};
use super::super::prune::ColumnMeta;
use super::super::thrift::{CompressionCodec, Encoding, PageHeader, PageType, PhysicalType};
use super::cursor::{DataPageDesc, DictPredicateFilter, DictionaryState};
use super::metadata::MorselBytes;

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

#[derive(Debug, Clone, Default)]
pub(super) struct SavedRleState {
    pub(super) initialized: bool,
    pub(super) buf: Vec<u32>,
    pub(super) buf_pos: usize,
    pub(super) validated_dict_len: Option<usize>,
}

#[derive(Debug)]
pub(super) struct ActivePage {
    pub(super) page_buf: PageStorage,
    pub(super) def_bitmap: Option<ValidityBitmap>,
    pub(super) def_pos: usize,
    pub(super) rows_remaining: usize,
    pub(super) values: ActivePageValues,
}

fn decompress_page(
    decompressor: &mut BlockDecompressor,
    codec: CompressionCodec,
    src: &[u8],
    expected: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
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
    decompressor
        .decompress_block(io_codec, src, expected, out, max_bytes)
        .map_err(Into::into)
}

fn load_page_buf(
    decompressor: &mut BlockDecompressor,
    codec: CompressionCodec,
    src: &[u8],
    uncomp_len: usize,
    needs_shared: bool,
    decompress_scratch: &mut Vec<u8>,
    max_page_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    let mut buf = if needs_shared {
        Vec::new()
    } else {
        core::mem::take(decompress_scratch)
    };
    if codec != CompressionCodec::Uncompressed {
        decompress_page(
            decompressor,
            codec,
            src,
            uncomp_len,
            &mut buf,
            max_page_bytes,
        )?;
    } else {
        if src.len() != uncomp_len {
            return Err(ParquetError::Corrupt("uncompressed page size mismatch"));
        }
        buf.clear();
        buf.try_reserve(uncomp_len)
            .map_err(|_| ParquetError::OutOfMemory)?;
        buf.extend_from_slice(src);
    }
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

pub(super) fn page_num_rows(hdr: &PageHeader) -> Result<usize, ParquetError> {
    let raw = match hdr.page_type {
        PageType::DataPage => {
            hdr.data_page_header
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeader"))?
                .num_values
        }
        PageType::DataPageV2 => {
            let h2 = hdr
                .data_page_header_v2
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeaderV2"))?;
            if h2.num_rows > 0 {
                h2.num_rows
            } else {
                h2.num_values
            }
        }
        _ => return Err(ParquetError::Corrupt("expected data page header")),
    };
    usize::try_from(raw).map_err(|_| ParquetError::Corrupt("negative page num_values"))
}

pub(super) fn page_encoding(hdr: &PageHeader) -> Result<Encoding, ParquetError> {
    match hdr.page_type {
        PageType::DataPage => hdr
            .data_page_header
            .as_ref()
            .map(|h| h.encoding)
            .ok_or(ParquetError::Corrupt("missing DataPageHeader")),
        PageType::DataPageV2 => hdr
            .data_page_header_v2
            .as_ref()
            .map(|h| h.encoding)
            .ok_or(ParquetError::Corrupt("missing DataPageHeaderV2")),
        _ => Err(ParquetError::Corrupt("expected data page header")),
    }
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
    let min_bytes = match meta.physical_type {
        PhysicalType::Boolean => num_values.div_ceil(8),
        PhysicalType::Int96 => return Err(ParquetError::Unsupported("INT96 unsupported")),
        pt => {
            let elem = match pt {
                PhysicalType::Int32 | PhysicalType::Float | PhysicalType::ByteArray => 4,
                PhysicalType::Int64 | PhysicalType::Double => 8,
                PhysicalType::FixedLenByteArray => require_flba_len(
                    meta,
                    matches!(meta.logical_type, LogicalType::Decimal { .. }).then_some(16),
                )?,
                _ => unreachable!(),
            };
            num_values
                .checked_mul(elem)
                .ok_or(ParquetError::Corrupt("dictionary num_values overflow"))?
        }
    };
    if min_bytes > payload_len {
        return Err(ParquetError::Corrupt(
            "dictionary num_values exceeds payload",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_dictionary_page(
    meta: &ColumnMeta,
    codec: CompressionCodec,
    hdr: &PageHeader,
    compressed_payload: &[u8],
    col_preds: &[&ScanPredicate],
    col_dyn_filters: &[&DynamicFilter],
    decompress_scratch: &mut Vec<u8>,
    decompressor: &mut BlockDecompressor,
    budget: &Option<Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
) -> Result<DictionaryState, ParquetError> {
    let dh = hdr
        .dictionary_page_header
        .as_ref()
        .ok_or(ParquetError::Corrupt("missing DictionaryPageHeader"))?;
    if !matches!(dh.encoding, Encoding::Plain | Encoding::PlainDictionary) {
        return Err(ParquetError::Unsupported("unsupported dictionary encoding"));
    }
    let num_values = usize::try_from(dh.num_values)
        .map_err(|_| ParquetError::Corrupt("negative dictionary num_values"))?;
    let uncomp_len = usize::try_from(hdr.uncompressed_page_size)
        .map_err(|_| ParquetError::Corrupt("negative dictionary uncompressed size"))?;
    if uncomp_len > max_page_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    validate_plain_dict_count(meta, num_values, uncomp_len, max_page_bytes)?;

    let needs_owned = matches!(meta.logical_type, LogicalType::Utf8 | LogicalType::Binary);
    let (dict_owned, backing_arc) = if !needs_owned && codec == CompressionCodec::Uncompressed {
        if compressed_payload.len() != uncomp_len {
            return Err(ParquetError::Corrupt("uncompressed dict size mismatch"));
        }
        (None, None)
    } else {
        let buf = load_page_buf(
            decompressor,
            codec,
            compressed_payload,
            uncomp_len,
            needs_owned,
            decompress_scratch,
            max_page_bytes,
        )?;
        if needs_owned {
            (None, Some(wrap_tracked(buf, budget)?))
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
    let dict_needs_utf8 = meta.logical_type == LogicalType::Utf8 && !bytes.is_ascii();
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
        *decompress_scratch = owned;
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

#[allow(clippy::too_many_arguments)]
pub(super) fn open_data_page(
    meta: &ColumnMeta,
    codec: CompressionCodec,
    desc: &DataPageDesc,
    view: &MorselBytes<'_>,
    decompress_scratch: &mut Vec<u8>,
    decompressor: &mut BlockDecompressor,
    budget: &Option<Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
) -> Result<ActivePage, ParquetError> {
    let comp_len = usize::try_from(desc.header.compressed_page_size)
        .map_err(|_| ParquetError::Corrupt("negative compressed_page_size"))?;
    let uncomp_len = usize::try_from(desc.header.uncompressed_page_size)
        .map_err(|_| ParquetError::Corrupt("negative uncompressed_page_size"))?;
    if uncomp_len > max_page_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    let raw_payload = view.exact_at(desc.payload_offset, comp_len)?;
    let num_rows = page_num_rows(&desc.header)?;
    if num_rows > max_page_bytes {
        return Err(ParquetError::OutOfMemory);
    }
    let needs_shared = matches!(meta.logical_type, LogicalType::Utf8 | LogicalType::Binary)
        && !matches!(
            page_encoding(&desc.header)?,
            Encoding::RleDictionary | Encoding::PlainDictionary
        );

    let (raw_buf, v2_def, v1_def, values_start, encoding, is_v2) = match desc.header.page_type {
        PageType::DataPage => {
            let h1 = desc
                .header
                .data_page_header
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeader"))?;
            let uncomp = load_page_buf(
                decompressor,
                codec,
                raw_payload,
                uncomp_len,
                needs_shared,
                decompress_scratch,
                max_page_bytes,
            )?;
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
            (uncomp, None, v1_def, pos, h1.encoding, false)
        }
        PageType::DataPageV2 => {
            let h2 = desc
                .header
                .data_page_header_v2
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing DataPageHeaderV2"))?;
            let num_nulls = usize::try_from(h2.num_nulls)
                .map_err(|_| ParquetError::Corrupt("negative V2 num_nulls"))?;
            let rep_len = usize::try_from(h2.repetition_levels_byte_length)
                .map_err(|_| ParquetError::Corrupt("negative V2 rep levels len"))?;
            let def_len = usize::try_from(h2.definition_levels_byte_length)
                .map_err(|_| ParquetError::Corrupt("negative V2 def levels len"))?;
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
            let val_buf = load_page_buf(
                decompressor,
                if h2.is_compressed {
                    codec
                } else {
                    CompressionCodec::Uncompressed
                },
                &raw_payload[levels_len..],
                uncomp_len - levels_len,
                needs_shared,
                decompress_scratch,
                max_page_bytes,
            )?;
            (val_buf, v2_def, None, 0, h2.encoding, true)
        }
        _ => return Err(ParquetError::Corrupt("expected DATA_PAGE or DATA_PAGE_V2")),
    };
    let page_buf = if needs_shared {
        PageStorage::Shared(wrap_tracked(raw_buf, budget)?)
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
            needs_utf8_check: meta.logical_type == LogicalType::Utf8 && !values_slice.is_ascii(),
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
            let (vs, ve) = if is_v2 {
                (values_start, page_buf.len())
            } else {
                let len = parse_u32_len_prefix(values_slice, "truncated V1 RLE boolean length")?;
                let end = values_start
                    .checked_add(4 + len)
                    .filter(|&e| e <= page_buf.len())
                    .ok_or(ParquetError::Corrupt("RLE boolean exceeds page"))?;
                (values_start + 4, end)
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
                if count.saturating_mul(8) > max_page_bytes {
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
                max_page_bytes,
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

fn ensure_rle_decoded(
    rle_slice: &[u8],
    bit_width: u8,
    total_non_null_hint: usize,
    state: &mut SavedRleState,
) -> Result<(), ParquetError> {
    if state.initialized {
        return Ok(());
    }
    let mut dec = RleDecoder::new(rle_slice, bit_width)?;
    state.buf.clear();
    state
        .buf
        .try_reserve_exact(total_non_null_hint)
        .map_err(|_| ParquetError::OutOfMemory)?;
    state.buf.resize(total_non_null_hint, 0);
    dec.read_u32(&mut state.buf)?;
    (state.buf_pos, state.initialized, state.validated_dict_len) = (0, true, None);
    Ok(())
}

pub(super) fn ensure_rle_dict_decoded(
    rle_slice: &[u8],
    bit_width: u8,
    total_non_null_hint: usize,
    dict_len: usize,
    state: &mut SavedRleState,
) -> Result<(), ParquetError> {
    ensure_rle_decoded(rle_slice, bit_width, total_non_null_hint, state)?;
    if state.validated_dict_len != Some(dict_len) {
        let max_code = state.buf.iter().copied().fold(0u32, u32::max);
        if !state.buf.is_empty() && (max_code as usize) >= dict_len {
            return Err(ParquetError::Corrupt("dictionary index out of bounds"));
        }
        state.validated_dict_len = Some(dict_len);
    }
    Ok(())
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

impl SavedRleState {
    fn take(
        &mut self,
        rle_slice: &[u8],
        bit_width: u8,
        hint: usize,
        dict_len: Option<usize>,
        count: usize,
        err_msg: &'static str,
    ) -> Result<&[u32], ParquetError> {
        match dict_len {
            Some(dl) => ensure_rle_dict_decoded(rle_slice, bit_width, hint, dl, self)?,
            None => ensure_rle_decoded(rle_slice, bit_width, hint, self)?,
        }
        let start = self.buf_pos;
        let end = start
            .checked_add(count)
            .filter(|&e| e <= self.buf.len())
            .ok_or(ParquetError::Corrupt(err_msg))?;
        self.buf_pos = end;
        Ok(&self.buf[start..end])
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
    let page_bytes = ap.page_buf.as_slice();
    let ActivePageValues::RleDict {
        bit_width,
        rle_offset,
        run_state,
        all_null_page,
    } = &mut ap.values
    else {
        return Err(ParquetError::Corrupt("expected RleDict active page"));
    };
    if *all_null_page {
        return Err(ParquetError::Corrupt(
            "non-null in empty RLE_DICTIONARY page",
        ));
    }
    let slice = run_state.take(
        &page_bytes[*rle_offset..],
        *bit_width,
        hint,
        Some(dict_len),
        out.len(),
        "RLE_DICTIONARY codes exhausted",
    )?;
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
    let page_bytes = ap.page_buf.as_slice();
    match &mut ap.values {
        ActivePageValues::Plain {
            values_start,
            byte_pos,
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
        ActivePageValues::RleDict {
            bit_width,
            rle_offset,
            run_state,
            all_null_page,
        } if non_null > 0 => {
            if *all_null_page {
                return Err(ParquetError::Corrupt("skip non-null in all-null dict page"));
            }
            let dl = dict_len.ok_or(ParquetError::Corrupt("RLE_DICTIONARY without dictionary"))?;
            let _ = run_state.take(
                &page_bytes[*rle_offset..],
                *bit_width,
                total_before,
                Some(dl),
                non_null,
                "RLE_DICTIONARY skip OOB",
            )?;
        }
        ActivePageValues::RleBool {
            values_start,
            values_end,
            run_state,
        } if non_null > 0 => {
            let _ = run_state.take(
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
    match (&mut out_col.data, meta.physical_type) {
        (ColumnData::FlatBool(v), _) => dec.read_bools(n, v)?,
        (ColumnData::FlatI32(v), PhysicalType::Int32) => dec.read_i32(n, v)?,
        (ColumnData::FlatI32(v), PhysicalType::FixedLenByteArray) => {
            dec.read_fixed_decimal_i32(n, require_flba_len(meta, Some(16))?, v)?
        }
        (ColumnData::FlatI64(v), PhysicalType::Int64) => dec.read_i64(n, v)?,
        (ColumnData::FlatU64(v), PhysicalType::Int64) => dec.read_u64(n, v)?,
        (ColumnData::FlatI64(v), PhysicalType::Int32) if meta.is_uint32 => {
            dec.read_u32_as_i64(n, v)?
        }
        (ColumnData::FlatI64(v), PhysicalType::FixedLenByteArray) => {
            dec.read_fixed_decimal_i64(n, require_flba_len(meta, Some(16))?, v)?
        }
        (ColumnData::FlatI128(v), _) => {
            dec.read_fixed_decimal_i128(n, require_flba_len(meta, Some(16))?, v)?
        }
        (ColumnData::FlatF64(v), PhysicalType::Float) => dec.read_f32_as_f64(n, v)?,
        (ColumnData::FlatF64(v), PhysicalType::Double) => dec.read_f64(n, v)?,
        (ColumnData::StringView { views, .. }, PhysicalType::ByteArray) => {
            let _ = dec.read_byte_array_views(n, base_offset, buf_idx, check_utf8, views)?;
        }
        (ColumnData::StringView { views, .. }, PhysicalType::FixedLenByteArray) => {
            let _ = dec.read_fixed_len_views(
                n,
                require_flba_len(meta, None)?,
                base_offset,
                buf_idx,
                check_utf8,
                views,
            )?;
        }
        (ColumnData::Constant { len, .. }, _) => *len += n,
        _ => return Err(ParquetError::Corrupt("physical/logical type mismatch")),
    }
    Ok(())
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
            Some(indices) => indices
                .iter()
                .for_each(|&r| bm.push(bm_in.is_valid(r as usize))),
        }
        out_col.set_arrow_validity((!bm.all_are_valid()).then_some(bm));
    }

    macro_rules! gather_typed {
        ($dst:expr, $src:expr, $zero:expr, $map:expr) => {{
            $dst.reserve(count);
            match (sel, validity) {
                (None, None) => {
                    for &c in &codes[..raw_len] {
                        $dst.push($map($src[c as usize]));
                    }
                }
                (None, Some(bm)) => {
                    for r in 0..raw_len {
                        $dst.push(if bm.is_valid(r) {
                            $map($src[codes[r] as usize])
                        } else {
                            $zero
                        });
                    }
                }
                (Some(ix), None) => {
                    for &r in ix {
                        $dst.push($map($src[codes[r as usize] as usize]));
                    }
                }
                (Some(ix), Some(bm)) => {
                    for &r in ix {
                        let i = r as usize;
                        $dst.push(if bm.is_valid(i) {
                            $map($src[codes[i] as usize])
                        } else {
                            $zero
                        });
                    }
                }
            }
        }};
    }

    match (&mut out_col.data, &dict.values.data) {
        (ColumnData::FlatI32(d), ColumnData::FlatI32(s)) => gather_typed!(d, s, 0, |v| v),
        (ColumnData::FlatI64(d), ColumnData::FlatI64(s)) => gather_typed!(d, s, 0, |v| v),
        (ColumnData::FlatU64(d), ColumnData::FlatU64(s)) => gather_typed!(d, s, 0, |v| v),
        (ColumnData::FlatI128(d), ColumnData::FlatI128(s)) => gather_typed!(d, s, 0, |v| v),
        (ColumnData::FlatF64(d), ColumnData::FlatF64(s)) => gather_typed!(d, s, 0.0, |v| v),
        (ColumnData::FlatBool(d), ColumnData::FlatBool(s)) => gather_typed!(d, s, 0, |v| v),
        (
            ColumnData::StringView {
                views: d,
                buffers: d_bufs,
            },
            ColumnData::StringView {
                views: s,
                buffers: s_bufs,
            },
        ) => {
            let dict_buf_idx = match s_bufs.as_slice().first() {
                Some(BufferBacking::Owned { buf, .. }) => d_bufs.ensure_tracked(buf),
                Some(b) => d_bufs.push(b.clone()),
                None => 0,
            };
            if dict_buf_idx == 0 {
                gather_typed!(d, s, StringView::EMPTY, |sv: StringView| sv);
            } else {
                gather_typed!(d, s, StringView::EMPTY, |sv: StringView| {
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
        ActivePageValues::RleDict {
            bit_width,
            rle_offset,
            run_state,
            all_null_page,
        } => {
            let dict = dict.ok_or(ParquetError::Corrupt("RLE_DICTIONARY without dictionary"))?;
            if valid_count > 0 {
                if *all_null_page {
                    return Err(ParquetError::Corrupt(
                        "non-null in empty RLE_DICTIONARY page",
                    ));
                }
                let slice = run_state.take(
                    &ap.page_buf.as_slice()[*rle_offset..],
                    *bit_width,
                    hint,
                    Some(dict.values.len()),
                    valid_count,
                    "RLE_DICTIONARY codes exhausted",
                )?;
                gather_from_dict(dict, slice, None, valid_count, None, out_col)?;
            }
        }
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
            let _ = st.read_views(valid_count, ap.page_buf.as_slice(), buf_idx, views)?;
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
