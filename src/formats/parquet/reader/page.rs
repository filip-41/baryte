//! Parquet page opening, dictionary decoding, skipping, and value materialization.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::columnar::{
    BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, PredicateOp,
    ScanPredicate, StringView, TrackedBuf, ValidityBitmap, eval_column_predicate,
};

use crate::io::compress::{BlockDecompressor, Codec};

use super::super::ParquetError;
use super::super::encoding::{
    DeltaBinaryPackedDecoder, DeltaLengthByteArrayState, PlainDecoder, RleDecoder,
};
use super::super::prune::ColumnMeta;
use super::super::thrift::{CompressionCodec, Encoding, PageHeader, PageType, PhysicalType};
use super::cursor::{DataPageDesc, DictPredicateFilter, DictionaryState};
use super::metadata::MorselBytes;

/// Page backing storage: fixed-width pages recycle their `Vec<u8>` back into worker-local
/// `decompress_scratch` on page close; variable-length `StringView` pages share an
/// `Arc<TrackedBuf>` across every batch decoded from that page with zero string copies.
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
    pub(super) fn recycle_into(self, scratch: &mut Vec<u8>) {
        if let Self::Scratch(mut v) = self
            && v.capacity() > scratch.capacity()
        {
            v.clear();
            *scratch = v;
        }
    }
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
    /// When `Some(n)`, every element of `buf` has already been validated to be `< n`.
    pub(super) validated_dict_len: Option<usize>,
}

#[derive(Debug)]
pub(super) struct ActivePage {
    pub(super) page_buf: PageStorage,
    /// Bit-packed definition-level bitmap (`None` when every row in the page is valid).
    pub(super) def_bitmap: Option<ValidityBitmap>,
    pub(super) def_pos: usize,
    pub(super) rows_remaining: usize,
    pub(super) values: ActivePageValues,
}

fn decompress_page(
    decompressor: &mut BlockDecompressor,
    codec: CompressionCodec,
    src: &[u8],
    expected_uncompressed_len: usize,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), ParquetError> {
    let io_codec = match codec {
        CompressionCodec::Uncompressed => Codec::Uncompressed,
        CompressionCodec::Snappy => Codec::Snappy,
        CompressionCodec::Lz4Raw => Codec::Lz4Raw,
        CompressionCodec::Gzip => Codec::Gzip,
        CompressionCodec::Zstd => Codec::Zstd,
        CompressionCodec::Lzo => {
            return Err(ParquetError::Unsupported("LZO compression is unsupported"));
        }
        CompressionCodec::Brotli => {
            return Err(ParquetError::Unsupported(
                "BROTLI compression is unsupported",
            ));
        }
        CompressionCodec::Lz4 => {
            return Err(ParquetError::Unsupported(
                "legacy Hadoop LZ4 framing is unsupported (use LZ4_RAW)",
            ));
        }
    };
    decompressor
        .decompress_block(io_codec, src, expected_uncompressed_len, out, max_bytes)
        .map_err(Into::into)
}

/// Counts valid (`1`) bits in `bm[start..start + len]` using word-level popcount.
#[inline]
fn count_bitmap_valid_range(bm: &ValidityBitmap, start: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let words = bm.words();
    let end = start + len;
    let first_word = start >> 6;
    let last_word = (end - 1) >> 6;
    let start_bit = start & 63;
    let end_bit = end & 63;
    let first_mask = !0u64 << start_bit;
    let last_mask = if end_bit == 0 {
        !0u64
    } else {
        (1u64 << end_bit) - 1
    };
    if first_word == last_word {
        return (words[first_word] & first_mask & last_mask).count_ones() as usize;
    }
    let mut total = (words[first_word] & first_mask).count_ones() as usize;
    for &w in &words[first_word + 1..last_word] {
        total += w.count_ones() as usize;
    }
    total += (words[last_word] & last_mask).count_ones() as usize;
    total
}

/// Extracts `len` bits starting at `start` from `bm` using word-level shifts, returning
/// `(Option<ValidityBitmap>, valid_count)` with `None` when all `len` rows are valid.
fn extract_bitmap_slice(
    bm: &ValidityBitmap,
    start: usize,
    len: usize,
) -> (Option<ValidityBitmap>, usize) {
    if len == 0 {
        return (None, 0);
    }
    let words = bm.words();
    let n_out = len.div_ceil(64);
    let mut out_words = Vec::with_capacity(n_out);
    let base_word = start >> 6;
    let bit_off = start & 63;
    let mut valid_count = 0usize;

    if bit_off == 0 {
        for i in 0..n_out {
            let mut w = words[base_word + i];
            if i + 1 == n_out {
                let rem = len & 63;
                if rem != 0 {
                    w &= (1u64 << rem) - 1;
                }
            }
            valid_count += w.count_ones() as usize;
            out_words.push(w);
        }
    } else {
        let inv = 64 - bit_off;
        for i in 0..n_out {
            let lo = words[base_word + i] >> bit_off;
            let hi = words.get(base_word + i + 1).map_or(0, |&next| next << inv);
            let mut w = lo | hi;
            if i + 1 == n_out {
                let rem = len & 63;
                if rem != 0 {
                    w &= (1u64 << rem) - 1;
                }
            }
            valid_count += w.count_ones() as usize;
            out_words.push(w);
        }
    }

    if valid_count == len {
        (None, len)
    } else {
        (
            Some(ValidityBitmap::from_words(out_words, len)),
            valid_count,
        )
    }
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

pub(super) fn ensure_batch_buf(
    out_bufs: &mut Vec<BufferBacking<'static>>,
    arc: &Arc<TrackedBuf>,
) -> u32 {
    for (i, existing) in out_bufs.iter().enumerate() {
        if let BufferBacking::Owned {
            buf,
            offset: 0,
            len,
        } = existing
            && Arc::ptr_eq(buf, arc)
            && *len == arc.len()
        {
            return i as u32;
        }
    }
    let idx = out_bufs.len() as u32;
    out_bufs.push(BufferBacking::from_tracked(Arc::clone(arc)));
    idx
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
        PageType::DataPage => Ok(hdr
            .data_page_header
            .as_ref()
            .ok_or(ParquetError::Corrupt("missing DataPageHeader"))?
            .encoding),
        PageType::DataPageV2 => Ok(hdr
            .data_page_header_v2
            .as_ref()
            .ok_or(ParquetError::Corrupt("missing DataPageHeaderV2"))?
            .encoding),
        _ => Err(ParquetError::Corrupt("expected data page header")),
    }
}

/// Validates a `FixedLenByteArray` column's positive `type_length`, optionally enforcing an upper
/// bound (such as 16 bytes for `Decimal`).
fn require_flba_len(meta: &ColumnMeta, max_len: Option<usize>) -> Result<usize, ParquetError> {
    let raw = meta.type_length.ok_or(ParquetError::Corrupt(
        "missing FixedLenByteArray type_length",
    ))?;
    let tl = usize::try_from(raw)
        .ok()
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

/// Validates that `num_values` declared in a `PLAIN` dictionary page fits within `payload_len`
/// bytes and `max_page_bytes` before allocating output storage.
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
        PhysicalType::Int32 | PhysicalType::Float | PhysicalType::ByteArray => num_values
            .checked_mul(4)
            .ok_or(ParquetError::Corrupt("dictionary num_values overflow"))?,
        PhysicalType::Int64 | PhysicalType::Double => num_values
            .checked_mul(8)
            .ok_or(ParquetError::Corrupt("dictionary num_values overflow"))?,
        PhysicalType::FixedLenByteArray => {
            let max_len = matches!(meta.logical_type, LogicalType::Decimal { .. }).then_some(16);
            let tl = require_flba_len(meta, max_len)?;
            num_values
                .checked_mul(tl)
                .ok_or(ParquetError::Corrupt("dictionary num_values overflow"))?
        }
        PhysicalType::Int96 => {
            return Err(ParquetError::Unsupported("INT96 is unsupported"));
        }
    };
    if min_bytes > payload_len {
        return Err(ParquetError::Corrupt(
            "dictionary num_values exceeds uncompressed page payload",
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

    let needs_owned_backing = matches!(meta.logical_type, LogicalType::Utf8 | LogicalType::Binary);

    let (dict_bytes_owned, backing_arc): (Option<Vec<u8>>, Option<Arc<TrackedBuf>>) =
        if needs_owned_backing {
            let mut buf = Vec::new();
            decompress_page(
                decompressor,
                codec,
                compressed_payload,
                uncomp_len,
                &mut buf,
                max_page_bytes,
            )?;
            (None, Some(wrap_tracked(buf, budget)?))
        } else if codec == CompressionCodec::Uncompressed {
            if compressed_payload.len() != uncomp_len {
                return Err(ParquetError::Corrupt("uncompressed dict size mismatch"));
            }
            (None, None)
        } else {
            decompress_page(
                decompressor,
                codec,
                compressed_payload,
                uncomp_len,
                decompress_scratch,
                max_page_bytes,
            )?;
            (Some(core::mem::take(decompress_scratch)), None)
        };

    let bytes: &[u8] = if let Some(arc) = &backing_arc {
        arc.as_slice()
    } else if let Some(owned) = &dict_bytes_owned {
        owned.as_slice()
    } else {
        compressed_payload
    };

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

    // Restore scratch buffer for reuse.
    if let Some(owned) = dict_bytes_owned {
        *decompress_scratch = owned;
    }

    // Build dictionary-level predicate pushdown bitset once per morsel.
    let filter = if !col_preds.is_empty() {
        Some(build_dict_filter(
            &dict_vec,
            backing_arc.as_ref(),
            col_preds,
        ))
    } else {
        None
    };

    Ok(DictionaryState {
        values: dict_vec,
        backing: backing_arc,
        filter,
    })
}

fn try_reserve_col_vec(col: &mut ColumnVector, n: usize) -> Result<(), ParquetError> {
    match &mut col.data {
        ColumnData::FlatBool(v) => v.try_reserve_exact(n),
        ColumnData::FlatI32(v) => v.try_reserve_exact(n),
        ColumnData::FlatI64(v) => v.try_reserve_exact(n),
        ColumnData::FlatI128(v) => v.try_reserve_exact(n),
        ColumnData::FlatF64(v) => v.try_reserve_exact(n),
        ColumnData::StringView(v) => v.try_reserve_exact(n),
        ColumnData::Constant { .. } | ColumnData::Dictionary { .. } | ColumnData::Variant(_) => {
            Ok(())
        }
    }
    .map_err(|_| ParquetError::OutOfMemory)
}

fn build_dict_filter(
    dict_vec: &ColumnVector,
    backing: Option<&Arc<TrackedBuf>>,
    col_preds: &[&ScanPredicate],
) -> DictPredicateFilter {
    let dict_len = dict_vec.len();
    let n_words = dict_len.div_ceil(64);
    let mut match_bits = vec![u64::MAX; n_words];
    let rem = dict_len & 63;
    if rem != 0
        && let Some(last) = match_bits.last_mut()
    {
        *last = (1u64 << rem) - 1;
    }
    let bufs: Vec<BufferBacking<'static>> = backing
        .map(|b| vec![BufferBacking::from_tracked(Arc::clone(b))])
        .unwrap_or_default();

    let mut requires_null = false;
    let mut requires_not_null = false;
    let mut tmp_sel = Vec::new();
    let mut tmp_bits = vec![0u64; n_words];

    for pred in col_preds {
        match &pred.op {
            PredicateOp::IsNull => requires_null = true,
            PredicateOp::IsNotNull => requires_not_null = true,
            op => {
                requires_not_null = true;
                eval_column_predicate(dict_vec, &bufs, op, None, dict_len, &mut tmp_sel);
                tmp_bits.fill(0);
                for &id in &tmp_sel {
                    let i = id as usize;
                    tmp_bits[i >> 6] |= 1u64 << (i & 63);
                }
                for (dst, &src) in match_bits.iter_mut().zip(&tmp_bits) {
                    *dst &= src;
                }
            }
        }
    }

    let always_false = requires_null && requires_not_null;
    let any_dict_match = !always_false && match_bits.iter().any(|&w| w != 0);
    DictPredicateFilter {
        match_bits,
        requires_null,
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
    let needs_shared_buf = matches!(meta.logical_type, LogicalType::Utf8 | LogicalType::Binary)
        && !matches!(
            page_encoding(&desc.header)?,
            Encoding::RleDictionary | Encoding::PlainDictionary
        );

    let (page_buf, v2_def_levels, v1_def_range, def_all_valid, values_start, encoding, is_v2) =
        match desc.header.page_type {
            PageType::DataPage => {
                let h1 = desc
                    .header
                    .data_page_header
                    .as_ref()
                    .ok_or(ParquetError::Corrupt("missing DataPageHeader"))?;
                let mut uncomp = if needs_shared_buf {
                    Vec::new()
                } else {
                    core::mem::take(decompress_scratch)
                };
                if codec == CompressionCodec::Uncompressed {
                    if raw_payload.len() != uncomp_len {
                        return Err(ParquetError::Corrupt("uncompressed page size mismatch"));
                    }
                    uncomp.clear();
                    uncomp
                        .try_reserve(uncomp_len)
                        .map_err(|_| ParquetError::OutOfMemory)?;
                    uncomp.extend_from_slice(raw_payload);
                } else {
                    decompress_page(
                        decompressor,
                        codec,
                        raw_payload,
                        uncomp_len,
                        &mut uncomp,
                        max_page_bytes,
                    )?;
                }
                let mut pos = 0usize;
                let mut v1_def = None;
                let mut all_valid = true;
                if meta.max_def_level == 1 {
                    match h1.definition_level_encoding {
                        Encoding::Rle => {
                            let len_b = uncomp
                                .get(pos..pos + 4)
                                .ok_or(ParquetError::Corrupt("truncated V1 def level length"))?;
                            pos += 4;
                            let def_len =
                                u32::from_le_bytes([len_b[0], len_b[1], len_b[2], len_b[3]])
                                    as usize;
                            let def_end = pos
                                .checked_add(def_len)
                                .ok_or(ParquetError::Corrupt("V1 def level length overflow"))?;
                            if def_end > uncomp.len() {
                                return Err(ParquetError::Corrupt("V1 def levels exceed page"));
                            }
                            v1_def = Some((pos, def_end));
                            all_valid = false;
                            pos = def_end;
                        }
                        _ => {
                            return Err(ParquetError::Unsupported(
                                "only RLE definition level encoding is supported",
                            ));
                        }
                    }
                }
                let storage = if needs_shared_buf {
                    PageStorage::Shared(wrap_tracked(uncomp, budget)?)
                } else {
                    PageStorage::Scratch(uncomp)
                };
                (storage, None, v1_def, all_valid, pos, h1.encoding, false)
            }
            PageType::DataPageV2 => {
                let h2 = desc
                    .header
                    .data_page_header_v2
                    .as_ref()
                    .ok_or(ParquetError::Corrupt("missing DataPageHeaderV2"))?;
                let rep_len = usize::try_from(h2.repetition_levels_byte_length)
                    .map_err(|_| ParquetError::Corrupt("negative V2 rep levels len"))?;
                let def_len = usize::try_from(h2.definition_levels_byte_length)
                    .map_err(|_| ParquetError::Corrupt("negative V2 def levels len"))?;
                let levels_len = rep_len
                    .checked_add(def_len)
                    .ok_or(ParquetError::Corrupt("V2 levels len overflow"))?;
                if levels_len > raw_payload.len() || levels_len > uncomp_len {
                    return Err(ParquetError::Corrupt("V2 levels exceed page length"));
                }
                let def_slice = &raw_payload[rep_len..levels_len];
                let all_valid = meta.max_def_level == 0 || h2.num_nulls == 0;
                let v2_def = if all_valid {
                    None
                } else {
                    Some(def_slice.to_vec())
                };

                let val_src = &raw_payload[levels_len..];
                let uncomp_val_len = uncomp_len - levels_len;
                let mut val_buf = if needs_shared_buf {
                    Vec::new()
                } else {
                    core::mem::take(decompress_scratch)
                };
                if h2.is_compressed && codec != CompressionCodec::Uncompressed {
                    decompress_page(
                        decompressor,
                        codec,
                        val_src,
                        uncomp_val_len,
                        &mut val_buf,
                        max_page_bytes,
                    )?;
                } else {
                    if val_src.len() != uncomp_val_len {
                        return Err(ParquetError::Corrupt("uncompressed V2 values len mismatch"));
                    }
                    val_buf.clear();
                    val_buf
                        .try_reserve(uncomp_val_len)
                        .map_err(|_| ParquetError::OutOfMemory)?;
                    val_buf.extend_from_slice(val_src);
                }
                let storage = if needs_shared_buf {
                    PageStorage::Shared(wrap_tracked(val_buf, budget)?)
                } else {
                    PageStorage::Scratch(val_buf)
                };
                (storage, v2_def, None, all_valid, 0, h2.encoding, true)
            }
            _ => return Err(ParquetError::Corrupt("expected DATA_PAGE or DATA_PAGE_V2")),
        };

    // Decode definition levels directly into a bit-packed `ValidityBitmap` (8× less RAM than
    // `Vec<u8>`) when not all-valid; constant all-valid V1 pages allocate zero bytes.
    let mut def_bitmap: Option<ValidityBitmap> = None;
    if !def_all_valid {
        let def_bytes: &[u8] = if let Some(v2) = &v2_def_levels {
            v2.as_slice()
        } else if let Some((s, e)) = v1_def_range {
            &page_buf.as_slice()[s..e]
        } else {
            &[]
        };
        let mut rle = RleDecoder::new(def_bytes, 1)?;
        if let Some(c) = rle.try_take_constant(num_rows)? {
            if c == 0 {
                let n_words = num_rows.div_ceil(64);
                let mut words = Vec::new();
                words
                    .try_reserve_exact(n_words)
                    .map_err(|_| ParquetError::OutOfMemory)?;
                words.resize(n_words, 0);
                def_bitmap = Some(ValidityBitmap::from_words(words, num_rows));
            }
        } else {
            let n_words = num_rows.div_ceil(64);
            let mut words = Vec::new();
            words
                .try_reserve_exact(n_words)
                .map_err(|_| ParquetError::OutOfMemory)?;
            let mut chunk = [0u32; 256];
            let mut any_null = false;
            let mut rem = num_rows;
            while rem > 0 {
                let take = rem.min(chunk.len());
                rle.read_u32(&mut chunk[..take])?;
                let mut off = 0usize;
                while off < take {
                    let bits = (take - off).min(64);
                    let mut w = 0u64;
                    for b in 0..bits {
                        if chunk[off + b] != 0 {
                            w |= 1u64 << b;
                        }
                    }
                    let expected_full = if bits == 64 {
                        u64::MAX
                    } else {
                        (1u64 << bits) - 1
                    };
                    if w != expected_full {
                        any_null = true;
                    }
                    words.push(w);
                    off += bits;
                }
                rem -= take;
            }
            if any_null {
                def_bitmap = Some(ValidityBitmap::from_words(words, num_rows));
            }
        }
    }

    let values_slice = &page_buf.as_slice()[values_start..];
    let values = match encoding {
        Encoding::Plain => {
            // Pure-ASCII PLAIN BYTE_ARRAY / FIXED_LEN_BYTE_ARRAY pages guarantee every string
            // value is valid UTF-8 in one vectorized pass (eliminating per-cell UTF-8 calls).
            let needs_utf8_check =
                meta.logical_type == LogicalType::Utf8 && !values_slice.is_ascii();
            ActivePageValues::Plain {
                values_start,
                byte_pos: 0,
                bit_pos: 0,
                needs_utf8_check,
            }
        }
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            if values_slice.is_empty() {
                ActivePageValues::RleDict {
                    bit_width: 0,
                    rle_offset: values_start,
                    run_state: SavedRleState::default(),
                    all_null_page: true,
                }
            } else {
                let bit_width = values_slice[0];
                if bit_width > 32 {
                    return Err(ParquetError::Corrupt("RLE_DICTIONARY bit_width > 32"));
                }
                ActivePageValues::RleDict {
                    bit_width,
                    rle_offset: values_start + 1,
                    run_state: SavedRleState::default(),
                    all_null_page: false,
                }
            }
        }
        Encoding::Rle if meta.physical_type == PhysicalType::Boolean => {
            let (vs, ve) = if is_v2 {
                (values_start, page_buf.len())
            } else {
                let lb = values_slice
                    .get(..4)
                    .ok_or(ParquetError::Corrupt("truncated V1 RLE boolean length"))?;
                let blen = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                let end = values_start
                    .checked_add(4 + blen)
                    .ok_or(ParquetError::Corrupt("RLE boolean length overflow"))?;
                if end > page_buf.len() {
                    return Err(ParquetError::Corrupt("RLE boolean exceeds page"));
                }
                (values_start + 4, end)
            };
            ActivePageValues::RleBool {
                values_start: vs,
                values_end: ve,
                run_state: SavedRleState::default(),
            }
        }
        Encoding::DeltaBinaryPacked => {
            if !matches!(
                meta.physical_type,
                PhysicalType::Int32 | PhysicalType::Int64
            ) {
                return Err(ParquetError::Unsupported(
                    "DELTA_BINARY_PACKED is only supported for INT32/INT64",
                ));
            }
            let decoded = if values_slice.is_empty() {
                Vec::new()
            } else {
                let mut dec = DeltaBinaryPackedDecoder::new(values_slice)?;
                let count = dec.remaining_values();
                if count.saturating_mul(core::mem::size_of::<i64>()) > max_page_bytes {
                    return Err(ParquetError::OutOfMemory);
                }
                let mut v = Vec::new();
                v.try_reserve_exact(count.min(4096))
                    .map_err(|_| ParquetError::OutOfMemory)?;
                dec.read_i64(count, &mut v)?;
                v
            };
            ActivePageValues::DeltaBinaryPacked { decoded, idx: 0 }
        }
        Encoding::DeltaLengthByteArray => {
            if meta.physical_type != PhysicalType::ByteArray {
                return Err(ParquetError::Unsupported(
                    "DELTA_LENGTH_BYTE_ARRAY is only supported for BYTE_ARRAY",
                ));
            }
            let st = DeltaLengthByteArrayState::new(
                page_buf.as_slice(),
                values_start,
                max_page_bytes,
                meta.logical_type == LogicalType::Utf8,
            )?;
            ActivePageValues::DeltaLengthByteArray(st)
        }
        Encoding::DeltaByteArray => {
            return Err(ParquetError::Unsupported(
                "DELTA_BYTE_ARRAY is not yet supported",
            ));
        }
        Encoding::ByteStreamSplit => {
            return Err(ParquetError::Unsupported(
                "BYTE_STREAM_SPLIT is not yet supported",
            ));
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
    let (slice_bm, valid_count) = extract_bitmap_slice(bm, ap.def_pos, n);
    ap.def_pos = end;
    *out = slice_bm;
    Ok(valid_count)
}

fn skip_page_validity_and_count_valid(
    ap: &mut ActivePage,
    n: usize,
) -> Result<usize, ParquetError> {
    let Some(bm) = &ap.def_bitmap else {
        return Ok(n);
    };
    let end = ap
        .def_pos
        .checked_add(n)
        .filter(|&e| e <= bm.len())
        .ok_or(ParquetError::Corrupt("def levels exhausted on skip"))?;
    let valid = count_bitmap_valid_range(bm, ap.def_pos, n);
    ap.def_pos = end;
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
    state.buf_pos = 0;
    state.initialized = true;
    state.validated_dict_len = None;
    Ok(())
}

/// Decodes all remaining RLE dictionary codes into `state.buf` and validates that every code is
/// strictly `< dict_len` before any consumer reads from `state.buf`.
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

fn count_total_non_null_in_page(ap: &ActivePage) -> usize {
    match &ap.def_bitmap {
        None => ap.rows_remaining,
        Some(bm) => count_bitmap_valid_range(bm, ap.def_pos, ap.rows_remaining),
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
    let remaining_after = match &ap.def_bitmap {
        None => ap.rows_remaining,
        Some(bm) => out.len() + count_bitmap_valid_range(bm, ap.def_pos, bm.len() - ap.def_pos),
    };
    let page_bytes = ap.page_buf.as_slice();
    let ActivePageValues::RleDict {
        bit_width,
        rle_offset,
        run_state,
        all_null_page,
        ..
    } = &mut ap.values
    else {
        return Err(ParquetError::Corrupt("expected RleDict active page"));
    };
    if *all_null_page {
        return Err(ParquetError::Corrupt(
            "non-null value in empty RLE_DICTIONARY page",
        ));
    }
    ensure_rle_dict_decoded(
        &page_bytes[*rle_offset..],
        *bit_width,
        remaining_after,
        dict_len,
        run_state,
    )?;
    let end = run_state.buf_pos + out.len();
    let slice = run_state
        .buf
        .get(run_state.buf_pos..end)
        .ok_or(ParquetError::Corrupt("RLE_DICTIONARY codes exhausted"))?;
    out.copy_from_slice(slice);
    run_state.buf_pos = end;
    Ok(())
}

pub(super) fn skip_rows_in_page(
    meta: &ColumnMeta,
    dict_len: Option<usize>,
    ap: &mut ActivePage,
    n: usize,
) -> Result<(), ParquetError> {
    let total_non_null_before = count_total_non_null_in_page(ap);
    let non_null = skip_page_validity_and_count_valid(ap, n)?;
    let page_bytes = ap.page_buf.as_slice();
    match &mut ap.values {
        ActivePageValues::Plain {
            values_start,
            byte_pos,
            bit_pos,
            ..
        } => {
            let mut dec = PlainDecoder::new(&page_bytes[*values_start + *byte_pos..]);
            match meta.physical_type {
                PhysicalType::Boolean => {
                    let mut bdec = PlainDecoder::new(&page_bytes[*values_start..]);
                    bdec.skip_bools(*bit_pos + non_null)?;
                    *bit_pos += non_null;
                }
                PhysicalType::Int32 | PhysicalType::Float => {
                    dec.skip_fixed(non_null, 4)?;
                    *byte_pos += dec.byte_pos();
                }
                PhysicalType::Int64 | PhysicalType::Double => {
                    dec.skip_fixed(non_null, 8)?;
                    *byte_pos += dec.byte_pos();
                }
                PhysicalType::ByteArray => {
                    dec.skip_byte_arrays(non_null)?;
                    *byte_pos += dec.byte_pos();
                }
                PhysicalType::FixedLenByteArray => {
                    let tl = require_flba_len(meta, None)?;
                    dec.skip_fixed(non_null, tl)?;
                    *byte_pos += dec.byte_pos();
                }
                PhysicalType::Int96 => {
                    return Err(ParquetError::Unsupported("INT96 is unsupported"));
                }
            }
        }
        ActivePageValues::RleDict {
            bit_width,
            rle_offset,
            run_state,
            all_null_page,
            ..
        } => {
            if non_null > 0 {
                if *all_null_page {
                    return Err(ParquetError::Corrupt("skip non-null in all-null dict page"));
                }
                let dict_len =
                    dict_len.ok_or(ParquetError::Corrupt("RLE_DICTIONARY without dictionary"))?;
                ensure_rle_dict_decoded(
                    &page_bytes[*rle_offset..],
                    *bit_width,
                    total_non_null_before,
                    dict_len,
                    run_state,
                )?;
                run_state.buf_pos = run_state
                    .buf_pos
                    .checked_add(non_null)
                    .filter(|&e| e <= run_state.buf.len())
                    .ok_or(ParquetError::Corrupt("RLE_DICTIONARY skip OOB"))?;
            }
        }
        ActivePageValues::RleBool {
            values_start,
            values_end,
            run_state,
            ..
        } => {
            if non_null > 0 {
                ensure_rle_decoded(
                    &page_bytes[*values_start..*values_end],
                    1,
                    total_non_null_before,
                    run_state,
                )?;
                run_state.buf_pos = run_state
                    .buf_pos
                    .checked_add(non_null)
                    .filter(|&e| e <= run_state.buf.len())
                    .ok_or(ParquetError::Corrupt("RLE boolean skip OOB"))?;
            }
        }
        ActivePageValues::DeltaBinaryPacked { decoded, idx, .. } => {
            *idx = idx
                .checked_add(non_null)
                .filter(|&e| e <= decoded.len())
                .ok_or(ParquetError::Corrupt("DELTA_BINARY_PACKED skip OOB"))?;
        }
        ActivePageValues::DeltaLengthByteArray(st) => {
            st.skip(non_null)?;
        }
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
    match &mut out_col.data {
        ColumnData::FlatBool(v) => dec.read_bools(n, v)?,
        ColumnData::FlatI32(v) => match meta.physical_type {
            PhysicalType::Int32 => dec.read_i32(n, v)?,
            PhysicalType::FixedLenByteArray => {
                let tl = require_flba_len(meta, Some(16))?;
                dec.read_fixed_decimal_i32(n, tl, v)?;
            }
            _ => {
                return Err(ParquetError::Corrupt(
                    "unexpected physical type for FlatI32",
                ));
            }
        },
        ColumnData::FlatI64(v) => match meta.physical_type {
            PhysicalType::Int64 => dec.read_i64(n, v)?,
            PhysicalType::Int32 if meta.is_uint32 => dec.read_u32_as_i64(n, v)?,
            PhysicalType::FixedLenByteArray => {
                let tl = require_flba_len(meta, Some(16))?;
                dec.read_fixed_decimal_i64(n, tl, v)?;
            }
            _ => {
                return Err(ParquetError::Corrupt(
                    "unexpected physical type for FlatI64",
                ));
            }
        },
        ColumnData::FlatI128(v) => {
            let tl = require_flba_len(meta, Some(16))?;
            dec.read_fixed_decimal_i128(n, tl, v)?;
        }
        ColumnData::FlatF64(v) => match meta.physical_type {
            PhysicalType::Float => dec.read_f32_as_f64(n, v)?,
            PhysicalType::Double => dec.read_f64(n, v)?,
            _ => {
                return Err(ParquetError::Corrupt(
                    "unexpected physical type for FlatF64",
                ));
            }
        },
        ColumnData::StringView(v) => match meta.physical_type {
            PhysicalType::ByteArray => {
                let _ = dec.read_byte_array_views(n, base_offset, buf_idx, check_utf8, v)?;
            }
            PhysicalType::FixedLenByteArray => {
                let tl = require_flba_len(meta, None)?;
                let _ = dec.read_fixed_len_views(n, tl, base_offset, buf_idx, check_utf8, v)?;
            }
            _ => {
                return Err(ParquetError::Corrupt(
                    "unexpected physical type for StringView",
                ));
            }
        },
        ColumnData::Constant { len, .. } => *len += n,
        ColumnData::Dictionary { .. } | ColumnData::Variant(_) => {
            return Err(ParquetError::Corrupt(
                "unexpected Dictionary/Variant target vector",
            ));
        }
    }
    Ok(())
}

pub(super) fn gather_from_dict(
    dict: &DictionaryState,
    codes: &[u32],
    validity: Option<&ValidityBitmap>,
    raw_len: usize,
    sel: Option<&[u32]>,
    out_col: &mut ColumnVector,
    out_bufs: &mut Vec<BufferBacking<'static>>,
) -> Result<(), ParquetError> {
    let count = sel.map_or(raw_len, |s| s.len());
    if count == 0 {
        return Ok(());
    }
    let dict_buf_idx = if matches!(out_col.data, ColumnData::StringView(_)) {
        dict.backing
            .as_ref()
            .map_or(0, |b| ensure_batch_buf(out_bufs, b))
    } else {
        0
    };
    if let Some(bm_in) = validity {
        let mut bm = ValidityBitmap::with_capacity(count);
        match sel {
            None => {
                for r in 0..raw_len {
                    bm.push(bm_in.is_valid(r));
                }
            }
            Some(indices) => {
                for &r in indices {
                    bm.push(bm_in.is_valid(r as usize));
                }
            }
        }
        out_col.set_arrow_validity((!bm.all_are_valid()).then_some(bm));
    }

    macro_rules! gather_typed {
        ($dst:expr, $src:expr, $zero:expr, $map:expr) => {{
            $dst.reserve(count);
            match (sel, validity) {
                (None, None) => {
                    for &code in &codes[..raw_len] {
                        $dst.push($map($src[code as usize]));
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
                (Some(indices), None) => {
                    for &r in indices {
                        $dst.push($map($src[codes[r as usize] as usize]));
                    }
                }
                (Some(indices), Some(bm)) => {
                    for &r in indices {
                        let idx = r as usize;
                        $dst.push(if bm.is_valid(idx) {
                            $map($src[codes[idx] as usize])
                        } else {
                            $zero
                        });
                    }
                }
            }
        }};
    }

    match (&mut out_col.data, &dict.values.data) {
        (ColumnData::FlatI32(dst), ColumnData::FlatI32(src)) => gather_typed!(dst, src, 0, |v| v),
        (ColumnData::FlatI64(dst), ColumnData::FlatI64(src)) => gather_typed!(dst, src, 0, |v| v),
        (ColumnData::FlatI128(dst), ColumnData::FlatI128(src)) => {
            gather_typed!(dst, src, 0, |v| v)
        }
        (ColumnData::FlatF64(dst), ColumnData::FlatF64(src)) => {
            gather_typed!(dst, src, 0.0, |v| v)
        }
        (ColumnData::FlatBool(dst), ColumnData::FlatBool(src)) => {
            gather_typed!(dst, src, 0, |v| v)
        }
        (ColumnData::StringView(dst), ColumnData::StringView(src)) => {
            if dict_buf_idx == 0 {
                gather_typed!(dst, src, StringView::EMPTY, |sv: StringView| sv);
            } else {
                gather_typed!(dst, src, StringView::EMPTY, |sv: StringView| {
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

/// Scatters `valid_count` dense values (starting at `start_idx` in `vec`) across `total_rows` slots
/// using `bm` in reverse so no auxiliary buffer is allocated.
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
        if bm.is_valid(r) {
            read -= 1;
            vec[start_idx + r] = vec[read];
        } else {
            vec[start_idx + r] = zero;
        }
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
    out_col: &mut ColumnVector,
    out_bufs: &mut Vec<BufferBacking<'static>>,
) -> Result<(), ParquetError> {
    let start_len = out_col.len();
    let needs_buf_idx = matches!(out_col.data, ColumnData::StringView(_));

    match &mut ap.values {
        ActivePageValues::Plain {
            values_start,
            byte_pos,
            bit_pos,
            needs_utf8_check,
        } => {
            let buf_idx = if needs_buf_idx && valid_count > 0 {
                let PageStorage::Shared(arc) = &ap.page_buf else {
                    return Err(ParquetError::Corrupt(
                        "StringView page missing Shared backing",
                    ));
                };
                ensure_batch_buf(out_bufs, arc)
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
            ..
        } => {
            let dict = dict.ok_or(ParquetError::Corrupt("RLE_DICTIONARY without dictionary"))?;
            if valid_count > 0 {
                if *all_null_page {
                    return Err(ParquetError::Corrupt(
                        "non-null value in empty RLE_DICTIONARY page",
                    ));
                }
                let dict_len = dict.values.len();
                let remaining_after = match &ap.def_bitmap {
                    None => ap.rows_remaining,
                    Some(bm) => {
                        valid_count
                            + count_bitmap_valid_range(bm, ap.def_pos, bm.len() - ap.def_pos)
                    }
                };
                let page_bytes = ap.page_buf.as_slice();
                ensure_rle_dict_decoded(
                    &page_bytes[*rle_offset..],
                    *bit_width,
                    remaining_after,
                    dict_len,
                    run_state,
                )?;
                let end = run_state.buf_pos + valid_count;
                let slice = run_state
                    .buf
                    .get(run_state.buf_pos..end)
                    .ok_or(ParquetError::Corrupt("RLE_DICTIONARY codes exhausted"))?;
                run_state.buf_pos = end;
                gather_from_dict(dict, slice, None, valid_count, None, out_col, out_bufs)?;
            }
        }
        ActivePageValues::RleBool {
            values_start,
            values_end,
            run_state,
            ..
        } => {
            if valid_count > 0 {
                let remaining_after = match &ap.def_bitmap {
                    None => ap.rows_remaining,
                    Some(bm) => {
                        valid_count
                            + count_bitmap_valid_range(bm, ap.def_pos, bm.len() - ap.def_pos)
                    }
                };
                let page_bytes = ap.page_buf.as_slice();
                ensure_rle_decoded(
                    &page_bytes[*values_start..*values_end],
                    1,
                    remaining_after,
                    run_state,
                )?;
                let end = run_state.buf_pos + valid_count;
                let slice = run_state
                    .buf
                    .get(run_state.buf_pos..end)
                    .ok_or(ParquetError::Corrupt("RLE boolean values exhausted"))?;
                if let ColumnData::FlatBool(dst) = &mut out_col.data {
                    dst.reserve(valid_count);
                    for &v in slice {
                        dst.push(u8::from(v != 0));
                    }
                }
                run_state.buf_pos = end;
            }
        }
        ActivePageValues::DeltaBinaryPacked { decoded, idx, .. } => {
            let end = *idx + valid_count;
            let slice = decoded.get(*idx..end).ok_or(ParquetError::Corrupt(
                "DELTA_BINARY_PACKED values exhausted",
            ))?;
            *idx = end;
            match &mut out_col.data {
                ColumnData::FlatI32(dst) => {
                    dst.reserve(valid_count);
                    for &v in slice {
                        dst.push(v as i32);
                    }
                }
                ColumnData::FlatI64(dst) => {
                    dst.reserve(valid_count);
                    if meta.is_uint32 {
                        for &v in slice {
                            dst.push(i64::from(v as u32));
                        }
                    } else {
                        dst.extend_from_slice(slice);
                    }
                }
                _ => {
                    return Err(ParquetError::Corrupt(
                        "unexpected output vector for DELTA_BINARY_PACKED",
                    ));
                }
            }
        }
        ActivePageValues::DeltaLengthByteArray(st) => {
            let buf_idx = if valid_count > 0 {
                let PageStorage::Shared(arc) = &ap.page_buf else {
                    return Err(ParquetError::Corrupt(
                        "DELTA_LENGTH page missing Shared backing",
                    ));
                };
                ensure_batch_buf(out_bufs, arc)
            } else {
                0
            };
            if let ColumnData::StringView(dst) = &mut out_col.data {
                let _ = st.read_views(valid_count, ap.page_buf.as_slice(), buf_idx, dst)?;
            } else {
                return Err(ParquetError::Corrupt(
                    "unexpected output vector for DELTA_LENGTH_BYTE_ARRAY",
                ));
            }
        }
    }

    // If this chunk contained nulls, scatter dense decoded values into their final row slots.
    if let Some(bm) = page_bm {
        match &mut out_col.data {
            ColumnData::FlatI32(v) => {
                scatter_nulls_in_place(v, start_len, total_rows, valid_count, bm, 0);
            }
            ColumnData::FlatI64(v) => {
                scatter_nulls_in_place(v, start_len, total_rows, valid_count, bm, 0);
            }
            ColumnData::FlatI128(v) => {
                scatter_nulls_in_place(v, start_len, total_rows, valid_count, bm, 0);
            }
            ColumnData::FlatF64(v) => {
                scatter_nulls_in_place(v, start_len, total_rows, valid_count, bm, 0.0);
            }
            ColumnData::FlatBool(v) => {
                scatter_nulls_in_place(v, start_len, total_rows, valid_count, bm, 0);
            }
            ColumnData::StringView(v) => {
                scatter_nulls_in_place(
                    v,
                    start_len,
                    total_rows,
                    valid_count,
                    bm,
                    StringView::EMPTY,
                );
            }
            ColumnData::Constant { len, .. } => {
                *len = start_len + total_rows;
            }
            ColumnData::Dictionary { .. } | ColumnData::Variant(_) => {}
        }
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
