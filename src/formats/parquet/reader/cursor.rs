//! Per-column streaming Parquet cursor handling page advancement, dictionary-code filtering,
//! zero-materialization dictionary emission, and batch decoding.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::model::columnar::{
    ColumnData, ColumnVector, DictKeys, DynamicFilter, LogicalType, ScanPredicate, ValidityBitmap,
};

use super::super::ParquetError;
use super::super::prune::{ColumnMeta, RowRange, column_bloom_may_match_slice};
use super::super::thrift::{
    ColumnMetaData, CompactReader, CompressionCodec, Encoding, OffsetIndex, PageHeader, PageType,
};
use super::metadata::{column_chunk_bounds, for_each_offset_page, pos_u64, ranges_overlap};
use super::page::{
    ActivePage, ActivePageValues, PageReadCtx, decode_dictionary_page, decode_page_values_chunk,
    gather_from_dict, open_data_page, page_encoding, page_num_rows, read_page_validity,
    read_rle_dict_codes, skip_rows_in_page, try_gather_plain_selected,
};

#[derive(Debug, Clone)]
pub(super) struct DataPageDesc {
    pub(super) payload_offset: u64,
    pub(super) header: PageHeader,
    pub(super) row_start: u64,
    pub(super) row_end: u64,
}

#[derive(Debug)]
pub(super) struct DictPredicateFilter {
    pub(super) match_bits: Vec<u64>,
    pub(super) requires_null: bool,
    pub(super) any_dict_match: bool,
    pub(super) always_false: bool,
}

#[derive(Debug)]
pub(super) struct DictionaryState {
    /// Self-contained `Arc<ColumnVector<'static>>` owning its own string buffers (shared zero-copy).
    pub(super) values: Arc<ColumnVector<'static>>,
    pub(super) filter: Option<DictPredicateFilter>,
}

/// Maximum dictionary cardinality retained zero-copy as compact `DictKeys::U16`.
const DICT_U16_MAX_LEN: usize = 1024;

#[derive(Debug)]
pub(super) struct ColumnCursor {
    meta: ColumnMeta,
    codec: CompressionCodec,
    dict: Option<DictionaryState>,
    pages: Vec<DataPageDesc>,
    next_page_idx: usize,
    cur_row: u64,
    active: Option<ActivePage>,
    bloom_pruned: bool,
}

fn emit_u16_dict(
    out_col: &mut ColumnVector<'static>,
    dict_values: &Arc<ColumnVector<'static>>,
    keys_iter: impl ExactSizeIterator<Item = u16>,
) {
    match &mut out_col.data {
        ColumnData::Dictionary {
            keys: DictKeys::U16(keys),
            values,
        } => {
            keys.clear();
            keys.reserve(keys_iter.len());
            keys.extend(keys_iter);
            if !Arc::ptr_eq(values, dict_values) {
                *values = Arc::clone(dict_values);
            }
        }
        _ => {
            out_col.data = ColumnData::Dictionary {
                keys: DictKeys::U16(keys_iter.collect()),
                values: Arc::clone(dict_values),
            };
        }
    }
    out_col.set_arrow_validity(None);
}

impl ColumnCursor {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        meta: ColumnMeta,
        col_md: &ColumnMetaData,
        rg_rows: u64,
        offset_index: Option<&OffsetIndex>,
        row_ranges: &[RowRange],
        col_preds: &[&ScanPredicate],
        col_dyn_filters: &[&DynamicFilter],
        ctx: &mut PageReadCtx<'_, '_>,
    ) -> Result<Self, ParquetError> {
        if col_md.physical_type != meta.physical_type {
            return Err(ParquetError::Corrupt(
                "ColumnMetaData physical_type disagrees with SchemaElement",
            ));
        }
        // Algebraic 32-byte Parquet SBBF pruning: when a Bloom filter proves no row in this column
        // chunk can satisfy pushed `Eq`/`InList`/`DynamicFilter` predicates, skip dictionary decode
        // and all page header scans completely.
        if col_md.bloom_filter_offset.is_some()
            && (!col_preds.is_empty() || !col_dyn_filters.is_empty())
            && let Some(full) = ctx.view.full
            && !column_bloom_may_match_slice(full, col_md, &meta, col_preds, col_dyn_filters)
        {
            return Ok(Self {
                meta,
                codec: col_md.codec,
                dict: None,
                pages: Vec::new(),
                next_page_idx: 0,
                cur_row: row_ranges.first().map_or(0, |r| r.start),
                active: None,
                bloom_pruned: true,
            });
        }
        let (chunk_start, chunk_end) = column_chunk_bounds(col_md)?;
        let max_needed_row = row_ranges.last().map_or(0, |r| r.end);
        let mut dict: Option<DictionaryState> = None;
        let mut pages: Vec<DataPageDesc> = Vec::new();
        let decode_dict = |hdr: &PageHeader, payload_off: u64, ctx: &mut PageReadCtx<'_, '_>| {
            let comp_len = usize::try_from(hdr.compressed_page_size)
                .map_err(|_| ParquetError::Corrupt("negative dict page size"))?;
            let payload = ctx.view.exact_at(payload_off, comp_len)?;
            decode_dictionary_page(
                &meta,
                col_md.codec,
                hdr,
                payload,
                col_preds,
                col_dyn_filters,
                ctx,
            )
        };

        if let Some(oi) = offset_index
            && !oi.page_locations.is_empty()
        {
            let first_data_off = pos_u64(
                oi.page_locations[0].offset,
                "negative first data page offset",
            )?;
            if chunk_start < first_data_off {
                let mut tr = CompactReader::new(ctx.view.slice_at(chunk_start, 1)?);
                let hdr = tr.read_page_header()?;
                if hdr.page_type == PageType::DictionaryPage {
                    dict = Some(decode_dict(&hdr, chunk_start + tr.position() as u64, ctx)?);
                }
            }
            for_each_offset_page(oi, rg_rows, row_ranges, true, |loc, p_start, p_end| {
                let off = pos_u64(loc.offset, "negative page offset")?;
                let loc_sz = pos_u64(
                    i64::from(loc.compressed_page_size),
                    "negative OffsetIndex compressed_page_size",
                )?;
                let mut tr = CompactReader::new(ctx.view.slice_at(off, 1)?);
                let hdr = tr.read_page_header()?;
                let comp_len = pos_u64(
                    i64::from(hdr.compressed_page_size),
                    "negative compressed_page_size",
                )?;
                let hdr_and_body = (tr.position() as u64)
                    .checked_add(comp_len)
                    .ok_or(ParquetError::Corrupt("page size overflow"))?;
                if hdr_and_body > loc_sz {
                    return Err(ParquetError::Corrupt(
                        "PageHeader exceeds OffsetIndex compressed_page_size",
                    ));
                }
                if page_num_rows(&hdr)? as u64 != p_end - p_start {
                    return Err(ParquetError::Corrupt(
                        "OffsetIndex page row count disagrees with PageHeader",
                    ));
                }
                pages.push(DataPageDesc {
                    payload_offset: off + tr.position() as u64,
                    header: hdr,
                    row_start: p_start,
                    row_end: p_end,
                });
                Ok(())
            })?;
        } else {
            // Sequential header scan across column chunk (zero decompression of skipped pages).
            let (mut pos, mut row_cursor) = (chunk_start, 0u64);
            while pos < chunk_end && row_cursor < max_needed_row {
                let mut tr = CompactReader::new(ctx.view.slice_at(pos, 1)?);
                let hdr = tr.read_page_header()?;
                let comp_len = pos_u64(
                    i64::from(hdr.compressed_page_size),
                    "negative compressed_page_size",
                )?;
                let payload_offset = pos + tr.position() as u64;
                let next_pos = payload_offset
                    .checked_add(comp_len)
                    .ok_or(ParquetError::Corrupt("page offset overflow"))?;
                match hdr.page_type {
                    PageType::DictionaryPage => {
                        if dict.is_some() {
                            return Err(ParquetError::Corrupt(
                                "duplicate DictionaryPage in column chunk",
                            ));
                        }
                        dict = Some(decode_dict(&hdr, payload_offset, ctx)?);
                    }
                    PageType::DataPage | PageType::DataPageV2 => {
                        let p_start = row_cursor;
                        let p_end = row_cursor + page_num_rows(&hdr)? as u64;
                        row_cursor = p_end;
                        if ranges_overlap(row_ranges, p_start, p_end) {
                            pages.push(DataPageDesc {
                                payload_offset,
                                header: hdr,
                                row_start: p_start,
                                row_end: p_end,
                            });
                        }
                    }
                    PageType::IndexPage => {}
                }
                pos = next_pos;
            }
        }

        let initial_row = pages.first().map_or(0, |p| p.row_start);
        Ok(Self {
            meta,
            codec: col_md.codec,
            dict,
            pages,
            next_page_idx: 0,
            cur_row: initial_row,
            active: None,
            bloom_pruned: false,
        })
    }

    fn close_active_page(&mut self, decompress_scratch: &mut Vec<u8>) {
        if let Some(ap) = self.active.take() {
            ap.page_buf.recycle_into(decompress_scratch);
        }
    }

    fn ensure_page_loaded(&mut self, ctx: &mut PageReadCtx<'_, '_>) -> Result<(), ParquetError> {
        if let Some(ap) = &self.active
            && ap.rows_remaining > 0
        {
            return Ok(());
        }
        self.close_active_page(ctx.scratch);
        let desc = self
            .pages
            .get(self.next_page_idx)
            .ok_or(ParquetError::Corrupt("unexpected end of column pages"))?
            .clone();
        self.next_page_idx += 1;
        self.cur_row = desc.row_start;
        self.active = Some(open_data_page(&self.meta, self.codec, &desc, ctx)?);
        Ok(())
    }

    /// Advances this cursor to `target_row` (skipping whole pages without decompressing them).
    pub(super) fn advance_to(
        &mut self,
        target_row: u64,
        ctx: &mut PageReadCtx<'_, '_>,
    ) -> Result<(), ParquetError> {
        if self.bloom_pruned {
            self.cur_row = self.cur_row.max(target_row);
            return Ok(());
        }
        if self.cur_row >= target_row {
            return Ok(());
        }
        if let Some(ap) = &self.active {
            let active_end = self.cur_row + ap.rows_remaining as u64;
            if target_row >= active_end {
                self.cur_row = active_end;
                self.close_active_page(ctx.scratch);
            }
        }
        if self.active.is_none() {
            while let Some(p) = self.pages.get(self.next_page_idx) {
                if p.row_end <= target_row {
                    self.cur_row = p.row_end;
                    self.next_page_idx += 1;
                } else {
                    break;
                }
            }
        }
        let dict_len = self.dict.as_ref().map(|d| d.values.len());
        while self.cur_row < target_row {
            self.ensure_page_loaded(ctx)?;
            let ap = self.active.as_mut().unwrap();
            let skip_n = (target_row - self.cur_row).min(ap.rows_remaining as u64) as usize;
            skip_rows_in_page(&self.meta, dict_len, ap, skip_n)?;
            self.cur_row += skip_n as u64;
            if ap.rows_remaining == 0 {
                self.close_active_page(ctx.scratch);
            }
        }
        Ok(())
    }

    /// Returns `true` when the next `batch_rows` can be filtered directly via dictionary `u32`
    /// codes without materializing dictionary values.
    pub(super) fn can_filter_dict_codes(
        &mut self,
        batch_rows: usize,
        ctx: &mut PageReadCtx<'_, '_>,
    ) -> Result<bool, ParquetError> {
        if self.bloom_pruned {
            return Ok(true);
        }
        if self.dict.as_ref().and_then(|d| d.filter.as_ref()).is_none() {
            return Ok(false);
        }
        if let Some(ap) = &self.active
            && ap.rows_remaining >= batch_rows
        {
            return Ok(matches!(ap.values, ActivePageValues::RleDict { .. }));
        }
        if self.active.is_none()
            && let Some(next) = self.pages.get(self.next_page_idx)
        {
            let enc = page_encoding(&next.header)?;
            let rows = next.row_end.saturating_sub(next.row_start) as usize;
            if matches!(enc, Encoding::RleDictionary | Encoding::PlainDictionary)
                && rows >= batch_rows
            {
                self.ensure_page_loaded(ctx)?;
                return Ok(self.active.as_ref().is_some_and(|ap| {
                    ap.rows_remaining >= batch_rows
                        && matches!(ap.values, ActivePageValues::RleDict { .. })
                }));
            }
        }
        Ok(false)
    }

    /// Decodes dictionary `u32` codes + validity for `batch_rows` and evaluates the precomputed
    /// dictionary bitset filter directly into `sel_out`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_dict_codes_and_filter(
        &mut self,
        batch_rows: usize,
        sel_in: Option<&[u32]>,
        sel_out: &mut Vec<u32>,
        codes_out: &mut Vec<u32>,
        validity_out: &mut Option<ValidityBitmap>,
        code_scratch: &mut Vec<u32>,
        decompress_scratch: &mut Vec<u8>,
    ) -> Result<(), ParquetError> {
        sel_out.clear();
        if self.bloom_pruned {
            codes_out.clear();
            *validity_out = None;
            self.cur_row += batch_rows as u64;
            return Ok(());
        }
        let dict = self
            .dict
            .as_ref()
            .ok_or(ParquetError::Corrupt("missing dictionary"))?;
        let filter = dict
            .filter
            .as_ref()
            .ok_or(ParquetError::Corrupt("missing dictionary filter"))?;
        let dict_len = dict.values.len();
        let ap = self
            .active
            .as_mut()
            .ok_or(ParquetError::Corrupt("missing active dict page"))?;
        if ap.rows_remaining < batch_rows {
            return Err(ParquetError::Corrupt(
                "dictionary page has fewer remaining rows than requested batch",
            ));
        }

        let valid_count = read_page_validity(ap, batch_rows, validity_out)?;
        codes_out.clear();
        codes_out.resize(batch_rows, 0);

        if valid_count > 0 {
            if let Some(bm) = validity_out.as_ref() {
                code_scratch.clear();
                code_scratch.resize(valid_count, 0);
                read_rle_dict_codes(ap, dict_len, code_scratch)?;
                let mut vi = 0usize;
                for (r, slot) in codes_out.iter_mut().enumerate() {
                    if bm.is_valid(r) {
                        *slot = code_scratch[vi];
                        vi += 1;
                    }
                }
            } else {
                read_rle_dict_codes(ap, dict_len, &mut codes_out[..valid_count])?;
            }
        }
        ap.rows_remaining -= batch_rows;
        self.cur_row += batch_rows as u64;
        let finished_page = ap.rows_remaining == 0;
        let always_false = filter.always_false;
        let requires_null = filter.requires_null;
        let any_dict_match = filter.any_dict_match;

        if !always_false && requires_null {
            if let Some(bm) = validity_out.as_ref() {
                match sel_in {
                    None => sel_out.extend(
                        (0..batch_rows)
                            .filter(|&r| !bm.is_valid(r))
                            .map(|r| r as u32),
                    ),
                    Some(sel) => {
                        sel_out.extend(sel.iter().copied().filter(|&r| !bm.is_valid(r as usize)))
                    }
                }
            }
        } else if !always_false && any_dict_match {
            let bits = &filter.match_bits;
            let keep = |r: usize| -> bool {
                validity_out.as_ref().is_none_or(|bm| bm.is_valid(r))
                    && ((bits[codes_out[r] as usize >> 6] >> (codes_out[r] as usize & 63)) & 1) != 0
            };
            match sel_in {
                None => sel_out.extend((0..batch_rows).filter(|&r| keep(r)).map(|r| r as u32)),
                Some(sel) => sel_out.extend(sel.iter().copied().filter(|&r| keep(r as usize))),
            }
        }
        if finished_page {
            self.close_active_page(decompress_scratch);
        }
        Ok(())
    }

    /// Materializes `codes` (either all `0..raw_len` or only `sel` rows) from `self.dict` into
    /// `out_col`, retaining [`ColumnData::Dictionary`] with compact `DictKeys::U16` for
    /// low-cardinality non-null string/binary columns and sharing `Arc<ColumnVector>` zero-copy.
    pub(super) fn materialize_dict_codes(
        &mut self,
        codes: &[u32],
        validity: Option<&ValidityBitmap>,
        raw_len: usize,
        sel: Option<&[u32]>,
        out_col: &mut ColumnVector<'static>,
    ) -> Result<(), ParquetError> {
        let dict = self.dict.as_ref().ok_or(ParquetError::Corrupt(
            "missing dictionary for materialization",
        ))?;
        let count = sel.map_or(raw_len, |s| s.len());
        let all_surviving_valid = match (validity, sel) {
            (None, _) => true,
            (Some(bm), None) => bm.all_are_valid(),
            (Some(bm), Some(indices)) => indices.iter().all(|&r| bm.is_valid(r as usize)),
        };
        if count > 0
            && all_surviving_valid
            && matches!(
                self.meta.logical_type,
                LogicalType::Utf8 | LogicalType::Binary
            )
            && !dict.values.is_empty()
            && dict.values.len() <= DICT_U16_MAX_LEN
        {
            match sel {
                None => emit_u16_dict(
                    out_col,
                    &dict.values,
                    codes[..raw_len].iter().map(|&c| c as u16),
                ),
                Some(ix) => emit_u16_dict(
                    out_col,
                    &dict.values,
                    ix.iter().map(|&r| codes[r as usize] as u16),
                ),
            }
            return Ok(());
        }

        if matches!(out_col.data, ColumnData::Dictionary { .. }) {
            *out_col = ColumnVector::new_empty(self.meta.logical_type.clone(), raw_len);
        }
        gather_from_dict(dict, codes, validity, raw_len, sel, out_col)
    }

    /// Attempts a selected-row PLAIN fixed-width gather when `sel` is highly selective
    /// (`<= 25%` surviving) and the batch fits within a single non-null PLAIN page.
    /// Returns `Ok(true)` if the batch was decoded and compacted directly into `out_col`, or
    /// `Ok(false)` without advancing the cursor so the caller can fall back to `decode_rows`.
    pub(super) fn try_decode_rows_selected(
        &mut self,
        total_rows: usize,
        sel: &[u32],
        ctx: &mut PageReadCtx<'_, '_>,
        out_col: &mut ColumnVector<'static>,
    ) -> Result<bool, ParquetError> {
        if total_rows == 0
            || sel.len() * 4 > total_rows
            || matches!(out_col.data, ColumnData::Dictionary { .. })
        {
            return Ok(false);
        }
        self.ensure_page_loaded(ctx)?;
        let ap = self.active.as_mut().unwrap();
        if try_gather_plain_selected(&self.meta, ap, total_rows, sel, out_col)? {
            self.cur_row += total_rows as u64;
            if ap.rows_remaining == 0 {
                self.close_active_page(ctx.scratch);
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn decode_rows(
        &mut self,
        total_rows: usize,
        ctx: &mut PageReadCtx<'_, '_>,
        out_col: &mut ColumnVector<'static>,
    ) -> Result<(), ParquetError> {
        if self.bloom_pruned {
            // Defensive fallback if a dynamic filter generation changed mid-morsel: SBBF already
            // proved no row matches the column's non-null `Eq`/`InList`/`DynamicFilter`, so all-NULL
            // values guarantee downstream predicate evaluation yields an empty selection.
            out_col.data = ColumnData::Constant {
                value: crate::model::columnar::ScalarValue::Null,
                len: total_rows,
            };
            out_col.set_arrow_validity(None);
            self.cur_row += total_rows as u64;
            return Ok(());
        }
        if total_rows > 0
            && matches!(
                self.meta.logical_type,
                LogicalType::Utf8 | LogicalType::Binary
            )
            && self
                .dict
                .as_ref()
                .is_some_and(|d| d.values.len() <= DICT_U16_MAX_LEN)
        {
            self.ensure_page_loaded(ctx)?;
            let can_emit_dict = self.active.as_ref().is_some_and(|ap| {
                ap.def_bitmap.is_none()
                    && ap.rows_remaining >= total_rows
                    && matches!(
                        ap.values,
                        ActivePageValues::RleDict {
                            all_null_page: false,
                            ..
                        }
                    )
            });
            if can_emit_dict {
                let dict = self.dict.as_ref().unwrap();
                let ap = self.active.as_mut().unwrap();
                let rem = ap.rows_remaining;
                let slice = ap.take_rle_dict_codes(
                    dict.values.len(),
                    rem,
                    total_rows,
                    "RLE_DICTIONARY codes exhausted",
                )?;
                emit_u16_dict(out_col, &dict.values, slice.iter().map(|&c| c as u16));
                ap.rows_remaining -= total_rows;
                self.cur_row += total_rows as u64;
                if ap.rows_remaining == 0 {
                    self.close_active_page(ctx.scratch);
                }
                return Ok(());
            }
        }

        if matches!(out_col.data, ColumnData::Dictionary { .. }) {
            *out_col = ColumnVector::new_empty(self.meta.logical_type.clone(), total_rows);
        }

        let (mut rem, mut combined_bm, mut rows_written) = (total_rows, None, 0usize);
        while rem > 0 {
            self.ensure_page_loaded(ctx)?;
            let ap = self.active.as_mut().unwrap();
            let take = rem.min(ap.rows_remaining);
            let mut page_bm = None;
            let valid_count = read_page_validity(ap, take, &mut page_bm)?;

            // Merge page validity into batch validity lazily (zero allocation when all valid).
            match (&mut combined_bm, &page_bm) {
                (None, None) => {}
                (None, Some(pbm)) => {
                    let mut bm = ValidityBitmap::all_valid(rows_written);
                    (0..take).for_each(|i| bm.push(pbm.is_valid(i)));
                    combined_bm = Some(bm);
                }
                (Some(bm), None) => (0..take).for_each(|_| bm.push(true)),
                (Some(bm), Some(pbm)) => (0..take).for_each(|i| bm.push(pbm.is_valid(i))),
            }

            decode_page_values_chunk(
                &self.meta,
                self.dict.as_ref(),
                ap,
                take,
                valid_count,
                page_bm.as_ref(),
                out_col,
            )?;

            ap.rows_remaining -= take;
            self.cur_row += take as u64;
            rows_written += take;
            rem -= take;
            if ap.rows_remaining == 0 {
                self.close_active_page(ctx.scratch);
            }
        }

        out_col.set_arrow_validity(combined_bm.filter(|bm| !bm.all_are_valid()));
        Ok(())
    }
}
