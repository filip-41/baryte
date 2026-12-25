//! Per-column streaming Parquet cursor handling page advancement, dictionary-code filtering,
//! zero-materialization dictionary emission, and batch decoding.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::io::compress::BlockDecompressor;
use crate::model::columnar::{
    BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, ScanPredicate, TrackedBuf,
    ValidityBitmap,
};

use super::super::ParquetError;
use super::super::prune::{ColumnMeta, RowRange};
use super::super::thrift::{
    ColumnMetaData, CompactReader, CompressionCodec, Encoding, OffsetIndex, PageHeader, PageType,
};
use super::metadata::{MorselBytes, column_chunk_bounds, ranges_overlap};
use super::page::{
    ActivePage, ActivePageValues, decode_dictionary_page, decode_page_values_chunk,
    ensure_batch_buf, ensure_rle_dict_decoded, gather_from_dict, open_data_page, page_encoding,
    page_num_rows, read_page_validity, read_rle_dict_codes, skip_rows_in_page,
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
    pub(super) values: ColumnVector,
    pub(super) backing: Option<Arc<TrackedBuf>>,
    pub(super) filter: Option<DictPredicateFilter>,
}

#[derive(Debug)]
pub(super) struct ColumnCursor {
    meta: ColumnMeta,
    codec: CompressionCodec,
    dict: Option<DictionaryState>,
    pages: Vec<DataPageDesc>,
    next_page_idx: usize,
    cur_row: u64,
    active: Option<ActivePage>,
}

impl ColumnCursor {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        meta: ColumnMeta,
        col_md: &ColumnMetaData,
        rg_rows: u64,
        offset_index: Option<&OffsetIndex>,
        row_ranges: &[RowRange],
        view: &MorselBytes<'_>,
        col_preds: &[&ScanPredicate],
        decompress_scratch: &mut Vec<u8>,
        decompressor: &mut BlockDecompressor,
        budget: &Option<Arc<dyn BudgetAccount>>,
        max_page_bytes: usize,
    ) -> Result<Self, ParquetError> {
        if col_md.physical_type != meta.physical_type {
            return Err(ParquetError::Corrupt(
                "ColumnMetaData physical_type disagrees with SchemaElement",
            ));
        }
        let (chunk_start, chunk_end) = column_chunk_bounds(col_md)?;
        let max_needed_row = row_ranges.last().map_or(0, |r| r.end);
        let mut dict: Option<DictionaryState> = None;
        let mut pages: Vec<DataPageDesc> = Vec::new();

        if let Some(oi) = offset_index
            && !oi.page_locations.is_empty()
        {
            let first_data_off = u64::try_from(oi.page_locations[0].offset)
                .map_err(|_| ParquetError::Corrupt("negative first data page offset"))?;
            if chunk_start < first_data_off {
                let raw = view.slice_at(chunk_start, 1)?;
                let mut tr = CompactReader::new(raw);
                let hdr = tr.read_page_header()?;
                if hdr.page_type == PageType::DictionaryPage {
                    let payload_off = chunk_start + tr.position() as u64;
                    let comp_len = usize::try_from(hdr.compressed_page_size)
                        .map_err(|_| ParquetError::Corrupt("negative dict page size"))?;
                    let payload = view.exact_at(payload_off, comp_len)?;
                    dict = Some(decode_dictionary_page(
                        &meta,
                        col_md.codec,
                        &hdr,
                        payload,
                        col_preds,
                        decompress_scratch,
                        decompressor,
                        budget,
                        max_page_bytes,
                    )?);
                }
            }
            let n_pages = oi.page_locations.len();
            for p in 0..n_pages {
                let p_start = u64::try_from(oi.page_locations[p].first_row_index)
                    .map_err(|_| ParquetError::Corrupt("negative first_row_index"))?;
                let p_end = if p + 1 < n_pages {
                    u64::try_from(oi.page_locations[p + 1].first_row_index)
                        .map_err(|_| ParquetError::Corrupt("negative first_row_index"))?
                } else {
                    rg_rows
                };
                if !ranges_overlap(row_ranges, p_start, p_end) {
                    continue;
                }
                let off = u64::try_from(oi.page_locations[p].offset)
                    .map_err(|_| ParquetError::Corrupt("negative page offset"))?;
                let raw = view.slice_at(off, 1)?;
                let mut tr = CompactReader::new(raw);
                let hdr = tr.read_page_header()?;
                let payload_offset = off + tr.position() as u64;
                pages.push(DataPageDesc {
                    payload_offset,
                    header: hdr,
                    row_start: p_start,
                    row_end: p_end,
                });
            }
        } else {
            // Sequential header scan across column chunk (zero decompression of skipped pages).
            let mut pos = chunk_start;
            let mut row_cursor = 0u64;
            while pos < chunk_end && row_cursor < max_needed_row {
                let raw = view.slice_at(pos, 1)?;
                let mut tr = CompactReader::new(raw);
                let hdr = tr.read_page_header()?;
                let hdr_len = tr.position() as u64;
                let comp_len = u64::try_from(hdr.compressed_page_size)
                    .map_err(|_| ParquetError::Corrupt("negative compressed_page_size"))?;
                let payload_offset = pos + hdr_len;
                let next_pos = payload_offset
                    .checked_add(comp_len)
                    .ok_or(ParquetError::Corrupt("page offset overflow"))?;
                match hdr.page_type {
                    PageType::DictionaryPage => {
                        let payload = view.exact_at(payload_offset, comp_len as usize)?;
                        dict = Some(decode_dictionary_page(
                            &meta,
                            col_md.codec,
                            &hdr,
                            payload,
                            col_preds,
                            decompress_scratch,
                            decompressor,
                            budget,
                            max_page_bytes,
                        )?);
                    }
                    PageType::DataPage | PageType::DataPageV2 => {
                        let n_rows = page_num_rows(&hdr)? as u64;
                        let p_start = row_cursor;
                        let p_end = row_cursor + n_rows;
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
        })
    }

    fn close_active_page(&mut self, decompress_scratch: &mut Vec<u8>) {
        if let Some(ap) = self.active.take() {
            ap.page_buf.recycle_into(decompress_scratch);
        }
    }

    fn ensure_page_loaded(
        &mut self,
        view: &MorselBytes<'_>,
        decompress_scratch: &mut Vec<u8>,
        decompressor: &mut BlockDecompressor,
        budget: &Option<Arc<dyn BudgetAccount>>,
        max_page_bytes: usize,
    ) -> Result<(), ParquetError> {
        if let Some(ap) = &self.active
            && ap.rows_remaining > 0
        {
            return Ok(());
        }
        self.close_active_page(decompress_scratch);
        let desc = self
            .pages
            .get(self.next_page_idx)
            .ok_or(ParquetError::Corrupt("unexpected end of column pages"))?
            .clone();
        self.next_page_idx += 1;
        self.cur_row = desc.row_start;
        let ap = open_data_page(
            &self.meta,
            self.codec,
            &desc,
            view,
            decompress_scratch,
            decompressor,
            budget,
            max_page_bytes,
        )?;
        self.active = Some(ap);
        Ok(())
    }

    /// Advances this cursor to `target_row` (skipping whole pages without decompressing them).
    pub(super) fn advance_to(
        &mut self,
        target_row: u64,
        view: &MorselBytes<'_>,
        decompress_scratch: &mut Vec<u8>,
        decompressor: &mut BlockDecompressor,
        budget: &Option<Arc<dyn BudgetAccount>>,
        max_page_bytes: usize,
    ) -> Result<(), ParquetError> {
        if self.cur_row >= target_row {
            return Ok(());
        }
        // Drop active page if target_row lies past its end.
        if let Some(ap) = &self.active {
            let active_end = self.cur_row + ap.rows_remaining as u64;
            if target_row >= active_end {
                self.cur_row = active_end;
                self.close_active_page(decompress_scratch);
            }
        }
        // Skip entire unopened pages whose row_end <= target_row without decompressing them.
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
            self.ensure_page_loaded(
                view,
                decompress_scratch,
                decompressor,
                budget,
                max_page_bytes,
            )?;
            let skip_n = (target_row - self.cur_row)
                .min(self.active.as_ref().unwrap().rows_remaining as u64)
                as usize;
            let ap = self.active.as_mut().unwrap();
            skip_rows_in_page(&self.meta, dict_len, ap, skip_n)?;
            self.cur_row += skip_n as u64;
            if ap.rows_remaining == 0 {
                self.close_active_page(decompress_scratch);
            }
        }
        Ok(())
    }

    /// Returns `true` when the next `batch_rows` can be filtered directly via dictionary `u32`
    /// codes without materializing dictionary values.
    pub(super) fn can_filter_dict_codes(
        &mut self,
        batch_rows: usize,
        view: &MorselBytes<'_>,
        decompress_scratch: &mut Vec<u8>,
        decompressor: &mut BlockDecompressor,
        budget: &Option<Arc<dyn BudgetAccount>>,
        max_page_bytes: usize,
    ) -> Result<bool, ParquetError> {
        let Some(dict) = &self.dict else {
            return Ok(false);
        };
        if dict.filter.is_none() {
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
            let rows = (next.row_end - next.row_start) as usize;
            let is_dict_enc = matches!(enc, Encoding::RleDictionary | Encoding::PlainDictionary);
            if is_dict_enc && rows >= batch_rows {
                self.ensure_page_loaded(
                    view,
                    decompress_scratch,
                    decompressor,
                    budget,
                    max_page_bytes,
                )?;
                return Ok(true);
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
    /// `out_col`, retaining [`ColumnData::Dictionary`] for low-cardinality non-null string/binary
    /// columns when safe and zero-copying any out-of-line `StringView` backing buffer via `Arc::clone`.
    pub(super) fn materialize_dict_codes(
        &self,
        codes: &[u32],
        validity: Option<&ValidityBitmap>,
        raw_len: usize,
        sel: Option<&[u32]>,
        out_col: &mut ColumnVector,
        out_bufs: &mut Vec<BufferBacking<'static>>,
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
            && dict.values.len() <= 1024
        {
            let dict_buf_idx = dict
                .backing
                .as_ref()
                .map_or(0, |b| ensure_batch_buf(out_bufs, b));
            let mut dict_vals = dict.values.clone();
            if dict_buf_idx != 0
                && let ColumnData::StringView(views) = &mut dict_vals.data
            {
                for sv in views.iter_mut() {
                    if !sv.is_inline() {
                        *sv = sv.with_loc(dict_buf_idx, sv.offset().unwrap_or(0));
                    }
                }
            }
            match &mut out_col.data {
                ColumnData::Dictionary { keys, values } => {
                    keys.clear();
                    keys.reserve(count);
                    match sel {
                        None => keys.extend_from_slice(&codes[..raw_len]),
                        Some(indices) => keys.extend(indices.iter().map(|&r| codes[r as usize])),
                    }
                    **values = dict_vals;
                }
                _ => {
                    let keys = match sel {
                        None => codes[..raw_len].to_vec(),
                        Some(indices) => indices.iter().map(|&r| codes[r as usize]).collect(),
                    };
                    out_col.data = ColumnData::Dictionary {
                        keys,
                        values: alloc::boxed::Box::new(dict_vals),
                    };
                }
            }
            out_col.set_arrow_validity(None);
            return Ok(());
        }

        if matches!(out_col.data, ColumnData::Dictionary { .. }) {
            *out_col = ColumnVector::new_empty(self.meta.logical_type.clone(), raw_len);
        }
        gather_from_dict(dict, codes, validity, raw_len, sel, out_col, out_bufs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_rows(
        &mut self,
        total_rows: usize,
        view: &MorselBytes<'_>,
        decompress_scratch: &mut Vec<u8>,
        decompressor: &mut BlockDecompressor,
        budget: &Option<Arc<dyn BudgetAccount>>,
        max_page_bytes: usize,
        out_col: &mut ColumnVector,
        out_bufs: &mut Vec<BufferBacking<'static>>,
    ) -> Result<(), ParquetError> {
        // Zero-materialization Dictionary fast path: when an entire batch comes from one
        // non-null low-cardinality `RLE_DICTIONARY` string/binary page (`dict_len <= 1024`),
        // emit `ColumnData::Dictionary` directly so downstream operators (e.g. HashAggregate)
        // operate on dictionary codes rather than hashing/copying 16-byte views per row.
        if total_rows > 0
            && matches!(
                self.meta.logical_type,
                LogicalType::Utf8 | LogicalType::Binary
            )
            && self.dict.as_ref().is_some_and(|d| d.values.len() <= 1024)
        {
            self.ensure_page_loaded(
                view,
                decompress_scratch,
                decompressor,
                budget,
                max_page_bytes,
            )?;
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
                let dict_len = dict.values.len();
                let ap = self.active.as_mut().unwrap();
                let ActivePageValues::RleDict {
                    bit_width,
                    rle_offset,
                    run_state,
                    ..
                } = &mut ap.values
                else {
                    unreachable!()
                };
                let page_bytes = ap.page_buf.as_slice();
                ensure_rle_dict_decoded(
                    &page_bytes[*rle_offset..],
                    *bit_width,
                    ap.rows_remaining,
                    dict_len,
                    run_state,
                )?;
                let end = run_state.buf_pos + total_rows;
                let slice = run_state
                    .buf
                    .get(run_state.buf_pos..end)
                    .ok_or(ParquetError::Corrupt("RLE_DICTIONARY codes exhausted"))?;
                run_state.buf_pos = end;

                let dict_buf_idx = dict
                    .backing
                    .as_ref()
                    .map_or(0, |b| ensure_batch_buf(out_bufs, b));

                let mut dict_vals = dict.values.clone();
                if dict_buf_idx != 0
                    && let ColumnData::StringView(views) = &mut dict_vals.data
                {
                    for sv in views.iter_mut() {
                        if !sv.is_inline() {
                            *sv = sv.with_loc(dict_buf_idx, sv.offset().unwrap_or(0));
                        }
                    }
                }

                match &mut out_col.data {
                    ColumnData::Dictionary { keys, values } => {
                        keys.clear();
                        keys.extend_from_slice(slice);
                        **values = dict_vals;
                    }
                    _ => {
                        out_col.data = ColumnData::Dictionary {
                            keys: slice.to_vec(),
                            values: alloc::boxed::Box::new(dict_vals),
                        };
                    }
                }
                out_col.set_arrow_validity(None);
                ap.rows_remaining -= total_rows;
                self.cur_row += total_rows as u64;
                if ap.rows_remaining == 0 {
                    self.close_active_page(decompress_scratch);
                }
                return Ok(());
            }
        }

        if matches!(out_col.data, ColumnData::Dictionary { .. }) {
            *out_col = ColumnVector::new_empty(self.meta.logical_type.clone(), total_rows);
        }

        let mut rem = total_rows;
        let mut combined_bm: Option<ValidityBitmap> = None;
        let mut rows_written = 0usize;

        while rem > 0 {
            self.ensure_page_loaded(
                view,
                decompress_scratch,
                decompressor,
                budget,
                max_page_bytes,
            )?;
            let take = rem.min(self.active.as_ref().unwrap().rows_remaining);
            let ap = self.active.as_mut().unwrap();

            let mut page_bm = None;
            let valid_count = read_page_validity(ap, take, &mut page_bm)?;

            // Merge page validity into batch validity lazily (zero allocation when all valid).
            match (&mut combined_bm, &page_bm) {
                (None, None) => {}
                (None, Some(pbm)) => {
                    let mut bm = ValidityBitmap::all_valid(rows_written);
                    for i in 0..take {
                        bm.push(pbm.is_valid(i));
                    }
                    combined_bm = Some(bm);
                }
                (Some(bm), None) => {
                    for _ in 0..take {
                        bm.push(true);
                    }
                }
                (Some(bm), Some(pbm)) => {
                    for i in 0..take {
                        bm.push(pbm.is_valid(i));
                    }
                }
            }

            decode_page_values_chunk(
                &self.meta,
                self.dict.as_ref(),
                ap,
                take,
                valid_count,
                page_bm.as_ref(),
                out_col,
                out_bufs,
            )?;

            ap.rows_remaining -= take;
            self.cur_row += take as u64;
            rows_written += take;
            rem -= take;
            if ap.rows_remaining == 0 {
                self.close_active_page(decompress_scratch);
            }
        }

        out_col.set_arrow_validity(combined_bm.filter(|bm| !bm.all_are_valid()));
        Ok(())
    }
}
