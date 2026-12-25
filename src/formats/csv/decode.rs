//! Columnar CSV scan plan, filter-before-parse batch decoding, and SIMD chunk-level UTF-8
//! validation.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::kern::ClampedTier;
use crate::kern::utf8::validate_utf8_with_tier;
use crate::model::columnar::parse_num::{
    parse_bool, parse_date32_ymd, parse_f64_fast, parse_i64_fast,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, ColumnData, LogicalType, PredicateOp, ScalarValue,
    ScanPredicate, StringView, TrackedBuf, ValidityBitmap, VectorBatch, eval_column_predicate,
};

use super::scan::{FieldSpan, SPAN_HAS_DOUBLED_QUOTE, SPAN_MISSING, SPAN_QUOTED};
use super::{CsvError, CsvOptions, CsvSchema};

/// Reusable per-worker scratchpad for [`super::CsvSource::next_batch`] (zero per-batch `Vec` churn).
#[derive(Debug)]
pub struct CsvWorkerState {
    pub(super) spans: Vec<FieldSpan>,
    pub(super) sel_a: Vec<u32>,
    pub(super) sel_b: Vec<u32>,
    pub(super) sub_sel_a: Vec<u32>,
    pub(super) sub_sel_b: Vec<u32>,
    pub(super) unescape_tmp: Vec<u8>,
    pub(super) col_unescape: Vec<u8>,
}

/// Shared scan plan and SIMD row/batch decoder used by both [`super::CsvSource`] and
/// [`super::CsvReadAtSource`].
pub(super) struct CsvScanPlan {
    pub(super) schema: CsvSchema,
    pub(super) opts: CsvOptions,
    pub(super) tier: ClampedTier,
    pub(super) proj_cols: Vec<usize>,
    pub(super) proj_types: Vec<LogicalType>,
    pub(super) schema_to_slot: Vec<u32>,
    pub(super) proj_to_slot: Vec<usize>,
    pub(super) num_needed: usize,
    pub(super) pred_stages: Vec<(usize, Vec<PredicateOp>)>,
    pub(super) non_pred_proj_cols: Vec<usize>,
    pub(super) has_str_cols: bool,
    pub(super) has_utf8_cols: bool,
}

#[derive(Clone, Copy)]
struct ColParseCtx {
    proj_idx: usize,
    use_sel: bool,
    out_rows: usize,
    batch_start: usize,
    batch_window_ok: bool,
    chunk_valid_utf8: bool,
}

impl CsvScanPlan {
    pub(super) fn new(
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
    ) -> Result<Self, CsvError> {
        let schema_ncols = schema.columns.len();
        let proj_cols: Vec<usize> = match projection {
            Some(cols) => {
                for &c in cols {
                    if c >= schema_ncols {
                        return Err(CsvError::InvalidColumnIndex {
                            index: c,
                            num_columns: schema_ncols,
                        });
                    }
                }
                cols.to_vec()
            }
            None => (0..schema_ncols).collect(),
        };

        let proj_types: Vec<LogicalType> = proj_cols
            .iter()
            .map(|&c| schema.columns[c].logical_type.clone())
            .collect();

        let mut schema_to_slot = vec![u32::MAX; schema_ncols];
        let mut proj_to_slot = Vec::with_capacity(proj_cols.len());
        let mut num_needed = 0usize;
        for &sc in &proj_cols {
            let slot = if schema_to_slot[sc] == u32::MAX {
                let s = num_needed;
                schema_to_slot[sc] = s as u32;
                num_needed += 1;
                s
            } else {
                schema_to_slot[sc] as usize
            };
            proj_to_slot.push(slot);
        }

        let mut pred_stages: Vec<(usize, Vec<PredicateOp>)> = Vec::new();
        for pred in predicates {
            if pred.col >= proj_cols.len() {
                return Err(CsvError::InvalidColumnIndex {
                    index: pred.col,
                    num_columns: proj_cols.len(),
                });
            }
            if let Some((_, ops)) = pred_stages.iter_mut().find(|(c, _)| *c == pred.col) {
                ops.push(pred.op);
            } else {
                pred_stages.push((pred.col, vec![pred.op]));
            }
        }
        let non_pred_proj_cols: Vec<usize> = (0..proj_cols.len())
            .filter(|c| !pred_stages.iter().any(|(pc, _)| pc == c))
            .collect();
        let has_str_cols = proj_types
            .iter()
            .any(|t| matches!(t, LogicalType::Utf8 | LogicalType::Binary));
        let has_utf8_cols = proj_types.iter().any(|t| matches!(t, LogicalType::Utf8));

        Ok(Self {
            schema,
            opts,
            tier: ClampedTier::detect(),
            proj_cols,
            proj_types,
            schema_to_slot,
            proj_to_slot,
            num_needed,
            pred_stages,
            non_pred_proj_cols,
            has_str_cols,
            has_utf8_cols,
        })
    }

    /// Validates UTF-8 once over a whole chunk/slab via SIMD `kern::utf8::validate_utf8_with_tier`.
    ///
    /// When `true`, every unquoted/quoted field sub-slice bounded by ASCII delimiters (`< 0x80`)
    /// is guaranteed valid UTF-8 and skips per-cell validation completely.
    #[inline]
    pub(super) fn validate_chunk_utf8(&self, chunk: &[u8]) -> bool {
        if !self.has_utf8_cols {
            return true;
        }
        self.schema.delimiter < 0x80
            && self.schema.quote < 0x80
            && validate_utf8_with_tier(chunk, self.tier.get())
    }

    #[must_use]
    pub(super) fn new_batch<'out>(&self) -> VectorBatch<'out> {
        VectorBatch::new_with_schema(&self.proj_types, BATCH_SIZE)
    }

    #[must_use]
    pub(super) fn new_worker_state(&self) -> CsvWorkerState {
        CsvWorkerState {
            spans: vec![FieldSpan::default(); BATCH_SIZE * self.num_needed],
            sel_a: Vec::with_capacity(BATCH_SIZE),
            sel_b: Vec::with_capacity(BATCH_SIZE),
            sub_sel_a: Vec::with_capacity(BATCH_SIZE),
            sub_sel_b: Vec::with_capacity(BATCH_SIZE),
            unescape_tmp: Vec::with_capacity(256),
            col_unescape: Vec::new(),
        }
    }

    /// Decodes the next non-empty batch from `src[*cursor..end]`.
    ///
    /// When `borrow_src` is `Some(bsrc)` (zero-copy [`super::CsvSource`]), out-of-line unescaped
    /// strings borrow directly from `bsrc`. When `borrow_src` is `None` (owned streaming
    /// [`super::CsvReadAtSource`]), inline `<= 12 B` strings allocate nothing and only out-of-line
    /// `> 12 B` strings are packed into a compact per-batch [`TrackedBuf`] honoring `budget`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_next_batch<'out>(
        &self,
        src: &[u8],
        borrow_src: Option<&'out [u8]>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        cursor: &mut usize,
        end: usize,
        has_quotes: bool,
        chunk_valid_utf8: bool,
        morsel_seq: u64,
        sub_batch: &mut u32,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'out>,
    ) -> Result<bool, CsvError> {
        let required_spans = BATCH_SIZE * self.num_needed;
        if state.spans.len() < required_spans {
            state.spans.resize(required_spans, FieldSpan::default());
        }
        if out.columns.len() != self.proj_types.len() {
            *out = self.new_batch();
        }

        while *cursor < end {
            out.clear_for_reuse();
            let (row_count, batch_start, batch_end) = if has_quotes {
                self.scan_batch_quoted(src, cursor, end, &mut state.spans)?
            } else {
                self.scan_batch_quote_free(src, cursor, end, &mut state.spans)?
            };
            if row_count == 0 {
                continue;
            }

            let batch_window_ok = batch_end - batch_start <= i32::MAX as usize;
            let mut used_borrowed = false;
            if let Some(bsrc) = borrow_src
                && self.has_str_cols
            {
                let slice = if batch_window_ok {
                    &bsrc[batch_start..batch_end]
                } else {
                    &bsrc[0..0]
                };
                out.push_buffer(BufferBacking::Borrowed(slice));
            }

            let final_rows = if self.pred_stages.is_empty() {
                for proj_idx in 0..self.proj_cols.len() {
                    let ctx = ColParseCtx {
                        proj_idx,
                        use_sel: false,
                        out_rows: row_count,
                        batch_start,
                        batch_window_ok,
                        chunk_valid_utf8,
                    };
                    self.parse_column_rows(
                        src,
                        borrow_src,
                        budget,
                        ctx,
                        state,
                        out,
                        &mut used_borrowed,
                    )?;
                }
                row_count
            } else {
                // Stage 0: parse only the first predicate column across all scanned rows.
                let (first_col, first_ops) = &self.pred_stages[0];
                let ctx0 = ColParseCtx {
                    proj_idx: *first_col,
                    use_sel: false,
                    out_rows: row_count,
                    batch_start,
                    batch_window_ok,
                    chunk_valid_utf8,
                };
                self.parse_column_rows(
                    src,
                    borrow_src,
                    budget,
                    ctx0,
                    state,
                    out,
                    &mut used_borrowed,
                )?;
                eval_stage_ops(
                    &out.columns[*first_col],
                    &out.buffers,
                    first_ops,
                    row_count,
                    &mut state.sel_a,
                    &mut state.sel_b,
                );
                if state.sel_a.is_empty() {
                    continue;
                }
                out.columns[*first_col].compact_by_sel(&state.sel_a);

                // Subsequent predicate stages parse ONLY rows surviving in `state.sel_a`.
                let mut empty = false;
                for stage_idx in 1..self.pred_stages.len() {
                    let (pcol, ops) = &self.pred_stages[stage_idx];
                    let cur_len = state.sel_a.len();
                    let ctx = ColParseCtx {
                        proj_idx: *pcol,
                        use_sel: true,
                        out_rows: cur_len,
                        batch_start,
                        batch_window_ok,
                        chunk_valid_utf8,
                    };
                    self.parse_column_rows(
                        src,
                        borrow_src,
                        budget,
                        ctx,
                        state,
                        out,
                        &mut used_borrowed,
                    )?;
                    eval_stage_ops(
                        &out.columns[*pcol],
                        &out.buffers,
                        ops,
                        cur_len,
                        &mut state.sub_sel_a,
                        &mut state.sub_sel_b,
                    );
                    if state.sub_sel_a.is_empty() {
                        empty = true;
                        break;
                    }
                    for (prev_col, _) in &self.pred_stages[..=stage_idx] {
                        out.columns[*prev_col].compact_by_sel(&state.sub_sel_a);
                    }
                    state.sel_b.clear();
                    for &sub_i in &state.sub_sel_a {
                        state.sel_b.push(state.sel_a[sub_i as usize]);
                    }
                    core::mem::swap(&mut state.sel_a, &mut state.sel_b);
                }
                if empty {
                    continue;
                }

                // Step 3: parse remaining projected columns ONLY for surviving rows.
                let sel_len = state.sel_a.len();
                for &proj_idx in &self.non_pred_proj_cols {
                    let ctx = ColParseCtx {
                        proj_idx,
                        use_sel: true,
                        out_rows: sel_len,
                        batch_start,
                        batch_window_ok,
                        chunk_valid_utf8,
                    };
                    self.parse_column_rows(
                        src,
                        borrow_src,
                        budget,
                        ctx,
                        state,
                        out,
                        &mut used_borrowed,
                    )?;
                }
                sel_len
            };

            if borrow_src.is_some() && self.has_str_cols && !used_borrowed && out.buffers.len() == 1
            {
                out.buffers.clear();
            }
            out.raw_len = final_rows;
            out.sel = None;
            out.batch_seq = morsel_seq | u64::from(*sub_batch);
            *sub_batch = sub_batch.wrapping_add(1);
            return Ok(true);
        }

        out.clear_for_reuse();
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_column_rows<'out>(
        &self,
        src: &[u8],
        borrow_src: Option<&'out [u8]>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        ctx: ColParseCtx,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'out>,
        used_borrowed_buf: &mut bool,
    ) -> Result<(), CsvError> {
        let proj_idx = ctx.proj_idx;
        let slot = self.proj_to_slot[proj_idx];
        let schema_col = self.proj_cols[proj_idx];
        let (num_needed, reject_errors, quote) =
            (self.num_needed, self.opts.reject_errors, self.schema.quote);
        let logical_type = &self.proj_types[proj_idx];
        let col_vec = &mut out.columns[proj_idx];
        col_vec.clear_for_reuse();

        match logical_type {
            LogicalType::Null => {
                col_vec.data = ColumnData::Constant {
                    value: ScalarValue::Null,
                    len: ctx.out_rows,
                };
            }
            LogicalType::Bool => {
                let (data, validity) = col_vec.data_and_arrow_validity_mut();
                let ColumnData::FlatBool(dst) = data else {
                    unreachable!("Bool column must use FlatBool");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    validity,
                    0u8,
                    LogicalType::Bool,
                    |b| parse_bool(b).map(u8::from),
                )?;
                col_vec.sync_state_len();
            }
            LogicalType::Int32 => {
                let (data, validity) = col_vec.data_and_arrow_validity_mut();
                let ColumnData::FlatI32(dst) = data else {
                    unreachable!("Int32 column must use FlatI32");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    validity,
                    0i32,
                    LogicalType::Int32,
                    |b| parse_i64_fast(b).and_then(|n| i32::try_from(n).ok()),
                )?;
                col_vec.sync_state_len();
            }
            LogicalType::Int64 => {
                let (data, validity) = col_vec.data_and_arrow_validity_mut();
                let ColumnData::FlatI64(dst) = data else {
                    unreachable!("Int64 column must use FlatI64");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    validity,
                    0i64,
                    LogicalType::Int64,
                    parse_i64_fast,
                )?;
                col_vec.sync_state_len();
            }
            LogicalType::Float64 => {
                let (data, validity) = col_vec.data_and_arrow_validity_mut();
                let ColumnData::FlatF64(dst) = data else {
                    unreachable!("Float64 column must use FlatF64");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    validity,
                    0.0f64,
                    LogicalType::Float64,
                    parse_f64_fast,
                )?;
                col_vec.sync_state_len();
            }
            LogicalType::Date32 => {
                let (data, validity) = col_vec.data_and_arrow_validity_mut();
                let ColumnData::FlatI32(dst) = data else {
                    unreachable!("Date32 column must use FlatI32");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    validity,
                    0i32,
                    LogicalType::Date32,
                    parse_date32_ymd,
                )?;
                col_vec.sync_state_len();
            }
            LogicalType::Utf8 | LogicalType::Binary => {
                let check_utf8 = matches!(logical_type, LogicalType::Utf8) && !ctx.chunk_valid_utf8;
                let tier = self.tier.get();
                let owned_buf_idx = out.buffers.len() as u32;
                state.col_unescape.clear();
                let mut extra_borrowed: Vec<(usize, &'out [u8])> = Vec::new();
                {
                    let (data, validity) = col_vec.data_and_arrow_validity_mut();
                    let ColumnData::StringView(dst) = data else {
                        unreachable!("Utf8/Binary column must use StringView");
                    };
                    for out_i in 0..ctx.out_rows {
                        let r = if ctx.use_sel {
                            state.sel_a[out_i] as usize
                        } else {
                            out_i
                        };
                        let span = state.spans[r * num_needed + slot];
                        if (span.flags & SPAN_MISSING) != 0
                            || (span.len == 0 && (span.flags & SPAN_QUOTED) == 0)
                        {
                            dst.push(StringView::EMPTY);
                            mark_null(validity, out_i);
                            continue;
                        }
                        if span.len == 0 {
                            dst.push(StringView::EMPTY);
                            mark_valid(validity);
                            continue;
                        }
                        let raw = &src[span.start..span.start + span.len as usize];
                        if (span.flags & SPAN_HAS_DOUBLED_QUOTE) != 0 {
                            unescape_doubled_quote(raw, quote, &mut state.unescape_tmp);
                            if check_utf8 && !validate_utf8_with_tier(&state.unescape_tmp, tier) {
                                if reject_errors {
                                    return Err(CsvError::InvalidUtf8 { offset: span.start });
                                }
                                dst.push(StringView::EMPTY);
                                mark_null(validity, out_i);
                                continue;
                            }
                            if let Some(inline) = StringView::try_new_inline(&state.unescape_tmp) {
                                dst.push(inline);
                            } else {
                                let off = state.col_unescape.len();
                                if off + state.unescape_tmp.len() > i32::MAX as usize {
                                    return Err(CsvError::ScalarTooLarge { offset: span.start });
                                }
                                state.col_unescape.extend_from_slice(&state.unescape_tmp);
                                dst.push(StringView::new_outline(
                                    &state.col_unescape[off..],
                                    owned_buf_idx,
                                    off as u32,
                                ));
                            }
                        } else {
                            if check_utf8 && !validate_utf8_with_tier(raw, tier) {
                                if reject_errors {
                                    return Err(CsvError::InvalidUtf8 { offset: span.start });
                                }
                                dst.push(StringView::EMPTY);
                                mark_null(validity, out_i);
                                continue;
                            }
                            if let Some(inline) = StringView::try_new_inline(raw) {
                                dst.push(inline);
                            } else if let Some(bsrc) = borrow_src {
                                if ctx.batch_window_ok {
                                    *used_borrowed_buf = true;
                                    dst.push(StringView::new_outline(
                                        raw,
                                        0,
                                        (span.start - ctx.batch_start) as u32,
                                    ));
                                } else {
                                    dst.push(StringView::EMPTY);
                                    extra_borrowed.push((
                                        out_i,
                                        &bsrc[span.start..span.start + span.len as usize],
                                    ));
                                }
                            } else {
                                let off = state.col_unescape.len();
                                if off + raw.len() > i32::MAX as usize {
                                    return Err(CsvError::ScalarTooLarge { offset: span.start });
                                }
                                state.col_unescape.extend_from_slice(raw);
                                dst.push(StringView::new_outline(
                                    &state.col_unescape[off..],
                                    owned_buf_idx,
                                    off as u32,
                                ));
                            }
                        }
                        mark_valid(validity);
                    }
                }
                col_vec.sync_state_len();
                if !state.col_unescape.is_empty() {
                    let owned = core::mem::take(&mut state.col_unescape);
                    let tracked = make_tracked_buf(owned, budget)?;
                    let pushed = out.push_buffer(BufferBacking::from_tracked(tracked));
                    debug_assert_eq!(pushed, owned_buf_idx);
                }
                for (out_i, raw) in extra_borrowed {
                    let bidx = out.push_buffer(BufferBacking::Borrowed(raw));
                    if let ColumnData::StringView(dst) = &mut out.columns[proj_idx].data {
                        dst[out_i] = StringView::new_outline(raw, bidx, 0);
                    }
                }
            }
            other => {
                return Err(CsvError::TypeParseError {
                    offset: ctx.batch_start,
                    column: schema_col,
                    expected: other.clone(),
                });
            }
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn parse_prim<T: Copy>(
        &self,
        src: &[u8],
        ctx: ColParseCtx,
        state: &mut CsvWorkerState,
        dst: &mut Vec<T>,
        validity: &mut Option<ValidityBitmap>,
        null_val: T,
        expected: LogicalType,
        parse_fn: impl Fn(&[u8]) -> Option<T>,
    ) -> Result<(), CsvError> {
        let slot = self.proj_to_slot[ctx.proj_idx];
        let schema_col = self.proj_cols[ctx.proj_idx];
        for out_i in 0..ctx.out_rows {
            let r = if ctx.use_sel {
                state.sel_a[out_i] as usize
            } else {
                out_i
            };
            let span = state.spans[r * self.num_needed + slot];
            let bytes = span_bytes(src, span, self.schema.quote, &mut state.unescape_tmp);
            if (span.flags & SPAN_MISSING) != 0 || bytes.is_empty() {
                dst.push(null_val);
                mark_null(validity, out_i);
            } else if let Some(v) = parse_fn(bytes) {
                dst.push(v);
                mark_valid(validity);
            } else if self.opts.reject_errors {
                return Err(CsvError::TypeParseError {
                    offset: span.start,
                    column: schema_col,
                    expected,
                });
            } else {
                dst.push(null_val);
                mark_null(validity, out_i);
            }
        }
        Ok(())
    }
}

#[inline]
fn make_tracked_buf(
    data: Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<Arc<TrackedBuf>, CsvError> {
    let len = data.len();
    if let Some(acct) = budget {
        if !acct.try_reserve(len) {
            return Err(CsvError::OutOfMemory);
        }
        Ok(Arc::new(TrackedBuf::with_budget(
            data,
            len,
            Arc::clone(acct),
        )))
    } else {
        Ok(Arc::new(TrackedBuf::new(data)))
    }
}

fn eval_stage_ops(
    col: &crate::model::columnar::ColumnVector,
    buffers: &[BufferBacking<'_>],
    ops: &[PredicateOp],
    raw_len: usize,
    sel_a: &mut Vec<u32>,
    sel_b: &mut Vec<u32>,
) {
    eval_column_predicate(col, buffers, &ops[0], None, raw_len, sel_a);
    for op in &ops[1..] {
        if sel_a.is_empty() {
            break;
        }
        eval_column_predicate(col, buffers, op, Some(sel_a), raw_len, sel_b);
        core::mem::swap(sel_a, sel_b);
    }
}

#[inline(always)]
fn mark_null(validity: &mut Option<ValidityBitmap>, out_i: usize) {
    match validity {
        Some(bm) => bm.push(false),
        None => {
            let mut bm = ValidityBitmap::all_valid(out_i);
            bm.push(false);
            *validity = Some(bm);
        }
    }
}

#[inline(always)]
fn mark_valid(validity: &mut Option<ValidityBitmap>) {
    if let Some(bm) = validity {
        bm.push(true);
    }
}

#[inline(always)]
fn unescape_doubled_quote(raw: &[u8], quote: u8, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let b = raw[i];
        out.push(b);
        i += if b == quote && i + 1 < raw.len() && raw[i + 1] == quote {
            2
        } else {
            1
        };
    }
}

#[inline(always)]
fn span_bytes<'a>(src: &'a [u8], span: FieldSpan, quote: u8, tmp: &'a mut Vec<u8>) -> &'a [u8] {
    if (span.flags & SPAN_MISSING) != 0 || span.len == 0 {
        return &[];
    }
    let raw = &src[span.start..span.start + span.len as usize];
    if (span.flags & SPAN_HAS_DOUBLED_QUOTE) != 0 {
        unescape_doubled_quote(raw, quote, tmp);
        tmp.as_slice()
    } else {
        raw
    }
}
