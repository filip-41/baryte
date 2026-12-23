//! Morsel-driven parallel SIMD CSV/TSV readers with projection and filter-before-parse pushdown.
//!
//! Architecture:
//! - [`CsvSource`] (borrowed `&'src [u8]`) and [`CsvReadAtSource`] (bounded-RAM streaming
//!   [`ReadAt`]) are `Send + Sync` and designed for a single outer `Executor::run_parallel` loop.
//!   They never spawn nested parallel work inside `next_batch`.
//! - Small files (`< 256 KiB` with default chunk size) take a single-morsel zero-overhead path.
//! - Large files partition `[data_start..len]` into 2–4 MiB chunks, run a parallel SIMD
//!   quote-count scan, resolve exact cross-chunk quote entry parity in `O(K)`, and snap every
//!   boundary to the first unquoted `\n` in strictly `O(N)` time.
//! - [`CsvReadAtSource`] keeps peak RAM strictly `O(threads * chunk_size)` by reusing per-worker
//!   chunk buffers across quote-parity planning and batch decoding and snapping boundaries with
//!   4 KiB lookahead strips. On single-threaded large-file scans it streams in a single pass with
//!   `O(chunk_size)` RAM.
//! - Quote-free chunks bypass `prefix_xor` and unescaping completely.
//! - When `predicates` are pushed, `next_batch` runs **filter-before-parse**:
//!   1. Scan up to `BATCH_SIZE` (2,048) rows' field spans with 64-byte SIMD blocks.
//!   2. Parse predicate columns stage-by-stage and evaluate [`eval_column_predicate`]; if no rows
//!      survive, skip parsing all non-predicate columns and advance immediately.
//!   3. Parse remaining projected columns only for surviving rows into dense `0..sel.len()` arrays.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::host::parallel::{DisjointBuf, parallel_chunks};
use crate::host::{CancelToken, Executor, IoError, ReadAt, SyncLock};
use crate::kern::csv::{scan_csv_block_clamped, scan_csv_quote_parity_clamped};
use crate::kern::{ClampedTier, prefix_xor_u64};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, ColumnData, LogicalType, OwnedBatch, PredicateOp,
    ScalarValue, ScanPredicate, StringView, TrackedBuf, ValidityBitmap, VectorBatch,
    eval_column_predicate,
};

use super::parse_num::{parse_bool, parse_date32_ymd, parse_f64_fast, parse_i64_fast};
use super::sniffer::{sniff_csv, sniff_csv_read_at};
use super::{CsvError, CsvOptions, CsvSchema, DEFAULT_CHUNK_SIZE};

const PAR_CSV_MIN_BYTES: usize = 256 * 1024;
const LOOKAHEAD_STRIP_BYTES: usize = 4096;
/// Safety ceiling on streaming single-record window extension (64 MiB) so an unclosed quote never
/// buffers gigabytes into RAM.
const MAX_STREAM_RECORD_BYTES: usize = 64 * 1024 * 1024;
const SPAN_MISSING: u8 = 1 << 0;
const SPAN_QUOTED: u8 = 1 << 1;
const SPAN_HAS_DOUBLED_QUOTE: u8 = 1 << 2;

#[derive(Debug, Clone, Copy, Default)]
struct FieldSpan {
    start: usize,
    len: u32,
    flags: u8,
}

#[derive(Debug, Clone, Copy)]
struct ChunkRange {
    start: usize,
    end: usize,
    has_quotes: bool,
}

/// One parallel work unit (chunk) claimed lock-free from a [`CsvSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvMorsel {
    chunk_idx: usize,
    cursor: usize,
    end: usize,
    has_quotes: bool,
    morsel_seq: u64,
    sub_batch: u32,
}

impl CsvMorsel {
    /// Returns the zero-based chunk index in input order.
    #[inline]
    #[must_use]
    pub const fn chunk_idx(&self) -> usize {
        self.chunk_idx
    }

    /// Returns `true` if any quote byte may appear inside this chunk.
    #[inline]
    #[must_use]
    pub const fn has_quotes(&self) -> bool {
        self.has_quotes
    }
}

/// Reusable per-worker scratchpad for [`CsvSource::next_batch`] (zero per-batch `Vec` churn).
#[derive(Debug)]
pub struct CsvWorkerState {
    spans: Vec<FieldSpan>,
    sel_a: Vec<u32>,
    sel_b: Vec<u32>,
    sub_sel_a: Vec<u32>,
    sub_sel_b: Vec<u32>,
    unescape_tmp: Vec<u8>,
    col_unescape: Vec<u8>,
}

/// Shared scan plan and SIMD row/batch decoder used by both [`CsvSource`] and [`CsvReadAtSource`].
struct CsvScanPlan {
    schema: CsvSchema,
    opts: CsvOptions,
    tier: ClampedTier,
    proj_cols: Vec<usize>,
    proj_types: Vec<LogicalType>,
    schema_to_slot: Vec<u32>,
    proj_to_slot: Vec<usize>,
    num_needed: usize,
    pred_stages: Vec<(usize, Vec<PredicateOp>)>,
    non_pred_proj_cols: Vec<usize>,
    has_str_cols: bool,
}

impl CsvScanPlan {
    fn new(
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
        })
    }

    #[must_use]
    fn new_batch<'out>(&self) -> VectorBatch<'out> {
        VectorBatch::new_with_schema(&self.proj_types, BATCH_SIZE)
    }

    #[must_use]
    fn new_worker_state(&self) -> CsvWorkerState {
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
    /// When `borrow_src` is `Some(bsrc)` (zero-copy [`CsvSource`]), out-of-line unescaped strings
    /// borrow directly from `bsrc`. When `borrow_src` is `None` (owned streaming
    /// [`CsvReadAtSource`]), inline `<= 12 B` strings allocate nothing and only out-of-line
    /// `> 12 B` strings are packed into a compact per-batch [`TrackedBuf`] honoring `budget`.
    #[allow(clippy::too_many_arguments)]
    fn decode_next_batch<'out>(
        &self,
        src: &[u8],
        borrow_src: Option<&'out [u8]>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        cursor: &mut usize,
        end: usize,
        has_quotes: bool,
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

    #[inline(always)]
    fn store_unquoted_span(
        &self,
        row: usize,
        col: usize,
        field_start: usize,
        field_end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(), CsvError> {
        if col < self.schema.columns.len() {
            let slot = self.schema_to_slot[col];
            if slot != u32::MAX {
                let len = field_end - field_start;
                if len > i32::MAX as usize {
                    return Err(CsvError::ScalarTooLarge {
                        offset: field_start,
                    });
                }
                spans[row * self.num_needed + slot as usize] = FieldSpan {
                    start: field_start,
                    len: len as u32,
                    flags: 0,
                };
            }
        }
        Ok(())
    }

    /// Quote-free SIMD fast path: zero `prefix_xor`, zero quote checks, zero unescaping.
    fn scan_batch_quote_free(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        let (delim, quote, tier) = (self.schema.delimiter, self.schema.quote, self.tier);
        let reject_errors = self.opts.reject_errors;
        let batch_start = *cursor;
        let (mut blk_base, mut field_start, mut row_start) =
            (batch_start, batch_start, batch_start);
        let (mut row, mut col) = (0usize, 0usize);

        while blk_base < end {
            let mut m = scan_csv_block_clamped(src, blk_base, delim, quote, tier);
            let rem = end - blk_base;
            if rem < 64 {
                let valid = (1u64 << rem) - 1;
                m.delim &= valid;
                m.nl &= valid;
            }
            let mut sep = m.delim | m.nl;
            while sep != 0 {
                let bit = sep.trailing_zeros() as usize;
                sep &= sep - 1;
                let abs = blk_base + bit;
                let is_nl = ((m.nl >> bit) & 1) != 0;
                let field_end = if is_nl && abs > field_start && src[abs - 1] == b'\r' {
                    abs - 1
                } else {
                    abs
                };
                self.store_unquoted_span(row, col, field_start, field_end, spans)?;
                col += 1;
                field_start = abs + 1;
                if is_nl {
                    self.finish_row_spans(row, col, row_start, abs, spans, reject_errors)?;
                    row += 1;
                    col = 0;
                    row_start = abs + 1;
                    if row == BATCH_SIZE {
                        *cursor = abs + 1;
                        return Ok((row, batch_start, abs + 1));
                    }
                }
            }
            blk_base += 64;
        }

        if field_start < end || col > 0 {
            let field_end = if end > field_start && src[end - 1] == b'\r' {
                end - 1
            } else {
                end
            };
            self.store_unquoted_span(row, col, field_start, field_end, spans)?;
            self.finish_row_spans(row, col + 1, row_start, end, spans, reject_errors)?;
            row += 1;
        }
        *cursor = end;
        Ok((row, batch_start, end))
    }

    /// Quote-aware SIMD path using 64-byte `prefix_xor_u64` for RFC 4180 quoted fields, embedded
    /// newlines, and doubled quotes (`""`).
    fn scan_batch_quoted(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        let (delim, quote, tier) = (self.schema.delimiter, self.schema.quote, self.tier);
        let (schema_ncols, num_needed, reject_errors) = (
            self.schema.columns.len(),
            self.num_needed,
            self.opts.reject_errors,
        );
        let batch_start = *cursor;
        let (mut blk_base, mut field_start, mut row_start) =
            (batch_start, batch_start, batch_start);
        let (mut prev_in_quote, mut field_q_count) = (0u64, 0u32);
        let (mut row, mut col) = (0usize, 0usize);

        while blk_base < end {
            let mut m = scan_csv_block_clamped(src, blk_base, delim, quote, tier);
            let rem = end - blk_base;
            if rem < 64 {
                let valid = (1u64 << rem) - 1;
                m.quote &= valid;
                m.delim &= valid;
                m.nl &= valid;
            }
            let in_q = if m.quote != 0 {
                let iq = prefix_xor_u64(m.quote) ^ prev_in_quote;
                prev_in_quote = ((iq as i64) >> 63) as u64;
                iq
            } else {
                prev_in_quote
            };

            let mut sep = (m.delim | m.nl) & !in_q;
            let mut prev_bit = 0usize;
            while sep != 0 {
                let bit = sep.trailing_zeros() as usize;
                sep &= sep - 1;
                let abs = blk_base + bit;
                let is_nl = ((m.nl >> bit) & 1) != 0;

                let q_in_field = if m.quote != 0 {
                    let range_mask = ((1u64 << bit) - 1) & !((1u64 << prev_bit) - 1);
                    field_q_count + (m.quote & range_mask).count_ones()
                } else {
                    field_q_count
                };
                field_q_count = 0;
                prev_bit = bit + 1;

                let field_end = if is_nl && abs > field_start && src[abs - 1] == b'\r' {
                    abs - 1
                } else {
                    abs
                };
                let span = make_quoted_span(
                    src,
                    field_start,
                    field_end,
                    q_in_field,
                    quote,
                    reject_errors,
                )?;
                if col < schema_ncols {
                    let slot = self.schema_to_slot[col];
                    if slot != u32::MAX {
                        spans[row * num_needed + slot as usize] = span;
                    }
                }
                col += 1;
                field_start = abs + 1;
                if is_nl {
                    self.finish_row_spans(row, col, row_start, abs, spans, reject_errors)?;
                    row += 1;
                    col = 0;
                    row_start = abs + 1;
                    if row == BATCH_SIZE {
                        // Safe invariant: `is_nl` was unquoted so quote parity at `abs + 1` is 0.
                        *cursor = abs + 1;
                        return Ok((row, batch_start, abs + 1));
                    }
                }
            }
            if m.quote != 0 && prev_bit < 64 {
                field_q_count += (m.quote & !((1u64 << prev_bit) - 1)).count_ones();
            }
            blk_base += 64;
        }

        if prev_in_quote != 0 && reject_errors {
            return Err(CsvError::UnclosedQuote {
                offset: field_start,
            });
        }
        if field_start < end || col > 0 {
            let field_end = if end > field_start && src[end - 1] == b'\r' && prev_in_quote == 0 {
                end - 1
            } else {
                end
            };
            let span = make_quoted_span(
                src,
                field_start,
                field_end,
                field_q_count,
                quote,
                reject_errors,
            )?;
            if col < schema_ncols {
                let slot = self.schema_to_slot[col];
                if slot != u32::MAX {
                    spans[row * num_needed + slot as usize] = span;
                }
            }
            self.finish_row_spans(row, col + 1, row_start, end, spans, reject_errors)?;
            row += 1;
        }
        *cursor = end;
        Ok((row, batch_start, end))
    }

    #[inline(always)]
    fn finish_row_spans(
        &self,
        row: usize,
        col: usize,
        row_start: usize,
        row_end: usize,
        spans: &mut [FieldSpan],
        reject_errors: bool,
    ) -> Result<(), CsvError> {
        let expected = self.schema.columns.len();
        if col == expected {
            return Ok(());
        }
        if reject_errors {
            return Err(CsvError::ColumnCountMismatch {
                offset: row_start,
                expected,
                found: col,
            });
        }
        if col < expected && self.num_needed > 0 {
            let base = row * self.num_needed;
            for &slot in &self.schema_to_slot[col..expected] {
                if slot != u32::MAX {
                    spans[base + slot as usize] = FieldSpan {
                        start: row_end,
                        len: 0,
                        flags: SPAN_MISSING,
                    };
                }
            }
        }
        Ok(())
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
                let ColumnData::FlatBool(dst) = &mut col_vec.data else {
                    unreachable!("Bool column must use FlatBool");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    &mut col_vec.validity,
                    0u8,
                    LogicalType::Bool,
                    |b| parse_bool(b).map(u8::from),
                )?;
            }
            LogicalType::Int32 => {
                let ColumnData::FlatI32(dst) = &mut col_vec.data else {
                    unreachable!("Int32 column must use FlatI32");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    &mut col_vec.validity,
                    0i32,
                    LogicalType::Int32,
                    |b| parse_i64_fast(b).and_then(|n| i32::try_from(n).ok()),
                )?;
            }
            LogicalType::Int64 => {
                let ColumnData::FlatI64(dst) = &mut col_vec.data else {
                    unreachable!("Int64 column must use FlatI64");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    &mut col_vec.validity,
                    0i64,
                    LogicalType::Int64,
                    parse_i64_fast,
                )?;
            }
            LogicalType::Float64 => {
                let ColumnData::FlatF64(dst) = &mut col_vec.data else {
                    unreachable!("Float64 column must use FlatF64");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    &mut col_vec.validity,
                    0.0f64,
                    LogicalType::Float64,
                    parse_f64_fast,
                )?;
            }
            LogicalType::Date32 => {
                let ColumnData::FlatI32(dst) = &mut col_vec.data else {
                    unreachable!("Date32 column must use FlatI32");
                };
                self.parse_prim(
                    src,
                    ctx,
                    state,
                    dst,
                    &mut col_vec.validity,
                    0i32,
                    LogicalType::Date32,
                    parse_date32_ymd,
                )?;
            }
            LogicalType::Utf8 | LogicalType::Binary => {
                let check_utf8 = matches!(logical_type, LogicalType::Utf8);
                let owned_buf_idx = out.buffers.len() as u32;
                state.col_unescape.clear();
                let mut extra_borrowed: Vec<(usize, &'out [u8])> = Vec::new();
                {
                    let ColumnData::StringView(dst) = &mut col_vec.data else {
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
                            mark_null(&mut col_vec.validity, out_i);
                            continue;
                        }
                        if span.len == 0 {
                            dst.push(StringView::EMPTY);
                            mark_valid(&mut col_vec.validity);
                            continue;
                        }
                        let raw = &src[span.start..span.start + span.len as usize];
                        if (span.flags & SPAN_HAS_DOUBLED_QUOTE) != 0 {
                            unescape_doubled_quote(raw, quote, &mut state.unescape_tmp);
                            if check_utf8 && core::str::from_utf8(&state.unescape_tmp).is_err() {
                                if reject_errors {
                                    return Err(CsvError::InvalidUtf8 { offset: span.start });
                                }
                                dst.push(StringView::EMPTY);
                                mark_null(&mut col_vec.validity, out_i);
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
                            if check_utf8 && core::str::from_utf8(raw).is_err() {
                                if reject_errors {
                                    return Err(CsvError::InvalidUtf8 { offset: span.start });
                                }
                                dst.push(StringView::EMPTY);
                                mark_null(&mut col_vec.validity, out_i);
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
                        mark_valid(&mut col_vec.validity);
                    }
                }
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

/// Parallel morsel-driven CSV/TSV scan source (`Send + Sync`) borrowing an in-memory slice.
pub struct CsvSource<'src> {
    src: &'src [u8],
    plan: CsvScanPlan,
    chunks: Vec<ChunkRange>,
    next_chunk: AtomicUsize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CsvSource<'static>>();
};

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

#[inline]
fn range_has_quotes(
    start: usize,
    end: usize,
    data_start: usize,
    eff_chunk: usize,
    q_counts: &[u64],
) -> bool {
    if start >= end || q_counts.is_empty() {
        return false;
    }
    let r_lo = (start - data_start) / eff_chunk;
    let r_hi = ((end - 1 - data_start) / eff_chunk).min(q_counts.len() - 1);
    q_counts[r_lo..=r_hi].iter().any(|&c| c > 0)
}

#[inline]
fn find_unquoted_nl_in_slice(
    buf: &[u8],
    delim: u8,
    quote: u8,
    tier: ClampedTier,
    prev_in_quote: &mut u64,
    saw_quote: &mut bool,
) -> Option<usize> {
    let mut blk = 0usize;
    while blk < buf.len() {
        let mut m = scan_csv_block_clamped(buf, blk, delim, quote, tier);
        let rem = buf.len() - blk;
        if rem < 64 {
            let valid = (1u64 << rem) - 1;
            m.quote &= valid;
            m.nl &= valid;
        }
        let in_q = if m.quote != 0 {
            *saw_quote = true;
            let iq = prefix_xor_u64(m.quote) ^ *prev_in_quote;
            *prev_in_quote = ((iq as i64) >> 63) as u64;
            iq
        } else {
            *prev_in_quote
        };
        let unquoted_nl = m.nl & !in_q;
        if unquoted_nl != 0 {
            return Some(blk + unquoted_nl.trailing_zeros() as usize + 1);
        }
        blk += 64;
    }
    None
}

fn find_next_unquoted_nl_end(
    src: &[u8],
    start: usize,
    delim: u8,
    quote: u8,
    init_in_quote: bool,
    tier: ClampedTier,
) -> usize {
    let mut prev_in_quote = if init_in_quote { !0u64 } else { 0u64 };
    let mut saw_quote = false;
    find_unquoted_nl_in_slice(
        &src[start..],
        delim,
        quote,
        tier,
        &mut prev_in_quote,
        &mut saw_quote,
    )
    .map_or(src.len(), |rel| start + rel)
}

#[allow(clippy::too_many_arguments)]
fn find_next_unquoted_nl_end_read_at(
    reader: &dyn ReadAt,
    file_len: usize,
    start: usize,
    delim: u8,
    quote: u8,
    init_in_quote: bool,
    tier: ClampedTier,
    scratch: &mut [u8; LOOKAHEAD_STRIP_BYTES],
    cancel: &dyn CancelToken,
) -> Result<usize, CsvError> {
    let mut prev_in_quote = if init_in_quote { !0u64 } else { 0u64 };
    let mut saw_quote = false;
    let mut pos = start;
    while pos < file_len {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }
        let to_read = (file_len - pos).min(scratch.len());
        let buf = &mut scratch[..to_read];
        reader.read_exact_at(pos as u64, buf)?;
        if let Some(rel) =
            find_unquoted_nl_in_slice(buf, delim, quote, tier, &mut prev_in_quote, &mut saw_quote)
        {
            return Ok(pos + rel);
        }
        pos += to_read;
    }
    Ok(file_len)
}

struct StreamBudgetGuard<'a> {
    budget: Option<&'a Arc<dyn BudgetAccount>>,
    reserved: usize,
}

impl Drop for StreamBudgetGuard<'_> {
    fn drop(&mut self) {
        if self.reserved > 0
            && let Some(acct) = self.budget
        {
            acct.release(self.reserved);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extend_window_to_unquoted_nl_read_at(
    reader: &dyn ReadAt,
    file_end: usize,
    start_pos: usize,
    delim: u8,
    quote: u8,
    init_in_quote: bool,
    tier: ClampedTier,
    budget: Option<&Arc<dyn BudgetAccount>>,
    dst: &mut Vec<u8>,
    cancel: &dyn CancelToken,
) -> Result<bool, CsvError> {
    let mut scratch = [0u8; LOOKAHEAD_STRIP_BYTES];
    let mut prev_in_quote = if init_in_quote { !0u64 } else { 0u64 };
    let mut saw_quote = false;
    let mut pos = start_pos;
    let mut guard = StreamBudgetGuard {
        budget,
        reserved: 0,
    };
    while pos < file_end {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }
        let to_read = (file_end - pos).min(scratch.len());
        let buf = &mut scratch[..to_read];
        reader.read_exact_at(pos as u64, buf)?;
        let (chunk, done) = match find_unquoted_nl_in_slice(
            buf,
            delim,
            quote,
            tier,
            &mut prev_in_quote,
            &mut saw_quote,
        ) {
            Some(rel_end) => (&buf[..rel_end], true),
            None => (&buf[..], false),
        };
        let next_len = dst.len().saturating_add(chunk.len());
        if next_len > MAX_STREAM_RECORD_BYTES {
            return Err(CsvError::OutOfMemory);
        }
        if let Some(acct) = guard.budget {
            if !acct.try_reserve(chunk.len()) {
                return Err(CsvError::OutOfMemory);
            }
            guard.reserved += chunk.len();
        }
        dst.try_reserve(chunk.len())
            .map_err(|_| CsvError::OutOfMemory)?;
        dst.extend_from_slice(chunk);
        if done {
            return Ok(saw_quote);
        }
        pos += to_read;
    }
    Ok(saw_quote)
}

#[allow(clippy::too_many_arguments)]
fn plan_slice_chunks(
    src: &[u8],
    data_start: usize,
    opts: &CsvOptions,
    delim: u8,
    quote: u8,
    tier: ClampedTier,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<ChunkRange>, CsvError> {
    let data_len = src.len() - data_start;
    if data_len == 0 {
        return Ok(Vec::new());
    }
    let req_chunk = opts.chunk_size.max(64);
    let use_single_morsel = if req_chunk >= PAR_CSV_MIN_BYTES {
        data_len < PAR_CSV_MIN_BYTES || exec.parallelism() <= 1
    } else {
        data_len <= req_chunk
    };

    if use_single_morsel {
        let has_quotes = scan_csv_quote_parity_clamped(&src[data_start..], quote, tier) > 0;
        return Ok(vec![ChunkRange {
            start: data_start,
            end: src.len(),
            has_quotes,
        }]);
    }

    let eff_chunk = if req_chunk == DEFAULT_CHUNK_SIZE && data_len <= req_chunk {
        data_len
            .div_ceil(exec.parallelism().max(1))
            .max(64 * 1024)
            .next_multiple_of(64)
    } else {
        req_chunk
    };
    let num_raw = data_len.div_ceil(eff_chunk);
    let mut q_counts = vec![0u64; num_raw];
    let disj = DisjointBuf::from_slice(&mut q_counts);
    let cancelled = parallel_chunks(exec, cancel, num_raw, 1, |c| {
        let cs = data_start.saturating_add(c.saturating_mul(eff_chunk));
        let ce = cs.saturating_add(eff_chunk).min(src.len());
        let cnt = scan_csv_quote_parity_clamped(&src[cs..ce], quote, tier);
        // SAFETY: Every chunk index `c` in `0..num_raw` is exclusively owned by one call.
        unsafe {
            *disj.get_mut(c) = cnt;
        }
    });
    if cancelled {
        return Err(CsvError::Cancelled);
    }

    let mut in_quote_at = Vec::with_capacity(num_raw);
    let mut parity = false;
    for &cnt in &q_counts {
        in_quote_at.push(parity);
        parity ^= (cnt & 1) != 0;
    }

    let mut snapped = Vec::with_capacity(num_raw);
    let mut prev_start = data_start;
    for (c, &in_quote) in in_quote_at.iter().enumerate().skip(1) {
        let raw_start = data_start.saturating_add(c.saturating_mul(eff_chunk));
        if raw_start < prev_start {
            continue;
        }
        let next_bound = find_next_unquoted_nl_end(src, raw_start, delim, quote, in_quote, tier);
        if next_bound > prev_start {
            let has_quotes =
                range_has_quotes(prev_start, next_bound, data_start, eff_chunk, &q_counts);
            snapped.push(ChunkRange {
                start: prev_start,
                end: next_bound,
                has_quotes,
            });
            prev_start = next_bound;
        }
    }
    if prev_start < src.len() {
        let has_quotes = range_has_quotes(prev_start, src.len(), data_start, eff_chunk, &q_counts);
        snapped.push(ChunkRange {
            start: prev_start,
            end: src.len(),
            has_quotes,
        });
    }
    Ok(snapped)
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

impl<'src> CsvSource<'src> {
    /// Constructs a parallel morsel CSV source over `src` with the given `schema`, `opts`,
    /// optional column `projection`, and pushed `predicates` (indexed by projected column).
    ///
    /// Small inputs (`< 256 KiB` with default chunk size) use a single-morsel fast path with zero
    /// parallel pre-scan overhead. Larger inputs run a parallel SIMD quote-parity pass on `exec`
    /// and snap every chunk boundary to an unquoted `\n`.
    pub fn new(
        src: &'src [u8],
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Self, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }

        let plan = CsvScanPlan::new(schema, opts, projection, predicates)?;
        let data_start = plan.schema.data_start.min(src.len());
        let chunks = plan_slice_chunks(
            src,
            data_start,
            &plan.opts,
            plan.schema.delimiter,
            plan.schema.quote,
            plan.tier,
            exec,
            cancel,
        )?;

        Ok(Self {
            src,
            plan,
            chunks,
            next_chunk: AtomicUsize::new(0),
        })
    }

    /// Returns the resolved [`CsvSchema`].
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &CsvSchema {
        &self.plan.schema
    }

    /// Returns the logical types of the projected output columns.
    #[inline]
    #[must_use]
    pub fn projected_types(&self) -> &[LogicalType] {
        &self.plan.proj_types
    }

    /// Returns the total number of parallel chunks (morsels) planned for this source.
    #[inline]
    #[must_use]
    pub fn num_morsels(&self) -> usize {
        self.chunks.len()
    }

    /// Allocates a reusable [`VectorBatch`] sized for `BATCH_SIZE` rows of this source's projected
    /// schema.
    #[must_use]
    pub fn new_batch(&self) -> VectorBatch<'src> {
        self.plan.new_batch()
    }

    /// Allocates a reusable per-worker scratchpad sized for `BATCH_SIZE * num_needed` field spans.
    #[must_use]
    pub fn new_worker_state(&self) -> CsvWorkerState {
        self.plan.new_worker_state()
    }

    /// Lock-free claims the next [`CsvMorsel`], returning `None` once all chunks are claimed.
    #[inline]
    pub fn claim_morsel(&self) -> Option<CsvMorsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        let range = self.chunks.get(idx)?;
        Some(CsvMorsel {
            chunk_idx: idx,
            cursor: range.start,
            end: range.end,
            has_quotes: range.has_quotes,
            morsel_seq: (idx as u64) << 32,
            sub_batch: 0,
        })
    }

    /// Fills `out` with up to `BATCH_SIZE` (2,048) dense rows from `morsel`, reusing `out`'s
    /// existing column capacities and `state`'s scratch buffers.
    ///
    /// Returns `Ok(true)` when `out` contains `> 0` rows, `Ok(false)` when `morsel` is exhausted,
    /// or `Err(CsvError)` on strict RFC 4180 / type errors.
    pub fn next_batch(
        &self,
        morsel: &mut CsvMorsel,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'src>,
    ) -> Result<bool, CsvError> {
        self.plan.decode_next_batch(
            self.src,
            Some(self.src),
            None,
            &mut morsel.cursor,
            morsel.end,
            morsel.has_quotes,
            morsel.morsel_seq,
            &mut morsel.sub_batch,
            state,
            out,
        )
    }
}

/// One parallel work unit claimed lock-free from a [`CsvReadAtSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvReadAtMorsel {
    chunk_idx: usize,
    file_start: usize,
    file_end: usize,
    chunk_file_base: usize,
    local_cursor: usize,
    local_end: usize,
    has_quotes: bool,
    loaded: bool,
    morsel_seq: u64,
    sub_batch: u32,
}

impl CsvReadAtMorsel {
    /// Returns the zero-based chunk index in input order.
    #[inline]
    #[must_use]
    pub const fn chunk_idx(&self) -> usize {
        self.chunk_idx
    }
}

/// Reusable per-worker scratchpad for [`CsvReadAtSource::next_batch`].
///
/// Reuses the chunk read buffer across morsels so numeric and inline-string (`<= 12 B`) CSV scans
/// allocate zero [`TrackedBuf`]s per chunk.
#[derive(Debug)]
pub struct CsvReadAtWorkerState {
    inner: CsvWorkerState,
    chunk_buf: Vec<u8>,
}

enum ReadAtMode {
    /// In-memory `ReadAt::as_slice()` fast path (zero `chunk_buf` reads).
    Slice(Vec<ChunkRange>),
    /// Small non-slice file (`< 256 KiB` with default chunk size) loaded once into `buf`.
    SmallOwned {
        buf: Vec<u8>,
        data_start: usize,
        has_quotes: bool,
    },
    /// Single-threaded large non-slice file streamed in 1 pass with `O(eff_chunk)` RAM.
    StreamingSingle { start: usize, end: usize },
    /// Multi-chunk parallel bounded-RAM path with pre-snapped `[start..end]` ranges.
    Chunks(Vec<ChunkRange>),
}

/// Bounded-RAM streaming parallel CSV/TSV scan source backed by [`ReadAt`] (`Send + Sync`).
///
/// Emits `'static` [`OwnedBatch`]es while keeping peak memory `O(threads * chunk_size)` rather
/// than buffering the entire file.
pub struct CsvReadAtSource {
    reader: Arc<dyn ReadAt>,
    plan: CsvScanPlan,
    budget: Option<Arc<dyn BudgetAccount>>,
    eff_chunk: usize,
    mode: ReadAtMode,
    next_chunk: AtomicUsize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CsvReadAtSource>();
    assert_send_sync::<CsvReadAtMorsel>();
    assert_send_sync::<CsvReadAtWorkerState>();
};

impl core::fmt::Debug for CsvReadAtSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CsvReadAtSource")
            .field("schema", &self.plan.schema)
            .field("eff_chunk", &self.eff_chunk)
            .field("num_morsels", &self.num_morsels())
            .field("has_budget", &self.budget.is_some())
            .finish()
    }
}

impl CsvReadAtSource {
    /// Constructs a bounded-RAM streaming CSV source over `reader` with the given `schema`,
    /// `opts`, optional `projection`, and pushed `predicates`.
    pub fn new(
        reader: Arc<dyn ReadAt>,
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Self, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }

        let plan = CsvScanPlan::new(schema, opts, projection, predicates)?;
        let file_len =
            usize::try_from(reader.len()).map_err(|_| CsvError::Io(IoError::InvalidInput))?;
        let data_start = plan.schema.data_start.min(file_len);
        let data_len = file_len - data_start;
        let req_chunk = plan.opts.chunk_size.max(64);
        let (delim, quote, tier) = (plan.schema.delimiter, plan.schema.quote, plan.tier);

        let mut eff_chunk = req_chunk;
        let mode = if data_len == 0 {
            ReadAtMode::Chunks(Vec::new())
        } else if let Some(slice) = reader.as_slice() {
            let chunks = plan_slice_chunks(
                slice, data_start, &plan.opts, delim, quote, tier, exec, cancel,
            )?;
            ReadAtMode::Slice(chunks)
        } else {
            let is_small = if req_chunk >= PAR_CSV_MIN_BYTES {
                data_len < PAR_CSV_MIN_BYTES
            } else {
                data_len <= req_chunk
            };
            if is_small {
                let mut buf = vec![0u8; data_len];
                reader.read_exact_at(data_start as u64, &mut buf)?;
                let has_quotes = scan_csv_quote_parity_clamped(&buf, quote, tier) > 0;
                ReadAtMode::SmallOwned {
                    buf,
                    data_start,
                    has_quotes,
                }
            } else if req_chunk >= PAR_CSV_MIN_BYTES && exec.parallelism() <= 1 {
                ReadAtMode::StreamingSingle {
                    start: data_start,
                    end: file_len,
                }
            } else {
                eff_chunk = if req_chunk == DEFAULT_CHUNK_SIZE && data_len <= req_chunk {
                    data_len
                        .div_ceil(exec.parallelism().max(1))
                        .max(64 * 1024)
                        .next_multiple_of(64)
                } else {
                    req_chunk
                };
                let num_raw = data_len.div_ceil(eff_chunk);
                let mut q_counts = vec![0u64; num_raw];
                let disj = DisjointBuf::from_slice(&mut q_counts);
                let next_raw = AtomicUsize::new(0);
                let failed = AtomicBool::new(false);
                let first_err: SyncLock<Option<(usize, CsvError)>> = SyncLock::new(None);
                let workers = exec.parallelism().min(num_raw).max(1);

                let scan_worker = || {
                    let mut buf = vec![0u8; eff_chunk.min(data_len)];
                    loop {
                        if failed.load(Ordering::Relaxed) || cancel.is_cancelled() {
                            break;
                        }
                        let c = next_raw.fetch_add(1, Ordering::Relaxed);
                        if c >= num_raw {
                            break;
                        }
                        let cs = data_start.saturating_add(c.saturating_mul(eff_chunk));
                        let ce = cs.saturating_add(eff_chunk).min(file_len);
                        let chunk_slice = &mut buf[..ce - cs];
                        if let Err(io_err) = reader.read_exact_at(cs as u64, chunk_slice) {
                            failed.store(true, Ordering::Relaxed);
                            let err = CsvError::from(io_err);
                            first_err.with(|slot| match slot {
                                Some((prev_c, _)) if *prev_c <= c => {}
                                _ => *slot = Some((c, err)),
                            });
                            break;
                        }
                        let cnt = scan_csv_quote_parity_clamped(chunk_slice, quote, tier);
                        // SAFETY: Every `c` in `0..num_raw` is claimed at most once.
                        unsafe {
                            *disj.get_mut(c) = cnt;
                        }
                    }
                };

                if workers <= 1 {
                    scan_worker();
                } else {
                    exec.run_parallel(workers, &|_wid, _active| {
                        scan_worker();
                    });
                }

                if let Some((_, err)) = first_err.into_inner() {
                    return Err(err);
                }
                if cancel.is_cancelled() {
                    return Err(CsvError::Cancelled);
                }

                let mut in_quote_at = Vec::with_capacity(num_raw);
                let mut parity = false;
                for &cnt in &q_counts {
                    in_quote_at.push(parity);
                    parity ^= (cnt & 1) != 0;
                }

                let mut scratch = [0u8; LOOKAHEAD_STRIP_BYTES];
                let mut snapped = Vec::with_capacity(num_raw);
                let mut prev_start = data_start;
                for (c, &in_quote) in in_quote_at.iter().enumerate().skip(1) {
                    if cancel.is_cancelled() {
                        return Err(CsvError::Cancelled);
                    }
                    let raw_start = data_start.saturating_add(c.saturating_mul(eff_chunk));
                    if raw_start < prev_start {
                        continue;
                    }
                    let next_bound = find_next_unquoted_nl_end_read_at(
                        reader.as_ref(),
                        file_len,
                        raw_start,
                        delim,
                        quote,
                        in_quote,
                        tier,
                        &mut scratch,
                        cancel,
                    )?;
                    if next_bound > prev_start {
                        let has_quotes = range_has_quotes(
                            prev_start, next_bound, data_start, eff_chunk, &q_counts,
                        );
                        snapped.push(ChunkRange {
                            start: prev_start,
                            end: next_bound,
                            has_quotes,
                        });
                        prev_start = next_bound;
                    }
                }
                if prev_start < file_len {
                    let has_quotes =
                        range_has_quotes(prev_start, file_len, data_start, eff_chunk, &q_counts);
                    snapped.push(ChunkRange {
                        start: prev_start,
                        end: file_len,
                        has_quotes,
                    });
                }
                ReadAtMode::Chunks(snapped)
            }
        };

        Ok(Self {
            reader,
            plan,
            budget: None,
            eff_chunk,
            mode,
            next_chunk: AtomicUsize::new(0),
        })
    }

    /// Attaches a [`BudgetAccount`] used to track owned [`TrackedBuf`] allocations created for
    /// out-of-line (`> 12 B`) string values.
    #[inline]
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Returns the resolved [`CsvSchema`].
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &CsvSchema {
        &self.plan.schema
    }

    /// Returns the logical types of the projected output columns.
    #[inline]
    #[must_use]
    pub fn projected_types(&self) -> &[LogicalType] {
        &self.plan.proj_types
    }

    /// Returns the total number of parallel chunks (morsels) planned for this source.
    #[inline]
    #[must_use]
    pub fn num_morsels(&self) -> usize {
        match &self.mode {
            ReadAtMode::Slice(c) | ReadAtMode::Chunks(c) => c.len(),
            ReadAtMode::SmallOwned { .. } | ReadAtMode::StreamingSingle { .. } => 1,
        }
    }

    /// Allocates a reusable `'static` [`OwnedBatch`] sized for `BATCH_SIZE` rows of this source's
    /// projected schema.
    #[must_use]
    pub fn new_batch(&self) -> OwnedBatch {
        self.plan.new_batch()
    }

    /// Allocates a reusable per-worker scratchpad (including the reusable chunk read buffer).
    #[must_use]
    pub fn new_worker_state(&self) -> CsvReadAtWorkerState {
        CsvReadAtWorkerState {
            inner: self.plan.new_worker_state(),
            chunk_buf: Vec::new(),
        }
    }

    /// Lock-free claims the next [`CsvReadAtMorsel`], returning `None` once all chunks are claimed.
    #[inline]
    pub fn claim_morsel(&self) -> Option<CsvReadAtMorsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        match &self.mode {
            ReadAtMode::Slice(chunks) => {
                let range = chunks.get(idx)?;
                Some(CsvReadAtMorsel {
                    chunk_idx: idx,
                    file_start: range.start,
                    file_end: range.end,
                    chunk_file_base: 0,
                    local_cursor: range.start,
                    local_end: range.end,
                    has_quotes: range.has_quotes,
                    loaded: true,
                    morsel_seq: (idx as u64) << 32,
                    sub_batch: 0,
                })
            }
            ReadAtMode::SmallOwned {
                buf,
                data_start,
                has_quotes,
            } => {
                if idx > 0 {
                    return None;
                }
                Some(CsvReadAtMorsel {
                    chunk_idx: 0,
                    file_start: *data_start,
                    file_end: data_start + buf.len(),
                    chunk_file_base: *data_start,
                    local_cursor: 0,
                    local_end: buf.len(),
                    has_quotes: *has_quotes,
                    loaded: true,
                    morsel_seq: 0,
                    sub_batch: 0,
                })
            }
            ReadAtMode::StreamingSingle { start, end } => {
                if idx > 0 {
                    return None;
                }
                Some(CsvReadAtMorsel {
                    chunk_idx: 0,
                    file_start: *start,
                    file_end: *end,
                    chunk_file_base: *start,
                    local_cursor: 0,
                    local_end: 0,
                    has_quotes: false,
                    loaded: false,
                    morsel_seq: 0,
                    sub_batch: 0,
                })
            }
            ReadAtMode::Chunks(chunks) => {
                let range = chunks.get(idx)?;
                Some(CsvReadAtMorsel {
                    chunk_idx: idx,
                    file_start: range.start,
                    file_end: range.end,
                    chunk_file_base: range.start,
                    local_cursor: 0,
                    local_end: 0,
                    has_quotes: range.has_quotes,
                    loaded: false,
                    morsel_seq: (idx as u64) << 32,
                    sub_batch: 0,
                })
            }
        }
    }

    /// Fills `out` with up to `BATCH_SIZE` (2,048) dense owned rows from `morsel`, reusing `out`'s
    /// existing column capacities and `state`'s chunk/scratch buffers, while honoring `cancel`.
    pub fn next_batch(
        &self,
        morsel: &mut CsvReadAtMorsel,
        state: &mut CsvReadAtWorkerState,
        out: &mut OwnedBatch,
        cancel: &dyn CancelToken,
    ) -> Result<bool, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }
        match &self.mode {
            ReadAtMode::Slice(_) => {
                let slice = self
                    .reader
                    .as_slice()
                    .expect("Slice mode requires ReadAt::as_slice()");
                self.plan.decode_next_batch(
                    slice,
                    None,
                    self.budget.as_ref(),
                    &mut morsel.local_cursor,
                    morsel.local_end,
                    morsel.has_quotes,
                    morsel.morsel_seq,
                    &mut morsel.sub_batch,
                    &mut state.inner,
                    out,
                )
            }
            ReadAtMode::SmallOwned {
                buf, data_start, ..
            } => self
                .plan
                .decode_next_batch(
                    buf,
                    None,
                    self.budget.as_ref(),
                    &mut morsel.local_cursor,
                    morsel.local_end,
                    morsel.has_quotes,
                    morsel.morsel_seq,
                    &mut morsel.sub_batch,
                    &mut state.inner,
                    out,
                )
                .map_err(|e| e.add_offset(*data_start)),
            ReadAtMode::Chunks(_) => {
                if !morsel.loaded {
                    let chunk_len = morsel.file_end - morsel.file_start;
                    let cap_limit = self.eff_chunk.saturating_mul(4);
                    if state.chunk_buf.capacity() > cap_limit
                        && chunk_len <= self.eff_chunk.saturating_mul(2)
                    {
                        state.chunk_buf = Vec::new();
                    }
                    state.chunk_buf.resize(chunk_len, 0);
                    self.reader
                        .read_exact_at(morsel.file_start as u64, &mut state.chunk_buf)?;
                    morsel.chunk_file_base = morsel.file_start;
                    morsel.local_cursor = 0;
                    morsel.local_end = chunk_len;
                    morsel.loaded = true;
                }
                self.plan
                    .decode_next_batch(
                        &state.chunk_buf[..morsel.local_end],
                        None,
                        self.budget.as_ref(),
                        &mut morsel.local_cursor,
                        morsel.local_end,
                        morsel.has_quotes,
                        morsel.morsel_seq,
                        &mut morsel.sub_batch,
                        &mut state.inner,
                        out,
                    )
                    .map_err(|e| e.add_offset(morsel.chunk_file_base))
            }
            ReadAtMode::StreamingSingle { .. } => loop {
                if cancel.is_cancelled() {
                    return Err(CsvError::Cancelled);
                }
                if morsel.loaded && morsel.local_cursor < morsel.local_end {
                    let got = self
                        .plan
                        .decode_next_batch(
                            &state.chunk_buf[..morsel.local_end],
                            None,
                            self.budget.as_ref(),
                            &mut morsel.local_cursor,
                            morsel.local_end,
                            morsel.has_quotes,
                            morsel.morsel_seq,
                            &mut morsel.sub_batch,
                            &mut state.inner,
                            out,
                        )
                        .map_err(|e| e.add_offset(morsel.chunk_file_base))?;
                    if got {
                        return Ok(true);
                    }
                }
                if morsel.file_start >= morsel.file_end {
                    out.clear_for_reuse();
                    return Ok(false);
                }
                if cancel.is_cancelled() {
                    return Err(CsvError::Cancelled);
                }
                let win_start = morsel.file_start;
                let rem = morsel.file_end - win_start;
                let base_len = rem.min(self.eff_chunk);
                let cap_limit = self.eff_chunk.saturating_mul(4);
                if state.chunk_buf.capacity() > cap_limit && base_len <= self.eff_chunk {
                    state.chunk_buf = Vec::new();
                }
                state.chunk_buf.resize(base_len, 0);
                self.reader
                    .read_exact_at(win_start as u64, &mut state.chunk_buf)?;
                let q_cnt = scan_csv_quote_parity_clamped(
                    &state.chunk_buf,
                    self.plan.schema.quote,
                    self.plan.tier,
                );
                let mut has_quotes = q_cnt > 0;
                let ends_clean_nl =
                    (q_cnt & 1) == 0 && state.chunk_buf.last().copied() == Some(b'\n');
                if win_start + base_len < morsel.file_end && !ends_clean_nl {
                    let tail_has_q = extend_window_to_unquoted_nl_read_at(
                        self.reader.as_ref(),
                        morsel.file_end,
                        win_start + base_len,
                        self.plan.schema.delimiter,
                        self.plan.schema.quote,
                        (q_cnt & 1) != 0,
                        self.plan.tier,
                        self.budget.as_ref(),
                        &mut state.chunk_buf,
                        cancel,
                    )?;
                    has_quotes |= tail_has_q;
                }
                let win_len = state.chunk_buf.len();
                morsel.chunk_file_base = win_start;
                morsel.file_start = win_start + win_len;
                morsel.local_cursor = 0;
                morsel.local_end = win_len;
                morsel.has_quotes = has_quotes;
                morsel.loaded = true;
            },
        }
    }
}

#[derive(Clone, Copy)]
struct ColParseCtx {
    proj_idx: usize,
    use_sel: bool,
    out_rows: usize,
    batch_start: usize,
    batch_window_ok: bool,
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

#[inline(always)]
fn make_quoted_span(
    src: &[u8],
    field_start: usize,
    field_end: usize,
    q_in_field: u32,
    quote: u8,
    reject_errors: bool,
) -> Result<FieldSpan, CsvError> {
    let raw_len = field_end - field_start;
    if q_in_field == 0 {
        if raw_len > i32::MAX as usize {
            return Err(CsvError::ScalarTooLarge {
                offset: field_start,
            });
        }
        return Ok(FieldSpan {
            start: field_start,
            len: raw_len as u32,
            flags: 0,
        });
    }

    if raw_len >= 2 && src[field_start] == quote && src[field_end - 1] == quote {
        let (inner_start, inner_len) = (field_start + 1, raw_len - 2);
        if inner_len > i32::MAX as usize {
            return Err(CsvError::ScalarTooLarge {
                offset: inner_start,
            });
        }
        if q_in_field == 2 {
            return Ok(FieldSpan {
                start: inner_start,
                len: inner_len as u32,
                flags: SPAN_QUOTED,
            });
        }
        let inner = &src[inner_start..field_end - 1];
        let mut k = 0usize;
        while k < inner.len() {
            if inner[k] == quote {
                if k + 1 < inner.len() && inner[k + 1] == quote {
                    k += 2;
                    continue;
                }
                if reject_errors {
                    return Err(CsvError::MalformedQuote {
                        offset: inner_start + k,
                    });
                }
                break;
            }
            k += 1;
        }
        return Ok(FieldSpan {
            start: inner_start,
            len: inner_len as u32,
            flags: SPAN_QUOTED | SPAN_HAS_DOUBLED_QUOTE,
        });
    }

    if reject_errors {
        return Err(CsvError::MalformedQuote {
            offset: field_start,
        });
    }
    if raw_len > i32::MAX as usize {
        return Err(CsvError::ScalarTooLarge {
            offset: field_start,
        });
    }
    Ok(FieldSpan {
        start: field_start,
        len: raw_len as u32,
        flags: 0,
    })
}

/// Sniffs `src` and reads all matching rows into deterministically ordered [`VectorBatch`]es in
/// parallel on `exec`.
pub fn read_csv_batches<'src>(
    src: &'src [u8],
    opts: CsvOptions,
    projection: Option<&[usize]>,
    predicates: Vec<ScanPredicate>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(CsvSchema, Vec<VectorBatch<'src>>), CsvError> {
    let schema = sniff_csv(src, &opts)?;
    let batches = read_csv_batches_with_schema(
        src,
        schema.clone(),
        opts,
        projection,
        predicates,
        exec,
        cancel,
    )?;
    Ok((schema, batches))
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_csv_scan<M, S, B>(
    num_morsels: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    new_state: impl Fn() -> S + Sync,
    new_batch: impl Fn() -> B + Sync,
    claim: impl Fn() -> Option<(usize, M)> + Sync,
    next_batch: impl Fn(&mut M, &mut S, &mut B) -> Result<bool, CsvError> + Sync,
    batch_seq: impl Fn(&B) -> u64,
) -> Result<Vec<B>, CsvError>
where
    B: Send,
{
    if cancel.is_cancelled() {
        return Err(CsvError::Cancelled);
    }
    if num_morsels == 0 {
        return Ok(Vec::new());
    }

    let workers = exec.parallelism().min(num_morsels).max(1);
    let collected: SyncLock<Vec<B>> = SyncLock::new(Vec::new());
    let first_err: SyncLock<Option<(usize, CsvError)>> = SyncLock::new(None);

    exec.run_parallel(workers, &|_wid, _active| {
        let mut state = new_state();
        let mut local_batches = Vec::new();
        while let Some((chunk_idx, mut morsel)) = claim() {
            loop {
                if cancel.is_cancelled() {
                    first_err.with(|slot| {
                        if slot.is_none() {
                            *slot = Some((chunk_idx, CsvError::Cancelled));
                        }
                    });
                    return;
                }
                let mut batch = new_batch();
                match next_batch(&mut morsel, &mut state, &mut batch) {
                    Ok(true) => local_batches.push(batch),
                    Ok(false) => break,
                    Err(err) => {
                        first_err.with(|slot| match slot {
                            Some((prev_idx, _)) if *prev_idx <= chunk_idx => {}
                            _ => *slot = Some((chunk_idx, err)),
                        });
                        return;
                    }
                }
            }
        }
        if !local_batches.is_empty() {
            collected.with(|all| all.append(&mut local_batches));
        }
    });

    if let Some((_, err)) = first_err.into_inner() {
        return Err(err);
    }
    if cancel.is_cancelled() {
        return Err(CsvError::Cancelled);
    }

    let mut batches = collected.into_inner();
    batches.sort_unstable_by_key(batch_seq);
    Ok(batches)
}

/// Reads all matching rows of `src` using an explicit [`CsvSchema`] into deterministically ordered
/// [`VectorBatch`]es in parallel on `exec`.
pub fn read_csv_batches_with_schema<'src>(
    src: &'src [u8],
    schema: CsvSchema,
    opts: CsvOptions,
    projection: Option<&[usize]>,
    predicates: Vec<ScanPredicate>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<VectorBatch<'src>>, CsvError> {
    let source = CsvSource::new(src, schema, opts, projection, predicates, exec, cancel)?;
    run_parallel_csv_scan(
        source.num_morsels(),
        exec,
        cancel,
        || source.new_worker_state(),
        || source.new_batch(),
        || source.claim_morsel().map(|m| (m.chunk_idx, m)),
        |m, s, b| source.next_batch(m, s, b),
        |b| b.batch_seq,
    )
}

/// Sniffs `reader` (reading `<= 32 KiB`, or extending until row 0 closes) and reads all matching
/// rows into deterministically ordered `'static` [`OwnedBatch`]es in parallel on `exec` with
/// bounded `O(threads * chunk_size)` scan RAM.
pub fn read_csv_read_at_batches(
    reader: Arc<dyn ReadAt>,
    opts: CsvOptions,
    projection: Option<&[usize]>,
    predicates: Vec<ScanPredicate>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(CsvSchema, Vec<OwnedBatch>), CsvError> {
    let schema = sniff_csv_read_at(reader.as_ref(), &opts)?;
    let source = CsvReadAtSource::new(
        reader,
        schema.clone(),
        opts,
        projection,
        predicates,
        exec,
        cancel,
    )?;
    let batches = run_parallel_csv_scan(
        source.num_morsels(),
        exec,
        cancel,
        || source.new_worker_state(),
        || source.new_batch(),
        || source.claim_morsel().map(|m| (m.chunk_idx, m)),
        |m, s, b| source.next_batch(m, s, b, cancel),
        |b| b.batch_seq,
    )?;
    Ok((schema, batches))
}
