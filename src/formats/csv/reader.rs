//! Morsel-driven parallel SIMD CSV/TSV reader with projection and filter-before-parse pushdown.
//!
//! Architecture:
//! - [`CsvSource`] is `Send + Sync` and designed for a single outer `Executor::run_parallel` loop.
//!   It never spawns nested parallel work inside [`CsvSource::next_batch`].
//! - Small files (`< 256 KiB` with default chunk size) take a single-morsel zero-overhead path.
//! - Large files partition `[data_start..src.len()]` into 2–4 MiB chunks, run a parallel SIMD
//!   quote-count scan via `host::parallel::parallel_chunks`, resolve exact cross-chunk quote entry
//!   parity in `O(K)`, and snap every boundary to the first unquoted `\n` in strictly `O(N)` time.
//! - Quote-free chunks bypass `prefix_xor` and unescaping completely.
//! - When `predicates` are pushed, [`CsvSource::next_batch`] runs **filter-before-parse**:
//!   1. Scan up to `BATCH_SIZE` (2,048) rows' field spans with 64-byte SIMD blocks.
//!   2. Parse predicate columns stage-by-stage and evaluate [`eval_column_predicate`]; if no rows
//!      survive, skip parsing all non-predicate columns and advance immediately.
//!   3. Parse remaining projected columns only for surviving rows into dense `0..sel.len()` arrays.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::parallel::{DisjointBuf, parallel_chunks};
use crate::host::{CancelToken, Executor, SyncLock};
use crate::kern::csv::{prefix_xor_u64, scan_csv_block_with_tier, scan_csv_quote_parity_with_tier};
use crate::kern::{IsaTier, detect_tier};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, ColumnData, LogicalType, PredicateOp, ScalarValue, ScanPredicate,
    StringView, TrackedBuf, ValidityBitmap, VectorBatch, eval_column_predicate,
};

use super::parse_num::{parse_bool, parse_date32_ymd, parse_f64_fast, parse_i64_fast};
use super::sniffer::sniff_csv;
use super::{CsvError, CsvOptions, CsvSchema, DEFAULT_CHUNK_SIZE};

const PAR_CSV_MIN_BYTES: usize = 256 * 1024;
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

/// Parallel morsel-driven CSV/TSV scan source (`Send + Sync`).
pub struct CsvSource<'src> {
    src: &'src [u8],
    schema: CsvSchema,
    opts: CsvOptions,
    tier: IsaTier,
    chunks: Vec<ChunkRange>,
    next_chunk: AtomicUsize,
    proj_cols: Vec<usize>,
    proj_types: Vec<LogicalType>,
    schema_to_slot: Vec<u32>,
    proj_to_slot: Vec<usize>,
    num_needed: usize,
    pred_stages: Vec<(usize, Vec<PredicateOp>)>,
    non_pred_proj_cols: Vec<usize>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CsvSource<'static>>();
};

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

fn find_next_unquoted_nl_end(
    src: &[u8],
    start: usize,
    delim: u8,
    quote: u8,
    init_in_quote: bool,
    tier: IsaTier,
) -> usize {
    let mut prev_in_quote = if init_in_quote { !0u64 } else { 0u64 };
    let mut blk = start;
    while blk < src.len() {
        let m = scan_csv_block_with_tier(src, blk, delim, quote, tier);
        let in_q = if m.quote != 0 {
            let iq = prefix_xor_u64(m.quote) ^ prev_in_quote;
            prev_in_quote = ((iq as i64) >> 63) as u64;
            iq
        } else {
            prev_in_quote
        };
        let unquoted_nl = m.nl & !in_q;
        if unquoted_nl != 0 {
            return blk + unquoted_nl.trailing_zeros() as usize + 1;
        }
        blk += 64;
    }
    src.len()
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

        let tier = detect_tier();
        let data_start = schema.data_start.min(src.len());
        let data_len = src.len() - data_start;
        let (delim, quote) = (schema.delimiter, schema.quote);

        let chunks = if data_len == 0 {
            Vec::new()
        } else {
            let req_chunk = opts.chunk_size.max(64);
            let use_single_morsel = if req_chunk >= PAR_CSV_MIN_BYTES {
                data_len < PAR_CSV_MIN_BYTES || exec.parallelism() <= 1
            } else {
                data_len <= req_chunk
            };

            if use_single_morsel {
                let has_quotes =
                    scan_csv_quote_parity_with_tier(&src[data_start..], quote, tier) > 0;
                vec![ChunkRange {
                    start: data_start,
                    end: src.len(),
                    has_quotes,
                }]
            } else {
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
                    let cs = data_start + c * eff_chunk;
                    let ce = (cs + eff_chunk).min(src.len());
                    let cnt = scan_csv_quote_parity_with_tier(&src[cs..ce], quote, tier);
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
                    let raw_start = data_start + c * eff_chunk;
                    if raw_start < prev_start {
                        continue;
                    }
                    let next_bound =
                        find_next_unquoted_nl_end(src, raw_start, delim, quote, in_quote, tier);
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
                if prev_start < src.len() {
                    let has_quotes =
                        range_has_quotes(prev_start, src.len(), data_start, eff_chunk, &q_counts);
                    snapped.push(ChunkRange {
                        start: prev_start,
                        end: src.len(),
                        has_quotes,
                    });
                }
                snapped
            }
        };

        Ok(Self {
            src,
            schema,
            opts,
            tier,
            chunks,
            next_chunk: AtomicUsize::new(0),
            proj_cols,
            proj_types,
            schema_to_slot,
            proj_to_slot,
            num_needed,
            pred_stages,
            non_pred_proj_cols,
        })
    }

    /// Returns the resolved [`CsvSchema`].
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &CsvSchema {
        &self.schema
    }

    /// Returns the logical types of the projected output columns.
    #[inline]
    #[must_use]
    pub fn projected_types(&self) -> &[LogicalType] {
        &self.proj_types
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
        VectorBatch::new_with_schema(&self.proj_types, BATCH_SIZE)
    }

    /// Allocates a reusable per-worker scratchpad sized for `BATCH_SIZE * num_needed` field spans.
    #[must_use]
    pub fn new_worker_state(&self) -> CsvWorkerState {
        CsvWorkerState {
            spans: vec![FieldSpan::default(); BATCH_SIZE * self.num_needed],
            sel_a: Vec::with_capacity(BATCH_SIZE),
            sel_b: Vec::with_capacity(BATCH_SIZE),
            sub_sel_a: Vec::with_capacity(BATCH_SIZE),
            sub_sel_b: Vec::with_capacity(BATCH_SIZE),
            unescape_tmp: Vec::with_capacity(256),
            col_unescape: Vec::with_capacity(1024),
        }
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
        let required_spans = BATCH_SIZE * self.num_needed;
        if state.spans.len() < required_spans {
            state.spans.resize(required_spans, FieldSpan::default());
        }
        if out.columns.len() != self.proj_types.len() {
            *out = self.new_batch();
        }

        while morsel.cursor < morsel.end {
            out.clear_for_reuse();
            let (row_count, batch_start, batch_end) = if morsel.has_quotes {
                self.scan_batch_quoted(morsel, &mut state.spans)?
            } else {
                self.scan_batch_quote_free(morsel, &mut state.spans)?
            };
            if row_count == 0 {
                continue;
            }

            let batch_window_ok = batch_end - batch_start <= i32::MAX as usize;
            let has_str_cols = self
                .proj_types
                .iter()
                .any(|t| matches!(t, LogicalType::Utf8 | LogicalType::Binary));
            let mut used_borrowed = false;
            if has_str_cols {
                let slice = if batch_window_ok {
                    &self.src[batch_start..batch_end]
                } else {
                    &self.src[0..0]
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
                    self.parse_column_rows(ctx, state, out, &mut used_borrowed)?;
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
                self.parse_column_rows(ctx0, state, out, &mut used_borrowed)?;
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
                    self.parse_column_rows(ctx, state, out, &mut used_borrowed)?;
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
                    self.parse_column_rows(ctx, state, out, &mut used_borrowed)?;
                }
                sel_len
            };

            if has_str_cols && !used_borrowed && out.buffers.len() == 1 {
                out.buffers.clear();
            }
            out.raw_len = final_rows;
            out.sel = None;
            out.batch_seq = morsel.morsel_seq | u64::from(morsel.sub_batch);
            morsel.sub_batch = morsel.sub_batch.wrapping_add(1);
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
        morsel: &mut CsvMorsel,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        let (src, delim, quote, tier) = (
            self.src,
            self.schema.delimiter,
            self.schema.quote,
            self.tier,
        );
        let reject_errors = self.opts.reject_errors;
        let (batch_start, end) = (morsel.cursor, morsel.end);
        let (mut blk_base, mut field_start, mut row_start) =
            (batch_start, batch_start, batch_start);
        let (mut row, mut col) = (0usize, 0usize);

        while blk_base < end {
            let mut m = scan_csv_block_with_tier(src, blk_base, delim, quote, tier);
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
                        morsel.cursor = abs + 1;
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
        morsel.cursor = end;
        Ok((row, batch_start, end))
    }

    /// Quote-aware SIMD path using 64-byte `prefix_xor_u64` for RFC 4180 quoted fields, embedded
    /// newlines, and doubled quotes (`""`).
    fn scan_batch_quoted(
        &self,
        morsel: &mut CsvMorsel,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        let (src, delim, quote, tier) = (
            self.src,
            self.schema.delimiter,
            self.schema.quote,
            self.tier,
        );
        let (schema_ncols, num_needed, reject_errors) = (
            self.schema.columns.len(),
            self.num_needed,
            self.opts.reject_errors,
        );
        let (batch_start, end) = (morsel.cursor, morsel.end);
        let (mut blk_base, mut field_start, mut row_start) =
            (batch_start, batch_start, batch_start);
        let (mut prev_in_quote, mut field_q_count) = (0u64, 0u32);
        let (mut row, mut col) = (0usize, 0usize);

        while blk_base < end {
            let mut m = scan_csv_block_with_tier(src, blk_base, delim, quote, tier);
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
                        morsel.cursor = abs + 1;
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
        morsel.cursor = end;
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
            for c in col..expected {
                let slot = self.schema_to_slot[c];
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

    fn parse_column_rows(
        &self,
        ctx: ColParseCtx,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'src>,
        used_borrowed_buf: &mut bool,
    ) -> Result<(), CsvError> {
        let proj_idx = ctx.proj_idx;
        let slot = self.proj_to_slot[proj_idx];
        let schema_col = self.proj_cols[proj_idx];
        let (num_needed, reject_errors, quote, src) = (
            self.num_needed,
            self.opts.reject_errors,
            self.schema.quote,
            self.src,
        );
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
                let unescape_buf_idx = out.buffers.len() as u32;
                state.col_unescape.clear();
                let mut extra_borrowed: Vec<(usize, &'src [u8])> = Vec::new();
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
                                    unescape_buf_idx,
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
                            } else if ctx.batch_window_ok {
                                *used_borrowed_buf = true;
                                dst.push(StringView::new_outline(
                                    raw,
                                    0,
                                    (span.start - ctx.batch_start) as u32,
                                ));
                            } else {
                                dst.push(StringView::EMPTY);
                                extra_borrowed.push((out_i, raw));
                            }
                        }
                        mark_valid(&mut col_vec.validity);
                    }
                }
                if !state.col_unescape.is_empty() {
                    let owned = core::mem::take(&mut state.col_unescape);
                    let pushed = out.push_buffer(BufferBacking::from_tracked(Arc::new(
                        TrackedBuf::new(owned),
                    )));
                    debug_assert_eq!(pushed, unescape_buf_idx);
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
            let bytes = span_bytes(self.src, span, self.schema.quote, &mut state.unescape_tmp);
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
    if source.num_morsels() == 0 {
        return Ok(Vec::new());
    }

    let workers = exec.parallelism().min(source.num_morsels()).max(1);
    let collected: SyncLock<Vec<VectorBatch<'src>>> = SyncLock::new(Vec::new());
    let first_err: SyncLock<Option<(usize, CsvError)>> = SyncLock::new(None);

    exec.run_parallel(workers, &|_wid, _active| {
        let mut state = source.new_worker_state();
        let mut local_batches = Vec::new();
        while let Some(mut morsel) = source.claim_morsel() {
            if cancel.is_cancelled() {
                first_err.with(|slot| {
                    if slot.is_none() {
                        *slot = Some((morsel.chunk_idx, CsvError::Cancelled));
                    }
                });
                break;
            }
            let chunk_idx = morsel.chunk_idx;
            loop {
                let mut batch = source.new_batch();
                match source.next_batch(&mut morsel, &mut state, &mut batch) {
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

    let mut batches = collected.into_inner();
    batches.sort_unstable_by_key(|b| b.batch_seq);
    Ok(batches)
}
