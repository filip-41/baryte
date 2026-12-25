//! Columnar CSV scan plan, filter-before-parse batch decoding, and SIMD chunk-level UTF-8
//! validation.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::host::IoError;
use crate::kern::utf8::validate_utf8_with_tier;
use crate::kern::{ClampedTier, IsaTier};
use crate::model::columnar::parse_num::{
    parse_bool, parse_date32_ymd, parse_f64_fast, parse_i64_fast,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, CmpOp, ColumnData, ColumnPredicate, DynamicFilter,
    DynamicFilterSlot, LogicalType, PredicateOp, ScalarValue, ScanPredicate, SelectivityGate,
    StringView, TrackedBuf, ValidityBitmap, VectorBatch, eval_column_predicate,
};

use super::scan::{
    FieldSpan, SPAN_HAS_DOUBLED_QUOTE, SPAN_MISSING, SPAN_QUOTED, StreamBudgetGuard,
};
use super::{CsvError, CsvOptions, CsvSchema, MAX_CSV_COLUMNS, validate_csv_dialect};

#[inline(always)]
fn is_valid_utf8_cell(cell: &[u8], tier: IsaTier) -> bool {
    if cell.len() <= 16 {
        let mut or = 0u8;
        for &b in cell {
            or |= b;
        }
        return (or & 0x80) == 0 || core::str::from_utf8(cell).is_ok();
    }
    validate_utf8_with_tier(cell, tier)
}

/// Raw-field pre-filter evaluated on scanned CSV byte slices before full column decoding.
pub trait CsvRawPrefilter: Send + Sync {
    /// Zero-based projected column index whose raw field bytes should be inspected.
    fn projected_col(&self) -> usize;

    /// Returns `true` if a row with the given raw field slice (`None` for empty/missing) may match.
    fn matches_raw(&self, field: Option<&[u8]>) -> bool;
}

/// Chunk buffer backing inside [`super::CsvReadAtWorkerState`].
pub(super) enum WorkerChunkSlab {
    Owned {
        buf: Vec<u8>,
        slab_reserved: usize,
        tail_budget: StreamBudgetGuard,
    },
    Shared(Arc<TrackedBuf>),
}

impl WorkerChunkSlab {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned { buf, .. } => buf.as_slice(),
            Self::Shared(arc) => arc.as_slice(),
        }
    }

    #[inline]
    pub(super) fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }

    #[inline]
    pub(super) fn shared_arc(&self) -> Option<&Arc<TrackedBuf>> {
        match self {
            Self::Shared(arc) => Some(arc),
            Self::Owned { .. } => None,
        }
    }

    /// Promotes an `Owned` slab to `Shared(Arc<TrackedBuf>)`, transferring its exact reservation.
    pub(super) fn promote_to_shared(
        &mut self,
        budget: Option<&Arc<dyn BudgetAccount>>,
        reserve_base_len: bool,
    ) -> Result<bool, CsvError> {
        let Self::Owned {
            buf,
            slab_reserved,
            tail_budget,
        } = self
        else {
            return Ok(false);
        };
        let tail_res = tail_budget.take_reserved();
        let total_res = if reserve_base_len {
            let need = buf.len().saturating_sub(tail_res);
            if need > 0
                && let Some(acct) = budget
                && !acct.try_reserve(need)
            {
                tail_budget.restore_reserved(tail_res);
                return Err(CsvError::OutOfMemory);
            }
            if budget.is_some() {
                tail_res.saturating_add(need)
            } else {
                0
            }
        } else {
            slab_reserved.saturating_add(tail_res)
        };
        *slab_reserved = 0;
        let data = core::mem::take(buf);
        let tracked = match (total_res > 0, budget) {
            (true, Some(acct)) => {
                Arc::new(TrackedBuf::with_budget(data, total_res, Arc::clone(acct)))
            }
            _ => Arc::new(TrackedBuf::new(data)),
        };
        *self = Self::Shared(tracked);
        Ok(true)
    }
}

/// Chunk byte source passed into [`CsvScanPlan::decode_next_batch`].
pub(super) enum ChunkInput<'out, 'a> {
    Borrowed(&'out [u8]),
    Plain(&'a [u8]),
    Shared(&'a Arc<TrackedBuf>),
    Promotable {
        slab: &'a mut WorkerChunkSlab,
        reserve_base_len: bool,
        promoted: &'a mut bool,
    },
}

impl<'out> ChunkInput<'out, '_> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Plain(s) => s,
            Self::Shared(arc) => arc.as_slice(),
            Self::Promotable { slab, .. } => slab.as_slice(),
        }
    }

    #[inline]
    fn borrowed_slice(&self) -> Option<&'out [u8]> {
        match self {
            Self::Borrowed(s) => Some(s),
            _ => None,
        }
    }

    #[inline]
    fn shared_arc(&self) -> Option<&Arc<TrackedBuf>> {
        match self {
            Self::Shared(arc) => Some(arc),
            Self::Promotable { slab, .. } => slab.shared_arc(),
            _ => None,
        }
    }
}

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
    pub(super) dyn_filter_gen: u64,
    pub(super) dyn_filter_cache: Option<Arc<ColumnPredicate>>,
    pub(super) dyn_filters_cache: Option<Arc<[Arc<DynamicFilter>]>>,
    pub(super) dyn_always_false: bool,
    pub(super) dyn_gates: Vec<SelectivityGate>,
}

#[derive(Debug, Clone)]
enum FusedIntOp {
    Cmp(CmpOp, i64),
    Between {
        lo: i64,
        hi: i64,
        lo_inc: bool,
        hi_inc: bool,
    },
    InList(Vec<i64>),
}

impl FusedIntOp {
    #[inline(always)]
    fn matches(&self, v: i64) -> bool {
        match self {
            Self::Cmp(op, rhs) => op.matches(v.cmp(rhs)),
            Self::Between {
                lo,
                hi,
                lo_inc,
                hi_inc,
            } => {
                (if *lo_inc { v >= *lo } else { v > *lo })
                    && (if *hi_inc { v <= *hi } else { v < *hi })
            }
            Self::InList(list) => list.contains(&v),
        }
    }
}

#[derive(Debug, Clone)]
enum FusedF64Op {
    Cmp(CmpOp, f64),
    Between {
        lo: f64,
        hi: f64,
        lo_inc: bool,
        hi_inc: bool,
    },
    InList(Vec<f64>),
}

impl FusedF64Op {
    #[inline(always)]
    fn cmp_f64(lhs: f64, rhs: f64, op: CmpOp) -> bool {
        lhs.partial_cmp(&rhs)
            .map_or(op == CmpOp::Ne, |o| op.matches(o))
    }

    #[inline(always)]
    fn matches(&self, v: f64) -> bool {
        match self {
            Self::Cmp(op, rhs) => Self::cmp_f64(v, *rhs, *op),
            Self::Between {
                lo,
                hi,
                lo_inc,
                hi_inc,
            } => {
                let lo_ok = Self::cmp_f64(v, *lo, if *lo_inc { CmpOp::Ge } else { CmpOp::Gt });
                let hi_ok = Self::cmp_f64(v, *hi, if *hi_inc { CmpOp::Le } else { CmpOp::Lt });
                lo_ok && hi_ok
            }
            Self::InList(list) => list.iter().any(|&rhs| Self::cmp_f64(v, rhs, CmpOp::Eq)),
        }
    }
}

#[derive(Debug, Clone)]
enum FusedBytesOp {
    Eq(Vec<u8>),
    Cmp(CmpOp, Vec<u8>),
    Between {
        lo: Vec<u8>,
        hi: Vec<u8>,
        lo_inc: bool,
        hi_inc: bool,
    },
    InList(Vec<Vec<u8>>),
}

impl FusedBytesOp {
    #[inline(always)]
    fn matches(&self, cell: &[u8]) -> bool {
        match self {
            Self::Eq(rhs) => cell.len() == rhs.len() && cell == rhs.as_slice(),
            Self::Cmp(op, rhs) => op.matches(cell.cmp(rhs.as_slice())),
            Self::Between {
                lo,
                hi,
                lo_inc,
                hi_inc,
            } => {
                let lo_ok = if *lo_inc {
                    cell >= lo.as_slice()
                } else {
                    cell > lo.as_slice()
                };
                let hi_ok = if *hi_inc {
                    cell <= hi.as_slice()
                } else {
                    cell < hi.as_slice()
                };
                lo_ok && hi_ok
            }
            Self::InList(list) => list.iter().any(|rhs| cell == rhs.as_slice()),
        }
    }
}

/// Pre-compiled per-stage fused raw-slice / parse-and-filter predicate plan.
#[derive(Debug, Clone)]
enum FusedStageFilter {
    Int {
        ops: Vec<FusedIntOp>,
        /// Canonical ASCII decimal spelling for single-predicate `Eq(val)` fast bypass.
        eq_ascii: Option<(Vec<u8>, i64)>,
    },
    Float(Vec<FusedF64Op>),
    Bytes(Vec<FusedBytesOp>),
}

fn compile_fused_stage_filter(ty: &LogicalType, ops: &[PredicateOp]) -> Option<FusedStageFilter> {
    if ops.is_empty() {
        return None;
    }
    match ty {
        LogicalType::Int64 | LogicalType::Int32 => {
            let as_i64 = |s: &ScalarValue| match *s {
                ScalarValue::Int64(v) => Some(v),
                ScalarValue::Int32(v) => Some(i64::from(v)),
                _ => None,
            };
            let mut compiled = Vec::with_capacity(ops.len());
            for op in ops {
                match op {
                    PredicateOp::Cmp(c, s) => compiled.push(FusedIntOp::Cmp(*c, as_i64(s)?)),
                    PredicateOp::Between {
                        lo,
                        hi,
                        lo_inclusive,
                        hi_inclusive,
                    } => compiled.push(FusedIntOp::Between {
                        lo: as_i64(lo)?,
                        hi: as_i64(hi)?,
                        lo_inc: *lo_inclusive,
                        hi_inc: *hi_inclusive,
                    }),
                    PredicateOp::InList(list) if list.len() <= 32 => {
                        let mut vals = Vec::with_capacity(list.len());
                        for item in list {
                            if item.is_null_or_absent() {
                                continue;
                            }
                            vals.push(as_i64(item)?);
                        }
                        compiled.push(FusedIntOp::InList(vals));
                    }
                    _ => return None,
                }
            }
            let eq_ascii = if compiled.len() == 1
                && let FusedIntOp::Cmp(CmpOp::Eq, v) = compiled[0]
            {
                Some((alloc::format!("{v}").into_bytes(), v))
            } else {
                None
            };
            Some(FusedStageFilter::Int {
                ops: compiled,
                eq_ascii,
            })
        }
        LogicalType::Date32 => {
            let as_d32 = |s: &ScalarValue| match *s {
                ScalarValue::Date32(v) => Some(i64::from(v)),
                _ => None,
            };
            let mut compiled = Vec::with_capacity(ops.len());
            for op in ops {
                match op {
                    PredicateOp::Cmp(c, s) => compiled.push(FusedIntOp::Cmp(*c, as_d32(s)?)),
                    PredicateOp::Between {
                        lo,
                        hi,
                        lo_inclusive,
                        hi_inclusive,
                    } => compiled.push(FusedIntOp::Between {
                        lo: as_d32(lo)?,
                        hi: as_d32(hi)?,
                        lo_inc: *lo_inclusive,
                        hi_inc: *hi_inclusive,
                    }),
                    PredicateOp::InList(list) if list.len() <= 32 => {
                        let mut vals = Vec::with_capacity(list.len());
                        for item in list {
                            if item.is_null_or_absent() {
                                continue;
                            }
                            vals.push(as_d32(item)?);
                        }
                        compiled.push(FusedIntOp::InList(vals));
                    }
                    _ => return None,
                }
            }
            Some(FusedStageFilter::Int {
                ops: compiled,
                eq_ascii: None,
            })
        }
        LogicalType::Float64 => {
            let as_f64 = |s: &ScalarValue| match *s {
                ScalarValue::Float64(v) => Some(v),
                ScalarValue::Int32(v) => Some(f64::from(v)),
                _ => None,
            };
            let mut compiled = Vec::with_capacity(ops.len());
            for op in ops {
                match op {
                    PredicateOp::Cmp(c, s) => compiled.push(FusedF64Op::Cmp(*c, as_f64(s)?)),
                    PredicateOp::Between {
                        lo,
                        hi,
                        lo_inclusive,
                        hi_inclusive,
                    } => compiled.push(FusedF64Op::Between {
                        lo: as_f64(lo)?,
                        hi: as_f64(hi)?,
                        lo_inc: *lo_inclusive,
                        hi_inc: *hi_inclusive,
                    }),
                    PredicateOp::InList(list) if list.len() <= 32 => {
                        let mut vals = Vec::with_capacity(list.len());
                        for item in list {
                            if item.is_null_or_absent() {
                                continue;
                            }
                            vals.push(as_f64(item)?);
                        }
                        compiled.push(FusedF64Op::InList(vals));
                    }
                    _ => return None,
                }
            }
            Some(FusedStageFilter::Float(compiled))
        }
        LogicalType::Utf8 | LogicalType::Binary => {
            let as_bytes = |s: &ScalarValue| match s {
                ScalarValue::Utf8(v) => Some(v.as_bytes().to_vec()),
                ScalarValue::Binary(v) => Some(v.clone()),
                _ => None,
            };
            let mut compiled = Vec::with_capacity(ops.len());
            for op in ops {
                match op {
                    PredicateOp::Cmp(CmpOp::Eq, s) => compiled.push(FusedBytesOp::Eq(as_bytes(s)?)),
                    PredicateOp::Cmp(c, s) => compiled.push(FusedBytesOp::Cmp(*c, as_bytes(s)?)),
                    PredicateOp::Between {
                        lo,
                        hi,
                        lo_inclusive,
                        hi_inclusive,
                    } => compiled.push(FusedBytesOp::Between {
                        lo: as_bytes(lo)?,
                        hi: as_bytes(hi)?,
                        lo_inc: *lo_inclusive,
                        hi_inc: *hi_inclusive,
                    }),
                    PredicateOp::InList(list) if list.len() <= 32 => {
                        let mut vals = Vec::with_capacity(list.len());
                        for item in list {
                            if item.is_null_or_absent() {
                                continue;
                            }
                            vals.push(as_bytes(item)?);
                        }
                        compiled.push(FusedBytesOp::InList(vals));
                    }
                    _ => return None,
                }
            }
            Some(FusedStageFilter::Bytes(compiled))
        }
        _ => None,
    }
}

/// Shared scan plan and SIMD row/batch decoder used by [`super::CsvSource`] and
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
    pub(super) batch_rows: usize,
    pred_stages: Vec<(usize, Vec<PredicateOp>, Option<FusedStageFilter>)>,
    pub(super) non_pred_proj_cols: Vec<usize>,
    pub(super) raw_prefilters: Vec<Arc<dyn CsvRawPrefilter>>,
    pub(super) str_slots: Vec<usize>,
    pub(super) has_str_cols: bool,
    pub(super) has_utf8_cols: bool,
    pub(super) skip_chunk_utf8: bool,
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

struct ColSrc<'out, 'a> {
    src: &'a [u8],
    borrow_src: Option<&'out [u8]>,
    shared_arc: Option<&'a Arc<TrackedBuf>>,
    base_buf: Option<BufferBacking<'out>>,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
}

impl CsvScanPlan {
    pub(super) fn new(
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
    ) -> Result<Self, CsvError> {
        validate_csv_dialect(schema.delimiter, schema.quote)?;
        if let Some(d) = opts.delimiter {
            validate_csv_dialect(d, opts.quote)?;
        } else if matches!(opts.quote, b'\n' | b'\r') {
            return Err(CsvError::Io(IoError::InvalidInput));
        }
        let schema_ncols = schema.columns.len();
        if schema_ncols > MAX_CSV_COLUMNS {
            return Err(CsvError::Io(IoError::InvalidInput));
        }
        let proj_cols: Vec<usize> = match projection {
            Some(cols) => {
                if let Some(&c) = cols.iter().find(|&&c| c >= schema_ncols) {
                    return Err(CsvError::InvalidColumnIndex {
                        index: c,
                        num_columns: schema_ncols,
                    });
                }
                cols.to_vec()
            }
            None => (0..schema_ncols).collect(),
        };
        let proj_types: Vec<LogicalType> = proj_cols
            .iter()
            .map(|&c| schema.columns[c].logical_type.clone())
            .collect();

        let (mut schema_to_slot, mut proj_to_slot, mut num_needed) = (
            vec![u32::MAX; schema_ncols],
            Vec::with_capacity(proj_cols.len()),
            0usize,
        );
        for &sc in &proj_cols {
            if schema_to_slot[sc] == u32::MAX {
                schema_to_slot[sc] = num_needed as u32;
                num_needed += 1;
            }
            proj_to_slot.push(schema_to_slot[sc] as usize);
        }
        let batch_rows = (65_536 / num_needed.max(1)).clamp(1, BATCH_SIZE);
        if batch_rows.checked_mul(num_needed).is_none() {
            return Err(CsvError::OutOfMemory);
        }

        let mut raw_stages: Vec<(usize, Vec<PredicateOp>)> = Vec::new();
        for pred in predicates {
            if pred.col >= proj_cols.len() {
                return Err(CsvError::InvalidColumnIndex {
                    index: pred.col,
                    num_columns: proj_cols.len(),
                });
            }
            if let Some((_, ops)) = raw_stages.iter_mut().find(|(c, _)| *c == pred.col) {
                ops.push(pred.op);
            } else {
                raw_stages.push((pred.col, vec![pred.op]));
            }
        }
        let pred_stages: Vec<(usize, Vec<PredicateOp>, Option<FusedStageFilter>)> = raw_stages
            .into_iter()
            .map(|(col, ops)| {
                let fused = compile_fused_stage_filter(&proj_types[col], &ops);
                (col, ops, fused)
            })
            .collect();
        let non_pred_proj_cols: Vec<usize> = (0..proj_cols.len())
            .filter(|c| !pred_stages.iter().any(|(pc, _, _)| pc == c))
            .collect();
        let mut str_slots = Vec::new();
        for (p_idx, ty) in proj_types.iter().enumerate() {
            if matches!(ty, LogicalType::Utf8 | LogicalType::Binary)
                && !str_slots.contains(&proj_to_slot[p_idx])
            {
                str_slots.push(proj_to_slot[p_idx]);
            }
        }
        let has_str_cols = !str_slots.is_empty();
        let utf8_proj_cols = proj_types
            .iter()
            .filter(|t| matches!(t, LogicalType::Utf8))
            .count();
        let has_utf8_cols = utf8_proj_cols > 0;
        let skip_chunk_utf8 =
            has_utf8_cols && (!pred_stages.is_empty() || utf8_proj_cols * 2 <= schema_ncols);

        Ok(Self {
            schema,
            opts,
            tier: ClampedTier::detect(),
            proj_cols,
            proj_types,
            schema_to_slot,
            proj_to_slot,
            num_needed,
            batch_rows,
            pred_stages,
            non_pred_proj_cols,
            raw_prefilters: Vec::new(),
            str_slots,
            has_str_cols,
            has_utf8_cols,
            skip_chunk_utf8,
        })
    }

    pub(super) fn push_raw_prefilter(
        &mut self,
        prefilter: Arc<dyn CsvRawPrefilter>,
    ) -> Result<(), CsvError> {
        let col = prefilter.projected_col();
        if col >= self.proj_cols.len() {
            return Err(CsvError::InvalidColumnIndex {
                index: col,
                num_columns: self.proj_cols.len(),
            });
        }
        self.raw_prefilters.push(prefilter);
        Ok(())
    }

    #[inline]
    pub(super) fn validate_chunk_utf8(&self, chunk: &[u8]) -> bool {
        if !self.has_utf8_cols {
            return true;
        }
        if self.skip_chunk_utf8 || !self.raw_prefilters.is_empty() {
            return false;
        }
        self.schema.delimiter < 0x80
            && self.schema.quote < 0x80
            && validate_utf8_with_tier(chunk, self.tier.get())
    }

    #[must_use]
    pub(super) fn new_batch<'out>(&self) -> VectorBatch<'out> {
        VectorBatch::new_with_schema(&self.proj_types, self.batch_rows)
    }

    #[must_use]
    pub(super) fn new_worker_state(&self) -> CsvWorkerState {
        let mut spans = Vec::new();
        if let Some(cap) = self.batch_rows.checked_mul(self.num_needed)
            && spans.try_reserve_exact(cap).is_ok()
        {
            spans.resize(cap, FieldSpan::default());
        }
        CsvWorkerState {
            spans,
            sel_a: Vec::with_capacity(self.batch_rows),
            sel_b: Vec::with_capacity(self.batch_rows),
            sub_sel_a: Vec::with_capacity(self.batch_rows),
            sub_sel_b: Vec::with_capacity(self.batch_rows),
            unescape_tmp: Vec::with_capacity(256),
            col_unescape: Vec::new(),
            dyn_filter_gen: 0,
            dyn_filter_cache: None,
            dyn_filters_cache: None,
            dyn_always_false: false,
            dyn_gates: Vec::new(),
        }
    }

    /// Decodes the next non-empty batch from `input[*cursor..end]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_next_batch<'out>(
        &self,
        mut input: ChunkInput<'out, '_>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        dynamic_filter: Option<&Arc<DynamicFilterSlot>>,
        cursor: &mut usize,
        end: usize,
        has_quotes: bool,
        chunk_valid_utf8: bool,
        morsel_seq: u64,
        sub_batch: &mut u32,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'out>,
    ) -> Result<bool, CsvError> {
        let required_spans = self
            .batch_rows
            .checked_mul(self.num_needed)
            .ok_or(CsvError::OutOfMemory)?;
        if state.spans.len() < required_spans {
            state
                .spans
                .try_reserve_exact(required_spans - state.spans.len())
                .map_err(|_| CsvError::OutOfMemory)?;
            state.spans.resize(required_spans, FieldSpan::default());
        }
        if out.columns.len() != self.proj_types.len() {
            *out = self.new_batch();
        }
        if let Some(slot) = dynamic_filter
            && slot.refresh_all(
                &mut state.dyn_filter_gen,
                &mut state.dyn_filter_cache,
                &mut state.dyn_filters_cache,
                &mut state.dyn_always_false,
            )
        {
            state.dyn_gates.clear();
        }
        if state.dyn_always_false && !self.opts.reject_errors {
            *cursor = end;
            out.clear_for_reuse();
            return Ok(false);
        }

        let proven_quote_free =
            matches!(input, ChunkInput::Promotable { .. } | ChunkInput::Shared(_));
        while *cursor < end {
            out.clear_for_reuse();
            let (row_count, batch_start, batch_end) = {
                let src = input.as_slice();
                if has_quotes {
                    self.scan_batch_quoted(src, cursor, end, &mut state.spans)?
                } else if proven_quote_free {
                    self.scan_batch_quote_free(src, cursor, end, &mut state.spans)?
                } else {
                    self.scan_batch_spec_quote_free(src, cursor, end, &mut state.spans)?
                }
            };
            if row_count == 0 {
                continue;
            }

            let mut use_initial_sel = false;
            if !self.raw_prefilters.is_empty() {
                self.eval_raw_prefilters(input.as_slice(), row_count, state);
                if state.sel_a.is_empty() {
                    continue;
                }
                use_initial_sel = state.sel_a.len() < row_count;
            }
            let mut deferred_dyn_indices: Vec<usize> = Vec::new();
            if let Some(dfs) = &state.dyn_filters_cache {
                if self.opts.reject_errors {
                    deferred_dyn_indices.extend(0..dfs.len());
                } else {
                    let raw_kept = self.eval_raw_dynamic_filters(
                        input.as_slice(),
                        row_count,
                        use_initial_sel,
                        state,
                        &mut deferred_dyn_indices,
                    );
                    if !raw_kept {
                        continue;
                    }
                    if state.sel_a.len() < row_count {
                        use_initial_sel = true;
                    }
                }
            }

            let batch_window_ok = batch_end - batch_start <= i32::MAX as usize;
            if self.has_str_cols
                && let ChunkInput::Promotable {
                    slab,
                    reserve_base_len,
                    promoted,
                } = &mut input
                && !slab.is_shared()
                && self.batch_has_outline_unescaped_str(
                    &state.spans,
                    row_count,
                    use_initial_sel.then_some(state.sel_a.as_slice()),
                )
                && slab.promote_to_shared(budget, *reserve_base_len)?
            {
                **promoted = true;
            }

            let src = input.as_slice();
            let borrow_src = input.borrowed_slice();
            let shared_arc = input.shared_arc();
            let base_buf = (self.has_str_cols && batch_window_ok)
                .then(|| {
                    borrow_src
                        .map(|bsrc| BufferBacking::Borrowed(&bsrc[batch_start..batch_end]))
                        .or_else(|| {
                            shared_arc.map(|arc| BufferBacking::Owned {
                                buf: Arc::clone(arc),
                                offset: batch_start,
                                len: batch_end - batch_start,
                            })
                        })
                })
                .flatten();
            let col_src = ColSrc {
                src,
                borrow_src,
                shared_arc,
                base_buf,
                budget,
            };

            macro_rules! parse_col {
                ($proj_idx:expr, $use_sel:expr, $out_rows:expr) => {
                    self.parse_column_rows(
                        &col_src,
                        ColParseCtx {
                            proj_idx: $proj_idx,
                            use_sel: $use_sel,
                            out_rows: $out_rows,
                            batch_start,
                            batch_window_ok,
                            chunk_valid_utf8,
                        },
                        state,
                        out,
                    )?
                };
            }

            let mut use_sel = use_initial_sel;
            let mut cur_rows = if use_sel {
                state.sel_a.len()
            } else {
                row_count
            };

            if self.pred_stages.is_empty() {
                for proj_idx in 0..self.proj_cols.len() {
                    parse_col!(proj_idx, use_sel, cur_rows);
                }
            } else {
                let mut empty = false;
                for stage_idx in 0..self.pred_stages.len() {
                    let (pcol, ops, fused) = &self.pred_stages[stage_idx];
                    if let Some(fused_filter) = fused {
                        let survived = self.parse_and_filter_fused(
                            &col_src,
                            ColParseCtx {
                                proj_idx: *pcol,
                                use_sel,
                                out_rows: cur_rows,
                                batch_start,
                                batch_window_ok,
                                chunk_valid_utf8,
                            },
                            fused_filter,
                            state,
                            out,
                        )?;
                        if survived == 0 {
                            empty = true;
                            break;
                        }
                        if use_sel {
                            for (prev_col, _, _) in &self.pred_stages[..stage_idx] {
                                out.columns[*prev_col].compact_by_sel(&state.sub_sel_a);
                            }
                            core::mem::swap(&mut state.sel_a, &mut state.sel_b);
                        } else {
                            use_sel = true;
                        }
                        cur_rows = survived;
                        continue;
                    }
                    parse_col!(*pcol, use_sel, cur_rows);
                    if !use_sel {
                        eval_stage_ops(
                            &out.columns[*pcol],
                            ops,
                            cur_rows,
                            &mut state.sel_a,
                            &mut state.sel_b,
                        );
                        if state.sel_a.is_empty() {
                            empty = true;
                            break;
                        }
                        out.columns[*pcol].compact_by_sel(&state.sel_a);
                        use_sel = true;
                    } else {
                        eval_stage_ops(
                            &out.columns[*pcol],
                            ops,
                            cur_rows,
                            &mut state.sub_sel_a,
                            &mut state.sub_sel_b,
                        );
                        if state.sub_sel_a.is_empty() {
                            empty = true;
                            break;
                        }
                        for (prev_col, _, _) in &self.pred_stages[..=stage_idx] {
                            out.columns[*prev_col].compact_by_sel(&state.sub_sel_a);
                        }
                        state.sel_b.clear();
                        state
                            .sel_b
                            .extend(state.sub_sel_a.iter().map(|&i| state.sel_a[i as usize]));
                        core::mem::swap(&mut state.sel_a, &mut state.sel_b);
                    }
                    cur_rows = state.sel_a.len();
                }
                if empty {
                    continue;
                }
                for &proj_idx in &self.non_pred_proj_cols {
                    parse_col!(proj_idx, true, cur_rows);
                }
            }

            out.raw_len = cur_rows;
            out.sel = None;
            if state.dyn_always_false {
                continue;
            }
            if !deferred_dyn_indices.is_empty()
                && let Some(dfs) = state.dyn_filters_cache.clone()
            {
                if state.dyn_gates.len() != dfs.len() {
                    state.dyn_gates.resize(dfs.len(), SelectivityGate::new());
                }
                let mut rejected = false;
                for di in deferred_dyn_indices {
                    let df = &dfs[di];
                    if df.is_always_false() {
                        rejected = true;
                        break;
                    }
                    if let Some(col) = out.columns.get(df.col()) {
                        df.eval_column(
                            col,
                            out.sel.as_deref(),
                            out.raw_len,
                            &mut state.sel_b,
                            Some(&mut state.dyn_gates[di]),
                        );
                        if state.sel_b.is_empty() {
                            rejected = true;
                            break;
                        }
                        out.sel = Some(state.sel_b.clone());
                    }
                }
                if rejected {
                    continue;
                }
                out.compact();
            }
            if let Some(pred) = &state.dyn_filter_cache {
                pred.apply_to_batch(out, &mut state.sel_b);
                if out.is_empty() {
                    continue;
                }
                out.compact();
            }
            out.batch_seq = morsel_seq | u64::from(*sub_batch);
            *sub_batch = sub_batch.wrapping_add(1);
            return Ok(true);
        }

        out.clear_for_reuse();
        Ok(false)
    }

    /// Raw-slice pre-parse probe for 4-tier [`DynamicFilter`]s before parsing payload columns.
    ///
    /// Returns `false` if every row in the batch was rejected.
    fn eval_raw_dynamic_filters(
        &self,
        src: &[u8],
        row_count: usize,
        mut has_sel: bool,
        state: &mut CsvWorkerState,
        deferred: &mut Vec<usize>,
    ) -> bool {
        let Some(dfs) = state.dyn_filters_cache.clone() else {
            return true;
        };
        if state.dyn_gates.len() != dfs.len() {
            state.dyn_gates.resize(dfs.len(), SelectivityGate::new());
        }
        let (quote, num_needed) = (self.schema.quote, self.num_needed);
        for (di, df) in dfs.iter().enumerate() {
            if df.is_always_false() {
                state.sel_a.clear();
                return false;
            }
            let pcol = df.col();
            let Some(col_ty) = self.proj_types.get(pcol) else {
                continue;
            };
            if !df.is_exact() && state.dyn_gates[di].is_bypassed() {
                continue;
            }
            if !matches!(
                col_ty,
                LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Utf8
                    | LogicalType::Binary
            ) {
                deferred.push(di);
                continue;
            }
            let slot = self.proj_to_slot[pcol];
            let in_len = if has_sel {
                state.sel_a.len()
            } else {
                row_count
            };
            let need_defer = if matches!(col_ty, LogicalType::Int64 | LogicalType::Int32) {
                let is_i32 = matches!(col_ty, LogicalType::Int32);
                let spans = &state.spans;
                let unescape_tmp = &mut state.unescape_tmp;
                !df.eval_raw_csv_int(
                    row_count,
                    has_sel.then_some(state.sel_a.as_slice()),
                    &mut state.sel_b,
                    |r| {
                        let f = span_bytes(src, spans[r * num_needed + slot], quote, unescape_tmp);
                        if f.is_empty() {
                            return Some(None);
                        }
                        let v = parse_i64_fast(f)?;
                        (!is_i32 || i32::try_from(v).is_ok()).then_some(Some(v))
                    },
                )
            } else {
                state.sel_b.clear();
                let mut defer = false;
                macro_rules! probe_rows {
                    ($iter:expr) => {
                        for r_u32 in $iter {
                            let field = raw_prefilter_field(
                                src,
                                state.spans[r_u32 as usize * num_needed + slot],
                                quote,
                                &mut state.unescape_tmp,
                            );
                            match field
                                .map_or(Some(false), |f| df.try_may_match_raw_csv_field(f, col_ty))
                            {
                                Some(true) => state.sel_b.push(r_u32),
                                Some(false) => {}
                                None => {
                                    defer = true;
                                    break;
                                }
                            }
                        }
                    };
                }
                if has_sel {
                    probe_rows!(state.sel_a.iter().copied());
                } else {
                    probe_rows!(0..row_count as u32);
                }
                defer
            };
            if need_defer {
                deferred.push(di);
                continue;
            }
            if !df.is_exact() {
                state.dyn_gates[di].record_batch(in_len as u32, state.sel_b.len() as u32);
            }
            core::mem::swap(&mut state.sel_a, &mut state.sel_b);
            has_sel = true;
            if state.sel_a.is_empty() {
                return false;
            }
        }
        if !has_sel {
            state.sel_a.clear();
            state.sel_a.extend(0..row_count as u32);
        }
        true
    }

    fn eval_raw_prefilters(&self, src: &[u8], row_count: usize, state: &mut CsvWorkerState) {
        let (quote, num_needed) = (self.schema.quote, self.num_needed);
        for (i, pf) in self.raw_prefilters.iter().enumerate() {
            if i > 0 && state.sel_a.is_empty() {
                return;
            }
            let slot = self.proj_to_slot[pf.projected_col()];
            let dst = if i == 0 {
                &mut state.sel_a
            } else {
                &mut state.sel_b
            };
            dst.clear();
            macro_rules! filter_rows {
                ($iter:expr, $out:expr) => {
                    for r_u32 in $iter {
                        let field = raw_prefilter_field(
                            src,
                            state.spans[r_u32 as usize * num_needed + slot],
                            quote,
                            &mut state.unescape_tmp,
                        );
                        if pf.matches_raw(field) {
                            $out.push(r_u32);
                        }
                    }
                };
            }
            if i == 0 {
                filter_rows!(0..row_count as u32, state.sel_a);
            } else {
                filter_rows!(state.sel_a.iter().copied(), state.sel_b);
                core::mem::swap(&mut state.sel_a, &mut state.sel_b);
            }
        }
    }

    #[inline]
    fn batch_has_outline_unescaped_str(
        &self,
        spans: &[FieldSpan],
        row_count: usize,
        sel: Option<&[u32]>,
    ) -> bool {
        let row_has = |r: usize| {
            let base = r * self.num_needed;
            self.str_slots.iter().any(|&slot| {
                let sp = spans[base + slot];
                sp.len > 12 && (sp.flags & (SPAN_HAS_DOUBLED_QUOTE | SPAN_MISSING)) == 0
            })
        };
        match sel {
            None => (0..row_count).any(row_has),
            Some(indices) => indices.iter().any(|&r| row_has(r as usize)),
        }
    }

    /// Single-pass fused raw-slice / parse-and-filter evaluation for a predicate stage.
    ///
    /// Evaluates `filter` directly in registers (or on raw byte slices for `Utf8`/`Binary`)
    /// before materializing surviving values into `out.columns[ctx.proj_idx]`, eliminating
    /// rejected-row writes, `eval_column_predicate` re-reads, and `compact_by_sel` copies.
    ///
    /// When `!ctx.use_sel`, writes surviving physical row indices into `state.sel_a`.
    /// When `ctx.use_sel`, writes surviving compact indices into `state.sub_sel_a` and surviving
    /// physical row indices into `state.sel_b`. Returns the surviving row count.
    fn parse_and_filter_fused<'out>(
        &self,
        col_src: &ColSrc<'out, '_>,
        ctx: ColParseCtx,
        filter: &FusedStageFilter,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'out>,
    ) -> Result<usize, CsvError> {
        let src = col_src.src;
        let proj_idx = ctx.proj_idx;
        let slot = self.proj_to_slot[proj_idx];
        let schema_col = self.proj_cols[proj_idx];
        let (num_needed, reject_errors, quote) =
            (self.num_needed, self.opts.reject_errors, self.schema.quote);
        let logical_type = &self.proj_types[proj_idx];
        let col_vec = &mut out.columns[proj_idx];
        col_vec.clear_for_reuse();
        col_vec.set_arrow_validity(None);

        if ctx.use_sel {
            state.sub_sel_a.clear();
            state.sel_b.clear();
        } else {
            state.sel_a.clear();
        }

        macro_rules! run_prim {
            ($dst:expr, $ty:expr, $parse:expr, $pred:expr) => {
                eval_fused_prim_loop(
                    src,
                    &state.spans,
                    num_needed,
                    slot,
                    quote,
                    reject_errors,
                    schema_col,
                    $ty,
                    ctx.use_sel,
                    ctx.out_rows,
                    &mut state.sel_a,
                    &mut state.sel_b,
                    &mut state.sub_sel_a,
                    &mut state.unescape_tmp,
                    $dst,
                    $parse,
                    $pred,
                )?
            };
        }

        macro_rules! dispatch_int_ops {
            ($dst:expr, $ty:expr, $parse:expr, $to_i64:expr, $ops:expr) => {
                match $ops.as_slice() {
                    [FusedIntOp::Cmp(CmpOp::Lt, rhs)] => {
                        let rhs = *rhs;
                        run_prim!($dst, $ty, $parse, |v| $to_i64(v) < rhs);
                    }
                    [FusedIntOp::Cmp(CmpOp::Le, rhs)] => {
                        let rhs = *rhs;
                        run_prim!($dst, $ty, $parse, |v| $to_i64(v) <= rhs);
                    }
                    [FusedIntOp::Cmp(CmpOp::Gt, rhs)] => {
                        let rhs = *rhs;
                        run_prim!($dst, $ty, $parse, |v| $to_i64(v) > rhs);
                    }
                    [FusedIntOp::Cmp(CmpOp::Ge, rhs)] => {
                        let rhs = *rhs;
                        run_prim!($dst, $ty, $parse, |v| $to_i64(v) >= rhs);
                    }
                    [FusedIntOp::Cmp(CmpOp::Eq, rhs)] => {
                        let rhs = *rhs;
                        run_prim!($dst, $ty, $parse, |v| $to_i64(v) == rhs);
                    }
                    [FusedIntOp::Cmp(CmpOp::Ne, rhs)] => {
                        let rhs = *rhs;
                        run_prim!($dst, $ty, $parse, |v| $to_i64(v) != rhs);
                    }
                    [
                        FusedIntOp::Between {
                            lo,
                            hi,
                            lo_inc: true,
                            hi_inc: true,
                        },
                    ] => {
                        let (lo, hi) = (*lo, *hi);
                        run_prim!($dst, $ty, $parse, |v| {
                            let x = $to_i64(v);
                            x >= lo && x <= hi
                        });
                    }
                    [FusedIntOp::InList(list)] => {
                        run_prim!($dst, $ty, $parse, |v| list.contains(&$to_i64(v)));
                    }
                    _ => {
                        run_prim!($dst, $ty, $parse, |v| {
                            let x = $to_i64(v);
                            $ops.iter().all(|op| op.matches(x))
                        });
                    }
                }
            };
        }

        match (logical_type, filter) {
            (LogicalType::Int64, FusedStageFilter::Int { ops, eq_ascii }) => {
                let ColumnData::FlatI64(dst) = &mut col_vec.data else {
                    unreachable!("Int64 column must use FlatI64");
                };
                if let Some((canon, target)) = eq_ascii.as_ref() {
                    eval_fused_int_eq_ascii(
                        src,
                        &state.spans,
                        num_needed,
                        slot,
                        quote,
                        reject_errors,
                        schema_col,
                        LogicalType::Int64,
                        ctx.use_sel,
                        ctx.out_rows,
                        &mut state.sel_a,
                        &mut state.sel_b,
                        &mut state.sub_sel_a,
                        &mut state.unescape_tmp,
                        dst,
                        canon.as_slice(),
                        *target,
                        parse_i64_fast,
                    )?;
                } else {
                    dispatch_int_ops!(dst, LogicalType::Int64, parse_i64_fast, |v: i64| v, ops);
                }
            }
            (LogicalType::Int32, FusedStageFilter::Int { ops, eq_ascii }) => {
                let ColumnData::FlatI32(dst) = &mut col_vec.data else {
                    unreachable!("Int32 column must use FlatI32");
                };
                let parse_i32 = |b: &[u8]| parse_i64_fast(b).and_then(|n| i32::try_from(n).ok());
                if let Some((canon, target)) = eq_ascii.as_ref()
                    && let Ok(t32) = i32::try_from(*target)
                {
                    eval_fused_int_eq_ascii(
                        src,
                        &state.spans,
                        num_needed,
                        slot,
                        quote,
                        reject_errors,
                        schema_col,
                        LogicalType::Int32,
                        ctx.use_sel,
                        ctx.out_rows,
                        &mut state.sel_a,
                        &mut state.sel_b,
                        &mut state.sub_sel_a,
                        &mut state.unescape_tmp,
                        dst,
                        canon.as_slice(),
                        t32,
                        parse_i32,
                    )?;
                } else {
                    dispatch_int_ops!(dst, LogicalType::Int32, parse_i32, i64::from, ops);
                }
            }
            (LogicalType::Date32, FusedStageFilter::Int { ops, .. }) => {
                let ColumnData::FlatI32(dst) = &mut col_vec.data else {
                    unreachable!("Date32 column must use FlatI32");
                };
                dispatch_int_ops!(dst, LogicalType::Date32, parse_date32_ymd, i64::from, ops);
            }
            (LogicalType::Float64, FusedStageFilter::Float(ops)) => {
                let ColumnData::FlatF64(dst) = &mut col_vec.data else {
                    unreachable!("Float64 column must use FlatF64");
                };
                match ops.as_slice() {
                    [FusedF64Op::Cmp(CmpOp::Gt, rhs)] if !rhs.is_nan() => {
                        let rhs = *rhs;
                        run_prim!(dst, LogicalType::Float64, parse_f64_fast, |v: f64| v > rhs);
                    }
                    [FusedF64Op::Cmp(CmpOp::Ge, rhs)] if !rhs.is_nan() => {
                        let rhs = *rhs;
                        run_prim!(dst, LogicalType::Float64, parse_f64_fast, |v: f64| v >= rhs);
                    }
                    [FusedF64Op::Cmp(CmpOp::Lt, rhs)] if !rhs.is_nan() => {
                        let rhs = *rhs;
                        run_prim!(dst, LogicalType::Float64, parse_f64_fast, |v: f64| v < rhs);
                    }
                    [FusedF64Op::Cmp(CmpOp::Le, rhs)] if !rhs.is_nan() => {
                        let rhs = *rhs;
                        run_prim!(dst, LogicalType::Float64, parse_f64_fast, |v: f64| v <= rhs);
                    }
                    _ => {
                        run_prim!(dst, LogicalType::Float64, parse_f64_fast, |v: f64| {
                            ops.iter().all(|op| op.matches(v))
                        });
                    }
                }
            }
            (LogicalType::Utf8 | LogicalType::Binary, FusedStageFilter::Bytes(ops)) => {
                let check_utf8 = matches!(logical_type, LogicalType::Utf8) && !ctx.chunk_valid_utf8;
                let tier = self.tier.get();
                let has_base_backing = col_src.borrow_src.is_some() || col_src.shared_arc.is_some();
                state.col_unescape.clear();
                let mut unescape_budget = StreamBudgetGuard::new(col_src.budget.cloned());
                let mut base_buf_idx: Option<u32> = None;
                let mut owned_cells: Vec<(usize, u32, u32)> = Vec::new();
                let mut extra_spans: Vec<(usize, usize, usize)> = Vec::new();
                let ColumnData::StringView {
                    views: dst,
                    buffers,
                } = &mut col_vec.data
                else {
                    unreachable!("Utf8/Binary column must use StringView");
                };
                let single_eq = match ops.as_slice() {
                    [FusedBytesOp::Eq(target)] => Some(target.as_slice()),
                    _ => None,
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
                        continue;
                    }
                    let escaped = (span.flags & SPAN_HAS_DOUBLED_QUOTE) != 0;
                    let cell: &[u8] = if span.len == 0 {
                        &[]
                    } else if escaped {
                        let raw = &src[span.start..span.start + span.len as usize];
                        unescape_doubled_quote(raw, quote, &mut state.unescape_tmp);
                        &state.unescape_tmp
                    } else {
                        &src[span.start..span.start + span.len as usize]
                    };
                    let matched = match single_eq {
                        Some(target) => cell.len() == target.len() && cell == target,
                        None => ops.iter().all(|op| op.matches(cell)),
                    };
                    if !matched {
                        if check_utf8 && reject_errors && !is_valid_utf8_cell(cell, tier) {
                            return Err(CsvError::InvalidUtf8 { offset: span.start });
                        }
                        continue;
                    }
                    if check_utf8 && !is_valid_utf8_cell(cell, tier) {
                        if reject_errors {
                            return Err(CsvError::InvalidUtf8 { offset: span.start });
                        }
                        continue;
                    }
                    let dst_idx = dst.len();
                    if cell.is_empty() {
                        dst.push(StringView::EMPTY);
                    } else if let Some(inline) = StringView::try_new_inline(cell) {
                        dst.push(inline);
                    } else if !escaped && has_base_backing {
                        if ctx.batch_window_ok
                            && let Some(bb) = col_src.base_buf.as_ref()
                        {
                            let bidx =
                                *base_buf_idx.get_or_insert_with(|| buffers.push(bb.clone()));
                            dst.push(StringView::new_outline(
                                cell,
                                bidx,
                                (span.start - ctx.batch_start) as u32,
                            ));
                        } else {
                            dst.push(StringView::EMPTY);
                            extra_spans.push((dst_idx, span.start, span.len as usize));
                        }
                    } else {
                        let off = state.col_unescape.len();
                        let next_len = off
                            .checked_add(cell.len())
                            .ok_or(CsvError::ScalarTooLarge { offset: span.start })?;
                        if next_len > i32::MAX as usize {
                            return Err(CsvError::ScalarTooLarge { offset: span.start });
                        }
                        unescape_budget.reserve(cell.len())?;
                        state
                            .col_unescape
                            .try_reserve(cell.len())
                            .map_err(|_| CsvError::OutOfMemory)?;
                        state.col_unescape.extend_from_slice(cell);
                        dst.push(StringView::EMPTY);
                        owned_cells.push((dst_idx, off as u32, cell.len() as u32));
                    }
                    if ctx.use_sel {
                        state.sub_sel_a.push(out_i as u32);
                        state.sel_b.push(r as u32);
                    } else {
                        state.sel_a.push(r as u32);
                    }
                }
                if !state.col_unescape.is_empty() {
                    let owned = core::mem::take(&mut state.col_unescape);
                    let reserved = unescape_budget.take_reserved();
                    let bk = match (reserved > 0, col_src.budget) {
                        (true, Some(acct)) => BufferBacking::from_tracked(Arc::new(
                            TrackedBuf::with_budget(owned, reserved, Arc::clone(acct)),
                        )),
                        _ => BufferBacking::from_vec(owned),
                    };
                    let bidx = buffers.push(bk);
                    let slice = buffers.as_slice()[bidx as usize].as_slice();
                    for (dst_idx, off, len) in owned_cells {
                        dst[dst_idx] = StringView::new_outline(
                            &slice[off as usize..(off + len) as usize],
                            bidx,
                            off,
                        );
                    }
                }
                for (dst_idx, start, len) in extra_spans {
                    let (bk, slice) = if let Some(bsrc) = col_src.borrow_src {
                        let s = &bsrc[start..start + len];
                        (BufferBacking::Borrowed(s), s)
                    } else {
                        let arc = col_src.shared_arc.unwrap();
                        (
                            BufferBacking::Owned {
                                buf: Arc::clone(arc),
                                offset: start,
                                len,
                            },
                            &arc.as_slice()[start..start + len],
                        )
                    };
                    let bidx = buffers.push(bk);
                    dst[dst_idx] = StringView::new_outline(slice, bidx, 0);
                }
            }
            _ => unreachable!("compiled FusedStageFilter must match LogicalType"),
        }

        Ok(if ctx.use_sel {
            state.sub_sel_a.len()
        } else {
            state.sel_a.len()
        })
    }

    fn parse_column_rows<'out>(
        &self,
        col_src: &ColSrc<'out, '_>,
        ctx: ColParseCtx,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'out>,
    ) -> Result<(), CsvError> {
        let src = col_src.src;
        let proj_idx = ctx.proj_idx;
        let slot = self.proj_to_slot[proj_idx];
        let schema_col = self.proj_cols[proj_idx];
        let (num_needed, reject_errors, quote) =
            (self.num_needed, self.opts.reject_errors, self.schema.quote);
        let logical_type = &self.proj_types[proj_idx];
        let col_vec = &mut out.columns[proj_idx];
        col_vec.clear_for_reuse();

        macro_rules! parse_prim_col {
            ($var:ident, $null:expr, $ty:expr, $parse:expr) => {{
                let (data, validity) = col_vec.data_and_arrow_validity_mut();
                let ColumnData::$var(dst) = data else {
                    unreachable!("column data mismatch for {:?}", $ty);
                };
                self.parse_prim(src, ctx, state, dst, validity, $null, $ty, $parse)?;
            }};
        }

        match logical_type {
            LogicalType::Null => {
                col_vec.data = ColumnData::Constant {
                    value: ScalarValue::Null,
                    len: ctx.out_rows,
                };
            }
            LogicalType::Bool => {
                parse_prim_col!(FlatBool, 0u8, LogicalType::Bool, |b| {
                    parse_bool(b).map(u8::from)
                });
            }
            LogicalType::Int32 => {
                parse_prim_col!(FlatI32, 0i32, LogicalType::Int32, |b| {
                    parse_i64_fast(b).and_then(|n| i32::try_from(n).ok())
                });
            }
            LogicalType::Int64 => {
                parse_prim_col!(FlatI64, 0i64, LogicalType::Int64, parse_i64_fast);
            }
            LogicalType::Float64 => {
                parse_prim_col!(FlatF64, 0.0f64, LogicalType::Float64, parse_f64_fast);
            }
            LogicalType::Date32 => {
                parse_prim_col!(FlatI32, 0i32, LogicalType::Date32, parse_date32_ymd);
            }
            LogicalType::Utf8 | LogicalType::Binary => {
                let check_utf8 = matches!(logical_type, LogicalType::Utf8) && !ctx.chunk_valid_utf8;
                let tier = self.tier.get();
                let has_base_backing = col_src.borrow_src.is_some() || col_src.shared_arc.is_some();
                state.col_unescape.clear();
                let mut unescape_budget = StreamBudgetGuard::new(col_src.budget.cloned());
                let mut base_buf_idx: Option<u32> = None;
                let mut owned_cells: Vec<(usize, u32, u32)> = Vec::new();
                let mut extra_spans: Vec<(usize, usize, usize)> = Vec::new();
                {
                    let (data, validity) = col_vec.data_and_arrow_validity_mut();
                    let ColumnData::StringView {
                        views: dst,
                        buffers,
                    } = data
                    else {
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
                        let escaped = (span.flags & SPAN_HAS_DOUBLED_QUOTE) != 0;
                        let cell: &[u8] = if escaped {
                            unescape_doubled_quote(raw, quote, &mut state.unescape_tmp);
                            &state.unescape_tmp
                        } else {
                            raw
                        };
                        if check_utf8 && !is_valid_utf8_cell(cell, tier) {
                            if reject_errors {
                                return Err(CsvError::InvalidUtf8 { offset: span.start });
                            }
                            dst.push(StringView::EMPTY);
                            mark_null(validity, out_i);
                            continue;
                        }
                        if let Some(inline) = StringView::try_new_inline(cell) {
                            dst.push(inline);
                        } else if !escaped && has_base_backing {
                            if ctx.batch_window_ok
                                && let Some(bb) = col_src.base_buf.as_ref()
                            {
                                let bidx =
                                    *base_buf_idx.get_or_insert_with(|| buffers.push(bb.clone()));
                                dst.push(StringView::new_outline(
                                    cell,
                                    bidx,
                                    (span.start - ctx.batch_start) as u32,
                                ));
                            } else {
                                dst.push(StringView::EMPTY);
                                extra_spans.push((out_i, span.start, span.len as usize));
                            }
                        } else {
                            let off = state.col_unescape.len();
                            let next_len = off
                                .checked_add(cell.len())
                                .ok_or(CsvError::ScalarTooLarge { offset: span.start })?;
                            if next_len > i32::MAX as usize {
                                return Err(CsvError::ScalarTooLarge { offset: span.start });
                            }
                            unescape_budget.reserve(cell.len())?;
                            state
                                .col_unescape
                                .try_reserve(cell.len())
                                .map_err(|_| CsvError::OutOfMemory)?;
                            state.col_unescape.extend_from_slice(cell);
                            dst.push(StringView::EMPTY);
                            owned_cells.push((out_i, off as u32, cell.len() as u32));
                        }
                        mark_valid(validity);
                    }
                    if !state.col_unescape.is_empty() {
                        let owned = core::mem::take(&mut state.col_unescape);
                        let reserved = unescape_budget.take_reserved();
                        let bk = match (reserved > 0, col_src.budget) {
                            (true, Some(acct)) => BufferBacking::from_tracked(Arc::new(
                                TrackedBuf::with_budget(owned, reserved, Arc::clone(acct)),
                            )),
                            _ => BufferBacking::from_vec(owned),
                        };
                        let bidx = buffers.push(bk);
                        let slice = buffers.as_slice()[bidx as usize].as_slice();
                        for (out_i, off, len) in owned_cells {
                            dst[out_i] = StringView::new_outline(
                                &slice[off as usize..(off + len) as usize],
                                bidx,
                                off,
                            );
                        }
                    }
                    for (out_i, start, len) in extra_spans {
                        let (bk, slice) = if let Some(bsrc) = col_src.borrow_src {
                            let s = &bsrc[start..start + len];
                            (BufferBacking::Borrowed(s), s)
                        } else {
                            let arc = col_src.shared_arc.unwrap();
                            (
                                BufferBacking::Owned {
                                    buf: Arc::clone(arc),
                                    offset: start,
                                    len,
                                },
                                &arc.as_slice()[start..start + len],
                            )
                        };
                        let bidx = buffers.push(bk);
                        dst[out_i] = StringView::new_outline(slice, bidx, 0);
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

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_fused_prim_loop<T: Copy>(
    src: &[u8],
    spans: &[FieldSpan],
    num_needed: usize,
    slot: usize,
    quote: u8,
    reject_errors: bool,
    schema_col: usize,
    expected: LogicalType,
    use_sel: bool,
    out_rows: usize,
    sel_a: &mut Vec<u32>,
    sel_b: &mut Vec<u32>,
    sub_sel_a: &mut Vec<u32>,
    unescape_tmp: &mut Vec<u8>,
    dst: &mut Vec<T>,
    parse_fn: impl Fn(&[u8]) -> Option<T>,
    pred_fn: impl Fn(T) -> bool,
) -> Result<(), CsvError> {
    if !use_sel {
        for r in 0..out_rows {
            let span = spans[r * num_needed + slot];
            if (span.flags & SPAN_MISSING) != 0 || span.len == 0 {
                continue;
            }
            let bytes = span_bytes(src, span, quote, unescape_tmp);
            match parse_fn(bytes) {
                Some(v) => {
                    if pred_fn(v) {
                        dst.push(v);
                        sel_a.push(r as u32);
                    }
                }
                None if reject_errors => {
                    return Err(CsvError::TypeParseError {
                        offset: span.start,
                        column: schema_col,
                        expected,
                    });
                }
                None => {}
            }
        }
    } else {
        for (out_i, &r_u32) in sel_a.iter().take(out_rows).enumerate() {
            let span = spans[r_u32 as usize * num_needed + slot];
            if (span.flags & SPAN_MISSING) != 0 || span.len == 0 {
                continue;
            }
            let bytes = span_bytes(src, span, quote, unescape_tmp);
            match parse_fn(bytes) {
                Some(v) => {
                    if pred_fn(v) {
                        dst.push(v);
                        sub_sel_a.push(out_i as u32);
                        sel_b.push(r_u32);
                    }
                }
                None if reject_errors => {
                    return Err(CsvError::TypeParseError {
                        offset: span.start,
                        column: schema_col,
                        expected,
                    });
                }
                None => {}
            }
        }
    }
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_fused_int_eq_ascii<T: Copy + PartialEq>(
    src: &[u8],
    spans: &[FieldSpan],
    num_needed: usize,
    slot: usize,
    quote: u8,
    reject_errors: bool,
    schema_col: usize,
    expected: LogicalType,
    use_sel: bool,
    out_rows: usize,
    sel_a: &mut Vec<u32>,
    sel_b: &mut Vec<u32>,
    sub_sel_a: &mut Vec<u32>,
    unescape_tmp: &mut Vec<u8>,
    dst: &mut Vec<T>,
    canon: &[u8],
    target: T,
    parse_fn: impl Fn(&[u8]) -> Option<T>,
) -> Result<(), CsvError> {
    macro_rules! check_cell {
        ($span:expr, $on_hit:expr) => {{
            if ($span.flags & SPAN_MISSING) != 0 || $span.len == 0 {
                continue;
            }
            let bytes = span_bytes(src, $span, quote, unescape_tmp);
            if bytes == canon {
                dst.push(target);
                $on_hit;
                continue;
            }
            if !reject_errors
                && bytes[0] != b'+'
                && bytes[0] != b'0'
                && !(bytes[0] == b'-' && bytes.get(1) == Some(&b'0'))
            {
                continue;
            }
            match parse_fn(bytes) {
                Some(v) => {
                    if v == target {
                        dst.push(v);
                        $on_hit;
                    }
                }
                None if reject_errors => {
                    return Err(CsvError::TypeParseError {
                        offset: $span.start,
                        column: schema_col,
                        expected,
                    });
                }
                None => {}
            }
        }};
    }
    if !use_sel {
        for r in 0..out_rows {
            let span = spans[r * num_needed + slot];
            check_cell!(span, sel_a.push(r as u32));
        }
    } else {
        for (out_i, &r_u32) in sel_a.iter().take(out_rows).enumerate() {
            let span = spans[r_u32 as usize * num_needed + slot];
            check_cell!(span, {
                sub_sel_a.push(out_i as u32);
                sel_b.push(r_u32);
            });
        }
    }
    Ok(())
}

fn eval_stage_ops(
    col: &crate::model::columnar::ColumnVector<'_>,
    ops: &[PredicateOp],
    raw_len: usize,
    sel_a: &mut Vec<u32>,
    sel_b: &mut Vec<u32>,
) {
    eval_column_predicate(col, &ops[0], None, raw_len, sel_a);
    for op in &ops[1..] {
        if sel_a.is_empty() {
            break;
        }
        eval_column_predicate(col, op, Some(sel_a), raw_len, sel_b);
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

#[inline(always)]
fn raw_prefilter_field<'a>(
    src: &'a [u8],
    span: FieldSpan,
    quote: u8,
    tmp: &'a mut Vec<u8>,
) -> Option<&'a [u8]> {
    if (span.flags & SPAN_MISSING) != 0 || (span.len == 0 && (span.flags & SPAN_QUOTED) == 0) {
        return None;
    }
    Some(span_bytes(src, span, quote, tmp))
}
