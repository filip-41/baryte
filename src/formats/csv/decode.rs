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
    BATCH_SIZE, BudgetAccount, BufferBacking, ColumnData, ColumnPredicate, DynamicFilter,
    DynamicFilterSlot, LogicalType, PredicateOp, ScalarValue, ScanPredicate, SelectivityGate,
    StringView, TrackedBuf, ValidityBitmap, VectorBatch, eval_column_predicate,
};

use super::scan::{
    FieldSpan, SPAN_HAS_DOUBLED_QUOTE, SPAN_MISSING, SPAN_QUOTED, StreamBudgetGuard,
};
use super::{CsvError, CsvOptions, CsvSchema};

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
    pub(super) pred_stages: Vec<(usize, Vec<PredicateOp>)>,
    pub(super) non_pred_proj_cols: Vec<usize>,
    pub(super) raw_prefilters: Vec<Arc<dyn CsvRawPrefilter>>,
    pub(super) str_slots: Vec<usize>,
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
        let mut str_slots = Vec::new();
        for (p_idx, ty) in proj_types.iter().enumerate() {
            if matches!(ty, LogicalType::Utf8 | LogicalType::Binary) {
                let slot = proj_to_slot[p_idx];
                if !str_slots.contains(&slot) {
                    str_slots.push(slot);
                }
            }
        }
        let has_str_cols = !str_slots.is_empty();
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
            raw_prefilters: Vec::new(),
            str_slots,
            has_str_cols,
            has_utf8_cols,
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
        !self.has_utf8_cols
            || (self.schema.delimiter < 0x80
                && self.schema.quote < 0x80
                && validate_utf8_with_tier(chunk, self.tier.get()))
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
        let required_spans = BATCH_SIZE * self.num_needed;
        if state.spans.len() < required_spans {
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

        while *cursor < end {
            out.clear_for_reuse();
            let (row_count, batch_start, batch_end) = {
                let src = input.as_slice();
                if has_quotes {
                    self.scan_batch_quoted(src, cursor, end, &mut state.spans)?
                } else {
                    self.scan_batch_quote_free(src, cursor, end, &mut state.spans)?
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
                    if let Some(bsrc) = borrow_src {
                        Some(BufferBacking::Borrowed(&bsrc[batch_start..batch_end]))
                    } else {
                        shared_arc.map(|arc| BufferBacking::Owned {
                            buf: Arc::clone(arc),
                            offset: batch_start,
                            len: batch_end - batch_start,
                        })
                    }
                })
                .flatten();

            let mk_ctx = |proj_idx, use_sel, out_rows| ColParseCtx {
                proj_idx,
                use_sel,
                out_rows,
                batch_start,
                batch_window_ok,
                chunk_valid_utf8,
            };

            let mut use_sel = use_initial_sel;
            let mut cur_rows = if use_sel {
                state.sel_a.len()
            } else {
                row_count
            };

            if self.pred_stages.is_empty() {
                for proj_idx in 0..self.proj_cols.len() {
                    self.parse_column_rows(
                        src,
                        borrow_src,
                        shared_arc,
                        base_buf.as_ref(),
                        budget,
                        mk_ctx(proj_idx, use_sel, cur_rows),
                        state,
                        out,
                    )?;
                }
            } else {
                let mut empty = false;
                for stage_idx in 0..self.pred_stages.len() {
                    let (pcol, ops) = &self.pred_stages[stage_idx];
                    self.parse_column_rows(
                        src,
                        borrow_src,
                        shared_arc,
                        base_buf.as_ref(),
                        budget,
                        mk_ctx(*pcol, use_sel, cur_rows),
                        state,
                        out,
                    )?;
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
                        for (prev_col, _) in &self.pred_stages[..=stage_idx] {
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
                    self.parse_column_rows(
                        src,
                        borrow_src,
                        shared_arc,
                        base_buf.as_ref(),
                        budget,
                        mk_ctx(proj_idx, true, cur_rows),
                        state,
                        out,
                    )?;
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
                for di in deferred_dyn_indices {
                    let df = &dfs[di];
                    if df.is_always_false() {
                        out.sel = Some(Vec::new());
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
                            out.sel = Some(Vec::new());
                            break;
                        }
                        out.sel = Some(state.sel_b.clone());
                    }
                }
                if out.is_empty() {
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
                        let sp = spans[r * num_needed + slot];
                        if (sp.flags & SPAN_MISSING) != 0 || sp.len == 0 {
                            return Some(None);
                        }
                        let raw = &src[sp.start..sp.start + sp.len as usize];
                        let f = if (sp.flags & SPAN_HAS_DOUBLED_QUOTE) != 0 {
                            unescape_doubled_quote(raw, quote, unescape_tmp);
                            unescape_tmp.as_slice()
                        } else {
                            raw
                        };
                        let v = parse_i64_fast(f)?;
                        if is_i32 && i32::try_from(v).is_err() {
                            return None;
                        }
                        Some(Some(v))
                    },
                )
            } else {
                state.sel_b.clear();
                let mut defer = false;
                if has_sel {
                    for &r_u32 in &state.sel_a {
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
                } else {
                    for r in 0..row_count {
                        let field = raw_prefilter_field(
                            src,
                            state.spans[r * num_needed + slot],
                            quote,
                            &mut state.unescape_tmp,
                        );
                        match field
                            .map_or(Some(false), |f| df.try_may_match_raw_csv_field(f, col_ty))
                        {
                            Some(true) => state.sel_b.push(r as u32),
                            Some(false) => {}
                            None => {
                                defer = true;
                                break;
                            }
                        }
                    }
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
        state.sel_a.clear();
        let first = &self.raw_prefilters[0];
        let first_slot = self.proj_to_slot[first.projected_col()];
        for r in 0..row_count {
            let field = raw_prefilter_field(
                src,
                state.spans[r * num_needed + first_slot],
                quote,
                &mut state.unescape_tmp,
            );
            if first.matches_raw(field) {
                state.sel_a.push(r as u32);
            }
        }
        for pf in &self.raw_prefilters[1..] {
            if state.sel_a.is_empty() {
                return;
            }
            let slot = self.proj_to_slot[pf.projected_col()];
            state.sel_b.clear();
            for &r_u32 in &state.sel_a {
                let field = raw_prefilter_field(
                    src,
                    state.spans[r_u32 as usize * num_needed + slot],
                    quote,
                    &mut state.unescape_tmp,
                );
                if pf.matches_raw(field) {
                    state.sel_b.push(r_u32);
                }
            }
            core::mem::swap(&mut state.sel_a, &mut state.sel_b);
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

    #[allow(clippy::too_many_arguments)]
    fn parse_column_rows<'out>(
        &self,
        src: &[u8],
        borrow_src: Option<&'out [u8]>,
        shared_arc: Option<&Arc<TrackedBuf>>,
        base_buf: Option<&BufferBacking<'out>>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        ctx: ColParseCtx,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'out>,
    ) -> Result<(), CsvError> {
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
                let has_base_backing = borrow_src.is_some() || shared_arc.is_some();
                state.col_unescape.clear();
                let mut base_buf_idx: Option<u32> = None;
                let mut owned_cells: Vec<(usize, u32, u32)> = Vec::new();
                let mut extra_borrowed: Vec<(usize, &'out [u8])> = Vec::new();
                let mut extra_shared: Vec<(usize, usize, usize)> = Vec::new();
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
                        if check_utf8 && !validate_utf8_with_tier(cell, tier) {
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
                                && let Some(bb) = base_buf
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
                                if let Some(bsrc) = borrow_src {
                                    extra_borrowed.push((
                                        out_i,
                                        &bsrc[span.start..span.start + span.len as usize],
                                    ));
                                } else {
                                    extra_shared.push((out_i, span.start, span.len as usize));
                                }
                            }
                        } else {
                            let off = state.col_unescape.len();
                            if off + cell.len() > i32::MAX as usize {
                                return Err(CsvError::ScalarTooLarge { offset: span.start });
                            }
                            state.col_unescape.extend_from_slice(cell);
                            dst.push(StringView::EMPTY);
                            owned_cells.push((out_i, off as u32, cell.len() as u32));
                        }
                        mark_valid(validity);
                    }
                    if !state.col_unescape.is_empty() {
                        let owned = core::mem::take(&mut state.col_unescape);
                        let bk = BufferBacking::from_vec_with_budget(owned, budget)
                            .ok_or(CsvError::OutOfMemory)?;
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
                    for (out_i, raw) in extra_borrowed {
                        let bidx = buffers.push(BufferBacking::Borrowed(raw));
                        dst[out_i] = StringView::new_outline(raw, bidx, 0);
                    }
                    if let Some(arc) = shared_arc {
                        for (out_i, start, len) in extra_shared {
                            let bidx = buffers.push(BufferBacking::Owned {
                                buf: Arc::clone(arc),
                                offset: start,
                                len,
                            });
                            dst[out_i] = StringView::new_outline(
                                &arc.as_slice()[start..start + len],
                                bidx,
                                0,
                            );
                        }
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
