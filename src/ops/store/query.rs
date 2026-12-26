//! Query engine integration (`TableSource` + `RowLookup`) bridging `.dbsty/` snapshots into
//! [`crate::ops::query::QueryEngine`] (`#![forbid(unsafe_code)]`, `#![no_std] + alloc`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::{DynMorselSource, EngineError};
use crate::formats::sty::stats::stat_flags;
use crate::formats::sty::{StyFileMeta, StyFileSource, StyReadOptions};
use crate::host::{CancelToken, Executor, IoError, ReadAt};
use crate::lang::sql::TableSchema;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, CmpOp, ColumnPredicate, ColumnStats, DynMorselCursor, DynamicFilter,
    DynamicFilterSlot, IndexStats, LogicalType, MorselSource, OwnedBatch, PredicateOp, ScalarValue,
    ScanPredicate, SelectivityGate, TableStats, VectorBatch, apply_dynamic_filters_to_batch,
    eval_column_predicate,
};
use crate::model::sketches::UltraLogLog;
use crate::model::{SourceError, SourceErrorKind};
use crate::ops::query::{
    BatchTableSource, QueryEngine, RowCountMorselSource, RowLookup, ScanHint, TableSource,
    TextSearchHint,
};

use super::db::{DbEngine, ReadTx, SearchFilterOp, bitmap_get, set_bitmap_bit};
use super::manifest::StySegmentMeta;
use super::sidx::{CandidateDocs, SearchOptions, TrigramQuery};
use super::{CommitSeq, DbError, IndexDef, IndexId, IndexKind, TableDef, ensure};

fn db_err_to_engine(err: DbError) -> EngineError {
    match err {
        DbError::Cancelled => EngineError::Cancelled,
        DbError::OutOfMemory => EngineError::OutOfMemory,
        DbError::Io(io) => EngineError::Io(io),
        DbError::Sty(sty) => EngineError::Source(SourceError::from(sty)),
        other => {
            let kind = match &other {
                DbError::InvalidArgument(_) | DbError::SchemaMismatch(_) => {
                    SourceErrorKind::InvalidArgument
                }
                DbError::NotFound(_) | DbError::MissingLiveSegment(_) => {
                    SourceErrorKind::Io(IoError::NotFound)
                }
                _ => SourceErrorKind::Corrupt,
            };
            EngineError::Source(SourceError::new("dbsty", kind, format!("{other}")))
        }
    }
}

fn resolve_projection(
    def: &TableDef,
    projection: Option<&[usize]>,
) -> Result<(Vec<usize>, TableSchema), EngineError> {
    let n = def.columns.len();
    let cols: Vec<usize> = match projection {
        Some(proj) => {
            for &idx in proj {
                if idx >= n {
                    return Err(EngineError::ColumnOutOfBounds {
                        index: idx,
                        num_columns: n,
                    });
                }
            }
            proj.to_vec()
        }
        None => (0..n).collect(),
    };
    let schema = TableSchema::from_pairs(cols.iter().map(|&i| {
        (
            def.columns[i].name.clone(),
            def.columns[i].logical_type.clone(),
        )
    }));
    Ok((cols, schema))
}

fn rescale_decimal_exact(v: i128, src_scale: i8, dst_scale: i8) -> Option<i128> {
    let diff = i32::from(dst_scale) - i32::from(src_scale);
    if diff == 0 || v == 0 {
        Some(v)
    } else if diff > 0 {
        10i128.checked_pow(diff as u32)?.checked_mul(v)
    } else {
        let f = 10i128.checked_pow((-diff) as u32)?;
        (v % f == 0).then_some(v / f)
    }
}

/// Losslessly coerces a filter literal into `target` for exact `ByteComparable` PK probing.
/// Rejects `Float64(NaN)` (SQL 3VL), lossy `Decimal` rescaling, and mismatched `Timestamp64`
/// timezones or fractional truncation so callers fall back to full SQL 3VL evaluation.
fn coerce_pk_scalar(val: &ScalarValue, target: &LogicalType) -> Option<ScalarValue> {
    if val.is_null_or_absent() {
        return None;
    }
    use LogicalType as LT;
    use ScalarValue as SV;
    match (target.unwrap_dict(), val) {
        (LT::Float64, SV::Float64(f)) => (!f.is_nan()).then_some(SV::Float64(*f)),
        (LT::Bool, SV::Bool(_))
        | (LT::Int32, SV::Int32(_))
        | (LT::Int64, SV::Int64(_))
        | (LT::UInt64, SV::UInt64(_))
        | (LT::Date32, SV::Date32(_))
        | (LT::Utf8, SV::Utf8(_))
        | (LT::Binary, SV::Binary(_)) => Some(val.clone()),
        (
            LT::Timestamp64 { unit, tz_id },
            SV::Timestamp64 {
                ticks,
                unit: su,
                tz_id: stz,
            },
        ) if stz == tz_id => {
            let (st, dt, t) = (su.ticks_per_sec(), unit.ticks_per_sec(), i128::from(*ticks));
            let sc = if dt >= st {
                t.checked_mul(dt / st)?
            } else {
                let f = st / dt;
                (t % f == 0).then_some(t / f)?
            };
            Some(SV::Timestamp64 {
                ticks: i64::try_from(sc).ok()?,
                tz_id: *tz_id,
                unit: *unit,
            })
        }
        (LT::Decimal { precision, scale }, v) => {
            let (raw, ss) = match *v {
                SV::Decimal128 {
                    value, scale: ss, ..
                } => (value, ss),
                SV::Int32(n) => (i128::from(n), 0),
                SV::Int64(n) => (i128::from(n), 0),
                SV::UInt64(n) => (i128::from(n), 0),
                SV::Int128(n) => (n, 0),
                _ => return None,
            };
            Some(SV::Decimal128 {
                value: rescale_decimal_exact(raw, ss, *scale)?,
                precision: *precision,
                scale: *scale,
            })
        }
        (LT::Int32 | LT::Int64 | LT::UInt64, SV::Int32(_) | SV::Int64(_) | SV::UInt64(_)) => {
            let v: i128 = match *val {
                SV::Int32(n) => i128::from(n),
                SV::Int64(n) => i128::from(n),
                SV::UInt64(n) => i128::from(n),
                _ => unreachable!(),
            };
            match target.unwrap_dict() {
                LT::Int32 => i32::try_from(v).ok().map(SV::Int32),
                LT::Int64 => i64::try_from(v).ok().map(SV::Int64),
                LT::UInt64 => u64::try_from(v).ok().map(SV::UInt64),
                _ => None,
            }
        }
        _ => None,
    }
}

fn rows_to_batches(
    rows: &[Vec<ScalarValue>],
    out_schema: &TableSchema,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let tys: Vec<_> = out_schema
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    super::db::rows_to_batches(rows, &tys).map_err(db_err_to_engine)
}

#[derive(Clone)]
struct CachedSegment {
    meta_entry: StySegmentMeta,
    reader: Arc<dyn ReadAt>,
    sty_meta: Arc<StyFileMeta>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CleanMode {
    MvccMerged,
    StyWithDelta,
    ExactEmpty,
    SingleCleanSty(u64),
}

#[derive(Default)]
struct BitmapWorkerState {
    inner: <StyFileSource as MorselSource<'static>>::WorkerState,
    sel: Vec<u32>,
    dyn_gen: u64,
    dyn_filters: Option<Arc<[Arc<DynamicFilter>]>>,
    dyn_pred: Option<Arc<ColumnPredicate>>,
    dyn_gates: Vec<SelectivityGate>,
}

struct BitmapFilterMorselSource {
    inner: StyFileSource,
    meta: Arc<StyFileMeta>,
    excluded: Vec<u8>,
    predicates: Vec<ScanPredicate>,
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
}

impl BitmapFilterMorselSource {
    fn has_any_excluded(&self, base_ord: usize, len: usize) -> bool {
        if len == 0 || self.excluded.is_empty() {
            return false;
        }
        let first_byte = base_ord / 8;
        if first_byte >= self.excluded.len() {
            return false;
        }
        let last_byte = (base_ord + len - 1) / 8;
        let end = (last_byte + 1).min(self.excluded.len());
        self.excluded[first_byte..end].iter().any(|&b| b != 0)
    }
}

impl MorselSource<'static> for BitmapFilterMorselSource {
    type Morsel = <StyFileSource as MorselSource<'static>>::Morsel;
    type WorkerState = BitmapWorkerState;

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        MorselSource::schema(&self.inner)
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        MorselSource::suggested_parallelism(&self.inner)
    }
    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        if self
            .dynamic_filter
            .as_ref()
            .is_some_and(|s| s.is_always_false())
        {
            return None;
        }
        self.inner.claim_morsel()
    }
    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        BitmapWorkerState {
            inner: self.inner.new_worker_state(),
            ..BitmapWorkerState::default()
        }
    }
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        st: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        while self.inner.next_batch(morsel, &mut st.inner, out, cancel)? {
            let si = (out.batch_seq >> 24) as usize;
            let sub = (out.batch_seq & 0xFF_FFFF) as usize;
            let base = self.meta.stripe_first_row(si).unwrap_or(0) as usize + sub * BATCH_SIZE;
            if self.has_any_excluded(base, out.raw_len) {
                st.sel.clear();
                for r in 0..out.raw_len {
                    if !bitmap_get(&self.excluded, base + r) {
                        st.sel.push(r as u32);
                    }
                }
                if st.sel.is_empty() {
                    continue;
                }
                if st.sel.len() < out.raw_len {
                    out.apply_selection(st.sel.clone());
                }
            }
            for sp in &self.predicates {
                if let Some(col) = out.columns.get(sp.col) {
                    eval_column_predicate(
                        col,
                        &sp.op,
                        out.sel.as_deref(),
                        out.raw_len,
                        &mut st.sel,
                    );
                    out.apply_selection(st.sel.clone());
                    if out.is_empty() {
                        break;
                    }
                }
            }
            if out.is_empty() {
                continue;
            }
            if let Some(slot) = self.dynamic_filter.as_deref() {
                if slot.is_always_false() {
                    continue;
                }
                let g = slot.generation();
                if g != 0 {
                    if g != st.dyn_gen {
                        (st.dyn_filters, st.dyn_pred, st.dyn_gen) =
                            (slot.filters_snapshot(), slot.snapshot(), g);
                        st.dyn_gates.clear();
                    }
                    if let Some(ref filters) = st.dyn_filters {
                        apply_dynamic_filters_to_batch(
                            filters,
                            out,
                            &mut st.sel,
                            &mut st.dyn_gates,
                        );
                    } else if let Some(ref pred) = st.dyn_pred {
                        for sp in pred.predicates() {
                            if let Some(col) = out.columns.get(sp.col) {
                                eval_column_predicate(
                                    col,
                                    &sp.op,
                                    out.sel.as_deref(),
                                    out.raw_len,
                                    &mut st.sel,
                                );
                                out.apply_selection(st.sel.clone());
                                if out.is_empty() {
                                    break;
                                }
                            }
                        }
                    }
                }
                if out.is_empty() {
                    continue;
                }
            }
            return Ok(true);
        }
        Ok(false)
    }
}

struct ConcatMorselSource {
    schema: Vec<LogicalType>,
    sources: Vec<Box<dyn DynMorselSource<'static>>>,
}

impl ConcatMorselSource {
    fn new(schema: &TableSchema, sources: Vec<Box<dyn DynMorselSource<'static>>>) -> Self {
        Self {
            schema: schema
                .columns
                .iter()
                .map(|c| c.logical_type.clone())
                .collect(),
            sources,
        }
    }
}

struct ConcatCursor<'a> {
    sources: &'a [Box<dyn DynMorselSource<'static>>],
    idx: usize,
    cur: Option<Box<dyn DynMorselCursor<'static> + 'a>>,
}

impl DynMorselCursor<'static> for ConcatCursor<'_> {
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        loop {
            if self.cur.is_none() {
                if self.idx >= self.sources.len() {
                    return Ok(false);
                }
                self.cur = Some(self.sources[self.idx].new_cursor());
            }
            if let Some(c) = self.cur.as_mut()
                && c.next_batch(out, cancel)?
            {
                out.batch_seq = ((self.idx as u64) << 40) | (out.batch_seq & 0xFF_FFFF_FFFF);
                return Ok(true);
            }
            self.cur = None;
            self.idx += 1;
        }
    }
}

impl DynMorselSource<'static> for ConcatMorselSource {
    fn schema(&self) -> &[LogicalType] {
        &self.schema
    }
    fn suggested_parallelism(&self) -> usize {
        self.sources
            .iter()
            .map(|s| s.suggested_parallelism())
            .sum::<usize>()
            .max(1)
    }
    fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'static> + 'a>
    where
        'static: 'a,
    {
        Box::new(ConcatCursor {
            sources: &self.sources,
            idx: 0,
            cur: None,
        })
    }
}

/// [`TableSource`] and [`RowLookup`] adapter over a `.dbsty/` table pinned to a Snapshot
/// Isolation [`ReadTx`].
pub struct DbTableSource {
    tx: Arc<ReadTx>,
    def: TableDef,
    indexes: Vec<IndexDef>,
    table_schema: TableSchema,
    segments: Vec<CachedSegment>,
    clean_mode: CleanMode,
    row_hint: Option<usize>,
    stats: Option<TableStats>,
}

impl DbTableSource {
    /// Opens a [`DbTableSource`] for `table` by pinning a fresh Snapshot Isolation [`ReadTx`] on
    /// `db`.
    pub fn new(db: Arc<DbEngine>, table: &str) -> Result<Self, DbError> {
        Self::from_read_tx(Arc::new(db.begin_read()?), table)
    }

    /// Opens a [`DbTableSource`] for `table` sharing an already-pinned [`ReadTx`] snapshot.
    pub fn from_read_tx(tx: Arc<ReadTx>, table: &str) -> Result<Self, DbError> {
        let def = tx
            .table_def(table)
            .ok_or_else(|| DbError::NotFound(String::from(table)))?;
        let table_schema = TableSchema::from_pairs(
            def.columns
                .iter()
                .map(|c| (c.name.clone(), c.logical_type.clone())),
        );
        let segments: Vec<CachedSegment> = tx
            .table_cached_segments(def.table_id)?
            .into_iter()
            .map(|(meta_entry, reader, sty_meta)| CachedSegment {
                meta_entry,
                reader,
                sty_meta,
            })
            .collect();

        // Derive CleanMode strictly from immutable `tx.view` snapshot state (never live status).
        let (has_mem, has_vlogs, live_rows_est) = tx.table_clean_info(def.table_id);
        let read_seq = tx.read_seq();
        let clean_mode = if !has_mem && !has_vlogs && segments.is_empty() {
            CleanMode::ExactEmpty
        } else if !has_mem
            && !has_vlogs
            && segments.len() == 1
            && segments[0].meta_entry.max_seq <= read_seq
            && segments[0]
                .meta_entry
                .deleted_bitmap
                .iter()
                .all(|&b| b == 0)
        {
            CleanMode::SingleCleanSty(segments[0].sty_meta.row_count())
        } else if tx.can_stream_sty_delta(def.table_id) {
            CleanMode::StyWithDelta
        } else {
            CleanMode::MvccMerged
        };

        let seg_row_sum: u64 = segments
            .iter()
            .map(|s| s.sty_meta.row_count())
            .fold(0u64, u64::saturating_add);
        let row_hint = match clean_mode {
            CleanMode::ExactEmpty => Some(0),
            CleanMode::SingleCleanSty(rc) => usize::try_from(rc).ok(),
            CleanMode::StyWithDelta | CleanMode::MvccMerged => {
                usize::try_from(if seg_row_sum > 0 {
                    seg_row_sum
                } else {
                    live_rows_est
                })
                .ok()
            }
        };
        let indexes = tx.table_indexes(def.table_id);
        let stats = aggregate_table_stats(
            &def,
            &indexes,
            &segments,
            clean_mode,
            seg_row_sum,
            live_rows_est,
        );

        Ok(Self {
            tx,
            def,
            indexes,
            table_schema,
            segments,
            clean_mode,
            row_hint,
            stats,
        })
    }

    /// Returns the MVCC [`CommitSeq`] pinned by this source's snapshot.
    #[inline]
    #[must_use]
    pub fn snapshot_seq(&self) -> CommitSeq {
        self.tx.read_seq()
    }

    /// Returns the underlying catalog [`TableDef`].
    #[inline]
    #[must_use]
    pub const fn table_def(&self) -> &TableDef {
        &self.def
    }

    fn extract_cols_lookup(
        &self,
        cols: &[usize],
        proj: Option<&[usize]>,
        preds: &[ScanPredicate],
        hint: Option<&ScanHint>,
    ) -> Option<Vec<ScalarValue>> {
        (!cols.is_empty()).then_some(())?;
        cols.iter()
            .map(|&ci| {
                let ty = &self.def.columns[ci].logical_type;
                hint.and_then(|h| h.point_lookup.as_ref())
                    .filter(|(hc, _)| *hc == ci)
                    .and_then(|(_, hv)| coerce_pk_scalar(hv, ty))
                    .or_else(|| {
                        preds.iter().find_map(|sp| {
                            let orig = proj.map_or(Some(sp.col), |p| p.get(sp.col).copied());
                            match &sp.op {
                                PredicateOp::Cmp(CmpOp::Eq, v) if orig == Some(ci) => {
                                    coerce_pk_scalar(v, ty)
                                }
                                _ => None,
                            }
                        })
                    })
            })
            .collect()
    }

    fn extract_sec_index_lookup(
        &self,
        proj: Option<&[usize]>,
        preds: &[ScanPredicate],
        hint: Option<&ScanHint>,
    ) -> Option<(&str, Vec<ScalarValue>)> {
        self.indexes
            .iter()
            .filter(|i| matches!(i.kind, IndexKind::Unique | IndexKind::Secondary))
            .filter_map(|i| {
                let vals = self.extract_cols_lookup(&i.cols, proj, preds, hint)?;
                Some((
                    (i.kind == IndexKind::Unique, i.cols.len()),
                    (i.name.as_str(), vals),
                ))
            })
            .max_by_key(|(p, _)| *p)
            .map(|(_, r)| r)
    }

    fn fetch_lookup_batches(
        &self,
        idx_name: Option<&str>,
        vals: &[ScalarValue],
        proj: &[usize],
        schema: &TableSchema,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let rows: Vec<_> = match idx_name {
            None => self
                .tx
                .get_projected(&self.def.name, vals, Some(proj))
                .map_err(db_err_to_engine)?
                .into_iter()
                .collect(),
            Some(name) => self
                .tx
                .get_by_index_projected(&self.def.name, name, vals, Some(proj))
                .map_err(db_err_to_engine)?,
        };
        rows_to_batches(&rows, schema)
    }

    fn extract_text_filters(&self, hint: Option<&ScanHint>) -> Vec<(IndexId, SearchFilterOp)> {
        let Some(h) = hint else {
            return Vec::new();
        };
        h.text_hints
            .iter()
            .filter_map(|(ci, th)| {
                let idx = self
                    .indexes
                    .iter()
                    .filter(|i| i.kind == IndexKind::Search && i.cols.contains(ci))
                    .min_by_key(|i| i.cols.len())?;
                let op = match th {
                    TextSearchHint::FullText(q) => SearchFilterOp::FullText {
                        query: q.clone(),
                        col_name: (idx.cols.len() > 1).then(|| self.def.columns[*ci].name.clone()),
                    },
                    other => {
                        let q = match other {
                            TextSearchHint::Like {
                                pattern,
                                case_insensitive,
                            } => TrigramQuery::from_like_mode(pattern, None, *case_insensitive),
                            TextSearchHint::Contains(lit) => TrigramQuery::from_contains(lit),
                            TextSearchHint::Regex(pat) => TrigramQuery::from_regex(pat),
                            TextSearchHint::FullText(_) => unreachable!(),
                        };
                        (!matches!(q, TrigramQuery::All)).then_some(SearchFilterOp::Trigram(q))?
                    }
                };
                Some((idx.index_id, op))
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn open_internal(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        hint: Option<&ScanHint>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let (proj_cols, out_schema) = resolve_projection(&self.def, projection)?;
        if proj_cols.is_empty()
            && predicates.is_empty()
            && dynamic_filter.is_none()
            && hint.is_none_or(|h| h.point_lookup.is_none() && h.text_hints.is_empty())
        {
            let total = match self.exact_row_count() {
                Some(rc) => rc,
                None => self
                    .tx
                    .count_visible_rows(&self.def.name, cancel)
                    .map_err(db_err_to_engine)?,
            };
            let rows = hint
                .and_then(|h| h.limit)
                .map_or(total, |l| total.min(l as u64));
            return Ok(Box::new(RowCountMorselSource::new("dbsty", rows)));
        }
        let lookup = self
            .extract_cols_lookup(&self.def.pk_cols, projection, predicates, hint)
            .map(|v| (None, v))
            .or_else(|| {
                self.extract_sec_index_lookup(projection, predicates, hint)
                    .map(|(n, v)| (Some(n), v))
            });
        let text_filters = if lookup.is_none() {
            self.extract_text_filters(hint)
        } else {
            Vec::new()
        };
        if matches!(self.clean_mode, CleanMode::SingleCleanSty(_))
            && lookup.is_none()
            && let Some(seg) = self.segments.first()
        {
            if !text_filters.is_empty() {
                match self
                    .tx
                    .eval_seg_text_filters(seg.meta_entry.seg_id, &text_filters)
                    .map_err(db_err_to_engine)?
                {
                    Some(c) if c.is_empty() => {
                        return BatchTableSource::new(out_schema, Vec::new()).open_source(
                            None,
                            &[],
                            None,
                            budget,
                            exec,
                            cancel,
                        );
                    }
                    Some(CandidateDocs::Docs(ords)) => {
                        let batches = self
                            .tx
                            .fetch_sty_ordinals(
                                seg.meta_entry.seg_id,
                                &ords,
                                &proj_cols,
                                budget.clone(),
                                cancel,
                            )
                            .map_err(db_err_to_engine)?;
                        return BatchTableSource::new(out_schema, batches).open_source(
                            None,
                            predicates,
                            dynamic_filter,
                            budget,
                            exec,
                            cancel,
                        );
                    }
                    _ => {}
                }
            }
            let opts = StyReadOptions {
                projection: Some(proj_cols),
                predicates: predicates.to_vec(),
                budget,
                dynamic_filter,
                ..Default::default()
            };
            return Ok(Box::new(
                StyFileSource::with_meta(Arc::clone(&seg.reader), Arc::clone(&seg.sty_meta), opts)
                    .map_err(|e| EngineError::Source(SourceError::from(e)))?,
            ));
        }
        if self.clean_mode == CleanMode::StyWithDelta && lookup.is_none() && text_filters.is_empty()
        {
            let mut plan = self
                .tx
                .collect_sty_delta(self.def.table_id, cancel)
                .map_err(db_err_to_engine)?;
            let mut sources: Vec<Box<dyn DynMorselSource<'static>>> =
                Vec::with_capacity(self.segments.len() + 1);
            for seg in &self.segments {
                let extra = plan
                    .shadowed_by_seg
                    .remove(&seg.meta_entry.seg_id)
                    .unwrap_or_default();
                let has_del = seg.meta_entry.deleted_bitmap.iter().any(|&b| b != 0);
                if !has_del && extra.is_empty() {
                    let opts = StyReadOptions {
                        projection: Some(proj_cols.clone()),
                        predicates: predicates.to_vec(),
                        budget: budget.clone(),
                        dynamic_filter: dynamic_filter.clone(),
                        ..Default::default()
                    };
                    sources.push(Box::new(
                        StyFileSource::with_meta(
                            Arc::clone(&seg.reader),
                            Arc::clone(&seg.sty_meta),
                            opts,
                        )
                        .map_err(|e| EngineError::Source(SourceError::from(e)))?,
                    ));
                } else {
                    let mut excluded = seg.meta_entry.deleted_bitmap.clone();
                    for ord in extra {
                        set_bitmap_bit(&mut excluded, ord as usize);
                    }
                    let opts = StyReadOptions {
                        projection: Some(proj_cols.clone()),
                        budget: budget.clone(),
                        ..Default::default()
                    };
                    let inner = StyFileSource::with_meta(
                        Arc::clone(&seg.reader),
                        Arc::clone(&seg.sty_meta),
                        opts,
                    )
                    .map_err(|e| EngineError::Source(SourceError::from(e)))?;
                    sources.push(Box::new(BitmapFilterMorselSource {
                        inner,
                        meta: Arc::clone(&seg.sty_meta),
                        excluded,
                        predicates: predicates.to_vec(),
                        dynamic_filter: dynamic_filter.clone(),
                    }));
                }
            }
            if !plan.mem_live.is_empty() {
                let mem_batches = self
                    .tx
                    .materialize_mem_delta_batches(&self.def, plan.mem_live, &proj_cols, cancel)
                    .map_err(db_err_to_engine)?;
                if !mem_batches.is_empty() {
                    sources.push(
                        BatchTableSource::new(out_schema.clone(), mem_batches).open_source(
                            None,
                            predicates,
                            dynamic_filter,
                            budget,
                            exec,
                            cancel,
                        )?,
                    );
                }
            }
            return match sources.len() {
                0 => BatchTableSource::new(out_schema, Vec::new()).open_source(
                    None,
                    &[],
                    None,
                    None,
                    exec,
                    cancel,
                ),
                1 => Ok(sources.pop().unwrap()),
                _ => Ok(Box::new(ConcatMorselSource::new(&out_schema, sources))),
            };
        }
        let (batches, preds, dyn_f) = if self.clean_mode == CleanMode::ExactEmpty {
            (Vec::new(), &[][..], None)
        } else if let Some((idx, vals)) = lookup {
            (
                self.fetch_lookup_batches(idx, &vals, &proj_cols, &out_schema)?,
                predicates,
                dynamic_filter,
            )
        } else if !text_filters.is_empty() {
            let b = self
                .tx
                .scan_table_text_prefiltered(&self.def.name, &proj_cols, &text_filters, cancel)
                .map_err(db_err_to_engine)?;
            (b, predicates, dynamic_filter)
        } else {
            let b = self
                .tx
                .scan_table(&self.def.name, projection, cancel)
                .map_err(db_err_to_engine)?;
            (b, predicates, dynamic_filter)
        };
        BatchTableSource::new(out_schema, batches)
            .open_source(None, preds, dyn_f, budget, exec, cancel)
    }
}

impl RowLookup for DbTableSource {
    fn lookup_rows(
        &self,
        key_col: usize,
        key: &ScalarValue,
        projection: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if key_col >= self.def.columns.len() {
            return Err(EngineError::ColumnOutOfBounds {
                index: key_col,
                num_columns: self.def.columns.len(),
            });
        }
        let (proj_cols, out_schema) = resolve_projection(&self.def, projection)?;
        if key.is_null_or_absent() || matches!(key, ScalarValue::Float64(f) if f.is_nan()) {
            return Ok(Vec::new());
        }

        if let Some(coerced) = coerce_pk_scalar(key, &self.def.columns[key_col].logical_type) {
            if self.def.pk_cols == [key_col] {
                return self.fetch_lookup_batches(None, &[coerced], &proj_cols, &out_schema);
            }
            if let Some(idx) = self
                .indexes
                .iter()
                .filter(|i| {
                    matches!(i.kind, IndexKind::Unique | IndexKind::Secondary)
                        && i.cols == [key_col]
                })
                .min_by_key(|i| u8::from(i.kind != IndexKind::Unique))
            {
                return self.fetch_lookup_batches(
                    Some(&idx.name),
                    &[coerced],
                    &proj_cols,
                    &out_schema,
                );
            }
        }

        let mut scan_cols = proj_cols.clone();
        let pred_pos = scan_cols
            .iter()
            .position(|&c| c == key_col)
            .unwrap_or_else(|| {
                scan_cols.push(key_col);
                scan_cols.len() - 1
            });
        let extra_col = scan_cols.len() > proj_cols.len();
        let op = PredicateOp::Cmp(CmpOp::Eq, key.clone());
        let batches = self
            .tx
            .scan_table(&self.def.name, Some(&scan_cols), cancel)
            .map_err(db_err_to_engine)?;
        let (mut out, mut sel) = (Vec::new(), Vec::new());
        for mut b in batches {
            if let Some(col) = b.columns.get(pred_pos) {
                eval_column_predicate(col, &op, b.sel.as_deref(), b.raw_len, &mut sel);
                b.apply_selection(sel.clone());
            }
            if !b.is_empty() {
                if extra_col {
                    b.columns.pop();
                }
                out.push(b);
            }
        }
        Ok(out)
    }
}

impl TableSource for DbTableSource {
    fn table_schema(&self) -> TableSchema {
        self.table_schema.clone()
    }
    fn row_count_hint(&self) -> Option<usize> {
        self.row_hint
    }
    fn exact_row_count(&self) -> Option<u64> {
        match self.clean_mode {
            CleanMode::ExactEmpty => Some(0),
            CleanMode::SingleCleanSty(rc) => Some(rc),
            CleanMode::StyWithDelta | CleanMode::MvccMerged => None,
        }
    }
    fn table_stats(&self) -> Option<TableStats> {
        self.stats.clone()
    }
    fn row_lookup(&self) -> Option<&dyn RowLookup> {
        Some(self)
    }
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        self.open_internal(
            projection,
            predicates,
            dynamic_filter,
            budget,
            None,
            exec,
            cancel,
        )
    }
    fn open_source_with_hint(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        hint: &ScanHint,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        self.open_internal(
            projection,
            predicates,
            dynamic_filter,
            budget,
            Some(hint),
            exec,
            cancel,
        )
    }
}

impl DbEngine {
    /// Opens a [`DbTableSource`] for `name` pinned to a fresh Snapshot Isolation read transaction.
    pub fn table_source(self: &Arc<Self>, name: &str) -> Result<DbTableSource, DbError> {
        DbTableSource::new(Arc::clone(self), name)
    }
}

impl ReadTx {
    /// Opens a [`DbTableSource`] for `name` pinned to this read transaction's exact snapshot.
    pub fn table_source(self: &Arc<Self>, name: &str) -> Result<DbTableSource, DbError> {
        DbTableSource::from_read_tx(Arc::clone(self), name)
    }

    /// Runs a ranked BM25F full-text search against `index_name` on `table` and wraps the hits
    /// as a [`BatchTableSource`] with schema `[...table_cols, _score: Float64]`.
    pub fn search_source(
        &self,
        table: &str,
        index_name: &str,
        query: &str,
        opts: &SearchOptions,
    ) -> Result<BatchTableSource, DbError> {
        let def = self
            .table_def(table)
            .ok_or_else(|| DbError::NotFound(String::from(table)))?;
        ensure!(
            !def.columns.iter().any(|c| c.name == "_score"),
            DbError::InvalidArgument("table already has a `_score` column")
        );
        let hits = self.search(table, index_name, query, opts)?;
        let mut cols: Vec<(String, LogicalType)> = def
            .columns
            .iter()
            .map(|c| (c.name.clone(), c.logical_type.clone()))
            .collect();
        cols.push((String::from("_score"), LogicalType::Float64));
        let tys: Vec<_> = cols.iter().map(|(_, t)| t.clone()).collect();
        let rows: Vec<Vec<ScalarValue>> = hits
            .into_iter()
            .map(|mut h| {
                h.row.push(ScalarValue::Float64(h.score));
                h.row
            })
            .collect();
        let batches = super::db::rows_to_batches(&rows, &tys)?;
        Ok(BatchTableSource::new(
            TableSchema::from_pairs(cols),
            batches,
        ))
    }
}

/// Attaches every visible catalog table in `db` to `engine` by name, pinning a single shared
/// Snapshot Isolation [`ReadTx`] across all attached tables.
pub fn attach_db_tables(
    mut engine: QueryEngine,
    db: Arc<DbEngine>,
) -> Result<QueryEngine, DbError> {
    let tx = Arc::new(db.begin_read()?);
    let tables = tx.tables();
    let single = tables.len() == 1;
    for def in tables {
        let src: Arc<dyn TableSource> =
            Arc::new(DbTableSource::from_read_tx(Arc::clone(&tx), &def.name)?);
        if single {
            engine = engine.with_primary(Arc::clone(&src));
        }
        engine = engine.with_table(&def.name, src);
    }
    Ok(engine)
}

fn aggregate_table_stats(
    def: &TableDef,
    table_indexes: &[IndexDef],
    segments: &[CachedSegment],
    mode: CleanMode,
    seg_rows: u64,
    live_rows_est: u64,
) -> Option<TableStats> {
    let indexes: Vec<_> = table_indexes
        .iter()
        .filter(|i| matches!(i.kind, IndexKind::Unique | IndexKind::Secondary))
        .map(|i| IndexStats {
            name: i.name.clone(),
            cols: i.cols.clone(),
            unique: i.kind == IndexKind::Unique,
        })
        .collect();
    if mode == CleanMode::ExactEmpty || (segments.is_empty() && !indexes.is_empty()) {
        return Some(TableStats {
            row_count: if mode == CleanMode::ExactEmpty {
                0
            } else {
                live_rows_est
            },
            columns: vec![ColumnStats::default(); def.columns.len()],
            indexes,
            ..TableStats::default()
        });
    }
    if segments.is_empty() {
        return None;
    }
    let clean_single = matches!(mode, CleanMode::SingleCleanSty(_));
    let columns = def
        .columns
        .iter()
        .enumerate()
        .map(|(ci, col)| {
            let (min, max, null_count) =
                if clean_single && let Some(zm) = segments[0].sty_meta.column_zone_map(ci) {
                    let (lo, hi) = zm
                        .to_min_max_scalars(&col.logical_type, segments[0].sty_meta.string_pool());
                    (lo, hi, Some(zm.null_count))
                } else {
                    (None, None, None)
                };
            let (mut merged_ull, mut exact_single, mut est_max) =
                (None::<UltraLogLog>, None, None::<u64>);
            for seg in segments {
                if let Some(zm) = seg.sty_meta.column_zone_map(ci)
                    && zm.distinct_count_exact_or_est != u32::MAX
                {
                    let v = u64::from(zm.distinct_count_exact_or_est);
                    if (zm.stat_flags & stat_flags::EXACT_NDV) != 0 && segments.len() == 1 {
                        exact_single = Some(v);
                    }
                    est_max = Some(est_max.map_or(v, |mx| mx.max(v)));
                }
                if let Some(ull) = seg.sty_meta.column_ull_sketch(ci) {
                    match merged_ull.as_mut() {
                        Some(a) => a.merge(&ull),
                        None => merged_ull = Some(ull),
                    }
                }
            }
            let ndv = exact_single
                .or_else(|| merged_ull.as_ref().map(|u| u.estimate_i64().max(0) as u64))
                .or(est_max);
            ColumnStats {
                ndv,
                null_count,
                min,
                max,
            }
        })
        .collect();
    Some(TableStats {
        row_count: match mode {
            CleanMode::SingleCleanSty(rc) => rc,
            _ => seg_rows,
        },
        columns,
        indexes,
        ..TableStats::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::NeverCancel;
    use crate::model::columnar::TimeUnit;
    use crate::model::columnar::VectorBatch;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use crate::ops::store::{ColumnSpec, DbOptions};

    fn test_opts() -> DbOptions {
        let mut o = DbOptions::read_write();
        o.page_size_exp = 12;
        o.auto_maintenance_mult = 0;
        o
    }

    fn cols_users() -> Vec<ColumnSpec> {
        vec![
            ColumnSpec {
                name: String::from("id"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("name"),
                logical_type: LogicalType::Utf8,
                nullable: true,
            },
            ColumnSpec {
                name: String::from("dept"),
                logical_type: LogicalType::Utf8,
                nullable: true,
            },
        ]
    }

    fn cols_orders() -> Vec<ColumnSpec> {
        vec![
            ColumnSpec {
                name: String::from("oid"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("uid"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("total"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
        ]
    }

    #[test]
    fn db_table_source_clean_sty_fast_path_point_lookup_and_stats() {
        let vfs = Arc::new(MemStoreVfs::new());
        let db = DbEngine::open(vfs, test_opts()).unwrap();

        let mut w = db.begin_write().unwrap();
        w.create_table("users", cols_users(), vec![0]).unwrap();
        for i in 1..=20i64 {
            w.put(
                "users",
                vec![
                    ScalarValue::Int64(i),
                    ScalarValue::Utf8(format!("u{i}")),
                    ScalarValue::Utf8(String::from(if (i & 1) == 0 { "eng" } else { "ops" })),
                ],
            )
            .unwrap();
        }
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        let src = Arc::new(db.table_source("users").unwrap());
        assert_eq!(src.exact_row_count(), Some(20));
        let stats = src.table_stats().unwrap();
        assert_eq!(stats.row_count, 20);
        assert_eq!(stats.columns[0].min, Some(ScalarValue::Int64(1)));
        assert_eq!(stats.columns[0].max, Some(ScalarValue::Int64(20)));
        assert_eq!(stats.columns[0].null_count, Some(0));

        // Writing to ANOTHER table must NOT break `users` SingleCleanSty fast path!
        let mut w2 = db.begin_write().unwrap();
        w2.create_table("orders", cols_orders(), vec![0]).unwrap();
        w2.put(
            "orders",
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Int64(1),
                ScalarValue::Int64(100),
            ],
        )
        .unwrap();
        w2.commit().unwrap();
        assert_eq!(
            db.table_source("users").unwrap().exact_row_count(),
            Some(20)
        );

        let rl = src.row_lookup().unwrap();
        let hit = rl
            .lookup_rows(0, &ScalarValue::Int64(7), Some(&[1, 2]), &NeverCancel)
            .unwrap();
        assert_eq!(hit.len(), 1);
        assert_eq!(
            hit[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Utf8(String::from("u7"))
        );
        assert_eq!(
            hit[0].columns[1].slice_row_typed_scalar(0),
            ScalarValue::Utf8(String::from("ops"))
        );
        assert!(
            rl.lookup_rows(0, &ScalarValue::Int64(999), None, &NeverCancel)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn snapshot_pinned_before_flush_does_not_misclassify_exact_empty() {
        let vfs = Arc::new(MemStoreVfs::new());
        let db = DbEngine::open(vfs, test_opts()).unwrap();

        let mut w = db.begin_write().unwrap();
        w.create_table("users", cols_users(), vec![0]).unwrap();
        w.put(
            "users",
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Utf8(String::from("alice")),
                ScalarValue::Utf8(String::from("eng")),
            ],
        )
        .unwrap();
        w.commit().unwrap();

        // Pin ReadTx BEFORE flush (mem_layers non-empty, segments empty), then flush.
        let tx = Arc::new(db.begin_read().unwrap());
        db.flush_and_checkpoint().unwrap();

        // Opening DbTableSource on the pinned ReadTx MUST NOT return ExactEmpty (0 rows)!
        let src = Arc::new(tx.table_source("users").unwrap());
        assert_ne!(src.exact_row_count(), Some(0));
        let engine = QueryEngine::new().with_table("users", src);
        let res = engine
            .query_sql_serial("SELECT COUNT(*) FROM users")
            .unwrap()
            .rows();
        assert_eq!(res, vec![vec![ScalarValue::Int64(1)]]);
    }

    #[test]
    fn pk_lookup_coercion_decimal_scale_timestamp_unit_and_nan() {
        let vfs = Arc::new(MemStoreVfs::new());
        let db = DbEngine::open(vfs, test_opts()).unwrap();
        let mut w = db.begin_write().unwrap();
        w.create_table(
            "dec_t",
            vec![
                ColumnSpec {
                    name: String::from("d"),
                    logical_type: LogicalType::Decimal {
                        precision: 10,
                        scale: 2,
                    },
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("v"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
            ],
            vec![0],
        )
        .unwrap();
        w.put(
            "dec_t",
            vec![
                ScalarValue::Decimal128 {
                    value: 1234,
                    precision: 10,
                    scale: 2,
                },
                ScalarValue::Int64(42),
            ],
        )
        .unwrap();
        w.create_table(
            "ts_t",
            vec![
                ColumnSpec {
                    name: String::from("ts"),
                    logical_type: LogicalType::Timestamp64 {
                        unit: TimeUnit::Millisecond,
                        tz_id: 0,
                    },
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("v"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
            ],
            vec![0],
        )
        .unwrap();
        w.put(
            "ts_t",
            vec![
                ScalarValue::Timestamp64 {
                    ticks: 5_000,
                    tz_id: 0,
                    unit: TimeUnit::Millisecond,
                },
                ScalarValue::Int64(99),
            ],
        )
        .unwrap();
        w.create_table(
            "flt_t",
            vec![
                ColumnSpec {
                    name: String::from("f"),
                    logical_type: LogicalType::Float64,
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("v"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
            ],
            vec![0],
        )
        .unwrap();
        w.put(
            "flt_t",
            vec![ScalarValue::Float64(f64::NAN), ScalarValue::Int64(7)],
        )
        .unwrap();
        w.commit().unwrap();

        // Decimal 12.340 (scale 3) matches 12.34 (scale 2); 1234 (scale 0) must NOT false-match!
        let dsrc = db.table_source("dec_t").unwrap();
        let rl = dsrc.row_lookup().unwrap();
        let hit = rl
            .lookup_rows(
                0,
                &ScalarValue::Decimal128 {
                    value: 12340,
                    precision: 10,
                    scale: 3,
                },
                Some(&[1]),
                &NeverCancel,
            )
            .unwrap();
        assert_eq!(hit.len(), 1);
        assert_eq!(
            hit[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Int64(42)
        );
        assert!(
            rl.lookup_rows(
                0,
                &ScalarValue::Decimal128 {
                    value: 1234,
                    precision: 10,
                    scale: 0,
                },
                Some(&[1]),
                &NeverCancel,
            )
            .unwrap()
            .is_empty()
        );

        // Timestamp 5_000_000 us == 5_000 ms (matches); mismatched tz_id must NOT match!
        let tsrc = db.table_source("ts_t").unwrap();
        let trl = tsrc.row_lookup().unwrap();
        let thit = trl
            .lookup_rows(
                0,
                &ScalarValue::Timestamp64 {
                    ticks: 5_000_000,
                    tz_id: 0,
                    unit: TimeUnit::Microsecond,
                },
                Some(&[1]),
                &NeverCancel,
            )
            .unwrap();
        assert_eq!(thit.len(), 1);
        assert_eq!(
            thit[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Int64(99)
        );
        // Non-matching fractional microsecond (5_000_001 us != 5_000 ms) must NOT false-match!
        assert!(
            trl.lookup_rows(
                0,
                &ScalarValue::Timestamp64 {
                    ticks: 5_000_001,
                    tz_id: 0,
                    unit: TimeUnit::Microsecond,
                },
                Some(&[1]),
                &NeverCancel,
            )
            .unwrap()
            .is_empty()
        );

        // Float64(NaN) lookup returns 0 rows (SQL 3VL parity).
        let fsrc = db.table_source("flt_t").unwrap();
        assert!(
            fsrc.row_lookup()
                .unwrap()
                .lookup_rows(0, &ScalarValue::Float64(f64::NAN), None, &NeverCancel)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn query_engine_sql_join_agg_and_mvcc_isolation() {
        let vfs = Arc::new(MemStoreVfs::new());
        let db = DbEngine::open(vfs, test_opts()).unwrap();

        let mut w = db.begin_write().unwrap();
        w.create_table("users", cols_users(), vec![0]).unwrap();
        w.create_table("orders", cols_orders(), vec![0]).unwrap();
        w.put(
            "users",
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Utf8(String::from("alice")),
                ScalarValue::Utf8(String::from("eng")),
            ],
        )
        .unwrap();
        w.put(
            "users",
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Utf8(String::from("bob")),
                ScalarValue::Utf8(String::from("ops")),
            ],
        )
        .unwrap();
        w.put(
            "orders",
            vec![
                ScalarValue::Int64(10),
                ScalarValue::Int64(1),
                ScalarValue::Int64(50),
            ],
        )
        .unwrap();
        w.put(
            "orders",
            vec![
                ScalarValue::Int64(11),
                ScalarValue::Int64(1),
                ScalarValue::Int64(75),
            ],
        )
        .unwrap();
        w.put(
            "orders",
            vec![
                ScalarValue::Int64(12),
                ScalarValue::Int64(2),
                ScalarValue::Int64(20),
            ],
        )
        .unwrap();
        w.commit().unwrap();

        let eng_before = attach_db_tables(QueryEngine::new(), Arc::clone(&db)).unwrap();

        let mut w2 = db.begin_write().unwrap();
        w2.put(
            "orders",
            vec![
                ScalarValue::Int64(13),
                ScalarValue::Int64(2),
                ScalarValue::Int64(100),
            ],
        )
        .unwrap();
        w2.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        let b1 = eng_before
            .query_sql_serial(
                "SELECT u.name, SUM(o.total) AS s FROM users u JOIN orders o ON u.id = o.uid GROUP BY u.name ORDER BY u.name",
            )
            .unwrap()
            .rows();
        assert_eq!(b1.len(), 2);
        assert_eq!(
            b1[0][1],
            ScalarValue::Decimal128 {
                value: 125,
                precision: 38,
                scale: 0
            }
        );
        assert_eq!(
            b1[1][1],
            ScalarValue::Decimal128 {
                value: 20,
                precision: 38,
                scale: 0
            }
        );

        let eng_after = attach_db_tables(QueryEngine::new(), Arc::clone(&db)).unwrap();
        let b2 = eng_after
            .query_sql_serial(
                "SELECT u.name, SUM(o.total) AS s FROM users u JOIN orders o ON u.id = o.uid GROUP BY u.name ORDER BY u.name",
            )
            .unwrap()
            .rows();
        assert_eq!(
            b2[1][1],
            ScalarValue::Decimal128 {
                value: 120,
                precision: 38,
                scale: 0
            }
        );
    }

    #[test]
    fn secondary_index_stats_fast_path_3b_and_row_lookup() {
        let vfs = Arc::new(MemStoreVfs::new());
        let db = DbEngine::open(vfs, DbOptions::read_write()).unwrap();
        let mut w = db.begin_write().unwrap();
        w.create_table(
            "emp",
            vec![
                ColumnSpec {
                    name: String::from("id"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("email"),
                    logical_type: LogicalType::Utf8,
                    nullable: true,
                },
                ColumnSpec {
                    name: String::from("dept"),
                    logical_type: LogicalType::Utf8,
                    nullable: true,
                },
                ColumnSpec {
                    name: String::from("rank"),
                    logical_type: LogicalType::Int64,
                    nullable: true,
                },
            ],
            vec![0],
        )
        .unwrap();
        w.create_index("emp", "idx_email", vec![1], IndexKind::Unique)
            .unwrap();
        w.create_index("emp", "idx_dept_rank", vec![2, 3], IndexKind::Secondary)
            .unwrap();
        w.create_index("emp", "idx_dept", vec![2], IndexKind::Secondary)
            .unwrap();
        w.create_index("emp", "idx_fts", vec![1], IndexKind::Search)
            .unwrap();
        for (id, em, dept, rk) in [
            (1, Some("a@x"), "eng", 1),
            (2, Some("b@x"), "eng", 2),
            (3, None, "eng", 1),
            (4, Some("d@x"), "ops", 1),
        ] {
            w.put(
                "emp",
                vec![
                    ScalarValue::Int64(id),
                    em.map_or(ScalarValue::Null, |s| ScalarValue::Utf8(String::from(s))),
                    ScalarValue::Utf8(String::from(dept)),
                    ScalarValue::Int64(rk),
                ],
            )
            .unwrap();
        }
        w.commit().unwrap();

        for flushed in [false, true] {
            if flushed {
                db.flush_and_checkpoint().unwrap();
            }
            let src = db.table_source("emp").unwrap();
            let stats = src.table_stats().unwrap();
            assert_eq!(stats.indexes.len(), 3); // Search excluded from B+Tree IndexStats
            assert!(
                stats
                    .indexes
                    .iter()
                    .any(|i| i.name == "idx_email" && i.unique && i.cols == [1])
            );

            // RowLookup on single-col Unique & Secondary indexes.
            let rl = src.row_lookup().unwrap();
            let u_hits = rl
                .lookup_rows(
                    1,
                    &ScalarValue::Utf8(String::from("b@x")),
                    Some(&[0]),
                    &NeverCancel,
                )
                .unwrap();
            assert_eq!(u_hits.iter().map(VectorBatch::len).sum::<usize>(), 1);
            let s_hits = rl
                .lookup_rows(
                    2,
                    &ScalarValue::Utf8(String::from("eng")),
                    Some(&[0]),
                    &NeverCancel,
                )
                .unwrap();
            assert_eq!(s_hits.iter().map(VectorBatch::len).sum::<usize>(), 3);
            assert!(
                rl.lookup_rows(1, &ScalarValue::Null, Some(&[0]), &NeverCancel)
                    .unwrap()
                    .is_empty()
            );

            // SQL Fast Path 3b: single Unique, composite Secondary, and NULL fallback.
            let qe = attach_db_tables(QueryEngine::new(), Arc::clone(&db)).unwrap();
            assert_eq!(
                qe.query_sql_serial("SELECT id FROM emp WHERE email = 'a@x'")
                    .unwrap()
                    .rows(),
                vec![vec![ScalarValue::Int64(1)]]
            );
            assert_eq!(
                qe.query_sql_serial(
                    "SELECT id FROM emp WHERE dept = 'eng' AND rank = 1 ORDER BY id"
                )
                .unwrap()
                .rows(),
                vec![vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(3)]]
            );
            assert_eq!(
                qe.query_sql_serial("SELECT id FROM emp WHERE email IS NULL")
                    .unwrap()
                    .rows(),
                vec![vec![ScalarValue::Int64(3)]]
            );

            // P2-3: empty projection with empty predicates MUST NOT bypass hint.point_lookup!
            let hint = ScanHint {
                point_lookup: Some((0, ScalarValue::Int64(999_999))),
                ..ScanHint::default()
            };
            let empty_src = src
                .open_source_with_hint(
                    Some(&[]),
                    &[],
                    None,
                    None,
                    &hint,
                    &crate::host::InlineExecutor,
                    &NeverCancel,
                )
                .unwrap();
            let batches = crate::engine::PipelineGraph::new()
                .execute_dag(
                    &[empty_src.as_ref()],
                    &crate::host::InlineExecutor,
                    &NeverCancel,
                    &crate::host::NoopClock,
                )
                .unwrap()
                .0;
            let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
            assert_eq!(
                total_rows, 0,
                "point_lookup hint must filter absent PK even with empty projection"
            );
        }
    }

    #[test]
    fn sty_with_delta_parity_and_search_source_score_collision() {
        let vfs: Arc<dyn crate::host::StoreVfs> =
            Arc::new(crate::ops::store::test_vfs::MemStoreVfs::new());
        let mut opts = DbOptions::read_write();
        opts.auto_maintenance_mult = 0;
        let db = DbEngine::open(vfs, opts).unwrap();
        let mut w = db.begin_write().unwrap();
        w.create_table(
            "t",
            vec![
                ColumnSpec {
                    name: String::from("id"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("cat"),
                    logical_type: LogicalType::Utf8,
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("val"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
            ],
            vec![0],
        )
        .unwrap();
        for i in 1..=20i64 {
            w.put(
                "t",
                vec![
                    ScalarValue::Int64(i),
                    ScalarValue::Utf8(format!("c{}", i % 3)),
                    ScalarValue::Int64(i * 10),
                ],
            )
            .unwrap();
        }
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        // Second flushed segment + uncommitted insert + update + delete -> exercises multi-seg + bitmap + mem delta!
        let mut w = db.begin_write().unwrap();
        w.put(
            "t",
            vec![
                ScalarValue::Int64(21),
                ScalarValue::Utf8(String::from("c0")),
                ScalarValue::Int64(210),
            ],
        )
        .unwrap();
        w.delete("t", &[ScalarValue::Int64(2)]).unwrap();
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        let mut w = db.begin_write().unwrap();
        w.put(
            "t",
            vec![
                ScalarValue::Int64(22),
                ScalarValue::Utf8(String::from("c1")),
                ScalarValue::Int64(220),
            ],
        )
        .unwrap();
        w.put(
            "t",
            vec![
                ScalarValue::Int64(3),
                ScalarValue::Utf8(String::from("c2")),
                ScalarValue::Int64(999),
            ],
        )
        .unwrap();
        w.delete("t", &[ScalarValue::Int64(5)]).unwrap();
        w.commit().unwrap();

        let rtx = Arc::new(db.begin_read().unwrap());
        let src = DbTableSource::from_read_tx(Arc::clone(&rtx), "t").unwrap();
        assert_eq!(src.clean_mode, CleanMode::StyWithDelta);
        let qe = QueryEngine::new().with_table("t", Arc::new(src) as Arc<dyn TableSource>);
        // 20 original + 21 + 22 - deleted(2) - deleted(5) = 20 rows.
        assert_eq!(
            qe.query_sql_serial("SELECT COUNT(*) FROM t")
                .unwrap()
                .rows(),
            vec![vec![ScalarValue::Int64(20)]]
        );
        // Expected sum: sum(1..=20)*10 - 20 - 30 - 50 + 210 + 220 + 999 = 2100 - 100 + 1429 = 3429.
        assert_eq!(
            qe.query_sql_serial("SELECT SUM(val) FROM t")
                .unwrap()
                .rows(),
            vec![vec![ScalarValue::Decimal128 {
                value: 3429,
                precision: 38,
                scale: 0,
            }]]
        );
        assert_eq!(
            qe.query_sql_serial("SELECT id FROM t WHERE val >= 210 ORDER BY id")
                .unwrap()
                .rows(),
            vec![
                vec![ScalarValue::Int64(3)],
                vec![ScalarValue::Int64(21)],
                vec![ScalarValue::Int64(22)],
            ]
        );
        drop(qe);
        drop(rtx);

        // P2-3: search_source rejects table with existing `_score` column; P0-5: IndexDef rejects NUL/overlong search col.
        let mut w = db.begin_write().unwrap();
        w.create_table(
            "sc",
            vec![
                ColumnSpec {
                    name: String::from("id"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("_score"),
                    logical_type: LogicalType::Utf8,
                    nullable: true,
                },
                ColumnSpec {
                    name: String::from("bad\0col"),
                    logical_type: LogicalType::Utf8,
                    nullable: true,
                },
                ColumnSpec {
                    name: "x".repeat(112),
                    logical_type: LogicalType::Utf8,
                    nullable: true,
                },
            ],
            vec![0],
        )
        .unwrap();
        w.commit().unwrap();
        assert!(
            db.create_index("sc", "bad_nul", vec![2], IndexKind::Search)
                .is_err()
        );
        assert!(
            db.create_index("sc", "bad_len", vec![3], IndexKind::Search)
                .is_err()
        );
        db.create_index("sc", "ok_sc", vec![1], IndexKind::Search)
            .unwrap();
        let rtx2 = db.begin_read().unwrap();
        assert!(matches!(
            rtx2.search_source("sc", "ok_sc", "hello", &SearchOptions::default()),
            Err(DbError::InvalidArgument(_))
        ));
    }
}
