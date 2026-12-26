//! Format-agnostic [`TableSource`] implementations (`Batch`, `Csv`, `Parquet`, `Ndjson`,
//! `Arrow`, `Sty`, `Sheet`, and multi-file [`UnionTableSource`]) plus M4.2 index/hint hooks.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::engine::stdlib::scalars_to_column;
use crate::engine::{DynMorselCursor, DynMorselSource, EngineError, MorselSource, PipelineGraph};
use crate::host::{CancelToken, Executor, NoopClock};
use crate::lang::sql::{ColumnDef, TableSchema};
use crate::model::columnar::{
    BudgetAccount, ColumnData, ColumnPredicate, ColumnStats, ColumnVector, DynamicFilter,
    DynamicFilterSlot, LogicalType, OwnedBatch, ScalarValue, ScanPredicate, SelectivityGate,
    TableStats, ValidityBitmap, VectorBatch, apply_dynamic_filters_to_batch, eval_column_predicate,
};
#[cfg(feature = "fmt-json")]
use crate::model::columnar::{CmpOp, PredicateOp};
use crate::model::{NodeKind, SourceError, SourceErrorKind, TreeTape};

use super::{col_name, make_batch, rows_to_batch};

/// Text-search predicate hint extracted from a `Filter` directly above a `Scan`, enabling
/// full-text / trigram indexes (e.g. `.dbsty/` `.sidx`) to pre-filter candidate rows while
/// keeping exact `FilterOp` evaluation intact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextSearchHint {
    /// SQL `LIKE` / `ILIKE` pattern (without a custom `ESCAPE` clause).
    Like {
        /// SQL `LIKE` pattern literal.
        pattern: String,
        /// `true` for `ILIKE`, `false` for `LIKE`.
        case_insensitive: bool,
    },
    /// Case-sensitive substring containment (`contains(col, needle)`).
    Contains(String),
    /// Regular-expression match (`col =~ pat`).
    Regex(String),
    /// Full-text tokenized AND-match (`search(col, query)`).
    FullText(String),
}

/// Optional scan hint passed to [`TableSource::open_source_with_hint`] so indexed storage engines
/// (e.g. M4.2 `.dbsty/`) can exploit point lookups, text pre-filtering, or limit pushdown without
/// branching on format.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct ScanHint {
    /// Optional row limit requested by an upstream `LIMIT`.
    pub limit: Option<usize>,
    /// Optional point-lookup candidate `(column_index, key_value)`.
    pub point_lookup: Option<(usize, ScalarValue)>,
    /// Optional text-search pre-filter hints `(source_column_index, hint)` extracted from an
    /// immediately enclosing `Filter`.
    pub text_hints: Vec<(usize, TextSearchHint)>,
}

/// Optional indexed point-lookup hook returned by [`TableSource::row_lookup`].
///
/// Sequential columnar sources return `None`; indexed storage engines (e.g. `.dbsty/`) can
/// implement this trait to serve point lookups directly from primary/secondary indexes.
pub trait RowLookup: Send + Sync {
    /// Looks up rows matching `key` on `key_col`, optionally projecting `projection`.
    fn lookup_rows(
        &self,
        key_col: usize,
        key: &ScalarValue,
        projection: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError>;
}

/// Format-agnostic capability trait backing any queryable relation (in-memory batches, CSV,
/// Parquet, NDJSON, Arrow, `.sty`, spreadsheets, multi-file unions, or `TreeTape`) without
/// branching on format identity.
pub trait TableSource: Send + Sync {
    /// Returns the column names and logical types exposed by this source.
    fn table_schema(&self) -> TableSchema;

    /// Optional row count hint used by cost-based join ordering and dynamic-filter selection.
    fn row_count_hint(&self) -> Option<usize> {
        None
    }

    /// Optional exact, metadata-verified row count enabling O(1) unfiltered `COUNT(*)` without
    /// scanning batches.
    fn exact_row_count(&self) -> Option<u64> {
        None
    }

    /// Optional rich table and per-column statistics supplied to the cost-based optimizer.
    fn table_stats(&self) -> Option<TableStats> {
        let rc = self
            .exact_row_count()
            .or_else(|| self.row_count_hint().and_then(|n| u64::try_from(n).ok()))?;
        Some(TableStats {
            row_count: rc,
            ..TableStats::default()
        })
    }

    /// Optional indexed point-lookup capability for M4.2 storage engines (returns `None` by
    /// default for sequential sources).
    fn row_lookup(&self) -> Option<&dyn RowLookup> {
        None
    }

    /// Returns `true` when batches emitted by this source may drift from [`Self::table_schema`]
    /// mid-stream (e.g. sampled NDJSON with late schema outliers).
    fn may_drift_schema(&self) -> bool {
        false
    }

    /// Opens a lock-free parallel [`DynMorselSource`] without eagerly materializing all batches
    /// into RAM. Implement at least one of [`Self::open_source`] or [`Self::scan`].
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        let _ = budget;
        let batches = self.scan(projection, predicates, exec, cancel)?;
        let schema = projected_logical_schema(&self.table_schema(), projection)?;
        Ok(wrap_filtered(
            OwnedBatchMorselSource::new(Arc::from(batches), schema, None),
            &[],
            dynamic_filter,
        ))
    }

    /// Opens a lock-free parallel [`DynMorselSource`] with an optional [`ScanHint`]. Defaults to
    /// delegating directly to [`Self::open_source`].
    #[allow(clippy::too_many_arguments)]
    fn open_source_with_hint(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        _hint: &ScanHint,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        self.open_source(projection, predicates, dynamic_filter, budget, exec, cancel)
    }

    /// Scans this source with optional zero-based column `projection` and pushed `predicates`.
    /// Defaults to executing [`Self::open_source`] through [`PipelineGraph`].
    fn scan(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let ms = self.open_source(projection, predicates, None, None, exec, cancel)?;
        Ok(PipelineGraph::new()
            .execute_dag(&[ms.as_ref()], exec, cancel, &NoopClock)?
            .0)
    }
}

pub(super) fn table_schema_from_batches(
    batches: &[OwnedBatch],
    names: &[String],
    fallback: &[LogicalType],
) -> TableSchema {
    let tys: Vec<LogicalType> = batches
        .first()
        .map(|b| b.columns.iter().map(|c| c.logical_type.clone()).collect())
        .unwrap_or_else(|| fallback.to_vec());
    TableSchema {
        columns: tys
            .into_iter()
            .enumerate()
            .map(|(i, ty)| ColumnDef::new(col_name(names, i), ty))
            .collect(),
    }
}

pub(super) fn projected_logical_schema(
    table_schema: &TableSchema,
    projection: Option<&[usize]>,
) -> Result<Vec<LogicalType>, EngineError> {
    match projection {
        Some(proj) => proj
            .iter()
            .map(|&idx| {
                table_schema
                    .columns
                    .get(idx)
                    .map(|c| c.logical_type.clone())
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: idx,
                        num_columns: table_schema.columns.len(),
                    })
            })
            .collect(),
        None => Ok(table_schema
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect()),
    }
}

#[derive(Default)]
struct DynFilterWorkerState {
    sel: Vec<u32>,
    dyn_gen: u64,
    dyn_pred: Option<Arc<ColumnPredicate>>,
    dyn_filters: Option<Arc<[Arc<DynamicFilter>]>>,
    dyn_gates: Vec<SelectivityGate>,
}

fn filter_batch_predicates(
    b: &mut VectorBatch<'_>,
    predicates: &[ScanPredicate],
    sel: &mut Vec<u32>,
) {
    for pred in predicates {
        if let Some(col) = b.columns.get(pred.col) {
            eval_column_predicate(col, &pred.op, b.sel.as_deref(), b.raw_len, sel);
            b.apply_selection(sel.clone());
            if b.is_empty() {
                break;
            }
        }
    }
}

fn apply_preds_and_slot(
    batch: &mut VectorBatch<'_>,
    predicates: &[ScanPredicate],
    dynamic_filter: Option<&DynamicFilterSlot>,
    st: &mut DynFilterWorkerState,
) -> bool {
    if !predicates.is_empty() {
        filter_batch_predicates(batch, predicates, &mut st.sel);
        if batch.is_empty() {
            return false;
        }
    }
    let Some(slot) = dynamic_filter else {
        return true;
    };
    if slot.is_always_false() {
        batch.sel = Some(Vec::new());
        return false;
    }
    let g = slot.generation();
    if g != 0 {
        if g != st.dyn_gen {
            (st.dyn_filters, st.dyn_pred, st.dyn_gen) =
                (slot.filters_snapshot(), slot.snapshot(), g);
            st.dyn_gates.clear();
        }
        if let Some(filters) = &st.dyn_filters {
            apply_dynamic_filters_to_batch(filters, batch, &mut st.sel, &mut st.dyn_gates);
        } else if let Some(pred) = &st.dyn_pred {
            filter_batch_predicates(batch, pred.predicates(), &mut st.sel);
        }
    }
    !batch.is_empty()
}

/// Wraps an already-opened [`DynMorselSource`] with additional [`DynamicFilterSlot`]s (used when
/// multiple joins push dynamic filters onto the same `Scan`).
pub(super) fn wrap_extra_dynamic_filters(
    inner: Box<dyn DynMorselSource<'static>>,
    extra_slots: Vec<Arc<DynamicFilterSlot>>,
) -> Box<dyn DynMorselSource<'static>> {
    if extra_slots.is_empty() {
        inner
    } else {
        Box::new(MultiDynFilterDynSource {
            inner,
            slots: extra_slots,
        })
    }
}

struct MultiDynFilterDynSource {
    inner: Box<dyn DynMorselSource<'static>>,
    slots: Vec<Arc<DynamicFilterSlot>>,
}

struct MultiDynFilterCursor<'a> {
    inner: Box<dyn DynMorselCursor<'static> + 'a>,
    slots: &'a [Arc<DynamicFilterSlot>],
    states: Vec<DynFilterWorkerState>,
}

impl DynMorselCursor<'static> for MultiDynFilterCursor<'_> {
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if self.slots.iter().any(|s| s.is_always_false()) {
            return Ok(false);
        }
        while self.inner.next_batch(out, cancel)? {
            let mut keep = true;
            for (slot, st) in self.slots.iter().zip(&mut self.states) {
                if !apply_preds_and_slot(out, &[], Some(slot.as_ref()), st) {
                    keep = false;
                    break;
                }
            }
            if keep {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl DynMorselSource<'static> for MultiDynFilterDynSource {
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        self.inner.schema()
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.inner.suggested_parallelism()
    }
    fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'static> + 'a>
    where
        'static: 'a,
    {
        let states = (0..self.slots.len())
            .map(|_| DynFilterWorkerState::default())
            .collect();
        Box::new(MultiDynFilterCursor {
            inner: self.inner.new_cursor(),
            slots: &self.slots,
            states,
        })
    }
}

pub(super) struct OwnedBatchMorselSource {
    batches: Arc<[OwnedBatch]>,
    schema: Vec<LogicalType>,
    projection: Option<Vec<usize>>,
    has_explicit_seq: bool,
    next_idx: AtomicUsize,
}

impl OwnedBatchMorselSource {
    pub(super) fn new(
        batches: Arc<[OwnedBatch]>,
        schema: Vec<LogicalType>,
        projection: Option<Vec<usize>>,
    ) -> Self {
        let has_explicit_seq = batches
            .iter()
            .any(|b| b.batch_seq != 0 || b.batch_sub_seq != 0);
        Self {
            batches,
            schema,
            projection,
            has_explicit_seq,
            next_idx: AtomicUsize::new(0),
        }
    }
}

#[inline]
fn check_src_cancel(cancel: &dyn CancelToken, tag: &'static str) -> Result<(), SourceError> {
    if cancel.is_cancelled() {
        Err(SourceError::new(
            tag,
            SourceErrorKind::Cancelled,
            "scan cancelled",
        ))
    } else {
        Ok(())
    }
}

impl MorselSource<'static> for OwnedBatchMorselSource {
    type Morsel = Option<usize>;
    type WorkerState = ();

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.schema
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.batches.len().max(1)
    }
    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
        (idx < self.batches.len()).then_some(Some(idx))
    }
    #[inline]
    fn new_worker_state(&self) {}
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        _: &mut (),
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        check_src_cancel(cancel, "batch")?;
        let Some(idx) = morsel.take() else {
            return Ok(false);
        };
        let src = &self.batches[idx];
        if src.is_empty() {
            return Ok(false);
        }
        *out = match &self.projection {
            Some(proj) if proj.is_empty() => make_batch(Vec::new(), src.len()),
            Some(proj) => {
                let cols = proj
                    .iter()
                    .map(|&ci| {
                        src.columns.get(ci).cloned().ok_or_else(|| {
                            SourceError::new(
                                "batch",
                                SourceErrorKind::InvalidArgument,
                                alloc::format!("column {ci} out of bounds"),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut nb = make_batch(cols, src.raw_len);
                (nb.sel, nb.outlier_mask, nb.outlier_rows) = (
                    src.sel.clone(),
                    src.outlier_mask.clone(),
                    src.outlier_rows.clone(),
                );
                nb
            }
            None => src.clone(),
        };
        if self.has_explicit_seq {
            (out.batch_seq, out.batch_sub_seq) = (src.batch_seq, src.batch_sub_seq);
        } else {
            out.batch_seq = idx as u64;
        }
        Ok(true)
    }
}

#[cfg(any(feature = "fmt-parquet", feature = "fmt-sty"))]
pub(crate) struct RowCountMorselSource {
    format: &'static str,
    row_count: u64,
    next_chunk: core::sync::atomic::AtomicU64,
}

#[cfg(any(feature = "fmt-parquet", feature = "fmt-sty"))]
impl RowCountMorselSource {
    #[inline]
    pub(crate) const fn new(format: &'static str, row_count: u64) -> Self {
        Self {
            format,
            row_count,
            next_chunk: core::sync::atomic::AtomicU64::new(0),
        }
    }
}

#[cfg(any(feature = "fmt-parquet", feature = "fmt-sty"))]
impl MorselSource<'static> for RowCountMorselSource {
    type Morsel = Option<(usize, u64)>;
    type WorkerState = ();

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &[]
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        1
    }
    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        let bs = crate::model::columnar::BATCH_SIZE as u64;
        let start = idx.checked_mul(bs)?;
        (start < self.row_count).then(|| Some(((self.row_count - start).min(bs) as usize, idx)))
    }
    #[inline]
    fn new_worker_state(&self) {}
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        _: &mut (),
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        check_src_cancel(cancel, self.format)?;
        let Some((rows, seq)) = morsel.take() else {
            return Ok(false);
        };
        *out = make_batch(Vec::new(), rows);
        out.batch_seq = seq;
        Ok(true)
    }
}

struct FilteringMorselSource<S> {
    inner: S,
    predicates: Vec<ScanPredicate>,
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
}

fn wrap_filtered<S: MorselSource<'static> + 'static>(
    inner: S,
    predicates: &[ScanPredicate],
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
) -> Box<dyn DynMorselSource<'static>> {
    if predicates.is_empty() && dynamic_filter.is_none() {
        Box::new(inner)
    } else {
        Box::new(FilteringMorselSource {
            inner,
            predicates: predicates.to_vec(),
            dynamic_filter,
        })
    }
}

impl<S: MorselSource<'static>> MorselSource<'static> for FilteringMorselSource<S> {
    type Morsel = S::Morsel;
    type WorkerState = (S::WorkerState, DynFilterWorkerState);

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        self.inner.schema()
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.inner.suggested_parallelism()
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
        (
            self.inner.new_worker_state(),
            DynFilterWorkerState::default(),
        )
    }
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        while self.inner.next_batch(morsel, &mut state.0, out, cancel)? {
            if apply_preds_and_slot(
                out,
                &self.predicates,
                self.dynamic_filter.as_deref(),
                &mut state.1,
            ) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(any(feature = "fmt-csv", feature = "fmt-json"))]
fn estimate_line_row_count(reader: &dyn crate::host::ReadAt, data_start: usize) -> Option<usize> {
    let (total_len, start) = (reader.len(), data_start as u64);
    if total_len <= start {
        return Some(0);
    }
    let data_bytes = total_len - start;
    let sample_len = data_bytes.min(64 * 1024) as usize;
    let mut owned_buf;
    let sample: &[u8] = if let Some(slice) = reader.as_slice() {
        let s = data_start.min(slice.len());
        &slice[s..s.saturating_add(sample_len).min(slice.len())]
    } else {
        owned_buf = vec![0u8; sample_len];
        reader.read_exact_at(start, &mut owned_buf).ok()?;
        &owned_buf
    };
    let (mut lines, mut last_nl) = (0u64, 0usize);
    for (i, &b) in sample.iter().enumerate() {
        if b == b'\n' {
            lines += 1;
            last_nl = i;
        }
    }
    if (sample.len() as u64) >= data_bytes {
        lines += u64::from(!sample.is_empty() && !sample.ends_with(b"\n"));
        return Some(usize::try_from(lines).unwrap_or(usize::MAX));
    }
    let avg = ((last_nl + 1) as u64)
        .checked_div(lines)
        .unwrap_or(sample.len() as u64)
        .max(1);
    Some(usize::try_from(data_bytes.div_ceil(avg).max(1)).unwrap_or(usize::MAX))
}

fn widen_entry_type(cur: &LogicalType, vty: &LogicalType) -> LogicalType {
    const DEC20: LogicalType = LogicalType::Decimal {
        precision: 20,
        scale: 0,
    };
    let cur = cur.unwrap_dict();
    let vty = vty.unwrap_dict();
    if *cur == LogicalType::Null {
        return vty.clone();
    }
    if *vty == LogicalType::Null || cur == vty {
        return cur.clone();
    }
    let is_num = |t: &LogicalType| {
        matches!(
            t,
            LogicalType::Int32
                | LogicalType::Int64
                | LogicalType::UInt64
                | LogicalType::Decimal { .. }
        )
    };
    let is_int_or_d20 = |t: &LogicalType| {
        matches!(
            t,
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64
        ) || *t == DEC20
    };
    if (*cur == LogicalType::Float64 && is_num(vty))
        || (*vty == LogicalType::Float64 && is_num(cur))
    {
        LogicalType::Float64
    } else if matches!(
        (cur, vty),
        (LogicalType::Int32, LogicalType::Int64) | (LogicalType::Int64, LogicalType::Int32)
    ) {
        LogicalType::Int64
    } else if is_int_or_d20(cur) && is_int_or_d20(vty) {
        DEC20
    } else {
        LogicalType::Variant
    }
}

fn coerce_entry_scalar(ty: &LogicalType, val: ScalarValue) -> ScalarValue {
    let int_val = match val {
        ScalarValue::Int32(n) => Some(i128::from(n)),
        ScalarValue::Int64(n) => Some(i128::from(n)),
        ScalarValue::UInt64(n) => Some(i128::from(n)),
        _ => None,
    };
    match (ty, int_val) {
        (LogicalType::Int64, Some(_)) if matches!(val, ScalarValue::Int32(_)) => {
            ScalarValue::Int64(int_val.unwrap() as i64)
        }
        (LogicalType::Float64, Some(n)) => ScalarValue::Float64(n as f64),
        (
            LogicalType::Decimal {
                precision: 20,
                scale: 0,
            },
            Some(n),
        ) => ScalarValue::Decimal128 {
            value: n,
            precision: 20,
            scale: 0,
        },
        _ => val,
    }
}

fn coerce_column_to_type(
    col: ColumnVector<'static>,
    target: &LogicalType,
    raw_len: usize,
) -> Result<ColumnVector<'static>, SourceError> {
    if col.logical_type == *target || col.logical_type.unwrap_dict() == target {
        return Ok(col);
    }
    if let ColumnData::Dictionary { keys, values } = &col.data {
        let coerced_vals = coerce_column_to_type((**values).clone(), target, values.len())?;
        let lt = LogicalType::Dict {
            key_bits: keys.key_bits(),
            value_type: Box::new(coerced_vals.logical_type.clone()),
        };
        return Ok(ColumnVector::with_validity_and_absent(
            lt,
            ColumnData::Dictionary {
                keys: keys.clone(),
                values: Arc::new(coerced_vals),
            },
            col.validity().cloned(),
            col.absent().cloned().map(Box::new),
        ));
    }
    if col.logical_type == LogicalType::Null {
        let abs = col.absent().cloned().map(Box::new);
        let val = (raw_len > 0).then(|| ValidityBitmap::all_null(raw_len));
        return Ok(ColumnVector::with_validity_and_absent(
            target.clone(),
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: raw_len,
            },
            val,
            abs,
        ));
    }
    let val = col.validity().cloned();
    let abs = col.absent().cloned().map(Box::new);
    match (target, &col.data) {
        (LogicalType::Int64, ColumnData::FlatI32(v)) => {
            let widened: Vec<i64> = v.iter().map(|&x| i64::from(x)).collect();
            return Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Int64,
                ColumnData::FlatI64(widened),
                val,
                abs,
            ));
        }
        (LogicalType::Float64, ColumnData::FlatI32(v)) => {
            let widened: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
            return Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                ColumnData::FlatF64(widened),
                val,
                abs,
            ));
        }
        (LogicalType::Float64, ColumnData::FlatI64(v)) => {
            let widened: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            return Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                ColumnData::FlatF64(widened),
                val,
                abs,
            ));
        }
        (LogicalType::Float64, ColumnData::FlatU64(v)) => {
            let widened: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            return Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                ColumnData::FlatF64(widened),
                val,
                abs,
            ));
        }
        _ => {}
    }
    let vals: Vec<ScalarValue> = (0..raw_len)
        .map(|r| coerce_entry_scalar(target, col.slice_row_typed_scalar(r)))
        .collect();
    scalars_to_column(target.clone(), &vals).map_err(|e| {
        SourceError::new(
            "union",
            SourceErrorKind::InvalidArgument,
            alloc::format!("{e}"),
        )
    })
}

/// In-memory [`TableSource`] backed by named [`OwnedBatch`]es.
#[derive(Debug, Clone)]
pub struct BatchTableSource {
    schema: TableSchema,
    batches: Arc<[OwnedBatch]>,
}

impl BatchTableSource {
    /// Creates an in-memory [`BatchTableSource`] from `schema` and `batches`.
    #[must_use]
    pub fn new(schema: TableSchema, batches: Vec<OwnedBatch>) -> Self {
        Self {
            schema,
            batches: Arc::from(batches),
        }
    }

    /// Builds a [`BatchTableSource`] directly from column definitions and row-major `ScalarValue`s.
    pub fn from_rows(schema: TableSchema, rows: &[Vec<ScalarValue>]) -> Result<Self, EngineError> {
        let tys: Vec<_> = schema
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect();
        Ok(Self {
            batches: Arc::from(rows_to_batch(&tys, rows)?),
            schema,
        })
    }

    /// Builds a [`BatchTableSource`] by inferring a unified column schema across an iterator of
    /// object field lists (`(key, value)` pairs per row).
    pub(super) fn from_object_entries<I, F, K>(objects: I) -> Result<Self, EngineError>
    where
        I: IntoIterator<Item = F>,
        F: IntoIterator<Item = (K, ScalarValue)>,
        K: Into<String>,
    {
        let (mut col_names, mut col_types): (Vec<String>, Vec<LogicalType>) =
            (Vec::new(), Vec::new());
        let mut rows: Vec<Vec<ScalarValue>> = Vec::new();
        for fields in objects {
            let mut row = vec![ScalarValue::Null; col_names.len()];
            for (k, val) in fields {
                let (key, vty) = (k.into(), val.logical_type());
                let cpos = if let Some(p) = col_names.iter().position(|n| n == &key) {
                    col_types[p] = widen_entry_type(&col_types[p], &vty);
                    p
                } else {
                    col_names.push(key);
                    col_types.push(vty);
                    rows.iter_mut().for_each(|r| r.push(ScalarValue::Null));
                    row.push(ScalarValue::Null);
                    col_names.len() - 1
                };
                row[cpos] = val;
            }
            rows.push(row);
        }
        for row in &mut rows {
            for (slot, ty) in row.iter_mut().zip(&col_types) {
                let v = core::mem::replace(slot, ScalarValue::Null);
                *slot = coerce_entry_scalar(ty, v);
            }
        }
        Self::from_rows(
            TableSchema::from_pairs(col_names.into_iter().zip(col_types)),
            &rows,
        )
    }

    /// Tabularizes a [`ScalarValue`] (array of structs, single struct, or scalar) into a
    /// [`BatchTableSource`].
    pub(super) fn from_scalar(sc: ScalarValue) -> Result<Self, EngineError> {
        match sc {
            ScalarValue::List(items) if items.is_empty() => Self::from_rows(
                TableSchema::from_pairs([("value", LogicalType::Variant)]),
                &[],
            ),
            ScalarValue::List(items)
                if items.iter().all(|v| matches!(v, ScalarValue::Struct(_))) =>
            {
                Self::from_object_entries(items.into_iter().map(|it| match it {
                    ScalarValue::Struct(fs) => fs,
                    _ => Vec::new(),
                }))
            }
            ScalarValue::Struct(fs) if !fs.is_empty() => Self::from_object_entries([fs]),
            other => Self::from_rows(
                TableSchema::from_pairs([("value", other.logical_type())]),
                &[vec![other]],
            ),
        }
    }

    fn extract_tape_object_fields(
        tape: &TreeTape<'_>,
        obj_idx: usize,
        key_buf: &mut Vec<u8>,
    ) -> Vec<(String, ScalarValue)> {
        let (nodes, mut fields) = (tape.nodes(), Vec::new());
        let end = obj_idx + nodes[obj_idx].n() as usize;
        let mut kidx = obj_idx + 1;
        while kidx < end && kidx < nodes.len() {
            let key = tape.decode_string_lossy(nodes[kidx], key_buf);
            let vidx = tape.next_sibling(kidx);
            if vidx >= end || vidx >= nodes.len() {
                break;
            }
            fields.push((key, tape.to_scalar(vidx)));
            kidx = tape.next_sibling(vidx);
        }
        fields
    }

    /// Tabularizes a [`TreeTape`] (root array of objects or single object) into a
    /// [`BatchTableSource`] without inspecting source format identity.
    pub fn from_tree_tape(tape: &TreeTape<'_>) -> Result<Self, EngineError> {
        let nodes = tape.nodes();
        if nodes.is_empty() {
            return Ok(Self::new(TableSchema::default(), Vec::new()));
        }
        let mut obj_roots = Vec::new();
        match nodes[0].kind() {
            Some(NodeKind::Array) => {
                let (end, mut idx) = (nodes[0].n() as usize, 1usize);
                while idx < end && idx < nodes.len() {
                    if nodes[idx].kind() == Some(NodeKind::Object) {
                        obj_roots.push(idx);
                    }
                    idx = tape.next_sibling(idx);
                }
            }
            Some(NodeKind::Object) => obj_roots.push(0),
            _ => return Self::from_scalar(tape.to_scalar(0)),
        }
        let mut key_buf = Vec::new();
        let objects: Vec<_> = obj_roots
            .iter()
            .map(|&i| Self::extract_tape_object_fields(tape, i, &mut key_buf))
            .collect();
        Self::from_object_entries(objects)
    }
}

macro_rules! impl_table_source_meta {
    ($schema_field:ident, $hint:expr) => {
        fn table_schema(&self) -> TableSchema {
            self.$schema_field.clone()
        }
        fn row_count_hint(&self) -> Option<usize> {
            $hint(self)
        }
    };
}

fn compute_batch_col_stats(batches: &[OwnedBatch], col_idx: usize) -> ColumnStats {
    let (mut null_count, mut col_ty) = (0u64, None);
    let (mut i_mm, mut u_mm, mut f_mm) =
        (None::<(i64, i64)>, None::<(u64, u64)>, None::<(f64, f64)>);
    for b in batches {
        let Some(col) = b.columns.get(col_idx) else {
            return ColumnStats::default();
        };
        col_ty.get_or_insert_with(|| col.logical_type.clone());
        for r in 0..b.len() {
            let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            if !col.is_valid(p) || col.is_absent(p) {
                null_count += 1;
                continue;
            }
            match &col.data {
                ColumnData::FlatI64(v) => {
                    let x = v[p];
                    i_mm = Some(i_mm.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))));
                }
                ColumnData::FlatI32(v) => {
                    let x = i64::from(v[p]);
                    i_mm = Some(i_mm.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))));
                }
                ColumnData::FlatU64(v) => {
                    let x = v[p];
                    u_mm = Some(u_mm.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))));
                }
                ColumnData::FlatF64(v) if !v[p].is_nan() => {
                    let x = v[p];
                    f_mm = Some(f_mm.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))));
                }
                _ => {}
            }
        }
    }
    let pair =
        |o: Option<(ScalarValue, ScalarValue)>| o.map_or((None, None), |(a, b)| (Some(a), Some(b)));
    let (min, max) = match col_ty {
        Some(LogicalType::Int64) => {
            pair(i_mm.map(|(a, b)| (ScalarValue::Int64(a), ScalarValue::Int64(b))))
        }
        Some(LogicalType::Int32) => {
            pair(i_mm.map(|(a, b)| (ScalarValue::Int32(a as i32), ScalarValue::Int32(b as i32))))
        }
        Some(LogicalType::Date32) => {
            pair(i_mm.map(|(a, b)| (ScalarValue::Date32(a as i32), ScalarValue::Date32(b as i32))))
        }
        Some(LogicalType::Timestamp64 { unit, tz_id }) => pair(i_mm.map(|(a, b)| {
            (
                ScalarValue::Timestamp64 {
                    ticks: a,
                    unit,
                    tz_id,
                },
                ScalarValue::Timestamp64 {
                    ticks: b,
                    unit,
                    tz_id,
                },
            )
        })),
        Some(LogicalType::UInt64) => {
            pair(u_mm.map(|(a, b)| (ScalarValue::UInt64(a), ScalarValue::UInt64(b))))
        }
        Some(LogicalType::Float64) => {
            pair(f_mm.map(|(a, b)| (ScalarValue::Float64(a), ScalarValue::Float64(b))))
        }
        _ => (None, None),
    };
    ColumnStats {
        ndv: None,
        null_count: Some(null_count),
        min,
        max,
    }
}

impl TableSource for BatchTableSource {
    impl_table_source_meta!(schema, |s: &Self| Some(
        s.batches.iter().map(VectorBatch::len).sum()
    ));
    fn exact_row_count(&self) -> Option<u64> {
        u64::try_from(self.batches.iter().map(VectorBatch::len).sum::<usize>()).ok()
    }
    fn may_drift_schema(&self) -> bool {
        self.batches.iter().any(|b| b.outlier_mask.is_some())
    }
    fn table_stats(&self) -> Option<TableStats> {
        let total: usize = self.batches.iter().map(VectorBatch::len).sum();
        let columns = if total <= 65_536 && !self.schema.columns.is_empty() {
            (0..self.schema.columns.len())
                .map(|ci| compute_batch_col_stats(&self.batches, ci))
                .collect()
        } else {
            Vec::new()
        };
        Some(TableStats {
            row_count: total as u64,
            columns,
            ..TableStats::default()
        })
    }
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        _: Option<Arc<dyn BudgetAccount>>,
        _: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let schema = projected_logical_schema(&self.schema, projection)?;
        Ok(wrap_filtered(
            OwnedBatchMorselSource::new(
                Arc::clone(&self.batches),
                schema,
                projection.map(<[usize]>::to_vec),
            ),
            predicates,
            dynamic_filter,
        ))
    }
}

/// Multi-file [`TableSource`] concatenating morsels across heterogeneous [`TableSource`]s with
/// schema widening/reconciliation, O(1) exact row count aggregation, and O(1)-RAM synthetic
/// `_filename` provenance injection via [`ColumnData::Constant`].
pub struct UnionTableSource {
    sources: Vec<(String, Arc<dyn TableSource>)>,
    schema: TableSchema,
    col_maps: Vec<Vec<Option<usize>>>,
    filename_col: Option<usize>,
    exact_rows: Option<u64>,
    estimated_rows: Option<usize>,
}

impl UnionTableSource {
    /// Builds a [`UnionTableSource`] over `(filename, source)` pairs.
    ///
    /// - When `with_filename` is `true`, appends a synthetic `_filename` (`Utf8`) column emitted
    ///   as [`ColumnData::Constant`] at O(1) RAM (unless `_filename` already exists in the schema).
    /// - When `null_missing_columns` is `true`, takes the union of column names across all files
    ///   and null-pads missing columns; when `false`, returns a crisp schema-mismatch error naming
    ///   the offending file and columns if any file's column set differs.
    pub fn new(
        sources: Vec<(String, Arc<dyn TableSource>)>,
        with_filename: bool,
        null_missing_columns: bool,
    ) -> Result<Self, EngineError> {
        if sources.is_empty() {
            let mut cols = Vec::new();
            let filename_col = with_filename.then(|| {
                cols.push(ColumnDef::new("_filename", LogicalType::Utf8));
                0
            });
            return Ok(Self {
                sources,
                schema: TableSchema { columns: cols },
                col_maps: Vec::new(),
                filename_col,
                exact_rows: Some(0),
                estimated_rows: Some(0),
            });
        }

        let mut col_names: Vec<String> = Vec::new();
        let mut col_types: Vec<LogicalType> = Vec::new();
        let mut schemas: Vec<TableSchema> = Vec::with_capacity(sources.len());

        for (idx, (file, src)) in sources.iter().enumerate() {
            let s = src.table_schema();
            if idx == 0 {
                for c in &s.columns {
                    col_names.push(c.name.clone());
                    col_types.push(c.logical_type.unwrap_dict().clone());
                }
            } else {
                if !null_missing_columns {
                    let missing: Vec<&str> = col_names
                        .iter()
                        .filter(|n| !s.columns.iter().any(|c| &c.name == *n))
                        .map(String::as_str)
                        .collect();
                    let extra: Vec<&str> = s
                        .columns
                        .iter()
                        .filter(|c| !col_names.iter().any(|n| n == &c.name))
                        .map(|c| c.name.as_str())
                        .collect();
                    if !missing.is_empty() || !extra.is_empty() {
                        let mut msg = alloc::format!("schema mismatch in '{file}':");
                        if !missing.is_empty() {
                            msg.push_str(&alloc::format!(
                                " missing columns [{}]",
                                missing.join(", ")
                            ));
                        }
                        if !extra.is_empty() {
                            msg.push_str(&alloc::format!(
                                "{} extra columns [{}]",
                                if missing.is_empty() { "" } else { ";" },
                                extra.join(", ")
                            ));
                        }
                        return Err(EngineError::Source(SourceError::new(
                            "union",
                            SourceErrorKind::InvalidArgument,
                            msg,
                        )));
                    }
                }
                for c in &s.columns {
                    let cty = c.logical_type.unwrap_dict();
                    if let Some(pos) = col_names.iter().position(|n| n == &c.name) {
                        col_types[pos] = widen_entry_type(&col_types[pos], cty);
                    } else {
                        col_names.push(c.name.clone());
                        col_types.push(cty.clone());
                    }
                }
            }
            schemas.push(s);
        }

        let col_maps: Vec<Vec<Option<usize>>> = schemas
            .iter()
            .map(|s| {
                col_names
                    .iter()
                    .map(|name| s.columns.iter().position(|c| &c.name == name))
                    .collect()
            })
            .collect();

        let filename_col = if with_filename && !col_names.iter().any(|n| n == "_filename") {
            let pos = col_names.len();
            col_names.push(String::from("_filename"));
            col_types.push(LogicalType::Utf8);
            Some(pos)
        } else {
            None
        };

        let exact_rows = sources
            .iter()
            .try_fold(0u64, |acc, (_, s)| acc.checked_add(s.exact_row_count()?));
        let estimated_rows = sources.iter().fold(None::<usize>, |acc, (_, s)| {
            match (acc, s.row_count_hint()) {
                (Some(a), Some(b)) => Some(a.saturating_add(b)),
                (None, Some(b)) => Some(b),
                (a, None) => a,
            }
        });

        Ok(Self {
            sources,
            schema: TableSchema::from_pairs(col_names.into_iter().zip(col_types)),
            col_maps,
            filename_col,
            exact_rows,
            estimated_rows,
        })
    }

    /// Returns the underlying `(filename, source)` slice.
    #[inline]
    #[must_use]
    pub fn sources(&self) -> &[(String, Arc<dyn TableSource>)] {
        &self.sources
    }
}

#[derive(Clone)]
enum UnionColPlan {
    Child {
        child_proj_pos: usize,
        target_ty: LogicalType,
    },
    MissingNull(LogicalType),
    Filename(String),
}

struct UnionChildEntry {
    file_idx: usize,
    source: Box<dyn DynMorselSource<'static>>,
    col_plan: Vec<UnionColPlan>,
    residual_preds: Vec<ScanPredicate>,
}

struct UnionMorselSource {
    schema: Vec<LogicalType>,
    children: Vec<UnionChildEntry>,
    next_child: AtomicUsize,
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
}

struct UnionMorselCursor<'a> {
    parent: &'a UnionMorselSource,
    cur_idx: Option<usize>,
    cur_cursor: Option<Box<dyn DynMorselCursor<'static> + 'a>>,
    share_children: bool,
    next_local_idx: usize,
    df_state: DynFilterWorkerState,
}

impl DynMorselCursor<'static> for UnionMorselCursor<'_> {
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        check_src_cancel(cancel, "union")?;
        if self
            .parent
            .dynamic_filter
            .as_ref()
            .is_some_and(|s| s.is_always_false())
        {
            return Ok(false);
        }
        loop {
            if self.cur_cursor.is_none() {
                let idx = if self.share_children {
                    let i = self.next_local_idx;
                    self.next_local_idx += 1;
                    i
                } else {
                    self.parent.next_child.fetch_add(1, Ordering::Relaxed)
                };
                if idx >= self.parent.children.len() {
                    return Ok(false);
                }
                self.cur_idx = Some(idx);
                self.cur_cursor = Some(self.parent.children[idx].source.new_cursor());
            }
            let ci = self.cur_idx.unwrap();
            let entry = &self.parent.children[ci];
            let mut raw = VectorBatch::new_with_schema(entry.source.schema(), 0);
            if !self
                .cur_cursor
                .as_mut()
                .unwrap()
                .next_batch(&mut raw, cancel)?
            {
                self.cur_cursor = None;
                self.cur_idx = None;
                continue;
            }
            if raw.is_empty() {
                continue;
            }
            let raw_len = raw.raw_len;
            let mut src_cols: Vec<Option<ColumnVector<'static>>> =
                raw.columns.into_iter().map(Some).collect();
            let mut out_cols = Vec::with_capacity(entry.col_plan.len());
            for cp in &entry.col_plan {
                match cp {
                    UnionColPlan::Child {
                        child_proj_pos,
                        target_ty,
                    } => {
                        let col = src_cols[*child_proj_pos]
                            .take()
                            .expect("union child projection slot");
                        out_cols.push(coerce_column_to_type(col, target_ty, raw_len)?);
                    }
                    UnionColPlan::MissingNull(ty) => {
                        let val = (raw_len > 0).then(|| ValidityBitmap::all_null(raw_len));
                        out_cols.push(ColumnVector::with_validity(
                            ty.clone(),
                            ColumnData::Constant {
                                value: ScalarValue::Null,
                                len: raw_len,
                            },
                            val,
                        ));
                    }
                    UnionColPlan::Filename(name) => {
                        out_cols.push(ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::Constant {
                                value: ScalarValue::Utf8(name.clone()),
                                len: raw_len,
                            },
                        ));
                    }
                }
            }
            let mut nb = make_batch(out_cols, raw_len);
            nb.sel = raw.sel;
            nb.outlier_mask = raw.outlier_mask;
            nb.outlier_rows = raw.outlier_rows;
            nb.batch_seq = ((entry.file_idx as u64) << 32) | (raw.batch_seq & 0xFFFF_FFFF);
            nb.batch_sub_seq = raw.batch_sub_seq;
            if apply_preds_and_slot(
                &mut nb,
                &entry.residual_preds,
                self.parent.dynamic_filter.as_deref(),
                &mut self.df_state,
            ) {
                *out = nb;
                return Ok(true);
            }
        }
    }
}

impl DynMorselSource<'static> for UnionMorselSource {
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.schema
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.children
            .iter()
            .map(|c| c.source.suggested_parallelism())
            .max()
            .unwrap_or(1)
            .max(self.children.len())
    }
    fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'static> + 'a>
    where
        'static: 'a,
    {
        let share_children = self.children.len() <= 1
            || self
                .children
                .iter()
                .any(|c| c.source.suggested_parallelism() > 1);
        Box::new(UnionMorselCursor {
            parent: self,
            cur_idx: None,
            cur_cursor: None,
            share_children,
            next_local_idx: 0,
            df_state: DynFilterWorkerState::default(),
        })
    }
}

fn constant_pred_matches(col: &ColumnVector<'_>, op: &crate::model::columnar::PredicateOp) -> bool {
    let mut sel = Vec::with_capacity(1);
    eval_column_predicate(col, op, None, 1, &mut sel);
    !sel.is_empty()
}

impl TableSource for UnionTableSource {
    fn table_schema(&self) -> TableSchema {
        self.schema.clone()
    }
    fn row_count_hint(&self) -> Option<usize> {
        self.estimated_rows
    }
    fn exact_row_count(&self) -> Option<u64> {
        self.exact_rows
    }
    fn may_drift_schema(&self) -> bool {
        self.sources.iter().any(|(_, s)| s.may_drift_schema())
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
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let out_schema = projected_logical_schema(&self.schema, projection)?;
        let out_cols: Vec<usize> = projection.map_or_else(
            || (0..self.schema.columns.len()).collect(),
            <[usize]>::to_vec,
        );
        let mut children = Vec::with_capacity(self.sources.len());
        'file: for (fi, (filename, src)) in self.sources.iter().enumerate() {
            let child_schema = src.table_schema();
            let mut child_proj: Vec<usize> = Vec::new();
            let mut col_plan: Vec<UnionColPlan> = Vec::with_capacity(out_cols.len());
            let mut out_to_child_proj: Vec<Option<(usize, bool)>> = vec![None; out_cols.len()];

            for (out_pos, &u_col) in out_cols.iter().enumerate() {
                if self.filename_col == Some(u_col) {
                    col_plan.push(UnionColPlan::Filename(filename.clone()));
                } else if let Some(src_ci) = self.col_maps[fi][u_col] {
                    let target_ty = out_schema[out_pos].clone();
                    let same_ty = child_schema.columns[src_ci].logical_type.unwrap_dict()
                        == target_ty.unwrap_dict();
                    let pos = child_proj.len();
                    child_proj.push(src_ci);
                    col_plan.push(UnionColPlan::Child {
                        child_proj_pos: pos,
                        target_ty,
                    });
                    out_to_child_proj[out_pos] = Some((pos, same_ty));
                } else {
                    col_plan.push(UnionColPlan::MissingNull(out_schema[out_pos].clone()));
                }
            }

            let mut child_preds = Vec::new();
            let mut residual_preds = Vec::new();
            for pred in predicates {
                let Some(cp) = col_plan.get(pred.col) else {
                    continue;
                };
                match cp {
                    UnionColPlan::Filename(name) => {
                        let c = ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::Constant {
                                value: ScalarValue::Utf8(name.clone()),
                                len: 1,
                            },
                        );
                        if !constant_pred_matches(&c, &pred.op) {
                            continue 'file;
                        }
                    }
                    UnionColPlan::MissingNull(ty) => {
                        let c = ColumnVector::with_validity(
                            ty.clone(),
                            ColumnData::Constant {
                                value: ScalarValue::Null,
                                len: 1,
                            },
                            Some(ValidityBitmap::all_null(1)),
                        );
                        if !constant_pred_matches(&c, &pred.op) {
                            continue 'file;
                        }
                    }
                    UnionColPlan::Child { .. } => {
                        if let Some((cpos, true)) = out_to_child_proj[pred.col] {
                            child_preds.push(ScanPredicate {
                                col: cpos,
                                op: pred.op.clone(),
                            });
                        } else {
                            residual_preds.push(pred.clone());
                        }
                    }
                }
            }

            let opened = src.open_source(
                Some(&child_proj),
                &child_preds,
                None,
                budget.clone(),
                exec,
                cancel,
            )?;
            children.push(UnionChildEntry {
                file_idx: fi,
                source: opened,
                col_plan,
                residual_preds,
            });
        }

        Ok(Box::new(UnionMorselSource {
            schema: out_schema,
            children,
            next_child: AtomicUsize::new(0),
            dynamic_filter,
        }))
    }
}

/// CSV [`TableSource`] backed by a [`crate::host::ReadAt`] reader.
#[cfg(feature = "fmt-csv")]
pub struct CsvTableSource {
    reader: Arc<dyn crate::host::ReadAt>,
    csv_schema: crate::formats::csv::CsvSchema,
    table_schema: TableSchema,
    opts: crate::formats::csv::CsvOptions,
    estimated_rows: Option<usize>,
}

#[cfg(feature = "fmt-csv")]
impl CsvTableSource {
    /// Sniffs owned CSV `bytes` and constructs a [`CsvTableSource`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, EngineError> {
        Self::from_read_at(Arc::new(crate::host::OwnedReadAt::from_vec(bytes)))
    }
    /// Sniffs `reader` with default [`crate::formats::csv::CsvOptions`].
    pub fn from_read_at(reader: Arc<dyn crate::host::ReadAt>) -> Result<Self, EngineError> {
        Self::from_read_at_with_options(reader, crate::formats::csv::CsvOptions::default())
    }
    /// Sniffs `reader` with explicit `opts`.
    pub fn from_read_at_with_options(
        reader: Arc<dyn crate::host::ReadAt>,
        opts: crate::formats::csv::CsvOptions,
    ) -> Result<Self, EngineError> {
        let csv_schema = crate::formats::csv::sniff_csv_read_at(reader.as_ref(), &opts)
            .map_err(SourceError::from)?;
        let estimated_rows = estimate_line_row_count(reader.as_ref(), csv_schema.data_start);
        let table_schema = TableSchema::from_pairs(
            csv_schema
                .columns
                .iter()
                .map(|c| (c.name.clone(), c.logical_type.clone())),
        );
        Ok(Self {
            reader,
            csv_schema,
            table_schema,
            opts,
            estimated_rows,
        })
    }
}

#[cfg(feature = "fmt-csv")]
impl TableSource for CsvTableSource {
    impl_table_source_meta!(table_schema, |s: &Self| s.estimated_rows);
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        let mut src = crate::formats::csv::CsvReadAtSource::new(
            Arc::clone(&self.reader),
            self.csv_schema.clone(),
            self.opts.clone(),
            projection,
            predicates.to_vec(),
            exec,
            cancel,
        )
        .map_err(SourceError::from)?;
        if let Some(b) = budget {
            src = src.with_budget(b);
        }
        if let Some(slot) = dynamic_filter {
            src = src.with_dynamic_filter(slot);
        }
        Ok(Box::new(src))
    }
}

/// Parquet [`TableSource`] backed by a [`crate::host::ReadAt`] reader with zero-I/O `COUNT(*)`.
#[cfg(feature = "fmt-parquet")]
pub struct ParquetTableSource {
    reader: Arc<dyn crate::host::ReadAt>,
    file_meta: Arc<crate::formats::parquet::ParquetFileMeta>,
    table_schema: TableSchema,
    row_count: u64,
}

#[cfg(feature = "fmt-parquet")]
impl ParquetTableSource {
    /// Opens a Parquet reader by inspecting its footer once and building a [`ParquetTableSource`].
    pub fn from_read_at(reader: Arc<dyn crate::host::ReadAt>) -> Result<Self, EngineError> {
        let probe = crate::formats::parquet::ParquetSource::new(
            Arc::clone(&reader),
            None,
            Vec::new(),
            None,
        )
        .map_err(SourceError::from)?;
        let table_schema = TableSchema::from_pairs(
            probe
                .file_schema()
                .iter()
                .zip(probe.logical_schema())
                .map(|(m, ty)| (m.name.clone(), ty)),
        );
        Ok(Self {
            reader,
            file_meta: probe.file_meta(),
            table_schema,
            row_count: probe.num_rows(),
        })
    }
}

#[cfg(feature = "fmt-parquet")]
impl TableSource for ParquetTableSource {
    impl_table_source_meta!(table_schema, |s: &Self| usize::try_from(s.row_count).ok());
    fn exact_row_count(&self) -> Option<u64> {
        Some(self.row_count)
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
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if projection == Some(&[]) && predicates.is_empty() && dynamic_filter.is_none() {
            return Ok(Box::new(RowCountMorselSource {
                format: "parquet",
                row_count: self.row_count,
                next_chunk: core::sync::atomic::AtomicU64::new(0),
            }));
        }
        let opts = crate::formats::parquet::ParquetReadOptions {
            projection: projection.map(<[usize]>::to_vec),
            predicates: predicates.to_vec(),
            budget,
            target_parallelism: exec.parallelism().max(1),
            dynamic_filter,
            ..Default::default()
        };
        let src = crate::formats::parquet::ParquetSource::with_file_meta(
            Arc::clone(&self.reader),
            Arc::clone(&self.file_meta),
            opts,
        )
        .map_err(SourceError::from)?;
        Ok(Box::new(crate::formats::parquet::ParquetMorselSource::new(
            src,
        )))
    }
}

/// NDJSON [`TableSource`] backed by a [`crate::host::ReadAt`] reader (or owned bytes via
/// [`Self::from_bytes`]), streaming through [`crate::formats::json::NdjsonReadAtSource`].
#[cfg(feature = "fmt-json")]
pub struct NdjsonTableSource {
    reader: Arc<dyn crate::host::ReadAt>,
    table_schema: TableSchema,
    estimated_rows: Option<usize>,
}

#[cfg(feature = "fmt-json")]
impl NdjsonTableSource {
    /// Constructs an [`NdjsonTableSource`] from owned bytes with an explicit [`TableSchema`].
    #[must_use]
    pub fn new(bytes: Vec<u8>, table_schema: TableSchema) -> Self {
        Self::from_read_at_with_schema(
            Arc::new(crate::host::OwnedReadAt::from_vec(bytes)),
            table_schema,
        )
    }

    /// Constructs an [`NdjsonTableSource`] from `reader` with an explicit [`TableSchema`].
    #[must_use]
    pub fn from_read_at_with_schema(
        reader: Arc<dyn crate::host::ReadAt>,
        table_schema: TableSchema,
    ) -> Self {
        let estimated_rows = estimate_line_row_count(reader.as_ref(), 0);
        Self {
            reader,
            table_schema,
            estimated_rows,
        }
    }

    /// Infers a [`TableSchema`] from up to 64 leading JSON object lines in `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, EngineError> {
        Self::from_read_at(Arc::new(crate::host::OwnedReadAt::from_vec(bytes)))
    }

    /// Infers a [`TableSchema`] by sampling up to 64 non-empty JSON lines in `reader`.
    pub fn from_read_at(reader: Arc<dyn crate::host::ReadAt>) -> Result<Self, EngineError> {
        let lines = read_sample_lines(reader.as_ref(), 64)?;
        let (mut objects, mut key_buf, mut override_schema) =
            (Vec::with_capacity(lines.len()), Vec::new(), None);
        for (idx, line) in lines.iter().enumerate() {
            let tape = match crate::formats::json::build(line) {
                Ok(t) => t,
                Err(e) if idx == 0 => return Err(EngineError::Source(SourceError::from(e))),
                Err(_) => break,
            };
            match tape.nodes().first().and_then(|n| n.kind()) {
                Some(NodeKind::Object) => {
                    objects.push(BatchTableSource::extract_tape_object_fields(
                        &tape,
                        0,
                        &mut key_buf,
                    ));
                }
                Some(_) if idx == 0 => {
                    override_schema = Some(BatchTableSource::from_tree_tape(&tape)?.table_schema());
                    break;
                }
                _ => {}
            }
        }
        let schema = match override_schema {
            Some(s) => s,
            None if objects.is_empty() => TableSchema::default(),
            None => BatchTableSource::from_object_entries(objects)?.table_schema(),
        };
        Ok(Self::from_read_at_with_schema(reader, schema))
    }
}

#[cfg(feature = "fmt-json")]
fn read_sample_lines(
    reader: &dyn crate::host::ReadAt,
    max_lines: usize,
) -> Result<Vec<Vec<u8>>, EngineError> {
    let collect = |bytes: &[u8], tail: bool| -> Vec<Vec<u8>> {
        let slice = if tail {
            bytes
        } else if let Some(nl) = bytes.iter().rposition(|&b| b == b'\n') {
            &bytes[..nl]
        } else {
            return Vec::new();
        };
        slice
            .split(|&b| b == b'\n')
            .filter(|l| !l.iter().all(u8::is_ascii_whitespace))
            .take(max_lines)
            .map(<[u8]>::to_vec)
            .collect()
    };
    if let Some(bytes) = reader.as_slice() {
        return Ok(collect(bytes, true));
    }
    let total = reader.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let mut cap = total.min(64 * 1024) as usize;
    let mut buf = vec![0u8; cap];
    reader.read_exact_at(0, &mut buf)?;
    loop {
        let at_end = (buf.len() as u64) >= total || buf.len() >= 16 * 1024 * 1024;
        let lines = collect(&buf, at_end);
        if !lines.is_empty() || at_end {
            return Ok(lines);
        }
        let old = buf.len();
        cap = cap
            .saturating_mul(2)
            .min(total.min(16 * 1024 * 1024) as usize);
        buf.resize(cap, 0);
        reader.read_exact_at(old as u64, &mut buf[old..])?;
    }
}

#[cfg(feature = "fmt-json")]
fn derive_ndjson_prefilter_needles(predicates: &[ScanPredicate]) -> Option<Vec<&[u8]>> {
    fn safe(v: &ScalarValue) -> Option<&[u8]> {
        match v {
            ScalarValue::Utf8(s)
                if !s.is_empty() && !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') =>
            {
                Some(s.as_bytes())
            }
            _ => None,
        }
    }
    let mut best: Option<Vec<&[u8]>> = None;
    for p in predicates {
        match &p.op {
            PredicateOp::Cmp(CmpOp::Eq, v) => {
                if let Some(b) = safe(v) {
                    return Some(vec![b]);
                }
            }
            PredicateOp::InList(vs) if !vs.is_empty() && vs.len() <= 16 => {
                if let Some(ns) = vs.iter().map(safe).collect::<Option<Vec<_>>>()
                    && best.as_ref().is_none_or(|b| ns.len() < b.len())
                {
                    best = Some(ns);
                }
            }
            _ => {}
        }
    }
    best
}

#[cfg(feature = "fmt-json")]
impl TableSource for NdjsonTableSource {
    impl_table_source_meta!(table_schema, |s: &Self| s.estimated_rows);
    fn may_drift_schema(&self) -> bool {
        true
    }
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        _: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        use crate::model::columnar::{ColSpec, Duplicates, NumericDriftMode, ProjectionPlan};
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let _ = projected_logical_schema(&self.table_schema, projection)?;
        let cols: Vec<usize> = projection.map_or_else(
            || (0..self.table_schema.columns.len()).collect(),
            <[usize]>::to_vec,
        );
        let paths: Vec<[&str; 1]> = cols
            .iter()
            .map(|&c| [self.table_schema.columns[c].name.as_str()])
            .collect();
        let pairs: Vec<_> = paths
            .iter()
            .zip(&cols)
            .map(|(p, &c)| {
                let spec = match self.table_schema.columns[c].logical_type {
                    LogicalType::Bool => ColSpec::Bool,
                    LogicalType::Int32 | LogicalType::Int64 => ColSpec::AdaptiveNumeric,
                    LogicalType::Float64 => ColSpec::Float64,
                    LogicalType::Utf8 => ColSpec::Utf8,
                    _ => ColSpec::Dynamic,
                };
                (p.as_slice(), spec)
            })
            .collect();
        let plan = ProjectionPlan::compile(&pairs, Duplicates::Last, NumericDriftMode::Sql3vl)
            .map_err(|_| EngineError::InvalidPlan("failed to compile NDJSON projection plan"))?;
        let needles = derive_ndjson_prefilter_needles(predicates);
        let opts = crate::formats::json::NdjsonScanOptions {
            prefilter: needles
                .as_deref()
                .map_or(crate::formats::json::PrefilterMode::Strict, |ns| {
                    crate::formats::json::PrefilterMode::RelaxedSkip { needles: ns }
                }),
            ..Default::default()
        };
        let src = crate::formats::json::NdjsonReadAtSource::new(
            Arc::clone(&self.reader),
            plan,
            opts,
            budget,
        )?;
        Ok(wrap_filtered(src, predicates, dynamic_filter))
    }
}

/// Apache Arrow IPC [`TableSource`] supporting parallel IPC Files (`ARROW1`) and IPC Streams.
#[cfg(feature = "fmt-arrow")]
pub struct ArrowTableSource {
    backing: ArrowBacking,
    table_schema: TableSchema,
}

#[cfg(feature = "fmt-arrow")]
enum ArrowBacking {
    File(Arc<dyn crate::host::ReadAt>),
    Stream(Arc<[OwnedBatch]>),
}

#[cfg(feature = "fmt-arrow")]
impl ArrowTableSource {
    /// Opens an Arrow IPC File or Stream from owned `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, EngineError> {
        Self::from_read_at(Arc::new(crate::host::OwnedReadAt::from_vec(bytes)))
    }

    /// Opens an Arrow IPC File or Stream from a [`crate::host::ReadAt`] reader.
    pub fn from_read_at(reader: Arc<dyn crate::host::ReadAt>) -> Result<Self, EngineError> {
        use crate::formats::arrow as a;
        let mut magic = [0u8; 6];
        let is_file = reader.len() >= 6
            && reader.read_exact_at(0, &mut magic).is_ok()
            && &magic == a::ARROW_MAGIC;
        let (schema, backing) = if is_file {
            let probe = a::ArrowFileSource::new(Arc::clone(&reader), Default::default())
                .map_err(SourceError::from)?;
            (probe.arrow_schema().clone(), ArrowBacking::File(reader))
        } else {
            let len = usize::try_from(reader.len()).map_err(|_| EngineError::OutOfMemory)?;
            let mut buf = vec![0u8; len];
            if len > 0 {
                reader.read_exact_at(0, &mut buf)?;
            }
            let (sh, bs) = a::read_arrow_stream(buf.as_slice(), Default::default())
                .map_err(SourceError::from)?;
            (sh, ArrowBacking::Stream(Arc::from(bs)))
        };
        let table_schema = TableSchema::from_pairs(schema.fields.into_iter().map(|f| {
            let ty = f.logical_type();
            (f.name, ty)
        }));
        Ok(Self {
            backing,
            table_schema,
        })
    }
}

#[cfg(feature = "fmt-arrow")]
impl TableSource for ArrowTableSource {
    impl_table_source_meta!(table_schema, |s: &Self| match &s.backing {
        ArrowBacking::Stream(bs) => Some(bs.iter().map(VectorBatch::len).sum()),
        ArrowBacking::File(_) => None,
    });
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        _: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        match &self.backing {
            ArrowBacking::File(r) => {
                let opts = crate::formats::arrow::ArrowReadOptions {
                    projection: projection.map(<[usize]>::to_vec),
                    budget,
                    ..Default::default()
                };
                let mut src = crate::formats::arrow::ArrowFileSource::new(Arc::clone(r), opts)
                    .map_err(SourceError::from)?;
                if !predicates.is_empty() {
                    src = src.with_predicates(predicates.to_vec());
                }
                Ok(wrap_filtered(src, &[], dynamic_filter))
            }
            ArrowBacking::Stream(bs) => {
                let schema = projected_logical_schema(&self.table_schema, projection)?;
                Ok(wrap_filtered(
                    OwnedBatchMorselSource::new(
                        Arc::clone(bs),
                        schema,
                        projection.map(<[usize]>::to_vec),
                    ),
                    predicates,
                    dynamic_filter,
                ))
            }
        }
    }
}

/// Native `.sty` (`STYF v1.0`) [`TableSource`] backed by a [`crate::host::ReadAt`] reader with
/// zero-I/O `COUNT(*)`, zone-map + SBBF pruning, late materialization, and sketch-hydrated
/// [`TableStats`].
#[cfg(feature = "fmt-sty")]
pub struct StyTableSource {
    reader: Arc<dyn crate::host::ReadAt>,
    meta: Arc<crate::formats::sty::StyFileMeta>,
    table_schema: TableSchema,
}

#[cfg(feature = "fmt-sty")]
impl StyTableSource {
    /// Opens a `.sty` container from owned `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, EngineError> {
        Self::from_read_at(Arc::new(crate::host::OwnedReadAt::from_vec(bytes)))
    }

    /// Opens a `.sty` container from a [`crate::host::ReadAt`] reader by auditing its footer once.
    pub fn from_read_at(reader: Arc<dyn crate::host::ReadAt>) -> Result<Self, EngineError> {
        let probe = crate::formats::sty::StyReader::open(
            Arc::clone(&reader),
            &crate::formats::sty::StyReadOptions::default(),
        )
        .map_err(SourceError::from)?;
        let meta = probe.meta_arc();
        let table_schema =
            TableSchema::from_pairs(meta.column_names().into_iter().zip(meta.logical_types()));
        Ok(Self {
            reader,
            meta,
            table_schema,
        })
    }
}

#[cfg(feature = "fmt-sty")]
impl TableSource for StyTableSource {
    impl_table_source_meta!(table_schema, |s: &Self| usize::try_from(s.meta.row_count())
        .ok());

    fn exact_row_count(&self) -> Option<u64> {
        Some(self.meta.row_count())
    }

    fn table_stats(&self) -> Option<TableStats> {
        use crate::engine::sketches::UltraLogLog;
        use crate::formats::sty::stats::{parse_ull_wire_registers, stat_flags};

        let n_cols = self.meta.column_count();
        let mut columns = Vec::with_capacity(n_cols);
        for ci in 0..n_cols {
            let ty = &self.table_schema.columns[ci].logical_type;
            let mut cs = ColumnStats::default();
            if let Some(zm) = self.meta.column_zone_map(ci) {
                cs.null_count = Some(zm.null_count);
                let (min, max) = zm.to_min_max_scalars(ty, self.meta.string_pool());
                cs.min = min;
                cs.max = max;
                if (zm.stat_flags & stat_flags::EXACT_NDV) != 0
                    && zm.distinct_count_exact_or_est != u32::MAX
                {
                    cs.ndv = Some(u64::from(zm.distinct_count_exact_or_est));
                }
            }
            if cs.ndv.is_none()
                && let Some(blob) = self.meta.column_ull_sketch_blob(ci)
                && let Some(regs) = parse_ull_wire_registers(blob)
            {
                let mut framed = Vec::with_capacity(1 + regs.len());
                framed.push(1u8);
                framed.extend_from_slice(regs);
                if let Some(ull) = UltraLogLog::decode(&framed) {
                    let est = ull.estimate_i64().max(0) as u64;
                    cs.ndv = Some(est);
                }
            }
            if cs.ndv.is_none()
                && let Some(zm) = self.meta.column_zone_map(ci)
                && zm.distinct_count_exact_or_est != u32::MAX
            {
                cs.ndv = Some(u64::from(zm.distinct_count_exact_or_est));
            }
            columns.push(cs);
        }
        Some(TableStats {
            row_count: self.meta.row_count(),
            columns,
            ..TableStats::default()
        })
    }

    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        _: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if projection == Some(&[]) && predicates.is_empty() && dynamic_filter.is_none() {
            return Ok(Box::new(RowCountMorselSource {
                format: "sty",
                row_count: self.meta.row_count(),
                next_chunk: core::sync::atomic::AtomicU64::new(0),
            }));
        }
        let opts = crate::formats::sty::StyReadOptions {
            projection: projection.map(<[usize]>::to_vec),
            predicates: predicates.to_vec(),
            budget,
            dynamic_filter,
            ..Default::default()
        };
        let src = crate::formats::sty::StyFileSource::with_meta(
            Arc::clone(&self.reader),
            Arc::clone(&self.meta),
            opts,
        )
        .map_err(SourceError::from)?;
        Ok(Box::new(src))
    }
}

/// Spreadsheet (`.xlsx` / `.xlsm` / `.ods`) [`TableSource`] for SQL, `jq`, and `sq` queries.
#[cfg(feature = "fmt-sheet")]
pub struct SheetTableSource {
    inner: BatchTableSource,
    row_count: usize,
}

#[cfg(feature = "fmt-sheet")]
impl SheetTableSource {
    /// Opens an `.xlsx`/`.xlsm`/`.ods` workbook from `bytes` with explicit
    /// [`crate::formats::sheet::SheetReadOptions`] (enabling `--sheet` selection and
    /// `--eval-formulas`).
    pub fn from_bytes_with_options(
        bytes: &[u8],
        opts: crate::formats::sheet::SheetReadOptions,
    ) -> Result<Self, EngineError> {
        Self::from_bytes_inner(bytes, None, &opts)
    }

    /// Opens an `.xlsx`/`.xlsm`/`.ods` workbook from `bytes` with optional expected format check.
    pub fn from_bytes(
        bytes: &[u8],
        expected_fmt: Option<crate::model::format::FormatId>,
        has_header: bool,
    ) -> Result<Self, EngineError> {
        let opts = crate::formats::sheet::SheetReadOptions {
            has_header,
            ..Default::default()
        };
        Self::from_bytes_inner(bytes, expected_fmt, &opts)
    }

    fn from_bytes_inner(
        bytes: &[u8],
        expected_fmt: Option<crate::model::format::FormatId>,
        opts: &crate::formats::sheet::SheetReadOptions,
    ) -> Result<Self, EngineError> {
        use crate::formats::sheet::{SheetFormat, SheetReader};
        let reader = SheetReader::open(bytes).map_err(SourceError::from)?;
        if let Some(fmt) = expected_fmt
            && (fmt == crate::model::format::FormatId::Xlsx)
                != (reader.format() == SheetFormat::Xlsx)
        {
            return Err(EngineError::Source(SourceError::new(
                fmt.name(),
                SourceErrorKind::Corrupt,
                "spreadsheet container mismatch",
            )));
        }
        let (sh, batches) = reader.read_batches(opts).map_err(SourceError::from)?;
        let row_count = batches.iter().map(VectorBatch::len).sum();
        let schema =
            TableSchema::from_pairs(sh.columns.into_iter().map(|c| (c.name, c.logical_type)));
        Ok(Self {
            inner: BatchTableSource::new(schema, batches),
            row_count,
        })
    }
}

#[cfg(feature = "fmt-sheet")]
impl TableSource for SheetTableSource {
    fn table_schema(&self) -> TableSchema {
        self.inner.table_schema()
    }
    fn row_count_hint(&self) -> Option<usize> {
        Some(self.row_count)
    }
    fn exact_row_count(&self) -> Option<u64> {
        Some(self.row_count as u64)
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
        self.inner
            .open_source(projection, predicates, dynamic_filter, budget, exec, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel};
    use crate::ops::query::QueryEngine;

    #[test]
    fn union_table_source_widening_filename_exact_count_and_mismatch() {
        let s1 = TableSchema::from_pairs([("id", LogicalType::Int32), ("v", LogicalType::Int64)]);
        let s2 = TableSchema::from_pairs([("id", LogicalType::Int64), ("v", LogicalType::Float64)]);
        let t1: Arc<dyn TableSource> = Arc::new(
            BatchTableSource::from_rows(
                s1,
                &[
                    vec![ScalarValue::Int32(1), ScalarValue::Int64(10)],
                    vec![ScalarValue::Int32(2), ScalarValue::Int64(20)],
                ],
            )
            .unwrap(),
        );
        let t2: Arc<dyn TableSource> = Arc::new(
            BatchTableSource::from_rows(
                s2,
                &[vec![ScalarValue::Int64(3), ScalarValue::Float64(30.5)]],
            )
            .unwrap(),
        );

        let u = Arc::new(
            UnionTableSource::new(
                vec![
                    (String::from("a.csv"), Arc::clone(&t1)),
                    (String::from("b.csv"), Arc::clone(&t2)),
                ],
                true,
                false,
            )
            .unwrap(),
        );
        assert_eq!(u.exact_row_count(), Some(3));
        assert!(u.row_lookup().is_none());
        let eng = QueryEngine::new().with_primary(u);
        let cnt = eng.query_sql_serial("SELECT COUNT(*) FROM input").unwrap();
        assert_eq!(cnt.rows(), vec![vec![ScalarValue::Int64(3)]]);
        let rows = eng
            .query_sql_serial("SELECT id, v, _filename FROM input ORDER BY id")
            .unwrap()
            .rows();
        assert_eq!(
            rows,
            vec![
                vec![
                    ScalarValue::Int64(1),
                    ScalarValue::Float64(10.0),
                    ScalarValue::Utf8(String::from("a.csv")),
                ],
                vec![
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(20.0),
                    ScalarValue::Utf8(String::from("a.csv")),
                ],
                vec![
                    ScalarValue::Int64(3),
                    ScalarValue::Float64(30.5),
                    ScalarValue::Utf8(String::from("b.csv")),
                ],
            ]
        );
        let pruned = eng
            .query_sql_serial("SELECT id FROM input WHERE _filename = 'b.csv'")
            .unwrap()
            .rows();
        assert_eq!(pruned, vec![vec![ScalarValue::Int64(3)]]);

        // Schema mismatch error names file and columns when `null_missing_columns == false`.
        let s3 =
            TableSchema::from_pairs([("id", LogicalType::Int64), ("extra", LogicalType::Utf8)]);
        let t3: Arc<dyn TableSource> = Arc::new(
            BatchTableSource::from_rows(
                s3,
                &[vec![
                    ScalarValue::Int64(4),
                    ScalarValue::Utf8(String::from("x")),
                ]],
            )
            .unwrap(),
        );
        let err = UnionTableSource::new(
            vec![
                (String::from("a.csv"), Arc::clone(&t1)),
                (String::from("bad.csv"), Arc::clone(&t3)),
            ],
            false,
            false,
        )
        .err()
        .unwrap();
        let emsg = alloc::format!("{err}");
        assert!(emsg.contains("bad.csv"), "{emsg}");
        assert!(emsg.contains("v") && emsg.contains("extra"), "{emsg}");

        // `null_missing_columns == true` pads missing columns with NULL.
        let u_pad = Arc::new(
            UnionTableSource::new(
                vec![(String::from("a.csv"), t1), (String::from("bad.csv"), t3)],
                true,
                true,
            )
            .unwrap(),
        );
        let eng_pad = QueryEngine::new().with_primary(u_pad);
        let pad_rows = eng_pad
            .query_sql_serial("SELECT id, v, extra, _filename FROM input ORDER BY id")
            .unwrap()
            .rows();
        assert_eq!(pad_rows.len(), 3);
        assert_eq!(pad_rows[0][2], ScalarValue::Null);
        assert_eq!(pad_rows[2][1], ScalarValue::Null);
        assert_eq!(pad_rows[2][2], ScalarValue::Utf8(String::from("x")));

        // Default `open_source_with_hint` delegates cleanly.
        let ms = eng_pad
            .primary_source()
            .unwrap()
            .open_source_with_hint(
                None,
                &[],
                None,
                None,
                &ScanHint::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
        assert_eq!(ms.schema().len(), 4);

        // Regression: `UnionTableSource` preserves `Dictionary` columns without ScalarValue boxing
        // and reflects single-child parallelism.
        let dict_vals = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    crate::model::columnar::StringView::new_inline(b"alpha"),
                    crate::model::columnar::StringView::new_inline(b"beta"),
                ],
                buffers: crate::model::columnar::BufferBackingList::Empty,
            },
        );
        let dict_col = ColumnVector::wrap_dictionary(vec![0, 1, 0], &dict_vals);
        let dict_batch = VectorBatch::dense(vec![dict_col], 3, 0);
        let dict_src: Arc<dyn TableSource> = Arc::new(BatchTableSource::new(
            TableSchema::from_pairs([("tag", LogicalType::Utf8)]),
            vec![dict_batch.clone(), dict_batch],
        ));
        let u_single =
            UnionTableSource::new(vec![(String::from("only.parquet"), dict_src)], false, false)
                .unwrap();
        let u_ms = u_single
            .open_source(None, &[], None, None, &InlineExecutor, &NeverCancel)
            .unwrap();
        assert!(
            u_ms.suggested_parallelism() >= 2,
            "single-file union must inherit child suggested_parallelism (got {})",
            u_ms.suggested_parallelism()
        );
        let mut cur = u_ms.new_cursor();
        let mut out_b = VectorBatch::new_with_schema(u_ms.schema(), 0);
        assert!(cur.next_batch(&mut out_b, &NeverCancel).unwrap());
        assert!(
            matches!(out_b.columns[0].data, ColumnData::Dictionary { .. }),
            "dictionary encoding must be preserved through UnionTableSource"
        );
    }
}
