//! Capability-driven unified query router and executor (`ops::query`).
//!
//! Compiles SQL via [`crate::lang::sql`], optimizes plans via the 3-stage multi-dialect optimizer
//! [`crate::engine::opt`], and executes over any [`TableSource`] (in-memory `VectorBatch`es,
//! CSV, Parquet, NDJSON, or [`crate::model::TreeTape`]) without branching on format identity or
//! query language.

#![forbid(unsafe_code)]

mod exec;
mod jq_wire;
mod sq_wire;

/// Re-exported zero-DOM `--stream` and fused `fromstream` APIs for source compatibility.
pub mod stream {
    #[cfg(feature = "fmt-json")]
    pub use crate::formats::json::stream::{fromstream_json_truncated, stream_json_zero_dom};
    pub use crate::model::stream::{
        FusedFromStream, JsonStreamConfig, StreamEvent, StreamPathStep, StreamSink,
    };
}

pub use crate::lang::is_format_tag;
pub use jq_wire::{JqQueryResult, JqStreamOutcome, RegistryEmbedHook, validate_embed_tag};
pub use sq_wire::{SqCheckResult, SqFinding, SqLoc, SqQueryResult, SqRunOptions, SqSeverity};
pub use stream::{FusedFromStream, JsonStreamConfig, StreamEvent, StreamPathStep};
#[cfg(feature = "fmt-json")]
pub use stream::{fromstream_json_truncated, stream_json_zero_dom};

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::engine::opt::{OptimizedPlan, OptimizerConfig, format_plan_tree, optimize_plan};
use crate::engine::stdlib::scalars_to_column;
use crate::engine::{
    BatchSink, DynMorselSource, EngineConfig, EngineError, MorselSource, PipelineGraph,
    QueryProfile,
};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, NeverCancel, NoopClock};
use crate::ir::PlanArena;
use crate::lang::sql::{
    CompiledSql, SqlCatalog, SqlError, SqlOptions, TableSchema, compile_sql_with_options,
};
use crate::model::columnar::{
    BudgetAccount, ColumnData, ColumnPredicate, ColumnStats, DynamicFilter, DynamicFilterSlot,
    LogicalType, OwnedBatch, ScalarValue, ScanPredicate, SelectivityGate, TableStats, VectorBatch,
    apply_dynamic_filters_to_batch, eval_column_predicate,
};
#[cfg(feature = "fmt-json")]
use crate::model::columnar::{CmpOp, PredicateOp};
use crate::model::{NodeKind, SourceError, SourceErrorKind, TreeTape};

pub(super) const MAX_EMBED_DEPTH: usize = 8;

/// Unified error returned by [`QueryEngine`] compilation or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum QueryError {
    /// SQL lexical, syntax, or semantic compilation error.
    Sql(SqlError),
    /// `sq` lexical, syntax, semantic, or module compilation error.
    Sq(crate::lang::sq::SqError),
    /// `sq` runtime evaluation, validation, or update error.
    SqRuntime(String),
    /// Vectorized planning or execution error.
    Engine(EngineError),
    /// Navigation (`jsonpath` / `xpath` / `css`) evaluation error.
    Nav(crate::engine::nav::NavError),
    /// Embedded language provider was missing or returned an error.
    Embed(String),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sql(e) => fmt::Display::fmt(e, f),
            Self::Sq(e) => fmt::Display::fmt(e, f),
            Self::SqRuntime(m) => write!(f, "sq runtime error: {m}"),
            Self::Engine(e) => fmt::Display::fmt(e, f),
            Self::Nav(e) => fmt::Display::fmt(e, f),
            Self::Embed(m) => write!(f, "embed error: {m}"),
        }
    }
}

impl core::error::Error for QueryError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Sql(e) => Some(e),
            Self::Sq(e) => Some(e),
            Self::Engine(e) => Some(e),
            Self::Nav(e) => Some(e),
            _ => None,
        }
    }
}

impl From<crate::engine::nav::NavError> for QueryError {
    #[inline]
    fn from(e: crate::engine::nav::NavError) -> Self {
        Self::Nav(e)
    }
}

impl From<SqlError> for QueryError {
    #[inline]
    fn from(e: SqlError) -> Self {
        Self::Sql(e)
    }
}

impl From<EngineError> for QueryError {
    #[inline]
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}

/// Format-agnostic capability trait backing any queryable relation (in-memory batches, CSV,
/// Parquet, NDJSON, or `TreeTape`) without branching on format identity.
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

fn projected_logical_schema(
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

fn apply_preds_and_slot(
    batch: &mut VectorBatch<'_>,
    predicates: &[ScanPredicate],
    dynamic_filter: Option<&DynamicFilterSlot>,
    state: &mut DynFilterWorkerState,
) -> bool {
    if !predicates.is_empty() {
        filter_batch_predicates(batch, predicates, &mut state.sel);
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
    let cur_gen = slot.generation();
    if cur_gen != 0 {
        if cur_gen != state.dyn_gen {
            state.dyn_filters = slot.filters_snapshot();
            state.dyn_pred = slot.snapshot();
            state.dyn_gen = cur_gen;
            state.dyn_gates.clear();
        }
        if let Some(filters) = &state.dyn_filters {
            apply_dynamic_filters_to_batch(filters, batch, &mut state.sel, &mut state.dyn_gates);
        } else if let Some(pred) = &state.dyn_pred {
            filter_batch_predicates(batch, pred.predicates(), &mut state.sel);
        }
    }
    !batch.is_empty()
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
                nb.sel = src.sel.clone();
                nb.outlier_mask = src.outlier_mask.clone();
                nb.outlier_rows = src.outlier_rows.clone();
                nb
            }
            None => src.clone(),
        };
        if self.has_explicit_seq {
            out.batch_seq = src.batch_seq;
            out.batch_sub_seq = src.batch_sub_seq;
        } else {
            out.batch_seq = idx as u64;
        }
        Ok(true)
    }
}

#[cfg(feature = "fmt-parquet")]
struct RowCountMorselSource {
    row_count: u64,
    next_chunk: core::sync::atomic::AtomicU64,
}

#[cfg(feature = "fmt-parquet")]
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
        check_src_cancel(cancel, "parquet")?;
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
    src: S,
    predicates: &[ScanPredicate],
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
) -> Box<dyn DynMorselSource<'static>> {
    if predicates.is_empty() && dynamic_filter.is_none() {
        Box::new(src)
    } else {
        Box::new(FilteringMorselSource {
            inner: src,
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
    let total_len = reader.len();
    let start = data_start as u64;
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
    let avg_line_len = ((last_nl + 1) as u64)
        .checked_div(lines)
        .unwrap_or(sample.len() as u64)
        .max(1);
    Some(usize::try_from(data_bytes.div_ceil(avg_line_len).max(1)).unwrap_or(usize::MAX))
}

pub(super) fn make_batch(
    columns: Vec<crate::model::columnar::ColumnVector<'static>>,
    raw_len: usize,
) -> OwnedBatch {
    OwnedBatch {
        columns,
        sel: None,
        raw_len,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

pub(super) fn single_col_batch(
    ty: LogicalType,
    vals: &[ScalarValue],
) -> Result<Vec<OwnedBatch>, EngineError> {
    Ok(if vals.is_empty() {
        Vec::new()
    } else {
        vec![make_batch(vec![scalars_to_column(ty, vals)?], vals.len())]
    })
}

pub(super) fn format_explain_analyze_text(plan: &PlanArena, profile: &QueryProfile) -> String {
    alloc::format!(
        "== Optimized Physical Plan ==\n{}\n== Execution Profile ==\n{}",
        format_plan_tree(plan),
        profile.format_explain_analyze()
    )
}

pub(super) fn rows_to_batch(
    schema: &[LogicalType],
    rows: &[Vec<ScalarValue>],
) -> Result<Vec<OwnedBatch>, EngineError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let mut columns = Vec::with_capacity(schema.len());
    for (c, ty) in schema.iter().enumerate() {
        let vals: Vec<ScalarValue> = rows
            .iter()
            .map(|r| r.get(c).cloned().unwrap_or(ScalarValue::Null))
            .collect();
        columns.push(scalars_to_column(ty.clone(), &vals)?);
    }
    Ok(vec![make_batch(columns, rows.len())])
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
        let tys: Vec<LogicalType> = schema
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
    pub(super) fn from_object_entries<I, F>(objects: I) -> Result<Self, EngineError>
    where
        I: IntoIterator<Item = F>,
        F: IntoIterator<Item = (String, ScalarValue)>,
    {
        let (mut col_names, mut col_types): (Vec<String>, Vec<LogicalType>) =
            (Vec::new(), Vec::new());
        let mut rows: Vec<Vec<ScalarValue>> = Vec::new();
        for fields in objects {
            let mut row = vec![ScalarValue::Null; col_names.len()];
            for (key, val) in fields {
                let vty = val.logical_type();
                let cpos = if let Some(p) = col_names.iter().position(|n| n == &key) {
                    let cur = &mut col_types[p];
                    if *cur == LogicalType::Null {
                        *cur = vty;
                    } else if vty != LogicalType::Null && *cur != vty {
                        *cur = match (&*cur, &vty) {
                            (
                                LogicalType::Int32
                                | LogicalType::Int64
                                | LogicalType::UInt64
                                | LogicalType::Decimal { .. },
                                LogicalType::Float64,
                            )
                            | (
                                LogicalType::Float64,
                                LogicalType::Int32
                                | LogicalType::Int64
                                | LogicalType::UInt64
                                | LogicalType::Decimal { .. },
                            ) => LogicalType::Float64,
                            (LogicalType::Int32, LogicalType::Int64)
                            | (LogicalType::Int64, LogicalType::Int32) => LogicalType::Int64,
                            (
                                LogicalType::Int32
                                | LogicalType::Int64
                                | LogicalType::UInt64
                                | LogicalType::Decimal {
                                    precision: 20,
                                    scale: 0,
                                },
                                LogicalType::Int32
                                | LogicalType::Int64
                                | LogicalType::UInt64
                                | LogicalType::Decimal {
                                    precision: 20,
                                    scale: 0,
                                },
                            ) => LogicalType::Decimal {
                                precision: 20,
                                scale: 0,
                            },
                            _ => LogicalType::Variant,
                        };
                    }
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
                *slot = match (ty, core::mem::replace(slot, ScalarValue::Null)) {
                    (LogicalType::Int64, ScalarValue::Int32(n)) => ScalarValue::Int64(i64::from(n)),
                    (LogicalType::Float64, ScalarValue::Int32(n)) => {
                        ScalarValue::Float64(f64::from(n))
                    }
                    (LogicalType::Float64, ScalarValue::Int64(n)) => ScalarValue::Float64(n as f64),
                    (LogicalType::Float64, ScalarValue::UInt64(n)) => {
                        ScalarValue::Float64(n as f64)
                    }
                    (
                        LogicalType::Decimal {
                            precision: 20,
                            scale: 0,
                        },
                        ScalarValue::Int32(n),
                    ) => ScalarValue::Decimal128 {
                        value: i128::from(n),
                        precision: 20,
                        scale: 0,
                    },
                    (
                        LogicalType::Decimal {
                            precision: 20,
                            scale: 0,
                        },
                        ScalarValue::Int64(n),
                    ) => ScalarValue::Decimal128 {
                        value: i128::from(n),
                        precision: 20,
                        scale: 0,
                    },
                    (
                        LogicalType::Decimal {
                            precision: 20,
                            scale: 0,
                        },
                        ScalarValue::UInt64(n),
                    ) => ScalarValue::Decimal128 {
                        value: i128::from(n),
                        precision: 20,
                        scale: 0,
                    },
                    (_, v) => v,
                };
            }
        }
        Self::from_rows(
            TableSchema::from_pairs(col_names.into_iter().zip(col_types)),
            &rows,
        )
    }

    fn extract_tape_object_fields(
        tape: &TreeTape<'_>,
        obj_idx: usize,
        key_buf: &mut Vec<u8>,
    ) -> Vec<(String, ScalarValue)> {
        let nodes = tape.nodes();
        let mut fields = Vec::new();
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
                let end = nodes[0].n() as usize;
                let mut idx = 1usize;
                while idx < end && idx < nodes.len() {
                    if nodes[idx].kind() == Some(NodeKind::Object) {
                        obj_roots.push(idx);
                    }
                    idx = tape.next_sibling(idx);
                }
            }
            Some(NodeKind::Object) => obj_roots.push(0),
            _ => match tape.to_scalar(0) {
                ScalarValue::Struct(fields) if !fields.is_empty() => {
                    return Self::from_object_entries([fields
                        .into_iter()
                        .map(|(k, v)| (String::from(k.as_ref()), v))]);
                }
                val => {
                    return Self::from_rows(
                        TableSchema::from_pairs([("value", val.logical_type())]),
                        &[vec![val]],
                    );
                }
            },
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
    let mut null_count = 0u64;
    let mut min_i64: Option<i64> = None;
    let mut max_i64: Option<i64> = None;
    let mut min_u64: Option<u64> = None;
    let mut max_u64: Option<u64> = None;
    let mut min_f64: Option<f64> = None;
    let mut max_f64: Option<f64> = None;
    let mut col_ty: Option<LogicalType> = None;
    for b in batches {
        let Some(col) = b.columns.get(col_idx) else {
            return ColumnStats::default();
        };
        if col_ty.is_none() {
            col_ty = Some(col.logical_type.clone());
        }
        for r in 0..b.len() {
            let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            if !col.is_valid(p) || col.is_absent(p) {
                null_count += 1;
                continue;
            }
            match &col.data {
                ColumnData::FlatI64(v) => {
                    let x = v[p];
                    min_i64 = Some(min_i64.map_or(x, |m| m.min(x)));
                    max_i64 = Some(max_i64.map_or(x, |m| m.max(x)));
                }
                ColumnData::FlatI32(v) => {
                    let x = i64::from(v[p]);
                    min_i64 = Some(min_i64.map_or(x, |m| m.min(x)));
                    max_i64 = Some(max_i64.map_or(x, |m| m.max(x)));
                }
                ColumnData::FlatU64(v) => {
                    let x = v[p];
                    min_u64 = Some(min_u64.map_or(x, |m| m.min(x)));
                    max_u64 = Some(max_u64.map_or(x, |m| m.max(x)));
                }
                ColumnData::FlatF64(v) => {
                    let x = v[p];
                    if !x.is_nan() {
                        min_f64 = Some(min_f64.map_or(x, |m| m.min(x)));
                        max_f64 = Some(max_f64.map_or(x, |m| m.max(x)));
                    }
                }
                _ => {}
            }
        }
    }
    let (min, max) = match col_ty {
        Some(LogicalType::Int64) => (
            min_i64.map(ScalarValue::Int64),
            max_i64.map(ScalarValue::Int64),
        ),
        Some(LogicalType::Int32) => (
            min_i64.map(|v| ScalarValue::Int32(v as i32)),
            max_i64.map(|v| ScalarValue::Int32(v as i32)),
        ),
        Some(LogicalType::Date32) => (
            min_i64.map(|v| ScalarValue::Date32(v as i32)),
            max_i64.map(|v| ScalarValue::Date32(v as i32)),
        ),
        Some(LogicalType::Timestamp64 { unit, tz_id }) => (
            min_i64.map(|ticks| ScalarValue::Timestamp64 { ticks, unit, tz_id }),
            max_i64.map(|ticks| ScalarValue::Timestamp64 { ticks, unit, tz_id }),
        ),
        Some(LogicalType::UInt64) => (
            min_u64.map(ScalarValue::UInt64),
            max_u64.map(ScalarValue::UInt64),
        ),
        Some(LogicalType::Float64) => (
            min_f64.map(ScalarValue::Float64),
            max_f64.map(ScalarValue::Float64),
        ),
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
        let total: usize = self.batches.iter().map(VectorBatch::len).sum();
        u64::try_from(total).ok()
    }
    fn table_stats(&self) -> Option<TableStats> {
        let total_rows: usize = self.batches.iter().map(VectorBatch::len).sum();
        let mut columns = Vec::new();
        if total_rows <= 65_536 && !self.schema.columns.is_empty() {
            columns = (0..self.schema.columns.len())
                .map(|ci| compute_batch_col_stats(&self.batches, ci))
                .collect();
        }
        Some(TableStats {
            row_count: total_rows as u64,
            columns,
            ..TableStats::default()
        })
    }
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        _budget: Option<Arc<dyn BudgetAccount>>,
        _exec: &dyn Executor,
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
        let (mut objects, mut key_buf) = (Vec::with_capacity(lines.len()), Vec::new());
        let mut override_schema = None;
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
    let collect_from = |bytes: &[u8], include_tail: bool| -> Vec<Vec<u8>> {
        let slice = if include_tail {
            bytes
        } else if let Some(last_nl) = bytes.iter().rposition(|&b| b == b'\n') {
            &bytes[..last_nl]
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
        return Ok(collect_from(bytes, true));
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
        let lines = collect_from(&buf, at_end);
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
                if let Some(bytes) = safe(v) {
                    return Some(vec![bytes]);
                }
            }
            PredicateOp::InList(vals) if !vals.is_empty() && vals.len() <= 16 => {
                if let Some(ns) = vals.iter().map(safe).collect::<Option<Vec<_>>>()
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
    fn open_source(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        dynamic_filter: Option<Arc<DynamicFilterSlot>>,
        budget: Option<Arc<dyn BudgetAccount>>,
        _exec: &dyn Executor,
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
        let pairs: Vec<(&[&str], ColSpec)> = paths
            .iter()
            .zip(&cols)
            .map(|(p, &c)| {
                (
                    p.as_slice(),
                    match self.table_schema.columns[c].logical_type {
                        LogicalType::Bool => ColSpec::Bool,
                        LogicalType::Int32 | LogicalType::Int64 => ColSpec::AdaptiveNumeric,
                        LogicalType::Float64 => ColSpec::Float64,
                        LogicalType::Utf8 => ColSpec::Utf8,
                        _ => ColSpec::Dynamic,
                    },
                )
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
        _exec: &dyn Executor,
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
                let src = crate::formats::arrow::ArrowFileSource::new(Arc::clone(r), opts)
                    .map_err(SourceError::from)?;
                Ok(wrap_filtered(src, predicates, dynamic_filter))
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

/// Spreadsheet (`.xlsx` / `.xlsm` / `.ods`) [`TableSource`] for SQL, `jq`, and `sq` queries.
#[cfg(feature = "fmt-sheet")]
pub struct SheetTableSource {
    inner: BatchTableSource,
    row_count: usize,
}

#[cfg(feature = "fmt-sheet")]
impl SheetTableSource {
    /// Opens an `.xlsx`/`.xlsm`/`.ods` workbook from `bytes` with optional expected format check.
    pub fn from_bytes(
        bytes: &[u8],
        expected_fmt: Option<crate::model::format::FormatId>,
        has_header: bool,
    ) -> Result<Self, EngineError> {
        use crate::formats::sheet::{SheetFormat, SheetReadOptions, SheetReader};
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
        let (sh, batches) = reader
            .read_batches(&SheetReadOptions {
                has_header,
                ..Default::default()
            })
            .map_err(SourceError::from)?;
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

/// Extension hook allowing cross-language `~lang{...}` embeds (`jsonpath`, `xpath`, `css`,
/// `jq`, `sq`, `peg`) to register cleanly without coupling `ops::query` to any specific language.
pub trait EmbedProvider: Send + Sync {
    /// Evaluates an embedded `body` query against optional `input` batches, returning output rows.
    fn eval_embed(
        &self,
        lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError>;
}

/// Registry mapping embedded language names (`"jsonpath"`, `"xpath"`, `"css"`, ...) to their
/// [`EmbedProvider`].
#[derive(Clone, Default)]
pub struct EmbedRegistry {
    providers: BTreeMap<String, Arc<dyn EmbedProvider>>,
    custom_langs: BTreeSet<String>,
    include_builtins: bool,
}

impl fmt::Debug for EmbedRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbedRegistry")
            .field("include_builtins", &self.include_builtins)
            .field("custom_langs", &self.providers.keys().collect::<Vec<_>>())
            .finish()
    }
}

static SQL_BUILTIN_EMBED: jq_wire::SqlEmbedProvider = jq_wire::SqlEmbedProvider;
static JQ_BUILTIN_EMBED: jq_wire::JqEmbedProvider = jq_wire::JqEmbedProvider;
static SQ_BUILTIN_EMBED: sq_wire::SqEmbedProvider = sq_wire::SqEmbedProvider;
static PEG_BUILTIN_EMBED: jq_wire::PegEmbedProvider = jq_wire::PegEmbedProvider;
static NAV_BUILTIN_EMBED: NavEmbedProvider = NavEmbedProvider;

impl EmbedRegistry {
    /// Creates an empty [`EmbedRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            providers: BTreeMap::new(),
            custom_langs: BTreeSet::new(),
            include_builtins: false,
        }
    }

    /// Creates a registry backed by static built-in enabled language providers (`jsonpath`,
    /// `xpath`, `css`, `sql`, `jq`, `peg` according to enabled crate features) with zero heap
    /// allocations.
    #[must_use]
    pub const fn with_builtins() -> Self {
        Self {
            providers: BTreeMap::new(),
            custom_langs: BTreeSet::new(),
            include_builtins: true,
        }
    }

    /// Registers `provider` under case-insensitive language key `lang`.
    pub fn register(&mut self, lang: &str, provider: Arc<dyn EmbedProvider>) {
        let key = lang.to_ascii_lowercase();
        self.custom_langs.insert(key.clone());
        self.providers.insert(key, provider);
    }

    /// Returns `true` when `lang` was explicitly overridden via [`Self::register`].
    pub(super) fn is_custom(&self, lang: &str) -> bool {
        self.custom_langs.contains(&lang.to_ascii_lowercase())
    }

    /// Resolves a registered provider by case-insensitive language name (custom override first,
    /// then static zero-allocation built-in fallback).
    #[must_use]
    pub fn get(&self, lang: &str) -> Option<&dyn EmbedProvider> {
        let key = lang.to_ascii_lowercase();
        if let Some(p) = self.providers.get(&key) {
            return Some(p.as_ref());
        }
        if !self.include_builtins {
            return None;
        }
        match key.as_str() {
            "sql" => Some(&SQL_BUILTIN_EMBED),
            "jq" => Some(&JQ_BUILTIN_EMBED),
            "sq" => Some(&SQ_BUILTIN_EMBED),
            "peg" => Some(&PEG_BUILTIN_EMBED),
            "jsonpath" | "xpath" | "css" => Some(&NAV_BUILTIN_EMBED),
            _ => None,
        }
    }
}

struct NavEmbedProvider;

impl EmbedProvider for NavEmbedProvider {
    fn eval_embed(
        &self,
        lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        use crate::engine::nav::{NavOptions, NavValue, eval_plan};
        use crate::formats::{
            detect::sniff_bytes,
            dispatch::{ReadOptions, with_doc_tape},
        };
        use crate::model::format::FormatId;
        enum NavDocErr {
            Src,
            Q(QueryError),
        }
        impl From<SourceError> for NavDocErr {
            fn from(_: SourceError) -> Self {
                Self::Src
            }
        }
        let lang_lc = lang.to_ascii_lowercase();
        let is_markup = matches!(lang_lc.as_str(), "xpath" | "css");
        let plan = match lang_lc.as_str() {
            "jsonpath" => crate::lang::jsonpath::compile(body),
            "xpath" => crate::lang::xpath::compile(body),
            "css" => crate::lang::css::compile(body),
            other => {
                return Err(QueryError::Embed(alloc::format!(
                    "unsupported embed '{other}'"
                )));
            }
        }
        .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
        let (mut results, opts, ro) = (Vec::new(), NavOptions::default(), ReadOptions::default());
        let eval_doc = |bytes: &[u8], out: &mut Vec<ScalarValue>| -> Result<(), QueryError> {
            let primary = sniff_bytes(bytes).format.unwrap_or(if is_markup {
                FormatId::Xml
            } else {
                FormatId::Json
            });
            let fallback = if is_markup {
                FormatId::Json
            } else {
                FormatId::Xml
            };
            for fmt in [primary, fallback] {
                match with_doc_tape::<(), NavDocErr>(bytes, fmt, &ro, |tape, _| {
                    match eval_plan(tape, &plan, &opts)
                        .map_err(|e| NavDocErr::Q(e.into()))?
                        .value
                    {
                        NavValue::NodeSet(ns) => out.extend(
                            ns.into_iter()
                                .filter(|&h| (h as usize) < tape.nodes().len())
                                .map(|h| tape.to_scalar(h as usize)),
                        ),
                        NavValue::Boolean(b) => out.push(ScalarValue::Bool(b)),
                        NavValue::Number(n) => out.push(ScalarValue::Float64(n)),
                        NavValue::String(s) => out.push(ScalarValue::Utf8(s)),
                    }
                    Ok(())
                }) {
                    Ok(()) => return Ok(()),
                    Err(NavDocErr::Q(q)) => return Err(q),
                    Err(NavDocErr::Src) if fmt != fallback => continue,
                    Err(NavDocErr::Src) => return Ok(()),
                }
            }
            Ok(())
        };
        if input.is_empty() {
            eval_doc(if is_markup { b"<root/>" } else { b"{}" }, &mut results)?;
        } else {
            for row in exec::batches_to_rows(input) {
                if let Some(ScalarValue::Utf8(s)) = row.first() {
                    eval_doc(s.as_bytes(), &mut results)?;
                }
            }
        }
        Ok((
            vec![String::from("value")],
            single_col_batch(LogicalType::Variant, &results)?,
        ))
    }
}

/// Configuration for [`QueryEngine`] compilation, optimization, and execution.
#[derive(Debug, Clone, Default)]
pub struct QueryOptions {
    /// SQL frontend options (`null_missing_columns`, `strict_string_number_cmp`, `max_depth`).
    pub sql: SqlOptions,
    /// 3-stage optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Vectorized execution engine configuration (memory limit, spill I/O, hash seed).
    pub engine: EngineConfig,
}

/// Compiled and 3-stage optimized query plan ready for execution or `--explain` rendering.
#[derive(Debug, Clone)]
pub struct QueryPlan {
    /// Unoptimized logical plan produced by the frontend.
    pub logical_plan: PlanArena,
    /// Optimized physical plan + Stage 4 tier assignment.
    pub optimized: OptimizedPlan,
    /// Output column names.
    pub output_names: Vec<String>,
    /// Output logical schema.
    pub output_schema: Vec<LogicalType>,
    /// Referenced `$param` parameter names.
    pub param_names: Vec<String>,
}

impl QueryPlan {
    /// Formats a clean `--explain` representation showing both logical and optimized plans.
    #[must_use]
    pub fn format_explain(&self) -> String {
        alloc::format!(
            "== Logical Plan ==\n{}\n== Optimized Physical Plan ==\n{}",
            format_plan_tree(&self.logical_plan),
            format_plan_tree(&self.optimized.plan)
        )
    }
}

/// Materialized output of executing a [`QueryPlan`].
#[derive(Debug, Clone)]
pub struct QueryResult {
    /// Output column names.
    pub column_names: Vec<String>,
    /// Output logical column types.
    pub schema: Vec<LogicalType>,
    /// Emitted columnar batches.
    pub batches: Vec<OwnedBatch>,
    /// Per-operator execution profile for `--explain-analyze`.
    pub profile: QueryProfile,
}

impl QueryResult {
    /// Returns the total number of output rows across all batches.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.batches.iter().map(VectorBatch::len).sum()
    }

    /// Extracts all output rows as owned `Vec<Vec<ScalarValue>>`.
    #[must_use]
    pub fn rows(&self) -> Vec<Vec<ScalarValue>> {
        exec::batches_to_rows(&self.batches)
    }

    /// Formats a clean `--explain-analyze` report combining the optimized plan and `QueryProfile`.
    #[must_use]
    pub fn format_explain_analyze(&self, plan: &QueryPlan) -> String {
        format_explain_analyze_text(&plan.optimized.plan, &self.profile)
    }
}

/// Metadata and profile returned by streaming [`QueryEngine::execute_into_sink`].
#[derive(Debug, Clone)]
pub struct QueryStreamResult {
    /// Output column names.
    pub column_names: Vec<String>,
    /// Output logical column types.
    pub schema: Vec<LogicalType>,
    /// Per-operator execution profile for `--explain-analyze`.
    pub profile: QueryProfile,
}

impl QueryStreamResult {
    /// Formats a clean `--explain-analyze` report combining the optimized plan and `QueryProfile`.
    #[must_use]
    pub fn format_explain_analyze(&self, plan: &QueryPlan) -> String {
        format_explain_analyze_text(&plan.optimized.plan, &self.profile)
    }
}

/// Capability-driven unified query engine binding named [`TableSource`]s, scalar `$param` values,
/// and [`EmbedRegistry`] providers.
pub struct QueryEngine {
    primary: Option<Arc<dyn TableSource>>,
    tables: BTreeMap<String, Arc<dyn TableSource>>,
    params: BTreeMap<String, ScalarValue>,
    embeds: EmbedRegistry,
    options: QueryOptions,
}

impl Default for QueryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryEngine {
    /// Creates a new [`QueryEngine`] with built-in embed providers and default [`QueryOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            primary: None,
            tables: BTreeMap::new(),
            params: BTreeMap::new(),
            embeds: EmbedRegistry::with_builtins(),
            options: QueryOptions::default(),
        }
    }

    /// Sets [`QueryOptions`].
    #[must_use]
    pub fn with_options(mut self, options: QueryOptions) -> Self {
        self.options = options;
        self
    }

    /// Registers the primary input source (addressed via `input`, `_`, `$`, or `self`).
    #[must_use]
    pub fn with_primary(mut self, source: Arc<dyn TableSource>) -> Self {
        self.primary = Some(source);
        self
    }

    /// Registers a named relation / `--with` binding (case-insensitive).
    #[must_use]
    pub fn with_table(mut self, name: &str, source: Arc<dyn TableSource>) -> Self {
        self.tables.insert(name.to_ascii_lowercase(), source);
        self
    }

    /// Registers a scalar `$param` binding.
    #[must_use]
    pub fn with_param(mut self, name: &str, value: ScalarValue) -> Self {
        self.params.insert(String::from(name), value);
        self
    }

    pub(super) fn build_catalog_and_opt_cfg(&self) -> (SqlCatalog, OptimizerConfig) {
        let (mut cat, mut opt) = (SqlCatalog::new(), self.options.optimizer.clone());
        let mut register_hints = |name: &str, src: &dyn TableSource| {
            if let Some(rc) = src.row_count_hint() {
                opt.source_row_estimates
                    .entry(String::from(name))
                    .or_insert(rc);
            }
            if let Some(ts) = src.table_stats() {
                opt.table_stats.entry(String::from(name)).or_insert(ts);
            }
        };
        if let Some(p) = &self.primary {
            cat = cat.with_primary(p.table_schema());
            register_hints("input", p.as_ref());
        }
        for (name, src) in &self.tables {
            cat.add_table(name.clone(), src.table_schema());
            register_hints(name, src.as_ref());
        }
        (cat, opt)
    }

    /// Compiles and optimizes a SQL query string into a [`QueryPlan`].
    pub fn compile_sql(&self, sql: &str) -> Result<QueryPlan, QueryError> {
        let (catalog, opt_cfg) = self.build_catalog_and_opt_cfg();
        let CompiledSql {
            plan: logical_plan,
            output_names,
            output_schema,
            param_names,
        } = compile_sql_with_options(sql, &catalog, &self.options.sql)?;
        let optimized = optimize_plan(logical_plan.clone(), &opt_cfg)?;
        Ok(QueryPlan {
            logical_plan,
            optimized,
            output_names,
            output_schema,
            param_names,
        })
    }

    /// Executes a compiled [`QueryPlan`] using explicit [`Executor`], [`CancelToken`], and [`Clock`].
    pub fn execute(
        &self,
        plan: &QueryPlan,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<QueryResult, QueryError> {
        exec::execute_plan(self, plan, exec, cancel, clock)
    }

    /// Executes a compiled [`QueryPlan`], streaming output batches directly into `sink` without
    /// buffering the full query result in memory.
    pub fn execute_into_sink(
        &self,
        plan: &QueryPlan,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        sink: &mut dyn BatchSink,
    ) -> Result<QueryStreamResult, QueryError> {
        exec::execute_plan_into_sink(self, plan, exec, cancel, clock, sink)
    }

    /// Convenience helper compiling and executing a SQL query string in one call.
    pub fn query_sql(
        &self,
        sql: &str,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<QueryResult, QueryError> {
        let plan = self.compile_sql(sql)?;
        self.execute(&plan, exec, cancel, clock)
    }

    /// Single-threaded convenience wrapper using [`crate::host::InlineExecutor`], [`NeverCancel`],
    /// and [`NoopClock`].
    pub fn query_sql_serial(&self, sql: &str) -> Result<QueryResult, QueryError> {
        self.query_sql(sql, &InlineExecutor, &NeverCancel, &NoopClock)
    }

    pub(super) fn resolve_source(
        &self,
        id: &crate::ir::ScanSourceId,
    ) -> Option<&Arc<dyn TableSource>> {
        match id {
            crate::ir::ScanSourceId::Named(name)
                if !crate::lang::sql::is_primary_placeholder(name) =>
            {
                self.tables.get(&name.to_ascii_lowercase())
            }
            _ => self.primary.as_ref().or_else(|| self.tables.get("input")),
        }
    }
}
