//! Query engine integration (`TableSource` + `RowLookup`) bridging `.dbsty/` snapshots into
//! [`crate::ops::query::QueryEngine`] (`#![forbid(unsafe_code)]`, `#![no_std] + alloc`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::engine::stdlib::scalars_to_column;
use crate::engine::{DynMorselSource, EngineError, MorselSource, OrdScalar};
use crate::formats::sty::stats::stat_flags;
use crate::formats::sty::{StyFileMeta, StyFileSource, StyReadOptions, StyReader};
use crate::host::{CancelToken, Executor, IoError, ReadAt};
use crate::lang::sql::TableSchema;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, CmpOp, ColumnStats, DynamicFilterSlot, LogicalType, OwnedBatch,
    PredicateOp, ScalarValue, ScanPredicate, TableStats, VectorBatch, eval_column_predicate,
};
use crate::model::sketches::UltraLogLog;
use crate::model::{SourceError, SourceErrorKind};
use crate::ops::query::{BatchTableSource, QueryEngine, RowLookup, ScanHint, TableSource};

use super::db::{DbEngine, ReadTx};
use super::manifest::StySegmentMeta;
use super::{CommitSeq, DbError, TableDef, seg_name_sty};

#[inline]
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

fn table_schema_from_def(def: &TableDef) -> TableSchema {
    TableSchema::from_pairs(
        def.columns
            .iter()
            .map(|c| (c.name.clone(), c.logical_type.clone())),
    )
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

/// Losslessly coerces a filter literal into `target` for exact `ByteComparable` PK probing.
/// Returns `None` if coercion would be lossy or cross-family so the caller falls back to full
/// SQL 3VL scan evaluation.
fn coerce_pk_scalar(val: &ScalarValue, target: &LogicalType) -> Option<ScalarValue> {
    if val.is_null_or_absent() {
        return None;
    }
    match (target.unwrap_dict(), val) {
        (LogicalType::Bool, ScalarValue::Bool(_))
        | (LogicalType::Int32, ScalarValue::Int32(_))
        | (LogicalType::Int64, ScalarValue::Int64(_))
        | (LogicalType::UInt64, ScalarValue::UInt64(_))
        | (LogicalType::Float64, ScalarValue::Float64(_))
        | (LogicalType::Date32, ScalarValue::Date32(_))
        | (LogicalType::Timestamp64 { .. }, ScalarValue::Timestamp64 { .. })
        | (LogicalType::Decimal { .. }, ScalarValue::Decimal128 { .. })
        | (LogicalType::Utf8, ScalarValue::Utf8(_))
        | (LogicalType::Binary, ScalarValue::Binary(_)) => Some(val.clone()),
        (LogicalType::Int64, ScalarValue::Int32(n)) => Some(ScalarValue::Int64(i64::from(*n))),
        (LogicalType::Int32, ScalarValue::Int64(n)) => {
            i32::try_from(*n).ok().map(ScalarValue::Int32)
        }
        (LogicalType::UInt64, ScalarValue::Int32(n)) => {
            u64::try_from(*n).ok().map(ScalarValue::UInt64)
        }
        (LogicalType::UInt64, ScalarValue::Int64(n)) => {
            u64::try_from(*n).ok().map(ScalarValue::UInt64)
        }
        (LogicalType::Int32, ScalarValue::UInt64(n)) => {
            i32::try_from(*n).ok().map(ScalarValue::Int32)
        }
        (LogicalType::Int64, ScalarValue::UInt64(n)) => {
            i64::try_from(*n).ok().map(ScalarValue::Int64)
        }
        _ => None,
    }
}

fn single_row_to_batch(
    row: &[ScalarValue],
    proj_cols: &[usize],
    out_schema: &TableSchema,
) -> Result<OwnedBatch, EngineError> {
    if proj_cols.is_empty() {
        return Ok(VectorBatch::dense(Vec::new(), 1, 0));
    }
    let mut cols = Vec::with_capacity(proj_cols.len());
    for (&ci, cd) in proj_cols.iter().zip(&out_schema.columns) {
        let cell = row.get(ci).cloned().unwrap_or(ScalarValue::Null);
        cols.push(scalars_to_column(cd.logical_type.clone(), &[cell])?);
    }
    Ok(VectorBatch::dense(cols, 1, 0))
}

#[derive(Clone)]
struct CachedSegment {
    meta_entry: StySegmentMeta,
    reader: Arc<dyn ReadAt>,
    sty_meta: Arc<StyFileMeta>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CleanMode {
    /// General MVCC table requiring merged B+Tree + MemTable + VLog visibility resolution.
    MvccMerged,
    /// Provably zero visible rows at this snapshot.
    ExactEmpty,
    /// Single immutable `.sty` segment (`segments[0]`) is bit-identical to the visible table.
    SingleCleanSty(u64),
}

/// [`TableSource`] and [`RowLookup`] adapter over a `.dbsty/` table pinned to a Snapshot
/// Isolation [`ReadTx`].
///
/// Exploits three execution fast paths while preserving strict MVCC bit-equivalence:
/// 1. O(1) zero-I/O `COUNT(*)` via `exact_row_count()` when the table has a single clean `.sty`
///    segment (or is provably empty) with no memtable, tombstone, or VLog overrides.
/// 2. O(log N) primary-key point lookups via [`RowLookup`] / [`ScanHint`] (`ReadTx::get` over
///    MemTable + CoW B+Tree + `StyReader::fetch_rows` / `VLog`).
/// 3. Direct parallel [`StyFileSource`] streaming with zone-map, SBBF, and dynamic-filter pruning
///    when a single clean `.sty` segment represents the full snapshot state; otherwise MVCC-merged
///    scanning via [`ReadTx::scan_table`].
pub struct DbTableSource {
    tx: Arc<ReadTx>,
    def: TableDef,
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
        let table_schema = table_schema_from_def(&def);
        let seg_metas = tx.table_segments(def.table_id);
        let vfs = tx.engine().vfs();

        let mut segments = Vec::with_capacity(seg_metas.len());
        for sm in seg_metas {
            let name = seg_name_sty(sm.seg_id);
            let reader: Arc<dyn ReadAt> =
                Arc::from(vfs.open_read_only(&name).map_err(|e| match e {
                    IoError::NotFound => DbError::MissingLiveSegment(name),
                    other => DbError::from(other),
                })?);
            let sty = StyReader::open(Arc::clone(&reader), &StyReadOptions::default())?;
            segments.push(CachedSegment {
                meta_entry: sm,
                reader,
                sty_meta: sty.meta_arc(),
            });
        }

        let status = tx.engine().status();
        let read_seq = tx.read_seq();
        let clean_ckpt = status.published_commit_seq == read_seq
            && status.checkpoint_commit_seq == read_seq
            && status.live_vlog_segments == 0;

        let clean_mode = if clean_ckpt && segments.is_empty() {
            CleanMode::ExactEmpty
        } else if clean_ckpt
            && segments.len() == 1
            && segments[0].meta_entry.min_seq == segments[0].meta_entry.max_seq
            && segments[0].meta_entry.max_seq == read_seq
            && segments[0]
                .meta_entry
                .deleted_bitmap
                .iter()
                .all(|&b| b == 0)
        {
            CleanMode::SingleCleanSty(segments[0].sty_meta.row_count())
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
            CleanMode::MvccMerged => usize::try_from(if seg_row_sum > 0 {
                seg_row_sum
            } else {
                status.live_rows_estimate
            })
            .ok(),
        };
        let stats = aggregate_table_stats(&def, &segments, clean_mode, seg_row_sum);

        Ok(Self {
            tx,
            def,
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

    /// Extracts an exact primary-key lookup vector if `hint` and/or `predicates` fully constrain
    /// `self.def.pk_cols` with lossless equality literals.
    fn extract_pk_lookup(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        hint: Option<&ScanHint>,
    ) -> Option<Vec<ScalarValue>> {
        if self.def.pk_cols.is_empty() {
            return None;
        }
        let mut pk_vals = Vec::with_capacity(self.def.pk_cols.len());
        for &pk_col in &self.def.pk_cols {
            let target_ty = &self.def.columns[pk_col].logical_type;
            let mut matched = hint
                .and_then(|h| h.point_lookup.as_ref())
                .filter(|(hc, _)| *hc == pk_col)
                .and_then(|(_, hv)| coerce_pk_scalar(hv, target_ty));
            if matched.is_none() {
                matched = predicates.iter().find_map(|sp| {
                    let orig = projection.map_or(Some(sp.col), |p| p.get(sp.col).copied());
                    match &sp.op {
                        PredicateOp::Cmp(CmpOp::Eq, val) if orig == Some(pk_col) => {
                            coerce_pk_scalar(val, target_ty)
                        }
                        _ => None,
                    }
                });
            }
            pk_vals.push(matched?);
        }
        Some(pk_vals)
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

        // Fast path 1: O(1) zero-column row-count stream when exact count is known.
        if proj_cols.is_empty()
            && predicates.is_empty()
            && dynamic_filter.is_none()
            && let Some(exact_rc) = self.exact_row_count()
        {
            let rows = hint
                .and_then(|h| h.limit)
                .map_or(exact_rc, |l| exact_rc.min(l as u64));
            return Ok(Box::new(DbRowCountSource {
                row_count: rows,
                next_chunk: AtomicU64::new(0),
            }));
        }

        // Fast path 2: Provably empty table.
        if self.clean_mode == CleanMode::ExactEmpty {
            return BatchTableSource::new(out_schema, Vec::new()).open_source(
                None,
                &[],
                None,
                budget,
                exec,
                cancel,
            );
        }

        // Fast path 3: O(log N) B+Tree / MemTable point lookup via `ReadTx::get`.
        if let Some(pk_vals) = self.extract_pk_lookup(projection, predicates, hint) {
            let batches = match self
                .tx
                .get(&self.def.name, &pk_vals)
                .map_err(db_err_to_engine)?
            {
                Some(row) => vec![single_row_to_batch(&row, &proj_cols, &out_schema)?],
                None => Vec::new(),
            };
            return BatchTableSource::new(out_schema, batches).open_source(
                None,
                predicates,
                dynamic_filter,
                budget,
                exec,
                cancel,
            );
        }

        // Fast path 4: Direct parallel `StyFileSource` streaming over a single clean segment.
        if matches!(self.clean_mode, CleanMode::SingleCleanSty(_))
            && let Some(seg) = self.segments.first()
        {
            // Explicit user-column projection hides trailing `__dbsty_seq` & `__dbsty_op` columns.
            let opts = StyReadOptions {
                projection: Some(proj_cols),
                predicates: predicates.to_vec(),
                budget,
                dynamic_filter,
                ..Default::default()
            };
            let src =
                StyFileSource::with_meta(Arc::clone(&seg.reader), Arc::clone(&seg.sty_meta), opts)
                    .map_err(|e| EngineError::Source(SourceError::from(e)))?;
            return Ok(Box::new(src));
        }

        // General MVCC fallback: visibility-resolved scan at the pinned `snapshot_seq`.
        let batches = self
            .tx
            .scan_table(&self.def.name, projection, cancel)
            .map_err(db_err_to_engine)?;
        BatchTableSource::new(out_schema, batches).open_source(
            None,
            predicates,
            dynamic_filter,
            budget,
            exec,
            cancel,
        )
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
        if key.is_null_or_absent() {
            return Ok(Vec::new());
        }

        if self.def.pk_cols.len() == 1
            && self.def.pk_cols[0] == key_col
            && let Some(coerced) = coerce_pk_scalar(key, &self.def.columns[key_col].logical_type)
        {
            return match self
                .tx
                .get(&self.def.name, &[coerced])
                .map_err(db_err_to_engine)?
            {
                Some(row) => Ok(vec![single_row_to_batch(&row, &proj_cols, &out_schema)?]),
                None => Ok(Vec::new()),
            };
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
            CleanMode::MvccMerged => None,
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
}

/// Attaches every visible catalog table in `db` to `engine` by name, pinning a single shared
/// Snapshot Isolation [`ReadTx`] across all attached tables.
///
/// When the database contains exactly one table, it is also registered as the engine's primary
/// input relation (`_`, `input`, `$`, `self`).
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
    segments: &[CachedSegment],
    clean_mode: CleanMode,
    seg_row_sum: u64,
) -> Option<TableStats> {
    if clean_mode == CleanMode::ExactEmpty {
        return Some(TableStats {
            row_count: 0,
            columns: vec![ColumnStats::default(); def.columns.len()],
            ..TableStats::default()
        });
    }
    if segments.is_empty() {
        return None;
    }
    let clean_bounds = matches!(clean_mode, CleanMode::SingleCleanSty(_));
    let mut columns = Vec::with_capacity(def.columns.len());
    for (ci, col) in def.columns.iter().enumerate() {
        let (mut null_sum, mut all_nulls) = (0u64, true);
        let (mut min_v, mut max_v) = (None::<ScalarValue>, None::<ScalarValue>);
        let (mut merged_ull, mut exact_single, mut est_max) =
            (None::<UltraLogLog>, None::<u64>, None::<u64>);

        for seg in segments {
            let m = &seg.sty_meta;
            if let Some(zm) = m.column_zone_map(ci) {
                null_sum = null_sum.saturating_add(zm.null_count);
                if clean_bounds {
                    let (smin, smax) = zm.to_min_max_scalars(&col.logical_type, m.string_pool());
                    if let Some(v) = smin
                        && min_v
                            .as_ref()
                            .is_none_or(|cur| OrdScalar(v.clone()) < OrdScalar(cur.clone()))
                    {
                        min_v = Some(v);
                    }
                    if let Some(v) = smax
                        && max_v
                            .as_ref()
                            .is_none_or(|cur| OrdScalar(v.clone()) > OrdScalar(cur.clone()))
                    {
                        max_v = Some(v);
                    }
                }
                if zm.distinct_count_exact_or_est != u32::MAX {
                    let v = u64::from(zm.distinct_count_exact_or_est);
                    if (zm.stat_flags & stat_flags::EXACT_NDV) != 0 && segments.len() == 1 {
                        exact_single = Some(v);
                    }
                    est_max = Some(est_max.map_or(v, |mx| mx.max(v)));
                }
            } else {
                all_nulls = false;
            }
            if let Some(ull) = m.column_ull_sketch(ci) {
                match merged_ull.as_mut() {
                    Some(acc) => acc.merge(&ull),
                    None => merged_ull = Some(ull),
                }
            }
        }
        let ndv = exact_single
            .or_else(|| merged_ull.as_ref().map(|u| u.estimate_i64().max(0) as u64))
            .or(est_max);
        columns.push(ColumnStats {
            ndv,
            null_count: (clean_bounds && all_nulls).then_some(null_sum),
            min: min_v,
            max: max_v,
        });
    }
    let row_count = match clean_mode {
        CleanMode::SingleCleanSty(rc) => rc,
        _ => seg_row_sum,
    };
    Some(TableStats {
        row_count,
        columns,
        ..TableStats::default()
    })
}

struct DbRowCountSource {
    row_count: u64,
    next_chunk: AtomicU64,
}

impl MorselSource<'static> for DbRowCountSource {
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
        let bs = BATCH_SIZE as u64;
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
        if cancel.is_cancelled() {
            return Err(SourceError::new(
                "dbsty",
                SourceErrorKind::Cancelled,
                "scan cancelled",
            ));
        }
        let Some((rows, seq)) = morsel.take() else {
            return Ok(false);
        };
        *out = VectorBatch::dense(Vec::new(), rows, seq);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::NeverCancel;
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
                    ScalarValue::Utf8(String::from(if i % 2 == 0 { "eng" } else { "ops" })),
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

        let eng = attach_db_tables(QueryEngine::new(), Arc::clone(&db)).unwrap();
        assert_eq!(
            eng.query_sql_serial("SELECT COUNT(*) FROM users")
                .unwrap()
                .rows(),
            vec![vec![ScalarValue::Int64(20)]]
        );
        assert_eq!(
            eng.query_sql_serial("SELECT COUNT(*) FROM _")
                .unwrap()
                .rows(),
            vec![vec![ScalarValue::Int64(20)]]
        );
        assert_eq!(
            eng.query_sql_serial("SELECT name FROM users WHERE id = 12")
                .unwrap()
                .rows(),
            vec![vec![ScalarValue::Utf8(String::from("u12"))]]
        );
        assert_eq!(
            eng.query_sql_serial("SELECT name FROM users WHERE id = 12 AND dept = 'ops'")
                .unwrap()
                .rows(),
            Vec::<Vec<ScalarValue>>::new()
        );
    }

    #[test]
    fn db_table_source_mvcc_snapshot_isolation_and_multi_table_join() {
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
                ScalarValue::Int64(100),
                ScalarValue::Int64(1),
                ScalarValue::Int64(50),
            ],
        )
        .unwrap();
        w.put(
            "orders",
            vec![
                ScalarValue::Int64(101),
                ScalarValue::Int64(2),
                ScalarValue::Int64(75),
            ],
        )
        .unwrap();
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        let eng_snap1 = attach_db_tables(QueryEngine::new(), Arc::clone(&db)).unwrap();

        let mut w2 = db.begin_write().unwrap();
        w2.put(
            "users",
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Utf8(String::from("alice_v2")),
                ScalarValue::Utf8(String::from("eng")),
            ],
        )
        .unwrap();
        w2.delete("users", &[ScalarValue::Int64(2)]).unwrap();
        w2.commit().unwrap();

        let old_rows = eng_snap1
            .query_sql_serial(
                "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.uid ORDER BY u.id",
            )
            .unwrap()
            .rows();
        assert_eq!(
            old_rows,
            vec![
                vec![
                    ScalarValue::Utf8(String::from("alice")),
                    ScalarValue::Int64(50),
                ],
                vec![
                    ScalarValue::Utf8(String::from("bob")),
                    ScalarValue::Int64(75),
                ],
            ]
        );

        let eng_snap2 = attach_db_tables(QueryEngine::new(), Arc::clone(&db)).unwrap();
        let new_rows = eng_snap2
            .query_sql_serial(
                "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.uid ORDER BY u.id",
            )
            .unwrap()
            .rows();
        assert_eq!(
            new_rows,
            vec![vec![
                ScalarValue::Utf8(String::from("alice_v2")),
                ScalarValue::Int64(50),
            ]]
        );
        assert!(
            eng_snap2
                .query_sql_serial("SELECT name FROM users WHERE id = 2")
                .unwrap()
                .rows()
                .is_empty()
        );
        assert_eq!(
            eng_snap2
                .query_sql_serial("SELECT name FROM users WHERE id = 1")
                .unwrap()
                .rows(),
            vec![vec![ScalarValue::Utf8(String::from("alice_v2"))]]
        );
    }
}
