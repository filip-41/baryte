//! Open [`PipelineSink`] / [`WorkerSink`] contracts, global parallel [`LimitSink`], and built-in
//! terminal [`Sink`] implementations (`Collect`, `Discard`, `HashAggregate`, `Sort`, `TopK`,
//! `Window`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::host::{ByteWrite, CancelToken, Executor, SyncLock};
use crate::ir::{AggregateSpec, CmpMode, SortKey, WindowSpec};
use crate::model::columnar::{BudgetAccount, LogicalType, OwnedBatch, VectorBatch};
use crate::model::write::{FormatBatchWriter, WriteReport};

use super::super::EngineError;
use super::super::budget::{
    BudgetPool, DEFAULT_SPILL_FLOOR_BYTES, MemoryReservation, StageCancel,
    estimate_batch_untracked_bytes,
};
use super::super::hash_agg::{
    LOCAL_HT_LIMIT, UngroupedState, WorkerGroupedState, WorkerGroupingSetsState,
    aggregate_output_schema, merge_grouped_workers_into_sink,
    merge_grouping_sets_workers_into_sink,
};
use super::super::sort::{SortCollector, TopKCollector};
use super::super::window::{
    WindowPartitionCollector, eval_window_owned, eval_window_partitioned_into_sink,
};
use super::spool::{push_all_batches, take_to_owned_batch};
use super::{BatchSink, StageArtifact};

/// Streaming [`BatchSink`] writing every incoming [`OwnedBatch`] directly into a
/// [`FormatBatchWriter`] + [`ByteWrite`] and dropping the batch immediately (O(batch) RAM).
pub struct WriterBatchSink<W: FormatBatchWriter, O: ByteWrite> {
    writer: W,
    out: O,
    column_names: Vec<alloc::string::String>,
    schema: Vec<LogicalType>,
    started: bool,
    finished: bool,
    rows_written: u64,
    report: WriteReport,
}

impl<W: FormatBatchWriter, O: ByteWrite> WriterBatchSink<W, O> {
    /// Creates a new [`WriterBatchSink`] streaming batches to `writer` and `out`.
    #[must_use]
    pub const fn new(
        writer: W,
        out: O,
        column_names: Vec<alloc::string::String>,
        schema: Vec<LogicalType>,
    ) -> Self {
        Self {
            writer,
            out,
            column_names,
            schema,
            started: false,
            finished: false,
            rows_written: 0,
            report: WriteReport {
                bytes_written: 0,
                dropped_facts: crate::model::facts::FactMask::NONE,
            },
        }
    }

    /// Total rows streamed through this sink so far.
    #[inline]
    #[must_use]
    pub const fn rows_written(&self) -> u64 {
        self.rows_written
    }

    /// Final [`WriteReport`] populated after [`BatchSink::finish`].
    #[inline]
    #[must_use]
    pub const fn report(&self) -> WriteReport {
        self.report
    }

    /// Consumes the sink and returns the underlying `(writer, out)`.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> (W, O) {
        (self.writer, self.out)
    }

    fn ensure_started(&mut self, batch_schema: Option<&[LogicalType]>) -> Result<(), EngineError> {
        if self.started {
            return Ok(());
        }
        if self.schema.is_empty()
            && let Some(bs) = batch_schema
        {
            self.schema = bs.to_vec();
        }
        let name_refs: Vec<&str> = self
            .column_names
            .iter()
            .map(alloc::string::String::as_str)
            .collect();
        self.writer.begin(&name_refs, &self.schema, &mut self.out)?;
        self.started = true;
        Ok(())
    }
}

impl<W: FormatBatchWriter, O: ByteWrite> BatchSink for WriterBatchSink<W, O> {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        if !self.started {
            let inferred: Vec<LogicalType> = batch
                .columns
                .iter()
                .map(|c| c.logical_type.clone())
                .collect();
            self.ensure_started(Some(&inferred))?;
        }
        self.rows_written += batch.len() as u64;
        self.writer.write_batch(&batch, &mut self.out)?;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        if !self.finished {
            self.ensure_started(None)?;
            self.report = self.writer.finish(&mut self.out)?;
            self.finished = true;
        }
        Ok(())
    }
}

/// Shared per-stage context passed into [`PipelineSink`] workers and finalization.
pub struct SinkContext<'a> {
    /// Dialect comparison mode for the stage.
    pub cmp_mode: CmpMode,
    /// Deterministic 64-bit hash seed.
    pub hash_seed: u64,
    /// Active parallel worker count for the stage.
    pub workers: usize,
    /// Shared query memory budget pool.
    pub budget: &'a Arc<BudgetPool>,
    /// Shared [`BudgetAccount`] view of `budget`.
    pub budget_acct: &'a Arc<dyn BudgetAccount>,
    /// Cumulative spilled byte counter for this stage.
    pub spilled_bytes: &'a AtomicU64,
    /// Cooperative per-stage cancellation token (set on first error or global limit saturation).
    pub stage_cancel: &'a StageCancel,
}

/// Worker-local accumulator created by a [`PipelineSink`].
pub trait WorkerSink: Send {
    /// Consumes a borrowed batch without forcing an eager clone; returns `Ok(true)` to stop early.
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError>;

    /// Consumes an already-owned batch; returns `Ok(true)` to stop early.
    fn consume_owned(
        &mut self,
        batch: OwnedBatch,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        self.consume_borrowed(&batch, ctx)
    }

    /// Upcasts into `Box<dyn Any + Send>` for type-safe downcasting in [`PipelineSink::finalize`].
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send>;
}

/// Open parallel stage sink contract implemented by built-in [`Sink`]s and extension operators.
pub trait PipelineSink: Send + Sync {
    /// Operator name recorded in [`super::super::QueryProfile`].
    fn name(&self) -> &'static str;
    /// Minimum per-worker RAM floor used by [`BudgetPool::recommended_workers_with_floor`].
    fn worker_mem_floor(&self) -> usize {
        0
    }
    /// Invoked once on the coordinator thread before worker threads spawn for a stage run.
    fn prepare_stage(&self) {}
    /// Validates `schema` before workers spawn.
    fn validate_schema(&self, _schema: &[LogicalType]) -> Result<(), EngineError> {
        Ok(())
    }
    /// Returns the output schema emitted by this sink given `input_schema` (used to seed empty
    /// downstream [`super::BatchSpool`]s when zero rows are produced).
    fn output_schema(&self, input_schema: &[LogicalType]) -> Option<Vec<LogicalType>> {
        Some(input_schema.to_vec())
    }
    /// Optional shared sequence cutoff checked before processing new scan batches.
    fn cutoff_seq(&self) -> Option<Arc<AtomicU64>> {
        None
    }
    /// Returns `true` when the sink needs zero input rows (e.g. `LIMIT 0`) and can cancel the
    /// stage scan immediately before reading any morsel.
    fn is_immediately_finished(&self) -> bool {
        false
    }
    /// Constructs one worker-local [`WorkerSink`] accumulator for `schema`.
    fn new_worker(
        &self,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError>;
    /// Finalizes all worker accumulators, streaming output batches into `out_sink` and optionally
    /// returning a custom [`StageArtifact`].
    fn finalize(
        &self,
        workers: Vec<Box<dyn WorkerSink>>,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        out_sink: &mut dyn BatchSink,
    ) -> Result<Option<StageArtifact>, EngineError>;
}

/// Global parallel `LIMIT` / `OFFSET` [`PipelineSink`] enforcing an exact global row ceiling
/// across all workers with deterministic [`crate::model::columnar::BatchSeq`] ordering and shared
/// `cutoff_seq` pruning.
pub struct LimitSink {
    limit: Option<usize>,
    offset: usize,
    cutoff_seq: Arc<AtomicU64>,
    external_cutoff: bool,
    rows_by_seq: Arc<SyncLock<BTreeMap<u64, usize>>>,
}

impl fmt::Debug for LimitSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LimitSink")
            .field("limit", &self.limit)
            .field("offset", &self.offset)
            .field("cutoff_seq", &self.cutoff_seq.load(Ordering::Relaxed))
            .finish()
    }
}

impl LimitSink {
    /// Creates a global [`LimitSink`] emitting at most `limit` rows across all workers.
    #[inline]
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self::with_offset(Some(limit), 0)
    }
    /// Creates a global [`LimitSink`] skipping `offset` leading rows and emitting at most `limit`
    /// rows (`None` for unbounded after `offset`).
    #[inline]
    #[must_use]
    pub fn with_offset(limit: Option<usize>, offset: usize) -> Self {
        Self {
            limit,
            offset,
            cutoff_seq: Arc::new(AtomicU64::new(u64::MAX)),
            external_cutoff: false,
            rows_by_seq: Arc::new(SyncLock::new(BTreeMap::new())),
        }
    }
    /// Creates a global [`LimitSink`] sharing an atomic `cutoff_seq`.
    #[inline]
    #[must_use]
    pub fn with_cutoff_seq(limit: usize, cutoff_seq: Arc<AtomicU64>) -> Self {
        Self {
            limit: Some(limit),
            offset: 0,
            cutoff_seq,
            external_cutoff: true,
            rows_by_seq: Arc::new(SyncLock::new(BTreeMap::new())),
        }
    }
    /// Returns the shared atomic `cutoff_seq` lowered as soon as `offset + limit` rows are buffered
    /// at or below that sequence.
    #[inline]
    #[must_use]
    pub fn cutoff_seq(&self) -> &Arc<AtomicU64> {
        &self.cutoff_seq
    }
    #[inline]
    fn target_rows(&self) -> Option<usize> {
        match self.limit {
            Some(0) => Some(0),
            Some(l) => self.offset.checked_add(l),
            None => None,
        }
    }
}

fn truncate_batch(batch: &mut OwnedBatch, max_rows: usize) {
    if batch.len() > max_rows {
        match &mut batch.sel {
            Some(sel) => sel.truncate(max_rows),
            None => batch.sel = Some((0..max_rows as u32).collect()),
        }
        batch.compact();
    }
}

impl PipelineSink for LimitSink {
    #[inline]
    fn name(&self) -> &'static str {
        "Limit"
    }
    fn prepare_stage(&self) {
        self.rows_by_seq.with(BTreeMap::clear);
        if !self.external_cutoff {
            self.cutoff_seq.store(u64::MAX, Ordering::Release);
        }
    }
    #[inline]
    fn cutoff_seq(&self) -> Option<Arc<AtomicU64>> {
        Some(Arc::clone(&self.cutoff_seq))
    }
    #[inline]
    fn is_immediately_finished(&self) -> bool {
        self.limit == Some(0)
    }
    fn new_worker(
        &self,
        _: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        Ok(Box::new(BuiltInWorker::Limit {
            target: self.target_rows(),
            cutoff_seq: Arc::clone(&self.cutoff_seq),
            rows_by_seq: Arc::clone(&self.rows_by_seq),
            batches: Vec::new(),
            res: ctx.budget.register_reservation(0),
        }))
    }
    fn finalize(
        &self,
        workers: Vec<Box<dyn WorkerSink>>,
        _: &[LogicalType],
        _: &SinkContext<'_>,
        _: &dyn Executor,
        _: &dyn CancelToken,
        out_sink: &mut dyn BatchSink,
    ) -> Result<Option<StageArtifact>, EngineError> {
        let (all, res) = collect_sorted_workers(workers);
        let (mut rem_off, mut rem_lim) = (self.offset, self.limit);
        for mut b in all {
            if rem_lim == Some(0) {
                break;
            }
            let blen = b.len();
            if blen == 0 {
                continue;
            }
            if rem_off >= blen {
                rem_off -= blen;
                continue;
            }
            let start = rem_off;
            rem_off = 0;
            let take = rem_lim.map_or(blen - start, |rem| rem.min(blen - start));
            if take == 0 {
                break;
            }
            if start > 0 || take < blen {
                let sel: Vec<u32> = match &b.sel {
                    Some(existing) => existing[start..start + take].to_vec(),
                    None => (start as u32..(start + take) as u32).collect(),
                };
                b.apply_selection(sel);
                b.compact();
            }
            if let Some(ref mut rem) = rem_lim {
                *rem -= take;
            }
            out_sink.push_batch(b)?;
        }
        drop(res);
        Ok(None)
    }
}

/// Terminal operator specification attached to a [`super::PipelineStage`].
#[derive(Clone)]
#[non_exhaustive]
pub enum Sink {
    /// Materializes all surviving batches in deterministic [`crate::model::columnar::BatchSeq`] order.
    Collect,
    /// Discards all surviving rows.
    Discard,
    /// Caps output globally across all workers to at most `usize` rows.
    Limit(usize),
    /// Executes grouped or ungrouped adaptive hash aggregation.
    HashAggregate(AggregateSpec),
    /// Sorts all surviving rows by `SortKey`s (with external k-way merge under memory pressure).
    Sort(Vec<SortKey>),
    /// Maintains per-worker bounded heaps of size `limit` and merges them into sorted top-`K` rows.
    TopK {
        /// Ordering keys.
        keys: Vec<SortKey>,
        /// Maximum number of output rows to retain.
        limit: usize,
    },
    /// Evaluates SQL/jq window functions over partitioned/ordered rows.
    Window(WindowSpec),
    /// Open extension [`PipelineSink`] (e.g., hash-join build sink or custom artifact producer).
    Custom(Arc<dyn PipelineSink>),
}

impl fmt::Debug for Sink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Sink {
    pub(super) fn into_pipeline_sink(self) -> Arc<dyn PipelineSink> {
        match self {
            Self::Limit(n) => Arc::new(LimitSink::new(n)),
            Self::Custom(custom) => custom,
            other => Arc::new(other),
        }
    }
}

enum BuiltInWorker {
    Collect(Vec<OwnedBatch>, MemoryReservation),
    Discard,
    Limit {
        target: Option<usize>,
        cutoff_seq: Arc<AtomicU64>,
        rows_by_seq: Arc<SyncLock<BTreeMap<u64, usize>>>,
        batches: Vec<OwnedBatch>,
        res: MemoryReservation,
    },
    UngroupedAgg(UngroupedState),
    GroupedAgg(Box<WorkerGroupedState>, AggregateSpec),
    GroupingSetsAgg(Box<WorkerGroupingSetsState>),
    Sort(Box<SortCollector>),
    TopK(TopKCollector),
    WindowPart(Box<WindowPartitionCollector>),
}

impl WorkerSink for BuiltInWorker {
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        match self {
            Self::Discard => Ok(false),
            Self::Collect(_, _) | Self::Limit { .. } => {
                if let Self::Limit {
                    target, cutoff_seq, ..
                } = self
                {
                    if *target == Some(0) {
                        ctx.stage_cancel.cancel();
                        return Ok(true);
                    }
                    if batch.batch_seq > cutoff_seq.load(Ordering::Acquire) {
                        return Ok(true);
                    }
                }
                let owned = take_to_owned_batch(batch.clone(), Some(ctx.budget_acct))?;
                self.consume_owned(owned, ctx)
            }
            Self::UngroupedAgg(st) => {
                st.consume_batch(batch)?;
                Ok(false)
            }
            Self::GroupedAgg(st, spec) => {
                st.consume_batch(batch, spec, ctx.hash_seed, ctx.spilled_bytes)?;
                Ok(false)
            }
            Self::GroupingSetsAgg(st) => {
                st.consume_batch(batch, ctx.hash_seed, ctx.spilled_bytes)?;
                Ok(false)
            }
            Self::Sort(c) => {
                c.push_batch(batch, Some(ctx.budget_acct), Some(ctx.spilled_bytes))?;
                Ok(false)
            }
            Self::TopK(c) => {
                c.push_batch(batch)?;
                Ok(false)
            }
            Self::WindowPart(c) => {
                c.push_batch(batch, Some(ctx.spilled_bytes))?;
                Ok(false)
            }
        }
    }

    fn consume_owned(
        &mut self,
        mut batch: OwnedBatch,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        match self {
            Self::Collect(batches, res) => {
                res.track_add(estimate_batch_untracked_bytes(&batch))?;
                batches.push(batch);
                Ok(false)
            }
            Self::Limit {
                target,
                cutoff_seq,
                rows_by_seq,
                batches,
                res,
            } => {
                if *target == Some(0) {
                    ctx.stage_cancel.cancel();
                    return Ok(true);
                }
                if batch.batch_seq > cutoff_seq.load(Ordering::Acquire) {
                    return Ok(true);
                }
                let new_cut = (*target).and_then(|cap| {
                    truncate_batch(&mut batch, cap);
                    let (bseq, blen) = (batch.batch_seq, batch.len());
                    rows_by_seq.with(|by_seq| {
                        *by_seq.entry(bseq).or_insert(0) += blen;
                        let mut acc = 0usize;
                        let cut = by_seq.iter().find_map(|(&seq, &cnt)| {
                            acc = acc.saturating_add(cnt);
                            (acc >= cap).then_some(seq)
                        });
                        if let Some(c) = cut
                            && let Some(next_key) = c.checked_add(1)
                        {
                            let _ = by_seq.split_off(&next_key);
                        }
                        cut
                    })
                });
                if let Some(c) = new_cut {
                    cutoff_seq.fetch_min(c, Ordering::AcqRel);
                }
                let cur_cut = cutoff_seq.load(Ordering::Acquire);
                if batch.batch_seq > cur_cut {
                    return Ok(true);
                }
                batches.push(batch);
                if cur_cut < u64::MAX {
                    batches.retain(|b| b.batch_seq <= cur_cut);
                }
                let bytes: usize = batches.iter().map(estimate_batch_untracked_bytes).sum();
                res.set_usage(bytes)?;
                if ctx.workers <= 1 && new_cut.is_some() {
                    ctx.stage_cancel.cancel();
                    return Ok(true);
                }
                Ok(false)
            }
            other => other.consume_borrowed(&batch, ctx),
        }
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

fn collect_sorted_workers(
    workers: Vec<Box<dyn WorkerSink>>,
) -> (Vec<OwnedBatch>, Vec<MemoryReservation>) {
    let (mut all, mut res) = (Vec::new(), Vec::new());
    for w in workers {
        if let Ok(b) = w.into_any().downcast::<BuiltInWorker>()
            && let BuiltInWorker::Collect(batches, r)
            | BuiltInWorker::Limit {
                batches, res: r, ..
            } = *b
        {
            all.extend(batches);
            res.push(r);
        }
    }
    all.sort_by_key(VectorBatch::seq);
    (all, res)
}

impl PipelineSink for Sink {
    fn name(&self) -> &'static str {
        match self {
            Self::Collect => "Collect",
            Self::Discard => "Discard",
            Self::Limit(_) => "Limit",
            Self::HashAggregate(_) => "HashAggregate",
            Self::Sort(_) => "Sort",
            Self::TopK { .. } => "TopK",
            Self::Window(_) => "Window",
            Self::Custom(c) => c.name(),
        }
    }

    fn worker_mem_floor(&self) -> usize {
        match self {
            Self::HashAggregate(s) if !s.group_by.is_empty() => DEFAULT_SPILL_FLOOR_BYTES,
            Self::Sort(_) | Self::Window(_) => DEFAULT_SPILL_FLOOR_BYTES,
            Self::Custom(c) => c.worker_mem_floor(),
            _ => 0,
        }
    }

    fn prepare_stage(&self) {
        if let Self::Custom(c) = self {
            c.prepare_stage();
        }
    }

    fn is_immediately_finished(&self) -> bool {
        match self {
            Self::Limit(0) => true,
            Self::Custom(c) => c.is_immediately_finished(),
            _ => false,
        }
    }

    fn validate_schema(&self, schema: &[LogicalType]) -> Result<(), EngineError> {
        match self {
            Self::HashAggregate(spec) => {
                let _ = aggregate_output_schema(schema, spec)?;
            }
            Self::Window(spec) => {
                let _ = super::super::window::window_output_schema(schema, spec)?;
            }
            Self::Sort(keys) | Self::TopK { keys, .. } => {
                for k in keys {
                    super::super::check_col(k.col, schema.len())?;
                }
            }
            Self::Custom(c) => c.validate_schema(schema)?,
            Self::Collect | Self::Discard | Self::Limit(_) => {}
        }
        Ok(())
    }

    fn output_schema(&self, input_schema: &[LogicalType]) -> Option<Vec<LogicalType>> {
        match self {
            Self::HashAggregate(spec) => aggregate_output_schema(input_schema, spec).ok(),
            Self::Window(spec) => {
                super::super::window::window_output_schema(input_schema, spec).ok()
            }
            Self::Discard => Some(Vec::new()),
            Self::Custom(c) => c.output_schema(input_schema),
            Self::Collect | Self::Limit(_) | Self::Sort(_) | Self::TopK { .. } => {
                Some(input_schema.to_vec())
            }
        }
    }

    fn new_worker(
        &self,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        let local_limit = if ctx.workers <= 1 {
            usize::MAX
        } else {
            LOCAL_HT_LIMIT
        };
        let w = match self {
            Self::Collect => BuiltInWorker::Collect(Vec::new(), ctx.budget.register_reservation(0)),
            Self::Discard => BuiltInWorker::Discard,
            Self::Window(s) if s.partition_by.is_empty() => {
                BuiltInWorker::Collect(Vec::new(), ctx.budget.register_reservation(0))
            }
            Self::Window(spec) => {
                BuiltInWorker::WindowPart(Box::new(WindowPartitionCollector::new(
                    schema,
                    &spec.partition_by,
                    ctx.hash_seed,
                    ctx.budget.register_default_reservation(),
                )))
            }
            Self::Sort(keys) => BuiltInWorker::Sort(Box::new(SortCollector::new(
                schema.to_vec(),
                keys.clone(),
                ctx.cmp_mode,
                ctx.budget.register_default_reservation(),
            )?)),
            Self::TopK { keys, limit } => BuiltInWorker::TopK(TopKCollector::with_reservation(
                schema.to_vec(),
                keys.clone(),
                *limit,
                ctx.cmp_mode,
                ctx.budget.register_reservation(0),
            )?),
            Self::HashAggregate(spec) if !spec.grouping_sets.is_empty() => {
                BuiltInWorker::GroupingSetsAgg(Box::new(WorkerGroupingSetsState::new(
                    spec,
                    schema,
                    ctx.hash_seed,
                    local_limit,
                    ctx.budget,
                )?))
            }
            Self::HashAggregate(spec) if spec.group_by.is_empty() => {
                BuiltInWorker::UngroupedAgg(UngroupedState::new(&spec.aggs, schema)?)
            }
            Self::HashAggregate(spec) => BuiltInWorker::GroupedAgg(
                Box::new(WorkerGroupedState::new(
                    spec,
                    schema,
                    ctx.hash_seed,
                    local_limit,
                    ctx.budget.register_default_reservation(),
                )?),
                spec.clone(),
            ),
            Self::Custom(c) => return c.new_worker(schema, ctx),
            Self::Limit(_) => {
                return Err(EngineError::InvalidPlan(
                    "Sink::Limit must be lowered via with_sink or LimitSink",
                ));
            }
        };
        Ok(Box::new(w))
    }

    fn finalize(
        &self,
        workers: Vec<Box<dyn WorkerSink>>,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        out_sink: &mut dyn BatchSink,
    ) -> Result<Option<StageArtifact>, EngineError> {
        macro_rules! take_builtin {
            ($pat:pat => $val:expr) => {
                workers
                    .into_iter()
                    .filter_map(|w| match *w.into_any().downcast::<BuiltInWorker>().ok()? {
                        $pat => Some($val),
                        _ => None,
                    })
                    .collect()
            };
        }
        match self {
            Self::Discard => {}
            Self::Collect => {
                let (all, res) = collect_sorted_workers(workers);
                push_all_batches(out_sink, all)?;
                drop(res);
            }
            Self::HashAggregate(spec) => {
                let out_schema = aggregate_output_schema(schema, spec)?;
                if !spec.grouping_sets.is_empty() {
                    merge_grouping_sets_workers_into_sink(
                        take_builtin!(BuiltInWorker::GroupingSetsAgg(st) => *st),
                        spec,
                        schema,
                        &out_schema,
                        ctx.hash_seed,
                        ctx.budget,
                        ctx.spilled_bytes,
                        exec,
                        cancel,
                        out_sink,
                    )?;
                } else if spec.group_by.is_empty() {
                    let mut combined = UngroupedState::new(&spec.aggs, schema)?;
                    let parts: Vec<UngroupedState> =
                        take_builtin!(BuiltInWorker::UngroupedAgg(st) => st);
                    for st in parts {
                        combined.merge(&st)?;
                    }
                    out_sink.push_batch(combined.finish(&out_schema))?;
                } else {
                    merge_grouped_workers_into_sink(
                        take_builtin!(BuiltInWorker::GroupedAgg(st, _) => *st),
                        spec,
                        schema,
                        &out_schema,
                        ctx.hash_seed,
                        ctx.budget,
                        ctx.spilled_bytes,
                        exec,
                        cancel,
                        out_sink,
                    )?;
                }
            }
            Self::Sort(_) => SortCollector::merge_and_finish_into_sink(
                take_builtin!(BuiltInWorker::Sort(c) => *c),
                Some(ctx.spilled_bytes),
                exec,
                cancel,
                out_sink,
            )?,
            Self::TopK { keys, limit } => {
                let mut merged = TopKCollector::with_reservation(
                    schema.to_vec(),
                    keys.clone(),
                    *limit,
                    ctx.cmp_mode,
                    ctx.budget.register_reservation(0),
                )?;
                let parts: Vec<TopKCollector> = take_builtin!(BuiltInWorker::TopK(c) => c);
                for c in parts {
                    merged.merge_checked(c)?;
                }
                push_all_batches(out_sink, merged.finish_with_budget(Some(ctx.budget_acct))?)?;
            }
            Self::Window(spec) if spec.partition_by.is_empty() => {
                let (all, res) = collect_sorted_workers(workers);
                push_all_batches(
                    out_sink,
                    eval_window_owned(
                        all,
                        res,
                        spec,
                        ctx.cmp_mode,
                        Some(ctx.budget),
                        exec,
                        cancel,
                    )?,
                )?;
            }
            Self::Window(spec) => eval_window_partitioned_into_sink(
                take_builtin!(BuiltInWorker::WindowPart(c) => *c),
                spec,
                ctx.cmp_mode,
                Some(ctx.budget),
                exec,
                cancel,
                out_sink,
            )?,
            Self::Custom(c) => return c.finalize(workers, schema, ctx, exec, cancel, out_sink),
            Self::Limit(_) => {
                return Err(EngineError::InvalidPlan(
                    "Sink::Limit must be lowered via with_sink or LimitSink",
                ));
            }
        }
        Ok(None)
    }
}
