//! Topological multi-input DAG execution [`PipelineGraph`] with open [`PipelineSink`],
//! spillable [`ArtifactStore`] / [`BatchSpool`], [`DynamicFilterSlot`] barrier publishing,
//! cooperative [`StageCancel`], and global parallel [`LimitSink`].

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::fmt;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::host::{CancelToken, Clock, Executor, SyncLock};
use crate::ir::{
    AggregateSpec, CmpMode, EvalDialect, Expr, ExprArena, ExprId, JqProgram, SortKey, WindowSpec,
    extract_scan_predicates, extract_scan_predicates_for,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnPredicate, DynamicFilterSlot, LogicalType, NumericDriftMode,
    OwnedBatch, ScanPredicate, VectorBatch,
};

use super::budget::{
    BudgetPool, CombinedCancel, DEFAULT_SPILL_FLOOR_BYTES, MemoryReservation, StageCancel,
    estimate_batch_untracked_bytes,
};
use super::coalesce::CoalesceBatches;
use super::filter::apply_filter_arena;
use super::hash_agg::{
    LOCAL_HT_LIMIT, UngroupedState, WorkerGroupedState, WorkerGroupingSetsState,
    aggregate_output_schema, merge_grouped_workers_into_sink,
    merge_grouping_sets_workers_into_sink,
};
use super::profile::{OperatorProfile, QueryProfile};
use super::project::{apply_project_arena, project_schema_arena};
use super::row_store::MultiplexedSpillAppender;
use super::sort::{SortCollector, TopKCollector};
use super::source::{DynMorselSource, MorselSource};
use super::spill::{SpillBatchReader, SpillSegment};
use super::vm::{ValueHandle, VectorVmOperator, VmStore};
use super::window::{
    WindowPartitionCollector, eval_window_owned, eval_window_partitioned_into_sink,
};
use super::{EngineConfig, EngineError};

/// Unique handle identifying a stage node inside a [`PipelineGraph`] DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StageId(pub u32);

/// Execution status returned by a [`PushOperator`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpStatus {
    /// Consumed input and needs another batch (or [`PushOperator::finish`]).
    NeedMoreInput,
    /// Emitted output and has more buffered output for the same input (1:N or multi-batch drain).
    HaveMoreOutput,
    /// Terminated early and needs no more input.
    Finished,
}

/// Composable push-based vectorized operator supporting 1:0, 1:1, 1:N, N:1, and early-stop flow.
pub trait PushOperator: Send {
    /// Operator label recorded in [`QueryProfile`].
    fn name(&self) -> &'static str;

    /// Optional zero-copy in-place filter hook run directly on borrowed scan batches.
    fn try_filter_in_place(
        &mut self,
        _batch: &mut VectorBatch<'_>,
    ) -> Option<Result<(), EngineError>> {
        None
    }

    /// Optional zero-copy execution directly on a borrowed scan batch, avoiding scan-batch
    /// reallocation and cloning when the operator gathers its own output batches.
    fn try_execute_borrowed(
        &mut self,
        _batch: &VectorBatch<'_>,
        _output: &mut Option<OwnedBatch>,
        _cancel: &dyn CancelToken,
    ) -> Option<Result<OpStatus, EngineError>> {
        None
    }

    /// Processes an incoming `input` batch (or `None` to poll additional output after
    /// [`OpStatus::HaveMoreOutput`]), writing any emitted batch into `output`.
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError>;

    /// Processes an incoming `input` batch while polling `cancel` inside long-running loops.
    fn execute_with_cancel(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
        _cancel: &dyn CancelToken,
    ) -> Result<OpStatus, EngineError> {
        self.execute(input, output)
    }

    /// Flushes any buffered state at end-of-stream.
    fn finish(&mut self, _output: &mut Option<OwnedBatch>) -> Result<OpStatus, EngineError> {
        Ok(OpStatus::Finished)
    }
}

/// Thread-safe factory constructing one worker-local [`PushOperator`] per parallel worker.
pub type OpFactory = Arc<dyn Fn() -> Box<dyn PushOperator> + Send + Sync>;

/// Callback invoked at a hard stage barrier after an upstream stage finishes finalizing its output.
pub type StageBarrierHook = Arc<dyn Fn(&[OwnedBatch]) -> Result<(), EngineError> + Send + Sync>;

/// Callback building a runtime [`ColumnPredicate`] from a stage's output to publish into a
/// [`DynamicFilterSlot`] before downstream stages begin executing.
pub type DynamicFilterBuilder =
    Arc<dyn Fn(&[OwnedBatch]) -> Result<Option<ColumnPredicate>, EngineError> + Send + Sync>;

/// Streaming batch consumer receiving output batches from a [`PipelineGraph`].
pub trait BatchSink: Send {
    /// Consumes one materialized output batch.
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError>;

    /// Finalizes the sink after all batches have been pushed.
    fn finish(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// Default in-memory [`BatchSink`] collecting all emitted [`OwnedBatch`]es into a `Vec`.
#[derive(Debug, Default)]
pub struct CollectBatchSink {
    batches: Vec<OwnedBatch>,
    rows: u64,
}

impl CollectBatchSink {
    /// Creates an empty [`CollectBatchSink`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            batches: Vec::new(),
            rows: 0,
        }
    }
    /// Returns total rows received so far.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> u64 {
        self.rows
    }
    /// Returns a slice of collected output batches.
    #[inline]
    #[must_use]
    pub fn batches(&self) -> &[OwnedBatch] {
        &self.batches
    }
    /// Consumes the sink and returns all collected output batches.
    #[inline]
    #[must_use]
    pub fn into_batches(self) -> Vec<OwnedBatch> {
        self.batches
    }
}

impl BatchSink for CollectBatchSink {
    #[inline]
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        self.rows += batch.len() as u64;
        self.batches.push(batch);
        Ok(())
    }
}

struct CountingSink<'a> {
    inner: &'a mut dyn BatchSink,
    rows_out: u64,
}

impl BatchSink for CountingSink<'_> {
    #[inline]
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        self.rows_out += batch.len() as u64;
        self.inner.push_batch(batch)
    }
    #[inline]
    fn finish(&mut self) -> Result<(), EngineError> {
        self.inner.finish()
    }
}

// ============================================================================
// Spillable BatchSpool & Typed ArtifactStore
// ============================================================================

/// Spillable, [`BudgetPool`]-accounted batch spool backing inter-stage DAG handoffs and multi-input
/// `UNION ALL` sources.
pub struct BatchSpool {
    schema: Vec<LogicalType>,
    in_memory: Vec<OwnedBatch>,
    in_memory_bytes: usize,
    next_seq: u64,
    spilled: Vec<SpillSegment>,
    appender: MultiplexedSpillAppender,
    reservation: MemoryReservation,
}

impl BatchSpool {
    /// Creates an empty [`BatchSpool`] tracked under `reservation`.
    #[inline]
    #[must_use]
    pub fn new(schema: Vec<LogicalType>, reservation: MemoryReservation) -> Self {
        Self {
            schema,
            in_memory: Vec::new(),
            in_memory_bytes: 0,
            next_seq: 0,
            spilled: Vec::new(),
            appender: MultiplexedSpillAppender::new(),
            reservation,
        }
    }

    /// Returns `true` if any portion of this spool spilled to external storage.
    #[inline]
    #[must_use]
    pub fn is_spilled(&self) -> bool {
        !self.spilled.is_empty()
    }

    /// Appends `batch`, charging untracked bytes to [`BudgetPool`] and spilling to a 1-FD
    /// [`SpillSegment`] under memory pressure when [`crate::host::SpillIo`] is attached.
    pub fn push(
        &mut self,
        mut batch: OwnedBatch,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        if self.schema.is_empty() && !batch.columns.is_empty() {
            self.schema = batch
                .columns
                .iter()
                .map(|c| c.logical_type.clone())
                .collect();
        }
        if batch.is_empty() {
            return Ok(());
        }
        batch.batch_seq = self.next_seq;
        batch.batch_sub_seq = 0;
        self.next_seq += 1;
        self.in_memory_bytes = self
            .in_memory_bytes
            .saturating_add(estimate_batch_untracked_bytes(&batch));
        self.in_memory.push(batch);
        let over = self.reservation.set_usage(self.in_memory_bytes).is_err();
        if over || (self.reservation.should_spill() && self.in_memory_bytes > 0) {
            if let Some(spill_io) = self.reservation.pool().spill_io().cloned() {
                let seg =
                    self.appender
                        .append_batches(&self.in_memory, &spill_io, spilled_counter)?;
                if seg.len > 0 {
                    self.spilled.push(seg);
                }
                self.in_memory.clear();
                self.in_memory_bytes = 0;
                self.reservation.set_usage(0)?;
            } else if over {
                return Err(EngineError::OutOfMemory);
            }
        }
        Ok(())
    }

    fn for_each_spilled(
        &self,
        mut f: impl FnMut(OwnedBatch) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if self.spilled.is_empty() {
            return Ok(());
        }
        let acct: Arc<dyn BudgetAccount> = Arc::new(self.reservation.pool().clone());
        for seg in &self.spilled {
            let mut r = SpillBatchReader::from_segment(seg)?.with_budget(Some(Arc::clone(&acct)));
            while let Some(b) = r.next_batch()? {
                f(b)?;
            }
        }
        Ok(())
    }

    /// Streams every batch in this spool into `sink` and releases its reservation.
    pub fn drain_into_sink(mut self, sink: &mut dyn BatchSink) -> Result<(), EngineError> {
        self.for_each_spilled(|b| sink.push_batch(b))?;
        push_all_batches(sink, self.in_memory.drain(..))?;
        self.in_memory_bytes = 0;
        self.reservation.release_all();
        Ok(())
    }

    /// Materializes all batches in this spool into a `Vec<OwnedBatch>`.
    pub fn materialize_batches(&self) -> Result<Vec<OwnedBatch>, EngineError> {
        if self.spilled.is_empty() {
            return Ok(self.in_memory.clone());
        }
        let mut out = Vec::new();
        self.for_each_spilled(|b| {
            out.push(b);
            Ok(())
        })?;
        out.extend(self.in_memory.iter().cloned());
        Ok(out)
    }
}

struct SpoolBatchSink<'a>(BatchSpool, &'a AtomicU64);
impl BatchSink for SpoolBatchSink<'_> {
    #[inline]
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        self.0.push(batch, Some(self.1))
    }
}

struct MultiSpoolSource<'a> {
    spools: Vec<&'a BatchSpool>,
    schema: Vec<LogicalType>,
    chunks: Vec<(usize, bool, usize)>,
    next_chunk: AtomicUsize,
    budget: Arc<dyn BudgetAccount>,
}

impl<'a> MultiSpoolSource<'a> {
    fn new(spools: Vec<&'a BatchSpool>, budget: Arc<dyn BudgetAccount>) -> Self {
        let schema = spools
            .iter()
            .find(|s| !s.schema.is_empty())
            .map_or_else(Vec::new, |s| s.schema.clone());
        let mut chunks = Vec::new();
        for (si, sp) in spools.iter().enumerate() {
            chunks.extend((0..sp.spilled.len()).map(|i| (si, true, i)));
            chunks.extend((0..sp.in_memory.len()).map(|i| (si, false, i)));
        }
        Self {
            spools,
            schema,
            chunks,
            next_chunk: AtomicUsize::new(0),
            budget,
        }
    }
}

enum SpoolMorsel<'a> {
    InMem(usize, Option<usize>),
    Spill(
        usize,
        Option<&'a SpillSegment>,
        Option<SpillBatchReader<'a>>,
    ),
}

impl<'a, 'src: 'a> MorselSource<'src> for MultiSpoolSource<'a> {
    type Morsel = SpoolMorsel<'a>;
    type WorkerState = ();
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.schema
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.chunks.len().max(1)
    }
    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let &(si, is_spill, idx) = self
            .chunks
            .get(self.next_chunk.fetch_add(1, Ordering::Relaxed))?;
        Some(if is_spill {
            SpoolMorsel::Spill(si, Some(&self.spools[si].spilled[idx]), None)
        } else {
            SpoolMorsel::InMem(si, Some(idx))
        })
    }
    #[inline]
    fn new_worker_state(&self) {}
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        _: &mut (),
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        match morsel {
            SpoolMorsel::InMem(si, bi_opt) => {
                let Some(bi) = bi_opt.take() else {
                    return Ok(false);
                };
                let src = &self.spools[*si].in_memory[bi];
                if src.is_empty() {
                    return Ok(false);
                }
                *out = src.clone();
                out.batch_seq = ((*si as u64) << 40) | (src.batch_seq & ((1u64 << 40) - 1));
                out.batch_sub_seq = 0;
                Ok(true)
            }
            SpoolMorsel::Spill(si, seg_opt, reader_opt) => {
                if let Some(seg) = seg_opt.take() {
                    *reader_opt = Some(
                        SpillBatchReader::from_segment(seg)?
                            .with_budget(Some(Arc::clone(&self.budget))),
                    );
                }
                let Some(reader) = reader_opt.as_mut() else {
                    return Ok(false);
                };
                while let Some(mut b) = reader.next_batch()? {
                    if !b.is_empty() {
                        b.batch_seq = ((*si as u64) << 40) | (b.batch_seq & ((1u64 << 40) - 1));
                        *out = b;
                        return Ok(true);
                    }
                }
                *reader_opt = None;
                Ok(false)
            }
        }
    }
}

/// Typed artifact produced by a DAG stage and stored in [`ArtifactStore`] across stage barriers.
pub enum StageArtifact {
    /// Spillable, budget-accounted stream of [`OwnedBatch`]es.
    Batches(BatchSpool),
    /// Opaque typed stage output (e.g., hash-join build table) shared with downstream stages.
    Custom(Arc<dyn Any + Send + Sync>),
}

/// Per-execution store mapping [`StageId`]s to their finalized [`StageArtifact`]s.
#[derive(Default)]
pub struct ArtifactStore {
    slots: Vec<Option<StageArtifact>>,
}

impl ArtifactStore {
    /// Creates an empty [`ArtifactStore`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { slots: Vec::new() }
    }
    /// Inserts or replaces the [`StageArtifact`] produced by `id`.
    pub fn insert(&mut self, id: StageId, artifact: StageArtifact) {
        let idx = id.0 as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        self.slots[idx] = Some(artifact);
    }
    /// Returns the [`BatchSpool`] stored for `id`, if present.
    #[inline]
    #[must_use]
    pub fn batches(&self, id: StageId) -> Option<&BatchSpool> {
        match self.slots.get(id.0 as usize)?.as_ref()? {
            StageArtifact::Batches(sp) => Some(sp),
            StageArtifact::Custom(_) => None,
        }
    }
    /// Downcasts and clones a [`StageArtifact::Custom`] payload stored for `id`.
    #[inline]
    #[must_use]
    pub fn custom<T: Send + Sync + 'static>(&self, id: StageId) -> Option<Arc<T>> {
        match self.slots.get(id.0 as usize)?.as_ref()? {
            StageArtifact::Custom(arc) => Arc::clone(arc).downcast::<T>().ok(),
            StageArtifact::Batches(_) => None,
        }
    }
    /// Removes and returns the [`StageArtifact`] for `id`.
    #[inline]
    pub fn take(&mut self, id: StageId) -> Option<StageArtifact> {
        self.slots.get_mut(id.0 as usize)?.take()
    }
}

// ============================================================================
// Worker-Local Push Operators
// ============================================================================

/// Vectorized filter [`PushOperator`].
pub struct FilterOp {
    arena: ExprArena,
    root: ExprId,
    dialect: EvalDialect,
    sel_scratch: Vec<u32>,
}

impl FilterOp {
    /// Creates a new [`FilterOp`] evaluating `expr` under `dialect`.
    #[inline]
    #[must_use]
    pub fn new(expr: Expr, dialect: EvalDialect) -> Self {
        let mut arena = ExprArena::new();
        let root = arena.lower_expr(&expr);
        Self::from_arena(arena, root, dialect)
    }

    /// Creates a new [`FilterOp`] directly from a canonical [`ExprArena`] and [`ExprId`].
    #[inline]
    #[must_use]
    pub fn from_arena(arena: ExprArena, root: ExprId, dialect: EvalDialect) -> Self {
        Self {
            arena,
            root,
            dialect,
            sel_scratch: Vec::with_capacity(BATCH_SIZE),
        }
    }
}

impl PushOperator for FilterOp {
    #[inline]
    fn name(&self) -> &'static str {
        "Filter"
    }
    #[inline]
    fn try_filter_in_place(
        &mut self,
        batch: &mut VectorBatch<'_>,
    ) -> Option<Result<(), EngineError>> {
        Some(apply_filter_arena(
            batch,
            &self.arena,
            self.root,
            self.dialect,
            &mut self.sel_scratch,
        ))
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(mut batch) = input {
            apply_filter_arena(
                &mut batch,
                &self.arena,
                self.root,
                self.dialect,
                &mut self.sel_scratch,
            )?;
            if !batch.is_empty() {
                *output = Some(batch);
            }
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

/// Vectorized projection [`PushOperator`].
pub struct ProjectOp {
    arena: ExprArena,
    exprs: Vec<ExprId>,
    dialect: EvalDialect,
}

impl ProjectOp {
    /// Creates a new [`ProjectOp`] evaluating `exprs` under `dialect`.
    #[inline]
    #[must_use]
    pub fn new(exprs: Vec<Expr>, dialect: EvalDialect) -> Self {
        let mut arena = ExprArena::new();
        let ids = exprs.iter().map(|e| arena.lower_expr(e)).collect();
        Self::from_arena(arena, ids, dialect)
    }

    /// Creates a new [`ProjectOp`] directly from a canonical [`ExprArena`] and [`ExprId`] list.
    #[inline]
    #[must_use]
    pub fn from_arena(arena: ExprArena, exprs: Vec<ExprId>, dialect: EvalDialect) -> Self {
        Self {
            arena,
            exprs,
            dialect,
        }
    }
}

impl PushOperator for ProjectOp {
    #[inline]
    fn name(&self) -> &'static str {
        "Project"
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            let projected = apply_project_arena(&batch, &self.arena, &self.exprs, self.dialect)?;
            if !projected.is_empty() {
                *output = Some(projected);
            }
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

/// Batch-coalescing [`PushOperator`] wrapping [`CoalesceBatches`].
pub struct CoalesceOp {
    inner: CoalesceBatches<'static>,
    queued: VecDeque<OwnedBatch>,
}

impl CoalesceOp {
    /// Creates a new [`CoalesceOp`] targeting `target_rows` per output batch.
    #[inline]
    #[must_use]
    pub fn new(target_rows: usize, drift_mode: NumericDriftMode) -> Self {
        Self {
            inner: CoalesceBatches::with_target_rows(target_rows, drift_mode),
            queued: VecDeque::new(),
        }
    }
    /// Attaches a [`BudgetAccount`] for dead-buffer compaction accounting.
    #[inline]
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.inner = self.inner.with_budget(budget);
        self
    }
}

impl PushOperator for CoalesceOp {
    #[inline]
    fn name(&self) -> &'static str {
        "CoalesceBatches"
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            self.queued.extend(self.inner.push(batch));
        }
        *output = self.queued.pop_front();
        Ok(if self.queued.is_empty() {
            OpStatus::NeedMoreInput
        } else {
            OpStatus::HaveMoreOutput
        })
    }
    fn finish(&mut self, output: &mut Option<OwnedBatch>) -> Result<OpStatus, EngineError> {
        if let Some(b) = self.queued.pop_front() {
            *output = Some(b);
            return Ok(OpStatus::HaveMoreOutput);
        }
        *output = self.inner.finish();
        Ok(OpStatus::Finished)
    }
}

/// Resumable 1:N [`PushOperator`] executing a compiled [`JqProgram`] via [`VectorVmOperator`].
pub struct VmPushOp {
    vm: VectorVmOperator<'static>,
    input_col: usize,
    has_active_input: bool,
    reservation: Option<MemoryReservation>,
    cancel: Option<Arc<dyn CancelToken + Send + Sync>>,
}

impl VmPushOp {
    /// Creates a new [`VmPushOp`] running `program` over column `input_col`.
    #[must_use]
    pub fn new(program: &JqProgram, input_col: usize) -> Self {
        Self {
            vm: VectorVmOperator::from_program(program, VmStore::new(&[])),
            input_col,
            has_active_input: false,
            reservation: None,
            cancel: None,
        }
    }
    /// Attaches a [`BudgetPool`] enforcing persistent working-memory and output-buffer limits.
    #[must_use]
    pub fn with_budget(mut self, pool: Arc<BudgetPool>) -> Self {
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&pool) as Arc<dyn BudgetAccount>;
        self.vm = self.vm.with_output_budget(acct);
        self.reservation = Some(pool.register_reservation(0));
        self
    }
    /// Attaches a cooperative [`CancelToken`] polled during standalone [`PushOperator::execute`]
    /// calls.
    #[must_use]
    pub fn with_cancel(mut self, cancel: Arc<dyn CancelToken + Send + Sync>) -> Self {
        self.cancel = Some(cancel);
        self
    }
    /// Returns a reference to the underlying [`VectorVmOperator`].
    #[inline]
    #[must_use]
    pub const fn vm(&self) -> &VectorVmOperator<'static> {
        &self.vm
    }

    fn step(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            super::check_col(self.input_col, batch.columns.len())?;
            let col = &batch.columns[self.input_col];
            let row_inputs: Vec<ValueHandle> = (0..batch.len())
                .map(|i| {
                    let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
                    self.vm.store.from_column_row(col, phys)
                })
                .collect();
            self.vm.push_input(batch, row_inputs);
            self.has_active_input = true;
        }
        if !self.has_active_input {
            return Ok(OpStatus::NeedMoreInput);
        }
        if let Some(out_batch) = self
            .vm
            .get_output_with_cancel(self.reservation.as_mut(), cancel)?
        {
            *output = Some(out_batch);
            return Ok(OpStatus::HaveMoreOutput);
        }
        self.has_active_input = false;
        self.vm.compact_idle_store();
        if let Some(res) = self.reservation.as_mut() {
            let _ = self.vm.store.sync_reservation(res);
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

impl PushOperator for VmPushOp {
    #[inline]
    fn name(&self) -> &'static str {
        "VectorVm"
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        let cancel = self.cancel.clone();
        self.step(
            input,
            output,
            cancel.as_deref().map(|c| c as &dyn CancelToken),
        )
    }
    fn execute_with_cancel(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
        cancel: &dyn CancelToken,
    ) -> Result<OpStatus, EngineError> {
        self.step(input, output, Some(cancel))
    }
}

// ============================================================================
// Open PipelineSink Trait, Global LimitSink, & Built-In Sink Impl
// ============================================================================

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
    /// Read-only view of upstream artifacts materialized by dependency stages.
    pub artifacts: &'a ArtifactStore,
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
    /// Operator name recorded in [`QueryProfile`].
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
    /// Optional shared sequence cutoff checked before processing new scan batches.
    fn cutoff_seq(&self) -> Option<Arc<AtomicU64>> {
        None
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

/// Global parallel `LIMIT` [`PipelineSink`] enforcing an exact global row ceiling across all
/// workers with deterministic [`crate::model::columnar::BatchSeq`] ordering and shared
/// `cutoff_seq` pruning.
pub struct LimitSink {
    limit: usize,
    cutoff_seq: Arc<AtomicU64>,
    external_cutoff: bool,
    rows_by_seq: Arc<SyncLock<BTreeMap<u64, usize>>>,
}

impl fmt::Debug for LimitSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LimitSink")
            .field("limit", &self.limit)
            .field("cutoff_seq", &self.cutoff_seq.load(Ordering::Relaxed))
            .finish()
    }
}

impl LimitSink {
    /// Creates a global [`LimitSink`] emitting at most `limit` rows across all workers.
    #[inline]
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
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
            limit,
            cutoff_seq,
            external_cutoff: true,
            rows_by_seq: Arc::new(SyncLock::new(BTreeMap::new())),
        }
    }
    /// Returns the shared atomic `cutoff_seq` lowered as soon as `limit` rows are buffered at or
    /// below that sequence.
    #[inline]
    #[must_use]
    pub fn cutoff_seq(&self) -> &Arc<AtomicU64> {
        &self.cutoff_seq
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
    fn new_worker(
        &self,
        _: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        Ok(Box::new(BuiltInWorker::Limit {
            limit: self.limit,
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
        let mut left = self.limit;
        for mut b in all {
            if left == 0 {
                break;
            }
            truncate_batch(&mut b, left);
            left -= b.len();
            out_sink.push_batch(b)?;
        }
        drop(res);
        Ok(None)
    }
}

/// Terminal operator specification attached to a [`PipelineStage`].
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
    fn into_pipeline_sink(self) -> Arc<dyn PipelineSink> {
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
        limit: usize,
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
                    limit, cutoff_seq, ..
                } = self
                {
                    if *limit == 0 {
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
                st.consume_batch(batch);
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
                limit,
                cutoff_seq,
                rows_by_seq,
                batches,
                res,
            } => {
                if *limit == 0 {
                    ctx.stage_cancel.cancel();
                    return Ok(true);
                }
                if batch.batch_seq > cutoff_seq.load(Ordering::Acquire) {
                    return Ok(true);
                }
                truncate_batch(&mut batch, *limit);
                let bseq = batch.batch_seq;
                let blen = batch.len();
                let new_cut = rows_by_seq.with(|by_seq| {
                    *by_seq.entry(bseq).or_insert(0) += blen;
                    let mut acc = 0usize;
                    let mut cut = None;
                    for (&seq, &cnt) in by_seq.iter() {
                        acc = acc.saturating_add(cnt);
                        if acc >= *limit {
                            cut = Some(seq);
                            break;
                        }
                    }
                    if let Some(c) = cut {
                        let _ = by_seq.split_off(&(c.saturating_add(1)));
                    }
                    cut
                });
                if let Some(c) = new_cut {
                    cutoff_seq.fetch_min(c, Ordering::AcqRel);
                }
                let cur_cut = cutoff_seq.load(Ordering::Acquire);
                if bseq > cur_cut {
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
        if let Ok(b) = w.into_any().downcast::<BuiltInWorker>() {
            match *b {
                BuiltInWorker::Collect(batches, r)
                | BuiltInWorker::Limit {
                    batches, res: r, ..
                } => {
                    all.extend(batches);
                    res.push(r);
                }
                _ => {}
            }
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

    fn validate_schema(&self, schema: &[LogicalType]) -> Result<(), EngineError> {
        match self {
            Self::HashAggregate(spec) => {
                let _ = aggregate_output_schema(schema, spec)?;
            }
            Self::Window(spec) => {
                let _ = super::window::window_output_schema(schema, spec)?;
            }
            Self::Sort(keys) | Self::TopK { keys, .. } => {
                for k in keys {
                    super::check_col(k.col, schema.len())?;
                }
            }
            Self::Custom(c) => c.validate_schema(schema)?,
            Self::Collect | Self::Discard | Self::Limit(_) => {}
        }
        Ok(())
    }

    fn new_worker(
        &self,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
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
                    if ctx.workers <= 1 {
                        usize::MAX
                    } else {
                        LOCAL_HT_LIMIT
                    },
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
                    if ctx.workers <= 1 {
                        usize::MAX
                    } else {
                        LOCAL_HT_LIMIT
                    },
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
                    let gs_workers: Vec<WorkerGroupingSetsState> =
                        take_builtin!(BuiltInWorker::GroupingSetsAgg(st) => *st);
                    merge_grouping_sets_workers_into_sink(
                        gs_workers,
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
                        combined.merge(&st);
                    }
                    out_sink.push_batch(combined.finish(&out_schema))?;
                } else {
                    let grouped: Vec<WorkerGroupedState> =
                        take_builtin!(BuiltInWorker::GroupedAgg(st, _) => *st);
                    merge_grouped_workers_into_sink(
                        grouped,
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

// ============================================================================
// PipelineStage & Multi-Input Topological DAG PipelineGraph
// ============================================================================

/// One parallel execution stage (`Filter` -> `Project` -> optional worker-local `PushOperator`s ->
/// [`PipelineSink`]) bounded by optional barrier hooks and [`DynamicFilterSlot`] publishers.
#[derive(Clone)]
pub struct PipelineStage {
    dialect: EvalDialect,
    filter: Option<(Arc<ExprArena>, ExprId)>,
    project: Option<(Arc<ExprArena>, Vec<ExprId>)>,
    op_factories: Vec<OpFactory>,
    sink: Arc<dyn PipelineSink>,
    barrier_hook: Option<StageBarrierHook>,
    dyn_filter_pub: Option<(Arc<DynamicFilterSlot>, DynamicFilterBuilder)>,
}

impl fmt::Debug for PipelineStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineStage")
            .field("dialect", &self.dialect)
            .field("sink", &self.sink.name())
            .field("op_factories", &self.op_factories.len())
            .finish()
    }
}

impl Default for PipelineStage {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! stage_setters {
    ($self_pat:ident, $get_stage:expr; $( $(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),+) => |$st:ident| $body:expr; )*) => {
        $(
            $(#[$meta])*
            #[inline]
            #[must_use]
            pub fn $name(mut $self_pat, $($arg: $ty),+) -> Self {
                if let Some($st) = $get_stage { $body; }
                $self_pat
            }
        )*
    };
}

impl PipelineStage {
    /// Creates a new stage with [`EvalDialect::Sql3vl`] and [`Sink::Collect`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            dialect: EvalDialect::Sql3vl,
            filter: None,
            project: None,
            op_factories: Vec::new(),
            sink: Arc::new(Sink::Collect),
            barrier_hook: None,
            dyn_filter_pub: None,
        }
    }
    /// Sets the [`EvalDialect`] governing filter, projection, and sink comparison semantics.
    #[inline]
    #[must_use]
    pub const fn with_dialect(mut self, dialect: EvalDialect) -> Self {
        self.dialect = dialect;
        self
    }

    stage_setters!(self, Some(&mut self);
        /// Attaches a residual vectorized filter expression evaluated in-place on every scan batch.
        fn with_filter(expr: Expr) => |st| {
            let mut arena = ExprArena::new();
            let id = arena.lower_expr(&expr);
            st.filter = Some((Arc::new(arena), id));
        };
        /// Attaches an arena-indexed residual vectorized filter evaluated in-place on every scan batch.
        fn with_filter_arena(arena: Arc<ExprArena>, expr: ExprId) => |st| st.filter = Some((arena, expr));
        /// Attaches an optional residual filter expression (`None` leaves the stage unfiltered).
        fn with_optional_filter(expr: Option<Expr>) => |st| {
            st.filter = expr.map(|e| {
                let mut arena = ExprArena::new();
                let id = arena.lower_expr(&e);
                (Arc::new(arena), id)
            });
        };
        /// Attaches a vectorized projection list evaluated after any filter.
        fn with_project(exprs: Vec<Expr>) => |st| {
            let mut arena = ExprArena::new();
            let ids = exprs.iter().map(|e| arena.lower_expr(e)).collect();
            st.project = Some((Arc::new(arena), ids));
        };
        /// Attaches an arena-indexed vectorized projection list evaluated after any filter.
        fn with_project_arena(arena: Arc<ExprArena>, exprs: Vec<ExprId>) => |st| st.project = Some((arena, exprs));
        /// Appends a worker-local [`PushOperator`] factory run inside each parallel worker.
        fn with_operator_factory(factory: OpFactory) => |st| st.op_factories.push(factory);
        /// Sets the terminal [`Sink`] operator for this stage.
        fn with_sink(sink: Sink) => |st| st.sink = sink.into_pipeline_sink();
        /// Sets an open [`PipelineSink`] implementation directly on this stage.
        fn with_pipeline_sink(sink: Arc<dyn PipelineSink>) => |st| st.sink = sink;
        /// Attaches a [`StageBarrierHook`] invoked once this stage completes materialization.
        fn with_barrier_hook(hook: StageBarrierHook) => |st| st.barrier_hook = Some(hook);
        /// Publishes a runtime [`ColumnPredicate`] built from this stage's output into `slot`.
        fn with_dynamic_filter_publisher(slot: Arc<DynamicFilterSlot>, builder: DynamicFilterBuilder) => |st| {
            st.dyn_filter_pub = Some((slot, builder));
        };
    );
}

#[derive(Clone)]
enum StageInputSpec {
    External(usize),
    UpstreamBatches(Vec<StageId>),
}

#[derive(Clone)]
struct DagNode {
    id: StageId,
    stage: PipelineStage,
    deps: Vec<StageId>,
    input: StageInputSpec,
}

/// Topological multi-input DAG execution graph driving parallel stages over external
/// [`DynMorselSource`]s and inter-stage [`ArtifactStore`] / [`BatchSpool`] barriers.
pub struct PipelineGraph {
    config: EngineConfig,
    nodes: Vec<DagNode>,
    output_stage: Option<StageId>,
}

impl Default for PipelineGraph {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineGraph {
    /// Creates a single-stage [`PipelineGraph`] with default [`EngineConfig`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(EngineConfig::default())
    }
    /// Creates a single-stage [`PipelineGraph`] with `config`.
    #[inline]
    #[must_use]
    pub fn with_config(config: EngineConfig) -> Self {
        let mut g = Self::empty(config);
        let root = g.add_source_stage(0, Vec::new(), PipelineStage::new());
        g.output_stage = Some(root);
        g
    }
    /// Creates an empty multi-input DAG [`PipelineGraph`] with `config`.
    #[inline]
    #[must_use]
    pub const fn empty(config: EngineConfig) -> Self {
        Self {
            config,
            nodes: Vec::new(),
            output_stage: None,
        }
    }
    /// Attaches a [`BudgetPool`] enforcing memory limits across all stages and operators.
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<BudgetPool>) -> Self {
        self.config.budget_pool = Some(budget);
        self
    }

    stage_setters!(self, self.nodes.last_mut().map(|n| &mut n.stage);
        /// Sets the [`EvalDialect`] on the current (last) stage.
        fn with_dialect(dialect: EvalDialect) => |st| st.dialect = dialect;
        /// Attaches a residual vectorized filter expression to the current (last) stage.
        fn with_filter(expr: Expr) => |st| {
            let mut arena = ExprArena::new();
            let id = arena.lower_expr(&expr);
            st.filter = Some((Arc::new(arena), id));
        };
        /// Attaches an arena-indexed residual filter to the current (last) stage.
        fn with_filter_arena(arena: Arc<ExprArena>, expr: ExprId) => |st| st.filter = Some((arena, expr));
        /// Attaches an optional residual filter expression to the current (last) stage.
        fn with_optional_filter(expr: Option<Expr>) => |st| {
            st.filter = expr.map(|e| {
                let mut arena = ExprArena::new();
                let id = arena.lower_expr(&e);
                (Arc::new(arena), id)
            });
        };
        /// Attaches a vectorized projection list to the current (last) stage.
        fn with_project(exprs: Vec<Expr>) => |st| {
            let mut arena = ExprArena::new();
            let ids = exprs.iter().map(|e| arena.lower_expr(e)).collect();
            st.project = Some((Arc::new(arena), ids));
        };
        /// Attaches an arena-indexed vectorized projection list to the current (last) stage.
        fn with_project_arena(arena: Arc<ExprArena>, exprs: Vec<ExprId>) => |st| st.project = Some((arena, exprs));
        /// Sets the terminal [`Sink`] operator on the current (last) stage.
        fn with_sink(sink: Sink) => |st| st.sink = sink.into_pipeline_sink();
        /// Sets an open [`PipelineSink`] implementation directly on the current (last) stage.
        fn with_pipeline_sink(sink: Arc<dyn PipelineSink>) => |st| st.sink = sink;
        /// Appends a parallel worker-local [`PushOperator`] factory to the current (last) stage.
        fn with_operator_factory(factory: OpFactory) => |st| st.op_factories.push(factory);
        /// Attaches a [`StageBarrierHook`] to the current (last) stage.
        fn with_barrier_hook(hook: StageBarrierHook) => |st| st.barrier_hook = Some(hook);
        /// Publishes a runtime [`ColumnPredicate`] built from the current stage's output into `slot`.
        fn with_dynamic_filter_publisher(slot: Arc<DynamicFilterSlot>, builder: DynamicFilterBuilder) => |st| {
            st.dyn_filter_pub = Some((slot, builder));
        };
    );

    /// Appends a linear downstream [`PipelineStage`] consuming the previous stage's [`BatchSpool`].
    #[inline]
    #[must_use]
    pub fn then_stage(mut self, stage: PipelineStage) -> Self {
        let deps = self.nodes.last().map_or_else(Vec::new, |n| vec![n.id]);
        let id = self.add_stage(deps, stage);
        self.output_stage = Some(id);
        self
    }

    /// Adds a DAG stage reading external source `source_idx` after all `deps` complete.
    pub fn add_source_stage(
        &mut self,
        source_idx: usize,
        deps: Vec<StageId>,
        stage: PipelineStage,
    ) -> StageId {
        let id = StageId(self.nodes.len() as u32);
        self.nodes.push(DagNode {
            id,
            stage,
            deps,
            input: StageInputSpec::External(source_idx),
        });
        self.output_stage = Some(id);
        id
    }

    /// Adds a DAG stage consuming the unioned [`BatchSpool`] outputs of `deps`.
    pub fn add_stage(&mut self, deps: Vec<StageId>, stage: PipelineStage) -> StageId {
        let id = StageId(self.nodes.len() as u32);
        self.nodes.push(DagNode {
            id,
            stage,
            deps: deps.clone(),
            input: StageInputSpec::UpstreamBatches(deps),
        });
        self.output_stage = Some(id);
        id
    }

    /// Explicitly designates which stage's batches stream into the final [`BatchSink`].
    #[inline]
    #[must_use]
    pub const fn with_output_stage(mut self, id: StageId) -> Self {
        self.output_stage = Some(id);
        self
    }

    /// Splits a filter expression into pushable [`ScanPredicate`]s and any residual [`Expr`].
    #[inline]
    #[must_use]
    pub fn split_filter(expr: &Expr) -> (Vec<ScanPredicate>, Option<Expr>) {
        extract_scan_predicates(expr)
    }

    /// Schema- and dialect-aware variant of [`Self::split_filter`].
    #[inline]
    #[must_use]
    pub fn split_filter_for(
        expr: &Expr,
        schema: &[LogicalType],
        dialect: EvalDialect,
    ) -> (Vec<ScanPredicate>, Option<Expr>) {
        extract_scan_predicates_for(expr, schema, dialect)
    }

    /// Executes a single-source pipeline in parallel, collecting output batches into memory.
    pub fn execute<'src, S: MorselSource<'src>>(
        &self,
        source: &S,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<(Vec<OwnedBatch>, QueryProfile), EngineError> {
        let mut collect = CollectBatchSink::new();
        let profile = self.execute_into_sink(source, exec, cancel, clock, &mut collect)?;
        Ok((collect.into_batches(), profile))
    }

    /// Executes a single-source pipeline in parallel, streaming final batches into `out_sink`.
    pub fn execute_into_sink<'src, S: MorselSource<'src>>(
        &self,
        source: &S,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        out_sink: &mut dyn BatchSink,
    ) -> Result<QueryProfile, EngineError> {
        let src_ref: &dyn DynMorselSource<'src> = source;
        Ok(self
            .execute_dag_into_sink(&[src_ref], exec, cancel, clock, out_sink)?
            .1)
    }

    /// Executes a multi-input DAG over `sources`, returning final batches, retained
    /// [`ArtifactStore`], and per-stage [`QueryProfile`].
    pub fn execute_dag<'src>(
        &self,
        sources: &[&dyn DynMorselSource<'src>],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<(Vec<OwnedBatch>, ArtifactStore, QueryProfile), EngineError> {
        let mut collect = CollectBatchSink::new();
        let (artifacts, profile) =
            self.execute_dag_into_sink(sources, exec, cancel, clock, &mut collect)?;
        Ok((collect.into_batches(), artifacts, profile))
    }

    /// Executes a multi-input DAG in topological order over `sources`, streaming the output
    /// stage into `out_sink` and returning any custom [`StageArtifact`]s retained in [`ArtifactStore`].
    pub fn execute_dag_into_sink<'src>(
        &self,
        sources: &[&dyn DynMorselSource<'src>],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        out_sink: &mut dyn BatchSink,
    ) -> Result<(ArtifactStore, QueryProfile), EngineError> {
        let t_start = clock.now_ns();
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if self.nodes.is_empty() {
            out_sink.finish()?;
            return Ok((
                ArtifactStore::new(),
                QueryProfile {
                    ops: Vec::new(),
                    total_ns: clock.now_ns().saturating_sub(t_start),
                },
            ));
        }

        let order = self.topo_order()?;
        let n = self.nodes.len();
        let out_id = match self.output_stage {
            Some(id) if (id.0 as usize) < n => id,
            Some(_) => return Err(EngineError::InvalidPlan("output_stage out of bounds")),
            None => self.nodes[n - 1].id,
        };
        let mut remaining_consumers = vec![0usize; n];
        for node in &self.nodes {
            for &dep in &node.deps {
                remaining_consumers[dep.0 as usize] += 1;
            }
        }
        let budget = self.config.budget_pool.clone().unwrap_or_else(|| {
            Arc::new(BudgetPool::new(
                self.config.memory_limit,
                self.config.spill_io.clone(),
            ))
        });

        let (mut artifacts, mut all_ops) = (ArtifactStore::new(), Vec::new());
        for sid in order {
            let node = &self.nodes[sid.0 as usize];
            let is_output = sid == out_id;
            let has_consumers = remaining_consumers[sid.0 as usize] > 0;
            let has_hooks =
                node.stage.barrier_hook.is_some() || node.stage.dyn_filter_pub.is_some();
            let direct = is_output && !has_consumers && !has_hooks;

            let spool_spilled = AtomicU64::new(0);
            let mut spool_sink = SpoolBatchSink(
                BatchSpool::new(Vec::new(), budget.register_default_reservation()),
                &spool_spilled,
            );
            let target: &mut dyn BatchSink = if direct { out_sink } else { &mut spool_sink };
            let multi_spool;
            let src_ref: &dyn DynMorselSource<'_> = match &node.input {
                StageInputSpec::External(src_idx) => *sources.get(*src_idx).ok_or(
                    EngineError::InvalidPlan("external source index out of bounds"),
                )?,
                StageInputSpec::UpstreamBatches(up_ids) => {
                    let spools = up_ids
                        .iter()
                        .map(|&uid| {
                            artifacts.batches(uid).ok_or(EngineError::InvalidPlan(
                                "upstream stage did not produce a BatchSpool",
                            ))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    multi_spool = MultiSpoolSource::new(
                        spools,
                        Arc::clone(&budget) as Arc<dyn BudgetAccount>,
                    );
                    &multi_spool
                }
            };
            let (custom_artifact, mut prof) = execute_stage_into_sink(
                &node.stage,
                src_ref,
                self.config.hash_seed,
                &budget,
                &artifacts,
                exec,
                cancel,
                clock,
                target,
            )?;
            let sp = spool_spilled.load(Ordering::Relaxed);
            if sp > 0
                && let Some(last_op) = prof.ops.last_mut()
            {
                last_op.spilled_bytes = last_op.spilled_bytes.saturating_add(sp);
            }
            all_ops.extend(prof.ops);

            for &dep in &node.deps {
                let d_idx = dep.0 as usize;
                remaining_consumers[d_idx] = remaining_consumers[d_idx].saturating_sub(1);
                if remaining_consumers[d_idx] == 0 && artifacts.batches(dep).is_some() {
                    let _ = artifacts.take(dep);
                }
            }
            let has_custom = custom_artifact.is_some();
            if let Some(custom) = custom_artifact {
                artifacts.insert(sid, custom);
            }
            if direct {
                continue;
            }
            if has_hooks {
                let mat = spool_sink.0.materialize_batches()?;
                if let Some(hook) = &node.stage.barrier_hook {
                    hook(&mat)?;
                }
                if let Some((slot, builder)) = &node.stage.dyn_filter_pub
                    && let Some(pred) = builder(&mat)?
                {
                    slot.publish(Arc::new(pred));
                }
            }
            if is_output {
                if has_consumers && !has_custom {
                    push_all_batches(out_sink, spool_sink.0.materialize_batches()?)?;
                    artifacts.insert(sid, StageArtifact::Batches(spool_sink.0));
                } else {
                    spool_sink.0.drain_into_sink(out_sink)?;
                }
                out_sink.finish()?;
            } else if has_consumers && !has_custom {
                artifacts.insert(sid, StageArtifact::Batches(spool_sink.0));
            }
        }
        Ok((
            artifacts,
            QueryProfile {
                ops: all_ops,
                total_ns: clock.now_ns().saturating_sub(t_start),
            },
        ))
    }

    fn topo_order(&self) -> Result<Vec<StageId>, EngineError> {
        let n = self.nodes.len();
        let (mut indegree, mut adj) = (vec![0usize; n], vec![Vec::new(); n]);
        for node in &self.nodes {
            let u = node.id.0 as usize;
            for &dep in &node.deps {
                let d = dep.0 as usize;
                if d >= n || d == u {
                    return Err(EngineError::InvalidPlan(
                        "invalid or self-referential stage dependency",
                    ));
                }
                adj[d].push(u);
                indegree[u] += 1;
            }
        }
        let mut ready: VecDeque<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(u) = ready.pop_front() {
            order.push(StageId(u as u32));
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    ready.push_back(v);
                }
            }
        }
        if order.len() != n {
            return Err(EngineError::InvalidPlan("pipeline graph contains a cycle"));
        }
        Ok(order)
    }
}

#[inline]
fn push_all_batches(
    sink: &mut dyn BatchSink,
    batches: impl IntoIterator<Item = OwnedBatch>,
) -> Result<(), EngineError> {
    for b in batches {
        sink.push_batch(b)?;
    }
    Ok(())
}

fn scan_dyn_morsels<'src>(
    source: &dyn DynMorselSource<'src>,
    cutoff: Option<&AtomicU64>,
    scan_prof: &mut OperatorProfile,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    mut on_batch: impl FnMut(&mut VectorBatch<'src>) -> Result<bool, EngineError>,
) -> Result<bool, EngineError> {
    let mut cursor = source.new_cursor();
    let mut batch = VectorBatch::new_with_schema(source.schema(), BATCH_SIZE);
    loop {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let t0 = clock.now_ns();
        let has = cursor.next_batch(&mut batch, cancel)?;
        scan_prof.time_ns += clock.now_ns().saturating_sub(t0);
        if !has {
            return Ok(false);
        }
        if cutoff.is_some_and(|c| batch.batch_seq > c.load(Ordering::Acquire)) {
            return Ok(true);
        }
        scan_prof.rows_out += batch.len() as u64;
        scan_prof.batches += 1;
        if on_batch(&mut batch)? {
            return Ok(true);
        }
    }
}

fn drive_from(
    ops: &mut [Box<dyn PushOperator>],
    profiles: &mut [OperatorProfile],
    idx: usize,
    initial: OwnedBatch,
    bridge: &mut WorkerSinkBridge<'_>,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
) -> Result<bool, EngineError> {
    if idx >= ops.len() {
        return bridge.push_owned(initial);
    }
    profiles[idx].rows_in += initial.len() as u64;
    profiles[idx].batches += 1;
    let mut input = Some(initial);
    loop {
        let mut out = None;
        let t0 = clock.now_ns();
        let status = ops[idx].execute_with_cancel(input.take(), &mut out, cancel)?;
        profiles[idx].time_ns += clock.now_ns().saturating_sub(t0);
        if let Some(produced) = out {
            profiles[idx].rows_out += produced.len() as u64;
            if drive_from(ops, profiles, idx + 1, produced, bridge, cancel, clock)? {
                return Ok(true);
            }
        }
        match status {
            OpStatus::NeedMoreInput => return Ok(false),
            OpStatus::Finished => return Ok(true),
            OpStatus::HaveMoreOutput => continue,
        }
    }
}

fn finish_chain(
    ops: &mut [Box<dyn PushOperator>],
    profiles: &mut [OperatorProfile],
    bridge: &mut WorkerSinkBridge<'_>,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
) -> Result<bool, EngineError> {
    for idx in 0..ops.len() {
        loop {
            let mut out = None;
            let ts0 = clock.now_ns();
            let status = ops[idx].finish(&mut out)?;
            profiles[idx].time_ns += clock.now_ns().saturating_sub(ts0);
            if let Some(produced) = out {
                profiles[idx].rows_out += produced.len() as u64;
                profiles[idx].batches += 1;
                if drive_from(ops, profiles, idx + 1, produced, bridge, cancel, clock)? {
                    return Ok(true);
                }
            }
            if status != OpStatus::HaveMoreOutput {
                break;
            }
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn drive_ops_on_borrowed(
    ops: &mut [Box<dyn PushOperator>],
    profiles: &mut [OperatorProfile],
    batch: &mut VectorBatch<'_>,
    schema: &[LogicalType],
    budget_acct: Option<&Arc<dyn BudgetAccount>>,
    bridge: &mut WorkerSinkBridge<'_>,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
) -> Result<bool, EngineError> {
    let mut start_idx = 0;
    while start_idx < ops.len() {
        let rows_in = batch.len() as u64;
        let t0 = clock.now_ns();
        let Some(res) = ops[start_idx].try_filter_in_place(batch) else {
            break;
        };
        res?;
        profiles[start_idx].rows_in += rows_in;
        profiles[start_idx].rows_out += batch.len() as u64;
        profiles[start_idx].batches += 1;
        profiles[start_idx].time_ns += clock.now_ns().saturating_sub(t0);
        if batch.is_empty() {
            return Ok(false);
        }
        start_idx += 1;
    }
    if start_idx < ops.len() {
        let rows_in = batch.len() as u64;
        let mut out = None;
        let t0 = clock.now_ns();
        if let Some(res) = ops[start_idx].try_execute_borrowed(batch, &mut out, cancel) {
            profiles[start_idx].rows_in += rows_in;
            profiles[start_idx].batches += 1;
            profiles[start_idx].time_ns += clock.now_ns().saturating_sub(t0);
            let mut status = res?;
            loop {
                if let Some(produced) = out.take() {
                    profiles[start_idx].rows_out += produced.len() as u64;
                    if drive_from(
                        ops,
                        profiles,
                        start_idx + 1,
                        produced,
                        bridge,
                        cancel,
                        clock,
                    )? {
                        return Ok(true);
                    }
                }
                match status {
                    OpStatus::NeedMoreInput => return Ok(false),
                    OpStatus::Finished => return Ok(true),
                    OpStatus::HaveMoreOutput => {
                        let t1 = clock.now_ns();
                        status = ops[start_idx].execute_with_cancel(None, &mut out, cancel)?;
                        profiles[start_idx].time_ns += clock.now_ns().saturating_sub(t1);
                    }
                }
            }
        }
    }
    let taken = core::mem::replace(batch, VectorBatch::new_with_schema(schema, BATCH_SIZE));
    drive_from(
        ops,
        profiles,
        start_idx,
        take_to_owned_batch(taken, budget_acct)?,
        bridge,
        cancel,
        clock,
    )
}

#[inline]
pub(crate) fn take_to_owned_batch(
    mut batch: VectorBatch<'_>,
    budget_acct: Option<&Arc<dyn BudgetAccount>>,
) -> Result<OwnedBatch, EngineError> {
    if batch.sel.is_some() {
        batch.compact();
    }
    batch.compact_dead_buffers_with_budget(budget_acct);
    batch
        .into_owned_with_budget(budget_acct)
        .ok_or(EngineError::OutOfMemory)
}

struct StageExec<'a> {
    stage: &'a PipelineStage,
    sink_ctx: SinkContext<'a>,
    resolved_schema: SyncLock<Option<Vec<LogicalType>>>,
    cancel: &'a dyn CancelToken,
    clock: &'a dyn Clock,
}

#[allow(clippy::too_many_arguments)]
fn execute_stage_into_sink<'src>(
    stage: &PipelineStage,
    source: &dyn DynMorselSource<'src>,
    hash_seed: u64,
    budget: &Arc<BudgetPool>,
    artifacts: &ArtifactStore,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    out_sink: &mut dyn BatchSink,
) -> Result<(Option<StageArtifact>, QueryProfile), EngineError> {
    let t_start = clock.now_ns();
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let scan_schema = source.schema();
    let post_proj_schema: Vec<LogicalType> = match &stage.project {
        Some((arena, exprs)) => project_schema_arena(scan_schema, arena, exprs)?,
        None => scan_schema.to_vec(),
    };
    if stage.op_factories.is_empty() {
        stage.sink.validate_schema(&post_proj_schema)?;
    }
    stage.sink.prepare_stage();
    let requested = source
        .suggested_parallelism()
        .min(exec.parallelism())
        .max(1);
    let workers = budget.recommended_workers_with_floor(requested, stage.sink.worker_mem_floor());
    let budget_acct: Arc<dyn BudgetAccount> = Arc::clone(budget) as Arc<dyn BudgetAccount>;
    let (spilled, stage_cancel) = (AtomicU64::new(0), StageCancel::new());
    let exec_ctx = StageExec {
        stage,
        sink_ctx: SinkContext {
            cmp_mode: stage.dialect.cmp_mode(),
            hash_seed,
            workers,
            budget,
            budget_acct: &budget_acct,
            spilled_bytes: &spilled,
            stage_cancel: &stage_cancel,
            artifacts,
        },
        resolved_schema: SyncLock::new(None),
        cancel,
        clock,
    };

    let collected: SyncLock<Vec<(usize, WorkerResult)>> =
        SyncLock::new(Vec::with_capacity(workers));
    let first_err: SyncLock<Option<EngineError>> = SyncLock::new(None);
    let run_one =
        |wid: usize| match run_stage_worker(&exec_ctx, source, scan_schema, &post_proj_schema) {
            Ok(res) => collected.with(|all| all.push((wid, res))),
            Err(EngineError::Cancelled)
                if stage_cancel.is_cancelled() && !cancel.is_cancelled() => {}
            Err(e) => {
                stage_cancel.cancel();
                first_err.with(|slot| {
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                });
            }
        };
    if workers <= 1 {
        run_one(0);
    } else {
        exec.run_parallel(workers, &|wid, _| run_one(wid));
    }
    if let Some(err) = first_err.into_inner() {
        return Err(err);
    }
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    let mut results = collected.into_inner();
    results.sort_unstable_by_key(|(wid, _)| *wid);
    let mut profs = [
        OperatorProfile::new("Scan"),
        OperatorProfile::new("Filter"),
        OperatorProfile::new("Project"),
        OperatorProfile::new(stage.sink.name()),
    ];
    let (mut op_profs, mut sink_accs) = (
        Vec::<OperatorProfile>::new(),
        Vec::with_capacity(results.len()),
    );
    for (_, wr) in results {
        for (dst, src) in profs.iter_mut().zip(&wr.stage_profs) {
            add_prof(dst, src);
        }
        if op_profs.is_empty() {
            op_profs = wr.op_profiles;
        } else {
            for (dst, src) in op_profs.iter_mut().zip(&wr.op_profiles) {
                add_prof(dst, src);
            }
        }
        if let Some(acc) = wr.sink {
            sink_accs.push(acc);
        }
    }

    let final_schema = exec_ctx
        .resolved_schema
        .with(|slot| slot.take())
        .unwrap_or(post_proj_schema);
    let tf_start = clock.now_ns();
    let mut counting = CountingSink {
        inner: out_sink,
        rows_out: 0,
    };
    let custom_artifact = stage.sink.finalize(
        sink_accs,
        &final_schema,
        &exec_ctx.sink_ctx,
        exec,
        cancel,
        &mut counting,
    )?;
    counting.finish()?;
    profs[3].time_ns += clock.now_ns().saturating_sub(tf_start);
    profs[3].rows_out = counting.rows_out;
    profs[3].peak_mem_bytes = budget.peak();
    profs[3].spilled_bytes = spilled.load(Ordering::Relaxed);

    let [p_scan, p_flt, p_proj, p_sink] = profs;
    let mut ops = Vec::with_capacity(4 + op_profs.len());
    ops.push(p_scan);
    if stage.filter.is_some() {
        ops.push(p_flt);
    }
    if stage.project.is_some() {
        ops.push(p_proj);
    }
    ops.extend(op_profs);
    ops.push(p_sink);
    Ok((
        custom_artifact,
        QueryProfile {
            ops,
            total_ns: clock.now_ns().saturating_sub(t_start),
        },
    ))
}

fn run_stage_worker<'src>(
    ctx: &StageExec<'_>,
    source: &dyn DynMorselSource<'src>,
    scan_schema: &[LogicalType],
    post_proj_schema: &[LogicalType],
) -> Result<WorkerResult, EngineError> {
    let stage = ctx.stage;
    let (mut scan_prof, mut flt_prof, mut proj_prof) = (
        OperatorProfile::new("Scan"),
        OperatorProfile::new("Filter"),
        OperatorProfile::new("Project"),
    );
    let mut sel_scratch = Vec::with_capacity(BATCH_SIZE);
    let has_factories = !stage.op_factories.is_empty();
    let mut worker_ops: Vec<Box<dyn PushOperator>> =
        stage.op_factories.iter().map(|f| f()).collect();
    let mut worker_op_profs: Vec<OperatorProfile> = worker_ops
        .iter()
        .map(|op| OperatorProfile::new(op.name()))
        .collect();
    let cutoff = stage.sink.cutoff_seq();
    let combined_cancel = CombinedCancel {
        outer: ctx.cancel,
        stage: ctx.sink_ctx.stage_cancel,
    };
    let mut bridge = WorkerSinkBridge {
        ctx,
        acc: (!has_factories)
            .then(|| stage.sink.new_worker(post_proj_schema, &ctx.sink_ctx))
            .transpose()?,
        sink_prof: OperatorProfile::new(stage.sink.name()),
    };

    let scan_res = scan_dyn_morsels(
        source,
        cutoff.as_deref(),
        &mut scan_prof,
        &combined_cancel,
        ctx.clock,
        |batch| {
            if let Some((filter_arena, filter_id)) = &stage.filter {
                let tf0 = ctx.clock.now_ns();
                flt_prof.rows_in += batch.len() as u64;
                flt_prof.batches += 1;
                apply_filter_arena(
                    batch,
                    filter_arena,
                    *filter_id,
                    stage.dialect,
                    &mut sel_scratch,
                )?;
                flt_prof.time_ns += ctx.clock.now_ns().saturating_sub(tf0);
                flt_prof.rows_out += batch.len() as u64;
                if batch.is_empty() {
                    return Ok(false);
                }
            }
            let projected_opt = if let Some((proj_arena, proj_ids)) = &stage.project {
                let tp0 = ctx.clock.now_ns();
                proj_prof.rows_in += batch.len() as u64;
                proj_prof.batches += 1;
                let projected = apply_project_arena(batch, proj_arena, proj_ids, stage.dialect)?;
                proj_prof.time_ns += ctx.clock.now_ns().saturating_sub(tp0);
                proj_prof.rows_out += projected.len() as u64;
                Some(projected)
            } else {
                None
            };
            if !has_factories {
                bridge.consume_borrowed(projected_opt.as_ref().unwrap_or(batch))
            } else if let Some(projected) = projected_opt {
                let owned = take_to_owned_batch(projected, Some(ctx.sink_ctx.budget_acct))?;
                drive_from(
                    &mut worker_ops,
                    &mut worker_op_profs,
                    0,
                    owned,
                    &mut bridge,
                    &combined_cancel,
                    ctx.clock,
                )
            } else {
                drive_ops_on_borrowed(
                    &mut worker_ops,
                    &mut worker_op_profs,
                    batch,
                    scan_schema,
                    Some(ctx.sink_ctx.budget_acct),
                    &mut bridge,
                    &combined_cancel,
                    ctx.clock,
                )
            }
        },
    );
    let stopped = match scan_res {
        Ok(s) => s,
        Err(EngineError::Cancelled)
            if ctx.sink_ctx.stage_cancel.is_cancelled() && !ctx.cancel.is_cancelled() =>
        {
            true
        }
        Err(e) => return Err(e),
    };
    if has_factories && !stopped {
        let _ = finish_chain(
            &mut worker_ops,
            &mut worker_op_profs,
            &mut bridge,
            &combined_cancel,
            ctx.clock,
        )?;
    }
    Ok(WorkerResult {
        sink: bridge.acc,
        stage_profs: [scan_prof, flt_prof, proj_prof, bridge.sink_prof],
        op_profiles: worker_op_profs,
    })
}

#[inline]
fn add_prof(dst: &mut OperatorProfile, src: &OperatorProfile) {
    dst.rows_in += src.rows_in;
    dst.rows_out += src.rows_out;
    dst.batches += src.batches;
    dst.time_ns += src.time_ns;
}

struct WorkerSinkBridge<'a> {
    ctx: &'a StageExec<'a>,
    acc: Option<Box<dyn WorkerSink>>,
    sink_prof: OperatorProfile,
}

impl WorkerSinkBridge<'_> {
    #[inline]
    fn record(
        &mut self,
        rows: usize,
        f: impl FnOnce(&mut dyn WorkerSink, &SinkContext<'_>) -> Result<bool, EngineError>,
    ) -> Result<bool, EngineError> {
        let ts0 = self.ctx.clock.now_ns();
        self.sink_prof.rows_in += rows as u64;
        self.sink_prof.batches += 1;
        let res = f(
            self.acc.as_deref_mut().expect("worker sink"),
            &self.ctx.sink_ctx,
        );
        self.sink_prof.time_ns += self.ctx.clock.now_ns().saturating_sub(ts0);
        res
    }

    #[inline]
    fn consume_borrowed(&mut self, batch: &VectorBatch<'_>) -> Result<bool, EngineError> {
        self.record(batch.len(), |acc, ctx| acc.consume_borrowed(batch, ctx))
    }

    fn push_owned(&mut self, batch: OwnedBatch) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        if self.acc.is_none() {
            let schema: Vec<LogicalType> = batch
                .columns
                .iter()
                .map(|c| c.logical_type.clone())
                .collect();
            self.ctx.stage.sink.validate_schema(&schema)?;
            self.ctx.resolved_schema.with(|slot| {
                slot.get_or_insert_with(|| schema.clone());
            });
            self.acc = Some(
                self.ctx
                    .stage
                    .sink
                    .new_worker(&schema, &self.ctx.sink_ctx)?,
            );
        }
        let n = batch.len();
        self.record(n, |acc, ctx| acc.consume_owned(batch, ctx))
    }
}

struct WorkerResult {
    sink: Option<Box<dyn WorkerSink>>,
    stage_profs: [OperatorProfile; 4],
    op_profiles: Vec<OperatorProfile>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::source::BatchSliceSource;
    use crate::host::{InlineExecutor, NeverCancel, NoopClock};
    use crate::ir::{AggOp, BinaryOp, Instr, Op};
    use crate::model::columnar::{ColumnData, PredicateOp, ScalarValue, StringView};
    use alloc::vec;

    #[test]
    fn pipeline_filter_project_hash_agg_and_profile() {
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], 10);
        if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
            v.extend_from_slice(&[1, 1, 2, 2, 3, 3, 4, 4]);
        }
        if let ColumnData::FlatF64(v) = &mut b.columns[1].data {
            v.extend_from_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
        }
        b.raw_len = 8;

        let batches = [b];
        let src = BatchSliceSource::from_batches(&batches);
        let filter = Expr::binary(BinaryOp::Ge, Expr::col(0), Expr::lit(ScalarValue::Int64(2)));
        let project = vec![
            Expr::col(0),
            Expr::binary(
                BinaryOp::Mul,
                Expr::col(1),
                Expr::lit(ScalarValue::Float64(2.0)),
            ),
        ];
        let agg = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };

        let pipe = PipelineGraph::new()
            .with_filter(filter)
            .with_project(project)
            .with_sink(Sink::HashAggregate(agg));

        let (out, profile) = pipe
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(profile.ops.len(), 4);
        assert_eq!(profile.ops[0].rows_out, 8);
        assert_eq!(profile.ops[1].rows_out, 6);
        assert_eq!(profile.ops[2].rows_out, 6);
        assert_eq!(profile.ops[3].rows_out, 3);
        assert!(profile.format_explain_analyze().contains("HashAggregate"));

        let mut rows: Vec<_> = out
            .iter()
            .flat_map(|batch| {
                (0..batch.len()).map(|r| {
                    (
                        batch.columns[0].slice_row_scalar(r),
                        batch.columns[1].slice_row_scalar(r),
                        batch.columns[2].slice_row_scalar(r),
                    )
                })
            })
            .collect();
        rows.sort_by_key(|r| match r.0 {
            ScalarValue::Int64(k) => k,
            _ => 0,
        });
        assert_eq!(
            rows,
            vec![
                (
                    ScalarValue::Int64(2),
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(140.0)
                ),
                (
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(220.0)
                ),
                (
                    ScalarValue::Int64(4),
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(300.0)
                ),
            ]
        );
    }

    #[test]
    fn pipeline_graph_composes_filter_coalesce_vm_expansion_and_limit_sink() {
        let mut batches = Vec::new();
        for b_idx in 0..4i64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Utf8], 2);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend_from_slice(&[b_idx * 2, b_idx * 2 + 1]);
            }
            if let ColumnData::StringView { views: v, .. } = &mut b.columns[1].data {
                v.push(StringView::new_inline(b"a"));
                v.push(StringView::new_inline(b"b"));
            }
            b.raw_len = 2;
            b.batch_seq = b_idx as u64;
            batches.push(b);
        }

        let program = Arc::new(JqProgram::new(
            vec![
                Instr::new(Op::Comma, 3),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
            ],
            Vec::new(),
            Vec::new(),
            EvalDialect::Jq2vl,
        ));

        let cutoff = Arc::new(AtomicU64::new(u64::MAX));
        let filter = Expr::binary(BinaryOp::Ge, Expr::col(0), Expr::lit(ScalarValue::Int64(2)));
        let prog_c = Arc::clone(&program);
        let graph = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || {
                Box::new(FilterOp::new(filter.clone(), EvalDialect::Sql3vl))
            }))
            .with_operator_factory(Arc::new(|| {
                Box::new(CoalesceOp::new(4, NumericDriftMode::Sql3vl))
            }))
            .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&prog_c, 0))))
            .with_pipeline_sink(Arc::new(LimitSink::with_cutoff_seq(5, Arc::clone(&cutoff))));

        let src = BatchSliceSource::from_batches(&batches);
        let (out, prof) = graph
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_ne!(cutoff.load(Ordering::Acquire), u64::MAX);
        assert_eq!(prof.ops.len(), 5);

        let emitted_vals: Vec<_> = out
            .iter()
            .flat_map(|b| (0..b.len()).map(|r| b.columns[2].slice_row_scalar(r)))
            .collect();
        assert_eq!(
            emitted_vals,
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Int64(2),
                ScalarValue::Int64(3),
                ScalarValue::Int64(3),
                ScalarValue::Int64(4),
            ]
        );
    }

    #[test]
    fn pipeline_graph_multi_stage_barrier_runs_upstream_before_downstream() {
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], 8);
        if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
            v.extend_from_slice(&[1, 1, 2, 2, 3, 3, 4, 4]);
        }
        if let ColumnData::FlatF64(v) = &mut b.columns[1].data {
            v.extend_from_slice(&[5.0, 15.0, 25.0, 35.0, 10.0, 20.0, 50.0, 50.0]);
        }
        b.raw_len = 8;

        let barrier_rows = Arc::new(AtomicUsize::new(0));
        let barrier_rows_hook = Arc::clone(&barrier_rows);
        let graph = PipelineGraph::new()
            .with_sink(Sink::HashAggregate(AggregateSpec {
                group_by: vec![0],
                aggs: vec![AggOp::Sum(1)],
                grouping_sets: Vec::new(),
            }))
            .with_barrier_hook(Arc::new(move |batches| {
                barrier_rows_hook.store(
                    batches.iter().map(VectorBatch::len).sum(),
                    Ordering::Release,
                );
                Ok(())
            }))
            .then_stage(
                PipelineStage::new()
                    .with_filter(Expr::binary(
                        BinaryOp::Ge,
                        Expr::col(1),
                        Expr::lit(ScalarValue::Float64(30.0)),
                    ))
                    .with_sink(Sink::TopK {
                        keys: vec![SortKey::desc(1)],
                        limit: 2,
                    }),
            );

        let batches = [b];
        let src = BatchSliceSource::from_batches(&batches);
        let (out, _) = graph
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(barrier_rows.load(Ordering::Acquire), 4);
        let rows: Vec<_> = out
            .iter()
            .flat_map(|ob| {
                (0..ob.len()).map(|r| {
                    (
                        ob.columns[0].slice_row_scalar(r),
                        ob.columns[1].slice_row_scalar(r),
                    )
                })
            })
            .collect();
        assert_eq!(
            rows,
            vec![
                (ScalarValue::Int64(4), ScalarValue::Float64(100.0)),
                (ScalarValue::Int64(2), ScalarValue::Float64(60.0)),
            ]
        );
    }

    #[test]
    fn unpartitioned_window_over_half_budget_transfers_reservation_without_underflow() {
        use crate::ir::{FrameBound, FrameKind, SortKey, WindowFrame, WindowOp};

        let n = 4096usize;
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], n);
        if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
            v.extend((0..n as i64).rev());
        }
        if let ColumnData::FlatF64(v) = &mut b.columns[1].data {
            v.extend((0..n).map(|i| i as f64));
        }
        b.raw_len = n;

        let input_bytes = estimate_batch_untracked_bytes(&b);
        let limit = (input_bytes * 5) / 2 + 16 * 1024;
        let pool = Arc::new(BudgetPool::new(limit, None));
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&pool)),
            ..EngineConfig::default()
        };
        let spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::RowNumber],
        );

        let batches = [b];
        let src = BatchSliceSource::from_batches(&batches);
        let (out, _) = PipelineGraph::with_config(cfg)
            .with_sink(Sink::Window(spec))
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(out.iter().map(VectorBatch::len).sum::<usize>(), n);
        assert_eq!(pool.used(), 0);
        assert!(pool.peak() <= limit);
    }

    #[test]
    fn vm_push_op_compacts_store_across_streaming_batches_and_honors_cutoff_seq() {
        let program = JqProgram::new(
            vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
            Vec::new(),
            Vec::new(),
            EvalDialect::Jq2vl,
        );
        let n_batches = if cfg!(miri) { 8usize } else { 50usize };
        let rows_per_batch = 16usize;
        let payload = "streaming_vm_payload_longer_than_inline_twelve_bytes_0123456789";

        let pool = Arc::new(BudgetPool::new(1 << 20, None));
        let mut vm_op = VmPushOp::new(&program, 0).with_budget(Arc::clone(&pool));
        let mut max_store_bytes = 0usize;
        for seq in 0..n_batches {
            let mut arena = Vec::new();
            let mut views = Vec::with_capacity(rows_per_batch);
            for _ in 0..rows_per_batch {
                let off = arena.len() as u32;
                arena.extend_from_slice(payload.as_bytes());
                views.push(StringView::new_outline(payload.as_bytes(), 0, off));
            }
            let batch = VectorBatch {
                columns: vec![crate::model::columnar::ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: crate::model::columnar::BufferBackingList::One(
                            crate::model::columnar::BufferBacking::from_vec(arena),
                        ),
                    },
                )],
                sel: None,
                raw_len: rows_per_batch,
                batch_seq: seq as u64,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            let mut out = None;
            assert_eq!(
                vm_op.execute(Some(batch), &mut out).unwrap(),
                OpStatus::HaveMoreOutput
            );
            assert_eq!(out.unwrap().len(), rows_per_batch);
            let mut done_out = None;
            assert_eq!(
                vm_op.execute(None, &mut done_out).unwrap(),
                OpStatus::NeedMoreInput
            );
            assert!(done_out.is_none());
            max_store_bytes = max_store_bytes.max(vm_op.vm().store.estimated_owned_bytes());
        }
        assert_eq!(max_store_bytes, 0);
        drop(vm_op);
        assert_eq!(pool.used(), 0);

        let mut batches = Vec::new();
        for seq in 0..10u64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 2);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend_from_slice(&[seq as i64 * 2, seq as i64 * 2 + 1]);
            }
            b.raw_len = 2;
            b.batch_seq = seq;
            batches.push(b);
        }
        let cutoff = Arc::new(AtomicU64::new(2));
        let graph = PipelineGraph::new()
            .with_pipeline_sink(Arc::new(LimitSink::with_cutoff_seq(100, cutoff)));
        let src = BatchSliceSource::from_batches(&batches);
        let (out, prof) = graph
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(out.iter().map(VectorBatch::len).sum::<usize>(), 6);
        assert_eq!(prof.ops[0].batches, 3);
    }

    #[test]
    fn dag_multi_input_union_custom_artifact_and_dynamic_filter_slot() {
        let make_i64 = |vals: &[i64]| {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], vals.len());
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend_from_slice(vals);
            }
            b.raw_len = vals.len();
            b
        };
        let b0 = [make_i64(&[10, 20])];
        let b1 = [make_i64(&[5, 15, 25])];
        let src0 = BatchSliceSource::from_batches(&b0);
        let src1 = BatchSliceSource::from_batches(&b1);

        let dyn_slot = Arc::new(DynamicFilterSlot::new());
        assert_eq!(dyn_slot.generation(), 0);
        let slot_for_pub = Arc::clone(&dyn_slot);

        let mut g = PipelineGraph::empty(EngineConfig::default());
        let s0 = g.add_source_stage(
            0,
            Vec::new(),
            PipelineStage::new().with_dynamic_filter_publisher(
                slot_for_pub,
                Arc::new(|batches| {
                    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
                    for b in batches {
                        for r in 0..b.len() {
                            if let ScalarValue::Int64(v) = b.columns[0].slice_row_scalar(r) {
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                    }
                    Ok(Some(ColumnPredicate::single(ScanPredicate {
                        col: 0,
                        op: PredicateOp::Between {
                            lo: ScalarValue::Int64(lo),
                            hi: ScalarValue::Int64(hi),
                            lo_inclusive: true,
                            hi_inclusive: true,
                        },
                    })))
                }),
            ),
        );
        let s1 = g.add_source_stage(
            1,
            vec![s0],
            PipelineStage::new().with_filter(Expr::binary(
                BinaryOp::Ge,
                Expr::col(0),
                Expr::lit(ScalarValue::Int64(15)),
            )),
        );
        let s2 = g.add_stage(
            vec![s0, s1],
            PipelineStage::new().with_sink(Sink::Sort(vec![SortKey::asc(0)])),
        );
        let g = g.with_output_stage(s2);

        let (out, _artifacts, _prof) = g
            .execute_dag(&[&src0, &src1], &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(dyn_slot.generation(), 1);
        assert!(dyn_slot.snapshot().is_some());
        let vals: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                    ScalarValue::Int64(v) => v,
                    _ => panic!("expected i64"),
                })
            })
            .collect();
        assert_eq!(vals, vec![10, 15, 20, 25]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_global_limit_sink_and_composite_batch_seq_vm_order() {
        let exec = crate::host::ThreadPoolExecutor::new(8);
        let mut batches = Vec::new();
        for seq in 0..64u64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 16);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                for i in 0..16i64 {
                    v.push((seq as i64) * 16 + i);
                }
            }
            b.raw_len = 16;
            b.batch_seq = seq;
            batches.push(b);
        }
        let src = BatchSliceSource::from_batches(&batches);
        let (out, _prof) = PipelineGraph::new()
            .with_sink(Sink::Limit(10))
            .execute(&src, &exec, &NeverCancel, &NoopClock)
            .unwrap();
        let total_rows: usize = out.iter().map(VectorBatch::len).sum();
        assert_eq!(total_rows, 10);

        // Parallel 1:N VM expansion preserves deterministic composite BatchSeq order.
        let mut vm_batches = Vec::new();
        for seq in 0..16u64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                for i in 0..4i64 {
                    v.push((seq as i64) * 4 + i);
                }
            }
            b.raw_len = 4;
            b.batch_seq = seq;
            vm_batches.push(b);
        }
        let prog = Arc::new(JqProgram::new(
            vec![
                Instr::new(Op::Comma, 3),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
            ],
            Vec::new(),
            Vec::new(),
            EvalDialect::Jq2vl,
        ));
        let p_clone = Arc::clone(&prog);
        let graph = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&p_clone, 0))))
            .with_sink(Sink::Collect);
        let (par_out, _) = graph
            .execute(
                &BatchSliceSource::from_batches(&vm_batches),
                &exec,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        let (seq_out, _) = graph
            .execute(
                &BatchSliceSource::from_batches(&vm_batches),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        let collect_vals = |bs: &[OwnedBatch]| -> Vec<ScalarValue> {
            bs.iter()
                .flat_map(|b| (0..b.len()).map(|r| b.columns[0].slice_row_scalar(r)))
                .collect()
        };
        assert_eq!(collect_vals(&par_out), collect_vals(&seq_out));
        for w in par_out.windows(2) {
            assert!(w[0].seq() < w[1].seq());
        }
    }

    #[cfg(feature = "fmt-csv")]
    #[test]
    fn dag_custom_artifact_and_csv_dynamic_filter_pushdown() {
        struct CountBuildSink;
        struct CountWorker(u64);
        impl WorkerSink for CountWorker {
            fn consume_borrowed(
                &mut self,
                batch: &VectorBatch<'_>,
                _: &SinkContext<'_>,
            ) -> Result<bool, EngineError> {
                self.0 += batch.len() as u64;
                Ok(false)
            }
            fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
                self
            }
        }
        impl PipelineSink for CountBuildSink {
            fn name(&self) -> &'static str {
                "CountBuild"
            }
            fn new_worker(
                &self,
                _: &[LogicalType],
                _: &SinkContext<'_>,
            ) -> Result<Box<dyn WorkerSink>, EngineError> {
                Ok(Box::new(CountWorker(0)))
            }
            fn finalize(
                &self,
                workers: Vec<Box<dyn WorkerSink>>,
                _: &[LogicalType],
                _: &SinkContext<'_>,
                _: &dyn Executor,
                _: &dyn CancelToken,
                _: &mut dyn BatchSink,
            ) -> Result<Option<StageArtifact>, EngineError> {
                let total: u64 = workers
                    .into_iter()
                    .filter_map(|w| w.into_any().downcast::<CountWorker>().ok())
                    .map(|w| w.0)
                    .sum();
                Ok(Some(StageArtifact::Custom(Arc::new(total))))
            }
        }

        let build_csv = b"k\n10\n20\n";
        let probe_csv = b"k,v\n5,a\n10,b\n15,c\n20,d\n25,e\n";
        let dyn_slot = Arc::new(DynamicFilterSlot::new());
        let opts = crate::formats::csv::CsvOptions::default();
        let build_schema = crate::formats::csv::sniff_csv(build_csv, &opts).unwrap();
        let probe_schema = crate::formats::csv::sniff_csv(probe_csv, &opts).unwrap();
        let build_src = crate::engine::CsvMorselSource::new(
            crate::formats::csv::CsvSource::new(
                build_csv,
                build_schema,
                opts.clone(),
                None,
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap(),
        );
        let probe_src = crate::engine::CsvMorselSource::new(
            crate::formats::csv::CsvSource::new(
                probe_csv,
                probe_schema,
                opts,
                None,
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap()
            .with_dynamic_filter(Arc::clone(&dyn_slot)),
        );

        let mut g = PipelineGraph::empty(EngineConfig::default());
        let s_build = g.add_source_stage(
            0,
            Vec::new(),
            PipelineStage::new()
                .with_pipeline_sink(Arc::new(CountBuildSink))
                .with_dynamic_filter_publisher(
                    Arc::clone(&dyn_slot),
                    Arc::new(|_| {
                        Ok(Some(ColumnPredicate::single(ScanPredicate {
                            col: 0,
                            op: PredicateOp::Between {
                                lo: ScalarValue::Int64(10),
                                hi: ScalarValue::Int64(20),
                                lo_inclusive: true,
                                hi_inclusive: true,
                            },
                        })))
                    }),
                ),
        );
        let s_probe = g.add_source_stage(1, vec![s_build], PipelineStage::new());
        let g = g.with_output_stage(s_probe);
        let (out, artifacts, _) = g
            .execute_dag(
                &[&build_src, &probe_src],
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        assert_eq!(artifacts.custom::<u64>(s_build).as_deref(), Some(&2));
        assert_eq!(dyn_slot.generation(), 1);
        let kept: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                    ScalarValue::Int64(v) => v,
                    _ => panic!("expected i64"),
                })
            })
            .collect();
        assert_eq!(kept, vec![10, 15, 20]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_limit_sink_preserves_batch_seq_order_and_resets_cleanly() {
        struct DelayedSeq0Source {
            schema: [LogicalType; 1],
            next: AtomicUsize,
            late_done: AtomicUsize,
        }
        impl MorselSource<'static> for DelayedSeq0Source {
            type Morsel = Option<u64>;
            type WorkerState = ();
            fn schema(&self) -> &[LogicalType] {
                &self.schema
            }
            fn suggested_parallelism(&self) -> usize {
                4
            }
            fn claim_morsel(&self) -> Option<Self::Morsel> {
                let seq = self.next.fetch_add(1, Ordering::Relaxed);
                (seq < 8).then_some(Some(seq as u64))
            }
            fn new_worker_state(&self) {}
            fn next_batch(
                &self,
                morsel: &mut Self::Morsel,
                _: &mut (),
                out: &mut VectorBatch<'static>,
                _: &dyn CancelToken,
            ) -> Result<bool, EngineError> {
                let Some(seq) = morsel.take() else {
                    return Ok(false);
                };
                if seq == 0 {
                    // Let other workers reach LimitSink ahead of seq 0.
                    for _ in 0..10_000 {
                        if self.late_done.load(Ordering::Acquire) > 0 {
                            break;
                        }
                        core::hint::spin_loop();
                    }
                } else {
                    self.late_done.fetch_add(1, Ordering::Release);
                }
                let base = (seq as i64) * 10;
                *out = VectorBatch {
                    columns: vec![crate::model::columnar::ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64((base..base + 5).collect()),
                    )],
                    sel: None,
                    raw_len: 5,
                    batch_seq: seq,
                    batch_sub_seq: 0,
                    outlier_mask: None,
                    outlier_rows: None,
                };
                Ok(true)
            }
        }

        let exec = crate::host::ThreadPoolExecutor::new(4);
        let limit_sink = Arc::new(LimitSink::new(5));
        let filter = Expr::binary(BinaryOp::Ge, Expr::col(0), Expr::lit(ScalarValue::Int64(0)));
        let graph = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || {
                Box::new(FilterOp::new(filter.clone(), EvalDialect::Sql3vl))
            }))
            .with_pipeline_sink(Arc::clone(&limit_sink) as Arc<dyn PipelineSink>);

        for _ in 0..2 {
            let src = DelayedSeq0Source {
                schema: [LogicalType::Int64],
                next: AtomicUsize::new(0),
                late_done: AtomicUsize::new(0),
            };
            let (out, _) = graph
                .execute(&src, &exec, &NeverCancel, &NoopClock)
                .unwrap();
            let got: Vec<i64> = out
                .iter()
                .flat_map(|b| {
                    (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                        ScalarValue::Int64(v) => v,
                        _ => panic!("expected i64"),
                    })
                })
                .collect();
            assert_eq!(got, vec![0, 1, 2, 3, 4]);
        }
    }

    #[test]
    fn dag_spool_preserves_monotonic_order_tracks_spill_profile_and_validates_output_stage() {
        let spill_io = Arc::new(crate::host::MemSpillIo::new(4 << 20));
        // 1. Direct BatchSpool + MultiSpoolSource: spilled batches (0..k) and remaining
        //    in-memory batches (k..n) carry strictly monotonic BatchSeq with budget-tracked reads.
        let pool_sp = Arc::new(BudgetPool::new(4096, Some(Arc::clone(&spill_io) as _)));
        let mut spool = BatchSpool::new(vec![LogicalType::Int64], pool_sp.register_reservation(0));
        let spilled_cnt = AtomicU64::new(0);
        let mut next_val = 0i64;
        let mut n_batches = 0u64;
        while !spool.is_spilled() {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 128);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend(next_val..next_val + 128);
            }
            next_val += 128;
            b.raw_len = 128;
            // Deliberately pass duplicate input batch_seq=0 to prove BatchSpool assigns monotonic seqs.
            b.batch_seq = 0;
            spool.push(b, Some(&spilled_cnt)).unwrap();
            n_batches += 1;
        }
        // Push one small trailing batch that remains in memory after the spill.
        let mut tail_b = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
        if let ColumnData::FlatI64(v) = &mut tail_b.columns[0].data {
            v.extend(next_val..next_val + 4);
        }
        next_val += 4;
        tail_b.raw_len = 4;
        tail_b.batch_seq = 0;
        spool.push(tail_b, Some(&spilled_cnt)).unwrap();
        n_batches += 1;

        assert!(spool.is_spilled());
        assert!(!spool.in_memory.is_empty());
        assert!(spilled_cnt.load(Ordering::Relaxed) > 0);
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&pool_sp) as Arc<dyn BudgetAccount>;
        let msrc = MultiSpoolSource::new(vec![&spool], acct);
        let mut seqs = Vec::new();
        let mut vals = Vec::new();
        while let Some(mut m) = msrc.claim_morsel() {
            let mut out = VectorBatch::new_with_schema(MorselSource::schema(&msrc), BATCH_SIZE);
            while msrc
                .next_batch(&mut m, &mut (), &mut out, &NeverCancel)
                .unwrap()
            {
                seqs.push(out.batch_seq);
                for r in 0..out.len() {
                    if let ScalarValue::Int64(v) = out.columns[0].slice_row_scalar(r) {
                        vals.push(v);
                    }
                }
            }
        }
        assert_eq!(seqs, (0..n_batches).collect::<Vec<_>>());
        assert_eq!(vals, (0..next_val).collect::<Vec<_>>());
        drop(spool);
        assert_eq!(pool_sp.used(), 0);

        // 2. End-to-end 2-stage DAG reports spool spill in QueryProfile and validates output_stage.
        let pool = Arc::new(BudgetPool::new(16 * 1024, Some(Arc::clone(&spill_io) as _)));
        let mut batches = Vec::new();
        for b_idx in 0..20u64 {
            let base = (b_idx as i64) * 32;
            let mut b = VectorBatch::new_with_schema(
                &[LogicalType::Int64, LogicalType::Int64, LogicalType::Int64],
                32,
            );
            for col in &mut b.columns {
                if let ColumnData::FlatI64(v) = &mut col.data {
                    v.extend(base..base + 32);
                }
            }
            b.raw_len = 32;
            b.batch_seq = b_idx;
            batches.push(b);
        }
        let src = BatchSliceSource::from_batches(&batches);
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&pool)),
            ..EngineConfig::default()
        };
        let mut g = PipelineGraph::empty(cfg.clone());
        let s0 = g.add_source_stage(
            0,
            Vec::new(),
            PipelineStage::new().with_sink(Sink::Sort(vec![SortKey::asc(0)])),
        );
        let s1 = g.add_stage(
            vec![s0],
            PipelineStage::new().with_project(vec![Expr::col(0)]),
        );
        let g = g.with_output_stage(s1);
        let (out, _, prof) = g
            .execute_dag(&[&src], &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        let got: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                    ScalarValue::Int64(v) => v,
                    _ => panic!("expected i64"),
                })
            })
            .collect();
        assert_eq!(got, (0..640i64).collect::<Vec<_>>());
        assert!(prof.ops.iter().any(|op| op.spilled_bytes > 0));
        assert_eq!(pool.used(), 0);

        let mut bad_g = PipelineGraph::empty(cfg);
        let _ = bad_g.add_source_stage(0, Vec::new(), PipelineStage::new());
        let bad_g = bad_g.with_output_stage(StageId(99));
        assert!(matches!(
            bad_g.execute_dag(&[&src], &InlineExecutor, &NeverCancel, &NoopClock),
            Err(EngineError::InvalidPlan(_))
        ));
    }
}
