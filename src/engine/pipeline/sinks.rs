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
use crate::model::columnar::{BatchSeq, BudgetAccount, LogicalType, OwnedBatch, VectorBatch};
use crate::model::write::{BatchChunkBuilder, EncodedChunk, FormatBatchWriter, WriteReport};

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
use super::super::radix_partition::RadixPartitionStore;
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

    /// Converts this sink into a bounded-RAM parallel streaming [`PipelineSink`] that encodes
    /// chunks on worker threads and commits them in deterministic [`BatchSeq`] order.
    #[must_use]
    pub fn into_parallel_sink(self) -> Arc<dyn PipelineSink>
    where
        W: 'static,
        O: 'static,
    {
        Arc::new(ParallelWriteSink(Arc::new(OrderedStream::new(
            0,
            None,
            (usize::MAX, 0),
            self,
        ))))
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

struct OrderedState<T> {
    frontiers: Vec<u64>,
    claimed: usize,
    tie: u64,
    map: BTreeMap<(BatchSeq, u64), (T, usize)>,
    bytes: usize,
    res: Option<MemoryReservation>,
}

/// Bounded-RAM deterministic [`BatchSeq`] reorder queue owning output sink `O` (lock order:
/// always `out` -> `state`, ensuring ready items emit strictly in order without blocking `state`).
pub(super) struct OrderedStream<T, O> {
    state: SyncLock<OrderedState<T>>,
    pub(super) out: SyncLock<O>,
    caps: (usize, usize),
}

impl<T, O> OrderedStream<T, O> {
    pub(super) fn new(
        workers: usize,
        res: Option<MemoryReservation>,
        caps: (usize, usize),
        out: O,
    ) -> Self {
        Self {
            state: SyncLock::new(OrderedState {
                frontiers: alloc::vec![0; workers],
                claimed: 0,
                tie: 0,
                map: BTreeMap::new(),
                bytes: 0,
                res,
            }),
            out: SyncLock::new(out),
            caps,
        }
    }

    fn claim(&self, workers: usize) -> usize {
        self.state.with(|s| {
            if s.frontiers.is_empty() {
                s.frontiers.resize(workers.max(1), 0);
            }
            let w = s.claimed;
            s.claimed += 1;
            if w >= s.frontiers.len() {
                s.frontiers.push(0);
            }
            w
        })
    }

    fn drain_ready(
        &self,
        mut emit: impl FnMut(&mut O, T) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.out.with(|o| -> Result<(), EngineError> {
            while let Some(it) = self.state.with(|s| {
                let wm = s.frontiers.iter().copied().min().unwrap_or(u64::MAX);
                s.map
                    .first_key_value()
                    .is_some_and(|(k, _)| k.0.0 < wm)
                    .then(|| {
                        let (_, (it, est)) = s.map.pop_first().unwrap();
                        s.bytes = s.bytes.saturating_sub(est);
                        if let Some(r) = s.res.as_mut() {
                            let _ = r.set_usage(s.bytes);
                        }
                        it
                    })
            }) {
                emit(o, it)?;
            }
            Ok(())
        })
    }

    pub(super) fn step(
        &self,
        wid: usize,
        mut item: Option<(BatchSeq, u64, T, usize)>,
        cancel: Option<&dyn CancelToken>,
        mut emit: impl FnMut(&mut O, T) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let nf = item.as_ref().map_or(u64::MAX, |x| x.1);
        loop {
            let (ready, over) = self.state.with(|s| -> Result<_, EngineError> {
                if let Some((seq, f, val, est)) = item.take() {
                    let next_bytes = s.bytes.saturating_add(est);
                    if let Some(r) = s.res.as_mut() {
                        r.set_usage(next_bytes)?;
                    }
                    s.bytes = next_bytes;
                    s.tie += 1;
                    s.map.insert((seq, s.tie), (val, est));
                    s.frontiers[wid] = f;
                } else if nf == u64::MAX {
                    s.frontiers[wid] = u64::MAX;
                }
                let wm = s.frontiers.iter().copied().min().unwrap_or(u64::MAX);
                let cap = if self.caps.1 == 0 {
                    s.frontiers.len().saturating_mul(2).max(8)
                } else {
                    self.caps.1
                };
                let ready = s.map.first_key_value().is_some_and(|(k, _)| k.0.0 < wm);
                let over = cancel.is_some_and(|c| !c.is_cancelled())
                    && nf < u64::MAX
                    && nf > wm
                    && (s.bytes >= self.caps.0 || s.map.len() >= cap);
                Ok((ready, over))
            })?;
            if ready {
                self.drain_ready(&mut emit)?;
            }
            if !over {
                return Ok(());
            }
            (0..64).for_each(|_| core::hint::spin_loop());
        }
    }

    pub(super) fn drain_all(
        &self,
        emit: impl FnMut(&mut O, T) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.state.with(|s| s.frontiers.clear());
        self.drain_ready(emit)
    }
}

enum WriteItem {
    Chunk(EncodedChunk),
    Batch(OwnedBatch),
}

fn commit_write<W: FormatBatchWriter, O: ByteWrite>(
    w: &mut WriterBatchSink<W, O>,
    item: WriteItem,
) -> Result<(), EngineError> {
    match item {
        WriteItem::Chunk(ch) => {
            w.rows_written += ch.rows as u64;
            Ok(w.writer.commit_chunk(ch, &mut w.out)?)
        }
        WriteItem::Batch(b) => w.push_batch(b),
    }
}

type WriteStream<W, O> = OrderedStream<WriteItem, WriterBatchSink<W, O>>;

fn put_write<W: FormatBatchWriter, O: ByteWrite>(
    st: &WriteStream<W, O>,
    wid: usize,
    it: Option<(BatchSeq, u64, WriteItem)>,
    c: Option<&dyn CancelToken>,
) -> Result<(), EngineError> {
    st.step(wid, it.map(|(s, f, v)| (s, f, v, 0)), c, commit_write)
}

struct ParallelWriteSink<W: FormatBatchWriter, O: ByteWrite>(Arc<WriteStream<W, O>>);

struct ParallelWriteWorker<W: FormatBatchWriter, O: ByteWrite> {
    stream: Arc<WriteStream<W, O>>,
    builder: Option<Box<dyn BatchChunkBuilder>>,
    wid: usize,
    seq: Option<(BatchSeq, u64)>,
}

impl<W: FormatBatchWriter + 'static, O: ByteWrite + 'static> WorkerSink
    for ParallelWriteWorker<W, O>
{
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        let c = Some(ctx.stage_cancel as &dyn CancelToken);
        let Some(ref mut b) = self.builder else {
            let o = take_to_owned_batch(batch.clone(), Some(ctx.budget_acct))?;
            let (s, bs) = (o.seq(), o.batch_seq);
            put_write(
                &self.stream,
                self.wid,
                Some((s, bs, WriteItem::Batch(o))),
                c,
            )?;
            return Ok(false);
        };
        let ns = batch.batch_seq;
        if let Some((fs, ls)) = self.seq
            && ns != ls
            && ns != ls.saturating_add(1)
        {
            if let Some(ch) = b.finish_chunk()? {
                let it = Some((fs, ls, WriteItem::Chunk(ch)));
                put_write(&self.stream, self.wid, it, c)?;
            }
            self.seq = None;
        }
        let (mut s0, mut done) = (self.seq.map_or_else(|| batch.seq(), |x| x.0), Vec::new());
        b.push_batch(batch, &mut done)?;
        for ch in done {
            let it = Some((s0, ns, WriteItem::Chunk(ch)));
            put_write(&self.stream, self.wid, it, c)?;
            s0 = batch.seq();
        }
        self.seq = Some((s0, ns));
        Ok(false)
    }
    fn finish_worker(&mut self, _: &SinkContext<'_>) -> Result<(), EngineError> {
        if let (Some((fs, ls)), Some(b)) = (self.seq.take(), self.builder.as_mut())
            && let Some(ch) = b.finish_chunk()?
        {
            let it = Some((fs, ls, WriteItem::Chunk(ch)));
            put_write(&self.stream, self.wid, it, None)?;
        }
        put_write(&self.stream, self.wid, None, None)
    }
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

impl<W: FormatBatchWriter + 'static, O: ByteWrite + 'static> PipelineSink
    for ParallelWriteSink<W, O>
{
    fn name(&self) -> &'static str {
        "ParallelWrite"
    }
    fn prepare_stage(&self) {
        self.0.state.with(|s| {
            s.frontiers.clear();
            s.claimed = 0;
        });
        let _ = self.0.drain_all(|_, _| Ok(()));
    }
    fn output_schema(&self, _: &[LogicalType]) -> Option<Vec<LogicalType>> {
        Some(Vec::new())
    }
    fn new_worker(
        &self,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        let builder = self.0.out.with(|w| -> Result<_, EngineError> {
            w.ensure_started(Some(schema))?;
            Ok(w.writer.new_chunk_builder())
        })?;
        Ok(Box::new(ParallelWriteWorker {
            stream: Arc::clone(&self.0),
            builder,
            wid: self.0.claim(ctx.workers),
            seq: None,
        }))
    }
    fn skip_worker(&self, ctx: &SinkContext<'_>) -> Result<(), EngineError> {
        put_write(&self.0, self.0.claim(ctx.workers), None, None)
    }
    fn finalize(
        &self,
        _: Vec<Box<dyn WorkerSink>>,
        schema: &[LogicalType],
        _: &SinkContext<'_>,
        _: &dyn Executor,
        _: &dyn CancelToken,
        _: &mut dyn BatchSink,
    ) -> Result<Option<StageArtifact>, EngineError> {
        self.0.out.with(|w| w.ensure_started(Some(schema)))?;
        self.0.drain_all(commit_write)?;
        self.0.out.with(|w| w.finish())?;
        Ok(None)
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

    /// Optional hook invoked on the worker thread after its final batch (still in parallel).
    fn finish_worker(&mut self, _ctx: &SinkContext<'_>) -> Result<(), EngineError> {
        Ok(())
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
    /// Returns `true` when the sink is the built-in pass-through [`Sink::Collect`] that can
    /// stream directly into a [`BatchSink`] via a bounded reorder window.
    fn is_passthrough_collect(&self) -> bool {
        false
    }
    /// Constructs one worker-local [`WorkerSink`] accumulator for `schema`.
    fn new_worker(
        &self,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError>;
    /// Optional hook invoked when a worker exits without ever constructing a [`WorkerSink`].
    fn skip_worker(&self, _ctx: &SinkContext<'_>) -> Result<(), EngineError> {
        Ok(())
    }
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
    WindowSingleSpill(Box<RadixPartitionStore>, Vec<u64>),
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
            Self::WindowSingleSpill(store, zeros) => {
                if zeros.len() < batch.len() {
                    zeros.resize(batch.len(), 0);
                }
                store.push_batch_with_hashes(
                    batch,
                    &zeros[..batch.len()],
                    Some(ctx.spilled_bytes),
                )?;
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

    fn is_passthrough_collect(&self) -> bool {
        match self {
            Self::Collect => true,
            Self::Custom(c) => c.is_passthrough_collect(),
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
            Self::Window(s) if s.partition_by.is_empty() && ctx.budget.spill_io().is_some() => {
                BuiltInWorker::WindowSingleSpill(
                    Box::new(RadixPartitionStore::new(
                        schema,
                        2,
                        ctx.budget.register_default_reservation(),
                    )),
                    Vec::new(),
                )
            }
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
                if ctx.budget.spill_io().is_some() {
                    let stores: Vec<RadixPartitionStore> =
                        take_builtin!(BuiltInWorker::WindowSingleSpill(st, _) => *st);
                    let Some(flat_schema) = stores.first().map(|s| s.schema().to_vec()) else {
                        return Ok(None);
                    };
                    let mut buckets = Vec::with_capacity(stores.len());
                    let mut input_res = Vec::with_capacity(stores.len());
                    let mut any_spilled = false;
                    for st in stores {
                        let (bs, res) = st.into_parts();
                        if let Some(b0) = bs.into_iter().next() {
                            any_spilled |= b0.has_spilled();
                            if b0.total_rows() > 0 {
                                buckets.push(b0);
                            }
                        }
                        input_res.push(res);
                    }
                    if buckets.is_empty() {
                        return Ok(None);
                    }
                    let mut all = Vec::new();
                    let budget_acct: Option<Arc<dyn BudgetAccount>> =
                        (!any_spilled).then(|| Arc::clone(ctx.budget_acct));
                    for b in buckets {
                        b.drain_batches_into(&flat_schema, budget_acct.as_ref(), |batch| {
                            all.push(batch);
                            Ok(())
                        })?;
                    }
                    drop(input_res);
                    let eval_budget = (!any_spilled).then_some(ctx.budget.as_ref());
                    push_all_batches(
                        out_sink,
                        eval_window_owned(
                            all,
                            Vec::new(),
                            spec,
                            ctx.cmp_mode,
                            eval_budget,
                            exec,
                            cancel,
                        )?,
                    )?;
                } else {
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

    fn skip_worker(&self, ctx: &SinkContext<'_>) -> Result<(), EngineError> {
        if let Self::Custom(c) = self {
            return c.skip_worker(ctx);
        }
        Ok(())
    }

    fn cutoff_seq(&self) -> Option<Arc<AtomicU64>> {
        if let Self::Custom(c) = self {
            return c.cutoff_seq();
        }
        None
    }
}
