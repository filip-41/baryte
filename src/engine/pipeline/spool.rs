//! Spillable [`BatchSpool`], [`BatchSink`] / [`CollectBatchSink`], and typed [`ArtifactStore`].

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::host::{CancelToken, SyncLock};
use crate::model::columnar::{
    BudgetAccount, ColumnData, ColumnVector, LogicalType, MorselSource, OwnedBatch, ScalarValue,
    ValidityBitmap, VectorBatch,
};
use crate::model::{SourceError, SourceErrorKind};

use super::super::EngineError;
use super::super::budget::{BudgetPool, MemoryReservation, estimate_batch_untracked_bytes};
use super::super::row_store::MultiplexedSpillAppender;
use super::super::spill::{SpillBatchReader, SpillSegment};
use super::StageId;

/// Streaming batch consumer receiving output batches from a [`super::PipelineGraph`].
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
pub(crate) struct CollectBatchSink {
    batches: Vec<OwnedBatch>,
    rows: u64,
    reservation: Option<MemoryReservation>,
}

#[allow(dead_code)]
impl CollectBatchSink {
    /// Creates an empty [`CollectBatchSink`].
    #[inline]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            batches: Vec::new(),
            rows: 0,
            reservation: None,
        }
    }
    /// Creates an empty [`CollectBatchSink`] charging buffered batch bytes to `reservation`.
    #[inline]
    #[must_use]
    pub(crate) const fn with_reservation(reservation: MemoryReservation) -> Self {
        Self {
            batches: Vec::new(),
            rows: 0,
            reservation: Some(reservation),
        }
    }
    crate::model::ref_getters! {
        pub(crate);
        /// Returns total rows received so far.
        fn rows -> u64 = |s| s.rows;
        /// Returns a slice of collected output batches.
        fn batches -> &[OwnedBatch] = |s| &s.batches;
    }
    /// Consumes the sink and returns all collected output batches.
    #[inline]
    #[must_use]
    pub(crate) fn into_batches(self) -> Vec<OwnedBatch> {
        self.batches
    }
}

impl BatchSink for CollectBatchSink {
    #[inline]
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        if let Some(res) = self.reservation.as_mut() {
            res.track_add(estimate_batch_untracked_bytes(&batch))?;
        }
        self.rows += batch.len() as u64;
        self.batches.push(batch);
        Ok(())
    }
}

pub(super) struct CountingSink<'a> {
    pub(super) inner: &'a mut dyn BatchSink,
    pub(super) rows_out: u64,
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

/// Thread-safe batch-sequence assigner around a [`BatchSink`] used by parallel sink finalizers
/// (`hash_agg`, `window`) to stream strictly monotonic `batch_seq` batches.
pub(crate) struct LockedSeqSink<'a> {
    pub(crate) sink: &'a mut dyn BatchSink,
    pub(crate) seq: u64,
}

impl<'a> LockedSeqSink<'a> {
    #[inline]
    pub(crate) const fn new(sink: &'a mut dyn BatchSink) -> Self {
        Self { sink, seq: 0 }
    }

    #[inline]
    pub(crate) fn push_batch(&mut self, mut batch: OwnedBatch) -> Result<(), EngineError> {
        batch.batch_seq = self.seq;
        self.seq += 1;
        self.sink.push_batch(batch)
    }

    #[inline]
    pub(crate) fn push_batches(&mut self, batches: Vec<OwnedBatch>) -> Result<(), EngineError> {
        for b in batches {
            self.push_batch(b)?;
        }
        Ok(())
    }
}

/// [`BatchSink`] adapter locking a shared [`LockedSeqSink`] per batch.
pub(crate) struct SharedSeqSink<'a, 'b> {
    pub(crate) locked: &'a SyncLock<LockedSeqSink<'b>>,
}

impl BatchSink for SharedSeqSink<'_, '_> {
    #[inline]
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        self.locked.with(|inner| inner.push_batch(batch))
    }
}

/// [`BudgetAccount`] adapter charging reloaded spill buffers against the spillable pool bucket
/// rather than inflating `pinned_bytes`.
pub(super) struct SpillableBudgetAccount(pub(super) BudgetPool);

impl BudgetAccount for SpillableBudgetAccount {
    #[inline]
    fn try_reserve(&self, bytes: usize) -> bool {
        self.0.reserve_raw(bytes, true).is_ok()
    }
    #[inline]
    fn release(&self, bytes: usize) {
        self.0.release_raw(bytes, true);
    }
}

/// Spillable, [`BudgetPool`]-accounted batch spool backing inter-stage DAG handoffs and multi-input
/// `UNION ALL` sources.
pub struct BatchSpool {
    pub(super) schema: Vec<LogicalType>,
    pub(super) in_memory: Vec<OwnedBatch>,
    in_memory_bytes: usize,
    in_memory_tracked_bytes: usize,
    next_seq: u64,
    spilled: Vec<SpillSegment>,
    appender: MultiplexedSpillAppender,
    reservation: MemoryReservation,
}

fn merge_null_schema<'a>(
    dst: &mut Vec<LogicalType>,
    src: impl ExactSizeIterator<Item = &'a LogicalType> + Clone,
) {
    if dst.is_empty() && src.len() > 0 {
        *dst = src.cloned().collect();
    } else if dst.len() == src.len() {
        for (d, s) in dst.iter_mut().zip(src) {
            if *d == LogicalType::Null && *s != LogicalType::Null {
                *d = s.clone();
            }
        }
    }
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
            in_memory_tracked_bytes: 0,
            next_seq: 0,
            spilled: Vec::new(),
            appender: MultiplexedSpillAppender::new(),
            reservation,
        }
    }

    /// Returns `true` if any portion of this spool spilled to external storage.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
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
        merge_null_schema(
            &mut self.schema,
            batch.columns.iter().map(|c| &c.logical_type),
        );
        if batch.is_empty() {
            return Ok(());
        }
        batch.batch_seq = self.next_seq;
        batch.batch_sub_seq = 0;
        self.next_seq += 1;
        self.in_memory_bytes = self
            .in_memory_bytes
            .saturating_add(estimate_batch_untracked_bytes(&batch));
        self.in_memory_tracked_bytes = self
            .in_memory_tracked_bytes
            .saturating_add(batch.tracked_buffer_bytes());
        self.in_memory.push(batch);
        let over = self.reservation.set_usage(self.in_memory_bytes).is_err();
        let total_held = self
            .in_memory_bytes
            .saturating_add(self.in_memory_tracked_bytes);
        let should_flush = over
            || ((self.reservation.should_spill()
                || (self.reservation.pool().is_under_pressure()
                    && total_held >= self.reservation.floor()))
                && total_held > 0);
        if should_flush {
            if let Some(spill_io) = self.reservation.pool().spill_io().cloned() {
                let seg =
                    self.appender
                        .append_batches(&self.in_memory, &spill_io, spilled_counter)?;
                if seg.len > 0 {
                    self.spilled.push(seg);
                }
                self.in_memory.clear();
                self.in_memory_bytes = 0;
                self.in_memory_tracked_bytes = 0;
                self.reservation.set_usage(0)?;
            } else if over {
                return Err(EngineError::OutOfMemory);
            }
        }
        Ok(())
    }

    fn for_each_spilled_with(
        &self,
        acct: Option<&Arc<dyn BudgetAccount>>,
        mut f: impl FnMut(OwnedBatch) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        for seg in &self.spilled {
            let mut r = SpillBatchReader::from_segment(seg)?.with_budget(acct.cloned());
            while let Some(b) = r.next_batch()? {
                f(b)?;
            }
        }
        Ok(())
    }

    fn for_each_spilled(
        &self,
        f: impl FnMut(OwnedBatch) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if self.spilled.is_empty() {
            return Ok(());
        }
        let acct: Arc<dyn BudgetAccount> =
            Arc::new(SpillableBudgetAccount(self.reservation.pool().clone()));
        self.for_each_spilled_with(Some(&acct), f)
    }

    /// Streams every non-empty batch in this spool by reference into `on_batch`.
    pub fn for_each_batch_ref(
        &self,
        budget_acct: Option<&Arc<dyn BudgetAccount>>,
        mut on_batch: impl FnMut(&OwnedBatch) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.for_each_spilled_with(budget_acct, |b| {
            if !b.is_empty() {
                on_batch(&b)?;
            }
            Ok(())
        })?;
        self.in_memory
            .iter()
            .filter(|b| !b.is_empty())
            .try_for_each(on_batch)
    }

    /// Streams every batch in this spool into `sink` and releases its reservation.
    pub fn drain_into_sink(mut self, sink: &mut dyn BatchSink) -> Result<(), EngineError> {
        self.for_each_spilled(|b| sink.push_batch(b))?;
        push_all_batches(sink, self.in_memory.drain(..))?;
        self.in_memory_bytes = 0;
        self.in_memory_tracked_bytes = 0;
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

pub(super) struct SpoolBatchSink<'a>(pub(super) BatchSpool, pub(super) &'a AtomicU64);
impl BatchSink for SpoolBatchSink<'_> {
    #[inline]
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        self.0.push(batch, Some(self.1))
    }
}

pub(super) struct MultiSpoolSource<'a> {
    spools: Vec<&'a BatchSpool>,
    schema: Vec<LogicalType>,
    chunks: Vec<(usize, bool, usize)>,
    next_chunk: AtomicUsize,
    budget: Arc<dyn BudgetAccount>,
}

impl<'a> MultiSpoolSource<'a> {
    pub(super) fn new(spools: Vec<&'a BatchSpool>, budget: Arc<dyn BudgetAccount>) -> Self {
        let mut schema = Vec::new();
        for sp in &spools {
            merge_null_schema(&mut schema, sp.schema.iter());
        }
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

    #[inline]
    fn normalize_null_cols(&self, batch: &mut VectorBatch<'_>) {
        let len = batch.raw_len;
        for (col, target_ty) in batch.columns.iter_mut().zip(&self.schema) {
            if col.logical_type == LogicalType::Null && *target_ty != LogicalType::Null {
                let abs = col.absent().cloned().map(Box::new);
                let val = (len > 0).then(|| ValidityBitmap::all_null(len));
                *col = ColumnVector::with_validity_and_absent(
                    target_ty.clone(),
                    ColumnData::Constant {
                        value: ScalarValue::Null,
                        len,
                    },
                    val,
                    abs,
                );
            }
        }
    }
}

pub(super) enum SpoolMorsel<'a> {
    InMem(usize, Option<usize>),
    Spill(
        usize,
        Option<&'a SpillSegment>,
        Option<SpillBatchReader<'a>>,
    ),
}

fn spool_err(e: EngineError) -> SourceError {
    let kind = match e {
        EngineError::Cancelled => SourceErrorKind::Cancelled,
        EngineError::OutOfMemory => SourceErrorKind::OutOfMemory,
        EngineError::Io(io) => SourceErrorKind::Io(io),
        _ => SourceErrorKind::Corrupt,
    };
    SourceError::new("spool", kind, alloc::format!("{e}"))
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
    ) -> Result<bool, SourceError> {
        if cancel.is_cancelled() {
            return Err(spool_err(EngineError::Cancelled));
        }
        let seq_for = |si: usize, bseq: u64| ((si as u64) << 40) | (bseq & ((1u64 << 40) - 1));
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
                self.normalize_null_cols(out);
                out.batch_seq = seq_for(*si, src.batch_seq);
                out.batch_sub_seq = 0;
                Ok(true)
            }
            SpoolMorsel::Spill(si, seg_opt, reader_opt) => {
                if let Some(seg) = seg_opt.take() {
                    *reader_opt = Some(
                        SpillBatchReader::from_segment(seg)
                            .map_err(spool_err)?
                            .with_budget(Some(Arc::clone(&self.budget))),
                    );
                }
                let Some(reader) = reader_opt.as_mut() else {
                    return Ok(false);
                };
                while let Some(mut b) = reader.next_batch().map_err(spool_err)? {
                    if !b.is_empty() {
                        b.batch_seq = seq_for(*si, b.batch_seq);
                        self.normalize_null_cols(&mut b);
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

#[inline]
pub(super) fn push_all_batches(
    sink: &mut dyn BatchSink,
    batches: impl IntoIterator<Item = OwnedBatch>,
) -> Result<(), EngineError> {
    for b in batches {
        sink.push_batch(b)?;
    }
    Ok(())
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
