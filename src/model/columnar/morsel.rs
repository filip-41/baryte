//! Lock-free morsel source abstraction and in-memory [`BatchSliceSource`] adapter.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::model::{SourceError, SourceErrorKind};

use super::{BATCH_SIZE, LogicalType, VectorBatch};

/// Lock-free parallel scan source feeding reusable worker-local [`VectorBatch`]es.
///
/// Implementations must never spawn nested [`crate::host::Executor::run_parallel`] calls inside
/// [`MorselSource::next_batch`].
pub trait MorselSource<'src>: Send + Sync {
    /// Unit of parallel work claimed lock-free by a worker.
    type Morsel: Send;
    /// Reusable worker-local scratch state amortized across morsels and batches.
    type WorkerState: Send;

    /// Returns the projected output schema of batches emitted by this source.
    fn schema(&self) -> &[LogicalType];

    /// Suggests the maximum useful worker count for scanning this source.
    fn suggested_parallelism(&self) -> usize;

    /// Claims the next morsel lock-free, returning `None` when all morsels have been claimed.
    fn claim_morsel(&self) -> Option<Self::Morsel>;

    /// Allocates reusable worker-local scratch state.
    fn new_worker_state(&self) -> Self::WorkerState;

    /// Produces the next non-empty batch from `morsel` into `out`.
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError>;
}

/// Object-safe per-worker morsel cursor yielding batches from a [`DynMorselSource`].
pub trait DynMorselCursor<'src>: Send {
    /// Fills `out` with the next non-empty batch, returning `false` when no morsels remain.
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError>;
}

/// Object-safe blanket adapter over [`MorselSource`] (one dynamic dispatch call per 2,048-row
/// batch) enabling heterogeneous multi-input DAG stages.
pub trait DynMorselSource<'src>: Send + Sync {
    /// Returns the projected output schema of batches emitted by this source.
    fn schema(&self) -> &[LogicalType];

    /// Suggests the maximum useful worker count for scanning this source.
    fn suggested_parallelism(&self) -> usize;

    /// Constructs a worker-local [`DynMorselCursor`] claiming morsels lock-free from this source.
    fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'src> + 'a>
    where
        'src: 'a;
}

struct MorselCursorAdapter<'a, 'src, S: MorselSource<'src>> {
    source: &'a S,
    morsel: Option<S::Morsel>,
    state: S::WorkerState,
}

impl<'src, S: MorselSource<'src>> DynMorselCursor<'src> for MorselCursorAdapter<'_, 'src, S> {
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        loop {
            if self.morsel.is_none() {
                if cancel.is_cancelled() {
                    return Err(SourceError::new(
                        "morsel",
                        SourceErrorKind::Cancelled,
                        "scan cancelled",
                    ));
                }
                self.morsel = self.source.claim_morsel();
                if self.morsel.is_none() {
                    return Ok(false);
                }
            }
            if let Some(morsel) = self.morsel.as_mut()
                && self
                    .source
                    .next_batch(morsel, &mut self.state, out, cancel)?
            {
                return Ok(true);
            }
            self.morsel = None;
        }
    }
}

impl<'src, S: MorselSource<'src>> DynMorselSource<'src> for S {
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        MorselSource::schema(self)
    }

    #[inline]
    fn suggested_parallelism(&self) -> usize {
        MorselSource::suggested_parallelism(self)
    }

    #[inline]
    fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'src> + 'a>
    where
        'src: 'a,
    {
        Box::new(MorselCursorAdapter {
            source: self,
            morsel: None,
            state: self.new_worker_state(),
        })
    }
}

impl dyn DynMorselSource<'static> {
    /// Drains any parallel morsel source into `batch_seq`-sorted [`VectorBatch`]es with
    /// deterministic earliest-order error selection.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn drain_parallel<'src, M, S, E: Send>(
        schema: &[LogicalType],
        max_workers: usize,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        cancelled_err: impl Fn() -> E + Sync,
        new_state: impl Fn() -> S + Sync,
        claim: impl Fn() -> Option<(usize, M)> + Sync,
        next_batch: impl Fn(&mut M, &mut S, &mut VectorBatch<'src>) -> Result<bool, E> + Sync,
    ) -> Result<Vec<VectorBatch<'src>>, E> {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        if max_workers == 0 {
            return Ok(Vec::new());
        }
        let (collected, first_err, stop) = (
            SyncLock::new(Vec::new()),
            SyncLock::new(None::<(usize, E)>),
            AtomicUsize::new(usize::MAX),
        );
        exec.run_parallel(exec.parallelism().min(max_workers).max(1), &|_, _| {
            let (mut state, mut local) = (new_state(), Vec::new());
            let mut scratch = VectorBatch::new_with_schema(schema, BATCH_SIZE);
            while let Some((idx, mut morsel)) = claim() {
                while idx < stop.load(Ordering::Acquire) {
                    if cancel.is_cancelled() {
                        stop.store(0, Ordering::Release);
                        first_err.with(|s| _ = s.get_or_insert_with(|| (idx, cancelled_err())));
                        return;
                    }
                    match next_batch(&mut morsel, &mut state, &mut scratch) {
                        Ok(true) => {
                            let next = VectorBatch::new_with_schema(schema, BATCH_SIZE);
                            local.push(core::mem::replace(&mut scratch, next));
                        }
                        Ok(false) => break,
                        Err(e) => {
                            stop.fetch_min(idx, Ordering::AcqRel);
                            first_err.with(|s| {
                                if !matches!(s, Some((p, _)) if *p <= idx) {
                                    *s = Some((idx, e));
                                }
                            });
                            return;
                        }
                    }
                }
                if idx >= stop.load(Ordering::Acquire) {
                    break;
                }
            }
            if !local.is_empty() {
                collected.with(|all| all.extend(local));
            }
        });
        if let Some((_, err)) = first_err.into_inner() {
            return Err(err);
        }
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        let mut batches = collected.into_inner();
        batches.sort_unstable_by_key(|b| b.batch_seq);
        Ok(batches)
    }
}

/// In-memory [`MorselSource`] streaming an existing slice of [`VectorBatch`]es.
pub struct BatchSliceSource<'a> {
    batches: &'a [VectorBatch<'a>],
    schema: Vec<LogicalType>,
    next_idx: AtomicUsize,
}

impl<'a> BatchSliceSource<'a> {
    /// Creates a source over `batches` with an explicit `schema`.
    #[must_use]
    pub fn new(schema: Vec<LogicalType>, batches: &'a [VectorBatch<'a>]) -> Self {
        Self {
            batches,
            schema,
            next_idx: AtomicUsize::new(0),
        }
    }

    /// Creates a source over `batches`, inferring the schema from the first batch.
    #[must_use]
    pub fn from_batches(batches: &'a [VectorBatch<'a>]) -> Self {
        let schema = batches.first().map_or_else(Vec::new, |b| {
            b.columns.iter().map(|c| c.logical_type.clone()).collect()
        });
        Self::new(schema, batches)
    }
}

impl<'a> MorselSource<'a> for BatchSliceSource<'a> {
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
    fn new_worker_state(&self) -> Self::WorkerState {}

    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        _state: &mut Self::WorkerState,
        out: &mut VectorBatch<'a>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if cancel.is_cancelled() {
            return Err(SourceError::new(
                "batch",
                SourceErrorKind::Cancelled,
                "scan cancelled",
            ));
        }
        if let Some(idx) = morsel.take() {
            let src = &self.batches[idx];
            if src.is_empty() {
                return Ok(false);
            }
            *out = src.clone();
            out.batch_seq = idx as u64;
            return Ok(true);
        }
        Ok(false)
    }
}

/// Concise macro implementing [`MorselSource`] for format readers with `projected_types`,
/// `num_morsels`, `claim_morsel`, `new_worker_state`, and `next_batch`.
#[allow(unused_macros)]
macro_rules! impl_format_morsel_source {
    ($ty:ty, $blt:lifetime, $morsel:ty, $st:ty, $next:expr $(; lt = $lt:lifetime)?) => {
        impl $(<$lt>)? $crate::model::columnar::MorselSource<$blt> for $ty {
            type Morsel = $morsel;
            type WorkerState = $st;
            #[inline]
            fn schema(&self) -> &[$crate::model::columnar::LogicalType] {
                self.projected_types()
            }
            #[inline]
            fn suggested_parallelism(&self) -> usize {
                self.num_morsels().max(1)
            }
            #[inline]
            fn claim_morsel(&self) -> Option<Self::Morsel> {
                Self::claim_morsel(self)
            }
            #[inline]
            fn new_worker_state(&self) -> Self::WorkerState {
                Self::new_worker_state(self)
            }
            #[inline]
            fn next_batch(
                &self,
                m: &mut Self::Morsel,
                s: &mut Self::WorkerState,
                o: &mut $crate::model::columnar::VectorBatch<$blt>,
                c: &dyn $crate::host::CancelToken,
            ) -> Result<bool, $crate::model::SourceError> {
                let f: fn(
                    &Self,
                    &mut Self::Morsel,
                    &mut Self::WorkerState,
                    &mut $crate::model::columnar::VectorBatch<$blt>,
                    &dyn $crate::host::CancelToken,
                ) -> Result<bool, $crate::model::SourceError> = $next;
                f(self, m, s, o, c)
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use impl_format_morsel_source;
