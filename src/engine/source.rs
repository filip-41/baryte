//! Lock-free morsel source abstraction and adapters for in-memory batches, CSV, NDJSON, and
//! Parquet.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::CancelToken;
use crate::model::columnar::{LogicalType, VectorBatch};

use super::EngineError;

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
    ) -> Result<bool, EngineError>;
}

/// Object-safe per-worker morsel cursor yielding batches from a [`DynMorselSource`].
pub trait DynMorselCursor<'src>: Send {
    /// Fills `out` with the next non-empty batch, returning `false` when no morsels remain.
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError>;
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
    ) -> Result<bool, EngineError> {
        loop {
            if self.morsel.is_none() {
                if cancel.is_cancelled() {
                    return Err(EngineError::Cancelled);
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
    ) -> Result<bool, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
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

#[cfg(any(feature = "fmt-csv", feature = "fmt-json", feature = "fmt-parquet"))]
macro_rules! impl_morsel_adapter {
    ($(#[$m:meta])* $name:ident $(<$lt:lifetime>)?, $inner:ty, $blt:lifetime, $morsel:ty, $st:ty, $sm:ident, $nm:ident) => {
        impl_morsel_adapter!(@def $(#[$m])* $name $(<$lt>)?, $inner, $sm);
        impl $(<$lt>)? $name $(<$lt>)? {
            impl_morsel_adapter!(@new $inner, $sm);
            /// Returns a reference to the underlying format source.
            #[inline] #[must_use] pub const fn inner(&self) -> &$inner { &self.inner }
        }
        impl $(<$lt>)? MorselSource<$blt> for $name $(<$lt>)? {
            type Morsel = $morsel;
            type WorkerState = $st;
            #[inline] fn schema(&self) -> &[LogicalType] { impl_morsel_adapter!(@schema self, $sm) }
            #[inline] fn suggested_parallelism(&self) -> usize { self.inner.num_morsels().max(1) }
            #[inline] fn claim_morsel(&self) -> Option<Self::Morsel> { self.inner.claim_morsel() }
            #[inline] fn new_worker_state(&self) -> Self::WorkerState { self.inner.new_worker_state() }
            #[inline]
            fn next_batch(&self, m: &mut Self::Morsel, s: &mut Self::WorkerState, o: &mut VectorBatch<$blt>, c: &dyn CancelToken) -> Result<bool, EngineError> {
                impl_morsel_adapter!(@next self, m, s, o, c, $nm)
            }
        }
    };
    (@def $(#[$m:meta])* $n:ident $(<$lt:lifetime>)?, $i:ty, projected) => { $(#[$m])* pub struct $n $(<$lt>)? { inner: $i } };
    (@def $(#[$m:meta])* $n:ident $(<$lt:lifetime>)?, $i:ty, cached) => { $(#[$m])* pub struct $n $(<$lt>)? { inner: $i, schema: Vec<LogicalType> } };
    (@new $i:ty, projected) => {
        /// Wraps a constructed format source.
        #[inline] #[must_use] pub const fn new(inner: $i) -> Self { Self { inner } }
    };
    (@new $i:ty, cached) => {
        /// Wraps a constructed format source.
        #[must_use] pub fn new(inner: $i) -> Self { let schema = inner.logical_schema(); Self { inner, schema } }
    };
    (@schema $s:ident, projected) => { $s.inner.projected_types() };
    (@schema $s:ident, cached) => { &$s.schema };
    (@next $s:ident, $m:ident, $st:ident, $o:ident, $c:ident, no_cancel) => {{
        if $c.is_cancelled() { return Err(EngineError::Cancelled); }
        $s.inner.next_batch($m, $st, $o).map_err(Into::into)
    }};
    (@next $s:ident, $m:ident, $st:ident, $o:ident, $c:ident, cancel) => {
        $s.inner.next_batch($m, $st, $o, $c).map_err(Into::into)
    };
    (@next $s:ident, $m:ident, $st:ident, $o:ident, $c:ident, cancel_parse) => {
        $s.inner.next_batch($m, $st, $o, $c).map_err(|e| crate::model::SourceError::from(e).into())
    };
}

#[cfg(feature = "fmt-csv")]
impl_morsel_adapter!(
    /// [`MorselSource`] adapter wrapping [`crate::formats::csv::CsvSource`].
    CsvMorselSource<'src>, crate::formats::csv::CsvSource<'src>, 'src,
    crate::formats::csv::CsvMorsel, crate::formats::csv::CsvWorkerState, projected, no_cancel
);

#[cfg(feature = "fmt-csv")]
impl_morsel_adapter!(
    /// [`MorselSource`] adapter wrapping bounded-RAM [`crate::formats::csv::CsvReadAtSource`].
    CsvReadAtMorselSource, crate::formats::csv::CsvReadAtSource, 'static,
    crate::formats::csv::CsvReadAtMorsel, crate::formats::csv::CsvReadAtWorkerState, projected, cancel
);

#[cfg(feature = "fmt-json")]
impl_morsel_adapter!(
    /// [`MorselSource`] adapter wrapping [`crate::formats::json::NdjsonSource`].
    NdjsonMorselSource<'src>, crate::formats::json::NdjsonSource<'src>, 'src,
    crate::formats::json::NdjsonMorsel, crate::formats::json::NdjsonWorkerState, projected, cancel_parse
);

#[cfg(feature = "fmt-json")]
impl_morsel_adapter!(
    /// [`MorselSource`] adapter wrapping bounded-RAM [`crate::formats::json::NdjsonReadAtSource`].
    NdjsonReadAtMorselSource, crate::formats::json::NdjsonReadAtSource, 'static,
    crate::formats::json::NdjsonReadAtMorsel, crate::formats::json::NdjsonWorkerState, projected, cancel
);

#[cfg(feature = "fmt-parquet")]
impl_morsel_adapter!(
    /// [`MorselSource`] adapter wrapping [`crate::formats::parquet::ParquetSource`].
    ParquetMorselSource, crate::formats::parquet::ParquetSource, 'static,
    crate::formats::parquet::ParquetMorsel, crate::formats::parquet::ParquetWorkerState, cached, no_cancel
);
