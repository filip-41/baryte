//! Lock-free morsel source abstraction and adapters for in-memory batches, CSV, and Parquet.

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
    ///
    /// Returns `Ok(true)` when `out` contains at least one active row, or `Ok(false)` when
    /// `morsel` is exhausted.
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError>;
}

/// In-memory [`MorselSource`] streaming an existing slice of [`VectorBatch`]es into worker output
/// batches (cloning column vectors while sharing owned backing buffers via `Arc`).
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

    /// Creates a source over `batches`, inferring the schema from the first batch (or empty if
    /// `batches` is empty).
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
        if idx < self.batches.len() {
            Some(Some(idx))
        } else {
            None
        }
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

/// [`MorselSource`] adapter wrapping [`crate::formats::csv::CsvSource`].
#[cfg(feature = "fmt-csv")]
pub struct CsvMorselSource<'src> {
    inner: crate::formats::csv::CsvSource<'src>,
}

#[cfg(feature = "fmt-csv")]
impl<'src> CsvMorselSource<'src> {
    /// Wraps a constructed [`crate::formats::csv::CsvSource`].
    #[inline]
    #[must_use]
    pub const fn new(inner: crate::formats::csv::CsvSource<'src>) -> Self {
        Self { inner }
    }

    /// Returns a reference to the underlying [`crate::formats::csv::CsvSource`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &crate::formats::csv::CsvSource<'src> {
        &self.inner
    }
}

#[cfg(feature = "fmt-csv")]
impl<'src> MorselSource<'src> for CsvMorselSource<'src> {
    type Morsel = crate::formats::csv::CsvMorsel;
    type WorkerState = crate::formats::csv::CsvWorkerState;

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        self.inner.projected_types()
    }

    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.inner.num_morsels().max(1)
    }

    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        self.inner.claim_morsel()
    }

    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        self.inner.new_worker_state()
    }

    #[inline]
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        self.inner
            .next_batch(morsel, state, out)
            .map_err(Into::into)
    }
}

/// [`MorselSource`] adapter wrapping bounded-RAM streaming [`crate::formats::csv::CsvReadAtSource`].
#[cfg(feature = "fmt-csv")]
pub struct CsvReadAtMorselSource {
    inner: crate::formats::csv::CsvReadAtSource,
}

#[cfg(feature = "fmt-csv")]
impl CsvReadAtMorselSource {
    /// Wraps a constructed [`crate::formats::csv::CsvReadAtSource`].
    #[inline]
    #[must_use]
    pub const fn new(inner: crate::formats::csv::CsvReadAtSource) -> Self {
        Self { inner }
    }

    /// Returns a reference to the underlying [`crate::formats::csv::CsvReadAtSource`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &crate::formats::csv::CsvReadAtSource {
        &self.inner
    }
}

#[cfg(feature = "fmt-csv")]
impl MorselSource<'static> for CsvReadAtMorselSource {
    type Morsel = crate::formats::csv::CsvReadAtMorsel;
    type WorkerState = crate::formats::csv::CsvReadAtWorkerState;

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        self.inner.projected_types()
    }

    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.inner.num_morsels().max(1)
    }

    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        self.inner.claim_morsel()
    }

    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        self.inner.new_worker_state()
    }

    #[inline]
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError> {
        self.inner
            .next_batch(morsel, state, out, cancel)
            .map_err(Into::into)
    }
}

/// [`MorselSource`] adapter wrapping [`crate::formats::parquet::ParquetSource`].
#[cfg(feature = "fmt-parquet")]
pub struct ParquetMorselSource {
    inner: crate::formats::parquet::ParquetSource,
    schema: Vec<LogicalType>,
}

#[cfg(feature = "fmt-parquet")]
impl ParquetMorselSource {
    /// Wraps a constructed [`crate::formats::parquet::ParquetSource`].
    #[must_use]
    pub fn new(inner: crate::formats::parquet::ParquetSource) -> Self {
        let schema = inner.logical_schema();
        Self { inner, schema }
    }

    /// Returns a reference to the underlying [`crate::formats::parquet::ParquetSource`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &crate::formats::parquet::ParquetSource {
        &self.inner
    }
}

#[cfg(feature = "fmt-parquet")]
impl MorselSource<'static> for ParquetMorselSource {
    type Morsel = crate::formats::parquet::ParquetMorsel;
    type WorkerState = crate::formats::parquet::ParquetWorkerState;

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.schema
    }

    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.inner.num_morsels().max(1)
    }

    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        self.inner.claim_morsel()
    }

    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        self.inner.new_worker_state()
    }

    #[inline]
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        self.inner
            .next_batch(morsel, state, out)
            .map_err(Into::into)
    }
}
