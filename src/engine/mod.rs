//! Push-based morsel-driven vectorized execution engine (`no_std + alloc`, zero global state).
//!
//! Executes columnar pipelines over [`MorselSource`]s (in-memory batches, CSV, Parquet) using
//! caller-supplied [`crate::host::Executor`], [`crate::host::CancelToken`], [`crate::host::Clock`],
//! and optional [`crate::host::SpillIo`]. Includes vectorized filtering, projection, adaptive
//! hash aggregation with bounded-memory spill/skew fallback, bit-skipping radix sort and TopK,
//! O(1)-amortized sliding window evaluation, and per-operator profiling.

mod budget;
mod coalesce;
mod eval_ops;
mod filter;
mod hash_agg;
mod pipeline;
mod profile;
mod project;
mod radix_partition;
mod row_store;
mod sort;
mod source;
mod spill;
pub mod vm;
mod window;

use alloc::sync::Arc;
use core::fmt;

use crate::host::{IoError, SpillIo};
use crate::model::columnar::LogicalType;

pub use budget::{
    BUDGET_CHUNK_BYTES, BudgetPool, DEFAULT_SPILL_FLOOR_BYTES, MemoryReservation, StageCancel,
};
pub use coalesce::CoalesceBatches;
pub use filter::{
    ErrorMask, ErrorPolicy, EvalErrorCode, apply_filter, apply_filter_arena, eval_expr,
    eval_expr_arena, eval_expr_arena_capturing, eval_expr_capturing,
};
pub use hash_agg::{aggregate_batches, aggregate_output_schema};
pub use pipeline::{
    ArtifactStore, BatchSink, BatchSpool, CoalesceOp, CollectBatchSink, DynamicFilterBuilder,
    FilterOp, LimitSink, OpFactory, OpStatus, PipelineGraph, PipelineSink, PipelineStage,
    ProjectOp, PushOperator, Sink, SinkContext, StageArtifact, StageBarrierHook, StageId, VmPushOp,
    WorkerSink,
};
pub use profile::{OperatorProfile, QueryProfile};
pub use project::{apply_project, apply_project_arena, project_schema, project_schema_arena};
pub use row_store::{ROW_BLOCK_BYTES, RowBlockStore, RowId, RowLayout};
pub use sort::{SortCollector, TopKCollector, sort_batches, topk_batches};
#[cfg(feature = "fmt-parquet")]
pub use source::ParquetMorselSource;
pub use source::{BatchSliceSource, DynMorselCursor, DynMorselSource, MorselSource};
#[cfg(feature = "fmt-csv")]
pub use source::{CsvMorselSource, CsvReadAtMorselSource};
#[cfg(feature = "fmt-json")]
pub use source::{NdjsonMorselSource, NdjsonReadAtMorselSource};
pub use spill::{
    BufferedSpillReader, BufferedSpillWriter, SPILL_BLOCK_BYTES, SpillBatchReader,
    SpillBatchWriter, SpillSegment,
};
pub use window::{eval_window, window_output_schema};

/// Error returned during vectorized query planning or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngineError {
    /// Execution exceeded the configured memory budget and could not spill.
    OutOfMemory,
    /// Execution was aborted cooperatively via [`crate::host::CancelToken`].
    Cancelled,
    /// Underlying host I/O or spill failure.
    Io(IoError),
    /// Referenced column index is out of bounds for the active batch schema.
    ColumnOutOfBounds {
        /// Referenced column index.
        index: usize,
        /// Available column count.
        num_columns: usize,
    },
    /// Expression or operator received incompatible operand types.
    TypeMismatch(&'static str),
    /// Invalid or unsupported operator configuration.
    InvalidPlan(&'static str),
    /// Integer division or modulo by zero under strict SQL semantics.
    DivisionByZero,
    /// Signed integer or decimal arithmetic overflow.
    Overflow,
    /// Format-agnostic error returned by a [`MorselSource`].
    Source(crate::model::SourceError),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory => f.write_str("engine memory budget exceeded"),
            Self::Cancelled => f.write_str("query execution cancelled"),
            Self::Io(e) => write!(f, "engine I/O error: {e}"),
            Self::ColumnOutOfBounds { index, num_columns } => write!(
                f,
                "column index {index} out of bounds for schema with {num_columns} columns"
            ),
            Self::TypeMismatch(msg) => write!(f, "type mismatch: {msg}"),
            Self::InvalidPlan(msg) => write!(f, "invalid execution plan: {msg}"),
            Self::DivisionByZero => f.write_str("division by zero"),
            Self::Overflow => f.write_str("integer arithmetic overflow"),
            Self::Source(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl core::error::Error for EngineError {}

impl From<IoError> for EngineError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

impl From<crate::model::SourceError> for EngineError {
    #[inline]
    fn from(err: crate::model::SourceError) -> Self {
        match err.kind {
            crate::model::SourceErrorKind::Cancelled => Self::Cancelled,
            crate::model::SourceErrorKind::OutOfMemory => Self::OutOfMemory,
            crate::model::SourceErrorKind::Io(e) => e.into(),
            _ => Self::Source(err),
        }
    }
}

#[cfg(feature = "fmt-csv")]
impl From<crate::formats::csv::CsvError> for EngineError {
    #[inline]
    fn from(err: crate::formats::csv::CsvError) -> Self {
        crate::model::SourceError::from(err).into()
    }
}

#[cfg(feature = "fmt-parquet")]
impl From<crate::formats::parquet::ParquetError> for EngineError {
    #[inline]
    fn from(err: crate::formats::parquet::ParquetError) -> Self {
        crate::model::SourceError::from(err).into()
    }
}

/// Configuration parameters for a vectorized [`PipelineGraph`] run.
#[derive(Clone)]
pub struct EngineConfig {
    /// Hard memory reservation ceiling in bytes enforced by [`BudgetPool`] when
    /// [`Self::budget_pool`] is `None`.
    pub memory_limit: usize,
    /// Optional external spill storage used when operators exceed memory pressure (when
    /// [`Self::budget_pool`] is `None`).
    pub spill_io: Option<Arc<dyn SpillIo>>,
    /// Optional shared [`BudgetPool`] reused across format readers and this pipeline.
    ///
    /// When `Some`, [`PipelineGraph::execute`] charges operator memory directly to this pool
    /// (using its configured limit and spill backend) instead of constructing a separate per-run
    /// pool.
    pub budget_pool: Option<Arc<BudgetPool>>,
    /// Deterministic 64-bit seed used for hash tables and radix partitioning.
    pub hash_seed: u64,
}

impl fmt::Debug for EngineConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineConfig")
            .field("memory_limit", &self.memory_limit)
            .field("has_spill_io", &self.spill_io.is_some())
            .field("has_budget_pool", &self.budget_pool.is_some())
            .field("hash_seed", &self.hash_seed)
            .finish()
    }
}

impl Default for EngineConfig {
    #[inline]
    fn default() -> Self {
        Self {
            memory_limit: usize::MAX,
            spill_io: None,
            budget_pool: None,
            hash_seed: 0x9e37_79b9_7f4a_7c15,
        }
    }
}

#[inline]
pub(crate) fn unwrap_dict_type(ty: &LogicalType) -> LogicalType {
    match ty {
        LogicalType::Dict { value_type, .. } => (**value_type).clone(),
        other => other.clone(),
    }
}

#[inline]
pub(crate) fn check_col(index: usize, num_columns: usize) -> Result<(), EngineError> {
    if index >= num_columns {
        Err(EngineError::ColumnOutOfBounds { index, num_columns })
    } else {
        Ok(())
    }
}
