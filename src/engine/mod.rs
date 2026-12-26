//! Push-based morsel-driven vectorized execution engine (`no_std + alloc`, zero global state).
//!
//! Executes columnar pipelines over [`MorselSource`]s (in-memory batches, CSV, Parquet) using
//! caller-supplied [`crate::host::Executor`], [`crate::host::CancelToken`], [`crate::host::Clock`],
//! and optional [`crate::host::SpillIo`]. Includes vectorized filtering, projection, adaptive
//! hash aggregation with bounded-memory spill/skew fallback, bit-skipping radix sort and TopK,
//! O(1)-amortized sliding window evaluation, and per-operator profiling.

#[cfg(feature = "query-peg")]
pub mod auto;
#[cfg(feature = "query-core")]
mod budget;
#[cfg(feature = "query-core")]
mod coalesce;
#[cfg(feature = "query-core")]
mod eval_ops;
#[cfg(feature = "query-core")]
mod filter;
#[cfg(feature = "query-core")]
mod hash_agg;
#[cfg(feature = "query-core")]
mod hash_join;
#[cfg(feature = "__regex")]
pub(crate) mod iregexp_syntax;
#[cfg(feature = "query-nav")]
pub mod nav;
#[cfg(feature = "query-core")]
pub mod opt;
#[cfg(feature = "query-core")]
mod pipeline;
#[cfg(feature = "query-core")]
mod profile;
#[cfg(feature = "query-core")]
mod project;
#[cfg(feature = "query-core")]
mod radix_partition;
#[cfg(feature = "query-core")]
mod row_store;
#[cfg(feature = "query-core")]
pub(crate) mod sketches;
#[cfg(feature = "query-core")]
mod sort;
#[cfg(feature = "query-core")]
mod spill;
#[cfg(feature = "query-core")]
pub(crate) mod stdlib;
#[cfg(feature = "query-core")]
pub mod vm;
#[cfg(feature = "query-core")]
mod window;

#[cfg(feature = "query-core")]
use alloc::sync::Arc;
#[cfg(feature = "query-core")]
use core::fmt;

#[cfg(feature = "query-core")]
use crate::host::{IoError, SpillIo};
#[cfg(feature = "query-core")]
use crate::model::columnar::LogicalType;

#[cfg(feature = "__columnar")]
pub use crate::model::columnar::{
    BatchSliceSource, DynMorselCursor, DynMorselSource, MorselSource,
};
#[cfg(feature = "query-core")]
#[allow(unused_imports)]
pub(crate) use budget::{
    BUDGET_CHUNK_BYTES, DEFAULT_SPILL_FLOOR_BYTES, MemoryReservation,
    estimate_batch_untracked_bytes,
};
#[cfg(feature = "query-core")]
pub use budget::{BudgetPool, StageCancel};
#[cfg(feature = "query-core")]
pub use coalesce::CoalesceBatches;
#[cfg(feature = "query-core")]
pub(crate) use eval_ops::{OrdScalar, hash_batch_key_cols};
#[cfg(feature = "query-core")]
pub use filter::{
    ErrorMask, ErrorPolicy, EvalErrorCode, apply_filter_arena, eval_expr_arena,
    eval_expr_arena_capturing,
};
#[cfg(feature = "query-core")]
pub use hash_agg::aggregate_batches;
#[cfg(feature = "query-core")]
pub(crate) use hash_agg::aggregate_output_schema;
#[cfg(feature = "query-core")]
pub use hash_join::{
    HashJoinBuildSink, HashJoinProbeOp, HashJoinRightEmitSource, JoinBuildArtifact, JoinStats,
    JoinTableKind, hash_join_batches, sort_merge_join_batches,
};
#[cfg(feature = "query-core")]
#[allow(unused_imports)]
pub(crate) use hash_join::{
    PERFECT_ARRAY_MAX_SPAN, hash_join_batches_into_sink, join_output_schema,
    sort_merge_join_batches_into_sink,
};
#[cfg(feature = "query-core")]
pub use pipeline::{
    ArtifactStore, BatchSink, LimitSink, OpFactory, OpStatus, PipelineGraph, PipelineSink,
    PipelineStage, ProjectOp, PushOperator, Sink, SinkContext, StageArtifact, StageId, VmPushOp,
    WorkerSink, WriterBatchSink,
};
#[cfg(feature = "query-core")]
#[allow(unused_imports)]
pub(crate) use pipeline::{BatchSpool, CollectBatchSink, FilterOp};
#[cfg(feature = "query-core")]
pub use profile::{OperatorProfile, QueryProfile};
#[cfg(feature = "query-core")]
pub use project::{apply_project_arena, project_schema_arena};
#[cfg(feature = "query-core")]
#[allow(unused_imports)]
pub(crate) use radix_partition::{RadixBucket, RadixPartitionStore};
#[cfg(feature = "query-core")]
#[allow(unused_imports)]
pub(crate) use row_store::{ROW_BLOCK_BYTES, RowBlockStore, RowId, RowLayout};
#[cfg(feature = "query-core")]
#[allow(unused_imports)]
pub(crate) use sort::SortCollector;
#[cfg(feature = "query-core")]
pub use sort::{TopKCollector, sort_batches, topk_batches};
#[cfg(feature = "query-core")]
#[allow(unused_imports)]
pub(crate) use spill::{
    BufferedSpillReader, BufferedSpillWriter, SPILL_BLOCK_BYTES, SpillBatchReader,
    SpillBatchWriter, SpillSegment,
};
#[cfg(feature = "query-core")]
pub use window::eval_window;

/// Error returned during vectorized query planning or execution.
#[cfg(feature = "query-core")]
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
    /// Scalar subquery or single join matched more than one row.
    CardinalityViolation(&'static str),
    /// Integer division or modulo by zero under strict SQL semantics.
    DivisionByZero,
    /// Signed integer or decimal arithmetic overflow.
    Overflow,
    /// Format-agnostic error returned by a [`MorselSource`].
    Source(crate::model::SourceError),
}

#[cfg(feature = "query-core")]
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
            Self::CardinalityViolation(msg) => write!(f, "cardinality violation: {msg}"),
            Self::DivisionByZero => f.write_str("division by zero"),
            Self::Overflow => f.write_str("integer arithmetic overflow"),
            Self::Source(e) => fmt::Display::fmt(e, f),
        }
    }
}

#[cfg(feature = "query-core")]
impl core::error::Error for EngineError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Source(e) => Some(e),
            _ => None,
        }
    }
}

#[cfg(feature = "query-core")]
impl From<IoError> for EngineError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

#[cfg(feature = "query-core")]
impl From<crate::model::write::WriteError> for EngineError {
    #[inline]
    fn from(err: crate::model::write::WriteError) -> Self {
        use crate::model::write::WriteError;
        match err {
            WriteError::Io(e) => Self::from(e),
            WriteError::OutOfMemory => Self::OutOfMemory,
            WriteError::UnsupportedValue(msg) => Self::TypeMismatch(msg),
            WriteError::BadOption(msg) => Self::InvalidPlan(msg),
        }
    }
}

#[cfg(feature = "query-core")]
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

/// Configuration parameters for a vectorized [`PipelineGraph`] run.
#[cfg(feature = "query-core")]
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

#[cfg(feature = "query-core")]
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

#[cfg(feature = "query-core")]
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

#[cfg(feature = "query-core")]
#[inline]
pub(crate) fn unwrap_dict_type(ty: &LogicalType) -> LogicalType {
    ty.unwrap_dict().clone()
}

#[cfg(feature = "query-core")]
#[inline]
pub(crate) fn check_col(index: usize, num_columns: usize) -> Result<(), EngineError> {
    if index >= num_columns {
        Err(EngineError::ColumnOutOfBounds { index, num_columns })
    } else {
        Ok(())
    }
}

#[cfg(all(test, feature = "query-core"))]
mod tests {
    use super::*;
    use crate::model::{SourceError, SourceErrorKind};

    #[test]
    fn engine_error_source_delegates_wrapped_errors() {
        let io_err = EngineError::Io(IoError::UnexpectedEof);
        assert!(core::error::Error::source(&io_err).is_some());

        let src_err = EngineError::Source(SourceError::new(
            "parquet",
            SourceErrorKind::Corrupt,
            "bad footer",
        ));
        assert!(core::error::Error::source(&src_err).is_some());

        assert!(core::error::Error::source(&EngineError::DivisionByZero).is_none());
        assert!(core::error::Error::source(&EngineError::OutOfMemory).is_none());
    }
}
