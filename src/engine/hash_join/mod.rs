//! Adaptive hash join (`PerfectArrayTable`, `UnchainedTable`, dual-hash `htFull`/`htProj`,
//! Grace `ProbeAndSpill` with `>= 80%` skew horizontal chunk-sliced rounds) and streaming
//! `SortMergeJoin`.

mod merge_join;
mod probe;
mod spill;
mod table;

use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::host::{CancelToken, Executor};
use crate::ir::{JoinKind, JoinSpec};
use crate::model::columnar::{
    BudgetAccount, LogicalType, OwnedBatch, SelectivityGate, VectorBatch,
};

use super::budget::{BudgetPool, logical_type_row_width};
use super::pipeline::{BatchSink, CollectBatchSink};
use super::{EngineError, check_col, unwrap_dict_type};

pub use probe::{HashJoinBuildSink, HashJoinProbeOp, HashJoinRightEmitSource, JoinBuildArtifact};
pub use spill::JoinStats;
pub use table::{JoinTableKind, PERFECT_ARRAY_MAX_SPAN};

/// Computes the output schema for a join over `left_schema` (probe) and `right_schema` (build).
pub fn join_output_schema(
    left_schema: &[LogicalType],
    right_schema: &[LogicalType],
    spec: &JoinSpec,
) -> Result<Vec<LogicalType>, EngineError> {
    if spec.left_keys.is_empty() || spec.left_keys.len() != spec.right_keys.len() {
        return Err(EngineError::InvalidPlan(
            "join keys must be non-empty and have equal arity on left and right",
        ));
    }
    for &lc in &spec.left_keys {
        check_col(lc, left_schema.len())?;
    }
    for &rc in &spec.right_keys {
        check_col(rc, right_schema.len())?;
    }
    let mut out: Vec<LogicalType> = left_schema.iter().map(unwrap_dict_type).collect();
    match spec.kind {
        JoinKind::Semi | JoinKind::Anti => {}
        JoinKind::Mark => out.push(LogicalType::Bool),
        JoinKind::Inner
        | JoinKind::Left
        | JoinKind::Right
        | JoinKind::Full
        | JoinKind::Single
        | JoinKind::LeftDelim
        | JoinKind::RightDelim => {
            out.extend(right_schema.iter().map(unwrap_dict_type));
        }
    }
    Ok(out)
}

/// Executes a hash join directly over in-memory `left_batches` (probe) and `right_batches`
/// (build), automatically switching to Grace `ProbeAndSpill` when build memory exceeds `budget`
/// and [`crate::host::SpillIo`] is attached.
#[allow(clippy::too_many_arguments)]
pub fn hash_join_batches(
    left_batches: &[VectorBatch<'_>],
    left_schema: &[LogicalType],
    right_batches: &[VectorBatch<'_>],
    right_schema: &[LogicalType],
    spec: &JoinSpec,
    budget: &BudgetPool,
    hash_seed: u64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(Vec<OwnedBatch>, JoinStats), EngineError> {
    let mut collect = CollectBatchSink::new();
    let stats = hash_join_batches_into_sink(
        left_batches,
        left_schema,
        right_batches,
        right_schema,
        spec,
        budget,
        hash_seed,
        exec,
        cancel,
        &mut collect,
    )?;
    Ok((collect.into_batches(), stats))
}

/// Streaming variant of [`hash_join_batches`] pushing output batches directly into `sink`.
#[allow(clippy::too_many_arguments)]
pub fn hash_join_batches_into_sink(
    left_batches: &[VectorBatch<'_>],
    left_schema: &[LogicalType],
    right_batches: &[VectorBatch<'_>],
    right_schema: &[LogicalType],
    spec: &JoinSpec,
    budget: &BudgetPool,
    hash_seed: u64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<JoinStats, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let _ = join_output_schema(left_schema, right_schema, spec)?;

    let build_rows: usize = right_batches.iter().map(VectorBatch::len).sum();
    let right_row_w: usize = right_schema
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add)
        .max(8);
    let est_build_bytes = build_rows
        .saturating_mul(right_row_w + 24)
        .saturating_add(build_rows.next_power_of_two().max(64) * 8);

    // Switch to Grace `ProbeAndSpill` when build side would exceed 60% of budget AND spill I/O
    // is configured (supports all join kinds except multi-key or residual Mark which require
    // cross-partition 3VL evaluation over full build state).
    let can_grace = budget.spill_io().is_some()
        && !(spec.kind == JoinKind::Mark
            && (spec.left_keys.len() > 1 || spec.residual_expr.is_some()));
    let threshold = (budget.limit() / 5).saturating_mul(3);
    if can_grace && build_rows > 0 && est_build_bytes > threshold {
        return spill::execute_grace_probe_and_spill(
            left_batches,
            left_schema,
            right_batches,
            right_schema,
            spec,
            budget,
            hash_seed,
            exec,
            cancel,
            sink,
        );
    }

    let artifact = JoinBuildArtifact::build_from_batches(
        right_batches,
        right_schema,
        spec,
        hash_seed,
        budget,
        Some(exec),
    )?;
    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        (budget.limit() >= 4096).then(|| Arc::new(budget.clone()) as Arc<dyn BudgetAccount>);
    let flat_left: Vec<LogicalType> = left_schema.iter().map(unwrap_dict_type).collect();
    let mut gate = SelectivityGate::new();
    let mut out_q = VecDeque::new();
    let mut seq = 0u64;

    for pb in left_batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        probe::probe_batch_into_chunks(
            &artifact,
            pb,
            &mut gate,
            &mut seq,
            budget_acct.as_ref(),
            &mut out_q,
        )?;
        while let Some(ob) = out_q.pop_front() {
            sink.push_batch(ob)?;
        }
    }

    for ub in probe::collect_unmatched_build_batches(
        &artifact,
        &flat_left,
        &mut seq,
        budget_acct.as_ref(),
    )? {
        sink.push_batch(ub)?;
    }
    Ok(JoinStats {
        resident_partitions: 1,
        ..Default::default()
    })
}

/// Executes a streaming sort-merge join over pre-sorted `left_batches` and `right_batches`
/// (sorted ascending, nulls last on `spec.left_keys` / `spec.right_keys`).
pub fn sort_merge_join_batches(
    left_batches: &[VectorBatch<'_>],
    left_schema: &[LogicalType],
    right_batches: &[VectorBatch<'_>],
    right_schema: &[LogicalType],
    spec: &JoinSpec,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let mut collect = CollectBatchSink::new();
    sort_merge_join_batches_into_sink(
        left_batches,
        left_schema,
        right_batches,
        right_schema,
        spec,
        cancel,
        &mut collect,
    )?;
    Ok(collect.into_batches())
}

/// Streaming variant of [`sort_merge_join_batches`] pushing output batches directly into `sink`.
pub fn sort_merge_join_batches_into_sink(
    left_batches: &[VectorBatch<'_>],
    left_schema: &[LogicalType],
    right_batches: &[VectorBatch<'_>],
    right_schema: &[LogicalType],
    spec: &JoinSpec,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let _ = join_output_schema(left_schema, right_schema, spec)?;
    merge_join::execute_sort_merge_join(
        left_batches,
        left_schema,
        right_batches,
        right_schema,
        spec,
        cancel,
        sink,
    )
}
