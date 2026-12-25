//! Vectorized SQL window operator with O(1) amortized sliding algorithms and dual parallelism.
//!
//! - Exact integer `SUM` / `COUNT` / `COUNT(*)` use prefix sums (`O(1)` per row).
//! - Floating-point `SUM` / `AVG` use a Two-Stack Sliding Window Aggregator (SWAG) to guarantee
//!   `O(1)` amortized updates with zero floating-point subtraction drift or catastrophic
//!   cancellation.
//! - `MIN` / `MAX` use a monotonic `VecDeque` (`O(1)` amortized per row).
//! - Multi-partition queries radix-partition and evaluate partitions concurrently across
//!   [`Executor::run_parallel`]; large single-partition queries (`>= 16_384` rows) evaluate
//!   bounded `ROWS` frames with preceding halos and unbounded-preceding `ROWS` frames with
//!   two-pass block prefix reductions in parallel.

mod agg;
mod frame;
mod parallel;
mod partition;
mod segtree;

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::{CancelToken, Executor};
use crate::ir::{CmpMode, FrameExclude, FrameKind, NullTreatment, SortKey, WindowOp, WindowSpec};
use crate::model::columnar::{ColumnData, LogicalType, OwnedBatch, VectorBatch};

use super::budget::{
    BudgetPool, MemoryReservation, estimate_batch_untracked_bytes, logical_type_row_width,
};
pub(super) use super::eval_ops::hash_batch_key_cols as hash_partition_row;
use super::pipeline::CollectBatchSink;
use super::sort::{
    cmp_col_non_null, cmp_multi_keys, col_row_is_null, concat_to_owned_batch_parallel,
    is_dense_sorted_parallel, sort_dense_indices, split_dense_owned_batch,
};
use super::{EngineError, check_col, unwrap_dict_type};

use agg::{coerce_lag_lead_default, eval_op_on_partition};
use frame::{bounded_rows_offsets, compute_frame_bounds, compute_peer_bounds, validate_frame};
pub(crate) use parallel::ChunkVecPool;
use parallel::{BOUNDED_BLOCK_ROWS, eval_bounded_block_split, eval_single_partition_parallel};
pub(crate) use partition::{WindowPartitionCollector, eval_window_partitioned_into_sink};

/// Minimum partition size to trigger single-partition parallel block evaluation.
pub(super) const SINGLE_PART_PAR_MIN_ROWS: usize = 16_384;
/// Number of radix hash buckets for multi-partition parallel evaluation.
pub(super) const PARTITION_BUCKETS: usize = 256;

/// Computes the output schema of [`eval_window`] (`input_schema` followed by each [`WindowOp`]).
pub fn window_output_schema(
    input_schema: &[LogicalType],
    spec: &WindowSpec,
) -> Result<Vec<LogicalType>, EngineError> {
    validate_frame(spec.frame)?;
    let n = input_schema.len();
    for &c in &spec.partition_by {
        check_col(c, n)?;
    }
    for k in &spec.order_by {
        check_col(k.col, n)?;
    }

    let mut out: Vec<LogicalType> = input_schema.iter().map(unwrap_dict_type).collect();
    for op in &spec.funcs {
        let ty = match *op {
            WindowOp::RowNumber | WindowOp::Rank | WindowOp::DenseRank | WindowOp::CountStar => {
                LogicalType::Int64
            }
            WindowOp::Count(c) => {
                check_col(c, n)?;
                LogicalType::Int64
            }
            WindowOp::Avg(c) => {
                check_col(c, n)?;
                let _ = sum_output_type(&input_schema[c]).map_err(|_| {
                    EngineError::TypeMismatch("window AVG requires a numeric column")
                })?;
                LogicalType::Float64
            }
            WindowOp::Sum(c) => {
                check_col(c, n)?;
                sum_output_type(&input_schema[c])?
            }
            WindowOp::Min(c)
            | WindowOp::Max(c)
            | WindowOp::FirstValue { col: c, .. }
            | WindowOp::LastValue { col: c, .. }
            | WindowOp::NthValue { col: c, .. } => {
                check_col(c, n)?;
                unwrap_dict_type(&input_schema[c])
            }
            WindowOp::Lag {
                col: c,
                ref default,
                ..
            }
            | WindowOp::Lead {
                col: c,
                ref default,
                ..
            } => {
                check_col(c, n)?;
                let ty = unwrap_dict_type(&input_schema[c]);
                if let Some(def) = default {
                    let _ = coerce_lag_lead_default(&ty, def)?;
                }
                ty
            }
        };
        out.push(ty);
    }
    Ok(out)
}

pub(super) fn sum_output_type(ty: &LogicalType) -> Result<LogicalType, EngineError> {
    match unwrap_dict_type(ty) {
        LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64 => Ok(LogicalType::Decimal {
            precision: 38,
            scale: 0,
        }),
        LogicalType::Decimal { scale, .. } => Ok(LogicalType::Decimal {
            precision: 38,
            scale,
        }),
        LogicalType::Float64 | LogicalType::Variant => Ok(LogicalType::Float64),
        _ => Err(EngineError::TypeMismatch(
            "window SUM requires a numeric column",
        )),
    }
}

#[inline]
pub(super) fn partition_rows_equal(
    batch: &OwnedBatch,
    r_a: usize,
    r_b: usize,
    cols: &[usize],
) -> bool {
    cols.iter().all(|&c| {
        let col = &batch.columns[c];
        let (na, nb) = (col_row_is_null(col, r_a), col_row_is_null(col, r_b));
        na == nb && (na || cmp_col_non_null(col, r_a, r_b) == Ordering::Equal)
    })
}

#[allow(clippy::too_many_arguments)]
fn build_partition_batch(
    combined: &OwnedBatch,
    order: &[u32],
    peer_start: &[usize],
    peer_end: &[usize],
    bounds: &[(usize, usize)],
    frame_kind: FrameKind,
    exclude: FrameExclude,
    cmp_mode: CmpMode,
    funcs: &[WindowOp],
) -> Result<OwnedBatch, EngineError> {
    let n = order.len();
    let mut out_cols = parallel::copy_input_columns_range(combined, Some(order), 0, n);
    out_cols.reserve(funcs.len());

    for op in funcs {
        out_cols.push(eval_op_on_partition(
            combined, order, peer_start, peer_end, bounds, frame_kind, exclude, cmp_mode, op,
        )?);
    }

    Ok(VectorBatch::dense(out_cols, n, 0))
}

/// Evaluates a single partition (`order`, or identity `0..combined.len()` when `None`) directly
/// into `BATCH_SIZE` [`OwnedBatch`]es with sequential `batch_seq` numbering.
///
/// Bounded-`ROWS` partitions whose window span fits within [`BOUNDED_BLOCK_ROWS`] are chunked
/// into cache-friendly halo blocks; wider frames run in a single `O(N)` pass to avoid quadratic
/// halo overlap.
pub(in crate::engine::window) fn build_partition_batches_auto(
    combined: &OwnedBatch,
    order: Option<&[u32]>,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    mut pool: Option<&mut ChunkVecPool>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = order.map_or(combined.len(), <[u32]>::len);
    if n == 0 {
        return Ok(Vec::new());
    }
    let needs_full_partition_ops = spec.funcs.iter().any(|op| {
        matches!(
            op,
            WindowOp::Rank
                | WindowOp::DenseRank
                | WindowOp::Lag {
                    null_treatment: NullTreatment::IgnoreNulls,
                    ..
                }
                | WindowOp::Lead {
                    null_treatment: NullTreatment::IgnoreNulls,
                    ..
                }
        )
    });
    let mut out_batches = if let Some((prec, foll)) = bounded_rows_offsets(spec.frame)
        && !needs_full_partition_ops
    {
        if prec.saturating_add(foll) <= BOUNDED_BLOCK_ROWS {
            let mut batches = Vec::with_capacity(n.div_ceil(crate::model::columnar::BATCH_SIZE));
            let mut start = 0usize;
            while start < n {
                let end = (start + BOUNDED_BLOCK_ROWS).min(n);
                let halo_start = start.saturating_sub(prec);
                let halo_end = end.saturating_add(foll).min(n);
                batches.extend(eval_bounded_block_split(
                    combined,
                    order,
                    start,
                    end,
                    halo_start,
                    halo_end,
                    prec,
                    foll,
                    cmp_mode,
                    &spec.funcs,
                    pool.as_deref_mut(),
                )?);
                start = end;
            }
            batches
        } else {
            eval_bounded_block_split(
                combined,
                order,
                0,
                n,
                0,
                n,
                prec,
                foll,
                cmp_mode,
                &spec.funcs,
                pool,
            )?
        }
    } else {
        let owned_order: Vec<u32>;
        let ord_slice: &[u32] = match order {
            Some(o) => o,
            None => {
                owned_order = (0..n as u32).collect();
                &owned_order
            }
        };
        let needs_peers = matches!(spec.frame.kind, FrameKind::Range | FrameKind::Groups)
            || matches!(spec.frame.exclude, FrameExclude::Group | FrameExclude::Ties)
            || spec
                .funcs
                .iter()
                .any(|op| matches!(op, WindowOp::Rank | WindowOp::DenseRank));
        let (ps, pe) = if needs_peers {
            compute_peer_bounds(combined, ord_slice, &spec.order_by, cmp_mode)
        } else {
            (Vec::new(), Vec::new())
        };
        let bounds =
            compute_frame_bounds(combined, ord_slice, &spec.order_by, spec.frame, &ps, &pe)?;
        let out = build_partition_batch(
            combined,
            ord_slice,
            &ps,
            &pe,
            &bounds,
            spec.frame.kind,
            spec.frame.exclude,
            cmp_mode,
            &spec.funcs,
        )?;
        split_dense_owned_batch(out)
    };
    for (seq, b) in out_batches.iter_mut().enumerate() {
        b.batch_seq = seq as u64;
    }
    Ok(out_batches)
}

#[inline]
fn sort_rows_by_ord_slice<T: Ord + Copy>(vals: &[T], rows: &mut [u32], desc: bool) -> bool {
    let sorted = if desc {
        rows.windows(2)
            .all(|w| vals[w[0] as usize] >= vals[w[1] as usize])
    } else {
        rows.windows(2)
            .all(|w| vals[w[0] as usize] <= vals[w[1] as usize])
    };
    if sorted {
        return true;
    }
    if desc {
        rows.sort_unstable_by_key(|&r| core::cmp::Reverse(vals[r as usize]));
    } else {
        rows.sort_unstable_by_key(|&r| vals[r as usize]);
    }
    false
}

/// Sorts `rows` according to `order_by` and `cmp_mode`, returning `true` iff `rows` was already
/// sorted and left untouched.
pub(super) fn sort_subset_rows(
    batch: &OwnedBatch,
    rows: &mut [u32],
    order_by: &[SortKey],
    cmp_mode: CmpMode,
) -> bool {
    if rows.len() <= 1 || order_by.is_empty() {
        return true;
    }
    // O(K) already-sorted fast path for single non-null FlatI64 / FlatI32 order key.
    if order_by.len() == 1 {
        let key = &order_by[0];
        let col = &batch.columns[key.col];
        if col.is_fast_all_valid() {
            let desc = key.descending;
            match &col.data {
                ColumnData::FlatI64(vals) => return sort_rows_by_ord_slice(vals, rows, desc),
                ColumnData::FlatU64(vals) => return sort_rows_by_ord_slice(vals, rows, desc),
                ColumnData::FlatI32(vals) => return sort_rows_by_ord_slice(vals, rows, desc),
                _ => {}
            }
        }
    }
    rows.sort_unstable_by(|&a, &b| {
        cmp_multi_keys(batch, a as usize, b as usize, order_by, cmp_mode)
    });
    false
}

type WindowSchemas = (Vec<LogicalType>, Vec<LogicalType>);

fn prepare_window_schema(
    batches: &[VectorBatch<'_>],
    spec: &WindowSpec,
    cancel: &dyn CancelToken,
) -> Result<Option<WindowSchemas>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    validate_frame(spec.frame)?;
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(None);
    };
    let in_schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let out_schema = window_output_schema(&in_schema, spec)?;
    Ok(Some((in_schema, out_schema)))
}

/// Evaluates a [`WindowSpec`] over `batches` under `cmp_mode`, returning input columns followed
/// by each window function's result column.
pub fn eval_window(
    batches: &[VectorBatch<'_>],
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let Some((in_schema, _)) = prepare_window_schema(batches, spec, cancel)? else {
        return Ok(Vec::new());
    };
    if spec.partition_by.is_empty() {
        let combined = concat_to_owned_batch_parallel(batches, &in_schema, exec);
        if combined.is_empty() {
            return Ok(Vec::new());
        }
        return eval_single_partition_dispatch(&combined, spec, cmp_mode, exec, cancel);
    }
    let flat_schema: Vec<LogicalType> = in_schema.iter().map(unwrap_dict_type).collect();
    let pool = BudgetPool::new(usize::MAX, None);
    let mut collector = WindowPartitionCollector::new(
        &flat_schema,
        &spec.partition_by,
        0x517c_c1b7_2722_0a95,
        pool.register_default_reservation(),
    );
    for b in batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        collector.push_batch(b, None)?;
    }
    let mut collect = CollectBatchSink::new();
    eval_window_partitioned_into_sink(
        vec![collector],
        spec,
        cmp_mode,
        None,
        exec,
        cancel,
        &mut collect,
    )?;
    Ok(collect.into_batches())
}

/// Evaluates a single-partition [`WindowSpec`] consuming owned input `batches` by value so they
/// are dropped immediately after concatenation and before window output arrays are allocated,
/// enforcing `budget` when provided.
pub(crate) fn eval_window_owned(
    batches: Vec<OwnedBatch>,
    input_reservations: Vec<MemoryReservation>,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let Some((in_schema, out_schema)) = prepare_window_schema(&batches, spec, cancel)? else {
        return Ok(Vec::new());
    };

    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let out_row_w: usize = out_schema
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add);

    // Zero-copy transfer when a single dense, dictionary-free batch arrived: avoids doubling
    // input RAM and avoids double-charging `BudgetPool` while `input_reservations` is still live.
    let single_direct = batches.len() == 1
        && batches[0].sel.is_none()
        && batches[0]
            .columns
            .iter()
            .all(|c| !matches!(c.data, ColumnData::Dictionary { .. }));

    let (combined, _combined_guard, _held_input_res) = if single_direct {
        let mut batches = batches;
        let combined = batches.pop().expect("single batch present");
        (combined, None, input_reservations)
    } else {
        let combined_est: usize = batches
            .iter()
            .map(|b| estimate_batch_untracked_bytes(b).saturating_add(b.tracked_buffer_bytes()))
            .fold(0usize, usize::saturating_add);
        let held_input_bytes: usize = input_reservations
            .iter()
            .map(MemoryReservation::used)
            .fold(0usize, usize::saturating_add);
        // Reserve only the net increase over already-held input reservations when combined fits
        // cleanly, releasing `input_reservations` immediately once `batches` are dropped.
        let combined_guard = if let Some(pool) = budget
            && combined_est > 0
        {
            match pool.reserve(combined_est) {
                Ok(g) => Some(g),
                Err(EngineError::OutOfMemory) if combined_est <= held_input_bytes => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let combined = concat_to_owned_batch_parallel(&batches, &in_schema, exec);
        drop(batches);
        if combined_guard.is_some() {
            drop(input_reservations);
            (combined, combined_guard, Vec::new())
        } else {
            (combined, None, input_reservations)
        }
    };

    let out_est = total_rows.saturating_mul(out_row_w);
    let _out_guard = if let Some(pool) = budget
        && out_est > 0
    {
        Some(pool.reserve(out_est)?)
    } else {
        None
    };

    if combined.is_empty() {
        return Ok(Vec::new());
    }
    eval_single_partition_dispatch(&combined, spec, cmp_mode, exec, cancel)
}

pub(super) fn eval_single_partition_dispatch(
    combined: &OwnedBatch,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = combined.len();
    let use_par = n >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1;
    let already_sorted = spec.order_by.is_empty()
        || is_dense_sorted_parallel(combined, &spec.order_by, cmp_mode, exec);
    let owned_order = (!already_sorted)
        .then(|| sort_dense_indices(combined, &spec.order_by, cmp_mode))
        .transpose()?;
    let ord = owned_order.as_deref();
    if use_par {
        eval_single_partition_parallel(combined, ord, spec, cmp_mode, exec, cancel)
    } else {
        build_partition_batches_auto(combined, ord, spec, cmp_mode, None)
    }
}

#[cfg(test)]
mod tests;
