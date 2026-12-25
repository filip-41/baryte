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
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{CmpMode, FrameExclude, FrameKind, NullTreatment, SortKey, WindowOp, WindowSpec};
use crate::model::columnar::hash::hash_i64;
use crate::model::columnar::{ColumnData, LogicalType, OwnedBatch, VectorBatch};

use super::budget::{
    BudgetPool, MemoryReservation, estimate_batch_untracked_bytes, logical_type_row_width,
};
pub(super) use super::eval_ops::hash_batch_key_cols as hash_partition_row;
use super::sort::{
    cmp_col_non_null, cmp_multi_keys, col_row_is_null, concat_to_owned_batch_parallel,
    is_dense_sorted_parallel, sort_dense_indices, split_dense_owned_batch,
};
use super::{EngineError, check_col, unwrap_dict_type};

use agg::{coerce_lag_lead_default, eval_op_on_partition};
use frame::{bounded_rows_offsets, compute_frame_bounds, compute_peer_bounds, validate_frame};
pub(crate) use parallel::ChunkVecPool;
use parallel::{BOUNDED_BLOCK_ROWS, eval_bounded_block_split, eval_single_partition_parallel};
use partition::BucketGroupIndex;
pub(crate) use partition::{WindowPartitionCollector, eval_window_partitioned_into_sink};

/// Minimum partition size to trigger single-partition parallel block evaluation.
pub(super) const SINGLE_PART_PAR_MIN_ROWS: usize = 16_384;
/// Number of radix hash buckets for multi-partition parallel evaluation.
pub(super) const PARTITION_BUCKETS: usize = 256;
/// Right-shift extracting the bucket index (`0..PARTITION_BUCKETS`) from a 64-bit hash.
pub(super) const PARTITION_BUCKET_SHIFT: u32 = 56;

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

    Ok(VectorBatch {
        columns: out_cols,
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    })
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

/// Evaluates a [`WindowSpec`] over `batches` under `cmp_mode`, returning input columns followed
/// by each window function's result column.
pub fn eval_window(
    batches: &[VectorBatch<'_>],
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    validate_frame(spec.frame)?;
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(Vec::new());
    };
    let in_schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let _out_schema = window_output_schema(&in_schema, spec)?;

    let combined = concat_to_owned_batch_parallel(batches, &in_schema, exec);
    eval_window_combined(combined, spec, cmp_mode, None, exec, cancel)
}

/// Evaluates a [`WindowSpec`] consuming owned input `batches` by value so they are dropped
/// immediately after concatenation and before window output arrays are allocated, enforcing
/// `budget` when provided.
pub(crate) fn eval_window_owned(
    batches: Vec<OwnedBatch>,
    input_reservations: Vec<MemoryReservation>,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    validate_frame(spec.frame)?;
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(Vec::new());
    };
    let in_schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let out_schema = window_output_schema(&in_schema, spec)?;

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

    eval_window_combined(combined, spec, cmp_mode, budget, exec, cancel)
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

fn eval_window_combined(
    combined: OwnedBatch,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = combined.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if spec.partition_by.is_empty() {
        return eval_single_partition_dispatch(&combined, spec, cmp_mode, exec, cancel);
    }

    let seed = 0x517c_c1b7_2722_0a95u64;
    let scatter_workers = if n >= 65_536 && exec.parallelism() > 1 {
        exec.parallelism().min(n / 16_384).max(1)
    } else {
        1
    };
    let single_i64_part_col = (spec.partition_by.len() == 1
        && combined.columns[spec.partition_by[0]].is_fast_all_valid()
        && matches!(
            combined.columns[spec.partition_by[0]].data,
            ColumnData::FlatI64(_)
        ))
    .then(|| spec.partition_by[0]);

    let scatter_range = |lo: usize, hi: usize| -> Vec<Vec<(u64, u32)>> {
        let mut local: Vec<Vec<(u64, u32)>> = (0..PARTITION_BUCKETS).map(|_| Vec::new()).collect();
        if lo >= hi {
            return local;
        }
        if let Some(p_col) = single_i64_part_col
            && let ColumnData::FlatI64(vals) = &combined.columns[p_col].data
        {
            for (r, &k) in vals.iter().enumerate().take(hi).skip(lo) {
                local[(hash_i64(k, seed) >> PARTITION_BUCKET_SHIFT) as usize]
                    .push((k as u64, r as u32));
            }
        } else {
            for r in lo..hi {
                let h = hash_partition_row(&combined, r, &spec.partition_by, seed);
                local[(h >> PARTITION_BUCKET_SHIFT) as usize].push((h, r as u32));
            }
        }
        local
    };

    let worker_buckets: Vec<Vec<Vec<(u64, u32)>>> = if scatter_workers <= 1 {
        vec![scatter_range(0, n)]
    } else {
        let slots = SyncLock::new((0..scatter_workers).map(|_| None).collect::<Vec<_>>());
        exec.run_parallel(scatter_workers, &|wid, active| {
            let chunk = n.div_ceil(active);
            let local = scatter_range(wid * chunk, ((wid + 1) * chunk).min(n));
            slots.with(|all| all[wid] = Some(local));
        });
        slots.into_inner().into_iter().flatten().collect()
    };

    let non_empty_buckets: Vec<usize> = (0..PARTITION_BUCKETS)
        .filter(|&b_id| worker_buckets.iter().any(|wb| !wb[b_id].is_empty()))
        .collect();

    if non_empty_buckets.len() == 1 && n >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1 {
        let b_id = non_empty_buckets[0];
        let first_r = worker_buckets
            .iter()
            .find_map(|wb| wb[b_id].first().map(|&(_, r)| r as usize))
            .unwrap_or(0);
        if worker_buckets.iter().all(|wb| {
            wb[b_id].iter().all(|&(_, r)| {
                partition_rows_equal(&combined, first_r, r as usize, &spec.partition_by)
            })
        }) {
            return eval_single_partition_dispatch(&combined, spec, cmp_mode, exec, cancel);
        }
    }

    let num_active = non_empty_buckets.len();
    let raw_workers = exec.parallelism().min(num_active).max(1);
    let workers = budget.map_or(raw_workers, |b| {
        b.recommended_workers_with_floor(raw_workers, 256 * 1024)
    });

    let eval_bucket = |slot: usize| -> Result<Vec<OwnedBatch>, EngineError> {
        let b_id = non_empty_buckets[slot];
        let mut grouper = BucketGroupIndex::new(seed);
        for wb in &worker_buckets {
            for &(key, r) in &wb[b_id] {
                if single_i64_part_col.is_some() {
                    grouper.push_i64(key, r);
                } else {
                    grouper.push_general(&combined, &spec.partition_by, key, r);
                }
            }
        }
        let mut bucket_batches = Vec::new();
        for (_, mut rows) in grouper.into_groups() {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            sort_subset_rows(&combined, &mut rows, &spec.order_by, cmp_mode);
            bucket_batches.extend(build_partition_batches_auto(
                &combined,
                Some(&rows),
                spec,
                cmp_mode,
                None,
            )?);
        }
        Ok(bucket_batches)
    };

    let mut all = Vec::new();
    if workers <= 1 {
        for slot in 0..num_active {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            all.extend(eval_bucket(slot)?);
        }
    } else {
        let results = SyncLock::new((0..num_active).map(|_| None).collect::<Vec<_>>());
        let next_idx = AtomicUsize::new(0);
        exec.run_parallel(workers, &|_, _| loop {
            if cancel.is_cancelled() {
                break;
            }
            let slot = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
            if slot >= num_active {
                break;
            }
            results.with(|out| out[slot] = Some(eval_bucket(slot)));
        });
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        for res in results.into_inner().into_iter().flatten() {
            all.extend(res?);
        }
    }
    for (seq, b) in all.iter_mut().enumerate() {
        b.batch_seq = seq as u64;
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel};
    use crate::ir::{FrameBound, WindowFrame};
    use crate::model::columnar::hash::f64_to_sortable_u64;
    use crate::model::columnar::{ColumnVector, ScalarValue, ValidityBitmap, VariantRef};
    use alloc::boxed::Box;

    #[test]
    fn swag_float_sum_has_zero_catastrophic_cancellation() {
        let mut batch =
            VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], 8);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[1, 2, 3, 4, 5]);
        }
        if let ColumnData::FlatF64(v) = &mut batch.columns[1].data {
            v.extend_from_slice(&[1e16, 1.0, 2.0, 3.0, 4.0]);
        }
        batch.raw_len = 5;

        let spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![
                WindowOp::Sum(1),
                WindowOp::Avg(1),
                WindowOp::Min(1),
                WindowOp::Max(1),
            ],
        );

        let out = eval_window(
            &[batch],
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].columns[2].slice_row_scalar(3),
            ScalarValue::Float64(6.0)
        );
        assert_eq!(
            out[0].columns[3].slice_row_scalar(3),
            ScalarValue::Float64(2.0)
        );
        assert_eq!(
            out[0].columns[4].slice_row_scalar(3),
            ScalarValue::Float64(1.0)
        );
        assert_eq!(
            out[0].columns[5].slice_row_scalar(3),
            ScalarValue::Float64(3.0)
        );
        assert_eq!(
            out[0].columns[2].slice_row_scalar(4),
            ScalarValue::Float64(9.0)
        );
    }

    #[test]
    fn range_frame_and_ranking_and_lag_lead() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Int64], 8);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[1, 1, 1, 1, 2, 2]);
        }
        if let ColumnData::FlatI64(v) = &mut batch.columns[1].data {
            v.extend_from_slice(&[10, 10, 12, 20, 5, 8]);
        }
        batch.raw_len = 6;

        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Range,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![
                WindowOp::RowNumber,
                WindowOp::Rank,
                WindowOp::DenseRank,
                WindowOp::Sum(1),
                WindowOp::Lag {
                    col: 1,
                    offset: 1,
                    default: Some(ScalarValue::Int64(-1)),
                    null_treatment: crate::ir::NullTreatment::RespectNulls,
                },
                WindowOp::Lead {
                    col: 1,
                    offset: 1,
                    default: None,
                    null_treatment: crate::ir::NullTreatment::RespectNulls,
                },
            ],
        );

        let out = eval_window(
            &[batch],
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let mut rows = Vec::new();
        for b in &out {
            for r in 0..b.len() {
                rows.push((
                    b.columns[0].slice_row_scalar(r),
                    b.columns[1].slice_row_scalar(r),
                    b.columns[2].slice_row_scalar(r),
                    b.columns[3].slice_row_scalar(r),
                    b.columns[4].slice_row_scalar(r),
                    b.columns[5].slice_row_scalar(r),
                    b.columns[6].slice_row_scalar(r),
                    b.columns[7].slice_row_scalar(r),
                ));
            }
        }
        rows.sort_by_key(|r| match (&r.0, &r.2) {
            (ScalarValue::Int64(p), ScalarValue::Int64(rn)) => (*p, *rn),
            _ => (0, 0),
        });
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[0].2, ScalarValue::Int64(1));
        assert_eq!(rows[0].3, ScalarValue::Int64(1));
        assert_eq!(rows[0].4, ScalarValue::Int64(1));
        assert_eq!(rows[0].5, ScalarValue::Int128(20));
        assert_eq!(rows[0].6, ScalarValue::Int64(-1));
        assert_eq!(rows[0].7, ScalarValue::Int64(10));
        assert_eq!(rows[2].2, ScalarValue::Int64(3));
        assert_eq!(rows[2].3, ScalarValue::Int64(3));
        assert_eq!(rows[2].4, ScalarValue::Int64(2));
        assert_eq!(rows[2].5, ScalarValue::Int128(32));
        assert_eq!(rows[3].5, ScalarValue::Int128(20));
        assert_eq!(rows[3].7, ScalarValue::Null);
    }

    #[test]
    fn bounded_rows_f64_minmax_nan_parity_with_general() {
        for vals in [
            vec![10.0, f64::NAN, f64::NAN],
            vec![f64::NAN, 5.0],
            vec![f64::NAN, f64::NAN],
        ] {
            let n = vals.len();
            let mut batch =
                VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], n);
            if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
                v.extend(0..n as i64);
            }
            if let ColumnData::FlatF64(v) = &mut batch.columns[1].data {
                v.extend_from_slice(&vals);
            }
            batch.raw_len = n;

            let direct_spec = WindowSpec::new(
                Vec::new(),
                vec![SortKey::asc(0)],
                WindowFrame {
                    kind: FrameKind::Rows,
                    start: FrameBound::Preceding(1),
                    end: FrameBound::CurrentRow,
                    exclude: crate::ir::FrameExclude::NoOthers,
                },
                vec![WindowOp::Min(1), WindowOp::Max(1)],
            );
            // Including `WindowOp::Rank` forces the general `eval_framed_minmax` path.
            let general_spec = WindowSpec {
                funcs: vec![WindowOp::Rank, WindowOp::Min(1), WindowOp::Max(1)],
                ..direct_spec.clone()
            };

            let direct = eval_window(
                &[batch.clone()],
                &direct_spec,
                CmpMode::Sql3vl,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            let general = eval_window(
                &[batch],
                &general_spec,
                CmpMode::Sql3vl,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();

            for i in 0..n {
                let d_min = direct[0].columns[2].slice_row_scalar(i);
                let g_min = general[0].columns[3].slice_row_scalar(i);
                let d_max = direct[0].columns[3].slice_row_scalar(i);
                let g_max = general[0].columns[4].slice_row_scalar(i);
                match (d_min, g_min) {
                    (ScalarValue::Float64(a), ScalarValue::Float64(b)) => {
                        assert_eq!(
                            f64_to_sortable_u64(a),
                            f64_to_sortable_u64(b),
                            "min row {i}"
                        );
                    }
                    other => panic!("unexpected min: {other:?}"),
                }
                match (d_max, g_max) {
                    (ScalarValue::Float64(a), ScalarValue::Float64(b)) => {
                        assert_eq!(
                            f64_to_sortable_u64(a),
                            f64_to_sortable_u64(b),
                            "max row {i}"
                        );
                    }
                    other => panic!("unexpected max: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn range_offset_frame_with_nan_in_order_by_asc_and_desc() {
        let mut batch =
            VectorBatch::new_with_schema(&[LogicalType::Float64, LogicalType::Int64], 8);
        if let ColumnData::FlatF64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[f64::NAN, f64::NAN, 1.0, 2.0, 3.0]);
        }
        if let ColumnData::FlatI64(v) = &mut batch.columns[1].data {
            v.extend_from_slice(&[10, 20, 1, 2, 3]);
        }
        batch.raw_len = 5;

        for descending in [false, true] {
            let spec = WindowSpec::new(
                Vec::new(),
                vec![SortKey {
                    col: 0,
                    descending,
                    nulls_first: false,
                }],
                WindowFrame {
                    kind: FrameKind::Range,
                    start: FrameBound::Preceding(1),
                    end: FrameBound::Following(1),
                    exclude: crate::ir::FrameExclude::NoOthers,
                },
                vec![WindowOp::CountStar, WindowOp::Sum(1)],
            );
            let out = eval_window(
                core::slice::from_ref(&batch),
                &spec,
                CmpMode::Sql3vl,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            let b = &out[0];
            let mut got = Vec::new();
            for r in 0..b.len() {
                let ScalarValue::Float64(x) = b.columns[0].slice_row_scalar(r) else {
                    panic!("expected f64");
                };
                let ScalarValue::Int64(cnt) = b.columns[2].slice_row_scalar(r) else {
                    panic!("expected count");
                };
                let ScalarValue::Int128(sum) = b.columns[3].slice_row_scalar(r) else {
                    panic!("expected sum");
                };
                got.push((x.is_nan(), if x.is_nan() { 0 } else { x as i64 }, cnt, sum));
            }
            got.sort_by_key(|&(is_nan, v, _, _)| (is_nan, v));
            assert_eq!(
                got,
                vec![
                    (false, 1, 2, 3),
                    (false, 2, 3, 6),
                    (false, 3, 2, 5),
                    (true, 0, 2, 30),
                    (true, 0, 2, 30),
                ],
                "descending={descending}"
            );
        }
    }

    #[test]
    fn frame_bounds_reject_negative_and_handle_i64_max_safely() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[10, 20, 30]);
        }
        batch.raw_len = 3;

        // Negative Preceding(-1) must fail cleanly with InvalidPlan.
        let neg_spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(-1),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::CountStar],
        );
        assert!(matches!(
            eval_window(
                &[batch.clone()],
                &neg_spec,
                CmpMode::Sql3vl,
                &InlineExecutor,
                &NeverCancel
            ),
            Err(EngineError::InvalidPlan(_))
        ));

        // Following(i64::MAX) must saturate cleanly without overflow or truncation.
        let max_spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::CurrentRow,
                end: FrameBound::Following(i64::MAX),
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::CountStar, WindowOp::Sum(0)],
        );
        let out = eval_window(
            &[batch],
            &max_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(out[0].columns[1].slice_row_scalar(0), ScalarValue::Int64(3));
        assert_eq!(
            out[0].columns[2].slice_row_scalar(0),
            ScalarValue::Int128(60)
        );

        // Window SUM(Date32) must be rejected by schema validation.
        let date_spec = WindowSpec::new(
            Vec::new(),
            Vec::new(),
            WindowFrame::default(),
            vec![WindowOp::Sum(0)],
        );
        assert!(matches!(
            window_output_schema(&[LogicalType::Date32], &date_spec),
            Err(EngineError::TypeMismatch(_))
        ));
    }

    #[test]
    fn streaming_window_partition_collector_nulls_strings_and_high_card_parity() {
        use alloc::format;

        let schema = [LogicalType::Utf8, LogicalType::Int64, LogicalType::Float64];
        let mut batch = VectorBatch::new_with_schema(&schema, 128);
        let mut arena = Vec::new();
        let mut val_bm = ValidityBitmap::all_valid(128);
        for i in 0..128usize {
            let key = format!("partition_key_long_{:03}", i % 40);
            if let ColumnData::StringView { views: v, .. } = &mut batch.columns[0].data {
                let off = arena.len() as u32;
                arena.extend_from_slice(key.as_bytes());
                v.push(crate::model::columnar::StringView::new_outline(
                    key.as_bytes(),
                    0,
                    off,
                ));
            }
            if let ColumnData::FlatI64(v) = &mut batch.columns[1].data {
                v.push((128 - i) as i64);
            }
            if let ColumnData::FlatF64(v) = &mut batch.columns[2].data {
                if i % 9 == 0 {
                    val_bm.set_null(i);
                    v.push(0.0);
                } else {
                    v.push((i as f64) * 1.5);
                }
            }
        }
        batch.columns[2].set_arrow_validity(Some(val_bm));
        if let ColumnData::StringView { buffers, .. } = &mut batch.columns[0].data {
            let _ = buffers.push(crate::model::columnar::BufferBacking::from_vec(arena));
        }
        batch.raw_len = 128;

        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::Sum(2), WindowOp::Min(2), WindowOp::RowNumber],
        );

        let ref_out = eval_window(
            &[batch.clone()],
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let budget = BudgetPool::new(usize::MAX, None);
        let mut col = WindowPartitionCollector::new(
            &schema,
            &spec.partition_by,
            0x1234_5678,
            budget.register_reservation(256 * 1024),
        );
        col.push_batch(&batch, None).unwrap();
        let mut sink = crate::engine::CollectBatchSink::new();
        eval_window_partitioned_into_sink(
            vec![col],
            &spec,
            CmpMode::Sql3vl,
            None,
            &InlineExecutor,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        let streamed_out = sink.into_batches();

        let collect = |bs: &[OwnedBatch]| {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    rows.push((
                        b.columns[0].slice_row_scalar(r),
                        b.columns[1].slice_row_scalar(r),
                        b.columns[2].slice_row_scalar(r),
                        b.columns[3].slice_row_scalar(r),
                        b.columns[4].slice_row_scalar(r),
                        b.columns[5].slice_row_scalar(r),
                    ));
                }
            }
            rows.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
            rows
        };
        assert_eq!(collect(&streamed_out), collect(&ref_out));
    }

    #[test]
    fn mixed_batch_stream_window_partition_hash_parity_via_pipeline() {
        use crate::engine::{BatchSliceSource, PipelineGraph, Sink};
        use crate::host::NoopClock;
        use alloc::boxed::Box;
        use alloc::format;

        let schema = [LogicalType::Int64, LogicalType::Int64, LogicalType::Float64];

        // Batch 0: flat non-null unfiltered Int64 partition key (fast path).
        let mut b0 = VectorBatch::new_with_schema(&schema, 4);
        if let ColumnData::FlatI64(v) = &mut b0.columns[0].data {
            v.extend_from_slice(&[10, 20, 30, 10]);
        }
        if let ColumnData::FlatI64(v) = &mut b0.columns[1].data {
            v.extend_from_slice(&[1, 1, 1, 2]);
        }
        if let ColumnData::FlatF64(v) = &mut b0.columns[2].data {
            v.extend_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        }
        b0.raw_len = 4;

        // Batch 1: nullable Int64 partition key with `validity: Some` (fallback path).
        let mut b1 = VectorBatch::new_with_schema(&schema, 4);
        if let ColumnData::FlatI64(v) = &mut b1.columns[0].data {
            v.extend_from_slice(&[10, 0, 20, 0]);
        }
        let mut bm1 = ValidityBitmap::all_valid(4);
        bm1.set_null(1);
        bm1.set_null(3);
        b1.columns[0].set_arrow_validity(Some(bm1));
        if let ColumnData::FlatI64(v) = &mut b1.columns[1].data {
            v.extend_from_slice(&[3, 1, 2, 2]);
        }
        if let ColumnData::FlatF64(v) = &mut b1.columns[2].data {
            v.extend_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        }
        b1.raw_len = 4;

        // Batch 2: filtered batch with `sel: Some` (fallback path).
        let mut b2 = VectorBatch::new_with_schema(&schema, 4);
        if let ColumnData::FlatI64(v) = &mut b2.columns[0].data {
            v.extend_from_slice(&[99, 20, 30, 99]);
        }
        if let ColumnData::FlatI64(v) = &mut b2.columns[1].data {
            v.extend_from_slice(&[99, 3, 2, 99]);
        }
        if let ColumnData::FlatF64(v) = &mut b2.columns[2].data {
            v.extend_from_slice(&[99.0, 9.0, 10.0, 99.0]);
        }
        b2.raw_len = 4;
        b2.sel = Some(vec![1, 2]);

        // Batch 3: Dictionary-encoded Int64 partition key (fallback path).
        let dict_vals =
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 30]));
        let b3 = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    LogicalType::Dict {
                        key_bits: 32,
                        value_type: Box::new(LogicalType::Int64),
                    },
                    ColumnData::Dictionary {
                        keys: crate::model::columnar::DictKeys::U32(vec![0, 2, 1]),
                        values: alloc::sync::Arc::new(dict_vals),
                    },
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![4, 3, 4])),
                ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(vec![11.0, 12.0, 13.0]),
                ),
            ],
            sel: None,
            raw_len: 3,
            batch_seq: 3,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let batches = vec![b0, b1, b2, b3];
        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![
                WindowOp::RowNumber,
                WindowOp::Sum(2),
                WindowOp::Lag {
                    col: 2,
                    offset: 1,
                    default: None,
                    null_treatment: crate::ir::NullTreatment::RespectNulls,
                },
            ],
        );

        let ref_out = eval_window(
            &batches,
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let source = BatchSliceSource::new(schema.to_vec(), &batches);
        let pipe = PipelineGraph::new().with_sink(Sink::Window(spec));
        let (pipe_out, _) = pipe
            .execute(&source, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();

        for (seq, b) in pipe_out.iter().enumerate() {
            assert_eq!(b.batch_seq, seq as u64);
        }

        let collect = |bs: &[OwnedBatch]| {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    rows.push((
                        b.columns[0].slice_row_scalar(r),
                        b.columns[1].slice_row_scalar(r),
                        b.columns[2].slice_row_scalar(r),
                        b.columns[3].slice_row_scalar(r),
                        b.columns[4].slice_row_scalar(r),
                        b.columns[5].slice_row_scalar(r),
                    ));
                }
            }
            rows.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
            rows
        };
        assert_eq!(collect(&pipe_out), collect(&ref_out));
    }

    #[test]
    fn huge_bounded_rows_offsets_linear_and_monotonic_batch_seq() {
        let n = if cfg!(miri) { 128usize } else { 70_000usize };
        let mut batch =
            VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], n);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend(0..n as i64);
        }
        if let ColumnData::FlatF64(v) = &mut batch.columns[1].data {
            v.extend((0..n).map(|_| 1.0));
        }
        batch.raw_len = n;

        // `ROWS BETWEEN 10000000 PRECEDING AND CURRENT ROW` (exceeds BOUNDED_BLOCK_ROWS).
        let spec_prec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(10_000_000),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![
                WindowOp::Sum(1),
                WindowOp::Lag {
                    col: 1,
                    offset: 1,
                    default: None,
                    null_treatment: crate::ir::NullTreatment::RespectNulls,
                },
            ],
        );
        let out_prec = eval_window(
            &[batch.clone()],
            &spec_prec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let mut seen = 0usize;
        for (seq, b) in out_prec.iter().enumerate() {
            assert_eq!(b.batch_seq, seq as u64, "batch_seq must be monotonic");
            for r in 0..b.len() {
                let row_idx = seen + r;
                assert_eq!(
                    b.columns[2].slice_row_scalar(r),
                    ScalarValue::Float64((row_idx + 1) as f64)
                );
                let expected_lag = if row_idx == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(1.0)
                };
                assert_eq!(b.columns[3].slice_row_scalar(r), expected_lag);
            }
            seen += b.len();
        }
        assert_eq!(seen, n);

        // `ROWS BETWEEN CURRENT ROW AND i64::MAX FOLLOWING`.
        let spec_foll = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::CurrentRow,
                end: FrameBound::Following(i64::MAX),
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::Sum(1)],
        );
        let out_foll = eval_window(
            &[batch],
            &spec_foll,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let mut seen_f = 0usize;
        for (seq, b) in out_foll.iter().enumerate() {
            assert_eq!(b.batch_seq, seq as u64, "batch_seq must be monotonic");
            for r in 0..b.len() {
                let row_idx = seen_f + r;
                assert_eq!(
                    b.columns[2].slice_row_scalar(r),
                    ScalarValue::Float64((n - row_idx) as f64)
                );
            }
            seen_f += b.len();
        }
        assert_eq!(seen_f, n);
    }

    #[test]
    fn range_i64_past_2_pow_53_is_exact_and_non_numeric_range_rejected() {
        let base = 1i64 << 54;
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[base, base + 1, base + 2, base + 4]);
        }
        batch.raw_len = 4;

        // `RANGE BETWEEN 1 PRECEDING AND CURRENT ROW` must distinguish `base+1` from `base+2`.
        let spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Range,
                start: FrameBound::Preceding(1),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::CountStar],
        );
        let out = eval_window(
            &[batch],
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let counts: Vec<ScalarValue> = (0..4)
            .map(|r| out[0].columns[1].slice_row_scalar(r))
            .collect();
        assert_eq!(
            counts,
            vec![
                ScalarValue::Int64(1), // {base}
                ScalarValue::Int64(2), // {base, base+1}
                ScalarValue::Int64(2), // {base+1, base+2}
                ScalarValue::Int64(1), // {base+4}
            ]
        );

        // Non-numeric Utf8 ORDER BY with RANGE numeric offset must fail with InvalidPlan.
        let mut str_batch = VectorBatch::new_with_schema(&[LogicalType::Utf8], 2);
        if let ColumnData::StringView { views: v, .. } = &mut str_batch.columns[0].data {
            v.push(crate::model::columnar::StringView::new_inline(b"a"));
            v.push(crate::model::columnar::StringView::new_inline(b"b"));
        }
        str_batch.raw_len = 2;
        assert!(matches!(
            eval_window(
                &[str_batch],
                &spec,
                CmpMode::Sql3vl,
                &InlineExecutor,
                &NeverCancel
            ),
            Err(EngineError::InvalidPlan(_))
        ));
    }

    #[test]
    fn lag_lead_default_type_validation_and_coercion() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 3);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[10, 20, 30]);
        }
        batch.raw_len = 3;

        // Incompatible Utf8 default on Int64 column must return TypeMismatch.
        let bad_spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame::default(),
            vec![WindowOp::Lag {
                col: 0,
                offset: 1,
                default: Some(ScalarValue::Utf8(alloc::string::String::from("bad"))),
                null_treatment: crate::ir::NullTreatment::RespectNulls,
            }],
        );
        assert!(matches!(
            eval_window(
                &[batch.clone()],
                &bad_spec,
                CmpMode::Sql3vl,
                &InlineExecutor,
                &NeverCancel
            ),
            Err(EngineError::TypeMismatch(_))
        ));

        // Widening Int32 default on Int64 column coerces cleanly instead of pushing 0.
        let ok_spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame::default(),
            vec![WindowOp::Lag {
                col: 0,
                offset: 1,
                default: Some(ScalarValue::Int32(-7)),
                null_treatment: crate::ir::NullTreatment::RespectNulls,
            }],
        );
        let out = eval_window(
            &[batch],
            &ok_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            out[0].columns[1].slice_row_scalar(0),
            ScalarValue::Int64(-7)
        );
    }

    #[test]
    fn nan_minmax_consistent_between_hash_agg_and_window_matching_duckdb() {
        use crate::engine::{BatchSliceSource, PipelineGraph, Sink};
        use crate::host::NoopClock;
        use crate::ir::{AggOp, AggregateSpec};

        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Float64], 3);
        if let ColumnData::FlatF64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[1.0, f64::NAN, 5.0]);
        }
        batch.raw_len = 3;

        let src = BatchSliceSource::from_batches(core::slice::from_ref(&batch));
        let (agg_out, _) = PipelineGraph::new()
            .with_sink(Sink::HashAggregate(AggregateSpec {
                group_by: Vec::new(),
                aggs: vec![AggOp::Min(0), AggOp::Max(0)],
                grouping_sets: Vec::new(),
            }))
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(
            agg_out[0].columns[0].slice_row_scalar(0),
            ScalarValue::Float64(1.0)
        );
        assert!(matches!(
            agg_out[0].columns[1].slice_row_scalar(0),
            ScalarValue::Float64(v) if v.is_nan()
        ));

        let win_spec = WindowSpec::new(
            Vec::new(),
            Vec::new(),
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::UnboundedPreceding,
                end: FrameBound::UnboundedFollowing,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::Min(0), WindowOp::Max(0)],
        );
        let win_out = eval_window(
            &[batch],
            &win_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            win_out[0].columns[1].slice_row_scalar(0),
            ScalarValue::Float64(1.0)
        );
        assert!(matches!(
            win_out[0].columns[2].slice_row_scalar(0),
            ScalarValue::Float64(v) if v.is_nan()
        ));
    }

    #[test]
    fn window_variant_and_dictionary_partitions_never_collapse() {
        use crate::engine::{BatchSliceSource, PipelineGraph, Sink};
        use crate::host::NoopClock;
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, DictKeys, StringView, VariantColumn,
            VariantMetadataBuilder, variant_enc,
        };
        use alloc::boxed::Box;
        use alloc::sync::Arc;

        // 1. Dictionary partition keys: 2 distinct dictionary values must produce 2 distinct
        //    partitions (`ROW_NUMBER()` resets to 1 in each).
        let dict_ty = LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(LogicalType::Utf8),
        };
        let dict_vals = Arc::new(ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"dept_a"),
                    StringView::new_inline(b"dept_b"),
                ],
                buffers: BufferBackingList::Empty,
            },
        ));
        let dict_batch = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    dict_ty,
                    ColumnData::Dictionary {
                        keys: DictKeys::U32(vec![0, 1, 0, 1]),
                        values: dict_vals,
                    },
                ),
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![10, 20, 30, 40]),
                ),
            ],
            sel: None,
            raw_len: 4,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::UnboundedPreceding,
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::RowNumber, WindowOp::Sum(1)],
        );
        let dict_out = eval_window(
            &[dict_batch],
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let mut dict_rows = Vec::new();
        for b in &dict_out {
            for r in 0..b.len() {
                dict_rows.push((
                    b.columns[0].slice_row_scalar(r),
                    b.columns[2].slice_row_scalar(r),
                    b.columns[3].slice_row_scalar(r),
                ));
            }
        }
        dict_rows.sort_by(|a, b| alloc::format!("{a:?}").cmp(&alloc::format!("{b:?}")));
        assert_eq!(
            dict_rows,
            vec![
                (
                    ScalarValue::Utf8(alloc::string::String::from("dept_a")),
                    ScalarValue::Int64(1),
                    ScalarValue::Int128(10)
                ),
                (
                    ScalarValue::Utf8(alloc::string::String::from("dept_a")),
                    ScalarValue::Int64(2),
                    ScalarValue::Int128(40)
                ),
                (
                    ScalarValue::Utf8(alloc::string::String::from("dept_b")),
                    ScalarValue::Int64(1),
                    ScalarValue::Int128(20)
                ),
                (
                    ScalarValue::Utf8(alloc::string::String::from("dept_b")),
                    ScalarValue::Int64(2),
                    ScalarValue::Int128(60)
                ),
            ]
        );

        // 2. Variant partition keys through Pipeline (`WindowPartitionCollector` staging):
        //    must NOT panic and must keep distinct Variant objects/numbers in distinct partitions!
        let mut mb = VariantMetadataBuilder::with_seed(9);
        let k = mb.intern(b"p");
        let (meta, rm) = mb.finish();
        let mut arena = Vec::new();
        let mut pack = |bytes: &[u8]| -> StringView {
            if let Some(inl) = StringView::try_new_inline(bytes) {
                inl
            } else {
                let off = arena.len() as u32;
                arena.extend_from_slice(bytes);
                StringView::new_outline(bytes, 0, off)
            }
        };
        let mut v1 = Vec::new();
        variant_enc::encode_i64(&mut v1, 1);
        let mut v2 = Vec::new();
        variant_enc::encode_str(&mut v2, b"partition_string_longer_than_12_bytes");
        let mut o1 = Vec::new();
        variant_enc::encode_object(&mut o1, &[(rm[k as usize], &v1)]);
        let views = vec![pack(&v1), pack(&v2), pack(&o1), pack(&v1), pack(&v2)];
        let var_bufs = if arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(arena))
        };
        let var_batch = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    LogicalType::Variant,
                    ColumnData::Variant(Box::new(VariantColumn::from_parts(meta, views, var_bufs))),
                ),
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![10, 100, 1000, 20, 200]),
                ),
            ],
            sel: None,
            raw_len: 5,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let src = BatchSliceSource::from_batches(core::slice::from_ref(&var_batch));
        let (var_out, _) = PipelineGraph::new()
            .with_sink(Sink::Window(spec))
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        let mut rn_sum_pairs = Vec::new();
        for b in &var_out {
            for r in 0..b.len() {
                rn_sum_pairs.push((
                    b.columns[2].slice_row_scalar(r),
                    b.columns[3].slice_row_scalar(r),
                ));
            }
        }
        rn_sum_pairs.sort_by(|a, b| alloc::format!("{a:?}").cmp(&alloc::format!("{b:?}")));
        assert_eq!(
            rn_sum_pairs,
            vec![
                (ScalarValue::Int64(1), ScalarValue::Int128(10)),
                (ScalarValue::Int64(1), ScalarValue::Int128(100)),
                (ScalarValue::Int64(1), ScalarValue::Int128(1000)),
                (ScalarValue::Int64(2), ScalarValue::Int128(30)),
                (ScalarValue::Int64(2), ScalarValue::Int128(300)),
            ]
        );
    }

    #[test]
    fn window_partition_bucket_spill_under_tight_budget_matches_unspilled() {
        use crate::engine::{BatchSliceSource, EngineConfig, PipelineGraph, Sink};
        use crate::host::{MemSpillIo, NoopClock, SpillIo};
        use alloc::sync::Arc;

        let n_batches = if cfg!(miri) { 4usize } else { 12usize };
        let per_batch = if cfg!(miri) { 32usize } else { 256usize };
        let mut batches = Vec::with_capacity(n_batches);
        for bi in 0..n_batches {
            let mut b = VectorBatch::new_with_schema(
                &[LogicalType::Int64, LogicalType::Int64, LogicalType::Float64],
                per_batch,
            );
            for i in 0..per_batch {
                let row = (bi * per_batch + i) as i64;
                if let ColumnData::FlatI64(p) = &mut b.columns[0].data {
                    p.push(row % 17);
                }
                if let ColumnData::FlatI64(o) = &mut b.columns[1].data {
                    o.push(row);
                }
                if let ColumnData::FlatF64(v) = &mut b.columns[2].data {
                    v.push((row % 50) as f64 * 1.25);
                }
            }
            b.raw_len = per_batch;
            b.batch_seq = bi as u64;
            batches.push(b);
        }

        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(5),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::Sum(2), WindowOp::Min(2), WindowOp::RowNumber],
        );

        let src_ref = BatchSliceSource::from_batches(&batches);
        let (ref_out, _) = PipelineGraph::new()
            .with_sink(Sink::Window(spec.clone()))
            .execute(&src_ref, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();

        let spill = Arc::new(MemSpillIo::new(32 << 20));
        let tight_limit = if cfg!(miri) { 2 * 1024 } else { 16 * 1024 };
        let pool = Arc::new(BudgetPool::new(tight_limit, Some(Arc::clone(&spill) as _)));
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&pool)),
            ..EngineConfig::default()
        };
        let src_spill = BatchSliceSource::from_batches(&batches);
        let (spill_out, prof) = PipelineGraph::with_config(cfg)
            .with_sink(Sink::Window(spec))
            .execute(&src_spill, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert!(
            prof.ops.last().unwrap().spilled_bytes > 0,
            "expected tight budget window to spill staging buckets"
        );
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(pool.used(), 0);

        let extract = |bs: &[OwnedBatch]| -> Vec<(i64, i64, u64, u64, i64)> {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    let ScalarValue::Int64(p) = b.columns[0].slice_row_scalar(r) else {
                        panic!("p");
                    };
                    let ScalarValue::Int64(o) = b.columns[1].slice_row_scalar(r) else {
                        panic!("o");
                    };
                    let ScalarValue::Float64(s) = b.columns[3].slice_row_scalar(r) else {
                        panic!("s");
                    };
                    let ScalarValue::Float64(m) = b.columns[4].slice_row_scalar(r) else {
                        panic!("m");
                    };
                    let ScalarValue::Int64(rn) = b.columns[5].slice_row_scalar(r) else {
                        panic!("rn");
                    };
                    rows.push((p, o, s.to_bits(), m.to_bits(), rn));
                }
            }
            rows.sort_unstable();
            rows
        };
        assert_eq!(extract(&ref_out), extract(&spill_out));
    }

    #[test]
    fn segment_tree_range_frame_matches_general_bounds_with_floats_and_nans() {
        let mut batch = VectorBatch::new_with_schema(
            &[LogicalType::Int64, LogicalType::Float64, LogicalType::Utf8],
            10,
        );
        let orders = [1i64, 2, 2, 5, 6, 10, 11];
        let vals = [1e16, 1.0, 2.0, -5.0, 3.0, f64::NAN, 7.0];
        let strs = [
            "delta", "bravo", "charlie", "alpha", "echo", "golf", "foxtrot",
        ];
        let mut arena = Vec::new();
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&orders);
        }
        if let ColumnData::FlatF64(v) = &mut batch.columns[1].data {
            v.extend_from_slice(&vals);
        }
        if let ColumnData::StringView { views: v, buffers } = &mut batch.columns[2].data {
            for s in strs {
                let b = s.as_bytes();
                if let Some(inl) = crate::model::columnar::StringView::try_new_inline(b) {
                    v.push(inl);
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(b);
                    v.push(crate::model::columnar::StringView::new_outline(b, 0, off));
                }
            }
            if !arena.is_empty() {
                let _ = buffers.push(crate::model::columnar::BufferBacking::from_vec(arena));
            }
        }
        batch.raw_len = orders.len();

        let spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Range,
                start: FrameBound::Preceding(3),
                end: FrameBound::Following(1),
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![
                WindowOp::Sum(1),
                WindowOp::Avg(1),
                WindowOp::Min(1),
                WindowOp::Max(1),
                WindowOp::Min(2),
                WindowOp::Max(2),
            ],
        );
        let out = eval_window(
            &[batch],
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let b = &out[0];
        // Row 3 (order=5, range [2, 6] -> indices 1..=4: vals [1.0, 2.0, -5.0, 3.0]):
        // sum = 1.0 (no 1e16 cancellation!), avg = 0.25, min = -5.0, max = 3.0,
        // min_str = "alpha", max_str = "echo".
        assert_eq!(b.columns[3].slice_row_scalar(3), ScalarValue::Float64(1.0));
        assert_eq!(b.columns[4].slice_row_scalar(3), ScalarValue::Float64(0.25));
        assert_eq!(b.columns[5].slice_row_scalar(3), ScalarValue::Float64(-5.0));
        assert_eq!(b.columns[6].slice_row_scalar(3), ScalarValue::Float64(3.0));
        assert_eq!(
            b.columns[7].slice_row_scalar(3),
            ScalarValue::Utf8(alloc::string::String::from("alpha"))
        );
        assert_eq!(
            b.columns[8].slice_row_scalar(3),
            ScalarValue::Utf8(alloc::string::String::from("echo"))
        );
        // Row 6 (order=11, range [8, 12] -> indices 5..=6: [NaN, 7.0]):
        // min = 7.0, max = NaN (DuckDB order).
        assert_eq!(b.columns[5].slice_row_scalar(6), ScalarValue::Float64(7.0));
        assert!(matches!(
            b.columns[6].slice_row_scalar(6),
            ScalarValue::Float64(v) if v.is_nan()
        ));
    }

    #[test]
    fn window_multi_chunk_variant_remap_absent_dict_constant_range_and_1fd_spill() {
        use crate::engine::{CollectBatchSink, MemoryReservation};
        use crate::host::{IoError, MemSpillIo, SpillFile, SpillIo};
        use crate::ir::{FrameBound, FrameKind, WindowFrame, WindowOp};
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, DictKeys, ScalarValue, StringView, VariantColumn,
            VariantMetadataBuilder, variant_enc,
        };
        use alloc::sync::Arc;
        use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        // 1. WindowOp::Avg must reject non-numeric columns in window_output_schema.
        let bad_spec = WindowSpec::new(
            Vec::new(),
            Vec::new(),
            WindowFrame::default(),
            vec![WindowOp::Avg(0)],
        );
        assert!(matches!(
            window_output_schema(&[LogicalType::Utf8], &bad_spec),
            Err(EngineError::TypeMismatch(_))
        ));

        // 2. Window SUM / AVG / RANGE numeric offset on Dictionary and Constant columns + absent preservation.
        let dict_vals = Arc::new(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 20, 30]),
        ));
        let dict_col = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 32,
                value_type: Box::new(LogicalType::Int64),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U32(vec![0, 1, 2, 1]),
                values: dict_vals,
            },
        );
        let const_col = ColumnVector::new(
            LogicalType::Float64,
            ColumnData::Constant {
                value: ScalarValue::Float64(2.5),
                len: 4,
            },
        );
        let mut absent_col =
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 0, 3, 0]));
        let mut v_bm = ValidityBitmap::all_valid(4);
        v_bm.set_null(1);
        v_bm.set_null(3);
        let mut a_bm = ValidityBitmap::all_null(4);
        a_bm.set_valid(3); // row 1 is Null, row 3 is Absent
        absent_col.set_validity_and_absent(Some(v_bm), Some(Box::new(a_bm)));

        let batch = VectorBatch {
            columns: vec![dict_col, const_col, absent_col],
            sel: None,
            raw_len: 4,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Range,
                start: FrameBound::Preceding(10),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![
                WindowOp::Sum(0),
                WindowOp::Avg(0),
                WindowOp::Sum(1),
                WindowOp::Avg(1),
                WindowOp::Lag {
                    col: 2,
                    offset: 0,
                    default: None,
                    null_treatment: crate::ir::NullTreatment::RespectNulls,
                },
            ],
        );
        let out = eval_window(
            core::slice::from_ref(&batch),
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let ob = &out[0];
        // Sorted order by col 0: [10 (r0), 20 (r1), 20 (r3), 30 (r2)].
        // Row 0 (val=10, range [0, 10]): sum=10, avg=10.0, const sum=2.5, avg=2.5
        assert_eq!(ob.columns[3].slice_row_scalar(0), ScalarValue::Int128(10));
        assert_eq!(
            ob.columns[4].slice_row_scalar(0),
            ScalarValue::Float64(10.0)
        );
        assert_eq!(ob.columns[5].slice_row_scalar(0), ScalarValue::Float64(2.5));
        assert_eq!(ob.columns[6].slice_row_scalar(0), ScalarValue::Float64(2.5));
        // Row 3 (val=30, range [20, 30] -> 20, 20, 30): sum=70
        assert_eq!(ob.columns[3].slice_row_scalar(3), ScalarValue::Int128(70));
        // Absent row (original r3, now at sorted pos 1 or 2) must preserve `is_absent` on both
        // passthrough col 2 and LAG(..., 0) col 7.
        let absent_count_in = (0..4).filter(|&r| ob.columns[2].is_absent(r)).count();
        let absent_count_lag = (0..4).filter(|&r| ob.columns[7].is_absent(r)).count();
        assert_eq!(absent_count_in, 1);
        assert_eq!(absent_count_lag, 1);

        // 3. Degenerate UNBOUNDED FOLLOWING / PRECEDING mixed with numeric RANGE offsets.
        let peer_batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10, 10, 20, 30, 30]),
            )],
            sel: None,
            raw_len: 5,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let deg_spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Range,
                start: FrameBound::Preceding(5),
                end: FrameBound::UnboundedPreceding,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::CountStar],
        );
        let deg_out = eval_window(
            &[peer_batch],
            &deg_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        // For order=10 (rows 0, 1), range [5, peer_end[0]=1] has 2 rows; for 20, 30, lo > peer_end[0] -> 0.
        assert_eq!(
            deg_out[0].columns[1].slice_row_scalar(0),
            ScalarValue::Int64(2)
        );
        assert_eq!(
            deg_out[0].columns[1].slice_row_scalar(1),
            ScalarValue::Int64(2)
        );
        assert_eq!(
            deg_out[0].columns[1].slice_row_scalar(2),
            ScalarValue::Int64(0)
        );

        // 4. Multi-chunk WindowPartitionCollector Variant metadata remap (outline Variant values
        // across >= 2 chunks with distinct metadata dictionaries -> zero remap_buf_idx collision!).
        let make_var_batch =
            |key_name: &[u8], n_rows: usize, base_id: i64| -> VectorBatch<'static> {
                let mut mb = VariantMetadataBuilder::with_seed(13);
                let kid = mb.intern(key_name);
                let (meta, rm) = mb.finish();
                let mut arena = Vec::new();
                let mut views = Vec::with_capacity(n_rows);
                let mut pkeys = Vec::with_capacity(n_rows);
                let mut ords = Vec::with_capacity(n_rows);
                for i in 0..n_rows {
                    let mut val = Vec::new();
                    variant_enc::encode_str(
                        &mut val,
                        alloc::format!("outline_variant_payload_{:04}", base_id + i as i64)
                            .as_bytes(),
                    );
                    let mut obj = Vec::new();
                    variant_enc::encode_object(&mut obj, &[(rm[kid as usize], &val)]);
                    let off = arena.len() as u32;
                    arena.extend_from_slice(&obj);
                    views.push(StringView::new_outline(&obj, 0, off));
                    pkeys.push(42i64); // all rows in same bucket so chunks merge into one bucket!
                    ords.push(base_id + i as i64);
                }
                VectorBatch {
                    columns: vec![
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(pkeys)),
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ords)),
                        ColumnVector::new(
                            LogicalType::Variant,
                            ColumnData::Variant(Box::new(VariantColumn::from_parts(
                                meta,
                                views,
                                BufferBackingList::One(BufferBacking::from_vec(arena)),
                            ))),
                        ),
                    ],
                    sel: None,
                    raw_len: n_rows,
                    batch_seq: 0,
                    batch_sub_seq: 0,
                    outlier_mask: None,
                    outlier_rows: None,
                }
            };
        let chunk_n = crate::model::columnar::BATCH_SIZE;
        let vb0 = make_var_batch(b"first_key", chunk_n, 0);
        let vb1 = make_var_batch(b"second_key", 16, chunk_n as i64);
        let v_schema = [LogicalType::Int64, LogicalType::Int64, LogicalType::Variant];
        let v_spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::CurrentRow,
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::RowNumber],
        );
        let pool_unlim = BudgetPool::new(usize::MAX, None);
        let mut vc = WindowPartitionCollector::new(
            &v_schema,
            &[0],
            99,
            MemoryReservation::new(pool_unlim, 0),
        );
        vc.push_batch(&vb0, None).unwrap();
        vc.push_batch(&vb1, None).unwrap();
        let mut sink = CollectBatchSink::new();
        eval_window_partitioned_into_sink(
            vec![vc],
            &v_spec,
            CmpMode::Sql3vl,
            None,
            &InlineExecutor,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink.rows() as usize, chunk_n + 16);
        // Every single output Variant object must decode with its exact original key and payload!
        let mut decoded_first = 0usize;
        let mut decoded_second = 0usize;
        for b in sink.batches() {
            let ColumnData::Variant(col) = &b.columns[2].data else {
                panic!("expected Variant column");
            };
            for r in 0..b.len() {
                let vr = col.value_ref(r).unwrap();
                let VariantRef::Object(obj) = vr else {
                    panic!("expected Variant Object at row {r}");
                };
                if obj.get(b"first_key").is_some() {
                    decoded_first += 1;
                } else if obj.get(b"second_key").is_some() {
                    decoded_second += 1;
                } else {
                    panic!("corrupted remapped object keys at row {r}");
                }
            }
        }
        assert_eq!(decoded_first, chunk_n);
        assert_eq!(decoded_second, 16);

        // 5. WindowPartitionCollector spill multiplexes all 256 buckets into 1 SpillFile per flush!
        struct CountingSpillIo {
            inner: MemSpillIo,
            created: AtomicUsize,
        }
        impl SpillIo for CountingSpillIo {
            fn create_file(&self) -> Result<Box<dyn SpillFile>, IoError> {
                self.created.fetch_add(1, AtomicOrdering::Relaxed);
                self.inner.create_file()
            }
            fn spill_bytes(&self) -> u64 {
                self.inner.spill_bytes()
            }
        }
        let c_spill = Arc::new(CountingSpillIo {
            inner: MemSpillIo::new(32 << 20),
            created: AtomicUsize::new(0),
        });
        let tight_pool = BudgetPool::new(16 * 1024, Some(Arc::clone(&c_spill) as _));
        let p_schema = [LogicalType::Int64, LogicalType::Int64];
        let mut sp_col = WindowPartitionCollector::new(
            &p_schema,
            &[0],
            7,
            tight_pool.register_default_reservation(),
        );
        // Push 1 batch spanning hundreds of distinct partition keys (> 16 KiB) -> 1 flush, 1 FD!
        let sp_batch = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64((0..1200i64).collect()),
                ),
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64((0..1200i64).collect()),
                ),
            ],
            sel: None,
            raw_len: 1200,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        sp_col.push_batch(&sp_batch, None).unwrap();
        assert_eq!(
            c_spill.created.load(AtomicOrdering::Relaxed),
            1,
            "spilling across all 256 buckets must create 1 multiplexed SpillFile per flush"
        );
        let mut sp_sink = CollectBatchSink::new();
        let sp_spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame::default(),
            vec![WindowOp::RowNumber],
        );
        eval_window_partitioned_into_sink(
            vec![sp_col],
            &sp_spec,
            CmpMode::Sql3vl,
            Some(&tight_pool),
            &InlineExecutor,
            &NeverCancel,
            &mut sp_sink,
        )
        .unwrap();
        assert_eq!(sp_sink.rows(), 1200);
        assert_eq!(c_spill.spill_bytes(), 0);
        assert_eq!(tight_pool.used(), 0);
    }

    #[test]
    fn window_variant_minmax_nan_aligns_with_cmp_mode() {
        use crate::ir::{FrameBound, FrameKind, WindowFrame, WindowOp};
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, StringView, VARIANT_EMPTY_METADATA, VariantColumn,
            variant_enc,
        };

        let mut arena = Vec::new();
        let mut views = Vec::new();
        for &f in &[5.0f64, f64::NAN, -2.0] {
            let mut raw = Vec::new();
            variant_enc::encode_f64(&mut raw, f);
            if let Some(inl) = StringView::try_new_inline(&raw) {
                views.push(inl);
            } else {
                let off = arena.len() as u32;
                arena.extend_from_slice(&raw);
                views.push(StringView::new_outline(&raw, 0, off));
            }
        }
        let bufs = if arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(arena))
        };
        let batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    VARIANT_EMPTY_METADATA.to_vec(),
                    views,
                    bufs,
                ))),
            )],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        // Sql3vl: -2.0 < 5.0 < NaN (MIN = -2.0, MAX = NaN).
        let sql_spec = WindowSpec::new(
            Vec::new(),
            Vec::new(),
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::UnboundedPreceding,
                end: FrameBound::UnboundedFollowing,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::Min(0), WindowOp::Max(0)],
        );
        let sql_out = eval_window(
            core::slice::from_ref(&batch),
            &sql_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let ColumnData::Variant(min_vc) = &sql_out[0].columns[1].data else {
            panic!("expected variant");
        };
        let ColumnData::Variant(max_vc) = &sql_out[0].columns[2].data else {
            panic!("expected variant");
        };
        assert!(matches!(
            min_vc.value_ref(0),
            Some(VariantRef::Float64(v)) if (v - (-2.0)).abs() == 0.0
        ));
        assert!(matches!(
            max_vc.value_ref(0),
            Some(VariantRef::Float64(v)) if v.is_nan()
        ));

        // JqTotalOrder: NaN < -2.0 < 5.0 (MIN = NaN, MAX = 5.0).
        let jq_out = eval_window(
            &[batch],
            &sql_spec,
            CmpMode::JqTotalOrder,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let ColumnData::Variant(jq_min) = &jq_out[0].columns[1].data else {
            panic!("expected variant");
        };
        let ColumnData::Variant(jq_max) = &jq_out[0].columns[2].data else {
            panic!("expected variant");
        };
        assert!(matches!(
            jq_min.value_ref(0),
            Some(VariantRef::Float64(v)) if v.is_nan()
        ));
        assert!(matches!(
            jq_max.value_ref(0),
            Some(VariantRef::Float64(v)) if (v - 5.0).abs() == 0.0
        ));
    }

    #[test]
    fn window_range_decimal_scale_and_variant_sum_avg() {
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, StringView, VARIANT_EMPTY_METADATA, VariantColumn,
            variant_enc,
        };

        // 1. Decimal(9, 2): values 1.00 (100), 1.50 (150), 2.00 (200), 3.50 (350).
        //    RANGE BETWEEN 1 PRECEDING AND CURRENT ROW must scale offset 1 -> 100 (1.00)!
        let dec_ty = LogicalType::Decimal {
            precision: 9,
            scale: 2,
        };
        let dec_batch = VectorBatch {
            columns: vec![ColumnVector::new(
                dec_ty,
                ColumnData::FlatI32(vec![100, 150, 200, 350]),
            )],
            sel: None,
            raw_len: 4,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let dec_spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Range,
                start: FrameBound::Preceding(1),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::CountStar],
        );
        let dec_out = eval_window(
            &[dec_batch],
            &dec_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let counts: Vec<i64> = (0..4)
            .map(|r| match dec_out[0].columns[1].slice_row_scalar(r) {
                ScalarValue::Int64(c) => c,
                other => panic!("expected count, got {other:?}"),
            })
            .collect();
        // [0..=1.00]->1, [0.50..=1.50]->2, [1.00..=2.00]->3, [2.50..=3.50]->1.
        assert_eq!(counts, vec![1, 2, 3, 1]);

        // 2. Window SUM(Variant) and AVG(Variant) over mixed numeric/string/null Variant values.
        let mut views = Vec::new();
        let mut arena = Vec::new();
        let mut push_var = |encode: &dyn Fn(&mut Vec<u8>)| {
            let mut raw = Vec::new();
            encode(&mut raw);
            let sv = StringView::try_new_inline(&raw).unwrap_or_else(|| {
                let off = arena.len() as u32;
                arena.extend_from_slice(&raw);
                StringView::new_outline(&raw, 0, off)
            });
            views.push(sv);
        };
        push_var(&|r| variant_enc::encode_i64(r, 10));
        push_var(&|r| variant_enc::encode_f64(r, 20.5));
        push_var(&|r| variant_enc::encode_str(r, b"skip"));
        push_var(&|r| variant_enc::encode_i64(r, 9));

        let v_bufs = if arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(arena))
        };
        let var_batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    VARIANT_EMPTY_METADATA.to_vec(),
                    views,
                    v_bufs,
                ))),
            )],
            sel: None,
            raw_len: 4,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let var_spec = WindowSpec::new(
            Vec::new(),
            Vec::new(),
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::UnboundedPreceding,
                end: FrameBound::UnboundedFollowing,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::Sum(0), WindowOp::Avg(0)],
        );
        let var_out = eval_window(
            &[var_batch],
            &var_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            var_out[0].columns[1].slice_row_scalar(0),
            ScalarValue::Float64(39.5)
        );
        let ScalarValue::Float64(avg) = var_out[0].columns[2].slice_row_scalar(0) else {
            panic!("expected Float64 avg");
        };
        assert!((avg - (39.5 / 3.0)).abs() < 1e-12);

        // Scaled Decimal AVG in framed ROWS and parallel unpartitioned window evaluation.
        let dec_ty = LogicalType::Decimal {
            precision: 18,
            scale: 2,
        };
        let b_dec = VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2])),
                ColumnVector::new(dec_ty, ColumnData::FlatI64(vec![150, 250])),
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let w_spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::UnboundedPreceding,
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::Avg(1)],
        );
        let w_seq = eval_window(
            core::slice::from_ref(&b_dec),
            &w_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            w_seq[0].columns[2].slice_row_scalar(0),
            ScalarValue::Float64(1.5)
        );
        assert_eq!(
            w_seq[0].columns[2].slice_row_scalar(1),
            ScalarValue::Float64(2.0)
        );

        #[cfg(feature = "std")]
        {
            let tp = crate::host::ThreadPoolExecutor::new(2);
            let w_par = eval_window(&[b_dec], &w_spec, CmpMode::Sql3vl, &tp, &NeverCancel).unwrap();
            assert_eq!(
                w_par[0].columns[2].slice_row_scalar(0),
                ScalarValue::Float64(1.5)
            );
            assert_eq!(
                w_par[0].columns[2].slice_row_scalar(1),
                ScalarValue::Float64(2.0)
            );
        }
    }
}
