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

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{CmpMode, FrameKind, SortKey, WindowOp, WindowSpec};
use crate::model::columnar::hash::{f64_to_sortable_u64, hash_col_row, hash_i64, mix64};
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch, ValidityBitmap, VectorBatch,
};

use super::budget::{BudgetPool, OwnedBudgetGuard, logical_type_row_width};
use super::sort::{
    cmp_multi_keys, col_row_is_null, concat_to_owned_batch_parallel, copy_non_null_row,
    is_dense_sorted_parallel, push_default_slot, sort_dense_indices, split_dense_owned_batch,
};
use super::{EngineError, check_col, unwrap_dict_type};

use agg::{coerce_lag_lead_default, eval_op_on_partition};
use frame::{bounded_rows_offsets, compute_frame_bounds, compute_peer_bounds, validate_frame};
use parallel::{
    BOUNDED_BLOCK_ROWS, ChunkVecPool, eval_bounded_block_split, eval_single_partition_parallel,
};
use partition::BucketGroupIndex;
pub(crate) use partition::{WindowPartitionCollector, eval_window_partitioned};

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
                LogicalType::Float64
            }
            WindowOp::Sum(c) => {
                check_col(c, n)?;
                sum_output_type(&input_schema[c])?
            }
            WindowOp::Min(c) | WindowOp::Max(c) => {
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
        LogicalType::Int32 | LogicalType::Int64 => Ok(LogicalType::Decimal {
            precision: 38,
            scale: 0,
        }),
        LogicalType::Decimal { scale, .. } => Ok(LogicalType::Decimal {
            precision: 38,
            scale,
        }),
        LogicalType::Float64 => Ok(LogicalType::Float64),
        _ => Err(EngineError::TypeMismatch(
            "window SUM requires a numeric column",
        )),
    }
}

#[inline]
pub(super) fn hash_partition_row(
    batch: &VectorBatch<'_>,
    row: usize,
    cols: &[usize],
    seed: u64,
) -> u64 {
    if cols.len() == 1 {
        return hash_col_row(&batch.columns[cols[0]], &batch.buffers, row, seed);
    }
    let mut h = seed;
    for &c in cols {
        let v_hash = hash_col_row(&batch.columns[c], &batch.buffers, row, seed);
        h = mix64(h ^ v_hash.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
    h
}

#[inline]
pub(super) fn partition_rows_equal(
    batch: &OwnedBatch,
    r_a: usize,
    r_b: usize,
    cols: &[usize],
) -> bool {
    for &c in cols {
        let col = &batch.columns[c];
        let na = col_row_is_null(col, r_a);
        let nb = col_row_is_null(col, r_b);
        if na != nb {
            return false;
        }
        if na {
            continue;
        }
        let eq = match &col.data {
            ColumnData::FlatI32(v) => v[r_a] == v[r_b],
            ColumnData::FlatI64(v) => v[r_a] == v[r_b],
            ColumnData::FlatI128(v) => v[r_a] == v[r_b],
            ColumnData::FlatF64(v) => f64_to_sortable_u64(v[r_a]) == f64_to_sortable_u64(v[r_b]),
            ColumnData::FlatBool(v) => (v[r_a] != 0) == (v[r_b] != 0),
            ColumnData::StringView(v) => {
                v[r_a].eq_with_buffers(&v[r_b], &batch.buffers, &batch.buffers)
            }
            _ => true,
        };
        if !eq {
            return false;
        }
    }
    true
}

fn build_partition_batch(
    combined: &OwnedBatch,
    order: &[u32],
    peer_start: &[usize],
    bounds: &[(usize, usize)],
    funcs: &[WindowOp],
) -> Result<OwnedBatch, EngineError> {
    let n = order.len();
    let mut out_cols = Vec::with_capacity(combined.columns.len() + funcs.len());
    let mut out_bufs: Vec<BufferBacking<'static>> = Vec::new();
    let mut base_arena = Vec::new();

    for col in &combined.columns {
        let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), n);
        let mut bm: Option<ValidityBitmap> = None;
        for (dst_r, &src_r) in order.iter().enumerate() {
            let phys = src_r as usize;
            if col_row_is_null(col, phys) {
                let b = bm.get_or_insert_with(|| ValidityBitmap::all_valid(n));
                b.set_null(dst_r);
                push_default_slot(&mut dst.data);
            } else {
                copy_non_null_row(col, &combined.buffers, phys, &mut dst.data, &mut base_arena);
            }
        }
        dst.validity = bm.filter(|b| !b.all_are_valid());
        out_cols.push(dst);
    }
    if !base_arena.is_empty() {
        out_bufs.push(BufferBacking::from_vec(base_arena));
    }

    for op in funcs {
        out_cols.push(eval_op_on_partition(
            combined,
            order,
            peer_start,
            bounds,
            op,
            &mut out_bufs,
        )?);
    }

    Ok(VectorBatch {
        columns: out_cols,
        buffers: out_bufs,
        sel: None,
        raw_len: n,
        batch_seq: 0,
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
    mut pool: Option<&mut ChunkVecPool>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = order.map_or(combined.len(), <[u32]>::len);
    if n == 0 {
        return Ok(Vec::new());
    }
    let has_rank_ops = spec
        .funcs
        .iter()
        .any(|op| matches!(op, WindowOp::Rank | WindowOp::DenseRank));
    let mut out_batches = if let Some((prec, foll)) = bounded_rows_offsets(spec.frame)
        && !has_rank_ops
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
                    &spec.funcs,
                    pool.as_deref_mut(),
                )?);
                start = end;
            }
            batches
        } else {
            eval_bounded_block_split(combined, order, 0, n, 0, n, prec, foll, &spec.funcs, pool)?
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
        let (ps, pe) = if spec.frame.kind == FrameKind::Range || has_rank_ops {
            compute_peer_bounds(combined, ord_slice, &spec.order_by, spec.cmp_mode)
        } else {
            (Vec::new(), Vec::new())
        };
        let bounds =
            compute_frame_bounds(combined, ord_slice, &spec.order_by, spec.frame, &ps, &pe)?;
        let out = build_partition_batch(combined, ord_slice, &ps, &bounds, &spec.funcs)?;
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
        if col.validity.is_none() {
            let desc = key.descending;
            match &col.data {
                ColumnData::FlatI64(vals) => return sort_rows_by_ord_slice(vals, rows, desc),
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

/// Evaluates a [`WindowSpec`] over `batches`, returning input columns followed by each window
/// function's result column.
pub fn eval_window(
    batches: &[VectorBatch<'_>],
    spec: &WindowSpec,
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
    eval_window_combined(combined, spec, None, exec, cancel)
}

/// Evaluates a [`WindowSpec`] consuming owned input `batches` by value so they are dropped
/// immediately after concatenation and before window output arrays are allocated, enforcing
/// `budget` when provided.
pub(crate) fn eval_window_owned(
    batches: Vec<OwnedBatch>,
    input_guards: Vec<OwnedBudgetGuard>,
    spec: &WindowSpec,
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
    let in_row_w: usize = in_schema
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add);
    let out_row_w: usize = out_schema
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add);
    let buf_bytes: usize = batches
        .iter()
        .flat_map(|b| b.buffers.iter())
        .map(BufferBacking::len)
        .fold(0usize, usize::saturating_add);
    let combined_est = total_rows
        .saturating_mul(in_row_w)
        .saturating_add(buf_bytes);
    let _combined_guard = if let Some(pool) = budget
        && combined_est > 0
    {
        Some(pool.try_reserve(combined_est)?)
    } else {
        None
    };

    let combined = concat_to_owned_batch_parallel(&batches, &in_schema, exec);
    drop(batches);
    drop(input_guards);

    let out_est = total_rows.saturating_mul(out_row_w);
    let _out_guard = if let Some(pool) = budget
        && out_est > 0
    {
        Some(pool.try_reserve(out_est)?)
    } else {
        None
    };

    eval_window_combined(combined, spec, budget, exec, cancel)
}

fn eval_window_combined(
    combined: OwnedBatch,
    spec: &WindowSpec,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = combined.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    // Single-partition fast path (`PARTITION BY` empty).
    if spec.partition_by.is_empty() {
        let already_sorted = spec.order_by.is_empty()
            || is_dense_sorted_parallel(&combined, &spec.order_by, spec.cmp_mode, exec);
        if already_sorted {
            if n >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1 {
                return eval_single_partition_parallel(&combined, None, spec, exec, cancel);
            }
            return build_partition_batches_auto(&combined, None, spec, None);
        }
        let order = sort_dense_indices(&combined, &spec.order_by, spec.cmp_mode)?;
        if n >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1 {
            return eval_single_partition_parallel(&combined, Some(&order), spec, exec, cancel);
        }
        return build_partition_batches_auto(&combined, Some(&order), spec, None);
    }

    // Multi-partition path: parallel radix-partition rows into `PARTITION_BUCKETS` hash buckets.
    let seed = 0x517c_c1b7_2722_0a95u64;
    let scatter_workers = if n >= 65_536 && exec.parallelism() > 1 {
        exec.parallelism().min(n / 16_384).max(1)
    } else {
        1
    };

    let single_i64_part_col = if spec.partition_by.len() == 1
        && combined.columns[spec.partition_by[0]].validity.is_none()
        && matches!(
            combined.columns[spec.partition_by[0]].data,
            ColumnData::FlatI64(_)
        ) {
        Some(spec.partition_by[0])
    } else {
        None
    };

    let worker_buckets: Vec<Vec<Vec<(u64, u32)>>> = if scatter_workers <= 1 {
        let mut buckets: Vec<Vec<(u64, u32)>> =
            (0..PARTITION_BUCKETS).map(|_| Vec::new()).collect();
        if let Some(p_col) = single_i64_part_col {
            let ColumnData::FlatI64(vals) = &combined.columns[p_col].data else {
                unreachable!()
            };
            for (r, &k) in vals[..n].iter().enumerate() {
                let h = hash_i64(k, seed);
                buckets[(h >> PARTITION_BUCKET_SHIFT) as usize].push((k as u64, r as u32));
            }
        } else {
            for r in 0..n {
                let h = hash_partition_row(&combined, r, &spec.partition_by, seed);
                buckets[(h >> PARTITION_BUCKET_SHIFT) as usize].push((h, r as u32));
            }
        }
        vec![buckets]
    } else {
        type WorkerBuckets = Vec<Vec<(u64, u32)>>;
        let slots: SyncLock<Vec<Option<WorkerBuckets>>> =
            SyncLock::new((0..scatter_workers).map(|_| None).collect());
        exec.run_parallel(scatter_workers, &|wid, active| {
            let chunk = n.div_ceil(active);
            let lo = wid * chunk;
            let hi = (lo + chunk).min(n);
            let mut local: WorkerBuckets = (0..PARTITION_BUCKETS).map(|_| Vec::new()).collect();
            if lo < hi {
                if let Some(p_col) = single_i64_part_col {
                    let ColumnData::FlatI64(vals) = &combined.columns[p_col].data else {
                        unreachable!()
                    };
                    for (r, &k) in vals.iter().enumerate().take(hi).skip(lo) {
                        let h = hash_i64(k, seed);
                        local[(h >> PARTITION_BUCKET_SHIFT) as usize].push((k as u64, r as u32));
                    }
                } else {
                    for r in lo..hi {
                        let h = hash_partition_row(&combined, r, &spec.partition_by, seed);
                        local[(h >> PARTITION_BUCKET_SHIFT) as usize].push((h, r as u32));
                    }
                }
            }
            slots.with(|all| {
                all[wid] = Some(local);
            });
        });
        slots.into_inner().into_iter().flatten().collect()
    };

    let non_empty_buckets: Vec<usize> = (0..PARTITION_BUCKETS)
        .filter(|&b_id| worker_buckets.iter().any(|wb| !wb[b_id].is_empty()))
        .collect();

    // If all rows landed in a single partition and it's huge, leverage single-partition parallelism.
    if non_empty_buckets.len() == 1 && n >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1 {
        let b_id = non_empty_buckets[0];
        let first_r = worker_buckets
            .iter()
            .find_map(|wb| wb[b_id].first().map(|&(_, r)| r as usize))
            .unwrap_or(0);
        let all_same = worker_buckets.iter().all(|wb| {
            wb[b_id].iter().all(|&(_, r)| {
                partition_rows_equal(&combined, first_r, r as usize, &spec.partition_by)
            })
        });
        if all_same {
            let already_sorted = spec.order_by.is_empty()
                || is_dense_sorted_parallel(&combined, &spec.order_by, spec.cmp_mode, exec);
            if already_sorted {
                return eval_single_partition_parallel(&combined, None, spec, exec, cancel);
            }
            let order = sort_dense_indices(&combined, &spec.order_by, spec.cmp_mode)?;
            return eval_single_partition_parallel(&combined, Some(&order), spec, exec, cancel);
        }
    }

    let num_active = non_empty_buckets.len();
    let raw_workers = exec.parallelism().min(num_active).max(1);
    let workers = budget.map_or(raw_workers, |b| {
        b.recommended_workers_with_floor(raw_workers, 256 * 1024)
    });
    type BucketOut = Option<Result<Vec<OwnedBatch>, EngineError>>;
    let results: SyncLock<Vec<BucketOut>> = SyncLock::new((0..num_active).map(|_| None).collect());
    let next_idx = AtomicUsize::new(0);

    let eval_bucket = |slot: usize| -> Result<Vec<OwnedBatch>, EngineError> {
        let b_id = non_empty_buckets[slot];
        let mut grouper = BucketGroupIndex::new(seed);
        if single_i64_part_col.is_some() {
            for wb in &worker_buckets {
                for &(k_bits, r) in &wb[b_id] {
                    grouper.push_i64(k_bits, r);
                }
            }
        } else {
            for wb in &worker_buckets {
                for &(h, r) in &wb[b_id] {
                    grouper.push_general(&combined, &spec.partition_by, h, r);
                }
            }
        }
        let groups = grouper.into_groups();

        let mut bucket_batches = Vec::new();
        for (_, mut rows) in groups {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            sort_subset_rows(&combined, &mut rows, &spec.order_by, spec.cmp_mode);
            bucket_batches.extend(build_partition_batches_auto(
                &combined,
                Some(&rows),
                spec,
                None,
            )?);
        }
        Ok(bucket_batches)
    };

    if workers <= 1 {
        let mut all = Vec::new();
        for slot in 0..num_active {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            all.extend(eval_bucket(slot)?);
        }
        for (seq, b) in all.iter_mut().enumerate() {
            b.batch_seq = seq as u64;
        }
        return Ok(all);
    }

    exec.run_parallel(workers, &|_wid, _active| loop {
        if cancel.is_cancelled() {
            break;
        }
        let slot = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
        if slot >= num_active {
            break;
        }
        let res = eval_bucket(slot);
        results.with(|out| {
            out[slot] = Some(res);
        });
    });

    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    let mut all = Vec::new();
    for res in results.into_inner().into_iter().flatten() {
        all.extend(res?);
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
    use crate::model::columnar::ScalarValue;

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
            },
            vec![
                WindowOp::Sum(1),
                WindowOp::Avg(1),
                WindowOp::Min(1),
                WindowOp::Max(1),
            ],
        );

        let out = eval_window(&[batch], &spec, &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].columns[2].slice_row_scalar(3, &out[0].buffers),
            ScalarValue::Float64(6.0)
        );
        assert_eq!(
            out[0].columns[3].slice_row_scalar(3, &out[0].buffers),
            ScalarValue::Float64(2.0)
        );
        assert_eq!(
            out[0].columns[4].slice_row_scalar(3, &out[0].buffers),
            ScalarValue::Float64(1.0)
        );
        assert_eq!(
            out[0].columns[5].slice_row_scalar(3, &out[0].buffers),
            ScalarValue::Float64(3.0)
        );
        assert_eq!(
            out[0].columns[2].slice_row_scalar(4, &out[0].buffers),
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
                },
                WindowOp::Lead {
                    col: 1,
                    offset: 1,
                    default: None,
                },
            ],
        );

        let out = eval_window(&[batch], &spec, &InlineExecutor, &NeverCancel).unwrap();
        let mut rows = Vec::new();
        for b in &out {
            for r in 0..b.len() {
                rows.push((
                    b.columns[0].slice_row_scalar(r, &b.buffers),
                    b.columns[1].slice_row_scalar(r, &b.buffers),
                    b.columns[2].slice_row_scalar(r, &b.buffers),
                    b.columns[3].slice_row_scalar(r, &b.buffers),
                    b.columns[4].slice_row_scalar(r, &b.buffers),
                    b.columns[5].slice_row_scalar(r, &b.buffers),
                    b.columns[6].slice_row_scalar(r, &b.buffers),
                    b.columns[7].slice_row_scalar(r, &b.buffers),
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
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            let general =
                eval_window(&[batch], &general_spec, &InlineExecutor, &NeverCancel).unwrap();

            for i in 0..n {
                let d_min = direct[0].columns[2].slice_row_scalar(i, &direct[0].buffers);
                let g_min = general[0].columns[3].slice_row_scalar(i, &general[0].buffers);
                let d_max = direct[0].columns[3].slice_row_scalar(i, &direct[0].buffers);
                let g_max = general[0].columns[4].slice_row_scalar(i, &general[0].buffers);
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
                },
                vec![WindowOp::CountStar, WindowOp::Sum(1)],
            );
            let out = eval_window(&[batch.clone()], &spec, &InlineExecutor, &NeverCancel).unwrap();
            let b = &out[0];
            let mut got = Vec::new();
            for r in 0..b.len() {
                let ScalarValue::Float64(x) = b.columns[0].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected f64");
                };
                let ScalarValue::Int64(cnt) = b.columns[2].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected count");
                };
                let ScalarValue::Int128(sum) = b.columns[3].slice_row_scalar(r, &b.buffers) else {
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
            },
            vec![WindowOp::CountStar],
        );
        assert!(matches!(
            eval_window(&[batch.clone()], &neg_spec, &InlineExecutor, &NeverCancel),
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
            },
            vec![WindowOp::CountStar, WindowOp::Sum(0)],
        );
        let out = eval_window(&[batch], &max_spec, &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(
            out[0].columns[1].slice_row_scalar(0, &out[0].buffers),
            ScalarValue::Int64(3)
        );
        assert_eq!(
            out[0].columns[2].slice_row_scalar(0, &out[0].buffers),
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
            if let ColumnData::StringView(v) = &mut batch.columns[0].data {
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
        batch.columns[2].validity = Some(val_bm);
        batch.buffers.push(BufferBacking::from_vec(arena));
        batch.raw_len = 128;

        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
            },
            vec![WindowOp::Sum(2), WindowOp::Min(2), WindowOp::RowNumber],
        );

        let ref_out = eval_window(&[batch.clone()], &spec, &InlineExecutor, &NeverCancel).unwrap();

        let mut col = WindowPartitionCollector::new(&schema, &spec.partition_by, 0x1234_5678);
        col.push_batch(&batch);
        let streamed_out = eval_window_partitioned(
            vec![col],
            Vec::new(),
            &spec,
            None,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let collect = |bs: &[OwnedBatch]| {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    rows.push((
                        b.columns[0].slice_row_scalar(r, &b.buffers),
                        b.columns[1].slice_row_scalar(r, &b.buffers),
                        b.columns[2].slice_row_scalar(r, &b.buffers),
                        b.columns[3].slice_row_scalar(r, &b.buffers),
                        b.columns[4].slice_row_scalar(r, &b.buffers),
                        b.columns[5].slice_row_scalar(r, &b.buffers),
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
        use crate::engine::{BatchSliceSource, EngineConfig, Pipeline, Sink};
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
        b1.columns[0].validity = Some(bm1);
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
        let dict_vals = ColumnVector {
            logical_type: LogicalType::Int64,
            data: ColumnData::FlatI64(vec![10, 20, 30]),
            validity: None,
        };
        let b3 = VectorBatch {
            columns: vec![
                ColumnVector {
                    logical_type: LogicalType::Dict {
                        key_bits: 32,
                        value_type: Box::new(LogicalType::Int64),
                    },
                    data: ColumnData::Dictionary {
                        keys: vec![0, 2, 1],
                        values: Box::new(dict_vals),
                    },
                    validity: None,
                },
                ColumnVector {
                    logical_type: LogicalType::Int64,
                    data: ColumnData::FlatI64(vec![4, 3, 4]),
                    validity: None,
                },
                ColumnVector {
                    logical_type: LogicalType::Float64,
                    data: ColumnData::FlatF64(vec![11.0, 12.0, 13.0]),
                    validity: None,
                },
            ],
            buffers: Vec::new(),
            sel: None,
            raw_len: 3,
            batch_seq: 3,
        };

        let batches = vec![b0, b1, b2, b3];
        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
            },
            vec![
                WindowOp::RowNumber,
                WindowOp::Sum(2),
                WindowOp::Lag {
                    col: 2,
                    offset: 1,
                    default: None,
                },
            ],
        );

        let ref_out = eval_window(&batches, &spec, &InlineExecutor, &NeverCancel).unwrap();

        let source = BatchSliceSource::new(schema.to_vec(), &batches);
        let pipe = Pipeline::new(EngineConfig::default()).with_sink(Sink::Window(spec));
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
                        b.columns[0].slice_row_scalar(r, &b.buffers),
                        b.columns[1].slice_row_scalar(r, &b.buffers),
                        b.columns[2].slice_row_scalar(r, &b.buffers),
                        b.columns[3].slice_row_scalar(r, &b.buffers),
                        b.columns[4].slice_row_scalar(r, &b.buffers),
                        b.columns[5].slice_row_scalar(r, &b.buffers),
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
            },
            vec![
                WindowOp::Sum(1),
                WindowOp::Lag {
                    col: 1,
                    offset: 1,
                    default: None,
                },
            ],
        );
        let out_prec =
            eval_window(&[batch.clone()], &spec_prec, &InlineExecutor, &NeverCancel).unwrap();
        let mut seen = 0usize;
        for (seq, b) in out_prec.iter().enumerate() {
            assert_eq!(b.batch_seq, seq as u64, "batch_seq must be monotonic");
            for r in 0..b.len() {
                let row_idx = seen + r;
                assert_eq!(
                    b.columns[2].slice_row_scalar(r, &b.buffers),
                    ScalarValue::Float64((row_idx + 1) as f64)
                );
                let expected_lag = if row_idx == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(1.0)
                };
                assert_eq!(b.columns[3].slice_row_scalar(r, &b.buffers), expected_lag);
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
            },
            vec![WindowOp::Sum(1)],
        );
        let out_foll = eval_window(&[batch], &spec_foll, &InlineExecutor, &NeverCancel).unwrap();
        let mut seen_f = 0usize;
        for (seq, b) in out_foll.iter().enumerate() {
            assert_eq!(b.batch_seq, seq as u64, "batch_seq must be monotonic");
            for r in 0..b.len() {
                let row_idx = seen_f + r;
                assert_eq!(
                    b.columns[2].slice_row_scalar(r, &b.buffers),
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
            },
            vec![WindowOp::CountStar],
        );
        let out = eval_window(&[batch], &spec, &InlineExecutor, &NeverCancel).unwrap();
        let counts: Vec<ScalarValue> = (0..4)
            .map(|r| out[0].columns[1].slice_row_scalar(r, &out[0].buffers))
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
        if let ColumnData::StringView(v) = &mut str_batch.columns[0].data {
            v.push(crate::model::columnar::StringView::new_inline(b"a"));
            v.push(crate::model::columnar::StringView::new_inline(b"b"));
        }
        str_batch.raw_len = 2;
        assert!(matches!(
            eval_window(&[str_batch], &spec, &InlineExecutor, &NeverCancel),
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
            }],
        );
        assert!(matches!(
            eval_window(&[batch.clone()], &bad_spec, &InlineExecutor, &NeverCancel),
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
            }],
        );
        let out = eval_window(&[batch], &ok_spec, &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(
            out[0].columns[1].slice_row_scalar(0, &out[0].buffers),
            ScalarValue::Int64(-7)
        );
    }

    #[test]
    fn nan_minmax_consistent_between_hash_agg_and_window_matching_duckdb() {
        use crate::engine::{BatchSliceSource, EngineConfig, Pipeline, Sink};
        use crate::host::NoopClock;
        use crate::ir::{AggOp, AggregateSpec};

        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Float64], 3);
        if let ColumnData::FlatF64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[1.0, f64::NAN, 5.0]);
        }
        batch.raw_len = 3;

        let src = BatchSliceSource::from_batches(core::slice::from_ref(&batch));
        let (agg_out, _) = Pipeline::new(EngineConfig::default())
            .with_sink(Sink::HashAggregate(AggregateSpec {
                group_by: Vec::new(),
                aggs: vec![AggOp::Min(0), AggOp::Max(0)],
            }))
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(
            agg_out[0].columns[0].slice_row_scalar(0, &agg_out[0].buffers),
            ScalarValue::Float64(1.0)
        );
        assert!(matches!(
            agg_out[0].columns[1].slice_row_scalar(0, &agg_out[0].buffers),
            ScalarValue::Float64(v) if v.is_nan()
        ));

        let win_spec = WindowSpec::new(
            Vec::new(),
            Vec::new(),
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::UnboundedPreceding,
                end: FrameBound::UnboundedFollowing,
            },
            vec![WindowOp::Min(0), WindowOp::Max(0)],
        );
        let win_out = eval_window(&[batch], &win_spec, &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(
            win_out[0].columns[1].slice_row_scalar(0, &win_out[0].buffers),
            ScalarValue::Float64(1.0)
        );
        assert!(matches!(
            win_out[0].columns[2].slice_row_scalar(0, &win_out[0].buffers),
            ScalarValue::Float64(v) if v.is_nan()
        ));
    }
}
