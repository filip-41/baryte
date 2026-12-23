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

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{CmpMode, FrameKind, SortKey, WindowOp, WindowSpec};
use crate::model::columnar::hash::{f64_to_sortable_u64, hash_bytes, hash_f64, hash_i64, mix64};
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch, ValidityBitmap, VectorBatch,
};

use super::sort::{
    cmp_multi_keys, col_row_is_null, concat_to_owned_batch_parallel, copy_non_null_row,
    is_dense_sorted_parallel, push_default_slot, sort_dense_indices, split_dense_owned_batch,
};
use super::{EngineError, check_col, unwrap_dict_type};

use agg::eval_op_on_partition;
use frame::{bounded_rows_offsets, compute_frame_bounds, compute_peer_bounds, validate_frame};
use parallel::{eval_bounded_block, eval_single_partition_parallel};

/// Minimum partition size to trigger single-partition parallel block evaluation.
const SINGLE_PART_PAR_MIN_ROWS: usize = 16_384;
/// Number of radix hash buckets for multi-partition parallel evaluation.
const PARTITION_BUCKETS: usize = 64;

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
            WindowOp::Min(c)
            | WindowOp::Max(c)
            | WindowOp::Lag { col: c, .. }
            | WindowOp::Lead { col: c, .. } => {
                check_col(c, n)?;
                unwrap_dict_type(&input_schema[c])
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
fn hash_partition_row(batch: &OwnedBatch, row: usize, cols: &[usize], seed: u64) -> u64 {
    let mut h = seed;
    for &c in cols {
        let col = &batch.columns[c];
        let v_hash = if col_row_is_null(col, row) {
            0x9e37_79b9_7f4a_7c15
        } else {
            match &col.data {
                ColumnData::FlatI32(v) => hash_i64(i64::from(v[row]), seed),
                ColumnData::FlatI64(v) => hash_i64(v[row], seed),
                ColumnData::FlatI128(v) => {
                    let lo = hash_i64(v[row] as i64, seed);
                    let hi = hash_i64((v[row] >> 64) as i64, seed ^ 0x517c_c1b7_2722_0a95);
                    mix64(lo ^ hi.rotate_left(17))
                }
                ColumnData::FlatF64(v) => hash_f64(v[row], seed),
                ColumnData::FlatBool(v) => hash_i64(i64::from(v[row] != 0), seed),
                ColumnData::StringView(v) => hash_bytes(v[row].as_bytes(&batch.buffers), seed),
                _ => 0,
            }
        };
        h = mix64(h ^ v_hash.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
    h
}

#[inline]
fn partition_rows_equal(batch: &OwnedBatch, r_a: usize, r_b: usize, cols: &[usize]) -> bool {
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
        dst.validity = bm.and_then(|b| if b.all_are_valid() { None } else { Some(b) });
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

/// Evaluates a single partition (`order`) using fast direct bounded-ROWS paths where possible
/// and skipping `peer_start`/`peer_end`/`bounds` allocations when unneeded.
pub(super) fn build_partition_batch_auto(
    combined: &OwnedBatch,
    order: &[u32],
    spec: &WindowSpec,
    is_identity: bool,
) -> Result<OwnedBatch, EngineError> {
    let has_rank_ops = spec
        .funcs
        .iter()
        .any(|op| matches!(op, WindowOp::Rank | WindowOp::DenseRank));
    if let Some((prec, foll)) = bounded_rows_offsets(spec.frame)
        && !has_rank_ops
    {
        let n = order.len();
        let ord_opt = if is_identity { None } else { Some(order) };
        return eval_bounded_block(combined, ord_opt, 0, n, 0, n, prec, foll, &spec.funcs);
    }
    let (ps, pe) = if spec.frame.kind == FrameKind::Range || has_rank_ops {
        compute_peer_bounds(combined, order, &spec.order_by)
    } else {
        (Vec::new(), Vec::new())
    };
    let bounds = compute_frame_bounds(combined, order, &spec.order_by, spec.frame, &ps, &pe)?;
    build_partition_batch(combined, order, &ps, &bounds, &spec.funcs)
}

fn sort_subset_rows(batch: &OwnedBatch, rows: &mut [u32], order_by: &[SortKey]) {
    if rows.len() <= 1 || order_by.is_empty() {
        return;
    }
    // O(K) already-sorted fast path for single non-null FlatI64 / FlatI32 order key.
    if order_by.len() == 1 {
        let key = &order_by[0];
        let col = &batch.columns[key.col];
        if col.validity.is_none() {
            let desc = key.descending;
            match &col.data {
                ColumnData::FlatI64(vals) => {
                    let sorted = if desc {
                        rows.windows(2)
                            .all(|w| vals[w[0] as usize] >= vals[w[1] as usize])
                    } else {
                        rows.windows(2)
                            .all(|w| vals[w[0] as usize] <= vals[w[1] as usize])
                    };
                    if sorted {
                        return;
                    }
                    if desc {
                        rows.sort_unstable_by_key(|&r| core::cmp::Reverse(vals[r as usize]));
                    } else {
                        rows.sort_unstable_by_key(|&r| vals[r as usize]);
                    }
                    return;
                }
                ColumnData::FlatI32(vals) => {
                    let sorted = if desc {
                        rows.windows(2)
                            .all(|w| vals[w[0] as usize] >= vals[w[1] as usize])
                    } else {
                        rows.windows(2)
                            .all(|w| vals[w[0] as usize] <= vals[w[1] as usize])
                    };
                    if sorted {
                        return;
                    }
                    if desc {
                        rows.sort_unstable_by_key(|&r| core::cmp::Reverse(vals[r as usize]));
                    } else {
                        rows.sort_unstable_by_key(|&r| vals[r as usize]);
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    rows.sort_unstable_by(|&a, &b| {
        cmp_multi_keys(batch, a as usize, b as usize, order_by, CmpMode::Sql3vl)
    });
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
    let n = combined.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    // Single-partition fast path (`PARTITION BY` empty).
    if spec.partition_by.is_empty() {
        let already_sorted = spec.order_by.is_empty()
            || is_dense_sorted_parallel(&combined, &spec.order_by, CmpMode::Sql3vl, exec);
        if already_sorted {
            if n >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1 {
                return eval_single_partition_parallel(&combined, None, spec, exec, cancel);
            }
            let has_rank_ops = spec
                .funcs
                .iter()
                .any(|op| matches!(op, WindowOp::Rank | WindowOp::DenseRank));
            if let Some((prec, foll)) = bounded_rows_offsets(spec.frame)
                && !has_rank_ops
            {
                let out = eval_bounded_block(&combined, None, 0, n, 0, n, prec, foll, &spec.funcs)?;
                return Ok(split_dense_owned_batch(out));
            }
            let order: Vec<u32> = (0..n as u32).collect();
            let out = build_partition_batch_auto(&combined, &order, spec, true)?;
            return Ok(split_dense_owned_batch(out));
        }
        let order = sort_dense_indices(&combined, &spec.order_by, CmpMode::Sql3vl)?;
        if n >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1 {
            return eval_single_partition_parallel(&combined, Some(&order), spec, exec, cancel);
        }
        let out = build_partition_batch_auto(&combined, &order, spec, false)?;
        return Ok(split_dense_owned_batch(out));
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
                buckets[(h >> 58) as usize].push((k as u64, r as u32));
            }
        } else {
            for r in 0..n {
                let h = hash_partition_row(&combined, r, &spec.partition_by, seed);
                buckets[(h >> 58) as usize].push((h, r as u32));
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
                        local[(h >> 58) as usize].push((k as u64, r as u32));
                    }
                } else {
                    for r in lo..hi {
                        let h = hash_partition_row(&combined, r, &spec.partition_by, seed);
                        local[(h >> 58) as usize].push((h, r as u32));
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
                || is_dense_sorted_parallel(&combined, &spec.order_by, CmpMode::Sql3vl, exec);
            if already_sorted {
                return eval_single_partition_parallel(&combined, None, spec, exec, cancel);
            }
            let order = sort_dense_indices(&combined, &spec.order_by, CmpMode::Sql3vl)?;
            return eval_single_partition_parallel(&combined, Some(&order), spec, exec, cancel);
        }
    }

    let num_active = non_empty_buckets.len();
    let workers = exec.parallelism().min(num_active).max(1);
    type BucketOut = Option<Result<Vec<OwnedBatch>, EngineError>>;
    let results: SyncLock<Vec<BucketOut>> = SyncLock::new((0..num_active).map(|_| None).collect());
    let next_idx = AtomicUsize::new(0);

    let eval_bucket = |slot: usize| -> Result<Vec<OwnedBatch>, EngineError> {
        let b_id = non_empty_buckets[slot];
        let mut groups: Vec<(u64, Vec<u32>)> = Vec::new();
        if single_i64_part_col.is_some() {
            for wb in &worker_buckets {
                for &(k_bits, r) in &wb[b_id] {
                    if let Some((_, grows)) = groups.iter_mut().find(|(gk, _)| *gk == k_bits) {
                        grows.push(r);
                    } else {
                        groups.push((k_bits, vec![r]));
                    }
                }
            }
        } else {
            for wb in &worker_buckets {
                for &(h, r) in &wb[b_id] {
                    let mut placed = false;
                    for (gh, grows) in &mut groups {
                        if *gh == h
                            && partition_rows_equal(
                                &combined,
                                grows[0] as usize,
                                r as usize,
                                &spec.partition_by,
                            )
                        {
                            grows.push(r);
                            placed = true;
                            break;
                        }
                    }
                    if !placed {
                        groups.push((h, vec![r]));
                    }
                }
            }
        }

        let mut bucket_batches = Vec::new();
        for (_, mut rows) in groups {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            sort_subset_rows(&combined, &mut rows, &spec.order_by);
            let part_batch = build_partition_batch_auto(&combined, &rows, spec, false)?;
            bucket_batches.extend(split_dense_owned_batch(part_batch));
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

        let spec = WindowSpec {
            partition_by: Vec::new(),
            order_by: vec![SortKey::asc(0)],
            frame: WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
            },
            funcs: vec![
                WindowOp::Sum(1),
                WindowOp::Avg(1),
                WindowOp::Min(1),
                WindowOp::Max(1),
            ],
        };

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

        let spec = WindowSpec {
            partition_by: vec![0],
            order_by: vec![SortKey::asc(1)],
            frame: WindowFrame {
                kind: FrameKind::Range,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
            },
            funcs: vec![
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
        };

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

            let direct_spec = WindowSpec {
                partition_by: Vec::new(),
                order_by: vec![SortKey::asc(0)],
                frame: WindowFrame {
                    kind: FrameKind::Rows,
                    start: FrameBound::Preceding(1),
                    end: FrameBound::CurrentRow,
                },
                funcs: vec![WindowOp::Min(1), WindowOp::Max(1)],
            };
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
            let spec = WindowSpec {
                partition_by: Vec::new(),
                order_by: vec![SortKey {
                    col: 0,
                    descending,
                    nulls_first: false,
                }],
                frame: WindowFrame {
                    kind: FrameKind::Range,
                    start: FrameBound::Preceding(1),
                    end: FrameBound::Following(1),
                },
                funcs: vec![WindowOp::CountStar, WindowOp::Sum(1)],
            };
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
        let neg_spec = WindowSpec {
            partition_by: Vec::new(),
            order_by: vec![SortKey::asc(0)],
            frame: WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(-1),
                end: FrameBound::CurrentRow,
            },
            funcs: vec![WindowOp::CountStar],
        };
        assert!(matches!(
            eval_window(&[batch.clone()], &neg_spec, &InlineExecutor, &NeverCancel),
            Err(EngineError::InvalidPlan(_))
        ));

        // Following(i64::MAX) must saturate cleanly without overflow or truncation.
        let max_spec = WindowSpec {
            partition_by: Vec::new(),
            order_by: vec![SortKey::asc(0)],
            frame: WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::CurrentRow,
                end: FrameBound::Following(i64::MAX),
            },
            funcs: vec![WindowOp::CountStar, WindowOp::Sum(0)],
        };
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
        let date_spec = WindowSpec {
            partition_by: Vec::new(),
            order_by: Vec::new(),
            frame: WindowFrame::default(),
            funcs: vec![WindowOp::Sum(0)],
        };
        assert!(matches!(
            window_output_schema(&[LogicalType::Date32], &date_spec),
            Err(EngineError::TypeMismatch(_))
        ));
    }
}
