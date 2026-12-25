//! Parallel single-partition window evaluation: bounded `ROWS` halo blocks and generic
//! `WindowMonoid` two-pass block prefix reductions reusing [`super::segtree`].

use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{
    CmpMode, FrameBound, FrameExclude, FrameKind, NullTreatment, WindowOp, WindowSpec,
};
use crate::model::columnar::{
    BATCH_SIZE, ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, ValidityBitmap,
    VectorBatch,
};

use super::super::eval_ops::{extract_col_f64, extract_col_i128};
use super::super::sort::{
    col_row_is_null, copy_non_null_row, flush_col_arena, push_default_slot, record_null_absent,
    split_dense_owned_batch,
};
use super::super::{EngineError, unwrap_dict_type};
use super::agg::{
    eval_bounded_f64_minmax_direct, eval_bounded_f64_sum_direct, eval_lag_lead_slice,
    eval_op_on_partition,
};
use super::frame::bounded_rows_offsets;
use super::segtree::{CountMonoid, MinMaxRowMonoid, SumF64Monoid, SumI128Monoid, WindowMonoid};
use super::{build_partition_batches_auto, sum_output_type};

/// Cache-friendly bounded-ROWS block size (`65_536` rows = 32 `BATCH_SIZE` chunks).
pub(super) const BOUNDED_BLOCK_ROWS: usize = 65_536;

/// Worker-local recycle pool for exact-`BATCH_SIZE` flat column `Vec`s transferred directly from
/// consumed staging chunks into final output `OwnedBatch`es.
#[derive(Default)]
pub(crate) struct ChunkVecPool {
    i32s: Vec<Vec<i32>>,
    i64s: Vec<Vec<i64>>,
    u64s: Vec<Vec<u64>>,
    i128s: Vec<Vec<i128>>,
    f64s: Vec<Vec<f64>>,
    bools: Vec<Vec<u8>>,
}

const MAX_POOLED_PER_TYPE: usize = 1024;

#[inline]
fn take_vec<T>(pool: Option<&mut Vec<Vec<T>>>, cap: usize) -> Vec<T> {
    pool.and_then(Vec::pop)
        .unwrap_or_else(|| Vec::with_capacity(cap))
}

#[inline]
fn copy_flat_range<T: Copy>(
    v: &[T],
    (lo, hi): (usize, usize),
    pool: Option<&mut Vec<Vec<T>>>,
) -> Vec<T> {
    let mut dst = take_vec(pool, hi - lo);
    dst.extend_from_slice(&v[lo..hi]);
    dst
}

#[inline]
fn gather_flat_rows<T: Copy>(src: &[T], rows: &[u32], pool: Option<&mut Vec<Vec<T>>>) -> Vec<T> {
    let mut dst = take_vec(pool, rows.len());
    for &r in rows {
        dst.push(src[r as usize]);
    }
    dst
}

macro_rules! dispatch_flat_col {
    ($data:expr, $pool:expr, $fn:ident, $arg:expr) => {
        match $data {
            ColumnData::FlatI32(v) => ColumnData::FlatI32($fn(v, $arg, $pool.map(|p| &mut p.i32s))),
            ColumnData::FlatI64(v) => ColumnData::FlatI64($fn(v, $arg, $pool.map(|p| &mut p.i64s))),
            ColumnData::FlatU64(v) => ColumnData::FlatU64($fn(v, $arg, $pool.map(|p| &mut p.u64s))),
            ColumnData::FlatI128(v) => {
                ColumnData::FlatI128($fn(v, $arg, $pool.map(|p| &mut p.i128s)))
            }
            ColumnData::FlatF64(v) => ColumnData::FlatF64($fn(v, $arg, $pool.map(|p| &mut p.f64s))),
            ColumnData::FlatBool(v) => {
                ColumnData::FlatBool($fn(v, $arg, $pool.map(|p| &mut p.bools)))
            }
            _ => unreachable!(),
        }
    };
}

impl ChunkVecPool {
    #[inline]
    pub(crate) fn recycle_col_data(&mut self, data: ColumnData<'_>) {
        macro_rules! recycle {
            ($pool:expr, $v:expr) => {
                if $v.capacity() == BATCH_SIZE && $pool.len() < MAX_POOLED_PER_TYPE {
                    let mut v = $v;
                    v.clear();
                    $pool.push(v);
                }
            };
        }
        match data {
            ColumnData::FlatI32(v) => recycle!(self.i32s, v),
            ColumnData::FlatI64(v) => recycle!(self.i64s, v),
            ColumnData::FlatU64(v) => recycle!(self.u64s, v),
            ColumnData::FlatI128(v) => recycle!(self.i128s, v),
            ColumnData::FlatF64(v) => recycle!(self.f64s, v),
            ColumnData::FlatBool(v) => recycle!(self.bools, v),
            _ => {}
        }
    }
}

#[inline]
fn is_flat_non_null_col(col: &ColumnVector<'_>) -> bool {
    col.is_fast_all_valid()
        && matches!(
            col.data,
            ColumnData::FlatI32(_)
                | ColumnData::FlatI64(_)
                | ColumnData::FlatU64(_)
                | ColumnData::FlatI128(_)
                | ColumnData::FlatF64(_)
                | ColumnData::FlatBool(_)
        )
}

/// Copies input columns over `[start..end]` (or `full_order[start..end]`) into fresh output
/// columns owning their own backing buffers.
pub(super) fn copy_input_columns_range(
    combined: &OwnedBatch,
    full_order: Option<&[u32]>,
    start: usize,
    end: usize,
) -> Vec<ColumnVector<'static>> {
    let block_len = end - start;
    let mut out_cols = Vec::with_capacity(combined.columns.len());

    for col in &combined.columns {
        if is_flat_non_null_col(col) && col.absent().is_none() {
            let data = match full_order {
                None => dispatch_flat_col!(
                    &col.data,
                    None::<&mut ChunkVecPool>,
                    copy_flat_range,
                    (start, end)
                ),
                Some(ord) => dispatch_flat_col!(
                    &col.data,
                    None::<&mut ChunkVecPool>,
                    gather_flat_rows,
                    &ord[start..end]
                ),
            };
            out_cols.push(ColumnVector::new(unwrap_dict_type(&col.logical_type), data));
            continue;
        }
        let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), block_len);
        let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
        for dst_r in 0..block_len {
            let phys = full_order.map_or(start + dst_r, |ord| ord[start + dst_r] as usize);
            if col_row_is_null(col, phys) {
                record_null_absent(col, phys, dst_r, block_len, &mut bm, &mut ab);
                push_default_slot(&mut dst.data);
            } else {
                copy_non_null_row(col, phys, &mut dst.data, &mut arena);
            }
        }
        let _ = flush_col_arena(&mut dst.data, &mut arena, None);
        dst.set_validity_and_absent(
            bm.filter(|b| !b.all_are_valid()),
            ab.filter(|b| b.count_valid() > 0),
        );
        out_cols.push(dst);
    }
    out_cols
}

/// Parallel work-stealing block driver collecting one `T` per block in `0..num_blocks`.
fn run_blocks_parallel<T: Send>(
    num_blocks: usize,
    workers: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    f: impl Fn(usize) -> T + Sync,
) -> Result<Vec<T>, EngineError> {
    let slots: SyncLock<Vec<Option<T>>> = SyncLock::new((0..num_blocks).map(|_| None).collect());
    let next = AtomicUsize::new(0);
    exec.run_parallel(workers, &|_, _| loop {
        if cancel.is_cancelled() {
            break;
        }
        let b = next.fetch_add(1, AtomicOrdering::Relaxed);
        if b >= num_blocks {
            break;
        }
        let val = f(b);
        slots.with(|s| s[b] = Some(val));
    });
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    Ok(slots.into_inner().into_iter().flatten().collect())
}

/// Evaluates a single-partition query using parallel block evaluation with preceding halos for
/// bounded `ROWS` frames and generic two-pass `WindowMonoid` block prefix reductions for
/// `UNBOUNDED PRECEDING..CURRENT ROW` frames.
pub(super) fn eval_single_partition_parallel(
    combined: &OwnedBatch,
    order: Option<&[u32]>,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = order.map_or(combined.len(), <[u32]>::len);
    let workers = exec.parallelism().min(n / 4096).max(1);
    let bounded_rows = bounded_rows_offsets(spec.frame);
    let small_bounded_rows =
        bounded_rows.filter(|&(p, f)| p.saturating_add(f) <= BOUNDED_BLOCK_ROWS);
    let unbounded_prefix_rows = spec.frame.exclude == FrameExclude::NoOthers
        && (matches!(
            (spec.frame.kind, spec.frame.start, spec.frame.end),
            (
                FrameKind::Rows,
                FrameBound::UnboundedPreceding,
                FrameBound::CurrentRow
            )
        ) || matches!(bounded_rows, Some((p, 0)) if p >= n));
    let has_non_par_ops = spec.funcs.iter().any(|op| {
        matches!(
            op,
            WindowOp::Rank
                | WindowOp::DenseRank
                | WindowOp::FirstValue { .. }
                | WindowOp::LastValue { .. }
                | WindowOp::NthValue { .. }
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

    if workers <= 1 || has_non_par_ops || (small_bounded_rows.is_none() && !unbounded_prefix_rows) {
        return build_partition_batches_auto(combined, order, spec, cmp_mode, None);
    }

    let block_size = n.div_ceil(workers);
    if let Some((prec, foll)) = small_bounded_rows {
        let b_sz = block_size
            .clamp(BATCH_SIZE, BOUNDED_BLOCK_ROWS)
            .next_multiple_of(BATCH_SIZE);
        let results = run_blocks_parallel(n.div_ceil(b_sz), workers, exec, cancel, |b_idx| {
            let (start, end) = (b_idx * b_sz, ((b_idx + 1) * b_sz).min(n));
            eval_bounded_block_split(
                combined,
                order,
                start,
                end,
                start.saturating_sub(prec),
                end.saturating_add(foll).min(n),
                prec,
                foll,
                cmp_mode,
                &spec.funcs,
                None,
            )
        })?;
        let mut out_batches = Vec::with_capacity(n.div_ceil(BATCH_SIZE));
        for res in results {
            out_batches.extend(res?);
        }
        for (seq, b) in out_batches.iter_mut().enumerate() {
            b.batch_seq = seq as u64;
        }
        return Ok(out_batches);
    }

    eval_unbounded_prefix_parallel(
        combined,
        order,
        n,
        cmp_mode,
        &spec.funcs,
        workers,
        block_size,
        n.div_ceil(block_size),
        exec,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_bounded_win_cols(
    combined: &OwnedBatch,
    full_order: Option<&[u32]>,
    start: usize,
    end: usize,
    halo_start: usize,
    halo_end: usize,
    prec: usize,
    foll: usize,
    cmp_mode: CmpMode,
    funcs: &[WindowOp],
) -> Result<Vec<ColumnVector<'static>>, EngineError> {
    let (local_start, local_end, sub_len) =
        (start - halo_start, end - halo_start, halo_end - halo_start);
    let mut win_cols = Vec::with_capacity(funcs.len());
    let mut lazy_fallback = None;

    for op in funcs {
        let col = match op {
            WindowOp::RowNumber => ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(((start + 1) as i64..=end as i64).collect()),
            ),
            WindowOp::Sum(c)
                if combined.columns[*c].is_fast_all_valid()
                    && let ColumnData::FlatF64(vals) = &combined.columns[*c].data =>
            {
                eval_bounded_f64_sum_direct(
                    vals,
                    full_order.map(|o| &o[halo_start..halo_end]),
                    halo_start,
                    sub_len,
                    local_start,
                    local_end,
                    prec,
                    foll,
                )
            }
            WindowOp::Min(c) | WindowOp::Max(c)
                if combined.columns[*c].is_fast_all_valid()
                    && let ColumnData::FlatF64(vals) = &combined.columns[*c].data =>
            {
                eval_bounded_f64_minmax_direct(
                    vals,
                    full_order.map(|o| &o[halo_start..halo_end]),
                    halo_start,
                    sub_len,
                    local_start,
                    local_end,
                    prec,
                    foll,
                    cmp_mode,
                    matches!(op, WindowOp::Max(_)),
                )
            }
            WindowOp::Lag {
                col,
                offset,
                default,
                ..
            }
            | WindowOp::Lead {
                col,
                offset,
                default,
                ..
            } => eval_lag_lead_slice(
                &combined.columns[*col],
                full_order,
                full_order.map_or(combined.len(), <[u32]>::len),
                start,
                end,
                *offset,
                matches!(op, WindowOp::Lag { .. }),
                default.as_ref(),
            )?,
            other => {
                let needs_slice = local_start != 0 || local_end != sub_len;
                let (sub_order, sub_bounds, slice_sel) = lazy_fallback.get_or_insert_with(|| {
                    let sub_ord = full_order.map_or_else(
                        || (halo_start as u32..halo_end as u32).collect(),
                        |o| o[halo_start..halo_end].to_vec(),
                    );
                    let sb: Vec<(usize, usize)> = (0..sub_len)
                        .map(|i| {
                            (
                                i.saturating_sub(prec),
                                i.saturating_add(foll).min(sub_len - 1),
                            )
                        })
                        .collect();
                    let ss = if needs_slice {
                        (local_start as u32..local_end as u32).collect()
                    } else {
                        Vec::new()
                    };
                    (sub_ord, sb, ss)
                });
                let mut full_sub = eval_op_on_partition(
                    combined,
                    sub_order,
                    &[],
                    &[],
                    sub_bounds,
                    FrameKind::Rows,
                    FrameExclude::NoOthers,
                    cmp_mode,
                    other,
                )?;
                if needs_slice {
                    full_sub.compact_by_sel(slice_sel);
                }
                full_sub
            }
        };
        win_cols.push(col);
    }
    Ok(win_cols)
}

/// Evaluates a bounded `ROWS` block directly into `BATCH_SIZE` [`OwnedBatch`]es.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_bounded_block_split(
    combined: &OwnedBatch,
    full_order: Option<&[u32]>,
    start: usize,
    end: usize,
    halo_start: usize,
    halo_end: usize,
    prec: usize,
    foll: usize,
    cmp_mode: CmpMode,
    funcs: &[WindowOp],
    mut pool: Option<&mut ChunkVecPool>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let block_len = end - start;
    if block_len == 0 {
        return Ok(Vec::new());
    }
    let all_in_flat = combined.columns.iter().all(is_flat_non_null_col);
    let win_cols = eval_bounded_win_cols(
        combined, full_order, start, end, halo_start, halo_end, prec, foll, cmp_mode, funcs,
    )?;

    if all_in_flat && win_cols.iter().all(is_flat_non_null_col) {
        let num_chunks = block_len.div_ceil(BATCH_SIZE);
        let mut out_batches = Vec::with_capacity(num_chunks);
        for chunk_idx in 0..num_chunks {
            let (lo, hi) = (
                chunk_idx * BATCH_SIZE,
                ((chunk_idx + 1) * BATCH_SIZE).min(block_len),
            );
            let mut cols = Vec::with_capacity(combined.columns.len() + win_cols.len());
            for col in &combined.columns {
                let data = match full_order {
                    None => dispatch_flat_col!(
                        &col.data,
                        pool.as_deref_mut(),
                        copy_flat_range,
                        (start + lo, start + hi)
                    ),
                    Some(ord) => dispatch_flat_col!(
                        &col.data,
                        pool.as_deref_mut(),
                        gather_flat_rows,
                        &ord[start + lo..start + hi]
                    ),
                };
                cols.push(ColumnVector::new(unwrap_dict_type(&col.logical_type), data));
            }
            for wcol in &win_cols {
                cols.push(ColumnVector::new(
                    wcol.logical_type.clone(),
                    dispatch_flat_col!(&wcol.data, pool.as_deref_mut(), copy_flat_range, (lo, hi)),
                ));
            }
            out_batches.push(VectorBatch {
                columns: cols,
                sel: None,
                raw_len: hi - lo,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            });
        }
        return Ok(out_batches);
    }

    let mut out_cols = copy_input_columns_range(combined, full_order, start, end);
    out_cols.extend(win_cols);
    Ok(split_dense_owned_batch(VectorBatch {
        columns: out_cols,
        sel: None,
        raw_len: block_len,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }))
}

/// Generic two-pass parallel block prefix scan over any associative [`WindowMonoid`].
#[allow(clippy::too_many_arguments)]
fn parallel_monoid_prefix<M, FLeaf, FEmit>(
    monoid: &M,
    n: usize,
    workers: usize,
    block_size: usize,
    num_blocks: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    leaf: FLeaf,
    emit_block: FEmit,
) -> Result<Vec<ColumnVector<'static>>, EngineError>
where
    M: WindowMonoid + Sync,
    M::Item: Send + Sync,
    FLeaf: Fn(usize) -> M::Item + Sync,
    FEmit: Fn(usize, usize, M::Item) -> ColumnVector<'static> + Sync,
{
    let block_totals = run_blocks_parallel(num_blocks, workers, exec, cancel, |b| {
        let mut acc = monoid.identity();
        for i in b * block_size..((b + 1) * block_size).min(n) {
            acc = monoid.combine(&acc, &leaf(i));
        }
        acc
    })?;

    let mut running = monoid.identity();
    let prefixes: Vec<M::Item> = block_totals
        .into_iter()
        .map(|t| {
            let cur = running.clone();
            running = monoid.combine(&running, &t);
            cur
        })
        .collect();

    run_blocks_parallel(num_blocks, workers, exec, cancel, |b| {
        emit_block(
            b * block_size,
            ((b + 1) * block_size).min(n),
            prefixes[b].clone(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_unbounded_prefix_parallel(
    combined: &OwnedBatch,
    order: Option<&[u32]>,
    n: usize,
    cmp_mode: CmpMode,
    funcs: &[WindowOp],
    workers: usize,
    block_size: usize,
    num_blocks: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let phys_at = |i: usize| order.map_or(i, |o| o[i] as usize);
    let mut per_func_blocks: Vec<Vec<ColumnVector<'static>>> = Vec::with_capacity(funcs.len());

    macro_rules! run_prefix {
        ($monoid:expr, $leaf:expr, $emit:expr) => {
            parallel_monoid_prefix(
                $monoid, n, workers, block_size, num_blocks, exec, cancel, $leaf, $emit,
            )?
        };
    }

    for op in funcs {
        let blocks = match op {
            WindowOp::RowNumber => (0..num_blocks)
                .map(|b| {
                    let (s, e) = (b * block_size, ((b + 1) * block_size).min(n));
                    ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(((s + 1) as i64..=e as i64).collect()),
                    )
                })
                .collect(),
            WindowOp::CountStar | WindowOp::Count(_) => {
                let col_opt = match op {
                    WindowOp::Count(c) => Some(&combined.columns[*c]),
                    _ => None,
                };
                let is_ok = |i: usize| col_opt.is_none_or(|src| !col_row_is_null(src, phys_at(i)));
                run_prefix!(&CountMonoid, |i| i64::from(is_ok(i)), |s, e, mut acc| {
                    let mut out = Vec::with_capacity(e - s);
                    for i in s..e {
                        acc += i64::from(is_ok(i));
                        out.push(acc);
                    }
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(out))
                })
            }
            WindowOp::Sum(c) | WindowOp::Avg(c) => {
                let (is_avg, src) = (matches!(op, WindowOp::Avg(_)), &combined.columns[*c]);
                let out_ty = sum_output_type(&src.logical_type)?;
                macro_rules! prefix_sum_avg {
                    ($monoid:expr, $read:expr, $zero_acc:expr, $add:expr, $zero_out:expr, $ty_expr:expr, $var:ident, |$acc:ident, $cnt:ident| $emit_val:expr) => {
                        run_prefix!(
                            $monoid,
                            |i| ($read)(i).map_or(($zero_acc, 0), |v| (v, 1)),
                            |s, e, (mut $acc, mut $cnt)| {
                                let len = e - s;
                                let (mut out, mut bm, mut any_null) = (
                                    Vec::with_capacity(len),
                                    ValidityBitmap::all_valid(len),
                                    false,
                                );
                                for i in s..e {
                                    if let Some(v) = ($read)(i) {
                                        $acc = ($add)($acc, v);
                                        $cnt += 1;
                                    }
                                    if $cnt == 0 {
                                        bm.set_null(i - s);
                                        any_null = true;
                                        out.push($zero_out);
                                    } else {
                                        out.push($emit_val);
                                    }
                                }
                                ColumnVector::with_validity(
                                    $ty_expr,
                                    ColumnData::$var(out),
                                    any_null.then_some(bm),
                                )
                            }
                        )
                    };
                }
                if matches!(out_ty, LogicalType::Float64) {
                    let read = |i: usize| {
                        let p = phys_at(i);
                        (!col_row_is_null(src, p))
                            .then(|| extract_col_f64(src, p))
                            .flatten()
                    };
                    prefix_sum_avg!(
                        &SumF64Monoid,
                        read,
                        0.0f64,
                        |a, b| a + b,
                        0.0f64,
                        LogicalType::Float64,
                        FlatF64,
                        |acc, cnt| if is_avg { acc / cnt as f64 } else { acc }
                    )
                } else {
                    let read = |i: usize| {
                        let p = phys_at(i);
                        (!col_row_is_null(src, p))
                            .then(|| extract_col_i128(src, p))
                            .flatten()
                    };
                    let scale = match out_ty {
                        LogicalType::Decimal { scale, .. } => scale,
                        _ => 0,
                    };
                    if is_avg {
                        prefix_sum_avg!(
                            &SumI128Monoid,
                            read,
                            0i128,
                            i128::wrapping_add,
                            0.0f64,
                            LogicalType::Float64,
                            FlatF64,
                            |acc, cnt| super::super::eval_ops::decimal_to_f64(acc, scale)
                                / cnt as f64
                        )
                    } else {
                        prefix_sum_avg!(
                            &SumI128Monoid,
                            read,
                            0i128,
                            i128::wrapping_add,
                            0i128,
                            out_ty.clone(),
                            FlatI128,
                            |acc, _cnt| acc
                        )
                    }
                }
            }
            WindowOp::Min(c) | WindowOp::Max(c) => {
                let src = &combined.columns[*c];
                let monoid = MinMaxRowMonoid {
                    col: src,
                    cmp_mode,
                    is_max: matches!(op, WindowOp::Max(_)),
                };
                run_prefix!(
                    &monoid,
                    |i| {
                        let p = phys_at(i);
                        (!col_row_is_null(src, p)).then_some(p as u32)
                    },
                    |s, e, mut best| {
                        let len = e - s;
                        let mut dst =
                            ColumnVector::new_empty(unwrap_dict_type(&src.logical_type), len);
                        let (mut bm, mut any_null, mut arena) =
                            (ValidityBitmap::all_valid(len), false, Vec::new());
                        for i in s..e {
                            let p = phys_at(i);
                            if !col_row_is_null(src, p) {
                                best = monoid.combine(&best, &Some(p as u32));
                            }
                            match best {
                                Some(bp) => {
                                    copy_non_null_row(src, bp as usize, &mut dst.data, &mut arena)
                                }
                                None => {
                                    bm.set_null(i - s);
                                    any_null = true;
                                    push_default_slot(&mut dst.data);
                                }
                            }
                        }
                        let _ = flush_col_arena(&mut dst.data, &mut arena, None);
                        dst.set_arrow_validity(any_null.then_some(bm));
                        dst
                    }
                )
            }
            WindowOp::Lag {
                col,
                offset,
                default,
                ..
            }
            | WindowOp::Lead {
                col,
                offset,
                default,
                ..
            } => {
                let is_lag = matches!(op, WindowOp::Lag { .. });
                (0..num_blocks)
                    .map(|b| {
                        eval_lag_lead_slice(
                            &combined.columns[*col],
                            order,
                            n,
                            b * block_size,
                            ((b + 1) * block_size).min(n),
                            *offset,
                            is_lag,
                            default.as_ref(),
                        )
                    })
                    .collect::<Result<Vec<_>, EngineError>>()?
            }
            WindowOp::Rank
            | WindowOp::DenseRank
            | WindowOp::FirstValue { .. }
            | WindowOp::LastValue { .. }
            | WindowOp::NthValue { .. } => unreachable!(),
        };
        per_func_blocks.push(blocks);
    }

    let mut out_batches = Vec::with_capacity(n.div_ceil(BATCH_SIZE));
    for b in 0..num_blocks {
        let (s, e) = (b * block_size, ((b + 1) * block_size).min(n));
        let mut cols = copy_input_columns_range(combined, order, s, e);
        for fb in &mut per_func_blocks {
            let wcol = core::mem::replace(
                &mut fb[b],
                ColumnVector::new(
                    LogicalType::Null,
                    ColumnData::Constant {
                        value: ScalarValue::Null,
                        len: 0,
                    },
                ),
            );
            cols.push(wcol);
        }
        out_batches.extend(split_dense_owned_batch(VectorBatch {
            columns: cols,
            sel: None,
            raw_len: e - s,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }));
    }
    for (seq, b) in out_batches.iter_mut().enumerate() {
        b.batch_seq = seq as u64;
    }
    Ok(out_batches)
}
