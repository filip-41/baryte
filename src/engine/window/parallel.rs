//! Parallel single-partition window evaluation: bounded `ROWS` halo blocks and generic
//! `WindowMonoid` two-pass block prefix reductions reusing [`super::segtree`].

use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{CmpMode, FrameBound, FrameExclude, FrameKind, WindowOp, WindowSpec};
use crate::model::columnar::{
    BATCH_SIZE, ColumnData, ColumnVector, LogicalType, OwnedBatch, ValidityBitmap, VectorBatch,
};

use super::super::eval_ops::{extract_col_f64, extract_col_i128};
use super::super::sort::{
    col_row_is_null, copy_non_null_row, push_default_slot, split_dense_owned_batch,
};
use super::super::{EngineError, unwrap_dict_type};
use super::agg::{
    PartitionFrame, copy_or_null_row, eval_bounded_f64_minmax_direct, eval_bounded_f64_sum_direct,
    eval_lag_lead_slice, eval_op_on_partition, finish_col_vec,
};
use super::frame::bounded_rows_offsets;
use super::segtree::{CountMonoid, MinMaxRowMonoid, SumF64Monoid, SumI128Monoid, WindowMonoid};
use super::{build_partition_batches_auto, needs_full_partition_ops, sum_output_type};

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
    dst.extend(rows.iter().map(|&r| src[r as usize]));
    dst
}

impl ChunkVecPool {
    #[inline]
    pub(crate) fn recycle_col_data(&mut self, data: ColumnData<'_>) {
        macro_rules! rec {
            ($pool:expr, $v:expr) => {
                if $v.capacity() == BATCH_SIZE && $pool.len() < MAX_POOLED_PER_TYPE {
                    let mut v = $v;
                    v.clear();
                    $pool.push(v);
                }
            };
        }
        match data {
            ColumnData::FlatI32(v) => rec!(self.i32s, v),
            ColumnData::FlatI64(v) => rec!(self.i64s, v),
            ColumnData::FlatU64(v) => rec!(self.u64s, v),
            ColumnData::FlatI128(v) => rec!(self.i128s, v),
            ColumnData::FlatF64(v) => rec!(self.f64s, v),
            ColumnData::FlatBool(v) => rec!(self.bools, v),
            _ => {}
        }
    }
}

#[inline]
fn is_flat_non_null_col(col: &ColumnVector<'_>) -> bool {
    col.is_fast_all_valid() && col.is_flat_fixed()
}

#[inline]
fn copy_or_gather_flat_col(
    col: &ColumnVector<'_>,
    full_order: Option<&[u32]>,
    lo: usize,
    hi: usize,
    pool: Option<&mut ChunkVecPool>,
) -> ColumnVector<'static> {
    macro_rules! flat_map {
        ($fn:ident, $arg:expr) => {
            match &col.data {
                ColumnData::FlatI32(v) => {
                    ColumnData::FlatI32($fn(v, $arg, pool.map(|p| &mut p.i32s)))
                }
                ColumnData::FlatI64(v) => {
                    ColumnData::FlatI64($fn(v, $arg, pool.map(|p| &mut p.i64s)))
                }
                ColumnData::FlatU64(v) => {
                    ColumnData::FlatU64($fn(v, $arg, pool.map(|p| &mut p.u64s)))
                }
                ColumnData::FlatI128(v) => {
                    ColumnData::FlatI128($fn(v, $arg, pool.map(|p| &mut p.i128s)))
                }
                ColumnData::FlatF64(v) => {
                    ColumnData::FlatF64($fn(v, $arg, pool.map(|p| &mut p.f64s)))
                }
                ColumnData::FlatBool(v) => {
                    ColumnData::FlatBool($fn(v, $arg, pool.map(|p| &mut p.bools)))
                }
                _ => unreachable!(),
            }
        };
    }
    let data = match full_order {
        None => flat_map!(copy_flat_range, (lo, hi)),
        Some(ord) => flat_map!(gather_flat_rows, &ord[lo..hi]),
    };
    ColumnVector::new(unwrap_dict_type(&col.logical_type), data)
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
    combined
        .columns
        .iter()
        .map(|col| {
            if is_flat_non_null_col(col) && col.absent().is_none() {
                return copy_or_gather_flat_col(col, full_order, start, end, None);
            }
            let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), block_len);
            let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
            for dst_r in 0..block_len {
                let phys = full_order.map_or(start + dst_r, |ord| ord[start + dst_r] as usize);
                copy_or_null_row(
                    col,
                    phys,
                    dst_r,
                    block_len,
                    &mut dst.data,
                    &mut bm,
                    &mut ab,
                    &mut arena,
                );
            }
            finish_col_vec(&mut dst, bm, ab, &mut arena);
            dst
        })
        .collect()
}

/// Parallel work-stealing block driver collecting one `T` per block in `0..num_blocks`.
pub(super) fn run_blocks_parallel<T: Send>(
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
    let has_non_par_ops = needs_full_partition_ops(&spec.funcs)
        || spec.funcs.iter().any(|op| {
            matches!(
                op,
                WindowOp::FirstValue { .. }
                    | WindowOp::LastValue { .. }
                    | WindowOp::NthValue { .. }
            )
        });

    if workers <= 1 || has_non_par_ops || (small_bounded_rows.is_none() && !unbounded_prefix_rows) {
        return build_partition_batches_auto(combined, order, spec, cmp_mode, None);
    }

    let block_size = n.div_ceil(workers);
    if let Some(span) = small_bounded_rows {
        let b_sz = block_size
            .clamp(BATCH_SIZE, BOUNDED_BLOCK_ROWS)
            .next_multiple_of(BATCH_SIZE);
        let results = run_blocks_parallel(n.div_ceil(b_sz), workers, exec, cancel, |b_idx| {
            let range = (b_idx * b_sz, ((b_idx + 1) * b_sz).min(n));
            eval_bounded_block_split(combined, order, range, span, cmp_mode, &spec.funcs, None)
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
        (workers, block_size),
        exec,
        cancel,
    )
}

/// Evaluates a bounded `ROWS` block directly into `BATCH_SIZE` [`OwnedBatch`]es.
pub(super) fn eval_bounded_block_split(
    combined: &OwnedBatch,
    full_order: Option<&[u32]>,
    (start, end): (usize, usize),
    span: (usize, usize),
    cmp_mode: CmpMode,
    funcs: &[WindowOp],
    mut pool: Option<&mut ChunkVecPool>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let block_len = end - start;
    if block_len == 0 {
        return Ok(Vec::new());
    }
    let n = full_order.map_or(combined.len(), <[u32]>::len);
    let (halo_start, halo_end) = (
        start.saturating_sub(span.0),
        end.saturating_add(span.1).min(n),
    );
    let (local, sub_len) = (
        (start - halo_start, end - halo_start),
        halo_end - halo_start,
    );
    let halo_ord = full_order.map(|o| &o[halo_start..halo_end]);
    let mut gathered_f64: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut win_cols = Vec::with_capacity(funcs.len());
    let mut lazy_fallback = None;

    for op in funcs {
        let col = match *op {
            WindowOp::RowNumber => ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(((start + 1) as i64..=end as i64).collect()),
            ),
            WindowOp::Sum(c) | WindowOp::Min(c) | WindowOp::Max(c)
                if combined.columns[c].is_fast_all_valid()
                    && matches!(combined.columns[c].data, ColumnData::FlatF64(_)) =>
            {
                let ColumnData::FlatF64(vals) = &combined.columns[c].data else {
                    unreachable!()
                };
                // Gather each referenced non-null FlatF64 column once per indirect halo block.
                let src = if let Some(ord) = halo_ord {
                    let idx = match gathered_f64.iter().position(|(col, _)| *col == c) {
                        Some(i) => i,
                        None => {
                            gathered_f64.push((c, gather_flat_rows(vals, ord, None)));
                            gathered_f64.len() - 1
                        }
                    };
                    gathered_f64[idx].1.as_slice()
                } else {
                    &vals[halo_start..halo_end]
                };
                if matches!(op, WindowOp::Sum(_)) {
                    eval_bounded_f64_sum_direct(src, local, span)
                } else {
                    eval_bounded_f64_minmax_direct(
                        src,
                        local,
                        span,
                        cmp_mode,
                        matches!(op, WindowOp::Max(_)),
                    )
                }
            }
            WindowOp::Lag {
                col,
                offset,
                ref default,
                ..
            }
            | WindowOp::Lead {
                col,
                offset,
                ref default,
                ..
            } => eval_lag_lead_slice(
                &combined.columns[col],
                full_order,
                n,
                (start, end),
                offset,
                matches!(op, WindowOp::Lag { .. }),
                default.as_ref(),
            )?,
            ref other => {
                let needs_slice = local != (0, sub_len);
                let (sub_order, sub_bounds, slice_sel) = lazy_fallback.get_or_insert_with(|| {
                    let sub_ord = halo_ord.map_or_else(
                        || (halo_start as u32..halo_end as u32).collect(),
                        <[u32]>::to_vec,
                    );
                    let sb: Vec<(usize, usize)> = (0..sub_len)
                        .map(|i| {
                            (
                                i.saturating_sub(span.0),
                                i.saturating_add(span.1).min(sub_len - 1),
                            )
                        })
                        .collect();
                    let ss = if needs_slice {
                        (local.0 as u32..local.1 as u32).collect()
                    } else {
                        Vec::new()
                    };
                    (sub_ord, sb, ss)
                });
                let pf = PartitionFrame {
                    order: sub_order,
                    peer_start: &[],
                    peer_end: &[],
                    bounds: sub_bounds,
                    kind: FrameKind::Rows,
                    exclude: FrameExclude::NoOthers,
                };
                let mut full_sub = eval_op_on_partition(combined, pf, cmp_mode, other)?;
                if needs_slice {
                    full_sub.compact_by_sel(slice_sel);
                }
                full_sub
            }
        };
        win_cols.push(col);
    }

    if combined.columns.iter().all(is_flat_non_null_col)
        && win_cols.iter().all(is_flat_non_null_col)
    {
        let num_chunks = block_len.div_ceil(BATCH_SIZE);
        let mut out_batches = Vec::with_capacity(num_chunks);
        for chunk_idx in 0..num_chunks {
            let (lo, hi) = (
                chunk_idx * BATCH_SIZE,
                ((chunk_idx + 1) * BATCH_SIZE).min(block_len),
            );
            let mut cols = Vec::with_capacity(combined.columns.len() + win_cols.len());
            for (c_idx, col) in combined.columns.iter().enumerate() {
                if let Some((_, gvals)) = gathered_f64.iter().find(|(c, _)| *c == c_idx) {
                    let data = ColumnData::FlatF64(copy_flat_range(
                        gvals,
                        (local.0 + lo, local.0 + hi),
                        pool.as_deref_mut().map(|p| &mut p.f64s),
                    ));
                    cols.push(ColumnVector::new(LogicalType::Float64, data));
                } else {
                    cols.push(copy_or_gather_flat_col(
                        col,
                        full_order,
                        start + lo,
                        start + hi,
                        pool.as_deref_mut(),
                    ));
                }
            }
            for wcol in &win_cols {
                cols.push(copy_or_gather_flat_col(
                    wcol,
                    None,
                    lo,
                    hi,
                    pool.as_deref_mut(),
                ));
            }
            out_batches.push(VectorBatch::dense(cols, hi - lo, 0));
        }
        return Ok(out_batches);
    }

    let mut out_cols = copy_input_columns_range(combined, full_order, start, end);
    out_cols.extend(win_cols);
    Ok(split_dense_owned_batch(VectorBatch::dense(
        out_cols, block_len, 0,
    )))
}

/// Generic two-pass parallel block prefix scan over any associative [`WindowMonoid`].
#[allow(clippy::too_many_arguments)]
fn parallel_monoid_prefix<M: WindowMonoid + Sync>(
    monoid: &M,
    n: usize,
    (workers, block_size, num_blocks): (usize, usize, usize),
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    leaf: impl Fn(usize) -> M::Item + Sync,
    emit_block: impl Fn(usize, usize, M::Item) -> ColumnVector<'static> + Sync,
) -> Result<Vec<ColumnVector<'static>>, EngineError>
where
    M::Item: Send + Sync,
{
    let block_totals = run_blocks_parallel(num_blocks, workers, exec, cancel, |b| {
        (b * block_size..((b + 1) * block_size).min(n))
            .fold(monoid.identity(), |acc, i| monoid.combine(&acc, &leaf(i)))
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
    (workers, block_size): (usize, usize),
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let num_blocks = n.div_ceil(block_size);
    let phys_at = |i: usize| order.map_or(i, |o| o[i] as usize);
    let mut per_func_blocks: Vec<Vec<ColumnVector<'static>>> = Vec::with_capacity(funcs.len());
    macro_rules! run_prefix {
        ($monoid:expr, $leaf:expr, $emit:expr) => {
            parallel_monoid_prefix(
                $monoid,
                n,
                (workers, block_size, num_blocks),
                exec,
                cancel,
                $leaf,
                $emit,
            )?
        };
    }

    for op in funcs {
        let blocks = match *op {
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
                let col_opt = match *op {
                    WindowOp::Count(c) => Some(&combined.columns[c]),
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
                let (is_avg, src) = (matches!(op, WindowOp::Avg(_)), &combined.columns[c]);
                let out_ty = sum_output_type(&src.logical_type)?;
                macro_rules! prefix_sum_avg {
                    ($monoid:expr, $extract:ident, $z_out:expr, $ty:expr, $var:ident, |$acc:ident, $cnt:ident| $emit:expr) => {{
                        let read = |i: usize| {
                            let p = phys_at(i);
                            (!col_row_is_null(src, p))
                                .then(|| $extract(src, p))
                                .flatten()
                        };
                        run_prefix!(
                            $monoid,
                            |i| read(i).map_or(($monoid).identity(), |v| (v, 1)),
                            |s, e, mut st| {
                                let (mut out, mut bm, mut any_null) = (
                                    Vec::with_capacity(e - s),
                                    ValidityBitmap::all_valid(e - s),
                                    false,
                                );
                                for i in s..e {
                                    if let Some(v) = read(i) {
                                        st = ($monoid).combine(&st, &(v, 1));
                                    }
                                    let ($acc, $cnt) = st;
                                    if $cnt == 0 {
                                        bm.set_null(i - s);
                                        any_null = true;
                                        out.push($z_out);
                                    } else {
                                        out.push($emit);
                                    }
                                }
                                ColumnVector::with_validity(
                                    $ty,
                                    ColumnData::$var(out),
                                    any_null.then_some(bm),
                                )
                            }
                        )
                    }};
                }
                match (&out_ty, is_avg) {
                    (LogicalType::Float64, _) => prefix_sum_avg!(
                        &SumF64Monoid,
                        extract_col_f64,
                        0.0f64,
                        LogicalType::Float64,
                        FlatF64,
                        |acc, cnt| if is_avg { acc / cnt as f64 } else { acc }
                    ),
                    (_, true) => {
                        let scale = match out_ty {
                            LogicalType::Decimal { scale, .. } => scale,
                            _ => 0,
                        };
                        prefix_sum_avg!(
                            &SumI128Monoid,
                            extract_col_i128,
                            0.0f64,
                            LogicalType::Float64,
                            FlatF64,
                            |acc, cnt| super::super::eval_ops::decimal_to_f64(acc, scale)
                                / cnt as f64
                        )
                    }
                    (_, false) => prefix_sum_avg!(
                        &SumI128Monoid,
                        extract_col_i128,
                        0i128,
                        out_ty.clone(),
                        FlatI128,
                        |acc, _cnt| acc
                    ),
                }
            }
            WindowOp::Min(c) | WindowOp::Max(c) => {
                let src = &combined.columns[c];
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
                        let mut dst =
                            ColumnVector::new_empty(unwrap_dict_type(&src.logical_type), e - s);
                        let (mut bm, mut any_null, mut arena) =
                            (ValidityBitmap::all_valid(e - s), false, Vec::new());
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
                        finish_col_vec(&mut dst, any_null.then_some(bm), None, &mut arena);
                        dst
                    }
                )
            }
            WindowOp::Lag {
                col,
                offset,
                ref default,
                ..
            }
            | WindowOp::Lead {
                col,
                offset,
                ref default,
                ..
            } => {
                let is_lag = matches!(op, WindowOp::Lag { .. });
                (0..num_blocks)
                    .map(|b| {
                        eval_lag_lead_slice(
                            &combined.columns[col],
                            order,
                            n,
                            (b * block_size, ((b + 1) * block_size).min(n)),
                            offset,
                            is_lag,
                            default.as_ref(),
                        )
                    })
                    .collect::<Result<Vec<_>, EngineError>>()?
            }
            _ => unreachable!(),
        };
        per_func_blocks.push(blocks);
    }

    let mut out_batches = Vec::with_capacity(n.div_ceil(BATCH_SIZE));
    let mut iters: Vec<_> = per_func_blocks
        .into_iter()
        .map(IntoIterator::into_iter)
        .collect();
    for b in 0..num_blocks {
        let (s, e) = (b * block_size, ((b + 1) * block_size).min(n));
        let mut cols = copy_input_columns_range(combined, order, s, e);
        cols.extend(iters.iter_mut().map(|it| it.next().unwrap()));
        out_batches.extend(split_dense_owned_batch(VectorBatch::dense(cols, e - s, 0)));
    }
    for (seq, b) in out_batches.iter_mut().enumerate() {
        b.batch_seq = seq as u64;
    }
    Ok(out_batches)
}
