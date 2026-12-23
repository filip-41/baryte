//! Parallel single-partition window evaluation: bounded `ROWS` halo blocks and two-pass
//! unbounded-preceding prefix block reductions.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{CmpMode, FrameBound, FrameKind, SortKey, WindowOp, WindowSpec};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue,
    ValidityBitmap, VectorBatch,
};

use super::super::sort::{
    cmp_scalars, col_row_is_null, copy_non_null_row, push_default_slot,
    push_scalar_into_col_data_with_buf_idx, split_dense_owned_batch,
};
use super::super::{EngineError, unwrap_dict_type};
use super::agg::{
    cmp_window_val, eval_bounded_f64_minmax_direct, eval_bounded_f64_sum_direct,
    eval_lag_lead_slice, eval_op_on_partition,
};
use super::frame::bounded_rows_offsets;
use super::{build_partition_batches_auto, sum_output_type};

/// Cache-friendly bounded-ROWS block size (`65_536` rows = 32 `BATCH_SIZE` chunks).
///
/// Keeps per-worker transient window arrays L2-resident (~0.5–1 MiB) and avoids holding large
/// unsplit multi-megabyte intermediate blocks across all worker threads simultaneously.
pub(super) const BOUNDED_BLOCK_ROWS: usize = 65_536;

/// Worker-local recycle pool for exact-`BATCH_SIZE` flat column `Vec`s transferred directly from
/// consumed staging chunks into final output `OwnedBatch`es, avoiding cross-thread allocator
/// magazine bloat on high thread counts.
#[derive(Default)]
pub(super) struct ChunkVecPool {
    i32s: Vec<Vec<i32>>,
    i64s: Vec<Vec<i64>>,
    i128s: Vec<Vec<i128>>,
    f64s: Vec<Vec<f64>>,
    bools: Vec<Vec<u8>>,
}

const MAX_POOLED_PER_TYPE: usize = 1024;

#[inline]
fn recycle_vec<T>(pool: &mut Vec<Vec<T>>, mut v: Vec<T>) {
    if v.capacity() == BATCH_SIZE && pool.len() < MAX_POOLED_PER_TYPE {
        v.clear();
        pool.push(v);
    }
}

#[inline]
fn take_vec<T>(pool: Option<&mut Vec<Vec<T>>>, cap: usize) -> Vec<T> {
    pool.and_then(Vec::pop)
        .unwrap_or_else(|| Vec::with_capacity(cap))
}

#[inline]
fn copy_flat_slice<T: Copy>(src: &[T], pool: Option<&mut Vec<Vec<T>>>) -> Vec<T> {
    let mut dst = take_vec(pool, src.len());
    dst.extend_from_slice(src);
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

impl ChunkVecPool {
    #[inline]
    pub(super) fn recycle_col_data(&mut self, data: ColumnData) {
        match data {
            ColumnData::FlatI32(v) => recycle_vec(&mut self.i32s, v),
            ColumnData::FlatI64(v) => recycle_vec(&mut self.i64s, v),
            ColumnData::FlatI128(v) => recycle_vec(&mut self.i128s, v),
            ColumnData::FlatF64(v) => recycle_vec(&mut self.f64s, v),
            ColumnData::FlatBool(v) => recycle_vec(&mut self.bools, v),
            _ => {}
        }
    }
}

#[inline]
fn copy_flat_col_range(
    data: &ColumnData,
    lo: usize,
    hi: usize,
    pool: Option<&mut ChunkVecPool>,
) -> ColumnData {
    match data {
        ColumnData::FlatI32(v) => {
            ColumnData::FlatI32(copy_flat_slice(&v[lo..hi], pool.map(|p| &mut p.i32s)))
        }
        ColumnData::FlatI64(v) => {
            ColumnData::FlatI64(copy_flat_slice(&v[lo..hi], pool.map(|p| &mut p.i64s)))
        }
        ColumnData::FlatI128(v) => {
            ColumnData::FlatI128(copy_flat_slice(&v[lo..hi], pool.map(|p| &mut p.i128s)))
        }
        ColumnData::FlatF64(v) => {
            ColumnData::FlatF64(copy_flat_slice(&v[lo..hi], pool.map(|p| &mut p.f64s)))
        }
        ColumnData::FlatBool(v) => {
            ColumnData::FlatBool(copy_flat_slice(&v[lo..hi], pool.map(|p| &mut p.bools)))
        }
        _ => unreachable!(),
    }
}

#[inline]
fn gather_flat_col_rows(
    data: &ColumnData,
    rows: &[u32],
    pool: Option<&mut ChunkVecPool>,
) -> ColumnData {
    match data {
        ColumnData::FlatI32(v) => {
            ColumnData::FlatI32(gather_flat_rows(v, rows, pool.map(|p| &mut p.i32s)))
        }
        ColumnData::FlatI64(v) => {
            ColumnData::FlatI64(gather_flat_rows(v, rows, pool.map(|p| &mut p.i64s)))
        }
        ColumnData::FlatI128(v) => {
            ColumnData::FlatI128(gather_flat_rows(v, rows, pool.map(|p| &mut p.i128s)))
        }
        ColumnData::FlatF64(v) => {
            ColumnData::FlatF64(gather_flat_rows(v, rows, pool.map(|p| &mut p.f64s)))
        }
        ColumnData::FlatBool(v) => {
            ColumnData::FlatBool(gather_flat_rows(v, rows, pool.map(|p| &mut p.bools)))
        }
        _ => unreachable!(),
    }
}

/// Evaluates a single-partition query using parallel block evaluation with preceding halos for
/// bounded `ROWS` frames and two-pass block prefix reductions for `UNBOUNDED PRECEDING..CURRENT
/// ROW` frames.
///
/// When `order` is `None`, the partition is already sorted in identity order `0..combined.len()`.
pub(super) fn eval_single_partition_parallel(
    combined: &OwnedBatch,
    order: Option<&[u32]>,
    spec: &WindowSpec,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = order.map_or(combined.len(), <[u32]>::len);
    let workers = exec.parallelism().min(n / 4096).max(1);

    let bounded_rows = bounded_rows_offsets(spec.frame);
    let small_bounded_rows =
        bounded_rows.filter(|&(prec, foll)| prec.saturating_add(foll) <= BOUNDED_BLOCK_ROWS);

    let unbounded_prefix_rows = matches!(
        (spec.frame.kind, spec.frame.start, spec.frame.end),
        (
            FrameKind::Rows,
            FrameBound::UnboundedPreceding,
            FrameBound::CurrentRow
        )
    ) || matches!(bounded_rows, Some((prec, 0)) if prec >= n);

    let has_rank_ops = spec
        .funcs
        .iter()
        .any(|op| matches!(op, WindowOp::Rank | WindowOp::DenseRank));

    if workers <= 1 || has_rank_ops || (small_bounded_rows.is_none() && !unbounded_prefix_rows) {
        return build_partition_batches_auto(combined, order, spec, None);
    }

    let block_size = n.div_ceil(workers);
    let num_blocks = n.div_ceil(block_size);

    if let Some((prec, foll)) = small_bounded_rows {
        let b_block_size = block_size
            .clamp(BATCH_SIZE, BOUNDED_BLOCK_ROWS)
            .next_multiple_of(BATCH_SIZE);
        let b_num_blocks = n.div_ceil(b_block_size);
        type BlockOut = Option<Result<Vec<OwnedBatch>, EngineError>>;
        let results: SyncLock<Vec<BlockOut>> =
            SyncLock::new((0..b_num_blocks).map(|_| None).collect());
        let next_block = AtomicUsize::new(0);

        exec.run_parallel(workers, &|_wid, _active| loop {
            if cancel.is_cancelled() {
                break;
            }
            let b_idx = next_block.fetch_add(1, AtomicOrdering::Relaxed);
            if b_idx >= b_num_blocks {
                break;
            }
            let start = b_idx * b_block_size;
            let end = (start + b_block_size).min(n);
            let halo_start = start.saturating_sub(prec);
            let halo_end = end.saturating_add(foll).min(n);

            let res = eval_bounded_block_split(
                combined,
                order,
                start,
                end,
                halo_start,
                halo_end,
                prec,
                foll,
                &spec.funcs,
                None,
            );
            results.with(|slots| {
                slots[b_idx] = Some(res);
            });
        });

        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let mut out_batches = Vec::with_capacity(n.div_ceil(BATCH_SIZE));
        for res in results.into_inner().into_iter().flatten() {
            out_batches.extend(res?);
        }
        for (seq, b) in out_batches.iter_mut().enumerate() {
            b.batch_seq = seq as u64;
        }
        return Ok(out_batches);
    }

    // Two-pass parallel block prefix reduction for `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`.
    let owned_order: Vec<u32>;
    let ord_slice: &[u32] = match order {
        Some(o) => o,
        None => {
            owned_order = (0..n as u32).collect();
            &owned_order
        }
    };
    eval_unbounded_prefix_parallel(
        combined,
        ord_slice,
        &spec.funcs,
        workers,
        block_size,
        num_blocks,
        exec,
        cancel,
    )
}

#[inline]
fn is_flat_non_null_col(col: &ColumnVector) -> bool {
    col.validity.is_none()
        && matches!(
            col.data,
            ColumnData::FlatI32(_)
                | ColumnData::FlatI64(_)
                | ColumnData::FlatI128(_)
                | ColumnData::FlatF64(_)
                | ColumnData::FlatBool(_)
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
    funcs: &[WindowOp],
    out_bufs: &mut Vec<BufferBacking<'static>>,
) -> Result<Vec<ColumnVector>, EngineError> {
    let local_start = start - halo_start;
    let local_end = end - halo_start;
    let sub_len = halo_end - halo_start;

    let mut win_cols = Vec::with_capacity(funcs.len());
    type FallbackCtx = (Vec<u32>, Vec<(usize, usize)>, Vec<u32>);
    let mut lazy_fallback: Option<FallbackCtx> = None;

    for op in funcs {
        let col = match op {
            WindowOp::RowNumber => {
                let vals: Vec<i64> = ((start + 1) as i64..=(end as i64)).collect();
                ColumnVector {
                    logical_type: LogicalType::Int64,
                    data: ColumnData::FlatI64(vals),
                    validity: None,
                }
            }
            WindowOp::Sum(c)
                if combined.columns[*c].validity.is_none()
                    && matches!(combined.columns[*c].data, ColumnData::FlatF64(_)) =>
            {
                let ColumnData::FlatF64(vals) = &combined.columns[*c].data else {
                    unreachable!()
                };
                let sub_ord = full_order.map(|o| &o[halo_start..halo_end]);
                eval_bounded_f64_sum_direct(
                    vals,
                    sub_ord,
                    halo_start,
                    sub_len,
                    local_start,
                    local_end,
                    prec,
                    foll,
                )
            }
            WindowOp::Min(c) | WindowOp::Max(c)
                if combined.columns[*c].validity.is_none()
                    && matches!(combined.columns[*c].data, ColumnData::FlatF64(_)) =>
            {
                let ColumnData::FlatF64(vals) = &combined.columns[*c].data else {
                    unreachable!()
                };
                let sub_ord = full_order.map(|o| &o[halo_start..halo_end]);
                eval_bounded_f64_minmax_direct(
                    vals,
                    sub_ord,
                    halo_start,
                    sub_len,
                    local_start,
                    local_end,
                    prec,
                    foll,
                    matches!(op, WindowOp::Max(_)),
                )
            }
            WindowOp::Lag {
                col,
                offset,
                default,
            } => eval_lag_lead_slice(
                &combined.columns[*col],
                &combined.buffers,
                full_order,
                full_order.map_or(combined.len(), <[u32]>::len),
                start,
                end,
                *offset,
                true,
                default.as_ref(),
                out_bufs,
            ),
            WindowOp::Lead {
                col,
                offset,
                default,
            } => eval_lag_lead_slice(
                &combined.columns[*col],
                &combined.buffers,
                full_order,
                full_order.map_or(combined.len(), <[u32]>::len),
                start,
                end,
                *offset,
                false,
                default.as_ref(),
                out_bufs,
            ),
            other => {
                let needs_slice = local_start != 0 || local_end != sub_len;
                let (sub_order, sub_bounds, slice_sel) = lazy_fallback.get_or_insert_with(|| {
                    let sub_ord = match full_order {
                        Some(o) => o[halo_start..halo_end].to_vec(),
                        None => (halo_start as u32..halo_end as u32).collect(),
                    };
                    let mut sb = Vec::with_capacity(sub_len);
                    for i in 0..sub_len {
                        let lo = i.saturating_sub(prec);
                        let hi = i.saturating_add(foll).min(sub_len - 1);
                        sb.push((lo, hi));
                    }
                    let ss: Vec<u32> = if needs_slice {
                        (local_start as u32..local_end as u32).collect()
                    } else {
                        Vec::new()
                    };
                    (sub_ord, sb, ss)
                });
                let mut full_sub =
                    eval_op_on_partition(combined, sub_order, &[], sub_bounds, other, out_bufs)?;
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
///
/// On flat non-null schemas, copies input columns straight from `combined` into final `2,048`-row
/// output batches in a single pass instead of materializing an intermediate full-block copy and
/// splitting it again.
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
    funcs: &[WindowOp],
    mut pool: Option<&mut ChunkVecPool>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let block_len = end - start;
    if block_len == 0 {
        return Ok(Vec::new());
    }
    if combined.columns.iter().all(is_flat_non_null_col) {
        let mut win_bufs: Vec<BufferBacking<'static>> = Vec::new();
        let win_cols = eval_bounded_win_cols(
            combined,
            full_order,
            start,
            end,
            halo_start,
            halo_end,
            prec,
            foll,
            funcs,
            &mut win_bufs,
        )?;
        if win_bufs.is_empty() && win_cols.iter().all(is_flat_non_null_col) {
            let num_chunks = block_len.div_ceil(BATCH_SIZE);
            let mut out_batches = Vec::with_capacity(num_chunks);
            for chunk_idx in 0..num_chunks {
                let lo = chunk_idx * BATCH_SIZE;
                let hi = (lo + BATCH_SIZE).min(block_len);
                let chunk_len = hi - lo;
                let mut cols = Vec::with_capacity(combined.columns.len() + win_cols.len());
                match full_order {
                    None => {
                        let s_lo = start + lo;
                        let s_hi = start + hi;
                        for col in &combined.columns {
                            cols.push(ColumnVector {
                                logical_type: unwrap_dict_type(&col.logical_type),
                                data: copy_flat_col_range(
                                    &col.data,
                                    s_lo,
                                    s_hi,
                                    pool.as_deref_mut(),
                                ),
                                validity: None,
                            });
                        }
                    }
                    Some(ord) => {
                        let sub_ord = &ord[start + lo..start + hi];
                        for col in &combined.columns {
                            cols.push(ColumnVector {
                                logical_type: unwrap_dict_type(&col.logical_type),
                                data: gather_flat_col_rows(&col.data, sub_ord, pool.as_deref_mut()),
                                validity: None,
                            });
                        }
                    }
                }
                for wcol in &win_cols {
                    cols.push(ColumnVector {
                        logical_type: wcol.logical_type.clone(),
                        data: copy_flat_col_range(&wcol.data, lo, hi, pool.as_deref_mut()),
                        validity: None,
                    });
                }
                out_batches.push(VectorBatch {
                    columns: cols,
                    buffers: Vec::new(),
                    sel: None,
                    raw_len: chunk_len,
                    batch_seq: 0,
                });
            }
            return Ok(out_batches);
        }

        // Reuse already-evaluated `win_cols` directly without re-evaluating window ops.
        let mut out_cols = Vec::with_capacity(combined.columns.len() + win_cols.len());
        for col in &combined.columns {
            let data = match full_order {
                None => copy_flat_col_range(&col.data, start, end, None),
                Some(ord) => gather_flat_col_rows(&col.data, &ord[start..end], None),
            };
            out_cols.push(ColumnVector {
                logical_type: unwrap_dict_type(&col.logical_type),
                data,
                validity: None,
            });
        }
        out_cols.extend(win_cols);
        return Ok(split_dense_owned_batch(VectorBatch {
            columns: out_cols,
            buffers: win_bufs,
            sel: None,
            raw_len: block_len,
            batch_seq: 0,
        }));
    }

    eval_bounded_block(
        combined, full_order, start, end, halo_start, halo_end, prec, foll, funcs,
    )
    .map(split_dense_owned_batch)
}

#[allow(clippy::too_many_arguments)]
fn eval_bounded_block(
    combined: &OwnedBatch,
    full_order: Option<&[u32]>,
    start: usize,
    end: usize,
    halo_start: usize,
    halo_end: usize,
    prec: usize,
    foll: usize,
    funcs: &[WindowOp],
) -> Result<OwnedBatch, EngineError> {
    let block_len = end - start;

    let mut out_cols = Vec::with_capacity(combined.columns.len() + funcs.len());
    let mut out_bufs: Vec<BufferBacking<'static>> = Vec::new();
    let mut base_arena = Vec::new();

    for col in &combined.columns {
        if full_order.is_none() && col.validity.is_none() {
            let fast_data = match &col.data {
                ColumnData::FlatI32(v) => Some(ColumnData::FlatI32(v[start..end].to_vec())),
                ColumnData::FlatI64(v) => Some(ColumnData::FlatI64(v[start..end].to_vec())),
                ColumnData::FlatI128(v) => Some(ColumnData::FlatI128(v[start..end].to_vec())),
                ColumnData::FlatF64(v) => Some(ColumnData::FlatF64(v[start..end].to_vec())),
                ColumnData::FlatBool(v) => Some(ColumnData::FlatBool(v[start..end].to_vec())),
                _ => None,
            };
            if let Some(data) = fast_data {
                out_cols.push(ColumnVector {
                    logical_type: unwrap_dict_type(&col.logical_type),
                    data,
                    validity: None,
                });
                continue;
            }
        }
        let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), block_len);
        let mut bm: Option<ValidityBitmap> = None;
        match full_order {
            None => {
                for (dst_r, phys) in (start..end).enumerate() {
                    if col_row_is_null(col, phys) {
                        let b = bm.get_or_insert_with(|| ValidityBitmap::all_valid(block_len));
                        b.set_null(dst_r);
                        push_default_slot(&mut dst.data);
                    } else {
                        copy_non_null_row(
                            col,
                            &combined.buffers,
                            phys,
                            &mut dst.data,
                            &mut base_arena,
                        );
                    }
                }
            }
            Some(ord) => {
                for (dst_r, &src_r) in ord[start..end].iter().enumerate() {
                    let phys = src_r as usize;
                    if col_row_is_null(col, phys) {
                        let b = bm.get_or_insert_with(|| ValidityBitmap::all_valid(block_len));
                        b.set_null(dst_r);
                        push_default_slot(&mut dst.data);
                    } else {
                        copy_non_null_row(
                            col,
                            &combined.buffers,
                            phys,
                            &mut dst.data,
                            &mut base_arena,
                        );
                    }
                }
            }
        }
        dst.validity = bm.filter(|b| !b.all_are_valid());
        out_cols.push(dst);
    }
    if !base_arena.is_empty() {
        out_bufs.push(BufferBacking::from_vec(base_arena));
    }

    let win_cols = eval_bounded_win_cols(
        combined,
        full_order,
        start,
        end,
        halo_start,
        halo_end,
        prec,
        foll,
        funcs,
        &mut out_bufs,
    )?;
    out_cols.extend(win_cols);

    Ok(VectorBatch {
        columns: out_cols,
        buffers: out_bufs,
        sel: None,
        raw_len: block_len,
        batch_seq: 0,
    })
}

#[derive(Clone)]
enum BlockSummary {
    None,
    Count(i64),
    SumI128 { sum: i128, count: u64 },
    SumF64 { sum: f64, count: u64 },
    MinMax(Option<ScalarValue>),
}

#[allow(clippy::too_many_arguments)]
fn eval_unbounded_prefix_parallel(
    combined: &OwnedBatch,
    full_order: &[u32],
    funcs: &[WindowOp],
    workers: usize,
    block_size: usize,
    num_blocks: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = full_order.len();
    // Pass 1: compute per-block totals in parallel.
    let block_summaries: SyncLock<Vec<Vec<BlockSummary>>> =
        SyncLock::new(vec![Vec::new(); num_blocks]);
    let next_b = AtomicUsize::new(0);

    exec.run_parallel(workers, &|_wid, _active| loop {
        if cancel.is_cancelled() {
            break;
        }
        let b_idx = next_b.fetch_add(1, AtomicOrdering::Relaxed);
        if b_idx >= num_blocks {
            break;
        }
        let start = b_idx * block_size;
        let end = (start + block_size).min(n);
        let sub = &full_order[start..end];
        let mut sums = Vec::with_capacity(funcs.len());
        for op in funcs {
            let s = match *op {
                WindowOp::CountStar => BlockSummary::Count(sub.len() as i64),
                WindowOp::Count(c) => {
                    let col = &combined.columns[c];
                    let cnt = sub
                        .iter()
                        .filter(|&&r| !col_row_is_null(col, r as usize))
                        .count() as i64;
                    BlockSummary::Count(cnt)
                }
                WindowOp::Sum(c) | WindowOp::Avg(c) => {
                    let col = &combined.columns[c];
                    match &col.data {
                        ColumnData::FlatF64(vals) => {
                            let mut sum = 0.0f64;
                            let mut cnt = 0u64;
                            for &r in sub {
                                let p = r as usize;
                                if !col_row_is_null(col, p) {
                                    sum += vals[p];
                                    cnt += 1;
                                }
                            }
                            BlockSummary::SumF64 { sum, count: cnt }
                        }
                        _ => {
                            let mut sum = 0i128;
                            let mut cnt = 0u64;
                            for &r in sub {
                                let p = r as usize;
                                if !col_row_is_null(col, p) {
                                    let v = match &col.data {
                                        ColumnData::FlatI32(vals) => i128::from(vals[p]),
                                        ColumnData::FlatI64(vals) => i128::from(vals[p]),
                                        ColumnData::FlatI128(vals) => vals[p],
                                        _ => 0,
                                    };
                                    sum = sum.wrapping_add(v);
                                    cnt += 1;
                                }
                            }
                            BlockSummary::SumI128 { sum, count: cnt }
                        }
                    }
                }
                WindowOp::Min(c) | WindowOp::Max(c) => {
                    let is_max = matches!(op, WindowOp::Max(_));
                    let col = &combined.columns[c];
                    let mut best: Option<usize> = None;
                    for &r in sub {
                        let p = r as usize;
                        if col_row_is_null(col, p) {
                            continue;
                        }
                        best = match best {
                            None => Some(p),
                            Some(bp) => {
                                let ord = cmp_window_val(col, &combined.buffers, p, bp);
                                if (is_max && ord == Ordering::Greater)
                                    || (!is_max && ord == Ordering::Less)
                                {
                                    Some(p)
                                } else {
                                    Some(bp)
                                }
                            }
                        };
                    }
                    BlockSummary::MinMax(best.map(|p| col.slice_row_scalar(p, &combined.buffers)))
                }
                _ => BlockSummary::None,
            };
            sums.push(s);
        }
        block_summaries.with(|all| {
            all[b_idx] = sums;
        });
    });

    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    // Exclusive prefix over block summaries (O(num_blocks)).
    let raw_sums = block_summaries.into_inner();
    let mut prefixes: Vec<Vec<BlockSummary>> = Vec::with_capacity(num_blocks);
    let mut running: Vec<BlockSummary> = funcs
        .iter()
        .map(|op| match *op {
            WindowOp::CountStar | WindowOp::Count(_) => BlockSummary::Count(0),
            WindowOp::Sum(c) | WindowOp::Avg(c) => {
                if matches!(combined.columns[c].data, ColumnData::FlatF64(_)) {
                    BlockSummary::SumF64 { sum: 0.0, count: 0 }
                } else {
                    BlockSummary::SumI128 { sum: 0, count: 0 }
                }
            }
            WindowOp::Min(_) | WindowOp::Max(_) => BlockSummary::MinMax(None),
            _ => BlockSummary::None,
        })
        .collect();

    for block_sum in raw_sums.iter().take(num_blocks) {
        prefixes.push(running.clone());
        for (f_idx, op) in funcs.iter().enumerate() {
            match (&mut running[f_idx], &block_sum[f_idx]) {
                (BlockSummary::Count(a), BlockSummary::Count(b)) => *a += *b,
                (
                    BlockSummary::SumI128 { sum: sa, count: ca },
                    BlockSummary::SumI128 { sum: sb, count: cb },
                ) => {
                    *sa = sa.wrapping_add(*sb);
                    *ca += *cb;
                }
                (
                    BlockSummary::SumF64 { sum: sa, count: ca },
                    BlockSummary::SumF64 { sum: sb, count: cb },
                ) => {
                    *sa += *sb;
                    *ca += *cb;
                }
                (BlockSummary::MinMax(a), BlockSummary::MinMax(Some(b))) => {
                    let is_max = matches!(op, WindowOp::Max(_));
                    let replace = match a {
                        None => true,
                        Some(cur) => {
                            let ord = cmp_scalars(b, cur, &SortKey::asc(0), CmpMode::Sql3vl);
                            if is_max {
                                ord == Ordering::Greater
                            } else {
                                ord == Ordering::Less
                            }
                        }
                    };
                    if replace {
                        *a = Some(b.clone());
                    }
                }
                _ => {}
            }
        }
    }

    // Pass 2: compute per-row prefix outputs in parallel.
    let results: SyncLock<Vec<Option<Result<OwnedBatch, EngineError>>>> =
        SyncLock::new((0..num_blocks).map(|_| None).collect());
    let next_b2 = AtomicUsize::new(0);

    exec.run_parallel(workers, &|_wid, _active| loop {
        if cancel.is_cancelled() {
            break;
        }
        let b_idx = next_b2.fetch_add(1, AtomicOrdering::Relaxed);
        if b_idx >= num_blocks {
            break;
        }
        let start = b_idx * block_size;
        let end = (start + block_size).min(n);
        let res = eval_prefix_block(combined, full_order, start, end, funcs, &prefixes[b_idx]);
        results.with(|slots| {
            slots[b_idx] = Some(res);
        });
    });

    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    let mut out_batches = Vec::new();
    for res in results.into_inner().into_iter().flatten() {
        out_batches.extend(split_dense_owned_batch(res?));
    }
    for (seq, b) in out_batches.iter_mut().enumerate() {
        b.batch_seq = seq as u64;
    }
    Ok(out_batches)
}

fn eval_prefix_block(
    combined: &OwnedBatch,
    full_order: &[u32],
    start: usize,
    end: usize,
    funcs: &[WindowOp],
    init: &[BlockSummary],
) -> Result<OwnedBatch, EngineError> {
    let block_len = end - start;
    let sub = &full_order[start..end];
    let mut out_cols = Vec::with_capacity(combined.columns.len() + funcs.len());
    let mut out_bufs: Vec<BufferBacking<'static>> = Vec::new();
    let mut base_arena = Vec::new();

    for col in &combined.columns {
        let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), block_len);
        let mut bm: Option<ValidityBitmap> = None;
        for (dst_r, &src_r) in sub.iter().enumerate() {
            let phys = src_r as usize;
            if col_row_is_null(col, phys) {
                let b = bm.get_or_insert_with(|| ValidityBitmap::all_valid(block_len));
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

    for (f_idx, op) in funcs.iter().enumerate() {
        let col = match op {
            WindowOp::RowNumber => ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(((start + 1) as i64..=(end as i64)).collect()),
                validity: None,
            },
            WindowOp::CountStar => {
                let mut acc = match init[f_idx] {
                    BlockSummary::Count(c) => c,
                    _ => 0,
                };
                let mut out = Vec::with_capacity(block_len);
                for _ in 0..block_len {
                    acc += 1;
                    out.push(acc);
                }
                ColumnVector {
                    logical_type: LogicalType::Int64,
                    data: ColumnData::FlatI64(out),
                    validity: None,
                }
            }
            WindowOp::Count(c) => {
                let src = &combined.columns[*c];
                let mut acc = match init[f_idx] {
                    BlockSummary::Count(v) => v,
                    _ => 0,
                };
                let mut out = Vec::with_capacity(block_len);
                for &r in sub {
                    if !col_row_is_null(src, r as usize) {
                        acc += 1;
                    }
                    out.push(acc);
                }
                ColumnVector {
                    logical_type: LogicalType::Int64,
                    data: ColumnData::FlatI64(out),
                    validity: None,
                }
            }
            WindowOp::Sum(c) => {
                let src = &combined.columns[*c];
                let out_ty = sum_output_type(&src.logical_type)?;
                if matches!(out_ty, LogicalType::Float64) {
                    let (mut acc, mut cnt) = match init[f_idx] {
                        BlockSummary::SumF64 { sum, count } => (sum, count),
                        _ => (0.0, 0),
                    };
                    let mut out = Vec::with_capacity(block_len);
                    let mut bm = ValidityBitmap::all_valid(block_len);
                    let mut any_null = false;
                    let ColumnData::FlatF64(vals) = &src.data else {
                        unreachable!()
                    };
                    for (i, &r) in sub.iter().enumerate() {
                        let p = r as usize;
                        if !col_row_is_null(src, p) {
                            acc += vals[p];
                            cnt += 1;
                        }
                        if cnt == 0 {
                            bm.set_null(i);
                            any_null = true;
                            out.push(0.0);
                        } else {
                            out.push(acc);
                        }
                    }
                    ColumnVector {
                        logical_type: LogicalType::Float64,
                        data: ColumnData::FlatF64(out),
                        validity: any_null.then_some(bm),
                    }
                } else {
                    let (mut acc, mut cnt) = match init[f_idx] {
                        BlockSummary::SumI128 { sum, count } => (sum, count),
                        _ => (0, 0),
                    };
                    let mut out = Vec::with_capacity(block_len);
                    let mut bm = ValidityBitmap::all_valid(block_len);
                    let mut any_null = false;
                    for (i, &r) in sub.iter().enumerate() {
                        let p = r as usize;
                        if !col_row_is_null(src, p) {
                            let v = match &src.data {
                                ColumnData::FlatI32(vals) => i128::from(vals[p]),
                                ColumnData::FlatI64(vals) => i128::from(vals[p]),
                                ColumnData::FlatI128(vals) => vals[p],
                                _ => 0,
                            };
                            acc = acc.wrapping_add(v);
                            cnt += 1;
                        }
                        if cnt == 0 {
                            bm.set_null(i);
                            any_null = true;
                            out.push(0);
                        } else {
                            out.push(acc);
                        }
                    }
                    ColumnVector {
                        logical_type: out_ty,
                        data: ColumnData::FlatI128(out),
                        validity: any_null.then_some(bm),
                    }
                }
            }
            WindowOp::Avg(c) => {
                let src = &combined.columns[*c];
                let mut out = Vec::with_capacity(block_len);
                let mut bm = ValidityBitmap::all_valid(block_len);
                let mut any_null = false;
                if let ColumnData::FlatF64(vals) = &src.data {
                    let (mut acc, mut cnt) = match init[f_idx] {
                        BlockSummary::SumF64 { sum, count } => (sum, count),
                        _ => (0.0, 0),
                    };
                    for (i, &r) in sub.iter().enumerate() {
                        let p = r as usize;
                        if !col_row_is_null(src, p) {
                            acc += vals[p];
                            cnt += 1;
                        }
                        if cnt == 0 {
                            bm.set_null(i);
                            any_null = true;
                            out.push(0.0);
                        } else {
                            out.push(acc / cnt as f64);
                        }
                    }
                } else {
                    let (mut acc, mut cnt) = match init[f_idx] {
                        BlockSummary::SumI128 { sum, count } => (sum, count),
                        _ => (0, 0),
                    };
                    for (i, &r) in sub.iter().enumerate() {
                        let p = r as usize;
                        if !col_row_is_null(src, p) {
                            let v = match &src.data {
                                ColumnData::FlatI32(vals) => i128::from(vals[p]),
                                ColumnData::FlatI64(vals) => i128::from(vals[p]),
                                ColumnData::FlatI128(vals) => vals[p],
                                _ => 0,
                            };
                            acc = acc.wrapping_add(v);
                            cnt += 1;
                        }
                        if cnt == 0 {
                            bm.set_null(i);
                            any_null = true;
                            out.push(0.0);
                        } else {
                            out.push(acc as f64 / cnt as f64);
                        }
                    }
                }
                ColumnVector {
                    logical_type: LogicalType::Float64,
                    data: ColumnData::FlatF64(out),
                    validity: any_null.then_some(bm),
                }
            }
            WindowOp::Min(c) | WindowOp::Max(c) => {
                let is_max = matches!(op, WindowOp::Max(_));
                let src = &combined.columns[*c];
                let mut cur = match &init[f_idx] {
                    BlockSummary::MinMax(v) => v.clone(),
                    _ => None,
                };
                let mut dst =
                    ColumnVector::new_empty(unwrap_dict_type(&src.logical_type), block_len);
                let mut bm = ValidityBitmap::all_valid(block_len);
                let mut any_null = false;
                let mut arena = Vec::new();
                let buf_idx = out_bufs.len() as u32;
                for (i, &r) in sub.iter().enumerate() {
                    let p = r as usize;
                    if !col_row_is_null(src, p) {
                        let cand = src.slice_row_scalar(p, &combined.buffers);
                        let take = match &cur {
                            None => true,
                            Some(prev) => {
                                let ord =
                                    cmp_scalars(&cand, prev, &SortKey::asc(0), CmpMode::Sql3vl);
                                if is_max {
                                    ord == Ordering::Greater
                                } else {
                                    ord == Ordering::Less
                                }
                            }
                        };
                        if take {
                            cur = Some(cand);
                        }
                    }
                    match &cur {
                        Some(v) => push_scalar_into_col_data_with_buf_idx(
                            v,
                            &mut dst.data,
                            &mut arena,
                            buf_idx,
                        ),
                        None => {
                            bm.set_null(i);
                            any_null = true;
                            push_default_slot(&mut dst.data);
                        }
                    }
                }
                if !arena.is_empty() {
                    out_bufs.push(BufferBacking::from_vec(arena));
                }
                dst.validity = any_null.then_some(bm);
                dst
            }
            WindowOp::Lag {
                col,
                offset,
                default,
            } => eval_lag_lead_slice(
                &combined.columns[*col],
                &combined.buffers,
                Some(full_order),
                full_order.len(),
                start,
                end,
                *offset,
                true,
                default.as_ref(),
                &mut out_bufs,
            ),
            WindowOp::Lead {
                col,
                offset,
                default,
            } => eval_lag_lead_slice(
                &combined.columns[*col],
                &combined.buffers,
                Some(full_order),
                full_order.len(),
                start,
                end,
                *offset,
                false,
                default.as_ref(),
                &mut out_bufs,
            ),
            WindowOp::Rank | WindowOp::DenseRank => unreachable!(),
        };
        out_cols.push(col);
    }

    Ok(VectorBatch {
        columns: out_cols,
        buffers: out_bufs,
        sel: None,
        raw_len: block_len,
        batch_seq: 0,
    })
}
