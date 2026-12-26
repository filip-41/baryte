//! External-memory [`SortCollector`], multiplexed spill runs, and multi-pass k-way run merge.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::parallel::DisjointBuf;
use crate::host::{CancelToken, Executor, SpillFile};
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::sortable_u64_to_f64;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector,
    DictKeys, LogicalType, OwnedBatch, ScalarValue, StringView, ValidityBitmap, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::{
    BudgetPool, MemoryReservation, estimate_batch_untracked_bytes, logical_type_row_width,
};
use super::super::pipeline::{BatchSink, CollectBatchSink, take_to_owned_batch};
use super::super::row_store::{
    MultiplexedSpillAppender, RowBlockStore, RowLayout, append_arena_view,
};
use super::super::spill::{
    SpillBatchReader, SpillBatchWriter, SpillSegment, reserve_merge_block_size,
};
use super::super::unwrap_dict_type;
use super::gather::{
    concat_to_owned_batch, concat_to_owned_batch_parallel, copy_non_null_row_checked,
    flush_col_arena, gather_to_owned_batches_chunked, push_default_slot, record_null_absent,
    spill_chunk_rows_for_budget, split_dense_owned_batch,
};
use super::radix::{
    PrimaryFlatKind, RowAddrCodec, SortedRows, sort_batches_rows, sort_dense_indices,
    sort_dense_indices_parallel,
};
use super::{check_sort_keys, cmp_batch_rows, col_row_is_null};

/// Maximum number of sorted runs merged concurrently in one k-way merge pass.
const MAX_MERGE_FANIN: usize = 32;

#[inline]
fn finish_segments(
    writer: SpillBatchWriter,
    ranges: Vec<(u64, u64)>,
    spilled_counter: Option<&AtomicU64>,
) -> Result<Vec<SpillSegment>, EngineError> {
    let shared: Arc<dyn SpillFile> = writer.finish(spilled_counter)?;
    Ok(ranges
        .into_iter()
        .map(|(offset, len)| SpillSegment {
            file: Arc::clone(&shared),
            offset,
            len,
        })
        .collect())
}

fn estimate_sort_bytes(batches: &[VectorBatch<'_>], schema: &[LogicalType]) -> usize {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let row_width: usize = schema.iter().map(logical_type_row_width).sum();
    let buf_bytes: usize = batches
        .iter()
        .map(|b| estimate_batch_untracked_bytes(b).saturating_add(b.tracked_buffer_bytes()))
        .fold(0usize, usize::saturating_add);
    total_rows
        .saturating_mul(row_width.saturating_add(4))
        .max(buf_bytes)
}

fn sort_and_chunk_run(
    batches: Vec<OwnedBatch>,
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    chunk_rows: usize,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let combined = concat_to_owned_batch(&batches, schema);
    drop(batches);
    if combined.is_empty() {
        return Ok(Vec::new());
    }
    let order = sort_dense_indices(&combined, keys, cmp_mode)?;
    Ok(gather_to_owned_batches_chunked(
        &combined, &order, chunk_rows,
    ))
}

/// Compact 8-byte pointer into a verified column slice of length `>= batch.raw_len`.
#[derive(Clone, Copy)]
struct ColPtr<'a, T> {
    ptr: *const T,
    _marker: core::marker::PhantomData<&'a [T]>,
}

// SAFETY: `ColPtr` points to immutable slice data borrowed for `'a`.
unsafe impl<T: Sync> Send for ColPtr<'_, T> {}
// SAFETY: `ColPtr` only performs shared reads of immutable `'a` slice data.
unsafe impl<T: Sync> Sync for ColPtr<'_, T> {}

impl<'a, T> ColPtr<'a, T> {
    #[inline(always)]
    fn from_slice(s: &'a [T]) -> Self {
        Self {
            ptr: s.as_ptr(),
            _marker: core::marker::PhantomData,
        }
    }
}

/// Per-column dispatch plan precomputed once across `batches` before parallel wave gather.
enum ColGatherPlan<'a> {
    PrimaryReconstruct(PrimaryFlatKind),
    AllConstant(ScalarValue),
    AllFlatI32(Vec<ColPtr<'a, i32>>),
    AllFlatI64(Vec<ColPtr<'a, i64>>),
    AllFlatU64(Vec<ColPtr<'a, u64>>),
    AllFlatI128(Vec<ColPtr<'a, i128>>),
    AllFlatF64(Vec<ColPtr<'a, f64>>),
    AllFlatBool(Vec<ColPtr<'a, u8>>),
    AllInlineStringView(Vec<ColPtr<'a, StringView>>),
    AllStringView(Vec<(&'a [StringView], &'a [BufferBacking<'a>])>),
    AllDictInlineStringView(Vec<(&'a DictKeys, &'a [StringView])>),
    AllDictStringView(Vec<(&'a DictKeys, &'a [StringView], &'a [BufferBacking<'a>])>),
    Generic,
}

fn build_col_gather_plans<'a>(
    batches: &'a [VectorBatch<'a>],
    num_cols: usize,
    primary_col: Option<usize>,
    primary_reconstruct: Option<PrimaryFlatKind>,
) -> Vec<ColGatherPlan<'a>> {
    let first_ne = batches.iter().find(|b| !b.is_empty());
    let mut plans = Vec::with_capacity(num_cols);
    for c_idx in 0..num_cols {
        if let (Some(p_col), Some(kind)) = (primary_col, primary_reconstruct)
            && c_idx == p_col
        {
            plans.push(ColGatherPlan::PrimaryReconstruct(kind));
            continue;
        }
        let Some(first) = first_ne else {
            plans.push(ColGatherPlan::Generic);
            continue;
        };
        let fcol = &first.columns[c_idx];
        if let ColumnData::Constant { value: fval, .. } = &fcol.data
            && fcol.validity().is_none()
            && fcol.absent().is_none()
            && batches.iter().filter(|b| !b.is_empty()).all(|b| {
                let c = &b.columns[c_idx];
                c.validity().is_none()
                    && c.absent().is_none()
                    && matches!(&c.data, ColumnData::Constant { value, .. } if value == fval)
            })
        {
            plans.push(ColGatherPlan::AllConstant(fval.clone()));
            continue;
        }

        let all_valid_non_absent = batches.iter().filter(|b| !b.is_empty()).all(|b| {
            let c = &b.columns[c_idx];
            c.logical_type == fcol.logical_type && c.is_fast_all_valid() && c.absent().is_none()
        });
        if !all_valid_non_absent {
            plans.push(ColGatherPlan::Generic);
            continue;
        }

        macro_rules! try_flat_plan {
            ($var:ident, $plan:ident) => {
                if matches!(fcol.data, ColumnData::$var(_))
                    && batches.iter().filter(|b| !b.is_empty()).all(|b| {
                        matches!(&b.columns[c_idx].data, ColumnData::$var(s) if s.len() >= b.raw_len)
                    })
                {
                    let ptrs = batches
                        .iter()
                        .map(|b| match &b.columns[c_idx].data {
                            ColumnData::$var(s) => ColPtr::from_slice(s.as_slice()),
                            _ => ColPtr::from_slice(&[]),
                        })
                        .collect();
                    plans.push(ColGatherPlan::$plan(ptrs));
                    continue;
                }
            };
        }
        try_flat_plan!(FlatI32, AllFlatI32);
        try_flat_plan!(FlatI64, AllFlatI64);
        try_flat_plan!(FlatU64, AllFlatU64);
        try_flat_plan!(FlatI128, AllFlatI128);
        try_flat_plan!(FlatF64, AllFlatF64);
        try_flat_plan!(FlatBool, AllFlatBool);

        if matches!(fcol.data, ColumnData::StringView { .. })
            && batches.iter().filter(|b| !b.is_empty()).all(|b| {
                matches!(&b.columns[c_idx].data, ColumnData::StringView { views, .. } if views.len() >= b.raw_len)
            })
        {
            let all_inline = batches.iter().filter(|b| !b.is_empty()).all(|b| {
                matches!(
                    &b.columns[c_idx].data,
                    ColumnData::StringView { buffers, .. } if buffers.is_empty()
                )
            });
            if all_inline {
                let ptrs = batches
                    .iter()
                    .map(|b| match &b.columns[c_idx].data {
                        ColumnData::StringView { views, .. } => ColPtr::from_slice(views.as_slice()),
                        _ => ColPtr::from_slice(&[]),
                    })
                    .collect();
                plans.push(ColGatherPlan::AllInlineStringView(ptrs));
            } else {
                let slices = batches
                    .iter()
                    .map(|b| match &b.columns[c_idx].data {
                        ColumnData::StringView { views, buffers } => {
                            (views.as_slice(), buffers.as_slice())
                        }
                        _ => (&[][..], &[][..]),
                    })
                    .collect();
                plans.push(ColGatherPlan::AllStringView(slices));
            }
            continue;
        }

        if let ColumnData::Dictionary { values: fv, .. } = &fcol.data
            && matches!(fv.data, ColumnData::StringView { .. })
            && batches.iter().filter(|b| !b.is_empty()).all(|b| {
                matches!(
                    &b.columns[c_idx].data,
                    ColumnData::Dictionary { keys, values }
                        if keys.len() >= b.raw_len
                            && values.is_fast_all_valid()
                            && values.absent().is_none()
                            && matches!(values.data, ColumnData::StringView { .. })
                )
            })
        {
            let all_inline = batches.iter().filter(|b| !b.is_empty()).all(|b| {
                matches!(
                    &b.columns[c_idx].data,
                    ColumnData::Dictionary { values, .. }
                        if matches!(&values.data, ColumnData::StringView { buffers, .. } if buffers.is_empty())
                )
            });
            if all_inline {
                static EMPTY_DICT: DictKeys = DictKeys::U16(Vec::new());
                let entries = batches
                    .iter()
                    .map(|b| match &b.columns[c_idx].data {
                        ColumnData::Dictionary { keys, values } => match &values.data {
                            ColumnData::StringView { views, .. } => (keys, views.as_slice()),
                            _ => (&EMPTY_DICT, &[][..]),
                        },
                        _ => (&EMPTY_DICT, &[][..]),
                    })
                    .collect();
                plans.push(ColGatherPlan::AllDictInlineStringView(entries));
            } else {
                static EMPTY_DICT: DictKeys = DictKeys::U16(Vec::new());
                let entries = batches
                    .iter()
                    .map(|b| match &b.columns[c_idx].data {
                        ColumnData::Dictionary { keys, values } => match &values.data {
                            ColumnData::StringView { views, buffers } => {
                                (keys, views.as_slice(), buffers.as_slice())
                            }
                            _ => (&EMPTY_DICT, &[][..], &[][..]),
                        },
                        _ => (&EMPTY_DICT, &[][..], &[][..]),
                    })
                    .collect();
                plans.push(ColGatherPlan::AllDictStringView(entries));
            }
            continue;
        }

        plans.push(ColGatherPlan::Generic);
    }
    plans
}

#[inline]
fn gather_flat_ptrs<T: Copy>(ptrs: &[ColPtr<'_, T>], codec: RowAddrCodec, ids: &[u32]) -> Vec<T> {
    let n = ids.len();
    let mut out = Vec::with_capacity(n);
    let dst = &mut out.spare_capacity_mut()[..n];
    if codec.row_bits == 0 {
        let base = ptrs[0].ptr;
        let (chunks, rem) = ids.as_chunks::<4>();
        let mut pos = 0usize;
        for &[r0, r1, r2, r3] in chunks {
            // SAFETY: Every encoded row ID satisfies `r < batch.raw_len <= slice.len()`.
            unsafe {
                dst.get_unchecked_mut(pos).write(*base.add(r0 as usize));
                dst.get_unchecked_mut(pos + 1).write(*base.add(r1 as usize));
                dst.get_unchecked_mut(pos + 2).write(*base.add(r2 as usize));
                dst.get_unchecked_mut(pos + 3).write(*base.add(r3 as usize));
            }
            pos += 4;
        }
        for &r in rem {
            // SAFETY: Every encoded row ID satisfies `r < batch.raw_len <= slice.len()`.
            unsafe { dst.get_unchecked_mut(pos).write(*base.add(r as usize)) };
            pos += 1;
        }
    } else {
        let (chunks, rem) = ids.as_chunks::<4>();
        let mut pos = 0usize;
        for &[id0, id1, id2, id3] in chunks {
            let (b0, p0) = codec.decode(id0);
            let (b1, p1) = codec.decode(id1);
            let (b2, p2) = codec.decode(id2);
            let (b3, p3) = codec.decode(id3);
            // SAFETY: `build_col_gather_plans` verified `ptrs.len() == batches.len()` and
            // `slice.len() >= batches[bi].raw_len` for every non-empty batch referenced by `ids`.
            unsafe {
                dst.get_unchecked_mut(pos)
                    .write(*ptrs.get_unchecked(b0).ptr.add(p0));
                dst.get_unchecked_mut(pos + 1)
                    .write(*ptrs.get_unchecked(b1).ptr.add(p1));
                dst.get_unchecked_mut(pos + 2)
                    .write(*ptrs.get_unchecked(b2).ptr.add(p2));
                dst.get_unchecked_mut(pos + 3)
                    .write(*ptrs.get_unchecked(b3).ptr.add(p3));
            }
            pos += 4;
        }
        for &id in rem {
            let (bi, phys) = codec.decode(id);
            // SAFETY: Same verified batch/row bounds as above.
            unsafe {
                dst.get_unchecked_mut(pos)
                    .write(*ptrs.get_unchecked(bi).ptr.add(phys));
            }
            pos += 1;
        }
    }
    // SAFETY: Every slot in `0..n` was initialized above.
    unsafe { out.set_len(n) };
    out
}

#[inline]
fn reconstruct_primary_col(
    sorted: &SortedRows,
    kind: PrimaryFlatKind,
    ty: LogicalType,
    lo: usize,
    hi: usize,
) -> ColumnVector<'static> {
    let n = hi - lo;
    macro_rules! build_reconstruct {
        ($conv:expr, $var:ident) => {{
            let mut out = Vec::with_capacity(n);
            let dst = &mut out.spare_capacity_mut()[..n];
            match sorted {
                SortedRows::Compact8 {
                    entries,
                    min_key,
                    descending,
                    ..
                } => {
                    let desc = *descending;
                    let base = *min_key;
                    for (slot, &e) in dst.iter_mut().zip(&entries[lo..hi]) {
                        let stored = base + (e >> 32);
                        let raw = if desc { !stored } else { stored };
                        slot.write($conv(raw));
                    }
                }
                SortedRows::Full12 {
                    entries,
                    descending,
                    ..
                } => {
                    let desc = *descending;
                    for (slot, &e) in dst.iter_mut().zip(&entries[lo..hi]) {
                        let stored = e.key();
                        let raw = if desc { !stored } else { stored };
                        slot.write($conv(raw));
                    }
                }
                _ => unreachable!(),
            }
            // SAFETY: Every slot in `0..n` was initialized above.
            unsafe { out.set_len(n) };
            ColumnVector::new(ty, ColumnData::$var(out))
        }};
    }
    match kind {
        PrimaryFlatKind::I64 => build_reconstruct!(|k: u64| (k ^ (1u64 << 63)) as i64, FlatI64),
        PrimaryFlatKind::U64 => build_reconstruct!(|k: u64| k, FlatU64),
        PrimaryFlatKind::I32 => {
            build_reconstruct!(|k: u64| ((k as u32) ^ (1u32 << 31)) as i32, FlatI32)
        }
        PrimaryFlatKind::F64 => build_reconstruct!(sortable_u64_to_f64, FlatF64),
        PrimaryFlatKind::Bool => build_reconstruct!(|k: u64| k as u8, FlatBool),
    }
}

#[inline]
fn gather_outline_sv<'a>(
    ty: &LogicalType,
    n: usize,
    ids: &[u32],
    mut resolve: impl FnMut(u32) -> (StringView, &'a [BufferBacking<'a>]),
) -> ColumnVector<'static> {
    let mut views = Vec::with_capacity(n);
    let mut buffers = BufferBackingList::Empty;
    let mut arena = Vec::new();
    for &id in ids {
        let (sv, sb) = resolve(id);
        if sv.is_inline() {
            views.push(sv);
        } else if let Ok(v) = append_arena_view(sv.as_bytes(sb), &mut arena, &mut buffers, None) {
            views.push(v);
        }
    }
    let mut data = ColumnData::StringView { views, buffers };
    let _ = flush_col_arena(&mut data, &mut arena, None);
    ColumnVector::new(ty.clone(), data)
}

fn gather_sorted_chunk(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    sorted: &SortedRows,
    flat_schema: &[LogicalType],
    plans: &[ColGatherPlan<'_>],
    range: core::ops::Range<usize>,
    seq: u64,
) -> OwnedBatch {
    let (lo, hi) = (range.start, range.end);
    let n = hi - lo;
    let need_ids = plans.iter().any(|p| {
        !matches!(
            p,
            ColGatherPlan::PrimaryReconstruct(_) | ColGatherPlan::AllConstant(_)
        )
    });
    let mut id_buf = [0u32; BATCH_SIZE];
    let ids = &mut id_buf[..n];
    if need_ids {
        sorted.copy_row_ids(lo, ids);
    }

    macro_rules! gather_flat_arm {
        ($ty:expr, $s:expr, $var:ident) => {
            ColumnVector::new(
                $ty.clone(),
                ColumnData::$var(gather_flat_ptrs($s, codec, ids)),
            )
        };
    }

    let mut columns = Vec::with_capacity(flat_schema.len());
    for (c_idx, (ty, plan)) in flat_schema.iter().zip(plans.iter()).enumerate() {
        let col = match plan {
            ColGatherPlan::PrimaryReconstruct(kind) => {
                reconstruct_primary_col(sorted, *kind, ty.clone(), lo, hi)
            }
            ColGatherPlan::AllConstant(val) => ColumnVector::new(
                ty.clone(),
                ColumnData::Constant {
                    value: val.clone(),
                    len: n,
                },
            ),
            ColGatherPlan::AllFlatI32(s) => gather_flat_arm!(ty, s, FlatI32),
            ColGatherPlan::AllFlatI64(s) => gather_flat_arm!(ty, s, FlatI64),
            ColGatherPlan::AllFlatU64(s) => gather_flat_arm!(ty, s, FlatU64),
            ColGatherPlan::AllFlatI128(s) => gather_flat_arm!(ty, s, FlatI128),
            ColGatherPlan::AllFlatF64(s) => gather_flat_arm!(ty, s, FlatF64),
            ColGatherPlan::AllFlatBool(s) => gather_flat_arm!(ty, s, FlatBool),
            ColGatherPlan::AllInlineStringView(s) => ColumnVector::new(
                ty.clone(),
                ColumnData::StringView {
                    views: gather_flat_ptrs(s, codec, ids),
                    buffers: BufferBackingList::Empty,
                },
            ),
            ColGatherPlan::AllStringView(s) => gather_outline_sv(ty, n, ids, |id| {
                let (bi, phys) = codec.decode(id);
                let (sv_slice, sb) = s[bi];
                (sv_slice[phys], sb)
            }),
            ColGatherPlan::AllDictInlineStringView(s) => {
                let mut views = Vec::with_capacity(n);
                let dst = &mut views.spare_capacity_mut()[..n];
                for (slot, &id) in dst.iter_mut().zip(ids.iter()) {
                    let (bi, phys) = codec.decode(id);
                    let (keys, vals) = s[bi];
                    slot.write(vals[keys.get(phys)]);
                }
                // SAFETY: Every slot in `0..n` was initialized above.
                unsafe { views.set_len(n) };
                ColumnVector::new(
                    ty.clone(),
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::Empty,
                    },
                )
            }
            ColGatherPlan::AllDictStringView(s) => gather_outline_sv(ty, n, ids, |id| {
                let (bi, phys) = codec.decode(id);
                let (keys, vals, sb) = s[bi];
                (vals[keys.get(phys)], sb)
            }),
            ColGatherPlan::Generic => {
                let mut dst = ColumnVector::new_empty(ty.clone(), n);
                let mut dst_valid: Option<ValidityBitmap> = None;
                let mut dst_absent: Option<alloc::boxed::Box<ValidityBitmap>> = None;
                let mut arena = Vec::new();
                for (row_out, &id) in ids.iter().enumerate() {
                    let (bi, phys) = codec.decode(id);
                    let src = &batches[bi].columns[c_idx];
                    if col_row_is_null(src, phys) {
                        record_null_absent(src, phys, row_out, n, &mut dst_valid, &mut dst_absent);
                        push_default_slot(&mut dst.data);
                    } else {
                        let _ = copy_non_null_row_checked(src, phys, &mut dst.data, &mut arena);
                    }
                }
                let _ = flush_col_arena(&mut dst.data, &mut arena, None);
                dst.set_validity_and_absent(dst_valid, dst_absent);
                dst
            }
        };
        columns.push(col);
    }
    VectorBatch::dense(columns, n, seq)
}

/// Bounded-wave multi-core gather streaming ordered [`BATCH_SIZE`] chunks directly into `sink`
/// from multi-batch inputs + [`SortedRows`] without concatenating input batches.
#[allow(clippy::too_many_arguments)]
fn gather_sorted_into_sink(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    sorted: &SortedRows,
    schema: &[LogicalType],
    keys: &[SortKey],
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let total = sorted.len();
    if total == 0 {
        return Ok(());
    }
    let flat_schema: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
    let primary_col = keys.first().map(|k| k.col);
    let plans = build_col_gather_plans(
        batches,
        flat_schema.len(),
        primary_col,
        sorted.primary_reconstruct(),
    );
    let num_chunks = total.div_ceil(BATCH_SIZE);

    if total < 16_384 || exec.parallelism() <= 1 || num_chunks <= 1 {
        for seq in 0..num_chunks {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            let lo = seq * BATCH_SIZE;
            let hi = (lo + BATCH_SIZE).min(total);
            let b = gather_sorted_chunk(
                batches,
                codec,
                sorted,
                &flat_schema,
                &plans,
                lo..hi,
                seq as u64,
            );
            sink.push_batch(b)?;
        }
        return Ok(());
    }

    let workers = exec.parallelism().min(num_chunks).max(1);
    let est_chunk_bytes = flat_schema
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add)
        .max(8)
        .saturating_mul(BATCH_SIZE);
    let mut wave_chunks = (workers * 16).clamp(64, 512);
    if let Some(pool) = budget {
        let avail = pool.limit().saturating_sub(pool.used());
        let fit = (avail / est_chunk_bytes.max(1)).max(1);
        wave_chunks = wave_chunks.min(fit);
    }
    let mut wave_res = budget.map(|p| p.register_reservation(0));
    let mut wave_start = 0usize;
    while wave_start < num_chunks {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let wave_len = (num_chunks - wave_start).min(wave_chunks);
        let mut wave_out: Vec<Option<(OwnedBatch, usize)>> = (0..wave_len).map(|_| None).collect();
        let next_idx = AtomicUsize::new(0);
        let track_wave = wave_res.is_some();
        {
            let view = DisjointBuf::from_slice(&mut wave_out);
            exec.run_parallel(workers, &|_wid, _active| loop {
                let i = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                if i >= wave_len {
                    break;
                }
                let seq = wave_start + i;
                let lo = seq * BATCH_SIZE;
                let hi = (lo + BATCH_SIZE).min(total);
                let b = gather_sorted_chunk(
                    batches,
                    codec,
                    sorted,
                    &flat_schema,
                    &plans,
                    lo..hi,
                    seq as u64,
                );
                let bytes = if track_wave {
                    estimate_batch_untracked_bytes(&b)
                } else {
                    0
                };
                // SAFETY: each `i` in `0..wave_len` is claimed at most once via atomic `fetch_add`.
                unsafe { *view.get_mut(i) = Some((b, bytes)) };
            });
        }
        if let Some(res) = wave_res.as_mut() {
            let wave_bytes: usize = wave_out
                .iter()
                .flatten()
                .map(|&(_, bytes)| bytes)
                .fold(0usize, usize::saturating_add);
            let _ = res.set_usage(wave_bytes);
        }
        for (b, bytes) in wave_out.into_iter().flatten() {
            if let Some(res) = wave_res.as_mut() {
                res.release(bytes);
            }
            sink.push_batch(b)?;
        }
        if let Some(res) = wave_res.as_mut() {
            let _ = res.set_usage(0);
        }
        wave_start += wave_len;
    }
    Ok(())
}

/// Emits an already-sorted batch stream into `sink`, moving dense owned batches zero-copy.
fn emit_identity_batches<'a>(
    batches: impl IntoIterator<Item = VectorBatch<'a>>,
    schema: &[LogicalType],
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let mut seq = 0u64;
    for b in batches {
        if b.is_empty() {
            continue;
        }
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let has_dict = b
            .columns
            .iter()
            .any(|c| matches!(c.data, ColumnData::Dictionary { .. }));
        let owned = if b.sel.is_none() && !has_dict {
            take_to_owned_batch(b, None)?
        } else {
            concat_to_owned_batch(&[b], schema)
        };
        if owned.len() <= BATCH_SIZE {
            let mut b = owned;
            b.batch_seq = seq;
            seq += 1;
            sink.push_batch(b)?;
        } else {
            for mut chunk in split_dense_owned_batch(owned) {
                chunk.batch_seq = seq;
                seq += 1;
                sink.push_batch(chunk)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sort_and_emit_in_memory(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if let Some((codec, total_rows)) = RowAddrCodec::try_for_batches(batches) {
        if total_rows == 0 {
            return Ok(());
        }
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let sorted = sort_batches_rows(batches, codec, total_rows, keys, cmp_mode, exec)?;
        if matches!(sorted, SortedRows::Identity { .. }) {
            return emit_identity_batches(batches.iter().cloned(), schema, cancel, sink);
        }
        return gather_sorted_into_sink(
            batches, codec, &sorted, schema, keys, budget, exec, cancel, sink,
        );
    }

    let combined = concat_to_owned_batch_parallel(batches, schema, exec);
    if combined.is_empty() {
        return Ok(());
    }
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let sorted = SortedRows::Indices(sort_dense_indices_parallel(
        &combined, keys, cmp_mode, exec,
    )?);
    gather_sorted_into_sink(
        core::slice::from_ref(&combined),
        RowAddrCodec::DENSE,
        &sorted,
        schema,
        &[],
        budget,
        exec,
        cancel,
        sink,
    )
}

#[allow(clippy::too_many_arguments)]
fn sort_and_emit_owned_in_memory(
    mut batches: Vec<OwnedBatch>,
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    held_res: &mut [MemoryReservation],
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if let Some((codec, total_rows)) = RowAddrCodec::try_for_batches(&batches) {
        if total_rows == 0 {
            return Ok(());
        }
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let sorted = sort_batches_rows(&batches, codec, total_rows, keys, cmp_mode, exec)?;
        if matches!(sorted, SortedRows::Identity { .. }) {
            return emit_identity_batches(batches, schema, cancel, sink);
        }
        // When the primary key column will be reconstructed directly from `sorted`, drop its
        // input buffers immediately before gather allocates output chunks to reduce peak RSS.
        if sorted.primary_reconstruct().is_some()
            && let Some(primary) = keys.first()
        {
            let p_col = primary.col;
            let mut freed = 0usize;
            for b in &mut batches {
                if let Some(col) = b.columns.get_mut(p_col) {
                    let elem_bytes = match &col.data {
                        ColumnData::FlatI64(v) => v.len() * 8,
                        ColumnData::FlatU64(v) => v.len() * 8,
                        ColumnData::FlatF64(v) => v.len() * 8,
                        ColumnData::FlatI32(v) => v.len() * 4,
                        ColumnData::FlatBool(v) => v.len(),
                        _ => 0,
                    };
                    freed = freed.saturating_add(elem_bytes);
                    col.data = ColumnData::FlatBool(Vec::new());
                }
            }
            for r in held_res.iter_mut() {
                if freed == 0 {
                    break;
                }
                let rel = r.used().min(freed);
                r.release(rel);
                freed -= rel;
            }
        }
        return gather_sorted_into_sink(
            &batches, codec, &sorted, schema, keys, budget, exec, cancel, sink,
        );
    }

    sort_and_emit_in_memory(&batches, schema, keys, cmp_mode, budget, exec, cancel, sink)
}

/// Stateful external-memory sort collector with embedded [`MemoryReservation`], 1-FD
/// multiplexed 256 KiB block-buffered sorted run spilling, and streaming multi-pass k-way merge
/// into [`BatchSink`].
pub(crate) struct SortCollector {
    schema: Vec<LogicalType>,
    keys: Arc<[SortKey]>,
    cmp_mode: CmpMode,
    in_memory: Vec<OwnedBatch>,
    in_memory_bytes: usize,
    in_memory_tracked_bytes: usize,
    spilled_runs: Vec<SpillSegment>,
    spill_appender: MultiplexedSpillAppender,
    reservation: MemoryReservation,
}

impl SortCollector {
    /// Creates a new [`SortCollector`] backed by `reservation`.
    pub(crate) fn new(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        cmp_mode: CmpMode,
        reservation: MemoryReservation,
    ) -> Result<Self, EngineError> {
        check_sort_keys(&keys, schema.len())?;
        Ok(Self {
            schema: schema.iter().map(unwrap_dict_type).collect(),
            keys: Arc::from(keys),
            cmp_mode,
            in_memory: Vec::new(),
            in_memory_bytes: 0,
            in_memory_tracked_bytes: 0,
            spilled_runs: Vec::new(),
            spill_appender: MultiplexedSpillAppender::new(),
            reservation,
        })
    }

    /// Consumes a batch into this collector, spilling a sorted run into the shared single-FD
    /// [`SpillFile`] whenever the embedded [`MemoryReservation`] exceeds its limit or requests
    /// cooperative spill (accounting for both untracked column arrays and `TrackedBuf` buffers).
    pub(crate) fn push_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        budget_acct: Option<&Arc<dyn BudgetAccount>>,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        let clone_to_owned = || take_to_owned_batch(batch.clone(), budget_acct).ok();
        let owned = match clone_to_owned() {
            Some(b) => b,
            None if !self.in_memory.is_empty() && self.reservation.pool().spill_io().is_some() => {
                self.spill_in_memory_run(spilled_counter)?;
                clone_to_owned().ok_or(EngineError::OutOfMemory)?
            }
            None => return Err(EngineError::OutOfMemory),
        };
        self.in_memory_bytes = self
            .in_memory_bytes
            .saturating_add(estimate_batch_untracked_bytes(&owned));
        self.in_memory_tracked_bytes = self
            .in_memory_tracked_bytes
            .saturating_add(owned.tracked_buffer_bytes());
        self.in_memory.push(owned);

        let total_held = self
            .in_memory_bytes
            .saturating_add(self.in_memory_tracked_bytes);
        let over_budget = self.reservation.set_usage(self.in_memory_bytes).is_err();
        let coop_spill = self.reservation.should_spill()
            || (self.reservation.pool().is_under_pressure()
                && total_held >= self.reservation.floor());
        if over_budget || (coop_spill && total_held > 0) {
            if self.reservation.pool().spill_io().is_some() {
                self.spill_in_memory_run(spilled_counter)?;
            } else if over_budget {
                return Err(EngineError::OutOfMemory);
            }
        }
        Ok(())
    }

    /// Sorts all currently buffered in-memory batches and appends them as one sorted 256 KiB
    /// block-buffered [`SpillSegment`] run into this collector's single shared [`SpillFile`],
    /// reclaiming RAM immediately without allocating additional OS file descriptors.
    pub(crate) fn spill_in_memory_run(
        &mut self,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        if self.in_memory.is_empty() {
            return Ok(());
        }
        let spill_io = self
            .reservation
            .pool()
            .spill_io()
            .cloned()
            .ok_or(EngineError::OutOfMemory)?;
        let chunk_rows = spill_chunk_rows_for_budget(&self.schema, self.reservation.pool().limit());
        let sorted_batches = sort_and_chunk_run(
            core::mem::take(&mut self.in_memory),
            &self.schema,
            &self.keys,
            self.cmp_mode,
            chunk_rows,
        )?;
        if !sorted_batches.is_empty() {
            let seg =
                self.spill_appender
                    .append_batches(&sorted_batches, &spill_io, spilled_counter)?;
            if seg.len > 0 {
                self.spilled_runs.push(seg);
            }
        }
        self.in_memory_bytes = 0;
        self.in_memory_tracked_bytes = 0;
        self.reservation.set_usage(0)?;
        Ok(())
    }

    /// Merges multiple workers' [`SortCollector`]s and streams sorted output batches directly into
    /// `sink`, using in-memory bit-skipping radix sort when unspilled or multi-pass k-way external
    /// merge when any worker spilled (or when final sort overhead exceeds the memory budget with
    /// `SpillIo`).
    pub(crate) fn merge_and_finish_into_sink(
        mut collectors: Vec<Self>,
        spilled_counter: Option<&AtomicU64>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        sink: &mut dyn BatchSink,
    ) -> Result<(), EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let Some(first) = collectors.first() else {
            return Ok(());
        };
        let (schema, keys, cmp_mode, pool) = (
            first.schema.clone(),
            Arc::clone(&first.keys),
            first.cmp_mode,
            first.reservation.pool().clone(),
        );

        if collectors.iter().all(|c| c.spilled_runs.is_empty()) {
            let mut all_batches = Vec::new();
            let mut held_res = Vec::with_capacity(collectors.len());
            for c in collectors.drain(..) {
                all_batches.extend(c.in_memory);
                held_res.push(c.reservation);
            }
            if all_batches.is_empty() {
                return Ok(());
            }
            let held_bytes = held_res
                .iter()
                .map(MemoryReservation::used)
                .fold(0usize, usize::saturating_add);
            let tracked = all_batches
                .iter()
                .map(VectorBatch::tracked_buffer_bytes)
                .fold(0usize, usize::saturating_add);
            let extra = estimate_sort_bytes(&all_batches, &schema)
                .saturating_sub(held_bytes.saturating_add(tracked));
            let sort_guard = if extra > 0 {
                match pool.reserve(extra) {
                    Ok(g) => Some(g),
                    Err(EngineError::OutOfMemory) if pool.spill_io().is_some() => {
                        let spill_io = pool.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
                        let runs = spill_batches_multiplexed(
                            all_batches,
                            &schema,
                            &keys,
                            cmp_mode,
                            (pool.limit() / 2).max(64 * 1024),
                            spill_chunk_rows_for_budget(&schema, pool.limit()),
                            &spill_io,
                            spilled_counter,
                            cancel,
                        )?;
                        drop(held_res);
                        return kway_merge_spill_runs_into_sink(
                            runs,
                            &schema,
                            &keys,
                            cmp_mode,
                            &pool,
                            spilled_counter,
                            cancel,
                            sink,
                        );
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            all_batches.sort_by_key(VectorBatch::seq);
            let res = sort_and_emit_owned_in_memory(
                all_batches,
                &schema,
                &keys,
                cmp_mode,
                Some(&pool),
                &mut held_res,
                exec,
                cancel,
                sink,
            );
            drop((held_res, sort_guard));
            return res;
        }

        let mut runs = Vec::new();
        for mut c in collectors {
            if !c.in_memory.is_empty() {
                c.spill_in_memory_run(spilled_counter)?;
            }
            runs.append(&mut c.spilled_runs);
        }
        if runs.is_empty() {
            return Ok(());
        }
        kway_merge_spill_runs_into_sink(
            runs,
            &schema,
            &keys,
            cmp_mode,
            &pool,
            spilled_counter,
            cancel,
            sink,
        )
    }
}

/// Groups `batches` into accumulated multi-batch sorted runs up to `run_target_bytes` and writes
/// all runs sequentially into a single multiplexed [`SpillFile`], returning one [`SpillSegment`]
/// per sorted run.
#[allow(clippy::too_many_arguments)]
pub(super) fn spill_batches_multiplexed(
    batches: Vec<OwnedBatch>,
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    run_target_bytes: usize,
    run_chunk_rows: usize,
    spill_io: &Arc<dyn crate::host::SpillIo>,
    spilled_counter: Option<&AtomicU64>,
    cancel: &dyn CancelToken,
) -> Result<Vec<SpillSegment>, EngineError> {
    let mut writer = SpillBatchWriter::new(spill_io.create_file()?);
    let (mut seg_ranges, mut acc, mut acc_bytes) = (Vec::new(), Vec::new(), 0usize);

    let mut flush_acc = |acc: &mut Vec<OwnedBatch>| -> Result<(), EngineError> {
        if acc.is_empty() {
            return Ok(());
        }
        let sorted =
            sort_and_chunk_run(core::mem::take(acc), schema, keys, cmp_mode, run_chunk_rows)?;
        if !sorted.is_empty() {
            let start = writer.bytes_written();
            for b in &sorted {
                writer.write_batch(b)?;
            }
            let len = writer.bytes_written() - start;
            if len > 0 {
                seg_ranges.push((start, len));
            }
        }
        Ok(())
    };

    for b in batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if b.is_empty() {
            continue;
        }
        let b_bytes = estimate_batch_untracked_bytes(&b);
        if !acc.is_empty() && acc_bytes.saturating_add(b_bytes) > run_target_bytes {
            flush_acc(&mut acc)?;
            acc_bytes = 0;
        }
        acc.push(b);
        acc_bytes = acc_bytes.saturating_add(b_bytes);
    }
    flush_acc(&mut acc)?;
    finish_segments(writer, seg_ranges, spilled_counter)
}

/// Zero-encoding batch-buffered cursor over one sorted [`SpillSegment`] with [`BudgetPool`]
/// accounting for the active in-memory batch.
pub(crate) struct SortRunCursor<'a> {
    reader: SpillBatchReader<'a>,
    cur_batch: Option<OwnedBatch>,
    cur_row: usize,
    batch_res: MemoryReservation,
}

impl<'a> SortRunCursor<'a> {
    pub(crate) fn new(
        seg: &'a SpillSegment,
        block_size: usize,
        pool: &BudgetPool,
        budget: Option<Arc<dyn BudgetAccount>>,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            reader: SpillBatchReader::from_segment_with_block_size(seg, block_size)?
                .with_budget(budget),
            cur_batch: None,
            cur_row: 0,
            batch_res: pool.register_reservation(0),
        })
    }

    pub(crate) fn advance(&mut self) -> Result<bool, EngineError> {
        loop {
            if let Some(batch) = &self.cur_batch {
                if self.cur_row < batch.len() {
                    self.cur_row += 1;
                    return Ok(true);
                }
                self.cur_batch = None;
                self.cur_row = 0;
                self.batch_res.set_usage(0)?;
            }
            let next = if self.batch_res.pool().limit() >= 4096 {
                self.reader.next_batch_reserved(&mut self.batch_res)?
            } else {
                let b = self.reader.next_batch()?;
                if let Some(ref batch) = b {
                    let need = estimate_batch_untracked_bytes(batch);
                    if self.batch_res.set_usage(need).is_err() {
                        let avail = self.batch_res.pool().spillable_headroom();
                        let _ = self.batch_res.set_usage(need.min(avail));
                    }
                }
                b
            };
            match next {
                Some(b) if !b.is_empty() => {
                    self.batch_res.shrink_to_fit();
                    self.cur_batch = Some(b);
                    self.cur_row = 1;
                    return Ok(true);
                }
                Some(_) => {
                    self.batch_res.set_usage(0)?;
                }
                None => return Ok(false),
            }
        }
    }

    #[inline]
    pub(crate) fn current_batch_and_phys(&self) -> Option<(&OwnedBatch, usize)> {
        let batch = self.cur_batch.as_ref()?;
        let row_idx = self.cur_row.checked_sub(1)?;
        Some((
            batch,
            batch.sel.as_ref().map_or(row_idx, |s| s[row_idx] as usize),
        ))
    }
}

pub(crate) struct RunHeap<'a> {
    pub(crate) heap: Vec<usize>,
    keys: &'a [SortKey],
    cmp_mode: CmpMode,
}

impl<'a> RunHeap<'a> {
    pub(crate) fn new(cap: usize, keys: &'a [SortKey], cmp_mode: CmpMode) -> Self {
        Self {
            heap: Vec::with_capacity(cap),
            keys,
            cmp_mode,
        }
    }

    #[inline]
    fn less(&self, a: usize, b: usize, cursors: &[SortRunCursor<'_>]) -> bool {
        let (ba, pa) = cursors[a].current_batch_and_phys().unwrap();
        let (bb, pb) = cursors[b].current_batch_and_phys().unwrap();
        cmp_batch_rows(ba, pa, bb, pb, self.keys, self.cmp_mode).then_with(|| a.cmp(&b))
            == Ordering::Less
    }

    pub(crate) fn push(&mut self, idx: usize, cursors: &[SortRunCursor<'_>]) {
        let mut pos = self.heap.len();
        self.heap.push(idx);
        while pos > 0 && self.less(self.heap[pos], self.heap[(pos - 1) >> 1], cursors) {
            let p = (pos - 1) >> 1;
            self.heap.swap(pos, p);
            pos = p;
        }
    }

    pub(crate) fn advance_root(
        &mut self,
        cursors: &mut [SortRunCursor<'_>],
    ) -> Result<(), EngineError> {
        let run_idx = self.heap[0];
        if cursors[run_idx].advance()? {
            self.sift_down(0, cursors);
        } else {
            self.heap.swap_remove(0);
            if !self.heap.is_empty() {
                self.sift_down(0, cursors);
            }
        }
        Ok(())
    }

    fn sift_down(&mut self, mut pos: usize, cursors: &[SortRunCursor<'_>]) {
        let n = self.heap.len();
        while (pos << 1) + 1 < n {
            let l = (pos << 1) + 1;
            let best = if l + 1 < n && self.less(self.heap[l + 1], self.heap[l], cursors) {
                l + 1
            } else {
                l
            };
            if !self.less(self.heap[best], self.heap[pos], cursors) {
                break;
            }
            self.heap.swap(pos, best);
            pos = best;
        }
    }
}

/// Opens `SortRunCursor`s and initializes a min-heap over `runs`, returning `(reader_res, cursors, heap)`.
pub(crate) fn open_sorted_run_merge<'a>(
    runs: &'a [SpillSegment],
    keys: &'a [SortKey],
    cmp_mode: CmpMode,
    pool: &BudgetPool,
    track_bufs: bool,
) -> Result<(MemoryReservation, Vec<SortRunCursor<'a>>, RunHeap<'a>), EngineError> {
    let fanin = runs.len();
    let (reader_res, block_size) = reserve_merge_block_size(pool, fanin);
    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        track_bufs.then(|| Arc::new(pool.clone()) as Arc<dyn BudgetAccount>);
    let mut cursors = Vec::with_capacity(fanin);
    for seg in runs {
        cursors.push(SortRunCursor::new(
            seg,
            block_size,
            pool,
            budget_acct.clone(),
        )?);
    }
    let mut rheap = RunHeap::new(fanin, keys, cmp_mode);
    for idx in 0..fanin {
        if cursors[idx].advance()? {
            rheap.push(idx, &cursors);
        }
    }
    Ok((reader_res, cursors, rheap))
}

/// Multi-pass bounded-fan-in run reducer shared by external sort and external hash aggregation.
pub(crate) fn reduce_spill_runs_multipass(
    mut runs: Vec<SpillSegment>,
    pool: &BudgetPool,
    spilled_counter: Option<&AtomicU64>,
    cancel: &dyn CancelToken,
    mut merge_chunk: impl FnMut(&[SpillSegment], &mut SpillBatchWriter) -> Result<(), EngineError>,
) -> Result<Vec<SpillSegment>, EngineError> {
    let fanin_cap = (pool.limit() / 4096).clamp(2, MAX_MERGE_FANIN);
    while runs.len() > fanin_cap {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let spill_io = pool.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
        let mut writer = SpillBatchWriter::new(spill_io.create_file()?);
        let mut next_ranges = Vec::with_capacity(runs.len().div_ceil(fanin_cap));
        for chunk in runs.chunks(fanin_cap) {
            let start = writer.bytes_written();
            merge_chunk(chunk, &mut writer)?;
            let len = writer.bytes_written() - start;
            if len > 0 {
                next_ranges.push((start, len));
            }
        }
        runs = finish_segments(writer, next_ranges, spilled_counter)?;
    }
    Ok(runs)
}

#[allow(clippy::too_many_arguments)]
fn kway_merge_group(
    runs: &[SpillSegment],
    schema: &[LogicalType],
    keys: &Arc<[SortKey]>,
    cmp_mode: CmpMode,
    pool: &BudgetPool,
    out_chunk_rows: usize,
    track_out_bufs: bool,
    cancel: &dyn CancelToken,
    mut on_batch: impl FnMut(OwnedBatch) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    if runs.is_empty() {
        return Ok(());
    }
    let (reader_res, mut cursors, mut rheap) =
        open_sorted_run_merge(runs, keys, cmp_mode, pool, true)?;
    let out_chunk_rows = out_chunk_rows.clamp(1, BATCH_SIZE);
    let max_blk = (pool.limit() / 4).clamp(256, super::super::row_store::ROW_BLOCK_BYTES);
    let mut pending =
        RowBlockStore::with_heap_block_bytes(RowLayout::with_block_bytes(schema, max_blk), max_blk);
    let mut pending_res = pool.register_reservation(0);
    let track_bufs = pool.limit() >= 4096;
    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        (track_out_bufs && track_bufs).then(|| Arc::new(pool.clone()) as Arc<dyn BudgetAccount>);
    let mut seq = 0u64;

    while !rheap.heap.is_empty() {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if let Some((batch, phys)) = cursors[rheap.heap[0]].current_batch_and_phys() {
            pending.append_row(batch, phys)?;
        }
        rheap.advance_root(&mut cursors)?;
        let need = pending.estimated_bytes();
        let over_budget = if pending_res.set_usage(need).is_err() {
            if !track_bufs {
                let avail = pool.spillable_headroom();
                let _ = pending_res.set_usage(need.min(avail));
            }
            true
        } else {
            false
        };
        if pending.len() >= out_chunk_rows || (over_budget && !pending.is_empty()) {
            let drained = pending.drain_to_batch(seq, budget_acct.as_ref())?;
            pending_res.set_usage(0)?;
            on_batch(drained)?;
            seq += 1;
        }
    }
    if !pending.is_empty() {
        let drained = pending.drain_to_batch(seq, budget_acct.as_ref())?;
        pending_res.set_usage(0)?;
        on_batch(drained)?;
    }
    drop((pending_res, cursors, reader_res));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn kway_merge_spill_runs_into_sink(
    runs: Vec<SpillSegment>,
    schema: &[LogicalType],
    keys: &Arc<[SortKey]>,
    cmp_mode: CmpMode,
    pool: &BudgetPool,
    spilled_counter: Option<&AtomicU64>,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let pass_chunk_rows = spill_chunk_rows_for_budget(schema, pool.limit());
    let runs = reduce_spill_runs_multipass(runs, pool, spilled_counter, cancel, |chunk, w| {
        kway_merge_group(
            chunk,
            schema,
            keys,
            cmp_mode,
            pool,
            pass_chunk_rows,
            true,
            cancel,
            |b| w.write_batch(&b),
        )
    })?;
    kway_merge_group(
        &runs,
        schema,
        keys,
        cmp_mode,
        pool,
        BATCH_SIZE,
        false,
        cancel,
        |b| sink.push_batch(b),
    )
}

/// Sorts all rows across `batches` according to `keys` and `cmp_mode`, enforcing an optional
/// [`BudgetPool`] ceiling, spilling sorted runs via [`SortCollector`] when `SpillIo` is attached,
/// and streaming sorted output batches into `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sort_batches_into_sink(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    spilled_counter: Option<&AtomicU64>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(());
    };
    let schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let _budget_guard = if let Some(pool) = budget {
        let est = estimate_sort_bytes(batches, &schema);
        match if est > 0 {
            pool.reserve(est).map(Some)
        } else {
            Ok(None)
        } {
            Ok(g) => g,
            Err(EngineError::OutOfMemory) if pool.spill_io().is_some() => {
                let mut collector = SortCollector::new(
                    schema,
                    keys.to_vec(),
                    cmp_mode,
                    pool.register_default_reservation(),
                )?;
                for b in batches {
                    if cancel.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    collector.push_batch(b, None, spilled_counter)?;
                }
                return SortCollector::merge_and_finish_into_sink(
                    vec![collector],
                    spilled_counter,
                    exec,
                    cancel,
                    sink,
                );
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    sort_and_emit_in_memory(batches, &schema, keys, cmp_mode, budget, exec, cancel, sink)
}

/// Sorts all rows across `batches` according to `keys` and `cmp_mode`, enforcing an optional
/// [`BudgetPool`] ceiling and leveraging parallel concatenation on `exec`.
pub(crate) fn sort_batches_with_budget(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let mut collect = CollectBatchSink::new();
    sort_batches_into_sink(
        batches,
        keys,
        cmp_mode,
        budget,
        None,
        exec,
        cancel,
        &mut collect,
    )?;
    Ok(collect.into_batches())
}

/// Sorts all rows across `batches` according to `keys` and `cmp_mode`.
pub fn sort_batches(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    sort_batches_with_budget(batches, keys, cmp_mode, None, exec, cancel)
}
