//! Bit-skipping compact radix sort and bounded-heap TopK execution.
//!
//! Fixed-width primary sort keys (`Int64`, `Int32`, `Date32`, `Timestamp64`, `Float64`, `Bool`)
//! are mapped to order-preserving `u64` keys and sorted via 8-bit LSD radix passes that skip any
//! byte position whose bits are invariant across the slice (`varying = fold(|k| k ^ first)`),
//! falling back to unstable comparison sort below 64 rows and tie-breaking multi-key runs.

use alloc::boxed::Box;
use alloc::collections::BinaryHeap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::parallel::DisjointBuf;
use crate::host::{CancelToken, Executor, SpillFile};
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{f64_to_sortable_u64, i32_to_sortable_u32, i64_to_sortable_u64};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue,
    StringView, VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantRef, VectorBatch,
    cmp_decimal128_exact, decode_variant_framed, timestamp_to_nanos, variant_enc,
};

use super::budget::{
    BudgetPool, MemoryReservation, estimate_batch_untracked_bytes, logical_type_row_width,
};
pub(crate) use super::eval_ops::{cmp_scalars, effective_nulls_first};
use super::pipeline::{BatchSink, CollectBatchSink, take_to_owned_batch};
use super::row_store::{
    MultiplexedSpillAppender, RowBlockStore, RowLayout, append_arena_view, flush_arena_chunk,
};
use super::spill::{SpillBatchReader, SpillBatchWriter, SpillSegment, reserve_merge_block_size};
use super::{EngineError, check_col, unwrap_dict_type};

/// Threshold below which insertion/comparison sort beats radix histogram setup.
const RADIX_THRESHOLD: usize = 64;

/// Maximum number of sorted runs merged concurrently in one k-way merge pass.
const MAX_MERGE_FANIN: usize = 32;

#[inline(always)]
pub(crate) fn cmp_nulls(
    a_null: bool,
    b_null: bool,
    key: &SortKey,
    mode: CmpMode,
) -> Option<Ordering> {
    if !a_null && !b_null {
        return None;
    }
    Some(if a_null && b_null {
        Ordering::Equal
    } else if a_null == effective_nulls_first(key, mode) {
        Ordering::Less
    } else {
        Ordering::Greater
    })
}

#[inline]
fn check_sort_keys(keys: &[SortKey], num_columns: usize) -> Result<(), EngineError> {
    for k in keys {
        check_col(k.col, num_columns)?;
    }
    Ok(())
}

/// Flushes any buffered out-of-line string/variant arena bytes onto `data`'s own backing buffers.
#[inline]
pub(crate) fn flush_col_arena(
    data: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(), EngineError> {
    if str_arena.is_empty() {
        return Ok(());
    }
    match data {
        ColumnData::StringView { buffers, .. } => flush_arena_chunk(str_arena, buffers, budget),
        ColumnData::Variant(vc) => flush_arena_chunk(str_arena, &mut vc.buffers, budget),
        _ => {
            str_arena.clear();
            Ok(())
        }
    }
}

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

/// Compares two physical rows `(r_a, r_b)` in `col` on a single `SortKey`.
#[inline]
pub(crate) fn cmp_col_rows(
    col: &ColumnVector<'_>,
    r_a: usize,
    r_b: usize,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    cmp_col_rows_across(col, r_a, col, r_b, key, mode)
}

#[inline]
pub(crate) fn col_row_is_null(col: &ColumnVector<'_>, row: usize) -> bool {
    if !col.is_valid(row) {
        return true;
    }
    match &col.data {
        ColumnData::Constant { value, .. } => value.is_null_or_absent(),
        ColumnData::Dictionary { keys, values } => col_row_is_null(values, keys.get(row)),
        ColumnData::Variant(vc) => {
            let sv = vc.values[row];
            sv.is_empty() || sv.inline_bytes() == Some(&[0x00])
        }
        _ => false,
    }
}

#[inline]
pub(crate) fn cmp_col_non_null(col: &ColumnVector<'_>, r_a: usize, r_b: usize) -> Ordering {
    cmp_col_non_null_across(col, r_a, col, r_b)
}

#[inline]
fn cmp_col_non_null_across(
    col_a: &ColumnVector<'_>,
    r_a: usize,
    col_b: &ColumnVector<'_>,
    r_b: usize,
) -> Ordering {
    match (&col_a.data, &col_b.data) {
        (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) => a[r_a].cmp(&b[r_b]),
        (ColumnData::FlatI64(a), ColumnData::FlatI64(b)) => a[r_a].cmp(&b[r_b]),
        (ColumnData::FlatU64(a), ColumnData::FlatU64(b)) => a[r_a].cmp(&b[r_b]),
        (ColumnData::FlatI128(a), ColumnData::FlatI128(b)) => a[r_a].cmp(&b[r_b]),
        (ColumnData::FlatF64(a), ColumnData::FlatF64(b)) => {
            f64_to_sortable_u64(a[r_a]).cmp(&f64_to_sortable_u64(b[r_b]))
        }
        (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => (a[r_a] != 0).cmp(&(b[r_b] != 0)),
        (
            ColumnData::StringView {
                views: va,
                buffers: ba,
            },
            ColumnData::StringView {
                views: vb,
                buffers: bb,
            },
        ) => va[r_a].cmp_with_buffers(&vb[r_b], ba, bb),
        (
            ColumnData::Dictionary {
                keys: ka,
                values: va,
            },
            _,
        ) => cmp_col_non_null_across(va, ka.get(r_a), col_b, r_b),
        (
            _,
            ColumnData::Dictionary {
                keys: kb,
                values: vb,
            },
        ) => cmp_col_non_null_across(col_a, r_a, vb, kb.get(r_b)),
        (ColumnData::Constant { value: va, .. }, ColumnData::Constant { value: vb, .. }) => {
            cmp_scalars(va, vb, &SortKey::asc(0), CmpMode::JqTotalOrder)
        }
        (ColumnData::Variant(va), ColumnData::Variant(vb)) => va
            .value_ref(r_a)
            .unwrap_or(VariantRef::Null)
            .cmp_jq_total(&vb.value_ref(r_b).unwrap_or(VariantRef::Null)),
        _ => cmp_scalars(
            &col_a.slice_row_typed_scalar(r_a),
            &col_b.slice_row_typed_scalar(r_b),
            &SortKey::asc(0),
            CmpMode::JqTotalOrder,
        ),
    }
}

/// Compares a batch row against a materialized [`ScalarValue`] without allocating.
#[inline]
fn cmp_col_row_vs_scalar(
    col: &ColumnVector<'_>,
    row: usize,
    rhs: &ScalarValue,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    if let Some(ord) = cmp_nulls(
        col_row_is_null(col, row),
        rhs.is_null_or_absent(),
        key,
        mode,
    ) {
        return ord;
    }
    let base = match (&col.logical_type, &col.data, rhs) {
        (LogicalType::Int32, ColumnData::FlatI32(v), ScalarValue::Int32(y))
        | (LogicalType::Date32, ColumnData::FlatI32(v), ScalarValue::Date32(y)) => v[row].cmp(y),
        (LogicalType::Int64, ColumnData::FlatI64(v), ScalarValue::Int64(y)) => v[row].cmp(y),
        (LogicalType::UInt64, ColumnData::FlatU64(v), ScalarValue::UInt64(y)) => v[row].cmp(y),
        (
            LogicalType::Timestamp64 { unit: ux, .. },
            ColumnData::FlatI64(v),
            ScalarValue::Timestamp64 {
                ticks: y, unit: uy, ..
            },
        ) => timestamp_to_nanos(v[row], *ux).cmp(&timestamp_to_nanos(*y, *uy)),
        (
            LogicalType::Decimal { scale: sx, .. },
            ColumnData::FlatI32(_) | ColumnData::FlatI64(_) | ColumnData::FlatI128(_),
            ScalarValue::Decimal128 {
                value: vy,
                scale: sy,
                ..
            },
        ) => {
            let vx = match &col.data {
                ColumnData::FlatI32(v) => i128::from(v[row]),
                ColumnData::FlatI64(v) => i128::from(v[row]),
                ColumnData::FlatI128(v) => v[row],
                _ => unreachable!(),
            };
            cmp_decimal128_exact(vx, *sx, *vy, *sy)
        }
        (LogicalType::Float64, ColumnData::FlatF64(v), ScalarValue::Float64(y)) => {
            f64_to_sortable_u64(v[row]).cmp(&f64_to_sortable_u64(*y))
        }
        (LogicalType::Bool, ColumnData::FlatBool(v), ScalarValue::Bool(y)) => (v[row] != 0).cmp(y),
        (LogicalType::Utf8, ColumnData::StringView { views, buffers }, ScalarValue::Utf8(y)) => {
            views[row].as_bytes(buffers).cmp(y.as_bytes())
        }
        (
            LogicalType::Binary,
            ColumnData::StringView { views, buffers },
            ScalarValue::Binary(y),
        ) => views[row].as_bytes(buffers).cmp(y.as_slice()),
        (_, ColumnData::Dictionary { keys, values }, _) => {
            return cmp_col_row_vs_scalar(values, keys.get(row), rhs, key, mode);
        }
        (_, ColumnData::Constant { value, .. }, _) => return cmp_scalars(value, rhs, key, mode),
        (_, ColumnData::Variant(vc), _) => {
            let va = vc.value_ref(row).unwrap_or(VariantRef::Null);
            if let ScalarValue::Variant(rhs_framed) = rhs {
                let vb = decode_variant_framed(rhs_framed)
                    .and_then(|(rm, rv)| VariantRef::decode(rm, rv))
                    .unwrap_or(VariantRef::Null);
                va.cmp_jq_total(&vb)
            } else if let Some(ord) = va.cmp_vs_scalar(rhs) {
                ord
            } else {
                return cmp_scalars(&col.slice_row_typed_scalar(row), rhs, key, mode);
            }
        }
        _ => return cmp_scalars(&col.slice_row_typed_scalar(row), rhs, key, mode),
    };
    if key.descending { base.reverse() } else { base }
}

/// Bit-skipping 8-bit LSD radix sort over `(key, row_idx)` pairs.
///
/// Computes the bitwise OR of `(k ^ first)` across all entries so any byte whose 8 bits are
/// constant across the slice is skipped completely.
pub(crate) fn radix_sort_pairs(pairs: &mut Vec<(u64, u32)>) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    if n < RADIX_THRESHOLD {
        pairs.sort_unstable_by_key(|&(k, _)| k);
        return;
    }

    let first = pairs[0].0;
    let mut varying = 0u64;
    for &(k, _) in pairs.iter().skip(1) {
        varying |= k ^ first;
    }
    if varying == 0 {
        return;
    }

    let mut scratch = vec![(0u64, 0u32); n];
    let mut src_is_pairs = true;

    for byte_idx in 0..8usize {
        let shift = byte_idx * 8;
        if ((varying >> shift) & 0xff) == 0 {
            continue;
        }
        let (src, dst) = if src_is_pairs {
            (pairs.as_slice(), scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), pairs.as_mut_slice())
        };

        let mut counts = [0usize; 256];
        for &(k, _) in src {
            counts[((k >> shift) & 0xff) as usize] += 1;
        }

        let mut offsets = [0usize; 256];
        let mut acc = 0usize;
        for b in 0..256 {
            offsets[b] = acc;
            acc += counts[b];
        }

        for &item in src {
            let bucket = ((item.0 >> shift) & 0xff) as usize;
            let pos = offsets[bucket];
            dst[pos] = item;
            offsets[bucket] = pos + 1;
        }

        src_is_pairs = !src_is_pairs;
    }

    if !src_is_pairs {
        pairs.copy_from_slice(&scratch);
    }
}

#[inline]
fn try_encode_fixed_key(col: &ColumnVector<'_>, row: usize, descending: bool) -> Option<u64> {
    let raw = match &col.data {
        ColumnData::FlatI64(v) => i64_to_sortable_u64(v[row]),
        ColumnData::FlatU64(v) => v[row],
        ColumnData::FlatI32(v) => u64::from(i32_to_sortable_u32(v[row])),
        ColumnData::FlatF64(v) => f64_to_sortable_u64(v[row]),
        ColumnData::FlatBool(v) => u64::from(v[row] != 0),
        ColumnData::Dictionary { keys, values } => {
            return try_encode_fixed_key(values, keys.get(row), descending);
        }
        _ => return None,
    };
    Some(if descending { !raw } else { raw })
}

fn supports_fixed_radix(col: &ColumnVector<'_>) -> bool {
    match &col.data {
        ColumnData::FlatI64(_)
        | ColumnData::FlatU64(_)
        | ColumnData::FlatI32(_)
        | ColumnData::FlatF64(_)
        | ColumnData::FlatBool(_) => true,
        ColumnData::Dictionary { values, .. } => supports_fixed_radix(values),
        _ => false,
    }
}

#[inline]
fn is_slice_sorted_by<T: Copy>(s: &[T], desc: bool, mut key: impl FnMut(T) -> u64) -> bool {
    if desc {
        s.windows(2).all(|w| key(w[0]) >= key(w[1]))
    } else {
        s.windows(2).all(|w| key(w[0]) <= key(w[1]))
    }
}

/// Checks in O(N) (zero allocations) whether a dense `batch` is already sorted by `keys`.
pub(crate) fn is_dense_sorted(batch: &VectorBatch<'_>, keys: &[SortKey], _mode: CmpMode) -> bool {
    let n = batch.len();
    if n <= 1 || keys.is_empty() {
        return true;
    }
    if keys.len() != 1 || !batch.columns[keys[0].col].is_fast_all_valid() {
        return false;
    }
    let desc = keys[0].descending;
    match &batch.columns[keys[0].col].data {
        ColumnData::FlatI64(v) => is_slice_sorted_by(&v[..n], desc, i64_to_sortable_u64),
        ColumnData::FlatU64(v) => is_slice_sorted_by(&v[..n], desc, |x| x),
        ColumnData::FlatI32(v) => {
            is_slice_sorted_by(&v[..n], desc, |x| u64::from(i32_to_sortable_u32(x)))
        }
        ColumnData::FlatF64(v) => is_slice_sorted_by(&v[..n], desc, f64_to_sortable_u64),
        _ => false,
    }
}

fn is_slice_sorted_parallel<T: Copy + Sync>(
    s: &[T],
    desc: bool,
    workers: usize,
    exec: &dyn Executor,
    key: impl Fn(T) -> u64 + Sync,
) -> bool {
    let n = s.len();
    let sorted = AtomicBool::new(true);
    exec.run_parallel(workers, &|wid, active| {
        let c_sz = n.div_ceil(active);
        let lo = wid * c_sz;
        if lo < n
            && sorted.load(AtomicOrdering::Relaxed)
            && !is_slice_sorted_by(&s[lo..(lo + c_sz + 1).min(n)], desc, &key)
        {
            sorted.store(false, AtomicOrdering::Relaxed);
        }
    });
    sorted.load(AtomicOrdering::Relaxed)
}

/// Parallel O(N / P) already-sorted check for large dense batches.
pub(crate) fn is_dense_sorted_parallel(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
) -> bool {
    let n = batch.len();
    if n < 65_536 || exec.parallelism() <= 1 || keys.len() != 1 {
        return is_dense_sorted(batch, keys, cmp_mode);
    }
    let col = &batch.columns[keys[0].col];
    if !col.is_fast_all_valid() {
        return false;
    }
    let workers = exec.parallelism().min(n / 16_384).max(1);
    match &col.data {
        ColumnData::FlatI64(v) => is_slice_sorted_parallel(
            &v[..n],
            keys[0].descending,
            workers,
            exec,
            i64_to_sortable_u64,
        ),
        ColumnData::FlatU64(v) => {
            is_slice_sorted_parallel(&v[..n], keys[0].descending, workers, exec, |x| x)
        }
        ColumnData::FlatI32(v) => {
            is_slice_sorted_parallel(&v[..n], keys[0].descending, workers, exec, |x| {
                u64::from(i32_to_sortable_u32(x))
            })
        }
        _ => is_dense_sorted(batch, keys, cmp_mode),
    }
}

/// Returns sorted physical row indices `0..batch.raw_len` (requires dense `batch.sel.is_none()`).
pub(crate) fn sort_dense_indices(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    cmp_mode: CmpMode,
) -> Result<Vec<u32>, EngineError> {
    let n = batch.len();
    check_sort_keys(keys, batch.columns.len())?;
    if n <= 1 || keys.is_empty() || is_dense_sorted(batch, keys, cmp_mode) {
        return Ok((0..n as u32).collect());
    }

    let primary = &keys[0];
    let primary_col = &batch.columns[primary.col];
    if supports_fixed_radix(primary_col) {
        let mut non_null: Vec<(u64, u32)> = Vec::with_capacity(n);
        let mut nulls: Vec<u32> = Vec::new();
        if primary_col.is_fast_all_valid()
            && !matches!(primary_col.data, ColumnData::Dictionary { .. })
        {
            let desc = primary.descending;
            macro_rules! encode_flat {
                ($vals:expr, $conv:expr) => {
                    for (i, &v) in $vals[..n].iter().enumerate() {
                        let k: u64 = ($conv)(v);
                        non_null.push((if desc { !k } else { k }, i as u32));
                    }
                };
            }
            match &primary_col.data {
                ColumnData::FlatI64(vals) => encode_flat!(vals, i64_to_sortable_u64),
                ColumnData::FlatU64(vals) => encode_flat!(vals, |x| x),
                ColumnData::FlatI32(vals) => {
                    encode_flat!(vals, |v| u64::from(i32_to_sortable_u32(v)))
                }
                ColumnData::FlatF64(vals) => encode_flat!(vals, f64_to_sortable_u64),
                ColumnData::FlatBool(vals) => encode_flat!(vals, |v: u8| u64::from(v != 0)),
                _ => unreachable!(),
            }
        } else {
            for r in 0..n {
                if col_row_is_null(primary_col, r) {
                    nulls.push(r as u32);
                } else if let Some(k) = try_encode_fixed_key(primary_col, r, primary.descending) {
                    non_null.push((k, r as u32));
                }
            }
        }

        radix_sort_pairs(&mut non_null);
        let rest_keys = &keys[1..];
        if !rest_keys.is_empty() {
            let mut i = 0;
            while i < non_null.len() {
                let k0 = non_null[i].0;
                let mut j = i + 1;
                while j < non_null.len() && non_null[j].0 == k0 {
                    j += 1;
                }
                if j - i > 1 {
                    non_null[i..j].sort_unstable_by(|a, b| {
                        cmp_multi_keys(batch, a.1 as usize, b.1 as usize, rest_keys, cmp_mode)
                    });
                }
                i = j;
            }
            if nulls.len() > 1 {
                nulls.sort_unstable_by(|&a, &b| {
                    cmp_multi_keys(batch, a as usize, b as usize, rest_keys, cmp_mode)
                });
            }
        }

        let mut out = Vec::with_capacity(n);
        if effective_nulls_first(primary, cmp_mode) {
            out.extend_from_slice(&nulls);
            out.extend(non_null.iter().map(|&(_, idx)| idx));
        } else {
            out.extend(non_null.iter().map(|&(_, idx)| idx));
            out.extend_from_slice(&nulls);
        }
        return Ok(out);
    }

    let mut indices: Vec<u32> = (0..n as u32).collect();
    indices
        .sort_unstable_by(|&a, &b| cmp_multi_keys(batch, a as usize, b as usize, keys, cmp_mode));
    Ok(indices)
}

#[inline]
pub(crate) fn cmp_col_rows_across(
    col_a: &ColumnVector<'_>,
    r_a: usize,
    col_b: &ColumnVector<'_>,
    r_b: usize,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    if let Some(ord) = cmp_nulls(
        col_row_is_null(col_a, r_a),
        col_row_is_null(col_b, r_b),
        key,
        mode,
    ) {
        return ord;
    }
    let base = cmp_col_non_null_across(col_a, r_a, col_b, r_b);
    if key.descending { base.reverse() } else { base }
}

/// Compares row `r_a` of `batch_a` against row `r_b` of `batch_b` across `keys` without encoding.
#[inline]
pub(crate) fn cmp_batch_rows(
    batch_a: &VectorBatch<'_>,
    r_a: usize,
    batch_b: &VectorBatch<'_>,
    r_b: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
) -> Ordering {
    for k in keys {
        let ord = cmp_col_rows_across(
            &batch_a.columns[k.col],
            r_a,
            &batch_b.columns[k.col],
            r_b,
            k,
            cmp_mode,
        );
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

#[inline]
pub(crate) fn cmp_multi_keys(
    batch: &VectorBatch<'_>,
    r_a: usize,
    r_b: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
) -> Ordering {
    for k in keys {
        let ord = cmp_col_rows(&batch.columns[k.col], r_a, r_b, k, cmp_mode);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn parallel_copy_flat<T: Copy + Default + Send + Sync>(
    batches: &[VectorBatch<'_>],
    offsets: &[usize],
    total_rows: usize,
    workers: usize,
    exec: &dyn Executor,
    extract: impl for<'a> Fn(&'a ColumnVector<'_>) -> &'a [T] + Sync,
    col_idx: usize,
) -> Vec<T> {
    let mut dst = vec![T::default(); total_rows];
    let view = DisjointBuf::from_slice(&mut dst);
    let next_b = AtomicUsize::new(0);
    exec.run_parallel(workers, &|_wid, _active| loop {
        let b_start = next_b.fetch_add(16, AtomicOrdering::Relaxed);
        if b_start >= batches.len() {
            break;
        }
        for bi in b_start..(b_start + 16).min(batches.len()) {
            let b = &batches[bi];
            if b.raw_len == 0 {
                continue;
            }
            let src = extract(&b.columns[col_idx]);
            // SAFETY: Batch offsets are strictly disjoint across all `bi`.
            unsafe { view.slice_mut(offsets[bi], b.raw_len) }.copy_from_slice(&src[..b.raw_len]);
        }
    });
    dst
}

#[inline]
fn is_flat_fixed_data(data: &ColumnData<'_>) -> bool {
    matches!(
        data,
        ColumnData::FlatI32(_)
            | ColumnData::FlatI64(_)
            | ColumnData::FlatU64(_)
            | ColumnData::FlatI128(_)
            | ColumnData::FlatF64(_)
            | ColumnData::FlatBool(_)
    )
}

/// Parallel concatenation of dense flat non-null fixed-width [`VectorBatch`]es into a single
/// [`OwnedBatch`], falling back to [`concat_to_owned_batch`] when selection vectors, nulls, or
/// variable-width columns are present.
pub(crate) fn concat_to_owned_batch_parallel(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
    exec: &dyn Executor,
) -> OwnedBatch {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let can_parallel = total_rows >= 65_536
        && exec.parallelism() > 1
        && batches.len() > 1
        && batches[0].columns.len() == schema.len()
        && batches.iter().all(|b| {
            b.sel.is_none()
                && b.columns.len() == schema.len()
                && b.columns.iter().zip(&batches[0].columns).all(|(c, f)| {
                    c.is_fast_all_valid()
                        && core::mem::discriminant(&c.data) == core::mem::discriminant(&f.data)
                        && is_flat_fixed_data(&c.data)
                })
        });
    if !can_parallel {
        return concat_to_owned_batch(batches, schema);
    }

    let mut cur = 0usize;
    let offsets: Vec<usize> = batches
        .iter()
        .map(|b| {
            let o = cur;
            cur += b.raw_len;
            o
        })
        .collect();
    let workers = exec.parallelism().min(batches.len()).max(1);
    let columns = schema
        .iter()
        .enumerate()
        .map(|(c_idx, ty)| {
            macro_rules! par_copy_arm {
                ($var:ident) => {
                    ColumnData::$var(parallel_copy_flat(
                        batches,
                        &offsets,
                        total_rows,
                        workers,
                        exec,
                        |c| match &c.data {
                            ColumnData::$var(s) => s,
                            _ => unreachable!(),
                        },
                        c_idx,
                    ))
                };
            }
            let data = match &batches[0].columns[c_idx].data {
                ColumnData::FlatI64(_) => par_copy_arm!(FlatI64),
                ColumnData::FlatU64(_) => par_copy_arm!(FlatU64),
                ColumnData::FlatF64(_) => par_copy_arm!(FlatF64),
                ColumnData::FlatI32(_) => par_copy_arm!(FlatI32),
                ColumnData::FlatI128(_) => par_copy_arm!(FlatI128),
                ColumnData::FlatBool(_) => par_copy_arm!(FlatBool),
                _ => unreachable!(),
            };
            ColumnVector::new(ty.clone(), data)
        })
        .collect();

    VectorBatch {
        columns,
        sel: None,
        raw_len: total_rows,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

/// Concatenates an arbitrary slice of [`VectorBatch`]es into a single dense [`OwnedBatch`].
pub(crate) fn concat_to_owned_batch(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
) -> OwnedBatch {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let flat_schema: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
    let mut out = VectorBatch::new_with_schema(&flat_schema, total_rows);
    if total_rows == 0 {
        return out;
    }

    for (c_idx, dst_col) in out.columns.iter_mut().enumerate() {
        let mut dst_valid: Option<ValidityBitmap> = None;
        let mut dst_absent: Option<Box<ValidityBitmap>> = None;
        let mut row_cursor = 0usize;
        let mut str_arena = Vec::new();
        for batch in batches {
            let blen = batch.len();
            if blen == 0 {
                continue;
            }
            append_col_rows(
                &batch.columns[c_idx],
                batch.sel.as_deref(),
                batch.raw_len,
                dst_col,
                &mut dst_valid,
                &mut dst_absent,
                row_cursor,
                &mut str_arena,
            );
            row_cursor += blen;
        }
        let _ = flush_col_arena(&mut dst_col.data, &mut str_arena, None);
        dst_col.set_validity_and_absent(dst_valid, dst_absent);
    }
    out.raw_len = total_rows;
    out
}

#[inline]
pub(crate) fn record_null_absent(
    src: &ColumnVector<'_>,
    phys: usize,
    dst_row: usize,
    total_len: usize,
    dst_valid: &mut Option<ValidityBitmap>,
    dst_absent: &mut Option<Box<ValidityBitmap>>,
) {
    let bm = dst_valid.get_or_insert_with(|| ValidityBitmap::all_valid(total_len));
    while bm.len() < total_len {
        bm.push(true);
    }
    bm.set_null(dst_row);
    if src.is_absent(phys) {
        let ab = dst_absent.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(total_len)));
        while ab.len() < total_len {
            ab.push(false);
        }
        ab.set_valid(dst_row);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_col_rows(
    src: &ColumnVector<'_>,
    sel: Option<&[u32]>,
    raw_len: usize,
    dst: &mut ColumnVector<'static>,
    dst_valid: &mut Option<ValidityBitmap>,
    dst_absent: &mut Option<Box<ValidityBitmap>>,
    row_offset: usize,
    str_arena: &mut Vec<u8>,
) {
    let target_len = row_offset + sel.map_or(raw_len, |s| s.len());
    if let Some(bm) = dst_valid.as_mut() {
        while bm.len() < target_len {
            bm.push(true);
        }
    }
    if let Some(ab) = dst_absent.as_mut() {
        while ab.len() < target_len {
            ab.push(false);
        }
    }

    if sel.is_none() && src.is_fast_all_valid() {
        macro_rules! extend_flat {
            ($($var:ident),+) => {
                match (&src.data, &mut dst.data) {
                    $((ColumnData::$var(s), ColumnData::$var(d)) => { d.extend_from_slice(&s[..raw_len]); return; })+
                    _ => {}
                }
            };
        }
        extend_flat!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool);
    }

    macro_rules! loop_rows {
        ($on_valid:expr, $on_null:expr) => {{
            let mut step = |local_idx: usize, phys: usize| {
                if col_row_is_null(src, phys) {
                    record_null_absent(
                        src,
                        phys,
                        row_offset + local_idx,
                        target_len,
                        dst_valid,
                        dst_absent,
                    );
                    ($on_null)();
                } else {
                    ($on_valid)(phys);
                }
            };
            match sel {
                None => (0..raw_len).for_each(|i| step(i, i)),
                Some(indices) => indices
                    .iter()
                    .enumerate()
                    .for_each(|(i, &r)| step(i, r as usize)),
            }
        }};
    }

    let dst_data = &mut dst.data;
    loop_rows!(
        |phys: usize| copy_non_null_row(src, phys, dst_data, str_arena),
        || push_default_slot(dst_data)
    );
}

#[inline]
pub(crate) fn push_default_slot(data: &mut ColumnData<'_>) {
    match data {
        ColumnData::FlatI32(v) => v.push(0),
        ColumnData::FlatI64(v) => v.push(0),
        ColumnData::FlatU64(v) => v.push(0),
        ColumnData::FlatI128(v) => v.push(0),
        ColumnData::FlatF64(v) => v.push(0.0),
        ColumnData::FlatBool(v) => v.push(0),
        ColumnData::StringView { views, .. } => views.push(StringView::EMPTY),
        ColumnData::Constant { len, .. } => *len += 1,
        ColumnData::Dictionary { keys, .. } => keys.push(0),
        ColumnData::Variant(vc) => {
            let idx = vc.values.len();
            vc.metadata.push_row_meta(idx, &VARIANT_EMPTY_METADATA);
            vc.values.push(VariantColumn::null_view());
        }
        ColumnData::Struct { fields, len } => {
            for (_, fc) in fields.iter_mut() {
                push_default_slot(&mut fc.data);
            }
            *len += 1;
        }
        ColumnData::List { offsets, .. } => {
            let last = offsets.last().copied().unwrap_or(0);
            if offsets.is_empty() {
                offsets.push(0);
            }
            offsets.push(last);
        }
    }
}

#[inline]
pub(crate) fn copy_non_null_row_checked(
    src: &ColumnVector<'_>,
    phys: usize,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
) -> Result<usize, EngineError> {
    macro_rules! push_flat {
        ($($var:ident),+) => {
            match (&src.data, dst) {
                $((ColumnData::$var(s), ColumnData::$var(d)) => { d.push(s[phys]); Ok(0) })+
                (
                    ColumnData::StringView { views: s, buffers: sb },
                    ColumnData::StringView { views: d, buffers: db },
                ) => {
                    let sv = s[phys];
                    if sv.is_inline() {
                        d.push(sv);
                        Ok(0)
                    } else {
                        let b = sv.as_bytes(sb.as_slice());
                        d.push(append_arena_view(b, str_arena, db, None)?);
                        Ok(b.len())
                    }
                }
                (ColumnData::Variant(s), ColumnData::Variant(d)) => {
                    let raw = s.raw_value(phys);
                    d.metadata.push_row_meta(d.values.len(), s.meta_for_row(phys));
                    d.values.push(append_arena_view(raw, str_arena, &mut d.buffers, None)?);
                    Ok(raw.len())
                }
                (ColumnData::Dictionary { keys, values }, dst_data) => {
                    copy_non_null_row_checked(values, keys.get(phys), dst_data, str_arena)
                }
                (ColumnData::Constant { value, .. }, dst_data) => {
                    let before = str_arena.len();
                    push_scalar_into_col_data(value, dst_data, str_arena);
                    Ok(str_arena.len().saturating_sub(before))
                }
                (_, dst_data) => {
                    let before = str_arena.len();
                    let scalar = src.slice_row_typed_scalar(phys);
                    push_scalar_into_col_data(&scalar, dst_data, str_arena);
                    Ok(str_arena.len().saturating_sub(before))
                }
            }
        };
    }
    push_flat!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool)
}

#[inline]
pub(crate) fn copy_non_null_row(
    src: &ColumnVector<'_>,
    phys: usize,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
) {
    let _ = copy_non_null_row_checked(src, phys, dst, str_arena);
}

#[inline]
pub(crate) fn push_scalar_into_col_data(
    val: &ScalarValue,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
) {
    let _ = push_scalar_into_col_data_budgeted(val, dst, str_arena, None);
}

#[inline]
fn push_scalar_into_col_data_budgeted(
    val: &ScalarValue,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(), EngineError> {
    match (val, dst) {
        (ScalarValue::Int32(x) | ScalarValue::Date32(x), ColumnData::FlatI32(d)) => d.push(*x),
        (ScalarValue::Decimal128 { value, .. }, ColumnData::FlatI32(d)) => d.push(*value as i32),
        (
            ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. },
            ColumnData::FlatI64(d),
        ) => d.push(*x),
        (ScalarValue::UInt64(x), ColumnData::FlatU64(d)) => d.push(*x),
        (ScalarValue::Decimal128 { value, .. }, ColumnData::FlatI64(d)) => d.push(*value as i64),
        (
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. },
            ColumnData::FlatI128(d),
        ) => d.push(*x),
        (ScalarValue::Float64(x), ColumnData::FlatF64(d)) => d.push(*x),
        (ScalarValue::Bool(x), ColumnData::FlatBool(d)) => d.push(u8::from(*x)),
        (ScalarValue::Utf8(s), ColumnData::StringView { views, buffers }) => {
            views.push(append_arena_view(s.as_bytes(), str_arena, buffers, budget)?);
        }
        (ScalarValue::Binary(b), ColumnData::StringView { views, buffers }) => {
            views.push(append_arena_view(b, str_arena, buffers, budget)?);
        }
        (ScalarValue::Variant(framed), ColumnData::Variant(d)) => {
            let (meta, raw) =
                decode_variant_framed(framed).unwrap_or((&VARIANT_EMPTY_METADATA[..], &[]));
            d.metadata.push_row_meta(d.values.len(), meta);
            d.values
                .push(append_arena_view(raw, str_arena, &mut d.buffers, budget)?);
        }
        (val, ColumnData::Variant(d)) => {
            let mut tmp = Vec::with_capacity(16);
            variant_enc::encode_scalar(&mut tmp, val);
            d.metadata
                .push_row_meta(d.values.len(), &VARIANT_EMPTY_METADATA);
            d.values
                .push(append_arena_view(&tmp, str_arena, &mut d.buffers, budget)?);
        }
        (ScalarValue::Struct(vals), ColumnData::Struct { fields, len }) => {
            let row = *len;
            for (fi, (_, fc)) in fields.iter_mut().enumerate() {
                let v = vals.get(fi).map_or(&ScalarValue::Null, |(_, sv)| sv);
                let mut child_arena = Vec::new();
                if v.is_null_or_absent() {
                    push_default_slot(&mut fc.data);
                    fc.set_null(row);
                } else {
                    push_scalar_into_col_data_budgeted(v, &mut fc.data, &mut child_arena, budget)?;
                    flush_col_arena(&mut fc.data, &mut child_arena, budget)?;
                }
            }
            *len += 1;
        }
        (ScalarValue::List(items), ColumnData::List { offsets, values }) => {
            if offsets.is_empty() {
                offsets.push(0);
            }
            let mut child_arena = Vec::new();
            for item in items {
                let idx = values.len();
                if item.is_null_or_absent() {
                    push_default_slot(&mut values.data);
                    values.set_null(idx);
                } else {
                    push_scalar_into_col_data_budgeted(
                        item,
                        &mut values.data,
                        &mut child_arena,
                        budget,
                    )?;
                }
            }
            flush_col_arena(&mut values.data, &mut child_arena, budget)?;
            offsets.push(values.len() as u32);
        }
        (_, dst_data) => push_default_slot(dst_data),
    }
    Ok(())
}

/// Splits a dense [`OwnedBatch`] into standard [`BATCH_SIZE`] chunks using fast contiguous slice
/// copies for flat non-null columns (avoiding row-by-row gathers and index allocations).
pub(crate) fn split_dense_owned_batch(batch: OwnedBatch) -> Vec<OwnedBatch> {
    let n = batch.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= BATCH_SIZE {
        return vec![batch];
    }

    let all_flat_non_null = batch.sel.is_none()
        && batch
            .columns
            .iter()
            .all(|c| c.is_fast_all_valid() && is_flat_fixed_data(&c.data));
    if all_flat_non_null {
        let num_chunks = n.div_ceil(BATCH_SIZE);
        let mut out_batches = Vec::with_capacity(num_chunks);
        for seq in 0..num_chunks {
            let (lo, hi) = (seq * BATCH_SIZE, ((seq + 1) * BATCH_SIZE).min(n));
            let cols = batch
                .columns
                .iter()
                .map(|col| {
                    macro_rules! slice_flat {
                        ($($var:ident),+) => {
                            match &col.data {
                                $(ColumnData::$var(v) => ColumnData::$var(v[lo..hi].to_vec()),)+
                                _ => unreachable!(),
                            }
                        };
                    }
                    ColumnVector::new(
                        col.logical_type.clone(),
                        slice_flat!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool),
                    )
                })
                .collect();
            out_batches.push(VectorBatch {
                columns: cols,
                sel: None,
                raw_len: hi - lo,
                batch_seq: seq as u64,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            });
        }
        return out_batches;
    }

    let indices: Vec<u32> = (0..n as u32).collect();
    gather_to_owned_batches(&batch, &indices)
}

/// Gathers `indices` from a dense `batch` into chunked [`OwnedBatch`]es of at most [`BATCH_SIZE`]
/// rows each.
pub(crate) fn gather_to_owned_batches(batch: &VectorBatch<'_>, indices: &[u32]) -> Vec<OwnedBatch> {
    gather_to_owned_batches_chunked(batch, indices, BATCH_SIZE)
}

/// Computes a spill run chunk row count sized so `fanin` concurrent merge cursors fit inside
/// `limit` bytes without starving or triggering spurious `OutOfMemory`.
#[inline]
pub(crate) fn spill_chunk_rows_for_budget(schema: &[LogicalType], limit: usize) -> usize {
    let row_w: usize = schema
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add)
        .max(8);
    (limit / row_w.saturating_mul(24).max(256)).clamp(1, BATCH_SIZE)
}

/// Appends rows indexed by `phys_rows` from `src` into `(dst_data, dst_valid, dst_absent, dst_arena)`
/// starting at logical row `start_len`, returning newly appended out-of-line arena bytes.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_indexed_col_rows(
    src: &ColumnVector<'_>,
    phys_rows: &[u32],
    start_len: usize,
    dst_data: &mut ColumnData<'static>,
    dst_valid: &mut Option<ValidityBitmap>,
    dst_absent: &mut Option<Box<ValidityBitmap>>,
    dst_arena: &mut Vec<u8>,
) -> Result<usize, EngineError> {
    let new_len = start_len + phys_rows.len();
    if src.is_fast_all_valid()
        && src.absent().is_none()
        && dst_valid.is_none()
        && dst_absent.is_none()
    {
        macro_rules! fast_gather {
            ($($var:ident),+) => {
                match (&src.data, &mut *dst_data) {
                    $((ColumnData::$var(s), ColumnData::$var(d)) => {
                        for &r in phys_rows { d.push(s[r as usize]); }
                        return Ok(0);
                    })+
                    _ => {}
                }
            };
        }
        fast_gather!(FlatI64, FlatU64, FlatF64, FlatI32, FlatI128, FlatBool);
    }
    if let Some(bm) = dst_valid.as_mut() {
        while bm.len() < new_len {
            bm.push(true);
        }
    }
    if let Some(ab) = dst_absent.as_mut() {
        while ab.len() < new_len {
            ab.push(false);
        }
    }
    let mut arena_added = 0usize;
    for (offset, &r) in phys_rows.iter().enumerate() {
        let phys = r as usize;
        if col_row_is_null(src, phys) {
            record_null_absent(
                src,
                phys,
                start_len + offset,
                new_len,
                dst_valid,
                dst_absent,
            );
            push_default_slot(dst_data);
        } else {
            arena_added = arena_added
                .saturating_add(copy_non_null_row_checked(src, phys, dst_data, dst_arena)?);
        }
    }
    Ok(arena_added)
}

pub(crate) fn gather_to_owned_batches_chunked(
    batch: &VectorBatch<'_>,
    indices: &[u32],
    chunk_rows: usize,
) -> Vec<OwnedBatch> {
    if indices.is_empty() {
        return Vec::new();
    }
    let chunk_rows = chunk_rows.clamp(1, BATCH_SIZE);
    let schema: Vec<LogicalType> = batch
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    indices
        .chunks(chunk_rows)
        .enumerate()
        .map(|(seq, chunk)| {
            let mut out = VectorBatch::new_with_schema(&schema, chunk.len());
            for (c_idx, col) in batch.columns.iter().enumerate() {
                let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
                let _ = append_indexed_col_rows(
                    col,
                    chunk,
                    0,
                    &mut out.columns[c_idx].data,
                    &mut bm,
                    &mut ab,
                    &mut arena,
                );
                let _ = flush_col_arena(&mut out.columns[c_idx].data, &mut arena, None);
                out.columns[c_idx].set_validity_and_absent(bm, ab);
            }
            out.raw_len = chunk.len();
            out.batch_seq = seq as u64;
            out
        })
        .collect()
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

/// Converts a slice of scalar rows into a dense [`OwnedBatch`], splitting per-column string/variant
/// arenas cleanly below `i32::MAX` offsets and optionally tracking newly allocated buffers against
/// `budget`.
pub(crate) fn scalars_rows_to_owned_batch_with_budget<R: AsRef<[ScalarValue]>>(
    rows: &[R],
    schema: &[LogicalType],
    batch_seq: u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<OwnedBatch, EngineError> {
    let n = rows.len();
    let mut batch = VectorBatch::new_with_schema(schema, n);
    batch.batch_seq = batch_seq;
    if n == 0 {
        return Ok(batch);
    }
    for (c_idx, col) in batch.columns.iter_mut().enumerate() {
        let (mut bm, mut ab, mut str_arena) = (None, None, Vec::new());
        for (r, row_ref) in rows.iter().enumerate() {
            let val = row_ref.as_ref().get(c_idx).unwrap_or(&ScalarValue::Null);
            if val.is_null_or_absent() {
                bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(r);
                if val.is_absent() {
                    ab.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(n)))
                        .set_valid(r);
                }
                push_default_slot(&mut col.data);
            } else {
                push_scalar_into_col_data_budgeted(val, &mut col.data, &mut str_arena, budget)?;
            }
        }
        flush_col_arena(&mut col.data, &mut str_arena, budget)?;
        col.set_validity_and_absent(bm, ab);
    }
    batch.raw_len = n;
    Ok(batch)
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

fn sort_and_emit_in_memory(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let combined = concat_to_owned_batch_parallel(batches, schema, exec);
    if combined.is_empty() {
        return Ok(());
    }
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let order = sort_dense_indices(&combined, keys, cmp_mode)?;
    for b in gather_to_owned_batches(&combined, &order) {
        sink.push_batch(b)?;
    }
    Ok(())
}

/// Stateful external-memory sort collector with embedded [`MemoryReservation`], 1-FD
/// multiplexed 256 KiB block-buffered sorted run spilling, and streaming multi-pass k-way merge
/// into [`BatchSink`].
pub struct SortCollector {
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
    pub fn new(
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
    pub fn push_batch(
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
    pub fn spill_in_memory_run(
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
    pub fn merge_and_finish_into_sink(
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
            let res =
                sort_and_emit_in_memory(&all_batches, &schema, &keys, cmp_mode, exec, cancel, sink);
            drop((all_batches, held_res, sort_guard));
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
fn spill_batches_multiplexed(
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
    let max_blk = (pool.limit() / 4).clamp(256, super::row_store::ROW_BLOCK_BYTES);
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
fn kway_merge_spill_runs_into_sink(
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
    sort_and_emit_in_memory(batches, &schema, keys, cmp_mode, exec, cancel, sink)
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

#[derive(Debug, Clone)]
struct TopKEntry {
    row: Vec<ScalarValue>,
    keys: Arc<[SortKey]>,
    cmp_mode: CmpMode,
}

impl AsRef<[ScalarValue]> for TopKEntry {
    #[inline]
    fn as_ref(&self) -> &[ScalarValue] {
        &self.row
    }
}

impl PartialEq for TopKEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for TopKEntry {}
impl PartialOrd for TopKEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TopKEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        for k in self.keys.iter() {
            let ord = cmp_scalars(&self.row[k.col], &other.row[k.col], k, self.cmp_mode);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }
}

#[inline]
fn topk_entry_bytes(row: &[ScalarValue]) -> usize {
    core::mem::size_of::<TopKEntry>().saturating_add(
        row.iter()
            .map(|val| {
                let extra = match val {
                    ScalarValue::Utf8(s) => s.len(),
                    ScalarValue::Binary(b) | ScalarValue::Variant(b) => b.len(),
                    _ => 0,
                };
                core::mem::size_of::<ScalarValue>().saturating_add(extra)
            })
            .fold(0usize, usize::saturating_add),
    )
}

/// Per-worker bounded binary-heap TopK collector (`ORDER BY ... LIMIT k`).
///
/// Rejects worse rows directly against the heap root without allocating, keeping memory strictly
/// `O(limit)` per worker rather than materializing all `N` input rows. Optionally embeds an RAII
/// [`MemoryReservation`] so worker reservations remain accounted across scan-to-merge handoff.
#[derive(Debug)]
pub struct TopKCollector {
    schema: Vec<LogicalType>,
    keys: Arc<[SortKey]>,
    limit: usize,
    cmp_mode: CmpMode,
    heap: BinaryHeap<TopKEntry>,
    heap_bytes: usize,
    reservation: Option<MemoryReservation>,
}

impl TopKCollector {
    /// Creates a new bounded TopK collector retaining at most `limit` best rows.
    pub fn new(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(schema, keys, limit, cmp_mode, None)
    }

    /// Creates a new bounded TopK collector with an embedded RAII [`MemoryReservation`].
    pub fn with_reservation(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
        reservation: MemoryReservation,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(schema, keys, limit, cmp_mode, Some(reservation))
    }

    fn new_with_opt_reservation(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
        reservation: Option<MemoryReservation>,
    ) -> Result<Self, EngineError> {
        check_sort_keys(&keys, schema.len())?;
        Ok(Self {
            schema: schema.iter().map(unwrap_dict_type).collect(),
            keys: Arc::from(keys),
            limit,
            cmp_mode,
            heap: BinaryHeap::with_capacity(limit.min(4096) + 1),
            heap_bytes: 0,
            reservation,
        })
    }

    #[inline]
    fn push_entry(&mut self, entry: TopKEntry, already_better: bool) -> Result<(), EngineError> {
        let entry_bytes = topk_entry_bytes(&entry.row);
        if self.heap.len() < self.limit {
            let next_bytes = self.heap_bytes.saturating_add(entry_bytes);
            if let Some(res) = self.reservation.as_mut() {
                res.set_usage(next_bytes)?;
            }
            self.heap.push(entry);
            self.heap_bytes = next_bytes;
        } else if let Some(mut top) = self.heap.peek_mut()
            && (already_better || entry < *top)
        {
            let next_bytes = self
                .heap_bytes
                .saturating_sub(topk_entry_bytes(&top.row))
                .saturating_add(entry_bytes);
            if let Some(res) = self.reservation.as_mut()
                && next_bytes > self.heap_bytes
            {
                res.set_usage(next_bytes)?;
            }
            *top = entry;
            self.heap_bytes = next_bytes;
        }
        Ok(())
    }

    /// Consumes a batch into this worker's bounded TopK heap, enforcing any embedded
    /// [`MemoryReservation`].
    pub fn push_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        if self.limit == 0 || batch.is_empty() {
            return Ok(());
        }
        check_sort_keys(&self.keys, batch.columns.len())?;

        for i in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
            if self.heap.len() >= self.limit
                && let Some(worst) = self.heap.peek()
            {
                let ord = self
                    .keys
                    .iter()
                    .find_map(|k| {
                        let o = cmp_col_row_vs_scalar(
                            &batch.columns[k.col],
                            phys,
                            &worst.row[k.col],
                            k,
                            self.cmp_mode,
                        );
                        (o != Ordering::Equal).then_some(o)
                    })
                    .unwrap_or(Ordering::Equal);
                if ord != Ordering::Less {
                    continue;
                }
            }

            let row = batch
                .columns
                .iter()
                .map(|c| c.slice_row_typed_scalar(phys))
                .collect();
            self.push_entry(
                TopKEntry {
                    row,
                    keys: Arc::clone(&self.keys),
                    cmp_mode: self.cmp_mode,
                },
                true,
            )?;
        }

        if let Some(res) = self.reservation.as_mut() {
            res.set_usage(self.heap_bytes)?;
        }
        Ok(())
    }

    /// Merges another worker's [`TopKCollector`] into `self`, preserving the top `limit` rows.
    pub fn merge(&mut self, other: Self) {
        let _ = self.merge_checked(other);
    }

    /// Merges another worker's [`TopKCollector`] into `self`, enforcing any embedded
    /// [`MemoryReservation`].
    pub(crate) fn merge_checked(&mut self, other: Self) -> Result<(), EngineError> {
        if self.limit == 0 {
            return Ok(());
        }
        for entry in other.heap {
            self.push_entry(entry, false)?;
        }
        if let Some(res) = self.reservation.as_mut() {
            res.set_usage(self.heap_bytes)?;
        }
        Ok(())
    }

    /// Emits the final sorted `<= limit` rows as [`OwnedBatch`]es, tracking newly allocated
    /// string backing buffers against `budget` when provided.
    pub(crate) fn finish_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let sorted = self.heap.into_sorted_vec();
        if sorted.is_empty() {
            return Ok(Vec::new());
        }
        let mut out_batches = Vec::with_capacity(sorted.len().div_ceil(BATCH_SIZE));
        for (seq, chunk) in sorted.chunks(BATCH_SIZE).enumerate() {
            out_batches.push(scalars_rows_to_owned_batch_with_budget(
                chunk,
                &self.schema,
                seq as u64,
                budget,
            )?);
        }
        Ok(out_batches)
    }

    /// Emits the final sorted `<= limit` rows as [`OwnedBatch`]es.
    #[must_use]
    pub fn finish(self) -> Vec<OwnedBatch> {
        self.finish_with_budget(None)
            .expect("untracked TopK finish cannot fail")
    }
}

/// Computes the sorted top `limit` rows across `batches` using a bounded `O(limit)` heap.
pub fn topk_batches(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    limit: usize,
    cmp_mode: CmpMode,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(Vec::new());
    };
    let schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let mut collector = TopKCollector::new(schema, keys.to_vec(), limit, cmp_mode)?;
    for b in batches {
        collector.push_batch(b)?;
    }
    Ok(collector.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel};
    use crate::model::columnar::VariantMetadataBuilder;

    #[test]
    fn bit_skipping_radix_sort_and_topk_nulls_and_ties() {
        let mut batch =
            VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Int64], 200);
        let mut bm = ValidityBitmap::all_valid(200);
        // Populate 200 rows with ties, negative values, and nulls.
        for i in 0..200i64 {
            let k0 = if i % 25 == 0 {
                bm.set_null(i as usize);
                0
            } else {
                ((i * 37) % 19) - 9
            };
            if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
                v.push(k0);
            }
            if let ColumnData::FlatI64(v) = &mut batch.columns[1].data {
                v.push(i);
            }
        }
        batch.columns[0].set_arrow_validity(Some(bm));
        batch.raw_len = 200;

        let keys = [
            SortKey {
                col: 0,
                descending: true,
                nulls_first: false,
            },
            SortKey::asc(1),
        ];

        let sorted = sort_batches(
            &[batch.clone()],
            &keys,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let top15 = topk_batches(&[batch], &keys, 15, CmpMode::Sql3vl).unwrap();

        let mut all_rows = Vec::new();
        for b in &sorted {
            for r in 0..b.len() {
                all_rows.push((
                    b.columns[0].slice_row_scalar(r),
                    b.columns[1].slice_row_scalar(r),
                ));
            }
        }
        assert_eq!(all_rows.len(), 200);
        // Last 8 rows must be NULL (nulls_first == false) ordered ascending by col 1.
        for r in &all_rows[192..] {
            assert_eq!(r.0, ScalarValue::Null);
        }
        // First 15 rows of full sort must match topk(15) exactly!
        let mut top_rows = Vec::new();
        for b in &top15 {
            for r in 0..b.len() {
                top_rows.push((
                    b.columns[0].slice_row_scalar(r),
                    b.columns[1].slice_row_scalar(r),
                ));
            }
        }
        assert_eq!(top_rows, all_rows[..15]);
    }

    #[test]
    fn cmp_scalars_cross_type_numerics_are_exact() {
        let asc = SortKey::asc(0);
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int64(2),
                &ScalarValue::Float64(1.5),
                &asc,
                CmpMode::JqTotalOrder
            ),
            Ordering::Greater
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int64(1),
                &ScalarValue::Float64(1.5),
                &asc,
                CmpMode::JqTotalOrder
            ),
            Ordering::Less
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int64(-1),
                &ScalarValue::Float64(-1.5),
                &asc,
                CmpMode::JqTotalOrder
            ),
            Ordering::Greater
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int64(-2),
                &ScalarValue::Float64(-1.5),
                &asc,
                CmpMode::JqTotalOrder
            ),
            Ordering::Less
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int64((1i64 << 54) + 1),
                &ScalarValue::Float64((1i64 << 54) as f64),
                &asc,
                CmpMode::JqTotalOrder
            ),
            Ordering::Greater
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int32(42),
                &ScalarValue::Int64(42),
                &asc,
                CmpMode::Sql3vl
            ),
            Ordering::Equal
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int128(i128::MAX),
                &ScalarValue::Float64(170_141_183_460_469_231_731_687_303_715_884_105_728.0),
                &asc,
                CmpMode::Sql3vl
            ),
            Ordering::Less
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int64(0),
                &ScalarValue::Float64(f64::NAN),
                &asc,
                CmpMode::Sql3vl
            ),
            Ordering::Greater
        );
    }

    #[test]
    fn external_kway_sort_spill_with_variant_keys_matches_in_memory() {
        use crate::engine::{BatchSliceSource, EngineConfig, PipelineGraph, Sink};
        use crate::host::{MemSpillIo, NoopClock, SpillIo};

        let n_batches = if cfg!(miri) { 4usize } else { 10usize };
        let per_batch = if cfg!(miri) { 32usize } else { 200usize };

        let mut mb = VariantMetadataBuilder::with_seed(5);
        let k_n = mb.intern(b"n");
        let (meta, rm) = mb.finish();

        let mut batches = Vec::with_capacity(n_batches);
        for bi in 0..n_batches {
            let mut arena = Vec::new();
            let mut v_views = Vec::with_capacity(per_batch);
            let mut ids = Vec::with_capacity(per_batch);
            let mut bm = ValidityBitmap::all_valid(per_batch);
            let mut any_null = false;

            for i in 0..per_batch {
                let g = (bi * per_batch + i) as i64;
                ids.push(g);
                if g % 19 == 0 {
                    bm.set_null(i);
                    any_null = true;
                    v_views.push(VariantColumn::null_view());
                } else {
                    let mut raw = Vec::new();
                    match g % 4 {
                        0 => variant_enc::encode_i64(&mut raw, ((g * 37) % 101) - 50),
                        1 => variant_enc::encode_f64(&mut raw, (((g * 13) % 97) as f64) * 0.5),
                        2 => variant_enc::encode_str(
                            &mut raw,
                            alloc::format!("var_sort_str_{:04}", (g * 29) % 100).as_bytes(),
                        ),
                        _ => {
                            let mut inner = Vec::new();
                            variant_enc::encode_i64(&mut inner, (g * 7) % 41);
                            variant_enc::encode_object(&mut raw, &[(rm[k_n as usize], &inner)]);
                        }
                    }
                    if let Some(inl) = StringView::try_new_inline(&raw) {
                        v_views.push(inl);
                    } else {
                        let off = arena.len() as u32;
                        arena.extend_from_slice(&raw);
                        v_views.push(StringView::new_outline(&raw, 0, off));
                    }
                }
            }

            let var_bufs = if arena.is_empty() {
                crate::model::columnar::BufferBackingList::Empty
            } else {
                crate::model::columnar::BufferBackingList::One(
                    crate::model::columnar::BufferBacking::from_vec(arena),
                )
            };
            let mut var_col = ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    meta.clone(),
                    v_views,
                    var_bufs,
                ))),
            );
            var_col.set_arrow_validity(any_null.then_some(bm));

            batches.push(VectorBatch {
                columns: vec![
                    var_col,
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                ],
                sel: None,
                raw_len: per_batch,
                batch_seq: bi as u64,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            });
        }

        let keys = vec![
            SortKey {
                col: 0,
                descending: true,
                nulls_first: false,
            },
            SortKey::asc(1),
        ];

        // Unspilled reference sort.
        let src_ref = BatchSliceSource::from_batches(&batches);
        let (ref_out, _) = PipelineGraph::new()
            .with_sink(Sink::Sort(keys.clone()))
            .execute(&src_ref, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();

        // Tight-budget external k-way spill sort.
        let spill = Arc::new(MemSpillIo::new(32 << 20));
        let tight_limit = if cfg!(miri) { 2 * 1024 } else { 12 * 1024 };
        let pool = Arc::new(BudgetPool::new(tight_limit, Some(Arc::clone(&spill) as _)));
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&pool)),
            ..EngineConfig::default()
        };
        let src_spill = BatchSliceSource::from_batches(&batches);
        let (spill_out, prof) = PipelineGraph::with_config(cfg)
            .with_sink(Sink::Sort(keys))
            .execute(&src_spill, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();

        assert!(
            prof.ops.last().unwrap().spilled_bytes > 0,
            "expected tight budget sort to spill sorted runs"
        );
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(pool.used(), 0);

        let collect = |bs: &[OwnedBatch]| -> Vec<(ScalarValue, ScalarValue)> {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    rows.push((
                        b.columns[0].slice_row_typed_scalar(r),
                        b.columns[1].slice_row_scalar(r),
                    ));
                }
            }
            rows
        };
        let ref_rows = collect(&ref_out);
        let spill_rows = collect(&spill_out);
        assert_eq!(ref_rows.len(), n_batches * per_batch);
        assert_eq!(ref_rows, spill_rows);
    }

    #[test]
    fn decimal_date32_timestamp64_external_sort_and_topk_preserve_values_and_order() {
        use crate::engine::{BatchSliceSource, EngineConfig, PipelineGraph, Sink};
        use crate::host::{MemSpillIo, NoopClock, SpillIo};
        use crate::model::columnar::TimeUnit;

        // Exercise Decimal(p <= 9) in FlatI32, Decimal(p <= 18) in FlatI64, Date32, and Timestamp64.
        let schema = [
            LogicalType::Decimal {
                precision: 9,
                scale: 2,
            },
            LogicalType::Decimal {
                precision: 18,
                scale: 4,
            },
            LogicalType::Date32,
            LogicalType::Timestamp64 {
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            },
        ];

        let mut batches = Vec::new();
        let n_batches = if cfg!(miri) { 3usize } else { 8usize };
        let per_batch = if cfg!(miri) { 16usize } else { 128usize };
        for bi in 0..n_batches {
            let mut d9 = Vec::with_capacity(per_batch);
            let mut d18 = Vec::with_capacity(per_batch);
            let mut dt = Vec::with_capacity(per_batch);
            let mut ts = Vec::with_capacity(per_batch);
            for i in 0..per_batch {
                let g = (bi * per_batch + i) as i64;
                let key = ((g * 73 + 17) % 1000) - 500;
                d9.push((key * 100) as i32);
                d18.push(key * 10_000 + g);
                dt.push(19_000 + (key as i32));
                ts.push(1_700_000_000_000_000i64 + key * 1_000 + g);
            }
            batches.push(VectorBatch {
                columns: vec![
                    ColumnVector::new(schema[0].clone(), ColumnData::FlatI32(d9)),
                    ColumnVector::new(schema[1].clone(), ColumnData::FlatI64(d18)),
                    ColumnVector::new(schema[2].clone(), ColumnData::FlatI32(dt)),
                    ColumnVector::new(schema[3].clone(), ColumnData::FlatI64(ts)),
                ],
                sel: None,
                raw_len: per_batch,
                batch_seq: bi as u64,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            });
        }

        let keys = vec![SortKey::asc(0), SortKey::desc(1)];

        // External Sort under tight budget forces spill + k-way merge through scalars_rows_to_owned_batch.
        let spill = Arc::new(MemSpillIo::new(16 << 20));
        let budget_bytes = if cfg!(miri) { 512 } else { 4 * 1024 };
        let tight = Arc::new(BudgetPool::new(budget_bytes, Some(Arc::clone(&spill) as _)));
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&tight)),
            ..EngineConfig::default()
        };
        let src_sort = BatchSliceSource::from_batches(&batches);
        let (sorted_out, prof) = PipelineGraph::with_config(cfg)
            .with_sink(Sink::Sort(keys.clone()))
            .execute(&src_sort, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert!(prof.ops.last().unwrap().spilled_bytes > 0);
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(tight.used(), 0);

        // TopK over the same batches exercises `cmp_col_row_vs_scalar` + `TopKCollector::finish_with_budget`.
        let k_limit = 15usize;
        let topk_out = topk_batches(&batches, &keys, k_limit, CmpMode::Sql3vl).unwrap();

        let extract = |bs: &[OwnedBatch]| -> Vec<(i128, i128, i32, i64)> {
            let mut out = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    let ScalarValue::Decimal128 { value: v9, .. } =
                        b.columns[0].slice_row_typed_scalar(r)
                    else {
                        panic!("expected Decimal128 for p=9");
                    };
                    let ScalarValue::Decimal128 { value: v18, .. } =
                        b.columns[1].slice_row_typed_scalar(r)
                    else {
                        panic!("expected Decimal128 for p=18");
                    };
                    let ScalarValue::Date32(d) = b.columns[2].slice_row_typed_scalar(r) else {
                        panic!("expected Date32");
                    };
                    let ScalarValue::Timestamp64 { ticks, .. } =
                        b.columns[3].slice_row_typed_scalar(r)
                    else {
                        panic!("expected Timestamp64");
                    };
                    out.push((v9, v18, d, ticks));
                }
            }
            out
        };

        let sorted_rows = extract(&sorted_out);
        let topk_rows = extract(&topk_out);
        assert_eq!(sorted_rows.len(), n_batches * per_batch);
        assert_eq!(topk_rows.len(), k_limit);
        // Decimals must not be zeroed and TopK must match the first K sorted rows identically.
        assert!(sorted_rows.iter().any(|r| r.0 != 0 && r.1 != 0));
        assert_eq!(&sorted_rows[..k_limit], &topk_rows[..]);
        for w in sorted_rows.windows(2) {
            assert!(w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1 >= w[1].1));
        }

        // Verify cross-scale Decimal and distinct Date32 < Timestamp64 ordering in cmp_scalars.
        let asc = SortKey::asc(0);
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Decimal128 {
                    value: 150,
                    precision: 9,
                    scale: 2,
                },
                &ScalarValue::Decimal128 {
                    value: 15_000,
                    precision: 18,
                    scale: 4,
                },
                &asc,
                CmpMode::JqTotalOrder,
            ),
            Ordering::Equal
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Int64(2),
                &ScalarValue::Decimal128 {
                    value: 150,
                    precision: 9,
                    scale: 2,
                },
                &asc,
                CmpMode::JqTotalOrder,
            ),
            Ordering::Greater
        );
        assert_eq!(
            cmp_scalars(
                &ScalarValue::Date32(100),
                &ScalarValue::Timestamp64 {
                    ticks: 0,
                    tz_id: 0,
                    unit: TimeUnit::Nanosecond,
                },
                &asc,
                CmpMode::JqTotalOrder,
            ),
            Ordering::Less
        );
    }

    #[test]
    fn sort_fallback_multiplexes_runs_into_single_spill_file() {
        use crate::host::{IoError, MemSpillIo, SpillIo};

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

        let spill = Arc::new(CountingSpillIo {
            inner: MemSpillIo::new(32 << 20),
            created: AtomicUsize::new(0),
        });
        let schema = vec![LogicalType::Int64];
        let mut batches = Vec::new();
        for bi in 0..8u64 {
            let vals: Vec<i64> = (0..128i64)
                .map(|i| 10_000 - (bi as i64 * 128 + i))
                .collect();
            batches.push(VectorBatch {
                columns: vec![ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vals),
                )],
                sel: None,
                raw_len: 128,
                batch_seq: bi,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            });
        }
        let runs = spill_batches_multiplexed(
            batches,
            &schema,
            &[SortKey::asc(0)],
            CmpMode::Sql3vl,
            2 * 1024,
            128,
            &(Arc::clone(&spill) as Arc<dyn SpillIo>),
            None,
            &NeverCancel,
        )
        .unwrap();
        assert!(runs.len() >= 2, "expected multiple runs");
        assert_eq!(
            spill.created.load(AtomicOrdering::Relaxed),
            1,
            "all runs in one flush must share 1 SpillFile"
        );
        let pool = BudgetPool::new(64 * 1024, Some(Arc::clone(&spill) as _));
        let mut out_sink = CollectBatchSink::new();
        kway_merge_spill_runs_into_sink(
            runs,
            &schema,
            &Arc::from(vec![SortKey::asc(0)]),
            CmpMode::Sql3vl,
            &pool,
            None,
            &NeverCancel,
            &mut out_sink,
        )
        .unwrap();
        assert_eq!(out_sink.rows(), 8 * 128);
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(pool.used(), 0);
    }
}
