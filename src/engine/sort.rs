//! Bit-skipping compact radix sort and bounded-heap TopK execution.
//!
//! Fixed-width primary sort keys (`Int64`, `Int32`, `Date32`, `Timestamp64`, `Float64`, `Bool`)
//! are mapped to order-preserving `u64` keys and sorted via 8-bit LSD radix passes that skip any
//! byte position whose bits are invariant across the slice (`varying = fold(|k| k ^ first)`),
//! falling back to unstable comparison sort below 64 rows and tie-breaking multi-key runs.

use alloc::collections::BinaryHeap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::parallel::DisjointBuf;
use crate::host::{CancelToken, Executor};
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{f64_to_sortable_u64, i32_to_sortable_u32, i64_to_sortable_u64};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch,
    ScalarValue, StringView, TrackedBuf, ValidityBitmap, VectorBatch,
};

use super::EngineError;
use super::budget::{BudgetChunker, BudgetPool};

/// Threshold below which insertion/comparison sort beats radix histogram setup.
const RADIX_THRESHOLD: usize = 64;

/// Exact `no_std` comparison between an `i128` and an `f64` under canonical float ordering
/// (`NaN < -inf < finite < +inf`, `-0.0 == +0.0`).
#[inline]
pub(crate) fn cmp_i128_f64(i: i128, f: f64) -> Ordering {
    if f.is_nan() {
        return Ordering::Greater;
    }
    if f == 0.0 {
        return i.cmp(&0);
    }
    let bits = f.to_bits();
    let neg = (bits >> 63) != 0;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    if exp == 0x7FF {
        return if neg {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    if neg && i >= 0 {
        return Ordering::Greater;
    }
    if !neg && i <= 0 {
        return Ordering::Less;
    }

    let abs_i = i.unsigned_abs();
    let unb_exp = if exp == 0 { -1022 } else { exp - 1023 };
    let mag_ord = if unb_exp < 0 {
        Ordering::Greater
    } else if unb_exp >= 128 {
        Ordering::Less
    } else {
        let mant = (1u128 << 52) | u128::from(bits & 0x000F_FFFF_FFFF_FFFF);
        if unb_exp >= 52 {
            let f_int = mant << (unb_exp - 52);
            abs_i.cmp(&f_int)
        } else {
            let shift = 52 - unb_exp;
            let f_int = mant >> shift;
            let has_frac = (mant & ((1u128 << shift) - 1)) != 0;
            match abs_i.cmp(&f_int) {
                Ordering::Equal => {
                    if has_frac {
                        Ordering::Less
                    } else {
                        Ordering::Equal
                    }
                }
                other => other,
            }
        }
    };
    if neg { mag_ord.reverse() } else { mag_ord }
}

#[inline]
fn scalar_as_i128(s: &ScalarValue) -> Option<i128> {
    match *s {
        ScalarValue::Int32(v) => Some(i128::from(v)),
        ScalarValue::Int64(v) => Some(i128::from(v)),
        ScalarValue::Int128(v) => Some(v),
        _ => None,
    }
}

/// Compares two [`ScalarValue`]s under a [`SortKey`] and [`CmpMode`].
#[inline]
pub(crate) fn cmp_scalars(
    a: &ScalarValue,
    b: &ScalarValue,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    match (a.is_null_or_absent(), b.is_null_or_absent()) {
        (true, true) => return Ordering::Equal,
        (true, false) => {
            return if mode == CmpMode::JqTotalOrder || key.nulls_first {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        (false, true) => {
            return if mode == CmpMode::JqTotalOrder || key.nulls_first {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        (false, false) => {}
    }

    let base = match (a, b) {
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => x.cmp(y),
        (ScalarValue::Int32(x), ScalarValue::Int32(y)) => x.cmp(y),
        (ScalarValue::Int64(x), ScalarValue::Int64(y)) => x.cmp(y),
        (ScalarValue::Int128(x), ScalarValue::Int128(y)) => x.cmp(y),
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            f64_to_sortable_u64(*x).cmp(&f64_to_sortable_u64(*y))
        }
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => x.as_bytes().cmp(y.as_bytes()),
        (ScalarValue::Binary(x), ScalarValue::Binary(y)) => x.as_slice().cmp(y.as_slice()),
        (ScalarValue::Float64(f), other) => match scalar_as_i128(other) {
            Some(i) => cmp_i128_f64(i, *f).reverse(),
            None => scalar_type_rank(a).cmp(&scalar_type_rank(b)),
        },
        (other, ScalarValue::Float64(f)) => match scalar_as_i128(other) {
            Some(i) => cmp_i128_f64(i, *f),
            None => scalar_type_rank(a).cmp(&scalar_type_rank(b)),
        },
        _ => match (scalar_as_i128(a), scalar_as_i128(b)) {
            (Some(x), Some(y)) => x.cmp(&y),
            _ => scalar_type_rank(a).cmp(&scalar_type_rank(b)),
        },
    };

    if key.descending { base.reverse() } else { base }
}

#[inline]
const fn scalar_type_rank(s: &ScalarValue) -> u8 {
    match s {
        ScalarValue::Null | ScalarValue::Absent => 0,
        ScalarValue::Bool(_) => 1,
        ScalarValue::Int32(_)
        | ScalarValue::Int64(_)
        | ScalarValue::Int128(_)
        | ScalarValue::Decimal128 { .. }
        | ScalarValue::Float64(_) => 2,
        ScalarValue::Utf8(_) => 3,
        ScalarValue::Binary(_) => 4,
        ScalarValue::Date32(_) | ScalarValue::Timestamp64 { .. } => 5,
        ScalarValue::Variant(_) => 6,
    }
}

/// Compares two physical rows `(r_a, r_b)` in `batch` on a single `SortKey`.
#[inline]
pub(crate) fn cmp_col_rows(
    col: &ColumnVector,
    bufs: &[BufferBacking<'_>],
    r_a: usize,
    r_b: usize,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    let a_null = col_row_is_null(col, r_a);
    let b_null = col_row_is_null(col, r_b);
    match (a_null, b_null) {
        (true, true) => return Ordering::Equal,
        (true, false) => {
            return if mode == CmpMode::JqTotalOrder || key.nulls_first {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        (false, true) => {
            return if mode == CmpMode::JqTotalOrder || key.nulls_first {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        (false, false) => {}
    }

    let base = cmp_col_non_null(col, bufs, r_a, r_b);
    if key.descending { base.reverse() } else { base }
}

#[inline]
pub(crate) fn col_row_is_null(col: &ColumnVector, row: usize) -> bool {
    if !col.is_valid(row) {
        return true;
    }
    match &col.data {
        ColumnData::Constant { value, .. } => value.is_null_or_absent(),
        ColumnData::Dictionary { keys, values } => col_row_is_null(values, keys[row] as usize),
        _ => false,
    }
}

#[inline]
fn cmp_col_non_null(
    col: &ColumnVector,
    bufs: &[BufferBacking<'_>],
    r_a: usize,
    r_b: usize,
) -> Ordering {
    match &col.data {
        ColumnData::FlatI32(v) => v[r_a].cmp(&v[r_b]),
        ColumnData::FlatI64(v) => v[r_a].cmp(&v[r_b]),
        ColumnData::FlatI128(v) => v[r_a].cmp(&v[r_b]),
        ColumnData::FlatF64(v) => f64_to_sortable_u64(v[r_a]).cmp(&f64_to_sortable_u64(v[r_b])),
        ColumnData::FlatBool(v) => (v[r_a] != 0).cmp(&(v[r_b] != 0)),
        ColumnData::StringView(v) => v[r_a].cmp_with_buffers(&v[r_b], bufs, bufs),
        ColumnData::Dictionary { keys, values } => {
            cmp_col_non_null(values, bufs, keys[r_a] as usize, keys[r_b] as usize)
        }
        ColumnData::Constant { .. } => Ordering::Equal,
        ColumnData::Variant(p) => {
            let la = p.slice_row_scalar(r_a, bufs);
            let rb = p.slice_row_scalar(r_b, bufs);
            cmp_scalars(&la, &rb, &SortKey::asc(0), CmpMode::JqTotalOrder)
        }
    }
}

/// Compares a batch row against a materialized [`ScalarValue`] without allocating.
#[inline]
fn cmp_col_row_vs_scalar(
    col: &ColumnVector,
    bufs: &[BufferBacking<'_>],
    row: usize,
    rhs: &ScalarValue,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    let a_null = col_row_is_null(col, row);
    let b_null = rhs.is_null();
    match (a_null, b_null) {
        (true, true) => return Ordering::Equal,
        (true, false) => {
            return if mode == CmpMode::JqTotalOrder || key.nulls_first {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        (false, true) => {
            return if mode == CmpMode::JqTotalOrder || key.nulls_first {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        (false, false) => {}
    }

    let base = match (&col.data, rhs) {
        (ColumnData::FlatI32(v), ScalarValue::Int32(y)) => v[row].cmp(y),
        (ColumnData::FlatI64(v), ScalarValue::Int64(y)) => v[row].cmp(y),
        (ColumnData::FlatI128(v), ScalarValue::Int128(y)) => v[row].cmp(y),
        (ColumnData::FlatF64(v), ScalarValue::Float64(y)) => {
            f64_to_sortable_u64(v[row]).cmp(&f64_to_sortable_u64(*y))
        }
        (ColumnData::FlatBool(v), ScalarValue::Bool(y)) => (v[row] != 0).cmp(y),
        (ColumnData::StringView(v), ScalarValue::Utf8(y)) => {
            v[row].as_bytes(bufs).cmp(y.as_bytes())
        }
        (ColumnData::StringView(v), ScalarValue::Binary(y)) => {
            v[row].as_bytes(bufs).cmp(y.as_slice())
        }
        (ColumnData::Dictionary { keys, values }, _) => {
            return cmp_col_row_vs_scalar(values, bufs, keys[row] as usize, rhs, key, mode);
        }
        (ColumnData::Constant { value, .. }, _) => return cmp_scalars(value, rhs, key, mode),
        _ => {
            let lhs = col.slice_row_scalar(row, bufs);
            return cmp_scalars(&lhs, rhs, key, mode);
        }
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
fn try_encode_fixed_key(col: &ColumnVector, row: usize, descending: bool) -> Option<u64> {
    let raw = match &col.data {
        ColumnData::FlatI64(v) => i64_to_sortable_u64(v[row]),
        ColumnData::FlatI32(v) => u64::from(i32_to_sortable_u32(v[row])),
        ColumnData::FlatF64(v) => f64_to_sortable_u64(v[row]),
        ColumnData::FlatBool(v) => u64::from(v[row] != 0),
        ColumnData::Dictionary { keys, values } => {
            return try_encode_fixed_key(values, keys[row] as usize, descending);
        }
        _ => return None,
    };
    Some(if descending { !raw } else { raw })
}

fn supports_fixed_radix(col: &ColumnVector) -> bool {
    match &col.data {
        ColumnData::FlatI64(_)
        | ColumnData::FlatI32(_)
        | ColumnData::FlatF64(_)
        | ColumnData::FlatBool(_) => true,
        ColumnData::Dictionary { values, .. } => supports_fixed_radix(values),
        _ => false,
    }
}

/// Checks in O(N) (zero allocations) whether a dense `batch` is already sorted by `keys`.
pub(crate) fn is_dense_sorted(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    _cmp_mode: CmpMode,
) -> bool {
    let n = batch.len();
    if n <= 1 || keys.is_empty() {
        return true;
    }
    if keys.len() != 1 {
        return false;
    }
    let primary = &keys[0];
    let col = &batch.columns[primary.col];
    if !col.is_fast_all_valid() {
        return false;
    }
    let desc = primary.descending;
    match &col.data {
        ColumnData::FlatI64(vals) => {
            let s = &vals[..n];
            if desc {
                s.windows(2).all(|w| w[0] >= w[1])
            } else {
                s.windows(2).all(|w| w[0] <= w[1])
            }
        }
        ColumnData::FlatI32(vals) => {
            let s = &vals[..n];
            if desc {
                s.windows(2).all(|w| w[0] >= w[1])
            } else {
                s.windows(2).all(|w| w[0] <= w[1])
            }
        }
        ColumnData::FlatF64(vals) => {
            let s = &vals[..n];
            if desc {
                s.windows(2)
                    .all(|w| f64_to_sortable_u64(w[0]) >= f64_to_sortable_u64(w[1]))
            } else {
                s.windows(2)
                    .all(|w| f64_to_sortable_u64(w[0]) <= f64_to_sortable_u64(w[1]))
            }
        }
        _ => false,
    }
}

fn is_slice_sorted_parallel<T: Ord + Sync>(
    s: &[T],
    desc: bool,
    workers: usize,
    exec: &dyn Executor,
) -> bool {
    let n = s.len();
    let sorted = AtomicBool::new(true);
    exec.run_parallel(workers, &|wid, active| {
        let c_sz = n.div_ceil(active);
        let lo = wid * c_sz;
        if lo >= n || !sorted.load(AtomicOrdering::Relaxed) {
            return;
        }
        let hi = (lo + c_sz + 1).min(n);
        let ok = if desc {
            s[lo..hi].windows(2).all(|w| w[0] >= w[1])
        } else {
            s[lo..hi].windows(2).all(|w| w[0] <= w[1])
        };
        if !ok {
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
    let primary = &keys[0];
    let col = &batch.columns[primary.col];
    if !col.is_fast_all_valid() {
        return false;
    }
    let desc = primary.descending;
    let workers = exec.parallelism().min(n / 16_384).max(1);
    match &col.data {
        ColumnData::FlatI64(vals) => is_slice_sorted_parallel(&vals[..n], desc, workers, exec),
        ColumnData::FlatI32(vals) => is_slice_sorted_parallel(&vals[..n], desc, workers, exec),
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
    for k in keys {
        if k.col >= batch.columns.len() {
            return Err(EngineError::ColumnOutOfBounds {
                index: k.col,
                num_columns: batch.columns.len(),
            });
        }
    }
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
            match &primary_col.data {
                ColumnData::FlatI64(vals) => {
                    for (i, &v) in vals[..n].iter().enumerate() {
                        let k = i64_to_sortable_u64(v);
                        non_null.push((if desc { !k } else { k }, i as u32));
                    }
                }
                ColumnData::FlatI32(vals) => {
                    for (i, &v) in vals[..n].iter().enumerate() {
                        let k = u64::from(i32_to_sortable_u32(v));
                        non_null.push((if desc { !k } else { k }, i as u32));
                    }
                }
                ColumnData::FlatF64(vals) => {
                    for (i, &v) in vals[..n].iter().enumerate() {
                        let k = f64_to_sortable_u64(v);
                        non_null.push((if desc { !k } else { k }, i as u32));
                    }
                }
                ColumnData::FlatBool(vals) => {
                    for (i, &v) in vals[..n].iter().enumerate() {
                        let k = u64::from(v != 0);
                        non_null.push((if desc { !k } else { k }, i as u32));
                    }
                }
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

        // Tie-break secondary keys on runs of equal primary keys.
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

        let nulls_first = cmp_mode == CmpMode::JqTotalOrder || primary.nulls_first;
        let mut out = Vec::with_capacity(n);
        if nulls_first {
            out.extend_from_slice(&nulls);
            out.extend(non_null.iter().map(|&(_, idx)| idx));
        } else {
            out.extend(non_null.iter().map(|&(_, idx)| idx));
            out.extend_from_slice(&nulls);
        }
        return Ok(out);
    }

    // General comparison sort for StringView / Int128 / Constant primary keys.
    let mut indices: Vec<u32> = (0..n as u32).collect();
    indices
        .sort_unstable_by(|&a, &b| cmp_multi_keys(batch, a as usize, b as usize, keys, cmp_mode));
    Ok(indices)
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
        let ord = cmp_col_rows(&batch.columns[k.col], &batch.buffers, r_a, r_b, k, cmp_mode);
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
    extract: impl Fn(&ColumnVector) -> &[T] + Sync,
    col_idx: usize,
) -> Vec<T> {
    let mut dst = vec![T::default(); total_rows];
    let view = DisjointBuf::from_slice(&mut dst);
    let num_batches = batches.len();
    let next_b = AtomicUsize::new(0);
    exec.run_parallel(workers, &|_wid, _active| loop {
        let b_start = next_b.fetch_add(16, AtomicOrdering::Relaxed);
        if b_start >= num_batches {
            break;
        }
        let b_end = (b_start + 16).min(num_batches);
        for bi in b_start..b_end {
            let b = &batches[bi];
            let len = b.raw_len;
            if len == 0 {
                continue;
            }
            let src = extract(&b.columns[col_idx]);
            // SAFETY: Batch offsets are strictly disjoint across all `bi`.
            let dst_slice = unsafe { view.slice_mut(offsets[bi], len) };
            dst_slice.copy_from_slice(&src[..len]);
        }
    });
    dst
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
    if total_rows < 65_536 || exec.parallelism() <= 1 || batches.len() <= 1 {
        return concat_to_owned_batch(batches, schema);
    }

    // Verify all batches are dense, non-null, flat fixed-width columns with matching storage
    // discriminants across every batch.
    let first = &batches[0];
    if first.columns.len() != schema.len() {
        return concat_to_owned_batch(batches, schema);
    }
    let all_flat_fixed = batches.iter().all(|b| {
        b.sel.is_none()
            && b.columns.len() == schema.len()
            && b.columns.iter().zip(&first.columns).all(|(c, f)| {
                c.is_fast_all_valid()
                    && core::mem::discriminant(&c.data) == core::mem::discriminant(&f.data)
                    && matches!(
                        c.data,
                        ColumnData::FlatI32(_)
                            | ColumnData::FlatI64(_)
                            | ColumnData::FlatI128(_)
                            | ColumnData::FlatF64(_)
                            | ColumnData::FlatBool(_)
                    )
            })
    });
    if !all_flat_fixed {
        return concat_to_owned_batch(batches, schema);
    }

    let mut offsets = Vec::with_capacity(batches.len());
    let mut cur = 0usize;
    for b in batches {
        offsets.push(cur);
        cur += b.raw_len;
    }

    let mut columns = Vec::with_capacity(schema.len());
    let workers = exec.parallelism().min(batches.len()).max(1);

    for (c_idx, ty) in schema.iter().enumerate() {
        let data = match &batches[0].columns[c_idx].data {
            ColumnData::FlatI64(_) => ColumnData::FlatI64(parallel_copy_flat(
                batches,
                &offsets,
                total_rows,
                workers,
                exec,
                |c| match &c.data {
                    ColumnData::FlatI64(s) => s,
                    _ => unreachable!(),
                },
                c_idx,
            )),
            ColumnData::FlatF64(_) => ColumnData::FlatF64(parallel_copy_flat(
                batches,
                &offsets,
                total_rows,
                workers,
                exec,
                |c| match &c.data {
                    ColumnData::FlatF64(s) => s,
                    _ => unreachable!(),
                },
                c_idx,
            )),
            ColumnData::FlatI32(_) => ColumnData::FlatI32(parallel_copy_flat(
                batches,
                &offsets,
                total_rows,
                workers,
                exec,
                |c| match &c.data {
                    ColumnData::FlatI32(s) => s,
                    _ => unreachable!(),
                },
                c_idx,
            )),
            ColumnData::FlatI128(_) => ColumnData::FlatI128(parallel_copy_flat(
                batches,
                &offsets,
                total_rows,
                workers,
                exec,
                |c| match &c.data {
                    ColumnData::FlatI128(s) => s,
                    _ => unreachable!(),
                },
                c_idx,
            )),
            ColumnData::FlatBool(_) => ColumnData::FlatBool(parallel_copy_flat(
                batches,
                &offsets,
                total_rows,
                workers,
                exec,
                |c| match &c.data {
                    ColumnData::FlatBool(s) => s,
                    _ => unreachable!(),
                },
                c_idx,
            )),
            _ => unreachable!(),
        };
        columns.push(ColumnVector::new(ty.clone(), data));
    }

    VectorBatch {
        columns,
        buffers: Vec::new(),
        sel: None,
        raw_len: total_rows,
        batch_seq: 0,
        outlier_mask: None,
    }
}

/// Concatenates an arbitrary slice of [`VectorBatch`]es into a single dense [`OwnedBatch`].
pub(crate) fn concat_to_owned_batch(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
) -> OwnedBatch {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let flat_schema: Vec<LogicalType> = schema
        .iter()
        .map(|ty| match ty {
            LogicalType::Dict { value_type, .. } => (**value_type).clone(),
            other => other.clone(),
        })
        .collect();
    let mut out = VectorBatch::new_with_schema(&flat_schema, total_rows);
    if total_rows == 0 {
        return out;
    }

    let mut out_valids: Vec<Option<ValidityBitmap>> = vec![None; flat_schema.len()];
    let mut row_cursor = 0usize;
    let mut str_arena: Vec<u8> = Vec::new();

    for batch in batches {
        let blen = batch.len();
        if blen == 0 {
            continue;
        }
        for (c_idx, col) in batch.columns.iter().enumerate() {
            append_col_rows(
                col,
                &batch.buffers,
                batch.sel.as_deref(),
                batch.raw_len,
                &mut out.columns[c_idx],
                &mut out_valids[c_idx],
                row_cursor,
                &mut str_arena,
            );
        }
        row_cursor += blen;
    }

    for (c_idx, bm_opt) in out_valids.into_iter().enumerate() {
        out.columns[c_idx].set_arrow_validity(bm_opt.filter(|bm| !bm.all_are_valid()));
    }
    if !str_arena.is_empty() {
        out.buffers.push(BufferBacking::from_vec(str_arena));
    }
    out.raw_len = row_cursor;
    out
}

#[allow(clippy::too_many_arguments)]
fn append_col_rows(
    src: &ColumnVector,
    src_bufs: &[BufferBacking<'_>],
    sel: Option<&[u32]>,
    raw_len: usize,
    dst: &mut ColumnVector,
    dst_valid: &mut Option<ValidityBitmap>,
    row_offset: usize,
    str_arena: &mut Vec<u8>,
) {
    let count = sel.map_or(raw_len, |s| s.len());
    // Ensure validity bitmap tracks existing valid prefix if a new null appears.
    let mark_null = |local_idx: usize, dst_valid: &mut Option<ValidityBitmap>| {
        let bm = dst_valid.get_or_insert_with(|| ValidityBitmap::all_valid(row_offset + count));
        while bm.len() < row_offset + count {
            bm.push(true);
        }
        bm.set_null(row_offset + local_idx);
    };

    if let Some(bm) = dst_valid.as_mut() {
        while bm.len() < row_offset + count {
            bm.push(true);
        }
    }

    let push_phys = |local_idx: usize,
                     phys: usize,
                     dst_data: &mut ColumnData,
                     dst_valid: &mut Option<ValidityBitmap>,
                     str_arena: &mut Vec<u8>| {
        if col_row_is_null(src, phys) {
            mark_null(local_idx, dst_valid);
            push_default_slot(dst_data);
            return;
        }
        copy_non_null_row(src, src_bufs, phys, dst_data, str_arena);
    };

    // Fast path: flat non-null contiguous copy without selection vector.
    if sel.is_none() && src.is_fast_all_valid() {
        match (&src.data, &mut dst.data) {
            (ColumnData::FlatI32(s), ColumnData::FlatI32(d)) => {
                d.extend_from_slice(&s[..raw_len]);
                return;
            }
            (ColumnData::FlatI64(s), ColumnData::FlatI64(d)) => {
                d.extend_from_slice(&s[..raw_len]);
                return;
            }
            (ColumnData::FlatI128(s), ColumnData::FlatI128(d)) => {
                d.extend_from_slice(&s[..raw_len]);
                return;
            }
            (ColumnData::FlatF64(s), ColumnData::FlatF64(d)) => {
                d.extend_from_slice(&s[..raw_len]);
                return;
            }
            (ColumnData::FlatBool(s), ColumnData::FlatBool(d)) => {
                d.extend_from_slice(&s[..raw_len]);
                return;
            }
            _ => {}
        }
    }

    match sel {
        None => {
            for r in 0..raw_len {
                push_phys(r, r, &mut dst.data, dst_valid, str_arena);
            }
        }
        Some(indices) => {
            for (local_idx, &r) in indices.iter().enumerate() {
                push_phys(local_idx, r as usize, &mut dst.data, dst_valid, str_arena);
            }
        }
    }
}

#[inline]
pub(crate) fn push_default_slot(data: &mut ColumnData) {
    match data {
        ColumnData::FlatI32(v) => v.push(0),
        ColumnData::FlatI64(v) => v.push(0),
        ColumnData::FlatI128(v) => v.push(0),
        ColumnData::FlatF64(v) => v.push(0.0),
        ColumnData::FlatBool(v) => v.push(0),
        ColumnData::StringView(v) => v.push(StringView::EMPTY),
        ColumnData::Constant { len, .. } => *len += 1,
        ColumnData::Dictionary { keys, .. } => keys.push(0),
        ColumnData::Variant(d) => {
            d.tags.push(crate::model::columnar::UNION_TAG_NON_VALUE);
            d.offsets.push(0);
        }
    }
}

#[inline]
pub(crate) fn copy_non_null_row(
    src: &ColumnVector,
    src_bufs: &[BufferBacking<'_>],
    phys: usize,
    dst: &mut ColumnData,
    str_arena: &mut Vec<u8>,
) {
    copy_non_null_row_with_buf_idx(src, src_bufs, phys, dst, str_arena, 0);
}

#[inline]
pub(crate) fn copy_non_null_row_with_buf_idx(
    src: &ColumnVector,
    src_bufs: &[BufferBacking<'_>],
    phys: usize,
    dst: &mut ColumnData,
    str_arena: &mut Vec<u8>,
    buf_idx: u32,
) {
    match (&src.data, dst) {
        (ColumnData::FlatI32(s), ColumnData::FlatI32(d)) => d.push(s[phys]),
        (ColumnData::FlatI64(s), ColumnData::FlatI64(d)) => d.push(s[phys]),
        (ColumnData::FlatI128(s), ColumnData::FlatI128(d)) => d.push(s[phys]),
        (ColumnData::FlatF64(s), ColumnData::FlatF64(d)) => d.push(s[phys]),
        (ColumnData::FlatBool(s), ColumnData::FlatBool(d)) => d.push(s[phys]),
        (ColumnData::StringView(s), ColumnData::StringView(d)) => {
            let sv = s[phys];
            if sv.is_inline() {
                d.push(sv);
            } else {
                let bytes = sv.as_bytes(src_bufs);
                let off = str_arena.len() as u32;
                str_arena.extend_from_slice(bytes);
                d.push(StringView::new_outline(bytes, buf_idx, off));
            }
        }
        (ColumnData::Dictionary { keys, values }, dst_data) => {
            copy_non_null_row_with_buf_idx(
                values,
                src_bufs,
                keys[phys] as usize,
                dst_data,
                str_arena,
                buf_idx,
            );
        }
        (ColumnData::Constant { value, .. }, dst_data) => {
            push_scalar_into_col_data_with_buf_idx(value, dst_data, str_arena, buf_idx);
        }
        (_, dst_data) => {
            let scalar = src.slice_row_scalar(phys, src_bufs);
            push_scalar_into_col_data_with_buf_idx(&scalar, dst_data, str_arena, buf_idx);
        }
    }
}

#[inline]
pub(crate) fn push_scalar_into_col_data(
    val: &ScalarValue,
    dst: &mut ColumnData,
    str_arena: &mut Vec<u8>,
) {
    push_scalar_into_col_data_with_buf_idx(val, dst, str_arena, 0);
}

#[inline]
pub(crate) fn push_scalar_into_col_data_with_buf_idx(
    val: &ScalarValue,
    dst: &mut ColumnData,
    str_arena: &mut Vec<u8>,
    buf_idx: u32,
) {
    match (val, dst) {
        (ScalarValue::Int32(x) | ScalarValue::Date32(x), ColumnData::FlatI32(d)) => d.push(*x),
        (
            ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. },
            ColumnData::FlatI64(d),
        ) => d.push(*x),
        (
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. },
            ColumnData::FlatI128(d),
        ) => d.push(*x),
        (ScalarValue::Float64(x), ColumnData::FlatF64(d)) => d.push(*x),
        (ScalarValue::Bool(x), ColumnData::FlatBool(d)) => d.push(u8::from(*x)),
        (ScalarValue::Utf8(s), ColumnData::StringView(d)) => {
            let b = s.as_bytes();
            if let Some(inline) = StringView::try_new_inline(b) {
                d.push(inline);
            } else {
                let off = str_arena.len() as u32;
                str_arena.extend_from_slice(b);
                d.push(StringView::new_outline(b, buf_idx, off));
            }
        }
        (ScalarValue::Binary(b), ColumnData::StringView(d)) => {
            if let Some(inline) = StringView::try_new_inline(b) {
                d.push(inline);
            } else {
                let off = str_arena.len() as u32;
                str_arena.extend_from_slice(b);
                d.push(StringView::new_outline(b, buf_idx, off));
            }
        }
        (_, dst_data) => push_default_slot(dst_data),
    }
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
        && batch.columns.iter().all(|c| {
            c.is_fast_all_valid()
                && matches!(
                    c.data,
                    ColumnData::FlatI32(_)
                        | ColumnData::FlatI64(_)
                        | ColumnData::FlatI128(_)
                        | ColumnData::FlatF64(_)
                        | ColumnData::FlatBool(_)
                )
        });
    if all_flat_non_null {
        let num_chunks = n.div_ceil(BATCH_SIZE);
        let mut out_batches = Vec::with_capacity(num_chunks);
        for seq in 0..num_chunks {
            let lo = seq * BATCH_SIZE;
            let hi = (lo + BATCH_SIZE).min(n);
            let mut cols = Vec::with_capacity(batch.columns.len());
            for col in &batch.columns {
                let data = match &col.data {
                    ColumnData::FlatI32(v) => ColumnData::FlatI32(v[lo..hi].to_vec()),
                    ColumnData::FlatI64(v) => ColumnData::FlatI64(v[lo..hi].to_vec()),
                    ColumnData::FlatI128(v) => ColumnData::FlatI128(v[lo..hi].to_vec()),
                    ColumnData::FlatF64(v) => ColumnData::FlatF64(v[lo..hi].to_vec()),
                    ColumnData::FlatBool(v) => ColumnData::FlatBool(v[lo..hi].to_vec()),
                    _ => unreachable!(),
                };
                cols.push(ColumnVector::new(col.logical_type.clone(), data));
            }
            out_batches.push(VectorBatch {
                columns: cols,
                buffers: Vec::new(),
                sel: None,
                raw_len: hi - lo,
                batch_seq: seq as u64,
                outlier_mask: None,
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
    if indices.is_empty() {
        return Vec::new();
    }
    let schema: Vec<LogicalType> = batch
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let mut out_batches = Vec::with_capacity(indices.len().div_ceil(BATCH_SIZE));

    for (seq, chunk) in indices.chunks(BATCH_SIZE).enumerate() {
        let mut out = VectorBatch::new_with_schema(&schema, chunk.len());
        let mut str_arena = Vec::new();
        for (c_idx, col) in batch.columns.iter().enumerate() {
            let mut bm: Option<ValidityBitmap> = None;
            for (dst_r, &src_r) in chunk.iter().enumerate() {
                let phys = src_r as usize;
                if col_row_is_null(col, phys) {
                    let b = bm.get_or_insert_with(|| ValidityBitmap::all_valid(chunk.len()));
                    b.set_null(dst_r);
                    push_default_slot(&mut out.columns[c_idx].data);
                } else {
                    copy_non_null_row(
                        col,
                        &batch.buffers,
                        phys,
                        &mut out.columns[c_idx].data,
                        &mut str_arena,
                    );
                }
            }
            out.columns[c_idx].set_arrow_validity(bm.filter(|b| !b.all_are_valid()));
        }
        if !str_arena.is_empty() {
            out.buffers.push(BufferBacking::from_vec(str_arena));
        }
        out.raw_len = chunk.len();
        out.batch_seq = seq as u64;
        out_batches.push(out);
    }

    out_batches
}

fn estimate_sort_bytes(batches: &[VectorBatch<'_>], schema: &[LogicalType]) -> usize {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let row_width: usize = schema
        .iter()
        .map(|ty| match ty {
            LogicalType::Bool => 1,
            LogicalType::Int32 | LogicalType::Date32 => 4,
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } | LogicalType::Float64 => 8,
            LogicalType::Decimal { precision, .. } => {
                if *precision <= 9 {
                    4
                } else if *precision <= 18 {
                    8
                } else {
                    16
                }
            }
            LogicalType::Utf8
            | LogicalType::Binary
            | LogicalType::Dict { .. }
            | LogicalType::Variant => 16,
            LogicalType::Null => 0,
        })
        .sum();
    let buf_bytes: usize = batches
        .iter()
        .flat_map(|b| b.buffers.iter())
        .map(BufferBacking::len)
        .sum();
    total_rows
        .saturating_mul(row_width.saturating_add(4))
        .saturating_add(buf_bytes)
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
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(Vec::new());
    };
    let schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let _budget_guard = if let Some(pool) = budget {
        let est = estimate_sort_bytes(batches, &schema);
        if est > 0 {
            Some(pool.try_reserve(est)?)
        } else {
            None
        }
    } else {
        None
    };

    let combined = concat_to_owned_batch_parallel(batches, &schema, exec);
    if combined.is_empty() {
        return Ok(Vec::new());
    }
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let order = sort_dense_indices(&combined, keys, cmp_mode)?;
    Ok(gather_to_owned_batches(&combined, &order))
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
        // Max-heap order: the *worst* element among the top-K sits at the root of BinaryHeap
        // so it can be evicted in O(log K) whenever a strictly better row arrives.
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
fn scalar_heap_bytes(val: &ScalarValue) -> usize {
    let extra = match val {
        ScalarValue::Utf8(s) => s.len(),
        ScalarValue::Binary(b) => b.len(),
        _ => 0,
    };
    core::mem::size_of::<ScalarValue>().saturating_add(extra)
}

#[inline]
fn topk_entry_bytes(row: &[ScalarValue]) -> usize {
    core::mem::size_of::<TopKEntry>().saturating_add(
        row.iter()
            .map(scalar_heap_bytes)
            .fold(0usize, usize::saturating_add),
    )
}

/// Per-worker bounded binary-heap TopK collector (`ORDER BY ... LIMIT k`).
///
/// Rejects worse rows directly against the heap root without allocating, keeping memory strictly
/// `O(limit)` per worker rather than materializing all `N` input rows.
#[derive(Debug, Clone)]
pub struct TopKCollector {
    schema: Vec<LogicalType>,
    keys: Arc<[SortKey]>,
    limit: usize,
    cmp_mode: CmpMode,
    heap: BinaryHeap<TopKEntry>,
    heap_bytes: usize,
}

impl TopKCollector {
    /// Creates a new bounded TopK collector retaining at most `limit` best rows.
    pub fn new(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
    ) -> Result<Self, EngineError> {
        for k in &keys {
            if k.col >= schema.len() {
                return Err(EngineError::ColumnOutOfBounds {
                    index: k.col,
                    num_columns: schema.len(),
                });
            }
        }
        let flat_schema = schema
            .into_iter()
            .map(|ty| match ty {
                LogicalType::Dict { value_type, .. } => *value_type,
                other => other,
            })
            .collect();
        Ok(Self {
            schema: flat_schema,
            keys: Arc::from(keys),
            limit,
            cmp_mode,
            heap: BinaryHeap::with_capacity(limit.min(4096) + 1),
            heap_bytes: 0,
        })
    }

    /// Consumes a batch into this worker's bounded TopK heap.
    pub fn push_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        self.push_batch_with_chunker(batch, None)
    }

    /// Consumes a batch into this worker's bounded TopK heap, enforcing `chunker` when provided.
    pub(crate) fn push_batch_with_chunker(
        &mut self,
        batch: &VectorBatch<'_>,
        mut chunker: Option<&mut BudgetChunker<'_>>,
    ) -> Result<(), EngineError> {
        if self.limit == 0 || batch.is_empty() {
            return Ok(());
        }
        let n_cols = batch.columns.len();
        for k in self.keys.iter() {
            if k.col >= n_cols {
                return Err(EngineError::ColumnOutOfBounds {
                    index: k.col,
                    num_columns: n_cols,
                });
            }
        }

        let active = batch.len();
        for i in 0..active {
            let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
            if self.heap.len() >= self.limit
                && let Some(worst) = self.heap.peek()
            {
                let mut ord = Ordering::Equal;
                for k in self.keys.iter() {
                    ord = cmp_col_row_vs_scalar(
                        &batch.columns[k.col],
                        &batch.buffers,
                        phys,
                        &worst.row[k.col],
                        k,
                        self.cmp_mode,
                    );
                    if ord != Ordering::Equal {
                        break;
                    }
                }
                // Not strictly better than current worst top-K row -> skip with zero allocation!
                if ord != Ordering::Less {
                    continue;
                }
            }

            let mut row = Vec::with_capacity(n_cols);
            for col in &batch.columns {
                row.push(col.slice_row_scalar(phys, &batch.buffers));
            }
            let entry_bytes = topk_entry_bytes(&row);
            let entry = TopKEntry {
                row,
                keys: Arc::clone(&self.keys),
                cmp_mode: self.cmp_mode,
            };
            if self.heap.len() < self.limit {
                let next_bytes = self.heap_bytes.saturating_add(entry_bytes);
                if let Some(ch) = chunker.as_deref_mut() {
                    ch.set_usage(next_bytes)?;
                }
                self.heap.push(entry);
                self.heap_bytes = next_bytes;
            } else if let Some(mut top) = self.heap.peek_mut() {
                let old_bytes = topk_entry_bytes(&top.row);
                let next_bytes = self
                    .heap_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(entry_bytes);
                if let Some(ch) = chunker.as_deref_mut()
                    && next_bytes > self.heap_bytes
                {
                    ch.set_usage(next_bytes)?;
                }
                *top = entry;
                self.heap_bytes = next_bytes;
            }
        }

        if let Some(ch) = chunker {
            ch.set_usage(self.heap_bytes)?;
        }
        Ok(())
    }

    /// Merges another worker's [`TopKCollector`] into `self`, preserving the top `limit` rows.
    pub fn merge(&mut self, other: Self) {
        let _ = self.merge_with_chunker(other, None);
    }

    /// Merges another worker's [`TopKCollector`] into `self`, enforcing `chunker` when provided.
    pub(crate) fn merge_with_chunker(
        &mut self,
        other: Self,
        mut chunker: Option<&mut BudgetChunker<'_>>,
    ) -> Result<(), EngineError> {
        if self.limit == 0 {
            return Ok(());
        }
        for entry in other.heap {
            let entry_bytes = topk_entry_bytes(&entry.row);
            if self.heap.len() < self.limit {
                let next_bytes = self.heap_bytes.saturating_add(entry_bytes);
                if let Some(ch) = chunker.as_deref_mut() {
                    ch.set_usage(next_bytes)?;
                }
                self.heap.push(entry);
                self.heap_bytes = next_bytes;
            } else if let Some(mut top) = self.heap.peek_mut()
                && entry < *top
            {
                let old_bytes = topk_entry_bytes(&top.row);
                let next_bytes = self
                    .heap_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(entry_bytes);
                if let Some(ch) = chunker.as_deref_mut()
                    && next_bytes > self.heap_bytes
                {
                    ch.set_usage(next_bytes)?;
                }
                *top = entry;
                self.heap_bytes = next_bytes;
            }
        }
        if let Some(ch) = chunker {
            ch.set_usage(self.heap_bytes)?;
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
            let mut batch = VectorBatch::new_with_schema(&self.schema, chunk.len());
            let mut str_arena = Vec::new();
            let mut valids: Vec<Option<ValidityBitmap>> = vec![None; self.schema.len()];
            for (r, entry) in chunk.iter().enumerate() {
                for (c_idx, val) in entry.row.iter().enumerate() {
                    if val.is_null() {
                        let bm = valids[c_idx]
                            .get_or_insert_with(|| ValidityBitmap::all_valid(chunk.len()));
                        bm.set_null(r);
                        push_default_slot(&mut batch.columns[c_idx].data);
                    } else {
                        push_scalar_into_col_data(
                            val,
                            &mut batch.columns[c_idx].data,
                            &mut str_arena,
                        );
                    }
                }
            }
            for (c_idx, bm_opt) in valids.into_iter().enumerate() {
                batch.columns[c_idx].set_arrow_validity(bm_opt.filter(|b| !b.all_are_valid()));
            }
            if !str_arena.is_empty() {
                if let Some(acct) = budget {
                    let len = str_arena.len();
                    if !acct.try_reserve(len) {
                        return Err(EngineError::OutOfMemory);
                    }
                    batch.buffers.push(BufferBacking::from_tracked(Arc::new(
                        TrackedBuf::with_budget(str_arena, len, Arc::clone(acct)),
                    )));
                } else {
                    batch.buffers.push(BufferBacking::from_vec(str_arena));
                }
            }
            batch.raw_len = chunk.len();
            batch.batch_seq = seq as u64;
            out_batches.push(batch);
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
                    b.columns[0].slice_row_scalar(r, &b.buffers),
                    b.columns[1].slice_row_scalar(r, &b.buffers),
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
                    b.columns[0].slice_row_scalar(r, &b.buffers),
                    b.columns[1].slice_row_scalar(r, &b.buffers),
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
}
