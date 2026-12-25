//! Bit-skipping 8-bit LSD radix sort and dense sortedness probes over fixed-width sort keys.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::host::Executor;
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{f64_to_sortable_u64, i32_to_sortable_u32, i64_to_sortable_u64};
use crate::model::columnar::{ColumnData, ColumnVector, VectorBatch};

use super::super::EngineError;
use super::{check_sort_keys, cmp_multi_keys, col_row_is_null, effective_nulls_first};

/// Threshold below which insertion/comparison sort beats radix histogram setup.
const RADIX_THRESHOLD: usize = 64;

/// Dispatches all five fixed-width radix-sortable flat column variants to a shared body
/// receiving `(slice, key_fn)` where `key_fn: Fn(T) -> u64`.
macro_rules! dispatch_sortable_flat {
    ($data:expr, |$vals:ident, $key_fn:ident| $body:expr, _ => $fallback:expr) => {
        match $data {
            ColumnData::FlatI64($vals) => {
                let $key_fn = i64_to_sortable_u64;
                $body
            }
            ColumnData::FlatU64($vals) => {
                let $key_fn = |x: u64| x;
                $body
            }
            ColumnData::FlatI32($vals) => {
                let $key_fn = |x: i32| u64::from(i32_to_sortable_u32(x));
                $body
            }
            ColumnData::FlatF64($vals) => {
                let $key_fn = f64_to_sortable_u64;
                $body
            }
            ColumnData::FlatBool($vals) => {
                let $key_fn = |x: u8| u64::from(x != 0);
                $body
            }
            _ => $fallback,
        }
    };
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
    if let ColumnData::Dictionary { keys, values } = &col.data {
        return try_encode_fixed_key(values, keys.get(row), descending);
    }
    let raw = dispatch_sortable_flat!(&col.data, |v, key_fn| key_fn(v[row]), _ => return None);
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
    dispatch_sortable_flat!(
        &batch.columns[keys[0].col].data,
        |v, key_fn| is_slice_sorted_by(&v[..n], desc, key_fn),
        _ => false
    )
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
    dispatch_sortable_flat!(
        &col.data,
        |v, key_fn| is_slice_sorted_parallel(&v[..n], keys[0].descending, workers, exec, key_fn),
        _ => is_dense_sorted(batch, keys, cmp_mode)
    )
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
            dispatch_sortable_flat!(
                &primary_col.data,
                |vals, key_fn| {
                    for (i, &v) in vals[..n].iter().enumerate() {
                        let k = key_fn(v);
                        non_null.push((if desc { !k } else { k }, i as u32));
                    }
                },
                _ => unreachable!()
            );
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
