//! Bit-skipping 8-bit LSD radix sort and dense sortedness probes over fixed-width sort keys.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::host::Executor;
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{
    f64_to_minmax_u64, f64_to_sortable_u64, i32_to_sortable_u32, i64_to_sortable_u64,
};
use crate::model::columnar::{BufferBacking, ColumnData, ColumnVector, StringView, VectorBatch};

use super::super::EngineError;
use super::{check_sort_keys, cmp_multi_keys, col_row_is_null, effective_nulls_first};

/// Threshold below which insertion/comparison sort beats radix histogram setup.
const RADIX_THRESHOLD: usize = 64;

/// Dispatches all five fixed-width radix-sortable flat column variants to a shared body
/// receiving `(slice, key_fn)` where `key_fn: Fn(T) -> u64`, hoisting `CmpMode` outside the loop.
macro_rules! dispatch_sortable_flat {
    ($data:expr, $mode:expr, |$vals:ident, $key_fn:ident| $body:expr, _ => $fallback:expr) => {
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
            ColumnData::FlatF64($vals) => match $mode {
                CmpMode::Sql3vl => {
                    let $key_fn = f64_to_minmax_u64;
                    $body
                }
                CmpMode::JqTotalOrder => {
                    let $key_fn = f64_to_sortable_u64;
                    $body
                }
            },
            ColumnData::FlatBool($vals) => {
                let $key_fn = |x: u8| u64::from(x != 0);
                $body
            }
            _ => $fallback,
        }
    };
}

/// Onesweep-style single-pass fused 8-byte histogram + bit-skipping LSD radix sort over
/// `(key, row_idx)` pairs (`1 + d` passes instead of `1 + 2d`).
pub(crate) fn radix_sort_pairs(pairs: &mut Vec<(u64, u32)>) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    if n < RADIX_THRESHOLD {
        pairs.sort_unstable_by_key(|&(k, _)| k);
        return;
    }

    let mut counts = [[0usize; 256]; 8];
    for &(k, _) in pairs.iter() {
        counts[0][(k & 0xff) as usize] += 1;
        counts[1][((k >> 8) & 0xff) as usize] += 1;
        counts[2][((k >> 16) & 0xff) as usize] += 1;
        counts[3][((k >> 24) & 0xff) as usize] += 1;
        counts[4][((k >> 32) & 0xff) as usize] += 1;
        counts[5][((k >> 40) & 0xff) as usize] += 1;
        counts[6][((k >> 48) & 0xff) as usize] += 1;
        counts[7][((k >> 56) & 0xff) as usize] += 1;
    }

    let first = pairs[0].0;
    let mut active_mask = 0u8;
    for (byte_idx, hist) in counts.iter().enumerate() {
        let fb = ((first >> (byte_idx * 8)) & 0xff) as usize;
        if hist[fb] != n {
            active_mask |= 1u8 << byte_idx;
        }
    }
    if active_mask == 0 {
        return;
    }

    let mut scratch = vec![(0u64, 0u32); n];
    let mut src_is_pairs = true;

    for (byte_idx, hist) in counts.iter().enumerate() {
        if (active_mask & (1u8 << byte_idx)) == 0 {
            continue;
        }
        let shift = byte_idx * 8;
        let (src, dst) = if src_is_pairs {
            (pairs.as_slice(), scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), pairs.as_mut_slice())
        };

        let mut offsets = [0usize; 256];
        let mut acc = 0usize;
        for b in 0..256 {
            offsets[b] = acc;
            acc += hist[b];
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
        core::mem::swap(pairs, &mut scratch);
    }
}

#[inline]
fn try_encode_fixed_key(
    col: &ColumnVector<'_>,
    row: usize,
    descending: bool,
    mode: CmpMode,
) -> Option<u64> {
    if let ColumnData::Dictionary { keys, values } = &col.data {
        return try_encode_fixed_key(values, keys.get(row), descending, mode);
    }
    let raw =
        dispatch_sortable_flat!(&col.data, mode, |v, key_fn| key_fn(v[row]), _ => return None);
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

fn supports_string_radix(col: &ColumnVector<'_>) -> bool {
    match &col.data {
        ColumnData::StringView { .. } => true,
        ColumnData::Dictionary { values, .. } => supports_string_radix(values),
        _ => false,
    }
}

#[inline(always)]
fn encode_sv_prefix_be(sv: StringView, bufs: &[BufferBacking<'_>]) -> u64 {
    if sv.is_inline() {
        let (lo, hi) = sv.words_u64();
        let p0 = u64::from(((lo >> 32) as u32).swap_bytes());
        let p1 = u64::from((hi as u32).swap_bytes());
        (p0 << 32) | p1
    } else {
        let b = sv.as_bytes(bufs);
        u64::from_be_bytes(b[..8].try_into().unwrap())
    }
}

#[inline]
fn try_encode_string_key(col: &ColumnVector<'_>, row: usize, descending: bool) -> Option<u64> {
    match &col.data {
        ColumnData::StringView { views, buffers } => {
            let raw = encode_sv_prefix_be(views[row], buffers);
            Some(if descending { !raw } else { raw })
        }
        ColumnData::Dictionary { keys, values } => {
            try_encode_string_key(values, keys.get(row), descending)
        }
        _ => None,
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
pub(crate) fn is_dense_sorted(batch: &VectorBatch<'_>, keys: &[SortKey], mode: CmpMode) -> bool {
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
        mode,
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
        cmp_mode,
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
                cmp_mode,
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
                } else if let Some(k) =
                    try_encode_fixed_key(primary_col, r, primary.descending, cmp_mode)
                {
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

    if supports_string_radix(primary_col) {
        let mut non_null: Vec<(u64, u32)> = Vec::with_capacity(n);
        let mut nulls: Vec<u32> = Vec::new();
        let desc = primary.descending;
        if primary_col.is_fast_all_valid()
            && let ColumnData::StringView { views, buffers } = &primary_col.data
        {
            for (i, &sv) in views[..n].iter().enumerate() {
                let k = encode_sv_prefix_be(sv, buffers);
                non_null.push((if desc { !k } else { k }, i as u32));
            }
        } else {
            for r in 0..n {
                if col_row_is_null(primary_col, r) {
                    nulls.push(r as u32);
                } else if let Some(k) = try_encode_string_key(primary_col, r, desc) {
                    non_null.push((k, r as u32));
                }
            }
        }

        radix_sort_pairs(&mut non_null);
        let rest_keys = &keys[1..];
        let mut i = 0usize;
        while i < non_null.len() {
            let k0 = non_null[i].0;
            let mut j = i + 1;
            while j < non_null.len() && non_null[j].0 == k0 {
                j += 1;
            }
            if j - i > 1 {
                if rest_keys.is_empty()
                    && let ColumnData::StringView { views, buffers } = &primary_col.data
                {
                    let first = views[non_null[i].1 as usize];
                    let all_same_inline = first.is_inline()
                        && non_null[i + 1..j]
                            .iter()
                            .all(|&(_, idx)| views[idx as usize].words_u64() == first.words_u64());
                    if !all_same_inline {
                        if desc {
                            non_null[i..j].sort_unstable_by(|a, b| {
                                views[b.1 as usize].cmp_with_buffers(
                                    &views[a.1 as usize],
                                    buffers,
                                    buffers,
                                )
                            });
                        } else {
                            non_null[i..j].sort_unstable_by(|a, b| {
                                views[a.1 as usize].cmp_with_buffers(
                                    &views[b.1 as usize],
                                    buffers,
                                    buffers,
                                )
                            });
                        }
                    }
                } else {
                    non_null[i..j].sort_unstable_by(|a, b| {
                        cmp_multi_keys(batch, a.1 as usize, b.1 as usize, keys, cmp_mode)
                    });
                }
            }
            i = j;
        }
        if !rest_keys.is_empty() && nulls.len() > 1 {
            nulls.sort_unstable_by(|&a, &b| {
                cmp_multi_keys(batch, a as usize, b as usize, rest_keys, cmp_mode)
            });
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{
        BufferBacking, BufferBackingList, LogicalType, StringView, ValidityBitmap,
    };

    #[test]
    fn string_view_8b_prefix_radix_matches_comparison_sort_all_edges() {
        let mut arena = Vec::new();
        let mut views = Vec::new();
        let mut sec = Vec::new();
        let mut valid = Vec::new();
        let samples: &[Option<&[u8]>] = &[
            Some(b""),
            Some(b"\0"),
            Some(b"abc"),
            Some(b"abc\0"),
            Some(b"abc\x01"),
            Some(b"abcdefgh"),
            Some(b"abcdefgh\0"),
            Some(b"abcdefghi"),
            Some(b"abcdefghijkl"),
            Some(b"abcdefghijklm_tail_b"),
            Some(b"abcdefghijklm_tail_a"),
            Some(b"zzzzzzzz_long_string_1"),
            Some(b"zzzzzzzz_long_string_0"),
            None,
        ];
        // > RADIX_THRESHOLD rows with duplicates, shared 8B prefixes, NUL bytes, and NULLs.
        for rep in 0..8usize {
            for (j, s) in samples.iter().enumerate() {
                sec.push(((rep * 17 + j * 3) % 11) as i64);
                if let Some(bytes) = s {
                    valid.push(true);
                    if let Some(sv) = StringView::try_new_inline(bytes) {
                        views.push(sv);
                    } else {
                        let off = arena.len() as u32;
                        arena.extend_from_slice(bytes);
                        views.push(StringView::new_outline(bytes, 0, off));
                    }
                } else {
                    valid.push(false);
                    views.push(StringView::EMPTY);
                }
            }
        }
        let n = views.len();
        let mut bm = ValidityBitmap::with_capacity(n);
        for &v in &valid {
            bm.push(v);
        }
        let col0 = ColumnVector::with_validity(
            LogicalType::Binary,
            ColumnData::StringView {
                views,
                buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
            },
            Some(bm),
        );
        let col1 = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(sec));
        let batch = VectorBatch::dense(vec![col0, col1], n, 0);

        for mode in [CmpMode::Sql3vl, CmpMode::JqTotalOrder] {
            for desc in [false, true] {
                for nulls_first in [false, true] {
                    let k0 = SortKey {
                        col: 0,
                        descending: desc,
                        nulls_first,
                    };
                    for keys in [vec![k0], vec![k0, SortKey::asc(1)]] {
                        let got = sort_dense_indices(&batch, &keys, mode).unwrap();
                        assert_eq!(got.len(), n);
                        for w in got.windows(2) {
                            let ord =
                                cmp_multi_keys(&batch, w[0] as usize, w[1] as usize, &keys, mode);
                            assert_ne!(
                                ord,
                                core::cmp::Ordering::Greater,
                                "out of order for mode={mode:?} desc={desc} nf={nulls_first:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn onesweep_radix_sort_pairs_all_byte_counts() {
        let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for mask in [
            0u64,
            0xFF,
            0x00FF_00FF_0000,
            0xFFFF_FF00,
            0xFFFF_FFFF,
            u64::MAX,
        ] {
            let mut pairs: Vec<(u64, u32)> = (0..500u32)
                .map(|i| ((next() & mask) ^ 0x1234_0000_0000_0000, i))
                .collect();
            let mut expected = pairs.clone();
            expected.sort_by_key(|&(k, _)| k);
            radix_sort_pairs(&mut pairs);
            assert_eq!(pairs, expected, "mismatch for mask={mask:#x}");
        }
    }
}
