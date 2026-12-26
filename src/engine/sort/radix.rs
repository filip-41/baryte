//! Direct multi-batch quantile-partitioned parallel radix sort, cache-resident bit-skipping LSD
//! radix sort, and dense sortedness probes.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::parallel::DisjointBuf;
use crate::host::{Executor, InlineExecutor};
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{
    f64_to_minmax_u64, f64_to_sortable_u64, i32_to_sortable_u32, i64_to_sortable_u64,
};
use crate::model::columnar::{BufferBacking, ColumnData, ColumnVector, StringView, VectorBatch};

use super::super::EngineError;
use super::super::budget::{BudgetPool, MemoryReservation};
use super::{check_sort_keys, cmp_batch_rows, col_row_is_null, effective_nulls_first};

const RADIX_THRESHOLD: usize = 64;
const PARALLEL_SORT_THRESHOLD: usize = 65_536;
const PART_K: usize = 256;
const PART_LOG_K: u32 = 8;
const SAMPLE_SIZE: usize = PART_K * 16;

#[inline]
fn try_vec_with_capacity<T>(cap: usize) -> Result<Vec<T>, EngineError> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| EngineError::OutOfMemory)?;
    Ok(v)
}

/// Packed `(batch_idx, phys_row)` address codec fitting in a single `u32`.
/// When `row_bits == 0`, all rows belong to batch `0` and `id == phys_row`.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowAddrCodec {
    pub(super) row_bits: u32,
    pub(super) row_mask: u32,
}

impl RowAddrCodec {
    pub(super) const DENSE: Self = Self {
        row_bits: 0,
        row_mask: u32::MAX,
    };

    pub(super) fn try_for_batches(batches: &[VectorBatch<'_>]) -> Option<(Self, usize)> {
        let (mut total_rows, mut max_raw_len) = (0usize, 0usize);
        for b in batches {
            total_rows = total_rows.checked_add(b.len())?;
            max_raw_len = max_raw_len.max(b.raw_len);
        }
        if total_rows > u32::MAX as usize {
            return None;
        }
        if batches.len() == 1 && batches[0].sel.is_none() && batches[0].raw_len <= u32::MAX as usize
        {
            return Some((Self::DENSE, total_rows));
        }
        if max_raw_len == 0 {
            return Some((
                Self {
                    row_bits: 1,
                    row_mask: 1,
                },
                0,
            ));
        }
        if max_raw_len > (1usize << 30) {
            return None;
        }
        let row_bits = max_raw_len.next_power_of_two().trailing_zeros().max(1);
        if (batches.len() as u64).checked_mul(1u64 << row_bits)? > u64::from(u32::MAX) + 1 {
            return None;
        }
        Some((
            Self {
                row_bits,
                row_mask: (1u32 << row_bits) - 1,
            },
            total_rows,
        ))
    }

    #[inline(always)]
    pub(super) const fn encode(self, bi: usize, phys: usize) -> u32 {
        if self.row_bits == 0 {
            phys as u32
        } else {
            ((bi as u32) << self.row_bits) | (phys as u32)
        }
    }

    #[inline(always)]
    pub(super) const fn decode(self, id: u32) -> (usize, usize) {
        if self.row_bits == 0 {
            (0, id as usize)
        } else {
            (
                (id >> self.row_bits) as usize,
                (id & self.row_mask) as usize,
            )
        }
    }
}

/// Compact 12-byte `(u64, u32)` sort entry (25% smaller than `(u64, u32)`'s 16-byte layout).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Default)]
pub(super) struct SortEntry12 {
    key: u64,
    row: u32,
}

impl SortEntry12 {
    #[inline(always)]
    pub(super) const fn new(key: u64, row: u32) -> Self {
        Self { key, row }
    }
    #[inline(always)]
    pub(super) const fn key(self) -> u64 {
        self.key
    }
    #[inline(always)]
    pub(super) const fn row(self) -> u32 {
        self.row
    }
}

/// Primary flat column kind used to reconstruct the sorted key column directly from sort entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrimaryFlatKind {
    I64,
    U64,
    I32,
    F64,
    Bool,
}

/// Sorted row order produced by [`sort_batches_rows`], avoiding intermediate index materialization.
pub(super) enum SortedRows {
    Identity {
        total: usize,
    },
    Compact8 {
        entries: Vec<u64>,
        nulls: Vec<u32>,
        nulls_first: bool,
        min_key: u64,
        descending: bool,
        primary_reconstruct: Option<PrimaryFlatKind>,
        _res: Option<MemoryReservation>,
    },
    Full12 {
        entries: Vec<SortEntry12>,
        nulls: Vec<u32>,
        nulls_first: bool,
        descending: bool,
        primary_reconstruct: Option<PrimaryFlatKind>,
        _res: Option<MemoryReservation>,
    },
    Indices {
        ids: Vec<u32>,
        _res: Option<MemoryReservation>,
    },
}

impl SortedRows {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Identity { total } => *total,
            Self::Compact8 { entries, nulls, .. } => entries.len() + nulls.len(),
            Self::Full12 { entries, nulls, .. } => entries.len() + nulls.len(),
            Self::Indices { ids, .. } => ids.len(),
        }
    }

    #[inline]
    pub(super) fn primary_reconstruct(&self) -> Option<PrimaryFlatKind> {
        match self {
            Self::Compact8 {
                primary_reconstruct,
                ..
            }
            | Self::Full12 {
                primary_reconstruct,
                ..
            } => *primary_reconstruct,
            _ => None,
        }
    }

    /// Fills `dst` with the packed `u32` row IDs for logical range `lo..lo + dst.len()`.
    pub(super) fn copy_row_ids(&self, lo: usize, dst: &mut [u32]) {
        match self {
            Self::Identity { .. } => {
                assert!(
                    lo.checked_add(dst.len())
                        .is_some_and(|hi| hi <= u32::MAX as usize),
                    "Identity row range exceeds u32::MAX"
                );
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = (lo + i) as u32;
                }
            }
            Self::Indices { ids, .. } => dst.copy_from_slice(&ids[lo..lo + dst.len()]),
            Self::Compact8 {
                entries,
                nulls,
                nulls_first,
                ..
            } => copy_partitioned_ids(entries.len(), nulls, *nulls_first, lo, dst, |s, out| {
                let n = out.len();
                for (d, &e) in out.iter_mut().zip(&entries[s..s + n]) {
                    *d = e as u32;
                }
            }),
            Self::Full12 {
                entries,
                nulls,
                nulls_first,
                ..
            } => copy_partitioned_ids(entries.len(), nulls, *nulls_first, lo, dst, |s, out| {
                let n = out.len();
                for (d, &e) in out.iter_mut().zip(&entries[s..s + n]) {
                    *d = e.row();
                }
            }),
        }
    }
}

#[inline]
fn copy_partitioned_ids(
    nn_len: usize,
    nulls: &[u32],
    nulls_first: bool,
    lo: usize,
    dst: &mut [u32],
    copy_nn: impl FnOnce(usize, &mut [u32]),
) {
    let hi = lo + dst.len();
    if nulls.is_empty() {
        copy_nn(lo, dst);
        return;
    }
    let (n_lo, n_hi, nn_lo, nn_hi) = if nulls_first {
        (0, nulls.len(), nulls.len(), nulls.len() + nn_len)
    } else {
        (nn_len, nn_len + nulls.len(), 0, nn_len)
    };
    let (ov_lo, ov_hi) = (lo.max(n_lo), hi.min(n_hi));
    if ov_lo < ov_hi {
        dst[ov_lo - lo..ov_hi - lo].copy_from_slice(&nulls[ov_lo - n_lo..ov_hi - n_lo]);
    }
    let (m_lo, m_hi) = (lo.max(nn_lo), hi.min(nn_hi));
    if m_lo < m_hi {
        copy_nn(m_lo - nn_lo, &mut dst[m_lo - lo..m_hi - lo]);
    }
}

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

/// Runs `f(wid)` for every `wid in 0..workers`, striding by `active` so fallback executors
/// (`active < workers`) execute every logical task exactly once.
#[inline]
fn run_work(workers: usize, exec: &dyn Executor, f: impl Fn(usize) + Sync) {
    if workers <= 1 {
        f(0);
    } else {
        exec.run_parallel(workers, &|wid, active| {
            let (stride, mut w) = (active.max(1), wid);
            while w < workers {
                f(w);
                w += stride;
            }
        });
    }
}

fn prefix_sum_worker_hists(
    workers: usize,
    hist_at: impl Fn(usize, usize) -> usize,
) -> ([usize; PART_K + 1], Vec<[usize; PART_K]>, usize) {
    let (mut starts, mut offs, mut acc) = ([0; PART_K + 1], vec![[0; PART_K]; workers], 0usize);
    for b in 0..PART_K {
        starts[b] = acc;
        for (w, row) in offs.iter_mut().enumerate() {
            row[b] = acc;
            acc += hist_at(w, b);
        }
    }
    starts[PART_K] = acc;
    (starts, offs, acc)
}

/// Onesweep-style single-pass fused `BYTES`-byte histogram + bit-skipping LSD radix sort over
/// `entries`, reusing `scratch` across buckets.
fn radix_sort_lsd<E: Copy + Default, const BYTES: usize>(
    entries: &mut [E],
    scratch: &mut Vec<E>,
    scratch_res: Option<&mut MemoryReservation>,
    base_shift: usize,
    key_of: impl Fn(E) -> u64,
) -> Result<(), EngineError> {
    let n = entries.len();
    if n <= 1 {
        return Ok(());
    }
    assert!(
        n <= u32::MAX as usize,
        "radix_sort_lsd length exceeds u32::MAX"
    );
    if n < RADIX_THRESHOLD {
        entries.sort_unstable_by_key(|&e| key_of(e) >> base_shift);
        return Ok(());
    }
    let mut counts = [[0u32; 256]; BYTES];
    for &e in entries.iter() {
        let k = key_of(e) >> base_shift;
        for (bi, h) in counts.iter_mut().enumerate() {
            h[((k >> (bi * 8)) & 0xff) as usize] += 1;
        }
    }
    let first = key_of(entries[0]) >> base_shift;
    let mut active_mask = 0u8;
    for (bi, h) in counts.iter().enumerate() {
        if h[((first >> (bi * 8)) & 0xff) as usize] as usize != n {
            active_mask |= 1u8 << bi;
        }
    }
    if active_mask == 0 {
        return Ok(());
    }
    if scratch.len() < n {
        if let Some(res) = scratch_res {
            res.set_usage(n.saturating_mul(core::mem::size_of::<E>()))?;
        }
        scratch
            .try_reserve(n - scratch.len())
            .map_err(|_| EngineError::OutOfMemory)?;
        scratch.resize(n, E::default());
    }
    let buf = &mut scratch[..n];
    let mut src_is_entries = true;
    for (bi, h) in counts.iter().enumerate() {
        if (active_mask & (1u8 << bi)) == 0 {
            continue;
        }
        let shift = base_shift + bi * 8;
        let (src, dst) = if src_is_entries {
            (&*entries, &mut *buf)
        } else {
            (&*buf, &mut *entries)
        };
        let (mut offs, mut acc) = ([0usize; 256], 0usize);
        for b in 0..256 {
            offs[b] = acc;
            acc += h[b] as usize;
        }
        for &item in src {
            let bucket = ((key_of(item) >> shift) & 0xff) as usize;
            let pos = offs[bucket];
            // SAFETY: `pos < n` because `n <= u32::MAX`, `offs` is the prefix sum of `h`, `sum(h) == n`.
            unsafe { *dst.get_unchecked_mut(pos) = item };
            offs[bucket] = pos + 1;
        }
        src_is_entries = !src_is_entries;
    }
    if !src_is_entries {
        entries.copy_from_slice(buf);
    }
    Ok(())
}

#[inline]
fn flat_kind(col: &ColumnVector<'_>, unwrap_dict: bool) -> Option<PrimaryFlatKind> {
    match &col.data {
        ColumnData::FlatI64(_) => Some(PrimaryFlatKind::I64),
        ColumnData::FlatU64(_) => Some(PrimaryFlatKind::U64),
        ColumnData::FlatI32(_) => Some(PrimaryFlatKind::I32),
        ColumnData::FlatF64(_) => Some(PrimaryFlatKind::F64),
        ColumnData::FlatBool(_) => Some(PrimaryFlatKind::Bool),
        ColumnData::Dictionary { values, .. } if unwrap_dict => flat_kind(values, true),
        _ => None,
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
        (u64::from(((lo >> 32) as u32).swap_bytes()) << 32) | u64::from((hi as u32).swap_bytes())
    } else {
        u64::from_be_bytes(sv.as_bytes(bufs)[..8].try_into().unwrap())
    }
}

#[inline]
fn try_encode_key(
    col: &ColumnVector<'_>,
    row: usize,
    desc: bool,
    mode: CmpMode,
    is_str: bool,
) -> Option<u64> {
    if let ColumnData::Dictionary { keys, values } = &col.data {
        return try_encode_key(values, keys.get(row), desc, mode, is_str);
    }
    let raw = if is_str {
        let ColumnData::StringView { views, buffers } = &col.data else {
            return None;
        };
        encode_sv_prefix_be(views[row], buffers)
    } else {
        dispatch_sortable_flat!(&col.data, mode, |v, key_fn| key_fn(v[row]), _ => return None)
    };
    Some(if desc { !raw } else { raw })
}

#[inline]
fn is_col_range_sorted(
    col: &ColumnVector<'_>,
    range: core::ops::Range<usize>,
    desc: bool,
    mode: CmpMode,
) -> bool {
    dispatch_sortable_flat!(
        &col.data,
        mode,
        |v, kf| if desc { v[range].windows(2).all(|w| kf(w[0]) >= kf(w[1])) } else { v[range].windows(2).all(|w| kf(w[0]) <= kf(w[1])) },
        _ => false
    )
}

/// Parallel O(N / P) already-sorted check for a single dense batch.
pub(crate) fn is_dense_sorted_parallel(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
) -> bool {
    is_batches_sorted(
        core::slice::from_ref(batch),
        batch.len(),
        keys,
        cmp_mode,
        exec,
    )
}

fn is_batches_sorted(
    batches: &[VectorBatch<'_>],
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
) -> bool {
    if total_rows <= 1 || keys.is_empty() {
        return true;
    }
    if keys.len() != 1 {
        return false;
    }
    let (col_idx, desc) = (keys[0].col, keys[0].descending);
    let ne: Vec<&VectorBatch<'_>> = batches.iter().filter(|b| !b.is_empty()).collect();
    let Some(&first) = ne.first() else {
        return true;
    };
    let (fkind, fty) = (
        flat_kind(&first.columns[col_idx], false),
        &first.columns[col_idx].logical_type,
    );
    if fkind.is_none()
        || !ne.iter().all(|b| {
            let c = &b.columns[col_idx];
            b.sel.is_none()
                && c.is_fast_all_valid()
                && c.logical_type == *fty
                && flat_kind(c, false) == fkind
        })
        || !is_col_range_sorted(
            &first.columns[col_idx],
            0..first.raw_len.min(64),
            desc,
            cmp_mode,
        )
    {
        return false;
    }
    let sorted = AtomicBool::new(true);
    let par = total_rows >= PARALLEL_SORT_THRESHOLD && exec.parallelism() > 1;
    if ne.len() == 1 {
        let n = first.raw_len;
        let workers = if par {
            exec.parallelism().min(n / 16_384).max(1)
        } else {
            1
        };
        let c_sz = n.div_ceil(workers);
        run_work(workers, exec, |wid| {
            let lo = wid * c_sz;
            if lo < n
                && sorted.load(AtomicOrdering::Relaxed)
                && !is_col_range_sorted(
                    &first.columns[col_idx],
                    lo..(lo + c_sz + 1).min(n),
                    desc,
                    cmp_mode,
                )
            {
                sorted.store(false, AtomicOrdering::Relaxed);
            }
        });
    } else {
        let workers = if par && ne.len() >= 4 {
            exec.parallelism().min(ne.len()).max(1)
        } else {
            1
        };
        let chunk = ne.len().div_ceil(workers);
        run_work(workers, exec, |wid| {
            let lo = wid * chunk;
            if lo >= ne.len() || !sorted.load(AtomicOrdering::Relaxed) {
                return;
            }
            for i in lo..(lo + chunk).min(ne.len()) {
                let b = ne[i];
                let ok = is_col_range_sorted(&b.columns[col_idx], 0..b.raw_len, desc, cmp_mode)
                    && (i + 1 == ne.len()
                        || try_encode_key(
                            &b.columns[col_idx],
                            b.raw_len - 1,
                            desc,
                            cmp_mode,
                            false,
                        ) <= try_encode_key(
                            &ne[i + 1].columns[col_idx],
                            0,
                            desc,
                            cmp_mode,
                            false,
                        ));
                if !ok {
                    sorted.store(false, AtomicOrdering::Relaxed);
                    return;
                }
            }
        });
    }
    sorted.load(AtomicOrdering::Relaxed)
}

#[inline(always)]
fn cmp_packed_rows(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    a: u32,
    b: u32,
    keys: &[SortKey],
    mode: CmpMode,
) -> core::cmp::Ordering {
    let ((ba, pa), (bb, pb)) = (codec.decode(a), codec.decode(b));
    cmp_batch_rows(&batches[ba], pa, &batches[bb], pb, keys, mode)
}

#[inline]
fn tie_break_fixed<E: Copy>(
    slice: &mut [E],
    key_of: impl Fn(E) -> u64,
    row_of: impl Fn(E) -> u32,
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    rest_keys: &[SortKey],
    mode: CmpMode,
) {
    if rest_keys.is_empty() {
        return;
    }
    let mut i = 0;
    while i < slice.len() {
        let (k0, mut j) = (key_of(slice[i]), i + 1);
        while j < slice.len() && key_of(slice[j]) == k0 {
            j += 1;
        }
        if j - i > 1 {
            slice[i..j].sort_unstable_by(|&a, &b| {
                cmp_packed_rows(batches, codec, row_of(a), row_of(b), rest_keys, mode)
            });
        }
        i = j;
    }
}

#[inline]
fn tie_break_entries12(
    slice: &mut [SortEntry12],
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    keys: &[SortKey],
    is_string: bool,
    desc: bool,
    mode: CmpMode,
) {
    if !is_string {
        tie_break_fixed(
            slice,
            SortEntry12::key,
            SortEntry12::row,
            batches,
            codec,
            &keys[1..],
            mode,
        );
        return;
    }
    let (col_idx, rest_keys) = (keys[0].col, &keys[1..]);
    let mut i = 0;
    while i < slice.len() {
        let (k0, mut j) = (slice[i].key(), i + 1);
        while j < slice.len() && slice[j].key() == k0 {
            j += 1;
        }
        if j - i > 1 {
            let (b0, p0) = codec.decode(slice[i].row());
            let same_inl = rest_keys.is_empty()
                && matches!(&batches[b0].columns[col_idx].data, ColumnData::StringView { views, .. }
                if views[p0].is_inline() && slice[i + 1..j].iter().all(|&e| {
                    let (bi, pi) = codec.decode(e.row());
                    matches!(&batches[bi].columns[col_idx].data, ColumnData::StringView { views: v, .. }
                        if v[pi].words_u64() == views[p0].words_u64())
                }));
            if !same_inl {
                slice[i..j].sort_unstable_by(|&a, &b| {
                    let ((ba, pa), (bb, pb)) = (codec.decode(a.row()), codec.decode(b.row()));
                    if rest_keys.is_empty()
                        && let (
                            ColumnData::StringView {
                                views: va,
                                buffers: bufa,
                            },
                            ColumnData::StringView {
                                views: vb,
                                buffers: bufb,
                            },
                        ) = (
                            &batches[ba].columns[col_idx].data,
                            &batches[bb].columns[col_idx].data,
                        )
                    {
                        let ord = va[pa].cmp_with_buffers(&vb[pb], bufa, bufb);
                        return if desc { ord.reverse() } else { ord };
                    }
                    cmp_batch_rows(&batches[ba], pa, &batches[bb], pb, keys, mode)
                });
            }
        }
        i = j;
    }
}

fn eytzinger_from_sorted(sorted: &[u64]) -> [u64; PART_K] {
    fn fill(sp: &[u64], tree: &mut [u64; PART_K], idx: usize, pos: &mut usize) {
        if idx < PART_K {
            fill(sp, tree, idx << 1, pos);
            tree[idx] = sp[*pos];
            *pos += 1;
            fill(sp, tree, (idx << 1) | 1, pos);
        }
    }
    if sorted.is_empty() {
        return [u64::MAX; PART_K];
    }
    let mut sp = [0u64; PART_K - 1];
    for (i, s) in sp.iter_mut().enumerate() {
        *s = sorted[((i + 1) * sorted.len()) / PART_K];
    }
    let (mut tree, mut pos) = ([0u64; PART_K], 0);
    fill(&sp, &mut tree, 1, &mut pos);
    tree
}

#[inline(always)]
fn classify_eytzinger(tree: &[u64; PART_K], k: u64) -> usize {
    let mut i = 1usize;
    for _ in 0..PART_LOG_K {
        // SAFETY: `i` starts at 1 and doubles each step for `PART_LOG_K` iterations, so `i < PART_K`.
        i = (i << 1) + usize::from(k > unsafe { *tree.get_unchecked(i) });
    }
    i - PART_K
}

#[inline(always)]
fn classify_eytzinger_4(tree: &[u64; PART_K], ks: [u64; 4]) -> [usize; 4] {
    let (mut i0, mut i1, mut i2, mut i3) = (1, 1, 1, 1);
    for _ in 0..PART_LOG_K {
        // SAFETY: Each `i*` starts at 1 and doubles each step for `PART_LOG_K` iterations, so `< PART_K`.
        unsafe {
            i0 = (i0 << 1) + usize::from(ks[0] > *tree.get_unchecked(i0));
            i1 = (i1 << 1) + usize::from(ks[1] > *tree.get_unchecked(i1));
            i2 = (i2 << 1) + usize::from(ks[2] > *tree.get_unchecked(i2));
            i3 = (i3 << 1) + usize::from(ks[3] > *tree.get_unchecked(i3));
        }
    }
    [i0 - PART_K, i1 - PART_K, i2 - PART_K, i3 - PART_K]
}

#[inline(always)]
fn classify_linear(base: u64, shift: u32, k: u64) -> usize {
    (k.saturating_sub(base) >> shift).min((PART_K - 1) as u64) as usize
}

#[allow(clippy::large_enum_variant)]
enum Partitioner {
    Linear { base: u64, shift: u32 },
    Eytzinger([u64; PART_K]),
}

impl Partitioner {
    fn from_samples(mut samples: Vec<u64>) -> Self {
        if samples.is_empty() {
            return Self::Eytzinger([u64::MAX; PART_K]);
        }
        samples.sort_unstable();
        let (s_min, s_max) = (samples[0], samples[samples.len() - 1]);
        let span = s_max - s_min;
        if span > 0 {
            let shift = (63 - span.leading_zeros()).saturating_sub(PART_LOG_K - 1);
            let mut counts = [0usize; PART_K];
            for &s in &samples {
                counts[classify_linear(s_min, shift, s)] += 1;
            }
            if counts.iter().copied().max().unwrap_or(0) <= (samples.len() / 32).max(1) {
                return Self::Linear { base: s_min, shift };
            }
        }
        Self::Eytzinger(eytzinger_from_sorted(&samples))
    }

    #[inline(always)]
    fn classify1(&self, k: u64) -> usize {
        match self {
            Self::Linear { base, shift } => classify_linear(*base, *shift, k),
            Self::Eytzinger(tree) => classify_eytzinger(tree, k),
        }
    }
}

macro_rules! dispatch_partitioner {
    ($part:expr, |$c1:ident, $c4:ident| $body:expr) => {
        match $part {
            Partitioner::Linear { base, shift } => {
                let (base, shift) = (*base, *shift);
                let $c1 = move |k: u64| classify_linear(base, shift, k);
                let $c4 = move |ks: [u64; 4]| {
                    [
                        classify_linear(base, shift, ks[0]),
                        classify_linear(base, shift, ks[1]),
                        classify_linear(base, shift, ks[2]),
                        classify_linear(base, shift, ks[3]),
                    ]
                };
                $body
            }
            Partitioner::Eytzinger(tree) => {
                let $c1 = |k: u64| classify_eytzinger(tree, k);
                let $c4 = |ks: [u64; 4]| classify_eytzinger_4(tree, ks);
                $body
            }
        }
    };
}

#[inline]
fn for_each_batch_range(
    batches: &[VectorBatch<'_>],
    batch_prefix: &[usize],
    g_lo: usize,
    g_hi: usize,
    mut f: impl FnMut(usize, &VectorBatch<'_>, usize, usize),
) {
    if g_lo >= g_hi {
        return;
    }
    let (mut bi, mut cur) = (
        batch_prefix
            .partition_point(|&p| p <= g_lo)
            .saturating_sub(1),
        g_lo,
    );
    while cur < g_hi && bi < batches.len() {
        let (b_start, b_len) = (batch_prefix[bi], batches[bi].len());
        if b_len > 0 {
            let (l_lo, l_hi) = (cur - b_start, (g_hi - b_start).min(b_len));
            if l_lo < l_hi {
                f(bi, &batches[bi], l_lo, l_hi);
                cur += l_hi - l_lo;
            }
        }
        bi += 1;
    }
}

#[inline(always)]
fn visit_chunks4<T: Copy, S>(
    slice: &[T],
    lo: usize,
    flip: u64,
    state: &mut S,
    mut enc: impl FnMut(T) -> u64,
    mut on4: impl FnMut(&mut S, [u64; 4], usize),
    mut on1: impl FnMut(&mut S, u64, usize),
) {
    let (chunks, rem) = slice.as_chunks::<4>();
    let mut phys = lo;
    for &[v0, v1, v2, v3] in chunks {
        on4(
            state,
            [
                enc(v0) ^ flip,
                enc(v1) ^ flip,
                enc(v2) ^ flip,
                enc(v3) ^ flip,
            ],
            phys,
        );
        phys += 4;
    }
    for &v in rem {
        on1(state, enc(v) ^ flip, phys);
        phys += 1;
    }
}

#[derive(Clone, Copy)]
struct KeySpec {
    col_idx: usize,
    desc: bool,
    cmp_mode: CmpMode,
    is_string: bool,
}

impl KeySpec {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn visit_fast_4<S>(
        self,
        b: &VectorBatch<'_>,
        lo: usize,
        hi: usize,
        f64_sp: Option<&mut bool>,
        st: &mut S,
        on4: impl FnMut(&mut S, [u64; 4], usize),
        on1: impl FnMut(&mut S, u64, usize),
    ) -> bool {
        let col = &b.columns[self.col_idx];
        if b.sel.is_some() || !col.is_fast_all_valid() {
            return false;
        }
        let flip = if self.desc { u64::MAX } else { 0 };
        if self.is_string {
            let ColumnData::StringView { views, buffers } = &col.data else {
                return false;
            };
            visit_chunks4(
                &views[lo..hi],
                lo,
                flip,
                st,
                |sv| encode_sv_prefix_be(sv, buffers),
                on4,
                on1,
            );
            return true;
        }
        if let (ColumnData::FlatF64(vals), Some(sp_out)) = (&col.data, f64_sp) {
            let (kf, nan_raw) = match self.cmp_mode {
                CmpMode::Sql3vl => (f64_to_minmax_u64 as fn(f64) -> u64, u64::MAX),
                CmpMode::JqTotalOrder => (f64_to_sortable_u64 as fn(f64) -> u64, 0),
            };
            let mut sp = *sp_out;
            visit_chunks4(
                &vals[lo..hi],
                lo,
                flip,
                st,
                |v| {
                    let k = kf(v);
                    sp |= (v.to_bits() == 0x8000_0000_0000_0000) | (k == nan_raw);
                    k
                },
                on4,
                on1,
            );
            *sp_out = sp;
            return true;
        }
        dispatch_sortable_flat!(&col.data, self.cmp_mode, |vals, kf| {
            visit_chunks4(&vals[lo..hi], lo, flip, st, kf, on4, on1);
            true
        }, _ => false)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn visit_slow(
        self,
        b: &VectorBatch<'_>,
        bi: usize,
        lo: usize,
        hi: usize,
        codec: RowAddrCodec,
        mut f64_sp: Option<&mut bool>,
        mut on_null: impl FnMut(u32),
        mut on_key: impl FnMut(u64, u32),
    ) {
        let (col, sel) = (&b.columns[self.col_idx], b.sel.as_deref());
        let f64_vals = if !self.is_string && f64_sp.is_some() {
            match &col.data {
                ColumnData::FlatF64(v) => Some(v.as_slice()),
                _ => None,
            }
        } else {
            None
        };
        for local in lo..hi {
            let phys = sel.map_or(local, |s| s[local] as usize);
            let id = codec.encode(bi, phys);
            if col_row_is_null(col, phys) {
                on_null(id);
            } else {
                if let (Some(vals), Some(sp)) = (f64_vals, f64_sp.as_deref_mut()) {
                    let v = vals[phys];
                    if v.to_bits() == 0x8000_0000_0000_0000 || v.is_nan() {
                        *sp = true;
                    }
                }
                if let Some(k) = try_encode_key(col, phys, self.desc, self.cmp_mode, self.is_string)
                {
                    on_key(k, id);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WorkerPass1Stats {
    hist: [usize; PART_K],
    nulls: usize,
    min_k: u64,
    max_k: u64,
    f64_special: bool,
}

impl Default for WorkerPass1Stats {
    fn default() -> Self {
        Self {
            hist: [0; PART_K],
            nulls: 0,
            min_k: u64::MAX,
            max_k: 0,
            f64_special: false,
        }
    }
}

struct PartitionCtx<'a> {
    batches: &'a [VectorBatch<'a>],
    batch_prefix: &'a [usize],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &'a [SortKey],
    spec: KeySpec,
    part: &'a Partitioner,
    workers: usize,
    budget: Option<&'a BudgetPool>,
    exec: &'a dyn Executor,
}

struct ScatterPlan {
    bucket_starts: [usize; PART_K + 1],
    worker_offsets: Vec<[usize; PART_K]>,
    worker_null_offs: Vec<usize>,
    total_nn: usize,
    total_nulls: usize,
    all_keys_equal: bool,
}

fn sample_batches_partitioner(
    batches: &[VectorBatch<'_>],
    batch_prefix: &[usize],
    total_rows: usize,
    spec: KeySpec,
) -> Partitioner {
    let step = (total_rows / SAMPLE_SIZE).max(1);
    let mut samples = Vec::with_capacity(SAMPLE_SIZE.min(total_rows));
    let (mut bi, mut g) = (0, 0);
    while g < total_rows && samples.len() < SAMPLE_SIZE {
        while bi + 1 < batches.len() && batch_prefix[bi + 1] <= g {
            bi += 1;
        }
        let b = &batches[bi];
        let local = g - batch_prefix[bi];
        let phys = b.sel.as_ref().map_or(local, |s| s[local] as usize);
        let col = &b.columns[spec.col_idx];
        if !col_row_is_null(col, phys)
            && let Some(k) = try_encode_key(col, phys, spec.desc, spec.cmp_mode, spec.is_string)
        {
            samples.push(k);
        }
        g += step;
    }
    Partitioner::from_samples(samples)
}

fn subpartition_oversized_bucket<E: Copy + Send + Sync>(
    bucket: &mut [E],
    base_lo: usize,
    workers: usize,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    key_of: impl Fn(E) -> u64 + Sync,
    out_ranges: &mut Vec<(usize, usize)>,
) -> Result<(), EngineError> {
    let (m, k0, chunk) = (
        bucket.len(),
        key_of(bucket[0]),
        bucket.len().div_ceil(workers),
    );
    let all_equal = AtomicBool::new(true);
    run_work(workers, exec, |wid| {
        let lo = wid * chunk;
        if lo < m
            && all_equal.load(AtomicOrdering::Relaxed)
            && bucket[lo..(lo + chunk).min(m)]
                .iter()
                .any(|&e| key_of(e) != k0)
        {
            all_equal.store(false, AtomicOrdering::Relaxed);
        }
    });
    if all_equal.load(AtomicOrdering::Relaxed) {
        out_ranges.push((base_lo, m));
        return Ok(());
    }
    let mut samples: Vec<u64> = (0..m)
        .step_by((m / SAMPLE_SIZE).max(1))
        .take(SAMPLE_SIZE)
        .map(|i| key_of(bucket[i]))
        .collect();
    samples.sort_unstable();
    let tree = eytzinger_from_sorted(&samples);

    let mut worker_hists = vec![[0usize; PART_K]; workers];
    {
        let hview = DisjointBuf::from_slice(&mut worker_hists);
        run_work(workers, exec, |wid| {
            let lo = wid * chunk;
            if lo < m {
                let mut h = [0usize; PART_K];
                for &e in &bucket[lo..(lo + chunk).min(m)] {
                    h[classify_eytzinger(&tree, key_of(e))] += 1;
                }
                // SAFETY: `wid` is unique per logical task in `0..workers`.
                unsafe { *hview.get_mut(wid) = h };
            }
        });
    }
    let (starts, worker_offs, acc) = prefix_sum_worker_hists(workers, |w, b| worker_hists[w][b]);
    debug_assert_eq!(acc, m);

    let _tmp_res = budget
        .map(|p| p.reserve(m.saturating_mul(core::mem::size_of::<E>())))
        .transpose()?;
    let mut tmp: Vec<E> = try_vec_with_capacity(m)?;
    {
        let tview = DisjointBuf::from_slice(&mut tmp.spare_capacity_mut()[..m]);
        run_work(workers, exec, |wid| {
            let lo = wid * chunk;
            if lo < m {
                let mut offs = worker_offs[wid];
                for &e in &bucket[lo..(lo + chunk).min(m)] {
                    let b = classify_eytzinger(&tree, key_of(e));
                    let pos = offs[b];
                    offs[b] = pos + 1;
                    // SAFETY: Worker-bucket ranges are strictly disjoint across logical workers.
                    unsafe { tview.get_mut(pos).write(e) };
                }
            }
        });
    }
    // SAFETY: Every slot in `0..m` was initialized exactly once.
    unsafe { tmp.set_len(m) };
    {
        let bview = DisjointBuf::from_slice(bucket);
        run_work(workers, exec, |wid| {
            let lo = wid * chunk;
            if lo < m {
                let hi = (lo + chunk).min(m);
                // SAFETY: `[lo..hi]` are strictly disjoint across logical workers.
                unsafe { bview.slice_mut(lo, hi - lo) }.copy_from_slice(&tmp[lo..hi]);
            }
        });
    }
    for b in 0..PART_K {
        let len = starts[b + 1] - starts[b];
        if len > 1 {
            out_ranges.push((base_lo + starts[b], len));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sort_partitioned_buckets<E: Copy + Default + Send + Sync, const BYTES: usize>(
    partitioned: &mut [E],
    bucket_starts: &[usize; PART_K + 1],
    workers: usize,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    base_shift: usize,
    key_of: impl Fn(E) -> u64 + Sync,
    tie_break: impl Fn(&mut [E]) + Sync,
) -> Result<(), EngineError> {
    let skew_limit = (partitioned.len() / (workers * 2).max(1)).max(262_144);
    let mut worklist = Vec::with_capacity(PART_K);
    for b in 0..PART_K {
        let (lo, len) = (bucket_starts[b], bucket_starts[b + 1] - bucket_starts[b]);
        if len <= 1 {
            continue;
        }
        if workers > 1 && len > skew_limit {
            subpartition_oversized_bucket(
                &mut partitioned[lo..lo + len],
                lo,
                workers,
                budget,
                exec,
                |e| key_of(e) >> base_shift,
                &mut worklist,
            )?;
        } else {
            worklist.push((lo, len));
        }
    }
    worklist.sort_unstable_by_key(|b| core::cmp::Reverse(b.1));

    let (next_bucket, oom) = (AtomicUsize::new(0), AtomicBool::new(false));
    let part_view = DisjointBuf::from_slice(partitioned);
    run_work(workers, exec, |_wid| {
        let (mut scratch, mut scratch_res) =
            (Vec::new(), budget.map(|p| p.register_reservation(0)));
        while !oom.load(AtomicOrdering::Relaxed) {
            let idx = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
            if idx >= worklist.len() {
                break;
            }
            let (lo, len) = worklist[idx];
            // SAFETY: Every `(lo, len)` in `worklist` is strictly disjoint and claimed at most once.
            let bucket = unsafe { part_view.slice_mut(lo, len) };
            if radix_sort_lsd::<E, BYTES>(
                bucket,
                &mut scratch,
                scratch_res.as_mut(),
                base_shift,
                &key_of,
            )
            .is_err()
            {
                oom.store(true, AtomicOrdering::Relaxed);
                break;
            }
            tie_break(bucket);
        }
    });
    if oom.load(AtomicOrdering::Relaxed) {
        Err(EngineError::OutOfMemory)
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn parallel_psrs_batches(
    batches: &[VectorBatch<'_>],
    batch_prefix: &[usize],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    workers: usize,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
) -> Result<(Vec<u32>, Option<MemoryReservation>), EngineError> {
    let (p, chunk) = (workers.max(2), total_rows.div_ceil(workers.max(2)));
    let id_bytes = total_rows.saturating_mul(core::mem::size_of::<u32>());
    let local_res = budget.map(|pool| pool.reserve(id_bytes)).transpose()?;
    let mut local_sorted: Vec<Vec<u32>> = (0..p).map(|_| Vec::new()).collect();
    let oom = AtomicBool::new(false);
    {
        let local_view = DisjointBuf::from_slice(&mut local_sorted);
        run_work(p, exec, |wid| {
            let g_lo = wid * chunk;
            if g_lo >= total_rows || oom.load(AtomicOrdering::Relaxed) {
                return;
            }
            let g_hi = (g_lo + chunk).min(total_rows);
            let Ok(mut v) = try_vec_with_capacity(g_hi - g_lo) else {
                oom.store(true, AtomicOrdering::Relaxed);
                return;
            };
            for_each_batch_range(batches, batch_prefix, g_lo, g_hi, |bi, b, l_lo, l_hi| {
                if let Some(sel) = b.sel.as_deref() {
                    v.extend(
                        sel[l_lo..l_hi]
                            .iter()
                            .map(|&r| codec.encode(bi, r as usize)),
                    );
                } else {
                    v.extend((l_lo..l_hi).map(|r| codec.encode(bi, r)));
                }
            });
            v.sort_unstable_by(|&a, &b| cmp_packed_rows(batches, codec, a, b, keys, cmp_mode));
            // SAFETY: `wid` is unique per logical task in `0..p`.
            unsafe { *local_view.get_mut(wid) = v };
        });
    }
    if oom.load(AtomicOrdering::Relaxed) {
        return Err(EngineError::OutOfMemory);
    }

    let mut samples = Vec::with_capacity(p * p);
    for v in &local_sorted {
        if !v.is_empty() {
            let step = (v.len() / p).max(1);
            samples.extend((0..p).map(|s| v[(s * step).min(v.len() - 1)]));
        }
    }
    samples.sort_unstable_by(|&a, &b| cmp_packed_rows(batches, codec, a, b, keys, cmp_mode));
    let splitters: Vec<u32> = if samples.len() >= p {
        (1..p).map(|i| samples[(i * samples.len()) / p]).collect()
    } else {
        Vec::new()
    };

    let num_parts = splitters.len() + 1;
    let cuts: Vec<Vec<usize>> = local_sorted
        .iter()
        .map(|v| {
            let mut c = Vec::with_capacity(num_parts + 1);
            c.push(0);
            for &sp in &splitters {
                c.push(v.partition_point(|&row| {
                    cmp_packed_rows(batches, codec, row, sp, keys, cmp_mode)
                        != core::cmp::Ordering::Greater
                }));
            }
            c.push(v.len());
            c
        })
        .collect();
    let mut part_starts = vec![0usize; num_parts + 1];
    for part in 0..num_parts {
        part_starts[part + 1] = part_starts[part]
            + (0..p)
                .map(|w| cuts[w][part + 1] - cuts[w][part])
                .sum::<usize>();
    }

    let out_res = budget.map(|pool| pool.reserve(id_bytes)).transpose()?;
    let mut out = try_vec_with_capacity(total_rows)?;
    out.resize(total_rows, 0);
    {
        let out_view = DisjointBuf::from_slice(&mut out);
        run_work(num_parts, exec, |part| {
            let (dst_lo, dst_len) = (part_starts[part], part_starts[part + 1] - part_starts[part]);
            if dst_len == 0 {
                return;
            }
            // SAFETY: `[part_starts[part]..part_starts[part + 1]]` are strictly disjoint per `part`.
            let dst = unsafe { out_view.slice_mut(dst_lo, dst_len) };
            let mut off = 0;
            for w in 0..p {
                let seg = &local_sorted[w][cuts[w][part]..cuts[w][part + 1]];
                dst[off..off + seg.len()].copy_from_slice(seg);
                off += seg.len();
            }
            dst.sort_unstable_by(|&a, &b| cmp_packed_rows(batches, codec, a, b, keys, cmp_mode));
        });
    }
    drop((local_sorted, local_res));
    Ok((out, out_res))
}

type ScatterOut<E> = (Vec<E>, Vec<u32>, Option<MemoryReservation>);

fn scatter_and_sort<E: Copy + Default + Send + Sync, const BYTES: usize>(
    ctx: &PartitionCtx<'_>,
    plan: &ScatterPlan,
    base_shift: usize,
    make_entry: impl Fn(u64, u32) -> E + Sync,
    key_of: impl Fn(E) -> u64 + Sync,
    tie_break: impl Fn(&mut [E]) + Sync,
) -> Result<ScatterOut<E>, EngineError> {
    let part_bytes = plan
        .total_nn
        .saturating_mul(core::mem::size_of::<E>())
        .saturating_add(plan.total_nulls.saturating_mul(core::mem::size_of::<u32>()));
    let res = ctx.budget.map(|p| p.reserve(part_bytes)).transpose()?;
    let chunk = ctx.total_rows.div_ceil(ctx.workers);
    let mut partitioned: Vec<E> = try_vec_with_capacity(plan.total_nn)?;
    let mut nulls: Vec<u32> = try_vec_with_capacity(plan.total_nulls)?;
    {
        let part_view =
            DisjointBuf::from_slice(&mut partitioned.spare_capacity_mut()[..plan.total_nn]);
        let null_view = (plan.total_nulls > 0)
            .then(|| DisjointBuf::from_slice(&mut nulls.spare_capacity_mut()[..plan.total_nulls]));
        run_work(ctx.workers, ctx.exec, |wid| {
            let g_lo = wid * chunk;
            if g_lo >= ctx.total_rows {
                return;
            }
            let (g_hi, mut offs, mut n_off) = (
                (g_lo + chunk).min(ctx.total_rows),
                plan.worker_offsets[wid],
                plan.worker_null_offs[wid],
            );
            for_each_batch_range(
                ctx.batches,
                ctx.batch_prefix,
                g_lo,
                g_hi,
                |bi, b, lo, hi| {
                    let handled = dispatch_partitioner!(ctx.part, |c1, c4| {
                        ctx.spec.visit_fast_4(
                            b,
                            lo,
                            hi,
                            None,
                            &mut offs,
                            |offs, ks, phys| {
                                let bs = c4(ks);
                                for j in 0..4 {
                                    let pos = offs[bs[j]];
                                    offs[bs[j]] = pos + 1;
                                    // SAFETY: Worker-bucket ranges are strictly disjoint across logical workers.
                                    unsafe {
                                        part_view.get_mut(pos).write(make_entry(
                                            ks[j],
                                            ctx.codec.encode(bi, phys + j),
                                        ))
                                    };
                                }
                            },
                            |offs, k, phys| {
                                let b_idx = c1(k);
                                let pos = offs[b_idx];
                                offs[b_idx] = pos + 1;
                                // SAFETY: Worker-bucket ranges are strictly disjoint across logical workers.
                                unsafe {
                                    part_view
                                        .get_mut(pos)
                                        .write(make_entry(k, ctx.codec.encode(bi, phys)))
                                };
                            },
                        )
                    });
                    if !handled {
                        ctx.spec.visit_slow(
                            b,
                            bi,
                            lo,
                            hi,
                            ctx.codec,
                            None,
                            |id| {
                                if let Some(nv) = null_view.as_ref() {
                                    let pos = n_off;
                                    n_off = pos + 1;
                                    // SAFETY: Per-worker null ranges are strictly disjoint.
                                    unsafe { nv.get_mut(pos).write(id) };
                                }
                            },
                            |k, id| {
                                let b_idx = ctx.part.classify1(k);
                                let pos = offs[b_idx];
                                offs[b_idx] = pos + 1;
                                // SAFETY: Worker-bucket ranges are strictly disjoint across logical workers.
                                unsafe { part_view.get_mut(pos).write(make_entry(k, id)) };
                            },
                        );
                    }
                },
            );
        });
    }
    // SAFETY: Every slot in `0..total_nn` and `0..total_nulls` was initialized exactly once.
    unsafe {
        partitioned.set_len(plan.total_nn);
        nulls.set_len(plan.total_nulls);
    }
    if plan.total_nn > 1 {
        if plan.all_keys_equal {
            tie_break(&mut partitioned);
        } else {
            sort_partitioned_buckets::<E, BYTES>(
                &mut partitioned,
                &plan.bucket_starts,
                ctx.workers,
                ctx.budget,
                ctx.exec,
                base_shift,
                key_of,
                tie_break,
            )?;
        }
    }
    let rest_keys = &ctx.keys[1..];
    if !rest_keys.is_empty() && nulls.len() > 1 {
        nulls.sort_unstable_by(|&a, &b| {
            cmp_packed_rows(ctx.batches, ctx.codec, a, b, rest_keys, ctx.spec.cmp_mode)
        });
    }
    Ok((partitioned, nulls, res))
}

/// Direct multi-batch quantile-partitioned sort returning [`SortedRows`] without concatenating
/// input batches or materializing intermediate buffers.
pub(super) fn sort_batches_rows(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
) -> Result<SortedRows, EngineError> {
    sort_batches_rows_with_threshold(
        batches,
        codec,
        total_rows,
        keys,
        cmp_mode,
        budget,
        exec,
        PARALLEL_SORT_THRESHOLD,
    )
}

#[allow(clippy::too_many_arguments)]
fn sort_batches_rows_with_threshold(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    min_partition: usize,
) -> Result<SortedRows, EngineError> {
    let Some(first_ne) = batches.iter().find(|b| !b.is_empty()) else {
        return Ok(SortedRows::Identity { total: 0 });
    };
    if total_rows > u32::MAX as usize {
        return Err(EngineError::Overflow);
    }
    check_sort_keys(keys, first_ne.columns.len())?;
    if total_rows <= 1
        || keys.is_empty()
        || is_batches_sorted(batches, total_rows, keys, cmp_mode, exec)
    {
        return Ok(SortedRows::Identity { total: total_rows });
    }

    let primary = &keys[0];
    let (col_idx, rest_keys, desc) = (primary.col, &keys[1..], primary.descending);
    let nulls_first = effective_nulls_first(primary, cmp_mode);
    let first_ty = &first_ne.columns[col_idx].logical_type;
    let first_flat = flat_kind(&first_ne.columns[col_idx], true);
    let all_ne = |pred: &dyn Fn(&VectorBatch<'_>) -> bool| {
        batches.iter().filter(|b| !b.is_empty()).all(pred)
    };
    let same_ty = all_ne(&|b| b.columns[col_idx].logical_type == *first_ty);
    let all_fixed = same_ty
        && first_flat.is_some()
        && all_ne(&|b| flat_kind(&b.columns[col_idx], true) == first_flat);
    let all_string =
        same_ty && !all_fixed && all_ne(&|b| supports_string_radix(&b.columns[col_idx]));

    if total_rows < min_partition {
        let (ids, _res) = sort_batches_small(
            batches, codec, total_rows, keys, cmp_mode, all_fixed, all_string, budget,
        )?;
        return Ok(SortedRows::Indices { ids, _res });
    }

    let mut batch_prefix = Vec::with_capacity(batches.len() + 1);
    let mut cur = 0;
    batch_prefix.push(0);
    for b in batches {
        cur += b.len();
        batch_prefix.push(cur);
    }
    let workers = if exec.parallelism() <= 1 {
        1
    } else {
        exec.parallelism()
            .min((total_rows / 4_096).max(2))
            .min(total_rows)
            .max(1)
    };
    if !all_fixed && !all_string {
        let (ids, _res) = if workers <= 1 {
            sort_batches_small(
                batches, codec, total_rows, keys, cmp_mode, false, false, budget,
            )?
        } else {
            parallel_psrs_batches(
                batches,
                &batch_prefix,
                codec,
                total_rows,
                keys,
                cmp_mode,
                workers,
                budget,
                exec,
            )?
        };
        return Ok(SortedRows::Indices { ids, _res });
    }

    let spec = KeySpec {
        col_idx,
        desc,
        cmp_mode,
        is_string: all_string,
    };
    let part = sample_batches_partitioner(batches, &batch_prefix, total_rows, spec);
    let ctx = PartitionCtx {
        batches,
        batch_prefix: &batch_prefix,
        codec,
        total_rows,
        keys,
        spec,
        part: &part,
        workers,
        budget,
        exec,
    };

    let chunk = total_rows.div_ceil(workers);
    let mut worker_stats = vec![WorkerPass1Stats::default(); workers];
    {
        let st_view = DisjointBuf::from_slice(&mut worker_stats);
        run_work(workers, exec, |wid| {
            let g_lo = wid * chunk;
            if g_lo >= total_rows {
                return;
            }
            let (g_hi, mut st) = ((g_lo + chunk).min(total_rows), WorkerPass1Stats::default());
            for_each_batch_range(batches, &batch_prefix, g_lo, g_hi, |bi, b, lo, hi| {
                let mut f64_sp = st.f64_special;
                let handled = dispatch_partitioner!(&part, |c1, c4| {
                    spec.visit_fast_4(
                        b,
                        lo,
                        hi,
                        Some(&mut f64_sp),
                        &mut st,
                        |st, ks, _| {
                            st.min_k = st.min_k.min(ks[0]).min(ks[1]).min(ks[2]).min(ks[3]);
                            st.max_k = st.max_k.max(ks[0]).max(ks[1]).max(ks[2]).max(ks[3]);
                            for b_idx in c4(ks) {
                                st.hist[b_idx] += 1;
                            }
                        },
                        |st, k, _| {
                            st.min_k = st.min_k.min(k);
                            st.max_k = st.max_k.max(k);
                            st.hist[c1(k)] += 1;
                        },
                    )
                });
                if !handled {
                    spec.visit_slow(
                        b,
                        bi,
                        lo,
                        hi,
                        codec,
                        Some(&mut f64_sp),
                        |_| st.nulls += 1,
                        |k, _| {
                            st.min_k = st.min_k.min(k);
                            st.max_k = st.max_k.max(k);
                            st.hist[part.classify1(k)] += 1;
                        },
                    );
                }
                st.f64_special = f64_sp;
            });
            // SAFETY: `wid` is unique per logical task in `0..workers`.
            unsafe { *st_view.get_mut(wid) = st };
        });
    }

    let (bucket_starts, worker_offsets, total_nn) =
        prefix_sum_worker_hists(workers, |w, b| worker_stats[w].hist[b]);
    let mut worker_null_offs = vec![0usize; workers];
    let (mut total_nulls, mut global_min, mut global_max, mut any_f64_special) =
        (0, u64::MAX, 0, false);
    for w in 0..workers {
        worker_null_offs[w] = total_nulls;
        total_nulls += worker_stats[w].nulls;
        global_min = global_min.min(worker_stats[w].min_k);
        global_max = global_max.max(worker_stats[w].max_k);
        any_f64_special |= worker_stats[w].f64_special;
    }

    let primary_reconstruct = (!spec.is_string && total_nulls == 0 && !any_f64_special)
        .then(|| {
            let k = flat_kind(&first_ne.columns[col_idx], false)?;
            all_ne(&|b| {
                let c = &b.columns[col_idx];
                c.is_fast_all_valid() && c.absent().is_none() && flat_kind(c, false) == Some(k)
            })
            .then_some(k)
        })
        .flatten();

    let plan = ScatterPlan {
        bucket_starts,
        worker_offsets,
        worker_null_offs,
        total_nn,
        total_nulls,
        all_keys_equal: global_min == global_max,
    };
    if !spec.is_string
        && total_nn > 0
        && global_max.saturating_sub(global_min) <= u64::from(u32::MAX)
    {
        let min_key = global_min;
        let (entries, nulls, _res) = scatter_and_sort::<u64, 4>(
            &ctx,
            &plan,
            32,
            |k, id| ((k - min_key) << 32) | u64::from(id),
            |e| e,
            |bucket| {
                tie_break_fixed(
                    bucket,
                    |e| e >> 32,
                    |e| e as u32,
                    batches,
                    codec,
                    rest_keys,
                    cmp_mode,
                )
            },
        )?;
        return Ok(SortedRows::Compact8 {
            entries,
            nulls,
            nulls_first,
            min_key,
            descending: desc,
            primary_reconstruct,
            _res,
        });
    }
    let (entries, nulls, _res) = scatter_and_sort::<SortEntry12, 8>(
        &ctx,
        &plan,
        0,
        SortEntry12::new,
        SortEntry12::key,
        |bucket| tie_break_entries12(bucket, batches, codec, keys, spec.is_string, desc, cmp_mode),
    )?;
    Ok(SortedRows::Full12 {
        entries,
        nulls,
        nulls_first,
        descending: desc,
        primary_reconstruct,
        _res,
    })
}

#[allow(clippy::too_many_arguments)]
fn sort_batches_small(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    all_fixed_radix: bool,
    all_string_radix: bool,
    budget: Option<&BudgetPool>,
) -> Result<(Vec<u32>, Option<MemoryReservation>), EngineError> {
    let primary = &keys[0];
    let out_bytes = total_rows.saturating_mul(core::mem::size_of::<u32>());
    if all_fixed_radix || all_string_radix {
        let spec = KeySpec {
            col_idx: primary.col,
            desc: primary.descending,
            cmp_mode,
            is_string: all_string_radix,
        };
        let work_res = budget
            .map(|p| p.reserve(total_rows.saturating_mul(core::mem::size_of::<SortEntry12>())))
            .transpose()?;
        let (mut non_null, mut nulls) = (try_vec_with_capacity(total_rows)?, Vec::new());
        for (bi, b) in batches.iter().enumerate() {
            if b.is_empty() {
                continue;
            }
            if !spec.visit_fast_4(
                b,
                0,
                b.raw_len,
                None,
                &mut non_null,
                |nn, ks, phys| {
                    for (j, &k) in ks.iter().enumerate() {
                        nn.push(SortEntry12::new(k, codec.encode(bi, phys + j)));
                    }
                },
                |nn, k, phys| nn.push(SortEntry12::new(k, codec.encode(bi, phys))),
            ) {
                spec.visit_slow(
                    b,
                    bi,
                    0,
                    b.len(),
                    codec,
                    None,
                    |id| nulls.push(id),
                    |k, id| non_null.push(SortEntry12::new(k, id)),
                );
            }
        }
        let (mut scratch, mut scratch_res) =
            (Vec::new(), budget.map(|p| p.register_reservation(0)));
        radix_sort_lsd::<SortEntry12, 8>(
            &mut non_null,
            &mut scratch,
            scratch_res.as_mut(),
            0,
            SortEntry12::key,
        )?;
        drop((scratch, scratch_res));
        tie_break_entries12(
            &mut non_null,
            batches,
            codec,
            keys,
            all_string_radix,
            primary.descending,
            cmp_mode,
        );
        let rest_keys = &keys[1..];
        if !rest_keys.is_empty() && nulls.len() > 1 {
            nulls.sort_unstable_by(|&a, &b| {
                cmp_packed_rows(batches, codec, a, b, rest_keys, cmp_mode)
            });
        }
        let out_res = budget.map(|p| p.reserve(out_bytes)).transpose()?;
        let mut out = try_vec_with_capacity(total_rows)?;
        if effective_nulls_first(primary, cmp_mode) {
            out.extend_from_slice(&nulls);
            out.extend(non_null.iter().map(|e| e.row()));
        } else {
            out.extend(non_null.iter().map(|e| e.row()));
            out.extend_from_slice(&nulls);
        }
        drop((non_null, nulls, work_res));
        return Ok((out, out_res));
    }
    let out_res = budget.map(|p| p.reserve(out_bytes)).transpose()?;
    let mut indices = try_vec_with_capacity(total_rows)?;
    for (bi, b) in batches.iter().enumerate() {
        if let Some(sel) = b.sel.as_deref() {
            indices.extend(sel.iter().map(|&phys| codec.encode(bi, phys as usize)));
        } else {
            indices.extend((0..b.raw_len).map(|phys| codec.encode(bi, phys)));
        }
    }
    indices.sort_unstable_by(|&a, &b| cmp_packed_rows(batches, codec, a, b, keys, cmp_mode));
    Ok((indices, out_res))
}

/// Returns sorted physical row indices `0..batch.raw_len` (requires dense `batch.sel.is_none()`).
pub(crate) fn sort_dense_indices(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    cmp_mode: CmpMode,
) -> Result<Vec<u32>, EngineError> {
    sort_dense_indices_parallel_with_threshold(
        batch,
        keys,
        cmp_mode,
        &InlineExecutor,
        PARALLEL_SORT_THRESHOLD,
    )
}

fn sort_dense_indices_parallel_with_threshold(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    min_partition: usize,
) -> Result<Vec<u32>, EngineError> {
    let n = batch.len();
    if n > u32::MAX as usize {
        return Err(EngineError::Overflow);
    }
    check_sort_keys(keys, batch.columns.len())?;
    if n <= 1 || keys.is_empty() {
        return Ok((0..n as u32).collect());
    }
    match sort_batches_rows_with_threshold(
        core::slice::from_ref(batch),
        RowAddrCodec::DENSE,
        n,
        keys,
        cmp_mode,
        None,
        exec,
        min_partition,
    )? {
        SortedRows::Indices { ids, .. } => Ok(ids),
        SortedRows::Identity { total } => Ok((0..total as u32).collect()),
        other => {
            let mut out = try_vec_with_capacity(other.len())?;
            out.resize(other.len(), 0);
            other.copy_row_ids(0, &mut out);
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use super::super::cmp_multi_keys;
    use super::*;
    use crate::model::columnar::{
        BufferBacking, BufferBackingList, LogicalType, StringView, ValidityBitmap,
    };

    struct StridedFallbackExecutor {
        reported: usize,
        active: usize,
    }

    impl Executor for StridedFallbackExecutor {
        fn parallelism(&self) -> usize {
            self.reported
        }
        fn run_parallel(&self, _num_tasks: usize, task: &(dyn Fn(usize, usize) + Sync)) {
            for wid in 0..self.active {
                task(wid, self.active);
            }
        }
    }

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
                            assert_ne!(ord, core::cmp::Ordering::Greater);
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
        let mut scratch = Vec::new();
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
            radix_sort_lsd::<_, 8>(&mut pairs, &mut scratch, None, 0, |p| p.0).unwrap();
            assert_eq!(pairs, expected, "mismatch for mask={mask:#x}");
        }
    }

    #[test]
    fn active_less_than_workers_fallback_is_sound_across_all_parallel_paths() {
        for (reported, active) in [(4, 1), (5, 2)] {
            let exec = StridedFallbackExecutor { reported, active };

            let mut bucket: Vec<SortEntry12> = (0..300u32)
                .map(|i| SortEntry12::new(((i * 97) % 53) as u64, i))
                .collect();
            let mut ranges = Vec::new();
            subpartition_oversized_bucket(
                &mut bucket,
                0,
                reported,
                None,
                &exec,
                SortEntry12::key,
                &mut ranges,
            )
            .unwrap();
            let mut seen_rows = vec![false; 300];
            for &e in &bucket {
                seen_rows[e.row() as usize] = true;
            }
            assert!(seen_rows.iter().all(|&b| b));

            let mut almost_sorted: Vec<i64> = (0..256i64).collect();
            almost_sorted[250] = -1;
            let b_unsorted = VectorBatch::dense(
                vec![ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(almost_sorted),
                )],
                256,
                0,
            );
            assert!(!is_batches_sorted(
                core::slice::from_ref(&b_unsorted),
                256,
                &[SortKey::asc(0)],
                CmpMode::Sql3vl,
                &exec,
            ));

            let multi: Vec<VectorBatch<'_>> = (0..6u64)
                .map(|bi| {
                    let base = (bi as i64) * 32;
                    let mut v: Vec<i64> = (0..32i64).map(|i| base + i).collect();
                    if bi == 5 {
                        v[30] = -999;
                    }
                    VectorBatch::dense(
                        vec![ColumnVector::new(
                            LogicalType::Int64,
                            ColumnData::FlatI64(v),
                        )],
                        32,
                        bi,
                    )
                })
                .collect();
            assert!(!is_batches_sorted(
                &multi,
                6 * 32,
                &[SortKey::asc(0)],
                CmpMode::Sql3vl,
                &exec,
            ));

            let n = 192usize;
            let mut bm = ValidityBitmap::all_valid(n);
            let mut i64s = Vec::with_capacity(n);
            let mut u64s = Vec::with_capacity(n);
            let mut i128s = Vec::with_capacity(n);
            for i in 0..n {
                if i.is_multiple_of(19) {
                    bm.set_null(i);
                }
                i64s.push(((n - i) * 7 % 41) as i64);
                u64s.push((((n - i) as u64) << 40) | (i as u64));
                i128s.push(((n - i) as i128) * 1000 - 50_000);
            }
            let batch = VectorBatch::dense(
                vec![
                    ColumnVector::with_validity(
                        LogicalType::Int64,
                        ColumnData::FlatI64(i64s),
                        Some(bm),
                    ),
                    ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(u64s)),
                    ColumnVector::new(
                        LogicalType::Decimal {
                            precision: 38,
                            scale: 2,
                        },
                        ColumnData::FlatI128(i128s),
                    ),
                ],
                n,
                0,
            );
            for keys in [
                vec![SortKey::asc(0), SortKey::asc(1)],
                vec![SortKey::desc(1)],
                vec![SortKey::asc(2)],
            ] {
                let got = sort_dense_indices_parallel_with_threshold(
                    &batch,
                    &keys,
                    CmpMode::Sql3vl,
                    &exec,
                    32,
                )
                .unwrap();
                assert_eq!(got.len(), n);
                let mut seen = vec![false; n];
                for &idx in &got {
                    seen[idx as usize] = true;
                }
                assert!(seen.iter().all(|&b| b));
                for w in got.windows(2) {
                    assert_ne!(
                        cmp_multi_keys(
                            &batch,
                            w[0] as usize,
                            w[1] as usize,
                            &keys,
                            CmpMode::Sql3vl
                        ),
                        core::cmp::Ordering::Greater
                    );
                }
            }
        }
    }

    #[test]
    fn sel_vector_flat_f64_preserves_neg_zero_and_signed_nan_payload() {
        use super::super::merge::sort_batches;
        use crate::host::NeverCancel;

        let signed_nan = f64::from_bits(0xFFF8_0000_0000_0042);
        let mut vals = Vec::with_capacity(96);
        let mut ids = Vec::with_capacity(96);
        for i in 0..96usize {
            ids.push(i as i64);
            vals.push(match i {
                3 => -0.0f64,
                7 => 0.0f64,
                11 => signed_nan,
                _ => ((96 - i) as f64) * 1.25,
            });
        }
        let sel: Vec<u32> = (0..80u32).collect();
        let batch = VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals)),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
            ],
            sel: Some(sel),
            raw_len: 96,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let batches = [batch];
        let (codec, total) = RowAddrCodec::try_for_batches(&batches).unwrap();
        let sr = sort_batches_rows_with_threshold(
            &batches,
            codec,
            total,
            &[SortKey::asc(0), SortKey::asc(1)],
            CmpMode::Sql3vl,
            None,
            &InlineExecutor,
            32,
        )
        .unwrap();
        assert!(sr.primary_reconstruct().is_none());
        let out = sort_batches(
            &batches,
            &[SortKey::asc(0), SortKey::asc(1)],
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let bits: Vec<u64> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(move |r| match b.columns[0].slice_row_scalar(r) {
                    crate::model::columnar::ScalarValue::Float64(v) => v.to_bits(),
                    _ => unreachable!(),
                })
            })
            .collect();
        assert_eq!(bits.len(), 80);
        assert!(bits.contains(&(-0.0f64).to_bits()));
        assert!(bits.contains(&signed_nan.to_bits()));
    }

    #[test]
    fn mixed_physical_flat_storage_for_same_logical_type_sorts_correctly() {
        use super::super::merge::sort_batches;
        use crate::host::NeverCancel;

        let dec_ty = LogicalType::Decimal {
            precision: 9,
            scale: 2,
        };
        let b0 = VectorBatch::dense(
            vec![ColumnVector::new(
                dec_ty.clone(),
                ColumnData::FlatI32(vec![300, -100, 50]),
            )],
            3,
            0,
        );
        let b1 = VectorBatch::dense(
            vec![ColumnVector::new(
                dec_ty,
                ColumnData::FlatI64(vec![200, -200, 0]),
            )],
            3,
            1,
        );
        let out = sort_batches(
            &[b0, b1],
            &[SortKey::asc(0)],
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let vals: Vec<i128> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(move |r| match b.columns[0].slice_row_typed_scalar(r) {
                    crate::model::columnar::ScalarValue::Decimal128 { value, .. } => value,
                    _ => unreachable!(),
                })
            })
            .collect();
        assert_eq!(vals, vec![-200, -100, 0, 50, 200, 300]);
    }

    #[test]
    fn all_constant_neg_zero_vs_pos_zero_and_dict_u16_gather_variants() {
        use super::super::merge::{sort_batches, sort_batches_with_budget};
        use crate::host::{MemSpillIo, NeverCancel};
        use crate::model::columnar::{DictKeys, ScalarValue};
        use alloc::sync::Arc;

        let b0 = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![2, 0])),
                ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::Constant {
                        value: ScalarValue::Float64(-0.0),
                        len: 2,
                    },
                ),
            ],
            2,
            0,
        );
        let b1 = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![3, 1])),
                ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::Constant {
                        value: ScalarValue::Float64(0.0),
                        len: 2,
                    },
                ),
            ],
            2,
            1,
        );
        let out = sort_batches(
            &[b0, b1],
            &[SortKey::asc(0)],
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let got: Vec<(i64, u64)> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(move |r| {
                    let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r) else {
                        unreachable!()
                    };
                    let ScalarValue::Float64(v) = b.columns[1].slice_row_scalar(r) else {
                        unreachable!()
                    };
                    (k, v.to_bits())
                })
            })
            .collect();
        assert_eq!(
            got,
            vec![
                (0, (-0.0f64).to_bits()),
                (1, (0.0f64).to_bits()),
                (2, (-0.0f64).to_bits()),
                (3, (0.0f64).to_bits()),
            ]
        );

        let make_inline_dict = |prefix: &str| {
            let views: Vec<StringView> = (0..8)
                .map(|i| {
                    StringView::try_new_inline(alloc::format!("{prefix}{i}").as_bytes()).unwrap()
                })
                .collect();
            Arc::new(ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views,
                    buffers: BufferBackingList::Empty,
                },
            ))
        };
        let make_outline_dict = |prefix: &str| {
            let mut arena = Vec::new();
            let mut views = Vec::new();
            for i in 0..8 {
                let s = alloc::format!("{prefix}_long_outline_string_{i:02}");
                let off = arena.len() as u32;
                arena.extend_from_slice(s.as_bytes());
                views.push(StringView::new_outline(s.as_bytes(), 0, off));
            }
            Arc::new(ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views,
                    buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                },
            ))
        };
        let shared = make_inline_dict("sh_");
        let d_a = make_inline_dict("da_");
        let d_b = make_inline_dict("db_");
        let out_d = make_outline_dict("ol");
        // Exercise >=20 batches so AllDictU16Flat (packed contiguous keys) AND AllDictU16InlineSv both trigger.
        let batches: Vec<VectorBatch<'_>> = (0..20u64)
            .map(|bi| {
                let ks: Vec<u16> = (0..4).map(|i| ((bi as usize + i) % 8) as u16).collect();
                let keys_i: Vec<i64> = (0..4).map(|i| 100 - (bi as i64 * 4 + i as i64)).collect();
                let d_dist = if bi.is_multiple_of(2) {
                    Arc::clone(&d_a)
                } else {
                    Arc::clone(&d_b)
                };
                VectorBatch::dense(
                    vec![
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(keys_i)),
                        ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::Dictionary {
                                keys: DictKeys::U16(ks.clone()),
                                values: Arc::clone(&shared),
                            },
                        ),
                        ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::Dictionary {
                                keys: DictKeys::U16(ks.clone()),
                                values: d_dist,
                            },
                        ),
                        ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::Dictionary {
                                keys: DictKeys::U16(ks),
                                values: Arc::clone(&out_d),
                            },
                        ),
                    ],
                    4,
                    bi,
                )
            })
            .collect();
        let dout = sort_batches(
            &batches,
            &[SortKey::asc(0)],
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let rows: Vec<(i64, String, String, String)> = dout
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(move |r| {
                    let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r) else {
                        unreachable!()
                    };
                    let ScalarValue::Utf8(s1) = b.columns[1].slice_row_scalar(r) else {
                        unreachable!()
                    };
                    let ScalarValue::Utf8(s2) = b.columns[2].slice_row_scalar(r) else {
                        unreachable!()
                    };
                    let ScalarValue::Utf8(s3) = b.columns[3].slice_row_scalar(r) else {
                        unreachable!()
                    };
                    (k, s1, s2, s3)
                })
            })
            .collect();
        assert_eq!(rows.len(), 80);
        // Smallest key is 100 - (19*4 + 3) = 21 from batch 19 (odd -> db_), slot 3 -> (19+3)%8 = 6.
        assert_eq!(
            rows[0],
            (
                21,
                "sh_6".into(),
                "db_6".into(),
                "ol_long_outline_string_06".into()
            )
        );
        // Largest key is 100 from batch 0 (even -> da_), slot 0 -> 0.
        assert_eq!(
            rows[79],
            (
                100,
                "sh_0".into(),
                "da_0".into(),
                "ol_long_outline_string_00".into()
            )
        );

        // P1-5: Tight budget without SpillIo returns OutOfMemory cleanly; with SpillIo succeeds.
        let big = VectorBatch::dense(
            vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((0..512i64).rev().collect()),
            )],
            512,
            0,
        );
        let oom_pool = BudgetPool::new(512 * 8, None);
        let err = sort_batches_with_budget(
            core::slice::from_ref(&big),
            &[SortKey::asc(0)],
            CmpMode::Sql3vl,
            Some(&oom_pool),
            &InlineExecutor,
            &NeverCancel,
        );
        assert!(matches!(err, Err(EngineError::OutOfMemory)));
        assert_eq!(oom_pool.used(), 0);

        let spill = Arc::new(MemSpillIo::new(4 << 20));
        let spill_pool = BudgetPool::new(512 * 8, Some(spill));
        let ok = sort_batches_with_budget(
            core::slice::from_ref(&big),
            &[SortKey::asc(0)],
            CmpMode::Sql3vl,
            Some(&spill_pool),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(ok.iter().map(VectorBatch::len).sum::<usize>(), 512);
        assert_eq!(spill_pool.used(), 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_quantile_radix_and_psrs_match_serial_sort() {
        let n = if cfg!(miri) { 96 } else { 4_096 };
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let i64s: Vec<i64> = (0..n).map(|_| (next() % 500) as i64 - 250).collect();
        let f64s: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => -0.0,
                1 => f64::NAN,
                2 => f64::NEG_INFINITY,
                3 => f64::INFINITY,
                _ => ((next() % 100_000) as f64) / 100.0,
            })
            .collect();
        let i128s: Vec<i128> = (0..n).map(|_| (next() as i64) as i128).collect();
        let mut arena = Vec::new();
        let mut views = Vec::with_capacity(n);
        let mut bm = ValidityBitmap::all_valid(n);
        for i in 0..n {
            if i.is_multiple_of(17) {
                bm.set_null(i);
                views.push(StringView::EMPTY);
            } else {
                let s = alloc::format!("prefix_{:03}_{:05}", (next() % 13), (next() % 10_000));
                let off = arena.len() as u32;
                arena.extend_from_slice(s.as_bytes());
                views.push(StringView::new_outline(s.as_bytes(), 0, off));
            }
        }
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(i64s)),
                ColumnVector::with_validity(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                    },
                    Some(bm),
                ),
                ColumnVector::new(
                    LogicalType::Decimal {
                        precision: 38,
                        scale: 2,
                    },
                    ColumnData::FlatI128(i128s),
                ),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(f64s)),
            ],
            n,
            0,
        );
        let exec = crate::host::ThreadPoolExecutor::new(if cfg!(miri) { 2 } else { 4 });

        for keys in [
            vec![SortKey::asc(0), SortKey::desc(2)],
            vec![SortKey::desc(1), SortKey::asc(0)],
            vec![SortKey::asc(2), SortKey::asc(0)],
            vec![SortKey::desc(3), SortKey::asc(0)],
        ] {
            let par = sort_dense_indices_parallel_with_threshold(
                &batch,
                &keys,
                CmpMode::Sql3vl,
                &exec,
                64,
            )
            .unwrap();
            assert_eq!(par.len(), n);
            let mut seen = vec![false; n];
            for &idx in &par {
                seen[idx as usize] = true;
            }
            assert!(seen.iter().all(|&b| b));
            for w in par.windows(2) {
                assert_ne!(
                    cmp_multi_keys(&batch, w[0] as usize, w[1] as usize, &keys, CmpMode::Sql3vl),
                    core::cmp::Ordering::Greater
                );
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn multi_batch_skew_compact8_full12_and_neg_zero_parity() {
        use super::super::merge::sort_batches;
        use crate::host::NeverCancel;

        let batch_sizes: &[usize] = if cfg!(miri) {
            &[19, 25, 0, 20]
        } else {
            &[311, 512, 0, 197, 400, 380]
        };
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut batches, mut gid) = (Vec::new(), 0i64);
        for (bi, &len) in batch_sizes.iter().enumerate() {
            let (mut ids, mut hi_ids, mut vals) = (
                Vec::with_capacity(len),
                Vec::with_capacity(len),
                Vec::with_capacity(len),
            );
            for i in 0..len {
                ids.push(gid);
                hi_ids.push(if i.is_multiple_of(5) {
                    (next() % 50_000) as i64
                } else {
                    42
                });
                vals.push(match gid {
                    0 => -0.0f64,
                    1 => 0.0f64,
                    2 => f64::NAN,
                    3 => f64::NEG_INFINITY,
                    4 => f64::INFINITY,
                    _ => ((next() % 100_000) as f64) / 100.0,
                });
                gid += 1;
            }
            batches.push(VectorBatch::dense(
                vec![
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(hi_ids)),
                    ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals)),
                ],
                len,
                bi as u64,
            ));
        }

        let exec_par = crate::host::ThreadPoolExecutor::new(if cfg!(miri) { 2 } else { 4 });
        let total = gid as usize;
        let (codec, got_total) = RowAddrCodec::try_for_batches(&batches).unwrap();
        assert_eq!(got_total, total);

        for keys in [
            vec![SortKey::desc(2), SortKey::asc(0)],
            vec![SortKey::asc(1), SortKey::asc(0)],
            vec![SortKey::asc(0)],
        ] {
            let sr = sort_batches_rows_with_threshold(
                &batches,
                codec,
                total,
                &keys,
                CmpMode::Sql3vl,
                None,
                &exec_par,
                32,
            )
            .unwrap();
            assert_eq!(sr.len(), total);
            if keys[0].col == 2 {
                assert!(sr.primary_reconstruct().is_none());
            }

            let out_1t = sort_batches(
                &batches,
                &keys,
                CmpMode::Sql3vl,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            let out_par =
                sort_batches(&batches, &keys, CmpMode::Sql3vl, &exec_par, &NeverCancel).unwrap();
            let collect = |bs: &[crate::model::columnar::OwnedBatch]| -> Vec<(i64, i64, u64)> {
                bs.iter()
                    .flat_map(|b| {
                        (0..b.len()).map(move |r| {
                            let crate::model::columnar::ScalarValue::Int64(id) =
                                b.columns[0].slice_row_scalar(r)
                            else {
                                unreachable!()
                            };
                            let crate::model::columnar::ScalarValue::Int64(hi) =
                                b.columns[1].slice_row_scalar(r)
                            else {
                                unreachable!()
                            };
                            let crate::model::columnar::ScalarValue::Float64(v) =
                                b.columns[2].slice_row_scalar(r)
                            else {
                                unreachable!()
                            };
                            (id, hi, v.to_bits())
                        })
                    })
                    .collect()
            };
            let (r1, rp) = (collect(&out_1t), collect(&out_par));
            assert_eq!(r1.len(), total);
            assert_eq!(r1, rp, "1t vs parallel parity mismatch for keys={keys:?}");
            assert!(rp.iter().any(|&(_, _, bits)| bits == (-0.0f64).to_bits()));
        }
    }
}
