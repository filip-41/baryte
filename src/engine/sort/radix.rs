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
use super::{check_sort_keys, cmp_batch_rows, col_row_is_null, effective_nulls_first};

/// Threshold below which comparison sort beats radix histogram setup.
const RADIX_THRESHOLD: usize = 64;
/// Minimum row count to invoke cache-blocked quantile-partitioned / parallel sort.
const PARALLEL_SORT_THRESHOLD: usize = 65_536;
/// Number of cache-resident buckets for top-level partitioning (`2^PART_LOG_K`).
const PART_K: usize = 256;
const PART_LOG_K: u32 = 8;
/// Sample count used to pick linear-MSB vs Eytzinger quantile splitters (`PART_K * 16`).
const SAMPLE_SIZE: usize = PART_K * 16;

/// Packed `(batch_idx, phys_row)` address codec fitting in a single `u32`.
///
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

    /// Computes a lossless `u32` address codec for `batches`, returning `(codec, total_rows)`.
    pub(super) fn try_for_batches(batches: &[VectorBatch<'_>]) -> Option<(Self, usize)> {
        let (mut total_rows, mut max_raw_len) = (0usize, 0usize);
        for b in batches {
            total_rows = total_rows.checked_add(b.len())?;
            max_raw_len = max_raw_len.max(b.raw_len);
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
        let needed = (batches.len() as u64).checked_shl(row_bits)?;
        if needed > u64::from(u32::MAX) + 1 {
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

/// Primary flat column kind used to reconstruct the sorted key column directly from sort entries
/// during gather without random DRAM loads.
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
    /// Input rows are already in sorted order (zero sort buffer allocated).
    Identity { total: usize },
    /// Compact 8-byte entries `(u64::from((key - min_key) as u32) << 32) | u64::from(row_id)`.
    Compact8 {
        entries: Vec<u64>,
        nulls: Vec<u32>,
        nulls_first: bool,
        min_key: u64,
        descending: bool,
        primary_reconstruct: Option<PrimaryFlatKind>,
    },
    /// 12-byte entries for full 64-bit sort keys.
    Full12 {
        entries: Vec<SortEntry12>,
        nulls: Vec<u32>,
        nulls_first: bool,
        descending: bool,
        primary_reconstruct: Option<PrimaryFlatKind>,
    },
    /// Plain packed `u32` row IDs (comparison / PSRS fallback or small inputs).
    Indices(Vec<u32>),
}

impl SortedRows {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Identity { total } => *total,
            Self::Compact8 { entries, nulls, .. } => entries.len() + nulls.len(),
            Self::Full12 { entries, nulls, .. } => entries.len() + nulls.len(),
            Self::Indices(v) => v.len(),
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
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = (lo + i) as u32;
                }
            }
            Self::Indices(v) => dst.copy_from_slice(&v[lo..lo + dst.len()]),
            Self::Compact8 {
                entries,
                nulls,
                nulls_first,
                ..
            } => {
                copy_partitioned_ids(entries.len(), nulls, *nulls_first, lo, dst, |s, out| {
                    let n = out.len();
                    for (d, &e) in out.iter_mut().zip(&entries[s..s + n]) {
                        *d = e as u32;
                    }
                });
            }
            Self::Full12 {
                entries,
                nulls,
                nulls_first,
                ..
            } => {
                copy_partitioned_ids(entries.len(), nulls, *nulls_first, lo, dst, |s, out| {
                    let n = out.len();
                    for (d, &e) in out.iter_mut().zip(&entries[s..s + n]) {
                        *d = e.row();
                    }
                });
            }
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
    let split = if nulls_first { nulls.len() } else { nn_len };
    if nulls_first {
        if hi <= split {
            dst.copy_from_slice(&nulls[lo..hi]);
        } else if lo >= split {
            copy_nn(lo - split, dst);
        } else {
            let n_part = split - lo;
            dst[..n_part].copy_from_slice(&nulls[lo..split]);
            copy_nn(0, &mut dst[n_part..]);
        }
    } else if hi <= split {
        copy_nn(lo, dst);
    } else if lo >= split {
        dst.copy_from_slice(&nulls[lo - split..hi - split]);
    } else {
        let nn_part = split - lo;
        copy_nn(lo, &mut dst[..nn_part]);
        dst[nn_part..].copy_from_slice(&nulls[..hi - split]);
    }
}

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

#[inline]
fn run_work(workers: usize, exec: &dyn Executor, f: impl Fn(usize) + Sync) {
    if workers <= 1 {
        f(0);
    } else {
        exec.run_parallel(workers, &|wid, _active| f(wid));
    }
}

/// Onesweep-style single-pass fused `BYTES`-byte histogram + bit-skipping LSD radix sort over
/// `entries`, reusing `scratch` across buckets.
fn radix_sort_lsd<E: Copy + Default, const BYTES: usize>(
    entries: &mut [E],
    scratch: &mut Vec<E>,
    base_shift: usize,
    key_of: impl Fn(E) -> u64,
) {
    let n = entries.len();
    if n <= 1 {
        return;
    }
    if n < RADIX_THRESHOLD {
        entries.sort_unstable_by_key(|&e| key_of(e) >> base_shift);
        return;
    }
    let mut counts = [[0u32; 256]; BYTES];
    for &e in entries.iter() {
        let k = key_of(e) >> base_shift;
        for (byte_idx, hist) in counts.iter_mut().enumerate() {
            hist[((k >> (byte_idx * 8)) & 0xff) as usize] += 1;
        }
    }
    let first = key_of(entries[0]) >> base_shift;
    let mut active_mask = 0u8;
    for (byte_idx, hist) in counts.iter().enumerate() {
        if hist[((first >> (byte_idx * 8)) & 0xff) as usize] as usize != n {
            active_mask |= 1u8 << byte_idx;
        }
    }
    if active_mask == 0 {
        return;
    }
    if scratch.len() < n {
        scratch.resize(n, E::default());
    }
    let buf = &mut scratch[..n];
    let mut src_is_entries = true;
    for (byte_idx, hist) in counts.iter().enumerate() {
        if (active_mask & (1u8 << byte_idx)) == 0 {
            continue;
        }
        let shift = base_shift + byte_idx * 8;
        let (src, dst) = if src_is_entries {
            (&*entries, &mut *buf)
        } else {
            (&*buf, &mut *entries)
        };
        let (mut offsets, mut acc) = ([0usize; 256], 0usize);
        for b in 0..256 {
            offsets[b] = acc;
            acc += hist[b] as usize;
        }
        for &item in src {
            let bucket = ((key_of(item) >> shift) & 0xff) as usize;
            let pos = offsets[bucket];
            // SAFETY: `pos < n` because `offsets` is the prefix sum of `hist` and `sum(hist) == n`.
            unsafe { *dst.get_unchecked_mut(pos) = item };
            offsets[bucket] = pos + 1;
        }
        src_is_entries = !src_is_entries;
    }
    if !src_is_entries {
        entries.copy_from_slice(buf);
    }
}

#[inline]
fn primary_flat_kind(col: &ColumnVector<'_>) -> Option<PrimaryFlatKind> {
    match &col.data {
        ColumnData::FlatI64(_) => Some(PrimaryFlatKind::I64),
        ColumnData::FlatU64(_) => Some(PrimaryFlatKind::U64),
        ColumnData::FlatI32(_) => Some(PrimaryFlatKind::I32),
        ColumnData::FlatF64(_) => Some(PrimaryFlatKind::F64),
        ColumnData::FlatBool(_) => Some(PrimaryFlatKind::Bool),
        _ => None,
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
        (u64::from(((lo >> 32) as u32).swap_bytes()) << 32) | u64::from((hi as u32).swap_bytes())
    } else {
        u64::from_be_bytes(sv.as_bytes(bufs)[..8].try_into().unwrap())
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
    let non_empty: Vec<&VectorBatch<'_>> = batches.iter().filter(|b| !b.is_empty()).collect();
    if non_empty.is_empty() {
        return true;
    }
    let first_kind = primary_flat_kind(&non_empty[0].columns[col_idx]);
    let first_ty = &non_empty[0].columns[col_idx].logical_type;
    if first_kind.is_none()
        || !non_empty.iter().all(|b| {
            b.sel.is_none()
                && b.columns[col_idx].is_fast_all_valid()
                && b.columns[col_idx].logical_type == *first_ty
                && primary_flat_kind(&b.columns[col_idx]) == first_kind
        })
    {
        return false;
    }
    let first_b = non_empty[0];
    let prefix_ok = dispatch_sortable_flat!(
        &first_b.columns[col_idx].data,
        cmp_mode,
        |v, key_fn| is_slice_sorted_by(&v[..first_b.raw_len.min(64)], desc, key_fn),
        _ => false
    );
    if !prefix_ok {
        return false;
    }
    if non_empty.len() == 1 {
        let n = first_b.raw_len;
        let workers = if n < PARALLEL_SORT_THRESHOLD || exec.parallelism() <= 1 {
            1
        } else {
            exec.parallelism().min(n / 16_384).max(1)
        };
        let sorted = AtomicBool::new(true);
        dispatch_sortable_flat!(
            &first_b.columns[col_idx].data,
            cmp_mode,
            |v, key_fn| {
                let s = &v[..n];
                let c_sz = n.div_ceil(workers);
                run_work(workers, exec, |wid| {
                    let lo = wid * c_sz;
                    if lo < n
                        && sorted.load(AtomicOrdering::Relaxed)
                        && !is_slice_sorted_by(&s[lo..(lo + c_sz + 1).min(n)], desc, key_fn)
                    {
                        sorted.store(false, AtomicOrdering::Relaxed);
                    }
                });
            },
            _ => return false
        );
        return sorted.load(AtomicOrdering::Relaxed);
    }

    let workers =
        if total_rows < PARALLEL_SORT_THRESHOLD || exec.parallelism() <= 1 || non_empty.len() < 4 {
            1
        } else {
            exec.parallelism().min(non_empty.len()).max(1)
        };
    let sorted = AtomicBool::new(true);
    let chunk = non_empty.len().div_ceil(workers);
    run_work(workers, exec, |wid| {
        let lo = wid * chunk;
        if lo >= non_empty.len() || !sorted.load(AtomicOrdering::Relaxed) {
            return;
        }
        for i in lo..(lo + chunk).min(non_empty.len()) {
            let b = non_empty[i];
            let ok = dispatch_sortable_flat!(
                &b.columns[col_idx].data,
                cmp_mode,
                |v, key_fn| is_slice_sorted_by(&v[..b.raw_len], desc, key_fn),
                _ => false
            );
            let boundary_ok = i + 1 == non_empty.len()
                || try_encode_fixed_key(&b.columns[col_idx], b.raw_len - 1, desc, cmp_mode)
                    <= try_encode_fixed_key(&non_empty[i + 1].columns[col_idx], 0, desc, cmp_mode);
            if !ok || !boundary_ok {
                sorted.store(false, AtomicOrdering::Relaxed);
                return;
            }
        }
    });
    sorted.load(AtomicOrdering::Relaxed)
}

#[inline(always)]
fn cmp_packed_rows(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    a: u32,
    b: u32,
    keys: &[SortKey],
    cmp_mode: CmpMode,
) -> core::cmp::Ordering {
    let ((ba, pa), (bb, pb)) = (codec.decode(a), codec.decode(b));
    cmp_batch_rows(&batches[ba], pa, &batches[bb], pb, keys, cmp_mode)
}

#[inline]
fn tie_break_fixed<E: Copy>(
    slice: &mut [E],
    key_of: impl Fn(E) -> u64,
    row_of: impl Fn(E) -> u32,
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    rest_keys: &[SortKey],
    cmp_mode: CmpMode,
) {
    if rest_keys.is_empty() {
        return;
    }
    let mut i = 0usize;
    while i < slice.len() {
        let k0 = key_of(slice[i]);
        let mut j = i + 1;
        while j < slice.len() && key_of(slice[j]) == k0 {
            j += 1;
        }
        if j - i > 1 {
            slice[i..j].sort_unstable_by(|&a, &b| {
                cmp_packed_rows(batches, codec, row_of(a), row_of(b), rest_keys, cmp_mode)
            });
        }
        i = j;
    }
}

#[inline]
fn tie_break_string(
    slice: &mut [SortEntry12],
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    keys: &[SortKey],
    desc: bool,
    cmp_mode: CmpMode,
) {
    let (col_idx, rest_keys) = (keys[0].col, &keys[1..]);
    let mut i = 0usize;
    while i < slice.len() {
        let k0 = slice[i].key();
        let mut j = i + 1;
        while j < slice.len() && slice[j].key() == k0 {
            j += 1;
        }
        if j - i > 1 {
            let (b0, p0) = codec.decode(slice[i].row());
            let all_same_inline = rest_keys.is_empty()
                && if let ColumnData::StringView { views, .. } = &batches[b0].columns[col_idx].data
                {
                    let first = views[p0];
                    first.is_inline()
                        && slice[i + 1..j].iter().all(|&e| {
                            let (bi, pi) = codec.decode(e.row());
                            matches!(
                                &batches[bi].columns[col_idx].data,
                                ColumnData::StringView { views: v, .. }
                                if v[pi].words_u64() == first.words_u64()
                            )
                        })
                } else {
                    false
                };
            if !all_same_inline {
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
                    cmp_batch_rows(&batches[ba], pa, &batches[bb], pb, keys, cmp_mode)
                });
            }
        }
        i = j;
    }
}

/// Builds an in-order Eytzinger implicit binary search tree `tree[1..PART_K]` from sorted samples
/// so branchless classification is strictly monotonic even with duplicate keys.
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
    let mut splitters = [0u64; PART_K - 1];
    for (i, sp) in splitters.iter_mut().enumerate() {
        *sp = sorted[((i + 1) * sorted.len()) / PART_K];
    }
    let (mut tree, mut pos) = ([0u64; PART_K], 0usize);
    fill(&splitters, &mut tree, 1, &mut pos);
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
    let (mut i0, mut i1, mut i2, mut i3) = (1usize, 1usize, 1usize, 1usize);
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

/// Adaptive 256-way monotonic partitioner: uses a 3-instruction linear MSB shift when the sample
/// proves balanced spread (uniform integers/timestamps), and a 4x-unrolled Eytzinger quantile tree
/// for skewed distributions (IEEE-754 floats, Zipfian, strings).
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
    let mut bi = batch_prefix
        .partition_point(|&p| p <= g_lo)
        .saturating_sub(1);
    let mut cur = g_lo;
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

/// Visits dense all-valid keys in 4-wide chunks for Pass-1 histogram, Pass-2 scatter, and small
/// serial sort, optionally tracking `-0.0`/`NaN` presence on `FlatF64`. Returns `false` when the
/// caller must use the nullable/dictionary fallback loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn visit_fast_keys_4<S>(
    col: &ColumnVector<'_>,
    sel: Option<&[u32]>,
    lo: usize,
    hi: usize,
    desc: bool,
    cmp_mode: CmpMode,
    is_string: bool,
    f64_special: Option<&mut bool>,
    state: &mut S,
    mut on_chunk4: impl FnMut(&mut S, [u64; 4], usize),
    mut on_rem: impl FnMut(&mut S, u64, usize),
) -> bool {
    if sel.is_some() || !col.is_fast_all_valid() {
        return false;
    }
    let flip = if desc { u64::MAX } else { 0 };
    if is_string {
        let ColumnData::StringView { views, buffers } = &col.data else {
            return false;
        };
        let (chunks, rem) = views[lo..hi].as_chunks::<4>();
        let mut phys = lo;
        for &[v0, v1, v2, v3] in chunks {
            on_chunk4(
                state,
                [
                    encode_sv_prefix_be(v0, buffers) ^ flip,
                    encode_sv_prefix_be(v1, buffers) ^ flip,
                    encode_sv_prefix_be(v2, buffers) ^ flip,
                    encode_sv_prefix_be(v3, buffers) ^ flip,
                ],
                phys,
            );
            phys += 4;
        }
        for &sv in rem {
            on_rem(state, encode_sv_prefix_be(sv, buffers) ^ flip, phys);
            phys += 1;
        }
        return true;
    }
    if matches!(col.data, ColumnData::Dictionary { .. }) {
        return false;
    }
    if let (ColumnData::FlatF64(vals), Some(sp_out)) = (&col.data, f64_special) {
        let key_fn = match cmp_mode {
            CmpMode::Sql3vl => f64_to_minmax_u64,
            CmpMode::JqTotalOrder => f64_to_sortable_u64,
        };
        let nan_encoded = match cmp_mode {
            CmpMode::Sql3vl => u64::MAX ^ flip,
            CmpMode::JqTotalOrder => flip,
        };
        let mut sp = *sp_out;
        let (chunks, rem) = vals[lo..hi].as_chunks::<4>();
        let mut phys = lo;
        for &[v0, v1, v2, v3] in chunks {
            let ks = [
                key_fn(v0) ^ flip,
                key_fn(v1) ^ flip,
                key_fn(v2) ^ flip,
                key_fn(v3) ^ flip,
            ];
            sp |= (v0.to_bits() == 0x8000_0000_0000_0000)
                | (v1.to_bits() == 0x8000_0000_0000_0000)
                | (v2.to_bits() == 0x8000_0000_0000_0000)
                | (v3.to_bits() == 0x8000_0000_0000_0000)
                | (ks[0] == nan_encoded)
                | (ks[1] == nan_encoded)
                | (ks[2] == nan_encoded)
                | (ks[3] == nan_encoded);
            on_chunk4(state, ks, phys);
            phys += 4;
        }
        for &v in rem {
            let k = key_fn(v) ^ flip;
            sp |= (v.to_bits() == 0x8000_0000_0000_0000) | (k == nan_encoded);
            on_rem(state, k, phys);
            phys += 1;
        }
        *sp_out = sp;
        return true;
    }
    dispatch_sortable_flat!(
        &col.data,
        cmp_mode,
        |vals, key_fn| {
            let (chunks, rem) = vals[lo..hi].as_chunks::<4>();
            let mut phys = lo;
            for &[v0, v1, v2, v3] in chunks {
                on_chunk4(
                    state,
                    [
                        key_fn(v0) ^ flip,
                        key_fn(v1) ^ flip,
                        key_fn(v2) ^ flip,
                        key_fn(v3) ^ flip,
                    ],
                    phys,
                );
                phys += 4;
            }
            for &v in rem {
                on_rem(state, key_fn(v) ^ flip, phys);
                phys += 1;
            }
            true
        },
        _ => false
    )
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
            hist: [0usize; PART_K],
            nulls: 0,
            min_k: u64::MAX,
            max_k: 0,
            f64_special: false,
        }
    }
}

/// Immutable context shared across Pass-1 histogram and Pass-2/3 scatter+sort.
struct PartitionCtx<'a> {
    batches: &'a [VectorBatch<'a>],
    batch_prefix: &'a [usize],
    codec: RowAddrCodec,
    total_rows: usize,
    col_idx: usize,
    desc: bool,
    cmp_mode: CmpMode,
    is_string: bool,
    part: &'a Partitioner,
    workers: usize,
    exec: &'a dyn Executor,
}

fn sample_batches_partitioner(
    batches: &[VectorBatch<'_>],
    batch_prefix: &[usize],
    total_rows: usize,
    col_idx: usize,
    desc: bool,
    cmp_mode: CmpMode,
    is_string: bool,
) -> Partitioner {
    let step = (total_rows / SAMPLE_SIZE).max(1);
    let mut samples = Vec::with_capacity(SAMPLE_SIZE.min(total_rows));
    let (mut bi, mut g) = (0usize, 0usize);
    while g < total_rows && samples.len() < SAMPLE_SIZE {
        while bi + 1 < batches.len() && batch_prefix[bi + 1] <= g {
            bi += 1;
        }
        let b = &batches[bi];
        let local = g - batch_prefix[bi];
        let phys = b.sel.as_ref().map_or(local, |s| s[local] as usize);
        let col = &b.columns[col_idx];
        if !col_row_is_null(col, phys) {
            let k = if is_string {
                try_encode_string_key(col, phys, desc)
            } else {
                try_encode_fixed_key(col, phys, desc, cmp_mode)
            };
            if let Some(k) = k {
                samples.push(k);
            }
        }
        g += step;
    }
    Partitioner::from_samples(samples)
}

/// Breaks up any unexpectedly oversized bucket (e.g. from an unsampled cluster) via a second-level
/// parallel Eytzinger partition so no single worker ever stalls on skewed data.
fn subpartition_oversized_bucket<E: Copy + Send + Sync>(
    bucket: &mut [E],
    base_lo: usize,
    workers: usize,
    exec: &dyn Executor,
    key_of: impl Fn(E) -> u64 + Sync,
    out_ranges: &mut Vec<(usize, usize)>,
) {
    let (m, k0, chunk) = (
        bucket.len(),
        key_of(bucket[0]),
        bucket.len().div_ceil(workers),
    );
    let all_equal = AtomicBool::new(true);
    exec.run_parallel(workers, &|wid, _| {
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
        return;
    }

    let step = (m / SAMPLE_SIZE).max(1);
    let mut samples: Vec<u64> = (0..m)
        .step_by(step)
        .take(SAMPLE_SIZE)
        .map(|i| key_of(bucket[i]))
        .collect();
    samples.sort_unstable();
    let tree = eytzinger_from_sorted(&samples);

    let mut worker_hists = vec![[0usize; PART_K]; workers];
    {
        let hview = DisjointBuf::from_slice(&mut worker_hists);
        exec.run_parallel(workers, &|wid, _| {
            let lo = wid * chunk;
            if lo >= m {
                return;
            }
            let mut h = [0usize; PART_K];
            for &e in &bucket[lo..(lo + chunk).min(m)] {
                h[classify_eytzinger(&tree, key_of(e))] += 1;
            }
            // SAFETY: `wid` is unique per worker in `0..workers`.
            unsafe { *hview.get_mut(wid) = h };
        });
    }
    let (mut starts, mut worker_offs, mut acc) = (
        [0usize; PART_K + 1],
        vec![[0usize; PART_K]; workers],
        0usize,
    );
    for b in 0..PART_K {
        starts[b] = acc;
        for w in 0..workers {
            worker_offs[w][b] = acc;
            acc += worker_hists[w][b];
        }
    }
    starts[PART_K] = acc;

    let mut tmp: Vec<E> = Vec::with_capacity(m);
    {
        let tview = DisjointBuf::from_slice(&mut tmp.spare_capacity_mut()[..m]);
        exec.run_parallel(workers, &|wid, _| {
            let lo = wid * chunk;
            if lo >= m {
                return;
            }
            let mut offs = worker_offs[wid];
            for &e in &bucket[lo..(lo + chunk).min(m)] {
                let b = classify_eytzinger(&tree, key_of(e));
                let pos = offs[b];
                offs[b] = pos + 1;
                // SAFETY: Worker-bucket ranges are strictly disjoint across workers.
                unsafe { tview.get_mut(pos).write(e) };
            }
        });
    }
    // SAFETY: Every slot in `0..m` was initialized exactly once.
    unsafe { tmp.set_len(m) };
    {
        let bview = DisjointBuf::from_slice(bucket);
        exec.run_parallel(workers, &|wid, _| {
            let lo = wid * chunk;
            if lo < m {
                let hi = (lo + chunk).min(m);
                // SAFETY: `[lo..hi]` are strictly disjoint across workers.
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
}

/// Runs cache-resident per-bucket LSD radix sort + tie-breaking across all partitioned buckets
/// using one reused scratch buffer per worker.
fn sort_partitioned_buckets<E: Copy + Default + Send + Sync, const BYTES: usize>(
    partitioned: &mut [E],
    bucket_starts: &[usize; PART_K + 1],
    workers: usize,
    exec: &dyn Executor,
    base_shift: usize,
    key_of: impl Fn(E) -> u64 + Sync,
    tie_break: impl Fn(&mut [E]) + Sync,
) {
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
                exec,
                |e| key_of(e) >> base_shift,
                &mut worklist,
            );
        } else {
            worklist.push((lo, len));
        }
    }
    worklist.sort_unstable_by_key(|b| core::cmp::Reverse(b.1));

    let next_bucket = AtomicUsize::new(0);
    let part_view = DisjointBuf::from_slice(partitioned);
    run_work(workers, exec, |_wid| {
        let mut scratch = Vec::new();
        loop {
            let idx = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
            if idx >= worklist.len() {
                break;
            }
            let (lo, len) = worklist[idx];
            // SAFETY: Every `(lo, len)` in `worklist` is strictly disjoint and claimed at most once.
            let bucket = unsafe { part_view.slice_mut(lo, len) };
            radix_sort_lsd::<E, BYTES>(bucket, &mut scratch, base_shift, &key_of);
            tie_break(bucket);
        }
    });
}

/// Parallel Sorting by Regular Sampling (PSRS) directly over multi-batch packed row IDs for
/// non-radix primary keys (`Decimal128`, `Variant`, `Struct`, `List`).
#[allow(clippy::too_many_arguments)]
fn parallel_psrs_batches(
    batches: &[VectorBatch<'_>],
    batch_prefix: &[usize],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    workers: usize,
    exec: &dyn Executor,
) -> Vec<u32> {
    let (p, chunk) = (workers.max(2), total_rows.div_ceil(workers.max(2)));
    let mut local_sorted: Vec<Vec<u32>> = (0..p).map(|_| Vec::new()).collect();
    {
        let local_view = DisjointBuf::from_slice(&mut local_sorted);
        exec.run_parallel(p, &|wid, _| {
            let g_lo = wid * chunk;
            if g_lo >= total_rows {
                return;
            }
            let g_hi = (g_lo + chunk).min(total_rows);
            let mut v = Vec::with_capacity(g_hi - g_lo);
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
            // SAFETY: `wid` is unique per worker in `0..p`.
            unsafe { *local_view.get_mut(wid) = v };
        });
    }

    let mut samples = Vec::with_capacity(p * p);
    for v in &local_sorted {
        if !v.is_empty() {
            let step = (v.len() / p).max(1);
            for s in 0..p {
                samples.push(v[(s * step).min(v.len() - 1)]);
            }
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
        let sz: usize = (0..p).map(|w| cuts[w][part + 1] - cuts[w][part]).sum();
        part_starts[part + 1] = part_starts[part] + sz;
    }

    let mut out = vec![0u32; total_rows];
    {
        let out_view = DisjointBuf::from_slice(&mut out);
        exec.run_parallel(num_parts, &|part, _| {
            let (dst_lo, dst_len) = (part_starts[part], part_starts[part + 1] - part_starts[part]);
            if dst_len == 0 {
                return;
            }
            // SAFETY: `[part_starts[part]..part_starts[part + 1]]` are strictly disjoint per `part`.
            let dst = unsafe { out_view.slice_mut(dst_lo, dst_len) };
            let mut off = 0usize;
            for w in 0..p {
                let seg = &local_sorted[w][cuts[w][part]..cuts[w][part + 1]];
                dst[off..off + seg.len()].copy_from_slice(seg);
                off += seg.len();
            }
            dst.sort_unstable_by(|&a, &b| cmp_packed_rows(batches, codec, a, b, keys, cmp_mode));
        });
    }
    out
}

/// Shared Pass-2 direct scatter + Pass-3 per-bucket LSD sort + tie-breaking for both `Compact8`
/// (`u64`, `BYTES = 4`) and `Full12` (`SortEntry12`, `BYTES = 8`).
#[allow(clippy::too_many_arguments)]
fn scatter_and_sort<E: Copy + Default + Send + Sync, const BYTES: usize>(
    ctx: &PartitionCtx<'_>,
    bucket_starts: &[usize; PART_K + 1],
    worker_offsets: &[[usize; PART_K]],
    worker_null_offs: &[usize],
    total_nn: usize,
    total_nulls: usize,
    all_keys_equal: bool,
    base_shift: usize,
    make_entry: impl Fn(u64, u32) -> E + Sync,
    key_of: impl Fn(E) -> u64 + Sync,
    tie_break: impl Fn(&mut [E]) + Sync,
) -> (Vec<E>, Vec<u32>) {
    let chunk = ctx.total_rows.div_ceil(ctx.workers);
    let mut partitioned: Vec<E> = Vec::with_capacity(total_nn);
    let mut nulls: Vec<u32> = Vec::with_capacity(total_nulls);
    {
        let part_view = DisjointBuf::from_slice(&mut partitioned.spare_capacity_mut()[..total_nn]);
        let null_view = (total_nulls > 0)
            .then(|| DisjointBuf::from_slice(&mut nulls.spare_capacity_mut()[..total_nulls]));
        run_work(ctx.workers, ctx.exec, |wid| {
            let g_lo = wid * chunk;
            if g_lo >= ctx.total_rows {
                return;
            }
            let g_hi = (g_lo + chunk).min(ctx.total_rows);
            let (mut offs, mut n_off) = (worker_offsets[wid], worker_null_offs[wid]);
            for_each_batch_range(
                ctx.batches,
                ctx.batch_prefix,
                g_lo,
                g_hi,
                |bi, b, lo, hi| {
                    let col = &b.columns[ctx.col_idx];
                    let sel = b.sel.as_deref();
                    let handled = dispatch_partitioner!(ctx.part, |c1, c4| {
                        visit_fast_keys_4(
                            col,
                            sel,
                            lo,
                            hi,
                            ctx.desc,
                            ctx.cmp_mode,
                            ctx.is_string,
                            None,
                            &mut offs,
                            |offs, ks, phys| {
                                let bs = c4(ks);
                                for j in 0..4 {
                                    let pos = offs[bs[j]];
                                    offs[bs[j]] = pos + 1;
                                    // SAFETY: Worker-bucket ranges are strictly disjoint across workers.
                                    unsafe {
                                        part_view.get_mut(pos).write(make_entry(
                                            ks[j],
                                            ctx.codec.encode(bi, phys + j),
                                        ));
                                    }
                                }
                            },
                            |offs, k, phys| {
                                let b_idx = c1(k);
                                let pos = offs[b_idx];
                                offs[b_idx] = pos + 1;
                                // SAFETY: Worker-bucket ranges are strictly disjoint across workers.
                                unsafe {
                                    part_view
                                        .get_mut(pos)
                                        .write(make_entry(k, ctx.codec.encode(bi, phys)));
                                }
                            },
                        )
                    });
                    if handled {
                        return;
                    }
                    for local in lo..hi {
                        let phys = sel.map_or(local, |s| s[local] as usize);
                        let id = ctx.codec.encode(bi, phys);
                        if col_row_is_null(col, phys) {
                            if let Some(nv) = null_view.as_ref() {
                                let pos = n_off;
                                n_off = pos + 1;
                                // SAFETY: Per-worker null ranges are strictly disjoint.
                                unsafe { nv.get_mut(pos).write(id) };
                            }
                        } else {
                            let k = if ctx.is_string {
                                try_encode_string_key(col, phys, ctx.desc)
                            } else {
                                try_encode_fixed_key(col, phys, ctx.desc, ctx.cmp_mode)
                            };
                            if let Some(k) = k {
                                let b_idx = ctx.part.classify1(k);
                                let pos = offs[b_idx];
                                offs[b_idx] = pos + 1;
                                // SAFETY: Worker-bucket ranges are strictly disjoint across workers.
                                unsafe { part_view.get_mut(pos).write(make_entry(k, id)) };
                            }
                        }
                    }
                },
            );
        });
    }
    // SAFETY: Every slot in `0..total_nn` and `0..total_nulls` was initialized exactly once.
    unsafe {
        partitioned.set_len(total_nn);
        nulls.set_len(total_nulls);
    }

    if total_nn > 1 {
        if all_keys_equal {
            tie_break(&mut partitioned);
        } else {
            sort_partitioned_buckets::<E, BYTES>(
                &mut partitioned,
                bucket_starts,
                ctx.workers,
                ctx.exec,
                base_shift,
                key_of,
                tie_break,
            );
        }
    }
    (partitioned, nulls)
}

/// Direct multi-batch quantile-partitioned sort returning [`SortedRows`] without concatenating
/// input batches or materializing intermediate `(u64, u32)` / `Vec<u32>` buffers.
pub(super) fn sort_batches_rows(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
) -> Result<SortedRows, EngineError> {
    sort_batches_rows_with_threshold(
        batches,
        codec,
        total_rows,
        keys,
        cmp_mode,
        exec,
        PARALLEL_SORT_THRESHOLD,
    )
}

fn sort_batches_rows_with_threshold(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    min_partition: usize,
) -> Result<SortedRows, EngineError> {
    let Some(first_ne) = batches.iter().find(|b| !b.is_empty()) else {
        return Ok(SortedRows::Identity { total: 0 });
    };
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
    let same_primary_ty = batches
        .iter()
        .filter(|b| !b.is_empty())
        .all(|b| b.columns[col_idx].logical_type == *first_ty);
    let all_fixed_radix = same_primary_ty
        && batches
            .iter()
            .filter(|b| !b.is_empty())
            .all(|b| supports_fixed_radix(&b.columns[col_idx]));
    let all_string_radix = same_primary_ty
        && !all_fixed_radix
        && batches
            .iter()
            .filter(|b| !b.is_empty())
            .all(|b| supports_string_radix(&b.columns[col_idx]));

    if total_rows < min_partition {
        return Ok(SortedRows::Indices(sort_batches_small(
            batches,
            codec,
            total_rows,
            keys,
            cmp_mode,
            all_fixed_radix,
            all_string_radix,
        )));
    }

    let mut batch_prefix = Vec::with_capacity(batches.len() + 1);
    let mut cur = 0usize;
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

    if !all_fixed_radix && !all_string_radix {
        return Ok(SortedRows::Indices(if workers <= 1 {
            sort_batches_small(batches, codec, total_rows, keys, cmp_mode, false, false)
        } else {
            parallel_psrs_batches(
                batches,
                &batch_prefix,
                codec,
                total_rows,
                keys,
                cmp_mode,
                workers,
                exec,
            )
        }));
    }

    let is_string = all_string_radix;
    let part = sample_batches_partitioner(
        batches,
        &batch_prefix,
        total_rows,
        col_idx,
        desc,
        cmp_mode,
        is_string,
    );
    let ctx = PartitionCtx {
        batches,
        batch_prefix: &batch_prefix,
        codec,
        total_rows,
        col_idx,
        desc,
        cmp_mode,
        is_string,
        part: &part,
        workers,
        exec,
    };

    // Pass 1: Parallel direct histogram + min/max + f64-special scan.
    let chunk = total_rows.div_ceil(workers);
    let mut worker_stats = vec![WorkerPass1Stats::default(); workers];
    {
        let st_view = DisjointBuf::from_slice(&mut worker_stats);
        run_work(workers, exec, |wid| {
            let g_lo = wid * chunk;
            if g_lo >= total_rows {
                return;
            }
            let g_hi = (g_lo + chunk).min(total_rows);
            let mut st = WorkerPass1Stats::default();
            for_each_batch_range(batches, &batch_prefix, g_lo, g_hi, |_bi, b, lo, hi| {
                let col = &b.columns[col_idx];
                let sel = b.sel.as_deref();
                let mut f64_sp = st.f64_special;
                let handled = dispatch_partitioner!(&part, |c1, c4| {
                    visit_fast_keys_4(
                        col,
                        sel,
                        lo,
                        hi,
                        desc,
                        cmp_mode,
                        is_string,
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
                st.f64_special = f64_sp;
                if handled {
                    return;
                }
                for local in lo..hi {
                    let phys = sel.map_or(local, |s| s[local] as usize);
                    if col_row_is_null(col, phys) {
                        st.nulls += 1;
                    } else {
                        let k = if is_string {
                            try_encode_string_key(col, phys, desc)
                        } else {
                            try_encode_fixed_key(col, phys, desc, cmp_mode)
                        };
                        if let Some(k) = k {
                            st.min_k = st.min_k.min(k);
                            st.max_k = st.max_k.max(k);
                            st.hist[part.classify1(k)] += 1;
                        }
                    }
                }
            });
            // SAFETY: `wid` is unique per worker in `0..workers`.
            unsafe { *st_view.get_mut(wid) = st };
        });
    }

    let (mut bucket_starts, mut worker_offsets, mut acc) = (
        [0usize; PART_K + 1],
        vec![[0usize; PART_K]; workers],
        0usize,
    );
    for b in 0..PART_K {
        bucket_starts[b] = acc;
        for w in 0..workers {
            worker_offsets[w][b] = acc;
            acc += worker_stats[w].hist[b];
        }
    }
    bucket_starts[PART_K] = acc;
    let total_nn = acc;

    let mut worker_null_offs = vec![0usize; workers];
    let (mut total_nulls, mut global_min, mut global_max, mut any_f64_special) =
        (0usize, u64::MAX, 0u64, false);
    for w in 0..workers {
        worker_null_offs[w] = total_nulls;
        total_nulls += worker_stats[w].nulls;
        global_min = global_min.min(worker_stats[w].min_k);
        global_max = global_max.max(worker_stats[w].max_k);
        any_f64_special |= worker_stats[w].f64_special;
    }

    let primary_reconstruct = if !is_string && total_nulls == 0 && !any_f64_special {
        let first_kind = primary_flat_kind(&first_ne.columns[col_idx]);
        let all_same = first_kind.is_some()
            && batches.iter().filter(|b| !b.is_empty()).all(|b| {
                b.columns[col_idx].is_fast_all_valid()
                    && b.columns[col_idx].absent().is_none()
                    && primary_flat_kind(&b.columns[col_idx]) == first_kind
            });
        all_same.then_some(first_kind).flatten()
    } else {
        None
    };

    let all_keys_equal = global_min == global_max;
    let use_compact8 =
        !is_string && total_nn > 0 && global_max.saturating_sub(global_min) <= u64::from(u32::MAX);

    if use_compact8 {
        let min_key = global_min;
        let (entries, mut nulls) = scatter_and_sort::<u64, 4>(
            &ctx,
            &bucket_starts,
            &worker_offsets,
            &worker_null_offs,
            total_nn,
            total_nulls,
            all_keys_equal,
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
        );
        if !rest_keys.is_empty() && nulls.len() > 1 {
            nulls.sort_unstable_by(|&a, &b| {
                cmp_packed_rows(batches, codec, a, b, rest_keys, cmp_mode)
            });
        }
        return Ok(SortedRows::Compact8 {
            entries,
            nulls,
            nulls_first,
            min_key,
            descending: desc,
            primary_reconstruct,
        });
    }

    let (entries, mut nulls) = scatter_and_sort::<SortEntry12, 8>(
        &ctx,
        &bucket_starts,
        &worker_offsets,
        &worker_null_offs,
        total_nn,
        total_nulls,
        all_keys_equal,
        0,
        SortEntry12::new,
        SortEntry12::key,
        |bucket| {
            if is_string {
                tie_break_string(bucket, batches, codec, keys, desc, cmp_mode);
            } else {
                tie_break_fixed(
                    bucket,
                    SortEntry12::key,
                    SortEntry12::row,
                    batches,
                    codec,
                    rest_keys,
                    cmp_mode,
                );
            }
        },
    );
    if !rest_keys.is_empty() && nulls.len() > 1 {
        nulls.sort_unstable_by(|&a, &b| cmp_packed_rows(batches, codec, a, b, rest_keys, cmp_mode));
    }

    Ok(SortedRows::Full12 {
        entries,
        nulls,
        nulls_first,
        descending: desc,
        primary_reconstruct,
    })
}

/// Fast serial multi-batch sort for small inputs (`< PARALLEL_SORT_THRESHOLD`).
fn sort_batches_small(
    batches: &[VectorBatch<'_>],
    codec: RowAddrCodec,
    total_rows: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    all_fixed_radix: bool,
    all_string_radix: bool,
) -> Vec<u32> {
    let primary = &keys[0];
    let (col_idx, rest_keys, desc) = (primary.col, &keys[1..], primary.descending);

    if all_fixed_radix || all_string_radix {
        let (mut non_null, mut nulls) = (Vec::with_capacity(total_rows), Vec::new());
        for (bi, b) in batches.iter().enumerate() {
            if b.is_empty() {
                continue;
            }
            let (col, sel) = (&b.columns[col_idx], b.sel.as_deref());
            let handled = visit_fast_keys_4(
                col,
                sel,
                0,
                b.raw_len,
                desc,
                cmp_mode,
                all_string_radix,
                None,
                &mut non_null,
                |nn, ks, phys| {
                    for (j, &k) in ks.iter().enumerate() {
                        nn.push(SortEntry12::new(k, codec.encode(bi, phys + j)));
                    }
                },
                |nn, k, phys| nn.push(SortEntry12::new(k, codec.encode(bi, phys))),
            );
            if handled {
                continue;
            }
            for local in 0..b.len() {
                let phys = sel.map_or(local, |s| s[local] as usize);
                let id = codec.encode(bi, phys);
                if col_row_is_null(col, phys) {
                    nulls.push(id);
                } else {
                    let k = if all_string_radix {
                        try_encode_string_key(col, phys, desc)
                    } else {
                        try_encode_fixed_key(col, phys, desc, cmp_mode)
                    };
                    if let Some(k) = k {
                        non_null.push(SortEntry12::new(k, id));
                    }
                }
            }
        }
        let mut scratch = Vec::new();
        radix_sort_lsd::<SortEntry12, 8>(&mut non_null, &mut scratch, 0, SortEntry12::key);
        if all_string_radix {
            tie_break_string(&mut non_null, batches, codec, keys, desc, cmp_mode);
        } else {
            tie_break_fixed(
                &mut non_null,
                SortEntry12::key,
                SortEntry12::row,
                batches,
                codec,
                rest_keys,
                cmp_mode,
            );
        }
        if !rest_keys.is_empty() && nulls.len() > 1 {
            nulls.sort_unstable_by(|&a, &b| {
                cmp_packed_rows(batches, codec, a, b, rest_keys, cmp_mode)
            });
        }
        let mut out = Vec::with_capacity(total_rows);
        if effective_nulls_first(primary, cmp_mode) {
            out.extend_from_slice(&nulls);
            out.extend(non_null.iter().map(|e| e.row()));
        } else {
            out.extend(non_null.iter().map(|e| e.row()));
            out.extend_from_slice(&nulls);
        }
        return out;
    }

    let mut indices = Vec::with_capacity(total_rows);
    for (bi, b) in batches.iter().enumerate() {
        if let Some(sel) = b.sel.as_deref() {
            indices.extend(sel.iter().map(|&phys| codec.encode(bi, phys as usize)));
        } else {
            indices.extend((0..b.raw_len).map(|phys| codec.encode(bi, phys)));
        }
    }
    indices.sort_unstable_by(|&a, &b| cmp_packed_rows(batches, codec, a, b, keys, cmp_mode));
    indices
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

/// Multi-core quantile-radix / PSRS sort returning sorted physical row indices `0..batch.raw_len`
/// (requires dense `batch.sel.is_none()`).
pub(super) fn sort_dense_indices_parallel(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
) -> Result<Vec<u32>, EngineError> {
    sort_dense_indices_parallel_with_threshold(batch, keys, cmp_mode, exec, PARALLEL_SORT_THRESHOLD)
}

fn sort_dense_indices_parallel_with_threshold(
    batch: &VectorBatch<'_>,
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    min_partition: usize,
) -> Result<Vec<u32>, EngineError> {
    let n = batch.len();
    check_sort_keys(keys, batch.columns.len())?;
    if n <= 1 || keys.is_empty() {
        return Ok((0..n as u32).collect());
    }
    let sorted = sort_batches_rows_with_threshold(
        core::slice::from_ref(batch),
        RowAddrCodec::DENSE,
        n,
        keys,
        cmp_mode,
        exec,
        min_partition,
    )?;
    match sorted {
        SortedRows::Indices(v) => Ok(v),
        SortedRows::Identity { total } => Ok((0..total as u32).collect()),
        other => {
            let mut out = vec![0u32; other.len()];
            other.copy_row_ids(0, &mut out);
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::cmp_multi_keys;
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
            radix_sort_lsd::<_, 8>(&mut pairs, &mut scratch, 0, |p| p.0);
            assert_eq!(pairs, expected, "mismatch for mask={mask:#x}");
        }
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
            if i % 17 == 0 {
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
                hi_ids.push(if i % 5 == 0 {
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
