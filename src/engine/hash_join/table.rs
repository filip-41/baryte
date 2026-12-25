//! Adaptive join hash tables backed by shared [`RowBlockStore`]:
//! - [`PerfectArrayTable`]: O(1) direct-indexed array for dense single integral keys.
//! - [`UnchainedTable`]: Compact 64-bit directory `(end_pos_u48 << 16) | bloom_tag_u16` with
//!   4-bit `TAG_LUT` 5-instruction negative probe over contiguous `RowId` slices.
//! - [`JoinHashTable`]: Dual-hash (`htFull` / `htProj`) wrapper supporting 3VL `Mark`, `Single`,
//!   `LeftDelim`, `RightDelim`, entry-gated `Right`/`Full` match tracking, and 4-tier
//!   [`DynamicFilter`] construction.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{Executor, SyncLock};
use crate::ir::{CmpMode, JoinKind, JoinSpec, SortKey};
use crate::model::columnar::hash::hash_numeric_i64;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, DynamicFilter, DynamicFilterConfig,
    LogicalType, ScalarValue, TIER1_MAX_DENSE_SPAN, TIER1_MAX_KEYS, VectorBatch,
};

use super::super::EngineError;
use super::super::eval_ops::{cmp_scalars, extract_col_i64, extract_col_i128, hash_batch_key_cols};
use super::super::row_store::{RowBlockStore, RowId};
use super::super::sort::col_row_is_null;
use super::super::unwrap_dict_type;
use super::probe::{eval_residual_3vl, materialize_join_chunk};

/// Maximum integer key span eligible for [`JoinTableKind::PerfectArray`] (`1 << 20`).
pub const PERFECT_ARRAY_MAX_SPAN: u64 = 1_048_576;

/// Compile-time 2,048-entry 16-bit Bloom tag lookup table (`4` set bits per entry, ~0.56% FPR).
const TAG_LUT: [u16; 2048] = {
    let mut lut = [0u16; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let mut x = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x243f_6a88_85a3_08d3;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let (mut tag, mut bits, mut shift) = (0u16, 0u32, 0u32);
        while bits < 4 {
            let m = 1u16 << (((x >> shift) & 15) as u16);
            if (tag & m) == 0 {
                tag |= m;
                bits += 1;
            }
            shift = (shift + 4) & 60;
            if shift == 0 {
                x = x.wrapping_mul(0x517c_c1b7_2722_0a95).wrapping_add(1);
            }
        }
        lut[i] = tag;
        i += 1;
    }
    lut
};

#[inline(always)]
pub(super) const fn bloom_tag(hash: u64) -> u16 {
    TAG_LUT[((hash >> 21) & 0x7FF) as usize]
}

/// Active physical hash table strategy chosen for a build side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinTableKind {
    /// Direct `array[key - min]` lookup for dense integral single keys.
    PerfectArray,
    /// Unchained adjacency directory with 16-bit Bloom tags over contiguous `RowId` slices.
    Unchained,
}

#[derive(Debug)]
pub(crate) enum PerfectLayout {
    /// Every key in `[min_key, min_key + range_len)` is unique and present (zero bitset check).
    DenseFull { row_ids: Vec<RowId> },
    UniqueSparse {
        present: Vec<u64>,
        row_ids: Vec<RowId>,
    },
    Multi {
        offsets: Vec<u32>,
        row_ids: Vec<RowId>,
    },
}

/// Direct-indexed O(1) join table for dense single integral keys backed by [`RowBlockStore`].
#[derive(Debug)]
pub(crate) struct PerfectArrayTable {
    pub(crate) min_key: i64,
    pub(crate) range_len: usize,
    pub(crate) layout: PerfectLayout,
}

impl PerfectArrayTable {
    #[inline]
    pub(crate) fn can_use(min_key: i64, max_key: i64, total_rows: usize) -> bool {
        if total_rows == 0 || max_key < min_key {
            return false;
        }
        let span = ((max_key as i128) - (min_key as i128)) as u64;
        span <= PERFECT_ARRAY_MAX_SPAN && (span <= 65_536 || span <= (total_rows as u64) * 4)
    }

    pub(crate) fn build(keys_and_rows: &[(i64, RowId)], min_key: i64, max_key: i64) -> Self {
        let range_len = ((max_key as i128 - min_key as i128) as usize) + 1;
        let min_u = min_key as u64;
        let mut present = vec![0u64; range_len.div_ceil(64)];
        let mut unique_ids = vec![RowId(0); range_len];
        let mut has_dups = false;
        let mut distinct = 0usize;
        for &(k, rid) in keys_and_rows {
            let idx = (k as u64).wrapping_sub(min_u) as usize;
            let bit = 1u64 << (idx & 63);
            if (present[idx >> 6] & bit) != 0 {
                has_dups = true;
                break;
            }
            present[idx >> 6] |= bit;
            unique_ids[idx] = rid;
            distinct += 1;
        }

        let layout = if !has_dups {
            if distinct == range_len {
                PerfectLayout::DenseFull {
                    row_ids: unique_ids,
                }
            } else {
                PerfectLayout::UniqueSparse {
                    present,
                    row_ids: unique_ids,
                }
            }
        } else {
            drop((present, unique_ids));
            let mut counts = vec![0u32; range_len];
            for &(k, _) in keys_and_rows {
                counts[(k as u64).wrapping_sub(min_u) as usize] += 1;
            }
            let mut offsets = vec![0u32; range_len + 1];
            let mut acc = 0u32;
            for i in 0..range_len {
                offsets[i] = acc;
                acc += counts[i];
            }
            offsets[range_len] = acc;
            let mut cursors = offsets[..range_len].to_vec();
            let mut row_ids = vec![RowId(0); keys_and_rows.len()];
            for &(k, rid) in keys_and_rows {
                let idx = (k as u64).wrapping_sub(min_u) as usize;
                row_ids[cursors[idx] as usize] = rid;
                cursors[idx] += 1;
            }
            PerfectLayout::Multi { offsets, row_ids }
        };
        Self {
            min_key,
            range_len,
            layout,
        }
    }

    pub(crate) fn build_from_store_parallel(
        store: &RowBlockStore,
        key_col: usize,
        min_key: i64,
        max_key: i64,
        total_non_null: usize,
        exec: &dyn Executor,
    ) -> Self {
        let range_len = ((max_key as i128 - min_key as i128) as usize) + 1;
        let min_u = min_key as u64;
        let n_rows = store.len();
        let num_stripes = exec.parallelism().clamp(1, 32);
        let words_total = range_len.div_ceil(64);
        let words_per_stripe = words_total.div_ceil(num_stripes).max(1);
        let actual_stripes = words_total.div_ceil(words_per_stripe);
        let stripe_div = words_per_stripe * 64;

        let workers = exec.parallelism().min(n_rows / 4_096).max(1);
        let chunk_len = n_rows.div_ceil(workers);
        type KeyRidBand = Vec<Vec<(i64, RowId)>>;
        let band_slots: Vec<SyncLock<KeyRidBand>> =
            (0..workers).map(|_| SyncLock::new(Vec::new())).collect();
        exec.run_parallel(workers, &|wid, _| {
            let start = wid.saturating_mul(chunk_len);
            if start >= n_rows {
                return;
            }
            let end = (start + chunk_len).min(n_rows);
            let mut local: Vec<Vec<(i64, RowId)>> = (0..actual_stripes)
                .map(|_| Vec::with_capacity((end - start) / actual_stripes + 16))
                .collect();
            store.scan_i64_col_range(key_col, start, end, |rid, opt_k| {
                if let Some(k) = opt_k {
                    let s = ((k as u64).wrapping_sub(min_u) as usize) / stripe_div;
                    local[s].push((k, rid));
                }
            });
            band_slots[wid].with(|dst| *dst = local);
        });
        let worker_bands: Vec<Vec<Vec<(i64, RowId)>>> = band_slots
            .into_iter()
            .map(SyncLock::into_inner)
            .filter(|v| !v.is_empty())
            .collect();

        type StripeOut = (Vec<u64>, Vec<RowId>, usize, bool);
        let stripe_slots: Vec<SyncLock<Option<StripeOut>>> =
            (0..actual_stripes).map(|_| SyncLock::new(None)).collect();
        exec.run_parallel(
            actual_stripes.min(exec.parallelism()).max(1),
            &|wid, active| {
                let mut s = wid;
                while s < actual_stripes {
                    let w_start = s * words_per_stripe;
                    let w_end = ((s + 1) * words_per_stripe).min(words_total);
                    let elem_start = w_start * 64;
                    let elem_end = (w_end * 64).min(range_len);
                    let mut present = vec![0u64; w_end - w_start];
                    let mut row_ids = vec![RowId(0); elem_end - elem_start];
                    let mut has_dups = false;
                    let mut distinct = 0usize;
                    'outer: for wb in &worker_bands {
                        for &(k, rid) in &wb[s] {
                            let local_idx = ((k as u64).wrapping_sub(min_u) as usize) - elem_start;
                            let bit = 1u64 << (local_idx & 63);
                            if (present[local_idx >> 6] & bit) != 0 {
                                has_dups = true;
                                break 'outer;
                            }
                            present[local_idx >> 6] |= bit;
                            row_ids[local_idx] = rid;
                            distinct += 1;
                        }
                    }
                    stripe_slots[s].with(|dst| *dst = Some((present, row_ids, distinct, has_dups)));
                    s += active;
                }
            },
        );

        let mut any_dup = false;
        let mut total_distinct = 0usize;
        let mut parts = Vec::with_capacity(actual_stripes);
        for slot in stripe_slots {
            let item = slot.into_inner().expect("stripe populated");
            any_dup |= item.3;
            total_distinct += item.2;
            parts.push(item);
        }
        if any_dup {
            drop(parts);
            let mut flat = Vec::with_capacity(total_non_null);
            for wb in worker_bands {
                for b in wb {
                    flat.extend_from_slice(&b);
                }
            }
            return Self::build(&flat, min_key, max_key);
        }
        let mut row_ids = Vec::with_capacity(range_len);
        let layout = if total_distinct == range_len {
            for (_, r, _, _) in parts {
                row_ids.extend_from_slice(&r);
            }
            PerfectLayout::DenseFull { row_ids }
        } else {
            let mut present = Vec::with_capacity(words_total);
            for (p, r, _, _) in parts {
                present.extend_from_slice(&p);
                row_ids.extend_from_slice(&r);
            }
            PerfectLayout::UniqueSparse { present, row_ids }
        };
        Self {
            min_key,
            range_len,
            layout,
        }
    }

    #[inline(always)]
    pub(crate) fn probe_i64(&self, key: i64) -> &[RowId] {
        let off = (key as u64).wrapping_sub(self.min_key as u64);
        if off >= self.range_len as u64 {
            return &[];
        }
        let idx = off as usize;
        match &self.layout {
            PerfectLayout::DenseFull { row_ids } => core::slice::from_ref(&row_ids[idx]),
            PerfectLayout::UniqueSparse { present, row_ids } => {
                if (present[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                    core::slice::from_ref(&row_ids[idx])
                } else {
                    &[]
                }
            }
            PerfectLayout::Multi { offsets, row_ids } => {
                &row_ids[offsets[idx] as usize..offsets[idx + 1] as usize]
            }
        }
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        match &self.layout {
            PerfectLayout::DenseFull { row_ids } => row_ids.len() * 4,
            PerfectLayout::UniqueSparse { present, row_ids } => {
                present.len() * 8 + row_ids.len() * 4
            }
            PerfectLayout::Multi { offsets, row_ids } => offsets.len() * 4 + row_ids.len() * 4,
        }
    }
}

const RADIX_PARTS: usize = 64;
const RADIX_BITS: u32 = 6;
const RADIX_SHIFT: u32 = 64 - RADIX_BITS;

/// Payload storage inside [`UnchainedTable`]: either bare [`RowId`]s or co-located
/// `(i64, RowId)` pairs so Stage-2 key verification and `RowId` lookup share one cache line.
#[derive(Debug)]
pub(crate) enum UnchainedPayload {
    RowIds(Vec<RowId>),
    InlineI64(Vec<(i64, RowId)>),
}

/// Compact unchained adjacency hash table with 64-bit directory entries
/// `(end_pos_u48 << 16) | bloom_tag_u16` indexing contiguous [`RowId`] or `(i64, RowId)` slices.
#[derive(Debug)]
pub(crate) struct UnchainedTable {
    pub(crate) slot_shift: u32,
    pub(crate) dir: Vec<u64>,
    pub(crate) payload: UnchainedPayload,
}

impl UnchainedTable {
    pub(crate) fn build(entries: &[(u64, RowId)], inline_keys: Option<&[i64]>) -> Self {
        let n = entries.len();
        let num_slots = n.next_power_of_two().max(64);
        let slot_shift = 64 - num_slots.trailing_zeros();

        let mut counts = vec![0u32; num_slots];
        let mut tags = vec![0u16; num_slots];
        for &(h, _) in entries {
            let slot = (h >> slot_shift) as usize;
            counts[slot] += 1;
            tags[slot] |= bloom_tag(h);
        }

        let mut dir = vec![0u64; num_slots + 1];
        let mut offsets = vec![0u32; num_slots];
        let mut acc = 0u32;
        for s in 0..num_slots {
            offsets[s] = acc;
            acc += counts[s];
            dir[s + 1] = ((acc as u64) << 16) | u64::from(tags[s]);
        }

        let payload = if let Some(src_k) = inline_keys {
            let mut pairs = vec![(0i64, RowId(0)); n];
            for (idx, &(h, rid)) in entries.iter().enumerate() {
                let slot = (h >> slot_shift) as usize;
                let dst = offsets[slot] as usize;
                offsets[slot] += 1;
                pairs[dst] = (src_k[idx], rid);
            }
            UnchainedPayload::InlineI64(pairs)
        } else {
            let mut row_ids = vec![RowId(0); n];
            for &(h, rid) in entries {
                let slot = (h >> slot_shift) as usize;
                let dst = offsets[slot] as usize;
                offsets[slot] += 1;
                row_ids[dst] = rid;
            }
            UnchainedPayload::RowIds(row_ids)
        };
        Self {
            slot_shift,
            dir,
            payload,
        }
    }

    /// Lock-free parallel build from 64-way radix-partitioned per-worker buckets.
    pub(crate) fn build_from_radix_64(
        worker_hashes: &[Vec<Vec<u64>>],
        worker_rids: &[Vec<Vec<RowId>>],
        worker_keys: Option<&[Vec<Vec<i64>>]>,
        total_rows: usize,
        exec: &dyn Executor,
    ) -> Self {
        let num_slots = total_rows.next_power_of_two().max(RADIX_PARTS);
        let slot_shift = 64 - num_slots.trailing_zeros();
        let slots_per_part = num_slots >> RADIX_BITS;

        let mut part_counts = [0usize; RADIX_PARTS];
        let mut part_bases = [0u32; RADIX_PARTS];
        let mut acc_rows = 0u32;
        for p in 0..RADIX_PARTS {
            let c: usize = worker_hashes.iter().map(|w| w[p].len()).sum();
            part_counts[p] = c;
            part_bases[p] = acc_rows;
            acc_rows += c as u32;
        }
        debug_assert_eq!(acc_rows as usize, total_rows);

        let mut dir = vec![0u64; num_slots + 1];
        let dir_slices: Vec<SyncLock<Option<&mut [u64]>>> = dir[1..]
            .chunks_exact_mut(slots_per_part)
            .map(|s| SyncLock::new(Some(s)))
            .collect();

        fn split_radix_slices<'a, T>(
            mut rem: &'a mut [T],
            counts: &[usize],
        ) -> Vec<SyncLock<Option<&'a mut [T]>>> {
            let mut out = Vec::with_capacity(counts.len());
            for &c in counts {
                let (h, t) = rem.split_at_mut(c);
                out.push(SyncLock::new(Some(h)));
                rem = t;
            }
            out
        }

        let next_part = AtomicUsize::new(0);
        let workers = exec.parallelism().clamp(1, RADIX_PARTS);
        let mut pairs = worker_keys.map(|_| vec![(0i64, RowId(0)); total_rows]);
        let mut row_ids = worker_keys.is_none().then(|| vec![RowId(0); total_rows]);
        let pair_slices = pairs
            .as_mut()
            .map(|ps| split_radix_slices(ps.as_mut_slice(), &part_counts));
        let rid_slices = row_ids
            .as_mut()
            .map(|rs| split_radix_slices(rs.as_mut_slice(), &part_counts));

        exec.run_parallel(workers, &|_, _| {
            let (mut counts, mut offsets, mut tags) = (
                vec![0u32; slots_per_part],
                vec![0u32; slots_per_part],
                vec![0u16; slots_per_part],
            );
            loop {
                let p = next_part.fetch_add(1, AtomicOrdering::Relaxed);
                if p >= RADIX_PARTS {
                    break;
                }
                let my_dir = dir_slices[p].with(Option::take).expect("claimed once");
                let slot_base = p * slots_per_part;
                counts.fill(0);
                tags.fill(0);
                for wh in worker_hashes {
                    for &h in &wh[p] {
                        let ls = ((h >> slot_shift) as usize) - slot_base;
                        counts[ls] += 1;
                        tags[ls] |= bloom_tag(h);
                    }
                }
                let global_base = part_bases[p];
                let mut local_acc = 0u32;
                for i in 0..slots_per_part {
                    offsets[i] = local_acc;
                    local_acc += counts[i];
                    my_dir[i] = (((global_base + local_acc) as u64) << 16) | u64::from(tags[i]);
                }
                if let (Some(ps), Some(wk)) = (&pair_slices, worker_keys) {
                    let my_pairs = ps[p].with(Option::take).expect("claimed once");
                    for w in 0..worker_hashes.len() {
                        let (hs, rids, ks) = (&worker_hashes[w][p], &worker_rids[w][p], &wk[w][p]);
                        for idx in 0..hs.len() {
                            let ls = ((hs[idx] >> slot_shift) as usize) - slot_base;
                            let dst = offsets[ls] as usize;
                            offsets[ls] += 1;
                            my_pairs[dst] = (ks[idx], rids[idx]);
                        }
                    }
                } else if let Some(rs) = &rid_slices {
                    let my_rids = rs[p].with(Option::take).expect("claimed once");
                    for w in 0..worker_hashes.len() {
                        let (hs, rids) = (&worker_hashes[w][p], &worker_rids[w][p]);
                        for idx in 0..hs.len() {
                            let ls = ((hs[idx] >> slot_shift) as usize) - slot_base;
                            let dst = offsets[ls] as usize;
                            offsets[ls] += 1;
                            my_rids[dst] = rids[idx];
                        }
                    }
                }
            }
        });
        let payload = match (pairs, row_ids) {
            (Some(p), _) => UnchainedPayload::InlineI64(p),
            (_, Some(r)) => UnchainedPayload::RowIds(r),
            _ => unreachable!(),
        };

        Self {
            slot_shift,
            dir,
            payload,
        }
    }

    #[inline(always)]
    pub(crate) fn probe_range(&self, hash: u64) -> Option<(usize, usize)> {
        let slot = (hash >> self.slot_shift) as usize;
        let entry = self.dir[slot + 1];
        if (!entry & u64::from(bloom_tag(hash))) != 0 {
            return None;
        }
        let (start, end) = ((self.dir[slot] >> 16) as usize, (entry >> 16) as usize);
        (start < end).then_some((start, end))
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        let p_bytes = match &self.payload {
            UnchainedPayload::RowIds(v) => v.len() * 4,
            UnchainedPayload::InlineI64(v) => v.len() * core::mem::size_of::<(i64, RowId)>(),
        };
        self.dir.len() * 8 + p_bytes
    }
}

#[derive(Debug)]
pub(crate) enum PrimaryIndex {
    Perfect(PerfectArrayTable),
    Unchained(UnchainedTable),
}

#[derive(Debug)]
pub(crate) struct ProjIndex {
    pub(crate) key_mask: u32,
    pub(crate) left_key_cols: Vec<usize>,
    pub(crate) table: UnchainedTable,
}

/// Complete dual-hash join index (`htFull` + optional `htProj` + entry-gated `matched_bits`).
#[derive(Debug)]
pub(crate) struct JoinHashTable {
    pub(crate) seed: u64,
    pub(crate) primary: PrimaryIndex,
    pub(crate) build_key_is_date32: bool,
    pub(crate) ht_proj: Vec<ProjIndex>,
    pub(crate) total_build_rows: usize,
    pub(crate) global_build_non_empty: bool,
    pub(crate) null_key_rows: Vec<RowId>,
    pub(crate) has_any_null_build_key: bool,
    pub(crate) matched_bits: Vec<AtomicU64>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<JoinHashTable>();
};

fn build_dynamic_filter_for_keys(
    store: &RowBlockStore,
    spec: &JoinSpec,
    indexed: &[(u64, RowId)],
    i64_pairs: &[(i64, RowId)],
    single_i64_key: bool,
    seed: u64,
    exec: Option<&dyn Executor>,
) -> DynamicFilter {
    let probe_col = spec.left_keys[0];
    let cfg = DynamicFilterConfig {
        high_penalty_pushdown: spec.dynamic_filter.high_penalty_pushdown,
        probe_build_ratio: 4.0,
        deduplicated: true,
        tight_ram: false,
    };
    if indexed.is_empty() {
        return DynamicFilter::always_false(probe_col, seed);
    }
    if single_i64_key && i64_pairs.len() == indexed.len() {
        let keys: Vec<i64> = i64_pairs.iter().map(|&(k, _)| k).collect();
        return DynamicFilter::build_from_i64(probe_col, keys, seed, cfg, exec);
    }
    let rc0 = spec.right_keys[0];
    let mut key_hashes = Vec::with_capacity(indexed.len());
    let (mut min_s, mut max_s): (Option<ScalarValue>, Option<ScalarValue>) = (None, None);
    let mut has_nan = false;
    let mut exact = Vec::new();
    let mut keep_exact = true;
    let asc = SortKey::asc(0);
    for &(_, rid) in indexed {
        key_hashes.push(store.hash_row_cols(rid, &[rc0], seed));
        let sc = store.read_scalar_col(rid, rc0);
        if sc.is_null_or_absent() {
            continue;
        }
        let is_nan = matches!(sc, ScalarValue::Float64(v) if v.is_nan());
        let already_in_exact = if is_nan { has_nan } else { exact.contains(&sc) };
        if is_nan {
            has_nan = true;
        } else {
            if min_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&sc, m, &asc, CmpMode::Sql3vl) == Ordering::Less)
            {
                min_s = Some(sc.clone());
            }
            if max_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&sc, m, &asc, CmpMode::Sql3vl) == Ordering::Greater)
            {
                max_s = Some(sc.clone());
            }
        }
        if keep_exact && !already_in_exact {
            exact.push(sc);
            if exact.len() > TIER1_MAX_KEYS {
                keep_exact = false;
                exact.clear();
            }
        }
    }
    DynamicFilter::build_from_hashes(
        probe_col,
        key_hashes,
        (!has_nan).then(|| min_s.zip(max_s)).flatten(),
        keep_exact.then_some(exact),
        seed,
        cfg,
        exec,
    )
}

/// Converts a finite IEEE-754 `f64` to an exact `i64` iff it has no fractional part and lies
/// within `i64::MIN..=i64::MAX`.
#[inline]
fn exact_f64_to_i64(f: f64) -> Option<i64> {
    let bits = f.to_bits();
    let abs = bits & 0x7fff_ffff_ffff_ffff;
    if abs == 0 {
        return Some(0);
    }
    if abs >= 0x7ff0_0000_0000_0000 {
        return None;
    }
    let sign = (bits >> 63) != 0;
    let exp = (((abs >> 52) & 0x7ff) as i32) - 1023;
    if !(0..=63).contains(&exp) {
        return None;
    }
    let mant = (abs & ((1u64 << 52) - 1)) | (1u64 << 52);
    if exp == 63 {
        return (sign && mant == (1u64 << 52)).then_some(i64::MIN);
    }
    let mag = if exp < 52 {
        let shift = (52 - exp) as u32;
        if (mant & ((1u64 << shift) - 1)) != 0 {
            return None;
        }
        mant >> shift
    } else {
        mant << ((exp - 52) as u32)
    };
    Some(if sign { -(mag as i64) } else { mag as i64 })
}

/// Extracts an exact `i64` probe key compatible with a single-key `Int32`/`Int64` (or `Date32`)
/// build column, returning `None` when the value cannot match any build key of that family.
#[inline]
fn exact_probe_i64_for_build(
    mut col: &ColumnVector<'_>,
    mut phys: usize,
    build_is_date32: bool,
) -> Option<i64> {
    while let ColumnData::Dictionary { keys, values } = &col.data {
        phys = keys.get(phys);
        col = values;
    }
    if build_is_date32 {
        return (col.logical_type == LogicalType::Date32)
            .then(|| extract_col_i64(col, phys))
            .flatten();
    }
    match col.logical_type {
        LogicalType::Int32 | LogicalType::Int64 => extract_col_i64(col, phys),
        LogicalType::UInt64 => match &col.data {
            ColumnData::FlatU64(v) => i64::try_from(v[phys]).ok(),
            ColumnData::Constant {
                value: ScalarValue::UInt64(v),
                ..
            } => i64::try_from(*v).ok(),
            _ => None,
        },
        LogicalType::Float64 => match &col.data {
            ColumnData::FlatF64(v) => exact_f64_to_i64(v[phys]),
            ColumnData::Constant {
                value: ScalarValue::Float64(v),
                ..
            } => exact_f64_to_i64(*v),
            _ => None,
        },
        LogicalType::Decimal { scale, .. } => {
            let unscaled = extract_col_i128(col, phys)?;
            if unscaled == 0 {
                return Some(0);
            }
            if scale == 0 {
                i64::try_from(unscaled).ok()
            } else if scale > 0 {
                let p = 10i128.checked_pow(scale as u32)?;
                (unscaled % p == 0)
                    .then(|| i64::try_from(unscaled / p).ok())
                    .flatten()
            } else {
                let p = 10i128.checked_pow((-i32::from(scale)) as u32)?;
                unscaled.checked_mul(p).and_then(|v| i64::try_from(v).ok())
            }
        }
        _ => None,
    }
}

impl JoinHashTable {
    /// Builds [`JoinHashTable`] over all rows currently stored in `store`.
    pub(crate) fn build(
        store: &RowBlockStore,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        exec: Option<&dyn Executor>,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        let n_rows = store.len();
        let n_keys = spec.right_keys.len();
        let track_matches = matches!(spec.kind, JoinKind::Right | JoinKind::Full);
        let default_null_eq = matches!(spec.kind, JoinKind::LeftDelim | JoinKind::RightDelim);
        let dedup_build = spec.kind == JoinKind::RightDelim;
        let build_key0_ty = unwrap_dict_type(&store.schema()[spec.right_keys[0]]);
        let build_key_is_date32 = n_keys == 1 && build_key0_ty == LogicalType::Date32;
        let single_i64_key = n_keys == 1
            && matches!(
                build_key0_ty,
                LogicalType::Int32 | LogicalType::Int64 | LogicalType::Date32
            );

        let track_proj = spec.kind == JoinKind::Mark && n_keys > 1 && n_keys <= 16;

        // Parallel build fast path for large single-key integral tables (`PerfectArray` or
        // 64-way radix `UnchainedTable` sharing precomputed hash shards with `DynamicFilter`).
        if let Some(ex) = exec
            && ex.parallelism() > 1
            && n_rows >= 16_384
            && !dedup_build
            && !track_proj
            && single_i64_key
            && !build_key_is_date32
            && !spec.key_null_eq(0)
        {
            return Self::build_parallel_i64(
                store,
                spec,
                seed,
                build_dynamic_filter,
                track_matches,
                ex,
            );
        }

        let mut indexed: Vec<(u64, RowId)> = Vec::with_capacity(n_rows);
        let mut i64_pairs: Vec<(i64, RowId)> = Vec::new();
        let mut null_key_rows: Vec<RowId> = Vec::new();
        let (mut min_i64, mut max_i64) = (i64::MAX, i64::MIN);
        let mut has_any_null_build_key = false;

        let mut proj_masks: Vec<u32> = Vec::new();
        let mut dedup_slots = if dedup_build {
            vec![u32::MAX; (n_rows * 2).next_power_of_two().max(16)]
        } else {
            Vec::new()
        };
        let dedup_mask = dedup_slots.len().saturating_sub(1);

        for r in 0..n_rows {
            let rid = RowId(r as u32);
            let (mut bad_null, mut non_null_mask) = (false, 0u32);
            for (ki, &rc) in spec.right_keys.iter().enumerate() {
                if store.is_null_col(rid, rc) {
                    if !spec.key_null_eq(ki) {
                        bad_null = true;
                        has_any_null_build_key = true;
                    }
                } else if ki < 32 {
                    non_null_mask |= 1u32 << ki;
                }
            }
            if bad_null {
                null_key_rows.push(rid);
                if track_proj && non_null_mask != 0 && !proj_masks.contains(&non_null_mask) {
                    proj_masks.push(non_null_mask);
                }
                continue;
            }

            let h = store.hash_row_cols(rid, &spec.right_keys, seed);
            if dedup_build {
                let mut slot = (h as usize) & dedup_mask;
                let mut is_dup = false;
                while dedup_slots[slot] != u32::MAX {
                    if store.eq_stored_rows(
                        RowId(dedup_slots[slot]),
                        rid,
                        &spec.right_keys,
                        &spec.null_eq,
                        default_null_eq,
                    ) {
                        is_dup = true;
                        break;
                    }
                    slot = (slot + 1) & dedup_mask;
                }
                if is_dup {
                    continue;
                }
                dedup_slots[slot] = rid.0;
            }

            indexed.push((h, rid));
            if single_i64_key && let Some(v) = store.read_i64_col(rid, spec.right_keys[0]) {
                min_i64 = min_i64.min(v);
                max_i64 = max_i64.max(v);
                i64_pairs.push((v, rid));
            }
        }

        let df_opt = (build_dynamic_filter && n_keys >= 1 && !spec.key_null_eq(0)).then(|| {
            build_dynamic_filter_for_keys(
                store,
                spec,
                &indexed,
                &i64_pairs,
                single_i64_key && !build_key_is_date32,
                seed,
                exec,
            )
        });

        let primary = if single_i64_key
            && i64_pairs.len() == indexed.len()
            && PerfectArrayTable::can_use(min_i64, max_i64, i64_pairs.len())
        {
            PrimaryIndex::Perfect(PerfectArrayTable::build(&i64_pairs, min_i64, max_i64))
        } else {
            let inline_keys: Option<Vec<i64>> = (single_i64_key
                && i64_pairs.len() == indexed.len())
            .then(|| i64_pairs.iter().map(|&(k, _)| k).collect());
            PrimaryIndex::Unchained(UnchainedTable::build(&indexed, inline_keys.as_deref()))
        };

        let mut ht_proj = Vec::new();
        if track_proj {
            for k in 0..n_keys {
                let m = 1u32 << k;
                if !proj_masks.contains(&m) {
                    proj_masks.push(m);
                }
            }
            for mask in proj_masks {
                let (mut rcols, mut lcols) = (Vec::new(), Vec::new());
                for k in 0..n_keys {
                    if (mask & (1u32 << k)) != 0 {
                        rcols.push(spec.right_keys[k]);
                        lcols.push(spec.left_keys[k]);
                    }
                }
                let proj_entries: Vec<(u64, RowId)> = (0..n_rows)
                    .map(|r| RowId(r as u32))
                    .filter(|&rid| rcols.iter().all(|&c| !store.is_null_col(rid, c)))
                    .map(|rid| (store.hash_row_cols(rid, &rcols, seed), rid))
                    .collect();
                ht_proj.push(ProjIndex {
                    key_mask: mask,
                    left_key_cols: lcols,
                    table: UnchainedTable::build(&proj_entries, None),
                });
            }
        }

        let matched_bits = if track_matches {
            (0..n_rows.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect()
        } else {
            Vec::new()
        };

        Ok((
            Self {
                seed,
                primary,
                build_key_is_date32,
                ht_proj,
                total_build_rows: n_rows,
                global_build_non_empty: n_rows > 0,
                null_key_rows,
                has_any_null_build_key,
                matched_bits,
            },
            df_opt,
        ))
    }

    fn build_parallel_i64(
        store: &RowBlockStore,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        track_matches: bool,
        ex: &dyn Executor,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        let n_rows = store.len();
        let rc0 = spec.right_keys[0];
        let workers = ex.parallelism().min(n_rows / 4_096).max(1);
        let chunk_len = n_rows.div_ceil(workers);

        // Quick parallel min/max/null pre-scan to pick `PerfectArray` vs `Unchained`.
        type ScanStat = (i64, i64, usize, Vec<RowId>);
        let stat_slots: Vec<SyncLock<Option<ScanStat>>> =
            (0..workers).map(|_| SyncLock::new(None)).collect();
        ex.run_parallel(workers, &|wid, _| {
            let start = wid.saturating_mul(chunk_len);
            if start >= n_rows {
                return;
            }
            let end = (start + chunk_len).min(n_rows);
            let (mut mn, mut mx, mut cnt) = (i64::MAX, i64::MIN, 0usize);
            let mut nulls = Vec::new();
            store.scan_i64_col_range(rc0, start, end, |rid, opt_k| match opt_k {
                Some(k) => {
                    mn = mn.min(k);
                    mx = mx.max(k);
                    cnt += 1;
                }
                None => nulls.push(rid),
            });
            stat_slots[wid].with(|dst| *dst = Some((mn, mx, cnt, nulls)));
        });

        let (mut min_i64, mut max_i64, mut total_non_null) = (i64::MAX, i64::MIN, 0usize);
        let mut null_key_rows = Vec::new();
        for slot in stat_slots {
            if let Some((mn, mx, cnt, nulls)) = slot.into_inner() {
                if cnt > 0 {
                    min_i64 = min_i64.min(mn);
                    max_i64 = max_i64.max(mx);
                    total_non_null += cnt;
                }
                null_key_rows.extend(nulls);
            }
        }
        let has_any_null_build_key = !null_key_rows.is_empty();
        let df_cfg = DynamicFilterConfig {
            high_penalty_pushdown: spec.dynamic_filter.high_penalty_pushdown,
            probe_build_ratio: 4.0,
            deduplicated: true,
            tight_ram: false,
        };

        let (primary, df_opt) = if PerfectArrayTable::can_use(min_i64, max_i64, total_non_null) {
            let perf = PerfectArrayTable::build_from_store_parallel(
                store,
                rc0,
                min_i64,
                max_i64,
                total_non_null,
                ex,
            );
            let df_opt = build_dynamic_filter.then(|| {
                if total_non_null == 0 {
                    return DynamicFilter::always_false(spec.left_keys[0], seed);
                }
                let mut keys = Vec::with_capacity(total_non_null);
                store.scan_i64_col_range(rc0, 0, n_rows, |_, opt_k| {
                    if let Some(k) = opt_k {
                        keys.push(k);
                    }
                });
                DynamicFilter::build_from_i64(spec.left_keys[0], keys, seed, df_cfg, Some(ex))
            });
            (PrimaryIndex::Perfect(perf), df_opt)
        } else {
            type RadixSlot = (Vec<Vec<u64>>, Vec<Vec<RowId>>, Vec<Vec<i64>>);
            let radix_slots: Vec<SyncLock<Option<RadixSlot>>> =
                (0..workers).map(|_| SyncLock::new(None)).collect();
            ex.run_parallel(workers, &|wid, _| {
                let start = wid.saturating_mul(chunk_len);
                if start >= n_rows {
                    return;
                }
                let end = (start + chunk_len).min(n_rows);
                let per = (end - start) / RADIX_PARTS + 16;
                let mut wh: Vec<Vec<u64>> =
                    (0..RADIX_PARTS).map(|_| Vec::with_capacity(per)).collect();
                let mut wr: Vec<Vec<RowId>> =
                    (0..RADIX_PARTS).map(|_| Vec::with_capacity(per)).collect();
                let mut wk: Vec<Vec<i64>> =
                    (0..RADIX_PARTS).map(|_| Vec::with_capacity(per)).collect();
                store.scan_i64_col_range(rc0, start, end, |rid, opt_k| {
                    if let Some(k) = opt_k {
                        let h = hash_numeric_i64(k, seed);
                        let p = (h >> RADIX_SHIFT) as usize;
                        wh[p].push(h);
                        wr[p].push(rid);
                        wk[p].push(k);
                    }
                });
                radix_slots[wid].with(|dst| *dst = Some((wh, wr, wk)));
            });
            let (mut worker_hashes, mut worker_rids, mut worker_keys) = (
                Vec::with_capacity(workers),
                Vec::with_capacity(workers),
                Vec::with_capacity(workers),
            );
            for slot in radix_slots {
                if let Some((wh, wr, wk)) = slot.into_inner() {
                    worker_hashes.push(wh);
                    worker_rids.push(wr);
                    worker_keys.push(wk);
                }
            }
            let df_opt = build_dynamic_filter.then(|| {
                if total_non_null == 0 {
                    DynamicFilter::always_false(spec.left_keys[0], seed)
                } else if ((max_i64 as i128 - min_i64 as i128) as u64) < TIER1_MAX_DENSE_SPAN
                    || total_non_null <= 2_048
                {
                    let mut keys = Vec::with_capacity(total_non_null);
                    for wk in &worker_keys {
                        for p in wk {
                            keys.extend_from_slice(p);
                        }
                    }
                    DynamicFilter::build_from_i64(spec.left_keys[0], keys, seed, df_cfg, Some(ex))
                } else {
                    DynamicFilter::build_from_i64_radix_shards(
                        spec.left_keys[0],
                        &worker_hashes,
                        total_non_null,
                        (min_i64, max_i64),
                        seed,
                        df_cfg,
                        Some(ex),
                    )
                }
            });
            let ut = UnchainedTable::build_from_radix_64(
                &worker_hashes,
                &worker_rids,
                Some(&worker_keys),
                total_non_null,
                ex,
            );
            (PrimaryIndex::Unchained(ut), df_opt)
        };

        let matched_bits = if track_matches {
            (0..n_rows.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect()
        } else {
            Vec::new()
        };
        Ok((
            Self {
                seed,
                primary,
                build_key_is_date32: false,
                ht_proj: Vec::new(),
                total_build_rows: n_rows,
                global_build_non_empty: n_rows > 0,
                null_key_rows,
                has_any_null_build_key,
                matched_bits,
            },
            df_opt,
        ))
    }

    /// Propagates global build-side NULL / non-empty flags for partitioned `Mark` joins.
    #[inline]
    pub(crate) fn set_global_mark_flags(&mut self, global_has_null: bool, global_non_empty: bool) {
        self.has_any_null_build_key |= global_has_null;
        self.global_build_non_empty |= global_non_empty;
    }

    #[inline]
    #[must_use]
    pub(crate) const fn kind(&self) -> JoinTableKind {
        match self.primary {
            PrimaryIndex::Perfect(_) => JoinTableKind::PerfectArray,
            PrimaryIndex::Unchained(_) => JoinTableKind::Unchained,
        }
    }

    /// Entry-gated read-first match marker avoiding cross-core RFO storms on hot build rows.
    #[inline(always)]
    pub(crate) fn mark_matched(&self, rid: RowId) {
        let idx = rid.0 as usize;
        let (word, mask) = (&self.matched_bits[idx >> 6], 1u64 << (idx & 63));
        if (word.load(AtomicOrdering::Relaxed) & mask) == 0 {
            word.fetch_or(mask, AtomicOrdering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn is_matched(&self, rid: RowId) -> bool {
        let idx = rid.0 as usize;
        (self.matched_bits[idx >> 6].load(AtomicOrdering::Acquire) & (1u64 << (idx & 63))) != 0
    }

    #[must_use]
    pub(crate) fn index_memory_bytes(&self) -> usize {
        let prim = match &self.primary {
            PrimaryIndex::Perfect(p) => p.memory_bytes(),
            PrimaryIndex::Unchained(u) => u.memory_bytes(),
        };
        prim + self
            .ht_proj
            .iter()
            .map(|p| p.table.memory_bytes())
            .sum::<usize>()
            + self.null_key_rows.len() * 4
            + self.matched_bits.len() * 8
    }

    /// Looks up all matching build [`RowId`]s in `htFull` for physical row `phys` of `probe_batch`.
    #[inline]
    pub(crate) fn probe_row_matches(
        &self,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
        out_rids: &mut Vec<RowId>,
    ) {
        out_rids.clear();
        let default_null_eq = matches!(spec.kind, JoinKind::LeftDelim | JoinKind::RightDelim);
        match &self.primary {
            PrimaryIndex::Perfect(perf) => {
                let col = &probe_batch.columns[spec.left_keys[0]];
                if !col_row_is_null(col, phys)
                    && let Some(k) = exact_probe_i64_for_build(col, phys, self.build_key_is_date32)
                {
                    out_rids.extend_from_slice(perf.probe_i64(k));
                }
            }
            PrimaryIndex::Unchained(ut) => {
                let h = hash_batch_key_cols(probe_batch, phys, &spec.left_keys, self.seed);
                let Some((s, e)) = ut.probe_range(h) else {
                    return;
                };
                match &ut.payload {
                    UnchainedPayload::InlineI64(pairs) => {
                        let col = &probe_batch.columns[spec.left_keys[0]];
                        let probe_ty = unwrap_dict_type(&col.logical_type);
                        let inline_compat = if self.build_key_is_date32 {
                            probe_ty == LogicalType::Date32
                        } else {
                            matches!(probe_ty, LogicalType::Int32 | LogicalType::Int64)
                        };
                        if inline_compat
                            && !col_row_is_null(col, phys)
                            && let Some(pk) = extract_col_i64(col, phys)
                        {
                            for &(k, rid) in &pairs[s..e] {
                                if k == pk {
                                    out_rids.push(rid);
                                }
                            }
                            return;
                        }
                        for &(_, rid) in &pairs[s..e] {
                            if store.eq_row_vs_batch_mapped(
                                rid,
                                probe_batch,
                                phys,
                                &spec.right_keys,
                                &spec.left_keys,
                                &spec.null_eq,
                                default_null_eq,
                            ) {
                                out_rids.push(rid);
                            }
                        }
                    }
                    UnchainedPayload::RowIds(rids) => {
                        for &rid in &rids[s..e] {
                            if store.eq_row_vs_batch_mapped(
                                rid,
                                probe_batch,
                                phys,
                                &spec.right_keys,
                                &spec.left_keys,
                                &spec.null_eq,
                                default_null_eq,
                            ) {
                                out_rids.push(rid);
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn probe_proj_3vl(
        &self,
        proj: &ProjIndex,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
    ) -> bool {
        let ph = hash_batch_key_cols(probe_batch, phys, &proj.left_key_cols, self.seed);
        proj.table
            .probe_range(ph)
            .is_some_and(|(s, e)| match &proj.table.payload {
                UnchainedPayload::RowIds(rids) => rids[s..e]
                    .iter()
                    .any(|&rid| row_may_match_3vl(store, rid, probe_batch, phys, spec)),
                UnchainedPayload::InlineI64(pairs) => pairs[s..e]
                    .iter()
                    .any(|&(_, rid)| row_may_match_3vl(store, rid, probe_batch, phys, spec)),
            })
    }

    #[inline]
    fn collect_proj_3vl(
        &self,
        proj: &ProjIndex,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
        out: &mut Vec<RowId>,
    ) {
        let ph = hash_batch_key_cols(probe_batch, phys, &proj.left_key_cols, self.seed);
        if let Some((s, e)) = proj.table.probe_range(ph) {
            match &proj.table.payload {
                UnchainedPayload::RowIds(rids) => {
                    for &rid in &rids[s..e] {
                        if row_may_match_3vl(store, rid, probe_batch, phys, spec) {
                            out.push(rid);
                        }
                    }
                }
                UnchainedPayload::InlineI64(pairs) => {
                    for &(_, rid) in &pairs[s..e] {
                        if row_may_match_3vl(store, rid, probe_batch, phys, spec) {
                            out.push(rid);
                        }
                    }
                }
            }
        }
    }

    fn any_cand_residual_not_false(
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        cands: &[RowId],
        spec: &JoinSpec,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<bool, EngineError> {
        if cands.is_empty() {
            return Ok(false);
        }
        if spec.residual_expr.is_none() {
            return Ok(true);
        }
        let mut l_rows = Vec::with_capacity(cands.len().min(BATCH_SIZE));
        let mut r_rows = Vec::with_capacity(cands.len().min(BATCH_SIZE));
        for chunk in cands.chunks(BATCH_SIZE) {
            l_rows.clear();
            l_rows.resize(chunk.len(), phys as u32);
            r_rows.clear();
            r_rows.extend(chunk.iter().copied().map(Some));
            let comb = materialize_join_chunk(probe_batch, &l_rows, store, &r_rows, 0, budget)?;
            if eval_residual_3vl(&comb, spec)?
                .into_iter()
                .any(|flag| flag != Some(false))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Checks via `htProj` (and `residual_expr` when present) whether any build row yields SQL
    /// 3VL `UNKNOWN` against probe row `phys`.
    pub(crate) fn probe_mark_has_null_match(
        &self,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<bool, EngineError> {
        if !self.global_build_non_empty {
            return Ok(false);
        }
        let n_keys = spec.left_keys.len();
        let has_res = spec.residual_expr.is_some();
        if n_keys == 1 {
            if spec.key_null_eq(0) {
                return Ok(false);
            }
            let p_null = col_row_is_null(&probe_batch.columns[spec.left_keys[0]], phys);
            if !p_null && !self.has_any_null_build_key {
                return Ok(false);
            }
            if !has_res {
                return Ok(true);
            }
            if p_null {
                let all: Vec<RowId> = (0..self.total_build_rows as u32).map(RowId).collect();
                return Self::any_cand_residual_not_false(
                    store,
                    probe_batch,
                    phys,
                    &all,
                    spec,
                    budget,
                );
            }
            return Self::any_cand_residual_not_false(
                store,
                probe_batch,
                phys,
                &self.null_key_rows,
                spec,
                budget,
            );
        }

        let (mut probe_non_null_mask, mut probe_has_null, mut any_null_eq) = (0u32, false, false);
        for (ki, &lc) in spec.left_keys.iter().enumerate() {
            let neq = spec.key_null_eq(ki);
            any_null_eq |= neq;
            if col_row_is_null(&probe_batch.columns[lc], phys) {
                probe_has_null |= !neq;
            } else if ki < 32 {
                probe_non_null_mask |= 1u32 << ki;
            }
        }
        if !probe_has_null && !self.has_any_null_build_key {
            return Ok(false);
        }

        // Full build scan fallback for wide keys (`> 16`), or all-NULL probe with `null_eq`.
        if n_keys > 16 || (probe_non_null_mask == 0 && any_null_eq) {
            let mut cands = Vec::new();
            for r in 0..self.total_build_rows {
                let rid = RowId(r as u32);
                if row_may_match_3vl(store, rid, probe_batch, phys, spec) {
                    if !has_res {
                        return Ok(true);
                    }
                    cands.push(rid);
                }
            }
            return Self::any_cand_residual_not_false(
                store,
                probe_batch,
                phys,
                &cands,
                spec,
                budget,
            );
        }
        if probe_non_null_mask == 0 {
            if !has_res {
                return Ok(true);
            }
            let all: Vec<RowId> = (0..self.total_build_rows as u32).map(RowId).collect();
            return Self::any_cand_residual_not_false(store, probe_batch, phys, &all, spec, budget);
        }

        if !has_res {
            if probe_has_null {
                let exact = self
                    .ht_proj
                    .iter()
                    .find(|p| p.key_mask == probe_non_null_mask);
                if let Some(proj) = exact {
                    if self.probe_proj_3vl(proj, store, probe_batch, phys, spec) {
                        return Ok(true);
                    }
                } else {
                    let single_mask = 1u32 << probe_non_null_mask.trailing_zeros();
                    if self
                        .ht_proj
                        .iter()
                        .find(|p| p.key_mask == single_mask)
                        .is_some_and(|p| self.probe_proj_3vl(p, store, probe_batch, phys, spec))
                    {
                        return Ok(true);
                    }
                    if self
                        .null_key_rows
                        .iter()
                        .any(|&rid| row_may_match_3vl(store, rid, probe_batch, phys, spec))
                    {
                        return Ok(true);
                    }
                }
            }
            if self.has_any_null_build_key {
                for proj in &self.ht_proj {
                    if (proj.key_mask & probe_non_null_mask) == proj.key_mask
                        && self.probe_proj_3vl(proj, store, probe_batch, phys, spec)
                    {
                        return Ok(true);
                    }
                }
                return Ok(self
                    .null_key_rows
                    .iter()
                    .any(|&rid| row_may_match_3vl(store, rid, probe_batch, phys, spec)));
            }
            return Ok(false);
        }

        let mut cands = Vec::new();
        if probe_has_null {
            let exact = self
                .ht_proj
                .iter()
                .find(|p| p.key_mask == probe_non_null_mask);
            if let Some(proj) = exact {
                self.collect_proj_3vl(proj, store, probe_batch, phys, spec, &mut cands);
            } else {
                let single_mask = 1u32 << probe_non_null_mask.trailing_zeros();
                if let Some(proj) = self.ht_proj.iter().find(|p| p.key_mask == single_mask) {
                    self.collect_proj_3vl(proj, store, probe_batch, phys, spec, &mut cands);
                }
                for &rid in &self.null_key_rows {
                    if row_may_match_3vl(store, rid, probe_batch, phys, spec) {
                        cands.push(rid);
                    }
                }
            }
        }
        if self.has_any_null_build_key {
            for proj in &self.ht_proj {
                if (proj.key_mask & probe_non_null_mask) == proj.key_mask {
                    self.collect_proj_3vl(proj, store, probe_batch, phys, spec, &mut cands);
                }
            }
            for &rid in &self.null_key_rows {
                if row_may_match_3vl(store, rid, probe_batch, phys, spec) {
                    cands.push(rid);
                }
            }
        }
        Self::any_cand_residual_not_false(store, probe_batch, phys, &cands, spec, budget)
    }
}

/// Returns `true` iff `(probe_row, build_row)` does not evaluate to definite `FALSE` on any key.
#[inline]
pub(super) fn row_may_match_3vl(
    store: &RowBlockStore,
    rid: RowId,
    probe_batch: &VectorBatch<'_>,
    phys: usize,
    spec: &JoinSpec,
) -> bool {
    for (ki, (&lc, &rc)) in spec.left_keys.iter().zip(&spec.right_keys).enumerate() {
        let (p_null, b_null) = (
            col_row_is_null(&probe_batch.columns[lc], phys),
            store.is_null_col(rid, rc),
        );
        if p_null || b_null {
            if spec.key_null_eq(ki) && (p_null != b_null) {
                return false;
            }
            continue;
        }
        if !store.eq_row_vs_batch_mapped(rid, probe_batch, phys, &[rc], &[lc], &[false], false) {
            return false;
        }
    }
    true
}
