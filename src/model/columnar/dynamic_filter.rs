//! Four-tier runtime dynamic filter (`AlwaysFalse`, exact `InList`/dense bitset, 256-bit
//! register-blocked `Sbbf256`, and radix-sharded `BinaryFuse8`/`BinaryFuse16`) with `[min, max]`
//! zone-map bounds and adaptive `SelectivityGate` bypass.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::{Executor, SyncLock};

use super::hash::{
    hash_bytes, hash_col_row, hash_numeric_decimal128, hash_numeric_i64, hash_numeric_u64,
    hash_scalar, hash_string_view, mix64,
};
use super::parse_num::parse_i64_fast;
use super::predicate::{CmpOp, PredicateOp, ScanPredicate};
use super::{ColumnData, ColumnVector, LogicalType, ScalarValue, timestamp_to_nanos};

/// Maximum distinct build keys using exact `InList` representation (Tier 1).
pub const TIER1_MAX_KEYS: usize = 150;
/// Maximum dense integer span (`max - min < 1,024`) using an exact bitset (Tier 1).
pub const TIER1_MAX_DENSE_SPAN: u64 = 1_024;
/// Upper bound of Tier 2 (`SBBF-256`) before Tier 3 sharded fuse eligibility.
pub const TIER2_MAX_KEYS: usize = 30_000;
/// Upper bound of Tier 3 sharded fuse filters before Tier 4 (`SBBF-256`).
pub const TIER3_MAX_KEYS: usize = 12_000_000;
/// Observation window (rows) for [`SelectivityGate`] adaptive bypass.
pub const SELECTIVITY_WINDOW: u32 = 4_096;

const SBBF_SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

/// Pure `no_std` natural logarithm for positive finite `f64` values.
#[inline]
pub(crate) fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let (m, exp) = if m > core::f64::consts::SQRT_2 {
        (m * 0.5, exp + 1)
    } else {
        (m, exp)
    };
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let (mut term, mut sum) = (y, y);
    for k in [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0] {
        term *= y2;
        sum += term / k;
    }
    2.0 * sum + (exp as f64) * core::f64::consts::LN_2
}

#[inline]
fn ceil_usize(x: f64) -> usize {
    if x <= 0.0 {
        return 0;
    }
    let t = x as usize;
    t + usize::from((t as f64) < x)
}

/// Runtime tier chosen by [`DynamicFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynamicFilterTier {
    /// Tier 0: empty build side (`0` keys) -> always false.
    Tier0AlwaysFalse,
    /// Tier 1: exact `InList` or exact dense integer bitset (`0%` false-positive rate).
    Tier1Exact,
    /// Tier 2: 256-bit register-blocked split-block Bloom filter (`150 < N <= 30,000`).
    Tier2Sbbf256,
    /// Tier 3: radix-sharded `BinaryFuse8` (`~0.39%` FPR).
    Tier3BinaryFuse8,
    /// Tier 3: radix-sharded `BinaryFuse16` (`~0.00153%` FPR).
    Tier3BinaryFuse16,
    /// Tier 4: `SBBF-256` fallback for very large (`> 12M`), un-deduplicated, or tight-RAM builds.
    Tier4Sbbf256,
}

/// Policy knobs guiding 4-tier [`DynamicFilter`] selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicFilterConfig {
    /// `true` when pushing into high-penalty scans (Parquet/CSV raw-slice pre-parse).
    pub high_penalty_pushdown: bool,
    /// Estimated `probe_rows / build_rows` selectivity leverage ratio.
    pub probe_build_ratio: f64,
    /// `true` when input keys are deduplicated (enables sharded BinaryFuse).
    pub deduplicated: bool,
    /// `true` under tight memory budget (forces zero-scratch `SBBF-256`).
    pub tight_ram: bool,
}

impl Default for DynamicFilterConfig {
    #[inline]
    fn default() -> Self {
        Self {
            high_penalty_pushdown: false,
            probe_build_ratio: 1.0,
            deduplicated: true,
            tight_ram: false,
        }
    }
}

/// Per-worker adaptive bypass gate monitoring `rows_kept / rows_probed` over 4,096-row windows.
///
/// Automatically bypasses AMQ probing when the pass rate strictly exceeds `60%`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelectivityGate {
    probed: u32,
    kept: u32,
    bypassed: bool,
    bypass_trips: u32,
}

impl SelectivityGate {
    /// Creates an active [`SelectivityGate`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            probed: 0,
            kept: 0,
            bypassed: false,
            bypass_trips: 0,
        }
    }
    /// Returns `true` while AMQ probing remains active.
    #[inline(always)]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !self.bypassed
    }
    /// Returns `true` once adaptive bypass has tripped (`pass_rate > 60%`).
    #[inline(always)]
    #[must_use]
    pub const fn is_bypassed(&self) -> bool {
        self.bypassed
    }
    /// Records `probed` tested rows and `kept` surviving rows; bypasses if pass rate `> 60%`.
    #[inline]
    pub fn record_batch(&mut self, probed: u32, kept: u32) {
        if self.bypassed {
            return;
        }
        self.probed = self.probed.saturating_add(probed);
        self.kept = self.kept.saturating_add(kept);
        if self.probed >= SELECTIVITY_WINDOW {
            if u64::from(self.kept) * 100 > u64::from(self.probed) * 60 {
                self.bypassed = true;
                self.bypass_trips = self.bypass_trips.saturating_add(1);
            } else {
                self.probed = 0;
                self.kept = 0;
            }
        }
    }
    /// Resets the gate to active state.
    #[inline]
    pub fn reset(&mut self) {
        (self.probed, self.kept, self.bypassed) = (0, 0, false);
    }
    /// Returns how many times this gate has tripped into bypass mode.
    #[inline]
    #[must_use]
    pub const fn bypass_trips(&self) -> u32 {
        self.bypass_trips
    }
}

/// 256-bit register-blocked Split-Block Bloom Filter (`[u32; 8]` blocks, 0 B build scratch).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sbbf256 {
    shift: u32,
    mask: usize,
    blocks: Vec<[u32; 8]>,
}

impl Sbbf256 {
    /// Allocates an empty [`Sbbf256`] sized for `expected_ndv` distinct keys (`>= 10 bits/key`).
    #[must_use]
    pub fn with_ndv(expected_ndv: usize) -> Self {
        let num_blocks = expected_ndv
            .saturating_mul(10)
            .max(256)
            .div_ceil(256)
            .next_power_of_two()
            .max(1);
        Self {
            shift: 64 - num_blocks.trailing_zeros().min(63),
            mask: num_blocks - 1,
            blocks: vec![[0u32; 8]; num_blocks],
        }
    }

    /// Builds an [`Sbbf256`] directly from 64-bit hashes with zero scratch memory.
    #[must_use]
    pub fn from_hashes(hashes: &[u64]) -> Self {
        let mut f = Self::with_ndv(hashes.len());
        for &h in hashes {
            f.insert_hash(h);
        }
        f
    }

    fn build_parallel<T: Sync>(
        items: &[T],
        total_n: usize,
        min_chunk: usize,
        exec: Option<&dyn Executor>,
        insert_item: impl Fn(&mut Self, &T) + Sync,
    ) -> Self {
        const PAR_MIN: usize = 16_384;
        let workers = exec.map_or(1, |ex| ex.parallelism().min(items.len() / min_chunk));
        if workers <= 1 || total_n < PAR_MIN {
            let mut f = Self::with_ndv(total_n);
            for item in items {
                insert_item(&mut f, item);
            }
            return f;
        }
        let ex = exec.unwrap();
        let partials: SyncLock<Vec<Self>> = SyncLock::new(Vec::with_capacity(workers));
        let chunk_len = items.len().div_ceil(workers);
        ex.run_parallel(workers, &|wid, _| {
            let start = wid.saturating_mul(chunk_len);
            if start >= items.len() {
                return;
            }
            let end = (start + chunk_len).min(items.len());
            let mut local = Self::with_ndv(total_n);
            for item in &items[start..end] {
                insert_item(&mut local, item);
            }
            partials.with(|v| v.push(local));
        });
        let mut list = partials.into_inner();
        let Some(mut acc) = list.pop() else {
            return Self::with_ndv(total_n);
        };
        for other in &list {
            acc.merge_or(other);
        }
        acc
    }

    /// Builds an [`Sbbf256`] in parallel across `exec` workers via [`Self::merge_or`] when
    /// profitable, falling back to [`Self::from_hashes`] on single-worker or small inputs.
    #[must_use]
    pub fn from_hashes_parallel(hashes: &[u64], exec: Option<&dyn Executor>) -> Self {
        Self::build_parallel(hashes, hashes.len(), 8_192, exec, |f, &h| f.insert_hash(h))
    }

    /// Builds an [`Sbbf256`] directly from `i64` keys in parallel across `exec` workers.
    #[must_use]
    pub fn from_i64_parallel(keys: &[i64], seed: u64, exec: Option<&dyn Executor>) -> Self {
        Self::build_parallel(keys, keys.len(), 8_192, exec, |f, &k| {
            f.insert_hash(hash_numeric_i64(k, seed));
        })
    }

    /// Builds an [`Sbbf256`] in parallel from worker-partitioned hash chunks.
    #[cfg(feature = "engine-vec")]
    #[must_use]
    pub(crate) fn from_hash_chunks_parallel(
        chunks: &[&[u64]],
        total_n: usize,
        exec: Option<&dyn Executor>,
    ) -> Self {
        Self::build_parallel(chunks, total_n, 1, exec, |f, c| {
            for &h in *c {
                f.insert_hash(h);
            }
        })
    }

    #[inline(always)]
    const fn block_mask(h: u64) -> [u32; 8] {
        let k = (h ^ (h >> 32)) as u32;
        [
            1u32 << (k.wrapping_mul(SBBF_SALT[0]) >> 27),
            1u32 << (k.wrapping_mul(SBBF_SALT[1]) >> 27),
            1u32 << (k.wrapping_mul(SBBF_SALT[2]) >> 27),
            1u32 << (k.wrapping_mul(SBBF_SALT[3]) >> 27),
            1u32 << (k.wrapping_mul(SBBF_SALT[4]) >> 27),
            1u32 << (k.wrapping_mul(SBBF_SALT[5]) >> 27),
            1u32 << (k.wrapping_mul(SBBF_SALT[6]) >> 27),
            1u32 << (k.wrapping_mul(SBBF_SALT[7]) >> 27),
        ]
    }

    #[inline(always)]
    const fn block_index(&self, h: u64) -> usize {
        if self.mask == 0 {
            0
        } else {
            ((h >> self.shift) as usize) & self.mask
        }
    }

    /// Inserts a 64-bit hash into its 256-bit block.
    #[inline(always)]
    pub fn insert_hash(&mut self, h: u64) {
        let idx = self.block_index(h);
        let m = Self::block_mask(h);
        let b = &mut self.blocks[idx];
        for i in 0..8 {
            b[i] |= m[i];
        }
    }

    /// Tests whether a 64-bit hash may belong to the filter (zero false negatives).
    #[inline(always)]
    #[must_use]
    pub fn contains_hash(&self, h: u64) -> bool {
        let k = (h ^ (h >> 32)) as u32;
        let b = &self.blocks[self.block_index(h)];
        let hit = (b[0] >> (k.wrapping_mul(SBBF_SALT[0]) >> 27))
            & (b[1] >> (k.wrapping_mul(SBBF_SALT[1]) >> 27))
            & (b[2] >> (k.wrapping_mul(SBBF_SALT[2]) >> 27))
            & (b[3] >> (k.wrapping_mul(SBBF_SALT[3]) >> 27))
            & (b[4] >> (k.wrapping_mul(SBBF_SALT[4]) >> 27))
            & (b[5] >> (k.wrapping_mul(SBBF_SALT[5]) >> 27))
            & (b[6] >> (k.wrapping_mul(SBBF_SALT[6]) >> 27))
            & (b[7] >> (k.wrapping_mul(SBBF_SALT[7]) >> 27));
        (hit & 1) != 0
    }

    /// Merges `other` into `self` via block-wise bitwise OR.
    pub fn merge_or(&mut self, other: &Self) {
        debug_assert_eq!(
            (self.blocks.len(), self.shift),
            (other.blocks.len(), other.shift)
        );
        for (dst, src) in self.blocks.iter_mut().zip(&other.blocks) {
            for i in 0..8 {
                dst[i] |= src[i];
            }
        }
    }

    /// Returns the number of 256-bit blocks.
    #[inline]
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    /// Returns storage size in bytes.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.blocks.len() * 32
    }
}

trait FuseWord: Copy + Default + Send + Sync + Eq {
    fn from_hash(h: u64) -> Self;
    fn bit_xor(self, rhs: Self) -> Self;
}
impl FuseWord for u8 {
    #[inline(always)]
    fn from_hash(h: u64) -> Self {
        (h ^ (h >> 32)) as u8
    }
    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}
impl FuseWord for u16 {
    #[inline(always)]
    fn from_hash(h: u64) -> Self {
        (h ^ (h >> 32)) as u16
    }
    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}

/// Contiguous `P x L_shard` radix-sharded 3-wise Binary Fuse filter parameterized by `W`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShardedBinaryFuse<W> {
    shard_shift: u32,
    shard_array_len: usize,
    seg_len: usize,
    seg_len_mask: usize,
    seg_count_len: usize,
    shard_seeds: Vec<u64>,
    fingerprints: Vec<W>,
}

#[inline(always)]
fn fuse_triple(
    mh: u64,
    seg_count_len: usize,
    seg_len: usize,
    mask: usize,
) -> (usize, usize, usize) {
    let h0 = (((mh as u128) * (seg_count_len as u128)) >> 64) as usize;
    let h1 = (h0 + seg_len) ^ (((mh >> 18) as usize) & mask);
    let h2 = (h0 + seg_len * 2) ^ ((mh as usize) & mask);
    (h0, h1, h2)
}

impl<W: FuseWord> ShardedBinaryFuse<W> {
    fn choose_num_shards(n: usize, exec: Option<&dyn Executor>) -> usize {
        let target_shards = n.div_ceil(32_768).next_power_of_two().clamp(1, 256);
        let par_hint = exec.map_or(1, Executor::parallelism);
        if n >= 32_768 && par_hint > 1 {
            target_shards.max(par_hint.next_power_of_two().min(64))
        } else {
            target_shards
        }
    }

    fn try_build_from_slice<T: Copy + Sync>(
        items: &[T],
        hash_fn: impl Fn(T) -> u64 + Sync + Copy,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        let n = items.len();
        if n == 0 {
            return Some(Self::empty());
        }
        let num_shards = Self::choose_num_shards(n, exec);
        let shard_bits = num_shards.trailing_zeros();
        let shard_shift = if shard_bits == 0 { 64 } else { 64 - shard_bits };
        if let Some(ex) = exec
            && num_shards > 1
            && ex.parallelism() > 1
            && n >= 32_768
        {
            let workers = ex.parallelism().min(n / 8_192).max(1);
            let chunk_len = n.div_ceil(workers);
            let worker_slots: Vec<SyncLock<Vec<Vec<u64>>>> =
                (0..workers).map(|_| SyncLock::new(Vec::new())).collect();
            ex.run_parallel(workers, &|wid, _| {
                let start = wid.saturating_mul(chunk_len);
                let end = (start + chunk_len).min(n);
                let mut local: Vec<Vec<u64>> = (0..num_shards)
                    .map(|_| Vec::with_capacity((end - start) / num_shards + 16))
                    .collect();
                for &item in &items[start..end] {
                    let h = hash_fn(item);
                    local[(h >> shard_shift) as usize].push(h);
                }
                worker_slots[wid].with(|dst| *dst = local);
            });
            let worker_shards: Vec<Vec<Vec<u64>>> =
                worker_slots.into_iter().map(SyncLock::into_inner).collect();
            return Self::try_build_from_worker_shards(
                &worker_shards,
                num_shards,
                max_retries,
                exec,
            );
        }
        let mut shards: Vec<Vec<u64>> = (0..num_shards)
            .map(|_| Vec::with_capacity(n / num_shards + 16))
            .collect();
        if shard_bits == 0 {
            for &item in items {
                shards[0].push(hash_fn(item));
            }
        } else {
            for &item in items {
                let h = hash_fn(item);
                shards[(h >> shard_shift) as usize].push(h);
            }
        }
        for s in &mut shards {
            s.sort_unstable();
            s.dedup();
        }
        Self::peel_deduped_shards(&shards, shard_shift, max_retries, exec)
    }

    fn try_build_from_hashes(
        hashes: &[u64],
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        Self::try_build_from_slice(hashes, |h| h, max_retries, exec)
    }

    fn try_build_from_i64_slice(
        keys: &[i64],
        seed: u64,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        Self::try_build_from_slice(keys, |k| hash_numeric_i64(k, seed), max_retries, exec)
    }

    /// Merges pre-sharded per-worker hash buckets (`worker_shards[w][s]`), deduplicates each
    /// shard in parallel, and peels each shard in parallel.
    fn try_build_from_worker_shards(
        worker_shards: &[Vec<Vec<u64>>],
        num_shards: usize,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        debug_assert!(num_shards.is_power_of_two());
        let shard_bits = num_shards.trailing_zeros();
        let shard_shift = if shard_bits == 0 { 64 } else { 64 - shard_bits };
        let merged_slots: Vec<SyncLock<Vec<u64>>> =
            (0..num_shards).map(|_| SyncLock::new(Vec::new())).collect();
        let merge_one = |s: usize| {
            let cap: usize = worker_shards.iter().map(|w| w[s].len()).sum();
            let mut v = Vec::with_capacity(cap);
            for w in worker_shards {
                v.extend_from_slice(&w[s]);
            }
            v.sort_unstable();
            v.dedup();
            merged_slots[s].with(|dst| *dst = v);
        };
        if let Some(ex) = exec
            && num_shards > 1
            && ex.parallelism() > 1
        {
            ex.run_parallel(num_shards.min(ex.parallelism()).max(1), &|wid, active| {
                let mut s = wid;
                while s < num_shards {
                    merge_one(s);
                    s += active;
                }
            });
        } else {
            for s in 0..num_shards {
                merge_one(s);
            }
        }
        let shards: Vec<Vec<u64>> = merged_slots.into_iter().map(SyncLock::into_inner).collect();
        Self::peel_deduped_shards(&shards, shard_shift, max_retries, exec)
    }

    fn empty() -> Self {
        Self {
            shard_shift: 64,
            shard_array_len: 12,
            seg_len: 4,
            seg_len_mask: 3,
            seg_count_len: 4,
            shard_seeds: vec![0],
            fingerprints: vec![W::default(); 12],
        }
    }

    fn peel_deduped_shards(
        shards: &[Vec<u64>],
        shard_shift: u32,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        let num_shards = shards.len();
        let max_n = shards.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let exp_f = ln_f64(max_n as f64) / ln_f64(3.33) + 2.25;
        let seg_len = (1usize << (if exp_f < 0.0 { 0 } else { exp_f as u32 }).min(18)).max(4);
        let seg_len_mask = seg_len - 1;
        let factor = (0.875 + 0.25 * ln_f64(1_000_000.0) / ln_f64(max_n.max(2) as f64)).max(1.125);
        let seg_count = ceil_usize((max_n as f64) * factor).div_ceil(seg_len).max(3);
        let (shard_array_len, seg_count_len) = (seg_count * seg_len, (seg_count - 2) * seg_len);

        let peel_one = |s_idx: usize, keys: &[u64]| -> Option<(u64, Vec<W>)> {
            let m = keys.len();
            if m == 0 {
                return Some((0, vec![W::default(); shard_array_len]));
            }
            let (mut t2c, mut t2h) = (vec![0u8; shard_array_len], vec![0u64; shard_array_len]);
            let (mut alone, mut rev_h, mut rev_i) = (
                Vec::with_capacity(shard_array_len),
                Vec::with_capacity(m),
                Vec::with_capacity(m),
            );
            let mut seed =
                0x243f_6a88_85a3_08d3_u64 ^ mix64((s_idx as u64).wrapping_add(0x517c_c1b7));
            for _ in 0..max_retries.max(1) {
                t2c.fill(0);
                t2h.fill(0);
                alone.clear();
                rev_h.clear();
                rev_i.clear();
                let mut overflow = false;
                for &k in keys {
                    let mh = mix64(k.wrapping_add(seed));
                    let (h0, h1, h2) = fuse_triple(mh, seg_count_len, seg_len, seg_len_mask);
                    if t2c[h0] == 255 || t2c[h1] == 255 || t2c[h2] == 255 {
                        overflow = true;
                        break;
                    }
                    for u in [h0, h1, h2] {
                        t2c[u] += 1;
                        t2h[u] ^= mh;
                    }
                }
                if !overflow {
                    for (v, &deg) in t2c.iter().enumerate() {
                        if deg == 1 {
                            alone.push(v as u32);
                        }
                    }
                    while let Some(v_u32) = alone.pop() {
                        let v = v_u32 as usize;
                        if t2c[v] != 1 {
                            continue;
                        }
                        let mh = t2h[v];
                        let (h0, h1, h2) = fuse_triple(mh, seg_count_len, seg_len, seg_len_mask);
                        rev_h.push(mh);
                        rev_i.push(if v == h0 {
                            0u8
                        } else if v == h1 {
                            1
                        } else {
                            2
                        });
                        for u in [h0, h1, h2] {
                            t2c[u] = t2c[u].wrapping_sub(1);
                            t2h[u] ^= mh;
                            if u != v && t2c[u] == 1 {
                                alone.push(u as u32);
                            }
                        }
                    }
                    if rev_h.len() == m {
                        let mut fps = vec![W::default(); shard_array_len];
                        for i in (0..m).rev() {
                            let mh = rev_h[i];
                            let (h0, h1, h2) =
                                fuse_triple(mh, seg_count_len, seg_len, seg_len_mask);
                            let fp = W::from_hash(mh);
                            match rev_i[i] {
                                0 => fps[h0] = fp.bit_xor(fps[h1]).bit_xor(fps[h2]),
                                1 => fps[h1] = fp.bit_xor(fps[h0]).bit_xor(fps[h2]),
                                _ => fps[h2] = fp.bit_xor(fps[h0]).bit_xor(fps[h1]),
                            }
                        }
                        return Some((seed, fps));
                    }
                }
                seed = mix64(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
            }
            None
        };

        let mut shard_seeds = vec![0u64; num_shards];
        let mut fingerprints = vec![W::default(); num_shards * shard_array_len];
        if let Some(ex) = exec
            && num_shards > 1
            && ex.parallelism() > 1
        {
            type ShardRes<W> = SyncLock<Option<(u64, Vec<W>)>>;
            let slots: Vec<ShardRes<W>> = (0..num_shards).map(|_| SyncLock::new(None)).collect();
            ex.run_parallel(num_shards.min(ex.parallelism()).max(1), &|wid, active| {
                let mut s = wid;
                while s < num_shards {
                    if let Some(res) = peel_one(s, &shards[s]) {
                        slots[s].with(|slot| *slot = Some(res));
                    }
                    s += active;
                }
            });
            for (s, slot) in slots.into_iter().enumerate() {
                let (seed, fps) = slot.into_inner()?;
                shard_seeds[s] = seed;
                fingerprints[s * shard_array_len..(s + 1) * shard_array_len].copy_from_slice(&fps);
            }
        } else {
            for (s, keys) in shards.iter().enumerate() {
                let (seed, fps) = peel_one(s, keys)?;
                shard_seeds[s] = seed;
                fingerprints[s * shard_array_len..(s + 1) * shard_array_len].copy_from_slice(&fps);
            }
        }
        Some(Self {
            shard_shift,
            shard_array_len,
            seg_len,
            seg_len_mask,
            seg_count_len,
            shard_seeds,
            fingerprints,
        })
    }

    #[inline(always)]
    fn contains_hash(&self, h: u64) -> bool {
        let shard = if self.shard_shift == 64 {
            0
        } else {
            (h >> self.shard_shift) as usize
        };
        let mh = mix64(h.wrapping_add(self.shard_seeds[shard]));
        let (h0, h1, h2) = fuse_triple(mh, self.seg_count_len, self.seg_len, self.seg_len_mask);
        let base = shard * self.shard_array_len;
        let f = self.fingerprints[base + h0]
            .bit_xor(self.fingerprints[base + h1])
            .bit_xor(self.fingerprints[base + h2]);
        f == W::from_hash(mh)
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.fingerprints.len() * core::mem::size_of::<W>() + self.shard_seeds.len() * 8
    }
}

#[derive(Debug, Clone, PartialEq)]
enum FilterRepr {
    AlwaysFalse,
    ExactDenseBitset {
        min: i64,
        span: u64,
        bits: Vec<u64>,
    },
    ExactInList {
        i64_sorted: Option<Vec<i64>>,
        scalars: Vec<ScalarValue>,
        sorted_hashes: Vec<u64>,
    },
    Sbbf256 {
        filter: Sbbf256,
        tier4: bool,
    },
    ShardedFuse8(ShardedBinaryFuse<u8>),
    ShardedFuse16(ShardedBinaryFuse<u16>),
}

/// Four-tier dynamic join/pushdown filter carrying `[min, max]` zone-map bounds and an exact or
/// approximate membership structure in `crate::model::columnar::hash`'s unified hash space.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicFilter {
    col: usize,
    seed: u64,
    build_rows: usize,
    bounds: Option<(ScalarValue, ScalarValue)>,
    repr: FilterRepr,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DynamicFilter>();
};

macro_rules! dispatch_i64_repr {
    ($self:expr, $empty:expr, $scan:ident) => {{
        let seed = $self.seed;
        let int_bounds = $self.int_bounds();
        match &$self.repr {
            FilterRepr::AlwaysFalse => $empty,
            FilterRepr::ExactDenseBitset { min, span, bits } => {
                let (min_u, span_u) = (*min as u64, *span);
                $scan!(k => {
                    let off = (k as u64).wrapping_sub(min_u);
                    off < span_u && (bits[(off as usize) >> 6] & (1u64 << (off & 63))) != 0
                })
            }
            FilterRepr::ExactInList {
                i64_sorted: Some(sorted),
                ..
            } => {
                if sorted.len() <= 16 {
                    $scan!(k => sorted.iter().fold(false, |acc, &v| acc | (v == k)))
                } else {
                    $scan!(k => sorted.binary_search(&k).is_ok())
                }
            }
            FilterRepr::ExactInList { sorted_hashes, .. } => {
                if let Some((lo, hi)) = int_bounds {
                    $scan!(k => k >= lo && k <= hi && sorted_hashes.binary_search(&hash_numeric_i64(k, seed)).is_ok())
                } else {
                    $scan!(k => sorted_hashes.binary_search(&hash_numeric_i64(k, seed)).is_ok())
                }
            }
            FilterRepr::Sbbf256 { filter, .. } => {
                if let Some((lo, hi)) = int_bounds {
                    $scan!(k => k >= lo && k <= hi && filter.contains_hash(hash_numeric_i64(k, seed)))
                } else {
                    $scan!(k => filter.contains_hash(hash_numeric_i64(k, seed)))
                }
            }
            FilterRepr::ShardedFuse8(f) => {
                if let Some((lo, hi)) = int_bounds {
                    $scan!(k => k >= lo && k <= hi && f.contains_hash(hash_numeric_i64(k, seed)))
                } else {
                    $scan!(k => f.contains_hash(hash_numeric_i64(k, seed)))
                }
            }
            FilterRepr::ShardedFuse16(f) => {
                if let Some((lo, hi)) = int_bounds {
                    $scan!(k => k >= lo && k <= hi && f.contains_hash(hash_numeric_i64(k, seed)))
                } else {
                    $scan!(k => f.contains_hash(hash_numeric_i64(k, seed)))
                }
            }
        }
    }};
}

impl DynamicFilter {
    /// Constructs a Tier 0 `AlwaysFalse` filter for `col` (empty build side).
    #[inline]
    #[must_use]
    pub const fn always_false(col: usize, seed: u64) -> Self {
        Self {
            col,
            seed,
            build_rows: 0,
            bounds: None,
            repr: FilterRepr::AlwaysFalse,
        }
    }

    /// Builds a 4-tier [`DynamicFilter`] from signed 64-bit integer build keys.
    #[must_use]
    pub fn build_from_i64(
        col: usize,
        mut keys: Vec<i64>,
        seed: u64,
        config: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> Self {
        if keys.is_empty() {
            return Self::always_false(col, seed);
        }
        let n = keys.len();
        let (min_k, max_k) = if let Some(ex) = exec
            && ex.parallelism() > 1
            && n >= 65_536
        {
            let workers = ex.parallelism().min(n / 16_384).max(1);
            let chunk_len = n.div_ceil(workers);
            let bounds_lock: SyncLock<(i64, i64)> = SyncLock::new((i64::MAX, i64::MIN));
            ex.run_parallel(workers, &|wid, _| {
                let start = wid.saturating_mul(chunk_len);
                if start >= n {
                    return;
                }
                let end = (start + chunk_len).min(n);
                let mut mn = keys[start];
                let mut mx = mn;
                for &k in &keys[start + 1..end] {
                    mn = mn.min(k);
                    mx = mx.max(k);
                }
                bounds_lock.with(|(gmn, gmx)| {
                    *gmn = (*gmn).min(mn);
                    *gmx = (*gmx).max(mx);
                });
            });
            bounds_lock.into_inner()
        } else {
            keys.iter()
                .fold((keys[0], keys[0]), |(mn, mx), &k| (mn.min(k), mx.max(k)))
        };
        let bounds = Some((ScalarValue::Int64(min_k), ScalarValue::Int64(max_k)));
        let span = ((max_k as i128) - (min_k as i128)) as u64;

        let (build_rows, repr) = if span < TIER1_MAX_DENSE_SPAN {
            let mut bits = vec![0u64; ((span as usize) + 1).div_ceil(64)];
            for &k in &keys {
                let off = (k as u64).wrapping_sub(min_k as u64) as usize;
                bits[off >> 6] |= 1u64 << (off & 63);
            }
            (
                n,
                FilterRepr::ExactDenseBitset {
                    min: min_k,
                    span: span + 1,
                    bits,
                },
            )
        } else if config.deduplicated && n <= 2_048 {
            keys.sort_unstable();
            keys.dedup();
            let distinct = keys.len();
            if distinct <= TIER1_MAX_KEYS {
                let mut sorted_hashes: Vec<u64> =
                    keys.iter().map(|&k| hash_numeric_i64(k, seed)).collect();
                sorted_hashes.sort_unstable();
                let scalars = keys.iter().map(|&k| ScalarValue::Int64(k)).collect();
                (
                    distinct,
                    FilterRepr::ExactInList {
                        i64_sorted: Some(keys),
                        scalars,
                        sorted_hashes,
                    },
                )
            } else {
                (
                    distinct,
                    FilterRepr::Sbbf256 {
                        filter: Sbbf256::from_i64_parallel(&keys, seed, exec),
                        tier4: false,
                    },
                )
            }
        } else {
            (n, select_amq_repr_i64(&keys, seed, config, exec))
        };
        Self {
            col,
            seed,
            build_rows,
            bounds,
            repr,
        }
    }

    /// Builds a 4-tier [`DynamicFilter`] from already-hashed, 64-way radix-sharded `i64` build
    /// keys (`worker_hashes[w][s]` where `s = (h >> 58) as usize`).
    #[cfg(feature = "engine-vec")]
    #[must_use]
    pub(crate) fn build_from_i64_radix_shards(
        col: usize,
        worker_hashes: &[Vec<Vec<u64>>],
        total_rows: usize,
        bounds_i64: (i64, i64),
        seed: u64,
        config: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> Self {
        if total_rows == 0 {
            return Self::always_false(col, seed);
        }
        let bounds = Some((
            ScalarValue::Int64(bounds_i64.0),
            ScalarValue::Int64(bounds_i64.1),
        ));
        let num_shards = worker_hashes.first().map_or(0, Vec::len);
        let mk_sbbf = |tier4| {
            let chunks: Vec<&[u64]> = worker_hashes
                .iter()
                .flat_map(|w| w.iter())
                .filter(|v| !v.is_empty())
                .map(Vec::as_slice)
                .collect();
            FilterRepr::Sbbf256 {
                filter: Sbbf256::from_hash_chunks_parallel(&chunks, total_rows, exec),
                tier4,
            }
        };
        let repr = if total_rows <= TIER2_MAX_KEYS {
            mk_sbbf(false)
        } else if total_rows > TIER3_MAX_KEYS || !config.deduplicated || config.tight_ram {
            mk_sbbf(true)
        } else {
            let (want_f16, want_f8) = want_fuse_tiers(total_rows, config);
            let ok_s = num_shards.is_power_of_two() && num_shards >= 1;
            if want_f16
                && ok_s
                && let Some(f) = ShardedBinaryFuse::<u16>::try_build_from_worker_shards(
                    worker_hashes,
                    num_shards,
                    8,
                    exec,
                )
            {
                FilterRepr::ShardedFuse16(f)
            } else if want_f8
                && ok_s
                && let Some(f) = ShardedBinaryFuse::<u8>::try_build_from_worker_shards(
                    worker_hashes,
                    num_shards,
                    8,
                    exec,
                )
            {
                FilterRepr::ShardedFuse8(f)
            } else {
                mk_sbbf(false)
            }
        };
        Self {
            col,
            seed,
            build_rows: total_rows,
            bounds,
            repr,
        }
    }

    /// Builds a 4-tier [`DynamicFilter`] from hashes, `[min, max]` bounds, and optional small
    /// exact scalar set (`<= 150`).
    #[must_use]
    pub fn build_from_hashes(
        col: usize,
        mut hashes: Vec<u64>,
        bounds: Option<(ScalarValue, ScalarValue)>,
        exact_scalars: Option<Vec<ScalarValue>>,
        seed: u64,
        config: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> Self {
        let n = hashes.len();
        if n == 0 {
            return Self::always_false(col, seed);
        }
        let bounds = bounds.filter(|(lo, hi)| {
            !matches!(lo, ScalarValue::Float64(v) if v.is_nan())
                && !matches!(hi, ScalarValue::Float64(v) if v.is_nan())
        });
        let (build_rows, repr) = match exact_scalars {
            Some(scalars) if !scalars.is_empty() && scalars.len() <= TIER1_MAX_KEYS => {
                hashes.sort_unstable();
                hashes.dedup();
                let i64_sorted = if scalars.iter().all(|s| matches!(s, ScalarValue::Date32(_)))
                    || scalars
                        .iter()
                        .all(|s| matches!(s, ScalarValue::Int32(_) | ScalarValue::Int64(_)))
                {
                    let mut vals: Vec<i64> = scalars
                        .iter()
                        .filter_map(|s| match *s {
                            ScalarValue::Int32(v) | ScalarValue::Date32(v) => Some(i64::from(v)),
                            ScalarValue::Int64(v) => Some(v),
                            _ => None,
                        })
                        .collect();
                    vals.sort_unstable();
                    vals.dedup();
                    Some(vals)
                } else {
                    None
                };
                (
                    scalars.len(),
                    FilterRepr::ExactInList {
                        i64_sorted,
                        scalars,
                        sorted_hashes: hashes,
                    },
                )
            }
            _ => (n, select_amq_repr(&hashes, n, config, exec)),
        };
        Self {
            col,
            seed,
            build_rows,
            bounds,
            repr,
        }
    }

    /// Returns the projected probe column index targeted by this filter.
    #[inline]
    #[must_use]
    pub const fn col(&self) -> usize {
        self.col
    }
    /// Returns the 64-bit hash seed used by this filter.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }
    /// Returns the build key count recorded for this filter.
    #[inline]
    #[must_use]
    pub const fn build_rows(&self) -> usize {
        self.build_rows
    }
    /// Returns the carried `[min, max]` scalar bounds, if available.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> Option<&(ScalarValue, ScalarValue)> {
        self.bounds.as_ref()
    }
    /// Returns `true` for Tier 0 (`AlwaysFalse`).
    #[inline]
    #[must_use]
    pub const fn is_always_false(&self) -> bool {
        matches!(self.repr, FilterRepr::AlwaysFalse)
    }
    /// Returns `true` when membership is exact (0% FPR: Tier 0 or Tier 1).
    #[inline]
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        matches!(
            self.repr,
            FilterRepr::AlwaysFalse
                | FilterRepr::ExactDenseBitset { .. }
                | FilterRepr::ExactInList { .. }
        )
    }

    /// Returns `true` when [`Self::eval_column`] is exact (0% FPR and 0% FNR) for probing a
    /// column of `probe_ty` against a build column of `build_ty`.
    #[inline]
    #[must_use]
    pub fn is_exact_for_types(&self, probe_ty: &LogicalType, build_ty: &LogicalType) -> bool {
        match &self.repr {
            FilterRepr::AlwaysFalse => true,
            FilterRepr::ExactDenseBitset { .. } => {
                (matches!(probe_ty, LogicalType::Int32 | LogicalType::Int64)
                    && matches!(build_ty, LogicalType::Int32 | LogicalType::Int64))
                    || (*probe_ty == LogicalType::Date32 && *build_ty == LogicalType::Date32)
            }
            FilterRepr::ExactInList { i64_sorted, .. } => {
                if (matches!(probe_ty, LogicalType::Int32 | LogicalType::Int64)
                    && matches!(build_ty, LogicalType::Int32 | LogicalType::Int64))
                    || (*probe_ty == LogicalType::Date32 && *build_ty == LogicalType::Date32)
                {
                    i64_sorted.is_some()
                } else {
                    probe_ty == build_ty
                        && matches!(
                            probe_ty,
                            LogicalType::Utf8 | LogicalType::Binary | LogicalType::Bool
                        )
                }
            }
            _ => false,
        }
    }
    /// Returns the runtime [`DynamicFilterTier`] selected for this filter.
    #[inline]
    #[must_use]
    pub const fn tier(&self) -> DynamicFilterTier {
        match self.repr {
            FilterRepr::AlwaysFalse => DynamicFilterTier::Tier0AlwaysFalse,
            FilterRepr::ExactDenseBitset { .. } | FilterRepr::ExactInList { .. } => {
                DynamicFilterTier::Tier1Exact
            }
            FilterRepr::Sbbf256 { tier4: false, .. } => DynamicFilterTier::Tier2Sbbf256,
            FilterRepr::Sbbf256 { tier4: true, .. } => DynamicFilterTier::Tier4Sbbf256,
            FilterRepr::ShardedFuse8(_) => DynamicFilterTier::Tier3BinaryFuse8,
            FilterRepr::ShardedFuse16(_) => DynamicFilterTier::Tier3BinaryFuse16,
        }
    }
    /// Returns approximate storage footprint in bytes.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match &self.repr {
            FilterRepr::AlwaysFalse => 0,
            FilterRepr::ExactDenseBitset { bits, .. } => bits.len() * 8,
            FilterRepr::ExactInList {
                i64_sorted,
                sorted_hashes,
                ..
            } => i64_sorted.as_ref().map_or(0, |v| v.len() * 8) + sorted_hashes.len() * 8,
            FilterRepr::Sbbf256 { filter, .. } => filter.byte_len(),
            FilterRepr::ShardedFuse8(f) => f.byte_len(),
            FilterRepr::ShardedFuse16(f) => f.byte_len(),
        }
    }

    /// Synthesizes zone-map [`ScanPredicate`]s (`Between`/`InList`/`Eq`) for RowGroup/PageIndex
    /// pruning before decompression.
    #[must_use]
    pub fn to_scan_predicates(&self) -> Vec<ScanPredicate> {
        if let FilterRepr::ExactInList { scalars, .. } = &self.repr {
            if scalars
                .iter()
                .any(|s| matches!(s, ScalarValue::Float64(v) if v.is_nan()))
            {
                return Vec::new();
            }
            if scalars.len() == 1 {
                return vec![ScanPredicate {
                    col: self.col,
                    op: PredicateOp::Cmp(CmpOp::Eq, scalars[0].clone()),
                }];
            }
            if scalars.len() <= 32 {
                return vec![ScanPredicate {
                    col: self.col,
                    op: PredicateOp::InList(scalars.clone()),
                }];
            }
        }
        let Some((lo, hi)) = &self.bounds else {
            return Vec::new();
        };
        if matches!(lo, ScalarValue::Float64(v) if v.is_nan())
            || matches!(hi, ScalarValue::Float64(v) if v.is_nan())
        {
            return Vec::new();
        }
        let op = if lo == hi {
            PredicateOp::Cmp(CmpOp::Eq, lo.clone())
        } else {
            PredicateOp::Between {
                lo: lo.clone(),
                hi: hi.clone(),
                lo_inclusive: true,
                hi_inclusive: true,
            }
        };
        vec![ScanPredicate { col: self.col, op }]
    }

    /// Tests whether a precomputed 64-bit hash (with `self.seed`) may match.
    #[inline(always)]
    #[must_use]
    pub fn may_match_hash(&self, h: u64) -> bool {
        match &self.repr {
            FilterRepr::AlwaysFalse => false,
            FilterRepr::ExactDenseBitset { .. } => true,
            FilterRepr::ExactInList { sorted_hashes, .. } => {
                sorted_hashes.binary_search(&h).is_ok()
            }
            FilterRepr::Sbbf256 { filter, .. } => filter.contains_hash(h),
            FilterRepr::ShardedFuse8(f) => f.contains_hash(h),
            FilterRepr::ShardedFuse16(f) => f.contains_hash(h),
        }
    }

    /// Tests whether signed 64-bit integer `key` may match (zero false negatives).
    #[inline(always)]
    #[must_use]
    pub fn may_match_i64(&self, key: i64) -> bool {
        match &self.repr {
            FilterRepr::AlwaysFalse => false,
            FilterRepr::ExactDenseBitset { min, span, bits } => {
                let off = (key as u64).wrapping_sub(*min as u64);
                off < *span && (bits[(off as usize) >> 6] & (1u64 << (off & 63))) != 0
            }
            FilterRepr::ExactInList {
                i64_sorted: Some(sorted),
                ..
            } => {
                if sorted.len() <= 16 {
                    sorted.iter().fold(false, |acc, &v| acc | (v == key))
                } else {
                    sorted.binary_search(&key).is_ok()
                }
            }
            _ => {
                if let Some((ScalarValue::Int64(lo), ScalarValue::Int64(hi))) = &self.bounds
                    && (key < *lo || key > *hi)
                {
                    return false;
                }
                self.may_match_hash(hash_numeric_i64(key, self.seed))
            }
        }
    }

    /// Tests whether a byte/UTF-8 slice may match (zero false negatives).
    #[inline(always)]
    #[must_use]
    pub fn may_match_bytes(&self, bytes: &[u8]) -> bool {
        match &self.repr {
            FilterRepr::AlwaysFalse => false,
            FilterRepr::ExactInList { scalars, .. } => scalars.iter().any(|s| match s {
                ScalarValue::Utf8(v) => v.as_bytes() == bytes,
                ScalarValue::Binary(v) => v.as_slice() == bytes,
                _ => false,
            }),
            _ => self.may_match_hash(hash_bytes(bytes, self.seed)),
        }
    }

    /// Tests whether a [`ScalarValue`] may match (zero false negatives).
    #[inline]
    #[must_use]
    pub fn may_match_scalar(&self, val: &ScalarValue) -> bool {
        if val.is_null_or_absent() {
            return false;
        }
        match val {
            ScalarValue::Int32(v) | ScalarValue::Date32(v) => self.may_match_i64(i64::from(*v)),
            ScalarValue::Int64(v) => self.may_match_i64(*v),
            ScalarValue::Utf8(s) => self.may_match_bytes(s.as_bytes()),
            ScalarValue::Binary(b) => self.may_match_bytes(b.as_slice()),
            other => match &self.repr {
                FilterRepr::AlwaysFalse => false,
                FilterRepr::ExactInList {
                    scalars,
                    sorted_hashes,
                    ..
                } => {
                    let h = hash_scalar(other, self.seed);
                    sorted_hashes.binary_search(&h).is_ok()
                        && scalars.iter().any(|s| scalars_semantically_equal(s, other))
                }
                _ => self.may_match_hash(hash_scalar(other, self.seed)),
            },
        }
    }

    /// Raw-slice pre-parse probe for CSV scans before parsing payload columns.
    #[inline]
    #[must_use]
    pub fn try_may_match_raw_csv_field(&self, field: &[u8], col_ty: &LogicalType) -> Option<bool> {
        if self.is_always_false() {
            return Some(false);
        }
        match col_ty {
            LogicalType::Int32 => {
                if field.is_empty() {
                    Some(false)
                } else {
                    parse_i64_fast(field)
                        .and_then(|v| i32::try_from(v).ok())
                        .map(|v| self.may_match_i64(i64::from(v)))
                }
            }
            LogicalType::Int64 => {
                if field.is_empty() {
                    Some(false)
                } else {
                    parse_i64_fast(field).map(|v| self.may_match_i64(v))
                }
            }
            LogicalType::UInt64 => {
                if field.is_empty() {
                    return Some(false);
                }
                let mut acc = 0u64;
                for &b in field {
                    if !b.is_ascii_digit() {
                        return None;
                    }
                    acc = acc.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
                }
                Some(i64::try_from(acc).map_or_else(
                    |_| self.may_match_hash(hash_numeric_u64(acc, self.seed)),
                    |v| self.may_match_i64(v),
                ))
            }
            LogicalType::Utf8 | LogicalType::Binary => Some(self.may_match_bytes(field)),
            _ => None,
        }
    }

    /// Evaluates this filter ONCE over a Parquet dictionary column's values into a `Vec<u64>` bitset.
    #[must_use]
    pub fn eval_dict_bitset(&self, dict_values: &ColumnVector<'_>) -> Vec<u64> {
        let len = dict_values.len();
        let mut bits = vec![0u64; len.div_ceil(64)];
        if self.is_always_false() || len == 0 {
            return bits;
        }
        let mut sel = Vec::with_capacity(len);
        self.eval_column(dict_values, None, len, &mut sel, None);
        for &id in &sel {
            bits[(id as usize) >> 6] |= 1u64 << (id & 63);
        }
        bits
    }

    #[inline]
    fn int_bounds(&self) -> Option<(i64, i64)> {
        match &self.bounds {
            Some((ScalarValue::Int64(lo), ScalarValue::Int64(hi))) => Some((*lo, *hi)),
            Some((ScalarValue::Int32(lo), ScalarValue::Int32(hi)))
            | Some((ScalarValue::Date32(lo), ScalarValue::Date32(hi))) => {
                Some((i64::from(*lo), i64::from(*hi)))
            }
            _ => None,
        }
    }

    fn eval_i64_values<T: Copy>(
        &self,
        vals: &[T],
        bm: Option<&super::ValidityBitmap>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        sel_out: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        macro_rules! run_pred {
            ($k:ident => $cond:expr) => {
                match (sel_in, bm) {
                    (None, None) => {
                        for (r, &raw_v) in vals[..raw_len].iter().enumerate() {
                            let $k = to_i64(raw_v);
                            if $cond {
                                sel_out.push(r as u32);
                            }
                        }
                    }
                    (None, Some(vbm)) => {
                        for (r, &raw_v) in vals[..raw_len].iter().enumerate() {
                            if vbm.is_valid(r) {
                                let $k = to_i64(raw_v);
                                if $cond {
                                    sel_out.push(r as u32);
                                }
                            }
                        }
                    }
                    (Some(s), None) => {
                        for &r_u32 in s {
                            let $k = to_i64(vals[r_u32 as usize]);
                            if $cond {
                                sel_out.push(r_u32);
                            }
                        }
                    }
                    (Some(s), Some(vbm)) => {
                        for &r_u32 in s {
                            let r = r_u32 as usize;
                            if vbm.is_valid(r) {
                                let $k = to_i64(vals[r]);
                                if $cond {
                                    sel_out.push(r_u32);
                                }
                            }
                        }
                    }
                }
            };
        }
        dispatch_i64_repr!(self, (), run_pred);
    }

    /// Hoisted raw-CSV batch evaluation for integer columns, avoiding per-row `FilterRepr`
    /// dispatch. `parse_at(row)` returns `Some(Some(val))` for a parsed integer, `Some(None)` for
    /// a NULL/empty cell, or `None` when parsing fails (caller defers to post-parse evaluation).
    #[cfg(feature = "fmt-csv")]
    pub(crate) fn eval_raw_csv_int(
        &self,
        row_count: usize,
        sel_in: Option<&[u32]>,
        sel_out: &mut Vec<u32>,
        mut parse_at: impl FnMut(usize) -> Option<Option<i64>>,
    ) -> bool {
        sel_out.clear();
        if self.is_always_false() {
            return true;
        }
        macro_rules! scan_raw {
            ($k:ident => $cond:expr) => {{
                match sel_in {
                    None => {
                        for r in 0..row_count {
                            let Some(opt_v) = parse_at(r) else {
                                return false;
                            };
                            if let Some($k) = opt_v
                                && ($cond)
                            {
                                sel_out.push(r as u32);
                            }
                        }
                    }
                    Some(s) => {
                        for &r_u32 in s {
                            let Some(opt_v) = parse_at(r_u32 as usize) else {
                                return false;
                            };
                            if let Some($k) = opt_v
                                && ($cond)
                            {
                                sel_out.push(r_u32);
                            }
                        }
                    }
                }
                true
            }};
        }
        dispatch_i64_repr!(self, true, scan_raw)
    }

    /// Evaluates this filter on `col`, writing surviving physical row indices into `sel_out`.
    pub fn eval_column(
        &self,
        col: &ColumnVector<'_>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        sel_out: &mut Vec<u32>,
        gate: Option<&mut SelectivityGate>,
    ) {
        sel_out.clear();
        let in_len = sel_in.map_or(raw_len, <[u32]>::len);
        if in_len == 0 || self.is_always_false() {
            return;
        }
        if !self.is_exact() && gate.as_ref().is_some_and(|g| g.is_bypassed()) {
            match sel_in {
                Some(s) => sel_out.extend_from_slice(s),
                None => sel_out.extend(0..raw_len as u32),
            }
            return;
        }
        let (bm, seed) = (col.validity(), self.seed);
        macro_rules! scan {
            ($r:ident => $cond:expr) => {
                match sel_in {
                    None => {
                        for $r in 0..raw_len {
                            if bm.is_none_or(|v| v.is_valid($r)) && ($cond) {
                                sel_out.push($r as u32);
                            }
                        }
                    }
                    Some(s) => {
                        for &r_u32 in s {
                            let $r = r_u32 as usize;
                            if bm.is_none_or(|v| v.is_valid($r)) && ($cond) {
                                sel_out.push(r_u32);
                            }
                        }
                    }
                }
            };
        }
        match (&col.logical_type, &col.data) {
            (
                LogicalType::Int64 | LogicalType::Decimal { scale: 0, .. },
                ColumnData::FlatI64(v),
            ) => self.eval_i64_values(v, bm, sel_in, raw_len, sel_out, |x| x),
            (
                LogicalType::Int32 | LogicalType::Date32 | LogicalType::Decimal { scale: 0, .. },
                ColumnData::FlatI32(v),
            ) => self.eval_i64_values(v, bm, sel_in, raw_len, sel_out, i64::from),
            (LogicalType::UInt64, ColumnData::FlatU64(v)) => scan!(r =>
                i64::try_from(v[r]).map_or_else(
                    |_| self.may_match_hash(hash_numeric_u64(v[r], seed)),
                    |x| self.may_match_i64(x),
                )
            ),
            (LogicalType::Timestamp64 { unit, .. }, ColumnData::FlatI64(v)) => {
                let u = *unit;
                scan!(r => self.may_match_hash(hash_numeric_decimal128(
                    timestamp_to_nanos(v[r], u),
                    0,
                    seed,
                )));
            }
            (
                LogicalType::Utf8 | LogicalType::Binary,
                ColumnData::StringView { views, buffers },
            ) => {
                let bufs = buffers.as_slice();
                if matches!(self.repr, FilterRepr::ExactInList { .. }) {
                    scan!(r => self.may_match_bytes(views[r].as_bytes(bufs)));
                } else {
                    scan!(r => self.may_match_hash(hash_string_view(views[r], bufs, seed)));
                }
            }
            (_, ColumnData::Dictionary { keys, values }) => {
                let db = self.eval_dict_bitset(values);
                scan!(r => {
                    let c = keys.get(r);
                    (db[c >> 6] & (1u64 << (c & 63))) != 0
                });
            }
            _ if matches!(self.repr, FilterRepr::ExactInList { .. }) => {
                scan!(r => self.may_match_scalar(&col.slice_row_typed_scalar(r)));
            }
            _ => scan!(r => self.may_match_hash(hash_col_row(col, r, seed))),
        }
        if let Some(g) = gate
            && !self.is_exact()
        {
            g.record_batch(in_len as u32, sel_out.len() as u32);
        }
    }
}

fn scalars_semantically_equal(a: &ScalarValue, b: &ScalarValue) -> bool {
    match (a, b) {
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            super::hash::f64_to_sortable_u64(*x) == super::hash::f64_to_sortable_u64(*y)
        }
        (ScalarValue::Float64(f), other) | (other, ScalarValue::Float64(f)) => {
            !f.is_nan()
                && super::predicate::scalar_as_decimal(other)
                    .and_then(|(v, s)| super::predicate::cmp_decimal_vs_f64(v, s, *f))
                    == Some(Ordering::Equal)
        }
        (
            ScalarValue::Timestamp64 {
                ticks: tx,
                unit: ux,
                ..
            },
            ScalarValue::Timestamp64 {
                ticks: ty,
                unit: uy,
                ..
            },
        ) => timestamp_to_nanos(*tx, *ux) == timestamp_to_nanos(*ty, *uy),
        _ => match (
            super::predicate::scalar_as_decimal(a),
            super::predicate::scalar_as_decimal(b),
        ) {
            (Some((vx, sx)), Some((vy, sy))) => {
                super::predicate::cmp_decimal128_exact(vx, sx, vy, sy) == Ordering::Equal
            }
            (None, None) => a == b,
            _ => false,
        },
    }
}

#[inline]
fn want_fuse_tiers(n: usize, config: DynamicFilterConfig) -> (bool, bool) {
    let want_f16 =
        config.high_penalty_pushdown && (n <= 4_000_000 || config.probe_build_ratio >= 2.0);
    let cache_cliff = (90_000..=130_000).contains(&n) || (8_000_000..=TIER3_MAX_KEYS).contains(&n);
    let want_f8 = !want_f16 && (cache_cliff || config.probe_build_ratio >= 4.0);
    (want_f16, want_f8)
}

fn select_amq_repr_i64(
    keys: &[i64],
    seed: u64,
    config: DynamicFilterConfig,
    exec: Option<&dyn Executor>,
) -> FilterRepr {
    let n = keys.len();
    if n <= TIER2_MAX_KEYS {
        return FilterRepr::Sbbf256 {
            filter: Sbbf256::from_i64_parallel(keys, seed, exec),
            tier4: false,
        };
    }
    if n > TIER3_MAX_KEYS || !config.deduplicated || config.tight_ram {
        return FilterRepr::Sbbf256 {
            filter: Sbbf256::from_i64_parallel(keys, seed, exec),
            tier4: true,
        };
    }
    let (want_f16, want_f8) = want_fuse_tiers(n, config);
    if want_f16
        && let Some(f) = ShardedBinaryFuse::<u16>::try_build_from_i64_slice(keys, seed, 8, exec)
    {
        return FilterRepr::ShardedFuse16(f);
    }
    if want_f8
        && let Some(f) = ShardedBinaryFuse::<u8>::try_build_from_i64_slice(keys, seed, 8, exec)
    {
        return FilterRepr::ShardedFuse8(f);
    }
    FilterRepr::Sbbf256 {
        filter: Sbbf256::from_i64_parallel(keys, seed, exec),
        tier4: false,
    }
}

fn select_amq_repr(
    hashes: &[u64],
    n: usize,
    config: DynamicFilterConfig,
    exec: Option<&dyn Executor>,
) -> FilterRepr {
    if n <= TIER2_MAX_KEYS {
        return FilterRepr::Sbbf256 {
            filter: Sbbf256::from_hashes_parallel(hashes, exec),
            tier4: false,
        };
    }
    if n > TIER3_MAX_KEYS || !config.deduplicated || config.tight_ram {
        return FilterRepr::Sbbf256 {
            filter: Sbbf256::from_hashes_parallel(hashes, exec),
            tier4: true,
        };
    }
    let (want_f16, want_f8) = want_fuse_tiers(n, config);
    if want_f16 && let Some(f) = ShardedBinaryFuse::<u16>::try_build_from_hashes(hashes, 8, exec) {
        return FilterRepr::ShardedFuse16(f);
    }
    if want_f8 && let Some(f) = ShardedBinaryFuse::<u8>::try_build_from_hashes(hashes, 8, exec) {
        return FilterRepr::ShardedFuse8(f);
    }
    FilterRepr::Sbbf256 {
        filter: Sbbf256::from_hashes_parallel(hashes, exec),
        tier4: false,
    }
}

/// Evaluates whether a `Between` predicate is tautologically TRUE for every row in a statistics
/// block (`null_count == 0`, `min >= lo`, `max <= hi`).
///
/// Always returns `false` for floating-point bounds/statistics because Parquet min/max statistics
/// exclude `NaN` values, which fail `Between`.
#[must_use]
pub fn eval_between_is_tautology(
    pred: &ScanPredicate,
    min: &ScalarValue,
    max: &ScalarValue,
    null_count: u64,
    row_count: u64,
) -> bool {
    if row_count == 0 || null_count > 0 || min.is_null_or_absent() || max.is_null_or_absent() {
        return false;
    }
    let PredicateOp::Between {
        lo,
        hi,
        lo_inclusive,
        hi_inclusive,
    } = &pred.op
    else {
        return false;
    };
    if lo.is_null_or_absent() || hi.is_null_or_absent() {
        return false;
    }
    if matches!(min, ScalarValue::Float64(_))
        || matches!(max, ScalarValue::Float64(_))
        || matches!(lo, ScalarValue::Float64(_))
        || matches!(hi, ScalarValue::Float64(_))
    {
        return false;
    }
    let (Some(min_lo), Some(max_hi)) = (
        super::predicate::cmp_stats_scalars_pub(min, lo),
        super::predicate::cmp_stats_scalars_pub(max, hi),
    ) else {
        return false;
    };
    let lo_ok = if *lo_inclusive {
        min_lo != Ordering::Less
    } else {
        min_lo == Ordering::Greater
    };
    let hi_ok = if *hi_inclusive {
        max_hi != Ordering::Greater
    } else {
        max_hi == Ordering::Less
    };
    lo_ok && hi_ok
}

/// Applies a slice of [`DynamicFilter`]s to `batch` using per-filter [`SelectivityGate`]s.
pub fn apply_dynamic_filters_to_batch(
    filters: &[Arc<DynamicFilter>],
    batch: &mut super::VectorBatch<'_>,
    sel_scratch: &mut Vec<u32>,
    gates: &mut Vec<SelectivityGate>,
) {
    if filters.is_empty() || batch.is_empty() {
        return;
    }
    if gates.len() != filters.len() {
        gates.resize(filters.len(), SelectivityGate::new());
    }
    let raw_len = batch.raw_len;
    for (i, df) in filters.iter().enumerate() {
        if df.is_always_false() {
            batch.sel = Some(Vec::new());
            return;
        }
        let Some(col) = batch.columns.get(df.col()) else {
            continue;
        };
        df.eval_column(
            col,
            batch.sel.as_deref(),
            raw_len,
            sel_scratch,
            Some(&mut gates[i]),
        );
        if sel_scratch.is_empty() {
            batch.sel = Some(Vec::new());
            return;
        }
        match &mut batch.sel {
            Some(dst) => {
                dst.clear();
                dst.extend_from_slice(sel_scratch);
            }
            None => batch.sel = Some(sel_scratch.clone()),
        }
    }
}

/// Intersects `df` into an existing dictionary validity bitset `dst_bits`.
#[inline]
pub fn intersect_dict_bitset(
    dst_bits: &mut [u64],
    df: &DynamicFilter,
    dict_vec: &ColumnVector<'_>,
) {
    for (d, s) in dst_bits.iter_mut().zip(df.eval_dict_bitset(dict_vec)) {
        *d &= s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_tier_selector_picks_expected_tiers_with_zero_false_negatives() {
        let seed = 0x1234_5678_9abc_def0;
        let t0 =
            DynamicFilter::build_from_i64(0, vec![], seed, DynamicFilterConfig::default(), None);
        assert_eq!(t0.tier(), DynamicFilterTier::Tier0AlwaysFalse);
        assert!(t0.is_always_false() && t0.is_exact() && !t0.may_match_i64(0));

        let dense: Vec<i64> = (100..500).step_by(2).collect();
        let t1d = DynamicFilter::build_from_i64(
            0,
            dense.clone(),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(t1d.tier(), DynamicFilterTier::Tier1Exact);
        for &k in &dense {
            assert!(t1d.may_match_i64(k) && !t1d.may_match_i64(k + 1));
        }

        let sparse: Vec<i64> = (0..100).map(|i| i * 1000).collect();
        let t1i = DynamicFilter::build_from_i64(
            0,
            sparse.clone(),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(t1i.tier(), DynamicFilterTier::Tier1Exact);
        for &k in &sparse {
            assert!(t1i.may_match_i64(k) && !t1i.may_match_i64(k + 1));
        }

        let mid: Vec<i64> = (0..2_000).map(|i| i * 17 - 5_000).collect();
        let t2 = DynamicFilter::build_from_i64(
            0,
            mid.clone(),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(t2.tier(), DynamicFilterTier::Tier2Sbbf256);
        for &k in &mid {
            assert!(t2.may_match_i64(k));
        }

        let big: Vec<i64> = (0..35_000).map(|i| i * 13 + 7).collect();
        let t3_16 = DynamicFilter::build_from_i64(
            0,
            big.clone(),
            seed,
            DynamicFilterConfig {
                high_penalty_pushdown: true,
                probe_build_ratio: 4.0,
                deduplicated: true,
                tight_ram: false,
            },
            None,
        );
        assert_eq!(t3_16.tier(), DynamicFilterTier::Tier3BinaryFuse16);
        for &k in &big {
            assert!(t3_16.may_match_i64(k));
        }
        let fps16 = (0..20_000i64)
            .filter(|&i| t3_16.may_match_i64(i * 13 + 8))
            .count();
        assert!(fps16 <= 5, "BinaryFuse16 FPR too high: {fps16}/20000");

        let t3_8 = DynamicFilter::build_from_i64(
            0,
            big.clone(),
            seed,
            DynamicFilterConfig {
                high_penalty_pushdown: false,
                probe_build_ratio: 5.0,
                deduplicated: true,
                tight_ram: false,
            },
            None,
        );
        assert_eq!(t3_8.tier(), DynamicFilterTier::Tier3BinaryFuse8);
        for &k in &big {
            assert!(t3_8.may_match_i64(k));
        }
    }

    #[test]
    fn sbbf256_merge_and_parallel_build_preserve_zero_false_negatives() {
        let (mut a, mut b) = (Sbbf256::with_ndv(1000), Sbbf256::with_ndv(1000));
        let ha: Vec<u64> = (0..500).map(|i| hash_numeric_i64(i, 7)).collect();
        let hb: Vec<u64> = (500..1000).map(|i| hash_numeric_i64(i, 7)).collect();
        for &h in &ha {
            a.insert_hash(h);
        }
        for &h in &hb {
            b.insert_hash(h);
        }
        a.merge_or(&b);
        for &h in ha.iter().chain(&hb) {
            assert!(a.contains_hash(h));
        }

        let big: Vec<u64> = (0..25_000).map(|i| hash_numeric_i64(i, 19)).collect();
        let seq = Sbbf256::from_hashes(&big);
        #[cfg(feature = "std")]
        {
            let exec = crate::host::ThreadPoolExecutor::new(4);
            let par = Sbbf256::from_hashes_parallel(&big, Some(&exec));
            assert_eq!(seq, par);
        }
        for &h in &big {
            assert!(seq.contains_hash(h));
        }
    }

    #[test]
    fn exact_in_list_matches_cross_type_numerics_and_timestamps() {
        use super::super::TimeUnit;
        let seed = 42;
        let df_i64 = DynamicFilter::build_from_i64(
            0,
            vec![1000, 5000],
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_i64.may_match_scalar(&ScalarValue::Float64(1000.0)));
        assert!(df_i64.may_match_scalar(&ScalarValue::Decimal128 {
            value: 100_000,
            precision: 18,
            scale: 2,
        }));
        assert!(!df_i64.may_match_scalar(&ScalarValue::Float64(1000.5)));

        let dec_val = ScalarValue::Decimal128 {
            value: 1_000,
            precision: 10,
            scale: 1,
        };
        let df_dec = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&dec_val, seed)],
            Some((dec_val.clone(), dec_val.clone())),
            Some(vec![dec_val]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_dec.may_match_scalar(&ScalarValue::Decimal128 {
            value: 10_000,
            precision: 10,
            scale: 2,
        }));
        assert!(df_dec.may_match_scalar(&ScalarValue::Int64(100)));

        let ts_s = ScalarValue::Timestamp64 {
            ticks: 5,
            unit: TimeUnit::Second,
            tz_id: 0,
        };
        let df_ts = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&ts_s, seed)],
            Some((ts_s.clone(), ts_s.clone())),
            Some(vec![ts_s]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_ts.may_match_scalar(&ScalarValue::Timestamp64 {
            ticks: 5_000,
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        }));
        assert!(!df_ts.may_match_scalar(&ScalarValue::Timestamp64 {
            ticks: 5_001,
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        }));
    }

    #[test]
    fn nan_bounds_omitted_and_float_between_not_tautological() {
        let df = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&ScalarValue::Float64(f64::NAN), 1)],
            Some((ScalarValue::Float64(f64::NAN), ScalarValue::Float64(10.0))),
            Some(vec![ScalarValue::Float64(f64::NAN)]),
            1,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df.bounds().is_none());
        assert!(df.to_scan_predicates().is_empty());

        let pred = ScanPredicate {
            col: 0,
            op: PredicateOp::Between {
                lo: ScalarValue::Float64(0.0),
                hi: ScalarValue::Float64(100.0),
                lo_inclusive: true,
                hi_inclusive: true,
            },
        };
        assert!(!eval_between_is_tautology(
            &pred,
            &ScalarValue::Float64(1.0),
            &ScalarValue::Float64(50.0),
            0,
            100,
        ));
    }

    #[test]
    fn raw_csv_int32_overflow_defers_to_parser() {
        let df = DynamicFilter::build_from_i64(
            0,
            vec![1, 2, 3],
            7,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(
            df.try_may_match_raw_csv_field(b"99999999999", &LogicalType::Int32),
            None
        );
        assert_eq!(
            df.try_may_match_raw_csv_field(b"2", &LogicalType::Int32),
            Some(true)
        );
    }

    #[test]
    fn selectivity_gate_bypasses_above_60_percent_over_4096_window() {
        let mut gate = SelectivityGate::new();
        gate.record_batch(2048, 1250);
        assert!(gate.is_active());
        gate.record_batch(2048, 1250);
        assert!(gate.is_bypassed() && gate.bypass_trips() == 1);

        // 50% selectivity stays active (does not trip).
        let mut active_gate = SelectivityGate::new();
        active_gate.record_batch(4096, 2048);
        assert!(active_gate.is_active());
    }

    #[test]
    fn date32_exact_in_list_requires_exact_values_not_hashes() {
        let seed = 11;
        let d1 = ScalarValue::Date32(19_000);
        let d2 = ScalarValue::Date32(25_000);
        let df_date = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&d1, seed), hash_scalar(&d2, seed)],
            Some((d1.clone(), d2.clone())),
            Some(vec![d1, d2]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_date.is_exact_for_types(&LogicalType::Date32, &LogicalType::Date32));
        assert!(!df_date.is_exact_for_types(&LogicalType::Int32, &LogicalType::Date32));
        assert!(df_date.may_match_i64(19_000) && !df_date.may_match_i64(19_001));

        // Mixed/non-Date32 exact scalars leave `i64_sorted: None`, so `is_exact_for_types` must
        // NOT claim Date32 or Int64 exactness (hash-only fallback is not 0% FPR).
        let f1 = ScalarValue::Float64(19_000.0);
        let df_f64 = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&f1, seed)],
            Some((f1.clone(), f1.clone())),
            Some(vec![f1]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(!df_f64.is_exact_for_types(&LogicalType::Date32, &LogicalType::Date32));
        assert!(!df_f64.is_exact_for_types(&LogicalType::Int64, &LogicalType::Int64));
    }
}
