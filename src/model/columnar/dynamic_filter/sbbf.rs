//! 256-bit register-blocked Split-Block Bloom Filter ([`Sbbf256`]).

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{Executor, SyncLock};

use super::super::ValidityBitmap;
use super::super::hash::hash_numeric_i64;

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm pldl1keep` is a non-faulting read prefetch hint with no side effects.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `_mm_prefetch` is a non-faulting read prefetch hint on baseline x86_64 SSE.
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    let _ = ptr;
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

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

type SbbfBlockSlot<'a> = SyncLock<Option<&'a mut [MaybeUninit<[u32; 8]>]>>;
type SbbfPhase1Slot<'a> = SyncLock<
    Option<(
        usize,
        &'a mut [MaybeUninit<u64>],
        Option<&'a mut [MaybeUninit<u64>]>,
        &'a mut ([u32; 65], usize),
    )>,
>;

/// Hash-to-block and within-block key derivation mode for [`Sbbf256`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum SbbfMode {
    /// Internal runtime dynamic filter (`k = (h ^ (h >> 32)) as u32`, top-bit shift).
    #[default]
    Internal,
    /// Apache Parquet / STYF wire-compatible SBBF (`x = h as u32`, `((h >> 32) * b) >> 32`).
    Parquet,
}

/// Pure `no_std` `exp(-x)` for `x >= 0` (accurate to `< 1e-12`).
fn exp_neg_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x > 709.0 {
        return 0.0;
    }
    let k = (x * core::f64::consts::LOG2_E + 0.5) as i32;
    if k >= 1022 {
        return 0.0;
    }
    let r = (k as f64) * core::f64::consts::LN_2 - x;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    poly * f64::from_bits(((1023 - k) as u64) << 52)
}

/// Exact Poisson-averaged FPP for an 8-word 256-bit SBBF holding `ndv` keys in `num_blocks`.
fn sbbf_expected_fpp(ndv: usize, num_blocks: usize) -> f64 {
    if ndv == 0 || num_blocks == 0 {
        return 0.0;
    }
    const BINOM: [f64; 9] = [1.0, -8.0, 28.0, -56.0, 70.0, -56.0, 28.0, -8.0, 1.0];
    let lam = (ndv as f64) / (num_blocks as f64);
    let (mut fpp, mut r_pow) = (0.0f64, 1.0f64);
    for c in BINOM {
        fpp += c * exp_neg_f64(lam * (1.0 - r_pow));
        r_pow *= 31.0 / 32.0;
    }
    fpp.clamp(0.0, 1.0)
}

/// 256-bit register-blocked Split-Block Bloom Filter (`[u32; 8]` blocks, 0 B build scratch).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Sbbf256 {
    shift: u32,
    mode: SbbfMode,
    mask: usize,
    blocks: Vec<[u32; 8]>,
}

#[allow(dead_code)]
impl Sbbf256 {
    /// Allocates an empty [`Sbbf256`] sized for `expected_ndv` distinct keys (`>= 10 bits/key`).
    #[must_use]
    pub(crate) fn with_ndv(expected_ndv: usize) -> Self {
        let (num_blocks, _) = Self::layout_for_ndv(expected_ndv);
        Self::from_blocks_with_mode(vec![[0u32; 8]; num_blocks], SbbfMode::Internal)
    }

    /// Allocates an empty Parquet/STYF-compatible [`Sbbf256`] sized for `expected_ndv` distinct keys.
    #[must_use]
    pub(crate) fn with_ndv_parquet(expected_ndv: usize) -> Self {
        let (num_blocks, _) = Self::layout_for_ndv(expected_ndv);
        Self::from_blocks_with_mode(vec![[0u32; 8]; num_blocks], SbbfMode::Parquet)
    }

    /// Allocates an empty Parquet/STYF-compatible [`Sbbf256`] with `num_blocks` rounded up to a
    /// power of two (`>= 1`).
    #[must_use]
    pub(crate) fn with_blocks_parquet(num_blocks: usize) -> Self {
        let b = num_blocks.max(1).next_power_of_two();
        Self::from_blocks_with_mode(vec![[0u32; 8]; b], SbbfMode::Parquet)
    }

    /// Returns the hash/block-indexing mode of this filter.
    #[inline]
    #[must_use]
    pub(crate) const fn mode(&self) -> SbbfMode {
        self.mode
    }

    #[inline]
    fn from_blocks_inner(blocks: Vec<[u32; 8]>) -> Self {
        Self::from_blocks_with_mode(blocks, SbbfMode::Internal)
    }

    #[inline]
    fn from_blocks_with_mode(blocks: Vec<[u32; 8]>, mode: SbbfMode) -> Self {
        let num_blocks = blocks.len();
        debug_assert!(num_blocks >= 1 && num_blocks.is_power_of_two());
        Self {
            shift: 64 - num_blocks.trailing_zeros().min(63),
            mode,
            mask: num_blocks - 1,
            blocks,
        }
    }

    /// Returns a zero-copy little-endian byte slice of all 256-bit blocks (`num_blocks * 32` bytes).
    #[inline]
    #[must_use]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        // SAFETY: `[u32; 8]` has no padding bytes, every block is initialized, and the crate
        // enforces little-endian targets (`src/lib.rs`).
        unsafe {
            core::slice::from_raw_parts(self.blocks.as_ptr().cast::<u8>(), self.blocks.len() * 32)
        }
    }

    /// Deserializes a little-endian SBBF bitset in `mode`, validating that `bytes.len()` is a
    /// non-zero power-of-two multiple of `32` bytes.
    #[must_use]
    pub(crate) fn from_bytes(bytes: &[u8], mode: SbbfMode) -> Option<Self> {
        if bytes.len() < 32 || !bytes.len().is_multiple_of(32) {
            return None;
        }
        let num_blocks = bytes.len() / 32;
        if !num_blocks.is_power_of_two() {
            return None;
        }
        let mut blocks = Vec::with_capacity(num_blocks);
        for chunk in bytes.as_chunks::<32>().0 {
            let mut blk = [0u32; 8];
            for (w, b) in blk.iter_mut().zip(chunk.as_chunks::<4>().0) {
                *w = u32::from_le_bytes(*b);
            }
            blocks.push(blk);
        }
        Some(Self::from_blocks_with_mode(blocks, mode))
    }

    /// Deserializes a Parquet/STYF-compatible SBBF bitset from little-endian bytes.
    #[inline]
    #[must_use]
    pub(crate) fn from_bytes_parquet(bytes: &[u8]) -> Option<Self> {
        Self::from_bytes(bytes, SbbfMode::Parquet)
    }

    /// Halves this filter in place while the exact SBBF false-positive probability for `ndv`
    /// distinct keys remains `<= target_fpp`, preserving zero false negatives.
    ///
    /// Because both [`SbbfMode::Internal`] (`h >> (64 - k)`) and [`SbbfMode::Parquet`]
    /// (`((h >> 32) * 2^k) >> 32 == h >> (64 - k)`) index blocks by the top `k` bits of `h`,
    /// adjacent blocks `(2*i, 2*i + 1)` fold losslessly via bitwise OR into block `i`.
    pub(crate) fn fold_to_target_fpp(&mut self, ndv: usize, target_fpp: f64) {
        let target = if target_fpp.is_finite() {
            target_fpp.clamp(1e-9, 0.5)
        } else {
            return;
        };
        while self.blocks.len() > 1 && self.blocks.len().is_power_of_two() {
            let half = self.blocks.len() / 2;
            if sbbf_expected_fpp(ndv, half) > target {
                break;
            }
            for i in 0..half {
                let (lo, hi) = (self.blocks[2 * i], self.blocks[2 * i + 1]);
                self.blocks[i] = core::array::from_fn(|w| lo[w] | hi[w]);
            }
            self.blocks.truncate(half);
            self.shift = 64 - half.trailing_zeros().min(63);
            self.mask = half - 1;
        }
    }

    /// Builds an [`Sbbf256`] directly from 64-bit hashes with zero scratch memory.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_hashes(hashes: &[u64]) -> Self {
        let mut f = Self::with_ndv(hashes.len());
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if has_avx2() {
            // SAFETY: Runtime/compile-time `has_avx2()` verified AVX2 support.
            unsafe { f.insert_hashes_avx2(hashes) };
            return f;
        }
        for &h in hashes {
            f.insert_hash(h);
        }
        f
    }

    fn build_parallel_items<T: Copy + Sync, const PREHASH: bool>(
        items: &[T],
        exec: Option<&dyn Executor>,
        hash_item: impl Fn(T) -> u64 + Sync + Copy,
    ) -> Self {
        const PAR_MIN: usize = 16_384;
        const MAX_PARTS: usize = 64;
        const TILE_ITEMS: usize = 1_048_576;
        let total_n = items.len();
        let workers = exec.map_or(1, |ex| ex.parallelism().min(total_n / 8_192));
        if workers <= 1 || total_n < PAR_MIN {
            let mut f = Self::with_ndv(total_n);
            for &item in items {
                f.insert_hash(hash_item(item));
            }
            return f;
        }
        let ex = exec.unwrap();
        let (num_blocks, shift) = Self::layout_for_ndv(total_n);
        // Ensure each partition owns >= 4 contiguous blocks (>= 128 B cache-line disjoint).
        let num_parts = (workers * 2)
            .next_power_of_two()
            .clamp(16, MAX_PARTS)
            .min(num_blocks / 4);
        if num_parts < 2 {
            let mut f = Self::with_ndv(total_n);
            for &item in items {
                f.insert_hash(hash_item(item));
            }
            return f;
        }
        let part_bits = num_parts.trailing_zeros();
        let part_shift = 64 - part_bits;
        let blocks_per_part = num_blocks >> part_bits;
        debug_assert!(blocks_per_part >= 4);

        let mut blocks: Vec<[u32; 8]> = Vec::with_capacity(num_blocks);
        let tile_cap = total_n.min(TILE_ITEMS);
        let mut scratch: Vec<MaybeUninit<u64>> = Vec::with_capacity(tile_cap);
        // SAFETY: `MaybeUninit<u64>` requires no initialization; each tile writes `0..tile_len`.
        unsafe { scratch.set_len(tile_cap) };
        let mut prehash_buf: Vec<MaybeUninit<u64>> = if PREHASH {
            let mut v = Vec::with_capacity(tile_cap);
            // SAFETY: `MaybeUninit<u64>` requires no initialization; Phase 1 writes `0..tile_len`.
            unsafe { v.set_len(tile_cap) };
            v
        } else {
            Vec::new()
        };
        let mut worker_ranges: Vec<([u32; MAX_PARTS + 1], usize)> =
            vec![([0u32; MAX_PARTS + 1], 0); workers];

        let mut tile_start = 0usize;
        let mut first_tile = true;
        while tile_start < total_n {
            let tile_end = (tile_start + tile_cap).min(total_n);
            let tile = &items[tile_start..tile_end];
            let tile_len = tile.len();
            let active_w = workers.min(tile_len.div_ceil(1_024)).max(1);

            // Phase 1: Parallel 2-pass count + scatter into `num_chunks` disjoint slices of
            // `scratch` claimed lock-free via `next_chunk` and exclusive `SyncLock` slots.
            let chunk_len = tile_len.div_ceil(active_w);
            let num_chunks = tile_len.div_ceil(chunk_len);
            let mut prehash_chunks = PREHASH.then(|| prehash_buf[..tile_len].chunks_mut(chunk_len));
            let chunk_slots: Vec<SbbfPhase1Slot<'_>> = scratch[..tile_len]
                .chunks_mut(chunk_len)
                .zip(worker_ranges[..num_chunks].iter_mut())
                .enumerate()
                .map(|(c, (dst, range_slot))| {
                    let ph = prehash_chunks.as_mut().and_then(Iterator::next);
                    SyncLock::new(Some((c * chunk_len, dst, ph, range_slot)))
                })
                .collect();
            debug_assert_eq!(chunk_slots.len(), num_chunks);
            let next_chunk = AtomicUsize::new(0);
            let done_chunks = AtomicUsize::new(0);
            ex.run_parallel(num_chunks, &|_, _| loop {
                if next_chunk.load(AtomicOrdering::Relaxed) >= num_chunks {
                    break;
                }
                let c = next_chunk.fetch_add(1, AtomicOrdering::Relaxed);
                if c >= num_chunks {
                    break;
                }
                let Some((s, dst, ph_opt, range_slot)) = chunk_slots[c].with(Option::take) else {
                    continue;
                };
                let sub_len = dst.len();
                let sub = &tile[s..s + sub_len];
                let mut offs = [0u32; MAX_PARTS + 1];
                let mut counts = [0u32; MAX_PARTS];
                if PREHASH {
                    let ph = ph_opt.expect("prehash chunk sized for tile");
                    for (i, &item) in sub.iter().enumerate() {
                        let h = hash_item(item);
                        // SAFETY: `i < sub_len == ph.len()`.
                        unsafe { ph.get_unchecked_mut(i).write(h) };
                        counts[(h >> part_shift) as usize] += 1;
                    }
                    let mut acc = 0u32;
                    for p in 0..num_parts {
                        offs[p] = acc;
                        acc += counts[p];
                    }
                    offs[num_parts] = acc;
                    let mut cur = offs;
                    // SAFETY: Every element of `ph[..sub_len]` was written above.
                    let ph_init =
                        unsafe { core::slice::from_raw_parts(ph.as_ptr().cast::<u64>(), sub_len) };
                    for &h in ph_init {
                        let p = (h >> part_shift) as usize;
                        let idx = cur[p] as usize;
                        cur[p] = (idx + 1) as u32;
                        // SAFETY: `idx < sub_len` by exact prefix sum of `counts`.
                        unsafe { dst.get_unchecked_mut(idx).write(h) };
                    }
                } else {
                    for &item in sub {
                        counts[(hash_item(item) >> part_shift) as usize] += 1;
                    }
                    let mut acc = 0u32;
                    for p in 0..num_parts {
                        offs[p] = acc;
                        acc += counts[p];
                    }
                    offs[num_parts] = acc;
                    let mut cur = offs;
                    for &item in sub {
                        let h = hash_item(item);
                        let p = (h >> part_shift) as usize;
                        let idx = cur[p] as usize;
                        cur[p] = (idx + 1) as u32;
                        // SAFETY: `idx < sub_len` by exact prefix sum of `counts`.
                        unsafe { dst.get_unchecked_mut(idx).write(h) };
                    }
                }
                *range_slot = (offs, s);
                done_chunks.fetch_add(1, AtomicOrdering::Release);
            });
            drop(chunk_slots);
            assert_eq!(
                done_chunks.load(AtomicOrdering::Acquire),
                num_chunks,
                "Executor::run_parallel did not initialize all tile chunks"
            );

            // Phase 2: Zero-atomic parallel insert into disjoint 128 B-aligned block slices.
            // SAFETY: Phase 1 initialized every chunk partitioning `scratch[..tile_len]` exactly once.
            let scratch_init: &[u64] =
                unsafe { core::slice::from_raw_parts(scratch.as_ptr().cast::<u64>(), tile_len) };
            let ranges_ref = &worker_ranges[..num_chunks];
            let block_slots: Vec<SbbfBlockSlot<'_>> = blocks.spare_capacity_mut()[..num_blocks]
                .chunks_exact_mut(blocks_per_part)
                .map(|s| SyncLock::new(Some(s)))
                .collect();
            debug_assert_eq!(block_slots.len(), num_parts);
            let next_part = AtomicUsize::new(0);
            let done_parts = AtomicUsize::new(0);
            let p_workers = ex.parallelism().min(num_parts).max(1);
            ex.run_parallel(p_workers, &|_, _| loop {
                if next_part.load(AtomicOrdering::Relaxed) >= num_parts {
                    break;
                }
                let p = next_part.fetch_add(1, AtomicOrdering::Relaxed);
                if p >= num_parts {
                    break;
                }
                let Some(my_uninit) = block_slots[p].with(Option::take) else {
                    continue;
                };
                let block_base = p * blocks_per_part;
                if first_tile {
                    for slot in my_uninit.iter_mut() {
                        slot.write([0u32; 8]);
                    }
                }
                // SAFETY: Every slot in `my_uninit` is initialized on `first_tile` before use.
                let my_blocks: &mut [[u32; 8]] = unsafe {
                    core::slice::from_raw_parts_mut(
                        my_uninit.as_mut_ptr().cast::<[u32; 8]>(),
                        blocks_per_part,
                    )
                };
                Self::insert_partition_ranges(
                    my_blocks,
                    shift,
                    block_base,
                    scratch_init,
                    ranges_ref,
                    p,
                );
                done_parts.fetch_add(1, AtomicOrdering::Release);
            });
            drop(block_slots);
            assert_eq!(
                done_parts.load(AtomicOrdering::Acquire),
                num_parts,
                "Executor::run_parallel did not process all SBBF partitions"
            );

            first_tile = false;
            tile_start = tile_end;
        }

        // SAFETY: Every partition `0..num_parts` initialized all `blocks_per_part` elements on `first_tile`.
        unsafe { blocks.set_len(num_blocks) };
        Self::from_blocks_inner(blocks)
    }

    #[inline]
    fn insert_partition_ranges(
        my_blocks: &mut [[u32; 8]],
        shift: u32,
        block_base: usize,
        scratch: &[u64],
        worker_ranges: &[([u32; 65], usize)],
        part: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if has_avx2() {
            // SAFETY: Runtime/compile-time `has_avx2()` verified AVX2 support.
            unsafe {
                Self::insert_partition_ranges_avx2(
                    my_blocks,
                    shift,
                    block_base,
                    scratch,
                    worker_ranges,
                    part,
                );
            }
            return;
        }
        for &(offs, base) in worker_ranges {
            let s = base + offs[part] as usize;
            let e = base + offs[part + 1] as usize;
            for &h in &scratch[s..e] {
                let bi = ((h >> shift) as usize) - block_base;
                Self::insert_in_block(&mut my_blocks[bi], h);
            }
        }
    }

    /// Builds an [`Sbbf256`] in parallel across `exec` workers via disjoint 128 B-aligned radix
    /// partitions (zero filter duplication, zero atomics).
    #[must_use]
    pub(crate) fn from_hashes_parallel(hashes: &[u64], exec: Option<&dyn Executor>) -> Self {
        Self::build_parallel_items::<u64, false>(hashes, exec, |h| h)
    }

    /// Builds an [`Sbbf256`] directly from `i64` keys in parallel across `exec` workers.
    #[must_use]
    pub(crate) fn from_i64_parallel(keys: &[i64], seed: u64, exec: Option<&dyn Executor>) -> Self {
        Self::build_parallel_items::<i64, true>(keys, exec, move |k| hash_numeric_i64(k, seed))
    }

    /// Builds an [`Sbbf256`] in parallel directly from already-radix-sharded worker hash buckets
    /// (`worker_shards[w][s]` where `s = (h >> (64 - log2(num_shards))) as usize`) with zero extra
    /// scratch allocation and zero atomics.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn from_radix_shards_parallel(
        worker_shards: &[Vec<Vec<u64>>],
        total_n: usize,
        exec: Option<&dyn Executor>,
    ) -> Self {
        const PAR_MIN: usize = 16_384;
        let num_shards = worker_shards.first().map_or(0, Vec::len);
        let (num_blocks, shift) = Self::layout_for_ndv(total_n);
        if let Some(ex) = exec
            && ex.parallelism() > 1
            && total_n >= PAR_MIN
            && num_shards.is_power_of_two()
            && num_shards > 1
            && num_blocks >= 8
        {
            // Keep each partition >= 4 blocks (>= 128 B) to avoid false sharing across cache lines.
            let num_parts = num_shards.min(num_blocks / 4);
            if num_parts >= 2 {
                let shards_per_part = num_shards / num_parts;
                let blocks_per_part = num_blocks / num_parts;
                let mut blocks: Vec<[u32; 8]> = Vec::with_capacity(num_blocks);
                let block_slots: Vec<SbbfBlockSlot<'_>> = blocks.spare_capacity_mut()[..num_blocks]
                    .chunks_exact_mut(blocks_per_part)
                    .map(|s| SyncLock::new(Some(s)))
                    .collect();
                debug_assert_eq!(block_slots.len(), num_parts);
                let next_part = AtomicUsize::new(0);
                let done_parts = AtomicUsize::new(0);
                let workers = ex.parallelism().min(num_parts).max(1);
                ex.run_parallel(workers, &|_, _| loop {
                    if next_part.load(AtomicOrdering::Relaxed) >= num_parts {
                        break;
                    }
                    let p = next_part.fetch_add(1, AtomicOrdering::Relaxed);
                    if p >= num_parts {
                        break;
                    }
                    let Some(my_uninit) = block_slots[p].with(Option::take) else {
                        continue;
                    };
                    let block_base = p * blocks_per_part;
                    for slot in my_uninit.iter_mut() {
                        slot.write([0u32; 8]);
                    }
                    // SAFETY: Every slot in `my_uninit` was initialized to `[0u32; 8]` above.
                    let my_blocks: &mut [[u32; 8]] = unsafe {
                        core::slice::from_raw_parts_mut(
                            my_uninit.as_mut_ptr().cast::<[u32; 8]>(),
                            blocks_per_part,
                        )
                    };
                    let s_lo = p * shards_per_part;
                    let s_hi = s_lo + shards_per_part;
                    Self::insert_radix_shards(
                        my_blocks,
                        shift,
                        block_base,
                        worker_shards,
                        s_lo,
                        s_hi,
                    );
                    done_parts.fetch_add(1, AtomicOrdering::Release);
                });
                drop(block_slots);
                assert_eq!(
                    done_parts.load(AtomicOrdering::Acquire),
                    num_parts,
                    "Executor::run_parallel did not process all SBBF partitions"
                );
                // SAFETY: Every partition `0..num_parts` initialized all `blocks_per_part` elements.
                unsafe { blocks.set_len(num_blocks) };
                return Self::from_blocks_inner(blocks);
            }
        }
        let mut f = Self::with_ndv(total_n);
        for w in worker_shards {
            for shard in w {
                for &h in shard {
                    f.insert_hash(h);
                }
            }
        }
        f
    }

    #[inline]
    fn insert_radix_shards(
        my_blocks: &mut [[u32; 8]],
        shift: u32,
        block_base: usize,
        worker_shards: &[Vec<Vec<u64>>],
        s_lo: usize,
        s_hi: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if has_avx2() {
            // SAFETY: Runtime/compile-time `has_avx2()` verified AVX2 support.
            unsafe {
                Self::insert_radix_shards_avx2(
                    my_blocks,
                    shift,
                    block_base,
                    worker_shards,
                    s_lo,
                    s_hi,
                );
            }
            return;
        }
        for s in s_lo..s_hi {
            for w in worker_shards {
                for &h in &w[s] {
                    let bi = ((h >> shift) as usize) - block_base;
                    Self::insert_in_block(&mut my_blocks[bi], h);
                }
            }
        }
    }

    #[inline(always)]
    const fn hash_key(h: u64, mode: SbbfMode) -> u32 {
        match mode {
            SbbfMode::Internal => (h ^ (h >> 32)) as u32,
            SbbfMode::Parquet => h as u32,
        }
    }

    #[inline(always)]
    const fn block_mask_key(k: u32) -> [u32; 8] {
        let mut out = [0u32; 8];
        let mut i = 0;
        while i < 8 {
            out[i] = 1u32 << (k.wrapping_mul(SBBF_SALT[i]) >> 27);
            i += 1;
        }
        out
    }

    #[inline(always)]
    const fn block_mask(h: u64) -> [u32; 8] {
        Self::block_mask_key((h ^ (h >> 32)) as u32)
    }

    #[inline(always)]
    const fn block_index(&self, h: u64) -> usize {
        match self.mode {
            SbbfMode::Parquet => {
                (((h >> 32).wrapping_mul(self.blocks.len() as u64)) >> 32) as usize
            }
            SbbfMode::Internal => {
                if self.mask == 0 {
                    0
                } else {
                    ((h >> self.shift) as usize) & self.mask
                }
            }
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    #[inline(always)]
    fn insert_in_block_scalar_key(b: &mut [u32; 8], k: u32) {
        let m = Self::block_mask_key(k);
        for i in 0..8 {
            b[i] |= m[i];
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn insert_in_block_avx2_key(b: &mut [u32; 8], k: u32) {
        use core::arch::x86_64::{
            __m256i, _mm256_loadu_si256, _mm256_mullo_epi32, _mm256_or_si256, _mm256_set1_epi32,
            _mm256_sllv_epi32, _mm256_srli_epi32, _mm256_storeu_si256,
        };
        // SAFETY: `SBBF_SALT` and `b` are 32 bytes each; unaligned load/store and AVX2 enabled.
        unsafe {
            let vk = _mm256_set1_epi32(k as i32);
            let salt = _mm256_loadu_si256(SBBF_SALT.as_ptr().cast::<__m256i>());
            let sh = _mm256_srli_epi32::<27>(_mm256_mullo_epi32(vk, salt));
            let mask = _mm256_sllv_epi32(_mm256_set1_epi32(1), sh);
            let ptr = b.as_mut_ptr().cast::<__m256i>();
            let blk = _mm256_loadu_si256(ptr);
            _mm256_storeu_si256(ptr, _mm256_or_si256(blk, mask));
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn insert_in_block_avx2(b: &mut [u32; 8], h: u64) {
        // SAFETY: Caller verified AVX2.
        unsafe { Self::insert_in_block_avx2_key(b, (h ^ (h >> 32)) as u32) };
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    unsafe fn insert_hashes_avx2(&mut self, hashes: &[u64]) {
        for &h in hashes {
            let idx = self.block_index(h);
            // SAFETY: `idx < self.blocks.len()` and caller verified AVX2.
            unsafe { Self::insert_in_block_avx2(&mut self.blocks[idx], h) };
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    unsafe fn insert_partition_ranges_avx2(
        my_blocks: &mut [[u32; 8]],
        shift: u32,
        block_base: usize,
        scratch: &[u64],
        worker_ranges: &[([u32; 65], usize)],
        part: usize,
    ) {
        for &(offs, base) in worker_ranges {
            let s = base + offs[part] as usize;
            let e = base + offs[part + 1] as usize;
            for &h in &scratch[s..e] {
                let bi = ((h >> shift) as usize) - block_base;
                // SAFETY: `bi < my_blocks.len()` and caller verified AVX2.
                unsafe { Self::insert_in_block_avx2(&mut my_blocks[bi], h) };
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    unsafe fn insert_radix_shards_avx2(
        my_blocks: &mut [[u32; 8]],
        shift: u32,
        block_base: usize,
        worker_shards: &[Vec<Vec<u64>>],
        s_lo: usize,
        s_hi: usize,
    ) {
        for s in s_lo..s_hi {
            for w in worker_shards {
                for &h in &w[s] {
                    let bi = ((h >> shift) as usize) - block_base;
                    // SAFETY: `bi < my_blocks.len()` and caller verified AVX2.
                    unsafe { Self::insert_in_block_avx2(&mut my_blocks[bi], h) };
                }
            }
        }
    }

    #[inline(always)]
    fn insert_in_block_key(b: &mut [u32; 8], k: u32) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::{
                vdupq_n_u32, vld1q_u32, vmulq_u32, vorrq_u32, vreinterpretq_s32_u32, vshlq_u32,
                vshrq_n_u32, vst1q_u32,
            };
            // SAFETY: `SBBF_SALT` and `b` hold 8 contiguous `u32` lanes (4-byte aligned).
            unsafe {
                let vk = vdupq_n_u32(k);
                let ones = vdupq_n_u32(1);
                let s_lo = vld1q_u32(SBBF_SALT.as_ptr());
                let s_hi = vld1q_u32(SBBF_SALT.as_ptr().add(4));
                let sh_lo = vshrq_n_u32::<27>(vmulq_u32(vk, s_lo));
                let sh_hi = vshrq_n_u32::<27>(vmulq_u32(vk, s_hi));
                let m_lo = vshlq_u32(ones, vreinterpretq_s32_u32(sh_lo));
                let m_hi = vshlq_u32(ones, vreinterpretq_s32_u32(sh_hi));
                let ptr = b.as_mut_ptr();
                vst1q_u32(ptr, vorrq_u32(vld1q_u32(ptr), m_lo));
                vst1q_u32(ptr.add(4), vorrq_u32(vld1q_u32(ptr.add(4)), m_hi));
            }
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            if has_avx2() {
                // SAFETY: Runtime/compile-time `has_avx2()` verified AVX2 support.
                unsafe { Self::insert_in_block_avx2_key(b, k) };
            } else {
                Self::insert_in_block_scalar_key(b, k);
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon", not(miri)),
            all(target_arch = "x86_64", not(miri))
        )))]
        {
            Self::insert_in_block_scalar_key(b, k);
        }
    }

    #[inline(always)]
    fn insert_in_block(b: &mut [u32; 8], h: u64) {
        Self::insert_in_block_key(b, (h ^ (h >> 32)) as u32);
    }

    /// Inserts a 64-bit hash into its 256-bit block.
    #[inline(always)]
    pub(crate) fn insert_hash(&mut self, h: u64) {
        let idx = self.block_index(h);
        let k = Self::hash_key(h, self.mode);
        Self::insert_in_block_key(&mut self.blocks[idx], k);
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn contains_in_block_avx2_key(b: &[u32; 8], k: u32) -> bool {
        use core::arch::x86_64::{
            __m256i, _mm256_loadu_si256, _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_sllv_epi32,
            _mm256_srli_epi32, _mm256_testc_si256,
        };
        // SAFETY: `SBBF_SALT` and `b` are 32 bytes each; unaligned loads and AVX2 enabled.
        unsafe {
            let vk = _mm256_set1_epi32(k as i32);
            let salt = _mm256_loadu_si256(SBBF_SALT.as_ptr().cast::<__m256i>());
            let sh = _mm256_srli_epi32::<27>(_mm256_mullo_epi32(vk, salt));
            let mask = _mm256_sllv_epi32(_mm256_set1_epi32(1), sh);
            let blk = _mm256_loadu_si256(b.as_ptr().cast::<__m256i>());
            _mm256_testc_si256(blk, mask) != 0
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn contains_in_block_avx2(b: &[u32; 8], h: u64) -> bool {
        // SAFETY: Caller verified AVX2.
        unsafe { Self::contains_in_block_avx2_key(b, (h ^ (h >> 32)) as u32) }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    #[inline(always)]
    fn contains_in_block_scalar_key(b: &[u32; 8], k: u32) -> bool {
        let mut hit = !0u32;
        let mut i = 0;
        while i < 8 {
            hit &= b[i] >> (k.wrapping_mul(SBBF_SALT[i]) >> 27);
            i += 1;
        }
        (hit & 1) != 0
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    #[inline(always)]
    fn contains_in_block_scalar(b: &[u32; 8], h: u64) -> bool {
        Self::contains_in_block_scalar_key(b, (h ^ (h >> 32)) as u32)
    }

    #[inline(always)]
    fn contains_in_block_key(b: &[u32; 8], k: u32) -> bool {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::{
                vbicq_u32, vdupq_n_u32, vld1q_u32, vmaxvq_u32, vmulq_u32, vorrq_u32,
                vreinterpretq_s32_u32, vshlq_u32, vshrq_n_u32,
            };
            // SAFETY: `SBBF_SALT` and `b` each hold 8 contiguous `u32` lanes; loading 4 lanes at
            // offsets 0 and 4 is strictly in-bounds and properly 4-byte aligned.
            unsafe {
                let vk = vdupq_n_u32(k);
                let ones = vdupq_n_u32(1);
                let s_lo = vld1q_u32(SBBF_SALT.as_ptr());
                let s_hi = vld1q_u32(SBBF_SALT.as_ptr().add(4));
                let sh_lo = vshrq_n_u32::<27>(vmulq_u32(vk, s_lo));
                let sh_hi = vshrq_n_u32::<27>(vmulq_u32(vk, s_hi));
                let m_lo = vshlq_u32(ones, vreinterpretq_s32_u32(sh_lo));
                let m_hi = vshlq_u32(ones, vreinterpretq_s32_u32(sh_hi));
                let b_lo = vld1q_u32(b.as_ptr());
                let b_hi = vld1q_u32(b.as_ptr().add(4));
                let miss = vorrq_u32(vbicq_u32(m_lo, b_lo), vbicq_u32(m_hi, b_hi));
                vmaxvq_u32(miss) == 0
            }
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            if has_avx2() {
                // SAFETY: Runtime/compile-time `has_avx2()` verified AVX2 support.
                unsafe { Self::contains_in_block_avx2_key(b, k) }
            } else {
                Self::contains_in_block_scalar_key(b, k)
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon", not(miri)),
            all(target_arch = "x86_64", not(miri))
        )))]
        {
            Self::contains_in_block_scalar_key(b, k)
        }
    }

    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    #[inline(always)]
    fn contains_in_block(b: &[u32; 8], h: u64) -> bool {
        Self::contains_in_block_key(b, (h ^ (h >> 32)) as u32)
    }

    /// Tests whether a 64-bit hash may belong to the filter (zero false negatives).
    #[inline(always)]
    #[must_use]
    pub(crate) fn contains_hash(&self, h: u64) -> bool {
        let idx = self.block_index(h);
        let k = Self::hash_key(h, self.mode);
        Self::contains_in_block_key(&self.blocks[idx], k)
    }

    /// `CHUNK = 64` MLP batch scan over flat integer keys, prefetching target 256-bit blocks
    /// before evaluating SIMD block masks with branchless selection compaction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_i64_batch<T: Copy>(
        &self,
        vals: &[T],
        bm: Option<&ValidityBitmap>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        seed: u64,
        int_bounds: Option<(i64, i64)>,
        sel_out: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if has_avx2() {
            // SAFETY: Runtime/compile-time `has_avx2()` verified AVX2 support.
            unsafe {
                self.eval_i64_batch_avx2(
                    vals, bm, sel_in, raw_len, seed, int_bounds, sel_out, to_i64,
                );
            }
            return;
        }
        self.eval_i64_batch_impl(
            vals,
            bm,
            sel_in,
            raw_len,
            seed,
            int_bounds,
            sel_out,
            to_i64,
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Self::contains_in_block_scalar,
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            Self::contains_in_block,
        );
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_i64_batch_avx2<T: Copy>(
        &self,
        vals: &[T],
        bm: Option<&ValidityBitmap>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        seed: u64,
        int_bounds: Option<(i64, i64)>,
        sel_out: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        self.eval_i64_batch_impl(
            vals,
            bm,
            sel_in,
            raw_len,
            seed,
            int_bounds,
            sel_out,
            to_i64,
            |b, h| {
                // SAFETY: Caller runs under `#[target_feature(enable = "avx2")]`.
                unsafe { Self::contains_in_block_avx2(b, h) }
            },
        );
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_i64_batch_impl<T: Copy>(
        &self,
        vals: &[T],
        bm: Option<&ValidityBitmap>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        seed: u64,
        int_bounds: Option<(i64, i64)>,
        sel_out: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
        probe_block: impl Fn(&[u32; 8], u64) -> bool + Copy,
    ) {
        const CHUNK: usize = 64;
        let blocks = self.blocks.as_slice();
        let mask = self.mask;
        let shift = self.shift;
        if blocks.len() != mask + 1 {
            return;
        }
        let bounds_u = match int_bounds {
            Some((lo, hi)) if lo > hi => return,
            Some((lo, hi)) => Some((lo as u64, (hi as u64).wrapping_sub(lo as u64))),
            None => None,
        };
        let mut c_row = [0u32; CHUNK];
        let mut c_hash = [0u64; CHUNK];
        let mut c_bi = [0usize; CHUNK];
        let mut out_buf = [0u32; CHUNK];

        macro_rules! blk_idx {
            ($h:expr) => {
                if mask == 0 {
                    0
                } else {
                    (($h >> shift) as usize) & mask
                }
            };
        }

        macro_rules! flush_chunk {
            ($n_cand:expr) => {{
                let mut out_n = 0usize;
                for i in 0..$n_cand {
                    let hit = probe_block(&blocks[c_bi[i] & mask], c_hash[i]);
                    out_buf[out_n] = c_row[i];
                    out_n += usize::from(hit);
                }
                sel_out.extend_from_slice(&out_buf[..out_n]);
            }};
        }

        if sel_in.is_none() && bm.is_none() {
            let mut pos = 0usize;
            while pos < raw_len {
                let clen = (raw_len - pos).min(CHUNK);
                let mut n_cand = 0usize;
                if let Some((lo_u, span_u)) = bounds_u {
                    for (j, &raw_k) in vals[pos..pos + clen].iter().enumerate() {
                        let k = to_i64(raw_k);
                        if (k as u64).wrapping_sub(lo_u) <= span_u {
                            let h = hash_numeric_i64(k, seed);
                            let bi = blk_idx!(h);
                            prefetch_read(&blocks[bi]);
                            c_row[n_cand] = (pos + j) as u32;
                            c_hash[n_cand] = h;
                            c_bi[n_cand] = bi;
                            n_cand += 1;
                        }
                    }
                } else {
                    for (j, &raw_k) in vals[pos..pos + clen].iter().enumerate() {
                        let h = hash_numeric_i64(to_i64(raw_k), seed);
                        let bi = blk_idx!(h);
                        prefetch_read(&blocks[bi]);
                        c_row[j] = (pos + j) as u32;
                        c_hash[j] = h;
                        c_bi[j] = bi;
                    }
                    n_cand = clen;
                }
                flush_chunk!(n_cand);
                pos += clen;
            }
            return;
        }

        let mut n_cand = 0usize;
        macro_rules! push_row {
            ($r:expr, $raw_k:expr) => {{
                if bm.is_none_or(|v| v.is_valid($r)) {
                    let k = to_i64($raw_k);
                    if bounds_u.is_none_or(|(lo_u, span_u)| (k as u64).wrapping_sub(lo_u) <= span_u)
                    {
                        let h = hash_numeric_i64(k, seed);
                        let bi = blk_idx!(h);
                        prefetch_read(&blocks[bi]);
                        c_row[n_cand] = $r as u32;
                        c_hash[n_cand] = h;
                        c_bi[n_cand] = bi;
                        n_cand += 1;
                        if n_cand == CHUNK {
                            flush_chunk!(n_cand);
                            n_cand = 0;
                        }
                    }
                }
            }};
        }
        match sel_in {
            None => {
                for (r, &raw_k) in vals[..raw_len].iter().enumerate() {
                    push_row!(r, raw_k);
                }
            }
            Some(sel) => {
                for &r_u32 in sel {
                    let r = r_u32 as usize;
                    push_row!(r, vals[r]);
                }
            }
        }
        flush_chunk!(n_cand);
    }

    #[cfg(all(test, target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    unsafe fn merge_or_avx2(&mut self, other: &Self) {
        use core::arch::x86_64::{
            __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256,
        };
        for (dst, src) in self.blocks.iter_mut().zip(&other.blocks) {
            // SAFETY: Both `dst` and `src` are 32 bytes; AVX2 verified by caller.
            unsafe {
                let d = dst.as_mut_ptr().cast::<__m256i>();
                let v = _mm256_or_si256(
                    _mm256_loadu_si256(d),
                    _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()),
                );
                _mm256_storeu_si256(d, v);
            }
        }
    }

    /// Merges `other` into `self` via block-wise bitwise OR.
    #[cfg(test)]
    pub(crate) fn merge_or(&mut self, other: &Self) {
        debug_assert_eq!(
            (self.blocks.len(), self.shift),
            (other.blocks.len(), other.shift)
        );
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::{vld1q_u32, vorrq_u32, vst1q_u32};
            for (dst, src) in self.blocks.iter_mut().zip(&other.blocks) {
                // SAFETY: Each `[u32; 8]` is 8 contiguous 4-byte aligned `u32` lanes.
                unsafe {
                    let d = dst.as_mut_ptr();
                    let s = src.as_ptr();
                    vst1q_u32(d, vorrq_u32(vld1q_u32(d), vld1q_u32(s)));
                    vst1q_u32(
                        d.add(4),
                        vorrq_u32(vld1q_u32(d.add(4)), vld1q_u32(s.add(4))),
                    );
                }
            }
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            if has_avx2() {
                // SAFETY: Runtime/compile-time `has_avx2()` verified AVX2 support.
                unsafe { self.merge_or_avx2(other) };
            } else {
                for (dst, src) in self.blocks.iter_mut().zip(&other.blocks) {
                    for i in 0..8 {
                        dst[i] |= src[i];
                    }
                }
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon", not(miri)),
            all(target_arch = "x86_64", not(miri))
        )))]
        for (dst, src) in self.blocks.iter_mut().zip(&other.blocks) {
            for i in 0..8 {
                dst[i] |= src[i];
            }
        }
    }

    /// Returns `(num_blocks, shift)` matching [`Self::with_ndv`].
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn layout_for_ndv(expected_ndv: usize) -> (usize, u32) {
        let num_blocks = expected_ndv
            .saturating_mul(10)
            .max(256)
            .div_ceil(256)
            .next_power_of_two()
            .max(1);
        (num_blocks, 64 - num_blocks.trailing_zeros().min(63))
    }

    /// Returns `(local_block_idx, mask)` for inserting `h` into a disjoint radix-partition slice.
    #[allow(dead_code)]
    #[inline(always)]
    #[must_use]
    pub(crate) const fn block_index_and_mask(
        shift: u32,
        block_base: usize,
        h: u64,
    ) -> (usize, [u32; 8]) {
        (((h >> shift) as usize) - block_base, Self::block_mask(h))
    }

    /// Wraps pre-built `blocks` (power-of-two length `>= 1`) into an [`Sbbf256`].
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn from_blocks(blocks: Vec<[u32; 8]>) -> Self {
        Self::from_blocks_inner(blocks)
    }

    /// Returns the number of 256-bit blocks.
    #[inline]
    #[must_use]
    pub(crate) fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    /// Returns storage size in bytes.
    #[inline]
    #[must_use]
    pub(crate) fn byte_len(&self) -> usize {
        self.blocks.len() * 32
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(miri))]
    use super::*;

    #[test]
    fn sbbf_parquet_mode_wire_roundtrip_and_lossless_fold() {
        use super::*;
        let mut f = Sbbf256::with_blocks_parquet(64);
        assert_eq!(f.mode(), SbbfMode::Parquet);
        assert_eq!(f.num_blocks(), 64);
        assert_eq!(f.byte_len(), 64 * 32);

        let hashes: Vec<u64> = (0..120u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17))
            .collect();
        for &h in &hashes {
            f.insert_hash(h);
        }

        // Verify exact Apache Parquet SBBF wire layout (`x = h as u32`, `((h >> 32) * b) >> 32`).
        let bytes = f.as_bytes();
        assert_eq!(bytes.len(), f.byte_len());
        for &h in &hashes {
            let bi = (((h >> 32).wrapping_mul(64)) >> 32) as usize;
            let blk = &bytes[bi * 32..(bi + 1) * 32];
            let x = h as u32;
            for (i, &salt) in SBBF_SALT.iter().enumerate() {
                let word = u32::from_le_bytes(blk[i * 4..(i + 1) * 4].try_into().unwrap());
                assert_ne!(word & (1u32 << (x.wrapping_mul(salt) >> 27)), 0);
            }
        }

        let rt = Sbbf256::from_bytes_parquet(bytes).unwrap();
        assert_eq!(rt, f);
        assert!(Sbbf256::from_bytes_parquet(&[]).is_none());
        assert!(Sbbf256::from_bytes_parquet(&[0u8; 31]).is_none());
        assert!(Sbbf256::from_bytes_parquet(&[0u8; 96]).is_none()); // 3 blocks != power of two

        // Fold over-provisioned 64-block filter for 120 keys at 1% FPP -> shrinks cleanly with 0 FNs.
        let mut folded = f.clone();
        folded.fold_to_target_fpp(120, 0.01);
        assert!(folded.num_blocks() < 64 && folded.num_blocks() >= 4);
        for &h in &hashes {
            assert!(
                folded.contains_hash(h),
                "fold caused false negative for {h:#x}"
            );
        }
        // Verify low empirical FPP on unseen hashes.
        let fps = (10_000..11_000u64)
            .filter(|&i| folded.contains_hash(i.wrapping_mul(0xbf58_476d_1ce4_e5b9)))
            .count();
        assert!(fps < 40, "folded FPP too high: {fps}/1000");

        // Folding for ndv=0 shrinks down to 1 block.
        let mut empty = Sbbf256::with_blocks_parquet(16);
        empty.fold_to_target_fpp(0, 0.01);
        assert_eq!(empty.num_blocks(), 1);
    }

    #[cfg(not(miri))]
    struct SkipAllExecutor;
    #[cfg(not(miri))]
    impl Executor for SkipAllExecutor {
        fn parallelism(&self) -> usize {
            4
        }
        fn run_parallel(&self, _workers: usize, _task: &(dyn Fn(usize, usize) + Sync)) {}
    }

    #[cfg(not(miri))]
    #[test]
    #[should_panic(expected = "did not initialize all tile chunks")]
    fn sbbf_parallel_build_panics_when_executor_skips_work() {
        let hashes: Vec<u64> = (0..20_000u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let _ = Sbbf256::from_hashes_parallel(&hashes, Some(&SkipAllExecutor));
    }

    #[cfg(all(feature = "std", not(target_family = "wasm"), not(miri)))]
    #[test]
    fn sbbf_parallel_build_handles_lying_executor_worker_ids() {
        struct LyingWorkerIdExecutor;
        impl Executor for LyingWorkerIdExecutor {
            fn parallelism(&self) -> usize {
                4
            }
            fn run_parallel(&self, _workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
                // Spawn concurrent threads that all report identical bogus `(wid = 0, active = 1)`.
                std::thread::scope(|s| {
                    for _ in 0..4 {
                        s.spawn(|| task(0, 1));
                    }
                });
            }
        }

        let hashes: Vec<u64> = (0..24_000u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let serial = Sbbf256::from_hashes(&hashes);
        let parallel = Sbbf256::from_hashes_parallel(&hashes, Some(&LyingWorkerIdExecutor));
        assert_eq!(serial, parallel);

        let keys: Vec<i64> = (0..24_000i64).collect();
        let serial_i64 = Sbbf256::from_i64_parallel(&keys, 42, None);
        let parallel_i64 = Sbbf256::from_i64_parallel(&keys, 42, Some(&LyingWorkerIdExecutor));
        assert_eq!(serial_i64, parallel_i64);
    }
}
