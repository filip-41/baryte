//! 256-bit register-blocked Split-Block Bloom Filter ([`Sbbf256`]).

use alloc::vec;
use alloc::vec::Vec;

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
        let (num_blocks, _) = Self::layout_for_ndv(expected_ndv);
        Self::from_blocks_inner(vec![[0u32; 8]; num_blocks])
    }

    #[inline]
    fn from_blocks_inner(blocks: Vec<[u32; 8]>) -> Self {
        let num_blocks = blocks.len();
        debug_assert!(num_blocks.is_power_of_two());
        Self {
            shift: 64 - num_blocks.trailing_zeros().min(63),
            mask: num_blocks - 1,
            blocks,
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
    #[allow(dead_code)]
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
        let mut out = [0u32; 8];
        let mut i = 0;
        while i < 8 {
            out[i] = 1u32 << (k.wrapping_mul(SBBF_SALT[i]) >> 27);
            i += 1;
        }
        out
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

    #[inline(always)]
    fn contains_in_block(b: &[u32; 8], h: u64) -> bool {
        let k = (h ^ (h >> 32)) as u32;
        #[cfg(all(target_arch = "aarch64", not(miri)))]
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
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(miri)))]
        {
            use core::arch::x86_64::{
                __m256i, _mm256_loadu_si256, _mm256_mullo_epi32, _mm256_set1_epi32,
                _mm256_sllv_epi32, _mm256_srli_epi32, _mm256_testc_si256,
            };
            // SAFETY: `SBBF_SALT` and `b` are 32 bytes each; `_mm256_loadu_si256` permits unaligned
            // 32-byte loads and AVX2 is verified by `target_feature = "avx2"`.
            unsafe {
                let vk = _mm256_set1_epi32(k as i32);
                let salt = _mm256_loadu_si256(SBBF_SALT.as_ptr().cast::<__m256i>());
                let sh = _mm256_srli_epi32::<27>(_mm256_mullo_epi32(vk, salt));
                let mask = _mm256_sllv_epi32(_mm256_set1_epi32(1), sh);
                let blk = _mm256_loadu_si256(b.as_ptr().cast::<__m256i>());
                _mm256_testc_si256(blk, mask) != 0
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", not(miri)),
            all(target_arch = "x86_64", target_feature = "avx2", not(miri))
        )))]
        {
            let mut hit = !0u32;
            let mut i = 0;
            while i < 8 {
                hit &= b[i] >> (k.wrapping_mul(SBBF_SALT[i]) >> 27);
                i += 1;
            }
            (hit & 1) != 0
        }
    }

    /// Tests whether a 64-bit hash may belong to the filter (zero false negatives).
    #[inline(always)]
    #[must_use]
    pub fn contains_hash(&self, h: u64) -> bool {
        Self::contains_in_block(&self.blocks[self.block_index(h)], h)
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
                    let hit = Self::contains_in_block(&blocks[c_bi[i] & mask], c_hash[i]);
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
