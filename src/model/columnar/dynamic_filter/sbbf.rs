//! 256-bit register-blocked Split-Block Bloom Filter ([`Sbbf256`]).

use alloc::vec;
use alloc::vec::Vec;

use crate::host::{Executor, SyncLock};

use super::super::hash::hash_numeric_i64;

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

    /// Tests whether a 64-bit hash may belong to the filter (zero false negatives).
    #[inline(always)]
    #[must_use]
    pub fn contains_hash(&self, h: u64) -> bool {
        let k = (h ^ (h >> 32)) as u32;
        let b = &self.blocks[self.block_index(h)];
        let mut hit = !0u32;
        let mut i = 0;
        while i < 8 {
            hit &= b[i] >> (k.wrapping_mul(SBBF_SALT[i]) >> 27);
            i += 1;
        }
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
