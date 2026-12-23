//! Reusable parallel chunk scheduling and lock-free disjoint buffer primitives.
//!
//! Shared across all formats and parallel engines (`no_std + alloc`, zero mutable globals).

use core::marker::PhantomData;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::{CancelToken, Executor};

/// Minimum document size (256 KiB) for automatic two-phase parallel single-document dispatch.
pub(crate) const PAR_MIN_BYTES: usize = 256 * 1024;

/// Minimum worker count (`Executor::parallelism()`) for automatic two-phase single-document
/// dispatch. Below 3 threads the two-phase instruction overhead outweighs thread scaling.
pub(crate) const PAR_MIN_THREADS: usize = 3;

/// Maximum chunk size (256 MiB), keeping all chunk-relative offsets (`u32`) and signed depth
/// deltas (`i32`) safely bounded even on multi-gigabyte inputs.
pub(crate) const MAX_CHUNK_SIZE: usize = 256 * 1024 * 1024;

/// Chooses a chunk size balancing L1D/L2 locality with dynamic work-stealing across `workers`
/// heterogeneous cores (~4 chunks per worker, clamped to `[16 KiB, 64 KiB]`).
#[inline]
#[must_use]
pub(crate) const fn default_chunk_size(len: usize, workers: usize) -> usize {
    let w = if workers == 0 { 1 } else { workers };
    let target = len / (w * 4);
    if target < 16 * 1024 {
        16 * 1024
    } else if target > 64 * 1024 {
        64 * 1024
    } else {
        target.next_multiple_of(4096)
    }
}

/// 64-byte-block-aligned chunk geometry for a parallel single-document pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChunkPartition {
    pub doc_start: usize,
    pub chunk_size: usize,
    pub num_chunks: usize,
    pub blocks_per_full_chunk: usize,
    pub total_blocks: usize,
}

impl ChunkPartition {
    /// Partitions `src_len - doc_start` bytes into 64-byte-aligned chunks clamped safely to
    /// `[64, MAX_CHUNK_SIZE]` and capped to `payload_len` (rounded up to 64 B) so oversized
    /// `chunk_size` arguments never overflow or over-allocate metadata buffers.
    #[inline]
    #[must_use]
    pub(crate) fn new(src_len: usize, doc_start: usize, chunk_size: usize) -> Self {
        let payload_len = src_len - doc_start;
        let max_useful = payload_len.clamp(64, MAX_CHUNK_SIZE);
        let csize = chunk_size
            .clamp(64, MAX_CHUNK_SIZE)
            .min(max_useful)
            .next_multiple_of(64);
        let num_chunks = payload_len.div_ceil(csize);
        let blocks_per_full_chunk = csize / 64;
        let total_blocks = payload_len.div_ceil(64);
        Self {
            doc_start,
            chunk_size: csize,
            num_chunks,
            blocks_per_full_chunk,
            total_blocks,
        }
    }

    /// Returns `(chunk_start, chunk_end)` byte offsets in `src` for chunk `c`.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn bounds(&self, c: usize, src_len: usize) -> (usize, usize) {
        let cs = self.doc_start + c * self.chunk_size;
        let ce = cs.saturating_add(self.chunk_size);
        let ce = if ce < src_len { ce } else { src_len };
        (cs, ce)
    }
}

/// 128-byte cache-line-padded atomic counter preventing false sharing on Apple Silicon (128 B)
/// and x86-64 (64 B).
#[repr(align(128))]
struct PaddedAtomic(AtomicUsize);

impl PaddedAtomic {
    #[inline]
    const fn new(v: usize) -> Self {
        Self(AtomicUsize::new(v))
    }

    #[inline(always)]
    fn fetch_add(&self, n: usize, order: Ordering) -> usize {
        self.0.fetch_add(n, order)
    }
}

/// Lifetime-bound disjoint mutable view over a pre-allocated buffer shared across scoped workers.
///
/// Safety relies on callers enforcing mutually exclusive index ranges per chunk ID.
pub(crate) struct DisjointBuf<'a, T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<&'a mut [T]>,
}

// SAFETY: Workers strictly write mutually disjoint ranges indexed by unique chunk IDs.
unsafe impl<T: Send> Sync for DisjointBuf<'_, T> {}

impl<'a, T> DisjointBuf<'a, T> {
    /// Wraps `slice` for disjoint parallel mutation, tying the view's lifetime to `slice`.
    #[inline(always)]
    pub(crate) fn from_slice(slice: &'a mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            _marker: PhantomData,
        }
    }

    /// Returns a mutable subslice `[start..start + count]`.
    ///
    /// # Safety
    /// Caller guarantees `[start..start + count]` is in bounds and does not overlap any range
    /// accessed concurrently by another worker.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice_mut(&self, start: usize, count: usize) -> &mut [T] {
        debug_assert!(start.saturating_add(count) <= self.len);
        // SAFETY: Caller guarantees non-overlapping, in-bounds range.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(start), count) }
    }

    /// Returns a mutable reference to element `idx`.
    ///
    /// # Safety
    /// Caller guarantees `idx < self.len` and no other worker concurrently accesses `idx`.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn get_mut(&self, idx: usize) -> &mut T {
        debug_assert!(idx < self.len);
        // SAFETY: Caller guarantees unique, in-bounds index.
        unsafe { &mut *self.ptr.add(idx) }
    }
}

/// Runs `body(chunk_idx)` across `0..num_chunks` using lock-free dynamic work claiming on `exec`,
/// polling `cancel` between batches. Returns `true` if cancelled before completing all chunks.
pub(crate) fn parallel_chunks<F>(
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    num_chunks: usize,
    batch: usize,
    body: F,
) -> bool
where
    F: Fn(usize) + Sync,
{
    if num_chunks == 0 {
        return cancel.is_cancelled();
    }
    let batch = batch.max(1);
    let workers = exec.parallelism().min(num_chunks).max(1);
    let next = PaddedAtomic::new(0);
    let cancelled = AtomicBool::new(false);

    exec.run_parallel(workers, &|_wid, _active| loop {
        if cancelled.load(Ordering::Relaxed) || cancel.is_cancelled() {
            cancelled.store(true, Ordering::Relaxed);
            break;
        }
        let c0 = next.fetch_add(batch, Ordering::Relaxed);
        if c0 >= num_chunks {
            break;
        }
        let c_end = (c0 + batch).min(num_chunks);
        for c in c0..c_end {
            body(c);
        }
    });

    cancelled.load(Ordering::Relaxed)
}
