//! Reusable parallel chunk scheduling and lock-free disjoint buffer primitives.
//!
//! Shared across all formats and parallel engines (`no_std + alloc`, zero mutable globals).

use core::marker::PhantomData;
#[cfg(any(feature = "fmt-json", feature = "fmt-csv"))]
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[cfg(any(feature = "fmt-json", feature = "fmt-csv"))]
use super::{CachePadded, CancelToken, Executor};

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
    #[cfg_attr(
        not(any(feature = "fmt-json", feature = "fmt-csv", feature = "engine-vec")),
        allow(dead_code)
    )]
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
    #[cfg_attr(
        not(any(feature = "fmt-json", feature = "fmt-csv", feature = "engine-vec")),
        allow(dead_code)
    )]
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
    #[cfg_attr(not(any(feature = "fmt-json", feature = "fmt-csv")), allow(dead_code))]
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
#[cfg(any(feature = "fmt-json", feature = "fmt-csv"))]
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
    let next = CachePadded::new(AtomicUsize::new(0));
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
