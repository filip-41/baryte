//! Caller-supplied execution and cancellation capabilities.
//!
//! `stury` has no global thread pools or background runtime. Parallel operations accept an
//! [`Executor`] and a [`CancelToken`] explicitly so callers control concurrency and cancellation
//! in both `std` and `no_std` environments.

use core::sync::atomic::{AtomicBool, Ordering};

mod io;
#[cfg_attr(not(feature = "fmt-json"), allow(dead_code))]
pub(crate) mod parallel;
#[cfg(all(feature = "std", not(target_family = "wasm")))]
mod pool;

pub use io::{
    Clock, IoError, MemSpillIo, NoopClock, OwnedReadAt, ReadAt, Rng, SliceReadAt, SpillHandle,
    SpillIo, SplitMix64,
};
#[cfg(feature = "std")]
pub use io::{FileReadAt, MonotonicClock, TempSpillIo, os_seed};
#[cfg(all(feature = "std", not(target_family = "wasm")))]
pub use pool::ThreadPoolExecutor;

/// 128-byte cache-line-padded wrapper preventing false sharing on Apple Silicon (128 B) and
/// x86-64 (64 B).
#[cfg_attr(
    not(any(
        feature = "std",
        feature = "fmt-json",
        feature = "fmt-csv",
        feature = "engine-vec"
    )),
    allow(dead_code)
)]
#[repr(align(128))]
pub(crate) struct CachePadded<T>(pub(crate) T);

#[cfg_attr(
    not(any(
        feature = "std",
        feature = "fmt-json",
        feature = "fmt-csv",
        feature = "engine-vec"
    )),
    allow(dead_code)
)]
impl<T> CachePadded<T> {
    #[inline]
    pub(crate) const fn new(val: T) -> Self {
        Self(val)
    }
}

impl<T> core::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> core::ops::DerefMut for CachePadded<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Portable internal lock (`std::sync::Mutex` under `std`, Acquire/Release TTAS spinlock under
/// `no_std`).
#[cfg(feature = "std")]
pub(crate) struct SyncLock<T>(std::sync::Mutex<T>);

#[cfg(feature = "std")]
impl<T> SyncLock<T> {
    #[inline]
    pub(crate) fn new(val: T) -> Self {
        Self(std::sync::Mutex::new(val))
    }

    #[inline]
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut *guard)
    }

    #[cfg_attr(
        not(any(
            feature = "fmt-json",
            feature = "fmt-csv",
            feature = "fmt-parquet",
            feature = "engine-vec"
        )),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) fn into_inner(self) -> T {
        self.0.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(not(feature = "std"))]
pub(crate) struct SyncLock<T> {
    locked: AtomicBool,
    data: core::cell::UnsafeCell<T>,
}

// SAFETY: `SyncLock<T>` enforces exclusive mutable access via Acquire/Release `AtomicBool` lock.
#[cfg(not(feature = "std"))]
unsafe impl<T: Send> Sync for SyncLock<T> {}
// SAFETY: Owning `SyncLock<T>` transfers sole ownership of `T`.
#[cfg(not(feature = "std"))]
unsafe impl<T: Send> Send for SyncLock<T> {}

#[cfg(not(feature = "std"))]
impl<T> SyncLock<T> {
    #[inline]
    pub(crate) fn new(val: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            data: core::cell::UnsafeCell::new(val),
        }
    }

    #[inline]
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        struct Unlock<'a>(&'a AtomicBool);
        impl Drop for Unlock<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        loop {
            if !self.locked.load(Ordering::Relaxed)
                && self
                    .locked
                    .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                let _guard = Unlock(&self.locked);
                // SAFETY: Lock is exclusively held until `_guard` drops.
                return f(unsafe { &mut *self.data.get() });
            }
            core::hint::spin_loop();
        }
    }

    #[cfg_attr(
        not(any(
            feature = "fmt-json",
            feature = "fmt-csv",
            feature = "fmt-parquet",
            feature = "engine-vec"
        )),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) fn into_inner(self) -> T {
        self.data.into_inner()
    }
}

/// Scoped fork-join executor.
///
/// [`Executor::parallelism`] counts the calling thread and is always `>= 1`.
/// [`Executor::run_parallel`] invokes `task(worker_id, active_workers)` for every `worker_id` in
/// `0..active_workers`, where `1 <= active_workers <= workers.clamp(1, self.parallelism())`, and
/// joins all workers before returning (including when a worker panics). Tasks must not use
/// inter-worker barriers, since an executor may fall back to `active_workers == 1` on nested or
/// concurrent calls.
pub trait Executor: Sync {
    /// Maximum worker count including the calling thread (always `>= 1`).
    fn parallelism(&self) -> usize;

    /// Runs `task(worker_id, active_workers)` across `0..active_workers` and joins all workers
    /// before returning.
    fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync));
}

/// Single-threaded executor that runs tasks inline on the calling thread.
#[derive(Debug, Default, Clone, Copy)]
pub struct InlineExecutor;

impl Executor for InlineExecutor {
    #[inline]
    fn parallelism(&self) -> usize {
        1
    }

    #[inline]
    fn run_parallel(&self, _workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        task(0, 1);
    }
}

/// Single-threaded stub of `ThreadPoolExecutor` on WebAssembly targets (always `parallelism() == 1`).
#[cfg(all(feature = "std", target_family = "wasm"))]
#[derive(Debug, Default, Clone, Copy)]
pub struct ThreadPoolExecutor;

#[cfg(all(feature = "std", target_family = "wasm"))]
impl ThreadPoolExecutor {
    /// Creates a single-threaded executor on WebAssembly (`threads` is ignored).
    #[must_use]
    pub const fn new(_threads: usize) -> Self {
        Self
    }

    /// Creates a single-threaded executor on WebAssembly.
    #[must_use]
    pub const fn available() -> Self {
        Self
    }
}

#[cfg(all(feature = "std", target_family = "wasm"))]
impl Executor for ThreadPoolExecutor {
    #[inline]
    fn parallelism(&self) -> usize {
        1
    }

    #[inline]
    fn run_parallel(&self, _workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        task(0, 1);
    }
}

/// Cooperative cancellation token polled at stream chunk boundaries.
pub trait CancelToken: Sync {
    /// Returns `true` once cancellation has been requested.
    fn is_cancelled(&self) -> bool;
}

/// Cancellation token that is never cancelled.
#[derive(Debug, Default, Clone, Copy)]
pub struct NeverCancel;

impl CancelToken for NeverCancel {
    #[inline]
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// Atomic cancellation flag that can be triggered from another thread.
#[derive(Debug, Default)]
pub struct AtomicCancelToken(AtomicBool);

impl AtomicCancelToken {
    /// Creates a new non-cancelled token.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    /// Marks the token as cancelled.
    #[inline]
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
}

impl CancelToken for AtomicCancelToken {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicUsize;

    #[test]
    fn inline_executor_and_cancel_smoke() {
        let count = AtomicUsize::new(0);
        InlineExecutor.run_parallel(4, &|id, active| {
            assert_eq!(id, 0);
            assert_eq!(active, 1);
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 1);

        let tok = AtomicCancelToken::new();
        assert!(!tok.is_cancelled());
        tok.cancel();
        assert!(tok.is_cancelled());

        let lock = SyncLock::new(10usize);
        lock.with(|v| *v += 5);
        assert_eq!(lock.into_inner(), 15);
    }

    #[cfg(feature = "std")]
    #[test]
    fn thread_pool_executor_smoke_all_std_targets() {
        let exec = ThreadPoolExecutor::new(4);
        #[cfg(target_family = "wasm")]
        assert_eq!(exec.parallelism(), 1);
        #[cfg(not(target_family = "wasm"))]
        assert!(exec.parallelism() >= 1);

        let ran = AtomicUsize::new(0);
        exec.run_parallel(4, &|id, active| {
            assert!(id < active);
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::Relaxed), exec.parallelism());
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    #[test]
    fn thread_pool_executor_reuses_workers_handles_nesting_and_unwinds() {
        let exec = ThreadPoolExecutor::new(4);
        let hits = [
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ];
        // Run twice to verify epoch reuse + nested run_parallel falls back inline with active=1.
        for _ in 0..2 {
            exec.run_parallel(4, &|id, active| {
                assert_eq!(active, exec.parallelism());
                hits[id].fetch_add(1, Ordering::Relaxed);
                let nested = AtomicUsize::new(0);
                exec.run_parallel(4, &|nid, nactive| {
                    assert_eq!(nid, 0);
                    assert_eq!(nactive, 1);
                    nested.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(nested.load(Ordering::Relaxed), 1);
            });
        }
        for h in &hits[..exec.parallelism()] {
            assert_eq!(h.load(Ordering::Relaxed), 2);
        }

        #[cfg(panic = "unwind")]
        if exec.parallelism() >= 3 {
            // Verify worker 0 panic joins all background workers cleanly before unwinding.
            let completed = AtomicUsize::new(0);
            let p0 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                exec.run_parallel(3, &|id, _| {
                    if id == 0 {
                        panic!("worker 0 boom");
                    }
                    completed.fetch_add(1, Ordering::Relaxed);
                });
            }));
            assert!(p0.is_err());
            assert_eq!(completed.load(Ordering::Relaxed), 2);

            // Verify background worker panic propagates cleanly and leaves the pool reusable.
            let p1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                exec.run_parallel(3, &|id, _| {
                    if id == 1 {
                        panic!("worker 1 boom");
                    }
                });
            }));
            assert!(p1.is_err());

            let post = AtomicUsize::new(0);
            exec.run_parallel(2, &|_, active| {
                assert_eq!(active, 2);
                post.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(post.load(Ordering::Relaxed), 2);
        }
    }
}
