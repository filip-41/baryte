use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::Executor;

const SLOT_IDLE: u8 = 0;
const SLOT_HANDED: u8 = 1;
const SLOT_TAKEN: u8 = 2;
const SLOT_SLEEPING: u8 = 3;

#[cfg(not(miri))]
const WORKER_SPIN_MICROS: u64 = 200;

/// 128-byte cache-line-isolated per-worker handoff slot (prevents Apple Silicon 128 B and x86 64 B
/// false sharing). Hot bursts stay purely atomic; workers park on `wake_cv` after brief spinning.
#[repr(align(128))]
struct WorkerSlot {
    state: AtomicU8,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_IDLE),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
        }
    }
}

#[repr(align(128))]
struct PaddedCounter(AtomicUsize);

impl core::ops::Deref for PaddedCounter {
    type Target = AtomicUsize;
    #[inline(always)]
    fn deref(&self) -> &AtomicUsize {
        &self.0
    }
}

struct Shared {
    slots: Box<[WorkerSlot]>,
    // Type-erased `&(dyn Fn(usize, usize) + Sync)` valid strictly while `remaining > 0`
    // and `run_parallel` has not yet passed its completion barrier (including on unwind).
    task_ptr: AtomicPtr<()>,
    active_workers: AtomicUsize,
    // Isolated onto its own 128 B cache line so worker `fetch_sub` never invalidates `task_ptr`.
    remaining: PaddedCounter,
    caller_sleeping: AtomicBool,
    caller_mu: Mutex<()>,
    caller_cv: Condvar,
    shutdown: AtomicBool,
    has_panic: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

#[inline]
fn lock_unpoison<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn new(slots: Box<[WorkerSlot]>) -> Self {
        Self {
            slots,
            task_ptr: AtomicPtr::new(core::ptr::null_mut()),
            active_workers: AtomicUsize::new(0),
            remaining: PaddedCounter(AtomicUsize::new(0)),
            caller_sleeping: AtomicBool::new(false),
            caller_mu: Mutex::new(()),
            caller_cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            has_panic: AtomicBool::new(false),
            panic: Mutex::new(None),
        }
    }

    fn record_panic(&self, payload: Box<dyn Any + Send>) {
        let surplus = {
            let mut slot = lock_unpoison(&self.panic);
            self.has_panic.store(true, Ordering::Release);
            if slot.is_none() {
                *slot = Some(payload);
                None
            } else {
                Some(payload)
            }
        };
        if let Some(p) = surplus {
            let _ = catch_unwind(AssertUnwindSafe(|| drop(p)));
        }
    }

    #[inline]
    fn finish_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::SeqCst) == 1
            && self.caller_sleeping.load(Ordering::SeqCst)
        {
            let _guard = lock_unpoison(&self.caller_mu);
            self.caller_cv.notify_one();
        }
    }
}

/// Caller-owned reusable scoped thread pool.
///
/// The calling thread participates as worker `0`, so `new(n)` spawns at most `n - 1` background
/// threads (clamped to `1..=257` total workers). Nested or concurrent calls to
/// [`Executor::run_parallel`] on the same pool run inline on the calling thread instead of
/// deadlocking or oversubscribing.
pub struct ThreadPoolExecutor {
    threads: usize,
    in_flight: AtomicBool,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl ThreadPoolExecutor {
    /// Creates a thread pool with up to `threads` total workers (including the calling thread).
    ///
    /// Values `< 1` are clamped to `1`, and background workers are capped at `256`.
    #[must_use]
    pub fn new(threads: usize) -> Self {
        let requested = threads.max(1);
        let bg = requested.saturating_sub(1).min(256);
        let mut slots = Vec::with_capacity(bg);
        for _ in 0..bg {
            slots.push(WorkerSlot::new());
        }
        let shared = Arc::new(Shared::new(slots.into_boxed_slice()));
        let mut handles = Vec::with_capacity(bg);
        for slot_idx in 0..bg {
            let s = Arc::clone(&shared);
            match thread::Builder::new().spawn(move || worker_loop(slot_idx, s)) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        let threads = 1 + handles.len();
        Self {
            threads,
            in_flight: AtomicBool::new(false),
            shared,
            handles,
        }
    }

    /// Creates a thread pool sized to [`std::thread::available_parallelism`] (falling back to `1`).
    #[must_use]
    pub fn available() -> Self {
        let n = thread::available_parallelism()
            .map(core::num::NonZeroUsize::get)
            .unwrap_or(1);
        Self::new(n)
    }
}

impl Default for ThreadPoolExecutor {
    fn default() -> Self {
        Self::available()
    }
}

impl core::fmt::Debug for ThreadPoolExecutor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ThreadPoolExecutor")
            .field("threads", &self.threads)
            .finish()
    }
}

impl Drop for ThreadPoolExecutor {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for slot in &self.shared.slots[..self.handles.len()] {
            let _guard = lock_unpoison(&slot.wake_mu);
            slot.wake_cv.notify_one();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// # Safety
/// `ptr` must point to a valid `&(dyn Fn(usize, usize) + Sync)` alive for the call duration.
#[inline]
unsafe fn call_task(ptr: *const (), worker_id: usize, active_workers: usize) {
    // SAFETY: Caller guarantees `ptr` points to a live `&(dyn Fn(usize, usize) + Sync)`.
    let task: &&(dyn Fn(usize, usize) + Sync) =
        unsafe { &*ptr.cast::<&(dyn Fn(usize, usize) + Sync)>() };
    task(worker_id, active_workers);
}

fn worker_loop(slot_idx: usize, shared: Arc<Shared>) {
    let worker_id = slot_idx + 1;
    let slot = &shared.slots[slot_idx];
    loop {
        // Brief spin phase keeps back-to-back waves lock/syscall-free.
        #[cfg(not(miri))]
        {
            let mut spins = 0u32;
            let mut start: Option<std::time::Instant> = None;
            while slot.state.load(Ordering::Relaxed) == SLOT_IDLE {
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 63) == 0 {
                    let t0 = *start.get_or_insert_with(std::time::Instant::now);
                    if t0.elapsed().as_micros() >= u128::from(WORKER_SPIN_MICROS) {
                        break;
                    }
                }
            }
        }

        if slot.state.load(Ordering::Relaxed) == SLOT_HANDED
            && slot
                .state
                .compare_exchange(
                    SLOT_HANDED,
                    SLOT_TAKEN,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            let task_ptr = shared.task_ptr.load(Ordering::Relaxed).cast_const();
            let active_workers = shared.active_workers.load(Ordering::Relaxed);
            let res = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `task_ptr` remains valid until `remaining` reaches 0.
                unsafe { call_task(task_ptr, worker_id, active_workers) };
            }));
            if let Err(payload) = res {
                shared.record_panic(payload);
            }
            // Release `SLOT_IDLE` strictly before decrementing `remaining` so the next wave
            // sees a clean `SLOT_IDLE` state as soon as `remaining == 0`.
            slot.state.store(SLOT_IDLE, Ordering::Release);
            shared.finish_one();
            continue;
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        // Dekker-safe `SeqCst` transition `SLOT_IDLE -> SLOT_SLEEPING` under lock.
        let mut guard = lock_unpoison(&slot.wake_mu);
        if slot
            .state
            .compare_exchange(
                SLOT_IDLE,
                SLOT_SLEEPING,
                Ordering::SeqCst,
                Ordering::Acquire,
            )
            .is_ok()
        {
            while slot.state.load(Ordering::Acquire) == SLOT_SLEEPING
                && !shared.shutdown.load(Ordering::SeqCst)
            {
                guard = slot.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
        drop(guard);
        if shared.shutdown.load(Ordering::Acquire)
            && slot.state.load(Ordering::Acquire) != SLOT_HANDED
        {
            return;
        }
    }
}

struct InFlightGuard<'a>(&'a AtomicBool);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Ensures all background workers finish borrowing `task_ptr` even if worker 0 unwinds.
struct JoinGuard<'a> {
    shared: &'a Shared,
    bg_count: usize,
    task_ptr: *const (),
    active_workers: usize,
    joined: bool,
}

impl JoinGuard<'_> {
    fn wait(&mut self, allow_steal: bool) -> Option<Box<dyn Any + Send>> {
        if self.joined {
            return None;
        }
        self.joined = true;

        // Steal back any unstarted `SLOT_HANDED` slots inline so a sleeping/cold worker never
        // delays a short parallel wave. Disabled during worker-0 unwind to avoid double-panic.
        if allow_steal && self.shared.remaining.load(Ordering::Acquire) > 0 {
            for slot_idx in 0..self.bg_count {
                let slot = &self.shared.slots[slot_idx];
                if slot.state.load(Ordering::Relaxed) == SLOT_HANDED
                    && slot
                        .state
                        .compare_exchange(
                            SLOT_HANDED,
                            SLOT_IDLE,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                {
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        // SAFETY: `task_ptr` is alive until `wait` returns.
                        unsafe { call_task(self.task_ptr, slot_idx + 1, self.active_workers) };
                    }));
                    if let Err(payload) = res {
                        self.shared.record_panic(payload);
                    }
                    self.shared.remaining.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }

        #[cfg(not(miri))]
        for _ in 0..4096 {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                return self.take_panic();
            }
            core::hint::spin_loop();
        }

        if self.shared.remaining.load(Ordering::Acquire) > 0 {
            let mut guard = lock_unpoison(&self.shared.caller_mu);
            self.shared.caller_sleeping.store(true, Ordering::SeqCst);
            while self.shared.remaining.load(Ordering::SeqCst) > 0 {
                guard = self
                    .shared
                    .caller_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            self.shared.caller_sleeping.store(false, Ordering::Relaxed);
        }
        self.take_panic()
    }

    #[inline]
    fn take_panic(&self) -> Option<Box<dyn Any + Send>> {
        self.shared
            .task_ptr
            .store(core::ptr::null_mut(), Ordering::Relaxed);
        if !self.shared.has_panic.load(Ordering::Acquire) {
            return None;
        }
        self.shared.has_panic.store(false, Ordering::Relaxed);
        lock_unpoison(&self.shared.panic).take()
    }
}

impl Drop for JoinGuard<'_> {
    fn drop(&mut self) {
        if let Some(wp) = self.wait(false) {
            let _ = catch_unwind(AssertUnwindSafe(|| drop(wp)));
        }
    }
}

impl Executor for ThreadPoolExecutor {
    #[inline]
    fn parallelism(&self) -> usize {
        self.threads
    }

    fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        let count = workers.clamp(1, self.threads);
        if count == 1
            || self
                .in_flight
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            task(0, 1);
            return;
        }
        let _in_flight = InFlightGuard(&self.in_flight);

        let bg_count = count - 1;
        let task_ref: &(dyn Fn(usize, usize) + Sync) = task;
        let task_ptr = core::ptr::from_ref(&task_ref).cast::<()>();
        self.shared
            .task_ptr
            .store(task_ptr.cast_mut(), Ordering::Relaxed);
        self.shared.active_workers.store(count, Ordering::Relaxed);
        self.shared.remaining.store(bg_count, Ordering::Release);

        for slot in &self.shared.slots[..bg_count] {
            let prev = slot.state.swap(SLOT_HANDED, Ordering::SeqCst);
            if prev == SLOT_SLEEPING {
                let _guard = lock_unpoison(&slot.wake_mu);
                slot.wake_cv.notify_one();
            }
        }

        let mut join_guard = JoinGuard {
            shared: &self.shared,
            bg_count,
            task_ptr,
            active_workers: count,
            joined: false,
        };
        let caller_res = catch_unwind(AssertUnwindSafe(|| task(0, count)));
        let worker_panic = join_guard.wait(caller_res.is_ok());

        if let Err(payload) = caller_res {
            if let Some(wp) = worker_panic {
                let _ = catch_unwind(AssertUnwindSafe(|| drop(wp)));
            }
            resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            resume_unwind(payload);
        }
    }
}
