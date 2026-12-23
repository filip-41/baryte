//! Cache-line-padded lock-free memory budget tracking with pressure clamping and coarse chunking.

use alloc::sync::Arc;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::{CachePadded, SpillIo};
use crate::model::columnar::{
    BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, VectorBatch,
};

use super::EngineError;

/// Default coarse reservation chunk size (`64 KiB`) keeping hot loops off atomic instructions.
pub const BUDGET_CHUNK_BYTES: usize = 64 * 1024;

/// Lock-free memory budget pool shared across operators in a single query execution.
///
/// Implements [`BudgetAccount`] so owned [`crate::model::columnar::TrackedBuf`] allocations release
/// their exact byte reservations automatically on drop.
pub struct BudgetPool {
    used: CachePadded<AtomicUsize>,
    peak: CachePadded<AtomicUsize>,
    limit: usize,
    spill: Option<Arc<dyn SpillIo>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BudgetPool>();
};

impl fmt::Debug for BudgetPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BudgetPool")
            .field("used", &self.used())
            .field("peak", &self.peak())
            .field("limit", &self.limit)
            .field("has_spill", &self.spill.is_some())
            .finish()
    }
}

impl BudgetPool {
    /// Creates a new budget pool with hard byte ceiling `limit` and optional `spill` store.
    #[inline]
    #[must_use]
    pub fn new(limit: usize, spill: Option<Arc<dyn SpillIo>>) -> Self {
        Self {
            used: CachePadded::new(AtomicUsize::new(0)),
            peak: CachePadded::new(AtomicUsize::new(0)),
            limit,
            spill,
        }
    }

    /// Returns the currently reserved byte count.
    #[inline]
    #[must_use]
    pub fn used(&self) -> usize {
        self.used.0.load(Ordering::Acquire)
    }

    /// Returns the high-water mark of reserved bytes observed by this pool.
    #[inline]
    #[must_use]
    pub fn peak(&self) -> usize {
        self.peak.0.load(Ordering::Acquire)
    }

    /// Returns the configured hard memory ceiling in bytes.
    #[inline]
    #[must_use]
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// Returns a reference to the optional attached [`SpillIo`] backend.
    #[inline]
    #[must_use]
    pub fn spill_io(&self) -> Option<&Arc<dyn SpillIo>> {
        self.spill.as_ref()
    }

    /// Returns `true` when reserved memory has reached at least 75% of [`Self::limit`].
    #[inline]
    #[must_use]
    pub fn is_under_pressure(&self) -> bool {
        if self.limit == 0 {
            return true;
        }
        let three_quarters = (self.limit / 4) * 3 + ((self.limit % 4) * 3) / 4;
        self.used() >= three_quarters
    }

    /// Returns a recommended worker count clamped under memory pressure.
    #[inline]
    #[must_use]
    pub fn recommended_workers(&self, requested: usize) -> usize {
        self.recommended_workers_with_floor(requested, 0)
    }

    /// Returns a recommended worker count clamped by both a per-worker memory floor (`op_floor`
    /// bytes) and current memory pressure.
    ///
    /// When `op_floor > 0`, workers are capped to `requested.min((self.limit / (2 * op_floor)).max(1))`
    /// so small memory budgets avoid multiplying stateful per-worker buffers across too many
    /// threads. Under pressure (`>= 75%` used) the count is halved; at `>= 90%` it clamps to `1`.
    #[inline]
    #[must_use]
    pub fn recommended_workers_with_floor(&self, requested: usize, op_floor: usize) -> usize {
        let mut w = requested.max(1);
        if self.limit == 0 {
            return 1;
        }
        if op_floor > 0 {
            let denom = op_floor.saturating_mul(2);
            let max_by_budget = (self.limit / denom).max(1);
            w = w.min(max_by_budget);
        }
        if !self.is_under_pressure() {
            return w;
        }
        let ninety_pct = (self.limit / 10) * 9 + ((self.limit % 10) * 9) / 10;
        if self.used() >= ninety_pct {
            1
        } else {
            (w / 2).max(1)
        }
    }

    /// Atomically reserves `bytes`, returning [`EngineError::OutOfMemory`] if `used + bytes > limit`.
    pub(crate) fn reserve_raw(&self, bytes: usize) -> Result<(), EngineError> {
        if bytes == 0 {
            return Ok(());
        }
        let mut cur = self.used.0.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return Err(EngineError::OutOfMemory);
            };
            if next > self.limit {
                return Err(EngineError::OutOfMemory);
            }
            match self
                .used
                .0
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.peak.0.fetch_max(next, Ordering::Relaxed);
                    return Ok(());
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Releases `bytes` back to the pool (saturating cleanly at zero).
    pub(crate) fn release_raw(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut cur = self.used.0.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self
                .used
                .0
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically reserves `bytes` and returns an RAII [`BudgetGuard`] that releases them on drop.
    #[inline]
    pub fn try_reserve(&self, bytes: usize) -> Result<BudgetGuard<'_>, EngineError> {
        self.reserve_raw(bytes)?;
        Ok(BudgetGuard {
            pool: self,
            reserved: bytes,
        })
    }

    /// Creates a coarse-chunked local accumulator backed by this pool.
    #[inline]
    #[must_use]
    pub fn chunker(&self) -> BudgetChunker<'_> {
        let step = if self.limit < BUDGET_CHUNK_BYTES * 8 {
            (self.limit / 8).clamp(1024, BUDGET_CHUNK_BYTES)
        } else {
            BUDGET_CHUNK_BYTES
        };
        BudgetChunker {
            pool: self,
            reserved: 0,
            used_local: 0,
            chunk_size: step,
        }
    }
}

impl BudgetAccount for BudgetPool {
    #[inline]
    fn try_reserve(&self, bytes: usize) -> bool {
        self.reserve_raw(bytes).is_ok()
    }

    #[inline]
    fn release(&self, bytes: usize) {
        self.release_raw(bytes);
    }
}

/// RAII reservation guard releasing its exact reserved bytes back to [`BudgetPool`] on drop.
#[derive(Debug)]
pub struct BudgetGuard<'a> {
    pool: &'a BudgetPool,
    reserved: usize,
}

impl<'a> BudgetGuard<'a> {
    /// Returns the byte count currently held by this guard.
    #[inline]
    #[must_use]
    pub const fn reserved(&self) -> usize {
        self.reserved
    }

    /// Reserves an additional `extra` bytes under this guard.
    #[inline]
    pub fn grow(&mut self, extra: usize) -> Result<(), EngineError> {
        self.pool.reserve_raw(extra)?;
        self.reserved = self.reserved.saturating_add(extra);
        Ok(())
    }

    /// Releases `delta` bytes early from this guard (clamped to `self.reserved`).
    #[inline]
    pub fn shrink(&mut self, delta: usize) {
        let to_release = delta.min(self.reserved);
        self.reserved -= to_release;
        self.pool.release_raw(to_release);
    }

    /// Consumes this guard without releasing its reservation, returning the reserved byte count
    /// for transfer into a [`crate::model::columnar::TrackedBuf`].
    #[inline]
    #[must_use]
    pub fn into_raw(mut self) -> usize {
        let r = self.reserved;
        self.reserved = 0;
        r
    }
}

impl Drop for BudgetGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.pool.release_raw(self.reserved);
            self.reserved = 0;
        }
    }
}

/// Worker-local coarse-chunked budget tracker amortizing atomic operations into `>= 64 KiB` chunks
/// (or smaller chunks when the pool limit itself is tiny).
#[derive(Debug)]
pub struct BudgetChunker<'a> {
    pool: &'a BudgetPool,
    reserved: usize,
    used_local: usize,
    chunk_size: usize,
}

impl<'a> BudgetChunker<'a> {
    /// Accounts for `bytes` of local growth, reserving a coarse chunk from [`BudgetPool`] only
    /// when local demand exceeds the already-reserved headroom.
    #[inline]
    pub fn track_add(&mut self, bytes: usize) -> Result<(), EngineError> {
        let target = self
            .used_local
            .checked_add(bytes)
            .ok_or(EngineError::OutOfMemory)?;
        if target > self.reserved {
            let deficit = target - self.reserved;
            let request = deficit.next_multiple_of(self.chunk_size);
            if self.pool.reserve_raw(request).is_err() {
                // Retry with exact deficit in case rounding past `limit` caused the rejection.
                self.pool.reserve_raw(deficit)?;
                self.reserved = self.reserved.saturating_add(deficit);
            } else {
                self.reserved = self.reserved.saturating_add(request);
            }
        }
        self.used_local = target;
        Ok(())
    }

    /// Updates local usage to `new_used`, reserving additional chunks on growth or releasing whole
    /// chunks when local usage shrinks substantially.
    #[inline]
    pub fn set_usage(&mut self, new_used: usize) -> Result<(), EngineError> {
        if new_used > self.used_local {
            self.track_add(new_used - self.used_local)
        } else {
            self.used_local = new_used;
            if self.reserved >= self.used_local.saturating_add(self.chunk_size * 2) {
                let keep = self.used_local.next_multiple_of(self.chunk_size);
                let release = self.reserved.saturating_sub(keep);
                if release > 0 {
                    self.reserved -= release;
                    self.pool.release_raw(release);
                }
            }
            Ok(())
        }
    }

    /// Releases all bytes held by this chunker back to [`BudgetPool`].
    #[inline]
    pub fn release_all(&mut self) {
        if self.reserved > 0 {
            self.pool.release_raw(self.reserved);
            self.reserved = 0;
        }
        self.used_local = 0;
    }

    /// Returns the underlying [`BudgetPool`].
    #[inline]
    #[must_use]
    pub const fn pool(&self) -> &'a BudgetPool {
        self.pool
    }

    /// Returns the local tracked byte count.
    #[inline]
    #[must_use]
    pub const fn local_used(&self) -> usize {
        self.used_local
    }

    /// Consumes this chunker without releasing its reservation, returning the reserved byte count
    /// for transfer into an [`OwnedBudgetGuard`].
    #[inline]
    #[must_use]
    pub(crate) fn into_raw(mut self) -> usize {
        let r = self.reserved;
        self.reserved = 0;
        self.used_local = 0;
        r
    }
}

impl Drop for BudgetChunker<'_> {
    #[inline]
    fn drop(&mut self) {
        self.release_all();
    }
}

/// Owned RAII budget reservation holding an `Arc<BudgetPool>` so worker-accumulated reservations
/// remain accounted for across scan-to-finalize handoff until the underlying state is dropped.
#[derive(Debug)]
pub(crate) struct OwnedBudgetGuard {
    pool: Arc<BudgetPool>,
    reserved: usize,
}

impl OwnedBudgetGuard {
    #[inline]
    pub(crate) const fn from_raw(pool: Arc<BudgetPool>, reserved: usize) -> Self {
        Self { pool, reserved }
    }
}

impl Drop for OwnedBudgetGuard {
    #[inline]
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.pool.release_raw(self.reserved);
            self.reserved = 0;
        }
    }
}

/// Returns the per-row fixed storage width in bytes for `ty`.
#[inline]
pub(crate) fn logical_type_row_width(ty: &LogicalType) -> usize {
    match ty {
        LogicalType::Null => 0,
        LogicalType::Bool => 1,
        LogicalType::Int32 | LogicalType::Date32 => 4,
        LogicalType::Int64 | LogicalType::Timestamp64 { .. } | LogicalType::Float64 => 8,
        LogicalType::Decimal { precision, .. } => {
            if *precision <= 9 {
                4
            } else if *precision <= 18 {
                8
            } else {
                16
            }
        }
        LogicalType::Utf8 | LogicalType::Binary | LogicalType::Dict { .. } => 16,
    }
}

/// Estimates untracked heap bytes held by `col` (data array + optional validity bitmap).
pub(crate) fn estimate_col_bytes(col: &ColumnVector) -> usize {
    let data_bytes = match &col.data {
        ColumnData::FlatI32(v) => v.len().saturating_mul(4),
        ColumnData::FlatI64(v) => v.len().saturating_mul(8),
        ColumnData::FlatI128(v) => v.len().saturating_mul(16),
        ColumnData::FlatF64(v) => v.len().saturating_mul(8),
        ColumnData::FlatBool(v) => v.len(),
        ColumnData::StringView(v) => v.len().saturating_mul(16),
        ColumnData::Dictionary { keys, values } => keys
            .len()
            .saturating_mul(4)
            .saturating_add(estimate_col_bytes(values)),
        ColumnData::Constant { .. } => 0,
    };
    let valid_bytes = col.validity.as_ref().map_or(0, |bm| bm.len().div_ceil(8));
    data_bytes.saturating_add(valid_bytes)
}

/// Estimates heap bytes held by `batch` that are NOT already accounted for by a tracked
/// [`crate::model::columnar::TrackedBuf`].
pub(crate) fn estimate_batch_untracked_bytes(batch: &VectorBatch<'_>) -> usize {
    let col_bytes: usize = batch
        .columns
        .iter()
        .map(estimate_col_bytes)
        .fold(0usize, usize::saturating_add);
    let sel_bytes = batch.sel.as_ref().map_or(0, |s| s.len().saturating_mul(4));
    let untracked_buf_bytes: usize = batch
        .buffers
        .iter()
        .map(|b| match b {
            BufferBacking::Borrowed(s) => s.len(),
            BufferBacking::Owned { buf, len, .. } => {
                if buf.budget_account().is_some() {
                    0
                } else {
                    *len
                }
            }
        })
        .fold(0usize, usize::saturating_add);
    col_bytes
        .saturating_add(sel_bytes)
        .saturating_add(untracked_buf_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::TrackedBuf;

    #[test]
    fn budget_pool_reserve_drop_pressure_and_tracked_buf() {
        let pool = Arc::new(BudgetPool::new(1000, None));
        assert_eq!(pool.limit(), 1000);
        assert_eq!(pool.used(), 0);
        assert_eq!(pool.peak(), 0);
        assert!(!pool.is_under_pressure());
        assert_eq!(pool.recommended_workers(8), 8);

        {
            let mut g1 = pool.try_reserve(400).unwrap();
            assert_eq!(pool.used(), 400);
            assert_eq!(pool.peak(), 400);
            assert!(!pool.is_under_pressure());

            g1.grow(350).unwrap(); // 750 == 75%
            assert_eq!(pool.used(), 750);
            assert_eq!(pool.peak(), 750);
            assert!(pool.is_under_pressure());
            assert_eq!(pool.recommended_workers(8), 4);

            let g2 = pool.try_reserve(160).unwrap(); // 910 >= 90%
            assert_eq!(pool.recommended_workers(8), 1);
            assert_eq!(pool.try_reserve(100).unwrap_err(), EngineError::OutOfMemory);

            g1.shrink(100);
            assert_eq!(pool.used(), 810);
            assert_eq!(pool.peak(), 910);
            drop(g2);
            assert_eq!(pool.used(), 650);
            assert!(!pool.is_under_pressure());
        }
        assert_eq!(pool.used(), 0);
        assert_eq!(pool.peak(), 910);

        // Transfer reservation into TrackedBuf and verify release on drop.
        let g = pool.try_reserve(256).unwrap();
        let raw = g.into_raw();
        let buf = TrackedBuf::with_budget(alloc::vec![0u8; 64], raw, Arc::clone(&pool) as _);
        assert_eq!(pool.used(), 256);
        drop(buf);
        assert_eq!(pool.used(), 0);
    }

    #[test]
    fn budget_chunker_coalesces_and_releases() {
        let pool = BudgetPool::new(1 << 20, None);
        {
            let mut ch = pool.chunker();
            ch.track_add(100).unwrap();
            assert_eq!(pool.used(), BUDGET_CHUNK_BYTES);
            ch.track_add(1000).unwrap();
            assert_eq!(pool.used(), BUDGET_CHUNK_BYTES);
            ch.track_add(BUDGET_CHUNK_BYTES).unwrap();
            assert_eq!(pool.used(), BUDGET_CHUNK_BYTES * 2);
            ch.set_usage(0).unwrap();
            assert_eq!(pool.used(), 0);
        }
        assert_eq!(pool.used(), 0);
    }

    #[test]
    fn recommended_workers_with_floor_clamps_small_budgets_and_pressure() {
        let floor = 256 * 1024;
        // 1 MiB budget with 256 KiB floor -> 1 MiB / (2 * 256 KiB) = 2 workers max.
        let small = BudgetPool::new(1024 * 1024, None);
        assert_eq!(small.recommended_workers_with_floor(16, floor), 2);
        assert_eq!(small.recommended_workers_with_floor(16, 0), 16);

        // Under >= 75% pressure, 2 workers halves to 1.
        let _g = small.try_reserve(800 * 1024).unwrap();
        assert_eq!(small.recommended_workers_with_floor(16, floor), 1);
        drop(_g);

        // Budget smaller than 2 * op_floor always clamps to 1 (never 0).
        let tiny = BudgetPool::new(64 * 1024, None);
        assert_eq!(tiny.recommended_workers_with_floor(8, floor), 1);

        // Huge floor never overflows `2 * op_floor`.
        assert_eq!(small.recommended_workers_with_floor(8, usize::MAX), 1);
    }
}
