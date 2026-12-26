//! Layer-4 `no_std + alloc` streaming I/O primitives: reusable `SlabPool`, chunk boundary
//! snapping (`snap_chunk_end`), IEEE CRC-32 ([`checksum`]), block decompression ([`compress`]),
//! pull-based chunked text transcoding ([`stream`]), and streaming ZIP/ZIP64 (`zip`).

pub mod checksum;
pub mod compress;
pub mod ordered;
pub mod stream;
#[cfg(feature = "io-gzip")]
#[doc(hidden)]
pub mod zip;

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::host::{IoError, SyncLock};
use crate::model::columnar::BudgetAccount;

/// RFC 7464 JSON Text Sequences record separator byte (`0x1E`).
#[allow(dead_code)]
const RECORD_SEPARATOR: u8 = 0x1E;

/// Reusable fixed-size byte slab pool (`2W + 2` slabs by default) with optional [`BudgetAccount`]
/// tracking (`Send + Sync`).
#[allow(dead_code)]
pub(crate) struct SlabPool {
    slab_size: usize,
    max_slabs: usize,
    budget: Option<Arc<dyn BudgetAccount>>,
    free: SyncLock<Vec<(Vec<u8>, usize)>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SlabPool>();
};

impl core::fmt::Debug for SlabPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SlabPool")
            .field("slab_size", &self.slab_size)
            .field("max_slabs", &self.max_slabs)
            .field("has_budget", &self.budget.is_some())
            .finish()
    }
}

#[allow(dead_code)]
impl SlabPool {
    /// Creates a [`SlabPool`] retaining up to `2 * workers.max(1) + 2` reusable slabs of
    /// `slab_size` bytes.
    #[inline]
    #[must_use]
    pub(crate) fn new(
        workers: usize,
        slab_size: usize,
        budget: Option<Arc<dyn BudgetAccount>>,
    ) -> Self {
        Self {
            slab_size: slab_size.max(64),
            max_slabs: workers.max(1).saturating_mul(2).saturating_add(2),
            budget,
            free: SyncLock::new(Vec::new()),
        }
    }

    /// Returns the target byte size per slab.
    #[inline]
    #[must_use]
    pub(crate) const fn slab_size(&self) -> usize {
        self.slab_size
    }

    /// Returns the maximum number of idle slabs retained in the pool (`2W + 2`).
    #[inline]
    #[must_use]
    pub(crate) const fn max_slabs(&self) -> usize {
        self.max_slabs
    }

    /// Acquires a cleared reusable `(Vec<u8>, reserved_bytes)` slab. Callers must return it via
    /// [`Self::release_raw`].
    pub(crate) fn acquire_raw(&self) -> Result<(Vec<u8>, usize), IoError> {
        if let Some((mut buf, reserved)) = self.free.with(Vec::pop) {
            buf.clear();
            return Ok((buf, reserved));
        }
        let reserved = match &self.budget {
            Some(acct) => {
                if !acct.try_reserve(self.slab_size) {
                    return Err(IoError::OutOfMemory);
                }
                self.slab_size
            }
            None => 0,
        };
        let mut buf = Vec::new();
        if buf.try_reserve_exact(self.slab_size).is_err() {
            if reserved > 0
                && let Some(acct) = &self.budget
            {
                acct.release(reserved);
            }
            return Err(IoError::OutOfMemory);
        }
        Ok((buf, reserved))
    }

    /// Returns a slab previously obtained from [`Self::acquire_raw`] to the pool.
    pub(crate) fn release_raw(&self, mut buf: Vec<u8>, reserved: usize) {
        buf.clear();
        let cap = buf.capacity();
        let keep = cap >= self.slab_size && cap <= self.slab_size.saturating_mul(2);
        let returned = keep
            && self.free.with(|free| {
                (free.len() < self.max_slabs)
                    .then(|| free.push((buf, reserved)))
                    .is_some()
            });
        if !returned
            && reserved > 0
            && let Some(acct) = &self.budget
        {
            acct.release(reserved);
        }
    }
}

impl Drop for SlabPool {
    fn drop(&mut self) {
        let total_reserved = self.free.with(|free| {
            free.drain(..)
                .fold(0usize, |acc, (_, r)| acc.saturating_add(r))
        });
        if total_reserved > 0
            && let Some(acct) = &self.budget
        {
            acct.release(total_reserved);
        }
    }
}

pub(crate) use crate::model::format::RecordFraming;

/// Snaps a candidate chunk boundary `target` forward to the next record boundary in `buf` using
/// SIMD `memchr`.
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) fn snap_chunk_end(buf: &[u8], target: usize, framing: RecordFraming) -> usize {
    if target >= buf.len() {
        return buf.len();
    }
    match framing {
        RecordFraming::Newline => {
            let from = target.saturating_sub(1);
            memchr::memchr(b'\n', &buf[from..]).map_or(buf.len(), |rel| from + rel + 1)
        }
        RecordFraming::RecordSeparator => {
            memchr::memchr(RECORD_SEPARATOR, &buf[target..]).map_or(buf.len(), |rel| target + rel)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CountingBudget {
        limit: usize,
        used: AtomicUsize,
    }

    impl BudgetAccount for CountingBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            let mut cur = self.used.load(Ordering::Relaxed);
            loop {
                let next = cur.saturating_add(bytes);
                if next > self.limit {
                    return false;
                }
                match self.used.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
        }
        fn release(&self, bytes: usize) {
            self.used.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    #[test]
    fn slab_pool_reuses_slabs_and_releases_exact_budget() {
        let budget = Arc::new(CountingBudget {
            limit: 4 * 1024,
            used: AtomicUsize::new(0),
        });
        {
            let pool = SlabPool::new(1, 1024, Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>));
            assert_eq!(pool.max_slabs(), 4);
            let (mut b1, r1) = pool.acquire_raw().unwrap();
            b1.extend_from_slice(b"hello");
            let (b2, r2) = pool.acquire_raw().unwrap();
            assert_eq!(budget.used.load(Ordering::Acquire), 2048);
            pool.release_raw(b1, r1);
            let (b3, r3) = pool.acquire_raw().unwrap();
            assert!(b3.is_empty());
            assert_eq!(budget.used.load(Ordering::Acquire), 2048);
            pool.release_raw(b2, r2);
            pool.release_raw(b3, r3);
            let a = pool.acquire_raw().unwrap();
            let b = pool.acquire_raw().unwrap();
            let c = pool.acquire_raw().unwrap();
            let d = pool.acquire_raw().unwrap();
            assert_eq!(pool.acquire_raw().unwrap_err(), IoError::OutOfMemory);
            for (buf, res) in [a, b, c, d] {
                pool.release_raw(buf, res);
            }
            let (_buf, res) = pool.acquire_raw().unwrap();
            pool.release_raw(Vec::new(), res);
            let (b4, r4) = pool.acquire_raw().unwrap();
            assert!(b4.capacity() >= 1024);
            pool.release_raw(b4, r4);
        }
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }

    #[test]
    fn snap_chunk_end_handles_ndjson_and_rfc7464() {
        let ndjson = b"{\"a\":1}\n{\"b\":2}\n{\"c\":3}";
        let rfc7464 = b"\x1e{\"x\":1}\n\x1e{\"y\":2}\n";
        assert_eq!(snap_chunk_end(ndjson, 4, RecordFraming::Newline), 8);
        assert_eq!(
            snap_chunk_end(rfc7464, 3, RecordFraming::RecordSeparator),
            9
        );
    }
}
