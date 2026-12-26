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

use crate::host::{IoError, ReadAt, SyncLock};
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

/// Reads up to `dst.len()` bytes from `reader` at `offset` across short reads until filled or EOF.
#[allow(dead_code)]
pub(crate) fn read_all_at(
    reader: &dyn ReadAt,
    mut offset: u64,
    mut dst: &mut [u8],
) -> Result<usize, IoError> {
    let mut total = 0usize;
    while !dst.is_empty() {
        let n = reader.read_at(offset, dst)?;
        if n == 0 {
            break;
        }
        (total, offset, dst) = (total + n, offset.saturating_add(n as u64), &mut dst[n..]);
    }
    Ok(total)
}

/// Snapped span owning every `\n`-delimited line starting in `[chunk_start, chunk_end)`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LineChunkSpan {
    pub(crate) read_base: u64,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) skipped_nl: bool,
}

#[inline]
fn snap_line_start(buf: &[u8], start: u64, want: usize) -> Option<(usize, bool)> {
    if start == 0 {
        Some((0, false))
    } else {
        memchr::memchr(b'\n', &buf[..want.min(buf.len())]).map(|p| (p + 1, p > 0))
    }
}

/// Computes the line-snapped span inside an in-memory `full` slice for `[start, end)`.
#[allow(dead_code)]
pub(crate) fn snap_line_chunk_slice(
    full: &[u8],
    start: u64,
    end: u64,
) -> Result<Option<LineChunkSpan>, IoError> {
    let file_len = full.len() as u64;
    if start >= end || start >= file_len {
        return Ok(None);
    }
    let (end, read_base) = (end.min(file_len), start.saturating_sub(1));
    let (rb, lead, want) = (
        usize::try_from(read_base).map_err(|_| IoError::OutOfMemory)?,
        (start - read_base) as usize,
        usize::try_from(end - start).map_err(|_| IoError::OutOfMemory)?,
    );
    let tail = &full[rb..];
    let Some((start_in, skipped_nl)) = snap_line_start(tail, start, want) else {
        return Ok(None);
    };
    let end_in = if end >= file_len {
        tail.len()
    } else {
        let from = (lead + want).saturating_sub(1);
        memchr::memchr(b'\n', &tail[from..]).map_or(tail.len(), |rel| from + rel + 1)
    };
    Ok((start_in < end_in).then_some(LineChunkSpan {
        read_base,
        start: start_in,
        end: end_in,
        skipped_nl,
    }))
}

/// Loads the line-snapped chunk owning every `\n`-delimited line starting in `[start, end)` from
/// `reader` into `buf` (`<= max_bytes`), returning `Ok(None)` on concurrent truncation (`got == 0`).
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn read_line_snapped_chunk<E>(
    reader: &dyn ReadAt,
    start: u64,
    end: u64,
    overhang: usize,
    max_bytes: usize,
    buf: &mut Vec<u8>,
    mut before_grow: impl FnMut(usize) -> Result<(), E>,
    map_io: impl Fn(IoError) -> E,
) -> Result<Option<LineChunkSpan>, E> {
    let file_len = reader.len();
    if start >= end || start >= file_len {
        return Ok(None);
    }
    let (end, read_base) = (end.min(file_len), start.saturating_sub(1));
    let (lead, want, max_avail) = (
        (start - read_base) as usize,
        usize::try_from(end - start).map_err(|_| map_io(IoError::OutOfMemory))?,
        usize::try_from(file_len - read_base).unwrap_or(usize::MAX),
    );
    let init_len = lead
        .saturating_add(want)
        .saturating_add(usize::from(end < file_len) * overhang)
        .min(max_avail);
    if init_len > max_bytes {
        return Err(map_io(IoError::OutOfMemory));
    }
    let mut ensure_buf = |target: usize, b: &mut Vec<u8>| -> Result<(), E> {
        before_grow(target)?;
        if b.len() < target {
            b.try_reserve(target - b.len())
                .map_err(|_| map_io(IoError::OutOfMemory))?;
            b.resize(target, 0);
        }
        Ok(())
    };
    ensure_buf(init_len, buf)?;
    let mut got = read_all_at(reader, read_base, &mut buf[..init_len]).map_err(&map_io)?;
    if got == 0 {
        return Ok(None);
    }
    let Some((start_in, skipped_nl)) = snap_line_start(&buf[..got], start, want) else {
        return Ok(None);
    };
    let (mut from, mut step, mut eof) = (
        (lead + want).saturating_sub(1),
        overhang.max(4096),
        got < init_len,
    );
    let end_in = if end >= file_len {
        got
    } else {
        loop {
            if from < got
                && let Some(rel) = memchr::memchr(b'\n', &buf[from..got])
            {
                break from + rel + 1;
            }
            if eof || read_base.saturating_add(got as u64) >= file_len {
                break got;
            }
            if got >= max_bytes {
                return Err(map_io(IoError::OutOfMemory));
            }
            let capped = got
                .checked_add(step.min(max_avail.saturating_sub(got)))
                .ok_or_else(|| map_io(IoError::OutOfMemory))?
                .min(max_bytes);
            step = step.saturating_mul(2).min(1024 * 1024);
            ensure_buf(capped, buf)?;
            let n = read_all_at(reader, read_base + got as u64, &mut buf[got..capped])
                .map_err(&map_io)?;
            if n == 0 {
                break got;
            }
            (from, got, eof) = (got, got + n, n < capped - got);
        }
    };
    Ok((start_in < end_in).then_some(LineChunkSpan {
        read_base,
        start: start_in,
        end: end_in,
        skipped_nl,
    }))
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
