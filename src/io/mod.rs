//! Layer-4 `no_std + alloc` streaming I/O primitives: pull [`ByteSource`], reusable [`SlabPool`],
//! unified [`RecordFramer`], and block decompression ([`compress`]).
//!
//! Contains zero `std::io` imports and zero global mutable state. All random-access I/O is
//! injected via [`crate::host::ReadAt`] and optional memory budgets via
//! [`crate::model::columnar::BudgetAccount`].

pub mod compress;

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::host::{IoError, ReadAt, SyncLock};
use crate::model::columnar::BudgetAccount;

/// Default slab buffer size for [`SlabPool`] and [`ReadAtByteSource`] (`1 MiB`).
pub const DEFAULT_SLAB_SIZE: usize = 1 << 20;

/// Default maximum single-record length buffered by [`RecordFramer`] (`64 MiB`).
pub const DEFAULT_MAX_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// RFC 7464 JSON Text Sequences record separator byte (`0x1E`).
pub const RECORD_SEPARATOR: u8 = 0x1E;

/// `no_std` pull-based buffered byte stream.
///
/// Mirrors `BufRead`'s zero-copy fill/consume contract without depending on `std::io`.
pub trait ByteSource {
    /// Returns the currently buffered unread bytes, refilling from the underlying source when
    /// empty. An empty slice indicates clean EOF.
    fn fill_buf(&mut self) -> Result<&[u8], IoError>;

    /// Advances the stream cursor by `amt` bytes (`amt <= last fill_buf().len()`).
    fn consume(&mut self, amt: usize);

    /// Copies up to `dst.len()` bytes into `dst`, returning the number of bytes read (`0` at EOF).
    fn read_into(&mut self, dst: &mut [u8]) -> Result<usize, IoError> {
        if dst.is_empty() {
            return Ok(0);
        }
        let avail = self.fill_buf()?;
        if avail.is_empty() {
            return Ok(0);
        }
        let n = avail.len().min(dst.len());
        dst[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

/// Zero-copy [`ByteSource`] backed by an in-memory byte slice.
#[derive(Debug, Clone)]
pub struct SliceByteSource<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> SliceByteSource<'a> {
    /// Creates a new [`SliceByteSource`] positioned at byte `0` of `src`.
    #[inline]
    #[must_use]
    pub const fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    /// Returns the number of unread bytes remaining.
    #[inline]
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.src.len() - self.pos
    }
}

impl ByteSource for SliceByteSource<'_> {
    #[inline]
    fn fill_buf(&mut self) -> Result<&[u8], IoError> {
        Ok(&self.src[self.pos..])
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        self.pos = self.pos.saturating_add(amt).min(self.src.len());
    }
}

/// Sequential buffered [`ByteSource`] streaming over any [`ReadAt`] reader using a single
/// reusable buffer.
pub struct ReadAtByteSource {
    reader: Arc<dyn ReadAt>,
    file_len: u64,
    file_pos: u64,
    buf: Vec<u8>,
    buf_pos: usize,
    buf_end: usize,
    slab_size: usize,
}

impl core::fmt::Debug for ReadAtByteSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ReadAtByteSource")
            .field("file_len", &self.file_len)
            .field("file_pos", &self.file_pos)
            .field("slab_size", &self.slab_size)
            .finish()
    }
}

impl ReadAtByteSource {
    /// Creates a buffered sequential [`ByteSource`] over `reader` starting at byte `0` with
    /// [`DEFAULT_SLAB_SIZE`] (`1 MiB`) chunks.
    #[inline]
    #[must_use]
    pub fn new(reader: Arc<dyn ReadAt>) -> Self {
        Self::with_slab_size(reader, 0, DEFAULT_SLAB_SIZE)
    }

    /// Creates a buffered sequential [`ByteSource`] over `reader` starting at `start_offset` with
    /// `slab_size` read chunks (clamped to `>= 64`).
    #[inline]
    #[must_use]
    pub fn with_slab_size(reader: Arc<dyn ReadAt>, start_offset: u64, slab_size: usize) -> Self {
        let file_len = reader.len();
        Self {
            reader,
            file_len,
            file_pos: start_offset.min(file_len),
            buf: Vec::new(),
            buf_pos: 0,
            buf_end: 0,
            slab_size: slab_size.max(64),
        }
    }

    /// Returns the current logical byte offset in the underlying [`ReadAt`] reader.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.file_pos - (self.buf_end - self.buf_pos) as u64
    }
}

impl ByteSource for ReadAtByteSource {
    fn fill_buf(&mut self) -> Result<&[u8], IoError> {
        if self.buf_pos < self.buf_end {
            return Ok(&self.buf[self.buf_pos..self.buf_end]);
        }
        if let Some(full) = self.reader.as_slice() {
            let pos = usize::try_from(self.file_pos).map_err(|_| IoError::InvalidInput)?;
            return Ok(&full[pos.min(full.len())..]);
        }
        if self.file_pos >= self.file_len {
            return Ok(&[]);
        }
        let rem = self.file_len - self.file_pos;
        let to_read = rem.min(self.slab_size as u64) as usize;
        if self.buf.len() < to_read {
            self.buf
                .try_reserve(to_read - self.buf.len())
                .map_err(|_| IoError::OutOfMemory)?;
            self.buf.resize(to_read, 0);
        }
        self.reader
            .read_exact_at(self.file_pos, &mut self.buf[..to_read])?;
        self.file_pos += to_read as u64;
        self.buf_pos = 0;
        self.buf_end = to_read;
        Ok(&self.buf[..self.buf_end])
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        if self.reader.as_slice().is_some() {
            self.file_pos = self.file_pos.saturating_add(amt as u64).min(self.file_len);
        } else {
            self.buf_pos = self.buf_pos.saturating_add(amt).min(self.buf_end);
        }
    }
}

/// Reusable fixed-size byte slab pool (`2W + 2` slabs by default) with optional [`BudgetAccount`]
/// tracking (`Send + Sync`).
pub struct SlabPool {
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

impl SlabPool {
    /// Creates a [`SlabPool`] retaining up to `2 * workers.max(1) + 2` reusable slabs of
    /// `slab_size` bytes (defaults to `1 MiB` via [`DEFAULT_SLAB_SIZE`]).
    #[inline]
    #[must_use]
    pub fn new(workers: usize, slab_size: usize, budget: Option<Arc<dyn BudgetAccount>>) -> Self {
        let max_slabs = workers.max(1).saturating_mul(2).saturating_add(2);
        Self {
            slab_size: slab_size.max(64),
            max_slabs,
            budget,
            free: SyncLock::new(Vec::new()),
        }
    }

    /// Returns the target byte size per slab.
    #[inline]
    #[must_use]
    pub const fn slab_size(&self) -> usize {
        self.slab_size
    }

    /// Returns the maximum number of idle slabs retained in the pool (`2W + 2`).
    #[inline]
    #[must_use]
    pub const fn max_slabs(&self) -> usize {
        self.max_slabs
    }

    /// Acquires a cleared reusable [`PooledSlab`] from the pool, allocating a new slab if empty.
    pub fn acquire(&self) -> Result<PooledSlab<'_>, IoError> {
        let (buf, reserved) = self.acquire_raw()?;
        Ok(PooledSlab {
            pool: self,
            buf,
            reserved,
        })
    }

    /// Acquires a cleared reusable `(Vec<u8>, reserved_bytes)` slab for callers whose state cannot
    /// borrow `&SlabPool`. Callers MUST return it via [`Self::release_raw`] to recycle and release
    /// budget accounting.
    pub fn acquire_raw(&self) -> Result<(Vec<u8>, usize), IoError> {
        if let Some((mut buf, reserved)) = self.free.with(Vec::pop) {
            buf.clear();
            return Ok((buf, reserved));
        }
        let reserved = if let Some(acct) = &self.budget {
            if !acct.try_reserve(self.slab_size) {
                return Err(IoError::OutOfMemory);
            }
            self.slab_size
        } else {
            0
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
    #[inline]
    pub fn release_raw(&self, buf: Vec<u8>, reserved: usize) {
        self.return_slab(buf, reserved);
    }

    fn return_slab(&self, mut buf: Vec<u8>, reserved: usize) {
        buf.clear();
        // Discard slabs outside `[slab_size, 2 * slab_size]` so undersized buffers never cause
        // reallocations on reuse and one giant line never permanently pins oversized buffers.
        let keep =
            buf.capacity() >= self.slab_size && buf.capacity() <= self.slab_size.saturating_mul(2);
        let returned = if keep {
            self.free.with(|free| {
                if free.len() < self.max_slabs {
                    free.push((buf, reserved));
                    true
                } else {
                    false
                }
            })
        } else {
            false
        };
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
        let mut total_reserved = 0usize;
        self.free.with(|free| {
            for (_, r) in free.drain(..) {
                total_reserved = total_reserved.saturating_add(r);
            }
        });
        if total_reserved > 0
            && let Some(acct) = &self.budget
        {
            acct.release(total_reserved);
        }
    }
}

/// RAII handle to a byte slab checked out from a [`SlabPool`]; returns to the pool on drop.
#[derive(Debug)]
pub struct PooledSlab<'a> {
    pool: &'a SlabPool,
    buf: Vec<u8>,
    reserved: usize,
}

impl PooledSlab<'_> {
    /// Returns a shared reference to the underlying byte vector.
    #[inline]
    #[must_use]
    pub fn as_vec(&self) -> &Vec<u8> {
        &self.buf
    }

    /// Returns a mutable reference to the underlying byte vector.
    #[inline]
    pub fn as_vec_mut(&mut self) -> &mut Vec<u8> {
        &mut self.buf
    }

    /// Returns the initialized bytes currently held in this slab.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_slice()
    }
}

impl core::ops::Deref for PooledSlab<'_> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_slice()
    }
}

impl Drop for PooledSlab<'_> {
    fn drop(&mut self) {
        let buf = core::mem::take(&mut self.buf);
        let reserved = self.reserved;
        self.reserved = 0;
        self.pool.return_slab(buf, reserved);
    }
}

/// Delimiter framing mode for [`RecordFramer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecordFraming {
    /// Newline-delimited records (`\n`, NDJSON / JSON Lines).
    Newline,
    /// RFC 7464 JSON Text Sequences prefixed by ASCII Record Separator (`0x1E`).
    RecordSeparator,
}

impl RecordFraming {
    /// Returns the delimiter byte for this framing mode.
    #[inline]
    #[must_use]
    pub const fn delim(self) -> u8 {
        match self {
            Self::Newline => b'\n',
            Self::RecordSeparator => RECORD_SEPARATOR,
        }
    }
}

/// Snaps a candidate chunk boundary `target` forward to the next record boundary in `buf` using
/// SIMD `memchr`.
///
/// - For [`RecordFraming::Newline`]: snaps to the byte immediately after the first `\n` at or
///   after `target.saturating_sub(1)`, or `buf.len()` if none exists.
/// - For [`RecordFraming::RecordSeparator`]: snaps to the byte of the first `0x1E` at or after
///   `target`, or `buf.len()` if none exists.
#[inline]
#[must_use]
pub fn snap_chunk_end(buf: &[u8], target: usize, framing: RecordFraming) -> usize {
    if target >= buf.len() {
        return buf.len();
    }
    match framing {
        RecordFraming::Newline => {
            let from = target.saturating_sub(1);
            match memchr::memchr(b'\n', &buf[from..]) {
                Some(rel) => from + rel + 1,
                None => buf.len(),
            }
        }
        RecordFraming::RecordSeparator => match memchr::memchr(RECORD_SEPARATOR, &buf[target..]) {
            Some(rel) => target + rel,
            None => buf.len(),
        },
    }
}

/// Extracts the next record slice from `buf[*pos..]` without copying, advancing `*pos`.
///
/// - For [`RecordFraming::Newline`]: returns the bytes up to (excluding) the next `\n` (or EOF).
/// - For [`RecordFraming::RecordSeparator`]: skips any leading `0x1E` and returns the bytes up to
///   (excluding) the next `0x1E` (or EOF).
#[inline]
pub fn next_slice_record<'a>(
    buf: &'a [u8],
    pos: &mut usize,
    framing: RecordFraming,
) -> Option<&'a [u8]> {
    if *pos >= buf.len() {
        return None;
    }
    match framing {
        RecordFraming::Newline => {
            let start = *pos;
            match memchr::memchr(b'\n', &buf[start..]) {
                Some(rel) => {
                    *pos = start + rel + 1;
                    Some(&buf[start..start + rel])
                }
                None => {
                    *pos = buf.len();
                    Some(&buf[start..])
                }
            }
        }
        RecordFraming::RecordSeparator => {
            let mut start = *pos;
            if buf[start] == RECORD_SEPARATOR {
                start += 1;
            }
            if start >= buf.len() {
                *pos = buf.len();
                return Some(&buf[buf.len()..]);
            }
            match memchr::memchr(RECORD_SEPARATOR, &buf[start..]) {
                Some(rel) => {
                    *pos = start + rel;
                    Some(&buf[start..start + rel])
                }
                None => {
                    *pos = buf.len();
                    Some(&buf[start..])
                }
            }
        }
    }
}

/// Streaming pull record framer for `\n`-delimited (NDJSON) and `0x1E`-delimited (RFC 7464)
/// inputs over any [`ByteSource`].
#[derive(Debug)]
pub struct RecordFramer {
    framing: RecordFraming,
    max_record_bytes: usize,
    scratch: Vec<u8>,
}

impl RecordFramer {
    /// Creates a new [`RecordFramer`] with [`DEFAULT_MAX_RECORD_BYTES`] (`64 MiB`).
    #[inline]
    #[must_use]
    pub const fn new(framing: RecordFraming) -> Self {
        Self {
            framing,
            max_record_bytes: DEFAULT_MAX_RECORD_BYTES,
            scratch: Vec::new(),
        }
    }

    /// Overrides the maximum buffered record length in bytes (guards against delimiter-free OOM).
    #[inline]
    #[must_use]
    pub const fn with_max_record_bytes(mut self, max_record_bytes: usize) -> Self {
        self.max_record_bytes = max_record_bytes;
        self
    }

    /// Reads the next framed record from `src` into an internal reusable buffer, returning `Ok(None)`
    /// at clean EOF or `Err(IoError::OutOfMemory)` if a record exceeds `max_record_bytes`.
    pub fn next_record(&mut self, src: &mut dyn ByteSource) -> Result<Option<&[u8]>, IoError> {
        self.scratch.clear();
        let delim = self.framing.delim();

        if self.framing == RecordFraming::RecordSeparator {
            let avail = src.fill_buf()?;
            if avail.is_empty() {
                return Ok(None);
            }
            if avail[0] == RECORD_SEPARATOR {
                src.consume(1);
            }
        }

        let mut saw_any = false;
        loop {
            let avail = src.fill_buf()?;
            if avail.is_empty() {
                if !saw_any && self.framing == RecordFraming::Newline {
                    return Ok(None);
                }
                return Ok(Some(self.scratch.as_slice()));
            }
            saw_any = true;
            if let Some(rel) = memchr::memchr(delim, avail) {
                let next_len = self.scratch.len().saturating_add(rel);
                if next_len > self.max_record_bytes {
                    return Err(IoError::OutOfMemory);
                }
                self.scratch
                    .try_reserve(rel)
                    .map_err(|_| IoError::OutOfMemory)?;
                self.scratch.extend_from_slice(&avail[..rel]);
                let advance = if self.framing == RecordFraming::Newline {
                    rel + 1
                } else {
                    rel
                };
                src.consume(advance);
                return Ok(Some(self.scratch.as_slice()));
            }
            let take = avail.len();
            let next_len = self.scratch.len().saturating_add(take);
            if next_len > self.max_record_bytes {
                return Err(IoError::OutOfMemory);
            }
            self.scratch
                .try_reserve(take)
                .map_err(|_| IoError::OutOfMemory)?;
            self.scratch.extend_from_slice(avail);
            src.consume(take);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::OwnedReadAt;
    use alloc::vec;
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
            let mut s1 = pool.acquire().unwrap();
            s1.as_vec_mut().extend_from_slice(b"hello");
            let s2 = pool.acquire().unwrap();
            assert_eq!(budget.used.load(Ordering::Acquire), 2048);
            drop(s1);
            // Reusing slab should not reserve more budget.
            let s3 = pool.acquire().unwrap();
            assert!(s3.is_empty());
            assert_eq!(budget.used.load(Ordering::Acquire), 2048);
            drop(s2);
            drop(s3);
            // Exhaust budget cleanly.
            let a = pool.acquire().unwrap();
            let b = pool.acquire().unwrap();
            let c = pool.acquire().unwrap();
            let d = pool.acquire().unwrap();
            assert_eq!(pool.acquire().unwrap_err(), IoError::OutOfMemory);
            drop((a, b, c, d));
            // Returning an undersized slab must discard it and release its reservation instead of
            // poisoning the pool with a < slab_size buffer.
            let (_buf, res) = pool.acquire_raw().unwrap();
            pool.release_raw(Vec::new(), res);
            let s4 = pool.acquire().unwrap();
            assert!(s4.as_vec().capacity() >= 1024);
            drop(s4);
        }
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }

    #[test]
    fn record_framer_ndjson_and_rfc7464_across_small_slabs() {
        let ndjson = b"{\"a\":1}\n{\"b\":2}\n{\"c\":3}";
        let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(ndjson.to_vec()));
        let mut src = ReadAtByteSource::with_slab_size(reader, 0, 64);
        let mut framer = RecordFramer::new(RecordFraming::Newline);
        let mut recs = Vec::new();
        while let Some(r) = framer.next_record(&mut src).unwrap() {
            recs.push(r.to_vec());
        }
        assert_eq!(
            recs,
            vec![
                b"{\"a\":1}".to_vec(),
                b"{\"b\":2}".to_vec(),
                b"{\"c\":3}".to_vec()
            ]
        );

        let rfc7464 = b"\x1e{\"x\":1}\n\x1e{\"y\":2}\n";
        let mut slice_src = SliceByteSource::new(rfc7464);
        let mut rs_framer = RecordFramer::new(RecordFraming::RecordSeparator);
        let mut rs_recs = Vec::new();
        while let Some(r) = rs_framer.next_record(&mut slice_src).unwrap() {
            rs_recs.push(r.to_vec());
        }
        assert_eq!(
            rs_recs,
            vec![b"{\"x\":1}\n".to_vec(), b"{\"y\":2}\n".to_vec()]
        );

        // Enforce max_record_bytes against delimiter-free inputs.
        let mut big = SliceByteSource::new(b"0123456789abcdef");
        let mut capped = RecordFramer::new(RecordFraming::Newline).with_max_record_bytes(8);
        assert_eq!(
            capped.next_record(&mut big).unwrap_err(),
            IoError::OutOfMemory
        );

        // Slice snap + iteration helpers.
        assert_eq!(snap_chunk_end(ndjson, 4, RecordFraming::Newline), 8);
        assert_eq!(
            snap_chunk_end(rfc7464, 3, RecordFraming::RecordSeparator),
            9
        );
        let mut pos = 0;
        let mut fast = Vec::new();
        while let Some(r) = next_slice_record(ndjson, &mut pos, RecordFraming::Newline) {
            fast.push(r);
        }
        assert_eq!(fast.len(), 3);
    }
}
