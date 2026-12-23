//! Host I/O, spill storage, random-number generation, and monotonic clock traits.
//!
//! All host effects are injected explicitly rather than accessed via ambient globals so the core
//! engine stays `no_std + alloc` clean and deterministic under Miri and WebAssembly.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::host::SyncLock;

/// `no_std`-compatible I/O and spill error classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IoError {
    /// Reached end of file or buffer before reading the requested number of bytes.
    UnexpectedEof,
    /// Caller supplied invalid parameters (for example, an overflowing offset or length).
    InvalidInput,
    /// Target file or spill handle does not exist.
    NotFound,
    /// Operating system denied permission for the requested operation.
    PermissionDenied,
    /// Spill write would exceed the configured `max_spill_bytes` budget.
    SpillLimitExceeded,
    /// Memory allocation failed while servicing the I/O operation.
    OutOfMemory,
    /// Unclassified host I/O error.
    Other,
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::UnexpectedEof => "unexpected end of input",
            Self::InvalidInput => "invalid I/O input",
            Self::NotFound => "resource not found",
            Self::PermissionDenied => "permission denied",
            Self::SpillLimitExceeded => "spill byte limit exceeded",
            Self::OutOfMemory => "out of memory",
            Self::Other => "host I/O error",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for IoError {}

#[cfg(feature = "std")]
impl From<std::io::Error> for IoError {
    fn from(err: std::io::Error) -> Self {
        use std::io::ErrorKind;
        match err.kind() {
            ErrorKind::UnexpectedEof => Self::UnexpectedEof,
            ErrorKind::InvalidInput => Self::InvalidInput,
            ErrorKind::NotFound => Self::NotFound,
            ErrorKind::PermissionDenied => Self::PermissionDenied,
            ErrorKind::OutOfMemory => Self::OutOfMemory,
            _ => Self::Other,
        }
    }
}

/// Random-access, concurrent byte reader.
///
/// Implementations must be safe to call concurrently from multiple worker threads without
/// external synchronization.
pub trait ReadAt: Send + Sync {
    /// Total byte length of the readable source.
    fn len(&self) -> u64;

    /// Returns `true` if the readable source has length `0`.
    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads exactly `buf.len()` bytes starting at `offset`, looping over any short reads.
    ///
    /// Returns [`IoError::UnexpectedEof`] if `offset + buf.len() > self.len()`.
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError>;

    /// Returns the entire backing byte slice when resident in memory, enabling zero-copy paths.
    #[inline]
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }
}

#[inline]
fn read_exact_from_slice(src: &[u8], offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
    let Ok(start) = usize::try_from(offset) else {
        return Err(IoError::UnexpectedEof);
    };
    let Some(end) = start.checked_add(buf.len()) else {
        return Err(IoError::UnexpectedEof);
    };
    let Some(slice) = src.get(start..end) else {
        return Err(IoError::UnexpectedEof);
    };
    buf.copy_from_slice(slice);
    Ok(())
}

/// In-memory [`ReadAt`] borrowing an immutable byte slice.
#[derive(Debug, Clone, Copy)]
pub struct SliceReadAt<'a>(
    /// Borrowed backing byte slice.
    pub &'a [u8],
);

impl<'a> SliceReadAt<'a> {
    /// Wraps `bytes` as a zero-copy [`ReadAt`] reader.
    #[inline]
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    /// Returns the underlying borrowed slice.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.0
    }
}

impl ReadAt for SliceReadAt<'_> {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        read_exact_from_slice(self.0, offset, buf)
    }

    #[inline]
    fn as_slice(&self) -> Option<&[u8]> {
        Some(self.0)
    }
}

/// In-memory [`ReadAt`] owning a shared `Arc<[u8]>` buffer.
#[derive(Debug, Clone)]
pub struct OwnedReadAt(
    /// Shared owned byte buffer.
    pub Arc<[u8]>,
);

impl OwnedReadAt {
    /// Wraps an `Arc<[u8]>` as a zero-copy [`ReadAt`] reader.
    #[inline]
    #[must_use]
    pub const fn new(bytes: Arc<[u8]>) -> Self {
        Self(bytes)
    }

    /// Converts an owned `Vec<u8>` into an [`OwnedReadAt`].
    #[inline]
    #[must_use]
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self(Arc::from(bytes))
    }

    /// Returns the underlying byte slice.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl ReadAt for OwnedReadAt {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        read_exact_from_slice(&self.0, offset, buf)
    }

    #[inline]
    fn as_slice(&self) -> Option<&[u8]> {
        Some(&self.0)
    }
}

/// OS file-backed [`ReadAt`] using lock-free positional reads on Unix and Windows and a guarded
/// seek/read fallback on targets without positional file APIs (such as `wasm32-wasip1`).
#[cfg(feature = "std")]
pub struct FileReadAt {
    #[cfg(any(unix, windows))]
    file: std::fs::File,
    #[cfg(not(any(unix, windows)))]
    file: SyncLock<std::fs::File>,
    len: u64,
}

#[cfg(feature = "std")]
impl fmt::Debug for FileReadAt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileReadAt")
            .field("len", &self.len)
            .finish()
    }
}

#[cfg(feature = "std")]
impl FileReadAt {
    /// Opens a file at `path` for read-only positional access and caches its byte length.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, IoError> {
        let file = std::fs::File::open(path)?;
        Self::from_file(file)
    }

    /// Wraps an already-opened [`std::fs::File`] and caches its byte length.
    pub fn from_file(file: std::fs::File) -> Result<Self, IoError> {
        let len = file.metadata()?.len();
        Ok(Self {
            #[cfg(any(unix, windows))]
            file,
            #[cfg(not(any(unix, windows)))]
            file: SyncLock::new(file),
            len,
        })
    }
}

#[cfg(feature = "std")]
impl ReadAt for FileReadAt {
    #[inline]
    fn len(&self) -> u64 {
        self.len
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        let Some(end) = offset.checked_add(buf.len() as u64) else {
            return Err(IoError::UnexpectedEof);
        };
        if end > self.len {
            return Err(IoError::UnexpectedEof);
        }
        if buf.is_empty() {
            return Ok(());
        }

        #[cfg(any(unix, windows))]
        {
            file_read_exact_at_pos(&self.file, offset, buf)
        }

        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Read, Seek, SeekFrom};
            self.file.with(|file| {
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(buf)?;
                Ok(())
            })
        }
    }
}

/// Opaque identifier for a temporary spill allocation created through [`SpillIo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpillHandle(u64);

impl SpillHandle {
    /// Returns the numeric handle identifier.
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Temporary external-memory spill storage with an enforceable byte ceiling.
pub trait SpillIo: Send + Sync {
    /// Allocates a new empty spill object and returns its [`SpillHandle`].
    fn create(&self) -> Result<SpillHandle, IoError>;

    /// Writes `data` at byte `offset` within `handle`, extending the object if necessary.
    ///
    /// Returns [`IoError::SpillLimitExceeded`] without growing the spill object if the write would
    /// push total spilled bytes above the configured ceiling.
    fn write_at(&self, handle: SpillHandle, offset: u64, data: &[u8]) -> Result<(), IoError>;

    /// Reads exactly `buf.len()` bytes from `handle` starting at `offset`.
    fn read_exact_at(
        &self,
        handle: SpillHandle,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), IoError>;

    /// Deletes `handle` and reclaims its accounted spill bytes.
    fn remove(&self, handle: SpillHandle) -> Result<(), IoError>;

    /// Returns the current total number of bytes held across all live spill handles.
    fn spill_bytes(&self) -> u64;
}

/// In-memory `no_std` [`SpillIo`] implementation with strict byte-cap accounting.
///
/// Ideal for WebAssembly, Miri verification, and deterministic unit tests.
pub struct MemSpillIo {
    entries: SyncLock<BTreeMap<u64, Vec<u8>>>,
    next_id: AtomicU64,
    max_spill_bytes: u64,
    used_bytes: AtomicU64,
}

impl fmt::Debug for MemSpillIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemSpillIo")
            .field("max_spill_bytes", &self.max_spill_bytes)
            .field("used_bytes", &self.used_bytes.load(Ordering::Acquire))
            .finish()
    }
}

impl MemSpillIo {
    /// Creates a new in-memory spill store capped at `max_spill_bytes`.
    #[must_use]
    pub fn new(max_spill_bytes: u64) -> Self {
        Self {
            entries: SyncLock::new(BTreeMap::new()),
            next_id: AtomicU64::new(1),
            max_spill_bytes,
            used_bytes: AtomicU64::new(0),
        }
    }

    /// Returns the configured maximum spill budget in bytes.
    #[inline]
    #[must_use]
    pub const fn max_spill_bytes(&self) -> u64 {
        self.max_spill_bytes
    }
}

impl SpillIo for MemSpillIo {
    fn create(&self) -> Result<SpillHandle, IoError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.entries.with(|map| {
            map.insert(id, Vec::new());
        });
        Ok(SpillHandle(id))
    }

    fn write_at(&self, handle: SpillHandle, offset: u64, data: &[u8]) -> Result<(), IoError> {
        let new_end = offset
            .checked_add(data.len() as u64)
            .ok_or(IoError::InvalidInput)?;
        let start = usize::try_from(offset).map_err(|_| IoError::OutOfMemory)?;
        let end = usize::try_from(new_end).map_err(|_| IoError::OutOfMemory)?;

        self.entries.with(|map| {
            let buf = map.get_mut(&handle.0).ok_or(IoError::NotFound)?;
            let old_len = buf.len() as u64;
            let delta = new_end.saturating_sub(old_len);
            if delta > 0 {
                let cur = self.used_bytes.load(Ordering::Relaxed);
                let next = cur.checked_add(delta).ok_or(IoError::SpillLimitExceeded)?;
                if next > self.max_spill_bytes {
                    return Err(IoError::SpillLimitExceeded);
                }
                buf.try_reserve(end - buf.len())
                    .map_err(|_| IoError::OutOfMemory)?;
                buf.resize(end, 0);
                self.used_bytes.store(next, Ordering::Release);
            }
            buf[start..end].copy_from_slice(data);
            Ok(())
        })
    }

    fn read_exact_at(
        &self,
        handle: SpillHandle,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), IoError> {
        self.entries.with(|map| {
            let src = map.get(&handle.0).ok_or(IoError::NotFound)?;
            read_exact_from_slice(src, offset, buf)
        })
    }

    fn remove(&self, handle: SpillHandle) -> Result<(), IoError> {
        self.entries.with(|map| {
            let removed = map.remove(&handle.0).ok_or(IoError::NotFound)?;
            self.used_bytes
                .fetch_sub(removed.len() as u64, Ordering::Release);
            Ok(())
        })
    }

    #[inline]
    fn spill_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }
}

#[cfg(feature = "std")]
struct TempSpillFile {
    path: std::path::PathBuf,
    file: Option<std::fs::File>,
    len: u64,
}

/// Filesystem-backed [`SpillIo`] writing temporary files under an explicit directory.
///
/// Tracks all live spill files with instance-scoped sequence numbers (zero global state), enforces
/// `max_spill_bytes`, and unlinks all remaining spill files when dropped.
#[cfg(feature = "std")]
pub struct TempSpillIo {
    dir: std::path::PathBuf,
    max_spill_bytes: u64,
    seed: u64,
    seq: core::sync::atomic::AtomicUsize,
    used_bytes: AtomicU64,
    files: SyncLock<BTreeMap<u64, TempSpillFile>>,
}

#[cfg(feature = "std")]
impl fmt::Debug for TempSpillIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TempSpillIo")
            .field("dir", &self.dir)
            .field("max_spill_bytes", &self.max_spill_bytes)
            .field("used_bytes", &self.used_bytes.load(Ordering::Acquire))
            .finish()
    }
}

#[cfg(feature = "std")]
impl TempSpillIo {
    /// Creates a new filesystem spill manager rooted in `dir`.
    ///
    /// `seed` disambiguates temporary filenames across instances without using global atomics.
    #[must_use]
    pub fn new(dir: std::path::PathBuf, max_spill_bytes: u64, seed: u64) -> Self {
        Self {
            dir,
            max_spill_bytes,
            seed,
            seq: core::sync::atomic::AtomicUsize::new(0),
            used_bytes: AtomicU64::new(0),
            files: SyncLock::new(BTreeMap::new()),
        }
    }

    /// Returns the configured spill directory.
    #[inline]
    #[must_use]
    pub fn dir(&self) -> &std::path::Path {
        &self.dir
    }

    /// Returns the configured maximum spill budget in bytes.
    #[inline]
    #[must_use]
    pub const fn max_spill_bytes(&self) -> u64 {
        self.max_spill_bytes
    }
}

#[cfg(feature = "std")]
fn file_write_all_at(file: &mut std::fs::File, offset: u64, data: &[u8]) -> Result<(), IoError> {
    if data.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut cur_off = offset;
        let mut rem = data;
        while !rem.is_empty() {
            match file.write_at(rem, cur_off) {
                Ok(0) => return Err(IoError::Other),
                Ok(n) => {
                    cur_off += n as u64;
                    rem = &rem[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::from(e)),
            }
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut cur_off = offset;
        let mut rem = data;
        while !rem.is_empty() {
            match file.seek_write(rem, cur_off) {
                Ok(0) => return Err(IoError::Other),
                Ok(n) => {
                    cur_off += n as u64;
                    rem = &rem[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::from(e)),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom, Write};
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(data)?;
        Ok(())
    }
}

#[cfg(all(feature = "std", any(unix, windows)))]
fn file_read_exact_at_pos(
    file: &std::fs::File,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), IoError> {
    if buf.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;

    let mut cur_off = offset;
    let mut rem = buf;
    while !rem.is_empty() {
        #[cfg(unix)]
        let step = file.read_at(rem, cur_off);
        #[cfg(windows)]
        let step = file.seek_read(rem, cur_off);
        match step {
            Ok(0) => return Err(IoError::UnexpectedEof),
            Ok(n) => {
                cur_off += n as u64;
                rem = &mut rem[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(IoError::from(e)),
        }
    }
    Ok(())
}

#[cfg(feature = "std")]
fn file_read_exact_at(
    file: &mut std::fs::File,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), IoError> {
    #[cfg(any(unix, windows))]
    {
        file_read_exact_at_pos(file, offset, buf)
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        if buf.is_empty() {
            return Ok(());
        }
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)?;
        Ok(())
    }
}

#[cfg(feature = "std")]
impl SpillIo for TempSpillIo {
    fn create(&self) -> Result<SpillHandle, IoError> {
        let id = self.seq.fetch_add(1, Ordering::Relaxed) as u64;
        let filename = alloc::format!("stury-spill-{:016x}-{id}.tmp", self.seed);
        let path = self.dir.join(filename);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        self.files.with(|map| {
            map.insert(
                id,
                TempSpillFile {
                    path,
                    file: Some(file),
                    len: 0,
                },
            );
        });
        Ok(SpillHandle(id))
    }

    fn write_at(&self, handle: SpillHandle, offset: u64, data: &[u8]) -> Result<(), IoError> {
        let new_end = offset
            .checked_add(data.len() as u64)
            .ok_or(IoError::InvalidInput)?;
        self.files.with(|map| {
            let entry = map.get_mut(&handle.0).ok_or(IoError::NotFound)?;
            let delta = new_end.saturating_sub(entry.len);
            if delta > 0 {
                let cur = self.used_bytes.load(Ordering::Relaxed);
                let next = cur.checked_add(delta).ok_or(IoError::SpillLimitExceeded)?;
                if next > self.max_spill_bytes {
                    return Err(IoError::SpillLimitExceeded);
                }
            }
            let file = entry.file.as_mut().ok_or(IoError::Other)?;
            file_write_all_at(file, offset, data)?;
            if delta > 0 {
                entry.len = new_end;
                self.used_bytes.fetch_add(delta, Ordering::Release);
            }
            Ok(())
        })
    }

    fn read_exact_at(
        &self,
        handle: SpillHandle,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), IoError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(IoError::UnexpectedEof)?;
        self.files.with(|map| {
            let entry = map.get_mut(&handle.0).ok_or(IoError::NotFound)?;
            if end > entry.len {
                return Err(IoError::UnexpectedEof);
            }
            let file = entry.file.as_mut().ok_or(IoError::Other)?;
            file_read_exact_at(file, offset, buf)
        })
    }

    fn remove(&self, handle: SpillHandle) -> Result<(), IoError> {
        let mut entry = self
            .files
            .with(|map| map.remove(&handle.0))
            .ok_or(IoError::NotFound)?;
        // Close the OS handle before unlinking (required on Windows).
        entry.file = None;
        match std::fs::remove_file(&entry.path) {
            Ok(()) => {
                self.used_bytes.fetch_sub(entry.len, Ordering::Release);
                Ok(())
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.used_bytes.fetch_sub(entry.len, Ordering::Release);
                Err(IoError::from(err))
            }
            Err(err) => {
                // Re-insert so `used_bytes` and Drop cleanup stay accurate.
                self.files.with(|map| {
                    map.insert(handle.0, entry);
                });
                Err(IoError::from(err))
            }
        }
    }

    #[inline]
    fn spill_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }
}

#[cfg(feature = "std")]
impl Drop for TempSpillIo {
    fn drop(&mut self) {
        self.files.with(|map| {
            let drained: Vec<_> = core::mem::take(map).into_values().collect();
            for entry in drained {
                let path = entry.path;
                drop(entry.file);
                let _ = std::fs::remove_file(path);
            }
        });
    }
}

/// Deterministic or OS-seeded 64-bit random number generator.
pub trait Rng {
    /// Produces the next pseudorandom 64-bit word.
    fn next_u64(&mut self) -> u64;
}

/// Fast `no_std` SplitMix64 pseudorandom number generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new [`SplitMix64`] generator initialized with `seed`.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next 64-bit output.
    #[inline]
    pub const fn next_word(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl Rng for SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.next_word()
    }
}

/// Produces a 64-bit seed from OS-backed `std` hash randomization.
#[cfg(feature = "std")]
#[must_use]
pub fn os_seed() -> u64 {
    use core::hash::{BuildHasher, Hasher};
    use std::collections::hash_map::RandomState;

    let mut h1 = RandomState::new().build_hasher();
    h1.write_u64(0x517c_c1b7_2722_0a95);
    let a = h1.finish();
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u64(a ^ 0x9e37_79b9_7f4a_7c15);
    let b = h2.finish();
    a ^ b.rotate_left(31)
}

/// Monotonic nanosecond clock for profiling, timeouts, and observability.
pub trait Clock: Send + Sync {
    /// Returns monotonic elapsed nanoseconds from an implementation-defined origin.
    fn now_ns(&self) -> u64;
}

/// `no_std` clock that always returns `0`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopClock;

impl Clock for NoopClock {
    #[inline]
    fn now_ns(&self) -> u64 {
        0
    }
}

/// Monotonic clock anchored to [`std::time::Instant::now`] at construction.
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct MonotonicClock {
    origin: std::time::Instant,
}

#[cfg(feature = "std")]
impl MonotonicClock {
    /// Creates a new monotonic clock anchored to the current instant.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

#[cfg(feature = "std")]
impl Default for MonotonicClock {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "std")]
impl Clock for MonotonicClock {
    #[inline]
    fn now_ns(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_and_owned_read_at() {
        let data = b"hello columnar world";
        let slice_reader = SliceReadAt::new(data);
        assert_eq!(slice_reader.len(), data.len() as u64);
        assert!(!slice_reader.is_empty());
        assert_eq!(slice_reader.as_slice(), Some(data.as_slice()));

        let mut buf = [0u8; 8];
        slice_reader.read_exact_at(6, &mut buf).unwrap();
        assert_eq!(&buf, b"columnar");
        assert_eq!(
            slice_reader.read_exact_at(15, &mut buf),
            Err(IoError::UnexpectedEof)
        );
        assert_eq!(
            slice_reader.read_exact_at(data.len() as u64 + 1, &mut []),
            Err(IoError::UnexpectedEof)
        );

        let owned = OwnedReadAt::from_vec(data.to_vec());
        assert_eq!(owned.len(), data.len() as u64);
        assert_eq!(owned.as_slice(), Some(data.as_slice()));
        let mut buf2 = [0u8; 5];
        owned.read_exact_at(15, &mut buf2).unwrap();
        assert_eq!(&buf2, b"world");
    }

    #[test]
    fn mem_spill_io_accounting_and_limit() {
        let spill = MemSpillIo::new(16);
        let h1 = spill.create().unwrap();
        assert_eq!(spill.spill_bytes(), 0);

        spill.write_at(h1, 0, b"12345678").unwrap();
        assert_eq!(spill.spill_bytes(), 8);

        // Overwriting existing range does not increase spill_bytes.
        spill.write_at(h1, 2, b"abcd").unwrap();
        assert_eq!(spill.spill_bytes(), 8);

        let mut out = [0u8; 8];
        spill.read_exact_at(h1, 0, &mut out).unwrap();
        assert_eq!(&out, b"12abcd78");

        // Writing past cap must fail with SpillLimitExceeded and preserve accounting.
        let h2 = spill.create().unwrap();
        spill.write_at(h2, 0, b"01234567").unwrap();
        assert_eq!(spill.spill_bytes(), 16);
        assert_eq!(
            spill.write_at(h2, 8, b"x"),
            Err(IoError::SpillLimitExceeded)
        );
        assert_eq!(spill.spill_bytes(), 16);

        // Removing h1 frees 8 bytes so h2 can grow.
        spill.remove(h1).unwrap();
        assert_eq!(spill.spill_bytes(), 8);
        assert_eq!(spill.read_exact_at(h1, 0, &mut out), Err(IoError::NotFound));
        spill.write_at(h2, 8, b"xy").unwrap();
        assert_eq!(spill.spill_bytes(), 10);
        let mut out2 = [0u8; 10];
        spill.read_exact_at(h2, 0, &mut out2).unwrap();
        assert_eq!(&out2, b"01234567xy");
        assert_eq!(
            spill.read_exact_at(h2, 5, &mut out2),
            Err(IoError::UnexpectedEof)
        );
    }

    #[test]
    fn splitmix64_and_noop_clock() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        let mut c = SplitMix64::new(43);
        let seq_a = [a.next_u64(), a.next_u64(), a.next_u64()];
        let seq_b = [b.next_u64(), b.next_u64(), b.next_u64()];
        let seq_c = [c.next_u64(), c.next_u64(), c.next_u64()];
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
        assert_ne!(seq_a[0], seq_a[1]);
        assert_eq!(NoopClock.now_ns(), 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn os_seed_and_monotonic_clock() {
        let s1 = os_seed();
        let s2 = os_seed();
        // Two independent calls should not both be trivially zero.
        assert!(s1 != 0 || s2 != 0);

        let clock = MonotonicClock::new();
        let t0 = clock.now_ns();
        let t1 = clock.now_ns();
        assert!(t1 >= t0);
    }

    #[cfg(all(feature = "std", not(miri), not(target_family = "wasm")))]
    #[test]
    fn file_read_at_and_temp_spill_io_cleanup() {
        let seed = os_seed();
        let base = std::env::temp_dir().join(alloc::format!("stury-io-test-{seed:016x}"));
        std::fs::create_dir_all(&base).unwrap();

        // Test FileReadAt.
        let file_path = base.join("sample.bin");
        std::fs::write(&file_path, b"0123456789abcdef").unwrap();
        let reader = FileReadAt::open(&file_path).unwrap();
        assert_eq!(reader.len(), 16);
        assert!(reader.as_slice().is_none());
        let mut buf = [0u8; 6];
        reader.read_exact_at(4, &mut buf).unwrap();
        assert_eq!(&buf, b"456789");
        assert_eq!(
            reader.read_exact_at(12, &mut buf),
            Err(IoError::UnexpectedEof)
        );
        drop(reader);

        // Test TempSpillIo cap + Drop cleanup.
        let spill_dir = base.join("spill");
        std::fs::create_dir_all(&spill_dir).unwrap();
        {
            let spill = TempSpillIo::new(spill_dir.clone(), 12, seed);
            let h1 = spill.create().unwrap();
            spill.write_at(h1, 0, b"abcdefgh").unwrap();
            assert_eq!(spill.spill_bytes(), 8);
            assert_eq!(
                spill.write_at(h1, 8, b"12345"),
                Err(IoError::SpillLimitExceeded)
            );
            assert_eq!(spill.spill_bytes(), 8);
            let mut got = [0u8; 8];
            spill.read_exact_at(h1, 0, &mut got).unwrap();
            assert_eq!(&got, b"abcdefgh");

            let h2 = spill.create().unwrap();
            spill.write_at(h2, 0, b"wxyz").unwrap();
            assert_eq!(spill.spill_bytes(), 12);
            spill.remove(h1).unwrap();
            assert_eq!(spill.spill_bytes(), 4);
            // Leave h2 live to test Drop cleanup.
        }
        let leftover: Vec<_> = std::fs::read_dir(&spill_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(
            leftover.is_empty(),
            "TempSpillIo Drop leaked files: {leftover:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
