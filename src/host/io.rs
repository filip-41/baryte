//! Host I/O, spill storage, random-number generation, and monotonic clock traits.
//!
//! All host effects are injected explicitly rather than accessed via ambient globals so the core
//! engine stays `no_std + alloc` clean and deterministic under Miri and WebAssembly.

use alloc::boxed::Box;
use alloc::string::String;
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
    /// Target file or resource already exists.
    AlreadyExists,
    /// Non-blocking operation or exclusive lock acquisition would block.
    WouldBlock,
    /// Underlying storage device or filesystem has no space left.
    StorageFull,
    /// Operating system denied permission for the requested operation.
    PermissionDenied,
    /// Spill write would exceed the configured `max_spill_bytes` budget.
    SpillLimitExceeded,
    /// Memory allocation failed while servicing the I/O operation.
    OutOfMemory,
    /// Downstream consumer closed the pipe or stream before writing completed.
    BrokenPipe,
    /// Input stream or frame data was structurally corrupt or invalid.
    Corrupt,
    /// Storage handle was detached (for example, simulated power loss during DST).
    Detached,
    /// Requested I/O operation is unsupported by this stream or backend.
    Unsupported,
    /// Unclassified host I/O error.
    Other,
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::UnexpectedEof => "unexpected end of input",
            Self::InvalidInput => "invalid I/O input",
            Self::NotFound => "resource not found",
            Self::AlreadyExists => "resource already exists",
            Self::WouldBlock => "operation would block",
            Self::StorageFull => "storage full",
            Self::PermissionDenied => "permission denied",
            Self::SpillLimitExceeded => "spill byte limit exceeded",
            Self::OutOfMemory => "out of memory",
            Self::BrokenPipe => "broken pipe",
            Self::Corrupt => "corrupt stream data",
            Self::Detached => "storage handle detached",
            Self::Unsupported => "unsupported I/O operation",
            Self::Other => "host I/O error",
        })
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
            ErrorKind::AlreadyExists => Self::AlreadyExists,
            ErrorKind::WouldBlock => Self::WouldBlock,
            ErrorKind::StorageFull => Self::StorageFull,
            ErrorKind::PermissionDenied => Self::PermissionDenied,
            ErrorKind::OutOfMemory => Self::OutOfMemory,
            ErrorKind::BrokenPipe => Self::BrokenPipe,
            ErrorKind::InvalidData => Self::Corrupt,
            ErrorKind::Unsupported => Self::Unsupported,
            _ => Self::Other,
        }
    }
}

/// Sequential byte-stream reader (`no_std + alloc` compatible).
pub trait ByteRead: Send {
    /// Reads `1..=buf.len()` bytes into `buf`, returning `Ok(0)` only on clean EOF.
    ///
    /// Implementations retry `EINTR` internally.
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError>;
}

/// Sequential byte-stream writer (`no_std + alloc` compatible).
pub trait ByteWrite: Send {
    /// Writes up to `buf.len()` bytes and returns the number of bytes written.
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError>;

    /// Writes every byte in `buf`, looping over short writes.
    fn write_all(&mut self, mut buf: &[u8]) -> Result<(), IoError> {
        while !buf.is_empty() {
            let n = self.write(buf)?;
            if n == 0 {
                return Err(IoError::Other);
            }
            buf = &buf[n..];
        }
        Ok(())
    }

    /// Flushes any buffered output bytes.
    fn flush(&mut self) -> Result<(), IoError>;
}

impl ByteRead for &[u8] {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        let n = buf.len().min(self.len());
        buf[..n].copy_from_slice(&self[..n]);
        *self = &self[n..];
        Ok(n)
    }
}

impl<R: ByteRead + ?Sized> ByteRead for &mut R {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        (**self).read(buf)
    }
}

impl ByteRead for Box<dyn ByteRead> {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        (**self).read(buf)
    }
}

impl ByteWrite for Vec<u8> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        self.try_reserve(buf.len())
            .map_err(|_| IoError::OutOfMemory)?;
        self.extend_from_slice(buf);
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> Result<(), IoError> {
        Ok(())
    }
}

impl<W: ByteWrite + ?Sized> ByteWrite for &mut W {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        (**self).write(buf)
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> Result<(), IoError> {
        (**self).write_all(buf)
    }

    #[inline]
    fn flush(&mut self) -> Result<(), IoError> {
        (**self).flush()
    }
}

impl ByteWrite for Box<dyn ByteWrite> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        (**self).write(buf)
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> Result<(), IoError> {
        (**self).write_all(buf)
    }

    #[inline]
    fn flush(&mut self) -> Result<(), IoError> {
        (**self).flush()
    }
}

/// Sequential [`ByteRead`] cursor over any random-access [`ReadAt`] reader.
#[derive(Debug, Clone)]
pub struct ReadAtByteRead<R> {
    reader: R,
    pos: u64,
}

impl<R: ReadAt> ReadAtByteRead<R> {
    /// Creates a sequential reader positioned at byte offset `0`.
    #[inline]
    #[must_use]
    pub const fn new(reader: R) -> Self {
        Self { reader, pos: 0 }
    }

    /// Returns the current byte offset within the underlying [`ReadAt`] reader.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.pos
    }

    /// Consumes this cursor and returns the underlying [`ReadAt`] reader.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

impl<R: ReadAt> ByteRead for ReadAtByteRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        let len = self.reader.len();
        if self.pos >= len || buf.is_empty() {
            return Ok(0);
        }
        let rem = len - self.pos;
        let to_read = (buf.len() as u64).min(rem) as usize;
        self.reader.read_exact_at(self.pos, &mut buf[..to_read])?;
        self.pos += to_read as u64;
        Ok(to_read)
    }
}

/// Sequential [`ByteWrite`] cursor over any random-access [`WriteAt`] writer (such as
/// [`StoreFile`]).
#[derive(Debug, Clone)]
pub struct WriteAtByteWrite<W> {
    writer: W,
    pos: u64,
}

impl<W: WriteAt> WriteAtByteWrite<W> {
    /// Creates a sequential writer positioned at byte offset `0`.
    #[inline]
    #[must_use]
    pub const fn new(writer: W) -> Self {
        Self { writer, pos: 0 }
    }

    /// Returns the current byte offset within the underlying [`WriteAt`] writer.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.pos
    }

    /// Returns a shared reference to the underlying [`WriteAt`] writer.
    #[inline]
    #[must_use]
    pub const fn get_ref(&self) -> &W {
        &self.writer
    }

    /// Returns a mutable reference to the underlying [`WriteAt`] writer.
    #[inline]
    #[must_use]
    pub const fn get_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    /// Consumes this cursor and returns the underlying [`WriteAt`] writer.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> W {
        self.writer
    }
}

impl<W: WriteAt> ByteWrite for WriteAtByteWrite<W> {
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = self.writer.write_at(self.pos, buf)?;
        self.pos = self
            .pos
            .checked_add(n as u64)
            .ok_or(IoError::InvalidInput)?;
        Ok(n)
    }

    fn write_all(&mut self, buf: &[u8]) -> Result<(), IoError> {
        if buf.is_empty() {
            return Ok(());
        }
        let next = self
            .pos
            .checked_add(buf.len() as u64)
            .ok_or(IoError::InvalidInput)?;
        self.writer.write_all_at(self.pos, buf)?;
        self.pos = next;
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> Result<(), IoError> {
        Ok(())
    }
}

impl<R: ReadAt + ?Sized> ReadAt for Arc<R> {
    #[inline]
    fn len(&self) -> u64 {
        (**self).len()
    }

    #[inline]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        (**self).read_at(offset, buf)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        (**self).read_exact_at(offset, buf)
    }

    #[inline]
    fn as_slice(&self) -> Option<&[u8]> {
        (**self).as_slice()
    }
}

/// Adapter bridging any [`std::io::Read`] into [`ByteRead`] with automatic `EINTR` retry.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct StdRead<R>(pub R);

#[cfg(feature = "std")]
impl<R> StdRead<R> {
    /// Wraps `inner` as a [`ByteRead`].
    #[inline]
    #[must_use]
    pub const fn new(inner: R) -> Self {
        Self(inner)
    }

    /// Returns a shared reference to the wrapped reader.
    #[inline]
    #[must_use]
    pub const fn get_ref(&self) -> &R {
        &self.0
    }

    /// Returns a mutable reference to the wrapped reader.
    #[inline]
    #[must_use]
    pub const fn get_mut(&mut self) -> &mut R {
        &mut self.0
    }

    /// Consumes this adapter and returns the wrapped reader.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> R {
        self.0
    }
}

#[cfg(feature = "std")]
impl<R: std::io::Read + Send> ByteRead for StdRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        loop {
            match self.0.read(buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::from(e)),
            }
        }
    }
}

/// Adapter bridging any [`std::io::Write`] into [`ByteWrite`] with `EINTR` retry and
/// [`IoError::BrokenPipe`] classification.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct StdWrite<W>(pub W);

#[cfg(feature = "std")]
impl<W> StdWrite<W> {
    /// Wraps `inner` as a [`ByteWrite`].
    #[inline]
    #[must_use]
    pub const fn new(inner: W) -> Self {
        Self(inner)
    }

    /// Returns a shared reference to the wrapped writer.
    #[inline]
    #[must_use]
    pub const fn get_ref(&self) -> &W {
        &self.0
    }

    /// Returns a mutable reference to the wrapped writer.
    #[inline]
    #[must_use]
    pub const fn get_mut(&mut self) -> &mut W {
        &mut self.0
    }

    /// Consumes this adapter and returns the wrapped writer.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> W {
        self.0
    }
}

#[cfg(feature = "std")]
impl<W: std::io::Write + Send> ByteWrite for StdWrite<W> {
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        loop {
            match self.0.write(buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::from(e)),
            }
        }
    }

    fn flush(&mut self) -> Result<(), IoError> {
        loop {
            match self.0.flush() {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::from(e)),
            }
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

    /// Reads up to `buf.len()` bytes starting at `offset`, returning `Ok(0)` at or past EOF.
    #[inline]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        let total = self.len();
        if offset >= total || buf.is_empty() {
            return Ok(0);
        }
        let avail = (total - offset).min(buf.len() as u64) as usize;
        self.read_exact_at(offset, &mut buf[..avail])?;
        Ok(avail)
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
    let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
    let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
    buf.copy_from_slice(src.get(start..end).ok_or(IoError::UnexpectedEof)?);
    Ok(())
}

macro_rules! impl_slice_read_at {
    ($ty:ty) => {
        impl ReadAt for $ty {
            #[inline]
            fn len(&self) -> u64 {
                self.as_bytes().len() as u64
            }
            #[inline]
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                read_exact_from_slice(self.as_bytes(), offset, buf)
            }
            #[inline]
            fn as_slice(&self) -> Option<&[u8]> {
                Some(self.as_bytes())
            }
        }
    };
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

impl_slice_read_at!(SliceReadAt<'_>);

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

impl_slice_read_at!(OwnedReadAt);

#[cfg(all(feature = "std", any(unix, windows)))]
macro_rules! file_pos_loop {
    ($file:expr, $offset:expr, $buf:expr, $unix_op:ident, $win_op:ident, $zero_err:expr, $split:ident) => {{
        #[cfg(unix)]
        use std::os::unix::fs::FileExt;
        #[cfg(windows)]
        use std::os::windows::fs::FileExt;
        let (mut cur, mut rem) = ($offset, $buf);
        while !rem.is_empty() {
            #[cfg(unix)]
            let step = $file.$unix_op(rem, cur);
            #[cfg(windows)]
            let step = $file.$win_op(rem, cur);
            match step {
                Ok(0) => return Err($zero_err),
                Ok(n) => {
                    cur += n as u64;
                    rem = rem.$split(n).1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::from(e)),
            }
        }
        Ok(())
    }};
}

#[cfg(feature = "std")]
struct PosFile(
    #[cfg(any(unix, windows))] std::fs::File,
    #[cfg(not(any(unix, windows)))] SyncLock<std::fs::File>,
);

#[cfg(feature = "std")]
impl PosFile {
    fn new(file: std::fs::File) -> Self {
        #[cfg(any(unix, windows))]
        return Self(file);
        #[cfg(not(any(unix, windows)))]
        return Self(SyncLock::new(file));
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        #[cfg(any(unix, windows))]
        {
            file_pos_loop!(
                self.0,
                offset,
                buf,
                read_at,
                seek_read,
                IoError::UnexpectedEof,
                split_at_mut
            )
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Read, Seek, SeekFrom};
            self.0.with(|f| {
                f.seek(SeekFrom::Start(offset))?;
                f.read_exact(buf)?;
                Ok(())
            })
        }
    }

    fn write_all_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
        #[cfg(any(unix, windows))]
        {
            file_pos_loop!(
                self.0,
                offset,
                data,
                write_at,
                seek_write,
                IoError::Other,
                split_at
            )
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Seek, SeekFrom, Write};
            self.0.with(|f| {
                f.seek(SeekFrom::Start(offset))?;
                f.write_all(data)?;
                Ok(())
            })
        }
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        if buf.is_empty() {
            return Ok(0);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            loop {
                match self.0.read_at(buf, offset) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(IoError::from(e)),
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            loop {
                match self.0.seek_read(buf, offset) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(IoError::from(e)),
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Read, Seek, SeekFrom};
            self.0.with(|f| {
                f.seek(SeekFrom::Start(offset))?;
                loop {
                    match f.read(buf) {
                        Ok(n) => return Ok(n),
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(IoError::from(e)),
                    }
                }
            })
        }
    }

    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        if buf.is_empty() {
            return Ok(0);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            loop {
                match self.0.write_at(buf, offset) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(IoError::from(e)),
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            loop {
                match self.0.seek_write(buf, offset) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(IoError::from(e)),
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Seek, SeekFrom, Write};
            self.0.with(|f| {
                f.seek(SeekFrom::Start(offset))?;
                loop {
                    match f.write(buf) {
                        Ok(n) => return Ok(n),
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(IoError::from(e)),
                    }
                }
            })
        }
    }

    fn len(&self) -> Result<u64, IoError> {
        #[cfg(any(unix, windows))]
        return self.0.metadata().map(|m| m.len()).map_err(IoError::from);
        #[cfg(not(any(unix, windows)))]
        return self
            .0
            .with(|f| f.metadata().map(|m| m.len()).map_err(IoError::from));
    }

    fn sync_data(&self) -> Result<(), IoError> {
        #[cfg(any(unix, windows))]
        return self.0.sync_data().map_err(IoError::from);
        #[cfg(not(any(unix, windows)))]
        return self.0.with(|f| f.sync_data().map_err(IoError::from));
    }

    fn sync_all(&self) -> Result<(), IoError> {
        #[cfg(any(unix, windows))]
        return self.0.sync_all().map_err(IoError::from);
        #[cfg(not(any(unix, windows)))]
        return self.0.with(|f| f.sync_all().map_err(IoError::from));
    }

    fn set_len(&self, new_len: u64) -> Result<(), IoError> {
        #[cfg(any(unix, windows))]
        return self.0.set_len(new_len).map_err(IoError::from);
        #[cfg(not(any(unix, windows)))]
        return self.0.with(|f| f.set_len(new_len).map_err(IoError::from));
    }

    fn unlock(&self) -> Result<(), IoError> {
        #[cfg(any(unix, windows))]
        return self.0.unlock().map_err(IoError::from);
        #[cfg(not(any(unix, windows)))]
        return self.0.with(|f| f.unlock().map_err(IoError::from));
    }
}

/// OS file-backed [`ReadAt`] using lock-free positional reads on Unix/Windows.
#[cfg(feature = "std")]
pub struct FileReadAt {
    file: PosFile,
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
        Self::from_file(std::fs::File::open(path)?)
    }

    /// Wraps an already-opened [`std::fs::File`] and caches its byte length.
    pub fn from_file(file: std::fs::File) -> Result<Self, IoError> {
        let len = file.metadata()?.len();
        Ok(Self {
            file: PosFile::new(file),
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
        if offset
            .checked_add(buf.len() as u64)
            .is_none_or(|e| e > self.len)
        {
            return Err(IoError::UnexpectedEof);
        }
        if buf.is_empty() {
            return Ok(());
        }
        self.file.read_exact_at(offset, buf)
    }
}

/// Lock-free positional temporary spill file with automatic RAII cleanup and byte-cap
/// reclamation on drop.
///
/// Implementations must be safe to access concurrently via positional I/O without requiring a
/// global manager lock during reads or writes.
pub trait SpillFile: Send + Sync {
    /// Writes `data` at byte `offset`, extending the file if necessary.
    ///
    /// Returns [`IoError::SpillLimitExceeded`] without growing the file if the write would push
    /// total spilled bytes above the parent [`SpillIo`] ceiling.
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError>;

    /// Reads exactly `dst.len()` bytes starting at `offset`.
    ///
    /// Returns [`IoError::UnexpectedEof`] if `offset + dst.len() > self.len()`.
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), IoError>;

    /// Returns the current logical byte length of this spill file.
    fn len(&self) -> u64;

    /// Returns `true` if this spill file currently has length `0`.
    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Temporary external-memory spill storage with an enforceable byte ceiling.
pub trait SpillIo: Send + Sync {
    /// Allocates a new empty lock-free [`SpillFile`] handle with RAII cleanup on drop.
    fn create_file(&self) -> Result<Box<dyn SpillFile>, IoError>;

    /// Returns the current total number of bytes held across all live spill files.
    fn spill_bytes(&self) -> u64;
}

/// Shared atomic byte-cap tracker held by every [`SpillFile`] created from a [`SpillIo`].
struct SpillByteBudget {
    max_spill_bytes: u64,
    used_bytes: AtomicU64,
}

impl SpillByteBudget {
    #[inline]
    fn new(max_spill_bytes: u64) -> Self {
        Self {
            max_spill_bytes,
            used_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    fn used(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }

    #[allow(deprecated)] // MSRV 1.89: AtomicU64::try_update was added after 1.89
    fn try_charge(&self, delta: u64) -> Result<(), IoError> {
        if delta == 0 {
            return Ok(());
        }
        #[allow(deprecated)]
        self.used_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                cur.checked_add(delta)
                    .filter(|&n| n <= self.max_spill_bytes)
            })
            .map(|_| ())
            .map_err(|_| IoError::SpillLimitExceeded)
    }

    #[inline]
    fn release(&self, bytes: u64) {
        if bytes > 0 {
            self.used_bytes.fetch_sub(bytes, Ordering::Release);
        }
    }
}

/// In-memory `no_std` [`SpillIo`] implementation with per-file locks and strict byte-cap
/// accounting.
///
/// Ideal for WebAssembly, Miri verification, and deterministic unit tests.
pub struct MemSpillIo {
    budget: Arc<SpillByteBudget>,
}

impl fmt::Debug for MemSpillIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemSpillIo")
            .field("max_spill_bytes", &self.budget.max_spill_bytes)
            .field("used_bytes", &self.budget.used())
            .finish()
    }
}

impl MemSpillIo {
    /// Creates a new in-memory spill store capped at `max_spill_bytes`.
    #[must_use]
    pub fn new(max_spill_bytes: u64) -> Self {
        Self {
            budget: Arc::new(SpillByteBudget::new(max_spill_bytes)),
        }
    }

    /// Returns the configured maximum spill budget in bytes.
    #[inline]
    #[must_use]
    pub fn max_spill_bytes(&self) -> u64 {
        self.budget.max_spill_bytes
    }
}

struct MemSpillFile {
    buf: SyncLock<Vec<u8>>,
    len: AtomicU64,
    budget: Arc<SpillByteBudget>,
}

impl SpillFile for MemSpillFile {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
        let new_end = offset
            .checked_add(data.len() as u64)
            .ok_or(IoError::InvalidInput)?;
        let start = usize::try_from(offset).map_err(|_| IoError::OutOfMemory)?;
        let end = usize::try_from(new_end).map_err(|_| IoError::OutOfMemory)?;

        self.buf.with(|buf| {
            let old_len = buf.len() as u64;
            let delta = new_end.saturating_sub(old_len);
            if delta > 0 {
                self.budget.try_charge(delta)?;
                if buf.try_reserve(end - buf.len()).is_err() {
                    self.budget.release(delta);
                    return Err(IoError::OutOfMemory);
                }
                buf.resize(end, 0);
                self.len.store(new_end, Ordering::Release);
            }
            buf[start..end].copy_from_slice(data);
            Ok(())
        })
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
        self.buf.with(|buf| read_exact_from_slice(buf, offset, dst))
    }

    #[inline]
    fn len(&self) -> u64 {
        self.len.load(Ordering::Acquire)
    }
}

impl Drop for MemSpillFile {
    fn drop(&mut self) {
        let bytes = self.len.swap(0, Ordering::AcqRel);
        self.budget.release(bytes);
    }
}

impl SpillIo for MemSpillIo {
    fn create_file(&self) -> Result<Box<dyn SpillFile>, IoError> {
        Ok(Box::new(MemSpillFile {
            buf: SyncLock::new(Vec::new()),
            len: AtomicU64::new(0),
            budget: Arc::clone(&self.budget),
        }))
    }

    #[inline]
    fn spill_bytes(&self) -> u64 {
        self.budget.used()
    }
}

#[cfg(feature = "std")]
struct TempSpillFile {
    #[cfg(not(any(unix, windows)))]
    path: std::path::PathBuf,
    file: Option<PosFile>,
    grow_lock: SyncLock<()>,
    len: AtomicU64,
    budget: Arc<SpillByteBudget>,
}

/// Filesystem-backed [`SpillIo`] writing temporary files under an explicit directory.
#[cfg(feature = "std")]
pub struct TempSpillIo {
    dir: std::path::PathBuf,
    seed: u64,
    seq: AtomicU64,
    budget: Arc<SpillByteBudget>,
}

#[cfg(feature = "std")]
impl fmt::Debug for TempSpillIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TempSpillIo")
            .field("dir", &self.dir)
            .field("max_spill_bytes", &self.budget.max_spill_bytes)
            .field("used_bytes", &self.budget.used())
            .finish()
    }
}

#[cfg(feature = "std")]
impl TempSpillIo {
    /// Creates a new filesystem spill manager rooted in `dir`.
    #[must_use]
    pub fn new(dir: std::path::PathBuf, max_spill_bytes: u64, seed: u64) -> Self {
        Self {
            dir,
            seed,
            seq: AtomicU64::new(0),
            budget: Arc::new(SpillByteBudget::new(max_spill_bytes)),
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
    pub fn max_spill_bytes(&self) -> u64 {
        self.budget.max_spill_bytes
    }
}

#[cfg(feature = "std")]
impl SpillFile for TempSpillFile {
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
        let new_end = offset
            .checked_add(data.len() as u64)
            .ok_or(IoError::InvalidInput)?;
        let file = self.file.as_ref().ok_or(IoError::Other)?;
        if new_end <= self.len.load(Ordering::Acquire) {
            return if data.is_empty() {
                Ok(())
            } else {
                file.write_all_at(offset, data)
            };
        }
        self.grow_lock.with(|()| {
            let old_len = self.len.load(Ordering::Acquire);
            if new_end <= old_len {
                return if data.is_empty() {
                    Ok(())
                } else {
                    file.write_all_at(offset, data)
                };
            }
            let delta = new_end - old_len;
            self.budget.try_charge(delta)?;
            let res = if data.is_empty() {
                file.set_len(new_end)
            } else {
                file.write_all_at(offset, data)
            };
            if let Err(err) = res {
                let _ = file.set_len(old_len);
                self.budget.release(delta);
                return Err(err);
            }
            self.len.store(new_end, Ordering::Release);
            Ok(())
        })
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
        if offset
            .checked_add(dst.len() as u64)
            .is_none_or(|e| e > self.len.load(Ordering::Acquire))
        {
            return Err(IoError::UnexpectedEof);
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.file
            .as_ref()
            .ok_or(IoError::Other)?
            .read_exact_at(offset, dst)
    }

    #[inline]
    fn len(&self) -> u64 {
        self.len.load(Ordering::Acquire)
    }
}

#[cfg(feature = "std")]
impl Drop for TempSpillFile {
    fn drop(&mut self) {
        self.file = None;
        #[cfg(not(any(unix, windows)))]
        let _ = std::fs::remove_file(&self.path);
        self.budget.release(self.len.swap(0, Ordering::AcqRel));
    }
}

#[cfg(feature = "std")]
impl SpillIo for TempSpillIo {
    fn create_file(&self) -> Result<Box<dyn SpillFile>, IoError> {
        let id = self.seq.fetch_add(1, Ordering::Relaxed);
        let path = self
            .dir
            .join(alloc::format!("stury-spill-{:016x}-{id}.tmp", self.seed));
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
            const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x0000_0100;
            opts.custom_flags(FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY);
        }
        let file = opts.open(&path)?;
        #[cfg(unix)]
        let _ = std::fs::remove_file(&path);
        Ok(Box::new(TempSpillFile {
            #[cfg(not(any(unix, windows)))]
            path,
            file: Some(PosFile::new(file)),
            grow_lock: SyncLock::new(()),
            len: AtomicU64::new(0),
            budget: Arc::clone(&self.budget),
        }))
    }

    #[inline]
    fn spill_bytes(&self) -> u64 {
        self.budget.used()
    }
}

/// Random-access, concurrent positional byte writer (`no_std + alloc` compatible).
///
/// Implementations must be safe to call concurrently from multiple worker threads without
/// external synchronization.
pub trait WriteAt: Send + Sync {
    /// Writes up to `buf.len()` bytes starting at `offset`, returning the number of bytes
    /// written.
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError>;

    /// Writes every byte in `buf` starting at `offset`, looping over short writes.
    fn write_all_at(&self, mut offset: u64, mut buf: &[u8]) -> Result<(), IoError> {
        while !buf.is_empty() {
            let n = self.write_at(offset, buf)?;
            if n == 0 {
                return Err(IoError::Other);
            }
            offset = offset.checked_add(n as u64).ok_or(IoError::InvalidInput)?;
            buf = &buf[n..];
        }
        Ok(())
    }
}

impl<W: WriteAt + ?Sized> WriteAt for Arc<W> {
    #[inline]
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        (**self).write_at(offset, buf)
    }

    #[inline]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> Result<(), IoError> {
        (**self).write_all_at(offset, buf)
    }
}

impl<W: WriteAt + ?Sized> WriteAt for Box<W> {
    #[inline]
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        (**self).write_at(offset, buf)
    }

    #[inline]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> Result<(), IoError> {
        (**self).write_all_at(offset, buf)
    }
}

impl<W: WriteAt + ?Sized> WriteAt for &W {
    #[inline]
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        (**self).write_at(offset, buf)
    }

    #[inline]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> Result<(), IoError> {
        (**self).write_all_at(offset, buf)
    }
}

/// Durable random-access storage file handle (`no_std + alloc` compatible).
///
/// Inherits positional reads and [`ReadAt::len`] from [`ReadAt`] and positional writes from
/// [`WriteAt`], adding fallible length queries, resize, and durability barriers for persistent
/// storage engines.
pub trait StoreFile: ReadAt + WriteAt {
    /// Returns the current byte length of the file, propagating underlying metadata errors.
    #[inline]
    fn file_len(&self) -> Result<u64, IoError> {
        Ok(self.len())
    }

    /// Truncates or zero-extends the file to exactly `new_len` bytes.
    fn set_len(&self, new_len: u64) -> Result<(), IoError>;

    /// Flushes file data to durable storage (analogous to `fdatasync`).
    fn sync_data(&self) -> Result<(), IoError>;

    /// Flushes file data and metadata to durable storage (analogous to `fsync`).
    fn sync_all(&self) -> Result<(), IoError>;
}

/// RAII exclusive advisory lock handle returned by [`StoreVfs::try_lock_exclusive`].
///
/// Inherits [`StoreFile`] so callers can read, write, and `sync_data()` lock metadata frames
/// through the locked handle on both POSIX and Windows. Dropping this handle releases the lock.
pub trait StoreLock: StoreFile {}

/// Rooted virtual filesystem seam for persistent storage engines (`no_std + alloc` compatible).
///
/// Every file name is a single relative segment (`&str`, never a path containing directory
/// separators or traversal components).
pub trait StoreVfs: Send + Sync {
    /// Opens an existing file named `name` for positional read/write access.
    fn open_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError>;

    /// Opens an existing file named `name` for read-only positional access.
    fn open_read_only(&self, name: &str) -> Result<Box<dyn ReadAt>, IoError>;

    /// Creates a new file named `name` for positional read/write access, failing with
    /// [`IoError::AlreadyExists`] if it already exists.
    fn create_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError>;

    /// Atomically renames `from` to `to` within the store root directory.
    fn rename(&self, from: &str, to: &str) -> Result<(), IoError>;

    /// Removes the file named `name` from the store root directory.
    fn remove_file(&self, name: &str) -> Result<(), IoError>;

    /// Lists entry names currently present in the store root directory.
    fn read_dir_names(&self) -> Result<Vec<String>, IoError>;

    /// Flushes directory metadata (create/rename/remove entries) to durable storage.
    fn sync_dir(&self) -> Result<(), IoError>;

    /// Attempts to acquire a non-blocking exclusive lock on `name`, returning
    /// [`IoError::WouldBlock`] if the lock is already held.
    fn try_lock_exclusive(&self, name: &str) -> Result<Box<dyn StoreLock>, IoError>;
}

/// Returns `true` if `name` (or its stem before the first `.`) is a Windows reserved DOS device
/// name (`CON`, `PRN`, `AUX`, `NUL`, `COM1`..=`COM9`, `LPT1`..=`LPT9`), case-insensitively.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
#[inline]
#[must_use]
pub(crate) fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    let b = stem.as_bytes();
    match b.len() {
        3 => {
            let u = [
                b[0].to_ascii_uppercase(),
                b[1].to_ascii_uppercase(),
                b[2].to_ascii_uppercase(),
            ];
            matches!(&u, b"CON" | b"PRN" | b"AUX" | b"NUL")
        }
        4 => {
            let u = [
                b[0].to_ascii_uppercase(),
                b[1].to_ascii_uppercase(),
                b[2].to_ascii_uppercase(),
            ];
            matches!(&u, b"COM" | b"LPT") && matches!(b[3], b'1'..=b'9')
        }
        _ => false,
    }
}

#[cfg(feature = "std")]
fn validate_store_segment(name: &str) -> Result<&str, IoError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.ends_with('.')
        || name.ends_with(' ')
        || is_windows_reserved_name(name)
        || name
            .bytes()
            .any(|b| matches!(b, b'/' | b'\\' | b'\0' | b':'))
    {
        return Err(IoError::InvalidInput);
    }
    let mut comps = std::path::Path::new(name).components();
    if matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none() {
        Ok(name)
    } else {
        Err(IoError::InvalidInput)
    }
}

/// OS file-backed [`StoreFile`] using lock-free positional I/O on Unix and Windows.
#[cfg(feature = "std")]
pub struct OsStoreFile {
    file: PosFile,
}

#[cfg(feature = "std")]
impl fmt::Debug for OsStoreFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OsStoreFile")
            .field("len", &self.file_len().ok())
            .finish()
    }
}

#[cfg(feature = "std")]
impl OsStoreFile {
    /// Wraps an already-opened [`std::fs::File`] as an [`OsStoreFile`].
    #[must_use]
    pub fn from_file(file: std::fs::File) -> Self {
        Self {
            file: PosFile::new(file),
        }
    }
}

#[cfg(feature = "std")]
impl ReadAt for OsStoreFile {
    #[inline]
    fn len(&self) -> u64 {
        self.file_len().unwrap_or(0)
    }

    #[inline]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        self.file.read_at(offset, buf)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        if buf.is_empty() {
            return if offset <= self.file_len()? {
                Ok(())
            } else {
                Err(IoError::UnexpectedEof)
            };
        }
        self.file.read_exact_at(offset, buf)
    }
}

#[cfg(feature = "std")]
impl WriteAt for OsStoreFile {
    #[inline]
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        self.file.write_at(offset, buf)
    }

    #[inline]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> Result<(), IoError> {
        if buf.is_empty() {
            return Ok(());
        }
        self.file.write_all_at(offset, buf)
    }
}

#[cfg(feature = "std")]
impl StoreFile for OsStoreFile {
    #[inline]
    fn file_len(&self) -> Result<u64, IoError> {
        self.file.len()
    }

    #[inline]
    fn set_len(&self, new_len: u64) -> Result<(), IoError> {
        self.file.set_len(new_len)
    }

    #[inline]
    fn sync_data(&self) -> Result<(), IoError> {
        self.file.sync_data()
    }

    #[inline]
    fn sync_all(&self) -> Result<(), IoError> {
        self.file.sync_all()
    }
}

/// OS advisory file lock guard implementing [`StoreLock`] (and [`StoreFile`]).
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct OsStoreLock {
    file: OsStoreFile,
}

#[cfg(feature = "std")]
impl ReadAt for OsStoreLock {
    #[inline]
    fn len(&self) -> u64 {
        self.file.len()
    }

    #[inline]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        self.file.read_at(offset, buf)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        self.file.read_exact_at(offset, buf)
    }
}

#[cfg(feature = "std")]
impl WriteAt for OsStoreLock {
    #[inline]
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        self.file.write_at(offset, buf)
    }

    #[inline]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> Result<(), IoError> {
        self.file.write_all_at(offset, buf)
    }
}

#[cfg(feature = "std")]
impl StoreFile for OsStoreLock {
    #[inline]
    fn file_len(&self) -> Result<u64, IoError> {
        self.file.file_len()
    }

    #[inline]
    fn set_len(&self, new_len: u64) -> Result<(), IoError> {
        self.file.set_len(new_len)
    }

    #[inline]
    fn sync_data(&self) -> Result<(), IoError> {
        self.file.sync_data()
    }

    #[inline]
    fn sync_all(&self) -> Result<(), IoError> {
        self.file.sync_all()
    }
}

#[cfg(feature = "std")]
impl StoreLock for OsStoreLock {}

#[cfg(feature = "std")]
impl Drop for OsStoreLock {
    fn drop(&mut self) {
        let _ = self.file.file.unlock();
    }
}

/// OS directory-rooted [`StoreVfs`] rejecting all path-traversal and multi-segment file names.
#[cfg(feature = "std")]
#[derive(Debug, Clone)]
pub struct OsStoreVfs {
    root: std::path::PathBuf,
}

#[cfg(feature = "std")]
impl OsStoreVfs {
    /// Creates an [`OsStoreVfs`] rooted at `root`.
    #[must_use]
    pub fn new(root: std::path::PathBuf) -> Self {
        Self { root }
    }

    /// Returns the root directory path of this store.
    #[inline]
    #[must_use]
    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    fn resolve(&self, name: &str) -> Result<std::path::PathBuf, IoError> {
        let seg = validate_store_segment(name)?;
        Ok(self.root.join(seg))
    }
}

#[cfg(feature = "std")]
impl StoreVfs for OsStoreVfs {
    fn open_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
        let path = self.resolve(name)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        Ok(Box::new(OsStoreFile::from_file(file)))
    }

    fn open_read_only(&self, name: &str) -> Result<Box<dyn ReadAt>, IoError> {
        let path = self.resolve(name)?;
        let file = std::fs::OpenOptions::new().read(true).open(path)?;
        Ok(Box::new(FileReadAt::from_file(file)?))
    }

    fn create_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
        let path = self.resolve(name)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        Ok(Box::new(OsStoreFile::from_file(file)))
    }

    fn rename(&self, from: &str, to: &str) -> Result<(), IoError> {
        let src = self.resolve(from)?;
        let dst = self.resolve(to)?;
        std::fs::rename(src, dst).map_err(IoError::from)
    }

    fn remove_file(&self, name: &str) -> Result<(), IoError> {
        let path = self.resolve(name)?;
        std::fs::remove_file(path).map_err(IoError::from)
    }

    fn read_dir_names(&self) -> Result<Vec<String>, IoError> {
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&self.root)? {
            let entry = entry?;
            let os_name = entry.file_name();
            if let Some(name) = os_name.to_str() {
                names.push(String::from(name));
            }
        }
        names.sort();
        Ok(names)
    }

    fn sync_dir(&self) -> Result<(), IoError> {
        #[cfg(unix)]
        {
            std::fs::File::open(&self.root)?.sync_all()?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = std::fs::metadata(&self.root)?;
            Ok(())
        }
    }

    fn try_lock_exclusive(&self, name: &str) -> Result<Box<dyn StoreLock>, IoError> {
        let path = self.resolve(name)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Box::new(OsStoreLock {
                file: OsStoreFile::from_file(file),
            })),
            Err(std::fs::TryLockError::WouldBlock) => Err(IoError::WouldBlock),
            Err(std::fs::TryLockError::Error(e)) => Err(IoError::from(e)),
        }
    }
}

/// Deterministic or OS-seeded 64-bit random number generator.
pub trait Rng {
    /// Produces the next pseudorandom 64-bit word.
    fn next_u64(&mut self) -> u64;

    /// Fills `dst` with pseudorandom bytes produced by [`Self::next_u64`] in little-endian order.
    #[inline]
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        let (chunks, rem) = dst.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }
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

/// Monotonic and wall-clock nanosecond clock for profiling, timeouts, and observability.
pub trait Clock: Send + Sync {
    /// Returns monotonic elapsed nanoseconds from an implementation-defined origin.
    fn now_ns(&self) -> u64;

    /// Returns wall-clock nanoseconds since the Unix epoch (defaults to [`Self::now_ns`] for
    /// deterministic and monotonic-only clocks).
    #[inline]
    fn wall_ns(&self) -> u64 {
        self.now_ns()
    }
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

/// Monotonic clock anchored to [`std::time::Instant::now`] at construction (no-op returning `0` on
/// `wasm32-unknown-unknown`, where `Instant::now()` panics at runtime).
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct MonotonicClock {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    origin: std::time::Instant,
}

#[cfg(feature = "std")]
impl MonotonicClock {
    /// Creates a new monotonic clock anchored to the current instant.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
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
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            0
        }
    }
}

/// System clock returning monotonic elapsed nanoseconds via [`Clock::now_ns`] and Unix-epoch
/// wall-clock nanoseconds via [`Clock::wall_ns`] (both return `0` on `wasm32-unknown-unknown`,
/// where `Instant::now()` and `SystemTime::now()` panic at runtime).
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct SystemClock {
    mono: MonotonicClock,
}

#[cfg(feature = "std")]
impl SystemClock {
    /// Creates a new [`SystemClock`] anchored to the current monotonic instant.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            mono: MonotonicClock::new(),
        }
    }
}

#[cfg(feature = "std")]
impl Default for SystemClock {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "std")]
impl Clock for SystemClock {
    #[inline]
    fn now_ns(&self) -> u64 {
        self.mono.now_ns()
    }

    #[inline]
    fn wall_ns(&self) -> u64 {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()
                .and_then(|d| u64::try_from(d.as_nanos()).ok())
                .unwrap_or(0)
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            0
        }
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
    fn mem_spill_file_accounting_and_limit() {
        let spill = MemSpillIo::new(16);
        let f1 = spill.create_file().unwrap();
        assert_eq!(spill.spill_bytes(), 0);
        assert!(f1.is_empty());

        f1.write_at(0, b"12345678").unwrap();
        assert_eq!(f1.len(), 8);
        assert_eq!(spill.spill_bytes(), 8);

        // Overwriting existing range does not increase spill_bytes.
        f1.write_at(2, b"abcd").unwrap();
        assert_eq!(f1.len(), 8);
        assert_eq!(spill.spill_bytes(), 8);

        let mut out = [0u8; 8];
        f1.read_exact_at(0, &mut out).unwrap();
        assert_eq!(&out, b"12abcd78");

        // Writing past cap must fail with SpillLimitExceeded and preserve accounting.
        let f2 = spill.create_file().unwrap();
        f2.write_at(0, b"01234567").unwrap();
        assert_eq!(spill.spill_bytes(), 16);
        assert_eq!(f2.write_at(8, b"x"), Err(IoError::SpillLimitExceeded));
        assert_eq!(spill.spill_bytes(), 16);

        // Dropping f1 frees 8 bytes automatically so f2 can grow.
        drop(f1);
        assert_eq!(spill.spill_bytes(), 8);
        f2.write_at(8, b"xy").unwrap();
        assert_eq!(spill.spill_bytes(), 10);
        assert_eq!(f2.len(), 10);
        let mut out2 = [0u8; 10];
        f2.read_exact_at(0, &mut out2).unwrap();
        assert_eq!(&out2, b"01234567xy");
        assert_eq!(f2.read_exact_at(5, &mut out2), Err(IoError::UnexpectedEof));
        drop(f2);
        assert_eq!(spill.spill_bytes(), 0);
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
        assert_eq!(NoopClock.wall_ns(), 0);

        // Deterministic fill_bytes across aligned and unaligned lengths.
        let mut r1 = SplitMix64::new(99);
        let mut r2 = SplitMix64::new(99);
        let mut buf1 = [0u8; 19];
        let mut buf2 = [0u8; 19];
        r1.fill_bytes(&mut buf1);
        r2.fill_bytes(&mut buf2);
        assert_eq!(buf1, buf2);
        assert_ne!(buf1, [0u8; 19]);
        let mut r3 = SplitMix64::new(99);
        assert_eq!(&buf1[0..8], &r3.next_u64().to_le_bytes());
        assert_eq!(&buf1[8..16], &r3.next_u64().to_le_bytes());
        assert_eq!(&buf1[16..19], &r3.next_u64().to_le_bytes()[..3]);
    }

    #[test]
    fn io_error_display_and_source() {
        for (err, expected) in [
            (IoError::AlreadyExists, "resource already exists"),
            (IoError::WouldBlock, "operation would block"),
            (IoError::StorageFull, "storage full"),
            (IoError::Detached, "storage handle detached"),
        ] {
            assert_eq!(alloc::format!("{err}"), expected);
            assert!(core::error::Error::source(&err).is_none());
        }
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
        assert!(clock.wall_ns() >= t0);

        let sys = SystemClock::new();
        let s0 = sys.now_ns();
        let s1 = sys.now_ns();
        assert!(s1 >= s0);
        #[cfg(not(any(miri, all(target_arch = "wasm32", target_os = "unknown"))))]
        assert!(sys.wall_ns() > 1_577_836_800_000_000_000); // > 2020-01-01 UTC
    }

    #[cfg(all(feature = "std", not(miri), not(target_family = "wasm")))]
    #[test]
    fn os_store_vfs_crud_lock_and_traversal_reject() {
        let seed = os_seed();
        let base = std::env::temp_dir().join(alloc::format!("stury-vfs-test-{seed:016x}"));
        std::fs::create_dir_all(&base).unwrap();
        let vfs = OsStoreVfs::new(base.clone());
        assert_eq!(vfs.root(), base.as_path());

        // Path-traversal and invalid segment rejection.
        for bad in [
            "",
            ".",
            "..",
            "../escape",
            "a/b",
            "a\\b",
            "/abs",
            "nul\0byte",
            "C:drive",
        ] {
            assert_eq!(vfs.create_file(bad).err(), Some(IoError::InvalidInput));
            assert_eq!(vfs.open_file(bad).err(), Some(IoError::InvalidInput));
            assert_eq!(vfs.open_read_only(bad).err(), Some(IoError::InvalidInput));
            assert_eq!(vfs.remove_file(bad), Err(IoError::InvalidInput));
            assert_eq!(vfs.rename(bad, "ok"), Err(IoError::InvalidInput));
            assert_eq!(vfs.rename("ok", bad), Err(IoError::InvalidInput));
            assert_eq!(
                vfs.try_lock_exclusive(bad).err(),
                Some(IoError::InvalidInput)
            );
        }

        // Create, duplicate reject, write_all_at, read_at / read_exact_at, set_len, sync.
        assert_eq!(vfs.open_file("missing.wal").err(), Some(IoError::NotFound));
        let f = vfs.create_file("seg1.tmp").unwrap();
        assert_eq!(
            vfs.create_file("seg1.tmp").err(),
            Some(IoError::AlreadyExists)
        );
        f.write_all_at(0, b"hello storage world").unwrap();
        assert_eq!(f.len(), 19);
        assert_eq!(f.file_len(), Ok(19));
        f.sync_data().unwrap();
        f.sync_all().unwrap();

        let mut buf = [0u8; 7];
        f.read_exact_at(6, &mut buf).unwrap();
        assert_eq!(&buf, b"storage");
        let mut short = [0u8; 16];
        let n = f.read_at(14, &mut short).unwrap();
        assert_eq!(n, 5);
        assert_eq!(&short[..n], b"world");

        f.set_len(13).unwrap();
        assert_eq!(f.len(), 13);
        assert_eq!(f.file_len(), Ok(13));
        assert_eq!(f.read_exact_at(10, &mut buf), Err(IoError::UnexpectedEof));
        drop(f);

        // Rename, read_dir_names, sync_dir, open_file, open_read_only, remove_file.
        vfs.rename("seg1.tmp", "seg1.wal").unwrap();
        vfs.sync_dir().unwrap();
        assert_eq!(vfs.read_dir_names().unwrap(), alloc::vec!["seg1.wal"]);
        let reopened = vfs.open_file("seg1.wal").unwrap();
        let mut got = [0u8; 13];
        reopened.read_exact_at(0, &mut got).unwrap();
        assert_eq!(&got, b"hello storage");
        drop(reopened);

        let ro = vfs.open_read_only("seg1.wal").unwrap();
        assert_eq!(ro.len(), 13);
        let mut got_ro = [0u8; 13];
        ro.read_exact_at(0, &mut got_ro).unwrap();
        assert_eq!(&got_ro, b"hello storage");
        drop(ro);

        // Exclusive lock contention, StoreFile frame write/sync through StoreLock, and release on drop.
        let lock1 = vfs.try_lock_exclusive("LOCK").unwrap();
        let lock_frame = [0xA5u8; 64];
        lock1.write_all_at(0, &lock_frame).unwrap();
        lock1.sync_data().unwrap();
        assert_eq!(lock1.file_len(), Ok(64));
        let mut read_frame = [0u8; 64];
        lock1.read_exact_at(0, &mut read_frame).unwrap();
        assert_eq!(read_frame, lock_frame);
        assert_eq!(
            vfs.try_lock_exclusive("LOCK").err(),
            Some(IoError::WouldBlock)
        );
        drop(lock1);
        let lock2 = vfs.try_lock_exclusive("LOCK").unwrap();
        assert_eq!(lock2.file_len(), Ok(64));
        drop(lock2);

        vfs.remove_file("seg1.wal").unwrap();
        vfs.remove_file("LOCK").unwrap();
        assert!(vfs.read_dir_names().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&base);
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

        // Test TempSpillIo cap + lock-free per-handle RAII Drop cleanup + concurrent handles.
        let spill_dir = base.join("spill");
        std::fs::create_dir_all(&spill_dir).unwrap();
        {
            let spill = TempSpillIo::new(spill_dir.clone(), 12, seed);
            let f1 = spill.create_file().unwrap();
            f1.write_at(0, b"abcdefgh").unwrap();
            assert_eq!(f1.len(), 8);
            assert_eq!(spill.spill_bytes(), 8);
            assert_eq!(f1.write_at(8, b"12345"), Err(IoError::SpillLimitExceeded));
            assert_eq!(f1.len(), 8);
            assert_eq!(spill.spill_bytes(), 8);
            let mut got = [0u8; 8];
            f1.read_exact_at(0, &mut got).unwrap();
            assert_eq!(&got, b"abcdefgh");

            let f2 = spill.create_file().unwrap();
            f2.write_at(0, b"wxyz").unwrap();
            assert_eq!(spill.spill_bytes(), 12);
            drop(f1);
            assert_eq!(spill.spill_bytes(), 4);
            // Leave f2 to drop at block end and verify unlink + byte reclamation.
        }
        let leftover: Vec<_> = std::fs::read_dir(&spill_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(
            leftover.is_empty(),
            "TempSpillFile Drop leaked files: {leftover:?}"
        );

        // Verify lock-free concurrent reads/writes across multiple independent TempSpillFiles.
        use crate::host::Executor;
        let conc_spill = TempSpillIo::new(spill_dir.clone(), 1 << 20, seed ^ 1);
        let exec = crate::host::ThreadPoolExecutor::new(4);
        let files: Vec<Box<dyn SpillFile>> =
            (0..4).map(|_| conc_spill.create_file().unwrap()).collect();
        exec.run_parallel(4, &|wid, _active| {
            let f = &files[wid];
            let payload = alloc::vec![(wid as u8).wrapping_add(0x30); 4096];
            f.write_at(0, &payload).unwrap();
            let mut readback = alloc::vec![0u8; 4096];
            f.read_exact_at(0, &mut readback).unwrap();
            assert_eq!(readback, payload);
        });
        assert_eq!(conc_spill.spill_bytes(), 4 * 4096);
        drop(files);
        assert_eq!(conc_spill.spill_bytes(), 0);

        // Verify empty write past EOF zero-extends file like MemSpillFile and Unix unlink-on-create.
        let ext_spill = TempSpillIo::new(spill_dir.clone(), 4096, seed ^ 2);
        let f_ext = ext_spill.create_file().unwrap();
        #[cfg(unix)]
        {
            let entries: Vec<_> = std::fs::read_dir(&spill_dir)
                .unwrap()
                .filter_map(Result::ok)
                .collect();
            assert!(
                entries.is_empty(),
                "unix spill file should be unlinked immediately on creation"
            );
        }
        f_ext.write_at(64, &[]).unwrap();
        assert_eq!(f_ext.len(), 64);
        assert_eq!(ext_spill.spill_bytes(), 64);
        let mut zeros = [0xAAu8; 64];
        f_ext.read_exact_at(0, &mut zeros).unwrap();
        assert_eq!(zeros, [0u8; 64]);
        drop(f_ext);
        assert_eq!(ext_spill.spill_bytes(), 0);

        let _ = std::fs::remove_dir_all(&base);
    }
}
