//! Native parallel Apache Parquet reader with Page Index pruning and dictionary pushdown.
//!
//! Supports `no_std + alloc` (with pure-Rust Snappy, LZ4_RAW, `miniz_oxide`/`zlib-rs` Gzip, and
//! `ruzstd`/`zstd` Zstd decompression), lock-free morsel parallelism via [`crate::host::Executor`],
//! coalesced [`crate::host::ReadAt`] range fetches, RowGroup + Page Index (`ColumnIndex` /
//! `OffsetIndex`) pruning, dictionary-level predicate pushdown, late materialization, and
//! zero-copy [`crate::model::columnar::StringView`] emission backed by shared
//! [`crate::model::columnar::TrackedBuf`] pages.

mod encoding;
mod prune;
mod reader;
mod thrift;
/// Streaming Apache Parquet 2.x columnar batch writer.
pub mod write;

use core::fmt;

use crate::host::IoError;
use crate::io::compress::CompressError;

use crate::io::compress::DEFAULT_MAX_DECOMPRESSED_BYTES as DEFAULT_MAX_PAGE_BYTES;
pub use prune::{ColumnMeta, RowGroupColumnStats};
pub use reader::{
    ParquetColumnChunkMeta, ParquetFileMeta, ParquetReadOptions, ParquetRowGroupMeta,
    ParquetScanStats, ParquetSource, read_parquet_batches,
};
#[doc(hidden)]
pub use reader::{ParquetMorsel, ParquetWorkerState};
pub use thrift::{CompressionCodec, Encoding, PhysicalType};
pub use write::{ParquetBatchWriter, ParquetWriteOptions};

/// Error returned while opening, planning, or decoding an Apache Parquet file.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParquetError {
    /// Underlying [`crate::host::ReadAt`] I/O failure.
    Io(IoError),
    /// Malformed or truncated Parquet metadata, Thrift payload, compressed block, or page stream.
    Corrupt(&'static str),
    /// Valid Parquet feature outside the currently supported flat-column reader subset.
    Unsupported(&'static str),
    /// Allocation failed or an input header exceeded configured memory safety caps.
    OutOfMemory,
    /// Caller passed an invalid projection column index or predicate column index.
    InvalidArgument(&'static str),
    /// Reading was aborted cooperatively via [`crate::host::CancelToken`].
    Cancelled,
}

impl fmt::Display for ParquetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "parquet I/O error: {e}"),
            Self::Corrupt(msg) => write!(f, "corrupt parquet data: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported parquet feature: {msg}"),
            Self::OutOfMemory => f.write_str("parquet allocation failed or exceeded limit"),
            Self::InvalidArgument(msg) => write!(f, "invalid parquet argument: {msg}"),
            Self::Cancelled => f.write_str("parquet read cancelled"),
        }
    }
}

impl core::error::Error for ParquetError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ParquetError> for crate::model::SourceError {
    fn from(err: ParquetError) -> Self {
        use crate::model::SourceErrorKind;
        let kind = match &err {
            ParquetError::Cancelled => SourceErrorKind::Cancelled,
            ParquetError::OutOfMemory => SourceErrorKind::OutOfMemory,
            ParquetError::Io(e) => SourceErrorKind::Io(*e),
            ParquetError::InvalidArgument(_) => SourceErrorKind::InvalidArgument,
            ParquetError::Unsupported(_) => SourceErrorKind::Unsupported,
            ParquetError::Corrupt(_) => SourceErrorKind::Corrupt,
        };
        Self::new("parquet", kind, alloc::format!("{err}"))
    }
}

/// [`crate::model::columnar::MorselSource`] adapter wrapping [`ParquetSource`] with cached schema.
pub struct ParquetMorselSource {
    inner: ParquetSource,
    schema: alloc::vec::Vec<crate::model::columnar::LogicalType>,
}

impl ParquetMorselSource {
    /// Wraps a constructed [`ParquetSource`] and caches its projected logical schema.
    #[must_use]
    pub fn new(inner: ParquetSource) -> Self {
        let schema = inner.logical_schema();
        Self { inner, schema }
    }

    /// Returns a reference to the underlying [`ParquetSource`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &ParquetSource {
        &self.inner
    }
}

impl crate::model::columnar::MorselSource<'static> for ParquetMorselSource {
    type Morsel = ParquetMorsel;
    type WorkerState = ParquetWorkerState;

    #[inline]
    fn schema(&self) -> &[crate::model::columnar::LogicalType] {
        &self.schema
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.inner.num_morsels().max(1)
    }
    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        self.inner.claim_morsel()
    }
    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        self.inner.new_worker_state()
    }
    #[inline]
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut crate::model::columnar::VectorBatch<'static>,
        cancel: &dyn crate::host::CancelToken,
    ) -> Result<bool, crate::model::SourceError> {
        if cancel.is_cancelled() {
            return Err(ParquetError::Cancelled.into());
        }
        self.inner
            .next_batch(morsel, state, out)
            .map_err(Into::into)
    }
}

impl From<IoError> for ParquetError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

impl From<CompressError> for ParquetError {
    #[inline]
    fn from(err: CompressError) -> Self {
        match err {
            CompressError::Corrupt(msg) => Self::Corrupt(msg),
            CompressError::Unsupported(msg) => Self::Unsupported(msg),
            CompressError::OutOfMemory => Self::OutOfMemory,
        }
    }
}

/// Reads an unsigned LEB128 varint (`u64`) from `src` starting at `*pos`.
#[inline]
pub(crate) fn read_uleb128_u64(src: &[u8], pos: &mut usize) -> Result<u64, ParquetError> {
    let mut out = 0u64;
    let mut shift = 0u32;
    loop {
        let Some(&b) = src.get(*pos) else {
            return Err(ParquetError::Corrupt("truncated varint"));
        };
        *pos += 1;
        if shift == 63 && (b & 0xFE) != 0 {
            return Err(ParquetError::Corrupt("varint64 overflow"));
        }
        out |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift >= 70 {
            return Err(ParquetError::Corrupt("varint64 too long"));
        }
    }
}

/// Reads a ZigZag-encoded signed 32-bit integer from `src` starting at `*pos`.
#[inline]
pub(crate) fn read_zigzag_i32(src: &[u8], pos: &mut usize) -> Result<i32, ParquetError> {
    let n = u32::try_from(read_uleb128_u64(src, pos)?)
        .map_err(|_| ParquetError::Corrupt("varint32 overflow"))?;
    Ok(((n >> 1) as i32) ^ -((n & 1) as i32))
}

/// Reads a ZigZag-encoded signed 64-bit integer from `src` starting at `*pos`.
#[inline]
pub(crate) fn read_zigzag_i64(src: &[u8], pos: &mut usize) -> Result<i64, ParquetError> {
    let n = read_uleb128_u64(src, pos)?;
    Ok(((n >> 1) as i64) ^ -((n & 1) as i64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parquet_error_source_delegates_io() {
        let io_err = ParquetError::Io(IoError::UnexpectedEof);
        assert!(core::error::Error::source(&io_err).is_some());
        assert!(core::error::Error::source(&ParquetError::Corrupt("bad magic")).is_none());
    }
}
