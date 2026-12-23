//! Native parallel Apache Parquet reader with Page Index pruning and dictionary pushdown.
//!
//! Supports `no_std + alloc` (with pure-Rust Snappy, LZ4_RAW, `miniz_oxide`/`zlib-rs` Gzip, and
//! `ruzstd`/`zstd` Zstd decompression), lock-free morsel parallelism via [`crate::host::Executor`],
//! coalesced [`crate::host::ReadAt`] range fetches, RowGroup + Page Index (`ColumnIndex` /
//! `OffsetIndex`) pruning, dictionary-level predicate pushdown, late materialization, and
//! zero-copy [`crate::model::columnar::StringView`] emission backed by shared
//! [`crate::model::columnar::TrackedBuf`] pages.

mod compress;
mod encoding;
mod prune;
mod reader;
mod thrift;

use core::fmt;

use crate::host::IoError;

pub use compress::DEFAULT_MAX_PAGE_BYTES;
pub use prune::{ColumnMeta, RowRange};
pub use reader::{
    ParquetMorsel, ParquetReadOptions, ParquetScanStats, ParquetSource, ParquetWorkerState,
    read_parquet_batches,
};
pub use thrift::{CompressionCodec, Encoding, PhysicalType};

/// Error returned while opening, planning, or decoding an Apache Parquet file.
#[derive(Debug, Clone, PartialEq, Eq)]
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

impl core::error::Error for ParquetError {}

impl From<IoError> for ParquetError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}
