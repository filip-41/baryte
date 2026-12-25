//! MessagePack streaming reader (`TreeTape` + `TreeFacts`), multi-document stream parser,
//! `ext -1` timestamp codec, and streaming `MsgPackWriter` (`#![forbid(unsafe_code)]`,
//! `no_std + alloc`).

#![forbid(unsafe_code)]

mod decode;
mod write;

use alloc::vec::Vec;
use core::fmt;

use crate::host::IoError;
use crate::model::facts::TreeFacts;
use crate::model::{ParseError, SourceError, SourceErrorKind, TreeTape};

pub use decode::{
    parse, parse_stream, parse_stream_with_options, parse_with_options, validate,
    validate_with_options,
};
#[cfg(feature = "__columnar")]
pub use write::scalar_to_bytes;
pub use write::{MsgPackWriteOptions, MsgPackWriter, to_bytes, to_bytes_with_options};

/// Default maximum container nesting depth for MessagePack decoding.
pub const DEFAULT_MAX_DEPTH: usize = 256;
/// Default maximum byte allocation limit for MessagePack decoding (`256 MiB`).
pub const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Configuration limits for MessagePack decoding and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsgPackOptions {
    /// Maximum nested array/map depth (default `256`).
    pub max_depth: usize,
    /// Maximum decoded payload byte cap (default `256 MiB`).
    pub max_bytes: usize,
    /// Enforce strict RFC 3629 UTF-8 on `fixstr`/`str8`/`str16`/`str32` (default `true`).
    pub strict_utf8: bool,
    /// Validate MessagePack timestamp extension (`ext -1`, 32/64/96-bit; default `true`).
    pub validate_timestamps: bool,
}

impl Default for MsgPackOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_bytes: DEFAULT_MAX_BYTES,
            strict_utf8: true,
            validate_timestamps: true,
        }
    }
}

/// Parsed MessagePack document pairing a preorder [`TreeTape`] with its [`TreeFacts`].
#[derive(Debug, Clone)]
pub struct MsgPackDocument<'src> {
    /// Flat 16-byte preorder node tape borrowing `src` zero-copy.
    pub tape: TreeTape<'src>,
    /// Semantic side-table recording [`crate::model::facts::FactKind::MsgPackExt`] entries.
    pub facts: TreeFacts,
}

/// Error returned while validating, decoding, or encoding MessagePack data.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MsgPackError {
    /// Input contained no MessagePack objects.
    Empty,
    /// Unexpected bytes remained after the root MessagePack item.
    TrailingBytes(u64),
    /// Reached end of input before a header, payload, or container completed.
    UnexpectedEof(u64),
    /// Encountered permanently reserved MessagePack prefix byte `0xC1`.
    ReservedByte(u64),
    /// Invalid UTF-8 inside a MessagePack `str` payload.
    InvalidUtf8(u64),
    /// MessagePack timestamp `ext -1` had an invalid length (must be 4, 8, or 12 bytes) or
    /// nanosecond field `> 999_999_999`.
    InvalidTimestamp(u64),
    /// Container nesting depth exceeded `max_depth`.
    DepthExceeded(u64),
    /// Declared length exceeded remaining input or `max_bytes`, or allocation failed.
    LimitExceeded(u64),
    /// Underlying tape builder error.
    Parse(ParseError),
    /// Underlying host I/O failure.
    Io(IoError),
}

impl fmt::Display for MsgPackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("empty MessagePack input"),
            Self::TrailingBytes(o) => write!(f, "trailing MessagePack bytes at offset {o}"),
            Self::UnexpectedEof(o) => {
                write!(f, "unexpected end of MessagePack input at offset {o}")
            }
            Self::ReservedByte(o) => {
                write!(f, "reserved MessagePack byte 0xC1 at offset {o}")
            }
            Self::InvalidUtf8(o) => {
                write!(f, "invalid UTF-8 in MessagePack string at offset {o}")
            }
            Self::InvalidTimestamp(o) => {
                write!(f, "invalid MessagePack ext -1 timestamp at offset {o}")
            }
            Self::DepthExceeded(o) => write!(f, "MessagePack nesting depth exceeded at offset {o}"),
            Self::LimitExceeded(o) => {
                write!(f, "MessagePack size/memory limit exceeded at offset {o}")
            }
            Self::Parse(e) => write!(f, "MessagePack tape build error: {e}"),
            Self::Io(e) => write!(f, "MessagePack I/O error: {e}"),
        }
    }
}

impl core::error::Error for MsgPackError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Parse(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ParseError> for MsgPackError {
    #[inline]
    fn from(e: ParseError) -> Self {
        Self::Parse(e)
    }
}

impl From<IoError> for MsgPackError {
    #[inline]
    fn from(e: IoError) -> Self {
        Self::Io(e)
    }
}

impl From<MsgPackError> for SourceError {
    fn from(err: MsgPackError) -> Self {
        let kind = match &err {
            MsgPackError::Io(e) => SourceErrorKind::Io(*e),
            MsgPackError::LimitExceeded(_) => SourceErrorKind::OutOfMemory,
            _ => SourceErrorKind::Corrupt,
        };
        Self::new("msgpack", kind, alloc::format!("{err}"))
    }
}

/// Decodes a MessagePack Timestamp (`ext -1`) payload (4, 8, or 12 big-endian bytes) into
/// `(epoch_seconds, nanoseconds)` while validating `nsec <= 999_999_999`.
#[inline]
pub fn decode_timestamp(payload: &[u8]) -> Result<(i64, u32), MsgPackError> {
    match payload.len() {
        4 => {
            let sec = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok((i64::from(sec), 0))
        }
        8 => {
            let data64 = u64::from_be_bytes([
                payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
                payload[7],
            ]);
            let nsec = (data64 >> 34) as u32;
            if nsec > 999_999_999 {
                return Err(MsgPackError::InvalidTimestamp(0));
            }
            let sec = (data64 & 0x0000_0003_FFFF_FFFF) as i64;
            Ok((sec, nsec))
        }
        12 => {
            let nsec = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            if nsec > 999_999_999 {
                return Err(MsgPackError::InvalidTimestamp(0));
            }
            let sec = i64::from_be_bytes([
                payload[4],
                payload[5],
                payload[6],
                payload[7],
                payload[8],
                payload[9],
                payload[10],
                payload[11],
            ]);
            Ok((sec, nsec))
        }
        _ => Err(MsgPackError::InvalidTimestamp(0)),
    }
}

/// Encodes `(epoch_seconds, nanoseconds)` into its shortest canonical MessagePack Timestamp
/// (`ext -1`: `fixext4`, `fixext8`, or `ext8(12)`) wire representation.
#[inline]
pub fn encode_timestamp(sec: i64, nsec: u32, out: &mut Vec<u8>) {
    let nsec = nsec.min(999_999_999);
    if sec >= 0 && sec <= i64::from(u32::MAX) && nsec == 0 {
        // timestamp 32: fixext 4 (`0xD6`, type `-1`)
        out.extend_from_slice(&[0xD6, 0xFF]);
        out.extend_from_slice(&(sec as u32).to_be_bytes());
    } else if sec >= 0 && (sec as u64) <= 0x0000_0003_FFFF_FFFF {
        // timestamp 64: fixext 8 (`0xD7`, type `-1`)
        let data64 = (u64::from(nsec) << 34) | (sec as u64);
        out.extend_from_slice(&[0xD7, 0xFF]);
        out.extend_from_slice(&data64.to_be_bytes());
    } else {
        // timestamp 96: ext 8 (`0xC7`, len `12`, type `-1`)
        out.extend_from_slice(&[0xC7, 12, 0xFF]);
        out.extend_from_slice(&nsec.to_be_bytes());
        out.extend_from_slice(&sec.to_be_bytes());
    }
}

/// Converts `(sec, nsec)` into `(ticks: i64, unit_code: u32, tz_id: u16)` for `Timestamp64`.
#[inline]
pub(crate) fn timestamp_to_node_parts(sec: i64, nsec: u32) -> (i64, u32, u16) {
    let total_ns = i128::from(sec) * 1_000_000_000 + i128::from(nsec);
    if let Ok(ns) = i64::try_from(total_ns) {
        return (ns, 3, 1);
    }
    let total_us = i128::from(sec) * 1_000_000 + i128::from(nsec / 1_000);
    if let Ok(us) = i64::try_from(total_us) {
        return (us, 2, 1);
    }
    (sec, 0, 1)
}
