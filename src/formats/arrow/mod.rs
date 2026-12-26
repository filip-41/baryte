//! Zero-dependency Apache Arrow IPC File & Stream reader and streaming `O(batch)` writer
//! (`#![forbid(unsafe_code)]`, `no_std + alloc`, zero `arrow-rs`/`flatbuffers` dependencies).

#![forbid(unsafe_code)]

mod compress;
mod flatbuf;
mod read;
mod schema;
mod write;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::host::IoError;
use crate::io::compress::{CompressError, DEFAULT_MAX_DECOMPRESSED_BYTES};
use crate::model::columnar::{LogicalType, TimeUnit, TimezoneTable};
use crate::model::{SourceError, SourceErrorKind};

pub use crate::model::columnar::TimezoneTable as ArrowTimezoneTable;
pub use read::{
    ArrowFileSource, ArrowReadOptions, ArrowStreamReader, read_arrow_file, read_arrow_stream,
};
#[doc(hidden)]
pub use read::{ArrowMorsel, ArrowWorkerState};
pub use write::{ArrowBatchWriter, ArrowWriteOptions, write_arrow_file, write_arrow_stream};

/// Arrow IPC File leading/trailing magic bytes (`"ARROW1"`).
pub(crate) const ARROW_MAGIC: &[u8; 6] = b"ARROW1";
/// Arrow IPC encapsulated message continuation marker (`0xFFFFFFFF`).
const IPC_CONTINUATION: u32 = 0xFFFF_FFFF;
/// Default maximum decompressed Arrow IPC buffer size (`256 MiB`).
const DEFAULT_MAX_BUFFER_BYTES: usize = DEFAULT_MAX_DECOMPRESSED_BYTES;

#[inline]
pub(crate) fn ensure(cond: bool, msg: &'static str) -> Result<(), ArrowError> {
    if cond {
        Ok(())
    } else {
        Err(ArrowError::Corrupt(msg))
    }
}

/// Wire framing mode for Arrow IPC serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArrowFormat {
    /// Random-access Arrow IPC File format (`ARROW1\0\0 ... Footer + len + ARROW1`).
    #[default]
    File,
    /// Sequential Arrow IPC Stream format (encapsulated messages + EOS).
    Stream,
}

/// Optional Arrow IPC RecordBatch body compression codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArrowCompression {
    /// Uncompressed buffers (zero-copy friendly).
    #[default]
    None,
    /// Arrow `LZ4_FRAME` body compression (`codec = 0`, reusing `crate::io::compress` LZ4).
    Lz4Frame,
    /// Arrow `ZSTD` body compression (`codec = 1`, reusing `crate::io::compress` Zstd).
    Zstd,
}

/// Arrow IPC field data type supported by the zero-dependency reader and writer.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArrowType {
    /// Always-null column (`Null`).
    Null,
    /// Bit-packed boolean (`Bool`).
    Bool,
    /// Signed 8-bit integer.
    Int8,
    /// Signed 16-bit integer.
    Int16,
    /// Signed 32-bit integer.
    Int32,
    /// Signed 64-bit integer.
    Int64,
    /// Unsigned 8-bit integer.
    UInt8,
    /// Unsigned 16-bit integer.
    UInt16,
    /// Unsigned 32-bit integer.
    UInt32,
    /// Unsigned 64-bit integer.
    UInt64,
    /// IEEE-754 32-bit float.
    Float32,
    /// IEEE-754 64-bit float.
    Float64,
    /// 32-bit offset UTF-8 string (`Utf8`).
    Utf8,
    /// 64-bit offset UTF-8 string (`LargeUtf8`).
    LargeUtf8,
    /// Arrow 1.4 16-byte view UTF-8 string (`Utf8View`).
    Utf8View,
    /// 32-bit offset binary (`Binary`).
    Binary,
    /// 64-bit offset binary (`LargeBinary`).
    LargeBinary,
    /// Arrow 1.4 16-byte view binary (`BinaryView`).
    BinaryView,
    /// 32-bit days since Unix epoch (`Date32`).
    Date32,
    /// 64-bit timestamp ticks with unit and optional timezone string.
    Timestamp {
        /// Tick resolution unit.
        unit: TimeUnit,
        /// Optional timezone string (e.g. `"UTC"`).
        timezone: Option<String>,
    },
    /// 128-bit fixed-scale decimal (`Decimal128`).
    Decimal128 {
        /// Decimal precision (`1..=38`).
        precision: u8,
        /// Decimal scale.
        scale: i8,
    },
    /// Variable-length 32-bit offset list (`List`).
    List(Box<ArrowField>),
    /// Fixed-schema nested struct (`Struct`).
    Struct(Vec<ArrowField>),
    /// Canonical `arrow.parquet.variant` extension (`struct<metadata, value>` of binary/view).
    Variant(Vec<ArrowField>),
}

/// Dictionary encoding descriptor attached to an [`ArrowField`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowDictEncoding {
    /// Schema-unique dictionary identifier.
    pub id: i64,
    /// Index integer bit width (`8`, `16`, `32`, or `64`; default `32`).
    pub index_bit_width: i32,
    /// Whether dictionary indices are signed (default `true`).
    pub index_signed: bool,
    /// Whether dictionary values are ordered.
    pub is_ordered: bool,
}

/// Single named column field in an [`ArrowSchema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowField {
    /// Column name.
    pub name: String,
    /// Arrow wire data type (value type when `dictionary` is `Some`).
    pub data_type: ArrowType,
    /// Whether nulls are permitted.
    pub nullable: bool,
    /// Optional dictionary encoding metadata.
    pub dictionary: Option<ArrowDictEncoding>,
}

impl ArrowField {
    /// Maps this Arrow field to stury's columnar [`LogicalType`].
    #[must_use]
    pub fn logical_type(&self) -> LogicalType {
        let base = self.data_type.logical_type();
        self.wrap_dict_logical_type(base)
    }

    /// Maps this Arrow field to stury's columnar [`LogicalType`], interning any named timestamp
    /// timezones into `tzs` (`0` = naive, `1` = `"UTC"`, `>= 2` = index in `tzs`).
    #[must_use]
    pub fn logical_type_with_tz(&self, tzs: &mut TimezoneTable) -> LogicalType {
        let base = self.data_type.logical_type_with_tz(tzs);
        self.wrap_dict_logical_type(base)
    }

    #[must_use]
    pub(crate) fn logical_type_with_tz_lookup(&self, tzs: &TimezoneTable) -> LogicalType {
        let base = self.data_type.logical_type_with_tz_lookup(tzs);
        self.wrap_dict_logical_type(base)
    }

    #[inline]
    fn wrap_dict_logical_type(&self, base: LogicalType) -> LogicalType {
        match &self.dictionary {
            Some(d) => LogicalType::Dict {
                key_bits: if d.index_bit_width <= 16 { 16 } else { 32 },
                value_type: Box::new(base),
            },
            None => base,
        }
    }
}

impl ArrowType {
    /// Maps this [`ArrowType`] to stury's columnar [`LogicalType`] (mapping any non-empty
    /// timezone string to `tz_id = 1`; use [`Self::logical_type_with_tz`] to preserve named
    /// timezones).
    #[must_use]
    pub fn logical_type(&self) -> LogicalType {
        self.map_logical_type(&mut |tz| u16::from(tz.is_some_and(|s| !s.is_empty())))
    }

    /// Maps this [`ArrowType`] to stury's columnar [`LogicalType`], interning named timestamp
    /// timezones into `tzs` (`0` = naive, `1` = `"UTC"`, `>= 2` = custom zone index).
    #[must_use]
    pub fn logical_type_with_tz(&self, tzs: &mut TimezoneTable) -> LogicalType {
        self.map_logical_type(&mut |tz| tzs.intern(tz))
    }

    #[must_use]
    pub(crate) fn logical_type_with_tz_lookup(&self, tzs: &TimezoneTable) -> LogicalType {
        self.map_logical_type(&mut |tz| {
            tzs.lookup(tz)
                .unwrap_or_else(|| u16::from(tz.is_some_and(|s| !s.is_empty())))
        })
    }

    fn map_logical_type(&self, tz_map: &mut impl FnMut(Option<&str>) -> u16) -> LogicalType {
        match self {
            Self::Null => LogicalType::Null,
            Self::Bool => LogicalType::Bool,
            Self::Int8 | Self::Int16 | Self::Int32 => LogicalType::Int32,
            Self::Int64 => LogicalType::Int64,
            Self::UInt8 | Self::UInt16 | Self::UInt32 | Self::UInt64 => LogicalType::UInt64,
            Self::Float32 | Self::Float64 => LogicalType::Float64,
            Self::Utf8 | Self::LargeUtf8 | Self::Utf8View => LogicalType::Utf8,
            Self::Binary | Self::LargeBinary | Self::BinaryView => LogicalType::Binary,
            Self::Date32 => LogicalType::Date32,
            Self::Timestamp { unit, timezone } => LogicalType::Timestamp64 {
                unit: *unit,
                tz_id: tz_map(timezone.as_deref()),
            },
            Self::Decimal128 { precision, scale } => LogicalType::Decimal {
                precision: *precision,
                scale: *scale,
            },
            Self::List(c) => {
                let inner = c.data_type.map_logical_type(tz_map);
                LogicalType::List(Box::new(c.wrap_dict_logical_type(inner)))
            }
            Self::Struct(cs) => LogicalType::Struct(
                cs.iter()
                    .map(|c| {
                        let inner = c.data_type.map_logical_type(tz_map);
                        (
                            c.name.clone().into_boxed_str(),
                            c.wrap_dict_logical_type(inner),
                        )
                    })
                    .collect(),
            ),
            Self::Variant(_) => LogicalType::Variant,
        }
    }
}

/// Top-level Arrow IPC schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowSchema {
    /// Top-level columns in schema order.
    pub fields: Vec<ArrowField>,
    /// `true` when source schema declares big-endian buffers.
    pub big_endian: bool,
}

impl ArrowSchema {
    /// Returns column names in schema order.
    #[must_use]
    pub fn column_names(&self) -> Vec<String> {
        self.fields.iter().map(|f| f.name.clone()).collect()
    }

    /// Returns the interned [`TimezoneTable`] collecting all named timestamp timezones in schema
    /// order (`0` = naive, `1` = `"UTC"`, `>= 2` = custom zone index).
    #[must_use]
    pub fn timezone_table(&self) -> TimezoneTable {
        self.logical_types_with_tz().1
    }

    /// Returns columnar [`LogicalType`]s in schema order together with their interned
    /// [`TimezoneTable`].
    #[must_use]
    pub fn logical_types_with_tz(&self) -> (Vec<LogicalType>, TimezoneTable) {
        let mut tzs = TimezoneTable::new();
        let types = self
            .fields
            .iter()
            .map(|f| f.logical_type_with_tz(&mut tzs))
            .collect();
        (types, tzs)
    }

    /// Returns columnar [`LogicalType`]s in schema order with named timestamp timezones interned
    /// consistently with [`Self::timezone_table`].
    #[must_use]
    pub fn logical_types(&self) -> Vec<LogicalType> {
        self.logical_types_with_tz().0
    }
}

/// Error returned while opening, decoding, or writing Arrow IPC files or streams.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArrowError {
    /// Underlying [`crate::host::ReadAt`], [`crate::host::ByteRead`], or [`crate::host::ByteWrite`] error.
    Io(IoError),
    /// Decompression or compression failure.
    Compress(CompressError),
    /// Malformed or out-of-bounds FlatBuffers metadata, magic, framing, or column buffers.
    Corrupt(&'static str),
    /// Valid Arrow IPC feature outside the supported subset.
    Unsupported(&'static str),
    /// Caller passed an invalid argument (e.g. out-of-bounds projection column index).
    InvalidArgument(&'static str),
    /// Allocation failed or buffer exceeded memory/decompression cap.
    OutOfMemory,
    /// Operation cancelled cooperatively via [`crate::host::CancelToken`].
    Cancelled,
}

impl fmt::Display for ArrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "arrow IPC I/O error: {e}"),
            Self::Compress(e) => write!(f, "arrow IPC compression error: {e}"),
            Self::Corrupt(m) => write!(f, "corrupt arrow IPC data: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported arrow IPC feature: {m}"),
            Self::InvalidArgument(m) => write!(f, "invalid arrow IPC argument: {m}"),
            Self::OutOfMemory => f.write_str("arrow IPC allocation failed or exceeded limit"),
            Self::Cancelled => f.write_str("arrow IPC operation cancelled"),
        }
    }
}

impl core::error::Error for ArrowError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Compress(e) => Some(e),
            _ => None,
        }
    }
}

impl From<IoError> for ArrowError {
    #[inline]
    fn from(e: IoError) -> Self {
        if matches!(e, IoError::OutOfMemory) {
            Self::OutOfMemory
        } else {
            Self::Io(e)
        }
    }
}

impl From<CompressError> for ArrowError {
    #[inline]
    fn from(e: CompressError) -> Self {
        if matches!(e, CompressError::OutOfMemory) {
            Self::OutOfMemory
        } else {
            Self::Compress(e)
        }
    }
}

impl From<ArrowError> for SourceError {
    fn from(err: ArrowError) -> Self {
        let kind = match &err {
            ArrowError::Cancelled => SourceErrorKind::Cancelled,
            ArrowError::OutOfMemory => SourceErrorKind::OutOfMemory,
            ArrowError::Io(e) => SourceErrorKind::Io(*e),
            ArrowError::InvalidArgument(_) => SourceErrorKind::InvalidArgument,
            ArrowError::Unsupported(_) => SourceErrorKind::Unsupported,
            ArrowError::Corrupt(_) | ArrowError::Compress(_) => SourceErrorKind::Corrupt,
        };
        Self::new("arrow", kind, alloc::format!("{err}"))
    }
}
