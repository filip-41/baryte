//! Minimal hand-written Apache Thrift Compact Protocol reader for Parquet metadata.
//!
//! Guards every list, string, and binary allocation against remaining input bytes and uses
//! `try_reserve_exact` so malformed headers cannot trigger pre-allocation OOM bombs.

use alloc::string::String;
use alloc::vec::Vec;

use super::ParquetError;

/// Maximum nested Thrift struct/container depth while skipping unknown fields.
const MAX_THRIFT_DEPTH: usize = 64;

/// Parquet physical storage type (`parquet.thrift` `Type` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum PhysicalType {
    /// 1-bit boolean value.
    Boolean = 0,
    /// 32-bit signed little-endian integer.
    Int32 = 1,
    /// 64-bit signed little-endian integer.
    Int64 = 2,
    /// Legacy 96-bit timestamp integer.
    Int96 = 3,
    /// 32-bit IEEE-754 float.
    Float = 4,
    /// 64-bit IEEE-754 double.
    Double = 5,
    /// Variable-length byte array.
    ByteArray = 6,
    /// Fixed-length byte array (`SchemaElement::type_length`).
    FixedLenByteArray = 7,
}

impl PhysicalType {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Boolean),
            1 => Ok(Self::Int32),
            2 => Ok(Self::Int64),
            3 => Ok(Self::Int96),
            4 => Ok(Self::Float),
            5 => Ok(Self::Double),
            6 => Ok(Self::ByteArray),
            7 => Ok(Self::FixedLenByteArray),
            _ => Err(ParquetError::Corrupt("unknown Parquet PhysicalType")),
        }
    }
}

/// Parquet field repetition type (`FieldRepetitionType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum RepetitionType {
    Required = 0,
    Optional = 1,
    Repeated = 2,
}

impl RepetitionType {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Required),
            1 => Ok(Self::Optional),
            2 => Ok(Self::Repeated),
            _ => Err(ParquetError::Corrupt("unknown FieldRepetitionType")),
        }
    }
}

/// Parquet page value encoding (`Encoding` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Encoding {
    /// Plain uncompressed values.
    Plain = 0,
    /// Legacy dictionary encoding (equivalent to `RleDictionary` for data pages).
    PlainDictionary = 2,
    /// Hybrid RLE / bit-packed encoding.
    Rle = 3,
    /// Legacy bit-packed encoding.
    BitPacked = 4,
    /// Delta binary packed integer encoding.
    DeltaBinaryPacked = 5,
    /// Delta-packed lengths followed by raw byte array values.
    DeltaLengthByteArray = 6,
    /// Incremental prefix-encoded byte arrays.
    DeltaByteArray = 7,
    /// Dictionary indices encoded with Hybrid RLE / bit-packing.
    RleDictionary = 8,
    /// Byte stream split floating-point/integer encoding.
    ByteStreamSplit = 9,
}

impl Encoding {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Plain),
            2 => Ok(Self::PlainDictionary),
            3 => Ok(Self::Rle),
            4 => Ok(Self::BitPacked),
            5 => Ok(Self::DeltaBinaryPacked),
            6 => Ok(Self::DeltaLengthByteArray),
            7 => Ok(Self::DeltaByteArray),
            8 => Ok(Self::RleDictionary),
            9 => Ok(Self::ByteStreamSplit),
            _ => Err(ParquetError::Unsupported("unknown Parquet Encoding")),
        }
    }
}

/// Parquet page compression codec (`CompressionCodec` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum CompressionCodec {
    /// Uncompressed page bytes.
    Uncompressed = 0,
    /// Snappy raw block format.
    Snappy = 1,
    /// RFC 1952 Gzip format.
    Gzip = 2,
    /// LZO compression (unsupported).
    Lzo = 3,
    /// Brotli compression (unsupported).
    Brotli = 4,
    /// Deprecated Hadoop LZ4 framing (unsupported).
    Lz4 = 5,
    /// Zstandard frame format.
    Zstd = 6,
    /// Raw LZ4 block format.
    Lz4Raw = 7,
}

impl CompressionCodec {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Uncompressed),
            1 => Ok(Self::Snappy),
            2 => Ok(Self::Gzip),
            3 => Ok(Self::Lzo),
            4 => Ok(Self::Brotli),
            5 => Ok(Self::Lz4),
            6 => Ok(Self::Zstd),
            7 => Ok(Self::Lz4Raw),
            _ => Err(ParquetError::Unsupported("unknown CompressionCodec")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum PageType {
    DataPage = 0,
    IndexPage = 1,
    DictionaryPage = 2,
    DataPageV2 = 3,
}

impl PageType {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::DataPage),
            1 => Ok(Self::IndexPage),
            2 => Ok(Self::DictionaryPage),
            3 => Ok(Self::DataPageV2),
            _ => Err(ParquetError::Corrupt("unknown PageType")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParquetTimeUnit {
    Millis,
    Micros,
    Nanos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParquetLogicalType {
    String,
    Decimal {
        scale: i32,
        precision: i32,
    },
    Date,
    Timestamp {
        is_adjusted_to_utc: bool,
        unit: ParquetTimeUnit,
    },
    Integer {
        bit_width: i8,
        is_signed: bool,
    },
    Unknown,
    Json,
    Uuid,
    Other,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct FileMetaData {
    pub(crate) schema: Vec<SchemaElement>,
    pub(crate) num_rows: i64,
    pub(crate) row_groups: Vec<RowGroup>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SchemaElement {
    pub(crate) physical_type: Option<PhysicalType>,
    pub(crate) type_length: Option<i32>,
    pub(crate) repetition_type: Option<RepetitionType>,
    pub(crate) name: String,
    pub(crate) num_children: Option<i32>,
    pub(crate) converted_type: Option<i32>,
    pub(crate) scale: Option<i32>,
    pub(crate) precision: Option<i32>,
    pub(crate) logical_type: Option<ParquetLogicalType>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct RowGroup {
    pub(crate) columns: Vec<ColumnChunk>,
    pub(crate) num_rows: i64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ColumnChunk {
    pub(crate) file_path: Option<String>,
    pub(crate) meta_data: Option<ColumnMetaData>,
    pub(crate) offset_index_offset: Option<i64>,
    pub(crate) offset_index_length: Option<i32>,
    pub(crate) column_index_offset: Option<i64>,
    pub(crate) column_index_length: Option<i32>,
}

#[derive(Debug, Clone)]
pub(crate) struct ColumnMetaData {
    pub(crate) physical_type: PhysicalType,
    pub(crate) codec: CompressionCodec,
    pub(crate) total_compressed_size: i64,
    pub(crate) data_page_offset: i64,
    pub(crate) dictionary_page_offset: Option<i64>,
    pub(crate) statistics: Option<Statistics>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Statistics {
    pub(crate) max: Option<Vec<u8>>,
    pub(crate) min: Option<Vec<u8>>,
    pub(crate) null_count: Option<i64>,
    pub(crate) max_value: Option<Vec<u8>>,
    pub(crate) min_value: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub(crate) struct PageHeader {
    pub(crate) page_type: PageType,
    pub(crate) uncompressed_page_size: i32,
    pub(crate) compressed_page_size: i32,
    pub(crate) data_page_header: Option<DataPageHeader>,
    pub(crate) dictionary_page_header: Option<DictionaryPageHeader>,
    pub(crate) data_page_header_v2: Option<DataPageHeaderV2>,
}

#[derive(Debug, Clone)]
pub(crate) struct DataPageHeader {
    pub(crate) num_values: i32,
    pub(crate) encoding: Encoding,
    pub(crate) definition_level_encoding: Encoding,
}

#[derive(Debug, Clone)]
pub(crate) struct DataPageHeaderV2 {
    pub(crate) num_values: i32,
    pub(crate) num_nulls: i32,
    pub(crate) num_rows: i32,
    pub(crate) encoding: Encoding,
    pub(crate) definition_levels_byte_length: i32,
    pub(crate) repetition_levels_byte_length: i32,
    pub(crate) is_compressed: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct DictionaryPageHeader {
    pub(crate) num_values: i32,
    pub(crate) encoding: Encoding,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ColumnIndex {
    pub(crate) null_pages: Vec<bool>,
    pub(crate) min_values: Vec<Vec<u8>>,
    pub(crate) max_values: Vec<Vec<u8>>,
    pub(crate) null_counts: Option<Vec<i64>>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct OffsetIndex {
    pub(crate) page_locations: Vec<PageLocation>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PageLocation {
    pub(crate) offset: i64,
    pub(crate) compressed_page_size: i32,
    pub(crate) first_row_index: i64,
}

// Compact protocol wire type IDs.
const CT_BOOL_TRUE: u8 = 1;
const CT_BOOL_FALSE: u8 = 2;
const CT_BYTE: u8 = 3;
const CT_I16: u8 = 4;
const CT_I32: u8 = 5;
const CT_I64: u8 = 6;
const CT_DOUBLE: u8 = 7;
const CT_BINARY: u8 = 8;
const CT_LIST: u8 = 9;
const CT_SET: u8 = 10;
const CT_MAP: u8 = 11;
const CT_STRUCT: u8 = 12;
const CT_UUID: u8 = 13;

/// Cursor over a Thrift Compact Protocol byte buffer.
pub(crate) struct CompactReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CompactReader<'a> {
    #[inline]
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub(crate) const fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    pub(crate) const fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, ParquetError> {
        let &b = self
            .buf
            .get(self.pos)
            .ok_or(ParquetError::Corrupt("unexpected EOF in Thrift stream"))?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], ParquetError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(ParquetError::Corrupt("Thrift length overflow"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(ParquetError::Corrupt("unexpected EOF in Thrift payload"))?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub(crate) fn read_varint_u64(&mut self) -> Result<u64, ParquetError> {
        super::read_uleb128_u64(self.buf, &mut self.pos)
    }

    #[inline]
    pub(crate) fn read_varint_u32(&mut self) -> Result<u32, ParquetError> {
        u32::try_from(self.read_varint_u64()?)
            .map_err(|_| ParquetError::Corrupt("Thrift varint32 overflow"))
    }

    #[inline]
    pub(crate) fn read_zigzag_i16(&mut self) -> Result<i16, ParquetError> {
        i16::try_from(self.read_zigzag_i32()?)
            .map_err(|_| ParquetError::Corrupt("Thrift i16 overflow"))
    }

    #[inline]
    pub(crate) fn read_zigzag_i32(&mut self) -> Result<i32, ParquetError> {
        super::read_zigzag_i32(self.buf, &mut self.pos)
    }

    #[inline]
    pub(crate) fn read_zigzag_i64(&mut self) -> Result<i64, ParquetError> {
        super::read_zigzag_i64(self.buf, &mut self.pos)
    }

    fn read_field_header(
        &mut self,
        last_field_id: &mut i16,
    ) -> Result<Option<(i16, u8)>, ParquetError> {
        let b = self.read_u8()?;
        if b == 0 {
            return Ok(None);
        }
        let type_id = b & 0x0F;
        let delta = (b >> 4) as i16;
        let field_id = if delta != 0 {
            last_field_id
                .checked_add(delta)
                .ok_or(ParquetError::Corrupt("Thrift field id overflow"))?
        } else {
            self.read_zigzag_i16()?
        };
        *last_field_id = field_id;
        Ok(Some((field_id, type_id)))
    }

    fn read_list_header(&mut self) -> Result<(u8, usize), ParquetError> {
        let b = self.read_u8()?;
        let elem_type = b & 0x0F;
        let raw_size = b >> 4;
        let len = if raw_size == 0x0F {
            self.read_varint_u32()? as usize
        } else {
            raw_size as usize
        };
        if len > self.remaining() {
            return Err(ParquetError::Corrupt(
                "Thrift list length exceeds remaining bytes",
            ));
        }
        Ok((elem_type, len))
    }

    fn read_list<T>(
        &mut self,
        expect_ty: u8,
        mut read_elem: impl FnMut(&mut Self) -> Result<T, ParquetError>,
    ) -> Result<Vec<T>, ParquetError> {
        let (et, len) = self.read_list_header()?;
        let ok = if expect_ty == CT_BOOL_FALSE {
            et == CT_BOOL_TRUE || et == CT_BOOL_FALSE
        } else {
            et == expect_ty
        };
        if !ok {
            return Err(ParquetError::Corrupt("unexpected Thrift list element type"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len.min(4096))
            .map_err(|_| ParquetError::OutOfMemory)?;
        for _ in 0..len {
            out.push(read_elem(self)?);
        }
        Ok(out)
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, ParquetError> {
        let len = self.read_varint_u32()? as usize;
        let slice = self.read_exact(len)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len.min(4096))
            .map_err(|_| ParquetError::OutOfMemory)?;
        out.extend_from_slice(slice);
        Ok(out)
    }

    fn read_string(&mut self) -> Result<String, ParquetError> {
        String::from_utf8(self.read_bytes()?)
            .map_err(|_| ParquetError::Corrupt("invalid UTF-8 in Thrift"))
    }

    fn skip_value(
        &mut self,
        type_id: u8,
        in_container: bool,
        depth: usize,
    ) -> Result<(), ParquetError> {
        if depth >= MAX_THRIFT_DEPTH {
            return Err(ParquetError::Corrupt("Thrift nesting depth limit exceeded"));
        }
        match type_id {
            CT_BOOL_TRUE | CT_BOOL_FALSE => {
                if in_container {
                    let _ = self.read_u8()?;
                }
            }
            CT_BYTE => {
                let _ = self.read_u8()?;
            }
            CT_I16 | CT_I32 | CT_I64 => {
                let _ = self.read_varint_u64()?;
            }
            CT_DOUBLE => {
                let _ = self.read_exact(8)?;
            }
            CT_BINARY => {
                let len = self.read_varint_u32()? as usize;
                let _ = self.read_exact(len)?;
            }
            CT_LIST | CT_SET => {
                let (et, len) = self.read_list_header()?;
                for _ in 0..len {
                    self.skip_value(et, true, depth + 1)?;
                }
            }
            CT_MAP => {
                let len = self.read_varint_u32()? as usize;
                if len > 0 {
                    if len.saturating_mul(2) > self.remaining() {
                        return Err(ParquetError::Corrupt(
                            "Thrift map length exceeds remaining bytes",
                        ));
                    }
                    let kv = self.read_u8()?;
                    for _ in 0..len {
                        self.skip_value(kv >> 4, true, depth + 1)?;
                        self.skip_value(kv & 0x0F, true, depth + 1)?;
                    }
                }
            }
            CT_STRUCT => {
                let mut last = 0i16;
                while let Some((_, ft)) = self.read_field_header(&mut last)? {
                    self.skip_value(ft, false, depth + 1)?;
                }
            }
            CT_UUID => {
                let _ = self.read_exact(16)?;
            }
            _ => return Err(ParquetError::Corrupt("unknown Thrift compact type id")),
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn read_file_metadata(&mut self) -> Result<FileMetaData, ParquetError> {
        self.read_file_metadata_projected(None, true)
    }

    /// Reads `FileMetaData`, skipping unprojected `ColumnChunk` structs (pushing empty placeholders
    /// to preserve column indexing) and skipping `Statistics` when `need_stats == false`.
    pub(crate) fn read_file_metadata_projected(
        &mut self,
        projection: Option<&[usize]>,
        need_stats: bool,
    ) -> Result<FileMetaData, ParquetError> {
        let (mut last, mut fm) = (0i16, FileMetaData::default());
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (2, CT_LIST) => fm.schema = self.read_list(CT_STRUCT, Self::read_schema_element)?,
                (3, CT_I64) => fm.num_rows = self.read_zigzag_i64()?,
                (4, CT_LIST) => {
                    fm.row_groups = self.read_list(CT_STRUCT, |r| {
                        r.read_row_group_projected(projection, need_stats)
                    })?;
                }
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(fm)
    }

    fn read_schema_element(&mut self) -> Result<SchemaElement, ParquetError> {
        let (mut last, mut s) = (0i16, SchemaElement::default());
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_I32) => {
                    s.physical_type = Some(PhysicalType::from_i32(self.read_zigzag_i32()?)?);
                }
                (2, CT_I32) => s.type_length = Some(self.read_zigzag_i32()?),
                (3, CT_I32) => {
                    s.repetition_type = Some(RepetitionType::from_i32(self.read_zigzag_i32()?)?);
                }
                (4, CT_BINARY) => s.name = self.read_string()?,
                (5, CT_I32) => s.num_children = Some(self.read_zigzag_i32()?),
                (6, CT_I32) => s.converted_type = Some(self.read_zigzag_i32()?),
                (7, CT_I32) => s.scale = Some(self.read_zigzag_i32()?),
                (8, CT_I32) => s.precision = Some(self.read_zigzag_i32()?),
                (10, CT_STRUCT) => s.logical_type = Some(self.read_logical_type()?),
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(s)
    }

    fn read_logical_type(&mut self) -> Result<ParquetLogicalType, ParquetError> {
        let (mut last, mut out) = (0i16, ParquetLogicalType::Other);
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_STRUCT) => {
                    self.skip_value(CT_STRUCT, false, 1)?;
                    out = ParquetLogicalType::String;
                }
                (5, CT_STRUCT) => {
                    let (mut dl, mut scale, mut precision) = (0i16, 0, 0);
                    while let Some((f, t)) = self.read_field_header(&mut dl)? {
                        match (f, t) {
                            (1, CT_I32) => scale = self.read_zigzag_i32()?,
                            (2, CT_I32) => precision = self.read_zigzag_i32()?,
                            _ => self.skip_value(t, false, 2)?,
                        }
                    }
                    out = ParquetLogicalType::Decimal { scale, precision };
                }
                (6, CT_STRUCT) => {
                    self.skip_value(CT_STRUCT, false, 1)?;
                    out = ParquetLogicalType::Date;
                }
                (8, CT_STRUCT) => {
                    let (mut tl, mut utc, mut unit) = (0i16, false, ParquetTimeUnit::Micros);
                    while let Some((f, t)) = self.read_field_header(&mut tl)? {
                        match (f, t) {
                            (1, CT_BOOL_TRUE | CT_BOOL_FALSE) => utc = t == CT_BOOL_TRUE,
                            (2, CT_STRUCT) => {
                                let mut ul = 0i16;
                                while let Some((uf, ut)) = self.read_field_header(&mut ul)? {
                                    self.skip_value(ut, false, 3)?;
                                    if ut == CT_STRUCT {
                                        unit = match uf {
                                            1 => ParquetTimeUnit::Millis,
                                            2 => ParquetTimeUnit::Micros,
                                            3 => ParquetTimeUnit::Nanos,
                                            _ => unit,
                                        };
                                    }
                                }
                            }
                            _ => self.skip_value(t, false, 2)?,
                        }
                    }
                    out = ParquetLogicalType::Timestamp {
                        is_adjusted_to_utc: utc,
                        unit,
                    };
                }
                (10, CT_STRUCT) => {
                    let (mut il, mut bit_width, mut is_signed) = (0i16, 32i8, true);
                    while let Some((f, t)) = self.read_field_header(&mut il)? {
                        match (f, t) {
                            (1, CT_BYTE) => bit_width = self.read_u8()? as i8,
                            (2, CT_BOOL_TRUE | CT_BOOL_FALSE) => is_signed = t == CT_BOOL_TRUE,
                            _ => self.skip_value(t, false, 2)?,
                        }
                    }
                    out = ParquetLogicalType::Integer {
                        bit_width,
                        is_signed,
                    };
                }
                (11, CT_STRUCT) => {
                    self.skip_value(CT_STRUCT, false, 1)?;
                    out = ParquetLogicalType::Unknown;
                }
                (12, CT_STRUCT) => {
                    self.skip_value(CT_STRUCT, false, 1)?;
                    out = ParquetLogicalType::Json;
                }
                (14, CT_STRUCT) => {
                    self.skip_value(CT_STRUCT, false, 1)?;
                    out = ParquetLogicalType::Uuid;
                }
                _ => self.skip_value(ft, false, 1)?,
            }
        }
        Ok(out)
    }

    fn read_row_group_projected(
        &mut self,
        projection: Option<&[usize]>,
        need_stats: bool,
    ) -> Result<RowGroup, ParquetError> {
        let (mut last, mut rg) = (0i16, RowGroup::default());
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_LIST) => {
                    let (et, len) = self.read_list_header()?;
                    if et != CT_STRUCT {
                        return Err(ParquetError::Corrupt("unexpected Thrift list element type"));
                    }
                    let mut cols = Vec::new();
                    cols.try_reserve_exact(len.min(4096))
                        .map_err(|_| ParquetError::OutOfMemory)?;
                    for col_idx in 0..len {
                        let keep = projection.is_none_or(|p| p.contains(&col_idx));
                        if keep {
                            cols.push(self.read_column_chunk_projected(need_stats)?);
                        } else {
                            self.skip_value(CT_STRUCT, true, 1)?;
                            cols.push(ColumnChunk::default());
                        }
                    }
                    rg.columns = cols;
                }
                (3, CT_I64) => rg.num_rows = self.read_zigzag_i64()?,
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(rg)
    }

    fn read_column_chunk_projected(
        &mut self,
        need_stats: bool,
    ) -> Result<ColumnChunk, ParquetError> {
        let (mut last, mut cc) = (0i16, ColumnChunk::default());
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_BINARY) => cc.file_path = Some(self.read_string()?),
                (3, CT_STRUCT) => {
                    cc.meta_data = Some(self.read_column_metadata_projected(need_stats)?)
                }
                (4, CT_I64) => cc.offset_index_offset = Some(self.read_zigzag_i64()?),
                (5, CT_I32) => cc.offset_index_length = Some(self.read_zigzag_i32()?),
                (6, CT_I64) => cc.column_index_offset = Some(self.read_zigzag_i64()?),
                (7, CT_I32) => cc.column_index_length = Some(self.read_zigzag_i32()?),
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(cc)
    }

    fn read_column_metadata_projected(
        &mut self,
        need_stats: bool,
    ) -> Result<ColumnMetaData, ParquetError> {
        let mut last = 0i16;
        let (mut physical_type, mut codec) = (None, None);
        let (mut total_compressed_size, mut data_page_offset) = (0i64, 0i64);
        let (mut dictionary_page_offset, mut statistics) = (None, None);
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_I32) => {
                    physical_type = Some(PhysicalType::from_i32(self.read_zigzag_i32()?)?);
                }
                (4, CT_I32) => codec = Some(CompressionCodec::from_i32(self.read_zigzag_i32()?)?),
                (7, CT_I64) => total_compressed_size = self.read_zigzag_i64()?,
                (9, CT_I64) => data_page_offset = self.read_zigzag_i64()?,
                (11, CT_I64) => dictionary_page_offset = Some(self.read_zigzag_i64()?),
                (12, CT_STRUCT) if need_stats => statistics = Some(self.read_statistics()?),
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(ColumnMetaData {
            physical_type: physical_type
                .ok_or(ParquetError::Corrupt("missing ColumnMetaData.type"))?,
            codec: codec.ok_or(ParquetError::Corrupt("missing ColumnMetaData.codec"))?,
            total_compressed_size,
            data_page_offset,
            dictionary_page_offset,
            statistics,
        })
    }

    fn read_statistics(&mut self) -> Result<Statistics, ParquetError> {
        let (mut last, mut stats) = (0i16, Statistics::default());
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_BINARY) => stats.max = Some(self.read_bytes()?),
                (2, CT_BINARY) => stats.min = Some(self.read_bytes()?),
                (3, CT_I64) => stats.null_count = Some(self.read_zigzag_i64()?),
                (5, CT_BINARY) => stats.max_value = Some(self.read_bytes()?),
                (6, CT_BINARY) => stats.min_value = Some(self.read_bytes()?),
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(stats)
    }

    pub(crate) fn read_page_header(&mut self) -> Result<PageHeader, ParquetError> {
        let mut last = 0i16;
        let mut page_type = None;
        let (mut uncompressed_page_size, mut compressed_page_size) = (0, 0);
        let (mut data_page_header, mut dictionary_page_header, mut data_page_header_v2) =
            (None, None, None);
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_I32) => page_type = Some(PageType::from_i32(self.read_zigzag_i32()?)?),
                (2, CT_I32) => uncompressed_page_size = self.read_zigzag_i32()?,
                (3, CT_I32) => compressed_page_size = self.read_zigzag_i32()?,
                (5, CT_STRUCT) => data_page_header = Some(self.read_data_page_header()?),
                (7, CT_STRUCT) => {
                    dictionary_page_header = Some(self.read_dictionary_page_header()?);
                }
                (8, CT_STRUCT) => data_page_header_v2 = Some(self.read_data_page_header_v2()?),
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(PageHeader {
            page_type: page_type.ok_or(ParquetError::Corrupt("missing PageHeader.type"))?,
            uncompressed_page_size,
            compressed_page_size,
            data_page_header,
            dictionary_page_header,
            data_page_header_v2,
        })
    }

    fn read_data_page_header(&mut self) -> Result<DataPageHeader, ParquetError> {
        let (mut last, mut num_values) = (0i16, 0);
        let (mut encoding, mut def_enc) = (Encoding::Plain, Encoding::Rle);
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_I32) => num_values = self.read_zigzag_i32()?,
                (2, CT_I32) => encoding = Encoding::from_i32(self.read_zigzag_i32()?)?,
                (3, CT_I32) => def_enc = Encoding::from_i32(self.read_zigzag_i32()?)?,
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(DataPageHeader {
            num_values,
            encoding,
            definition_level_encoding: def_enc,
        })
    }

    fn read_data_page_header_v2(&mut self) -> Result<DataPageHeaderV2, ParquetError> {
        let mut last = 0i16;
        let (mut num_values, mut num_nulls, mut num_rows) = (0, 0, 0);
        let mut encoding = Encoding::Plain;
        let (mut def_len, mut rep_len) = (0, 0);
        let mut is_compressed = true; // Defaults to true when omitted per parquet.thrift.
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_I32) => num_values = self.read_zigzag_i32()?,
                (2, CT_I32) => num_nulls = self.read_zigzag_i32()?,
                (3, CT_I32) => num_rows = self.read_zigzag_i32()?,
                (4, CT_I32) => encoding = Encoding::from_i32(self.read_zigzag_i32()?)?,
                (5, CT_I32) => def_len = self.read_zigzag_i32()?,
                (6, CT_I32) => rep_len = self.read_zigzag_i32()?,
                (7, CT_BOOL_TRUE | CT_BOOL_FALSE) => is_compressed = ft == CT_BOOL_TRUE,
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(DataPageHeaderV2 {
            num_values,
            num_nulls,
            num_rows,
            encoding,
            definition_levels_byte_length: def_len,
            repetition_levels_byte_length: rep_len,
            is_compressed,
        })
    }

    fn read_dictionary_page_header(&mut self) -> Result<DictionaryPageHeader, ParquetError> {
        let (mut last, mut num_values, mut encoding) = (0i16, 0, Encoding::Plain);
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_I32) => num_values = self.read_zigzag_i32()?,
                (2, CT_I32) => encoding = Encoding::from_i32(self.read_zigzag_i32()?)?,
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(DictionaryPageHeader {
            num_values,
            encoding,
        })
    }

    pub(crate) fn read_column_index(&mut self) -> Result<ColumnIndex, ParquetError> {
        let (mut last, mut ci) = (0i16, ColumnIndex::default());
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_LIST) => {
                    ci.null_pages =
                        self.read_list(CT_BOOL_FALSE, |r| Ok(r.read_u8()? == CT_BOOL_TRUE))?;
                }
                (2, CT_LIST) => ci.min_values = self.read_list(CT_BINARY, Self::read_bytes)?,
                (3, CT_LIST) => ci.max_values = self.read_list(CT_BINARY, Self::read_bytes)?,
                (5, CT_LIST) => {
                    ci.null_counts = Some(self.read_list(CT_I64, Self::read_zigzag_i64)?);
                }
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(ci)
    }

    pub(crate) fn read_offset_index(&mut self) -> Result<OffsetIndex, ParquetError> {
        let (mut last, mut oi) = (0i16, OffsetIndex::default());
        while let Some((fid, ft)) = self.read_field_header(&mut last)? {
            match (fid, ft) {
                (1, CT_LIST) => {
                    oi.page_locations = self.read_list(CT_STRUCT, |r| {
                        let (mut pl, mut loc) = (0i16, PageLocation::default());
                        while let Some((f, t)) = r.read_field_header(&mut pl)? {
                            match (f, t) {
                                (1, CT_I64) => loc.offset = r.read_zigzag_i64()?,
                                (2, CT_I32) => loc.compressed_page_size = r.read_zigzag_i32()?,
                                (3, CT_I64) => loc.first_row_index = r.read_zigzag_i64()?,
                                _ => r.skip_value(t, false, 1)?,
                            }
                        }
                        Ok(loc)
                    })?;
                }
                _ => self.skip_value(ft, false, 0)?,
            }
        }
        Ok(oi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn encode_zigzag_i64(v: i64, out: &mut Vec<u8>) {
        encode_varint(((v << 1) ^ (v >> 63)) as u64, out);
    }

    #[test]
    fn varint_and_zigzag_roundtrip() {
        let vals = [
            0i64,
            1,
            -1,
            2,
            -2,
            127,
            -128,
            65535,
            -65536,
            i64::MAX,
            i64::MIN,
        ];
        let mut buf = Vec::new();
        for &v in &vals {
            encode_zigzag_i64(v, &mut buf);
        }
        let mut r = CompactReader::new(&buf);
        for &v in &vals {
            assert_eq!(r.read_zigzag_i64().unwrap(), v);
        }
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn pre_allocation_bomb_rejected() {
        let mut buf = vec![(2 << 4) | CT_LIST, (0x0F << 4) | CT_STRUCT];
        encode_varint(1_000_000_000, &mut buf);
        buf.push(0);
        assert!(matches!(
            CompactReader::new(&buf).read_file_metadata(),
            Err(ParquetError::Corrupt(_))
        ));

        let mut sbuf = vec![(1 << 4) | CT_BINARY];
        encode_varint(500_000_000, &mut sbuf);
        assert!(matches!(
            CompactReader::new(&sbuf).read_page_header(),
            Err(ParquetError::Corrupt(_))
        ));
    }

    #[test]
    fn nesting_depth_bomb_rejected() {
        let buf = vec![(9 << 4) | CT_STRUCT; 80];
        assert!(matches!(
            CompactReader::new(&buf).read_page_header(),
            Err(ParquetError::Corrupt(_))
        ));
    }

    #[test]
    fn decode_offset_and_column_index() {
        let mut buf = vec![(1 << 4) | CT_LIST, (2 << 4) | CT_STRUCT];
        for (off, sz, row) in [(100i64, 50i32, 0i64), (150, 60, 1000)] {
            buf.push((1 << 4) | CT_I64);
            encode_zigzag_i64(off, &mut buf);
            buf.push((1 << 4) | CT_I32);
            encode_zigzag_i64(i64::from(sz), &mut buf);
            buf.push((1 << 4) | CT_I64);
            encode_zigzag_i64(row, &mut buf);
            buf.push(0);
        }
        buf.push(0);
        let oi = CompactReader::new(&buf).read_offset_index().unwrap();
        assert_eq!(oi.page_locations.len(), 2);
        assert_eq!(oi.page_locations[0].offset, 100);
        assert_eq!(oi.page_locations[1].first_row_index, 1000);

        let mut ci_buf = vec![
            (1 << 4) | CT_LIST,
            (2 << 4) | CT_BOOL_FALSE,
            CT_BOOL_FALSE,
            CT_BOOL_TRUE,
            (1 << 4) | CT_LIST,
            (2 << 4) | CT_BINARY,
            1,
            b'a',
            0,
            (1 << 4) | CT_LIST,
            (2 << 4) | CT_BINARY,
            1,
            b'z',
            0,
            (1 << 4) | CT_I32,
        ];
        encode_zigzag_i64(1, &mut ci_buf);
        ci_buf.extend_from_slice(&[(1 << 4) | CT_LIST, (2 << 4) | CT_I64]);
        encode_zigzag_i64(0, &mut ci_buf);
        encode_zigzag_i64(50, &mut ci_buf);
        ci_buf.push(0);
        let ci = CompactReader::new(&ci_buf).read_column_index().unwrap();
        assert_eq!(ci.null_pages, vec![false, true]);
        assert_eq!(ci.min_values, vec![b"a".to_vec(), Vec::new()]);
        assert_eq!(ci.max_values, vec![b"z".to_vec(), Vec::new()]);
        assert_eq!(ci.null_counts, Some(vec![0, 50]));
    }

    #[test]
    fn decode_column_index_bool_list_compact_encoding() {
        // Thrift Compact Protocol encodes bool list elements as 0x01 = true, 0x02 = false.
        let ci_buf = vec![
            (1 << 4) | CT_LIST,
            (3 << 4) | CT_BOOL_FALSE,
            0x02,
            0x01,
            0x02,
            0,
        ];
        let ci = CompactReader::new(&ci_buf).read_column_index().unwrap();
        assert_eq!(ci.null_pages, vec![false, true, false]);
    }
}
