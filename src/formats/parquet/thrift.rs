//! Minimal hand-written Apache Thrift Compact Protocol reader for Parquet metadata.

use alloc::string::String;
use alloc::vec::Vec;

use super::ParquetError;

const MAX_THRIFT_DEPTH: usize = 64;

macro_rules! thrift_enum {
    ($(#[$meta:meta])* $vis:vis enum $name:ident ($err:expr) {
        $($(#[doc = $d:expr])* $var:ident = $val:literal),* $(,)?
    }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(i32)]
        $vis enum $name {
            $($(#[doc = $d])* $var = $val),*
        }
        impl $name {
            fn from_i32(v: i32) -> Result<Self, ParquetError> {
                match v {
                    $($val => Ok(Self::$var),)*
                    _ => Err($err),
                }
            }
        }
    };
}

thrift_enum! {
    /// Parquet physical storage type (`parquet.thrift` `Type` enum).
    pub enum PhysicalType (ParquetError::Corrupt("unknown Parquet PhysicalType")) {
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
}

thrift_enum! {
    pub(crate) enum RepetitionType (ParquetError::Corrupt("unknown FieldRepetitionType")) {
        Required = 0,
        Optional = 1,
        Repeated = 2,
    }
}

thrift_enum! {
    /// Parquet page value encoding (`Encoding` enum).
    pub enum Encoding (ParquetError::Unsupported("unknown Parquet Encoding")) {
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
}

thrift_enum! {
    /// Parquet page compression codec (`CompressionCodec` enum).
    pub enum CompressionCodec (ParquetError::Unsupported("unknown CompressionCodec")) {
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
}

thrift_enum! {
    pub(crate) enum PageType (ParquetError::Corrupt("unknown PageType")) {
        DataPage = 0,
        IndexPage = 1,
        DictionaryPage = 2,
        DataPageV2 = 3,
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

pub(crate) struct CompactReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

struct ProjectionMask {
    inline: [u64; 4],
    extra: Vec<u64>,
}

impl ProjectionMask {
    fn from_slice(cols: &[usize]) -> Self {
        let mut mask = Self {
            inline: [0; 4],
            extra: Vec::new(),
        };
        for &c in cols {
            let (word, bit) = (c >> 6, 1u64 << (c & 63));
            if word < 4 {
                mask.inline[word] |= bit;
            } else {
                if mask.extra.len() <= word - 4 {
                    mask.extra.resize(word - 3, 0);
                }
                mask.extra[word - 4] |= bit;
            }
        }
        mask
    }

    #[inline(always)]
    fn contains(&self, col_idx: usize) -> bool {
        let (word, bit) = (col_idx >> 6, 1u64 << (col_idx & 63));
        if word < 4 {
            (self.inline[word] & bit) != 0
        } else {
            self.extra.get(word - 4).is_some_and(|&w| (w & bit) != 0)
        }
    }
}

macro_rules! read_fields {
    ($reader:expr, depth = $depth:expr, $($pat:pat $(if $guard:expr)? => $body:expr),* $(,)?) => {{
        let mut last = 0i16;
        while let Some((fid, ft)) = $reader.read_field_header(&mut last)? {
            match (fid, ft) {
                $($pat $(if $guard)? => $body,)*
                _ => $reader.skip_value(ft, false, $depth)?,
            }
        }
    }};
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

    fn read_field_header(&mut self, last_id: &mut i16) -> Result<Option<(i16, u8)>, ParquetError> {
        let b = self.read_u8()?;
        if b == 0 {
            return Ok(None);
        }
        let delta = (b >> 4) as i16;
        let fid = if delta != 0 {
            last_id
                .checked_add(delta)
                .ok_or(ParquetError::Corrupt("Thrift field id overflow"))?
        } else {
            self.read_zigzag_i16()?
        };
        *last_id = fid;
        Ok(Some((fid, b & 0x0F)))
    }

    fn read_list_header(&mut self) -> Result<(u8, usize), ParquetError> {
        let b = self.read_u8()?;
        let len = if (b >> 4) == 0x0F {
            self.read_varint_u32()? as usize
        } else {
            (b >> 4) as usize
        };
        if len > self.remaining() {
            return Err(ParquetError::Corrupt(
                "Thrift list length exceeds remaining bytes",
            ));
        }
        Ok((b & 0x0F, len))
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
            CT_BOOL_TRUE | CT_BOOL_FALSE if !in_container => {}
            CT_BOOL_TRUE | CT_BOOL_FALSE | CT_BYTE => {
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
                        return Err(ParquetError::Corrupt("Thrift map length exceeds remaining"));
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

    pub(crate) fn read_file_metadata_projected(
        &mut self,
        projection: Option<&[usize]>,
        need_stats: bool,
    ) -> Result<FileMetaData, ParquetError> {
        let proj_mask = projection.map(ProjectionMask::from_slice);
        let mut fm = FileMetaData::default();
        read_fields!(self, depth = 0,
            (2, CT_LIST) => fm.schema = self.read_list(CT_STRUCT, Self::read_schema_element)?,
            (3, CT_I64) => fm.num_rows = self.read_zigzag_i64()?,
            (4, CT_LIST) => fm.row_groups = self.read_list(CT_STRUCT, |r| r.read_row_group_projected(proj_mask.as_ref(), need_stats))?,
        );
        Ok(fm)
    }

    fn read_schema_element(&mut self) -> Result<SchemaElement, ParquetError> {
        let mut s = SchemaElement::default();
        read_fields!(self, depth = 0,
            (1, CT_I32) => s.physical_type = Some(PhysicalType::from_i32(self.read_zigzag_i32()?)?),
            (2, CT_I32) => s.type_length = Some(self.read_zigzag_i32()?),
            (3, CT_I32) => s.repetition_type = Some(RepetitionType::from_i32(self.read_zigzag_i32()?)?),
            (4, CT_BINARY) => s.name = self.read_string()?,
            (5, CT_I32) => s.num_children = Some(self.read_zigzag_i32()?),
            (6, CT_I32) => s.converted_type = Some(self.read_zigzag_i32()?),
            (7, CT_I32) => s.scale = Some(self.read_zigzag_i32()?),
            (8, CT_I32) => s.precision = Some(self.read_zigzag_i32()?),
            (10, CT_STRUCT) => s.logical_type = Some(self.read_logical_type()?),
        );
        Ok(s)
    }

    fn read_logical_type(&mut self) -> Result<ParquetLogicalType, ParquetError> {
        let mut out = ParquetLogicalType::Other;
        read_fields!(self, depth = 1,
            (fid @ (1 | 6 | 11 | 12 | 14), CT_STRUCT) => {
                self.skip_value(CT_STRUCT, false, 1)?;
                out = match fid {
                    1 => ParquetLogicalType::String,
                    6 => ParquetLogicalType::Date,
                    11 => ParquetLogicalType::Unknown,
                    12 => ParquetLogicalType::Json,
                    _ => ParquetLogicalType::Uuid,
                };
            },
            (5, CT_STRUCT) => {
                let (mut scale, mut precision) = (0, 0);
                read_fields!(self, depth = 2,
                    (1, CT_I32) => scale = self.read_zigzag_i32()?,
                    (2, CT_I32) => precision = self.read_zigzag_i32()?,
                );
                out = ParquetLogicalType::Decimal { scale, precision };
            },
            (8, CT_STRUCT) => {
                let (mut utc, mut unit) = (false, ParquetTimeUnit::Micros);
                read_fields!(self, depth = 2,
                    (1, t @ (CT_BOOL_TRUE | CT_BOOL_FALSE)) => utc = t == CT_BOOL_TRUE,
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
                    },
                );
                out = ParquetLogicalType::Timestamp { is_adjusted_to_utc: utc, unit };
            },
            (10, CT_STRUCT) => {
                let (mut bit_width, mut is_signed) = (32i8, true);
                read_fields!(self, depth = 2,
                    (1, CT_BYTE) => bit_width = self.read_u8()? as i8,
                    (2, t @ (CT_BOOL_TRUE | CT_BOOL_FALSE)) => is_signed = t == CT_BOOL_TRUE,
                );
                out = ParquetLogicalType::Integer { bit_width, is_signed };
            },
        );
        Ok(out)
    }

    fn read_row_group_projected(
        &mut self,
        proj_mask: Option<&ProjectionMask>,
        need_stats: bool,
    ) -> Result<RowGroup, ParquetError> {
        let mut rg = RowGroup::default();
        read_fields!(self, depth = 0,
            (1, CT_LIST) => {
                let mut idx = 0usize;
                rg.columns = self.read_list(CT_STRUCT, |r| {
                    let keep = proj_mask.is_none_or(|m| m.contains(idx));
                    idx += 1;
                    if keep {
                        r.read_column_chunk_projected(need_stats)
                    } else {
                        r.skip_value(CT_STRUCT, true, 1)?;
                        Ok(ColumnChunk::default())
                    }
                })?;
            },
            (3, CT_I64) => rg.num_rows = self.read_zigzag_i64()?,
        );
        Ok(rg)
    }

    fn read_column_chunk_projected(
        &mut self,
        need_stats: bool,
    ) -> Result<ColumnChunk, ParquetError> {
        let mut cc = ColumnChunk::default();
        read_fields!(self, depth = 0,
            (1, CT_BINARY) => cc.file_path = Some(self.read_string()?),
            (3, CT_STRUCT) => cc.meta_data = Some(self.read_column_metadata_projected(need_stats)?),
            (4, CT_I64) => cc.offset_index_offset = Some(self.read_zigzag_i64()?),
            (5, CT_I32) => cc.offset_index_length = Some(self.read_zigzag_i32()?),
            (6, CT_I64) => cc.column_index_offset = Some(self.read_zigzag_i64()?),
            (7, CT_I32) => cc.column_index_length = Some(self.read_zigzag_i32()?),
        );
        Ok(cc)
    }

    fn read_column_metadata_projected(
        &mut self,
        need_stats: bool,
    ) -> Result<ColumnMetaData, ParquetError> {
        let (mut physical_type, mut codec) = (None, None);
        let (mut total_compressed_size, mut data_page_offset) = (0i64, 0i64);
        let (mut dictionary_page_offset, mut statistics) = (None, None);
        read_fields!(self, depth = 0,
            (1, CT_I32) => physical_type = Some(PhysicalType::from_i32(self.read_zigzag_i32()?)?),
            (4, CT_I32) => codec = Some(CompressionCodec::from_i32(self.read_zigzag_i32()?)?),
            (7, CT_I64) => total_compressed_size = self.read_zigzag_i64()?,
            (9, CT_I64) => data_page_offset = self.read_zigzag_i64()?,
            (11, CT_I64) => dictionary_page_offset = Some(self.read_zigzag_i64()?),
            (12, CT_STRUCT) if need_stats => statistics = Some(self.read_statistics()?),
        );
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
        let mut s = Statistics::default();
        read_fields!(self, depth = 0,
            (1, CT_BINARY) => s.max = Some(self.read_bytes()?),
            (2, CT_BINARY) => s.min = Some(self.read_bytes()?),
            (3, CT_I64) => s.null_count = Some(self.read_zigzag_i64()?),
            (5, CT_BINARY) => s.max_value = Some(self.read_bytes()?),
            (6, CT_BINARY) => s.min_value = Some(self.read_bytes()?),
        );
        Ok(s)
    }

    pub(crate) fn read_page_header(&mut self) -> Result<PageHeader, ParquetError> {
        let (mut page_type, mut uncomp, mut comp) = (None, 0, 0);
        let (mut v1, mut dict, mut v2) = (None, None, None);
        read_fields!(self, depth = 0,
            (1, CT_I32) => page_type = Some(PageType::from_i32(self.read_zigzag_i32()?)?),
            (2, CT_I32) => uncomp = self.read_zigzag_i32()?,
            (3, CT_I32) => comp = self.read_zigzag_i32()?,
            (5, CT_STRUCT) => v1 = Some(self.read_data_page_header()?),
            (7, CT_STRUCT) => dict = Some(self.read_dictionary_page_header()?),
            (8, CT_STRUCT) => v2 = Some(self.read_data_page_header_v2()?),
        );
        Ok(PageHeader {
            page_type: page_type.ok_or(ParquetError::Corrupt("missing PageHeader.type"))?,
            uncompressed_page_size: uncomp,
            compressed_page_size: comp,
            data_page_header: v1,
            dictionary_page_header: dict,
            data_page_header_v2: v2,
        })
    }

    fn read_data_page_header(&mut self) -> Result<DataPageHeader, ParquetError> {
        let mut h = DataPageHeader {
            num_values: 0,
            encoding: Encoding::Plain,
            definition_level_encoding: Encoding::Rle,
        };
        read_fields!(self, depth = 0,
            (1, CT_I32) => h.num_values = self.read_zigzag_i32()?,
            (2, CT_I32) => h.encoding = Encoding::from_i32(self.read_zigzag_i32()?)?,
            (3, CT_I32) => h.definition_level_encoding = Encoding::from_i32(self.read_zigzag_i32()?)?,
        );
        Ok(h)
    }

    fn read_data_page_header_v2(&mut self) -> Result<DataPageHeaderV2, ParquetError> {
        let mut h = DataPageHeaderV2 {
            num_values: 0,
            num_nulls: 0,
            num_rows: 0,
            encoding: Encoding::Plain,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: true,
        };
        read_fields!(self, depth = 0,
            (1, CT_I32) => h.num_values = self.read_zigzag_i32()?,
            (2, CT_I32) => h.num_nulls = self.read_zigzag_i32()?,
            (3, CT_I32) => h.num_rows = self.read_zigzag_i32()?,
            (4, CT_I32) => h.encoding = Encoding::from_i32(self.read_zigzag_i32()?)?,
            (5, CT_I32) => h.definition_levels_byte_length = self.read_zigzag_i32()?,
            (6, CT_I32) => h.repetition_levels_byte_length = self.read_zigzag_i32()?,
            (7, t @ (CT_BOOL_TRUE | CT_BOOL_FALSE)) => h.is_compressed = t == CT_BOOL_TRUE,
        );
        Ok(h)
    }

    fn read_dictionary_page_header(&mut self) -> Result<DictionaryPageHeader, ParquetError> {
        let mut h = DictionaryPageHeader {
            num_values: 0,
            encoding: Encoding::Plain,
        };
        read_fields!(self, depth = 0,
            (1, CT_I32) => h.num_values = self.read_zigzag_i32()?,
            (2, CT_I32) => h.encoding = Encoding::from_i32(self.read_zigzag_i32()?)?,
        );
        Ok(h)
    }

    pub(crate) fn read_column_index(&mut self) -> Result<ColumnIndex, ParquetError> {
        let mut ci = ColumnIndex::default();
        read_fields!(self, depth = 0,
            (1, CT_LIST) => ci.null_pages = self.read_list(CT_BOOL_FALSE, |r| Ok(r.read_u8()? == CT_BOOL_TRUE))?,
            (2, CT_LIST) => ci.min_values = self.read_list(CT_BINARY, Self::read_bytes)?,
            (3, CT_LIST) => ci.max_values = self.read_list(CT_BINARY, Self::read_bytes)?,
            (5, CT_LIST) => ci.null_counts = Some(self.read_list(CT_I64, Self::read_zigzag_i64)?),
        );
        Ok(ci)
    }

    pub(crate) fn read_offset_index(&mut self) -> Result<OffsetIndex, ParquetError> {
        let mut oi = OffsetIndex::default();
        read_fields!(self, depth = 0,
            (1, CT_LIST) => oi.page_locations = self.read_list(CT_STRUCT, |r| {
                let mut loc = PageLocation::default();
                read_fields!(r, depth = 1,
                    (1, CT_I64) => loc.offset = r.read_zigzag_i64()?,
                    (2, CT_I32) => loc.compressed_page_size = r.read_zigzag_i32()?,
                    (3, CT_I64) => loc.first_row_index = r.read_zigzag_i64()?,
                );
                Ok(loc)
            })?,
        );
        Ok(oi)
    }
}

#[cfg(test)]
impl CompactReader<'_> {
    pub(crate) fn read_file_metadata(&mut self) -> Result<FileMetaData, ParquetError> {
        self.read_file_metadata_projected(None, true)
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
