//! Ten-section `STFD` footer directory, deduplicated `StringPool`, full `LogicalType` schema
//! codec, and strict monotonic disjoint-interval layout validator (`#![forbid(unsafe_code)]`,
//! `no_std + alloc`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::model::columnar::{LogicalType, TimeUnit};

use super::StyError;
use super::stats::{StySbbfDirEntry, StySketchEntry, StyZoneMapEntry};
use super::wire::{
    BlockCodec, FOOTER_HEADER_LEN, FOOTER_MAGIC, HEADER_LEN, MAJOR_VERSION, MAX_PAGES_PER_FILE,
    MAX_SCHEMA_COLUMNS, PageKind, Stage0Codec, StyHeader, StyTrailer, align_up_8, align_up_usize,
    cap_flags, checked_subslice, compute_masked_crc, pad_to_align, push_le, read_arr, read_u16_le,
    read_u32_le, read_u64_le, try_reserve_bytes, try_vec, u8_enum, validate_cascade,
    verify_masked_crc, wire_len_to_usize, xxh64,
};

pub(crate) const NUM_SECTIONS: usize = 10;
pub(crate) const NONE_IDX: u32 = u32::MAX;

pub(crate) mod sec {
    pub(crate) const STRING_POOL: usize = 0;
    pub(crate) const SCHEMA_COLS: usize = 1;
    pub(crate) const VARIANT_SHRED: usize = 2;
    pub(crate) const STRIPES: usize = 3;
    pub(crate) const COL_CHUNKS: usize = 4;
    pub(crate) const PAGE_INDEX: usize = 5;
    pub(crate) const ZONE_MAPS: usize = 6;
    pub(crate) const SKETCHES: usize = 7;
    pub(crate) const SBBF_DIR: usize = 8;
    pub(crate) const AUX_SLABS: usize = 9;
}

u8_enum!(
    pub(crate) enum PhysicalType (StyError::CorruptFormat("unknown physical type tag")) {
        Null = 0, Bool = 1, Int32 = 2, Int64 = 3, UInt64 = 4, Int128 = 5,
        Float32 = 6, Float64 = 7, Binary = 8, Utf8 = 9, Container = 10,
    }
);

impl PhysicalType {
    #[inline]
    #[must_use]
    pub(crate) fn from_logical(ty: &LogicalType) -> Self {
        match ty.unwrap_dict() {
            LogicalType::Null => Self::Null,
            LogicalType::Bool => Self::Bool,
            LogicalType::Int32
            | LogicalType::Date32
            | LogicalType::Decimal {
                precision: 0..=9, ..
            } => Self::Int32,
            LogicalType::Int64
            | LogicalType::Timestamp64 { .. }
            | LogicalType::Decimal {
                precision: 10..=18, ..
            } => Self::Int64,
            LogicalType::UInt64 => Self::UInt64,
            LogicalType::Decimal { .. } => Self::Int128,
            LogicalType::Float64 => Self::Float64,
            LogicalType::Utf8 => Self::Utf8,
            LogicalType::Binary | LogicalType::Variant => Self::Binary,
            LogicalType::Struct(_) | LogicalType::List(_) | LogicalType::Dict { .. } => {
                Self::Container
            }
        }
    }
}

u8_enum!(
    pub(crate) enum WireLogicalType (StyError::CorruptFormat("unknown wire logical type tag")) {
        Null = 0, Bool = 1, Int32 = 2, Int64 = 3, UInt64 = 4, Int128 = 5, Float64 = 6,
        Decimal128 = 7, Date32 = 8, Time64 = 9, Timestamp64 = 10, Duration = 11, Utf8 = 12,
        Binary = 13, Dict = 14, Variant = 15, Struct = 16, List = 17, Cst = 18,
    }
);

u8_enum!(
    pub(crate) enum ColumnRole (StyError::CorruptFormat("unknown column role tag")) {
        Data = 0, VarMeta = 1, VarVal = 2, VarTyped = 3, VarObjGroup = 4,
        CstCol = 5, ListElem = 6, StructField = 7, DictValue = 8,
    }
);

// ============================================================================
// Section 0: Deduplicated StringPool
// ============================================================================

#[derive(Debug, Default)]
pub(crate) struct StringPoolBuilder {
    index: BTreeMap<Vec<u8>, u32>,
    offsets: Vec<u32>,
    bytes: Vec<u8>,
}

impl StringPoolBuilder {
    pub(crate) fn new() -> Self {
        Self {
            index: BTreeMap::new(),
            offsets: alloc::vec![0],
            bytes: Vec::new(),
        }
    }

    pub(crate) fn intern_bytes(&mut self, data: &[u8]) -> Result<u32, StyError> {
        if let Some(&id) = self.index.get(data) {
            return Ok(id);
        }
        let id = u32::try_from(self.offsets.len() - 1)
            .map_err(|_| StyError::CorruptFormat("string pool count overflow"))?;
        let next_end = self
            .bytes
            .len()
            .checked_add(data.len())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(StyError::CorruptFormat("string pool offset overflow"))?;
        try_reserve_bytes(&mut self.bytes, data.len())?;
        self.bytes.extend_from_slice(data);
        self.offsets.push(next_end);
        self.index.insert(data.to_vec(), id);
        Ok(id)
    }

    #[inline]
    pub(crate) fn intern_str(&mut self, s: &str) -> Result<u32, StyError> {
        self.intern_bytes(s.as_bytes())
    }

    #[must_use]
    pub(crate) fn finish(self) -> StringPool {
        StringPool {
            offsets: self.offsets,
            bytes: self.bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StringPool {
    offsets: Vec<u32>,
    bytes: Vec<u8>,
}

impl Default for StringPool {
    fn default() -> Self {
        Self {
            offsets: alloc::vec![0],
            bytes: Vec::new(),
        }
    }
}

impl StringPool {
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub(crate) fn get_bytes(&self, id: u32) -> Result<&[u8], StyError> {
        let idx = wire_len_to_usize(u64::from(id))?;
        let s = *self
            .offsets
            .get(idx)
            .ok_or(StyError::CorruptFormat("string pool id OOB"))? as usize;
        let e = *self
            .offsets
            .get(idx + 1)
            .ok_or(StyError::CorruptFormat("string pool id OOB"))? as usize;
        self.bytes
            .get(s..e)
            .ok_or(StyError::CorruptFormat("string pool slice OOB"))
    }

    #[inline]
    pub(crate) fn get_str(&self, id: u32) -> Result<&str, StyError> {
        core::str::from_utf8(self.get_bytes(id)?)
            .map_err(|_| StyError::CorruptFormat("invalid UTF-8 in string pool"))
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) -> Result<(), StyError> {
        let off_bytes = self
            .offsets
            .len()
            .checked_mul(4)
            .ok_or(StyError::AddressSpaceOverflow)?;
        let padded_off = align_up_usize(off_bytes, 8)?;
        try_reserve_bytes(
            out,
            padded_off
                .checked_add(self.bytes.len())
                .ok_or(StyError::AddressSpaceOverflow)?,
        )?;
        let start = out.len();
        for &o in &self.offsets {
            push_le!(out, o);
        }
        out.resize(start + padded_off, 0);
        out.extend_from_slice(&self.bytes);
        Ok(())
    }

    pub(crate) fn decode(src: &[u8], elem_count: u32) -> Result<Self, StyError> {
        let n = wire_len_to_usize(u64::from(elem_count))?;
        if n == 0 && src.is_empty() {
            return Ok(Self::default());
        }
        let off_bytes = n
            .checked_add(1)
            .and_then(|x| x.checked_mul(4))
            .ok_or(StyError::AddressSpaceOverflow)?;
        let data_start = align_up_usize(off_bytes, 8)?;
        let off_slice = checked_subslice(src, 0, off_bytes, "truncated string pool offsets")?;
        let data_slice = src
            .get(data_start..)
            .ok_or(StyError::CorruptFormat("truncated string pool data"))?;
        let (chunks, _) = off_slice.as_chunks::<4>();
        let mut offsets = try_vec(chunks.len())?;
        let mut prev = 0u32;
        for (i, &c) in chunks.iter().enumerate() {
            let v = u32::from_le_bytes(c);
            if (i == 0 && v != 0) || v < prev || (v as usize) > data_slice.len() {
                return Err(StyError::CorruptFormat("invalid string pool offset"));
            }
            prev = v;
            offsets.push(v);
        }
        let mut bytes = try_vec(prev as usize)?;
        bytes.extend_from_slice(checked_subslice(
            data_slice,
            0,
            prev as usize,
            "truncated string pool data",
        )?);
        Ok(Self { offsets, bytes })
    }
}

// ============================================================================
// Fixed-Stride Footer Section Records
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StyFooterSectionEntry {
    pub(crate) rel_offset: u32,
    pub(crate) byte_len: u32,
    pub(crate) elem_count: u32,
    pub(crate) section_crc32c_masked: u32,
}

impl StyFooterSectionEntry {
    pub(crate) const STRIDE: usize = 16;

    fn write_into(self, dst: &mut [u8]) {
        dst[0..4].copy_from_slice(&self.rel_offset.to_le_bytes());
        dst[4..8].copy_from_slice(&self.byte_len.to_le_bytes());
        dst[8..12].copy_from_slice(&self.elem_count.to_le_bytes());
        dst[12..16].copy_from_slice(&self.section_crc32c_masked.to_le_bytes());
    }

    fn decode(src: &[u8]) -> Result<Self, StyError> {
        Ok(Self {
            rel_offset: read_u32_le(src, 0)?,
            byte_len: read_u32_le(src, 4)?,
            elem_count: read_u32_le(src, 8)?,
            section_crc32c_masked: read_u32_le(src, 12)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StyFooterHeader {
    pub(crate) format_version: u16,
    pub(crate) section_count: u16,
    pub(crate) table_row_count: u64,
    pub(crate) table_raw_bytes: u64,
    pub(crate) table_stored_bytes: u64,
    pub(crate) sections: [StyFooterSectionEntry; NUM_SECTIONS],
}

impl StyFooterHeader {
    fn encode(&self) -> [u8; FOOTER_HEADER_LEN] {
        let mut out = [0u8; FOOTER_HEADER_LEN];
        out[0..4].copy_from_slice(&FOOTER_MAGIC);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.section_count.to_le_bytes());
        out[8..16].copy_from_slice(&self.table_row_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.table_raw_bytes.to_le_bytes());
        out[24..32].copy_from_slice(&self.table_stored_bytes.to_le_bytes());
        for (i, s) in self.sections.iter().enumerate() {
            let off = 32 + i * StyFooterSectionEntry::STRIDE;
            s.write_into(&mut out[off..off + StyFooterSectionEntry::STRIDE]);
        }
        out
    }

    fn decode(src: &[u8]) -> Result<Self, StyError> {
        let hdr = checked_subslice(src, 0, FOOTER_HEADER_LEN, "truncated STFD header")?;
        if read_arr::<4>(hdr, 0)? != FOOTER_MAGIC {
            return Err(StyError::CorruptFormat("invalid STFD footer magic"));
        }
        let format_version = read_u16_le(hdr, 4)?;
        if format_version != MAJOR_VERSION {
            return Err(StyError::UnsupportedCapability("unsupported STFD version"));
        }
        let section_count = read_u16_le(hdr, 6)?;
        if usize::from(section_count) != NUM_SECTIONS {
            return Err(StyError::CorruptFormat("STFD section_count != 10"));
        }
        let mut sections = [StyFooterSectionEntry::default(); NUM_SECTIONS];
        for (i, dst) in sections.iter_mut().enumerate() {
            let off = 32 + i * StyFooterSectionEntry::STRIDE;
            *dst = StyFooterSectionEntry::decode(&hdr[off..off + StyFooterSectionEntry::STRIDE])?;
        }
        Ok(Self {
            format_version,
            section_count,
            table_row_count: read_u64_le(hdr, 8)?,
            table_raw_bytes: read_u64_le(hdr, 16)?,
            table_stored_bytes: read_u64_le(hdr, 24)?,
            sections,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyColumnDesc {
    pub(crate) name_str_id: u32,
    pub(crate) parent_col_id: u32,
    pub(crate) physical_type: PhysicalType,
    pub(crate) logical_type: WireLogicalType,
    pub(crate) column_role: ColumnRole,
    pub(crate) nullability_flags: u8,
    pub(crate) type_param0: u32,
    pub(crate) ext_name_str_id: u32,
    pub(crate) col_zone_stat_idx: u32,
    pub(crate) col_ull_sketch_idx: u32,
    pub(crate) col_quant_sketch_idx: u32,
}

impl StyColumnDesc {
    pub(crate) const STRIDE: usize = 32;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(out, self.name_str_id, self.parent_col_id);
        out.extend_from_slice(&[
            self.physical_type as u8,
            self.logical_type as u8,
            self.column_role as u8,
            self.nullability_flags,
        ]);
        push_le!(
            out,
            self.type_param0,
            self.ext_name_str_id,
            self.col_zone_stat_idx,
            self.col_ull_sketch_idx,
            self.col_quant_sketch_idx
        );
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        Ok(Self {
            name_str_id: read_u32_le(src, 0)?,
            parent_col_id: read_u32_le(src, 4)?,
            physical_type: PhysicalType::from_u8(src[8])?,
            logical_type: WireLogicalType::from_u8(src[9])?,
            column_role: ColumnRole::from_u8(src[10])?,
            nullability_flags: src[11],
            type_param0: read_u32_le(src, 12)?,
            ext_name_str_id: read_u32_le(src, 16)?,
            col_zone_stat_idx: read_u32_le(src, 20)?,
            col_ull_sketch_idx: read_u32_le(src, 24)?,
            col_quant_sketch_idx: read_u32_le(src, 28)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyVariantShredNode {
    pub(crate) root_variant_col_id: u32,
    pub(crate) metadata_col_id: u32,
    pub(crate) residual_value_col_id: u32,
    pub(crate) typed_value_col_id: u32,
    pub(crate) field_path_str_id: u32,
    pub(crate) shred_kind: u8,
    pub(crate) shred_flags: u8,
}

impl StyVariantShredNode {
    pub(crate) const STRIDE: usize = 24;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.root_variant_col_id,
            self.metadata_col_id,
            self.residual_value_col_id,
            self.typed_value_col_id,
            self.field_path_str_id
        );
        out.extend_from_slice(&[self.shred_kind, self.shred_flags, 0, 0]);
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        if read_u16_le(src, 22)? != 0 {
            return Err(StyError::InvalidReservedBytes(
                "variant shred reserved != 0",
            ));
        }
        if src[20] > 3 {
            return Err(StyError::CorruptFormat("unknown variant shred kind"));
        }
        Ok(Self {
            root_variant_col_id: read_u32_le(src, 0)?,
            metadata_col_id: read_u32_le(src, 4)?,
            residual_value_col_id: read_u32_le(src, 8)?,
            typed_value_col_id: read_u32_le(src, 12)?,
            field_path_str_id: read_u32_le(src, 16)?,
            shred_kind: src[20],
            shred_flags: src[21],
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyStripeDesc {
    pub(crate) first_row_ordinal: u64,
    pub(crate) byte_offset_start: u64,
    pub(crate) byte_len_total: u64,
    pub(crate) row_count: u32,
    pub(crate) chunk_start_idx: u32,
}

impl StyStripeDesc {
    pub(crate) const STRIDE: usize = 32;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.first_row_ordinal,
            self.byte_offset_start,
            self.byte_len_total,
            self.row_count,
            self.chunk_start_idx
        );
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        Ok(Self {
            first_row_ordinal: read_u64_le(src, 0)?,
            byte_offset_start: read_u64_le(src, 8)?,
            byte_len_total: read_u64_le(src, 16)?,
            row_count: read_u32_le(src, 24)?,
            chunk_start_idx: read_u32_le(src, 28)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyColumnChunkDesc {
    pub(crate) stripe_ordinal: u32,
    pub(crate) physical_col_id: u32,
    pub(crate) chunk_byte_offset: u64,
    pub(crate) stored_byte_len: u64,
    pub(crate) uncompressed_byte_len: u64,
    pub(crate) row_count: u32,
    pub(crate) null_count: u32,
    pub(crate) dict_page_idx: u32,
    pub(crate) first_data_page_idx: u32,
    pub(crate) data_page_count: u32,
    pub(crate) chunk_zone_stat_idx: u32,
    pub(crate) chunk_sbbf_idx: u32,
    pub(crate) chunk_sketch_idx: u32,
}

impl StyColumnChunkDesc {
    pub(crate) const STRIDE: usize = 64;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.stripe_ordinal,
            self.physical_col_id,
            self.chunk_byte_offset,
            self.stored_byte_len,
            self.uncompressed_byte_len,
            self.row_count,
            self.null_count,
            self.dict_page_idx,
            self.first_data_page_idx,
            self.data_page_count,
            self.chunk_zone_stat_idx,
            self.chunk_sbbf_idx,
            self.chunk_sketch_idx
        );
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        let (row_count, null_count) = (read_u32_le(src, 32)?, read_u32_le(src, 36)?);
        if null_count > row_count {
            return Err(StyError::CorruptFormat("chunk null_count > row_count"));
        }
        Ok(Self {
            stripe_ordinal: read_u32_le(src, 0)?,
            physical_col_id: read_u32_le(src, 4)?,
            chunk_byte_offset: read_u64_le(src, 8)?,
            stored_byte_len: read_u64_le(src, 16)?,
            uncompressed_byte_len: read_u64_le(src, 24)?,
            row_count,
            null_count,
            dict_page_idx: read_u32_le(src, 40)?,
            first_data_page_idx: read_u32_le(src, 44)?,
            data_page_count: read_u32_le(src, 48)?,
            chunk_zone_stat_idx: read_u32_le(src, 52)?,
            chunk_sbbf_idx: read_u32_le(src, 56)?,
            chunk_sketch_idx: read_u32_le(src, 60)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FooterPageDesc {
    pub(crate) frame_offset: u64,
    pub(crate) frame_padded_len: u32,
    pub(crate) stored_payload_len: u32,
    pub(crate) uncompressed_len: u32,
    pub(crate) first_row_in_stripe: u32,
    pub(crate) row_count: u32,
    pub(crate) null_count: u32,
    pub(crate) page_kind: PageKind,
    pub(crate) cascade_depth: u8,
    pub(crate) stage0_codec: Stage0Codec,
    pub(crate) stage1_codec: BlockCodec,
    pub(crate) payload_crc32c_masked: u32,
    pub(crate) zone_stat_idx: u32,
}

impl FooterPageDesc {
    pub(crate) const STRIDE: usize = 48;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.frame_offset,
            self.frame_padded_len,
            self.stored_payload_len,
            self.uncompressed_len,
            self.first_row_in_stripe,
            self.row_count,
            self.null_count
        );
        out.extend_from_slice(&[
            self.page_kind as u8,
            self.cascade_depth,
            self.stage0_codec as u8,
            self.stage1_codec as u8,
        ]);
        push_le!(out, self.payload_crc32c_masked, self.zone_stat_idx, 0u32);
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        let (row_count, null_count) = (read_u32_le(src, 24)?, read_u32_le(src, 28)?);
        if null_count > row_count {
            return Err(StyError::CorruptFormat("page desc null_count > row_count"));
        }
        let page_kind = PageKind::from_u8(src[32])?;
        let cascade_depth = src[33];
        let stage0_codec = Stage0Codec::from_u8(src[34])?;
        let stage1_codec = BlockCodec::from_u8(src[35])?;
        validate_cascade(cascade_depth, stage0_codec, stage1_codec, 2)?;
        if read_u32_le(src, 44)? != 0 {
            return Err(StyError::InvalidReservedBytes("page desc reserved != 0"));
        }
        Ok(Self {
            frame_offset: read_u64_le(src, 0)?,
            frame_padded_len: read_u32_le(src, 8)?,
            stored_payload_len: read_u32_le(src, 12)?,
            uncompressed_len: read_u32_le(src, 16)?,
            first_row_in_stripe: read_u32_le(src, 20)?,
            row_count,
            null_count,
            page_kind,
            cascade_depth,
            stage0_codec,
            stage1_codec,
            payload_crc32c_masked: read_u32_le(src, 36)?,
            zone_stat_idx: read_u32_le(src, 40)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyAuxSlabEntry {
    pub(crate) key_str_id: u32,
    pub(crate) slab_kind: u16,
    pub(crate) slab_flags: u16,
    pub(crate) file_offset: u64,
    pub(crate) stored_byte_len: u64,
    pub(crate) slab_crc32c_masked: u32,
}

impl StyAuxSlabEntry {
    pub(crate) const STRIDE: usize = 32;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.key_str_id,
            self.slab_kind,
            self.slab_flags,
            self.file_offset,
            self.stored_byte_len,
            self.slab_crc32c_masked,
            0u32
        );
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        if read_u32_le(src, 28)? != 0 {
            return Err(StyError::InvalidReservedBytes("aux slab reserved != 0"));
        }
        Ok(Self {
            key_str_id: read_u32_le(src, 0)?,
            slab_kind: read_u16_le(src, 4)?,
            slab_flags: read_u16_le(src, 6)?,
            file_offset: read_u64_le(src, 8)?,
            stored_byte_len: read_u64_le(src, 16)?,
            slab_crc32c_masked: read_u32_le(src, 24)?,
        })
    }
}

// ============================================================================
// Schema Tree Serialization (`LogicalType` <-> Flat `StyColumnDesc` Forest)
// ============================================================================

pub(crate) fn encode_schema_cols(
    names: &[&str],
    types: &[LogicalType],
    pool: &mut StringPoolBuilder,
) -> Result<(Vec<StyColumnDesc>, Vec<usize>), StyError> {
    if names.len() != types.len() {
        return Err(StyError::InvalidArgument(
            "column_names/schema len mismatch",
        ));
    }
    let mut cols = Vec::new();
    let mut top_indices = try_vec(names.len())?;
    for (&name, ty) in names.iter().zip(types) {
        top_indices.push(encode_type_node(
            name,
            ty,
            NONE_IDX,
            ColumnRole::Data,
            pool,
            &mut cols,
        )?);
    }
    if cols.len() > MAX_SCHEMA_COLUMNS {
        return Err(StyError::InvalidArgument(
            "schema exceeds MAX_SCHEMA_COLUMNS",
        ));
    }
    Ok((cols, top_indices))
}

fn encode_type_node(
    name: &str,
    ty: &LogicalType,
    parent_col_id: u32,
    role: ColumnRole,
    pool: &mut StringPoolBuilder,
    out: &mut Vec<StyColumnDesc>,
) -> Result<usize, StyError> {
    let name_str_id = pool.intern_str(name)?;
    let (wire_lt, param0) = match ty {
        LogicalType::Null => (WireLogicalType::Null, 0),
        LogicalType::Bool => (WireLogicalType::Bool, 0),
        LogicalType::Int32 => (WireLogicalType::Int32, 0),
        LogicalType::Int64 => (WireLogicalType::Int64, 0),
        LogicalType::UInt64 => (WireLogicalType::UInt64, 0),
        LogicalType::Float64 => (WireLogicalType::Float64, 0),
        LogicalType::Decimal { precision, scale } => (
            WireLogicalType::Decimal128,
            u32::from(*precision) | (u32::from(*scale as u8) << 8),
        ),
        LogicalType::Date32 => (WireLogicalType::Date32, 0),
        LogicalType::Timestamp64 { unit, tz_id } => (
            WireLogicalType::Timestamp64,
            u32::from(*unit as u8) | (u32::from(*tz_id) << 8),
        ),
        LogicalType::Utf8 => (WireLogicalType::Utf8, 0),
        LogicalType::Binary => (WireLogicalType::Binary, 0),
        LogicalType::Dict { key_bits, .. } => (WireLogicalType::Dict, u32::from(*key_bits)),
        LogicalType::Variant => (WireLogicalType::Variant, 0),
        LogicalType::Struct(_) => (WireLogicalType::Struct, 0),
        LogicalType::List(_) => (WireLogicalType::List, 0),
    };
    let my_idx = out.len();
    let my_id = u32::try_from(my_idx).map_err(|_| StyError::CorruptFormat("col_id overflow"))?;
    out.push(StyColumnDesc {
        name_str_id,
        parent_col_id,
        physical_type: PhysicalType::from_logical(ty),
        logical_type: wire_lt,
        column_role: role,
        nullability_flags: 1,
        type_param0: param0,
        ext_name_str_id: NONE_IDX,
        col_zone_stat_idx: NONE_IDX,
        col_ull_sketch_idx: NONE_IDX,
        col_quant_sketch_idx: NONE_IDX,
    });
    match ty {
        LogicalType::List(elem) => {
            let _ = encode_type_node("item", elem, my_id, ColumnRole::ListElem, pool, out)?;
        }
        LogicalType::Struct(fields) => {
            for (fname, fty) in fields.iter() {
                let _ = encode_type_node(fname, fty, my_id, ColumnRole::StructField, pool, out)?;
            }
        }
        LogicalType::Dict { value_type, .. } => {
            let _ = encode_type_node("value", value_type, my_id, ColumnRole::DictValue, pool, out)?;
        }
        _ => {}
    }
    Ok(my_idx)
}

#[derive(Debug, Clone)]
pub(crate) struct DecodedSchema {
    pub(crate) names: Vec<String>,
    pub(crate) types: Vec<LogicalType>,
    pub(crate) top_col_ids: Vec<u32>,
}

pub(crate) fn decode_schema_cols(
    cols: &[StyColumnDesc],
    pool: &StringPool,
) -> Result<DecodedSchema, StyError> {
    if cols.len() > MAX_SCHEMA_COLUMNS {
        return Err(StyError::CorruptFormat("schema exceeds MAX_SCHEMA_COLUMNS"));
    }
    let mut children: Vec<Vec<usize>> = try_vec(cols.len())?;
    children.resize_with(cols.len(), Vec::new);
    let mut roots = Vec::new();
    for (idx, c) in cols.iter().enumerate() {
        let _ = pool.get_str(c.name_str_id)?;
        if c.ext_name_str_id != NONE_IDX {
            let _ = pool.get_str(c.ext_name_str_id)?;
        }
        if c.parent_col_id == NONE_IDX {
            roots.push(idx);
        } else {
            let p = wire_len_to_usize(u64::from(c.parent_col_id))?;
            if p >= idx {
                return Err(StyError::CorruptFormat("schema parent must precede child"));
            }
            children[p].push(idx);
        }
    }
    let (mut names, mut types, mut top_col_ids) = (
        try_vec(roots.len())?,
        try_vec(roots.len())?,
        try_vec(roots.len())?,
    );
    for r in roots {
        if cols[r].column_role == ColumnRole::CstCol {
            return Err(StyError::UnsupportedCapability(
                "CST column requires cst_slab",
            ));
        }
        names.push(pool.get_str(cols[r].name_str_id)?.to_string());
        types.push(rebuild_logical_type(r, cols, &children, pool, 0)?);
        top_col_ids.push(r as u32);
    }
    Ok(DecodedSchema {
        names,
        types,
        top_col_ids,
    })
}

fn rebuild_logical_type(
    idx: usize,
    cols: &[StyColumnDesc],
    children: &[Vec<usize>],
    pool: &StringPool,
    depth: usize,
) -> Result<LogicalType, StyError> {
    if depth > 64 {
        return Err(StyError::CorruptFormat("schema nesting depth exceeded"));
    }
    let (c, kids) = (&cols[idx], &children[idx]);
    match c.logical_type {
        WireLogicalType::Null => Ok(LogicalType::Null),
        WireLogicalType::Bool => Ok(LogicalType::Bool),
        WireLogicalType::Int32 => Ok(LogicalType::Int32),
        WireLogicalType::Int64 | WireLogicalType::Time64 | WireLogicalType::Duration => {
            Ok(LogicalType::Int64)
        }
        WireLogicalType::UInt64 => Ok(LogicalType::UInt64),
        WireLogicalType::Int128 => Ok(LogicalType::Decimal {
            precision: 38,
            scale: 0,
        }),
        WireLogicalType::Float64 => Ok(LogicalType::Float64),
        WireLogicalType::Decimal128 => {
            let precision = (c.type_param0 & 0xFF) as u8;
            let scale = ((c.type_param0 >> 8) & 0xFF) as u8 as i8;
            if precision == 0 || precision > 38 {
                return Err(StyError::CorruptFormat("invalid Decimal precision"));
            }
            Ok(LogicalType::Decimal { precision, scale })
        }
        WireLogicalType::Date32 => Ok(LogicalType::Date32),
        WireLogicalType::Timestamp64 => {
            let unit = match (c.type_param0 & 0xFF) as u8 {
                0 => TimeUnit::Second,
                1 => TimeUnit::Millisecond,
                2 => TimeUnit::Microsecond,
                3 => TimeUnit::Nanosecond,
                _ => return Err(StyError::CorruptFormat("invalid Timestamp64 unit")),
            };
            Ok(LogicalType::Timestamp64 {
                unit,
                tz_id: ((c.type_param0 >> 8) & 0xFFFF) as u16,
            })
        }
        WireLogicalType::Utf8 => Ok(LogicalType::Utf8),
        WireLogicalType::Binary => Ok(LogicalType::Binary),
        WireLogicalType::Variant => Ok(LogicalType::Variant),
        WireLogicalType::Cst => Err(StyError::UnsupportedCapability("Cst requires cst_slab")),
        WireLogicalType::List => {
            if kids.len() != 1 {
                return Err(StyError::CorruptFormat("List must have 1 child"));
            }
            Ok(LogicalType::List(Box::new(rebuild_logical_type(
                kids[0],
                cols,
                children,
                pool,
                depth + 1,
            )?)))
        }
        WireLogicalType::Struct => {
            let mut fields = try_vec(kids.len())?;
            for &kid in kids {
                let fname = pool.get_str(cols[kid].name_str_id)?;
                fields.push((
                    fname.into(),
                    rebuild_logical_type(kid, cols, children, pool, depth + 1)?,
                ));
            }
            Ok(LogicalType::Struct(Arc::from(fields)))
        }
        WireLogicalType::Dict => {
            let key_bits = (c.type_param0 & 0xFF) as u8;
            if kids.len() != 1 || !matches!(key_bits, 8 | 16 | 32) {
                return Err(StyError::CorruptFormat("invalid Dict schema node"));
            }
            Ok(LogicalType::Dict {
                key_bits,
                value_type: Box::new(rebuild_logical_type(
                    kids[0],
                    cols,
                    children,
                    pool,
                    depth + 1,
                )?),
            })
        }
    }
}

// ============================================================================
// Complete 10-Section STFD Footer & Monotonic Disjoint-Interval Audit
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) struct StyFooter {
    pub(crate) header: StyFooterHeader,
    pub(crate) string_pool: StringPool,
    pub(crate) schema_cols: Vec<StyColumnDesc>,
    pub(crate) variant_shred: Vec<StyVariantShredNode>,
    pub(crate) stripes: Vec<StyStripeDesc>,
    pub(crate) col_chunks: Vec<StyColumnChunkDesc>,
    pub(crate) pages: Vec<FooterPageDesc>,
    pub(crate) zone_maps: Vec<StyZoneMapEntry>,
    pub(crate) sketches: Vec<(StySketchEntry, Vec<u8>)>,
    pub(crate) sbbf_dir: Vec<StySbbfDirEntry>,
    pub(crate) aux_slabs: Vec<StyAuxSlabEntry>,
    pub(crate) schema_raw_xxh64: u64,
}

impl StyFooter {
    pub(crate) fn encode(&self) -> Result<(Vec<u8>, u64), StyError> {
        let mut s_bytes: [Vec<u8>; NUM_SECTIONS] = Default::default();
        self.string_pool.encode(&mut s_bytes[sec::STRING_POOL])?;
        macro_rules! enc_sec {
            ($sec:expr, $slice:expr) => {
                for item in &$slice {
                    item.encode(&mut s_bytes[$sec]);
                }
            };
        }
        enc_sec!(sec::SCHEMA_COLS, self.schema_cols);
        let schema_fp = xxh64(&s_bytes[sec::SCHEMA_COLS], 0);
        enc_sec!(sec::VARIANT_SHRED, self.variant_shred);
        enc_sec!(sec::STRIPES, self.stripes);
        enc_sec!(sec::COL_CHUNKS, self.col_chunks);
        enc_sec!(sec::PAGE_INDEX, self.pages);
        enc_sec!(sec::ZONE_MAPS, self.zone_maps);
        encode_sketches_section(&self.sketches, &mut s_bytes[sec::SKETCHES])?;
        enc_sec!(sec::SBBF_DIR, self.sbbf_dir);
        enc_sec!(sec::AUX_SLABS, self.aux_slabs);
        let counts = [
            self.string_pool.len(),
            self.schema_cols.len(),
            self.variant_shred.len(),
            self.stripes.len(),
            self.col_chunks.len(),
            self.pages.len(),
            self.zone_maps.len(),
            self.sketches.len(),
            self.sbbf_dir.len(),
            self.aux_slabs.len(),
        ];

        let mut out = alloc::vec![0u8; FOOTER_HEADER_LEN];
        let mut hdr = self.header;
        hdr.format_version = MAJOR_VERSION;
        hdr.section_count = NUM_SECTIONS as u16;
        for i in 0..NUM_SECTIONS {
            pad_to_align(&mut out, 8)?;
            let rel_offset = u32::try_from(out.len())
                .map_err(|_| StyError::CorruptFormat("footer section offset overflow"))?;
            let byte_len = u32::try_from(s_bytes[i].len())
                .map_err(|_| StyError::CorruptFormat("footer section len overflow"))?;
            let elem_count = u32::try_from(counts[i])
                .map_err(|_| StyError::CorruptFormat("footer elem_count overflow"))?;
            hdr.sections[i] = StyFooterSectionEntry {
                rel_offset,
                byte_len,
                elem_count,
                section_crc32c_masked: compute_masked_crc(&s_bytes[i]),
            };
            out.extend_from_slice(&s_bytes[i]);
        }
        pad_to_align(&mut out, 8)?;
        out[0..FOOTER_HEADER_LEN].copy_from_slice(&hdr.encode());
        Ok((out, schema_fp))
    }

    pub(crate) fn decode(raw: &[u8]) -> Result<Self, StyError> {
        let header = StyFooterHeader::decode(raw)?;
        let (mut spans, mut slices) = ([(0usize, 0usize); NUM_SECTIONS], [&[][..]; NUM_SECTIONS]);
        for (i, entry) in header.sections.iter().enumerate() {
            let off = wire_len_to_usize(u64::from(entry.rel_offset))?;
            let len = wire_len_to_usize(u64::from(entry.byte_len))?;
            if off < FOOTER_HEADER_LEN || (off & 7) != 0 {
                return Err(StyError::CorruptFormat("misaligned STFD section"));
            }
            let slice = checked_subslice(raw, off, len, "STFD section OOB")?;
            verify_masked_crc(slice, entry.section_crc32c_masked, "STFD section")?;
            spans[i] = (off, off + len);
            slices[i] = slice;
        }
        spans.sort_unstable_by_key(|&(s, _)| s);
        if spans.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(StyError::CorruptFormat("overlapping STFD sections"));
        }
        let ec = |i: usize| header.sections[i].elem_count;
        macro_rules! dec {
            ($sec:expr, $cap:expr, $f:expr) => {
                decode_fixed_section(slices[$sec], ec($sec), $cap, $f)?
            };
        }
        Ok(Self {
            header,
            string_pool: StringPool::decode(slices[sec::STRING_POOL], ec(sec::STRING_POOL))?,
            schema_raw_xxh64: xxh64(slices[sec::SCHEMA_COLS], 0),
            schema_cols: dec!(sec::SCHEMA_COLS, MAX_SCHEMA_COLUMNS, StyColumnDesc::decode),
            variant_shred: dec!(
                sec::VARIANT_SHRED,
                MAX_SCHEMA_COLUMNS,
                StyVariantShredNode::decode
            ),
            stripes: dec!(sec::STRIPES, MAX_PAGES_PER_FILE, StyStripeDesc::decode),
            col_chunks: dec!(
                sec::COL_CHUNKS,
                MAX_PAGES_PER_FILE,
                StyColumnChunkDesc::decode
            ),
            pages: dec!(sec::PAGE_INDEX, MAX_PAGES_PER_FILE, FooterPageDesc::decode),
            zone_maps: dec!(sec::ZONE_MAPS, MAX_PAGES_PER_FILE, StyZoneMapEntry::decode),
            sketches: decode_sketches_section(slices[sec::SKETCHES], ec(sec::SKETCHES))?,
            sbbf_dir: dec!(sec::SBBF_DIR, MAX_PAGES_PER_FILE, StySbbfDirEntry::decode),
            aux_slabs: dec!(sec::AUX_SLABS, MAX_SCHEMA_COLUMNS, StyAuxSlabEntry::decode),
        })
    }

    pub(crate) fn validate_layout(
        &self,
        file_hdr: &StyHeader,
        trailer: &StyTrailer,
        file_len: u64,
    ) -> Result<DecodedSchema, StyError> {
        if trailer.file_size_bytes != file_len
            || trailer.major_version != file_hdr.major_version
            || self.stripes.len() != trailer.stripe_count as usize
            || self.schema_cols.len() != trailer.column_count as usize
            || self.aux_slabs.len() != trailer.aux_slab_count as usize
            || self.header.table_row_count != trailer.total_row_count
        {
            return Err(StyError::CorruptFormat("trailer/footer metadata mismatch"));
        }
        if trailer.footer_codec != BlockCodec::None
            && (file_hdr.cap_flags & cap_flags::HAS_COMPRESSED_FOOTER) == 0
        {
            return Err(StyError::CorruptFormat("compressed footer missing cap bit"));
        }
        if self.schema_raw_xxh64 != file_hdr.schema_fingerprint_xxh64 {
            return Err(StyError::ChecksumMismatch("schema_fingerprint_xxh64"));
        }
        let schema = decode_schema_cols(&self.schema_cols, &self.string_pool)?;
        let (num_top, align, footer_off) = (
            schema.top_col_ids.len(),
            file_hdr.page_align(),
            trailer.footer_offset,
        );
        for col in &self.schema_cols {
            check_opt_idx(col.col_zone_stat_idx, self.zone_maps.len(), "col_zone_stat")?;
            check_opt_idx(col.col_ull_sketch_idx, self.sketches.len(), "col_ull")?;
            check_opt_idx(col.col_quant_sketch_idx, self.sketches.len(), "col_quant")?;
        }
        for n in &self.variant_shred {
            let _ = self.string_pool.get_str(n.field_path_str_id)?;
            if (n.root_variant_col_id as usize) >= self.schema_cols.len()
                || (n.metadata_col_id as usize) >= self.schema_cols.len()
            {
                return Err(StyError::CorruptFormat("variant shred col_id OOB"));
            }
            check_opt_idx(n.residual_value_col_id, self.schema_cols.len(), "var_res")?;
            check_opt_idx(n.typed_value_col_id, self.schema_cols.len(), "var_typed")?;
        }

        let mut intervals = try_vec::<(u64, u64)>(
            self.stripes
                .len()
                .saturating_add(self.sbbf_dir.len())
                .saturating_add(self.aux_slabs.len()),
        )?;
        let mut total_rows = 0u64;
        for (s_idx, stripe) in self.stripes.iter().enumerate() {
            if stripe.first_row_ordinal != total_rows {
                return Err(StyError::CorruptFormat("non-contiguous stripe rows"));
            }
            total_rows = total_rows
                .checked_add(u64::from(stripe.row_count))
                .ok_or(StyError::CorruptFormat("total_row_count overflow"))?;
            let stripe_end = stripe
                .byte_offset_start
                .checked_add(stripe.byte_len_total)
                .ok_or(StyError::CorruptFormat("stripe end overflow"))?;
            if stripe.byte_len_total > 0 {
                check_region_bounds(
                    stripe.byte_offset_start,
                    stripe.byte_len_total,
                    align,
                    footer_off,
                    "stripe",
                )?;
                intervals.push((stripe.byte_offset_start, stripe_end));
            }
            let c_start = wire_len_to_usize(u64::from(stripe.chunk_start_idx))?;
            let chunks = self
                .col_chunks
                .get(
                    c_start
                        ..c_start
                            .checked_add(num_top)
                            .ok_or(StyError::AddressSpaceOverflow)?,
                )
                .ok_or(StyError::CorruptFormat("stripe chunk_start_idx OOB"))?;
            let mut chunk_iv = try_vec::<(u64, u64)>(chunks.len())?;
            for (ci, chunk) in chunks.iter().enumerate() {
                if chunk.stripe_ordinal as usize != s_idx
                    || chunk.physical_col_id != schema.top_col_ids[ci]
                    || chunk.row_count != stripe.row_count
                {
                    return Err(StyError::CorruptFormat("chunk/stripe metadata mismatch"));
                }
                check_opt_idx(chunk.chunk_zone_stat_idx, self.zone_maps.len(), "chk_zm")?;
                check_opt_idx(chunk.chunk_sbbf_idx, self.sbbf_dir.len(), "chk_sbbf")?;
                check_opt_idx(chunk.chunk_sketch_idx, self.sketches.len(), "chk_sk")?;
                let c_end = chunk
                    .chunk_byte_offset
                    .checked_add(chunk.stored_byte_len)
                    .ok_or(StyError::CorruptFormat("chunk end overflow"))?;
                if chunk.stored_byte_len > 0 {
                    if (chunk.chunk_byte_offset & (align - 1)) != 0
                        || chunk.chunk_byte_offset < stripe.byte_offset_start
                        || c_end > stripe_end
                    {
                        return Err(StyError::CorruptFormat("chunk outside stripe bounds"));
                    }
                    chunk_iv.push((chunk.chunk_byte_offset, c_end));
                }
                if chunk.dict_page_idx != NONE_IDX {
                    let dp = self
                        .pages
                        .get(chunk.dict_page_idx as usize)
                        .ok_or(StyError::CorruptFormat("dict_page_idx OOB"))?;
                    check_page_in_chunk(dp, chunk, align, file_hdr.max_cascade)?;
                }
                let p_s = wire_len_to_usize(u64::from(chunk.first_data_page_idx))?;
                let p_n = wire_len_to_usize(u64::from(chunk.data_page_count))?;
                let dpages = self
                    .pages
                    .get(p_s..p_s.checked_add(p_n).ok_or(StyError::AddressSpaceOverflow)?)
                    .ok_or(StyError::CorruptFormat("chunk data pages OOB"))?;
                let (mut row_cur, mut prev_end) = (0u32, chunk.chunk_byte_offset);
                for p in dpages {
                    check_page_in_chunk(p, chunk, align, file_hdr.max_cascade)?;
                    check_opt_idx(p.zone_stat_idx, self.zone_maps.len(), "page_zm")?;
                    if p.first_row_in_stripe != row_cur || p.frame_offset < prev_end {
                        return Err(StyError::CorruptFormat("non-contiguous data pages"));
                    }
                    prev_end = p
                        .frame_offset
                        .checked_add(u64::from(p.frame_padded_len))
                        .ok_or(StyError::CorruptFormat("page end overflow"))?;
                    row_cur = row_cur
                        .checked_add(p.row_count)
                        .ok_or(StyError::CorruptFormat("page row_count overflow"))?;
                }
                if row_cur != stripe.row_count {
                    return Err(StyError::CorruptFormat("pages do not partition stripe"));
                }
            }
            check_disjoint(&mut chunk_iv, "overlapping chunks in stripe")?;
        }
        if total_rows != trailer.total_row_count {
            return Err(StyError::CorruptFormat("stripe row sum != total_row_count"));
        }
        for b in &self.sbbf_dir {
            check_region_bounds(
                b.file_offset,
                u64::from(b.byte_len),
                align,
                footer_off,
                "sbbf",
            )?;
            let pad = align_up_8(u64::from(b.byte_len))?.min(footer_off - b.file_offset);
            intervals.push((b.file_offset, b.file_offset + pad));
        }
        for a in &self.aux_slabs {
            let _ = self.string_pool.get_str(a.key_str_id)?;
            if a.stored_byte_len > 0 {
                check_region_bounds(a.file_offset, a.stored_byte_len, align, footer_off, "aux")?;
                intervals.push((a.file_offset, a.file_offset + a.stored_byte_len));
            }
        }
        check_disjoint(&mut intervals, "overlapping top-level file regions")?;
        Ok(schema)
    }
}

fn check_opt_idx(idx: u32, len: usize, ctx: &'static str) -> Result<(), StyError> {
    if idx != NONE_IDX && (idx as usize) >= len {
        return Err(StyError::CorruptFormat(ctx));
    }
    Ok(())
}

fn check_region_bounds(
    offset: u64,
    len: u64,
    align: u64,
    footer_off: u64,
    ctx: &'static str,
) -> Result<(), StyError> {
    let end = offset
        .checked_add(len)
        .ok_or(StyError::CorruptFormat("region overflow"))?;
    if offset < HEADER_LEN as u64 || (offset & (align - 1)) != 0 || end > footer_off {
        return Err(StyError::CorruptFormat(ctx));
    }
    Ok(())
}

fn check_page_in_chunk(
    p: &FooterPageDesc,
    chunk: &StyColumnChunkDesc,
    align: u64,
    max_cascade: u8,
) -> Result<(), StyError> {
    validate_cascade(p.cascade_depth, p.stage0_codec, p.stage1_codec, max_cascade)?;
    let min_frame = 64u64
        .checked_add(u64::from(p.stored_payload_len))
        .ok_or(StyError::CorruptFormat("page len overflow"))?;
    let p_end = p
        .frame_offset
        .checked_add(u64::from(p.frame_padded_len))
        .ok_or(StyError::CorruptFormat("page end overflow"))?;
    let c_end = chunk
        .chunk_byte_offset
        .checked_add(chunk.stored_byte_len)
        .ok_or(StyError::CorruptFormat("chunk end overflow"))?;
    if (p.frame_offset & (align - 1)) != 0
        || u64::from(p.frame_padded_len) < min_frame
        || p.frame_offset < chunk.chunk_byte_offset
        || p_end > c_end
    {
        return Err(StyError::CorruptFormat("page outside/misaligned in chunk"));
    }
    Ok(())
}

fn check_disjoint(intervals: &mut [(u64, u64)], msg: &'static str) -> Result<(), StyError> {
    intervals.sort_unstable_by_key(|&(s, _)| s);
    if intervals.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(StyError::CorruptFormat(msg));
    }
    Ok(())
}

fn decode_fixed_section<T, const STRIDE: usize>(
    slice: &[u8],
    elem_count: u32,
    max_elems: usize,
    decode_fn: fn(&[u8; STRIDE]) -> Result<T, StyError>,
) -> Result<Vec<T>, StyError> {
    let n = wire_len_to_usize(u64::from(elem_count))?;
    if n > max_elems {
        return Err(StyError::CorruptFormat("section elem_count exceeds cap"));
    }
    let expected = n
        .checked_mul(STRIDE)
        .ok_or(StyError::AddressSpaceOverflow)?;
    if slice.len() != expected {
        return Err(StyError::CorruptFormat(
            "section byte_len != elem_count * stride",
        ));
    }
    let (chunks, _) = slice.as_chunks::<STRIDE>();
    let mut out = try_vec(chunks.len())?;
    for chunk in chunks {
        out.push(decode_fn(chunk)?);
    }
    Ok(out)
}

fn encode_sketches_section(
    sketches: &[(StySketchEntry, Vec<u8>)],
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    if sketches.is_empty() {
        return Ok(());
    }
    let arena_start = align_up_usize(
        sketches
            .len()
            .checked_mul(StySketchEntry::STRIDE)
            .ok_or(StyError::AddressSpaceOverflow)?,
        8,
    )?;
    let (mut arena, mut entries) = (Vec::new(), try_vec(sketches.len())?);
    for (entry, blob) in sketches {
        pad_to_align(&mut arena, 8)?;
        let mut e = *entry;
        e.blob_rel_offset = u32::try_from(
            arena_start
                .checked_add(arena.len())
                .ok_or(StyError::AddressSpaceOverflow)?,
        )
        .map_err(|_| StyError::CorruptFormat("sketch offset overflow"))?;
        e.blob_byte_len = u32::try_from(blob.len())
            .map_err(|_| StyError::CorruptFormat("sketch len overflow"))?;
        e.blob_crc32c_masked = compute_masked_crc(blob);
        entries.push(e);
        try_reserve_bytes(&mut arena, blob.len())?;
        arena.extend_from_slice(blob);
    }
    try_reserve_bytes(out, arena_start.saturating_add(arena.len()))?;
    for e in &entries {
        e.encode(out);
    }
    out.resize(arena_start, 0);
    out.extend_from_slice(&arena);
    Ok(())
}

fn decode_sketches_section(
    slice: &[u8],
    elem_count: u32,
) -> Result<Vec<(StySketchEntry, Vec<u8>)>, StyError> {
    let n = wire_len_to_usize(u64::from(elem_count))?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > MAX_PAGES_PER_FILE {
        return Err(StyError::CorruptFormat("sketch count exceeds cap"));
    }
    let dir_bytes = n
        .checked_mul(StySketchEntry::STRIDE)
        .ok_or(StyError::AddressSpaceOverflow)?;
    let arena_start = align_up_usize(dir_bytes, 8)?;
    let dir_slice = checked_subslice(slice, 0, dir_bytes, "truncated sketch directory")?;
    let (chunks, _) = dir_slice.as_chunks::<{ StySketchEntry::STRIDE }>();
    let mut out = try_vec(chunks.len())?;
    for chunk in chunks {
        let entry = StySketchEntry::decode(chunk)?;
        let off = wire_len_to_usize(u64::from(entry.blob_rel_offset))?;
        let blen = wire_len_to_usize(u64::from(entry.blob_byte_len))?;
        if off < arena_start || (off & 7) != 0 {
            return Err(StyError::CorruptFormat("misaligned sketch blob offset"));
        }
        let blob = checked_subslice(slice, off, blen, "sketch blob OOB")?;
        verify_masked_crc(blob, entry.blob_crc32c_masked, "sketch blob")?;
        let mut owned = try_vec(blob.len())?;
        owned.extend_from_slice(blob);
        out.push((entry, owned));
    }
    Ok(out)
}
