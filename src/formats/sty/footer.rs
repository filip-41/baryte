//! Ten-section `STFD` footer directory, deduplicated `StringPool`, full `LogicalType` schema
//! codec, and strict monotonic disjoint-interval layout validator (`#![forbid(unsafe_code)]`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::model::columnar::LogicalType;

use super::StyError;
use super::stats::{StySbbfDirEntry, StySketchEntry, StyZoneMapEntry};
pub(crate) use super::variant_shred::StyVariantShredNode;
use super::wire::{
    BlockCodec, FOOTER_HEADER_LEN, FOOTER_MAGIC, HEADER_LEN, LeCursor, MAJOR_VERSION,
    MAX_PAGES_PER_FILE, MAX_SCHEMA_COLUMNS, PageKind, Stage0Codec, StyHeader, StyTrailer,
    align_up_8, align_up_usize, cap_flags, check_disjoint, checked_subslice, compute_masked_crc,
    decode_varbytes_table, encode_varbytes_table, pad_to_align, push_le, time_unit_from_u8,
    try_reserve_bytes, try_vec, u8_enum, validate_cascade, verify_masked_crc, wire_len_to_usize,
    wire_record, xxh64_seed0,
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

u8_enum!(pub(crate) enum PhysicalType (StyError::CorruptFormat("unknown physical type")) {
    Null = 0, Bool = 1, Int32 = 2, Int64 = 3, UInt64 = 4, Int128 = 5,
    Float32 = 6, Float64 = 7, Binary = 8, Utf8 = 9, Container = 10,
});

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

u8_enum!(pub(crate) enum WireLogicalType (StyError::CorruptFormat("unknown wire logical type")) {
    Null = 0, Bool = 1, Int32 = 2, Int64 = 3, UInt64 = 4, Int128 = 5, Float64 = 6,
    Decimal128 = 7, Date32 = 8, Time64 = 9, Timestamp64 = 10, Duration = 11, Utf8 = 12,
    Binary = 13, Dict = 14, Variant = 15, Struct = 16, List = 17, Cst = 18,
});

u8_enum!(pub(crate) enum ColumnRole (StyError::CorruptFormat("unknown column role")) {
    Data = 0, VarMeta = 1, VarVal = 2, VarTyped = 3, VarObjGroup = 4,
    CstCol = 5, ListElem = 6, StructField = 7, DictValue = 8,
});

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
            .map_err(|_| StyError::CorruptFormat("pool overflow"))?;
        let next = self
            .bytes
            .len()
            .checked_add(data.len())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(StyError::CorruptFormat("pool off overflow"))?;
        try_reserve_bytes(&mut self.bytes, data.len())?;
        self.bytes.extend_from_slice(data);
        self.offsets.push(next);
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
            .ok_or(StyError::CorruptFormat("pool id OOB"))? as usize;
        let e = *self
            .offsets
            .get(idx + 1)
            .ok_or(StyError::CorruptFormat("pool id OOB"))? as usize;
        self.bytes
            .get(s..e)
            .ok_or(StyError::CorruptFormat("pool slice OOB"))
    }
    #[inline]
    pub(crate) fn get_str(&self, id: u32) -> Result<&str, StyError> {
        core::str::from_utf8(self.get_bytes(id)?).map_err(|_| StyError::CorruptFormat("pool UTF-8"))
    }
    pub(crate) fn encode(&self, out: &mut Vec<u8>) -> Result<(), StyError> {
        let slices: Vec<&[u8]> = self
            .offsets
            .windows(2)
            .map(|w| &self.bytes[w[0] as usize..w[1] as usize])
            .collect();
        let _ = encode_varbytes_table(&slices, true, out)?;
        Ok(())
    }
    pub(crate) fn decode(src: &[u8], elem_count: u32) -> Result<Self, StyError> {
        let n = wire_len_to_usize(u64::from(elem_count))?;
        if n == 0 && src.is_empty() {
            return Ok(Self::default());
        }
        let (offsets, payload, _) = decode_varbytes_table(src, n, true, false)?;
        let mut bytes = try_vec(payload.len())?;
        bytes.extend_from_slice(payload);
        Ok(Self { offsets, bytes })
    }
}

// ============================================================================
// Declarative Fixed-Stride Footer Section Records (`wire_record!`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StyFooterSectionEntry {
    pub(crate) rel_offset: u32,
    pub(crate) byte_len: u32,
    pub(crate) elem_count: u32,
    pub(crate) section_crc32c_masked: u32,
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
        let mut v = Vec::with_capacity(FOOTER_HEADER_LEN);
        v.extend_from_slice(&FOOTER_MAGIC);
        push_le!(
            v,
            self.format_version,
            self.section_count,
            self.table_row_count,
            self.table_raw_bytes,
            self.table_stored_bytes
        );
        for s in self.sections {
            push_le!(
                v,
                s.rel_offset,
                s.byte_len,
                s.elem_count,
                s.section_crc32c_masked
            );
        }
        v.as_chunks::<FOOTER_HEADER_LEN>().0[0]
    }
    fn decode(src: &[u8]) -> Result<Self, StyError> {
        let mut c = LeCursor::new(checked_subslice(
            src,
            0,
            FOOTER_HEADER_LEN,
            "trunc STFD header",
        )?);
        if c.arr::<4>()? != FOOTER_MAGIC {
            return Err(StyError::CorruptFormat("bad STFD magic"));
        }
        let (format_version, section_count) = (c.u16()?, c.u16()?);
        if format_version != MAJOR_VERSION {
            return Err(StyError::UnsupportedCapability("bad STFD ver"));
        }
        if usize::from(section_count) != NUM_SECTIONS {
            return Err(StyError::CorruptFormat("STFD sections != 10"));
        }
        let (table_row_count, table_raw_bytes, table_stored_bytes) = (c.u64()?, c.u64()?, c.u64()?);
        let mut sections = [StyFooterSectionEntry::default(); NUM_SECTIONS];
        for dst in &mut sections {
            *dst = StyFooterSectionEntry {
                rel_offset: c.u32()?,
                byte_len: c.u32()?,
                elem_count: c.u32()?,
                section_crc32c_masked: c.u32()?,
            };
        }
        Ok(Self {
            format_version,
            section_count,
            table_row_count,
            table_raw_bytes,
            table_stored_bytes,
            sections,
        })
    }
}

wire_record!(pub(crate) struct StyColumnDesc (32) {
    name_str_id: u32, parent_col_id: u32, physical_type: PhysicalType, logical_type: WireLogicalType,
    column_role: ColumnRole, nullability_flags: u8, type_param0: u32, ext_name_str_id: u32,
    col_zone_stat_idx: u32, col_ull_sketch_idx: u32, col_quant_sketch_idx: u32,
});
wire_record!(pub(crate) struct StyStripeDesc (32) {
    first_row_ordinal: u64, byte_offset_start: u64, byte_len_total: u64, row_count: u32, chunk_start_idx: u32,
});
wire_record!(pub(crate) struct StyColumnChunkDesc (64) {
    stripe_ordinal: u32, physical_col_id: u32, chunk_byte_offset: u64, stored_byte_len: u64,
    uncompressed_byte_len: u64, row_count: u32, null_count: u32, dict_page_idx: u32,
    first_data_page_idx: u32, data_page_count: u32, chunk_zone_stat_idx: u32,
    chunk_sbbf_idx: u32, chunk_sketch_idx: u32,
});
wire_record!(pub(crate) struct FooterPageDesc (48, pad = 4, "page desc reserved != 0") {
    frame_offset: u64, frame_padded_len: u32, stored_payload_len: u32, uncompressed_len: u32,
    first_row_in_stripe: u32, row_count: u32, null_count: u32, page_kind: PageKind,
    cascade_depth: u8, stage0_codec: Stage0Codec, stage1_codec: BlockCodec,
    payload_crc32c_masked: u32, zone_stat_idx: u32,
});
wire_record!(pub(crate) struct StyAuxSlabEntry (32, pad = 4, "aux slab reserved != 0") {
    key_str_id: u32, slab_kind: u16, slab_flags: u16, file_offset: u64,
    stored_byte_len: u64, slab_crc32c_masked: u32,
});

impl StyColumnChunkDesc {
    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        let s = Self::decode_raw(src)?;
        if s.null_count > s.row_count {
            return Err(StyError::CorruptFormat("chunk nulls > rows"));
        }
        Ok(s)
    }
}

impl FooterPageDesc {
    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        let s = Self::decode_raw(src)?;
        if s.null_count > s.row_count {
            return Err(StyError::CorruptFormat("page nulls > rows"));
        }
        validate_cascade(s.cascade_depth, s.stage0_codec, s.stage1_codec, 2)?;
        Ok(s)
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
        return Err(StyError::InvalidArgument("names/schema mismatch"));
    }
    let (mut cols, mut top) = (Vec::new(), try_vec(names.len())?);
    for (&name, ty) in names.iter().zip(types) {
        top.push(encode_type_node(
            name,
            ty,
            NONE_IDX,
            ColumnRole::Data,
            pool,
            &mut cols,
        )?);
    }
    if cols.len() > MAX_SCHEMA_COLUMNS {
        return Err(StyError::InvalidArgument("too many columns"));
    }
    Ok((cols, top))
}

fn encode_type_node(
    name: &str,
    ty: &LogicalType,
    parent_col_id: u32,
    role: ColumnRole,
    pool: &mut StringPoolBuilder,
    out: &mut Vec<StyColumnDesc>,
) -> Result<usize, StyError> {
    use WireLogicalType as W;
    let name_str_id = pool.intern_str(name)?;
    let (wire_lt, type_param0) = match ty {
        LogicalType::Null => (W::Null, 0),
        LogicalType::Bool => (W::Bool, 0),
        LogicalType::Int32 => (W::Int32, 0),
        LogicalType::Int64 => (W::Int64, 0),
        LogicalType::UInt64 => (W::UInt64, 0),
        LogicalType::Float64 => (W::Float64, 0),
        LogicalType::Decimal { precision, scale } => (
            W::Decimal128,
            u32::from(*precision) | (u32::from(*scale as u8) << 8),
        ),
        LogicalType::Date32 => (W::Date32, 0),
        LogicalType::Timestamp64 { unit, tz_id } => (
            W::Timestamp64,
            u32::from(*unit as u8) | (u32::from(*tz_id) << 8),
        ),
        LogicalType::Utf8 => (W::Utf8, 0),
        LogicalType::Binary => (W::Binary, 0),
        LogicalType::Dict { key_bits, .. } => (W::Dict, u32::from(*key_bits)),
        LogicalType::Variant => (W::Variant, 0),
        LogicalType::Struct(_) => (W::Struct, 0),
        LogicalType::List(_) => (W::List, 0),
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
        type_param0,
        ext_name_str_id: NONE_IDX,
        col_zone_stat_idx: NONE_IDX,
        col_ull_sketch_idx: NONE_IDX,
        col_quant_sketch_idx: NONE_IDX,
    });
    match ty {
        LogicalType::List(e) => {
            let _ = encode_type_node("item", e, my_id, ColumnRole::ListElem, pool, out)?;
        }
        LogicalType::Struct(fs) => {
            for (fnm, fty) in fs.iter() {
                let _ = encode_type_node(fnm, fty, my_id, ColumnRole::StructField, pool, out)?;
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
        return Err(StyError::CorruptFormat("too many columns"));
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
            return Err(StyError::UnsupportedCapability("CST col needs cst_slab"));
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
    use WireLogicalType as W;
    if depth > 64 {
        return Err(StyError::CorruptFormat("schema depth exceeded"));
    }
    let (c, kids) = (&cols[idx], &children[idx]);
    Ok(match c.logical_type {
        W::Null => LogicalType::Null,
        W::Bool => LogicalType::Bool,
        W::Int32 => LogicalType::Int32,
        W::Int64 | W::Time64 | W::Duration => LogicalType::Int64,
        W::UInt64 => LogicalType::UInt64,
        W::Int128 => LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        W::Float64 => LogicalType::Float64,
        W::Decimal128 => {
            let (p, s) = (
                (c.type_param0 & 0xFF) as u8,
                ((c.type_param0 >> 8) & 0xFF) as u8 as i8,
            );
            if p == 0 || p > 38 {
                return Err(StyError::CorruptFormat("bad Decimal precision"));
            }
            LogicalType::Decimal {
                precision: p,
                scale: s,
            }
        }
        W::Date32 => LogicalType::Date32,
        W::Timestamp64 => LogicalType::Timestamp64 {
            unit: time_unit_from_u8((c.type_param0 & 0xFF) as u8)?,
            tz_id: ((c.type_param0 >> 8) & 0xFFFF) as u16,
        },
        W::Utf8 => LogicalType::Utf8,
        W::Binary => LogicalType::Binary,
        W::Variant => LogicalType::Variant,
        W::Cst => return Err(StyError::UnsupportedCapability("Cst requires cst_slab")),
        W::List => {
            if kids.len() != 1 {
                return Err(StyError::CorruptFormat("List child != 1"));
            }
            LogicalType::List(Box::new(rebuild_logical_type(
                kids[0],
                cols,
                children,
                pool,
                depth + 1,
            )?))
        }
        W::Struct => {
            let mut fs = try_vec(kids.len())?;
            for &k in kids {
                fs.push((
                    pool.get_str(cols[k].name_str_id)?.into(),
                    rebuild_logical_type(k, cols, children, pool, depth + 1)?,
                ));
            }
            LogicalType::Struct(Arc::from(fs))
        }
        W::Dict => {
            let kb = (c.type_param0 & 0xFF) as u8;
            if kids.len() != 1 || !matches!(kb, 8 | 16 | 32) {
                return Err(StyError::CorruptFormat("bad Dict node"));
            }
            LogicalType::Dict {
                key_bits: kb,
                value_type: Box::new(rebuild_logical_type(
                    kids[0],
                    cols,
                    children,
                    pool,
                    depth + 1,
                )?),
            }
        }
    })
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
        let schema_fp = xxh64_seed0(&s_bytes[sec::SCHEMA_COLS]);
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
        let (mut out, mut hdr) = (alloc::vec![0u8; FOOTER_HEADER_LEN], self.header);
        (hdr.format_version, hdr.section_count) = (MAJOR_VERSION, NUM_SECTIONS as u16);
        for i in 0..NUM_SECTIONS {
            pad_to_align(&mut out, 8)?;
            hdr.sections[i] = StyFooterSectionEntry {
                rel_offset: u32::try_from(out.len())
                    .map_err(|_| StyError::CorruptFormat("footer off overflow"))?,
                byte_len: u32::try_from(s_bytes[i].len())
                    .map_err(|_| StyError::CorruptFormat("footer len overflow"))?,
                elem_count: u32::try_from(counts[i])
                    .map_err(|_| StyError::CorruptFormat("footer count overflow"))?,
                section_crc32c_masked: compute_masked_crc(&s_bytes[i]),
            };
            out.extend_from_slice(&s_bytes[i]);
        }
        pad_to_align(&mut out, 8)?;
        out[..FOOTER_HEADER_LEN].copy_from_slice(&hdr.encode());
        Ok((out, schema_fp))
    }

    pub(crate) fn decode(raw: &[u8]) -> Result<Self, StyError> {
        let header = StyFooterHeader::decode(raw)?;
        let (mut spans, mut slices) = ([(0u64, 0u64); NUM_SECTIONS], [&[][..]; NUM_SECTIONS]);
        for (i, entry) in header.sections.iter().enumerate() {
            let (off, len) = (
                wire_len_to_usize(u64::from(entry.rel_offset))?,
                wire_len_to_usize(u64::from(entry.byte_len))?,
            );
            if off < FOOTER_HEADER_LEN || (off & 7) != 0 {
                return Err(StyError::CorruptFormat("misaligned STFD section"));
            }
            let slice = checked_subslice(raw, off, len, "STFD section OOB")?;
            verify_masked_crc(slice, entry.section_crc32c_masked, "STFD section")?;
            (spans[i], slices[i]) = ((off as u64, (off + len) as u64), slice);
        }
        check_disjoint(&mut spans, "overlapping STFD sections")?;
        let ec = |i: usize| header.sections[i].elem_count;
        macro_rules! dec {
            ($sec:expr, $cap:expr, $f:expr) => {
                decode_fixed_section(slices[$sec], ec($sec), $cap, $f)?
            };
        }
        Ok(Self {
            header,
            string_pool: StringPool::decode(slices[sec::STRING_POOL], ec(sec::STRING_POOL))?,
            schema_raw_xxh64: xxh64_seed0(slices[sec::SCHEMA_COLS]),
            schema_cols: dec!(
                sec::SCHEMA_COLS,
                MAX_SCHEMA_COLUMNS,
                StyColumnDesc::decode_raw
            ),
            variant_shred: dec!(
                sec::VARIANT_SHRED,
                MAX_SCHEMA_COLUMNS,
                StyVariantShredNode::from_bytes
            ),
            stripes: dec!(sec::STRIPES, MAX_PAGES_PER_FILE, StyStripeDesc::decode_raw),
            col_chunks: dec!(
                sec::COL_CHUNKS,
                MAX_PAGES_PER_FILE,
                StyColumnChunkDesc::decode
            ),
            pages: dec!(sec::PAGE_INDEX, MAX_PAGES_PER_FILE, FooterPageDesc::decode),
            zone_maps: dec!(sec::ZONE_MAPS, MAX_PAGES_PER_FILE, StyZoneMapEntry::decode),
            sketches: decode_sketches_section(slices[sec::SKETCHES], ec(sec::SKETCHES))?,
            sbbf_dir: dec!(sec::SBBF_DIR, MAX_PAGES_PER_FILE, StySbbfDirEntry::decode),
            aux_slabs: dec!(
                sec::AUX_SLABS,
                MAX_SCHEMA_COLUMNS,
                StyAuxSlabEntry::decode_raw
            ),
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
            return Err(StyError::CorruptFormat("trailer/footer mismatch"));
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
                .ok_or(StyError::CorruptFormat("row_count overflow"))?;
            let stripe_end =
                checked_end(stripe.byte_offset_start, stripe.byte_len_total, "stripe")?;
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
                .ok_or(StyError::CorruptFormat("stripe chunk OOB"))?;
            let mut chunk_iv = try_vec::<(u64, u64)>(chunks.len())?;
            for (ci, chunk) in chunks.iter().enumerate() {
                if chunk.stripe_ordinal as usize != s_idx
                    || chunk.physical_col_id != schema.top_col_ids[ci]
                    || chunk.row_count != stripe.row_count
                {
                    return Err(StyError::CorruptFormat("chunk/stripe mismatch"));
                }
                check_opt_idx(chunk.chunk_zone_stat_idx, self.zone_maps.len(), "chk_zm")?;
                check_opt_idx(chunk.chunk_sbbf_idx, self.sbbf_dir.len(), "chk_sbbf")?;
                check_opt_idx(chunk.chunk_sketch_idx, self.sketches.len(), "chk_sk")?;
                let c_end = checked_end(chunk.chunk_byte_offset, chunk.stored_byte_len, "chunk")?;
                if chunk.stored_byte_len > 0 {
                    if (chunk.chunk_byte_offset & (align - 1)) != 0
                        || chunk.chunk_byte_offset < stripe.byte_offset_start
                        || c_end > stripe_end
                    {
                        return Err(StyError::CorruptFormat("chunk outside stripe"));
                    }
                    chunk_iv.push((chunk.chunk_byte_offset, c_end));
                }
                let (p_s, p_n) = (
                    wire_len_to_usize(u64::from(chunk.first_data_page_idx))?,
                    wire_len_to_usize(u64::from(chunk.data_page_count))?,
                );
                let p_e = p_s.checked_add(p_n).ok_or(StyError::AddressSpaceOverflow)?;
                let dpages = self
                    .pages
                    .get(p_s..p_e)
                    .ok_or(StyError::CorruptFormat("chunk data pages OOB"))?;
                let dict_span = if chunk.dict_page_idx != NONE_IDX {
                    let di = wire_len_to_usize(u64::from(chunk.dict_page_idx))?;
                    let dp = self
                        .pages
                        .get(di)
                        .ok_or(StyError::CorruptFormat("dict_page_idx OOB"))?;
                    if (di >= p_s && di < p_e) || dp.page_kind != PageKind::Dict {
                        return Err(StyError::CorruptFormat("invalid dict_page_idx"));
                    }
                    Some(check_page_in_chunk(dp, chunk, align, file_hdr.max_cascade)?)
                } else {
                    None
                };
                let (mut row_cur, mut prev_end) = (0u32, chunk.chunk_byte_offset);
                for p in dpages {
                    if p.page_kind != PageKind::Data {
                        return Err(StyError::CorruptFormat("data page kind != Data"));
                    }
                    let (ps_off, pe_off) =
                        check_page_in_chunk(p, chunk, align, file_hdr.max_cascade)?;
                    if dict_span.is_some_and(|(ds, de)| ps_off < de && ds < pe_off) {
                        return Err(StyError::CorruptFormat("dict page overlaps data page"));
                    }
                    check_opt_idx(p.zone_stat_idx, self.zone_maps.len(), "page_zm")?;
                    if p.first_row_in_stripe != row_cur || ps_off < prev_end {
                        return Err(StyError::CorruptFormat("non-contiguous data pages"));
                    }
                    prev_end = pe_off;
                    row_cur = row_cur
                        .checked_add(p.row_count)
                        .ok_or(StyError::CorruptFormat("page rows overflow"))?;
                }
                if row_cur != stripe.row_count {
                    return Err(StyError::CorruptFormat("pages != stripe rows"));
                }
            }
            check_disjoint(&mut chunk_iv, "overlapping chunks in stripe")?;
        }
        if total_rows != trailer.total_row_count {
            return Err(StyError::CorruptFormat("stripe row sum mismatch"));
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

#[inline]
fn checked_end(off: u64, len: u64, ctx: &'static str) -> Result<u64, StyError> {
    off.checked_add(len).ok_or(StyError::CorruptFormat(ctx))
}
#[inline]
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
    if offset < HEADER_LEN as u64
        || (offset & (align - 1)) != 0
        || checked_end(offset, len, "region")? > footer_off
    {
        return Err(StyError::CorruptFormat(ctx));
    }
    Ok(())
}

fn check_page_in_chunk(
    p: &FooterPageDesc,
    chunk: &StyColumnChunkDesc,
    align: u64,
    max_cascade: u8,
) -> Result<(u64, u64), StyError> {
    validate_cascade(p.cascade_depth, p.stage0_codec, p.stage1_codec, max_cascade)?;
    let (min_f, p_end, c_end) = (
        checked_end(64, u64::from(p.stored_payload_len), "page len")?,
        checked_end(p.frame_offset, u64::from(p.frame_padded_len), "page end")?,
        checked_end(chunk.chunk_byte_offset, chunk.stored_byte_len, "chunk end")?,
    );
    if (p.frame_offset & (align - 1)) != 0
        || u64::from(p.frame_padded_len) < min_f
        || p.frame_offset < chunk.chunk_byte_offset
        || p_end > c_end
    {
        return Err(StyError::CorruptFormat("page outside/misaligned in chunk"));
    }
    Ok((p.frame_offset, p_end))
}

fn decode_fixed_section<T, const STRIDE: usize>(
    slice: &[u8],
    elem_count: u32,
    max_elems: usize,
    decode_fn: fn(&[u8; STRIDE]) -> Result<T, StyError>,
) -> Result<Vec<T>, StyError> {
    let n = wire_len_to_usize(u64::from(elem_count))?;
    if n > max_elems
        || slice.len()
            != n.checked_mul(STRIDE)
                .ok_or(StyError::AddressSpaceOverflow)?
    {
        return Err(StyError::CorruptFormat("section elem_count/len mismatch"));
    }
    let chunks = slice.as_chunks::<STRIDE>().0;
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
        .map_err(|_| StyError::CorruptFormat("sketch off"))?;
        e.blob_byte_len =
            u32::try_from(blob.len()).map_err(|_| StyError::CorruptFormat("sketch len"))?;
        e.blob_crc32c_masked = compute_masked_crc(blob);
        entries.push(e);
        try_reserve_bytes(&mut arena, blob.len())?;
        arena.extend_from_slice(blob);
    }
    try_reserve_bytes(out, arena_start.saturating_add(arena.len()))?;
    entries.iter().for_each(|e| e.encode(out));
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
    let dir_bytes = n
        .checked_mul(StySketchEntry::STRIDE)
        .ok_or(StyError::AddressSpaceOverflow)?;
    let arena_start = align_up_usize(dir_bytes, 8)?;
    let entries = decode_fixed_section(
        checked_subslice(slice, 0, dir_bytes, "trunc sketch dir")?,
        elem_count,
        MAX_PAGES_PER_FILE,
        StySketchEntry::decode_raw,
    )?;
    let mut intervals = try_vec::<(u64, u64)>(entries.len())?;
    for e in &entries {
        let (off, blen) = (
            wire_len_to_usize(u64::from(e.blob_rel_offset))?,
            wire_len_to_usize(u64::from(e.blob_byte_len))?,
        );
        let end = off
            .checked_add(blen)
            .ok_or(StyError::AddressSpaceOverflow)?;
        if off < arena_start || (off & 7) != 0 || end > slice.len() {
            return Err(StyError::CorruptFormat("invalid sketch blob range"));
        }
        intervals.push((off as u64, end as u64));
    }
    check_disjoint(&mut intervals, "overlapping sketch blobs")?;
    let mut out = try_vec(entries.len())?;
    for e in entries {
        let blob =
            &slice[e.blob_rel_offset as usize..(e.blob_rel_offset + e.blob_byte_len) as usize];
        verify_masked_crc(blob, e.blob_crc32c_masked, "sketch blob")?;
        let mut owned = try_vec(blob.len())?;
        owned.extend_from_slice(blob);
        out.push((e, owned));
    }
    Ok(out)
}
