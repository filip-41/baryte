//! Apache Parquet VARIANT v1 Auto-Shredder, 4-State Reconstructor, and Sound Predicate-Skipping
//! Gate (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Implements Paper E's `.sty` Footer Section 2 (`StyVariantShredNode`, 24 B) wire descriptor,
//! sample-based schema discovery (`ObjectGroup`, `Array3Level`, primitive leaves), shredding into
//! `(residual_value, typed_value)` columns under a unified top-level metadata dictionary, strict
//! 4-state zero-panic reconstruction, and sound zone-map skipping gated on `RESIDUAL_ALL_NULL`.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use core::fmt;

/// Wire size of one `StyVariantShredNode` entry in `.sty` Footer Section 2 (`VariantShred`).
pub(crate) const STY_VARIANT_SHRED_NODE_LEN: usize = 24;
/// `StyVariantShredNode::shred_flags` bit 0: `residual_value_col_id` is all-null across the file.
pub(crate) const SHRED_FLAG_RESIDUAL_ALL_NULL: u8 = 1 << 0;
/// Sentinel column id indicating an omitted `residual_value` or unshredded `typed_value` column.
pub(crate) const SHRED_COL_NONE: u32 = u32::MAX;

/// Structural kind of a `StyVariantShredNode` in Footer Section 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum ShredKind {
    /// Root VARIANT column entry.
    Root = 0,
    /// Shredded primitive leaf column.
    PrimitiveLeaf = 1,
    /// Shredded object group with named child subcolumns.
    ObjectGroup = 2,
    /// Shredded 3-level array (`offsets` + required element group).
    Array3Level = 3,
}

impl ShredKind {
    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Root),
            1 => Some(Self::PrimitiveLeaf),
            2 => Some(Self::ObjectGroup),
            3 => Some(Self::Array3Level),
            _ => None,
        }
    }
}

/// Error returned while validating, shredding, or reconstructing Parquet VARIANT v1 columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum VariantShredError {
    /// Wire buffer ended before the expected descriptor or payload completed.
    Truncated(&'static str),
    /// Invalid VARIANT binary encoding, illegal 4-state combination, duplicate key, or bad wire field.
    Corrupt(&'static str),
    /// Allocation failed or container nesting depth exceeded `MAX_VARIANT_DEPTH`.
    OutOfMemory,
    /// Unsupported shred kind, flag, or schema configuration.
    Unsupported(&'static str),
}

impl fmt::Display for VariantShredError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated(msg) => write!(f, "truncated variant shred data: {msg}"),
            Self::Corrupt(msg) => write!(f, "invalid variant shredding: {msg}"),
            Self::OutOfMemory => f.write_str("variant shred memory or depth limit exceeded"),
            Self::Unsupported(msg) => write!(f, "unsupported variant shred layout: {msg}"),
        }
    }
}

impl core::error::Error for VariantShredError {}

/// 24-byte wire descriptor stored in `.sty` Footer Section 2 (`VariantShred`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct StyVariantShredNode {
    /// Logical root VARIANT column id.
    pub root_variant_col_id: u32,
    /// Top-level `ColumnRole::VarMeta` metadata dictionary column id.
    pub metadata_col_id: u32,
    /// `ColumnRole::VarVal` residual binary column id, or `SHRED_COL_NONE` if omitted.
    pub residual_value_col_id: u32,
    /// `ColumnRole::VarTyped` / `VarObjGroup` column id, or `SHRED_COL_NONE` if unshredded.
    pub typed_value_col_id: u32,
    /// StringPool id of the field path name (resolved strictly by name, never position).
    pub field_path_str_id: u32,
    /// Node structural kind.
    pub shred_kind: ShredKind,
    /// Bitflag mask (`SHRED_FLAG_RESIDUAL_ALL_NULL`).
    pub shred_flags: u8,
}

impl StyVariantShredNode {
    /// Serializes this 24-byte descriptor in little-endian wire layout.
    #[must_use]
    pub(crate) fn to_bytes(self) -> [u8; STY_VARIANT_SHRED_NODE_LEN] {
        let mut out = [0u8; STY_VARIANT_SHRED_NODE_LEN];
        out[0..4].copy_from_slice(&self.root_variant_col_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.metadata_col_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.residual_value_col_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.typed_value_col_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.field_path_str_id.to_le_bytes());
        out[20] = self.shred_kind as u8;
        out[21] = self.shred_flags;
        out
    }

    /// Parses and validates a 24-byte `StyVariantShredNode` from `src`.
    pub(crate) fn from_bytes(src: &[u8]) -> Result<Self, VariantShredError> {
        let Some(buf) = src.get(..STY_VARIANT_SHRED_NODE_LEN) else {
            return Err(VariantShredError::Truncated("StyVariantShredNode"));
        };
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let shred_kind = ShredKind::from_u8(buf[20])
            .ok_or(VariantShredError::Unsupported("unknown shred_kind"))?;
        let shred_flags = buf[21];
        if (shred_flags & !SHRED_FLAG_RESIDUAL_ALL_NULL) != 0 || buf[22] != 0 || buf[23] != 0 {
            return Err(VariantShredError::Corrupt(
                "invalid StyVariantShredNode flags or reserved bytes",
            ));
        }
        Ok(Self {
            root_variant_col_id: u32_at(0),
            metadata_col_id: u32_at(4),
            residual_value_col_id: u32_at(8),
            typed_value_col_id: u32_at(12),
            field_path_str_id: u32_at(16),
            shred_kind,
            shred_flags,
        })
    }

    /// Returns `true` if the file-level flag certifies `residual_value_col_id` is all-null.
    #[inline]
    #[must_use]
    pub(crate) const fn is_residual_all_null(self) -> bool {
        self.residual_value_col_id == SHRED_COL_NONE
            || (self.shred_flags & SHRED_FLAG_RESIDUAL_ALL_NULL) != 0
    }
}

#[cfg(feature = "__columnar")]
mod columnar_impl {
    use alloc::boxed::Box;
    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use core::cmp::Ordering;

    use super::VariantShredError;
    use crate::model::columnar::{
        BufferBacking, BufferBackingList, CmpOp, ColumnData, ColumnStats, ColumnVector,
        LogicalType, MAX_VARIANT_DEPTH, PredicateOp, ScalarValue, ScanPredicate, TimeUnit,
        VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantMetadata,
        VariantMetadataBuilder, VariantRef, eval_stats_may_match, pack_variant_view, variant_enc,
    };

    const VARIANT_NULL_BYTES: [u8; 1] = [0x00];

    /// Supported Parquet VARIANT Shredding v1 primitive leaf types.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub(crate) enum ShredPrimType {
        Bool,
        Int8,
        Int16,
        Int32,
        Int64,
        Float32,
        Float64,
        Decimal4 { scale: i8 },
        Decimal8 { scale: i8 },
        Decimal16 { scale: i8 },
        Date32,
        Timestamp64 { tz_id: u16, unit: TimeUnit },
        Utf8,
        Binary,
    }

    impl ShredPrimType {
        pub(crate) const fn logical_type(self) -> LogicalType {
            match self {
                Self::Bool => LogicalType::Bool,
                Self::Int8 | Self::Int16 | Self::Int32 => LogicalType::Int32,
                Self::Int64 => LogicalType::Int64,
                Self::Float32 | Self::Float64 => LogicalType::Float64,
                Self::Decimal4 { scale } => LogicalType::Decimal {
                    precision: 9,
                    scale,
                },
                Self::Decimal8 { scale } => LogicalType::Decimal {
                    precision: 18,
                    scale,
                },
                Self::Decimal16 { scale } => LogicalType::Decimal {
                    precision: 38,
                    scale,
                },
                Self::Date32 => LogicalType::Date32,
                Self::Timestamp64 { tz_id, unit } => LogicalType::Timestamp64 { unit, tz_id },
                Self::Utf8 => LogicalType::Utf8,
                Self::Binary => LogicalType::Binary,
            }
        }
    }

    /// Recursive shredding schema tree discovered from a sample or provided explicitly.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum ShredSchema {
        /// Keep values unshredded in `residual_value`.
        Unshredded,
        /// Shred matching primitives into a typed leaf column.
        Primitive(ShredPrimType),
        /// Shred an object into named child subcolumns (sorted lexicographically by field name).
        Object(Vec<(Box<str>, ShredSchema)>),
        /// Shred a homogeneous array into 3-level `(offsets, elements)` columns.
        Array(Box<ShredSchema>),
    }

    /// Tunable thresholds for automatic VARIANT v1 schema discovery.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct ShredConfig {
        pub sample_rows: usize,
        pub min_key_presence_pct: u8,
        pub min_type_purity_pct: u8,
        pub max_object_fields: usize,
        pub max_depth: usize,
    }

    impl Default for ShredConfig {
        fn default() -> Self {
            Self {
                sample_rows: 256,
                min_key_presence_pct: 50,
                min_type_purity_pct: 70,
                max_object_fields: 64,
                max_depth: 8,
            }
        }
    }

    /// Compact nullable binary column storing per-row `residual_value` VARIANT payloads.
    #[derive(Debug, Clone)]
    pub(crate) struct ResidualColumn {
        pub validity: ValidityBitmap,
        pub offsets: Vec<u32>,
        pub data: Vec<u8>,
        pub null_count: usize,
    }

    impl ResidualColumn {
        #[must_use]
        pub(crate) fn with_capacity(rows: usize) -> Self {
            let mut offsets = Vec::with_capacity(rows.saturating_add(1));
            offsets.push(0);
            Self {
                validity: ValidityBitmap::with_capacity(rows),
                offsets,
                data: Vec::new(),
                null_count: 0,
            }
        }

        #[inline]
        pub(crate) fn push_null(&mut self) {
            self.validity.push(false);
            self.offsets.push(self.data.len() as u32);
            self.null_count += 1;
        }

        #[inline]
        pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), VariantShredError> {
            let end = self
                .data
                .len()
                .checked_add(bytes.len())
                .ok_or(VariantShredError::OutOfMemory)?;
            let off = u32::try_from(end).map_err(|_| VariantShredError::OutOfMemory)?;
            self.data.extend_from_slice(bytes);
            self.validity.push(true);
            self.offsets.push(off);
            Ok(())
        }

        pub(crate) fn len(&self) -> usize {
            self.validity.len()
        }
        pub(crate) const fn is_all_null(&self) -> bool {
            self.null_count == self.validity.len()
        }
        pub(crate) fn get(&self, row: usize) -> Result<Option<&[u8]>, VariantShredError> {
            if row >= self.validity.len() {
                return Err(VariantShredError::Corrupt("residual row out of bounds"));
            }
            if !self.validity.is_valid(row) {
                return Ok(None);
            }
            Ok(Some(get_var_slice(&self.offsets, &self.data, row)?))
        }
    }

    #[inline]
    fn get_var_slice<'a>(
        offsets: &[u32],
        data: &'a [u8],
        row: usize,
    ) -> Result<&'a [u8], VariantShredError> {
        let s = *offsets
            .get(row)
            .ok_or(VariantShredError::Corrupt("offset start OOB"))? as usize;
        let e = *offsets
            .get(row + 1)
            .ok_or(VariantShredError::Corrupt("offset end OOB"))? as usize;
        if e < s || e > data.len() {
            return Err(VariantShredError::Corrupt("offset range invalid"));
        }
        Ok(&data[s..e])
    }

    /// Physical backing buffer for a shredded primitive `typed_value` leaf (1:1 with Parquet
    /// VARIANT Shredding v1 physical types).
    #[derive(Debug, Clone)]
    pub(crate) enum TypedPrimBuf {
        Bool(Vec<u8>),
        I32(Vec<i32>),
        I64(Vec<i64>),
        I128(Vec<i128>),
        F32(Vec<f32>),
        F64(Vec<f64>),
        Var { offsets: Vec<u32>, data: Vec<u8> },
    }

    /// Typed primitive leaf pairing its logical `ShredPrimType` with its physical `TypedPrimBuf`.
    #[derive(Debug, Clone)]
    pub(crate) struct TypedPrimValues {
        pub prim_type: ShredPrimType,
        pub buf: TypedPrimBuf,
    }

    impl TypedPrimValues {
        pub(crate) fn new(prim_type: ShredPrimType, buf: TypedPrimBuf) -> Self {
            Self { prim_type, buf }
        }

        fn with_capacity(prim_type: ShredPrimType, rows: usize) -> Self {
            let buf = match prim_type {
                ShredPrimType::Bool => TypedPrimBuf::Bool(Vec::with_capacity(rows)),
                ShredPrimType::Int8
                | ShredPrimType::Int16
                | ShredPrimType::Int32
                | ShredPrimType::Decimal4 { .. }
                | ShredPrimType::Date32 => TypedPrimBuf::I32(Vec::with_capacity(rows)),
                ShredPrimType::Int64
                | ShredPrimType::Decimal8 { .. }
                | ShredPrimType::Timestamp64 { .. } => TypedPrimBuf::I64(Vec::with_capacity(rows)),
                ShredPrimType::Decimal16 { .. } => TypedPrimBuf::I128(Vec::with_capacity(rows)),
                ShredPrimType::Float32 => TypedPrimBuf::F32(Vec::with_capacity(rows)),
                ShredPrimType::Float64 => TypedPrimBuf::F64(Vec::with_capacity(rows)),
                ShredPrimType::Utf8 | ShredPrimType::Binary => {
                    let mut offsets = Vec::with_capacity(rows.saturating_add(1));
                    offsets.push(0);
                    TypedPrimBuf::Var {
                        offsets,
                        data: Vec::new(),
                    }
                }
            };
            Self { prim_type, buf }
        }

        #[inline]
        #[must_use]
        pub(crate) const fn prim_type(&self) -> ShredPrimType {
            self.prim_type
        }

        fn len(&self) -> usize {
            match &self.buf {
                TypedPrimBuf::Bool(v) => v.len(),
                TypedPrimBuf::I32(v) => v.len(),
                TypedPrimBuf::I64(v) => v.len(),
                TypedPrimBuf::I128(v) => v.len(),
                TypedPrimBuf::F32(v) => v.len(),
                TypedPrimBuf::F64(v) => v.len(),
                TypedPrimBuf::Var { offsets, .. } => offsets.len().saturating_sub(1),
            }
        }

        fn push_placeholder(&mut self) {
            match &mut self.buf {
                TypedPrimBuf::Bool(v) => v.push(0),
                TypedPrimBuf::I32(v) => v.push(0),
                TypedPrimBuf::I64(v) => v.push(0),
                TypedPrimBuf::I128(v) => v.push(0),
                TypedPrimBuf::F32(v) => v.push(0.0),
                TypedPrimBuf::F64(v) => v.push(0.0),
                TypedPrimBuf::Var { offsets, data } => offsets.push(data.len() as u32),
            }
        }

        fn try_push_variant(&mut self, vref: VariantRef<'_>) -> Result<bool, VariantShredError> {
            let as_int = match vref {
                VariantRef::Int8(n) => Some((i64::from(n), 1u8)),
                VariantRef::Int16(n) => Some((i64::from(n), 2)),
                VariantRef::Int32(n) => Some((i64::from(n), 3)),
                VariantRef::Int64(n) => Some((n, 4)),
                _ => None,
            };
            if let Some((n, w)) = as_int {
                match (self.prim_type, &mut self.buf) {
                    (ShredPrimType::Int8, TypedPrimBuf::I32(v)) if w <= 1 => v.push(n as i32),
                    (ShredPrimType::Int16, TypedPrimBuf::I32(v)) if w <= 2 => v.push(n as i32),
                    (ShredPrimType::Int32, TypedPrimBuf::I32(v)) if w <= 3 => v.push(n as i32),
                    (ShredPrimType::Int64, TypedPrimBuf::I64(v)) => v.push(n),
                    _ => return Ok(false),
                }
                return Ok(true);
            }
            match (self.prim_type, &mut self.buf, vref) {
                (ShredPrimType::Bool, TypedPrimBuf::Bool(v), VariantRef::Bool(b)) => {
                    v.push(u8::from(b));
                }
                (ShredPrimType::Date32, TypedPrimBuf::I32(v), VariantRef::Date32(n)) => v.push(n),
                (
                    ShredPrimType::Decimal4 { scale },
                    TypedPrimBuf::I32(v),
                    VariantRef::Decimal4 { value, scale: s },
                ) if scale == s => v.push(value),
                (
                    ShredPrimType::Decimal8 { scale },
                    TypedPrimBuf::I64(v),
                    VariantRef::Decimal8 { value, scale: s },
                ) if scale == s => v.push(value),
                (
                    ShredPrimType::Timestamp64 { tz_id, unit },
                    TypedPrimBuf::I64(v),
                    VariantRef::Timestamp64 {
                        ticks,
                        tz_id: tz,
                        unit: u,
                    },
                ) if tz_id == tz && unit == u => v.push(ticks),
                (
                    ShredPrimType::Decimal16 { scale },
                    TypedPrimBuf::I128(v),
                    VariantRef::Decimal16 { value, scale: s },
                ) if scale == s => v.push(value),
                (ShredPrimType::Float32, TypedPrimBuf::F32(v), VariantRef::Float64(f))
                    if f64::from(f as f32).to_bits() == f.to_bits() =>
                {
                    v.push(f as f32);
                }
                (ShredPrimType::Float64, TypedPrimBuf::F64(v), VariantRef::Float64(f)) => v.push(f),
                (ShredPrimType::Utf8, TypedPrimBuf::Var { offsets, data }, VariantRef::Str(s))
                | (
                    ShredPrimType::Binary,
                    TypedPrimBuf::Var { offsets, data },
                    VariantRef::Binary(s),
                ) => {
                    let next = data
                        .len()
                        .checked_add(s.len())
                        .ok_or(VariantShredError::OutOfMemory)?;
                    offsets.push(u32::try_from(next).map_err(|_| VariantShredError::OutOfMemory)?);
                    data.extend_from_slice(s);
                }
                _ => return Ok(false),
            }
            Ok(true)
        }

        fn encode_row_variant(
            &self,
            row: usize,
            out: &mut Vec<u8>,
        ) -> Result<(), VariantShredError> {
            macro_rules! at {
                ($v:expr) => {
                    *$v.get(row)
                        .ok_or(VariantShredError::Corrupt("typed primitive row OOB"))?
                };
            }
            match (self.prim_type, &self.buf) {
                (ShredPrimType::Bool, TypedPrimBuf::Bool(v)) => {
                    variant_enc::encode_bool(out, at!(v) != 0);
                }
                (ShredPrimType::Int8, TypedPrimBuf::I32(v)) => {
                    variant_enc::encode_i8(out, at!(v) as i8);
                }
                (ShredPrimType::Int16, TypedPrimBuf::I32(v)) => {
                    variant_enc::encode_i16(out, at!(v) as i16);
                }
                (ShredPrimType::Int32, TypedPrimBuf::I32(v)) => {
                    variant_enc::encode_i32(out, at!(v))
                }
                (ShredPrimType::Decimal4 { scale }, TypedPrimBuf::I32(v)) => {
                    variant_enc::encode_decimal4(out, at!(v), scale);
                }
                (ShredPrimType::Date32, TypedPrimBuf::I32(v)) => {
                    variant_enc::encode_date32(out, at!(v));
                }
                (ShredPrimType::Int64, TypedPrimBuf::I64(v)) => {
                    variant_enc::encode_i64(out, at!(v))
                }
                (ShredPrimType::Decimal8 { scale }, TypedPrimBuf::I64(v)) => {
                    variant_enc::encode_decimal8(out, at!(v), scale);
                }
                (ShredPrimType::Timestamp64 { tz_id, unit }, TypedPrimBuf::I64(v)) => {
                    if !variant_enc::encode_timestamp64(out, at!(v), tz_id, unit) {
                        return Err(VariantShredError::Corrupt("timestamp encode overflow"));
                    }
                }
                (ShredPrimType::Decimal16 { scale }, TypedPrimBuf::I128(v)) => {
                    variant_enc::encode_decimal16(out, at!(v), scale);
                }
                (ShredPrimType::Float32, TypedPrimBuf::F32(v)) => {
                    variant_enc::encode_f64(out, f64::from(at!(v)));
                }
                (ShredPrimType::Float64, TypedPrimBuf::F64(v)) => {
                    variant_enc::encode_f64(out, at!(v));
                }
                (ShredPrimType::Utf8, TypedPrimBuf::Var { offsets, data }) => {
                    variant_enc::encode_str(out, get_var_slice(offsets, data, row)?);
                }
                (ShredPrimType::Binary, TypedPrimBuf::Var { offsets, data }) => {
                    variant_enc::encode_binary(out, get_var_slice(offsets, data, row)?);
                }
                _ => return Err(VariantShredError::Corrupt("typed prim buffer mismatch")),
            }
            Ok(())
        }

        fn to_column_vector(
            &self,
            validity: &ValidityBitmap,
        ) -> Result<ColumnVector<'static>, VariantShredError> {
            let opt_valid = (!validity.all_are_valid()).then(|| validity.clone());
            let data = match &self.buf {
                TypedPrimBuf::Bool(v) => ColumnData::FlatBool(v.clone()),
                TypedPrimBuf::I32(v) => ColumnData::FlatI32(v.clone()),
                TypedPrimBuf::I64(v) => ColumnData::FlatI64(v.clone()),
                TypedPrimBuf::I128(v) => ColumnData::FlatI128(v.clone()),
                TypedPrimBuf::F32(v) => {
                    ColumnData::FlatF64(v.iter().map(|&x| f64::from(x)).collect())
                }
                TypedPrimBuf::F64(v) => ColumnData::FlatF64(v.clone()),
                TypedPrimBuf::Var { offsets, data } => {
                    let rows = offsets.len().saturating_sub(1);
                    let (mut views, mut pack, mut bufs) = (
                        Vec::with_capacity(rows),
                        Vec::new(),
                        BufferBackingList::Empty,
                    );
                    for r in 0..rows {
                        views.push(
                            pack_variant_view(
                                get_var_slice(offsets, data, r)?,
                                &mut pack,
                                &mut bufs,
                                None,
                            )
                            .ok_or(VariantShredError::OutOfMemory)?,
                        );
                    }
                    if !pack.is_empty() {
                        let _ = bufs.push(BufferBacking::from_vec(pack));
                    }
                    ColumnData::StringView {
                        views,
                        buffers: bufs,
                    }
                }
            };
            Ok(ColumnVector::with_validity(
                self.prim_type.logical_type(),
                data,
                opt_valid,
            ))
        }
    }

    /// Typed half (`typed_value`) of a `ShreddedNode`.
    #[derive(Debug, Clone)]
    pub(crate) enum ShredTypedData {
        Primitive {
            validity: ValidityBitmap,
            values: TypedPrimValues,
        },
        Object {
            validity: ValidityBitmap,
            fields: Vec<(Box<str>, ShreddedNode)>,
        },
        Array {
            validity: ValidityBitmap,
            offsets: Vec<u32>,
            elements: Box<ShreddedNode>,
        },
    }

    /// One node in a shredded Parquet VARIANT v1 column tree pairing `(residual_value, typed_value)`.
    #[derive(Debug, Clone)]
    pub(crate) struct ShreddedNode {
        pub row_count: usize,
        pub residual_value: Option<ResidualColumn>,
        pub typed_value: Option<ShredTypedData>,
    }

    impl ShreddedNode {
        pub(crate) fn is_residual_all_null(&self) -> bool {
            self.residual_value
                .as_ref()
                .is_none_or(ResidualColumn::is_all_null)
        }
        pub(crate) fn residual_null_count(&self) -> usize {
            self.residual_value
                .as_ref()
                .map_or(self.row_count, |r| r.null_count)
        }
    }

    /// Complete shredded Parquet VARIANT v1 column with unified top-level metadata dictionary.
    #[derive(Debug, Clone)]
    pub(crate) struct ShreddedVariant {
        pub metadata: Vec<u8>,
        pub root: ShreddedNode,
    }

    /// Metadata gating whether zone-map / SBBF pruning on a shredded leaf is sound.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct ShredSkipMeta {
        pub shred_type: ShredPrimType,
        pub residual_all_null: bool,
        pub parent_all_shredded_objects: bool,
        pub has_nan: bool,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SampleKind {
        Prim(ShredPrimType),
        Int,
        Object,
        Array,
    }

    /// Infers a `ShredSchema` by sampling up to `cfg.sample_rows` rows of `col`.
    #[must_use]
    pub(crate) fn discover_shred_schema(col: &VariantColumn<'_>, cfg: &ShredConfig) -> ShredSchema {
        if col.is_empty() || cfg.max_depth == 0 {
            return ShredSchema::Unshredded;
        }
        let sample_n = col.len().min(cfg.sample_rows.max(1));
        let step = (col.len() / sample_n).max(1);
        let mut refs = Vec::with_capacity(sample_n);
        let mut row = 0usize;
        while row < col.len() && refs.len() < sample_n {
            if let Some(v) = col.value_ref(row) {
                refs.push(v);
            }
            row += step;
        }
        infer_schema(&refs, cfg, cfg.max_depth.min(MAX_VARIANT_DEPTH))
    }

    fn infer_schema(refs: &[VariantRef<'_>], cfg: &ShredConfig, rem_depth: usize) -> ShredSchema {
        let mut counts: Vec<(SampleKind, usize)> = Vec::new();
        let (mut non_null, mut max_iw) = (0usize, 0u8);
        for &v in refs {
            let k = match v {
                VariantRef::Null => continue,
                VariantRef::Bool(_) => SampleKind::Prim(ShredPrimType::Bool),
                VariantRef::Int8(_) => {
                    max_iw = max_iw.max(1);
                    SampleKind::Int
                }
                VariantRef::Int16(_) => {
                    max_iw = max_iw.max(2);
                    SampleKind::Int
                }
                VariantRef::Int32(_) => {
                    max_iw = max_iw.max(3);
                    SampleKind::Int
                }
                VariantRef::Int64(_) => {
                    max_iw = max_iw.max(4);
                    SampleKind::Int
                }
                VariantRef::Float64(_) => SampleKind::Prim(ShredPrimType::Float64),
                VariantRef::Decimal4 { scale, .. } => {
                    SampleKind::Prim(ShredPrimType::Decimal4 { scale })
                }
                VariantRef::Decimal8 { scale, .. } => {
                    SampleKind::Prim(ShredPrimType::Decimal8 { scale })
                }
                VariantRef::Decimal16 { scale, .. } => {
                    SampleKind::Prim(ShredPrimType::Decimal16 { scale })
                }
                VariantRef::Date32(_) => SampleKind::Prim(ShredPrimType::Date32),
                VariantRef::Timestamp64 { tz_id, unit, .. } => {
                    SampleKind::Prim(ShredPrimType::Timestamp64 { tz_id, unit })
                }
                VariantRef::Str(_) => SampleKind::Prim(ShredPrimType::Utf8),
                VariantRef::Binary(_) => SampleKind::Prim(ShredPrimType::Binary),
                VariantRef::Object(_) => SampleKind::Object,
                VariantRef::Array(_) => SampleKind::Array,
            };
            non_null += 1;
            if let Some(e) = counts.iter_mut().find(|(sk, _)| *sk == k) {
                e.1 += 1;
            } else {
                counts.push((k, 1));
            }
        }
        let Some(&(dom, dom_cnt)) = counts.iter().max_by_key(|&&(_, c)| c) else {
            return ShredSchema::Unshredded;
        };
        if dom_cnt * 100 < non_null * usize::from(cfg.min_type_purity_pct) {
            return ShredSchema::Unshredded;
        }
        match dom {
            SampleKind::Prim(pt) => ShredSchema::Primitive(pt),
            SampleKind::Int => ShredSchema::Primitive(match max_iw {
                1 => ShredPrimType::Int8,
                2 => ShredPrimType::Int16,
                3 => ShredPrimType::Int32,
                _ => ShredPrimType::Int64,
            }),
            SampleKind::Object if rem_depth > 0 => {
                let mut key_vals: BTreeMap<&[u8], Vec<VariantRef<'_>>> = BTreeMap::new();
                let mut obj_cnt = 0usize;
                for &v in refs {
                    if let VariantRef::Object(obj) = v {
                        obj_cnt += 1;
                        for idx in 0..obj.len() {
                            if let Some((k, val)) = obj.get_at(idx) {
                                key_vals.entry(k).or_default().push(val);
                            }
                        }
                    }
                }
                let mut cands: Vec<(&str, usize, Vec<VariantRef<'_>>)> = key_vals
                    .into_iter()
                    .filter_map(|(k, vals)| {
                        (vals.len() * 100 >= obj_cnt * usize::from(cfg.min_key_presence_pct))
                            .then(|| core::str::from_utf8(k).ok().map(|s| (s, vals.len(), vals)))
                            .flatten()
                    })
                    .collect();
                cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
                cands.truncate(cfg.max_object_fields);
                cands.sort_unstable_by(|a, b| a.0.cmp(b.0));
                let fields: Vec<(Box<str>, ShredSchema)> = cands
                    .into_iter()
                    .map(|(k, _, vals)| (Box::from(k), infer_schema(&vals, cfg, rem_depth - 1)))
                    .collect();
                if fields.is_empty() {
                    ShredSchema::Unshredded
                } else {
                    ShredSchema::Object(fields)
                }
            }
            SampleKind::Array if rem_depth > 0 => {
                let cap = cfg.sample_rows.saturating_mul(8).max(64);
                let mut elems = Vec::new();
                for &v in refs {
                    if let VariantRef::Array(arr) = v {
                        for i in 0..arr.len() {
                            if elems.len() >= cap {
                                break;
                            }
                            if let Some(ev) = arr.get(i) {
                                elems.push(ev);
                            }
                        }
                    }
                }
                ShredSchema::Array(Box::new(infer_schema(&elems, cfg, rem_depth - 1)))
            }
            _ => ShredSchema::Unshredded,
        }
    }

    fn intern_schema_keys(schema: &ShredSchema, mb: &mut VariantMetadataBuilder) {
        match schema {
            ShredSchema::Object(fields) => {
                for (name, sub) in fields {
                    mb.intern(name.as_bytes());
                    intern_schema_keys(sub, mb);
                }
            }
            ShredSchema::Array(elem) => intern_schema_keys(elem, mb),
            ShredSchema::Unshredded | ShredSchema::Primitive(_) => {}
        }
    }

    fn build_unified_metadata(
        col: &VariantColumn<'_>,
        schema: &ShredSchema,
    ) -> Result<Vec<u8>, VariantShredError> {
        let mut mb = VariantMetadataBuilder::new();
        intern_schema_keys(schema, &mut mb);
        let n = if col.metadata.is_shared() {
            1
        } else {
            col.len()
        };
        for row in 0..n {
            let meta = VariantMetadata::parse(col.meta_for_row(row))
                .ok_or(VariantShredError::Corrupt("invalid input VariantMetadata"))?;
            for id in 0..meta.len() as u32 {
                if let Some(k) = meta.get_key(id) {
                    mb.intern(k);
                }
            }
        }
        Ok(mb.finish().0)
    }

    fn reencode_variant_ref(
        vref: VariantRef<'_>,
        unified: &VariantMetadata<'_>,
        out: &mut Vec<u8>,
        depth: usize,
    ) -> Result<(), VariantShredError> {
        if depth > MAX_VARIANT_DEPTH {
            return Err(VariantShredError::OutOfMemory);
        }
        match vref {
            VariantRef::Null => variant_enc::encode_null(out),
            VariantRef::Bool(b) => variant_enc::encode_bool(out, b),
            VariantRef::Int8(n) => variant_enc::encode_i8(out, n),
            VariantRef::Int16(n) => variant_enc::encode_i16(out, n),
            VariantRef::Int32(n) => variant_enc::encode_i32(out, n),
            VariantRef::Int64(n) => variant_enc::encode_i64(out, n),
            VariantRef::Float64(f) => variant_enc::encode_f64(out, f),
            VariantRef::Decimal4 { value, scale } => {
                variant_enc::encode_decimal4(out, value, scale)
            }
            VariantRef::Decimal8 { value, scale } => {
                variant_enc::encode_decimal8(out, value, scale)
            }
            VariantRef::Decimal16 { value, scale } => {
                variant_enc::encode_decimal16(out, value, scale)
            }
            VariantRef::Date32(d) => variant_enc::encode_date32(out, d),
            VariantRef::Timestamp64 { ticks, tz_id, unit } => {
                if !variant_enc::encode_timestamp64(out, ticks, tz_id, unit) {
                    return Err(VariantShredError::Corrupt("timestamp encode overflow"));
                }
            }
            VariantRef::Str(s) => variant_enc::encode_str(out, s),
            VariantRef::Binary(b) => variant_enc::encode_binary(out, b),
            VariantRef::Array(arr) => {
                let mut enc = Vec::with_capacity(arr.len());
                for i in 0..arr.len() {
                    let ev = arr
                        .get(i)
                        .ok_or(VariantShredError::Corrupt("corrupt array elem"))?;
                    let mut buf = Vec::new();
                    reencode_variant_ref(ev, unified, &mut buf, depth + 1)?;
                    enc.push(buf);
                }
                let refs: Vec<&[u8]> = enc.iter().map(Vec::as_slice).collect();
                variant_enc::encode_array(out, &refs);
            }
            VariantRef::Object(obj) => {
                let mut entries = Vec::with_capacity(obj.len());
                for i in 0..obj.len() {
                    let (k, val) = obj
                        .get_at(i)
                        .ok_or(VariantShredError::Corrupt("corrupt obj field"))?;
                    let fid = unified.find_key(k).ok_or(VariantShredError::Corrupt(
                        "key missing from unified metadata",
                    ))?;
                    let mut buf = Vec::new();
                    reencode_variant_ref(val, unified, &mut buf, depth + 1)?;
                    entries.push((fid, buf));
                }
                encode_sorted_object(entries, out)?;
            }
        }
        Ok(())
    }

    impl ShreddedNode {
        fn new_for_schema(schema: &ShredSchema, rows: usize) -> Self {
            let typed_value = match schema {
                ShredSchema::Unshredded => None,
                ShredSchema::Primitive(pt) => Some(ShredTypedData::Primitive {
                    validity: ValidityBitmap::with_capacity(rows),
                    values: TypedPrimValues::with_capacity(*pt, rows),
                }),
                ShredSchema::Object(fields) => Some(ShredTypedData::Object {
                    validity: ValidityBitmap::with_capacity(rows),
                    fields: fields
                        .iter()
                        .map(|(k, s)| (k.clone(), Self::new_for_schema(s, rows)))
                        .collect(),
                }),
                ShredSchema::Array(elem) => {
                    let mut offsets = Vec::with_capacity(rows.saturating_add(1));
                    offsets.push(0);
                    Some(ShredTypedData::Array {
                        validity: ValidityBitmap::with_capacity(rows),
                        offsets,
                        elements: Box::new(Self::new_for_schema(elem, 0)),
                    })
                }
            };
            Self {
                row_count: 0,
                residual_value: Some(ResidualColumn::with_capacity(rows)),
                typed_value,
            }
        }

        fn push_absent(&mut self, depth: usize) -> Result<(), VariantShredError> {
            if depth > MAX_VARIANT_DEPTH {
                return Err(VariantShredError::OutOfMemory);
            }
            if let Some(res) = &mut self.residual_value {
                res.push_null();
            }
            match &mut self.typed_value {
                None => {}
                Some(ShredTypedData::Primitive { validity, values }) => {
                    validity.push(false);
                    values.push_placeholder();
                }
                Some(ShredTypedData::Object { validity, fields }) => {
                    validity.push(false);
                    for (_, child) in fields {
                        child.push_absent(depth + 1)?;
                    }
                }
                Some(ShredTypedData::Array {
                    validity,
                    offsets,
                    elements,
                }) => {
                    validity.push(false);
                    offsets.push(
                        u32::try_from(elements.row_count)
                            .map_err(|_| VariantShredError::OutOfMemory)?,
                    );
                }
            }
            self.row_count += 1;
            Ok(())
        }

        fn push_value(
            &mut self,
            vref: VariantRef<'_>,
            unified: &VariantMetadata<'_>,
            scratch: &mut Vec<u8>,
            depth: usize,
        ) -> Result<(), VariantShredError> {
            if depth > MAX_VARIANT_DEPTH {
                return Err(VariantShredError::OutOfMemory);
            }
            let res = self
                .residual_value
                .as_mut()
                .ok_or(VariantShredError::Corrupt("missing residual builder"))?;
            let push_fb =
                |res: &mut ResidualColumn, sc: &mut Vec<u8>| -> Result<(), VariantShredError> {
                    sc.clear();
                    reencode_variant_ref(vref, unified, sc, depth)?;
                    res.push_bytes(sc)
                };
            match &mut self.typed_value {
                None => push_fb(res, scratch)?,
                Some(ShredTypedData::Primitive { validity, values }) => {
                    if values.try_push_variant(vref)? {
                        res.push_null();
                        validity.push(true);
                    } else {
                        push_fb(res, scratch)?;
                        validity.push(false);
                        values.push_placeholder();
                    }
                }
                Some(ShredTypedData::Object { validity, fields }) => {
                    if let VariantRef::Object(obj) = vref {
                        validity.push(true);
                        for (fname, child) in fields.iter_mut() {
                            if let Some(fv) = obj.get(fname.as_bytes()) {
                                child.push_value(fv, unified, scratch, depth + 1)?;
                            } else {
                                child.push_absent(depth + 1)?;
                            }
                        }
                        let mut rem: Vec<(u32, Vec<u8>)> = Vec::new();
                        for i in 0..obj.len() {
                            let (k, fv) = obj
                                .get_at(i)
                                .ok_or(VariantShredError::Corrupt("corrupt obj"))?;
                            if fields
                                .binary_search_by(|(n, _)| n.as_bytes().cmp(k))
                                .is_err()
                            {
                                let fid = unified.find_key(k).ok_or(VariantShredError::Corrupt(
                                    "key missing from metadata",
                                ))?;
                                let mut buf = Vec::new();
                                reencode_variant_ref(fv, unified, &mut buf, depth + 1)?;
                                rem.push((fid, buf));
                            }
                        }
                        if rem.is_empty() {
                            res.push_null();
                        } else {
                            scratch.clear();
                            encode_sorted_object(rem, scratch)?;
                            res.push_bytes(scratch)?;
                        }
                    } else {
                        push_fb(res, scratch)?;
                        validity.push(false);
                        for (_, child) in fields.iter_mut() {
                            child.push_absent(depth + 1)?;
                        }
                    }
                }
                Some(ShredTypedData::Array {
                    validity,
                    offsets,
                    elements,
                }) => {
                    if let VariantRef::Array(arr) = vref {
                        res.push_null();
                        validity.push(true);
                        for i in 0..arr.len() {
                            let ev = arr
                                .get(i)
                                .ok_or(VariantShredError::Corrupt("corrupt array elem"))?;
                            elements.push_value(ev, unified, scratch, depth + 1)?;
                        }
                    } else {
                        push_fb(res, scratch)?;
                        validity.push(false);
                    }
                    offsets.push(
                        u32::try_from(elements.row_count)
                            .map_err(|_| VariantShredError::OutOfMemory)?,
                    );
                }
            }
            self.row_count += 1;
            Ok(())
        }

        fn drop_all_null_residuals(&mut self) {
            if self.typed_value.is_some()
                && self
                    .residual_value
                    .as_ref()
                    .is_some_and(ResidualColumn::is_all_null)
            {
                self.residual_value = None;
            }
            match &mut self.typed_value {
                Some(ShredTypedData::Object { fields, .. }) => {
                    for (_, c) in fields {
                        c.drop_all_null_residuals();
                    }
                }
                Some(ShredTypedData::Array { elements, .. }) => elements.drop_all_null_residuals(),
                _ => {}
            }
        }
    }

    fn normalize_schema(
        schema: &ShredSchema,
        depth: usize,
    ) -> Result<ShredSchema, VariantShredError> {
        if depth > MAX_VARIANT_DEPTH {
            return Err(VariantShredError::OutOfMemory);
        }
        Ok(match schema {
            ShredSchema::Unshredded => ShredSchema::Unshredded,
            ShredSchema::Primitive(p) => ShredSchema::Primitive(*p),
            ShredSchema::Array(e) => ShredSchema::Array(Box::new(normalize_schema(e, depth + 1)?)),
            ShredSchema::Object(fields) => {
                let mut sorted: Vec<_> = fields
                    .iter()
                    .map(|(k, sub)| Ok((k.clone(), normalize_schema(sub, depth + 1)?)))
                    .collect::<Result<_, VariantShredError>>()?;
                sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                if sorted.windows(2).any(|w| w[0].0 == w[1].0) {
                    return Err(VariantShredError::Corrupt("duplicate ShredSchema field"));
                }
                ShredSchema::Object(sorted)
            }
        })
    }

    /// Shreds `col` according to `schema` into `(residual_value, typed_value)` columns under one
    /// unified top-level Parquet VARIANT v1 metadata dictionary.
    pub(crate) fn shred_variant_column(
        col: &VariantColumn<'_>,
        schema: &ShredSchema,
    ) -> Result<ShreddedVariant, VariantShredError> {
        let norm = normalize_schema(schema, 0)?;
        let metadata = build_unified_metadata(col, &norm)?;
        let unified = VariantMetadata::parse(&metadata).ok_or(VariantShredError::Corrupt(
            "failed to parse unified metadata",
        ))?;
        let (mut root, mut scratch) = (ShreddedNode::new_for_schema(&norm, col.len()), Vec::new());
        for row in 0..col.len() {
            let vref = col
                .value_ref(row)
                .ok_or(VariantShredError::Corrupt("corrupt VariantColumn row"))?;
            root.push_value(vref, &unified, &mut scratch, 0)?;
        }
        root.drop_all_null_residuals();
        Ok(ShreddedVariant { metadata, root })
    }

    /// Auto-discovers a shredding schema over a sample of `col` and shreds it.
    pub(crate) fn auto_shred_variant_column(
        col: &VariantColumn<'_>,
        cfg: &ShredConfig,
    ) -> Result<(ShredSchema, ShreddedVariant), VariantShredError> {
        let schema = discover_shred_schema(col, cfg);
        let shredded = shred_variant_column(col, &schema)?;
        Ok((schema, shredded))
    }

    fn validate_geometry(node: &ShreddedNode, depth: usize) -> Result<(), VariantShredError> {
        if depth > MAX_VARIANT_DEPTH {
            return Err(VariantShredError::OutOfMemory);
        }
        if let Some(r) = &node.residual_value
            && (r.len() != node.row_count
                || r.offsets.len() != node.row_count + 1
                || r.validity.count_nulls() != r.null_count)
        {
            return Err(VariantShredError::Corrupt("residual geometry mismatch"));
        }
        match &node.typed_value {
            None => Ok(()),
            Some(ShredTypedData::Primitive { validity, values }) => {
                if validity.len() != node.row_count || values.len() != node.row_count {
                    return Err(VariantShredError::Corrupt("primitive geometry mismatch"));
                }
                Ok(())
            }
            Some(ShredTypedData::Object { validity, fields }) => {
                if validity.len() != node.row_count {
                    return Err(VariantShredError::Corrupt("object validity mismatch"));
                }
                for (i, (k, child)) in fields.iter().enumerate() {
                    if child.row_count != node.row_count || fields[..i].iter().any(|(p, _)| p == k)
                    {
                        return Err(VariantShredError::Corrupt("object child mismatch/dup"));
                    }
                    validate_geometry(child, depth + 1)?;
                }
                Ok(())
            }
            Some(ShredTypedData::Array {
                validity,
                offsets,
                elements,
            }) => {
                if validity.len() != node.row_count
                    || offsets.len() != node.row_count + 1
                    || offsets.first().copied() != Some(0)
                    || offsets.windows(2).any(|w| w[1] < w[0])
                    || *offsets.last().unwrap_or(&0) as usize != elements.row_count
                {
                    return Err(VariantShredError::Corrupt("array geometry mismatch"));
                }
                validate_geometry(elements, depth + 1)
            }
        }
    }

    fn encode_sorted_object(
        mut entries: Vec<(u32, Vec<u8>)>,
        out: &mut Vec<u8>,
    ) -> Result<(), VariantShredError> {
        entries.sort_unstable_by_key(|&(fid, _)| fid);
        if entries.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(VariantShredError::Corrupt(
                "duplicate field_id in reconstructed object",
            ));
        }
        let refs: Vec<(u32, &[u8])> = entries.iter().map(|(f, b)| (*f, b.as_slice())).collect();
        variant_enc::encode_object(out, &refs);
        Ok(())
    }

    fn reconstruct_row(
        node: &ShreddedNode,
        row: usize,
        meta_bytes: &[u8],
        meta: &VariantMetadata<'_>,
        required: bool,
        out: &mut Vec<u8>,
        depth: usize,
    ) -> Result<bool, VariantShredError> {
        if depth > MAX_VARIANT_DEPTH {
            return Err(VariantShredError::OutOfMemory);
        }
        let residual = match &node.residual_value {
            Some(r) => r.get(row)?,
            None => None,
        };
        let typed_valid = match &node.typed_value {
            None => false,
            Some(
                ShredTypedData::Primitive { validity, .. }
                | ShredTypedData::Object { validity, .. }
                | ShredTypedData::Array { validity, .. },
            ) => validity.is_valid(row),
        };

        let finish_obj = |fields: &[(Box<str>, ShreddedNode)],
                          mut entries: Vec<(u32, Vec<u8>)>,
                          out: &mut Vec<u8>|
         -> Result<(), VariantShredError> {
            for (name, child) in fields {
                let mut vb = Vec::new();
                if reconstruct_row(child, row, meta_bytes, meta, false, &mut vb, depth + 1)? {
                    let fid = meta
                        .find_key(name.as_bytes())
                        .ok_or(VariantShredError::Corrupt(
                            "shredded key missing from metadata",
                        ))?;
                    entries.push((fid, vb));
                }
            }
            encode_sorted_object(entries, out)
        };

        match (residual, typed_valid) {
            (None, false) => {
                if required {
                    out.extend_from_slice(&VARIANT_NULL_BYTES);
                }
                Ok(required)
            }
            (Some(res), false) => {
                if VariantRef::decode(meta_bytes, res).is_none() {
                    return Err(VariantShredError::Corrupt(
                        "invalid residual VARIANT binary",
                    ));
                }
                out.extend_from_slice(res);
                Ok(true)
            }
            (None, true) => {
                match node
                    .typed_value
                    .as_ref()
                    .ok_or(VariantShredError::Corrupt("missing typed"))?
                {
                    ShredTypedData::Primitive { values, .. } => {
                        values.encode_row_variant(row, out)?
                    }
                    ShredTypedData::Object { fields, .. } => {
                        finish_obj(fields, Vec::with_capacity(fields.len()), out)?;
                    }
                    ShredTypedData::Array {
                        offsets, elements, ..
                    } => {
                        let (s, e) = (offsets[row] as usize, offsets[row + 1] as usize);
                        let mut bufs = Vec::with_capacity(e - s);
                        for er in s..e {
                            let mut eb = Vec::new();
                            let _ = reconstruct_row(
                                elements,
                                er,
                                meta_bytes,
                                meta,
                                true,
                                &mut eb,
                                depth + 1,
                            )?;
                            bufs.push(eb);
                        }
                        let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
                        variant_enc::encode_array(out, &refs);
                    }
                }
                Ok(true)
            }
            (Some(res), true) => {
                let Some(ShredTypedData::Object { fields, .. }) = &node.typed_value else {
                    return Err(VariantShredError::Corrupt(
                        "non-object cannot have both residual and typed",
                    ));
                };
                let Some(VariantRef::Object(res_obj)) = VariantRef::decode(meta_bytes, res) else {
                    return Err(VariantShredError::Corrupt(
                        "State 4 residual must be VARIANT Object",
                    ));
                };
                let mut entries = Vec::with_capacity(fields.len().saturating_add(res_obj.len()));
                for i in 0..res_obj.len() {
                    let (fid, raw_val) = res_obj
                        .get_raw_at(i)
                        .ok_or(VariantShredError::Corrupt("corrupt residual object field"))?;
                    let key = meta
                        .get_key(fid)
                        .ok_or(VariantShredError::Corrupt("residual field_id OOB"))?;
                    if fields.iter().any(|(name, _)| name.as_bytes() == key) {
                        return Err(VariantShredError::Corrupt(
                            "duplicate key between residual and shredded",
                        ));
                    }
                    if VariantRef::decode(meta_bytes, raw_val).is_none() {
                        return Err(VariantShredError::Corrupt("corrupt residual field value"));
                    }
                    entries.push((fid, raw_val.to_vec()));
                }
                finish_obj(fields, entries, out)?;
                Ok(true)
            }
        }
    }

    /// Reconstructs a full `VariantColumn` from `shredded` using strict 4-state rules and zero panics.
    pub(crate) fn reconstruct_variant_column(
        shredded: &ShreddedVariant,
    ) -> Result<VariantColumn<'static>, VariantShredError> {
        let meta_bytes = if shredded.metadata.is_empty() {
            &VARIANT_EMPTY_METADATA[..]
        } else {
            shredded.metadata.as_slice()
        };
        let meta = VariantMetadata::parse(meta_bytes).ok_or(VariantShredError::Corrupt(
            "invalid top-level VariantMetadata",
        ))?;
        validate_geometry(&shredded.root, 0)?;

        let mut rows_out = Vec::new();
        rows_out
            .try_reserve_exact(shredded.root.row_count)
            .map_err(|_| VariantShredError::OutOfMemory)?;
        let (mut pack_buf, mut buffers, mut row_buf) =
            (Vec::new(), BufferBackingList::Empty, Vec::new());
        for row in 0..shredded.root.row_count {
            row_buf.clear();
            let _ = reconstruct_row(
                &shredded.root,
                row,
                meta_bytes,
                &meta,
                true,
                &mut row_buf,
                0,
            )?;
            let sv = pack_variant_view(&row_buf, &mut pack_buf, &mut buffers, None)
                .ok_or(VariantShredError::OutOfMemory)?;
            rows_out.push(sv);
        }
        if !pack_buf.is_empty() {
            let _ = buffers.push(BufferBacking::from_vec(pack_buf));
        }
        Ok(VariantColumn::from_parts(
            Arc::<[u8]>::from(meta_bytes),
            rows_out,
            buffers,
        ))
    }

    /// Extracts a directly typed `ColumnVector` for a shredded leaf resolved strictly by field path
    /// name (never position), returning `Ok(None)` if any non-null residual rows exist.
    pub(crate) fn extract_typed_column(
        shredded: &ShreddedVariant,
        path: &[&str],
    ) -> Result<Option<ColumnVector<'static>>, VariantShredError> {
        validate_geometry(&shredded.root, 0)?;
        let mut cur = &shredded.root;
        for &seg in path {
            let Some(ShredTypedData::Object { fields, .. }) = &cur.typed_value else {
                return Ok(None);
            };
            let Some((_, child)) = fields.iter().find(|(n, _)| n.as_ref() == seg) else {
                return Ok(None);
            };
            cur = child;
        }
        if !cur.is_residual_all_null() {
            return Ok(None);
        }
        match &cur.typed_value {
            Some(ShredTypedData::Primitive { validity, values }) => {
                Ok(Some(values.to_column_vector(validity)?))
            }
            _ => Ok(None),
        }
    }

    /// Computes exact `(ShredSkipMeta, ColumnStats)` for the shredded primitive leaf at `path`.
    pub(crate) fn compute_shred_skip_stats(
        shredded: &ShreddedVariant,
        path: &[&str],
    ) -> Option<(ShredSkipMeta, ColumnStats)> {
        let (mut cur, mut parents_ok) = (&shredded.root, true);
        for &seg in path {
            let Some(ShredTypedData::Object { validity, fields }) = &cur.typed_value else {
                return None;
            };
            parents_ok &= validity.all_are_valid();
            cur = &fields.iter().find(|(n, _)| n.as_ref() == seg)?.1;
        }
        let Some(ShredTypedData::Primitive { validity, values }) = &cur.typed_value else {
            return None;
        };
        let (stats, has_nan) = prim_stats(values, validity);
        Some((
            ShredSkipMeta {
                shred_type: values.prim_type(),
                residual_all_null: cur.is_residual_all_null(),
                parent_all_shredded_objects: parents_ok,
                has_nan,
            },
            stats,
        ))
    }

    fn ord_min_max<T: Copy + Ord>(
        slice: &[T],
        validity: &ValidityBitmap,
        wrap: impl Fn(T) -> ScalarValue,
    ) -> (Option<ScalarValue>, Option<ScalarValue>) {
        let (mut lo, mut hi): (Option<T>, Option<T>) = (None, None);
        for (i, &v) in slice.iter().enumerate() {
            if validity.is_valid(i) {
                lo = Some(lo.map_or(v, |m| m.min(v)));
                hi = Some(hi.map_or(v, |m| m.max(v)));
            }
        }
        (lo.map(&wrap), hi.map(wrap))
    }

    fn float_min_max(
        iter: impl Iterator<Item = f64>,
        validity: &ValidityBitmap,
        has_nan: &mut bool,
    ) -> (Option<ScalarValue>, Option<ScalarValue>) {
        let (mut lo, mut hi): (Option<f64>, Option<f64>) = (None, None);
        for (i, d) in iter.enumerate() {
            if !validity.is_valid(i) {
                continue;
            }
            if d.is_nan() {
                *has_nan = true;
                continue;
            }
            lo = Some(lo.map_or(d, |m| {
                if d.total_cmp(&m) == Ordering::Less {
                    d
                } else {
                    m
                }
            }));
            hi = Some(hi.map_or(d, |m| {
                if d.total_cmp(&m) == Ordering::Greater {
                    d
                } else {
                    m
                }
            }));
        }
        (lo.map(ScalarValue::Float64), hi.map(ScalarValue::Float64))
    }

    fn prim_stats(values: &TypedPrimValues, validity: &ValidityBitmap) -> (ColumnStats, bool) {
        let mut has_nan = false;
        let dec = |value, precision, scale| ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        };
        let (min, max) = match (values.prim_type, &values.buf) {
            (ShredPrimType::Bool, TypedPrimBuf::Bool(v)) => {
                ord_min_max(v, validity, |b| ScalarValue::Bool(b != 0))
            }
            (
                ShredPrimType::Int8 | ShredPrimType::Int16 | ShredPrimType::Int32,
                TypedPrimBuf::I32(v),
            ) => ord_min_max(v, validity, ScalarValue::Int32),
            (ShredPrimType::Date32, TypedPrimBuf::I32(v)) => {
                ord_min_max(v, validity, ScalarValue::Date32)
            }
            (ShredPrimType::Decimal4 { scale }, TypedPrimBuf::I32(v)) => {
                ord_min_max(v, validity, |x| dec(i128::from(x), 9, scale))
            }
            (ShredPrimType::Int64, TypedPrimBuf::I64(v)) => {
                ord_min_max(v, validity, ScalarValue::Int64)
            }
            (ShredPrimType::Decimal8 { scale }, TypedPrimBuf::I64(v)) => {
                ord_min_max(v, validity, |x| dec(i128::from(x), 18, scale))
            }
            (ShredPrimType::Timestamp64 { tz_id, unit }, TypedPrimBuf::I64(v)) => {
                ord_min_max(v, validity, |ticks| ScalarValue::Timestamp64 {
                    ticks,
                    tz_id,
                    unit,
                })
            }
            (ShredPrimType::Decimal16 { scale }, TypedPrimBuf::I128(v)) => {
                ord_min_max(v, validity, |x| dec(x, 38, scale))
            }
            (ShredPrimType::Float32, TypedPrimBuf::F32(v)) => {
                float_min_max(v.iter().map(|&x| f64::from(x)), validity, &mut has_nan)
            }
            (ShredPrimType::Float64, TypedPrimBuf::F64(v)) => {
                float_min_max(v.iter().copied(), validity, &mut has_nan)
            }
            (ShredPrimType::Utf8 | ShredPrimType::Binary, TypedPrimBuf::Var { offsets, data }) => {
                let (lo, hi) = var_min_max(offsets, data, validity);
                let wrap = |b: &[u8]| {
                    if values.prim_type == ShredPrimType::Utf8 {
                        core::str::from_utf8(b)
                            .ok()
                            .map(|s| ScalarValue::Utf8(String::from(s)))
                    } else {
                        Some(ScalarValue::Binary(b.to_vec()))
                    }
                };
                (lo.and_then(wrap), hi.and_then(wrap))
            }
            _ => (None, None),
        };
        (
            ColumnStats {
                ndv: None,
                null_count: Some(validity.count_nulls() as u64),
                min,
                max,
            },
            has_nan,
        )
    }

    fn var_min_max<'a>(
        offsets: &[u32],
        data: &'a [u8],
        validity: &ValidityBitmap,
    ) -> (Option<&'a [u8]>, Option<&'a [u8]>) {
        let (mut lo, mut hi): (Option<&'a [u8]>, Option<&'a [u8]>) = (None, None);
        for i in 0..validity.len() {
            if validity.is_valid(i)
                && let Ok(s) = get_var_slice(offsets, data, i)
            {
                lo = Some(lo.map_or(s, |m| if s < m { s } else { m }));
                hi = Some(hi.map_or(s, |m| if s > m { s } else { m }));
            }
        }
        (lo, hi)
    }

    fn literal_matches_shred_type(val: &ScalarValue, st: ShredPrimType) -> bool {
        match (st, val) {
            (ShredPrimType::Bool, ScalarValue::Bool(_))
            | (
                ShredPrimType::Int8 | ShredPrimType::Int16 | ShredPrimType::Int32,
                ScalarValue::Int32(_),
            )
            | (ShredPrimType::Int64, ScalarValue::Int64(_))
            | (ShredPrimType::Date32, ScalarValue::Date32(_))
            | (ShredPrimType::Utf8, ScalarValue::Utf8(_))
            | (ShredPrimType::Binary, ScalarValue::Binary(_)) => true,
            (ShredPrimType::Float32 | ShredPrimType::Float64, ScalarValue::Float64(f)) => {
                !f.is_nan()
            }
            (
                ShredPrimType::Decimal4 { scale }
                | ShredPrimType::Decimal8 { scale }
                | ShredPrimType::Decimal16 { scale },
                ScalarValue::Decimal128 { scale: vs, .. },
            ) => scale == *vs,
            (
                ShredPrimType::Timestamp64 { tz_id, unit },
                ScalarValue::Timestamp64 {
                    tz_id: vtz,
                    unit: vunit,
                    ..
                },
            ) => tz_id == *vtz && unit == *vunit,
            _ => false,
        }
    }

    fn predicate_eligible(op: &PredicateOp, meta: &ShredSkipMeta) -> bool {
        match op {
            PredicateOp::IsNull => meta.parent_all_shredded_objects,
            PredicateOp::IsNotNull => true,
            PredicateOp::Cmp(_, val) => literal_matches_shred_type(val, meta.shred_type),
            PredicateOp::Between { lo, hi, .. } => {
                literal_matches_shred_type(lo, meta.shred_type)
                    && literal_matches_shred_type(hi, meta.shred_type)
            }
            PredicateOp::InList(list) => list
                .iter()
                .all(|v| literal_matches_shred_type(v, meta.shred_type)),
            PredicateOp::Prefix(_) => matches!(meta.shred_type, ShredPrimType::Utf8),
            PredicateOp::Or(ops) => {
                !ops.is_empty() && ops.iter().all(|s| predicate_eligible(s, meta))
            }
        }
    }

    /// Paper E sound predicate-skipping gate for shredded Parquet VARIANT v1 columns.
    ///
    /// Returns `true` ONLY when proven that zero rows in the File/Stripe/Page can match `pred`.
    #[must_use]
    pub(crate) fn can_skip_shredded_unit(
        meta: &ShredSkipMeta,
        stats: &ColumnStats,
        row_count: u64,
        pred: &PredicateOp,
    ) -> bool {
        if row_count == 0 {
            return true;
        }
        if !meta.residual_all_null || !predicate_eligible(pred, meta) {
            return false;
        }
        if meta.has_nan && matches!(pred, PredicateOp::Cmp(CmpOp::Ne, _)) {
            return false;
        }
        let scan_pred = ScanPredicate {
            col: 0,
            op: pred.clone(),
        };
        !eval_stats_may_match(
            &scan_pred,
            stats.min.as_ref().unwrap_or(&ScalarValue::Null),
            stats.max.as_ref().unwrap_or(&ScalarValue::Null),
            stats.null_count.unwrap_or(0),
            row_count,
        )
    }
}

#[cfg(feature = "__columnar")]
#[allow(unused_imports)]
pub(crate) use columnar_impl::*;

#[cfg(all(test, feature = "__columnar"))]
mod tests {
    use alloc::boxed::Box;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::model::columnar::{
        BufferBacking, CmpOp, PredicateOp, ScalarValue, ValidityBitmap, VariantColumn,
        VariantMetadataBuilder, VariantRef, VariantSubtreeEncoder, pack_variant_view, variant_enc,
    };

    fn build_variant_col(builders: &[fn(&mut VariantSubtreeEncoder)]) -> VariantColumn<'static> {
        let (mut enc, mut col) = (VariantSubtreeEncoder::new(), VariantColumn::new());
        let (mut meta_buf, mut val_buf, mut pack) = (Vec::new(), Vec::new(), Vec::new());
        for f in builders {
            enc.reset(false);
            f(&mut enc);
            assert!(enc.finish_into(&mut meta_buf, &mut val_buf));
            col.metadata.push_row_meta(col.values.len(), &meta_buf);
            let sv = pack_variant_view(&val_buf, &mut pack, &mut col.buffers, None).unwrap();
            col.values.push(sv);
        }
        if !pack.is_empty() {
            let _ = col.buffers.push(BufferBacking::from_vec(pack));
        }
        col
    }

    fn assert_variant_ref_eq(a: VariantRef<'_>, b: VariantRef<'_>) {
        match (a, b) {
            (VariantRef::Null, VariantRef::Null) => {}
            (VariantRef::Bool(x), VariantRef::Bool(y)) => assert_eq!(x, y),
            (
                VariantRef::Int8(_)
                | VariantRef::Int16(_)
                | VariantRef::Int32(_)
                | VariantRef::Int64(_),
                VariantRef::Int8(_)
                | VariantRef::Int16(_)
                | VariantRef::Int32(_)
                | VariantRef::Int64(_),
            ) => {
                let to_i64 = |v: VariantRef<'_>| match v {
                    VariantRef::Int8(n) => i64::from(n),
                    VariantRef::Int16(n) => i64::from(n),
                    VariantRef::Int32(n) => i64::from(n),
                    VariantRef::Int64(n) => n,
                    _ => unreachable!(),
                };
                assert_eq!(to_i64(a), to_i64(b));
            }
            (VariantRef::Float64(x), VariantRef::Float64(y)) => {
                assert_eq!(x.to_bits(), y.to_bits())
            }
            (VariantRef::Str(x), VariantRef::Str(y))
            | (VariantRef::Binary(x), VariantRef::Binary(y)) => {
                assert_eq!(x, y);
            }
            (VariantRef::Array(x), VariantRef::Array(y)) => {
                assert_eq!(x.len(), y.len());
                for i in 0..x.len() {
                    assert_variant_ref_eq(x.get(i).unwrap(), y.get(i).unwrap());
                }
            }
            (VariantRef::Object(x), VariantRef::Object(y)) => {
                assert_eq!(x.len(), y.len());
                for i in 0..x.len() {
                    let (kx, vx) = x.get_at(i).unwrap();
                    let vy = y.get(kx).expect("missing key in reconstructed object");
                    assert_variant_ref_eq(vx, vy);
                }
            }
            (l, r) => panic!("VariantRef mismatch: {l:?} vs {r:?}"),
        }
    }

    fn assert_variant_columns_eq(a: &VariantColumn<'_>, b: &VariantColumn<'_>) {
        assert_eq!(a.len(), b.len());
        for i in 0..a.len() {
            assert_variant_ref_eq(a.value_ref(i).unwrap(), b.value_ref(i).unwrap());
        }
    }

    #[test]
    fn wire_shred_node_roundtrip_and_validation() {
        let node = StyVariantShredNode {
            root_variant_col_id: 2,
            metadata_col_id: 3,
            residual_value_col_id: SHRED_COL_NONE,
            typed_value_col_id: 4,
            field_path_str_id: 17,
            shred_kind: ShredKind::PrimitiveLeaf,
            shred_flags: SHRED_FLAG_RESIDUAL_ALL_NULL,
        };
        let raw = node.to_bytes();
        let parsed = StyVariantShredNode::from_bytes(&raw).unwrap();
        assert_eq!(parsed, node);
        assert!(parsed.is_residual_all_null());
        assert!(StyVariantShredNode::from_bytes(&raw[..23]).is_err());

        for (idx, val) in [(20usize, 9u8), (21, 0x02), (23, 1)] {
            let mut bad = raw;
            bad[idx] = val;
            assert!(StyVariantShredNode::from_bytes(&bad).is_err());
        }
    }

    #[test]
    fn all_four_shredding_states_and_schema_drift_roundtrip() {
        let col = build_variant_col(&[
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_i64(10);
                e.push_key(b"name");
                e.push_scalar_with(|o| variant_enc::encode_str(o, b"ada"));
                e.close_container();
            },
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_i64(20);
                e.push_key(b"extra");
                e.push_scalar_with(|o| variant_enc::encode_str(o, b"bonus"));
                e.close_container();
            },
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_scalar_with(variant_enc::encode_null);
                e.push_key(b"name");
                e.push_scalar_with(|o| variant_enc::encode_str(o, b"bob"));
                e.close_container();
            },
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_scalar_with(|o| variant_enc::encode_str(o, b"not-an-int"));
                e.push_key(b"name");
                e.push_scalar_with(|o| variant_enc::encode_str(o, b"cal"));
                e.close_container();
            },
            |e| e.push_i64(999),
            |e| e.push_scalar_with(variant_enc::encode_null),
            |e| {
                e.open_container(true);
                e.close_container();
            },
        ]);

        let schema = ShredSchema::Object(vec![
            (
                Box::from("id"),
                ShredSchema::Primitive(ShredPrimType::Int64),
            ),
            (
                Box::from("name"),
                ShredSchema::Primitive(ShredPrimType::Utf8),
            ),
        ]);
        let shredded = shred_variant_column(&col, &schema).unwrap();

        let Some(ShredTypedData::Object { validity, fields }) = &shredded.root.typed_value else {
            panic!("expected ObjectGroup");
        };
        assert!(validity.is_valid(0) && validity.is_valid(1) && validity.is_valid(6));
        assert!(!validity.is_valid(4) && !validity.is_valid(5));

        let root_res = shredded.root.residual_value.as_ref().unwrap();
        assert!(root_res.get(0).unwrap().is_none());
        assert!(root_res.get(1).unwrap().is_some());
        assert!(root_res.get(4).unwrap().is_some());
        assert!(root_res.get(5).unwrap().is_some());
        assert!(root_res.get(6).unwrap().is_none());

        let (_, id_node) = fields.iter().find(|(k, _)| k.as_ref() == "id").unwrap();
        assert_eq!(
            id_node.residual_value.as_ref().unwrap().get(2).unwrap(),
            Some(&[0x00u8][..])
        );

        let reconstructed = reconstruct_variant_column(&shredded).unwrap();
        assert_variant_columns_eq(&reconstructed, &col);

        // Missing key vs explicit null vs empty object preserved distinctly.
        let VariantRef::Object(o1) = reconstructed.value_ref(1).unwrap() else {
            panic!()
        };
        assert!(o1.get(b"name").is_none() && o1.get(b"extra").is_some());
        let VariantRef::Object(o2) = reconstructed.value_ref(2).unwrap() else {
            panic!()
        };
        assert!(matches!(o2.get(b"id"), Some(VariantRef::Null)));
        let VariantRef::Object(o6) = reconstructed.value_ref(6).unwrap() else {
            panic!()
        };
        assert_eq!(o6.len(), 0);
    }

    #[test]
    fn nested_objects_and_arrays_auto_discovery_and_roundtrip() {
        let col = build_variant_col(&[
            |e| {
                e.open_container(true);
                e.push_key(b"user");
                e.open_container(true);
                e.push_key(b"age");
                e.push_i64(31);
                e.close_container();
                e.push_key(b"scores");
                e.open_container(false);
                e.push_i64(100);
                e.push_i64(200);
                e.close_container();
                e.close_container();
            },
            |e| {
                e.open_container(true);
                e.push_key(b"user");
                e.open_container(true);
                e.push_key(b"age");
                e.push_i64(42);
                e.close_container();
                e.push_key(b"scores");
                e.open_container(false);
                e.push_scalar_with(variant_enc::encode_null);
                e.push_i64(300);
                e.close_container();
                e.close_container();
            },
            |e| {
                e.open_container(true);
                e.push_key(b"user");
                e.open_container(true);
                e.push_key(b"age");
                e.push_i64(25);
                e.close_container();
                e.push_key(b"scores");
                e.open_container(false);
                e.close_container();
                e.close_container();
            },
        ]);

        let (schema, shredded) = auto_shred_variant_column(&col, &ShredConfig::default()).unwrap();
        assert!(matches!(schema, ShredSchema::Object(_)));
        let reconstructed = reconstruct_variant_column(&shredded).unwrap();
        assert_variant_columns_eq(&reconstructed, &col);

        // Second shred-reconstruct cycle is byte-for-byte identical.
        let shredded2 = shred_variant_column(&reconstructed, &schema).unwrap();
        let reconstructed2 = reconstruct_variant_column(&shredded2).unwrap();
        assert_eq!(
            reconstructed2.meta_for_row(0),
            reconstructed.meta_for_row(0)
        );
        for i in 0..reconstructed.len() {
            assert_eq!(reconstructed2.raw_value(i), reconstructed.raw_value(i));
        }

        let ages = extract_typed_column(&shredded, &["user", "age"])
            .unwrap()
            .unwrap();
        assert_eq!(ages.slice_row_scalar(0), ScalarValue::Int32(31));
        assert_eq!(ages.slice_row_scalar(1), ScalarValue::Int32(42));
        assert_eq!(ages.slice_row_scalar(2), ScalarValue::Int32(25));
    }

    #[test]
    fn sound_predicate_skip_gate_zero_false_negatives() {
        let pure_col = build_variant_col(&[
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_i64(10);
                e.close_container();
            },
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_i64(30);
                e.close_container();
            },
        ]);
        let schema = ShredSchema::Object(vec![(
            Box::from("id"),
            ShredSchema::Primitive(ShredPrimType::Int64),
        )]);
        let pure_shred = shred_variant_column(&pure_col, &schema).unwrap();
        let (pure_meta, pure_stats) = compute_shred_skip_stats(&pure_shred, &["id"]).unwrap();
        assert!(pure_meta.residual_all_null);
        assert!(can_skip_shredded_unit(
            &pure_meta,
            &pure_stats,
            2,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(99))
        ));
        assert!(!can_skip_shredded_unit(
            &pure_meta,
            &pure_stats,
            2,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(20))
        ));
        assert!(!can_skip_shredded_unit(
            &pure_meta,
            &pure_stats,
            2,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("99")))
        ));

        // Untyped fallback row MUST disable typed_value skipping (zero false negatives!).
        let drift_col = build_variant_col(&[
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_i64(10);
                e.close_container();
            },
            |e| {
                e.open_container(true);
                e.push_key(b"id");
                e.push_scalar_with(|o| variant_enc::encode_str(o, b"target"));
                e.close_container();
            },
        ]);
        let drift_shred = shred_variant_column(&drift_col, &schema).unwrap();
        let (drift_meta, drift_stats) = compute_shred_skip_stats(&drift_shred, &["id"]).unwrap();
        assert!(!drift_meta.residual_all_null);
        assert!(!can_skip_shredded_unit(
            &drift_meta,
            &drift_stats,
            2,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(99))
        ));
        assert!(!can_skip_shredded_unit(
            &drift_meta,
            &drift_stats,
            2,
            &PredicateOp::IsNull
        ));
    }

    #[test]
    fn corrupt_shredded_states_rejected_without_panic() {
        let mut mb = VariantMetadataBuilder::new();
        let fid_k = mb.intern(b"k");
        let (meta, remap) = mb.finish();
        let sorted_fid_k = remap[fid_k as usize];

        let mut bad_prim_res = ResidualColumn::with_capacity(1);
        bad_prim_res.push_bytes(&[0x00]).unwrap();
        let bad_prim = ShreddedVariant {
            metadata: meta.clone(),
            root: ShreddedNode {
                row_count: 1,
                residual_value: Some(bad_prim_res),
                typed_value: Some(ShredTypedData::Primitive {
                    validity: ValidityBitmap::all_valid(1),
                    values: TypedPrimValues::new(ShredPrimType::Int64, TypedPrimBuf::I64(vec![42])),
                }),
            },
        };
        assert!(reconstruct_variant_column(&bad_prim).is_err());

        let (mut dup_obj_bytes, mut val_k) = (Vec::new(), Vec::new());
        variant_enc::encode_i64(&mut val_k, 7);
        variant_enc::encode_object(&mut dup_obj_bytes, &[(sorted_fid_k, val_k.as_slice())]);
        let mut dup_res = ResidualColumn::with_capacity(1);
        dup_res.push_bytes(&dup_obj_bytes).unwrap();
        let bad_dup = ShreddedVariant {
            metadata: meta.clone(),
            root: ShreddedNode {
                row_count: 1,
                residual_value: Some(dup_res),
                typed_value: Some(ShredTypedData::Object {
                    validity: ValidityBitmap::all_valid(1),
                    fields: vec![(
                        Box::from("k"),
                        ShreddedNode {
                            row_count: 1,
                            residual_value: None,
                            typed_value: Some(ShredTypedData::Primitive {
                                validity: ValidityBitmap::all_valid(1),
                                values: TypedPrimValues::new(
                                    ShredPrimType::Int64,
                                    TypedPrimBuf::I64(vec![99]),
                                ),
                            }),
                        },
                    )],
                }),
            },
        };
        assert!(reconstruct_variant_column(&bad_dup).is_err());

        let mut corrupt_res = ResidualColumn::with_capacity(1);
        corrupt_res.push_bytes(&[0xFF, 0xFF]).unwrap();
        let bad_bytes = ShreddedVariant {
            metadata: meta,
            root: ShreddedNode {
                row_count: 1,
                residual_value: Some(corrupt_res),
                typed_value: None,
            },
        };
        assert!(reconstruct_variant_column(&bad_bytes).is_err());
    }
}
