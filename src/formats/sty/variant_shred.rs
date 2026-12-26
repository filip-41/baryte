//! Apache Parquet VARIANT v1 Auto-Shredder, 4-State Reconstructor, and Sound Predicate-Skipping
//! Gate (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, CmpOp, ColumnStats, MAX_VARIANT_DEPTH,
    PredicateOp, ScalarValue, ScanPredicate, TimeUnit, VARIANT_EMPTY_METADATA, ValidityBitmap,
    VariantColumn, VariantMetadata, VariantMetadataBuilder, VariantRef, eval_stats_may_match,
    pack_variant_view, variant_enc,
};

use super::StyError;
use super::wire::{try_vec, u8_enum, wire_record};

pub(crate) const SHRED_FLAG_RESIDUAL_ALL_NULL: u8 = 1 << 0;
pub(crate) const SHRED_COL_NONE: u32 = u32::MAX;
const VARIANT_NULL_BYTES: [u8; 1] = [0x00];

u8_enum!(pub(crate) enum ShredKind (StyError::UnsupportedCapability("unknown shred_kind")) {
    Root = 0, PrimitiveLeaf = 1, ObjectGroup = 2, Array3Level = 3,
});

wire_record!(pub(crate) struct StyVariantShredNode (24, pad = 2, "variant shred reserved") {
    root_variant_col_id: u32, metadata_col_id: u32, residual_value_col_id: u32,
    typed_value_col_id: u32, field_path_str_id: u32, shred_kind: ShredKind, shred_flags: u8,
});

impl StyVariantShredNode {
    pub(crate) fn from_bytes(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        let s = Self::decode_raw(src)?;
        if (s.shred_flags & !SHRED_FLAG_RESIDUAL_ALL_NULL) != 0 {
            return Err(StyError::InvalidReservedBytes("unknown shred_flags"));
        }
        Ok(s)
    }
    #[inline]
    #[must_use]
    pub(crate) const fn is_residual_all_null(self) -> bool {
        self.residual_value_col_id == SHRED_COL_NONE
            || (self.shred_flags & SHRED_FLAG_RESIDUAL_ALL_NULL) != 0
    }
}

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ShredSchema {
    Unshredded,
    Primitive(ShredPrimType),
    Object(Vec<(Box<str>, ShredSchema)>),
    Array(Box<ShredSchema>),
}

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

#[derive(Debug, Clone)]
pub(crate) struct VarBytesBuf {
    pub offsets: Vec<u32>,
    pub data: Vec<u8>,
}

impl VarBytesBuf {
    pub(crate) fn with_capacity(rows: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows.saturating_add(1));
        offsets.push(0);
        Self {
            offsets,
            data: Vec::new(),
        }
    }
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
    #[inline]
    pub(crate) fn push_empty(&mut self) {
        self.offsets.push(self.data.len() as u32);
    }
    #[inline]
    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), StyError> {
        let end = self
            .data
            .len()
            .checked_add(bytes.len())
            .ok_or(StyError::OutOfMemory)?;
        self.offsets
            .push(u32::try_from(end).map_err(|_| StyError::OutOfMemory)?);
        self.data.extend_from_slice(bytes);
        Ok(())
    }
    #[inline]
    pub(crate) fn get(&self, row: usize) -> Result<&[u8], StyError> {
        let s = *self
            .offsets
            .get(row)
            .ok_or(StyError::CorruptFormat("var off"))? as usize;
        let e = *self
            .offsets
            .get(row + 1)
            .ok_or(StyError::CorruptFormat("var off"))? as usize;
        if e < s || e > self.data.len() {
            return Err(StyError::CorruptFormat("var range"));
        }
        Ok(&self.data[s..e])
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ResidualColumn {
    pub validity: ValidityBitmap,
    pub var: VarBytesBuf,
    pub null_count: usize,
}

impl ResidualColumn {
    pub(crate) fn with_capacity(rows: usize) -> Self {
        Self {
            validity: ValidityBitmap::with_capacity(rows),
            var: VarBytesBuf::with_capacity(rows),
            null_count: 0,
        }
    }
    #[inline]
    pub(crate) fn push_null(&mut self) {
        self.validity.push(false);
        self.var.push_empty();
        self.null_count += 1;
    }
    #[inline]
    pub(crate) fn push_bytes(&mut self, b: &[u8]) -> Result<(), StyError> {
        self.var.push_bytes(b)?;
        self.validity.push(true);
        Ok(())
    }
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.validity.len()
    }
    #[inline]
    pub(crate) const fn is_all_null(&self) -> bool {
        self.null_count == self.validity.len()
    }
    pub(crate) fn get(&self, row: usize) -> Result<Option<&[u8]>, StyError> {
        if row >= self.validity.len() {
            return Err(StyError::CorruptFormat("res row OOB"));
        }
        Ok(if self.validity.is_valid(row) {
            Some(self.var.get(row)?)
        } else {
            None
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) enum TypedPrimBuf {
    Bool(Vec<u8>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    I128(Vec<i128>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Var(VarBytesBuf),
}

#[derive(Debug, Clone)]
pub(crate) struct TypedPrimValues {
    pub prim_type: ShredPrimType,
    pub buf: TypedPrimBuf,
}

impl TypedPrimValues {
    pub(crate) const fn new(prim_type: ShredPrimType, buf: TypedPrimBuf) -> Self {
        Self { prim_type, buf }
    }
    fn with_capacity(pt: ShredPrimType, rows: usize) -> Self {
        use ShredPrimType as P;
        let buf = match pt {
            P::Bool => TypedPrimBuf::Bool(Vec::with_capacity(rows)),
            P::Int8 | P::Int16 | P::Int32 | P::Decimal4 { .. } | P::Date32 => {
                TypedPrimBuf::I32(Vec::with_capacity(rows))
            }
            P::Int64 | P::Decimal8 { .. } | P::Timestamp64 { .. } => {
                TypedPrimBuf::I64(Vec::with_capacity(rows))
            }
            P::Decimal16 { .. } => TypedPrimBuf::I128(Vec::with_capacity(rows)),
            P::Float32 => TypedPrimBuf::F32(Vec::with_capacity(rows)),
            P::Float64 => TypedPrimBuf::F64(Vec::with_capacity(rows)),
            P::Utf8 | P::Binary => TypedPrimBuf::Var(VarBytesBuf::with_capacity(rows)),
        };
        Self { prim_type: pt, buf }
    }
    fn len(&self) -> usize {
        use TypedPrimBuf as B;
        match &self.buf {
            B::Bool(v) => v.len(),
            B::I32(v) => v.len(),
            B::I64(v) => v.len(),
            B::I128(v) => v.len(),
            B::F32(v) => v.len(),
            B::F64(v) => v.len(),
            B::Var(v) => v.len(),
        }
    }
    fn push_placeholder(&mut self) {
        use TypedPrimBuf as B;
        match &mut self.buf {
            B::Bool(v) => v.push(0),
            B::I32(v) => v.push(0),
            B::I64(v) => v.push(0),
            B::I128(v) => v.push(0),
            B::F32(v) => v.push(0.0),
            B::F64(v) => v.push(0.0),
            B::Var(v) => v.push_empty(),
        }
    }
    fn try_push_variant(&mut self, vref: VariantRef<'_>) -> Result<bool, StyError> {
        use {ShredPrimType as P, TypedPrimBuf as B};
        let as_int = match vref {
            VariantRef::Int8(n) => Some((i64::from(n), 1u8)),
            VariantRef::Int16(n) => Some((i64::from(n), 2)),
            VariantRef::Int32(n) => Some((i64::from(n), 3)),
            VariantRef::Int64(n) => Some((n, 4)),
            _ => None,
        };
        if let Some((n, w)) = as_int {
            match (self.prim_type, &mut self.buf) {
                (P::Int8, B::I32(v)) if w <= 1 => v.push(n as i32),
                (P::Int16, B::I32(v)) if w <= 2 => v.push(n as i32),
                (P::Int32, B::I32(v)) if w <= 3 => v.push(n as i32),
                (P::Int64, B::I64(v)) => v.push(n),
                _ => return Ok(false),
            }
            return Ok(true);
        }
        match (self.prim_type, &mut self.buf, vref) {
            (P::Bool, B::Bool(v), VariantRef::Bool(b)) => v.push(u8::from(b)),
            (P::Date32, B::I32(v), VariantRef::Date32(n)) => v.push(n),
            (P::Decimal4 { scale }, B::I32(v), VariantRef::Decimal4 { value, scale: s })
                if scale == s =>
            {
                v.push(value)
            }
            (P::Decimal8 { scale }, B::I64(v), VariantRef::Decimal8 { value, scale: s })
                if scale == s =>
            {
                v.push(value)
            }
            (
                P::Timestamp64 { tz_id, unit },
                B::I64(v),
                VariantRef::Timestamp64 {
                    ticks,
                    tz_id: tz,
                    unit: u,
                },
            ) if tz_id == tz && unit == u => v.push(ticks),
            (P::Decimal16 { scale }, B::I128(v), VariantRef::Decimal16 { value, scale: s })
                if scale == s =>
            {
                v.push(value)
            }
            (P::Float32, B::F32(v), VariantRef::Float64(f))
                if f64::from(f as f32).to_bits() == f.to_bits() =>
            {
                v.push(f as f32)
            }
            (P::Float64, B::F64(v), VariantRef::Float64(f)) => v.push(f),
            (P::Utf8, B::Var(v), VariantRef::Str(s))
            | (P::Binary, B::Var(v), VariantRef::Binary(s)) => v.push_bytes(s)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
    fn encode_row_variant(&self, row: usize, out: &mut Vec<u8>) -> Result<(), StyError> {
        use {ShredPrimType as P, TypedPrimBuf as B};
        macro_rules! at {
            ($v:expr) => {
                *$v.get(row).ok_or(StyError::CorruptFormat("prim OOB"))?
            };
        }
        match (self.prim_type, &self.buf) {
            (P::Bool, B::Bool(v)) => variant_enc::encode_bool(out, at!(v) != 0),
            (P::Int8, B::I32(v)) => variant_enc::encode_i8(out, at!(v) as i8),
            (P::Int16, B::I32(v)) => variant_enc::encode_i16(out, at!(v) as i16),
            (P::Int32, B::I32(v)) => variant_enc::encode_i32(out, at!(v)),
            (P::Decimal4 { scale }, B::I32(v)) => variant_enc::encode_decimal4(out, at!(v), scale),
            (P::Date32, B::I32(v)) => variant_enc::encode_date32(out, at!(v)),
            (P::Int64, B::I64(v)) => variant_enc::encode_i64(out, at!(v)),
            (P::Decimal8 { scale }, B::I64(v)) => variant_enc::encode_decimal8(out, at!(v), scale),
            (P::Timestamp64 { tz_id, unit }, B::I64(v)) => {
                if !variant_enc::encode_timestamp64(out, at!(v), tz_id, unit) {
                    return Err(StyError::CorruptFormat("ts overflow"));
                }
            }
            (P::Decimal16 { scale }, B::I128(v)) => {
                variant_enc::encode_decimal16(out, at!(v), scale)
            }
            (P::Float32, B::F32(v)) => variant_enc::encode_f64(out, f64::from(at!(v))),
            (P::Float64, B::F64(v)) => variant_enc::encode_f64(out, at!(v)),
            (P::Utf8, B::Var(v)) => variant_enc::encode_str(out, v.get(row)?),
            (P::Binary, B::Var(v)) => variant_enc::encode_binary(out, v.get(row)?),
            _ => return Err(StyError::CorruptFormat("prim buf mismatch")),
        }
        Ok(())
    }
}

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

#[derive(Debug, Clone)]
pub(crate) struct ShreddedNode {
    pub row_count: usize,
    pub residual_value: Option<ResidualColumn>,
    pub typed_value: Option<ShredTypedData>,
}

impl ShreddedNode {
    #[inline]
    pub(crate) fn is_residual_all_null(&self) -> bool {
        self.residual_value
            .as_ref()
            .is_none_or(ResidualColumn::is_all_null)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ShreddedVariant {
    pub metadata: Vec<u8>,
    pub root: ShreddedNode,
}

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

#[must_use]
pub(crate) fn discover_shred_schema(col: &VariantColumn<'_>, cfg: &ShredConfig) -> ShredSchema {
    if col.is_empty() || cfg.max_depth == 0 {
        return ShredSchema::Unshredded;
    }
    let sn = col.len().min(cfg.sample_rows.max(1));
    let (step, mut refs, mut row) = ((col.len() / sn).max(1), Vec::with_capacity(sn), 0);
    while row < col.len() && refs.len() < sn {
        if let Some(v) = col.value_ref(row) {
            refs.push(v);
        }
        row += step;
    }
    infer_schema(&refs, cfg, cfg.max_depth.min(MAX_VARIANT_DEPTH))
}

fn infer_schema(refs: &[VariantRef<'_>], cfg: &ShredConfig, rem: usize) -> ShredSchema {
    let (mut counts, mut non_null, mut max_iw) = (Vec::<(SampleKind, usize)>::new(), 0usize, 0u8);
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
    let Some(&(dom, dc)) = counts.iter().max_by_key(|&&(_, c)| c) else {
        return ShredSchema::Unshredded;
    };
    if dc * 100 < non_null * usize::from(cfg.min_type_purity_pct) {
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
        SampleKind::Object if rem > 0 => {
            let (mut kv, mut oc) = (BTreeMap::<&[u8], Vec<VariantRef<'_>>>::new(), 0);
            for &v in refs {
                if let VariantRef::Object(obj) = v {
                    oc += 1;
                    for i in 0..obj.len() {
                        if let Some((k, val)) = obj.get_at(i) {
                            kv.entry(k).or_default().push(val);
                        }
                    }
                }
            }
            let mut cands: Vec<_> = kv
                .into_iter()
                .filter_map(|(k, vs)| {
                    (vs.len() * 100 >= oc * usize::from(cfg.min_key_presence_pct))
                        .then(|| core::str::from_utf8(k).ok().map(|s| (s, vs.len(), vs)))
                        .flatten()
                })
                .collect();
            cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            cands.truncate(cfg.max_object_fields);
            cands.sort_unstable_by(|a, b| a.0.cmp(b.0));
            let fs: Vec<_> = cands
                .into_iter()
                .map(|(k, _, vs)| (Box::from(k), infer_schema(&vs, cfg, rem - 1)))
                .collect();
            if fs.is_empty() {
                ShredSchema::Unshredded
            } else {
                ShredSchema::Object(fs)
            }
        }
        SampleKind::Array if rem > 0 => {
            let (cap, mut elems) = (cfg.sample_rows.saturating_mul(8).max(64), Vec::new());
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
            ShredSchema::Array(Box::new(infer_schema(&elems, cfg, rem - 1)))
        }
        _ => ShredSchema::Unshredded,
    }
}

fn intern_schema_keys(schema: &ShredSchema, mb: &mut VariantMetadataBuilder) {
    match schema {
        ShredSchema::Object(fs) => fs.iter().for_each(|(n, s)| {
            mb.intern(n.as_bytes());
            intern_schema_keys(s, mb);
        }),
        ShredSchema::Array(e) => intern_schema_keys(e, mb),
        _ => {}
    }
}

fn build_unified_metadata(
    col: &VariantColumn<'_>,
    schema: &ShredSchema,
) -> Result<Vec<u8>, StyError> {
    let mut mb = VariantMetadataBuilder::new();
    intern_schema_keys(schema, &mut mb);
    for row in 0..if col.metadata.is_shared() {
        1
    } else {
        col.len()
    } {
        let meta = VariantMetadata::parse(col.meta_for_row(row))
            .ok_or(StyError::CorruptFormat("bad VariantMeta"))?;
        for id in 0..meta.len() as u32 {
            if let Some(k) = meta.get_key(id) {
                mb.intern(k);
            }
        }
    }
    Ok(mb.finish().0)
}

#[derive(Default)]
struct ShredScratch {
    arenas: Vec<Vec<u8>>,
    entries: Vec<Vec<(u32, usize, usize)>>,
    spans: Vec<Vec<(usize, usize)>>,
}

impl ShredScratch {
    fn with_entries<R>(
        &mut self,
        depth: usize,
        f: impl FnOnce(&mut Self, &mut Vec<u8>, &mut Vec<(u32, usize, usize)>) -> Result<R, StyError>,
    ) -> Result<R, StyError> {
        if self.arenas.len() <= depth {
            self.arenas.resize_with(depth + 1, Vec::new);
            self.entries.resize_with(depth + 1, Vec::new);
            self.spans.resize_with(depth + 1, Vec::new);
        }
        let mut arena = core::mem::take(&mut self.arenas[depth]);
        let mut entries = core::mem::take(&mut self.entries[depth]);
        arena.clear();
        entries.clear();
        let r = f(self, &mut arena, &mut entries);
        self.arenas[depth] = arena;
        self.entries[depth] = entries;
        r
    }

    fn with_spans<R>(
        &mut self,
        depth: usize,
        f: impl FnOnce(&mut Self, &mut Vec<u8>, &mut Vec<(usize, usize)>) -> Result<R, StyError>,
    ) -> Result<R, StyError> {
        if self.arenas.len() <= depth {
            self.arenas.resize_with(depth + 1, Vec::new);
            self.entries.resize_with(depth + 1, Vec::new);
            self.spans.resize_with(depth + 1, Vec::new);
        }
        let mut arena = core::mem::take(&mut self.arenas[depth]);
        let mut spans = core::mem::take(&mut self.spans[depth]);
        arena.clear();
        spans.clear();
        let r = f(self, &mut arena, &mut spans);
        self.arenas[depth] = arena;
        self.spans[depth] = spans;
        r
    }
}

fn encode_sorted_object_spans(
    arena: &[u8],
    entries: &mut [(u32, usize, usize)],
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    entries.sort_unstable_by_key(|&(fid, _, _)| fid);
    if entries.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(StyError::CorruptFormat("dup field_id"));
    }
    let mut refs = try_vec::<(u32, &[u8])>(entries.len())?;
    entries
        .iter()
        .for_each(|&(f, s, e)| refs.push((f, &arena[s..e])));
    variant_enc::encode_object(out, &refs);
    Ok(())
}

fn encode_array_spans(
    arena: &[u8],
    spans: &[(usize, usize)],
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let mut refs = try_vec::<&[u8]>(spans.len())?;
    spans.iter().for_each(|&(s, e)| refs.push(&arena[s..e]));
    variant_enc::encode_array(out, &refs);
    Ok(())
}

fn reencode_variant_ref(
    vref: VariantRef<'_>,
    unified: &VariantMetadata<'_>,
    scratch: &mut ShredScratch,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), StyError> {
    if depth > MAX_VARIANT_DEPTH {
        return Err(StyError::OutOfMemory);
    }
    match vref {
        VariantRef::Null => variant_enc::encode_null(out),
        VariantRef::Bool(b) => variant_enc::encode_bool(out, b),
        VariantRef::Int8(n) => variant_enc::encode_i8(out, n),
        VariantRef::Int16(n) => variant_enc::encode_i16(out, n),
        VariantRef::Int32(n) => variant_enc::encode_i32(out, n),
        VariantRef::Int64(n) => variant_enc::encode_i64(out, n),
        VariantRef::Float64(f) => variant_enc::encode_f64(out, f),
        VariantRef::Decimal4 { value, scale } => variant_enc::encode_decimal4(out, value, scale),
        VariantRef::Decimal8 { value, scale } => variant_enc::encode_decimal8(out, value, scale),
        VariantRef::Decimal16 { value, scale } => variant_enc::encode_decimal16(out, value, scale),
        VariantRef::Date32(d) => variant_enc::encode_date32(out, d),
        VariantRef::Timestamp64 { ticks, tz_id, unit } => {
            if !variant_enc::encode_timestamp64(out, ticks, tz_id, unit) {
                return Err(StyError::CorruptFormat("ts overflow"));
            }
        }
        VariantRef::Str(s) => variant_enc::encode_str(out, s),
        VariantRef::Binary(b) => variant_enc::encode_binary(out, b),
        VariantRef::Array(arr) => {
            scratch.with_spans(depth, |sc, arena, spans| {
                for i in 0..arr.len() {
                    let s = arena.len();
                    reencode_variant_ref(
                        arr.get(i).ok_or(StyError::CorruptFormat("arr"))?,
                        unified,
                        sc,
                        arena,
                        depth + 1,
                    )?;
                    spans.push((s, arena.len()));
                }
                encode_array_spans(arena, spans, out)
            })?;
        }
        VariantRef::Object(obj) => {
            scratch.with_entries(depth, |sc, arena, entries| {
                for i in 0..obj.len() {
                    let (k, val) = obj.get_at(i).ok_or(StyError::CorruptFormat("obj"))?;
                    let fid = unified
                        .find_key(k)
                        .ok_or(StyError::CorruptFormat("missing key"))?;
                    let s = arena.len();
                    reencode_variant_ref(val, unified, sc, arena, depth + 1)?;
                    entries.push((fid, s, arena.len()));
                }
                encode_sorted_object_spans(arena, entries, out)
            })?;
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
            ShredSchema::Object(fs) => Some(ShredTypedData::Object {
                validity: ValidityBitmap::with_capacity(rows),
                fields: fs
                    .iter()
                    .map(|(k, s)| (k.clone(), Self::new_for_schema(s, rows)))
                    .collect(),
            }),
            ShredSchema::Array(e) => {
                let mut offsets = Vec::with_capacity(rows.saturating_add(1));
                offsets.push(0);
                Some(ShredTypedData::Array {
                    validity: ValidityBitmap::with_capacity(rows),
                    offsets,
                    elements: Box::new(Self::new_for_schema(e, 0)),
                })
            }
        };
        Self {
            row_count: 0,
            residual_value: Some(ResidualColumn::with_capacity(rows)),
            typed_value,
        }
    }

    fn push_absent(&mut self, depth: usize) -> Result<(), StyError> {
        if depth > MAX_VARIANT_DEPTH {
            return Err(StyError::OutOfMemory);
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
                for (_, c) in fields {
                    c.push_absent(depth + 1)?;
                }
            }
            Some(ShredTypedData::Array {
                validity,
                offsets,
                elements,
            }) => {
                validity.push(false);
                offsets.push(u32::try_from(elements.row_count).map_err(|_| StyError::OutOfMemory)?);
            }
        }
        self.row_count += 1;
        Ok(())
    }

    fn push_value(
        &mut self,
        vref: VariantRef<'_>,
        unified: &VariantMetadata<'_>,
        sc: &mut Vec<u8>,
        scratch: &mut ShredScratch,
        depth: usize,
    ) -> Result<(), StyError> {
        if depth > MAX_VARIANT_DEPTH {
            return Err(StyError::OutOfMemory);
        }
        let res = self
            .residual_value
            .as_mut()
            .ok_or(StyError::CorruptFormat("no residual"))?;
        let fb = |res: &mut ResidualColumn,
                  sc: &mut Vec<u8>,
                  scratch: &mut ShredScratch|
         -> Result<(), StyError> {
            sc.clear();
            reencode_variant_ref(vref, unified, scratch, sc, depth)?;
            res.push_bytes(sc)
        };
        match &mut self.typed_value {
            None => fb(res, sc, scratch)?,
            Some(ShredTypedData::Primitive { validity, values }) => {
                if values.try_push_variant(vref)? {
                    res.push_null();
                    validity.push(true);
                } else {
                    fb(res, sc, scratch)?;
                    validity.push(false);
                    values.push_placeholder();
                }
            }
            Some(ShredTypedData::Object { validity, fields }) => {
                if let VariantRef::Object(obj) = vref {
                    validity.push(true);
                    for (fnm, ch) in fields.iter_mut() {
                        if let Some(fv) = obj.get(fnm.as_bytes()) {
                            ch.push_value(fv, unified, sc, scratch, depth + 1)?;
                        } else {
                            ch.push_absent(depth + 1)?;
                        }
                    }
                    scratch.with_entries(depth, |sub_sc, arena, rem| {
                        for i in 0..obj.len() {
                            let (k, fv) = obj.get_at(i).ok_or(StyError::CorruptFormat("obj"))?;
                            if fields
                                .binary_search_by(|(n, _)| n.as_bytes().cmp(k))
                                .is_err()
                            {
                                let fid = unified
                                    .find_key(k)
                                    .ok_or(StyError::CorruptFormat("missing key"))?;
                                let s = arena.len();
                                reencode_variant_ref(fv, unified, sub_sc, arena, depth + 1)?;
                                rem.push((fid, s, arena.len()));
                            }
                        }
                        if rem.is_empty() {
                            res.push_null();
                        } else {
                            sc.clear();
                            encode_sorted_object_spans(arena, rem, sc)?;
                            res.push_bytes(sc)?;
                        }
                        Ok(())
                    })?;
                } else {
                    fb(res, sc, scratch)?;
                    validity.push(false);
                    for (_, ch) in fields.iter_mut() {
                        ch.push_absent(depth + 1)?;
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
                        elements.push_value(
                            arr.get(i).ok_or(StyError::CorruptFormat("arr"))?,
                            unified,
                            sc,
                            scratch,
                            depth + 1,
                        )?;
                    }
                } else {
                    fb(res, sc, scratch)?;
                    validity.push(false);
                }
                offsets.push(u32::try_from(elements.row_count).map_err(|_| StyError::OutOfMemory)?);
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
            Some(ShredTypedData::Object { fields, .. }) => fields
                .iter_mut()
                .for_each(|(_, c)| c.drop_all_null_residuals()),
            Some(ShredTypedData::Array { elements, .. }) => elements.drop_all_null_residuals(),
            _ => {}
        }
    }
}

fn normalize_schema(schema: &ShredSchema, depth: usize) -> Result<ShredSchema, StyError> {
    if depth > MAX_VARIANT_DEPTH {
        return Err(StyError::OutOfMemory);
    }
    Ok(match schema {
        ShredSchema::Unshredded => ShredSchema::Unshredded,
        ShredSchema::Primitive(p) => ShredSchema::Primitive(*p),
        ShredSchema::Array(e) => ShredSchema::Array(Box::new(normalize_schema(e, depth + 1)?)),
        ShredSchema::Object(fs) => {
            let mut sorted: Vec<_> = fs
                .iter()
                .map(|(k, s)| Ok((k.clone(), normalize_schema(s, depth + 1)?)))
                .collect::<Result<_, StyError>>()?;
            sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            if sorted.windows(2).any(|w| w[0].0 == w[1].0) {
                return Err(StyError::CorruptFormat("dup field"));
            }
            ShredSchema::Object(sorted)
        }
    })
}

pub(crate) fn shred_variant_column(
    col: &VariantColumn<'_>,
    schema: &ShredSchema,
) -> Result<ShreddedVariant, StyError> {
    let norm = normalize_schema(schema, 0)?;
    let metadata = build_unified_metadata(col, &norm)?;
    let unified =
        VariantMetadata::parse(&metadata).ok_or(StyError::CorruptFormat("unified meta"))?;
    let (mut root, mut sc, mut scratch) = (
        ShreddedNode::new_for_schema(&norm, col.len()),
        Vec::new(),
        ShredScratch::default(),
    );
    for row in 0..col.len() {
        root.push_value(
            col.value_ref(row)
                .ok_or(StyError::CorruptFormat("Variant row"))?,
            &unified,
            &mut sc,
            &mut scratch,
            0,
        )?;
    }
    root.drop_all_null_residuals();
    Ok(ShreddedVariant { metadata, root })
}

pub(crate) fn auto_shred_variant_column(
    col: &VariantColumn<'_>,
    cfg: &ShredConfig,
) -> Result<(ShredSchema, ShreddedVariant), StyError> {
    let schema = discover_shred_schema(col, cfg);
    Ok((schema.clone(), shred_variant_column(col, &schema)?))
}

fn validate_geometry(node: &ShreddedNode, depth: usize) -> Result<(), StyError> {
    if depth > MAX_VARIANT_DEPTH {
        return Err(StyError::OutOfMemory);
    }
    if let Some(r) = &node.residual_value
        && (r.len() != node.row_count
            || r.var.offsets.len() != node.row_count + 1
            || r.validity.count_nulls() != r.null_count)
    {
        return Err(StyError::CorruptFormat("residual geometry"));
    }
    match &node.typed_value {
        None => Ok(()),
        Some(ShredTypedData::Primitive { validity, values }) => {
            if validity.len() != node.row_count || values.len() != node.row_count {
                return Err(StyError::CorruptFormat("prim geometry"));
            }
            Ok(())
        }
        Some(ShredTypedData::Object { validity, fields }) => {
            if validity.len() != node.row_count {
                return Err(StyError::CorruptFormat("obj validity"));
            }
            for (i, (k, c)) in fields.iter().enumerate() {
                if c.row_count != node.row_count || fields[..i].iter().any(|(p, _)| p == k) {
                    return Err(StyError::CorruptFormat("obj child"));
                }
                validate_geometry(c, depth + 1)?;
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
                return Err(StyError::CorruptFormat("array geometry"));
            }
            validate_geometry(elements, depth + 1)
        }
    }
}

struct ReconCtx<'a> {
    meta_bytes: &'a [u8],
    meta: VariantMetadata<'a>,
}

fn reconstruct_row(
    ctx: &ReconCtx<'_>,
    node: &ShreddedNode,
    row: usize,
    req: bool,
    scratch: &mut ShredScratch,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<bool, StyError> {
    if depth > MAX_VARIANT_DEPTH {
        return Err(StyError::OutOfMemory);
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
                      arena: &mut Vec<u8>,
                      entries: &mut Vec<(u32, usize, usize)>,
                      scratch: &mut ShredScratch,
                      out: &mut Vec<u8>|
     -> Result<(), StyError> {
        for (name, ch) in fields {
            let s = arena.len();
            if reconstruct_row(ctx, ch, row, false, scratch, arena, depth + 1)? {
                let fid = ctx
                    .meta
                    .find_key(name.as_bytes())
                    .ok_or(StyError::CorruptFormat("missing key"))?;
                entries.push((fid, s, arena.len()));
            }
        }
        encode_sorted_object_spans(arena, entries, out)
    };
    match (residual, typed_valid) {
        (None, false) => {
            if req {
                out.extend_from_slice(&VARIANT_NULL_BYTES);
            }
            Ok(req)
        }
        (Some(res), false) => {
            if VariantRef::decode(ctx.meta_bytes, res).is_none() {
                return Err(StyError::CorruptFormat("bad residual"));
            }
            out.extend_from_slice(res);
            Ok(true)
        }
        (None, true) => {
            match node
                .typed_value
                .as_ref()
                .ok_or(StyError::CorruptFormat("no typed"))?
            {
                ShredTypedData::Primitive { values, .. } => values.encode_row_variant(row, out)?,
                ShredTypedData::Object { fields, .. } => {
                    scratch.with_entries(depth, |sc, arena, entries| {
                        finish_obj(fields, arena, entries, sc, out)
                    })?;
                }
                ShredTypedData::Array {
                    offsets, elements, ..
                } => {
                    let (s, e) = (offsets[row] as usize, offsets[row + 1] as usize);
                    let _ = e.checked_sub(s).ok_or(StyError::CorruptFormat("arr off"))?;
                    scratch.with_spans(depth, |sc, arena, spans| {
                        for er in s..e {
                            let st = arena.len();
                            let _ = reconstruct_row(ctx, elements, er, true, sc, arena, depth + 1)?;
                            spans.push((st, arena.len()));
                        }
                        encode_array_spans(arena, spans, out)
                    })?;
                }
            }
            Ok(true)
        }
        (Some(res), true) => {
            let Some(ShredTypedData::Object { fields, .. }) = &node.typed_value else {
                return Err(StyError::CorruptFormat("non-object residual+typed"));
            };
            let Some(VariantRef::Object(robj)) = VariantRef::decode(ctx.meta_bytes, res) else {
                return Err(StyError::CorruptFormat("State 4 residual not Object"));
            };
            scratch.with_entries(depth, |sc, arena, entries| {
                for i in 0..robj.len() {
                    let (fid, rval) = robj
                        .get_raw_at(i)
                        .ok_or(StyError::CorruptFormat("res field"))?;
                    let key = ctx
                        .meta
                        .get_key(fid)
                        .ok_or(StyError::CorruptFormat("res fid"))?;
                    if fields.iter().any(|(n, _)| n.as_bytes() == key)
                        || VariantRef::decode(ctx.meta_bytes, rval).is_none()
                    {
                        return Err(StyError::CorruptFormat("dup/corrupt res field"));
                    }
                    let st = arena.len();
                    arena.extend_from_slice(rval);
                    entries.push((fid, st, arena.len()));
                }
                finish_obj(fields, arena, entries, sc, out)
            })?;
            Ok(true)
        }
    }
}

pub(crate) fn reconstruct_variant_column(
    shredded: &ShreddedVariant,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<VariantColumn<'static>, StyError> {
    let mb = if shredded.metadata.is_empty() {
        &VARIANT_EMPTY_METADATA[..]
    } else {
        shredded.metadata.as_slice()
    };
    let ctx = ReconCtx {
        meta_bytes: mb,
        meta: VariantMetadata::parse(mb).ok_or(StyError::CorruptFormat("VariantMeta"))?,
    };
    validate_geometry(&shredded.root, 0)?;
    let (mut rows, mut pack, mut bufs, mut rbuf, mut scratch) = (
        try_vec(shredded.root.row_count)?,
        Vec::new(),
        BufferBackingList::Empty,
        Vec::new(),
        ShredScratch::default(),
    );
    for row in 0..shredded.root.row_count {
        rbuf.clear();
        let _ = reconstruct_row(&ctx, &shredded.root, row, true, &mut scratch, &mut rbuf, 0)?;
        rows.push(
            pack_variant_view(&rbuf, &mut pack, &mut bufs, budget).ok_or(StyError::OutOfMemory)?,
        );
    }
    if !pack.is_empty() {
        let _ = bufs
            .push(BufferBacking::from_vec_with_budget(pack, budget).ok_or(StyError::OutOfMemory)?);
    }
    Ok(VariantColumn::from_parts(Arc::<[u8]>::from(mb), rows, bufs))
}

pub(crate) fn compute_shred_skip_stats(
    sh: &ShreddedVariant,
    path: &[&str],
) -> Option<(ShredSkipMeta, ColumnStats)> {
    let (mut cur, mut ok) = (&sh.root, true);
    for &seg in path {
        let Some(ShredTypedData::Object { validity, fields }) = &cur.typed_value else {
            return None;
        };
        ok &= validity.all_are_valid();
        cur = &fields.iter().find(|(n, _)| n.as_ref() == seg)?.1;
    }
    let Some(ShredTypedData::Primitive { validity, values }) = &cur.typed_value else {
        return None;
    };
    let (stats, has_nan) = prim_stats(values, validity);
    Some((
        ShredSkipMeta {
            shred_type: values.prim_type,
            residual_all_null: cur.is_residual_all_null(),
            parent_all_shredded_objects: ok,
            has_nan,
        },
        stats,
    ))
}

fn min_max_by<T: Copy>(
    it: impl Iterator<Item = Option<T>>,
    cmp: impl Fn(&T, &T) -> Ordering,
) -> (Option<T>, Option<T>) {
    let (mut lo, mut hi): (Option<T>, Option<T>) = (None, None);
    for v in it.flatten() {
        lo = Some(lo.map_or(v, |m| if cmp(&v, &m) == Ordering::Less { v } else { m }));
        hi = Some(hi.map_or(v, |m| {
            if cmp(&v, &m) == Ordering::Greater {
                v
            } else {
                m
            }
        }));
    }
    (lo, hi)
}

fn prim_stats(values: &TypedPrimValues, val: &ValidityBitmap) -> (ColumnStats, bool) {
    use {ShredPrimType as P, TypedPrimBuf as B};
    let mut has_nan = false;
    let dec = |value, precision, scale| ScalarValue::Decimal128 {
        value,
        precision,
        scale,
    };
    macro_rules! omm {
        ($v:expr, $w:expr) => {{
            let (lo, hi) = min_max_by(
                $v.iter()
                    .enumerate()
                    .map(|(i, &x)| val.is_valid(i).then_some(x)),
                Ord::cmp,
            );
            (lo.map($w), hi.map($w))
        }};
    }
    let mut fmm = |it: &mut dyn Iterator<Item = f64>| {
        let (lo, hi) = min_max_by(
            it.enumerate().map(|(i, d)| {
                if !val.is_valid(i) {
                    None
                } else if d.is_nan() {
                    has_nan = true;
                    None
                } else {
                    Some(d)
                }
            }),
            f64::total_cmp,
        );
        (lo.map(ScalarValue::Float64), hi.map(ScalarValue::Float64))
    };
    let (min, max) = match (values.prim_type, &values.buf) {
        (P::Bool, B::Bool(v)) => omm!(v, |b| ScalarValue::Bool(b != 0)),
        (P::Int8 | P::Int16 | P::Int32, B::I32(v)) => omm!(v, ScalarValue::Int32),
        (P::Date32, B::I32(v)) => omm!(v, ScalarValue::Date32),
        (P::Decimal4 { scale }, B::I32(v)) => omm!(v, |x| dec(i128::from(x), 9, scale)),
        (P::Int64, B::I64(v)) => omm!(v, ScalarValue::Int64),
        (P::Decimal8 { scale }, B::I64(v)) => omm!(v, |x| dec(i128::from(x), 18, scale)),
        (P::Timestamp64 { tz_id, unit }, B::I64(v)) => {
            omm!(v, |ticks| ScalarValue::Timestamp64 { ticks, tz_id, unit })
        }
        (P::Decimal16 { scale }, B::I128(v)) => omm!(v, |x| dec(x, 38, scale)),
        (P::Float32, B::F32(v)) => fmm(&mut v.iter().map(|&x| f64::from(x))),
        (P::Float64, B::F64(v)) => fmm(&mut v.iter().copied()),
        (P::Utf8 | P::Binary, B::Var(v)) => {
            let (lo, hi) = min_max_by(
                (0..val.len()).map(|i| val.is_valid(i).then(|| v.get(i).ok())?),
                Ord::cmp,
            );
            let w = |b: &[u8]| {
                if values.prim_type == P::Utf8 {
                    core::str::from_utf8(b)
                        .ok()
                        .map(|s| ScalarValue::Utf8(String::from(s)))
                } else {
                    Some(ScalarValue::Binary(b.to_vec()))
                }
            };
            (lo.and_then(w), hi.and_then(w))
        }
        _ => (None, None),
    };
    (
        ColumnStats {
            ndv: None,
            null_count: Some(val.count_nulls() as u64),
            min,
            max,
        },
        has_nan,
    )
}

fn literal_matches_shred_type(val: &ScalarValue, st: ShredPrimType) -> bool {
    use ShredPrimType as P;
    match (st, val) {
        (P::Bool, ScalarValue::Bool(_))
        | (P::Int8 | P::Int16 | P::Int32, ScalarValue::Int32(_))
        | (P::Int64, ScalarValue::Int64(_))
        | (P::Date32, ScalarValue::Date32(_))
        | (P::Utf8, ScalarValue::Utf8(_))
        | (P::Binary, ScalarValue::Binary(_)) => true,
        (P::Float32 | P::Float64, ScalarValue::Float64(f)) => !f.is_nan(),
        (
            P::Decimal4 { scale } | P::Decimal8 { scale } | P::Decimal16 { scale },
            ScalarValue::Decimal128 { scale: vs, .. },
        ) => scale == *vs,
        (
            P::Timestamp64 { tz_id, unit },
            ScalarValue::Timestamp64 {
                tz_id: vtz,
                unit: vu,
                ..
            },
        ) => tz_id == *vtz && unit == *vu,
        _ => false,
    }
}

fn predicate_eligible(op: &PredicateOp, meta: &ShredSkipMeta) -> bool {
    match op {
        PredicateOp::IsNull => meta.parent_all_shredded_objects,
        PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(_, v) => literal_matches_shred_type(v, meta.shred_type),
        PredicateOp::Between { lo, hi, .. } => {
            literal_matches_shred_type(lo, meta.shred_type)
                && literal_matches_shred_type(hi, meta.shred_type)
        }
        PredicateOp::InList(l) => l
            .iter()
            .all(|v| literal_matches_shred_type(v, meta.shred_type)),
        PredicateOp::Prefix(_) => matches!(meta.shred_type, ShredPrimType::Utf8),
        PredicateOp::Or(ops) => !ops.is_empty() && ops.iter().all(|s| predicate_eligible(s, meta)),
    }
}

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
    if !meta.residual_all_null
        || !predicate_eligible(pred, meta)
        || (meta.has_nan && matches!(pred, PredicateOp::Cmp(CmpOp::Ne, _)))
    {
        return false;
    }
    let nc = stats.null_count.unwrap_or(row_count);
    let (min, max) = match (&stats.min, &stats.max) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ if nc == row_count => (&ScalarValue::Null, &ScalarValue::Null),
        _ => return false,
    };
    !eval_stats_may_match(
        &ScanPredicate {
            col: 0,
            op: pred.clone(),
        },
        min,
        max,
        nc,
        row_count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{
        BufferBacking, CmpOp, PredicateOp, ScalarValue, StringView, VariantColumn,
        VariantMetadataBuilder, VariantRef, variant_enc,
    };
    use alloc::vec;
    use alloc::vec::Vec;

    fn make_variant_col(
        build: impl FnOnce(&mut VariantMetadataBuilder, &mut Vec<Vec<u8>>),
    ) -> VariantColumn<'static> {
        let (mut mb, mut rows) = (VariantMetadataBuilder::new(), Vec::new());
        build(&mut mb, &mut rows);
        let (meta_bytes, _) = mb.finish();
        let mut vc = VariantColumn::with_capacity(rows.len());
        vc.metadata = crate::model::columnar::VariantMeta::from_shared(meta_bytes.as_slice());
        for r in rows {
            let sv = StringView::try_new_inline(&r).unwrap_or_else(|| {
                let bidx = vc.buffers.push(BufferBacking::from_vec(r.clone()));
                StringView::new_outline(&r, bidx, 0)
            });
            vc.values.push(sv);
        }
        vc
    }

    #[test]
    fn shred_node_wire_roundtrip_and_reserved_checks() {
        let node = StyVariantShredNode {
            root_variant_col_id: 3,
            metadata_col_id: 4,
            residual_value_col_id: SHRED_COL_NONE,
            typed_value_col_id: 5,
            field_path_str_id: 9,
            shred_kind: ShredKind::PrimitiveLeaf,
            shred_flags: SHRED_FLAG_RESIDUAL_ALL_NULL,
        };
        let mut raw = Vec::new();
        node.encode(&mut raw);
        let arr: [u8; 24] = raw.try_into().unwrap();
        assert_eq!(StyVariantShredNode::from_bytes(&arr).unwrap(), node);
        let mut bad = arr;
        bad[22] = 1;
        assert!(matches!(
            StyVariantShredNode::from_bytes(&bad),
            Err(StyError::InvalidReservedBytes(_))
        ));
    }

    #[test]
    fn auto_shred_reconstruct_and_sound_skip_gate() {
        let vc = make_variant_col(|mb, rows| {
            let (k_price, k_tag) = (mb.intern(b"price"), mb.intern(b"tag"));
            for i in 0..32i64 {
                let (mut vb, mut pv, mut tv) = (Vec::new(), Vec::new(), Vec::new());
                variant_enc::encode_i64(&mut pv, 100 + i);
                variant_enc::encode_str(&mut tv, b"ok");
                let mut pairs = vec![(k_price, pv.as_slice()), (k_tag, tv.as_slice())];
                pairs.sort_by_key(|&(id, _)| id);
                variant_enc::encode_object(&mut vb, &pairs);
                rows.push(vb);
            }
        });
        let (schema, sh) = auto_shred_variant_column(&vc, &ShredConfig::default()).unwrap();
        assert!(matches!(schema, ShredSchema::Object(_)));
        let recon = reconstruct_variant_column(&sh, None).unwrap();
        for r in 0..vc.len() {
            let (VariantRef::Object(oa), VariantRef::Object(ob)) =
                (vc.value_ref(r).unwrap(), recon.value_ref(r).unwrap())
            else {
                panic!()
            };
            assert!(
                matches!((oa.get(b"price"), ob.get(b"price")), (Some(VariantRef::Int64(x)), Some(VariantRef::Int64(y))) if x == y)
            );
            assert!(
                matches!((oa.get(b"tag"), ob.get(b"tag")), (Some(VariantRef::Str(x)), Some(VariantRef::Str(y))) if x == y)
            );
        }
        let (meta, stats) = compute_shred_skip_stats(&sh, &["price"]).unwrap();
        assert!(can_skip_shredded_unit(
            &meta,
            &stats,
            32,
            &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(500))
        ));
        assert!(!can_skip_shredded_unit(
            &meta,
            &stats,
            32,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(110))
        ));
    }
}
