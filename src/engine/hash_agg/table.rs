//! Specialized single-integer, single-string, and general 8-byte-salted open-addressed hash tables.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{AggOp, AggregateSpec, CmpMode, SortKey};
use crate::model::columnar::hash::{
    f64_to_sortable_u64, hash_bytes, hash_bytes_long, hash_col_row, hash_i64, hash_inline_words,
    hash_null_key, hash_numeric_decimal128, sortable_u64_to_f64,
};
use crate::model::columnar::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType, OwnedBatch,
    ScalarValue, StringView, TrackedBuf, ValidityBitmap, VariantRef, VectorBatch,
    decode_variant_framed, timestamp_to_nanos,
};

use super::super::EngineError;
use super::super::eval_ops::{cmp_scalars, hash_batch_key_cols};
use super::super::sort::{
    col_row_is_null, flush_col_arena, push_default_slot, push_scalar_into_col_data,
    split_dense_owned_batch,
};
use super::super::spill::{decode_scalar_slice, encode_scalar_into};
use super::super::unwrap_dict_type;
use super::state::{
    GroupAggStates, build_variant_column_from_framed, extract_bool, extract_bytes, extract_f64,
    extract_i64, extract_i128, extract_variant_framed,
};
use super::{EMPTY_DIR_U64, EMPTY_GROUP_U32};

#[inline]
pub(super) fn view_slice<'a>(sv: &'a StringView, arena: &'a [u8]) -> &'a [u8] {
    sv.inline_bytes().unwrap_or_else(|| {
        let off = sv.offset().unwrap_or(0) as usize;
        &arena[off..off + sv.len()]
    })
}

#[inline]
fn intern_arena_view(bytes: &[u8], arena: &mut Vec<u8>) -> StringView {
    StringView::try_new_inline(bytes).unwrap_or_else(|| {
        let off = arena.len() as u32;
        arena.extend_from_slice(bytes);
        StringView::new_outline(bytes, 0, off)
    })
}

fn null_flags_to_bitmap(is_null: &[u8]) -> Option<ValidityBitmap> {
    if is_null.iter().all(|&x| x == 0) {
        return None;
    }
    let mut bm = ValidityBitmap::with_capacity(is_null.len());
    for &x in is_null {
        bm.push(x == 0);
    }
    Some(bm)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn consume_dict_col(
    col: &ColumnVector<'_>,
    keys: &crate::model::columnar::DictKeys,
    values: &ColumnVector<'_>,
    sel: Option<&[u32]>,
    n: usize,
    group_ids: &mut Vec<u32>,
    mut on_entry: impl FnMut(Option<usize>) -> u32,
) {
    let mut dict_map = vec![EMPTY_GROUP_U32; values.len()];
    for i in 0..n {
        let phys = sel.map_or(i, |s| s[i] as usize);
        if !col.is_valid(phys) {
            group_ids.push(on_entry(None));
            continue;
        }
        let code = keys.get(phys);
        let g = if dict_map[code] != EMPTY_GROUP_U32 {
            dict_map[code]
        } else {
            let g = on_entry(Some(code));
            dict_map[code] = g;
            g
        };
        group_ids.push(g);
    }
}

fn finalize_agg_batches(
    mut columns: Vec<ColumnVector<'static>>,
    aggs: GroupAggStates,
    agg_schema: &[LogicalType],
    raw_len: usize,
) -> Vec<OwnedBatch> {
    for (agg_col, ty) in aggs.cols.into_iter().zip(agg_schema.iter()) {
        columns.push(agg_col.into_column(ty.clone()));
    }
    split_dense_owned_batch(VectorBatch {
        columns,
        sel: None,
        raw_len,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    })
}

// ============================================================================
// Specialized Int64 / Int32 / Date32 / Timestamp64 Hash Table
// ============================================================================

#[derive(Clone, Copy)]
#[repr(C)]
struct I64Slot {
    key: i64,
    gid: u32,
    _pad: u32,
}

impl I64Slot {
    const EMPTY: Self = Self {
        key: 0,
        gid: EMPTY_GROUP_U32,
        _pad: 0,
    };
}

pub(super) struct Int64AggTable {
    key_col: usize,
    key_type: LogicalType,
    seed: u64,
    slots: Vec<I64Slot>,
    mask: usize,
    null_group: Option<u32>,
    keys: Vec<i64>,
    is_null: Vec<u8>,
    aggs: GroupAggStates,
}

impl Int64AggTable {
    pub(super) fn new(
        key_col: usize,
        key_type: LogicalType,
        ops: &[AggOp],
        input_schema: &[LogicalType],
        seed: u64,
    ) -> Result<Self, EngineError> {
        let cap = 256usize;
        Ok(Self {
            key_col,
            key_type,
            seed,
            slots: vec![I64Slot::EMPTY; cap],
            mask: cap - 1,
            null_group: None,
            keys: Vec::new(),
            is_null: Vec::new(),
            aggs: GroupAggStates::new(ops, input_schema)?,
        })
    }

    #[inline]
    pub(super) fn num_groups(&self) -> usize {
        self.keys.len()
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.slots.capacity() * core::mem::size_of::<I64Slot>()
            + self.keys.capacity() * 8
            + self.is_null.capacity()
            + self.aggs.estimated_bytes()
    }

    #[inline(always)]
    fn hash_key(&self, k: i64) -> u64 {
        match self.key_type {
            LogicalType::Timestamp64 { unit, .. } => {
                hash_numeric_decimal128(timestamp_to_nanos(k, unit), 0, self.seed)
            }
            LogicalType::Decimal { scale, .. } if scale != 0 => {
                hash_numeric_decimal128(i128::from(k), scale, self.seed)
            }
            _ => hash_i64(k, self.seed),
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(256);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![I64Slot::EMPTY; new_cap];
        for (gid, (&k, &n)) in self.keys.iter().zip(self.is_null.iter()).enumerate() {
            if n != 0 {
                continue;
            }
            let mut slot = (self.hash_key(k) as usize) & new_mask;
            while new_slots[slot].gid != EMPTY_GROUP_U32 {
                slot = (slot + 1) & new_mask;
            }
            new_slots[slot] = I64Slot {
                key: k,
                gid: gid as u32,
                _pad: 0,
            };
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn get_or_insert_null(&mut self) -> u32 {
        if let Some(g) = self.null_group {
            return g;
        }
        let g = self.keys.len() as u32;
        self.keys.push(0);
        self.is_null.push(1);
        self.aggs.push_empty_group();
        self.null_group = Some(g);
        g
    }

    #[inline(always)]
    fn get_or_insert_with_hash(&mut self, key: i64, hash: u64) -> u32 {
        let mut slot = (hash as usize) & self.mask;
        loop {
            let entry = self.slots[slot];
            if entry.gid == EMPTY_GROUP_U32 {
                let new_g = self.keys.len() as u32;
                self.slots[slot] = I64Slot {
                    key,
                    gid: new_g,
                    _pad: 0,
                };
                self.keys.push(key);
                self.is_null.push(0);
                self.aggs.push_empty_group();
                if self.keys.len() * 2 >= self.slots.len() {
                    self.grow();
                }
                return new_g;
            }
            if entry.key == key {
                return entry.gid;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get_or_insert(&mut self, key: i64) -> u32 {
        let h = self.hash_key(key);
        self.get_or_insert_with_hash(key, h)
    }

    pub(super) fn merge_partial_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let sel = batch.sel.as_deref();
        let ColumnData::FlatU64(hashes) = &batch.columns[0].data else {
            unreachable!("partial batch column 0 must be FlatU64 hashes");
        };
        let key_col = &batch.columns[1];
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let g = if col_row_is_null(key_col, phys) {
                self.get_or_insert_null()
            } else {
                self.get_or_insert_with_hash(extract_i64(key_col, phys).unwrap_or(0), hashes[phys])
            };
            group_ids.push(g);
        }
        self.aggs
            .merge_partial_columns(&batch.columns[2..], sel, group_ids);
    }

    pub(super) fn consume_batch(&mut self, batch: &VectorBatch<'_>, group_ids: &mut Vec<u32>) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let col = &batch.columns[self.key_col];
        let sel = batch.sel.as_deref();

        if let ColumnData::Dictionary { keys, values } = &col.data {
            consume_dict_col(col, keys, values, sel, n, group_ids, |code| match code {
                Some(c) if !col_row_is_null(values, c) => {
                    self.get_or_insert(extract_i64(values, c).unwrap_or(0))
                }
                _ => self.get_or_insert_null(),
            });
            self.aggs.update_batch(batch, group_ids);
            return;
        }

        if sel.is_none() && col.is_fast_all_valid() {
            match &col.data {
                ColumnData::FlatI64(vals) => {
                    for &k in &vals[..n] {
                        group_ids.push(self.get_or_insert(k));
                    }
                    self.aggs.update_batch(batch, group_ids);
                    return;
                }
                ColumnData::FlatI32(vals) => {
                    for &k in &vals[..n] {
                        group_ids.push(self.get_or_insert(i64::from(k)));
                    }
                    self.aggs.update_batch(batch, group_ids);
                    return;
                }
                _ => {}
            }
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let g = if col_row_is_null(col, phys) {
                self.get_or_insert_null()
            } else {
                self.get_or_insert(extract_i64(col, phys).unwrap_or(0))
            };
            group_ids.push(g);
        }
        self.aggs.update_batch(batch, group_ids);
    }

    fn build_key_col(
        key_type: LogicalType,
        keys: Vec<i64>,
        null_group: Option<u32>,
        is_null: &[u8],
    ) -> ColumnVector<'static> {
        let key_bm = null_group.and_then(|_| null_flags_to_bitmap(is_null));
        match key_type {
            LogicalType::Int32 | LogicalType::Date32 => ColumnVector::with_validity(
                key_type,
                ColumnData::FlatI32(keys.into_iter().map(|v| v as i32).collect()),
                key_bm,
            ),
            other => ColumnVector::with_validity(other, ColumnData::FlatI64(keys), key_bm),
        }
    }

    pub(super) fn into_partial_batch(self) -> Option<OwnedBatch> {
        let n = self.keys.len();
        if n == 0 {
            return None;
        }
        let hashes: Vec<u64> = self
            .keys
            .iter()
            .zip(&self.is_null)
            .map(|(&k, &is_n)| {
                if is_n != 0 {
                    hash_null_key(self.seed)
                } else {
                    self.hash_key(k)
                }
            })
            .collect();
        let key_col = Self::build_key_col(self.key_type, self.keys, self.null_group, &self.is_null);
        Some(build_partial_batch(hashes, vec![key_col], self.aggs, n))
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        let n = self.keys.len();
        if n == 0 {
            return Vec::new();
        }
        let key_col = Self::build_key_col(self.key_type, self.keys, self.null_group, &self.is_null);
        finalize_agg_batches(vec![key_col], self.aggs, &out_schema[1..], n)
    }
}

// ============================================================================
// General / Multi-key Hash Table (8-byte salted directory + dense arena)
// ============================================================================

enum KeyArenaCol {
    I64(Vec<i64>, Vec<u8>),
    I128(Vec<i128>, Vec<u8>),
    Bytes(Vec<StringView>, Vec<u8>, bool),
    Nested(Vec<StringView>, Vec<u8>),
    Null(usize),
}

#[inline]
fn extract_fixed64_key(col: &ColumnVector<'_>, row: usize) -> i64 {
    match unwrap_dict_type(&col.logical_type) {
        LogicalType::Float64 => f64_to_sortable_u64(extract_f64(col, row).unwrap_or(0.0)) as i64,
        LogicalType::Bool => i64::from(extract_bool(col, row).unwrap_or(false)),
        _ => extract_i64(col, row).unwrap_or(0),
    }
}

impl KeyArenaCol {
    fn new(ty: &LogicalType) -> Self {
        match unwrap_dict_type(ty) {
            LogicalType::Int32
            | LogicalType::Date32
            | LogicalType::Int64
            | LogicalType::Timestamp64 { .. }
            | LogicalType::Float64
            | LogicalType::Bool
            | LogicalType::Decimal {
                precision: 0..=18, ..
            } => Self::I64(Vec::new(), Vec::new()),
            LogicalType::UInt64 | LogicalType::Decimal { .. } => Self::I128(Vec::new(), Vec::new()),
            LogicalType::Utf8 | LogicalType::Binary => Self::Bytes(Vec::new(), Vec::new(), false),
            LogicalType::Variant => Self::Bytes(Vec::new(), Vec::new(), true),
            LogicalType::Struct(_) | LogicalType::List(_) => Self::Nested(Vec::new(), Vec::new()),
            LogicalType::Null | LogicalType::Dict { .. } => Self::Null(0),
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Self::I64(v, n) => v.capacity() * 8 + n.capacity(),
            Self::I128(v, n) => v.capacity() * 16 + n.capacity(),
            Self::Bytes(v, n, _) | Self::Nested(v, n) => v.capacity() * 16 + n.capacity(),
            Self::Null(_) => 0,
        }
    }

    #[inline]
    fn eq_batch_row(
        &self,
        gid: usize,
        col: &ColumnVector<'_>,
        row: usize,
        str_arena: &[u8],
    ) -> bool {
        let row_null = col_row_is_null(col, row);
        match self {
            Self::I64(v, n) => {
                (n[gid] != 0) == row_null && (row_null || v[gid] == extract_fixed64_key(col, row))
            }
            Self::I128(v, n) => {
                (n[gid] != 0) == row_null
                    && (row_null || v[gid] == extract_i128(col, row).unwrap_or(0))
            }
            Self::Bytes(views, is_n, false) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                if row_null {
                    return true;
                }
                let stored = views[gid];
                if let ColumnData::StringView {
                    views: src_views,
                    buffers,
                } = &col.data
                {
                    let cand = src_views[row];
                    if stored.head_u64() != cand.head_u64() {
                        return false;
                    }
                    return if stored.is_inline() {
                        stored.raw_tail() == cand.raw_tail()
                    } else {
                        let off = stored.offset().unwrap_or(0) as usize;
                        str_arena[off + 4..off + stored.len()] == cand.as_bytes(buffers)[4..]
                    };
                }
                view_slice(&stored, str_arena) == extract_bytes(col, row).unwrap_or(&[])
            }
            Self::Bytes(views, is_n, true) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                if row_null {
                    return true;
                }
                let Some(va) = decode_variant_framed(view_slice(&views[gid], str_arena))
                    .and_then(|(m, v)| VariantRef::decode(m, v))
                else {
                    return false;
                };
                let vb = match &col.data {
                    ColumnData::Variant(vc) => vc.value_ref(row),
                    ColumnData::Dictionary { keys, values } => match &values.data {
                        ColumnData::Variant(vc) => vc.value_ref(keys.get(row)),
                        _ => None,
                    },
                    ColumnData::Constant {
                        value: ScalarValue::Variant(b),
                        ..
                    } => decode_variant_framed(b).and_then(|(m, v)| VariantRef::decode(m, v)),
                    _ => None,
                };
                vb.is_some_and(|r| va.cmp_jq_total(&r) == Ordering::Equal)
            }
            Self::Nested(views, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                if row_null {
                    return true;
                }
                decode_scalar_slice(view_slice(&views[gid], str_arena)).is_ok_and(|stored| {
                    cmp_scalars(
                        &stored,
                        &col.slice_row_typed_scalar(row),
                        &SortKey::asc(0),
                        CmpMode::JqTotalOrder,
                    ) == Ordering::Equal
                })
            }
            Self::Null(_) => row_null,
        }
    }

    fn is_null_at(&self, gid: usize) -> bool {
        match self {
            Self::I64(_, n) | Self::I128(_, n) | Self::Bytes(_, n, _) | Self::Nested(_, n) => {
                n[gid] != 0
            }
            Self::Null(_) => true,
        }
    }

    fn push_null(&mut self) {
        match self {
            Self::I64(v, n) => {
                n.push(1);
                v.push(0);
            }
            Self::I128(v, n) => {
                n.push(1);
                v.push(0);
            }
            Self::Bytes(views, n, _) | Self::Nested(views, n) => {
                n.push(1);
                views.push(StringView::EMPTY);
            }
            Self::Null(cnt) => *cnt += 1,
        }
    }

    fn push_from_batch(&mut self, col: &ColumnVector<'_>, row: usize, str_arena: &mut Vec<u8>) {
        let is_null = col_row_is_null(col, row);
        match self {
            Self::I64(v, n) => {
                n.push(u8::from(is_null));
                v.push(if is_null {
                    0
                } else {
                    extract_fixed64_key(col, row)
                });
            }
            Self::I128(v, n) => {
                n.push(u8::from(is_null));
                v.push(if is_null {
                    0
                } else {
                    extract_i128(col, row).unwrap_or(0)
                });
            }
            Self::Bytes(views, n, is_var) => {
                n.push(u8::from(is_null));
                views.push(if is_null {
                    StringView::EMPTY
                } else if *is_var {
                    intern_arena_view(
                        &extract_variant_framed(col, row).unwrap_or_default(),
                        str_arena,
                    )
                } else {
                    intern_arena_view(extract_bytes(col, row).unwrap_or(&[]), str_arena)
                });
            }
            Self::Nested(views, n) => {
                n.push(u8::from(is_null));
                views.push(if is_null {
                    StringView::EMPTY
                } else {
                    let mut buf = Vec::new();
                    let _ = encode_scalar_into(&mut buf, &col.slice_row_typed_scalar(row));
                    intern_arena_view(&buf, str_arena)
                });
            }
            Self::Null(cnt) => *cnt += 1,
        }
    }

    fn into_column(
        self,
        ty: LogicalType,
        str_arena: &[u8],
        shared_arena: Option<&BufferBacking<'static>>,
    ) -> ColumnVector<'static> {
        match self {
            Self::I64(v, n) => {
                let data = match &ty {
                    LogicalType::Float64 => ColumnData::FlatF64(
                        v.into_iter()
                            .map(|x| sortable_u64_to_f64(x as u64))
                            .collect(),
                    ),
                    LogicalType::Bool => {
                        ColumnData::FlatBool(v.into_iter().map(|x| u8::from(x != 0)).collect())
                    }
                    LogicalType::Int32
                    | LogicalType::Date32
                    | LogicalType::Decimal {
                        precision: 0..=9, ..
                    } => ColumnData::FlatI32(v.into_iter().map(|x| x as i32).collect()),
                    _ => ColumnData::FlatI64(v),
                };
                ColumnVector::with_validity(ty, data, null_flags_to_bitmap(&n))
            }
            Self::I128(v, n) => {
                let data = if matches!(ty, LogicalType::UInt64) {
                    ColumnData::FlatU64(v.into_iter().map(|x| x as u64).collect())
                } else {
                    ColumnData::FlatI128(v)
                };
                ColumnVector::with_validity(ty, data, null_flags_to_bitmap(&n))
            }
            Self::Bytes(views, n, false) => {
                let buffers = match shared_arena {
                    Some(buf) => BufferBackingList::One(buf.clone()),
                    None => BufferBackingList::Empty,
                };
                ColumnVector::with_validity(
                    ty,
                    ColumnData::StringView { views, buffers },
                    null_flags_to_bitmap(&n),
                )
            }
            Self::Bytes(views, n, true) => {
                let items = views
                    .into_iter()
                    .zip(n)
                    .map(|(sv, is_null)| {
                        (is_null == 0).then(|| view_slice(&sv, str_arena).to_vec())
                    })
                    .collect();
                build_variant_column_from_framed(items)
            }
            Self::Nested(views, n) => {
                let mut col = ColumnVector::new_empty(ty, views.len());
                let mut arena = Vec::new();
                for (sv, &is_null) in views.iter().zip(&n) {
                    if is_null != 0 {
                        push_default_slot(&mut col.data);
                    } else if let Ok(val) = decode_scalar_slice(view_slice(sv, str_arena)) {
                        push_scalar_into_col_data(&val, &mut col.data, &mut arena);
                    } else {
                        push_default_slot(&mut col.data);
                    }
                }
                let _ = flush_col_arena(&mut col.data, &mut arena, None);
                col.set_arrow_validity(null_flags_to_bitmap(&n));
                col
            }
            Self::Null(len) => ColumnVector::new(
                LogicalType::Null,
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    len,
                },
            ),
        }
    }
}

#[inline]
const fn make_dir_entry(hash: u64, gid: u32) -> u64 {
    (((hash >> 48) & 0x7fff) << 48) | (gid as u64)
}

pub(super) struct GeneralAggTable {
    key_cols_idx: Vec<usize>,
    key_types: Vec<LogicalType>,
    seed: u64,
    dir: Vec<u64>,
    mask: usize,
    hashes: Vec<u64>,
    key_arena: Vec<KeyArenaCol>,
    str_arena: Vec<u8>,
    aggs: GroupAggStates,
}

impl GeneralAggTable {
    pub(super) fn new(
        key_cols_idx: &[usize],
        input_schema: &[LogicalType],
        ops: &[AggOp],
        seed: u64,
    ) -> Result<Self, EngineError> {
        let cap = 256usize;
        let key_types: Vec<LogicalType> = key_cols_idx
            .iter()
            .map(|&c| unwrap_dict_type(&input_schema[c]))
            .collect();
        let key_arena = key_types.iter().map(KeyArenaCol::new).collect();
        Ok(Self {
            key_cols_idx: key_cols_idx.to_vec(),
            key_types,
            seed,
            dir: vec![EMPTY_DIR_U64; cap],
            mask: cap - 1,
            hashes: Vec::new(),
            key_arena,
            str_arena: Vec::new(),
            aggs: GroupAggStates::new(ops, input_schema)?,
        })
    }

    #[inline]
    pub(super) fn num_groups(&self) -> usize {
        self.hashes.len()
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.dir.capacity() * 8
            + self.hashes.capacity() * 8
            + self
                .key_arena
                .iter()
                .map(KeyArenaCol::estimated_bytes)
                .sum::<usize>()
            + self.str_arena.capacity()
            + self.aggs.estimated_bytes()
    }

    fn grow(&mut self) {
        let new_cap = (self.dir.len() * 2).max(256);
        let new_mask = new_cap - 1;
        let mut new_dir = vec![EMPTY_DIR_U64; new_cap];
        for (gid, &h) in self.hashes.iter().enumerate() {
            let mut slot = (h as usize) & new_mask;
            while new_dir[slot] != EMPTY_DIR_U64 {
                slot = (slot + 1) & new_mask;
            }
            new_dir[slot] = make_dir_entry(h, gid as u32);
        }
        self.dir = new_dir;
        self.mask = new_mask;
    }

    #[inline(always)]
    fn get_or_insert_with(
        &mut self,
        hash: u64,
        eq: impl Fn(&[usize], &[KeyArenaCol], &[u8], usize) -> bool,
        push: impl FnOnce(&[usize], &mut [KeyArenaCol], &mut Vec<u8>),
    ) -> u32 {
        if (self.hashes.len() + 1) * 2 >= self.dir.len() {
            self.grow();
        }
        let salt = (hash >> 48) & 0x7fff;
        let mut slot = (hash as usize) & self.mask;
        loop {
            let entry = self.dir[slot];
            if entry == EMPTY_DIR_U64 {
                let gid = self.hashes.len() as u32;
                self.dir[slot] = make_dir_entry(hash, gid);
                self.hashes.push(hash);
                push(&self.key_cols_idx, &mut self.key_arena, &mut self.str_arena);
                self.aggs.push_empty_group();
                return gid;
            }
            if (entry >> 48) == salt {
                let gid = entry as usize & 0xffff_ffff;
                if self.hashes[gid] == hash
                    && eq(&self.key_cols_idx, &self.key_arena, &self.str_arena, gid)
                {
                    return gid as u32;
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    pub(super) fn consume_batch(&mut self, batch: &VectorBatch<'_>, group_ids: &mut Vec<u32>) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let sel = batch.sel.as_deref();

        if self.key_cols_idx.len() == 1
            && let ColumnData::Dictionary { keys, values } =
                &batch.columns[self.key_cols_idx[0]].data
        {
            let col = &batch.columns[self.key_cols_idx[0]];
            let mut null_gid: Option<u32> = None;
            consume_dict_col(col, keys, values, sel, n, group_ids, |code| match code {
                None => *null_gid.get_or_insert_with(|| {
                    self.get_or_insert_with(
                        hash_null_key(self.seed),
                        |_, ka, _, gid| ka[0].is_null_at(gid),
                        |_, ka, _| ka[0].push_null(),
                    )
                }),
                Some(c) => {
                    let h = hash_col_row(values, c, self.seed);
                    self.get_or_insert_with(
                        h,
                        |_, ka, arena, gid| ka[0].eq_batch_row(gid, values, c, arena),
                        |_, ka, arena| ka[0].push_from_batch(values, c, arena),
                    )
                }
            });
            self.aggs.update_batch(batch, group_ids);
            return;
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let h = hash_batch_key_cols(batch, phys, &self.key_cols_idx, self.seed);
            let g = self.get_or_insert_with(
                h,
                |key_cols_idx, ka, arena, gid| {
                    key_cols_idx.iter().enumerate().all(|(k_i, &c_idx)| {
                        ka[k_i].eq_batch_row(gid, &batch.columns[c_idx], phys, arena)
                    })
                },
                |key_cols_idx, ka, arena| {
                    for (k_i, &c_idx) in key_cols_idx.iter().enumerate() {
                        ka[k_i].push_from_batch(&batch.columns[c_idx], phys, arena);
                    }
                },
            );
            group_ids.push(g);
        }
        self.aggs.update_batch(batch, group_ids);
    }

    pub(super) fn merge_partial_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let sel = batch.sel.as_deref();
        let ColumnData::FlatU64(hashes) = &batch.columns[0].data else {
            unreachable!("partial batch column 0 must be FlatU64 hashes");
        };
        let n_keys = self.key_types.len();
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let h = hashes[phys];
            let g = self.get_or_insert_with(
                h,
                |_, ka, arena, gid| {
                    (0..n_keys)
                        .all(|k_i| ka[k_i].eq_batch_row(gid, &batch.columns[1 + k_i], phys, arena))
                },
                |_, ka, arena| {
                    for (k_i, kc) in ka.iter_mut().enumerate().take(n_keys) {
                        kc.push_from_batch(&batch.columns[1 + k_i], phys, arena);
                    }
                },
            );
            group_ids.push(g);
        }
        self.aggs
            .merge_partial_columns(&batch.columns[1 + n_keys..], sel, group_ids);
    }

    fn build_key_cols(
        key_arena: Vec<KeyArenaCol>,
        key_types: Vec<LogicalType>,
        str_arena: &[u8],
    ) -> Vec<ColumnVector<'static>> {
        let shared = (key_arena
            .iter()
            .any(|ka| matches!(ka, KeyArenaCol::Bytes(_, _, false)))
            && !str_arena.is_empty())
        .then(|| BufferBacking::from_tracked(Arc::new(TrackedBuf::new(str_arena.to_vec()))));
        key_arena
            .into_iter()
            .zip(key_types)
            .map(|(ka, ty)| ka.into_column(ty, str_arena, shared.as_ref()))
            .collect()
    }

    pub(super) fn into_partial_batch(self) -> Option<OwnedBatch> {
        let n = self.hashes.len();
        if n == 0 {
            return None;
        }
        let key_cols = Self::build_key_cols(self.key_arena, self.key_types, &self.str_arena);
        Some(build_partial_batch(self.hashes, key_cols, self.aggs, n))
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        let n = self.hashes.len();
        if n == 0 {
            return Vec::new();
        }
        let n_keys = self.key_arena.len();
        let key_cols = Self::build_key_cols(self.key_arena, self.key_types, &self.str_arena);
        finalize_agg_batches(key_cols, self.aggs, &out_schema[n_keys..], n)
    }
}

// ============================================================================
// Specialized Single-Key StringView Hash Table (inline 2-word compare + head fast-reject)
// ============================================================================

#[derive(Clone, Copy)]
#[repr(C)]
struct StrSlot {
    view: StringView,
    gid: u32,
    hash_hi: u32,
}

impl StrSlot {
    const EMPTY: Self = Self {
        view: StringView::EMPTY,
        gid: EMPTY_GROUP_U32,
        hash_hi: 0,
    };
}

pub(super) struct StringAggTable {
    key_col: usize,
    key_type: LogicalType,
    seed: u64,
    slots: Vec<StrSlot>,
    mask: usize,
    null_group: Option<u32>,
    keys: Vec<StringView>,
    hashes: Vec<u64>,
    is_null: Vec<u8>,
    str_arena: Vec<u8>,
    aggs: GroupAggStates,
}

impl StringAggTable {
    pub(super) fn new(
        key_col: usize,
        key_type: LogicalType,
        ops: &[AggOp],
        input_schema: &[LogicalType],
        seed: u64,
    ) -> Result<Self, EngineError> {
        let cap = 256usize;
        Ok(Self {
            key_col,
            key_type,
            seed,
            slots: vec![StrSlot::EMPTY; cap],
            mask: cap - 1,
            null_group: None,
            keys: Vec::new(),
            hashes: Vec::new(),
            is_null: Vec::new(),
            str_arena: Vec::new(),
            aggs: GroupAggStates::new(ops, input_schema)?,
        })
    }

    #[inline]
    pub(super) fn num_groups(&self) -> usize {
        self.keys.len()
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.slots.capacity() * core::mem::size_of::<StrSlot>()
            + self.keys.capacity() * 16
            + self.hashes.capacity() * 8
            + self.is_null.capacity()
            + self.str_arena.capacity()
            + self.aggs.estimated_bytes()
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(256);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![StrSlot::EMPTY; new_cap];
        for (gid, ((&sv, &h), &is_n)) in self
            .keys
            .iter()
            .zip(&self.hashes)
            .zip(&self.is_null)
            .enumerate()
        {
            if is_n != 0 {
                continue;
            }
            let mut slot = (h as usize) & new_mask;
            while new_slots[slot].gid != EMPTY_GROUP_U32 {
                slot = (slot + 1) & new_mask;
            }
            new_slots[slot] = StrSlot {
                view: sv,
                gid: gid as u32,
                hash_hi: (h >> 32) as u32,
            };
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn get_or_insert_null(&mut self) -> u32 {
        if let Some(g) = self.null_group {
            return g;
        }
        let g = self.keys.len() as u32;
        self.keys.push(StringView::EMPTY);
        self.hashes.push(hash_null_key(self.seed));
        self.is_null.push(1);
        self.aggs.push_empty_group();
        self.null_group = Some(g);
        g
    }

    #[inline(always)]
    fn get_or_insert_inline(&mut self, cand: StringView, hash: u64) -> u32 {
        let (cand_lo, cand_hi) = cand.words_u64();
        let mut slot = (hash as usize) & self.mask;
        loop {
            let entry = self.slots[slot];
            if entry.gid == EMPTY_GROUP_U32 {
                let new_g = self.keys.len() as u32;
                self.slots[slot] = StrSlot {
                    view: cand,
                    gid: new_g,
                    hash_hi: (hash >> 32) as u32,
                };
                self.keys.push(cand);
                self.hashes.push(hash);
                self.is_null.push(0);
                self.aggs.push_empty_group();
                if self.keys.len() * 2 >= self.slots.len() {
                    self.grow();
                }
                return new_g;
            }
            if entry.view.words_u64() == (cand_lo, cand_hi) {
                return entry.gid;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get_or_insert_outline(&mut self, cand_head: u64, cand_bytes: &[u8], hash: u64) -> u32 {
        let mut slot = (hash as usize) & self.mask;
        let len = cand_bytes.len();
        let hash_hi = (hash >> 32) as u32;
        loop {
            let entry = self.slots[slot];
            if entry.gid == EMPTY_GROUP_U32 {
                let new_g = self.keys.len() as u32;
                let off = self.str_arena.len() as u32;
                self.str_arena.extend_from_slice(cand_bytes);
                let stored = StringView::new_outline(cand_bytes, 0, off);
                self.slots[slot] = StrSlot {
                    view: stored,
                    gid: new_g,
                    hash_hi,
                };
                self.keys.push(stored);
                self.hashes.push(hash);
                self.is_null.push(0);
                self.aggs.push_empty_group();
                if self.keys.len() * 2 >= self.slots.len() {
                    self.grow();
                }
                return new_g;
            }
            if entry.hash_hi == hash_hi && entry.view.head_u64() == cand_head {
                let off = entry.view.offset().unwrap_or(0) as usize;
                let eq = if len <= 16 {
                    let a = &self.str_arena[off..off + len];
                    let s = len - 8;
                    u64::from_le_bytes(a[4..12].try_into().unwrap())
                        == u64::from_le_bytes(cand_bytes[4..12].try_into().unwrap())
                        && u64::from_le_bytes(a[s..len].try_into().unwrap())
                            == u64::from_le_bytes(cand_bytes[s..len].try_into().unwrap())
                } else {
                    self.str_arena[off + 4..off + len] == cand_bytes[4..]
                };
                if eq {
                    return entry.gid;
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get_or_insert_view(&mut self, sv: StringView, bufs: &[BufferBacking<'_>]) -> u32 {
        if sv.is_inline() {
            let (lo, hi) = sv.words_u64();
            self.get_or_insert_inline(sv, hash_inline_words(lo, hi, self.seed))
        } else {
            let b = sv.as_bytes(bufs);
            self.get_or_insert_outline(sv.head_u64(), b, hash_bytes_long(b, self.seed))
        }
    }

    #[inline(always)]
    fn get_or_insert_bytes(&mut self, bytes: &[u8], hash: u64) -> u32 {
        if let Some(inline) = StringView::try_new_inline(bytes) {
            self.get_or_insert_inline(inline, hash)
        } else {
            let p = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.get_or_insert_outline((bytes.len() as u64) | ((p as u64) << 32), bytes, hash)
        }
    }

    pub(super) fn consume_batch(&mut self, batch: &VectorBatch<'_>, group_ids: &mut Vec<u32>) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let col = &batch.columns[self.key_col];
        let sel = batch.sel.as_deref();

        if let ColumnData::Dictionary { keys, values } = &col.data {
            if sel.is_none()
                && col.is_fast_all_valid()
                && values.is_fast_all_valid()
                && let ColumnData::StringView { views, buffers } = &values.data
                && views.len() <= 2048
            {
                let mut code_to_gid = [EMPTY_GROUP_U32; 2048];
                for i in 0..n {
                    let c = keys.get(i);
                    let mut gid = code_to_gid[c];
                    if gid == EMPTY_GROUP_U32 {
                        gid = self.get_or_insert_view(views[c], buffers);
                        code_to_gid[c] = gid;
                    }
                    group_ids.push(gid);
                }
                self.aggs.update_batch(batch, group_ids);
                return;
            }
            consume_dict_col(col, keys, values, sel, n, group_ids, |code| match code {
                Some(c) if !col_row_is_null(values, c) => {
                    if let ColumnData::StringView { views, buffers } = &values.data {
                        self.get_or_insert_view(views[c], buffers)
                    } else {
                        let b = extract_bytes(values, c).unwrap_or(&[]);
                        self.get_or_insert_bytes(b, hash_bytes(b, self.seed))
                    }
                }
                _ => self.get_or_insert_null(),
            });
            self.aggs.update_batch(batch, group_ids);
            return;
        }

        if sel.is_none()
            && col.is_fast_all_valid()
            && let ColumnData::StringView { views, buffers } = &col.data
        {
            for &sv in &views[..n] {
                group_ids.push(self.get_or_insert_view(sv, buffers));
            }
            self.aggs.update_batch(batch, group_ids);
            return;
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let g = if col_row_is_null(col, phys) {
                self.get_or_insert_null()
            } else if let ColumnData::StringView { views, buffers } = &col.data {
                self.get_or_insert_view(views[phys], buffers)
            } else {
                let b = extract_bytes(col, phys).unwrap_or(&[]);
                self.get_or_insert_bytes(b, hash_bytes(b, self.seed))
            };
            group_ids.push(g);
        }
        self.aggs.update_batch(batch, group_ids);
    }

    pub(super) fn merge_partial_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let sel = batch.sel.as_deref();
        let ColumnData::FlatU64(hashes) = &batch.columns[0].data else {
            unreachable!("partial batch column 0 must be FlatU64 hashes");
        };
        let key_col = &batch.columns[1];
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let h = hashes[phys];
            let g = if col_row_is_null(key_col, phys) {
                self.get_or_insert_null()
            } else if let ColumnData::StringView { views, buffers } = &key_col.data {
                let sv = views[phys];
                if sv.is_inline() {
                    self.get_or_insert_inline(sv, h)
                } else {
                    self.get_or_insert_outline(sv.head_u64(), sv.as_bytes(buffers.as_slice()), h)
                }
            } else {
                self.get_or_insert_bytes(extract_bytes(key_col, phys).unwrap_or(&[]), h)
            };
            group_ids.push(g);
        }
        self.aggs
            .merge_partial_columns(&batch.columns[2..], sel, group_ids);
    }

    fn build_key_col(
        key_type: LogicalType,
        keys: Vec<StringView>,
        str_arena: Vec<u8>,
        null_group: Option<u32>,
        is_null: &[u8],
    ) -> ColumnVector<'static> {
        let buffers = if str_arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(str_arena))
        };
        ColumnVector::with_validity(
            key_type,
            ColumnData::StringView {
                views: keys,
                buffers,
            },
            null_group.and_then(|_| null_flags_to_bitmap(is_null)),
        )
    }

    pub(super) fn into_partial_batch(self) -> Option<OwnedBatch> {
        let n = self.keys.len();
        if n == 0 {
            return None;
        }
        let key_col = Self::build_key_col(
            self.key_type,
            self.keys,
            self.str_arena,
            self.null_group,
            &self.is_null,
        );
        Some(build_partial_batch(
            self.hashes,
            vec![key_col],
            self.aggs,
            n,
        ))
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        let n = self.keys.len();
        if n == 0 {
            return Vec::new();
        }
        let key_col = Self::build_key_col(
            self.key_type,
            self.keys,
            self.str_arena,
            self.null_group,
            &self.is_null,
        );
        finalize_agg_batches(vec![key_col], self.aggs, &out_schema[1..], n)
    }
}

fn build_partial_batch(
    hashes: Vec<u64>,
    key_cols: Vec<ColumnVector<'static>>,
    aggs: GroupAggStates,
    n: usize,
) -> OwnedBatch {
    let mut columns = Vec::with_capacity(1 + key_cols.len() + aggs.cols.len() * 2);
    columns.push(ColumnVector::new(
        LogicalType::UInt64,
        ColumnData::FlatU64(hashes),
    ));
    columns.extend(key_cols);
    columns.extend(aggs.into_partial_columns());
    VectorBatch {
        columns,
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

pub(super) enum LocalTable {
    Int64(Int64AggTable),
    String(StringAggTable),
    General(GeneralAggTable),
}

macro_rules! delegate_local {
    ($self:expr, |$t:ident| $body:expr) => {
        match $self {
            Self::Int64($t) => $body,
            Self::String($t) => $body,
            Self::General($t) => $body,
        }
    };
}

impl LocalTable {
    pub(super) fn new(
        spec: &AggregateSpec,
        input_schema: &[LogicalType],
        seed: u64,
    ) -> Result<Self, EngineError> {
        if spec.group_by.len() == 1 {
            let key_col = spec.group_by[0];
            let base = unwrap_dict_type(&input_schema[key_col]);
            if matches!(
                base,
                LogicalType::Int64
                    | LogicalType::Int32
                    | LogicalType::Date32
                    | LogicalType::Timestamp64 { .. }
            ) {
                return Ok(Self::Int64(Int64AggTable::new(
                    key_col,
                    base,
                    &spec.aggs,
                    input_schema,
                    seed,
                )?));
            }
            if matches!(base, LogicalType::Utf8 | LogicalType::Binary) {
                return Ok(Self::String(StringAggTable::new(
                    key_col,
                    base,
                    &spec.aggs,
                    input_schema,
                    seed,
                )?));
            }
        }
        Ok(Self::General(GeneralAggTable::new(
            &spec.group_by,
            input_schema,
            &spec.aggs,
            seed,
        )?))
    }

    #[inline]
    pub(super) fn num_groups(&self) -> usize {
        delegate_local!(self, |t| t.num_groups())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        delegate_local!(self, |t| t.estimated_bytes())
    }

    pub(super) fn consume_batch(&mut self, batch: &VectorBatch<'_>, group_ids: &mut Vec<u32>) {
        delegate_local!(self, |t| t.consume_batch(batch, group_ids))
    }

    pub(super) fn merge_partial_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) {
        delegate_local!(self, |t| t.merge_partial_batch(batch, group_ids))
    }

    pub(super) fn into_partial_batch(self) -> Option<OwnedBatch> {
        delegate_local!(self, |t| t.into_partial_batch())
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        delegate_local!(self, |t| t.into_batches(out_schema))
    }
}
