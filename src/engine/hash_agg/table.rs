//! Specialized single-integer and general 8-byte-salted open-addressed hash tables.

use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{AggOp, AggregateSpec};
use crate::model::columnar::hash::{
    f64_to_sortable_u64, hash_bytes, hash_bytes_long, hash_f64, hash_i64, hash_inline_words,
    hash_string_view, mix64,
};
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, StringView,
    ValidityBitmap, VectorBatch,
};

use super::super::EngineError;
use super::super::sort::col_row_is_null;
use super::super::unwrap_dict_type;
use super::spill::PartialRecord;
use super::staging::{StagedKeyCol, StagedPartition};
use super::state::{
    AggValueState, GroupAggStates, extract_bool, extract_bytes, extract_f64, extract_i32,
    extract_i64, extract_i128,
};
use super::{EMPTY_DIR_U64, EMPTY_GROUP_U32};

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

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(256);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![I64Slot::EMPTY; new_cap];
        for (gid, (&k, &n)) in self.keys.iter().zip(self.is_null.iter()).enumerate() {
            if n != 0 {
                continue;
            }
            let mut slot = (hash_i64(k, self.seed) as usize) & new_mask;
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
        self.get_or_insert_with_hash(key, hash_i64(key, self.seed))
    }

    pub(super) fn consume_staged(&mut self, staged: &StagedPartition, group_ids: &mut Vec<u32>) {
        let n = staged.raw_len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let hashes = &staged.hashes;
        match &staged.keys[0] {
            StagedKeyCol::I64 {
                vals,
                is_null: None,
            } => {
                for i in 0..n {
                    group_ids.push(self.get_or_insert_with_hash(vals[i], hashes[i]));
                }
            }
            StagedKeyCol::I64 {
                vals,
                is_null: Some(nulls),
            } => {
                for i in 0..n {
                    if nulls[i] != 0 {
                        group_ids.push(self.get_or_insert_null());
                    } else {
                        group_ids.push(self.get_or_insert_with_hash(vals[i], hashes[i]));
                    }
                }
            }
            StagedKeyCol::I32 {
                vals,
                is_null: None,
            } => {
                for i in 0..n {
                    group_ids.push(self.get_or_insert_with_hash(i64::from(vals[i]), hashes[i]));
                }
            }
            StagedKeyCol::I32 {
                vals,
                is_null: Some(nulls),
            } => {
                for i in 0..n {
                    if nulls[i] != 0 {
                        group_ids.push(self.get_or_insert_null());
                    } else {
                        group_ids.push(self.get_or_insert_with_hash(i64::from(vals[i]), hashes[i]));
                    }
                }
            }
            _ => unreachable!("Int64AggTable only handles I32/I64 keys"),
        }
        self.aggs.update_staged(&staged.raw_aggs, group_ids);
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

        // Dictionary fast path: probe each dictionary code at most once per batch.
        if let ColumnData::Dictionary { keys, values } = &col.data {
            let mut dict_map = vec![EMPTY_GROUP_U32; values.len()];
            for i in 0..n {
                let phys = sel.map_or(i, |s| s[i] as usize);
                if !col.is_valid(phys) {
                    group_ids.push(self.get_or_insert_null());
                    continue;
                }
                let code = keys[phys] as usize;
                let cached = dict_map[code];
                if cached != EMPTY_GROUP_U32 {
                    group_ids.push(cached);
                } else {
                    let g = if col_row_is_null(values, code) {
                        self.get_or_insert_null()
                    } else {
                        self.get_or_insert(extract_i64(values, code).unwrap_or(0))
                    };
                    dict_map[code] = g;
                    group_ids.push(g);
                }
            }
            self.aggs.update_batch(batch, group_ids);
            return;
        }

        // Tight non-null flat i64 / i32 loop.
        if sel.is_none() && col.validity.is_none() {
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
            if col_row_is_null(col, phys) {
                group_ids.push(self.get_or_insert_null());
            } else {
                let k = extract_i64(col, phys).unwrap_or(0);
                group_ids.push(self.get_or_insert(k));
            }
        }
        self.aggs.update_batch(batch, group_ids);
    }

    pub(super) fn merge_partial(&mut self, key: Option<i64>, states: &[AggValueState]) {
        let gid = match key {
            None => self.get_or_insert_null(),
            Some(k) => self.get_or_insert(k),
        };
        self.aggs.merge_group(gid as usize, states);
    }

    pub(super) fn drain_to_records(&mut self) -> Vec<PartialRecord> {
        let mut out = Vec::with_capacity(self.keys.len());
        for gid in 0..self.keys.len() {
            let (hash, key_scalar) = if self.is_null[gid] != 0 {
                (hash_null_key(self.seed), ScalarValue::Null)
            } else {
                let k = self.keys[gid];
                let scalar = match self.key_type {
                    LogicalType::Int32 | LogicalType::Date32 => ScalarValue::Int32(k as i32),
                    _ => ScalarValue::Int64(k),
                };
                (hash_i64(k, self.seed), scalar)
            };
            out.push(PartialRecord {
                hash,
                keys: vec![key_scalar],
                states: self.aggs.extract_group(gid),
            });
        }
        out
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        let n = self.keys.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out_bufs: Vec<BufferBacking<'static>> = Vec::new();
        let key_bm = if self.null_group.is_some() {
            let mut bm = ValidityBitmap::with_capacity(n);
            for &is_n in &self.is_null {
                bm.push(is_n == 0);
            }
            Some(bm)
        } else {
            None
        };
        let key_col = match self.key_type {
            LogicalType::Int32 | LogicalType::Date32 => ColumnVector {
                logical_type: self.key_type,
                data: ColumnData::FlatI32(self.keys.into_iter().map(|v| v as i32).collect()),
                validity: key_bm,
            },
            other => ColumnVector {
                logical_type: other,
                data: ColumnData::FlatI64(self.keys),
                validity: key_bm,
            },
        };
        let mut columns = Vec::with_capacity(1 + self.aggs.cols.len());
        columns.push(key_col);
        for (agg_col, ty) in self.aggs.cols.into_iter().zip(out_schema[1..].iter()) {
            columns.push(agg_col.into_column(ty.clone(), &mut out_bufs));
        }
        let full = VectorBatch {
            columns,
            buffers: out_bufs,
            sel: None,
            raw_len: n,
            batch_seq: 0,
        };
        super::super::sort::split_dense_owned_batch(full)
    }
}

// ============================================================================
// General / StringView / Multi-key Hash Table (8-byte salted directory + dense arena)
// ============================================================================

enum KeyArenaCol {
    I32(Vec<i32>, Vec<u8>),
    I64(Vec<i64>, Vec<u8>),
    I128(Vec<i128>, Vec<u8>),
    F64(Vec<u64>, Vec<u8>), // stores canonical sortable u64 bits so -0.0 and NaN unify!
    Bool(Vec<u8>, Vec<u8>),
    Bytes(Vec<StringView>, Vec<u8>),
    Null(usize),
}

impl KeyArenaCol {
    pub(super) fn new(ty: &LogicalType) -> Self {
        match unwrap_dict_type(ty) {
            LogicalType::Int32 | LogicalType::Date32 => Self::I32(Vec::new(), Vec::new()),
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
                Self::I64(Vec::new(), Vec::new())
            }
            LogicalType::Decimal { precision, .. } => {
                if precision <= 9 {
                    Self::I32(Vec::new(), Vec::new())
                } else if precision <= 18 {
                    Self::I64(Vec::new(), Vec::new())
                } else {
                    Self::I128(Vec::new(), Vec::new())
                }
            }
            LogicalType::Float64 => Self::F64(Vec::new(), Vec::new()),
            LogicalType::Bool => Self::Bool(Vec::new(), Vec::new()),
            LogicalType::Utf8 | LogicalType::Binary => Self::Bytes(Vec::new(), Vec::new()),
            LogicalType::Null | LogicalType::Dict { .. } => Self::Null(0),
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        match self {
            Self::I32(v, n) => v.capacity() * 4 + n.capacity(),
            Self::I64(v, n) => v.capacity() * 8 + n.capacity(),
            Self::F64(v, n) => v.capacity() * 8 + n.capacity(),
            Self::I128(v, n) => v.capacity() * 16 + n.capacity(),
            Self::Bool(v, n) => v.capacity() + n.capacity(),
            Self::Bytes(v, n) => v.capacity() * 16 + n.capacity(),
            Self::Null(_) => 0,
        }
    }

    #[inline]
    fn eq_batch_row(
        &self,
        gid: usize,
        col: &ColumnVector,
        batch_bufs: &[BufferBacking<'_>],
        row: usize,
        str_arena: &[u8],
    ) -> bool {
        let row_null = col_row_is_null(col, row);
        match self {
            Self::I32(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || v[gid] == extract_i32(col, row).unwrap_or(0)
            }
            Self::I64(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || v[gid] == extract_i64(col, row).unwrap_or(0)
            }
            Self::I128(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || v[gid] == extract_i128(col, row).unwrap_or(0)
            }
            Self::F64(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || v[gid] == f64_to_sortable_u64(extract_f64(col, row).unwrap_or(0.0))
            }
            Self::Bool(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || (v[gid] != 0) == extract_bool(col, row).unwrap_or(false)
            }
            Self::Bytes(views, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                if row_null {
                    return true;
                }
                let stored = views[gid];
                if let ColumnData::StringView(src_views) = &col.data {
                    let cand = src_views[row];
                    if stored.head_u64() != cand.head_u64() {
                        return false;
                    }
                    if stored.is_inline() {
                        return stored.raw_tail() == cand.raw_tail();
                    }
                    let off = stored.offset().unwrap_or(0) as usize;
                    let len = stored.len();
                    return str_arena[off + 4..off + len] == cand.as_bytes(batch_bufs)[4..];
                }
                let cand_b = extract_bytes(col, batch_bufs, row).unwrap_or(&[]);
                if stored.len() != cand_b.len() {
                    return false;
                }
                if let Some(inline) = stored.inline_bytes() {
                    return inline == cand_b;
                }
                if stored.prefix() != cand_b[0..4] {
                    return false;
                }
                let off = stored.offset().unwrap_or(0) as usize;
                str_arena[off + 4..off + stored.len()] == cand_b[4..]
            }
            Self::Null(_) => row_null,
        }
    }

    fn eq_scalar(&self, gid: usize, val: &ScalarValue, str_arena: &[u8]) -> bool {
        let row_null = val.is_null();
        match self {
            Self::I32(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || matches!(*val, ScalarValue::Int32(x) if x == v[gid])
            }
            Self::I64(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || matches!(*val, ScalarValue::Int64(x) if x == v[gid])
            }
            Self::I128(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || matches!(*val, ScalarValue::Int128(x) if x == v[gid])
            }
            Self::F64(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null
                    || matches!(*val, ScalarValue::Float64(x) if f64_to_sortable_u64(x) == v[gid])
            }
            Self::Bool(v, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                row_null || matches!(*val, ScalarValue::Bool(x) if x == (v[gid] != 0))
            }
            Self::Bytes(views, is_n) => {
                if (is_n[gid] != 0) != row_null {
                    return false;
                }
                if row_null {
                    return true;
                }
                let cand_b = match val {
                    ScalarValue::Utf8(s) => s.as_bytes(),
                    ScalarValue::Binary(b) => b.as_slice(),
                    _ => return false,
                };
                let stored = views[gid];
                if stored.len() != cand_b.len() {
                    return false;
                }
                if let Some(inline) = stored.inline_bytes() {
                    return inline == cand_b;
                }
                let off = stored.offset().unwrap_or(0) as usize;
                &str_arena[off..off + stored.len()] == cand_b
            }
            Self::Null(_) => row_null,
        }
    }

    fn push_from_batch(
        &mut self,
        col: &ColumnVector,
        batch_bufs: &[BufferBacking<'_>],
        row: usize,
        str_arena: &mut Vec<u8>,
    ) {
        let is_null = col_row_is_null(col, row);
        match self {
            Self::I32(v, n) => {
                n.push(u8::from(is_null));
                v.push(if is_null {
                    0
                } else {
                    extract_i32(col, row).unwrap_or(0)
                });
            }
            Self::I64(v, n) => {
                n.push(u8::from(is_null));
                v.push(if is_null {
                    0
                } else {
                    extract_i64(col, row).unwrap_or(0)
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
            Self::F64(v, n) => {
                n.push(u8::from(is_null));
                v.push(if is_null {
                    0
                } else {
                    f64_to_sortable_u64(extract_f64(col, row).unwrap_or(0.0))
                });
            }
            Self::Bool(v, n) => {
                n.push(u8::from(is_null));
                v.push(if is_null {
                    0
                } else {
                    u8::from(extract_bool(col, row).unwrap_or(false))
                });
            }
            Self::Bytes(views, n) => {
                n.push(u8::from(is_null));
                if is_null {
                    views.push(StringView::EMPTY);
                } else {
                    let b = extract_bytes(col, batch_bufs, row).unwrap_or(&[]);
                    if let Some(inline) = StringView::try_new_inline(b) {
                        views.push(inline);
                    } else {
                        let off = str_arena.len() as u32;
                        str_arena.extend_from_slice(b);
                        views.push(StringView::new_outline(b, 0, off));
                    }
                }
            }
            Self::Null(cnt) => *cnt += 1,
        }
    }

    fn push_scalar(&mut self, val: &ScalarValue, str_arena: &mut Vec<u8>) {
        let is_null = val.is_null();
        match self {
            Self::I32(v, n) => {
                n.push(u8::from(is_null));
                v.push(match *val {
                    ScalarValue::Int32(x) => x,
                    _ => 0,
                });
            }
            Self::I64(v, n) => {
                n.push(u8::from(is_null));
                v.push(match *val {
                    ScalarValue::Int64(x) => x,
                    ScalarValue::Int32(x) => i64::from(x),
                    _ => 0,
                });
            }
            Self::I128(v, n) => {
                n.push(u8::from(is_null));
                v.push(match *val {
                    ScalarValue::Int128(x) => x,
                    _ => 0,
                });
            }
            Self::F64(v, n) => {
                n.push(u8::from(is_null));
                v.push(match *val {
                    ScalarValue::Float64(x) => f64_to_sortable_u64(x),
                    _ => 0,
                });
            }
            Self::Bool(v, n) => {
                n.push(u8::from(is_null));
                v.push(match *val {
                    ScalarValue::Bool(x) => u8::from(x),
                    _ => 0,
                });
            }
            Self::Bytes(views, n) => {
                n.push(u8::from(is_null));
                let b = match val {
                    ScalarValue::Utf8(s) => s.as_bytes(),
                    ScalarValue::Binary(b) => b.as_slice(),
                    _ => &[],
                };
                if is_null {
                    views.push(StringView::EMPTY);
                } else if let Some(inline) = StringView::try_new_inline(b) {
                    views.push(inline);
                } else {
                    let off = str_arena.len() as u32;
                    str_arena.extend_from_slice(b);
                    views.push(StringView::new_outline(b, 0, off));
                }
            }
            Self::Null(cnt) => *cnt += 1,
        }
    }

    fn extract_scalar(&self, gid: usize, ty: &LogicalType, str_arena: &[u8]) -> ScalarValue {
        match self {
            Self::I32(v, n) => {
                if n[gid] != 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int32(v[gid])
                }
            }
            Self::I64(v, n) => {
                if n[gid] != 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int64(v[gid])
                }
            }
            Self::I128(v, n) => {
                if n[gid] != 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int128(v[gid])
                }
            }
            Self::F64(v, n) => {
                if n[gid] != 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(crate::model::columnar::hash::sortable_u64_to_f64(v[gid]))
                }
            }
            Self::Bool(v, n) => {
                if n[gid] != 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Bool(v[gid] != 0)
                }
            }
            Self::Bytes(views, n) => {
                if n[gid] != 0 {
                    ScalarValue::Null
                } else {
                    let sv = views[gid];
                    let b = if let Some(inline) = sv.inline_bytes() {
                        inline
                    } else {
                        let off = sv.offset().unwrap_or(0) as usize;
                        &str_arena[off..off + sv.len()]
                    };
                    if matches!(ty, LogicalType::Binary) {
                        ScalarValue::Binary(b.to_vec())
                    } else {
                        ScalarValue::Utf8(alloc::string::String::from_utf8_lossy(b).into_owned())
                    }
                }
            }
            Self::Null(_) => ScalarValue::Null,
        }
    }

    fn into_column(self, ty: LogicalType) -> ColumnVector {
        match self {
            Self::I32(v, n) => ColumnVector {
                logical_type: ty,
                data: ColumnData::FlatI32(v),
                validity: null_flags_to_bitmap(&n),
            },
            Self::I64(v, n) => ColumnVector {
                logical_type: ty,
                data: ColumnData::FlatI64(v),
                validity: null_flags_to_bitmap(&n),
            },
            Self::I128(v, n) => ColumnVector {
                logical_type: ty,
                data: ColumnData::FlatI128(v),
                validity: null_flags_to_bitmap(&n),
            },
            Self::F64(v, n) => ColumnVector {
                logical_type: ty,
                data: ColumnData::FlatF64(
                    v.into_iter()
                        .map(crate::model::columnar::hash::sortable_u64_to_f64)
                        .collect(),
                ),
                validity: null_flags_to_bitmap(&n),
            },
            Self::Bool(v, n) => ColumnVector {
                logical_type: ty,
                data: ColumnData::FlatBool(v),
                validity: null_flags_to_bitmap(&n),
            },
            Self::Bytes(v, n) => ColumnVector {
                logical_type: ty,
                data: ColumnData::StringView(v),
                validity: null_flags_to_bitmap(&n),
            },
            Self::Null(len) => ColumnVector {
                logical_type: LogicalType::Null,
                data: ColumnData::Constant {
                    value: ScalarValue::Null,
                    len,
                },
                validity: None,
            },
        }
    }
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
const fn hash_null_key(seed: u64) -> u64 {
    mix64(seed ^ 0x243f_6a88_85a3_08d3)
}

#[inline]
const fn make_dir_entry(hash: u64, gid: u32) -> u64 {
    let salt = (hash >> 48) & 0x7fff;
    (salt << 48) | (gid as u64)
}

#[inline]
const fn dir_entry_salt(entry: u64) -> u64 {
    entry >> 48
}

#[inline]
const fn dir_entry_gid(entry: u64) -> u32 {
    entry as u32
}

#[inline]
pub(super) fn hash_batch_keys(
    batch: &VectorBatch<'_>,
    row: usize,
    key_cols: &[usize],
    seed: u64,
) -> u64 {
    if key_cols.len() == 1 {
        return hash_single_col(batch, key_cols[0], row, seed);
    }
    let mut h = seed;
    for &c in key_cols {
        let vh = hash_single_col(batch, c, row, seed);
        h = mix64(h ^ vh.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
    h
}

#[inline]
fn hash_single_col(batch: &VectorBatch<'_>, c: usize, row: usize, seed: u64) -> u64 {
    let col = &batch.columns[c];
    if col_row_is_null(col, row) {
        return hash_null_key(seed);
    }
    match &col.data {
        ColumnData::FlatI32(v) => hash_i64(i64::from(v[row]), seed),
        ColumnData::FlatI64(v) => hash_i64(v[row], seed),
        ColumnData::FlatI128(v) => {
            let lo = hash_i64(v[row] as i64, seed);
            let hi = hash_i64((v[row] >> 64) as i64, seed ^ 0x517c_c1b7_2722_0a95);
            mix64(lo ^ hi.rotate_left(17))
        }
        ColumnData::FlatF64(v) => hash_f64(v[row], seed),
        ColumnData::FlatBool(v) => hash_i64(i64::from(v[row] != 0), seed),
        ColumnData::StringView(v) => hash_string_view(v[row], &batch.buffers, seed),
        ColumnData::Dictionary { keys, values } => {
            hash_col_val(values, &batch.buffers, keys[row] as usize, seed)
        }
        ColumnData::Constant { value, .. } => hash_scalar(value, seed),
    }
}

#[inline]
fn hash_col_val(col: &ColumnVector, bufs: &[BufferBacking<'_>], row: usize, seed: u64) -> u64 {
    if col_row_is_null(col, row) {
        return hash_null_key(seed);
    }
    match &col.data {
        ColumnData::FlatI32(v) => hash_i64(i64::from(v[row]), seed),
        ColumnData::FlatI64(v) => hash_i64(v[row], seed),
        ColumnData::FlatI128(v) => {
            let lo = hash_i64(v[row] as i64, seed);
            let hi = hash_i64((v[row] >> 64) as i64, seed ^ 0x517c_c1b7_2722_0a95);
            mix64(lo ^ hi.rotate_left(17))
        }
        ColumnData::FlatF64(v) => hash_f64(v[row], seed),
        ColumnData::FlatBool(v) => hash_i64(i64::from(v[row] != 0), seed),
        ColumnData::StringView(v) => hash_string_view(v[row], bufs, seed),
        ColumnData::Dictionary { keys, values } => {
            hash_col_val(values, bufs, keys[row] as usize, seed)
        }
        ColumnData::Constant { value, .. } => hash_scalar(value, seed),
    }
}

#[inline]
fn hash_scalar(val: &ScalarValue, seed: u64) -> u64 {
    match val {
        ScalarValue::Null => hash_null_key(seed),
        ScalarValue::Bool(b) => hash_i64(i64::from(*b), seed),
        ScalarValue::Int32(v) => hash_i64(i64::from(*v), seed),
        ScalarValue::Int64(v) => hash_i64(*v, seed),
        ScalarValue::Int128(v) => {
            let lo = hash_i64(*v as i64, seed);
            let hi = hash_i64((*v >> 64) as i64, seed ^ 0x517c_c1b7_2722_0a95);
            mix64(lo ^ hi.rotate_left(17))
        }
        ScalarValue::Float64(v) => hash_f64(*v, seed),
        ScalarValue::Utf8(s) => hash_bytes(s.as_bytes(), seed),
        ScalarValue::Binary(b) => hash_bytes(b.as_slice(), seed),
    }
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

    #[inline]
    fn get_or_insert_batch_row(&mut self, batch: &VectorBatch<'_>, row: usize, hash: u64) -> u32 {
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
                for (k_i, &c_idx) in self.key_cols_idx.iter().enumerate() {
                    self.key_arena[k_i].push_from_batch(
                        &batch.columns[c_idx],
                        &batch.buffers,
                        row,
                        &mut self.str_arena,
                    );
                }
                self.aggs.push_empty_group();
                return gid;
            }
            if dir_entry_salt(entry) == salt {
                let gid = dir_entry_gid(entry) as usize;
                if self.hashes[gid] == hash {
                    let mut all_eq = true;
                    for (k_i, &c_idx) in self.key_cols_idx.iter().enumerate() {
                        if !self.key_arena[k_i].eq_batch_row(
                            gid,
                            &batch.columns[c_idx],
                            &batch.buffers,
                            row,
                            &self.str_arena,
                        ) {
                            all_eq = false;
                            break;
                        }
                    }
                    if all_eq {
                        return gid as u32;
                    }
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn get_or_insert_col_entry(
        &mut self,
        col: &ColumnVector,
        bufs: &[BufferBacking<'_>],
        row: usize,
        hash: u64,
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
                self.key_arena[0].push_from_batch(col, bufs, row, &mut self.str_arena);
                self.aggs.push_empty_group();
                return gid;
            }
            if dir_entry_salt(entry) == salt {
                let gid = dir_entry_gid(entry) as usize;
                if self.hashes[gid] == hash
                    && self.key_arena[0].eq_batch_row(gid, col, bufs, row, &self.str_arena)
                {
                    return gid as u32;
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn get_or_insert_scalars(&mut self, keys: &[ScalarValue], hash: u64) -> u32 {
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
                for (k_i, val) in keys.iter().enumerate() {
                    self.key_arena[k_i].push_scalar(val, &mut self.str_arena);
                }
                self.aggs.push_empty_group();
                return gid;
            }
            if dir_entry_salt(entry) == salt {
                let gid = dir_entry_gid(entry) as usize;
                if self.hashes[gid] == hash
                    && self
                        .key_arena
                        .iter()
                        .zip(keys.iter())
                        .all(|(ka, kv)| ka.eq_scalar(gid, kv, &self.str_arena))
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

        // Single-key Dictionary fast path: resolve each dictionary code at most once per batch.
        if self.key_cols_idx.len() == 1 {
            let col = &batch.columns[self.key_cols_idx[0]];
            if let ColumnData::Dictionary { keys, values } = &col.data {
                let mut dict_map = vec![EMPTY_GROUP_U32; values.len()];
                let mut null_gid: Option<u32> = None;
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    if !col.is_valid(phys) {
                        let g = *null_gid.get_or_insert_with(|| {
                            self.get_or_insert_scalars(
                                &[ScalarValue::Null],
                                hash_null_key(self.seed),
                            )
                        });
                        group_ids.push(g);
                        continue;
                    }
                    let code = keys[phys] as usize;
                    let cached = dict_map[code];
                    if cached != EMPTY_GROUP_U32 {
                        group_ids.push(cached);
                    } else {
                        let h = hash_col_val(values, &batch.buffers, code, self.seed);
                        let g = self.get_or_insert_col_entry(values, &batch.buffers, code, h);
                        dict_map[code] = g;
                        group_ids.push(g);
                    }
                }
                self.aggs.update_batch(batch, group_ids);
                return;
            }
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let h = hash_batch_keys(batch, phys, &self.key_cols_idx, self.seed);
            let g = self.get_or_insert_batch_row(batch, phys, h);
            group_ids.push(g);
        }
        self.aggs.update_batch(batch, group_ids);
    }

    pub(super) fn merge_partial(
        &mut self,
        hash: u64,
        keys: &[ScalarValue],
        states: &[AggValueState],
    ) {
        let gid = self.get_or_insert_scalars(keys, hash);
        self.aggs.merge_group(gid as usize, states);
    }

    pub(super) fn consume_staged(&mut self, staged: &StagedPartition, group_ids: &mut Vec<u32>) {
        let n = staged.raw_len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let mut key_scalars = Vec::with_capacity(self.key_types.len());
        for row in 0..n {
            key_scalars.clear();
            for (kc, ty) in staged.keys.iter().zip(self.key_types.iter()) {
                key_scalars.push(kc.extract_scalar(row, ty, &staged.str_arena));
            }
            let gid = self.get_or_insert_scalars(&key_scalars, staged.hashes[row]);
            group_ids.push(gid);
        }
        self.aggs.update_staged(&staged.raw_aggs, group_ids);
    }

    pub(super) fn drain_to_records(&self) -> Vec<PartialRecord> {
        let mut out = Vec::with_capacity(self.hashes.len());
        for gid in 0..self.hashes.len() {
            let keys = self
                .key_arena
                .iter()
                .zip(self.key_types.iter())
                .map(|(ka, ty)| ka.extract_scalar(gid, ty, &self.str_arena))
                .collect();
            out.push(PartialRecord {
                hash: self.hashes[gid],
                keys,
                states: self.aggs.extract_group(gid),
            });
        }
        out
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        let n = self.hashes.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out_bufs: Vec<BufferBacking<'static>> = Vec::new();
        if !self.str_arena.is_empty() {
            out_bufs.push(BufferBacking::from_vec(self.str_arena));
        }
        let n_keys = self.key_arena.len();
        let mut columns = Vec::with_capacity(n_keys + self.aggs.cols.len());
        for (ka, ty) in self.key_arena.into_iter().zip(self.key_types) {
            columns.push(ka.into_column(ty));
        }
        for (agg_col, ty) in self.aggs.cols.into_iter().zip(out_schema[n_keys..].iter()) {
            columns.push(agg_col.into_column(ty.clone(), &mut out_bufs));
        }
        let full = VectorBatch {
            columns,
            buffers: out_bufs,
            sel: None,
            raw_len: n,
            batch_seq: 0,
        };
        super::super::sort::split_dense_owned_batch(full)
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
            .zip(self.hashes.iter())
            .zip(self.is_null.iter())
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
            let (s_lo, s_hi) = entry.view.words_u64();
            if s_lo == cand_lo && s_hi == cand_hi {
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
                    // Bytes 0..4 already matched via `head_u64`; compare 4..12 and (len-8)..len
                    // as two 64-bit words (covering all remaining bytes with zero memcmp call).
                    let a = &self.str_arena[off..off + len];
                    let a0 = u64::from_le_bytes([a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]]);
                    let b0 = u64::from_le_bytes([
                        cand_bytes[4],
                        cand_bytes[5],
                        cand_bytes[6],
                        cand_bytes[7],
                        cand_bytes[8],
                        cand_bytes[9],
                        cand_bytes[10],
                        cand_bytes[11],
                    ]);
                    let s = len - 8;
                    let a1 = u64::from_le_bytes([
                        a[s],
                        a[s + 1],
                        a[s + 2],
                        a[s + 3],
                        a[s + 4],
                        a[s + 5],
                        a[s + 6],
                        a[s + 7],
                    ]);
                    let b1 = u64::from_le_bytes([
                        cand_bytes[s],
                        cand_bytes[s + 1],
                        cand_bytes[s + 2],
                        cand_bytes[s + 3],
                        cand_bytes[s + 4],
                        cand_bytes[s + 5],
                        cand_bytes[s + 6],
                        cand_bytes[s + 7],
                    ]);
                    a0 == b0 && a1 == b1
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
    fn get_or_insert_bytes(&mut self, bytes: &[u8], hash: u64) -> u32 {
        if let Some(inline) = StringView::try_new_inline(bytes) {
            self.get_or_insert_inline(inline, hash)
        } else {
            let p = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let head = (bytes.len() as u64) | ((p as u64) << 32);
            self.get_or_insert_outline(head, bytes, hash)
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

        // Dictionary fast path: resolve each dictionary code at most once per batch.
        if let ColumnData::Dictionary { keys, values } = &col.data {
            if sel.is_none()
                && col.validity.is_none()
                && values.validity.is_none()
                && let ColumnData::StringView(views) = &values.data
            {
                let dlen = views.len();
                let seed = self.seed;
                let bufs = &batch.buffers;
                if dlen <= 2048 {
                    let mut code_to_gid = [EMPTY_GROUP_U32; 2048];
                    for &code in &keys[..n] {
                        let c = code as usize;
                        let mut gid = code_to_gid[c];
                        if gid == EMPTY_GROUP_U32 {
                            let sv = views[c];
                            gid = if sv.is_inline() {
                                let (lo, hi) = sv.words_u64();
                                self.get_or_insert_inline(sv, hash_inline_words(lo, hi, seed))
                            } else {
                                let b = sv.as_bytes(bufs);
                                self.get_or_insert_outline(
                                    sv.head_u64(),
                                    b,
                                    hash_bytes_long(b, seed),
                                )
                            };
                            code_to_gid[c] = gid;
                        }
                        group_ids.push(gid);
                    }
                    self.aggs.update_batch(batch, group_ids);
                    return;
                }
            }
            let mut dict_map = vec![EMPTY_GROUP_U32; values.len()];
            for i in 0..n {
                let phys = sel.map_or(i, |s| s[i] as usize);
                if !col.is_valid(phys) {
                    group_ids.push(self.get_or_insert_null());
                    continue;
                }
                let code = keys[phys] as usize;
                let cached = dict_map[code];
                if cached != EMPTY_GROUP_U32 {
                    group_ids.push(cached);
                } else {
                    let g = if col_row_is_null(values, code) {
                        self.get_or_insert_null()
                    } else if let ColumnData::StringView(views) = &values.data {
                        let sv = views[code];
                        let h = hash_string_view(sv, &batch.buffers, self.seed);
                        if sv.is_inline() {
                            self.get_or_insert_inline(sv, h)
                        } else {
                            self.get_or_insert_outline(
                                sv.head_u64(),
                                sv.as_bytes(&batch.buffers),
                                h,
                            )
                        }
                    } else {
                        let b = extract_bytes(values, &batch.buffers, code).unwrap_or(&[]);
                        self.get_or_insert_bytes(b, hash_bytes(b, self.seed))
                    };
                    dict_map[code] = g;
                    group_ids.push(g);
                }
            }
            self.aggs.update_batch(batch, group_ids);
            return;
        }

        // Tight non-null flat StringView loop.
        if sel.is_none()
            && col.validity.is_none()
            && let ColumnData::StringView(views) = &col.data
        {
            let seed = self.seed;
            let bufs = &batch.buffers;
            for &sv in &views[..n] {
                if sv.is_inline() {
                    let (lo, hi) = sv.words_u64();
                    let h = hash_inline_words(lo, hi, seed);
                    group_ids.push(self.get_or_insert_inline(sv, h));
                } else {
                    let b = sv.as_bytes(bufs);
                    let h = hash_bytes_long(b, seed);
                    group_ids.push(self.get_or_insert_outline(sv.head_u64(), b, h));
                }
            }
            self.aggs.update_batch(batch, group_ids);
            return;
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            if col_row_is_null(col, phys) {
                group_ids.push(self.get_or_insert_null());
            } else if let ColumnData::StringView(views) = &col.data {
                let sv = views[phys];
                if sv.is_inline() {
                    let (lo, hi) = sv.words_u64();
                    let h = hash_inline_words(lo, hi, self.seed);
                    group_ids.push(self.get_or_insert_inline(sv, h));
                } else {
                    let b = sv.as_bytes(&batch.buffers);
                    let h = hash_bytes(b, self.seed);
                    group_ids.push(self.get_or_insert_outline(sv.head_u64(), b, h));
                }
            } else {
                let b = extract_bytes(col, &batch.buffers, phys).unwrap_or(&[]);
                group_ids.push(self.get_or_insert_bytes(b, hash_bytes(b, self.seed)));
            }
        }
        self.aggs.update_batch(batch, group_ids);
    }

    pub(super) fn consume_staged(&mut self, staged: &StagedPartition, group_ids: &mut Vec<u32>) {
        let n = staged.raw_len();
        if n == 0 {
            return;
        }
        group_ids.clear();
        group_ids.reserve(n);
        let hashes = &staged.hashes;
        let arena = &staged.str_arena;
        match &staged.keys[0] {
            StagedKeyCol::Bytes {
                views,
                is_null: None,
            } => {
                for i in 0..n {
                    let sv = views[i];
                    let h = hashes[i];
                    if sv.is_inline() {
                        group_ids.push(self.get_or_insert_inline(sv, h));
                    } else {
                        let off = sv.offset().unwrap_or(0) as usize;
                        let b = &arena[off..off + sv.len()];
                        group_ids.push(self.get_or_insert_outline(sv.head_u64(), b, h));
                    }
                }
            }
            StagedKeyCol::Bytes {
                views,
                is_null: Some(nulls),
            } => {
                for i in 0..n {
                    if nulls[i] != 0 {
                        group_ids.push(self.get_or_insert_null());
                        continue;
                    }
                    let sv = views[i];
                    let h = hashes[i];
                    if sv.is_inline() {
                        group_ids.push(self.get_or_insert_inline(sv, h));
                    } else {
                        let off = sv.offset().unwrap_or(0) as usize;
                        let b = &arena[off..off + sv.len()];
                        group_ids.push(self.get_or_insert_outline(sv.head_u64(), b, h));
                    }
                }
            }
            _ => unreachable!("StringAggTable only handles Bytes keys"),
        }
        self.aggs.update_staged(&staged.raw_aggs, group_ids);
    }

    pub(super) fn merge_partial(&mut self, hash: u64, key: &ScalarValue, states: &[AggValueState]) {
        let gid = match key {
            ScalarValue::Null => self.get_or_insert_null(),
            ScalarValue::Utf8(s) => self.get_or_insert_bytes(s.as_bytes(), hash),
            ScalarValue::Binary(b) => self.get_or_insert_bytes(b.as_slice(), hash),
            _ => self.get_or_insert_null(),
        };
        self.aggs.merge_group(gid as usize, states);
    }

    pub(super) fn drain_to_records(&self) -> Vec<PartialRecord> {
        let mut out = Vec::with_capacity(self.keys.len());
        for gid in 0..self.keys.len() {
            let key_scalar = if self.is_null[gid] != 0 {
                ScalarValue::Null
            } else {
                let sv = self.keys[gid];
                let b = if let Some(inline) = sv.inline_bytes() {
                    inline
                } else {
                    let off = sv.offset().unwrap_or(0) as usize;
                    &self.str_arena[off..off + sv.len()]
                };
                if matches!(self.key_type, LogicalType::Binary) {
                    ScalarValue::Binary(b.to_vec())
                } else {
                    ScalarValue::Utf8(alloc::string::String::from_utf8_lossy(b).into_owned())
                }
            };
            out.push(PartialRecord {
                hash: self.hashes[gid],
                keys: vec![key_scalar],
                states: self.aggs.extract_group(gid),
            });
        }
        out
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        let n = self.keys.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out_bufs: Vec<BufferBacking<'static>> = Vec::new();
        if !self.str_arena.is_empty() {
            out_bufs.push(BufferBacking::from_vec(self.str_arena));
        }
        let key_bm = if self.null_group.is_some() {
            let mut bm = ValidityBitmap::with_capacity(n);
            for &is_n in &self.is_null {
                bm.push(is_n == 0);
            }
            Some(bm)
        } else {
            None
        };
        let key_col = ColumnVector {
            logical_type: self.key_type,
            data: ColumnData::StringView(self.keys),
            validity: key_bm,
        };
        let mut columns = Vec::with_capacity(1 + self.aggs.cols.len());
        columns.push(key_col);
        for (agg_col, ty) in self.aggs.cols.into_iter().zip(out_schema[1..].iter()) {
            columns.push(agg_col.into_column(ty.clone(), &mut out_bufs));
        }
        let full = VectorBatch {
            columns,
            buffers: out_bufs,
            sel: None,
            raw_len: n,
            batch_seq: 0,
        };
        super::super::sort::split_dense_owned_batch(full)
    }
}

pub(super) enum LocalTable {
    Int64(Int64AggTable),
    String(StringAggTable),
    General(GeneralAggTable),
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
        match self {
            Self::Int64(t) => t.num_groups(),
            Self::String(t) => t.num_groups(),
            Self::General(t) => t.num_groups(),
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        match self {
            Self::Int64(t) => t.estimated_bytes(),
            Self::String(t) => t.estimated_bytes(),
            Self::General(t) => t.estimated_bytes(),
        }
    }

    pub(super) fn consume_batch(&mut self, batch: &VectorBatch<'_>, group_ids: &mut Vec<u32>) {
        match self {
            Self::Int64(t) => t.consume_batch(batch, group_ids),
            Self::String(t) => t.consume_batch(batch, group_ids),
            Self::General(t) => t.consume_batch(batch, group_ids),
        }
    }

    pub(super) fn consume_staged(&mut self, staged: &StagedPartition, group_ids: &mut Vec<u32>) {
        match self {
            Self::Int64(t) => t.consume_staged(staged, group_ids),
            Self::String(t) => t.consume_staged(staged, group_ids),
            Self::General(t) => t.consume_staged(staged, group_ids),
        }
    }

    pub(super) fn merge_partial(&mut self, rec: &PartialRecord) {
        match self {
            Self::Int64(t) => {
                let key = match rec.keys.first() {
                    Some(ScalarValue::Int64(v)) => Some(*v),
                    Some(ScalarValue::Int32(v)) => Some(i64::from(*v)),
                    _ => None,
                };
                t.merge_partial(key, &rec.states);
            }
            Self::String(t) => {
                let key = rec.keys.first().unwrap_or(&ScalarValue::Null);
                t.merge_partial(rec.hash, key, &rec.states);
            }
            Self::General(t) => t.merge_partial(rec.hash, &rec.keys, &rec.states),
        }
    }

    pub(super) fn drain_to_records(&mut self) -> Vec<PartialRecord> {
        match self {
            Self::Int64(t) => t.drain_to_records(),
            Self::String(t) => t.drain_to_records(),
            Self::General(t) => t.drain_to_records(),
        }
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        match self {
            Self::Int64(t) => t.into_batches(out_schema),
            Self::String(t) => t.into_batches(out_schema),
            Self::General(t) => t.into_batches(out_schema),
        }
    }
}
