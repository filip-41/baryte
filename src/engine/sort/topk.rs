//! Compact columnar row store, lightweight index-heap [`TopKCollector`] (`ORDER BY ... LIMIT k`),
//! and streaming [`PartitionedTopK`] (`ROW_NUMBER() OVER (PARTITION BY p ORDER BY o) <= k` /
//! `DISTINCT ON`).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{
    DEFAULT_HASH_SEED, f64_to_minmax_u64, f64_to_sortable_u64, hash_bytes, hash_inline_words, mix64,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    OwnedBatch, ScalarValue, StringView, ValidityBitmap, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::MemoryReservation;
use super::super::row_store::{append_arena_view, flush_arena_chunk};
use super::super::{check_col, unwrap_dict_type};
use super::gather::scalars_rows_to_owned_batch_with_budget;
use super::{
    check_sort_keys, cmp_col_row_vs_scalar, cmp_nulls, cmp_scalars, col_row_is_null, f64_sort_key,
};

const STATE_VALID: u8 = 0;
const STATE_NULL: u8 = 1;
const STATE_ABSENT: u8 = 2;

#[inline(always)]
fn prefix4_be(b: &[u8]) -> u32 {
    let mut a = [0u8; 4];
    let n = b.len().min(4);
    a[..n].copy_from_slice(&b[..n]);
    u32::from_be_bytes(a)
}

#[inline]
fn scalar_extra_bytes(val: &ScalarValue) -> usize {
    match val {
        ScalarValue::Utf8(s) => s.len(),
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => b.len(),
        ScalarValue::List(xs) => xs
            .iter()
            .map(|v| core::mem::size_of::<ScalarValue>().saturating_add(scalar_extra_bytes(v)))
            .fold(0usize, usize::saturating_add),
        ScalarValue::Struct(fs) => fs
            .iter()
            .map(|(k, v)| {
                k.len()
                    .saturating_add(core::mem::size_of::<ScalarValue>())
                    .saturating_add(scalar_extra_bytes(v))
            })
            .fold(0usize, usize::saturating_add),
        _ => 0,
    }
}

#[derive(Debug)]
enum SlotKind {
    I64(Vec<i64>),
    U64(Vec<u64>),
    I32(Vec<i32>),
    I128(Vec<i128>),
    F64(Vec<f64>),
    Bool(Vec<u8>),
    Bytes {
        views: Vec<StringView>,
        arena: Vec<u8>,
        live_bytes: usize,
    },
    Other {
        vals: Vec<ScalarValue>,
        extra_bytes: usize,
    },
}

#[derive(Debug)]
struct SlotCol {
    kind: SlotKind,
    /// Lazily allocated only when a null or absent value is stored (`0=valid, 1=null, 2=absent`).
    states: Option<Vec<u8>>,
}

impl SlotCol {
    fn new(ty: &LogicalType, cap: usize) -> Self {
        let kind = match ty.unwrap_dict() {
            LogicalType::Int64
            | LogicalType::Timestamp64 { .. }
            | LogicalType::Decimal {
                precision: 10..=18, ..
            } => SlotKind::I64(Vec::with_capacity(cap)),
            LogicalType::UInt64 => SlotKind::U64(Vec::with_capacity(cap)),
            LogicalType::Int32
            | LogicalType::Date32
            | LogicalType::Decimal {
                precision: 0..=9, ..
            } => SlotKind::I32(Vec::with_capacity(cap)),
            LogicalType::Decimal { .. } => SlotKind::I128(Vec::with_capacity(cap)),
            LogicalType::Float64 => SlotKind::F64(Vec::with_capacity(cap)),
            LogicalType::Bool => SlotKind::Bool(Vec::with_capacity(cap)),
            LogicalType::Utf8 | LogicalType::Binary => SlotKind::Bytes {
                views: Vec::with_capacity(cap),
                arena: Vec::new(),
                live_bytes: 0,
            },
            _ => SlotKind::Other {
                vals: Vec::with_capacity(cap),
                extra_bytes: 0,
            },
        };
        Self { kind, states: None }
    }

    #[inline]
    fn len(&self) -> usize {
        match &self.kind {
            SlotKind::I64(v) => v.len(),
            SlotKind::U64(v) => v.len(),
            SlotKind::I32(v) => v.len(),
            SlotKind::I128(v) => v.len(),
            SlotKind::F64(v) => v.len(),
            SlotKind::Bool(v) => v.len(),
            SlotKind::Bytes { views, .. } => views.len(),
            SlotKind::Other { vals, .. } => vals.len(),
        }
    }

    #[inline(always)]
    fn state_at(&self, slot: usize) -> u8 {
        self.states.as_ref().map_or(STATE_VALID, |s| s[slot])
    }

    #[inline(always)]
    fn is_null_or_absent(&self, slot: usize) -> bool {
        self.state_at(slot) != STATE_VALID
    }

    #[inline]
    fn set_state(&mut self, slot: usize, state: u8, total_len: usize) {
        if state == STATE_VALID {
            if let Some(st) = self.states.as_mut() {
                if st.len() < total_len {
                    st.resize(total_len, STATE_VALID);
                }
                st[slot] = STATE_VALID;
            }
        } else {
            let st = self
                .states
                .get_or_insert_with(|| vec![STATE_VALID; total_len]);
            if st.len() < total_len {
                st.resize(total_len, STATE_VALID);
            }
            st[slot] = state;
        }
    }

    #[inline]
    fn estimated_bytes(&self) -> usize {
        let base = match &self.kind {
            SlotKind::I64(v) => v.len().saturating_mul(8),
            SlotKind::U64(v) => v.len().saturating_mul(8),
            SlotKind::I32(v) => v.len().saturating_mul(4),
            SlotKind::I128(v) => v.len().saturating_mul(16),
            SlotKind::F64(v) => v.len().saturating_mul(8),
            SlotKind::Bool(v) => v.len(),
            SlotKind::Bytes { views, arena, .. } => views
                .len()
                .saturating_mul(core::mem::size_of::<StringView>())
                .saturating_add(arena.len()),
            SlotKind::Other { vals, extra_bytes } => vals
                .len()
                .saturating_mul(core::mem::size_of::<ScalarValue>())
                .saturating_add(*extra_bytes),
        };
        base.saturating_add(self.states.as_ref().map_or(0, Vec::len))
    }

    #[inline(always)]
    fn bytes_at(&self, slot: usize) -> &[u8] {
        match &self.kind {
            SlotKind::Bytes { views, arena, .. } => {
                let sv = views[slot];
                if let Some(inl) = sv.inline_bytes() {
                    // `inline_bytes` borrows from local `sv`; read from `views[slot]` instead.
                    let _ = inl;
                    views[slot].inline_bytes().unwrap()
                } else {
                    let off = sv.offset().unwrap_or(0) as usize;
                    &arena[off..off + sv.len()]
                }
            }
            _ => &[],
        }
    }

    fn store_bytes_into(
        views: &mut Vec<StringView>,
        arena: &mut Vec<u8>,
        live_bytes: &mut usize,
        slot: Option<usize>,
        bytes: &[u8],
    ) {
        if let Some(idx) = slot {
            let old = views[idx];
            if !old.is_inline() {
                *live_bytes = live_bytes.saturating_sub(old.len());
            }
        }
        let sv = if let Some(inl) = StringView::try_new_inline(bytes) {
            inl
        } else {
            let off = arena.len() as u32;
            arena.extend_from_slice(bytes);
            *live_bytes = live_bytes.saturating_add(bytes.len());
            StringView::new_outline(bytes, 0, off)
        };
        if let Some(idx) = slot {
            views[idx] = sv;
            if arena.len() > live_bytes.saturating_mul(2).saturating_add(4096) {
                Self::compact_bytes_arena(views, arena, live_bytes);
            }
        } else {
            views.push(sv);
        }
    }

    #[cold]
    #[inline(never)]
    fn compact_bytes_arena(views: &mut [StringView], arena: &mut Vec<u8>, live_bytes: &mut usize) {
        let mut new_arena = Vec::with_capacity(*live_bytes);
        let mut live = 0usize;
        for sv in views.iter_mut() {
            if !sv.is_inline() && !sv.is_empty() {
                let off = sv.offset().unwrap_or(0) as usize;
                let len = sv.len();
                let new_off = new_arena.len() as u32;
                new_arena.extend_from_slice(&arena[off..off + len]);
                *sv = sv.with_loc(0, new_off);
                live = live.saturating_add(len);
            }
        }
        *arena = new_arena;
        *live_bytes = live;
    }

    fn write_from_col(&mut self, slot: Option<usize>, col: &ColumnVector<'_>, phys: usize) {
        let state = if col_row_is_null(col, phys) {
            if col.is_absent(phys) {
                STATE_ABSENT
            } else {
                STATE_NULL
            }
        } else {
            STATE_VALID
        };

        let write_idx = slot.unwrap_or_else(|| self.len());
        match &mut self.kind {
            SlotKind::I64(dst) => {
                let val = if state == STATE_VALID {
                    read_col_i64(col, phys)
                } else {
                    0
                };
                if let Some(i) = slot {
                    dst[i] = val;
                } else {
                    dst.push(val);
                }
            }
            SlotKind::U64(dst) => {
                let val = if state == STATE_VALID {
                    read_col_u64(col, phys)
                } else {
                    0
                };
                if let Some(i) = slot {
                    dst[i] = val;
                } else {
                    dst.push(val);
                }
            }
            SlotKind::I32(dst) => {
                let val = if state == STATE_VALID {
                    read_col_i32(col, phys)
                } else {
                    0
                };
                if let Some(i) = slot {
                    dst[i] = val;
                } else {
                    dst.push(val);
                }
            }
            SlotKind::I128(dst) => {
                let val = if state == STATE_VALID {
                    read_col_i128(col, phys)
                } else {
                    0
                };
                if let Some(i) = slot {
                    dst[i] = val;
                } else {
                    dst.push(val);
                }
            }
            SlotKind::F64(dst) => {
                let val = if state == STATE_VALID {
                    read_col_f64(col, phys)
                } else {
                    0.0
                };
                if let Some(i) = slot {
                    dst[i] = val;
                } else {
                    dst.push(val);
                }
            }
            SlotKind::Bool(dst) => {
                let val = if state == STATE_VALID {
                    read_col_bool(col, phys)
                } else {
                    0
                };
                if let Some(i) = slot {
                    dst[i] = val;
                } else {
                    dst.push(val);
                }
            }
            SlotKind::Bytes {
                views,
                arena,
                live_bytes,
            } => {
                if state != STATE_VALID {
                    Self::store_bytes_into(views, arena, live_bytes, slot, &[]);
                } else {
                    write_col_bytes(col, phys, views, arena, live_bytes, slot);
                }
            }
            SlotKind::Other { vals, extra_bytes } => {
                let sv = col.slice_row_typed_scalar(phys);
                let add = scalar_extra_bytes(&sv);
                if let Some(i) = slot {
                    *extra_bytes = extra_bytes
                        .saturating_sub(scalar_extra_bytes(&vals[i]))
                        .saturating_add(add);
                    vals[i] = sv;
                } else {
                    *extra_bytes = extra_bytes.saturating_add(add);
                    vals.push(sv);
                }
            }
        }
        let new_len = self.len();
        self.set_state(write_idx, state, new_len);
    }

    fn write_from_slot(&mut self, dst_slot: Option<usize>, src: &Self, src_slot: usize) {
        let state = src.state_at(src_slot);
        let write_idx = dst_slot.unwrap_or_else(|| self.len());
        match (&mut self.kind, &src.kind) {
            (SlotKind::I64(d), SlotKind::I64(s)) => {
                if let Some(i) = dst_slot {
                    d[i] = s[src_slot];
                } else {
                    d.push(s[src_slot]);
                }
            }
            (SlotKind::U64(d), SlotKind::U64(s)) => {
                if let Some(i) = dst_slot {
                    d[i] = s[src_slot];
                } else {
                    d.push(s[src_slot]);
                }
            }
            (SlotKind::I32(d), SlotKind::I32(s)) => {
                if let Some(i) = dst_slot {
                    d[i] = s[src_slot];
                } else {
                    d.push(s[src_slot]);
                }
            }
            (SlotKind::I128(d), SlotKind::I128(s)) => {
                if let Some(i) = dst_slot {
                    d[i] = s[src_slot];
                } else {
                    d.push(s[src_slot]);
                }
            }
            (SlotKind::F64(d), SlotKind::F64(s)) => {
                if let Some(i) = dst_slot {
                    d[i] = s[src_slot];
                } else {
                    d.push(s[src_slot]);
                }
            }
            (SlotKind::Bool(d), SlotKind::Bool(s)) => {
                if let Some(i) = dst_slot {
                    d[i] = s[src_slot];
                } else {
                    d.push(s[src_slot]);
                }
            }
            (
                SlotKind::Bytes {
                    views,
                    arena,
                    live_bytes,
                },
                SlotKind::Bytes { .. },
            ) => {
                let bytes = if state == STATE_VALID {
                    src.bytes_at(src_slot)
                } else {
                    &[]
                };
                Self::store_bytes_into(views, arena, live_bytes, dst_slot, bytes);
            }
            (SlotKind::Other { vals, extra_bytes }, SlotKind::Other { vals: src_vals, .. }) => {
                let sv = src_vals[src_slot].clone();
                let add = scalar_extra_bytes(&sv);
                if let Some(i) = dst_slot {
                    *extra_bytes = extra_bytes
                        .saturating_sub(scalar_extra_bytes(&vals[i]))
                        .saturating_add(add);
                    vals[i] = sv;
                } else {
                    *extra_bytes = extra_bytes.saturating_add(add);
                    vals.push(sv);
                }
            }
            _ => unreachable!("mismatched CompactRowStore column types"),
        }
        let new_len = self.len();
        self.set_state(write_idx, state, new_len);
    }

    fn to_scalar(&self, slot: usize, ty: &LogicalType) -> ScalarValue {
        match self.state_at(slot) {
            STATE_NULL => return ScalarValue::Null,
            STATE_ABSENT => return ScalarValue::Absent,
            _ => {}
        }
        match (&self.kind, ty.unwrap_dict()) {
            (SlotKind::I64(v), LogicalType::Timestamp64 { unit, tz_id }) => {
                ScalarValue::Timestamp64 {
                    ticks: v[slot],
                    unit: *unit,
                    tz_id: *tz_id,
                }
            }
            (SlotKind::I64(v), LogicalType::Decimal { precision, scale }) => {
                ScalarValue::Decimal128 {
                    value: i128::from(v[slot]),
                    precision: *precision,
                    scale: *scale,
                }
            }
            (SlotKind::I64(v), _) => ScalarValue::Int64(v[slot]),
            (SlotKind::U64(v), _) => ScalarValue::UInt64(v[slot]),
            (SlotKind::I32(v), LogicalType::Date32) => ScalarValue::Date32(v[slot]),
            (SlotKind::I32(v), LogicalType::Decimal { precision, scale }) => {
                ScalarValue::Decimal128 {
                    value: i128::from(v[slot]),
                    precision: *precision,
                    scale: *scale,
                }
            }
            (SlotKind::I32(v), _) => ScalarValue::Int32(v[slot]),
            (SlotKind::I128(v), LogicalType::Decimal { precision, scale }) => {
                ScalarValue::Decimal128 {
                    value: v[slot],
                    precision: *precision,
                    scale: *scale,
                }
            }
            (SlotKind::I128(v), _) => ScalarValue::Int128(v[slot]),
            (SlotKind::F64(v), _) => ScalarValue::Float64(v[slot]),
            (SlotKind::Bool(v), _) => ScalarValue::Bool(v[slot] != 0),
            (SlotKind::Bytes { .. }, LogicalType::Binary) => {
                ScalarValue::Binary(self.bytes_at(slot).to_vec())
            }
            (SlotKind::Bytes { .. }, _) => ScalarValue::Utf8(
                alloc::string::String::from_utf8_lossy(self.bytes_at(slot)).into_owned(),
            ),
            (SlotKind::Other { vals, .. }, _) => vals[slot].clone(),
        }
    }
}

#[inline(always)]
fn read_col_i64(col: &ColumnVector<'_>, phys: usize) -> i64 {
    match &col.data {
        ColumnData::FlatI64(v) => v[phys],
        ColumnData::Dictionary { keys, values } => read_col_i64(values, keys.get(phys)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. } => *x,
            ScalarValue::Decimal128 { value: x, .. } => *x as i64,
            _ => 0,
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. } => x,
            ScalarValue::Decimal128 { value: x, .. } => x as i64,
            _ => 0,
        },
    }
}

#[inline(always)]
fn read_col_u64(col: &ColumnVector<'_>, phys: usize) -> u64 {
    match &col.data {
        ColumnData::FlatU64(v) => v[phys],
        ColumnData::Dictionary { keys, values } => read_col_u64(values, keys.get(phys)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::UInt64(x) => *x,
            _ => 0,
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::UInt64(x) => x,
            _ => 0,
        },
    }
}

#[inline(always)]
fn read_col_i32(col: &ColumnVector<'_>, phys: usize) -> i32 {
    match &col.data {
        ColumnData::FlatI32(v) => v[phys],
        ColumnData::Dictionary { keys, values } => read_col_i32(values, keys.get(phys)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Int32(x) | ScalarValue::Date32(x) => *x,
            ScalarValue::Decimal128 { value: x, .. } => *x as i32,
            _ => 0,
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::Int32(x) | ScalarValue::Date32(x) => x,
            ScalarValue::Decimal128 { value: x, .. } => x as i32,
            _ => 0,
        },
    }
}

#[inline(always)]
fn read_col_i128(col: &ColumnVector<'_>, phys: usize) -> i128 {
    match &col.data {
        ColumnData::FlatI128(v) => v[phys],
        ColumnData::Dictionary { keys, values } => read_col_i128(values, keys.get(phys)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => *x,
            _ => 0,
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => x,
            _ => 0,
        },
    }
}

#[inline(always)]
fn read_col_f64(col: &ColumnVector<'_>, phys: usize) -> f64 {
    match &col.data {
        ColumnData::FlatF64(v) => v[phys],
        ColumnData::Dictionary { keys, values } => read_col_f64(values, keys.get(phys)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Float64(x) => *x,
            _ => 0.0,
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::Float64(x) => x,
            _ => 0.0,
        },
    }
}

#[inline(always)]
fn read_col_bool(col: &ColumnVector<'_>, phys: usize) -> u8 {
    match &col.data {
        ColumnData::FlatBool(v) => u8::from(v[phys] != 0),
        ColumnData::Dictionary { keys, values } => read_col_bool(values, keys.get(phys)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Bool(x) => u8::from(*x),
            _ => 0,
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::Bool(x) => u8::from(x),
            _ => 0,
        },
    }
}

#[inline]
fn write_col_bytes(
    col: &ColumnVector<'_>,
    phys: usize,
    views: &mut Vec<StringView>,
    arena: &mut Vec<u8>,
    live_bytes: &mut usize,
    slot: Option<usize>,
) {
    match &col.data {
        ColumnData::StringView {
            views: svs,
            buffers,
        } => {
            let bytes = svs[phys].as_bytes(buffers);
            SlotCol::store_bytes_into(views, arena, live_bytes, slot, bytes);
        }
        ColumnData::Dictionary { keys, values } => {
            write_col_bytes(values, keys.get(phys), views, arena, live_bytes, slot);
        }
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Utf8(s) => {
                SlotCol::store_bytes_into(views, arena, live_bytes, slot, s.as_bytes());
            }
            ScalarValue::Binary(b) => {
                SlotCol::store_bytes_into(views, arena, live_bytes, slot, b);
            }
            _ => SlotCol::store_bytes_into(views, arena, live_bytes, slot, &[]),
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::Utf8(s) => {
                SlotCol::store_bytes_into(views, arena, live_bytes, slot, s.as_bytes());
            }
            ScalarValue::Binary(b) => {
                SlotCol::store_bytes_into(views, arena, live_bytes, slot, &b);
            }
            _ => SlotCol::store_bytes_into(views, arena, live_bytes, slot, &[]),
        },
    }
}

#[inline]
fn cmp_slot_col_across(
    col_a: &SlotCol,
    a: usize,
    col_b: &SlotCol,
    b: usize,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    if let Some(ord) = cmp_nulls(
        col_a.is_null_or_absent(a),
        col_b.is_null_or_absent(b),
        key,
        mode,
    ) {
        return ord;
    }
    let ord = match (&col_a.kind, &col_b.kind) {
        (SlotKind::I64(va), SlotKind::I64(vb)) => va[a].cmp(&vb[b]),
        (SlotKind::U64(va), SlotKind::U64(vb)) => va[a].cmp(&vb[b]),
        (SlotKind::I32(va), SlotKind::I32(vb)) => va[a].cmp(&vb[b]),
        (SlotKind::I128(va), SlotKind::I128(vb)) => va[a].cmp(&vb[b]),
        (SlotKind::F64(va), SlotKind::F64(vb)) => {
            f64_sort_key(va[a], mode).cmp(&f64_sort_key(vb[b], mode))
        }
        (SlotKind::Bool(va), SlotKind::Bool(vb)) => (va[a] != 0).cmp(&(vb[b] != 0)),
        (SlotKind::Bytes { .. }, SlotKind::Bytes { .. }) => {
            col_a.bytes_at(a).cmp(col_b.bytes_at(b))
        }
        (SlotKind::Other { vals: va, .. }, SlotKind::Other { vals: vb, .. }) => {
            return cmp_scalars(&va[a], &vb[b], key, mode);
        }
        _ => unreachable!("mismatched CompactRowStore column types"),
    };
    if key.descending { ord.reverse() } else { ord }
}

#[inline]
fn cmp_batch_col_vs_slot(
    bcol: &ColumnVector<'_>,
    phys: usize,
    scol: &SlotCol,
    slot: usize,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    if let SlotKind::Other { vals, .. } = &scol.kind {
        return cmp_col_row_vs_scalar(bcol, phys, &vals[slot], key, mode);
    }
    if let Some(ord) = cmp_nulls(
        col_row_is_null(bcol, phys),
        scol.is_null_or_absent(slot),
        key,
        mode,
    ) {
        return ord;
    }
    let ord = match &scol.kind {
        SlotKind::I64(s) => read_col_i64(bcol, phys).cmp(&s[slot]),
        SlotKind::U64(s) => read_col_u64(bcol, phys).cmp(&s[slot]),
        SlotKind::I32(s) => read_col_i32(bcol, phys).cmp(&s[slot]),
        SlotKind::I128(s) => read_col_i128(bcol, phys).cmp(&s[slot]),
        SlotKind::F64(s) => {
            f64_sort_key(read_col_f64(bcol, phys), mode).cmp(&f64_sort_key(s[slot], mode))
        }
        SlotKind::Bool(s) => (read_col_bool(bcol, phys) != 0).cmp(&(s[slot] != 0)),
        SlotKind::Bytes { .. } => {
            let rhs = scol.bytes_at(slot);
            cmp_col_bytes_vs_slice(bcol, phys, rhs)
        }
        SlotKind::Other { .. } => unreachable!(),
    };
    if key.descending { ord.reverse() } else { ord }
}

#[inline]
fn cmp_col_bytes_vs_slice(col: &ColumnVector<'_>, phys: usize, rhs: &[u8]) -> Ordering {
    match &col.data {
        ColumnData::StringView { views, buffers } => views[phys].as_bytes(buffers).cmp(rhs),
        ColumnData::Dictionary { keys, values } => {
            cmp_col_bytes_vs_slice(values, keys.get(phys), rhs)
        }
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Utf8(s) => s.as_bytes().cmp(rhs),
            ScalarValue::Binary(b) => b.as_slice().cmp(rhs),
            _ => b"".as_slice().cmp(rhs),
        },
        _ => match col.slice_row_typed_scalar(phys) {
            ScalarValue::Utf8(s) => s.as_bytes().cmp(rhs),
            ScalarValue::Binary(b) => b.as_slice().cmp(rhs),
            _ => b"".as_slice().cmp(rhs),
        },
    }
}

/// Compact columnar slot store backing [`TopKCollector`] (zero per-row `Vec<ScalarValue>` / `Arc`
/// churn, reusing overwritten worst-row slots in place).
#[derive(Debug)]
struct CompactRowStore {
    cols: Vec<SlotCol>,
    len: usize,
    has_other: bool,
}

impl CompactRowStore {
    fn new(schema: &[LogicalType], init_cap: usize) -> Self {
        let cols: Vec<SlotCol> = schema.iter().map(|ty| SlotCol::new(ty, init_cap)).collect();
        let has_other = cols
            .iter()
            .any(|c| matches!(c.kind, SlotKind::Other { .. }));
        Self {
            cols,
            len: 0,
            has_other,
        }
    }

    #[inline]
    fn estimated_bytes(&self) -> usize {
        self.cols
            .iter()
            .map(SlotCol::estimated_bytes)
            .fold(0usize, usize::saturating_add)
    }

    #[inline]
    fn push_from_batch(&mut self, batch: &VectorBatch<'_>, phys: usize) -> u32 {
        let slot = self.len;
        for (scol, bcol) in self.cols.iter_mut().zip(&batch.columns) {
            scol.write_from_col(None, bcol, phys);
        }
        self.len += 1;
        slot as u32
    }

    #[inline]
    fn overwrite_from_batch(&mut self, slot: u32, batch: &VectorBatch<'_>, phys: usize) {
        let idx = slot as usize;
        for (scol, bcol) in self.cols.iter_mut().zip(&batch.columns) {
            scol.write_from_col(Some(idx), bcol, phys);
        }
    }

    #[inline]
    fn push_from_store(&mut self, other: &Self, other_slot: u32) -> u32 {
        let slot = self.len;
        for (dst, src) in self.cols.iter_mut().zip(&other.cols) {
            dst.write_from_slot(None, src, other_slot as usize);
        }
        self.len += 1;
        slot as u32
    }

    #[inline]
    fn overwrite_from_store(&mut self, slot: u32, other: &Self, other_slot: u32) {
        let idx = slot as usize;
        for (dst, src) in self.cols.iter_mut().zip(&other.cols) {
            dst.write_from_slot(Some(idx), src, other_slot as usize);
        }
    }

    #[inline]
    fn cmp_slots(&self, a: u32, b: u32, keys: &[SortKey], mode: CmpMode) -> Ordering {
        for k in keys {
            let ord = cmp_slot_col_across(
                &self.cols[k.col],
                a as usize,
                &self.cols[k.col],
                b as usize,
                k,
                mode,
            );
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }

    #[inline]
    fn cmp_slot_vs_other(
        &self,
        a: u32,
        other: &Self,
        b: u32,
        keys: &[SortKey],
        mode: CmpMode,
    ) -> Ordering {
        for k in keys {
            let ord = cmp_slot_col_across(
                &self.cols[k.col],
                a as usize,
                &other.cols[k.col],
                b as usize,
                k,
                mode,
            );
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }

    #[inline]
    fn cmp_batch_row_vs_slot(
        &self,
        batch: &VectorBatch<'_>,
        phys: usize,
        slot: u32,
        keys: &[SortKey],
        mode: CmpMode,
    ) -> Ordering {
        for k in keys {
            let ord = cmp_batch_col_vs_slot(
                &batch.columns[k.col],
                phys,
                &self.cols[k.col],
                slot as usize,
                k,
                mode,
            );
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }

    #[inline]
    fn extract_single_cutoff(
        &self,
        col_idx: usize,
        slot: u32,
        ty: &LogicalType,
        data: &ColumnData<'_>,
        mode: CmpMode,
    ) -> Option<SingleKeyCutoff> {
        let scol = &self.cols[col_idx];
        let s = slot as usize;
        if scol.is_null_or_absent(s) {
            return None;
        }
        match (ty, data, &scol.kind) {
            (LogicalType::Int64, ColumnData::FlatI64(_), SlotKind::I64(v)) => {
                Some(SingleKeyCutoff::I64(v[s]))
            }
            (LogicalType::UInt64, ColumnData::FlatU64(_), SlotKind::U64(v)) => {
                Some(SingleKeyCutoff::U64(v[s]))
            }
            (
                LogicalType::Int32 | LogicalType::Date32,
                ColumnData::FlatI32(_),
                SlotKind::I32(v),
            ) => Some(SingleKeyCutoff::I32(v[s])),
            (LogicalType::Float64, ColumnData::FlatF64(_), SlotKind::F64(v)) => {
                Some(SingleKeyCutoff::F64(f64_sort_key(v[s], mode)))
            }
            (
                LogicalType::Utf8 | LogicalType::Binary,
                ColumnData::StringView { .. },
                SlotKind::Bytes { .. },
            ) => Some(SingleKeyCutoff::BytesPrefix4(prefix4_be(scol.bytes_at(s)))),
            _ => None,
        }
    }

    fn gather_slots_to_batch(
        &self,
        slots: &[u32],
        schema: &[LogicalType],
        batch_seq: u64,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<OwnedBatch, EngineError> {
        let n = slots.len();
        if self.has_other {
            let rows: Vec<Vec<ScalarValue>> = slots
                .iter()
                .map(|&s| {
                    self.cols
                        .iter()
                        .zip(schema)
                        .map(|(c, ty)| c.to_scalar(s as usize, ty))
                        .collect()
                })
                .collect();
            return scalars_rows_to_owned_batch_with_budget(&rows, schema, batch_seq, budget);
        }

        let mut columns = Vec::with_capacity(self.cols.len());
        for (scol, ty) in self.cols.iter().zip(schema) {
            let (mut val_bm, mut abs_bm) = (None, None);
            if let Some(states) = scol.states.as_ref() {
                for (r, &slot) in slots.iter().enumerate() {
                    match states[slot as usize] {
                        STATE_VALID => {}
                        STATE_NULL => {
                            val_bm
                                .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                                .set_null(r);
                        }
                        _ => {
                            val_bm
                                .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                                .set_null(r);
                            abs_bm
                                .get_or_insert_with(|| Box::new(ValidityBitmap::all_null(n)))
                                .set_valid(r);
                        }
                    }
                }
            }
            let data = match &scol.kind {
                SlotKind::I64(src) => {
                    let mut v = Vec::with_capacity(n);
                    for &s in slots {
                        v.push(src[s as usize]);
                    }
                    ColumnData::FlatI64(v)
                }
                SlotKind::U64(src) => {
                    let mut v = Vec::with_capacity(n);
                    for &s in slots {
                        v.push(src[s as usize]);
                    }
                    ColumnData::FlatU64(v)
                }
                SlotKind::I32(src) => {
                    let mut v = Vec::with_capacity(n);
                    for &s in slots {
                        v.push(src[s as usize]);
                    }
                    ColumnData::FlatI32(v)
                }
                SlotKind::I128(src) => {
                    let mut v = Vec::with_capacity(n);
                    for &s in slots {
                        v.push(src[s as usize]);
                    }
                    ColumnData::FlatI128(v)
                }
                SlotKind::F64(src) => {
                    let mut v = Vec::with_capacity(n);
                    for &s in slots {
                        v.push(src[s as usize]);
                    }
                    ColumnData::FlatF64(v)
                }
                SlotKind::Bool(src) => {
                    let mut v = Vec::with_capacity(n);
                    for &s in slots {
                        v.push(src[s as usize]);
                    }
                    ColumnData::FlatBool(v)
                }
                SlotKind::Bytes { .. } => {
                    let mut views = Vec::with_capacity(n);
                    let mut buffers = BufferBackingList::Empty;
                    let mut str_arena = Vec::new();
                    for &s in slots {
                        let s = s as usize;
                        if scol.is_null_or_absent(s) {
                            views.push(StringView::EMPTY);
                        } else {
                            let bytes = scol.bytes_at(s);
                            views.push(append_arena_view(
                                bytes,
                                &mut str_arena,
                                &mut buffers,
                                budget,
                            )?);
                        }
                    }
                    flush_arena_chunk(&mut str_arena, &mut buffers, budget)?;
                    ColumnData::StringView { views, buffers }
                }
                SlotKind::Other { .. } => unreachable!(),
            };
            columns.push(ColumnVector::with_validity_and_absent(
                ty.clone(),
                data,
                val_bm,
                abs_bm,
            ));
        }
        Ok(VectorBatch::dense(columns, n, batch_seq))
    }
}

#[derive(Clone, Copy)]
enum SingleKeyCutoff {
    I64(i64),
    U64(u64),
    I32(i32),
    F64(u64),
    BytesPrefix4(u32),
}

/// Per-worker bounded binary-heap TopK collector (`ORDER BY ... LIMIT k`).
///
/// Backed by a compact columnar row store and a lightweight `u32` max-heap of slot indices:
/// rejects worse rows directly against the heap root without allocating and reuses evicted slots
/// in place, keeping memory strictly `O(limit)` per worker with zero per-insert `Vec`/`Arc` churn.
#[derive(Debug)]
pub struct TopKCollector {
    schema: Vec<LogicalType>,
    keys: Vec<SortKey>,
    limit: usize,
    cmp_mode: CmpMode,
    store: CompactRowStore,
    /// Max-heap of slot indices into `self.store` (`heap[0]` is always the worst retained row).
    heap: Vec<u32>,
    reservation: Option<MemoryReservation>,
}

impl TopKCollector {
    /// Creates a new bounded TopK collector retaining at most `limit` best rows.
    pub fn new(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(schema, keys, limit, cmp_mode, None)
    }

    /// Creates a new bounded TopK collector with an embedded RAII [`MemoryReservation`].
    pub fn with_reservation(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
        reservation: MemoryReservation,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(schema, keys, limit, cmp_mode, Some(reservation))
    }

    fn new_with_opt_reservation(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
        reservation: Option<MemoryReservation>,
    ) -> Result<Self, EngineError> {
        check_sort_keys(&keys, schema.len())?;
        let flat_schema: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
        let init_cap = limit.min(256);
        let store = CompactRowStore::new(&flat_schema, init_cap);
        Ok(Self {
            schema: flat_schema,
            keys,
            limit,
            cmp_mode,
            store,
            heap: Vec::with_capacity(init_cap),
            reservation,
        })
    }

    #[inline]
    fn estimated_bytes(&self) -> usize {
        self.store
            .estimated_bytes()
            .saturating_add(self.heap.len().saturating_mul(4))
    }

    #[inline]
    fn sync_reservation(&mut self) -> Result<(), EngineError> {
        let used = self.estimated_bytes();
        if let Some(res) = self.reservation.as_mut() {
            res.set_usage(used)?;
        }
        Ok(())
    }

    #[inline]
    fn sift_up(&mut self, mut pos: usize) {
        while pos > 0 {
            let parent = (pos - 1) >> 1;
            if self
                .store
                .cmp_slots(self.heap[pos], self.heap[parent], &self.keys, self.cmp_mode)
                == Ordering::Greater
            {
                self.heap.swap(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut pos: usize) {
        let n = self.heap.len();
        loop {
            let left = (pos << 1) + 1;
            if left >= n {
                break;
            }
            let right = left + 1;
            let best = if right < n
                && self.store.cmp_slots(
                    self.heap[right],
                    self.heap[left],
                    &self.keys,
                    self.cmp_mode,
                ) == Ordering::Greater
            {
                right
            } else {
                left
            };
            if self
                .store
                .cmp_slots(self.heap[best], self.heap[pos], &self.keys, self.cmp_mode)
                == Ordering::Greater
            {
                self.heap.swap(pos, best);
                pos = best;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn accept_batch_row(
        &mut self,
        batch: &VectorBatch<'_>,
        phys: usize,
    ) -> Result<(), EngineError> {
        if self.heap.len() < self.limit {
            let slot = self.store.push_from_batch(batch, phys);
            let pos = self.heap.len();
            self.heap.push(slot);
            self.sift_up(pos);
        } else {
            let worst_slot = self.heap[0];
            self.store.overwrite_from_batch(worst_slot, batch, phys);
            self.sift_down(0);
        }
        if self.reservation.is_some() {
            self.sync_reservation()?;
        }
        Ok(())
    }

    #[inline]
    fn accept_store_slot(
        &mut self,
        other: &CompactRowStore,
        other_slot: u32,
    ) -> Result<(), EngineError> {
        if self.heap.len() < self.limit {
            let slot = self.store.push_from_store(other, other_slot);
            let pos = self.heap.len();
            self.heap.push(slot);
            self.sift_up(pos);
        } else {
            let worst_slot = self.heap[0];
            if other.cmp_slot_vs_other(
                other_slot,
                &self.store,
                worst_slot,
                &self.keys,
                self.cmp_mode,
            ) == Ordering::Less
            {
                self.store
                    .overwrite_from_store(worst_slot, other, other_slot);
                self.sift_down(0);
            } else {
                return Ok(());
            }
        }
        if self.reservation.is_some() {
            self.sync_reservation()?;
        }
        Ok(())
    }

    /// Consumes a single row `phys` from `batch` into this bounded TopK heap.
    #[inline]
    fn push_single_row(&mut self, batch: &VectorBatch<'_>, phys: usize) -> Result<(), EngineError> {
        if self.limit == 0 {
            return Ok(());
        }
        if self.heap.len() >= self.limit
            && self.store.cmp_batch_row_vs_slot(
                batch,
                phys,
                self.heap[0],
                &self.keys,
                self.cmp_mode,
            ) != Ordering::Less
        {
            return Ok(());
        }
        self.accept_batch_row(batch, phys)
    }

    /// Consumes a batch into this worker's bounded TopK heap, enforcing any embedded
    /// [`MemoryReservation`].
    pub fn push_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        if self.limit == 0 || batch.is_empty() {
            return Ok(());
        }
        check_sort_keys(&self.keys, batch.columns.len())?;

        let n = batch.len();
        let sel = batch.sel.as_deref();

        // Register-cached single-key non-null reject fast path.
        if self.keys.len() == 1 {
            let k0 = self.keys[0];
            let col = &batch.columns[k0.col];
            if col.is_fast_all_valid() {
                let desc = k0.descending;
                let cmp_mode = self.cmp_mode;
                let mut cutoff = (self.heap.len() >= self.limit)
                    .then(|| {
                        self.store.extract_single_cutoff(
                            k0.col,
                            self.heap[0],
                            &col.logical_type,
                            &col.data,
                            cmp_mode,
                        )
                    })
                    .flatten();

                macro_rules! fast_scalar_loop {
                    ($vals:expr, $variant:ident, $map:expr) => {{
                        for i in 0..n {
                            let phys = sel.map_or(i, |s| s[i] as usize);
                            if let Some(SingleKeyCutoff::$variant(c)) = cutoff {
                                let v = ($map)($vals[phys]);
                                if if desc { v <= c } else { v >= c } {
                                    continue;
                                }
                            } else if self.heap.len() >= self.limit
                                && cmp_batch_col_vs_slot(
                                    col,
                                    phys,
                                    &self.store.cols[k0.col],
                                    self.heap[0] as usize,
                                    &k0,
                                    cmp_mode,
                                ) != Ordering::Less
                            {
                                continue;
                            }
                            self.accept_batch_row(batch, phys)?;
                            if self.heap.len() >= self.limit {
                                cutoff = self.store.extract_single_cutoff(
                                    k0.col,
                                    self.heap[0],
                                    &col.logical_type,
                                    &col.data,
                                    cmp_mode,
                                );
                            }
                        }
                        self.sync_reservation()?;
                        return Ok(());
                    }};
                }

                match (&col.logical_type, &col.data) {
                    (LogicalType::Int64, ColumnData::FlatI64(vals)) => {
                        fast_scalar_loop!(vals, I64, |x| x);
                    }
                    (LogicalType::UInt64, ColumnData::FlatU64(vals)) => {
                        fast_scalar_loop!(vals, U64, |x| x);
                    }
                    (LogicalType::Int32 | LogicalType::Date32, ColumnData::FlatI32(vals)) => {
                        fast_scalar_loop!(vals, I32, |x| x);
                    }
                    (LogicalType::Float64, ColumnData::FlatF64(vals)) => match cmp_mode {
                        CmpMode::Sql3vl => fast_scalar_loop!(vals, F64, f64_to_minmax_u64),
                        CmpMode::JqTotalOrder => fast_scalar_loop!(vals, F64, f64_to_sortable_u64),
                    },
                    (
                        LogicalType::Utf8 | LogicalType::Binary,
                        ColumnData::StringView { views, buffers },
                    ) => {
                        for i in 0..n {
                            let phys = sel.map_or(i, |s| s[i] as usize);
                            if let Some(SingleKeyCutoff::BytesPrefix4(c_p4)) = cutoff {
                                let sv = views[phys];
                                let r_p4 = u32::from_be_bytes(sv.prefix());
                                if if desc { r_p4 < c_p4 } else { r_p4 > c_p4 } {
                                    continue;
                                }
                                if r_p4 == c_p4 {
                                    let w_bytes =
                                        self.store.cols[k0.col].bytes_at(self.heap[0] as usize);
                                    let r_bytes = sv.as_bytes(buffers);
                                    if if desc {
                                        r_bytes <= w_bytes
                                    } else {
                                        r_bytes >= w_bytes
                                    } {
                                        continue;
                                    }
                                }
                            } else if self.heap.len() >= self.limit
                                && cmp_batch_col_vs_slot(
                                    col,
                                    phys,
                                    &self.store.cols[k0.col],
                                    self.heap[0] as usize,
                                    &k0,
                                    cmp_mode,
                                ) != Ordering::Less
                            {
                                continue;
                            }
                            self.accept_batch_row(batch, phys)?;
                            if self.heap.len() >= self.limit {
                                cutoff = self.store.extract_single_cutoff(
                                    k0.col,
                                    self.heap[0],
                                    &col.logical_type,
                                    &col.data,
                                    cmp_mode,
                                );
                            }
                        }
                        self.sync_reservation()?;
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            self.push_single_row(batch, phys)?;
        }

        self.sync_reservation()?;
        Ok(())
    }

    /// Merges another worker's [`TopKCollector`] into `self`, preserving the top `limit` rows.
    pub fn merge(&mut self, other: Self) {
        let _ = self.merge_checked(other);
    }

    /// Merges another worker's [`TopKCollector`] into `self`, enforcing any embedded
    /// [`MemoryReservation`].
    pub(crate) fn merge_checked(&mut self, other: Self) -> Result<(), EngineError> {
        if self.limit == 0 {
            return Ok(());
        }
        for &slot in &other.heap {
            self.accept_store_slot(&other.store, slot)?;
        }
        self.sync_reservation()?;
        Ok(())
    }

    fn into_sorted_slots(mut self) -> (CompactRowStore, Vec<LogicalType>, Vec<u32>) {
        let keys = &self.keys;
        let cmp_mode = self.cmp_mode;
        let store = &self.store;
        self.heap
            .sort_unstable_by(|&a, &b| store.cmp_slots(a, b, keys, cmp_mode));
        (self.store, self.schema, self.heap)
    }

    /// Emits the final sorted `<= limit` rows as [`OwnedBatch`]es, tracking newly allocated
    /// string backing buffers against `budget` when provided.
    pub(crate) fn finish_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        if self.heap.is_empty() {
            return Ok(Vec::new());
        }
        let (store, schema, sorted_slots) = self.into_sorted_slots();
        let mut out_batches = Vec::with_capacity(sorted_slots.len().div_ceil(BATCH_SIZE));
        for (seq, chunk) in sorted_slots.chunks(BATCH_SIZE).enumerate() {
            out_batches.push(store.gather_slots_to_batch(chunk, &schema, seq as u64, budget)?);
        }
        Ok(out_batches)
    }

    /// Emits the final sorted `<= limit` rows as [`OwnedBatch`]es.
    #[must_use]
    pub fn finish(self) -> Vec<OwnedBatch> {
        self.finish_with_budget(None)
            .expect("untracked TopK finish cannot fail")
    }
}

/// Computes the sorted top `limit` rows across `batches` using a bounded `O(limit)` heap.
pub fn topk_batches(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    limit: usize,
    cmp_mode: CmpMode,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(Vec::new());
    };
    let schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let mut collector = TopKCollector::new(schema, keys.to_vec(), limit, cmp_mode)?;
    for b in batches {
        collector.push_batch(b)?;
    }
    Ok(collector.finish())
}

#[inline]
fn hash_col_row(col: &ColumnVector<'_>, phys: usize, seed: u64, mode: CmpMode) -> u64 {
    if col_row_is_null(col, phys) {
        return mix64(
            seed ^ if col.is_absent(phys) {
                0xA5A5_5A5A
            } else {
                0x5A5A_A5A5
            },
        );
    }
    match &col.data {
        ColumnData::FlatI64(v) => mix64(v[phys] as u64 ^ seed),
        ColumnData::FlatU64(v) => mix64(v[phys] ^ seed),
        ColumnData::FlatI32(v) => mix64(v[phys] as i64 as u64 ^ seed),
        ColumnData::FlatI128(v) => {
            let x = v[phys];
            mix64((x as u64) ^ mix64(((x >> 64) as u64) ^ seed))
        }
        ColumnData::FlatF64(v) => mix64(f64_sort_key(v[phys], mode) ^ seed),
        ColumnData::FlatBool(v) => mix64(u64::from(v[phys] != 0) ^ seed),
        ColumnData::StringView { views, buffers } => {
            let sv = views[phys];
            if sv.is_inline() {
                let (lo, hi) = sv.words_u64();
                hash_inline_words(lo, hi, seed)
            } else {
                hash_bytes(sv.as_bytes(buffers), seed)
            }
        }
        ColumnData::Dictionary { keys, values } => hash_col_row(values, keys.get(phys), seed, mode),
        _ => {
            let sc = col.slice_row_typed_scalar(phys);
            hash_scalar_key(&sc, seed, mode)
        }
    }
}

#[inline]
fn hash_scalar_key(val: &ScalarValue, seed: u64, mode: CmpMode) -> u64 {
    match val {
        ScalarValue::Null => mix64(seed ^ 0x5A5A_A5A5),
        ScalarValue::Absent => mix64(seed ^ 0xA5A5_5A5A),
        ScalarValue::Bool(b) => mix64(u64::from(*b) ^ seed),
        ScalarValue::Int32(x) | ScalarValue::Date32(x) => mix64(*x as i64 as u64 ^ seed),
        ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. } => {
            mix64(*x as u64 ^ seed)
        }
        ScalarValue::UInt64(x) => mix64(*x ^ seed),
        ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => {
            mix64((*x as u64) ^ mix64(((*x >> 64) as u64) ^ seed))
        }
        ScalarValue::Float64(x) => mix64(f64_sort_key(*x, mode) ^ seed),
        ScalarValue::Utf8(s) => hash_bytes(s.as_bytes(), seed),
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => hash_bytes(b, seed),
        ScalarValue::List(xs) => xs.iter().fold(mix64(seed ^ (xs.len() as u64)), |h, v| {
            hash_scalar_key(v, h, mode)
        }),
        ScalarValue::Struct(fs) => fs
            .iter()
            .fold(mix64(seed ^ (fs.len() as u64)), |h, (k, v)| {
                hash_scalar_key(v, hash_bytes(k.as_bytes(), h), mode)
            }),
    }
}

#[inline]
fn hash_batch_partition_key(
    batch: &VectorBatch<'_>,
    phys: usize,
    partition_cols: &[usize],
    mode: CmpMode,
) -> u64 {
    let mut h = DEFAULT_HASH_SEED;
    for &c in partition_cols {
        h = hash_col_row(&batch.columns[c], phys, h, mode);
    }
    h
}

#[inline]
fn partition_col_eq_slot(
    bcol: &ColumnVector<'_>,
    phys: usize,
    scol: &SlotCol,
    slot: usize,
    mode: CmpMode,
) -> bool {
    let b_state = if col_row_is_null(bcol, phys) {
        if bcol.is_absent(phys) {
            STATE_ABSENT
        } else {
            STATE_NULL
        }
    } else {
        STATE_VALID
    };
    let s_state = scol.state_at(slot);
    if b_state != STATE_VALID || s_state != STATE_VALID {
        return b_state == s_state;
    }
    cmp_batch_col_vs_slot(bcol, phys, scol, slot, &SortKey::asc(0), mode) == Ordering::Equal
}

#[inline]
fn partition_slot_eq_slot(
    a: &CompactRowStore,
    slot_a: usize,
    b: &CompactRowStore,
    slot_b: usize,
    partition_cols: &[usize],
    mode: CmpMode,
) -> bool {
    for &c in partition_cols {
        let sa = a.cols[c].state_at(slot_a);
        let sb = b.cols[c].state_at(slot_b);
        if sa != STATE_VALID || sb != STATE_VALID {
            if sa != sb {
                return false;
            }
            continue;
        }
        if cmp_slot_col_across(
            &a.cols[c],
            slot_a,
            &b.cols[c],
            slot_b,
            &SortKey::asc(0),
            mode,
        ) != Ordering::Equal
        {
            return false;
        }
    }
    true
}

#[derive(Debug)]
struct PartitionGroup {
    key_hash: u64,
    topk: TopKCollector,
}

/// Streaming partitioned bounded-TopK collector for
/// `ROW_NUMBER() OVER (PARTITION BY p ORDER BY o) <= k` and `DISTINCT ON (p) ... ORDER BY p, o`.
///
/// Retains at most `limit_per_partition` rows per distinct partition key in compact per-partition
/// [`TopKCollector`]s (using slot `0` of each group's store as the partition representative so
/// partition keys are never duplicated).
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct PartitionedTopK {
    schema: Vec<LogicalType>,
    partition_cols: Vec<usize>,
    order_keys: Vec<SortKey>,
    limit_per_partition: usize,
    cmp_mode: CmpMode,
    /// Open-addressing hash index (`u32::MAX` = empty slot, else index into `groups`).
    buckets: Vec<u32>,
    groups: Vec<PartitionGroup>,
    reservation: Option<MemoryReservation>,
}

#[allow(dead_code)]
impl PartitionedTopK {
    const EMPTY_BUCKET: u32 = u32::MAX;

    /// Creates a new streaming [`PartitionedTopK`] collector.
    pub(crate) fn new(
        schema: Vec<LogicalType>,
        partition_cols: Vec<usize>,
        order_keys: Vec<SortKey>,
        limit_per_partition: usize,
        cmp_mode: CmpMode,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(
            schema,
            partition_cols,
            order_keys,
            limit_per_partition,
            cmp_mode,
            None,
        )
    }

    /// Creates a new streaming [`PartitionedTopK`] collector backed by an RAII
    /// [`MemoryReservation`].
    pub(crate) fn with_reservation(
        schema: Vec<LogicalType>,
        partition_cols: Vec<usize>,
        order_keys: Vec<SortKey>,
        limit_per_partition: usize,
        cmp_mode: CmpMode,
        reservation: MemoryReservation,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(
            schema,
            partition_cols,
            order_keys,
            limit_per_partition,
            cmp_mode,
            Some(reservation),
        )
    }

    fn new_with_opt_reservation(
        schema: Vec<LogicalType>,
        partition_cols: Vec<usize>,
        order_keys: Vec<SortKey>,
        limit_per_partition: usize,
        cmp_mode: CmpMode,
        reservation: Option<MemoryReservation>,
    ) -> Result<Self, EngineError> {
        for &c in &partition_cols {
            check_col(c, schema.len())?;
        }
        check_sort_keys(&order_keys, schema.len())?;
        Ok(Self {
            schema: schema.iter().map(unwrap_dict_type).collect(),
            partition_cols,
            order_keys,
            limit_per_partition,
            cmp_mode,
            buckets: Vec::new(),
            groups: Vec::new(),
            reservation,
        })
    }

    #[inline]
    fn estimated_bytes(&self) -> usize {
        let group_bytes = self
            .groups
            .iter()
            .map(|g| {
                g.topk
                    .estimated_bytes()
                    .saturating_add(core::mem::size_of::<PartitionGroup>())
            })
            .fold(0usize, usize::saturating_add);
        group_bytes.saturating_add(self.buckets.len().saturating_mul(4))
    }

    #[inline]
    fn sync_reservation(&mut self) -> Result<(), EngineError> {
        let used = self.estimated_bytes();
        if let Some(res) = self.reservation.as_mut() {
            res.set_usage(used)?;
        }
        Ok(())
    }

    fn maybe_grow_table(&mut self) {
        if self.buckets.is_empty() {
            self.buckets = vec![Self::EMPTY_BUCKET; 64];
            return;
        }
        if (self.groups.len() + 1) * 10 < self.buckets.len() * 7 {
            return;
        }
        let new_cap = (self.buckets.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut new_buckets = vec![Self::EMPTY_BUCKET; new_cap];
        for (gi, g) in self.groups.iter().enumerate() {
            let mut slot = (g.key_hash as usize) & mask;
            while new_buckets[slot] != Self::EMPTY_BUCKET {
                slot = (slot + 1) & mask;
            }
            new_buckets[slot] = gi as u32;
        }
        self.buckets = new_buckets;
    }

    /// Consumes `batch` into the per-partition bounded TopK heaps.
    pub(crate) fn push_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        if self.limit_per_partition == 0 || batch.is_empty() {
            return Ok(());
        }
        check_sort_keys(&self.order_keys, batch.columns.len())?;
        if self.partition_cols.is_empty() {
            if self.groups.is_empty() {
                let topk = TopKCollector::new(
                    self.schema.clone(),
                    self.order_keys.clone(),
                    self.limit_per_partition,
                    self.cmp_mode,
                )?;
                self.groups.push(PartitionGroup { key_hash: 0, topk });
            }
            self.groups[0].topk.push_batch(batch)?;
            return self.sync_reservation();
        }

        let n = batch.len();
        let sel = batch.sel.as_deref();
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let h = hash_batch_partition_key(batch, phys, &self.partition_cols, self.cmp_mode);
            self.maybe_grow_table();
            let mask = self.buckets.len() - 1;
            let mut slot = (h as usize) & mask;
            let group_idx = loop {
                let entry = self.buckets[slot];
                if entry == Self::EMPTY_BUCKET {
                    let gi = self.groups.len();
                    let topk = TopKCollector::new(
                        self.schema.clone(),
                        self.order_keys.clone(),
                        self.limit_per_partition,
                        self.cmp_mode,
                    )?;
                    self.groups.push(PartitionGroup { key_hash: h, topk });
                    self.buckets[slot] = gi as u32;
                    break gi;
                }
                let gi = entry as usize;
                let g = &self.groups[gi];
                if g.key_hash == h
                    && !g.topk.heap.is_empty()
                    && self.partition_cols.iter().all(|&c| {
                        partition_col_eq_slot(
                            &batch.columns[c],
                            phys,
                            &g.topk.store.cols[c],
                            g.topk.heap[0] as usize,
                            self.cmp_mode,
                        )
                    })
                {
                    break gi;
                }
                slot = (slot + 1) & mask;
            };
            self.groups[group_idx].topk.push_single_row(batch, phys)?;
        }
        self.sync_reservation()
    }

    /// Merges another worker's [`PartitionedTopK`] into `self`, preserving the top `k` per
    /// partition and enforcing any embedded [`MemoryReservation`].
    pub(crate) fn merge_checked(&mut self, other: Self) -> Result<(), EngineError> {
        if self.limit_per_partition == 0 {
            return Ok(());
        }
        if self.partition_cols.is_empty() {
            if let Some(og) = other.groups.into_iter().next() {
                if self.groups.is_empty() {
                    self.groups.push(og);
                } else {
                    self.groups[0].topk.merge_checked(og.topk)?;
                }
            }
            return self.sync_reservation();
        }
        for og in other.groups {
            if og.topk.heap.is_empty() {
                continue;
            }
            self.maybe_grow_table();
            let mask = self.buckets.len() - 1;
            let mut slot = (og.key_hash as usize) & mask;
            let rep_other = og.topk.heap[0] as usize;
            loop {
                let entry = self.buckets[slot];
                if entry == Self::EMPTY_BUCKET {
                    let gi = self.groups.len();
                    self.groups.push(og);
                    self.buckets[slot] = gi as u32;
                    break;
                }
                let gi = entry as usize;
                let g = &mut self.groups[gi];
                if g.key_hash == og.key_hash
                    && !g.topk.heap.is_empty()
                    && partition_slot_eq_slot(
                        &g.topk.store,
                        g.topk.heap[0] as usize,
                        &og.topk.store,
                        rep_other,
                        &self.partition_cols,
                        self.cmp_mode,
                    )
                {
                    g.topk.merge_checked(og.topk)?;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        self.sync_reservation()
    }

    /// Emits all retained rows (sorted by `order_keys` within each partition) as [`OwnedBatch`]es.
    pub(crate) fn finish_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        self.finish_internal(false, budget)
    }

    /// Emits all retained rows plus a trailing `Int64` `ROW_NUMBER()` column (`1..=group_len` per
    /// partition).
    pub(crate) fn finish_with_row_numbers(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        self.finish_internal(true, budget)
    }

    fn finish_internal(
        self,
        append_row_number: bool,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let mut out_batches = Vec::new();
        let mut seq = 0u64;
        for group in self.groups {
            if group.topk.heap.is_empty() {
                continue;
            }
            let (store, schema, sorted_slots) = group.topk.into_sorted_slots();
            let mut rn = 1i64;
            for chunk in sorted_slots.chunks(BATCH_SIZE) {
                let mut batch = store.gather_slots_to_batch(chunk, &schema, seq, budget)?;
                if append_row_number {
                    let rns: Vec<i64> = (rn..rn + chunk.len() as i64).collect();
                    rn += chunk.len() as i64;
                    batch.columns.push(ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(rns),
                    ));
                }
                out_batches.push(batch);
                seq += 1;
            }
        }
        Ok(out_batches)
    }

    /// Emits all retained rows without budget tracking.
    #[must_use]
    pub(crate) fn finish(self) -> Vec<OwnedBatch> {
        self.finish_with_budget(None)
            .expect("untracked PartitionedTopK finish cannot fail")
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::model::columnar::{
        BufferBacking, BufferBackingList, ColumnVector, StringView, ValidityBitmap,
    };

    #[test]
    fn topk_single_key_cutoff_matches_full_sort_across_types() {
        let n = if cfg!(miri) { 40 } else { 200 };
        let i64s: Vec<i64> = (0..n).map(|i| ((i * 73 + 19) % 137) as i64 - 50).collect();
        let f64s: Vec<f64> = (0..n)
            .map(|i| {
                if i == 17 {
                    f64::NAN
                } else if i == 33 {
                    -0.0
                } else {
                    ((i * 41 + 7) % 97) as f64 * 0.5 - 20.0
                }
            })
            .collect();
        let mut arena = Vec::new();
        let mut views = Vec::with_capacity(n);
        for i in 0..n {
            let s = alloc::format!("k{:02}_suffix_{:04}", (i * 13) % 11, (i * 37) % 199);
            if let Some(sv) = StringView::try_new_inline(s.as_bytes()) {
                views.push(sv);
            } else {
                let off = arena.len() as u32;
                arena.extend_from_slice(s.as_bytes());
                views.push(StringView::new_outline(s.as_bytes(), 0, off));
            }
        }
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(i64s)),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(f64s)),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                    },
                ),
            ],
            n,
            0,
        );
        // Also prepend a batch containing NULLs to verify NULL worst-cutoff fallback.
        let mut bm = ValidityBitmap::all_valid(2);
        bm.set_null(0);
        let null_batch = VectorBatch::dense(
            vec![
                ColumnVector::with_validity(
                    LogicalType::Int64,
                    ColumnData::FlatI64(alloc::vec![0, 5]),
                    Some(bm.clone()),
                ),
                ColumnVector::with_validity(
                    LogicalType::Float64,
                    ColumnData::FlatF64(alloc::vec![0.0, 1.0]),
                    Some(bm.clone()),
                ),
                ColumnVector::with_validity(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: alloc::vec![StringView::EMPTY, StringView::new_inline(b"k05_a")],
                        buffers: BufferBackingList::Empty,
                    },
                    Some(bm),
                ),
            ],
            2,
            0,
        );

        for col in [0usize, 1, 2] {
            for desc in [false, true] {
                for nulls_first in [false, true] {
                    let key = SortKey {
                        col,
                        descending: desc,
                        nulls_first,
                    };
                    let got = topk_batches(
                        &[null_batch.clone(), batch.clone()],
                        &[key],
                        7,
                        CmpMode::Sql3vl,
                    )
                    .unwrap();
                    let mut all_vals: Vec<ScalarValue> = [&null_batch, &batch]
                        .iter()
                        .flat_map(|b| {
                            (0..b.len()).map(|r| b.columns[col].slice_row_typed_scalar(r))
                        })
                        .collect();
                    all_vals.sort_by(|a, b| cmp_scalars(a, b, &key, CmpMode::Sql3vl));
                    all_vals.truncate(7);
                    let got_vals: Vec<ScalarValue> = got
                        .iter()
                        .flat_map(|b| {
                            (0..b.len()).map(|r| b.columns[col].slice_row_typed_scalar(r))
                        })
                        .collect();
                    assert_eq!(got_vals.len(), all_vals.len());
                    for (g, w) in got_vals.iter().zip(all_vals.iter()) {
                        assert_eq!(
                            cmp_scalars(g, w, &key, CmpMode::Sql3vl),
                            Ordering::Equal,
                            "TopK mismatch col={col} desc={desc} nf={nulls_first}: got={got_vals:?} want={all_vals:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn partitioned_topk_distinct_on_and_row_number_merge() {
        let schema = vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Utf8];
        let make_batch = |parts: Vec<i64>, scores: Vec<i64>, tags: &[&str]| {
            let n = parts.len();
            let mut arena = Vec::new();
            let mut views = Vec::with_capacity(n);
            for s in tags {
                let b = s.as_bytes();
                if let Some(inl) = StringView::try_new_inline(b) {
                    views.push(inl);
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(b);
                    views.push(StringView::new_outline(b, 0, off));
                }
            }
            VectorBatch::dense(
                vec![
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(parts)),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(scores)),
                    ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView {
                            views,
                            buffers: if arena.is_empty() {
                                BufferBackingList::Empty
                            } else {
                                BufferBackingList::One(BufferBacking::from_vec(arena))
                            },
                        },
                    ),
                ],
                n,
                0,
            )
        };

        let b1 = make_batch(
            vec![1, 1, 2, 2],
            vec![30, 10, 50, 20],
            &["p1_30_long_payload", "p1_10", "p2_50", "p2_20"],
        );
        let b2 = make_batch(
            vec![1, 2, 3],
            vec![5, 40, 100],
            &["p1_05_best_long_str", "p2_40", "p3_100"],
        );

        let mut w1 = PartitionedTopK::new(
            schema.clone(),
            vec![0],
            vec![SortKey::asc(1)],
            2,
            CmpMode::Sql3vl,
        )
        .unwrap();
        let mut w2 =
            PartitionedTopK::new(schema, vec![0], vec![SortKey::asc(1)], 2, CmpMode::Sql3vl)
                .unwrap();
        w1.push_batch(&b1).unwrap();
        w2.push_batch(&b2).unwrap();
        w1.merge_checked(w2).unwrap();

        let out = w1.finish_with_row_numbers(None).unwrap();
        let mut rows: Vec<(i64, i64, i64)> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| {
                    let ScalarValue::Int64(p) = b.columns[0].slice_row_typed_scalar(r) else {
                        panic!("part");
                    };
                    let ScalarValue::Int64(s) = b.columns[1].slice_row_typed_scalar(r) else {
                        panic!("score");
                    };
                    let ScalarValue::Int64(rn) = b.columns[3].slice_row_typed_scalar(r) else {
                        panic!("rn");
                    };
                    (p, s, rn)
                })
            })
            .collect();
        rows.sort_unstable();
        assert_eq!(
            rows,
            vec![(1, 5, 1), (1, 10, 2), (2, 20, 1), (2, 40, 2), (3, 100, 1),]
        );
    }
}
