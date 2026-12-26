//! Specialized single-integer, single-string, and general 8-byte-salted open-addressed hash tables.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{AggOp, AggregateSpec, CmpMode, SortKey};
use crate::model::columnar::hash::{
    f64_to_sortable_u64, hash_bytes, hash_bytes_long, hash_col_row, hash_i64, hash_inline_words,
    hash_null_key, hash_numeric_decimal128, mix64, sortable_u64_to_f64,
};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    OwnedBatch, ScalarValue, StringView, TrackedBuf, ValidityBitmap, VariantRef, VectorBatch,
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
    extract_i64, extract_i128, extract_variant_framed, prefetch_read, prefetch_write,
    unpack_i64_col, unpack_i128_col,
};
use super::{EMPTY_DIR_U64, EMPTY_GROUP_U32};

#[inline]
pub(super) fn view_slice<'a>(sv: &'a StringView, arena: &'a [u8]) -> &'a [u8] {
    sv.inline_bytes().unwrap_or_else(|| {
        let off = sv.offset().unwrap_or(0) as usize;
        &arena[off..off + sv.len()]
    })
}

const MAX_OUTLINE_ARENA_BYTES: usize = i32::MAX as usize;

#[inline]
fn check_arena_cap(arena_len: usize, add_len: usize) -> Result<u32, EngineError> {
    let Some(end) = arena_len.checked_add(add_len) else {
        return Err(EngineError::OutOfMemory);
    };
    if end > MAX_OUTLINE_ARENA_BYTES {
        return Err(EngineError::OutOfMemory);
    }
    Ok(arena_len as u32)
}

#[inline]
fn intern_arena_view(bytes: &[u8], arena: &mut Vec<u8>) -> Result<StringView, EngineError> {
    if let Some(inline) = StringView::try_new_inline(bytes) {
        return Ok(inline);
    }
    let off = check_arena_cap(arena.len(), bytes.len())?;
    arena.extend_from_slice(bytes);
    Ok(StringView::new_outline(bytes, 0, off))
}

#[inline]
fn single_null_bitmap(len: usize, null_group: Option<u32>) -> Option<ValidityBitmap> {
    let g = null_group?;
    let mut bm = ValidityBitmap::all_valid(len);
    bm.set_null(g as usize);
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
    mut on_entry: impl FnMut(Option<usize>) -> Result<u32, EngineError>,
) -> Result<(), EngineError> {
    let mut dict_map = vec![EMPTY_GROUP_U32; values.len()];
    for i in 0..n {
        let phys = sel.map_or(i, |s| s[i] as usize);
        if !col.is_valid(phys) {
            group_ids.push(on_entry(None)?);
            continue;
        }
        let code = keys.get(phys);
        let g = if dict_map[code] != EMPTY_GROUP_U32 {
            dict_map[code]
        } else {
            let g = on_entry(Some(code))?;
            dict_map[code] = g;
            g
        };
        group_ids.push(g);
    }
    Ok(())
}

fn finalize_agg_batches(
    mut columns: Vec<ColumnVector<'static>>,
    mut aggs: GroupAggStates,
    agg_schema: &[LogicalType],
    raw_len: usize,
) -> Vec<OwnedBatch> {
    if raw_len == 0 {
        return Vec::new();
    }
    if raw_len <= BATCH_SIZE {
        if let Some(v) = aggs.fused_cs.take() {
            let (cnt_col, sum_col) =
                super::state::CountSumF64::into_chunk_cols(&v, agg_schema[1].clone());
            columns.push(cnt_col);
            columns.push(sum_col);
        } else {
            for (agg_col, ty) in aggs.cols.into_iter().zip(agg_schema.iter()) {
                columns.push(agg_col.into_column(ty.clone()));
            }
        }
        return vec![VectorBatch::dense(columns, raw_len, 0)];
    }
    // Chunk and drop one column at a time so full-size key/agg buffers are never held alongside
    // the entire split output simultaneously.
    let total_cols = columns.len() + agg_schema.len();
    let mut out_batches: Vec<OwnedBatch> = Vec::new();
    let mut push_col = |col: ColumnVector<'static>| {
        let parts = split_dense_owned_batch(VectorBatch::dense(vec![col], raw_len, 0));
        if out_batches.is_empty() {
            out_batches = parts;
            for b in &mut out_batches {
                b.columns.reserve(total_cols.saturating_sub(1));
            }
        } else {
            for (dst, mut part) in out_batches.iter_mut().zip(parts) {
                if let Some(c) = part.columns.pop() {
                    dst.columns.push(c);
                }
            }
        }
    };
    for col in columns {
        push_col(col);
    }
    if let Some(mut v) = aggs.fused_cs.take() {
        // Drop unused vector slack capacity before chunking so peak RSS stays bounded.
        v.shrink_to_fit();
        for (dst, chunk) in out_batches.iter_mut().zip(v.chunks(BATCH_SIZE)) {
            let (cnt_col, sum_col) =
                super::state::CountSumF64::into_chunk_cols(chunk, agg_schema[1].clone());
            dst.columns.push(cnt_col);
            dst.columns.push(sum_col);
        }
    } else {
        for (agg_col, ty) in aggs.cols.into_iter().zip(agg_schema.iter()) {
            push_col(agg_col.into_column(ty.clone()));
        }
    }
    out_batches
}

// ============================================================================
// Specialized Int64 / Int32 / Date32 / Timestamp64 Hash Table
// ============================================================================

pub(super) struct Int64AggTable {
    key_col: usize,
    key_type: LogicalType,
    seed: u64,
    slots: Vec<u32>,
    mask: usize,
    null_group: Option<u32>,
    keys: Vec<i64>,
    aggs: GroupAggStates,
}

impl Int64AggTable {
    pub(super) fn with_capacity(
        key_col: usize,
        key_type: LogicalType,
        ops: &[AggOp],
        input_schema: &[LogicalType],
        seed: u64,
        init_cap: usize,
    ) -> Result<Self, EngineError> {
        let cap = init_cap.max(256).next_power_of_two();
        Ok(Self {
            key_col,
            key_type,
            seed,
            slots: vec![EMPTY_GROUP_U32; cap],
            mask: cap - 1,
            null_group: None,
            keys: Vec::new(),
            aggs: GroupAggStates::new_grouped(ops, input_schema)?,
        })
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.slots.capacity() * 4 + self.keys.capacity() * 8 + self.aggs.estimated_bytes()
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

    #[inline(always)]
    fn get_or_insert_with_hash(&mut self, key: i64, hash: u64) -> u32 {
        let mut slot = (hash as usize) & self.mask;
        loop {
            let gid = self.slots[slot];
            if gid == EMPTY_GROUP_U32 {
                let new_g = self.keys.len() as u32;
                self.slots[slot] = new_g;
                self.keys.push(key);
                self.aggs.push_empty_group();
                if self.keys.len() >= (self.slots.len() >> 2) * 3 {
                    self.grow();
                }
                return new_g;
            }
            if self.keys[gid as usize] == key {
                return gid;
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
    ) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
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
            .merge_partial_columns(&batch.columns[2..], sel, group_ids)
    }

    /// `CHUNK = 64` 3-stage software-pipelined MLP probe for flat non-null integer slices:
    /// Stage 1 hashes + prefetches `slots[slot]`, Stage 2 loads `gid` + prefetches `keys[gid]`,
    /// Stage 3 verifies `keys[gid] == k` on fast hit and delegates empty/collision/rehash to
    /// `get_or_insert_with_hash`.
    fn consume_flat_i64_slice<T: Copy>(
        &mut self,
        vals: &[T],
        group_ids: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        const CHUNK: usize = 64;
        let n = vals.len();
        let mut pos = 0usize;
        let plain_hash = !matches!(self.key_type, LogicalType::Timestamp64 { .. })
            && !matches!(self.key_type, LogicalType::Decimal { scale, .. } if scale != 0);
        let mut c_key = [0i64; CHUNK];
        let mut c_hash = [0u64; CHUNK];
        let mut c_slot = [0usize; CHUNK];
        let mut c_gid = [0u32; CHUNK];
        let mut out_g = [0u32; CHUNK];
        let mut retry_j = [0usize; CHUNK];
        let mut retry_gid = [EMPTY_GROUP_U32; CHUNK];

        while pos < n {
            if self.slots.len() < 4096 {
                let end = (pos + CHUNK).min(n);
                for &raw in &vals[pos..end] {
                    let k = to_i64(raw);
                    let h = if plain_hash {
                        hash_i64(k, self.seed)
                    } else {
                        self.hash_key(k)
                    };
                    group_ids.push(self.get_or_insert_with_hash(k, h));
                }
                pos = end;
                continue;
            }
            let clen = (n - pos).min(CHUNK);
            let (mask, seed) = (self.mask, self.seed);
            let slots = self.slots.as_slice();
            if plain_hash {
                for (j, &raw) in vals[pos..pos + clen].iter().enumerate() {
                    let k = to_i64(raw);
                    let h = hash_i64(k, seed);
                    let s = (h as usize) & mask;
                    c_key[j] = k;
                    c_hash[j] = h;
                    c_slot[j] = s;
                    if let Some(p) = slots.get(s) {
                        prefetch_read(p);
                    }
                }
            } else {
                for (j, &raw) in vals[pos..pos + clen].iter().enumerate() {
                    let k = to_i64(raw);
                    let h = self.hash_key(k);
                    let s = (h as usize) & mask;
                    c_key[j] = k;
                    c_hash[j] = h;
                    c_slot[j] = s;
                    if let Some(p) = slots.get(s) {
                        prefetch_read(p);
                    }
                }
            }
            let keys = self.keys.as_slice();
            for j in 0..clen {
                let gid = slots[c_slot[j]];
                c_gid[j] = gid;
                if let Some(p) = keys.get(gid as usize) {
                    prefetch_read(p);
                }
            }
            let mut n_retry = 0usize;
            for j in 0..clen {
                let gid = c_gid[j];
                let k = c_key[j];
                if keys.get(gid as usize).copied() == Some(k) {
                    out_g[j] = gid;
                } else {
                    let gid2 = if gid != EMPTY_GROUP_U32 {
                        let g2 = slots[(c_slot[j] + 1) & mask];
                        if let Some(p) = keys.get(g2 as usize) {
                            prefetch_read(p);
                        }
                        g2
                    } else {
                        EMPTY_GROUP_U32
                    };
                    retry_j[n_retry] = j;
                    retry_gid[n_retry] = gid2;
                    n_retry += 1;
                }
            }
            for r in 0..n_retry {
                let j = retry_j[r];
                let gid2 = retry_gid[r];
                let k = c_key[j];
                out_g[j] = if self.keys.get(gid2 as usize).copied() == Some(k) {
                    gid2
                } else {
                    self.get_or_insert_with_hash(k, c_hash[j])
                };
            }
            group_ids.extend_from_slice(&out_g[..clen]);
            pos += clen;
        }
    }

    #[inline(never)]
    pub(super) fn consume_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }
        group_ids.clear();
        group_ids.reserve(n);
        let col = &batch.columns[self.key_col];
        let sel = batch.sel.as_deref();

        if let ColumnData::Dictionary { keys, values } = &col.data {
            consume_dict_col(col, keys, values, sel, n, group_ids, |code| {
                Ok(match code {
                    Some(c) if !col_row_is_null(values, c) => {
                        self.get_or_insert(extract_i64(values, c).unwrap_or(0))
                    }
                    _ => self.get_or_insert_null(),
                })
            })?;
            return self.aggs.update_batch(batch, group_ids);
        }

        if sel.is_none() && col.is_fast_all_valid() {
            match &col.data {
                ColumnData::FlatI64(vals) => {
                    self.consume_flat_i64_slice(&vals[..n], group_ids, |x| x);
                    return self.aggs.update_batch(batch, group_ids);
                }
                ColumnData::FlatI32(vals) => {
                    self.consume_flat_i64_slice(&vals[..n], group_ids, i64::from);
                    return self.aggs.update_batch(batch, group_ids);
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
        self.aggs.update_batch(batch, group_ids)
    }

    fn update_fused_cs_vals(&mut self, vals: &[f64], null_vals: &[u16], group_ids: &[u32]) {
        const CS_HAS_BIT: u64 = 1u64 << 63;
        let dst = self
            .aggs
            .fused_cs
            .as_mut()
            .expect("compact path requires fused CountSumF64");
        let n = vals.len();
        if null_vals.is_empty() {
            if dst.len() > 4096 {
                const PREFETCH_DIST: usize = 32;
                let lim = dst.len();
                let main_n = n.saturating_sub(PREFETCH_DIST);
                for i in 0..main_n {
                    let pg = group_ids[i + PREFETCH_DIST] as usize;
                    if pg < lim {
                        prefetch_write(&dst[pg]);
                    }
                    let e = &mut dst[group_ids[i] as usize];
                    e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                    e.sum += vals[i];
                }
                for i in main_n..n {
                    let e = &mut dst[group_ids[i] as usize];
                    e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                    e.sum += vals[i];
                }
            } else {
                for i in 0..n {
                    let e = &mut dst[group_ids[i] as usize];
                    e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                    e.sum += vals[i];
                }
            }
            return;
        }
        let mut nv = 0usize;
        for i in 0..n {
            let e = &mut dst[group_ids[i] as usize];
            if nv < null_vals.len() && null_vals[nv] as usize == i {
                e.count_and_has += 1;
                nv += 1;
            } else {
                e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                e.sum += vals[i];
            }
        }
    }

    pub(super) fn consume_compact_int_f64<T: Copy>(
        &mut self,
        keys: &[T],
        vals: &[f64],
        null_vals: &[u16],
        group_ids: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        if keys.is_empty() {
            return;
        }
        group_ids.clear();
        group_ids.reserve(keys.len());
        self.consume_flat_i64_slice(keys, group_ids, to_i64);
        self.update_fused_cs_vals(vals, null_vals, group_ids);
    }

    pub(super) fn consume_compact_null_keys_f64(&mut self, count: u64, sum: f64, has_sum: bool) {
        const CS_HAS_BIT: u64 = 1u64 << 63;
        if count == 0 {
            return;
        }
        let g = self.get_or_insert_null() as usize;
        let dst = self
            .aggs
            .fused_cs
            .as_mut()
            .expect("compact path requires fused CountSumF64");
        let e = &mut dst[g];
        e.count_and_has = e.count_and_has.wrapping_add(count);
        if has_sum {
            e.count_and_has |= CS_HAS_BIT;
            e.sum += sum;
        }
    }

    fn build_key_col(&mut self) -> ColumnVector<'static> {
        let keys = core::mem::take(&mut self.keys);
        let key_bm = single_null_bitmap(keys.len(), self.null_group);
        match self.key_type.clone() {
            LogicalType::Int32 | LogicalType::Date32 => ColumnVector::with_validity(
                self.key_type.clone(),
                ColumnData::FlatI32(keys.into_iter().map(|v| v as i32).collect()),
                key_bm,
            ),
            other => ColumnVector::with_validity(other, ColumnData::FlatI64(keys), key_bm),
        }
    }
}

macro_rules! impl_single_key_common {
    ($ty:ty, $empty_key:expr, $empty_slot:expr, $is_empty:expr, $make_slot:expr, $hash_stored:ident) => {
        impl $ty {
            #[inline]
            pub(super) fn num_groups(&self) -> usize {
                self.keys.len()
            }

            fn grow(&mut self) {
                const CHUNK: usize = 64;
                let new_cap = (self.slots.len() * 2).max(256);
                let new_mask = new_cap - 1;
                // Drop old slot table before allocating the resized one to avoid peak-doubling RSS.
                self.slots = Vec::new();
                let mut new_slots = vec![$empty_slot; new_cap];
                let null_gid = self.null_group;
                let n = self.keys.len();
                if new_cap < 4096 {
                    for (gid, &k) in self.keys.iter().enumerate() {
                        if null_gid == Some(gid as u32) {
                            continue;
                        }
                        let h = self.$hash_stored(k);
                        let mut slot = (h as usize) & new_mask;
                        while !($is_empty)(new_slots[slot]) {
                            slot = (slot + 1) & new_mask;
                        }
                        new_slots[slot] = ($make_slot)(h, gid as u32);
                    }
                } else {
                    let mut c_hash = [0u64; CHUNK];
                    let mut c_slot = [0usize; CHUNK];
                    let mut pos = 0usize;
                    while pos < n {
                        let clen = (n - pos).min(CHUNK);
                        for (j, &k) in self.keys[pos..pos + clen].iter().enumerate() {
                            let h = self.$hash_stored(k);
                            let s = (h as usize) & new_mask;
                            c_hash[j] = h;
                            c_slot[j] = s;
                            if let Some(p) = new_slots.get(s) {
                                prefetch_write(p);
                            }
                        }
                        for j in 0..clen {
                            let gid = (pos + j) as u32;
                            if null_gid == Some(gid) {
                                continue;
                            }
                            let mut slot = c_slot[j];
                            while !($is_empty)(new_slots[slot]) {
                                slot = (slot + 1) & new_mask;
                            }
                            new_slots[slot] = ($make_slot)(c_hash[j], gid);
                        }
                        pos += clen;
                    }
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
                self.keys.push($empty_key);
                self.aggs.push_empty_group();
                self.null_group = Some(g);
                g
            }

            pub(super) fn into_partial_batch(mut self) -> Option<OwnedBatch> {
                let n = self.keys.len();
                if n == 0 {
                    return None;
                }
                let null_gid = self.null_group;
                let hashes: Vec<u64> = self
                    .keys
                    .iter()
                    .enumerate()
                    .map(|(gid, &k)| {
                        if null_gid == Some(gid as u32) {
                            hash_null_key(self.seed)
                        } else {
                            self.$hash_stored(k)
                        }
                    })
                    .collect();
                self.slots = Vec::new();
                let key_col = self.build_key_col();
                Some(build_partial_batch(hashes, vec![key_col], self.aggs, n))
            }

            pub(super) fn into_batches(mut self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
                let n = self.keys.len();
                if n == 0 {
                    return Vec::new();
                }
                self.slots = Vec::new();
                let key_col = self.build_key_col();
                finalize_agg_batches(vec![key_col], self.aggs, &out_schema[1..], n)
            }
        }
    };
}

impl_single_key_common!(
    Int64AggTable,
    0i64,
    EMPTY_GROUP_U32,
    |s: u32| s == EMPTY_GROUP_U32,
    |_, gid| gid,
    hash_key
);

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
        if self.is_null_at(gid) != row_null {
            return false;
        }
        if row_null {
            return true;
        }
        match self {
            Self::I64(v, _) => v[gid] == extract_fixed64_key(col, row),
            Self::I128(v, _) => v[gid] == extract_i128(col, row).unwrap_or(0),
            Self::Bytes(views, _, false) => {
                let stored = views[gid];
                if let ColumnData::StringView {
                    views: src_views,
                    buffers,
                } = &col.data
                {
                    let cand = src_views[row];
                    return stored.head_u64() == cand.head_u64()
                        && if stored.is_inline() {
                            stored.raw_tail() == cand.raw_tail()
                        } else {
                            let off = stored.offset().unwrap_or(0) as usize;
                            str_arena[off + 4..off + stored.len()] == cand.as_bytes(buffers)[4..]
                        };
                }
                view_slice(&stored, str_arena) == extract_bytes(col, row).unwrap_or(&[])
            }
            Self::Bytes(views, _, true) => {
                let Some(va) = decode_variant_framed(view_slice(&views[gid], str_arena))
                    .and_then(|(m, v)| VariantRef::decode(m, v))
                else {
                    return false;
                };
                col.variant_ref_at(row)
                    .is_some_and(|r| va.cmp_jq_total(&r) == Ordering::Equal)
            }
            Self::Nested(views, _) => decode_scalar_slice(view_slice(&views[gid], str_arena))
                .is_ok_and(|stored| {
                    cmp_scalars(
                        &stored,
                        &col.slice_row_typed_scalar(row),
                        &SortKey::asc(0),
                        CmpMode::JqTotalOrder,
                    ) == Ordering::Equal
                }),
            Self::Null(_) => true,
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

    fn push_from_batch(
        &mut self,
        col: &ColumnVector<'_>,
        row: usize,
        str_arena: &mut Vec<u8>,
    ) -> Result<(), EngineError> {
        if col_row_is_null(col, row) {
            self.push_null();
            return Ok(());
        }
        match self {
            Self::I64(v, n) => {
                n.push(0);
                v.push(extract_fixed64_key(col, row));
            }
            Self::I128(v, n) => {
                n.push(0);
                v.push(extract_i128(col, row).unwrap_or(0));
            }
            Self::Bytes(views, n, is_var) => {
                let sv = if *is_var {
                    intern_arena_view(
                        &extract_variant_framed(col, row).unwrap_or_default(),
                        str_arena,
                    )?
                } else {
                    intern_arena_view(extract_bytes(col, row).unwrap_or(&[]), str_arena)?
                };
                n.push(0);
                views.push(sv);
            }
            Self::Nested(views, n) => {
                let mut buf = Vec::new();
                let _ = encode_scalar_into(&mut buf, &col.slice_row_typed_scalar(row));
                let sv = intern_arena_view(&buf, str_arena)?;
                n.push(0);
                views.push(sv);
            }
            Self::Null(cnt) => *cnt += 1,
        }
        Ok(())
    }

    fn into_column(
        self,
        ty: LogicalType,
        str_arena: &[u8],
        shared_arena: Option<&BufferBacking<'static>>,
    ) -> ColumnVector<'static> {
        match self {
            Self::I64(v, n) => {
                let bm = ValidityBitmap::from_byte_flags(&n, false);
                if matches!(ty, LogicalType::Float64) {
                    ColumnVector::with_validity(
                        ty,
                        ColumnData::FlatF64(
                            v.into_iter()
                                .map(|x| sortable_u64_to_f64(x as u64))
                                .collect(),
                        ),
                        bm,
                    )
                } else {
                    unpack_i64_col(ty, v, bm)
                }
            }
            Self::I128(v, n) => unpack_i128_col(ty, v, ValidityBitmap::from_byte_flags(&n, false)),
            Self::Bytes(views, n, false) => {
                let buffers = match shared_arena {
                    Some(buf) => BufferBackingList::One(buf.clone()),
                    None => BufferBackingList::Empty,
                };
                ColumnVector::with_validity(
                    ty,
                    ColumnData::StringView { views, buffers },
                    ValidityBitmap::from_byte_flags(&n, false),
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
                col.set_arrow_validity(ValidityBitmap::from_byte_flags(&n, false));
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
    pub(super) fn with_capacity(
        key_cols_idx: &[usize],
        input_schema: &[LogicalType],
        ops: &[AggOp],
        seed: u64,
        init_cap: usize,
    ) -> Result<Self, EngineError> {
        let cap = init_cap.max(256).next_power_of_two();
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
            aggs: GroupAggStates::new_grouped(ops, input_schema)?,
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
        // Drop old directory before allocating the resized one to avoid peak-doubling RSS.
        self.dir = Vec::new();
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
        push: impl FnOnce(&[usize], &mut [KeyArenaCol], &mut Vec<u8>) -> Result<(), EngineError>,
    ) -> Result<u32, EngineError> {
        if self.hashes.len() + 1 >= (self.dir.len() >> 2) * 3 {
            self.grow();
        }
        let salt = (hash >> 48) & 0x7fff;
        let mut slot = (hash as usize) & self.mask;
        loop {
            let entry = self.dir[slot];
            if entry == EMPTY_DIR_U64 {
                push(&self.key_cols_idx, &mut self.key_arena, &mut self.str_arena)?;
                let gid = self.hashes.len() as u32;
                self.dir[slot] = make_dir_entry(hash, gid);
                self.hashes.push(hash);
                self.aggs.push_empty_group();
                return Ok(gid);
            }
            if (entry >> 48) == salt {
                let gid = (entry & 0xffff_ffff) as usize;
                if self.hashes[gid] == hash
                    && eq(&self.key_cols_idx, &self.key_arena, &self.str_arena, gid)
                {
                    return Ok(gid as u32);
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    fn is_plain_i64_key_type(ty: &LogicalType) -> bool {
        matches!(
            ty,
            LogicalType::Int64
                | LogicalType::Int32
                | LogicalType::Date32
                | LogicalType::Decimal { scale: 0, .. }
        )
    }

    fn consume_flat_two_int_keys<T0: Copy, T1: Copy>(
        &mut self,
        a: &[T0],
        b: &[T1],
        to0: impl Fn(T0) -> i64 + Copy,
        to1: impl Fn(T1) -> i64 + Copy,
        group_ids: &mut Vec<u32>,
    ) {
        let seed = self.seed;
        for (&raw0, &raw1) in a.iter().zip(b) {
            let k0 = to0(raw0);
            let k1 = to1(raw1);
            let h0 = hash_i64(k0, seed);
            let h1 = hash_i64(k1, seed);
            let h = mix64(
                mix64(seed ^ h0.wrapping_add(0x9e37_79b9_7f4a_7c15))
                    ^ h1.wrapping_add(0x9e37_79b9_7f4a_7c15),
            );
            if self.hashes.len() + 1 >= (self.dir.len() >> 2) * 3 {
                self.grow();
            }
            let salt = (h >> 48) & 0x7fff;
            let mut slot = (h as usize) & self.mask;
            let gid = loop {
                let entry = self.dir[slot];
                if entry == EMPTY_DIR_U64 {
                    let new_g = self.hashes.len() as u32;
                    let [ka0, ka1] = self.key_arena.as_mut_slice() else {
                        unreachable!()
                    };
                    if let (KeyArenaCol::I64(v0, n0), KeyArenaCol::I64(v1, n1)) = (ka0, ka1) {
                        v0.push(k0);
                        n0.push(0);
                        v1.push(k1);
                        n1.push(0);
                    }
                    self.dir[slot] = make_dir_entry(h, new_g);
                    self.hashes.push(h);
                    self.aggs.push_empty_group();
                    break new_g;
                }
                if (entry >> 48) == salt {
                    let g = (entry & 0xffff_ffff) as usize;
                    if self.hashes[g] == h
                        && let [KeyArenaCol::I64(v0, n0), KeyArenaCol::I64(v1, n1)] =
                            self.key_arena.as_slice()
                        && n0[g] == 0
                        && n1[g] == 0
                        && v0[g] == k0
                        && v1[g] == k1
                    {
                        break g as u32;
                    }
                }
                slot = (slot + 1) & self.mask;
            };
            group_ids.push(gid);
        }
    }

    #[inline(never)]
    pub(super) fn consume_batch_with_hashes(
        &mut self,
        batch: &VectorBatch<'_>,
        pre_hashes: Option<&[u64]>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }
        group_ids.clear();
        group_ids.reserve(n);
        let sel = batch.sel.as_deref();

        if pre_hashes.is_none()
            && sel.is_none()
            && self.key_cols_idx.len() == 2
            && Self::is_plain_i64_key_type(&self.key_types[0])
            && Self::is_plain_i64_key_type(&self.key_types[1])
            && matches!(
                self.key_arena.as_slice(),
                [KeyArenaCol::I64(..), KeyArenaCol::I64(..)]
            )
        {
            let c0 = &batch.columns[self.key_cols_idx[0]];
            let c1 = &batch.columns[self.key_cols_idx[1]];
            if c0.is_fast_all_valid() && c1.is_fast_all_valid() {
                match (&c0.data, &c1.data) {
                    (ColumnData::FlatI64(a), ColumnData::FlatI64(b)) => {
                        self.consume_flat_two_int_keys(&a[..n], &b[..n], |x| x, |x| x, group_ids);
                        return self.aggs.update_batch(batch, group_ids);
                    }
                    (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) => {
                        self.consume_flat_two_int_keys(
                            &a[..n],
                            &b[..n],
                            i64::from,
                            i64::from,
                            group_ids,
                        );
                        return self.aggs.update_batch(batch, group_ids);
                    }
                    (ColumnData::FlatI64(a), ColumnData::FlatI32(b)) => {
                        self.consume_flat_two_int_keys(
                            &a[..n],
                            &b[..n],
                            |x| x,
                            i64::from,
                            group_ids,
                        );
                        return self.aggs.update_batch(batch, group_ids);
                    }
                    (ColumnData::FlatI32(a), ColumnData::FlatI64(b)) => {
                        self.consume_flat_two_int_keys(
                            &a[..n],
                            &b[..n],
                            i64::from,
                            |x| x,
                            group_ids,
                        );
                        return self.aggs.update_batch(batch, group_ids);
                    }
                    _ => {}
                }
            }
        }

        if pre_hashes.is_none()
            && self.key_cols_idx.len() == 1
            && let ColumnData::Dictionary { keys, values } =
                &batch.columns[self.key_cols_idx[0]].data
        {
            let col = &batch.columns[self.key_cols_idx[0]];
            let mut null_gid: Option<u32> = None;
            consume_dict_col(col, keys, values, sel, n, group_ids, |code| match code {
                None => {
                    if let Some(g) = null_gid {
                        Ok(g)
                    } else {
                        let g = self.get_or_insert_with(
                            hash_null_key(self.seed),
                            |_, ka, _, gid| ka[0].is_null_at(gid),
                            |_, ka, _| {
                                ka[0].push_null();
                                Ok(())
                            },
                        )?;
                        null_gid = Some(g);
                        Ok(g)
                    }
                }
                Some(c) => {
                    let h = hash_col_row(values, c, self.seed);
                    self.get_or_insert_with(
                        h,
                        |_, ka, arena, gid| ka[0].eq_batch_row(gid, values, c, arena),
                        |_, ka, arena| ka[0].push_from_batch(values, c, arena),
                    )
                }
            })?;
            return self.aggs.update_batch(batch, group_ids);
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let h = pre_hashes.map_or_else(
                || hash_batch_key_cols(batch, phys, &self.key_cols_idx, self.seed),
                |hs| hs[i],
            );
            let g = self.get_or_insert_with(
                h,
                |key_cols_idx, ka, arena, gid| {
                    key_cols_idx.iter().enumerate().all(|(k_i, &c_idx)| {
                        ka[k_i].eq_batch_row(gid, &batch.columns[c_idx], phys, arena)
                    })
                },
                |key_cols_idx, ka, arena| {
                    for (k_i, &c_idx) in key_cols_idx.iter().enumerate() {
                        ka[k_i].push_from_batch(&batch.columns[c_idx], phys, arena)?;
                    }
                    Ok(())
                },
            )?;
            group_ids.push(g);
        }
        self.aggs.update_batch(batch, group_ids)
    }

    pub(super) fn merge_partial_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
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
                        kc.push_from_batch(&batch.columns[1 + k_i], phys, arena)?;
                    }
                    Ok(())
                },
            )?;
            group_ids.push(g);
        }
        self.aggs
            .merge_partial_columns(&batch.columns[1 + n_keys..], sel, group_ids)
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
        drop(self.dir);
        drop(self.hashes);
        let n_keys = self.key_arena.len();
        let key_cols = Self::build_key_cols(self.key_arena, self.key_types, &self.str_arena);
        drop(self.str_arena);
        finalize_agg_batches(key_cols, self.aggs, &out_schema[n_keys..], n)
    }
}

// ============================================================================
// Specialized Single-Key StringView Hash Table (8-byte salted slots + dense keys)
// ============================================================================

#[derive(Clone, Copy)]
#[repr(C)]
struct StrSlot {
    hash_hi: u32,
    gid: u32,
}

impl StrSlot {
    const EMPTY: Self = Self {
        hash_hi: 0,
        gid: EMPTY_GROUP_U32,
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
    str_arena: Vec<u8>,
    dict_cache: Vec<u32>,
    dict_touched: Vec<u16>,
    aggs: GroupAggStates,
}

#[inline(always)]
fn eq_outline_arena(arena: &[u8], off: usize, cand_bytes: &[u8]) -> bool {
    let len = cand_bytes.len();
    if len <= 16 {
        let a = &arena[off..off + len];
        let s = len - 8;
        u64::from_le_bytes(a[4..12].try_into().unwrap())
            == u64::from_le_bytes(cand_bytes[4..12].try_into().unwrap())
            && u64::from_le_bytes(a[s..len].try_into().unwrap())
                == u64::from_le_bytes(cand_bytes[s..len].try_into().unwrap())
    } else {
        arena[off + 4..off + len] == cand_bytes[4..]
    }
}

impl StringAggTable {
    pub(super) fn with_capacity(
        key_col: usize,
        key_type: LogicalType,
        ops: &[AggOp],
        input_schema: &[LogicalType],
        seed: u64,
        init_cap: usize,
    ) -> Result<Self, EngineError> {
        let cap = init_cap.max(256).next_power_of_two();
        Ok(Self {
            key_col,
            key_type,
            seed,
            slots: vec![StrSlot::EMPTY; cap],
            mask: cap - 1,
            null_group: None,
            keys: Vec::new(),
            str_arena: Vec::new(),
            dict_cache: Vec::new(),
            dict_touched: Vec::new(),
            aggs: GroupAggStates::new_grouped(ops, input_schema)?,
        })
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.slots.capacity() * core::mem::size_of::<StrSlot>()
            + self.keys.capacity() * 16
            + self.str_arena.capacity()
            + self.dict_cache.capacity() * 4
            + self.dict_touched.capacity() * 2
            + self.aggs.estimated_bytes()
    }

    #[inline(always)]
    fn hash_stored_view(&self, sv: StringView) -> u64 {
        if sv.is_inline() {
            let (lo, hi) = sv.words_u64();
            hash_inline_words(lo, hi, self.seed)
        } else {
            hash_bytes_long(view_slice(&sv, &self.str_arena), self.seed)
        }
    }

    #[inline(always)]
    fn get_or_insert_inline(&mut self, cand: StringView, hash: u64) -> u32 {
        let (cand_lo, cand_hi) = cand.words_u64();
        let hash_hi = (hash >> 32) as u32;
        let mut slot = (hash as usize) & self.mask;
        loop {
            let entry = self.slots[slot];
            if entry.gid == EMPTY_GROUP_U32 {
                let new_g = self.keys.len() as u32;
                self.slots[slot] = StrSlot {
                    hash_hi,
                    gid: new_g,
                };
                self.keys.push(cand);
                self.aggs.push_empty_group();
                if self.keys.len() >= (self.slots.len() >> 2) * 3 {
                    self.grow();
                }
                return new_g;
            }
            if entry.hash_hi == hash_hi
                && self.keys[entry.gid as usize].words_u64() == (cand_lo, cand_hi)
            {
                return entry.gid;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get_or_insert_outline(
        &mut self,
        cand_head: u64,
        cand_bytes: &[u8],
        hash: u64,
    ) -> Result<u32, EngineError> {
        let mut slot = (hash as usize) & self.mask;
        let hash_hi = (hash >> 32) as u32;
        loop {
            let entry = self.slots[slot];
            if entry.gid == EMPTY_GROUP_U32 {
                let off = check_arena_cap(self.str_arena.len(), cand_bytes.len())?;
                let new_g = self.keys.len() as u32;
                self.str_arena.extend_from_slice(cand_bytes);
                let stored = StringView::new_outline(cand_bytes, 0, off);
                self.slots[slot] = StrSlot {
                    hash_hi,
                    gid: new_g,
                };
                self.keys.push(stored);
                self.aggs.push_empty_group();
                if self.keys.len() >= (self.slots.len() >> 2) * 3 {
                    self.grow();
                }
                return Ok(new_g);
            }
            if entry.hash_hi == hash_hi {
                let view = self.keys[entry.gid as usize];
                if view.head_u64() == cand_head {
                    let off = view.offset().unwrap_or(0) as usize;
                    if eq_outline_arena(&self.str_arena, off, cand_bytes) {
                        return Ok(entry.gid);
                    }
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get_or_insert_view(
        &mut self,
        sv: StringView,
        bufs: &[BufferBacking<'_>],
    ) -> Result<u32, EngineError> {
        if sv.is_inline() {
            let (lo, hi) = sv.words_u64();
            Ok(self.get_or_insert_inline(sv, hash_inline_words(lo, hi, self.seed)))
        } else {
            let b = sv.as_bytes(bufs);
            self.get_or_insert_outline(sv.head_u64(), b, hash_bytes_long(b, self.seed))
        }
    }

    #[inline(always)]
    fn get_or_insert_bytes(&mut self, bytes: &[u8], hash: u64) -> Result<u32, EngineError> {
        if let Some(inline) = StringView::try_new_inline(bytes) {
            Ok(self.get_or_insert_inline(inline, hash))
        } else {
            let p = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.get_or_insert_outline((bytes.len() as u64) | ((p as u64) << 32), bytes, hash)
        }
    }

    /// `CHUNK = 64` 3-stage software-pipelined MLP probe for dense `StringView` columns:
    /// Stage 1 hashes + prefetches `slots[slot]`, Stage 2 walks linear-probe slots in-line +
    /// prefetches `keys[gid]`, Stage 3 verifies inline hits and prefetches `str_arena[off]` for
    /// outline candidates before verifying arena bytes, delegating inserts/collisions to scalar.
    #[inline(never)]
    fn probe_string_views_mlp(
        &mut self,
        col: &ColumnVector<'_>,
        views: &[StringView],
        buffers: &[BufferBacking<'_>],
        pre_hashes: Option<&[u64]>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        const CHUNK: usize = 64;
        let n = views.len();
        let all_valid = col.is_fast_all_valid();
        let single_buf = (buffers.len() == 1).then(|| buffers[0].as_slice());
        let outline_bytes = |sv: StringView| -> &[u8] {
            let off = sv.offset().unwrap_or(0) as usize;
            let buf = match single_buf {
                Some(b0) => b0,
                None => buffers[sv.buf_idx().unwrap_or(0) as usize].as_slice(),
            };
            &buf[off..off + sv.len()]
        };
        let mut pos = 0usize;
        let mut c_hash = [0u64; CHUNK];
        let mut c_slot = [0usize; CHUNK];
        let mut c_entry = [StrSlot::EMPTY; CHUNK];
        let mut c_null = [false; CHUNK];
        let mut out_g = [0u32; CHUNK];
        let mut outline_chk = [(0usize, 0u32, 0usize); CHUNK];
        let mut retry = [0usize; CHUNK];

        while pos < n {
            if self.slots.len() < 4096 {
                let end = (pos + CHUNK).min(n);
                for i in pos..end {
                    let g = if !all_valid && !col.is_valid(i) {
                        self.get_or_insert_null()
                    } else {
                        let sv = views[i];
                        if sv.is_inline() {
                            let h = match pre_hashes {
                                Some(hs) => hs[i],
                                None => {
                                    let (lo, hi) = sv.words_u64();
                                    hash_inline_words(lo, hi, self.seed)
                                }
                            };
                            self.get_or_insert_inline(sv, h)
                        } else {
                            let b = outline_bytes(sv);
                            let h = match pre_hashes {
                                Some(hs) => hs[i],
                                None => hash_bytes_long(b, self.seed),
                            };
                            self.get_or_insert_outline(sv.head_u64(), b, h)?
                        }
                    };
                    group_ids.push(g);
                }
                pos = end;
                continue;
            }
            let clen = (n - pos).min(CHUNK);
            let (mask, seed) = (self.mask, self.seed);
            let slots = self.slots.as_slice();
            let chunk_views = &views[pos..pos + clen];
            let mut any_null = false;

            if all_valid && let Some(hs) = pre_hashes {
                let ch = &hs[pos..pos + clen];
                for j in 0..clen {
                    let h = ch[j];
                    let s = (h as usize) & mask;
                    c_hash[j] = h;
                    c_slot[j] = s;
                    if let Some(p) = slots.get(s) {
                        prefetch_read(p);
                    }
                }
            } else {
                for j in 0..clen {
                    let idx = pos + j;
                    if !all_valid && !col.is_valid(idx) {
                        any_null = true;
                        c_null[j] = true;
                        c_hash[j] = 0;
                        c_slot[j] = 0;
                        continue;
                    }
                    if !all_valid {
                        c_null[j] = false;
                    }
                    let sv = chunk_views[j];
                    let h = if let Some(hs) = pre_hashes {
                        hs[idx]
                    } else if sv.is_inline() {
                        let (lo, hi) = sv.words_u64();
                        hash_inline_words(lo, hi, seed)
                    } else {
                        hash_bytes_long(outline_bytes(sv), seed)
                    };
                    let s = (h as usize) & mask;
                    c_hash[j] = h;
                    c_slot[j] = s;
                    if let Some(p) = slots.get(s) {
                        prefetch_read(p);
                    }
                }
            }
            let keys = self.keys.as_slice();
            for j in 0..clen {
                if any_null && c_null[j] {
                    c_entry[j] = StrSlot::EMPTY;
                    continue;
                }
                let want_hi = (c_hash[j] >> 32) as u32;
                let mut s = c_slot[j];
                let mut entry = slots[s];
                while entry.gid != EMPTY_GROUP_U32 && entry.hash_hi != want_hi {
                    s = (s + 1) & mask;
                    entry = slots[s];
                }
                c_entry[j] = entry;
                if entry.gid != EMPTY_GROUP_U32
                    && let Some(p) = keys.get(entry.gid as usize)
                {
                    prefetch_read(p);
                }
            }
            let str_arena = self.str_arena.as_slice();
            let mut n_outline = 0usize;
            let mut n_retry = 0usize;
            for j in 0..clen {
                if any_null && c_null[j] {
                    retry[n_retry] = j;
                    n_retry += 1;
                    continue;
                }
                let entry = c_entry[j];
                if entry.gid != EMPTY_GROUP_U32 {
                    let sv = chunk_views[j];
                    let stored = keys[entry.gid as usize];
                    if sv.is_inline() {
                        if stored.words_u64() == sv.words_u64() {
                            out_g[j] = entry.gid;
                            continue;
                        }
                    } else if stored.head_u64() == sv.head_u64() {
                        let off = stored.offset().unwrap_or(0) as usize;
                        if let Some(p) = str_arena.get(off) {
                            prefetch_read(p);
                        }
                        outline_chk[n_outline] = (j, entry.gid, off);
                        n_outline += 1;
                        continue;
                    }
                }
                retry[n_retry] = j;
                n_retry += 1;
            }
            for &(j, gid, off) in &outline_chk[..n_outline] {
                if eq_outline_arena(str_arena, off, outline_bytes(chunk_views[j])) {
                    out_g[j] = gid;
                } else {
                    retry[n_retry] = j;
                    n_retry += 1;
                }
            }
            for &j in &retry[..n_retry] {
                out_g[j] = if any_null && c_null[j] {
                    self.get_or_insert_null()
                } else {
                    let sv = chunk_views[j];
                    let h = c_hash[j];
                    if sv.is_inline() {
                        self.get_or_insert_inline(sv, h)
                    } else {
                        self.get_or_insert_outline(sv.head_u64(), outline_bytes(sv), h)?
                    }
                };
            }
            group_ids.extend_from_slice(&out_g[..clen]);
            pos += clen;
        }
        Ok(())
    }

    #[inline(never)]
    pub(super) fn consume_batch_with_hashes(
        &mut self,
        batch: &VectorBatch<'_>,
        pre_hashes: Option<&[u64]>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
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
                && views.len() <= 65_536
            {
                let dict_len = views.len();
                let mut code_to_gid = core::mem::take(&mut self.dict_cache);
                if code_to_gid.len() < dict_len {
                    code_to_gid.resize(dict_len, EMPTY_GROUP_U32);
                }
                let mut touched = core::mem::take(&mut self.dict_touched);
                touched.clear();
                let track = dict_len > 2048;
                let res: Result<(), EngineError> = (|| {
                    for i in 0..n {
                        let c = keys.get(i);
                        let mut gid = code_to_gid[c];
                        if gid == EMPTY_GROUP_U32 {
                            gid = self.get_or_insert_view(views[c], buffers)?;
                            code_to_gid[c] = gid;
                            if track {
                                touched.push(c as u16);
                            }
                        }
                        group_ids.push(gid);
                    }
                    Ok(())
                })();
                if track {
                    for &c in &touched {
                        code_to_gid[c as usize] = EMPTY_GROUP_U32;
                    }
                } else {
                    code_to_gid[..dict_len].fill(EMPTY_GROUP_U32);
                }
                self.dict_touched = touched;
                self.dict_cache = code_to_gid;
                res?;
                return self.aggs.update_batch(batch, group_ids);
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
                _ => Ok(self.get_or_insert_null()),
            })?;
            return self.aggs.update_batch(batch, group_ids);
        }

        if sel.is_none()
            && let ColumnData::StringView { views, buffers } = &col.data
        {
            self.probe_string_views_mlp(
                col,
                &views[..n],
                buffers,
                pre_hashes.map(|hs| &hs[..n]),
                group_ids,
            )?;
            return self.aggs.update_batch(batch, group_ids);
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let g = if col_row_is_null(col, phys) {
                self.get_or_insert_null()
            } else if let ColumnData::StringView { views, buffers } = &col.data {
                self.get_or_insert_view(views[phys], buffers)?
            } else {
                let b = extract_bytes(col, phys).unwrap_or(&[]);
                self.get_or_insert_bytes(b, hash_bytes(b, self.seed))?
            };
            group_ids.push(g);
        }
        self.aggs.update_batch(batch, group_ids)
    }

    pub(super) fn merge_partial_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }
        group_ids.clear();
        group_ids.reserve(n);
        let sel = batch.sel.as_deref();
        let ColumnData::FlatU64(hashes) = &batch.columns[0].data else {
            unreachable!("partial batch column 0 must be FlatU64 hashes");
        };
        let key_col = &batch.columns[1];
        if sel.is_none()
            && let ColumnData::StringView { views, buffers } = &key_col.data
        {
            self.probe_string_views_mlp(
                key_col,
                &views[..n],
                buffers.as_slice(),
                Some(&hashes[..n]),
                group_ids,
            )?;
            return self
                .aggs
                .merge_partial_columns(&batch.columns[2..], None, group_ids);
        }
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
                    self.get_or_insert_outline(sv.head_u64(), sv.as_bytes(buffers.as_slice()), h)?
                }
            } else {
                self.get_or_insert_bytes(extract_bytes(key_col, phys).unwrap_or(&[]), h)?
            };
            group_ids.push(g);
        }
        self.aggs
            .merge_partial_columns(&batch.columns[2..], sel, group_ids)
    }

    /// Consumes a compact single-buffer packed string + `f64` slab directly into this hash table
    /// using a `CHUNK = 64` 3-stage software-pipelined MLP probe.
    ///
    /// Record wire format:
    /// - `tag` bit 7 (`0x80`): `1` = NULL `f64` value (no 8-byte payload), `0` = non-null `f64`
    ///   (8 little-endian bytes follow `tag`).
    /// - `tag & 0x7f`: `0..=125` = non-null string of that length, `126` = `u32` LE length follows,
    ///   `127` = NULL key.
    #[inline(never)]
    pub(super) fn consume_compact_str_f64(
        &mut self,
        data: &[u8],
        rows: usize,
    ) -> Result<(), EngineError> {
        const CHUNK: usize = 64;
        const CS_HAS_BIT: u64 = 1u64 << 63;
        const TAG_LONG: u8 = 126;
        const TAG_NULL: u8 = 127;

        if rows == 0 {
            return Ok(());
        }
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut c_off = [0usize; CHUNK];
        let mut c_len = [0usize; CHUNK];
        let mut c_null_key = [false; CHUNK];
        let mut c_null_val = [false; CHUNK];
        let mut c_val = [0.0f64; CHUNK];
        let mut c_inline = [StringView::EMPTY; CHUNK];
        let mut c_head = [0u64; CHUNK];
        let mut c_hash = [0u64; CHUNK];
        let mut c_slot = [0usize; CHUNK];
        let mut c_entry = [StrSlot::EMPTY; CHUNK];
        let mut out_g = [0u32; CHUNK];
        let mut outline_chk = [(0usize, 0u32, 0usize); CHUNK];
        let mut retry = [0usize; CHUNK];

        while pos < rows {
            let clen = (rows - pos).min(CHUNK);
            let mut any_null_key = false;
            let mut any_null_val = false;
            for j in 0..clen {
                let tag = data[cur];
                cur += 1;
                let v_null = (tag & 0x80) != 0;
                if v_null {
                    any_null_val = true;
                    c_null_val[j] = true;
                    c_val[j] = 0.0;
                } else {
                    c_null_val[j] = false;
                    c_val[j] = f64::from_le_bytes(data[cur..cur + 8].try_into().unwrap());
                    cur += 8;
                }
                let ktag = tag & 0x7f;
                if ktag == TAG_NULL {
                    any_null_key = true;
                    c_null_key[j] = true;
                    c_off[j] = 0;
                    c_len[j] = 0;
                } else {
                    c_null_key[j] = false;
                    let len = if ktag == TAG_LONG {
                        let l = u32::from_le_bytes(data[cur..cur + 4].try_into().unwrap()) as usize;
                        cur += 4;
                        l
                    } else {
                        ktag as usize
                    };
                    c_off[j] = cur;
                    c_len[j] = len;
                    cur += len;
                }
            }

            if self.slots.len() < 4096 {
                for j in 0..clen {
                    out_g[j] = if any_null_key && c_null_key[j] {
                        self.get_or_insert_null()
                    } else {
                        let s = &data[c_off[j]..c_off[j] + c_len[j]];
                        if let Some(inl) = StringView::try_new_inline(s) {
                            let (lo, hi) = inl.words_u64();
                            self.get_or_insert_inline(inl, hash_inline_words(lo, hi, self.seed))
                        } else {
                            let p = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                            let head = (s.len() as u64) | ((p as u64) << 32);
                            self.get_or_insert_outline(head, s, hash_bytes_long(s, self.seed))?
                        }
                    };
                }
            } else {
                let (mask, seed) = (self.mask, self.seed);
                let slots = self.slots.as_slice();
                for j in 0..clen {
                    if any_null_key && c_null_key[j] {
                        c_hash[j] = 0;
                        c_slot[j] = 0;
                        continue;
                    }
                    let s = &data[c_off[j]..c_off[j] + c_len[j]];
                    let h = if let Some(inl) = StringView::try_new_inline(s) {
                        c_inline[j] = inl;
                        let (lo, hi) = inl.words_u64();
                        hash_inline_words(lo, hi, seed)
                    } else {
                        let p = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                        c_head[j] = (s.len() as u64) | ((p as u64) << 32);
                        hash_bytes_long(s, seed)
                    };
                    let sl = (h as usize) & mask;
                    c_hash[j] = h;
                    c_slot[j] = sl;
                    if let Some(p) = slots.get(sl) {
                        prefetch_read(p);
                    }
                }
                let keys = self.keys.as_slice();
                for j in 0..clen {
                    if any_null_key && c_null_key[j] {
                        c_entry[j] = StrSlot::EMPTY;
                        continue;
                    }
                    let want_hi = (c_hash[j] >> 32) as u32;
                    let mut sl = c_slot[j];
                    let mut entry = slots[sl];
                    while entry.gid != EMPTY_GROUP_U32 && entry.hash_hi != want_hi {
                        sl = (sl + 1) & mask;
                        entry = slots[sl];
                    }
                    c_entry[j] = entry;
                    if entry.gid != EMPTY_GROUP_U32
                        && let Some(p) = keys.get(entry.gid as usize)
                    {
                        prefetch_read(p);
                    }
                }
                let str_arena = self.str_arena.as_slice();
                let mut n_outline = 0usize;
                let mut n_retry = 0usize;
                for j in 0..clen {
                    if any_null_key && c_null_key[j] {
                        retry[n_retry] = j;
                        n_retry += 1;
                        continue;
                    }
                    let entry = c_entry[j];
                    if entry.gid != EMPTY_GROUP_U32 {
                        let stored = keys[entry.gid as usize];
                        if c_len[j] <= 12 {
                            if stored.words_u64() == c_inline[j].words_u64() {
                                out_g[j] = entry.gid;
                                continue;
                            }
                        } else if stored.head_u64() == c_head[j] {
                            let off = stored.offset().unwrap_or(0) as usize;
                            if let Some(p) = str_arena.get(off) {
                                prefetch_read(p);
                            }
                            outline_chk[n_outline] = (j, entry.gid, off);
                            n_outline += 1;
                            continue;
                        }
                    }
                    retry[n_retry] = j;
                    n_retry += 1;
                }
                for &(j, gid, off) in &outline_chk[..n_outline] {
                    let s = &data[c_off[j]..c_off[j] + c_len[j]];
                    if eq_outline_arena(str_arena, off, s) {
                        out_g[j] = gid;
                    } else {
                        retry[n_retry] = j;
                        n_retry += 1;
                    }
                }
                for &j in &retry[..n_retry] {
                    out_g[j] = if any_null_key && c_null_key[j] {
                        self.get_or_insert_null()
                    } else if c_len[j] <= 12 {
                        self.get_or_insert_inline(c_inline[j], c_hash[j])
                    } else {
                        let s = &data[c_off[j]..c_off[j] + c_len[j]];
                        self.get_or_insert_outline(c_head[j], s, c_hash[j])?
                    };
                }
            }

            let dst = self
                .aggs
                .fused_cs
                .as_mut()
                .expect("compact path requires fused CountSumF64");
            if !any_null_val {
                if dst.len() > 4096 {
                    const PD: usize = 16;
                    let lim = dst.len();
                    for j in 0..clen {
                        if let Some(&pg) = out_g[..clen].get(j + PD)
                            && (pg as usize) < lim
                        {
                            prefetch_write(&dst[pg as usize]);
                        }
                        let e = &mut dst[out_g[j] as usize];
                        e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                        e.sum += c_val[j];
                    }
                } else {
                    for j in 0..clen {
                        let e = &mut dst[out_g[j] as usize];
                        e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                        e.sum += c_val[j];
                    }
                }
            } else {
                for j in 0..clen {
                    let e = &mut dst[out_g[j] as usize];
                    if c_null_val[j] {
                        e.count_and_has += 1;
                    } else {
                        e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                        e.sum += c_val[j];
                    }
                }
            }
            pos += clen;
        }
        Ok(())
    }

    fn build_key_col(&mut self) -> ColumnVector<'static> {
        let keys = core::mem::take(&mut self.keys);
        let str_arena = core::mem::take(&mut self.str_arena);
        let len = keys.len();
        let buffers = if str_arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(str_arena))
        };
        ColumnVector::with_validity(
            self.key_type.clone(),
            ColumnData::StringView {
                views: keys,
                buffers,
            },
            single_null_bitmap(len, self.null_group),
        )
    }
}

impl_single_key_common!(
    StringAggTable,
    StringView::EMPTY,
    StrSlot::EMPTY,
    |s: StrSlot| s.gid == EMPTY_GROUP_U32,
    |h: u64, gid| StrSlot {
        hash_hi: (h >> 32) as u32,
        gid,
    },
    hash_stored_view
);

fn build_partial_batch(
    hashes: Vec<u64>,
    key_cols: Vec<ColumnVector<'static>>,
    aggs: GroupAggStates,
    n: usize,
) -> OwnedBatch {
    let mut columns = Vec::with_capacity(1 + key_cols.len() + aggs.ops.len() * 2);
    columns.push(ColumnVector::new(
        LogicalType::UInt64,
        ColumnData::FlatU64(hashes),
    ));
    columns.extend(key_cols);
    columns.extend(aggs.into_partial_columns());
    VectorBatch::dense(columns, n, 0)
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
        Self::with_capacity(spec, input_schema, seed, 256)
    }

    pub(super) fn with_capacity(
        spec: &AggregateSpec,
        input_schema: &[LogicalType],
        seed: u64,
        init_cap: usize,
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
                return Ok(Self::Int64(Int64AggTable::with_capacity(
                    key_col,
                    base,
                    &spec.aggs,
                    input_schema,
                    seed,
                    init_cap,
                )?));
            }
            if matches!(base, LogicalType::Utf8 | LogicalType::Binary) {
                return Ok(Self::String(StringAggTable::with_capacity(
                    key_col,
                    base,
                    &spec.aggs,
                    input_schema,
                    seed,
                    init_cap,
                )?));
            }
        }
        Ok(Self::General(GeneralAggTable::with_capacity(
            &spec.group_by,
            input_schema,
            &spec.aggs,
            seed,
            init_cap,
        )?))
    }

    #[inline]
    pub(super) fn num_groups(&self) -> usize {
        delegate_local!(self, |t| t.num_groups())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        delegate_local!(self, |t| t.estimated_bytes())
    }

    pub(super) fn consume_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        self.consume_batch_with_hashes(batch, None, group_ids)
    }

    pub(super) fn consume_batch_with_hashes(
        &mut self,
        batch: &VectorBatch<'_>,
        pre_hashes: Option<&[u64]>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        match self {
            Self::Int64(t) => t.consume_batch(batch, group_ids),
            Self::String(t) => t.consume_batch_with_hashes(batch, pre_hashes, group_ids),
            Self::General(t) => t.consume_batch_with_hashes(batch, pre_hashes, group_ids),
        }
    }

    pub(super) fn merge_partial_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        delegate_local!(self, |t| t.merge_partial_batch(batch, group_ids))
    }

    pub(super) fn into_partial_batch(self) -> Option<OwnedBatch> {
        delegate_local!(self, |t| t.into_partial_batch())
    }

    pub(super) fn into_batches(self, out_schema: &[LogicalType]) -> Vec<OwnedBatch> {
        delegate_local!(self, |t| t.into_batches(out_schema))
    }

    pub(super) fn consume_compact_int_f64<T: Copy>(
        &mut self,
        keys: &[T],
        vals: &[f64],
        null_vals: &[u16],
        group_ids: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        let Self::Int64(t) = self else {
            unreachable!("compact int slab requires Int64AggTable");
        };
        t.consume_compact_int_f64(keys, vals, null_vals, group_ids, to_i64);
    }

    pub(super) fn consume_compact_null_keys_f64(&mut self, count: u64, sum: f64, has_sum: bool) {
        let Self::Int64(t) = self else {
            unreachable!("compact int slab requires Int64AggTable");
        };
        t.consume_compact_null_keys_f64(count, sum, has_sum);
    }

    pub(super) fn consume_compact_str_f64(
        &mut self,
        data: &[u8],
        rows: usize,
    ) -> Result<(), EngineError> {
        let Self::String(t) = self else {
            unreachable!("compact str slab requires StringAggTable");
        };
        t.consume_compact_str_f64(data, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::DictKeys;

    #[test]
    fn string_agg_table_mlp_over_4096_slots_and_large_dict_cache() {
        let input_schema = [LogicalType::Utf8, LogicalType::Int64];
        let ops = [AggOp::CountStar, AggOp::Sum(1)];
        let mut t1 =
            StringAggTable::with_capacity(0, LogicalType::Utf8, &ops, &input_schema, 42, 256)
                .unwrap();
        let mut t2 =
            StringAggTable::with_capacity(0, LogicalType::Utf8, &ops, &input_schema, 42, 256)
                .unwrap();
        let mut gids = Vec::new();

        // Insert 3,200 distinct keys natively (exceeds 4,096 slot threshold -> engages 3-stage MLP!)
        // mixing inline (<= 12 B), short outline (13..=16 B), long outline (> 16 B), and NULL.
        let n_keys = if cfg!(miri) { 64usize } else { 3_200usize };
        let mut arena = Vec::new();
        let mut views = Vec::new();
        let mut vals = Vec::new();
        let mut bm = ValidityBitmap::all_valid(2 * (n_keys + 1));
        for pass in 0..2usize {
            for k in 0..n_keys {
                let s = match k % 3 {
                    0 => alloc::format!("k{k:05}"),
                    1 => alloc::format!("mid_key_{k:06}"),
                    _ => alloc::format!("long_outline_group_key_{k:06}"),
                };
                if let Some(sv) = StringView::try_new_inline(s.as_bytes()) {
                    views.push(sv);
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(s.as_bytes());
                    views.push(StringView::new_outline(s.as_bytes(), 0, off));
                }
                vals.push((k + 1 + pass) as i64);
            }
            bm.set_null(views.len());
            views.push(StringView::EMPTY);
            vals.push(10);
        }
        let n = views.len();
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::with_validity(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                    },
                    Some(bm),
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals)),
            ],
            n,
            0,
        );
        t1.consume_batch_with_hashes(&batch, None, &mut gids)
            .unwrap();
        assert_eq!(t1.num_groups(), n_keys + 1);
        t2.consume_batch_with_hashes(&batch, None, &mut gids)
            .unwrap();
        let partial = t1.into_partial_batch().unwrap();
        t2.merge_partial_batch(&partial, &mut gids).unwrap();
        assert_eq!(t2.num_groups(), n_keys + 1);

        // Exercise reusable dict_cache with 4,096 dictionary entries natively (> old 2,048 stack limit).
        let (dict_chunks, chunk_rows): (u16, usize) = if cfg!(miri) { (1, 128) } else { (2, 2048) };
        let dict_n = (dict_chunks as usize) * chunk_rows;
        let mut d_views = Vec::with_capacity(dict_n);
        for i in 0..dict_n {
            let s = alloc::format!("d{i:05}");
            d_views.push(StringView::new_inline(s.as_bytes()));
        }
        let dict_vals = Arc::new(ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: d_views,
                buffers: BufferBackingList::Empty,
            },
        ));
        let dict_schema = [
            LogicalType::Dict {
                key_bits: 16,
                value_type: alloc::boxed::Box::new(LogicalType::Utf8),
            },
            LogicalType::Int64,
        ];
        let mut td =
            StringAggTable::with_capacity(0, LogicalType::Utf8, &ops, &dict_schema, 99, 256)
                .unwrap();
        for chunk in 0..dict_chunks {
            let keys: Vec<u16> = (0..chunk_rows as u16)
                .map(|i| chunk * (chunk_rows as u16) + i)
                .collect();
            let db = VectorBatch::dense(
                vec![
                    ColumnVector::new(
                        dict_schema[0].clone(),
                        ColumnData::Dictionary {
                            keys: DictKeys::U16(keys),
                            values: Arc::clone(&dict_vals),
                        },
                    ),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1; chunk_rows])),
                ],
                chunk_rows,
                0,
            );
            td.consume_batch_with_hashes(&db, None, &mut gids).unwrap();
        }
        assert_eq!(td.num_groups(), dict_n);
    }

    #[test]
    fn outline_arena_cap_returns_oom_without_panic() {
        assert_eq!(check_arena_cap(0, 16), Ok(0));
        assert_eq!(
            check_arena_cap(MAX_OUTLINE_ARENA_BYTES - 16, 16),
            Ok((MAX_OUTLINE_ARENA_BYTES - 16) as u32)
        );
        assert_eq!(
            check_arena_cap(MAX_OUTLINE_ARENA_BYTES, 1),
            Err(EngineError::OutOfMemory)
        );
        assert_eq!(
            check_arena_cap(MAX_OUTLINE_ARENA_BYTES - 4, 16),
            Err(EngineError::OutOfMemory)
        );
        assert_eq!(
            check_arena_cap(usize::MAX, 1),
            Err(EngineError::OutOfMemory)
        );
    }

    #[test]
    fn probe_string_views_mlp_all_valid_and_nullable_prehashed_parity() {
        let input_schema = [LogicalType::Utf8, LogicalType::Int64];
        let ops = [AggOp::CountStar, AggOp::Sum(1)];
        let n_keys = if cfg!(miri) { 64usize } else { 3_200usize };

        // 1. All-valid StringView batch (both unhashed and pre-hashed).
        let mut arena = Vec::new();
        let mut views = Vec::with_capacity(n_keys * 2);
        let mut vals = Vec::with_capacity(n_keys * 2);
        let mut hashes = Vec::with_capacity(n_keys * 2);
        for _ in 0..2 {
            for k in 0..n_keys {
                let s = if k % 2 == 0 {
                    alloc::format!("in_{k:05}")
                } else {
                    alloc::format!("outline_string_key_{k:06}")
                };
                let b = s.as_bytes();
                let (sv, h) = if let Some(inl) = StringView::try_new_inline(b) {
                    let (lo, hi) = inl.words_u64();
                    (inl, hash_inline_words(lo, hi, 77))
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(b);
                    (StringView::new_outline(b, 0, off), hash_bytes_long(b, 77))
                };
                views.push(sv);
                vals.push((k + 1) as i64);
                hashes.push(h);
            }
        }
        let all_valid_batch = VectorBatch::dense(
            vec![
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: views.clone(),
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena.clone())),
                    },
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals.clone())),
            ],
            views.len(),
            0,
        );
        let mut t_plain =
            StringAggTable::with_capacity(0, LogicalType::Utf8, &ops, &input_schema, 77, 256)
                .unwrap();
        let mut t_pre =
            StringAggTable::with_capacity(0, LogicalType::Utf8, &ops, &input_schema, 77, 256)
                .unwrap();
        let mut gids = Vec::new();
        t_plain
            .consume_batch_with_hashes(&all_valid_batch, None, &mut gids)
            .unwrap();
        t_pre
            .consume_batch_with_hashes(&all_valid_batch, Some(&hashes), &mut gids)
            .unwrap();
        assert_eq!(t_plain.num_groups(), n_keys);
        assert_eq!(t_pre.num_groups(), n_keys);

        // 2. Nullable StringView batch with pre_hashes = Some(...) exercising any_null path.
        let mut bm = ValidityBitmap::all_valid(views.len());
        let mut null_rows = 0usize;
        for i in (0..views.len()).step_by(17) {
            bm.set_null(i);
            hashes[i] = hash_null_key(77);
            null_rows += 1;
        }
        let nullable_batch = VectorBatch::dense(
            vec![
                ColumnVector::with_validity(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                    },
                    Some(bm),
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals)),
            ],
            hashes.len(),
            0,
        );
        let mut t_null_a =
            StringAggTable::with_capacity(0, LogicalType::Utf8, &ops, &input_schema, 77, 256)
                .unwrap();
        let mut t_null_b =
            StringAggTable::with_capacity(0, LogicalType::Utf8, &ops, &input_schema, 77, 256)
                .unwrap();
        t_null_a
            .consume_batch_with_hashes(&nullable_batch, None, &mut gids)
            .unwrap();
        t_null_b
            .consume_batch_with_hashes(&nullable_batch, Some(&hashes), &mut gids)
            .unwrap();
        assert_eq!(t_null_a.num_groups(), t_null_b.num_groups());
        assert!(t_null_a.null_group.is_some());
        assert!(null_rows > 0);
    }

    #[test]
    fn general_agg_table_two_int_key_fast_path_matches_partial_merge_hashes() {
        let schema = [LogicalType::Int64, LogicalType::Int32, LogicalType::Float64];
        let ops = [AggOp::Sum(2)];
        let n = if cfg!(miri) { 64usize } else { 512usize };
        let k0: Vec<i64> = (0..n).map(|i| (i % 7) as i64).collect();
        let k1: Vec<i32> = (0..n).map(|i| (i % 11) as i32).collect();
        let vals: Vec<f64> = (0..n).map(|i| (i % 5) as f64 + 1.0).collect();
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(k0)),
                ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(k1)),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals)),
            ],
            n,
            0,
        );
        let mut t1 = GeneralAggTable::with_capacity(&[0, 1], &schema, &ops, 37, 256).unwrap();
        let mut t2 = GeneralAggTable::with_capacity(&[0, 1], &schema, &ops, 37, 256).unwrap();
        let mut gids = Vec::new();
        t1.consume_batch_with_hashes(&batch, None, &mut gids)
            .unwrap();
        // Force generic path on t2 via selection vector so hashes & groups are compared against fast path.
        let mut sel_batch = batch.clone();
        sel_batch.sel = Some((0..n as u32).collect());
        t2.consume_batch_with_hashes(&sel_batch, None, &mut gids)
            .unwrap();
        assert_eq!(t1.num_groups(), t2.num_groups());
        let p1 = t1.into_partial_batch().unwrap();
        t2.merge_partial_batch(&p1, &mut gids).unwrap();
        assert_eq!(t2.num_groups(), 77);
    }
}
