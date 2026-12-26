//! Adaptive join hash tables backed by shared [`RowBlockStore`]:
//! - [`PerfectArrayTable`]: O(1) direct-indexed array for dense single integral keys.
//! - [`UnchainedTable`]: Compact 64-bit directory `(end_pos_u48 << 16) | bloom_tag_u16` with
//!   4-bit `TAG_LUT` 5-instruction negative probe over contiguous `RowId` slices.
//! - [`JoinHashTable`]: Dual-hash (`htFull` / `htProj`) wrapper supporting 3VL `Mark`, `Single`,
//!   `LeftDelim`, `RightDelim`, entry-gated `Right`/`Full` match tracking, and 4-tier
//!   [`DynamicFilter`] construction.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{CmpMode, JoinKind, JoinSpec, SortKey};
use crate::model::columnar::hash::{hash_bytes, hash_numeric_i64, hash_string_view};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, DynamicFilter, DynamicFilterConfig,
    LogicalType, Sbbf256, ScalarValue, StringView, TIER1_MAX_DENSE_SPAN, TIER1_MAX_KEYS,
    ValidityBitmap, VariantRef, VectorBatch,
};

use super::super::EngineError;
use super::super::eval_ops::{
    cmp_scalars, extract_col_bytes, extract_col_i64, extract_col_i128, hash_batch_key_cols,
};
use super::super::row_store::{RowBlockStore, RowId};
use super::super::sort::col_row_is_null;
use super::super::unwrap_dict_type;
use super::probe::{eval_residual_3vl, materialize_join_chunk};

/// Maximum integer key span eligible for [`JoinTableKind::PerfectArray`] (`1 << 20`).
pub(crate) const PERFECT_ARRAY_MAX_SPAN: u64 = 1_048_576;

/// Compile-time 2,048-entry 16-bit Bloom tag lookup table (`4` set bits per entry, ~0.56% FPR).
const TAG_LUT: [u16; 2048] = {
    let mut lut = [0u16; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let mut x = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x243f_6a88_85a3_08d3;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let (mut tag, mut bits, mut shift) = (0u16, 0u32, 0u32);
        while bits < 4 {
            let m = 1u16 << (((x >> shift) & 15) as u16);
            if (tag & m) == 0 {
                tag |= m;
                bits += 1;
            }
            shift = (shift + 4) & 60;
            if shift == 0 {
                x = x.wrapping_mul(0x517c_c1b7_2722_0a95).wrapping_add(1);
            }
        }
        lut[i] = tag;
        i += 1;
    }
    lut
};

#[inline(always)]
pub(super) const fn bloom_tag(hash: u64) -> u16 {
    TAG_LUT[((hash >> 21) & 0x7FF) as usize]
}

/// Active physical hash table strategy chosen for a build side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinTableKind {
    /// Direct `array[key - min]` lookup for dense integral single keys.
    PerfectArray,
    /// Unchained adjacency directory with 16-bit Bloom tags over contiguous `RowId` slices.
    Unchained,
}

#[derive(Debug)]
pub(crate) enum PerfectLayout {
    /// Every key in `[min_key, min_key + range_len)` is unique and present (zero bitset check).
    DenseFull { row_ids: Vec<RowId> },
    UniqueSparse {
        present: Vec<u64>,
        row_ids: Vec<RowId>,
    },
    Multi {
        offsets: Vec<u32>,
        row_ids: Vec<RowId>,
    },
}

/// Direct-indexed O(1) join table for dense single integral keys backed by [`RowBlockStore`].
#[derive(Debug)]
pub(crate) struct PerfectArrayTable {
    pub(crate) min_key: i64,
    pub(crate) range_len: usize,
    pub(crate) layout: PerfectLayout,
}

impl PerfectArrayTable {
    #[inline]
    pub(crate) fn can_use(min_key: i64, max_key: i64, total_rows: usize) -> bool {
        if total_rows == 0 || max_key < min_key {
            return false;
        }
        let span = ((max_key as i128) - (min_key as i128)) as u64;
        span <= PERFECT_ARRAY_MAX_SPAN && (span <= 65_536 || span <= (total_rows as u64) * 4)
    }

    fn from_unique(
        min_key: i64,
        range_len: usize,
        distinct: usize,
        present: Vec<u64>,
        row_ids: Vec<RowId>,
    ) -> Self {
        let layout = if distinct == range_len {
            PerfectLayout::DenseFull { row_ids }
        } else {
            PerfectLayout::UniqueSparse { present, row_ids }
        };
        Self {
            min_key,
            range_len,
            layout,
        }
    }

    pub(crate) fn build(keys_and_rows: &[(i64, RowId)], min_key: i64, max_key: i64) -> Self {
        let range_len = ((max_key as i128 - min_key as i128) as usize) + 1;
        let min_u = min_key as u64;
        let mut present = vec![0u64; range_len.div_ceil(64)];
        let mut unique_ids = vec![RowId(0); range_len];
        let (mut has_dups, mut distinct) = (false, 0usize);
        for &(k, rid) in keys_and_rows {
            let idx = (k as u64).wrapping_sub(min_u) as usize;
            let bit = 1u64 << (idx & 63);
            if (present[idx >> 6] & bit) != 0 {
                has_dups = true;
                break;
            }
            present[idx >> 6] |= bit;
            unique_ids[idx] = rid;
            distinct += 1;
        }
        if !has_dups {
            return Self::from_unique(min_key, range_len, distinct, present, unique_ids);
        }
        drop((present, unique_ids));
        let mut counts = vec![0u32; range_len];
        for &(k, _) in keys_and_rows {
            counts[(k as u64).wrapping_sub(min_u) as usize] += 1;
        }
        let (mut offsets, mut acc) = (vec![0u32; range_len + 1], 0u32);
        for i in 0..range_len {
            offsets[i] = acc;
            acc += counts[i];
        }
        offsets[range_len] = acc;
        let mut cursors = offsets[..range_len].to_vec();
        let mut row_ids = vec![RowId(0); keys_and_rows.len()];
        for &(k, rid) in keys_and_rows {
            let idx = (k as u64).wrapping_sub(min_u) as usize;
            row_ids[cursors[idx] as usize] = rid;
            cursors[idx] += 1;
        }
        Self {
            min_key,
            range_len,
            layout: PerfectLayout::Multi { offsets, row_ids },
        }
    }

    pub(crate) fn build_from_store_parallel(
        store: &RowBlockStore,
        key_col: usize,
        min_key: i64,
        max_key: i64,
        total_non_null: usize,
        exec: &dyn Executor,
    ) -> Self {
        let range_len = ((max_key as i128 - min_key as i128) as usize) + 1;
        let min_u = min_key as u64;
        let words_total = range_len.div_ceil(64);
        let words_per_stripe = words_total.div_ceil(exec.parallelism().clamp(1, 32)).max(1);
        let actual_stripes = words_total.div_ceil(words_per_stripe);
        let stripe_div = words_per_stripe * 64;

        let worker_bands = parallel_range_chunks(store.len(), exec, |start, end| {
            let mut local: Vec<Vec<(i64, RowId)>> = (0..actual_stripes)
                .map(|_| Vec::with_capacity((end - start) / actual_stripes + 16))
                .collect();
            store.scan_i64_col_range(key_col, start, end, |rid, opt_k| {
                if let Some(k) = opt_k {
                    local[((k as u64).wrapping_sub(min_u) as usize) / stripe_div].push((k, rid));
                }
            });
            local
        });

        type StripeOut = (Vec<u64>, Vec<RowId>, usize, bool);
        let stripe_slots: Vec<SyncLock<Option<StripeOut>>> =
            (0..actual_stripes).map(|_| SyncLock::new(None)).collect();
        exec.run_parallel(
            actual_stripes.min(exec.parallelism()).max(1),
            &|wid, active| {
                for s in (wid..actual_stripes).step_by(active) {
                    let (w_start, w_end) = (
                        s * words_per_stripe,
                        ((s + 1) * words_per_stripe).min(words_total),
                    );
                    let (elem_start, elem_end) = (w_start * 64, (w_end * 64).min(range_len));
                    let (mut present, mut row_ids, mut has_dups, mut distinct) = (
                        vec![0u64; w_end - w_start],
                        vec![RowId(0); elem_end - elem_start],
                        false,
                        0usize,
                    );
                    'outer: for wb in &worker_bands {
                        for &(k, rid) in &wb[s] {
                            let local_idx = ((k as u64).wrapping_sub(min_u) as usize) - elem_start;
                            let bit = 1u64 << (local_idx & 63);
                            if (present[local_idx >> 6] & bit) != 0 {
                                has_dups = true;
                                break 'outer;
                            }
                            present[local_idx >> 6] |= bit;
                            row_ids[local_idx] = rid;
                            distinct += 1;
                        }
                    }
                    stripe_slots[s].with(|dst| *dst = Some((present, row_ids, distinct, has_dups)));
                }
            },
        );

        let parts: Vec<StripeOut> = stripe_slots
            .into_iter()
            .map(|s| s.into_inner().expect("stripe populated"))
            .collect();
        if parts.iter().any(|p| p.3) {
            drop(parts);
            let mut flat = Vec::with_capacity(total_non_null);
            for wb in worker_bands {
                for b in wb {
                    flat.extend_from_slice(&b);
                }
            }
            return Self::build(&flat, min_key, max_key);
        }
        let total_distinct: usize = parts.iter().map(|p| p.2).sum();
        let mut row_ids = Vec::with_capacity(range_len);
        let mut present = if total_distinct == range_len {
            Vec::new()
        } else {
            Vec::with_capacity(words_total)
        };
        for (p, r, _, _) in parts {
            if total_distinct != range_len {
                present.extend_from_slice(&p);
            }
            row_ids.extend_from_slice(&r);
        }
        Self::from_unique(min_key, range_len, total_distinct, present, row_ids)
    }

    #[inline(always)]
    pub(crate) fn probe_i64(&self, key: i64) -> &[RowId] {
        let off = (key as u64).wrapping_sub(self.min_key as u64);
        if off >= self.range_len as u64 {
            return &[];
        }
        let idx = off as usize;
        match &self.layout {
            PerfectLayout::DenseFull { row_ids } => core::slice::from_ref(&row_ids[idx]),
            PerfectLayout::UniqueSparse { present, row_ids } => {
                if (present[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                    core::slice::from_ref(&row_ids[idx])
                } else {
                    &[]
                }
            }
            PerfectLayout::Multi { offsets, row_ids } => {
                &row_ids[offsets[idx] as usize..offsets[idx + 1] as usize]
            }
        }
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        match &self.layout {
            PerfectLayout::DenseFull { row_ids } => row_ids.len() * 4,
            PerfectLayout::UniqueSparse { present, row_ids } => {
                present.len() * 8 + row_ids.len() * 4
            }
            PerfectLayout::Multi { offsets, row_ids } => offsets.len() * 4 + row_ids.len() * 4,
        }
    }
}

const RADIX_PARTS: usize = 64;
const RADIX_BITS: u32 = 6;
const RADIX_SHIFT: u32 = 64 - RADIX_BITS;
const INLINE_PAYLOAD_MAX_SCHEMA_BYTES: usize = 24;

fn parallel_range_chunks<T: Send>(
    n_rows: usize,
    exec: &dyn Executor,
    f: impl Fn(usize, usize) -> T + Sync,
) -> Vec<T> {
    let workers = exec.parallelism().min(n_rows / 4_096).max(1);
    let slots: Vec<SyncLock<Option<T>>> = (0..workers).map(|_| SyncLock::new(None)).collect();
    exec.run_parallel(workers, &|wid, active| {
        let active = active.clamp(1, workers);
        if wid >= active {
            return;
        }
        let chunk_len = n_rows.div_ceil(active);
        let start = wid.saturating_mul(chunk_len);
        if start < n_rows {
            let val = f(start, start.saturating_add(chunk_len).min(n_rows));
            slots[wid].with(|dst| *dst = Some(val));
        }
    });
    slots.into_iter().filter_map(SyncLock::into_inner).collect()
}

fn parallel_range_chunks_checked<T: Send>(
    n_rows: usize,
    exec: &dyn Executor,
    cancel: Option<&dyn CancelToken>,
    f: impl Fn(usize, usize) -> Result<T, EngineError> + Sync,
) -> Result<Vec<T>, EngineError> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(EngineError::Cancelled);
    }
    let workers = exec.parallelism().min(n_rows / 4_096).max(1);
    let slots: Vec<SyncLock<Option<T>>> = (0..workers).map(|_| SyncLock::new(None)).collect();
    let aborted = AtomicBool::new(false);
    let err_slot: SyncLock<Option<EngineError>> = SyncLock::new(None);
    exec.run_parallel(workers, &|wid, active| {
        let active = active.clamp(1, workers);
        if wid >= active || aborted.load(AtomicOrdering::Acquire) {
            return;
        }
        let chunk_len = n_rows.div_ceil(active);
        let start = wid.saturating_mul(chunk_len);
        if start < n_rows {
            match f(start, start.saturating_add(chunk_len).min(n_rows)) {
                Ok(val) => slots[wid].with(|dst| *dst = Some(val)),
                Err(e) => {
                    aborted.store(true, AtomicOrdering::Release);
                    err_slot.with(|slot| {
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                    });
                }
            }
        }
    });
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(EngineError::Cancelled);
    }
    Ok(slots.into_iter().filter_map(SyncLock::into_inner).collect())
}

/// Precomputed build-side key statistics accumulated incrementally during `BuildWorker::consume_*`
/// to avoid a redundant Pass #1 over build batches.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BuildKeyStats {
    pub(crate) total_rows: usize,
    pub(crate) non_null_keys: usize,
    pub(crate) null_keys: usize,
    pub(crate) min_key: i64,
    pub(crate) max_key: i64,
    pub(crate) all_cols_non_null_flat: bool,
}

impl BuildKeyStats {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            total_rows: 0,
            non_null_keys: 0,
            null_keys: 0,
            min_key: i64::MAX,
            max_key: i64::MIN,
            all_cols_non_null_flat: true,
        }
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        self.total_rows += other.total_rows;
        self.non_null_keys += other.non_null_keys;
        self.null_keys += other.null_keys;
        if other.non_null_keys > 0 {
            self.min_key = self.min_key.min(other.min_key);
            self.max_key = self.max_key.max(other.max_key);
        }
        self.all_cols_non_null_flat &= other.all_cols_non_null_flat;
    }

    /// Updates incremental stats from one build batch for single integral key column `key_col`.
    pub(crate) fn record_batch(&mut self, batch: &VectorBatch<'_>, key_col: Option<usize>) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        self.total_rows += n;
        self.all_cols_non_null_flat &= batch.columns.iter().all(|c| {
            c.is_fast_all_valid()
                && c.absent().is_none()
                && matches!(
                    (&c.logical_type, &c.data),
                    (LogicalType::Bool, ColumnData::FlatBool(_))
                        | (
                            LogicalType::Int32
                                | LogicalType::Date32
                                | LogicalType::Decimal {
                                    precision: 0..=9,
                                    ..
                                },
                            ColumnData::FlatI32(_)
                        )
                        | (
                            LogicalType::Int64
                                | LogicalType::Timestamp64 { .. }
                                | LogicalType::Decimal {
                                    precision: 10..=18,
                                    ..
                                },
                            ColumnData::FlatI64(_)
                        )
                        | (LogicalType::UInt64, ColumnData::FlatU64(_))
                        | (LogicalType::Float64, ColumnData::FlatF64(_))
                        | (
                            LogicalType::Decimal {
                                precision: 19..,
                                ..
                            },
                            ColumnData::FlatI128(_)
                        )
                )
        });
        let Some(kc) = key_col else { return };
        let (col, sel) = (&batch.columns[kc], batch.sel.as_deref());
        if sel.is_none() && col.is_fast_all_valid() {
            let mut scan = |iter: &mut dyn Iterator<Item = i64>| {
                for k in iter {
                    self.min_key = self.min_key.min(k);
                    self.max_key = self.max_key.max(k);
                }
                self.non_null_keys += batch.raw_len;
            };
            match &col.data {
                ColumnData::FlatI64(v) => {
                    scan(&mut v[..batch.raw_len].iter().copied());
                    return;
                }
                ColumnData::FlatI32(v) => {
                    scan(&mut v[..batch.raw_len].iter().map(|&k| i64::from(k)));
                    return;
                }
                _ => {}
            }
        }
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            if col_row_is_null(col, phys) {
                self.null_keys += 1;
            } else if let Some(k) = extract_col_i64(col, phys) {
                self.min_key = self.min_key.min(k);
                self.max_key = self.max_key.max(k);
                self.non_null_keys += 1;
            }
        }
    }
}

/// Column encoding inside an inline fixed-width [`UnchainedTable`] payload entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InlineColKind {
    KeyI32,
    KeyI64,
    Bool { off: u8 },
    I32 { off: u8 },
    I64 { off: u8 },
    U64 { off: u8 },
    F64 { off: u8 },
    I128 { off: u8 },
}

/// Compact fixed-width build schema layout for inline [`UnchainedTable`] storage (skipping
/// [`RowBlockStore`] completely).
#[derive(Debug, Clone)]
pub(crate) struct InlinePayloadLayout {
    pub(crate) schema: Vec<LogicalType>,
    pub(crate) cols: Vec<InlineColKind>,
    pub(crate) key_col: usize,
    pub(crate) payload_bytes: usize,
    /// When the build schema has exactly one non-key 8-byte column at offset 0 (such as
    /// `(i64, f64)`), stores its column index for zero-packing direct `u64` copy.
    pub(crate) single_u64_payload_col: Option<usize>,
}

impl InlinePayloadLayout {
    pub(crate) fn try_from_schema(schema: &[LogicalType], key_col: usize) -> Option<Self> {
        let key_width = match schema.get(key_col)? {
            LogicalType::Int32 => 4usize,
            LogicalType::Int64 => 8usize,
            _ => return None,
        };
        let (mut cols, mut off, mut non_key_count, mut last_non_key) =
            (Vec::with_capacity(schema.len()), 0usize, 0usize, None);
        for (c, ty) in schema.iter().enumerate() {
            if c == key_col {
                cols.push(if key_width == 4 {
                    InlineColKind::KeyI32
                } else {
                    InlineColKind::KeyI64
                });
                continue;
            }
            non_key_count += 1;
            last_non_key = Some(c);
            let o = off as u8;
            let (kind, w) = match ty {
                LogicalType::Bool => (InlineColKind::Bool { off: o }, 1usize),
                LogicalType::Int32
                | LogicalType::Date32
                | LogicalType::Decimal {
                    precision: 0..=9, ..
                } => (InlineColKind::I32 { off: o }, 4),
                LogicalType::Int64
                | LogicalType::Timestamp64 { .. }
                | LogicalType::Decimal {
                    precision: 10..=18, ..
                } => (InlineColKind::I64 { off: o }, 8),
                LogicalType::UInt64 => (InlineColKind::U64 { off: o }, 8),
                LogicalType::Float64 => (InlineColKind::F64 { off: o }, 8),
                LogicalType::Decimal { .. } => (InlineColKind::I128 { off: o }, 16),
                _ => return None,
            };
            off += w;
            if key_width + off > INLINE_PAYLOAD_MAX_SCHEMA_BYTES {
                return None;
            }
            cols.push(kind);
        }
        Some(Self {
            schema: schema.to_vec(),
            cols,
            key_col,
            payload_bytes: off,
            single_u64_payload_col: if non_key_count == 1 && off == 8 {
                last_non_key
            } else {
                None
            },
        })
    }

    #[inline]
    pub(crate) fn matches_batches(&self, batches: &[&VectorBatch<'_>]) -> bool {
        batches.iter().all(|b| {
            b.columns.len() >= self.cols.len()
                && self.cols.iter().enumerate().all(|(c, &kind)| {
                    let col = &b.columns[c];
                    col.is_fast_all_valid()
                        && col.absent().is_none()
                        && matches!(
                            (kind, &col.data),
                            (
                                InlineColKind::KeyI32 | InlineColKind::I32 { .. },
                                ColumnData::FlatI32(_)
                            ) | (
                                InlineColKind::KeyI64 | InlineColKind::I64 { .. },
                                ColumnData::FlatI64(_)
                            ) | (InlineColKind::Bool { .. }, ColumnData::FlatBool(_))
                                | (InlineColKind::U64 { .. }, ColumnData::FlatU64(_))
                                | (InlineColKind::F64 { .. }, ColumnData::FlatF64(_))
                                | (InlineColKind::I128 { .. }, ColumnData::FlatI128(_))
                        )
                })
        })
    }

    #[inline]
    fn pack_row_bytes(&self, batch: &VectorBatch<'_>, phys: usize, dst: &mut [u8]) {
        macro_rules! put {
            ($c:expr, $off:expr, $var:ident, $w:expr) => {{
                let ColumnData::$var(v) = &batch.columns[$c].data else {
                    unreachable!()
                };
                let o = usize::from($off);
                dst[o..o + $w].copy_from_slice(&v[phys].to_le_bytes());
            }};
        }
        for (c, &kind) in self.cols.iter().enumerate() {
            match kind {
                InlineColKind::KeyI32 | InlineColKind::KeyI64 => {}
                InlineColKind::Bool { off } => {
                    let ColumnData::FlatBool(v) = &batch.columns[c].data else {
                        unreachable!()
                    };
                    dst[usize::from(off)] = v[phys];
                }
                InlineColKind::I32 { off } => put!(c, off, FlatI32, 4),
                InlineColKind::I64 { off } => put!(c, off, FlatI64, 8),
                InlineColKind::U64 { off } => put!(c, off, FlatU64, 8),
                InlineColKind::F64 { off } => put!(c, off, FlatF64, 8),
                InlineColKind::I128 { off } => put!(c, off, FlatI128, 16),
            }
        }
    }

    #[inline]
    fn wrap_col(
        &self,
        c: usize,
        data: ColumnData<'static>,
        validity: Option<&ValidityBitmap>,
    ) -> ColumnVector<'static> {
        ColumnVector::with_validity(self.schema[c].clone(), data, validity.cloned())
    }

    /// Materializes `(k, u64)` entries directly into right-side [`ColumnVector`]s.
    pub(crate) fn materialize_pack8(
        &self,
        entries: &[(i64, u64)],
        validity: Option<&ValidityBitmap>,
    ) -> Vec<ColumnVector<'static>> {
        if let Some(pcol) = self.single_u64_payload_col
            && self.cols.len() == 2
        {
            let key_col = self.wrap_col(
                self.key_col,
                match self.cols[self.key_col] {
                    InlineColKind::KeyI64 => {
                        ColumnData::FlatI64(entries.iter().map(|&(k, _)| k).collect())
                    }
                    InlineColKind::KeyI32 => {
                        ColumnData::FlatI32(entries.iter().map(|&(k, _)| k as i32).collect())
                    }
                    _ => unreachable!(),
                },
                validity,
            );
            let pay_col = self.wrap_col(
                pcol,
                match self.cols[pcol] {
                    InlineColKind::F64 { .. } => ColumnData::FlatF64(
                        entries.iter().map(|&(_, p)| f64::from_bits(p)).collect(),
                    ),
                    InlineColKind::I64 { .. } => {
                        ColumnData::FlatI64(entries.iter().map(|&(_, p)| p as i64).collect())
                    }
                    InlineColKind::U64 { .. } => {
                        ColumnData::FlatU64(entries.iter().map(|&(_, p)| p).collect())
                    }
                    _ => unreachable!(),
                },
                validity,
            );
            return if self.key_col == 0 {
                vec![key_col, pay_col]
            } else {
                vec![pay_col, key_col]
            };
        }
        self.materialize_cols(
            entries.len(),
            validity,
            |i| entries[i].0,
            |i, dst| {
                dst[..8].copy_from_slice(&entries[i].1.to_le_bytes());
            },
        )
    }

    pub(crate) fn materialize_pack24(
        &self,
        entries: &[(i64, [u8; 24])],
        validity: Option<&ValidityBitmap>,
    ) -> Vec<ColumnVector<'static>> {
        self.materialize_cols(
            entries.len(),
            validity,
            |i| entries[i].0,
            |i, dst| {
                *dst = entries[i].1;
            },
        )
    }

    fn materialize_cols(
        &self,
        n: usize,
        validity: Option<&ValidityBitmap>,
        key_at: impl Fn(usize) -> i64,
        load_bytes: impl Fn(usize, &mut [u8; 24]),
    ) -> Vec<ColumnVector<'static>> {
        macro_rules! unpack_le {
            ($off:expr, $ty:ty, $w:expr, $var:ident) => {{
                let (o, mut v, mut buf) = (usize::from($off), Vec::with_capacity(n), [0u8; 24]);
                for i in 0..n {
                    load_bytes(i, &mut buf);
                    v.push(<$ty>::from_le_bytes(buf[o..o + $w].try_into().unwrap()));
                }
                ColumnData::$var(v)
            }};
        }
        self.cols
            .iter()
            .enumerate()
            .map(|(c, &kind)| {
                let data = match kind {
                    InlineColKind::KeyI32 => {
                        ColumnData::FlatI32((0..n).map(|i| key_at(i) as i32).collect())
                    }
                    InlineColKind::KeyI64 => ColumnData::FlatI64((0..n).map(&key_at).collect()),
                    InlineColKind::Bool { off } => {
                        let (o, mut v, mut buf) =
                            (usize::from(off), Vec::with_capacity(n), [0u8; 24]);
                        for i in 0..n {
                            load_bytes(i, &mut buf);
                            v.push(buf[o]);
                        }
                        ColumnData::FlatBool(v)
                    }
                    InlineColKind::I32 { off } => unpack_le!(off, i32, 4, FlatI32),
                    InlineColKind::I64 { off } => unpack_le!(off, i64, 8, FlatI64),
                    InlineColKind::U64 { off } => unpack_le!(off, u64, 8, FlatU64),
                    InlineColKind::F64 { off } => unpack_le!(off, f64, 8, FlatF64),
                    InlineColKind::I128 { off } => unpack_le!(off, i128, 16, FlatI128),
                };
                self.wrap_col(c, data, validity)
            })
            .collect()
    }
}

/// Compact 24-byte string/binary key entry stored inline in [`UnchainedPayload::InlineStr`].
/// - For inline strings (`(lo as u32) <= 12`): `(lo, hi)` are exact `StringView::words_u64()`,
///   enabling zero-`RowBlockStore` equality verification.
/// - For out-of-line strings (`(lo as u32) > 12`): `lo` is `StringView::head_u64()` (len + 4B
///   prefix) and `hi` is the full 64-bit hash, filtering collisions to ~2^-64 before touching
///   [`RowBlockStore`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct StrKeyEntry {
    pub(crate) lo: u64,
    pub(crate) hi: u64,
    pub(crate) rid: RowId,
}

#[inline(always)]
fn encode_sv_key_entry(sv: StringView, hash: u64, rid: RowId) -> StrKeyEntry {
    if sv.is_inline() {
        let (lo, hi) = sv.words_u64();
        StrKeyEntry { lo, hi, rid }
    } else {
        StrKeyEntry {
            lo: sv.head_u64(),
            hi: hash,
            rid,
        }
    }
}

#[inline(always)]
fn encode_bytes_key_entry(bytes: &[u8], hash: u64, rid: RowId) -> StrKeyEntry {
    if let Some(sv) = StringView::try_new_inline(bytes) {
        let (lo, hi) = sv.words_u64();
        StrKeyEntry { lo, hi, rid }
    } else {
        let p = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let lo = (bytes.len() as u64) | ((p as u64) << 32);
        StrKeyEntry { lo, hi: hash, rid }
    }
}

#[derive(Clone, Copy)]
struct RadixItem<E: Copy + Send + Sync> {
    hash: u64,
    entry: E,
}

type RadixBuckets<E> = Vec<Vec<RadixItem<E>>>;
type RadixBuildOut<E, F> = (u32, Vec<u64>, Vec<E>, Option<F>);

/// Payload storage inside [`UnchainedTable`]: bare [`RowId`]s, hash-tagged `(u32, RowId)` pairs
/// for multi-key joins, inline `(i64, RowId)` / `StrKeyEntry` keys, or self-contained inline
/// fixed-width tuples eliminating [`RowBlockStore`] lookups completely.
#[derive(Debug)]
pub(crate) enum UnchainedPayload {
    RowIds(Vec<RowId>),
    HashedRowIds(Vec<(u32, RowId)>),
    InlineI64(Vec<(i64, RowId)>),
    InlineStr(Vec<StrKeyEntry>),
    InlinePack8 {
        entries: Vec<(i64, u64)>,
        layout: InlinePayloadLayout,
    },
    InlinePack24 {
        entries: Vec<(i64, [u8; 24])>,
        layout: InlinePayloadLayout,
    },
}

/// Compact unchained adjacency hash table with 64-bit directory entries
/// `(end_pos_u48 << 16) | bloom_tag_u16` indexing contiguous payload slices.
#[derive(Debug)]
pub(crate) struct UnchainedTable {
    pub(crate) slot_shift: u32,
    pub(crate) dir: Vec<u64>,
    pub(crate) payload: UnchainedPayload,
}

type UninitSliceSlot<'a, T> = SyncLock<Option<&'a mut [MaybeUninit<T>]>>;

fn split_radix_uninit<'a, T>(
    mut rem: &'a mut [MaybeUninit<T>],
    counts: &[usize],
) -> Vec<UninitSliceSlot<'a, T>> {
    let mut out = Vec::with_capacity(counts.len());
    for &c in counts {
        let (h, t) = rem.split_at_mut(c);
        out.push(SyncLock::new(Some(h)));
        rem = t;
    }
    out
}

impl UnchainedTable {
    fn build_seq_dir(n: usize, hashes: impl Iterator<Item = u64>) -> (u32, Vec<u64>, Vec<u32>) {
        let num_slots = n.saturating_mul(2).next_power_of_two().max(RADIX_PARTS);
        let slot_shift = 64 - num_slots.trailing_zeros();
        let (mut counts, mut tags) = (vec![0u32; num_slots], vec![0u16; num_slots]);
        for h in hashes {
            let slot = (h >> slot_shift) as usize;
            counts[slot] += 1;
            tags[slot] |= bloom_tag(h);
        }
        let (mut dir, mut offsets, mut acc) =
            (vec![0u64; num_slots + 1], vec![0u32; num_slots], 0u32);
        for s in 0..num_slots {
            offsets[s] = acc;
            acc += counts[s];
            dir[s + 1] = ((acc as u64) << 16) | u64::from(tags[s]);
        }
        (slot_shift, dir, offsets)
    }

    #[inline(always)]
    fn scatter_seq<T>(
        n: usize,
        slot_shift: u32,
        mut offsets: Vec<u32>,
        items: impl Iterator<Item = (u64, T)>,
    ) -> Vec<T> {
        let mut out: Vec<T> = Vec::with_capacity(n);
        let spare = &mut out.spare_capacity_mut()[..n];
        for (h, val) in items {
            let slot = (h >> slot_shift) as usize;
            let dst = offsets[slot] as usize;
            offsets[slot] += 1;
            spare[dst].write(val);
        }
        // SAFETY: Every index in `0..n` was written once across disjoint `offsets` ranges.
        unsafe { out.set_len(n) };
        out
    }

    pub(crate) fn build(entries: &[(u64, RowId)], inline_keys: Option<&[i64]>) -> Self {
        let n = entries.len();
        let (slot_shift, dir, offsets) = Self::build_seq_dir(n, entries.iter().map(|&(h, _)| h));
        let payload = if let Some(src_k) = inline_keys {
            UnchainedPayload::InlineI64(Self::scatter_seq(
                n,
                slot_shift,
                offsets,
                entries
                    .iter()
                    .enumerate()
                    .map(|(i, &(h, rid))| (h, (src_k[i], rid))),
            ))
        } else {
            UnchainedPayload::RowIds(Self::scatter_seq(
                n,
                slot_shift,
                offsets,
                entries.iter().copied(),
            ))
        };
        Self {
            slot_shift,
            dir,
            payload,
        }
    }

    pub(crate) fn build_hashed_rids(entries: &[(u64, RowId)]) -> Self {
        let n = entries.len();
        let (slot_shift, dir, offsets) = Self::build_seq_dir(n, entries.iter().map(|&(h, _)| h));
        let payload = UnchainedPayload::HashedRowIds(Self::scatter_seq(
            n,
            slot_shift,
            offsets,
            entries.iter().map(|&(h, rid)| (h, (h as u32, rid))),
        ));
        Self {
            slot_shift,
            dir,
            payload,
        }
    }

    fn build_seq_items<E: Copy + Send + Sync>(items: &[RadixItem<E>]) -> (u32, Vec<u64>, Vec<E>) {
        let (slot_shift, dir, offsets) =
            Self::build_seq_dir(items.len(), items.iter().map(|it| it.hash));
        let out = Self::scatter_seq(
            items.len(),
            slot_shift,
            offsets,
            items.iter().map(|&it| (it.hash, it.entry)),
        );
        (slot_shift, dir, out)
    }

    /// Lock-free parallel build from packed 64-way radix-partitioned per-worker buckets (1 `Vec`
    /// per partition per worker), using `~0.48` load factor, parallel `MaybeUninit` initialization
    /// of `dir` and payload, and optional fused parallel [`Sbbf256`] population.
    fn build_from_packed_radix_64<E: Copy + Send + Sync>(
        worker_parts: &[RadixBuckets<E>],
        total_rows: usize,
        want_sbbf: bool,
        exec: &dyn Executor,
    ) -> RadixBuildOut<E, Sbbf256> {
        let num_slots = total_rows
            .saturating_mul(2)
            .next_power_of_two()
            .max(RADIX_PARTS);
        let slot_shift = 64 - num_slots.trailing_zeros();
        let slots_per_part = num_slots >> RADIX_BITS;

        let (mut part_counts, mut part_bases, mut acc_rows) =
            ([0usize; RADIX_PARTS], [0u32; RADIX_PARTS], 0u32);
        for p in 0..RADIX_PARTS {
            let c: usize = worker_parts.iter().map(|w| w[p].len()).sum();
            part_counts[p] = c;
            part_bases[p] = acc_rows;
            acc_rows += c as u32;
        }
        assert_eq!(acc_rows as usize, total_rows);

        let mut dir: Vec<u64> = Vec::with_capacity(num_slots + 1);
        let dir_spare = &mut dir.spare_capacity_mut()[..num_slots + 1];
        dir_spare[0].write(0);
        let dir_slices: Vec<UninitSliceSlot<'_, u64>> = dir_spare[1..]
            .chunks_exact_mut(slots_per_part)
            .map(|s| SyncLock::new(Some(s)))
            .collect();

        let mut out: Vec<E> = Vec::with_capacity(total_rows);
        let out_slices =
            split_radix_uninit(&mut out.spare_capacity_mut()[..total_rows], &part_counts);

        let (sbbf_num_blocks, sbbf_shift) = Sbbf256::layout_for_ndv(total_rows);
        let fuse_sbbf = want_sbbf && total_rows > 0 && sbbf_num_blocks >= RADIX_PARTS;
        let blocks_per_part = sbbf_num_blocks >> RADIX_BITS;
        let mut sbbf_blocks: Vec<[u32; 8]> = if fuse_sbbf {
            Vec::with_capacity(sbbf_num_blocks)
        } else {
            Vec::new()
        };
        let sbbf_slices: Option<Vec<UninitSliceSlot<'_, [u32; 8]>>> = fuse_sbbf.then(|| {
            sbbf_blocks.spare_capacity_mut()[..sbbf_num_blocks]
                .chunks_exact_mut(blocks_per_part)
                .map(|s| SyncLock::new(Some(s)))
                .collect()
        });

        let next_part = AtomicUsize::new(0);
        let done_parts = AtomicUsize::new(0);
        let workers = exec.parallelism().clamp(1, RADIX_PARTS);
        exec.run_parallel(workers, &|_, _| {
            let (mut counts, mut offsets, mut tags) = (
                vec![0u32; slots_per_part],
                vec![0u32; slots_per_part],
                vec![0u16; slots_per_part],
            );
            loop {
                let p = next_part.fetch_add(1, AtomicOrdering::Relaxed);
                if p >= RADIX_PARTS {
                    break;
                }
                let my_dir = dir_slices[p].with(Option::take).expect("claimed once");
                let my_out = out_slices[p].with(Option::take).expect("claimed once");
                let slot_base = p * slots_per_part;
                counts.fill(0);
                tags.fill(0);

                macro_rules! count_part {
                    ($on_hash:expr) => {
                        for wp in worker_parts {
                            for &it in &wp[p] {
                                let ls = ((it.hash >> slot_shift) as usize) - slot_base;
                                counts[ls] += 1;
                                tags[ls] |= bloom_tag(it.hash);
                                ($on_hash)(it.hash);
                            }
                        }
                    };
                }
                if let Some(s_slices) = &sbbf_slices {
                    let my_sbbf = s_slices[p].with(Option::take).expect("claimed once");
                    for b in my_sbbf.iter_mut() {
                        b.write([0u32; 8]);
                    }
                    let block_base = p * blocks_per_part;
                    count_part!(|h| {
                        let (bi, mask) = Sbbf256::block_index_and_mask(sbbf_shift, block_base, h);
                        // SAFETY: Every slot in `my_sbbf` was initialized to `[0u32; 8]` above.
                        let blk = unsafe { my_sbbf[bi].assume_init_mut() };
                        for i in 0..8 {
                            blk[i] |= mask[i];
                        }
                    });
                } else {
                    count_part!(|_| {});
                }

                let global_base = part_bases[p];
                let mut local_acc = 0u32;
                for i in 0..slots_per_part {
                    offsets[i] = local_acc;
                    local_acc += counts[i];
                    my_dir[i]
                        .write((((global_base + local_acc) as u64) << 16) | u64::from(tags[i]));
                }
                assert_eq!(local_acc as usize, part_counts[p]);

                for wp in worker_parts {
                    for &it in &wp[p] {
                        let ls = ((it.hash >> slot_shift) as usize) - slot_base;
                        let dst = offsets[ls] as usize;
                        offsets[ls] += 1;
                        my_out[dst].write(it.entry);
                    }
                }
                done_parts.fetch_add(1, AtomicOrdering::Release);
            }
        });

        drop((dir_slices, out_slices, sbbf_slices));
        assert_eq!(done_parts.load(AtomicOrdering::Acquire), RADIX_PARTS);
        // SAFETY: Every partition `0..RADIX_PARTS` completed and initialized every element of its
        // disjoint `dir`, `out`, and (when `fuse_sbbf`) `sbbf_blocks` slices.
        unsafe {
            dir.set_len(num_slots + 1);
            out.set_len(total_rows);
            if fuse_sbbf {
                sbbf_blocks.set_len(sbbf_num_blocks);
            }
        }
        (
            slot_shift,
            dir,
            out,
            fuse_sbbf.then(|| Sbbf256::from_blocks(sbbf_blocks)),
        )
    }

    #[inline(always)]
    pub(crate) fn probe_range(&self, hash: u64) -> Option<(usize, usize)> {
        let slot = (hash >> self.slot_shift) as usize;
        let entry = self.dir[slot + 1];
        if (!entry & u64::from(bloom_tag(hash))) != 0 {
            return None;
        }
        let (start, end) = ((self.dir[slot] >> 16) as usize, (entry >> 16) as usize);
        (start < end).then_some((start, end))
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        let p_bytes = match &self.payload {
            UnchainedPayload::RowIds(v) => v.len() * 4,
            UnchainedPayload::HashedRowIds(v) => v.len() * core::mem::size_of::<(u32, RowId)>(),
            UnchainedPayload::InlineI64(v) => v.len() * core::mem::size_of::<(i64, RowId)>(),
            UnchainedPayload::InlineStr(v) => v.len() * core::mem::size_of::<StrKeyEntry>(),
            UnchainedPayload::InlinePack8 { entries, .. } => {
                entries.len() * core::mem::size_of::<(i64, u64)>()
            }
            UnchainedPayload::InlinePack24 { entries, .. } => {
                entries.len() * core::mem::size_of::<(i64, [u8; 24])>()
            }
        };
        self.dir.len() * 8 + p_bytes
    }
}

#[derive(Debug)]
pub(crate) enum PrimaryIndex {
    Perfect(PerfectArrayTable),
    Unchained(UnchainedTable),
}

#[derive(Debug)]
pub(crate) struct ProjIndex {
    pub(crate) key_mask: u32,
    pub(crate) left_key_cols: Vec<usize>,
    pub(crate) table: UnchainedTable,
}

/// Complete dual-hash join index (`htFull` + optional `htProj` + entry-gated `matched_bits`).
#[derive(Debug)]
pub(crate) struct JoinHashTable {
    pub(crate) seed: u64,
    pub(crate) primary: PrimaryIndex,
    pub(crate) build_key_is_date32: bool,
    pub(crate) build_key_is_binary: bool,
    pub(crate) ht_proj: Vec<ProjIndex>,
    pub(crate) total_build_rows: usize,
    pub(crate) global_build_non_empty: bool,
    pub(crate) null_key_rows: Vec<RowId>,
    pub(crate) has_any_null_build_key: bool,
    pub(crate) matched_bits: Vec<AtomicU64>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<JoinHashTable>();
};

#[inline]
const fn join_df_config(spec: &JoinSpec) -> DynamicFilterConfig {
    let high_penalty = spec.dynamic_filter.high_penalty_pushdown;
    DynamicFilterConfig {
        high_penalty_pushdown: high_penalty,
        probe_build_ratio: if high_penalty { 25.0 } else { 4.0 },
        deduplicated: true,
        tight_ram: false,
    }
}

#[inline]
fn alloc_matched_bits(n_rows: usize, track_matches: bool) -> Vec<AtomicU64> {
    if track_matches {
        (0..n_rows.div_ceil(64))
            .map(|_| AtomicU64::new(0))
            .collect()
    } else {
        Vec::new()
    }
}

fn build_dynamic_filter_for_keys(
    store: &RowBlockStore,
    spec: &JoinSpec,
    indexed: &[(u64, RowId)],
    i64_pairs: &[(i64, RowId)],
    single_i64_key: bool,
    seed: u64,
    exec: Option<&dyn Executor>,
) -> DynamicFilter {
    let probe_col = spec.left_keys[0];
    let cfg = join_df_config(spec);
    if indexed.is_empty() {
        return DynamicFilter::always_false(probe_col, seed);
    }
    if single_i64_key && i64_pairs.len() == indexed.len() {
        let keys: Vec<i64> = i64_pairs.iter().map(|&(k, _)| k).collect();
        return DynamicFilter::build_from_i64(probe_col, keys, seed, cfg, exec);
    }
    let rc0 = spec.right_keys[0];
    let mut key_hashes = Vec::with_capacity(indexed.len());
    let (mut min_s, mut max_s): (Option<ScalarValue>, Option<ScalarValue>) = (None, None);
    let mut has_nan = false;
    let mut exact = Vec::new();
    let mut keep_exact = true;
    let asc = SortKey::asc(0);
    for &(_, rid) in indexed {
        key_hashes.push(store.hash_row_cols(rid, &[rc0], seed));
        let sc = store.read_scalar_col(rid, rc0);
        if sc.is_null_or_absent() {
            continue;
        }
        let is_nan = matches!(sc, ScalarValue::Float64(v) if v.is_nan());
        let already_in_exact = if is_nan { has_nan } else { exact.contains(&sc) };
        if is_nan {
            has_nan = true;
        } else {
            if min_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&sc, m, &asc, CmpMode::Sql3vl) == Ordering::Less)
            {
                min_s = Some(sc.clone());
            }
            if max_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&sc, m, &asc, CmpMode::Sql3vl) == Ordering::Greater)
            {
                max_s = Some(sc.clone());
            }
        }
        if keep_exact && !already_in_exact {
            exact.push(sc);
            if exact.len() > TIER1_MAX_KEYS {
                keep_exact = false;
                exact.clear();
            }
        }
    }
    DynamicFilter::build_from_hashes(
        probe_col,
        key_hashes,
        (!has_nan).then_some(min_s.zip(max_s)).flatten(),
        keep_exact.then_some(exact),
        seed,
        cfg,
        exec,
    )
}

/// Converts a finite IEEE-754 `f64` to an exact `i64` iff it has no fractional part and lies
/// within `i64::MIN..=i64::MAX`.
#[inline]
fn exact_f64_to_i64(f: f64) -> Option<i64> {
    let bits = f.to_bits();
    let abs = bits & 0x7fff_ffff_ffff_ffff;
    if abs == 0 {
        return Some(0);
    }
    if abs >= 0x7ff0_0000_0000_0000 {
        return None;
    }
    let sign = (bits >> 63) != 0;
    let exp = (((abs >> 52) & 0x7ff) as i32) - 1023;
    if !(0..=63).contains(&exp) {
        return None;
    }
    let mant = (abs & ((1u64 << 52) - 1)) | (1u64 << 52);
    if exp == 63 {
        return (sign && mant == (1u64 << 52)).then_some(i64::MIN);
    }
    let mag = if exp < 52 {
        let shift = (52 - exp) as u32;
        if (mant & ((1u64 << shift) - 1)) != 0 {
            return None;
        }
        mant >> shift
    } else {
        mant << ((exp - 52) as u32)
    };
    Some(if sign { -(mag as i64) } else { mag as i64 })
}

#[inline]
fn exact_decimal_to_i64(unscaled: i128, scale: i8) -> Option<i64> {
    if unscaled == 0 {
        return Some(0);
    }
    if scale == 0 {
        i64::try_from(unscaled).ok()
    } else if scale > 0 {
        let p = 10i128.checked_pow(scale as u32)?;
        (unscaled % p == 0)
            .then(|| i64::try_from(unscaled / p).ok())
            .flatten()
    } else {
        let p = 10i128.checked_pow((-i32::from(scale)) as u32)?;
        unscaled.checked_mul(p).and_then(|v| i64::try_from(v).ok())
    }
}

#[inline]
fn exact_variant_to_i64(vref: VariantRef<'_>, build_is_date32: bool) -> Option<i64> {
    if build_is_date32 {
        return match vref {
            VariantRef::Date32(d) => Some(i64::from(d)),
            _ => None,
        };
    }
    match vref {
        VariantRef::Float64(f) => exact_f64_to_i64(f),
        other => other
            .as_decimal()
            .and_then(|(v, s)| exact_decimal_to_i64(v, s)),
    }
}

/// Extracts an exact `i64` probe key compatible with a single-key `Int32`/`Int64` (or `Date32`)
/// build column, returning `None` when the value cannot match any build key of that family.
#[inline]
fn exact_probe_i64_for_build(
    mut col: &ColumnVector<'_>,
    mut phys: usize,
    build_is_date32: bool,
) -> Option<i64> {
    while let ColumnData::Dictionary { keys, values } = &col.data {
        phys = keys.get(phys);
        col = values;
    }
    if col.logical_type == LogicalType::Variant {
        return exact_variant_to_i64(col.variant_ref_at(phys)?, build_is_date32);
    }
    if build_is_date32 {
        return (col.logical_type == LogicalType::Date32)
            .then(|| extract_col_i64(col, phys))
            .flatten();
    }
    match col.logical_type {
        LogicalType::Int32 | LogicalType::Int64 => extract_col_i64(col, phys),
        LogicalType::UInt64 => match &col.data {
            ColumnData::FlatU64(v) => i64::try_from(v[phys]).ok(),
            ColumnData::Constant {
                value: ScalarValue::UInt64(v),
                ..
            } => i64::try_from(*v).ok(),
            _ => None,
        },
        LogicalType::Float64 => {
            super::super::eval_ops::extract_col_f64(col, phys).and_then(exact_f64_to_i64)
        }
        LogicalType::Decimal { scale, .. } => {
            let unscaled = extract_col_i128(col, phys)?;
            exact_decimal_to_i64(unscaled, scale)
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_unchained_radix<P: Copy + Send + Sync>(
    worker_parts: &[RadixBuckets<(i64, P)>],
    total_non_null: usize,
    bounds: (i64, i64),
    spec: &JoinSpec,
    seed: u64,
    build_dynamic_filter: bool,
    df_cfg: DynamicFilterConfig,
    exec: &dyn Executor,
) -> RadixBuildOut<(i64, P), DynamicFilter> {
    let span = if total_non_null > 0 {
        ((bounds.1 as i128) - (bounds.0 as i128)) as u64
    } else {
        0
    };
    let want_fused_sbbf = build_dynamic_filter
        && total_non_null > 2_048
        && span >= TIER1_MAX_DENSE_SPAN
        && DynamicFilter::prefers_sbbf256(total_non_null, df_cfg);
    let (slot_shift, dir, out, fused_sbbf) = UnchainedTable::build_from_packed_radix_64(
        worker_parts,
        total_non_null,
        want_fused_sbbf,
        exec,
    );
    let probe_col = spec.left_keys[0];
    let df_opt = build_dynamic_filter.then(|| {
        if total_non_null == 0 {
            return DynamicFilter::always_false(probe_col, seed);
        }
        if span < TIER1_MAX_DENSE_SPAN || total_non_null <= 2_048 {
            let mut keys = Vec::with_capacity(total_non_null);
            for wp in worker_parts {
                for p in wp {
                    keys.extend(p.iter().map(|it| it.entry.0));
                }
            }
            return DynamicFilter::build_from_i64(probe_col, keys, seed, df_cfg, Some(exec));
        }
        if let Some(sbbf) = fused_sbbf {
            let tier4 = total_non_null > crate::model::columnar::TIER3_MAX_KEYS
                || !df_cfg.deduplicated
                || df_cfg.tight_ram;
            return DynamicFilter::from_sbbf256_i64(
                probe_col,
                sbbf,
                total_non_null,
                bounds,
                seed,
                tier4,
            );
        }
        let worker_hashes: Vec<Vec<Vec<u64>>> = worker_parts
            .iter()
            .map(|wp| {
                wp.iter()
                    .map(|p| p.iter().map(|it| it.hash).collect())
                    .collect()
            })
            .collect();
        DynamicFilter::build_from_i64_radix_shards(
            probe_col,
            &worker_hashes,
            total_non_null,
            bounds,
            seed,
            df_cfg,
            Some(exec),
        )
    });
    (slot_shift, dir, out, df_opt)
}

#[inline(always)]
fn batch_flat_key_i64(b: &VectorBatch<'_>, kc: usize, phys: usize) -> i64 {
    match &b.columns[kc].data {
        ColumnData::FlatI64(ks) => ks[phys],
        ColumnData::FlatI32(ks) => i64::from(ks[phys]),
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_inline_radix_or_seq<P: Copy + Send + Sync>(
    batches: &[&VectorBatch<'_>],
    total_rows: usize,
    bounds: (i64, i64),
    spec: &JoinSpec,
    seed: u64,
    build_dynamic_filter: bool,
    df_cfg: DynamicFilterConfig,
    exec: Option<&dyn Executor>,
    cancel: Option<&dyn CancelToken>,
    scatter_batch: impl Fn(&VectorBatch<'_>, &mut dyn FnMut(RadixItem<(i64, P)>)) + Sync,
) -> Result<RadixBuildOut<(i64, P), DynamicFilter>, EngineError> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(EngineError::Cancelled);
    }
    if let Some(ex) = exec
        && ex.parallelism() > 1
        && total_rows >= 16_384
    {
        let workers = ex.parallelism().min(batches.len()).max(1);
        let next_b = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let per = (total_rows / workers) / RADIX_PARTS + 32;
        type PairSlot<P> = SyncLock<Option<RadixBuckets<(i64, P)>>>;
        let slots: Vec<PairSlot<P>> = (0..workers).map(|_| SyncLock::new(None)).collect();
        ex.run_parallel(workers, &|wid, _| {
            let mut parts: RadixBuckets<(i64, P)> =
                (0..RADIX_PARTS).map(|_| Vec::with_capacity(per)).collect();
            loop {
                if aborted.load(AtomicOrdering::Acquire)
                    || cancel.is_some_and(CancelToken::is_cancelled)
                {
                    aborted.store(true, AtomicOrdering::Release);
                    return;
                }
                let bi = next_b.fetch_add(1, AtomicOrdering::Relaxed);
                if bi >= batches.len() {
                    break;
                }
                let b = batches[bi];
                if !b.is_empty() {
                    scatter_batch(b, &mut |it| {
                        parts[(it.hash >> RADIX_SHIFT) as usize].push(it);
                    });
                }
            }
            slots[wid].with(|dst| *dst = Some(parts));
        });
        if aborted.load(AtomicOrdering::Acquire) || cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(EngineError::Cancelled);
        }
        let worker_parts: Vec<RadixBuckets<(i64, P)>> =
            slots.into_iter().filter_map(SyncLock::into_inner).collect();
        return Ok(finalize_unchained_radix(
            &worker_parts,
            total_rows,
            bounds,
            spec,
            seed,
            build_dynamic_filter,
            df_cfg,
            ex,
        ));
    }
    let mut items = Vec::with_capacity(total_rows);
    for &b in batches {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(EngineError::Cancelled);
        }
        if !b.is_empty() {
            scatter_batch(b, &mut |it| items.push(it));
        }
    }
    let df_opt = build_dynamic_filter.then(|| {
        if total_rows == 0 {
            DynamicFilter::always_false(spec.left_keys[0], seed)
        } else {
            let keys: Vec<i64> = items.iter().map(|it| it.entry.0).collect();
            DynamicFilter::build_from_i64(spec.left_keys[0], keys, seed, df_cfg, exec)
        }
    });
    let (slot_shift, dir, out) = UnchainedTable::build_seq_items(&items);
    Ok((slot_shift, dir, out, df_opt))
}

#[derive(Default)]
struct StrDfSummary {
    min_b: Option<Vec<u8>>,
    max_b: Option<Vec<u8>>,
    exact: Vec<Vec<u8>>,
    keep_exact: bool,
}

impl StrDfSummary {
    fn new(enabled: bool) -> Self {
        Self {
            min_b: None,
            max_b: None,
            exact: Vec::new(),
            keep_exact: enabled,
        }
    }

    #[inline]
    fn record(&mut self, bytes: &[u8]) {
        if self.min_b.as_deref().is_none_or(|m| bytes < m) {
            self.min_b = Some(bytes.to_vec());
        }
        if self.max_b.as_deref().is_none_or(|m| bytes > m) {
            self.max_b = Some(bytes.to_vec());
        }
        if self.keep_exact && !self.exact.iter().any(|x| x.as_slice() == bytes) {
            if self.exact.len() >= TIER1_MAX_KEYS {
                self.keep_exact = false;
                self.exact.clear();
            } else {
                self.exact.push(bytes.to_vec());
            }
        }
    }

    fn merge(&mut self, other: Self) {
        if let Some(mn) = other.min_b
            && self.min_b.as_deref().is_none_or(|m| mn.as_slice() < m)
        {
            self.min_b = Some(mn);
        }
        if let Some(mx) = other.max_b
            && self.max_b.as_deref().is_none_or(|m| mx.as_slice() > m)
        {
            self.max_b = Some(mx);
        }
        if !other.keep_exact {
            self.keep_exact = false;
            self.exact.clear();
        } else if self.keep_exact {
            for v in other.exact {
                if !self.exact.iter().any(|x| x == &v) {
                    if self.exact.len() >= TIER1_MAX_KEYS {
                        self.keep_exact = false;
                        self.exact.clear();
                        break;
                    }
                    self.exact.push(v);
                }
            }
        }
    }

    fn into_dynamic_filter(
        self,
        probe_col: usize,
        hashes: Vec<u64>,
        is_binary: bool,
        seed: u64,
        cfg: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> DynamicFilter {
        if hashes.is_empty() {
            return DynamicFilter::always_false(probe_col, seed);
        }
        let to_scalar = |b: Vec<u8>| {
            if is_binary {
                ScalarValue::Binary(b)
            } else {
                ScalarValue::Utf8(alloc::string::String::from_utf8(b).unwrap_or_else(|e| {
                    alloc::string::String::from_utf8_lossy(e.as_bytes()).into_owned()
                }))
            }
        };
        let bounds = self
            .min_b
            .zip(self.max_b)
            .map(|(a, b)| (to_scalar(a), to_scalar(b)));
        let exact = self
            .keep_exact
            .then(|| self.exact.into_iter().map(to_scalar).collect());
        DynamicFilter::build_from_hashes(probe_col, hashes, bounds, exact, seed, cfg, exec)
    }
}

struct ScalarDfSummary {
    key0_hashes: Vec<u64>,
    min_s: Option<ScalarValue>,
    max_s: Option<ScalarValue>,
    has_nan: bool,
    exact: Vec<ScalarValue>,
    keep_exact: bool,
}

impl ScalarDfSummary {
    fn new(enabled: bool, cap: usize) -> Self {
        Self {
            key0_hashes: if enabled {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            },
            min_s: None,
            max_s: None,
            has_nan: false,
            exact: Vec::new(),
            keep_exact: enabled,
        }
    }

    fn record(&mut self, key0_hash: u64, sc: ScalarValue) {
        self.key0_hashes.push(key0_hash);
        if sc.is_null_or_absent() {
            return;
        }
        let asc = SortKey::asc(0);
        let is_nan = matches!(sc, ScalarValue::Float64(v) if v.is_nan());
        let already = if is_nan {
            self.has_nan
        } else {
            self.exact.contains(&sc)
        };
        if is_nan {
            self.has_nan = true;
        } else {
            if self
                .min_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&sc, m, &asc, CmpMode::Sql3vl) == Ordering::Less)
            {
                self.min_s = Some(sc.clone());
            }
            if self
                .max_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&sc, m, &asc, CmpMode::Sql3vl) == Ordering::Greater)
            {
                self.max_s = Some(sc.clone());
            }
        }
        if self.keep_exact && !already {
            self.exact.push(sc);
            if self.exact.len() > TIER1_MAX_KEYS {
                self.keep_exact = false;
                self.exact.clear();
            }
        }
    }

    fn merge(&mut self, other: Self) {
        let asc = SortKey::asc(0);
        self.key0_hashes.extend(other.key0_hashes);
        self.has_nan |= other.has_nan;
        if let Some(mn) = other.min_s
            && self
                .min_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&mn, m, &asc, CmpMode::Sql3vl) == Ordering::Less)
        {
            self.min_s = Some(mn);
        }
        if let Some(mx) = other.max_s
            && self
                .max_s
                .as_ref()
                .is_none_or(|m| cmp_scalars(&mx, m, &asc, CmpMode::Sql3vl) == Ordering::Greater)
        {
            self.max_s = Some(mx);
        }
        if !other.keep_exact {
            self.keep_exact = false;
            self.exact.clear();
        } else if self.keep_exact {
            for sc in other.exact {
                if !self.exact.contains(&sc) {
                    self.exact.push(sc);
                    if self.exact.len() > TIER1_MAX_KEYS {
                        self.keep_exact = false;
                        self.exact.clear();
                        break;
                    }
                }
            }
        }
    }

    fn into_dynamic_filter(
        self,
        probe_col: usize,
        seed: u64,
        cfg: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> DynamicFilter {
        if self.key0_hashes.is_empty() {
            return DynamicFilter::always_false(probe_col, seed);
        }
        DynamicFilter::build_from_hashes(
            probe_col,
            self.key0_hashes,
            (!self.has_nan)
                .then_some(self.min_s.zip(self.max_s))
                .flatten(),
            self.keep_exact.then_some(self.exact),
            seed,
            cfg,
            exec,
        )
    }
}

impl JoinHashTable {
    /// Returns `Some(layout)` when this build can skip [`RowBlockStore`] completely and store
    /// fixed-width payload tuples directly inside [`UnchainedTable`].
    pub(crate) fn can_build_inline_from_batches(
        flat_schema: &[LogicalType],
        spec: &JoinSpec,
        stats: &BuildKeyStats,
    ) -> Option<InlinePayloadLayout> {
        if !matches!(
            spec.kind,
            JoinKind::Inner | JoinKind::Left | JoinKind::Semi | JoinKind::Anti
        ) || spec.has_residual()
            || spec.right_keys.len() != 1
            || spec.key_null_eq(0)
            || !stats.all_cols_non_null_flat
            || stats.null_keys > 0
            || (stats.non_null_keys > 0
                && PerfectArrayTable::can_use(stats.min_key, stats.max_key, stats.non_null_keys))
        {
            return None;
        }
        InlinePayloadLayout::try_from_schema(flat_schema, spec.right_keys[0])
    }

    fn new_simple(
        seed: u64,
        primary: PrimaryIndex,
        total_build_rows: usize,
        null_key_rows: Vec<RowId>,
        has_any_null_build_key: bool,
        matched_bits: Vec<AtomicU64>,
    ) -> Self {
        Self {
            seed,
            primary,
            build_key_is_date32: false,
            build_key_is_binary: false,
            ht_proj: Vec::new(),
            total_build_rows,
            global_build_non_empty: total_build_rows > 0,
            null_key_rows,
            has_any_null_build_key,
            matched_bits,
        }
    }

    /// Builds an inline fixed-width [`JoinHashTable`] (and optional [`DynamicFilter`]) directly
    /// from build batches, skipping [`RowBlockStore`] construction completely.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_inline_from_batches(
        batches: &[&VectorBatch<'_>],
        layout: InlinePayloadLayout,
        stats: &BuildKeyStats,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        exec: Option<&dyn Executor>,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        let (total_rows, df_cfg, kc, bounds) = (
            stats.total_rows,
            join_df_config(spec),
            layout.key_col,
            (stats.min_key, stats.max_key),
        );
        macro_rules! run_inline {
            ($var:ident, $scatter:expr) => {{
                let (slot_shift, dir, entries, df_opt) = build_inline_radix_or_seq(
                    batches,
                    total_rows,
                    bounds,
                    spec,
                    seed,
                    build_dynamic_filter,
                    df_cfg,
                    exec,
                    cancel,
                    $scatter,
                )?;
                (
                    UnchainedTable {
                        slot_shift,
                        dir,
                        payload: UnchainedPayload::$var { entries, layout },
                    },
                    df_opt,
                )
            }};
        }

        let (ut, df_opt) = if layout.payload_bytes <= 8 {
            let pcol_opt = layout.single_u64_payload_col;
            run_inline!(InlinePack8, |b, emit| {
                let sel = b.sel.as_deref();
                if let Some(pcol) = pcol_opt
                    && sel.is_none()
                {
                    let n = b.raw_len;
                    macro_rules! fast_pair {
                        ($ks:expr, $ps:expr, $conv:expr) => {{
                            for r in 0..n {
                                let k = $ks[r];
                                emit(RadixItem {
                                    hash: hash_numeric_i64(k, seed),
                                    entry: (k, ($conv)($ps[r])),
                                });
                            }
                            return;
                        }};
                    }
                    match (&b.columns[kc].data, &b.columns[pcol].data) {
                        (ColumnData::FlatI64(ks), ColumnData::FlatF64(ps)) => {
                            fast_pair!(ks, ps, f64::to_bits)
                        }
                        (ColumnData::FlatI64(ks), ColumnData::FlatI64(ps)) => {
                            fast_pair!(ks, ps, |x: i64| x as u64)
                        }
                        (ColumnData::FlatI64(ks), ColumnData::FlatU64(ps)) => {
                            fast_pair!(ks, ps, |x: u64| x)
                        }
                        _ => {}
                    }
                }
                for i in 0..b.len() {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    let k = batch_flat_key_i64(b, kc, phys);
                    let mut buf = [0u8; 8];
                    if layout.payload_bytes > 0 {
                        layout.pack_row_bytes(b, phys, &mut buf);
                    }
                    emit(RadixItem {
                        hash: hash_numeric_i64(k, seed),
                        entry: (k, u64::from_le_bytes(buf)),
                    });
                }
            })
        } else {
            run_inline!(InlinePack24, |b, emit| {
                let sel = b.sel.as_deref();
                for i in 0..b.len() {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    let k = batch_flat_key_i64(b, kc, phys);
                    let mut buf = [0u8; 24];
                    layout.pack_row_bytes(b, phys, &mut buf);
                    emit(RadixItem {
                        hash: hash_numeric_i64(k, seed),
                        entry: (k, buf),
                    });
                }
            })
        };

        Ok((
            Self::new_simple(
                seed,
                PrimaryIndex::Unchained(ut),
                total_rows,
                Vec::new(),
                false,
                Vec::new(),
            ),
            df_opt,
        ))
    }

    /// Builds [`JoinHashTable`] over all rows currently stored in `store`.
    pub(crate) fn build(
        store: &RowBlockStore,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        exec: Option<&dyn Executor>,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        Self::build_with_stats_and_batches(
            store,
            None,
            spec,
            seed,
            build_dynamic_filter,
            exec,
            None,
            None,
        )
    }

    /// Builds [`JoinHashTable`] over `store`, optionally reusing precomputed [`BuildKeyStats`]
    /// and source build batches `batches` for vectorized `StringView` / 64-shard radix builds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_stats_and_batches(
        store: &RowBlockStore,
        batches: Option<&[&VectorBatch<'_>]>,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        exec: Option<&dyn Executor>,
        cancel: Option<&dyn CancelToken>,
        precomputed_stats: Option<&BuildKeyStats>,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(EngineError::Cancelled);
        }
        let n_rows = store.len();
        let n_keys = spec.right_keys.len();
        let track_matches = matches!(spec.kind, JoinKind::Right | JoinKind::Full);
        let default_null_eq = matches!(spec.kind, JoinKind::LeftDelim | JoinKind::RightDelim);
        let dedup_build = spec.kind == JoinKind::RightDelim;
        let build_key0_ty = unwrap_dict_type(&store.schema()[spec.right_keys[0]]);
        let build_key_is_date32 = n_keys == 1 && build_key0_ty == LogicalType::Date32;
        let build_key_is_binary = n_keys == 1 && build_key0_ty == LogicalType::Binary;
        let single_i64_key = n_keys == 1
            && matches!(
                build_key0_ty,
                LogicalType::Int32 | LogicalType::Int64 | LogicalType::Date32
            );
        let single_str_key =
            n_keys == 1 && matches!(build_key0_ty, LogicalType::Utf8 | LogicalType::Binary);

        let track_proj = spec.kind == JoinKind::Mark && n_keys > 1 && n_keys <= 16;

        // Parallel build fast path for large single-key integral tables (`PerfectArray` or
        // 64-way radix `UnchainedTable` sharing precomputed hash shards with `DynamicFilter`).
        if let Some(ex) = exec
            && ex.parallelism() > 1
            && n_rows >= 16_384
            && !dedup_build
            && !track_proj
            && single_i64_key
            && !build_key_is_date32
            && !spec.key_null_eq(0)
        {
            return Self::build_parallel_i64(
                store,
                spec,
                seed,
                build_dynamic_filter,
                track_matches,
                ex,
                cancel,
                precomputed_stats,
            );
        }

        // Vectorized single-key `Utf8`/`Binary` inline `StringView` build (64-shard parallel
        // radix when `n_rows >= 16_384 && parallelism > 1`, sequential inline otherwise).
        if single_str_key
            && !dedup_build
            && !spec.key_null_eq(0)
            && let Some(refs) = batches
        {
            return Self::build_str_from_batches(
                refs,
                n_rows,
                build_key_is_binary,
                spec,
                seed,
                build_dynamic_filter,
                track_matches,
                exec,
                cancel,
            );
        }

        // 64-shard parallel radix build for large multi-key and general non-integral joins.
        if let Some(ex) = exec
            && ex.parallelism() > 1
            && n_rows >= 16_384
            && !dedup_build
            && !track_proj
            && !single_i64_key
        {
            return Self::build_parallel_general(
                store,
                spec,
                seed,
                build_dynamic_filter,
                track_matches,
                build_key_is_binary,
                ex,
                cancel,
            );
        }

        let mut indexed: Vec<(u64, RowId)> = Vec::with_capacity(n_rows);
        let mut i64_pairs: Vec<(i64, RowId)> = Vec::new();
        let mut null_key_rows: Vec<RowId> = Vec::new();
        let (mut min_i64, mut max_i64) = (i64::MAX, i64::MIN);
        let mut has_any_null_build_key = false;

        let mut proj_masks: Vec<u32> = Vec::new();
        let mut dedup_slots = if dedup_build {
            vec![u32::MAX; (n_rows * 2).next_power_of_two().max(16)]
        } else {
            Vec::new()
        };
        let dedup_mask = dedup_slots.len().saturating_sub(1);

        for r in 0..n_rows {
            if (r & 1023) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(EngineError::Cancelled);
            }
            let rid = RowId(r as u32);
            let (mut bad_null, mut non_null_mask) = (false, 0u32);
            for (ki, &rc) in spec.right_keys.iter().enumerate() {
                if store.is_null_col(rid, rc) {
                    if !spec.key_null_eq(ki) {
                        bad_null = true;
                        has_any_null_build_key = true;
                    }
                } else if ki < 32 {
                    non_null_mask |= 1u32 << ki;
                }
            }
            if bad_null {
                null_key_rows.push(rid);
                if track_proj && non_null_mask != 0 && !proj_masks.contains(&non_null_mask) {
                    proj_masks.push(non_null_mask);
                }
                continue;
            }

            let h = store.hash_row_cols(rid, &spec.right_keys, seed);
            if dedup_build {
                let mut slot = (h as usize) & dedup_mask;
                let mut is_dup = false;
                while dedup_slots[slot] != u32::MAX {
                    if store.eq_stored_rows(
                        RowId(dedup_slots[slot]),
                        rid,
                        &spec.right_keys,
                        &spec.null_eq,
                        default_null_eq,
                    ) {
                        is_dup = true;
                        break;
                    }
                    slot = (slot + 1) & dedup_mask;
                }
                if is_dup {
                    continue;
                }
                dedup_slots[slot] = rid.0;
            }

            indexed.push((h, rid));
            if single_i64_key && let Some(v) = store.read_i64_col(rid, spec.right_keys[0]) {
                min_i64 = min_i64.min(v);
                max_i64 = max_i64.max(v);
                i64_pairs.push((v, rid));
            }
        }

        let df_opt = (build_dynamic_filter && n_keys >= 1 && !spec.key_null_eq(0)).then(|| {
            build_dynamic_filter_for_keys(
                store,
                spec,
                &indexed,
                &i64_pairs,
                single_i64_key && !build_key_is_date32,
                seed,
                exec,
            )
        });

        let primary = if single_i64_key
            && i64_pairs.len() == indexed.len()
            && PerfectArrayTable::can_use(min_i64, max_i64, i64_pairs.len())
        {
            PrimaryIndex::Perfect(PerfectArrayTable::build(&i64_pairs, min_i64, max_i64))
        } else if single_i64_key && i64_pairs.len() == indexed.len() {
            let inline_keys: Vec<i64> = i64_pairs.iter().map(|&(k, _)| k).collect();
            PrimaryIndex::Unchained(UnchainedTable::build(&indexed, Some(&inline_keys)))
        } else {
            PrimaryIndex::Unchained(UnchainedTable::build_hashed_rids(&indexed))
        };

        let mut ht_proj = Vec::new();
        if track_proj {
            for k in 0..n_keys {
                let m = 1u32 << k;
                if !proj_masks.contains(&m) {
                    proj_masks.push(m);
                }
            }
            for mask in proj_masks {
                let (mut rcols, mut lcols) = (Vec::new(), Vec::new());
                for k in 0..n_keys {
                    if (mask & (1u32 << k)) != 0 {
                        rcols.push(spec.right_keys[k]);
                        lcols.push(spec.left_keys[k]);
                    }
                }
                let proj_entries: Vec<(u64, RowId)> = (0..n_rows)
                    .map(|r| RowId(r as u32))
                    .filter(|&rid| rcols.iter().all(|&c| !store.is_null_col(rid, c)))
                    .map(|rid| (store.hash_row_cols(rid, &rcols, seed), rid))
                    .collect();
                ht_proj.push(ProjIndex {
                    key_mask: mask,
                    left_key_cols: lcols,
                    table: UnchainedTable::build(&proj_entries, None),
                });
            }
        }

        let matched_bits = alloc_matched_bits(n_rows, track_matches);

        Ok((
            Self {
                seed,
                primary,
                build_key_is_date32,
                build_key_is_binary,
                ht_proj,
                total_build_rows: n_rows,
                global_build_non_empty: n_rows > 0,
                null_key_rows,
                has_any_null_build_key,
                matched_bits,
            },
            df_opt,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_str_from_batches(
        batches: &[&VectorBatch<'_>],
        n_rows: usize,
        build_key_is_binary: bool,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        track_matches: bool,
        exec: Option<&dyn Executor>,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        let rc0 = spec.right_keys[0];
        let mut bases = Vec::with_capacity(batches.len());
        let mut acc = 0usize;
        for &b in batches {
            bases.push(acc);
            acc += b.len();
        }
        debug_assert_eq!(acc, n_rows);

        let scatter_one = |b: &VectorBatch<'_>,
                           base_rid: usize,
                           df: &mut StrDfSummary,
                           nulls: &mut Vec<RowId>,
                           emit: &mut dyn FnMut(RadixItem<StrKeyEntry>)| {
            let col = &b.columns[rc0];
            let sel = b.sel.as_deref();
            if let ColumnData::StringView { views, buffers } = &col.data {
                let bufs = buffers.as_slice();
                if sel.is_none() && col.is_fast_all_valid() {
                    for (i, &sv) in views[..b.raw_len].iter().enumerate() {
                        let h = hash_string_view(sv, bufs, seed);
                        if build_dynamic_filter {
                            df.record(sv.as_bytes(bufs));
                        }
                        emit(RadixItem {
                            hash: h,
                            entry: encode_sv_key_entry(sv, h, RowId((base_rid + i) as u32)),
                        });
                    }
                    return;
                }
                for i in 0..b.len() {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    let rid = RowId((base_rid + i) as u32);
                    if !col.is_valid(phys) {
                        nulls.push(rid);
                        continue;
                    }
                    let sv = views[phys];
                    let h = hash_string_view(sv, bufs, seed);
                    if build_dynamic_filter {
                        df.record(sv.as_bytes(bufs));
                    }
                    emit(RadixItem {
                        hash: h,
                        entry: encode_sv_key_entry(sv, h, rid),
                    });
                }
                return;
            }
            for i in 0..b.len() {
                let phys = sel.map_or(i, |s| s[i] as usize);
                let rid = RowId((base_rid + i) as u32);
                if col_row_is_null(col, phys) {
                    nulls.push(rid);
                    continue;
                }
                let bytes = extract_col_bytes(col, phys).unwrap_or(&[]);
                let h = hash_bytes(bytes, seed);
                if build_dynamic_filter {
                    df.record(bytes);
                }
                emit(RadixItem {
                    hash: h,
                    entry: encode_bytes_key_entry(bytes, h, rid),
                });
            }
        };

        let df_cfg = join_df_config(spec);
        let (slot_shift, dir, entries, null_key_rows, df_opt) = if let Some(ex) = exec
            && ex.parallelism() > 1
            && n_rows >= 16_384
        {
            let workers = ex.parallelism().min(batches.len()).max(1);
            let next_b = AtomicUsize::new(0);
            let aborted = AtomicBool::new(false);
            let per = (n_rows / workers) / RADIX_PARTS + 32;
            type StrWorkerOut = (RadixBuckets<StrKeyEntry>, Vec<RowId>, StrDfSummary);
            let slots: Vec<SyncLock<Option<StrWorkerOut>>> =
                (0..workers).map(|_| SyncLock::new(None)).collect();
            ex.run_parallel(workers, &|wid, _| {
                let mut parts: RadixBuckets<StrKeyEntry> =
                    (0..RADIX_PARTS).map(|_| Vec::with_capacity(per)).collect();
                let mut local_nulls = Vec::new();
                let mut local_df = StrDfSummary::new(build_dynamic_filter);
                loop {
                    if aborted.load(AtomicOrdering::Acquire)
                        || cancel.is_some_and(CancelToken::is_cancelled)
                    {
                        aborted.store(true, AtomicOrdering::Release);
                        return;
                    }
                    let bi = next_b.fetch_add(1, AtomicOrdering::Relaxed);
                    if bi >= batches.len() {
                        break;
                    }
                    let b = batches[bi];
                    if !b.is_empty() {
                        scatter_one(b, bases[bi], &mut local_df, &mut local_nulls, &mut |it| {
                            parts[(it.hash >> RADIX_SHIFT) as usize].push(it);
                        });
                    }
                }
                slots[wid].with(|dst| *dst = Some((parts, local_nulls, local_df)));
            });
            if aborted.load(AtomicOrdering::Acquire)
                || cancel.is_some_and(CancelToken::is_cancelled)
            {
                return Err(EngineError::Cancelled);
            }
            let mut worker_parts = Vec::with_capacity(workers);
            let mut all_nulls = Vec::new();
            let mut merged_df = StrDfSummary::new(build_dynamic_filter);
            for slot in slots {
                if let Some((parts, nulls, df)) = slot.into_inner() {
                    worker_parts.push(parts);
                    all_nulls.extend(nulls);
                    if build_dynamic_filter {
                        merged_df.merge(df);
                    }
                }
            }
            let total_non_null = n_rows - all_nulls.len();
            let (slot_shift, dir, entries, _) = UnchainedTable::build_from_packed_radix_64(
                &worker_parts,
                total_non_null,
                false,
                ex,
            );
            let df_opt = build_dynamic_filter.then(|| {
                let mut hashes = Vec::with_capacity(total_non_null);
                for wp in &worker_parts {
                    for p in wp {
                        hashes.extend(p.iter().map(|it| it.hash));
                    }
                }
                merged_df.into_dynamic_filter(
                    spec.left_keys[0],
                    hashes,
                    build_key_is_binary,
                    seed,
                    df_cfg,
                    Some(ex),
                )
            });
            (slot_shift, dir, entries, all_nulls, df_opt)
        } else {
            let mut items = Vec::with_capacity(n_rows);
            let mut all_nulls = Vec::new();
            let mut df_sum = StrDfSummary::new(build_dynamic_filter);
            for (bi, &b) in batches.iter().enumerate() {
                if cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(EngineError::Cancelled);
                }
                if !b.is_empty() {
                    scatter_one(b, bases[bi], &mut df_sum, &mut all_nulls, &mut |it| {
                        items.push(it);
                    });
                }
            }
            let (slot_shift, dir, entries) = UnchainedTable::build_seq_items(&items);
            let df_opt = build_dynamic_filter.then(|| {
                let hashes: Vec<u64> = items.iter().map(|it| it.hash).collect();
                df_sum.into_dynamic_filter(
                    spec.left_keys[0],
                    hashes,
                    build_key_is_binary,
                    seed,
                    df_cfg,
                    exec,
                )
            });
            (slot_shift, dir, entries, all_nulls, df_opt)
        };

        let has_any_null_build_key = !null_key_rows.is_empty();
        let matched_bits = alloc_matched_bits(n_rows, track_matches);
        let mut ht = Self::new_simple(
            seed,
            PrimaryIndex::Unchained(UnchainedTable {
                slot_shift,
                dir,
                payload: UnchainedPayload::InlineStr(entries),
            }),
            n_rows,
            null_key_rows,
            has_any_null_build_key,
            matched_bits,
        );
        ht.build_key_is_binary = build_key_is_binary;
        Ok((ht, df_opt))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_parallel_general(
        store: &RowBlockStore,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        track_matches: bool,
        build_key_is_binary: bool,
        ex: &dyn Executor,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        let n_rows = store.len();
        let n_keys = spec.right_keys.len();
        let rc0 = spec.right_keys[0];
        let want_df = build_dynamic_filter && n_keys >= 1 && !spec.key_null_eq(0);

        let worker_outs = parallel_range_chunks_checked(n_rows, ex, cancel, |start, end| {
            let per = (end - start) / RADIX_PARTS + 16;
            let mut parts: RadixBuckets<(u32, RowId)> =
                (0..RADIX_PARTS).map(|_| Vec::with_capacity(per)).collect();
            let mut local_nulls = Vec::new();
            let mut local_df = ScalarDfSummary::new(want_df, end - start);
            for r in start..end {
                if (r & 1023) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(EngineError::Cancelled);
                }
                let rid = RowId(r as u32);
                let mut bad_null = false;
                for (ki, &rc) in spec.right_keys.iter().enumerate() {
                    if store.is_null_col(rid, rc) && !spec.key_null_eq(ki) {
                        bad_null = true;
                        break;
                    }
                }
                if bad_null {
                    local_nulls.push(rid);
                    continue;
                }
                let h = store.hash_row_cols(rid, &spec.right_keys, seed);
                parts[(h >> RADIX_SHIFT) as usize].push(RadixItem {
                    hash: h,
                    entry: (h as u32, rid),
                });
                if want_df {
                    let h0 = if n_keys == 1 {
                        h
                    } else {
                        store.hash_row_cols(rid, &[rc0], seed)
                    };
                    local_df.record(h0, store.read_scalar_col(rid, rc0));
                }
            }
            Ok((parts, local_nulls, local_df))
        })?;

        let mut worker_parts = Vec::with_capacity(worker_outs.len());
        let mut null_key_rows = Vec::new();
        let mut merged_df = ScalarDfSummary::new(want_df, 0);
        for (parts, nulls, df) in worker_outs {
            worker_parts.push(parts);
            null_key_rows.extend(nulls);
            if want_df {
                merged_df.merge(df);
            }
        }
        let total_non_null = n_rows - null_key_rows.len();
        let (slot_shift, dir, entries, _) =
            UnchainedTable::build_from_packed_radix_64(&worker_parts, total_non_null, false, ex);
        let df_opt = want_df.then(|| {
            merged_df.into_dynamic_filter(spec.left_keys[0], seed, join_df_config(spec), Some(ex))
        });

        let has_any_null_build_key = !null_key_rows.is_empty();
        let matched_bits = alloc_matched_bits(n_rows, track_matches);
        let mut ht = Self::new_simple(
            seed,
            PrimaryIndex::Unchained(UnchainedTable {
                slot_shift,
                dir,
                payload: UnchainedPayload::HashedRowIds(entries),
            }),
            n_rows,
            null_key_rows,
            has_any_null_build_key,
            matched_bits,
        );
        ht.build_key_is_binary = build_key_is_binary;
        Ok((ht, df_opt))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_parallel_i64(
        store: &RowBlockStore,
        spec: &JoinSpec,
        seed: u64,
        build_dynamic_filter: bool,
        track_matches: bool,
        ex: &dyn Executor,
        cancel: Option<&dyn CancelToken>,
        precomputed_stats: Option<&BuildKeyStats>,
    ) -> Result<(Self, Option<DynamicFilter>), EngineError> {
        let n_rows = store.len();
        let rc0 = spec.right_keys[0];

        let (min_i64, max_i64, total_non_null, null_key_rows, has_any_null_build_key) =
            if let Some(st) = precomputed_stats
                && (st.null_keys == 0 || spec.kind != JoinKind::Mark)
            {
                (
                    st.min_key,
                    st.max_key,
                    st.non_null_keys,
                    Vec::new(),
                    st.null_keys > 0,
                )
            } else {
                let stats = parallel_range_chunks_checked(n_rows, ex, cancel, |start, end| {
                    let (mut mn, mut mx, mut cnt, mut nulls) =
                        (i64::MAX, i64::MIN, 0usize, Vec::new());
                    store.scan_i64_col_range(rc0, start, end, |rid, opt_k| match opt_k {
                        Some(k) => {
                            mn = mn.min(k);
                            mx = mx.max(k);
                            cnt += 1;
                        }
                        None => nulls.push(rid),
                    });
                    Ok((mn, mx, cnt, nulls))
                })?;
                let (mut mn_all, mut mx_all, mut non_null, mut nulls_all) =
                    (i64::MAX, i64::MIN, 0usize, Vec::new());
                for (mn, mx, cnt, nulls) in stats {
                    if cnt > 0 {
                        mn_all = mn_all.min(mn);
                        mx_all = mx_all.max(mx);
                        non_null += cnt;
                    }
                    nulls_all.extend(nulls);
                }
                let has_null = !nulls_all.is_empty();
                (mn_all, mx_all, non_null, nulls_all, has_null)
            };
        let df_cfg = join_df_config(spec);

        let (primary, df_opt) = if PerfectArrayTable::can_use(min_i64, max_i64, total_non_null) {
            let perf = PerfectArrayTable::build_from_store_parallel(
                store,
                rc0,
                min_i64,
                max_i64,
                total_non_null,
                ex,
            );
            let df_opt = build_dynamic_filter.then(|| {
                if total_non_null == 0 {
                    return DynamicFilter::always_false(spec.left_keys[0], seed);
                }
                let mut keys = Vec::with_capacity(total_non_null);
                store.scan_i64_col_range(rc0, 0, n_rows, |_, opt_k| {
                    if let Some(k) = opt_k {
                        keys.push(k);
                    }
                });
                DynamicFilter::build_from_i64(spec.left_keys[0], keys, seed, df_cfg, Some(ex))
            });
            (PrimaryIndex::Perfect(perf), df_opt)
        } else {
            let worker_parts = parallel_range_chunks_checked(n_rows, ex, cancel, |start, end| {
                let per = (end - start) / RADIX_PARTS + 16;
                let mut parts: RadixBuckets<(i64, RowId)> =
                    (0..RADIX_PARTS).map(|_| Vec::with_capacity(per)).collect();
                store.scan_i64_col_range(rc0, start, end, |rid, opt_k| {
                    if let Some(k) = opt_k {
                        let h = hash_numeric_i64(k, seed);
                        parts[(h >> RADIX_SHIFT) as usize].push(RadixItem {
                            hash: h,
                            entry: (k, rid),
                        });
                    }
                });
                Ok(parts)
            })?;
            let (slot_shift, dir, pairs, df_opt) = finalize_unchained_radix(
                &worker_parts,
                total_non_null,
                (min_i64, max_i64),
                spec,
                seed,
                build_dynamic_filter,
                df_cfg,
                ex,
            );
            (
                PrimaryIndex::Unchained(UnchainedTable {
                    slot_shift,
                    dir,
                    payload: UnchainedPayload::InlineI64(pairs),
                }),
                df_opt,
            )
        };

        let matched_bits = alloc_matched_bits(n_rows, track_matches);
        Ok((
            Self::new_simple(
                seed,
                primary,
                n_rows,
                null_key_rows,
                has_any_null_build_key,
                matched_bits,
            ),
            df_opt,
        ))
    }

    /// Propagates global build-side NULL / non-empty flags for partitioned `Mark` joins.
    #[inline]
    pub(crate) fn set_global_mark_flags(&mut self, global_has_null: bool, global_non_empty: bool) {
        self.has_any_null_build_key |= global_has_null;
        self.global_build_non_empty |= global_non_empty;
    }

    #[inline]
    #[must_use]
    pub(crate) const fn kind(&self) -> JoinTableKind {
        match self.primary {
            PrimaryIndex::Perfect(_) => JoinTableKind::PerfectArray,
            PrimaryIndex::Unchained(_) => JoinTableKind::Unchained,
        }
    }

    /// Entry-gated read-first match marker avoiding cross-core RFO storms on hot build rows.
    #[inline(always)]
    pub(crate) fn mark_matched(&self, rid: RowId) {
        let idx = rid.0 as usize;
        let (word, mask) = (&self.matched_bits[idx >> 6], 1u64 << (idx & 63));
        if (word.load(AtomicOrdering::Relaxed) & mask) == 0 {
            word.fetch_or(mask, AtomicOrdering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn is_matched(&self, rid: RowId) -> bool {
        let idx = rid.0 as usize;
        (self.matched_bits[idx >> 6].load(AtomicOrdering::Acquire) & (1u64 << (idx & 63))) != 0
    }

    #[must_use]
    pub(crate) fn index_memory_bytes(&self) -> usize {
        let prim = match &self.primary {
            PrimaryIndex::Perfect(p) => p.memory_bytes(),
            PrimaryIndex::Unchained(u) => u.memory_bytes(),
        };
        prim + self
            .ht_proj
            .iter()
            .map(|p| p.table.memory_bytes())
            .sum::<usize>()
            + self.null_key_rows.len() * 4
            + self.matched_bits.len() * 8
    }

    /// Returns `true` when right-side columns are stored inline inside [`UnchainedTable`] rather
    /// than in [`RowBlockStore`].
    #[inline]
    #[must_use]
    pub(crate) fn has_inline_payload(&self) -> bool {
        matches!(
            self.primary,
            PrimaryIndex::Unchained(UnchainedTable {
                payload: UnchainedPayload::InlinePack8 { .. }
                    | UnchainedPayload::InlinePack24 { .. },
                ..
            })
        )
    }

    /// Gathers optional right-side build rows directly from inline [`UnchainedTable`] storage
    /// (used by the general/non-fast probe fallback when [`RowBlockStore`] was skipped).
    pub(crate) fn gather_inline_optional_cols(
        &self,
        right_rows: &[Option<RowId>],
    ) -> Vec<ColumnVector<'static>> {
        let PrimaryIndex::Unchained(ut) = &self.primary else {
            unreachable!("gather_inline_optional_cols called on non-inline table");
        };
        let n = right_rows.len();
        let mut bm: Option<ValidityBitmap> = None;
        for (i, r) in right_rows.iter().enumerate() {
            if r.is_none() {
                bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(i);
            }
        }
        match &ut.payload {
            UnchainedPayload::InlinePack8 { entries, layout } => {
                let gathered: Vec<_> = right_rows
                    .iter()
                    .map(|r| r.map_or((0, 0), |rid| entries[rid.0 as usize]))
                    .collect();
                layout.materialize_pack8(&gathered, bm.as_ref())
            }
            UnchainedPayload::InlinePack24 { entries, layout } => {
                let gathered: Vec<_> = right_rows
                    .iter()
                    .map(|r| r.map_or((0, [0u8; 24]), |rid| entries[rid.0 as usize]))
                    .collect();
                layout.materialize_pack24(&gathered, bm.as_ref())
            }
            _ => unreachable!("gather_inline_optional_cols called on RowId payload"),
        }
    }

    /// Looks up all matching build [`RowId`]s in `htFull` for physical row `phys` of `probe_batch`.
    #[inline]
    pub(crate) fn probe_row_matches(
        &self,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
        out_rids: &mut Vec<RowId>,
    ) {
        out_rids.clear();
        let default_null_eq = matches!(spec.kind, JoinKind::LeftDelim | JoinKind::RightDelim);
        match &self.primary {
            PrimaryIndex::Perfect(perf) => {
                let col = &probe_batch.columns[spec.left_keys[0]];
                if !col_row_is_null(col, phys)
                    && let Some(k) = exact_probe_i64_for_build(col, phys, self.build_key_is_date32)
                {
                    out_rids.extend_from_slice(perf.probe_i64(k));
                }
            }
            PrimaryIndex::Unchained(ut) => {
                let h = hash_batch_key_cols(probe_batch, phys, &spec.left_keys, self.seed);
                let Some((s, e)) = ut.probe_range(h) else {
                    return;
                };
                match &ut.payload {
                    UnchainedPayload::InlineI64(pairs) => {
                        let col = &probe_batch.columns[spec.left_keys[0]];
                        let probe_ty = unwrap_dict_type(&col.logical_type);
                        let inline_compat = if self.build_key_is_date32 {
                            probe_ty == LogicalType::Date32
                        } else {
                            matches!(probe_ty, LogicalType::Int32 | LogicalType::Int64)
                        };
                        if inline_compat
                            && !col_row_is_null(col, phys)
                            && let Some(pk) = extract_col_i64(col, phys)
                        {
                            for &(k, rid) in &pairs[s..e] {
                                if k == pk {
                                    out_rids.push(rid);
                                }
                            }
                            return;
                        }
                        for &(_, rid) in &pairs[s..e] {
                            if store.eq_row_vs_batch_mapped(
                                rid,
                                probe_batch,
                                phys,
                                &spec.right_keys,
                                &spec.left_keys,
                                &spec.null_eq,
                                default_null_eq,
                            ) {
                                out_rids.push(rid);
                            }
                        }
                    }
                    UnchainedPayload::InlineStr(entries) => {
                        let col = &probe_batch.columns[spec.left_keys[0]];
                        if !col_row_is_null(col, phys) {
                            let probe_ty = unwrap_dict_type(&col.logical_type);
                            let str_compat = matches!(
                                (self.build_key_is_binary, probe_ty),
                                (false, LogicalType::Utf8) | (true, LogicalType::Binary)
                            );
                            if str_compat && let ColumnData::StringView { views, .. } = &col.data {
                                let sv = views[phys];
                                let (sv_lo, sv_hi) = if sv.is_inline() {
                                    sv.words_u64()
                                } else {
                                    (sv.head_u64(), h)
                                };
                                for ent in &entries[s..e] {
                                    if ent.lo == sv_lo
                                        && ent.hi == sv_hi
                                        && (sv.is_inline()
                                            || store.eq_row_vs_batch_mapped(
                                                ent.rid,
                                                probe_batch,
                                                phys,
                                                &spec.right_keys,
                                                &spec.left_keys,
                                                &spec.null_eq,
                                                default_null_eq,
                                            ))
                                    {
                                        out_rids.push(ent.rid);
                                    }
                                }
                                return;
                            }
                            for ent in &entries[s..e] {
                                if store.eq_row_vs_batch_mapped(
                                    ent.rid,
                                    probe_batch,
                                    phys,
                                    &spec.right_keys,
                                    &spec.left_keys,
                                    &spec.null_eq,
                                    default_null_eq,
                                ) {
                                    out_rids.push(ent.rid);
                                }
                            }
                        }
                    }
                    UnchainedPayload::HashedRowIds(entries) => {
                        let h32 = h as u32;
                        for &(eh, rid) in &entries[s..e] {
                            if eh == h32
                                && store.eq_row_vs_batch_mapped(
                                    rid,
                                    probe_batch,
                                    phys,
                                    &spec.right_keys,
                                    &spec.left_keys,
                                    &spec.null_eq,
                                    default_null_eq,
                                )
                            {
                                out_rids.push(rid);
                            }
                        }
                    }
                    UnchainedPayload::InlinePack8 { entries, .. } => {
                        self.probe_inline_slice(entries, s, e, probe_batch, phys, spec, out_rids);
                    }
                    UnchainedPayload::InlinePack24 { entries, .. } => {
                        self.probe_inline_slice(entries, s, e, probe_batch, phys, spec, out_rids);
                    }
                    UnchainedPayload::RowIds(rids) => {
                        for &rid in &rids[s..e] {
                            if store.eq_row_vs_batch_mapped(
                                rid,
                                probe_batch,
                                phys,
                                &spec.right_keys,
                                &spec.left_keys,
                                &spec.null_eq,
                                default_null_eq,
                            ) {
                                out_rids.push(rid);
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn probe_inline_slice<P>(
        &self,
        entries: &[(i64, P)],
        s: usize,
        e: usize,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
        out_rids: &mut Vec<RowId>,
    ) {
        let col = &probe_batch.columns[spec.left_keys[0]];
        if !col_row_is_null(col, phys)
            && let Some(pk) = exact_probe_i64_for_build(col, phys, self.build_key_is_date32)
        {
            for (idx, &(k, _)) in entries[s..e].iter().enumerate() {
                if k == pk {
                    out_rids.push(RowId((s + idx) as u32));
                }
            }
        }
    }

    #[inline]
    fn visit_proj_3vl(
        &self,
        proj: &ProjIndex,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
        mut on_match: impl FnMut(RowId) -> bool,
    ) -> bool {
        let ph = hash_batch_key_cols(probe_batch, phys, &proj.left_key_cols, self.seed);
        let Some((s, e)) = proj.table.probe_range(ph) else {
            return false;
        };
        let mut check =
            |rid: RowId| row_may_match_3vl(store, rid, probe_batch, phys, spec) && on_match(rid);
        match &proj.table.payload {
            UnchainedPayload::RowIds(rids) => rids[s..e].iter().any(|&rid| check(rid)),
            UnchainedPayload::InlineI64(pairs) => pairs[s..e].iter().any(|&(_, rid)| check(rid)),
            _ => false,
        }
    }

    pub(super) fn any_cand_residual_not_false(
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        cands: &[RowId],
        spec: &JoinSpec,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<bool, EngineError> {
        if cands.is_empty() {
            return Ok(false);
        }
        if !spec.has_residual() {
            return Ok(true);
        }
        let mut l_rows = Vec::with_capacity(cands.len().min(BATCH_SIZE));
        let mut r_rows = Vec::with_capacity(cands.len().min(BATCH_SIZE));
        for chunk in cands.chunks(BATCH_SIZE) {
            l_rows.clear();
            l_rows.resize(chunk.len(), phys as u32);
            r_rows.clear();
            r_rows.extend(chunk.iter().copied().map(Some));
            let comb = materialize_join_chunk(probe_batch, &l_rows, store, &r_rows, 0, budget)?;
            if eval_residual_3vl(&comb, spec)?
                .into_iter()
                .any(|flag| flag != Some(false))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Checks via `htProj` (and residual predicate when present) whether any build row yields SQL
    /// 3VL `UNKNOWN` against probe row `phys`.
    pub(crate) fn probe_mark_has_null_match(
        &self,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        phys: usize,
        spec: &JoinSpec,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<bool, EngineError> {
        if !self.global_build_non_empty {
            return Ok(false);
        }
        let (n_keys, has_res) = (spec.left_keys.len(), spec.has_residual());
        let check_all = || {
            if !has_res {
                return Ok(true);
            }
            let all: Vec<RowId> = (0..self.total_build_rows as u32).map(RowId).collect();
            Self::any_cand_residual_not_false(store, probe_batch, phys, &all, spec, budget)
        };
        if n_keys == 1 {
            if spec.key_null_eq(0) {
                return Ok(false);
            }
            let p_null = col_row_is_null(&probe_batch.columns[spec.left_keys[0]], phys);
            if !p_null && !self.has_any_null_build_key {
                return Ok(false);
            }
            return if p_null {
                check_all()
            } else if !has_res {
                Ok(true)
            } else {
                Self::any_cand_residual_not_false(
                    store,
                    probe_batch,
                    phys,
                    &self.null_key_rows,
                    spec,
                    budget,
                )
            };
        }

        let (mut probe_non_null_mask, mut probe_has_null, mut any_null_eq) = (0u32, false, false);
        for (ki, &lc) in spec.left_keys.iter().enumerate() {
            let neq = spec.key_null_eq(ki);
            any_null_eq |= neq;
            if col_row_is_null(&probe_batch.columns[lc], phys) {
                probe_has_null |= !neq;
            } else if ki < 32 {
                probe_non_null_mask |= 1u32 << ki;
            }
        }
        if !probe_has_null && !self.has_any_null_build_key {
            return Ok(false);
        }
        if probe_non_null_mask == 0 && !any_null_eq {
            return check_all();
        }

        let mut cands = Vec::new();
        let mut hit = |rid: RowId| -> bool {
            if !has_res {
                return true;
            }
            cands.push(rid);
            false
        };
        if n_keys > 16 || probe_non_null_mask == 0 {
            for r in 0..self.total_build_rows {
                let rid = RowId(r as u32);
                if row_may_match_3vl(store, rid, probe_batch, phys, spec) && hit(rid) {
                    return Ok(true);
                }
            }
            return Self::any_cand_residual_not_false(
                store,
                probe_batch,
                phys,
                &cands,
                spec,
                budget,
            );
        }

        let mut scan_null_rows = false;
        if probe_has_null {
            let target_mask = if self
                .ht_proj
                .iter()
                .any(|p| p.key_mask == probe_non_null_mask)
            {
                probe_non_null_mask
            } else {
                scan_null_rows = true;
                1u32 << probe_non_null_mask.trailing_zeros()
            };
            if self
                .ht_proj
                .iter()
                .find(|p| p.key_mask == target_mask)
                .is_some_and(|p| self.visit_proj_3vl(p, store, probe_batch, phys, spec, &mut hit))
            {
                return Ok(true);
            }
        }
        if self.has_any_null_build_key {
            for proj in &self.ht_proj {
                if (proj.key_mask & probe_non_null_mask) == proj.key_mask
                    && self.visit_proj_3vl(proj, store, probe_batch, phys, spec, &mut hit)
                {
                    return Ok(true);
                }
            }
            scan_null_rows = true;
        }
        if scan_null_rows {
            for &rid in &self.null_key_rows {
                if row_may_match_3vl(store, rid, probe_batch, phys, spec) && hit(rid) {
                    return Ok(true);
                }
            }
        }
        Self::any_cand_residual_not_false(store, probe_batch, phys, &cands, spec, budget)
    }
}

/// Returns `true` iff `(probe_row, build_row)` does not evaluate to definite `FALSE` on any key.
#[inline]
pub(super) fn row_may_match_3vl(
    store: &RowBlockStore,
    rid: RowId,
    probe_batch: &VectorBatch<'_>,
    phys: usize,
    spec: &JoinSpec,
) -> bool {
    for (ki, (&lc, &rc)) in spec.left_keys.iter().zip(&spec.right_keys).enumerate() {
        let (p_null, b_null) = (
            col_row_is_null(&probe_batch.columns[lc], phys),
            store.is_null_col(rid, rc),
        );
        if p_null || b_null {
            if spec.key_null_eq(ki) && (p_null != b_null) {
                return false;
            }
            continue;
        }
        if !store.eq_row_vs_batch_mapped(rid, probe_batch, phys, &[rc], &[lc], &[false], false) {
            return false;
        }
    }
    true
}
