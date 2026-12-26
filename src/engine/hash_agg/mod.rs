//! Adaptive vectorized hash aggregation with 4-way ungrouped SIMD paths, specialized integer
//! hash tables, adaptive radix partitioning, and bounded-memory external sort-merge spill.
//!
//! Architecture:
//! - **Ungrouped (`group_by.is_empty()`):** 4-way unrolled accumulators directly over flat
//!   non-null slices (`&[i64]`, `&[f64]`, `&[i32]`) with `O(threads)` final combine.
//! - **Worker-local hash table:** Each worker aggregates into an L2-resident local hash table
//!   (`Int64AggTable` for single integer/date/timestamp keys; `StringAggTable` for single string
//!   keys; `GeneralAggTable` with 8-byte salted directory entries and dense key/string arenas for
//!   multi-key and other key types).
//! - **Radix-partitioned aggregation (`> 16_384` groups or budget pressure):** Workers flush local
//!   state into 64 radix partitions (`hash >> 58`) and scatter subsequent rows; a single outer
//!   [`Executor::run_parallel`] merges disjoint partitions lock-free.
//! - **Spill & identical-key skew fallback:** When [`BudgetPool`] denies a reservation or enters
//!   pressure with [`SpillIo`] configured, records flush as sorted runs to [`SpillIo`] and finish
//!   via a `k`-way external sort-merge folding identical keys in `O(1)` memory.

mod grouping_sets;
mod spill;
mod state;
mod table;
#[cfg(test)]
mod tests;
mod ungrouped;

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{AggOp, AggregateSpec};
use crate::model::columnar::hash::{hash_bytes, hash_bytes_long, hash_i64, hash_inline_words};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, LogicalType, OwnedBatch, VectorBatch,
};

use super::budget::{BudgetPool, MemoryReservation};
use super::pipeline::{BatchSink, CollectBatchSink, LockedSeqSink, SharedSeqSink};
use super::radix_partition::{RadixBucket, RadixPartitionStore};
use super::row_store::MultiplexedSpillAppender;
use super::sort::{col_row_is_null, spill_chunk_rows_for_budget};
use super::{EngineError, check_col, unwrap_dict_type};
use grouping_sets::eval_grouping_bitmask;
pub(crate) use grouping_sets::{WorkerGroupingSetsState, merge_grouping_sets_workers_into_sink};
use spill::{SpillRun, external_sort_merge_runs_into_sink, write_sorted_partial_run};
pub(crate) use state::agg_state_kind;
use state::{
    AggStateKind, GroupAggStates, VariantNum, extract_bytes, extract_f64, extract_i64,
    partial_batch_schema,
};
use table::LocalTable;
pub(crate) use ungrouped::UngroupedState;

/// Maximum distinct groups held in a worker-local hash table when multiple workers run
/// concurrently before switching to radix-partitioned aggregation.
pub(crate) const LOCAL_HT_LIMIT: usize = 16_384;
/// Number of radix partitions (`2^6`) selected by the top 6 bits of the 64-bit group hash.
pub(super) const NUM_PARTITIONS: usize = 64;
const BUCKET_SHIFT: u32 = 64 - NUM_PARTITIONS.trailing_zeros();
const COMPACT_SLAB_ROWS: usize = 1024;
const STR_SLAB_BYTES: usize = 16 * 1024;
const STR_TAG_LONG: u8 = 126;
const STR_TAG_NULL: u8 = 127;
pub(super) const EMPTY_GROUP_U32: u32 = u32::MAX;
pub(super) const EMPTY_DIR_U64: u64 = u64::MAX;

struct SlabBudget {
    staged_bytes: usize,
    reservation: MemoryReservation,
}

impl SlabBudget {
    #[cold]
    #[inline(never)]
    fn try_alloc<R>(
        &mut self,
        bytes: usize,
        alloc: impl FnOnce() -> Result<R, ()>,
    ) -> Result<R, EngineError> {
        let next = self
            .staged_bytes
            .checked_add(bytes)
            .ok_or(EngineError::OutOfMemory)?;
        self.reservation.set_usage(next)?;
        match alloc() {
            Ok(v) => {
                self.staged_bytes = next;
                Ok(v)
            }
            Err(()) => {
                let _ = self.reservation.set_usage(self.staged_bytes);
                Err(EngineError::OutOfMemory)
            }
        }
    }
}

#[derive(Default)]
struct IntSlab<K> {
    keys: Vec<K>,
    vals: Vec<f64>,
    null_vals: Vec<u16>,
}

#[derive(Default)]
struct IntSlabSeries<K> {
    slabs: Vec<IntSlab<K>>,
    active: IntSlab<K>,
}

impl<K> IntSlabSeries<K> {
    #[cold]
    #[inline(never)]
    fn roll(&mut self, bytes: &mut usize, budget: &mut SlabBudget) -> Result<(), EngineError> {
        let has_active = self.active.keys.capacity() != 0;
        let cap = if has_active { COMPACT_SLAB_ROWS } else { 128 };
        let need = cap
            .checked_mul(core::mem::size_of::<K>() + 8)
            .ok_or(EngineError::OutOfMemory)?;
        let next = budget.try_alloc(need, || {
            let (mut keys, mut vals) = (Vec::new(), Vec::new());
            keys.try_reserve_exact(cap).map_err(|_| ())?;
            vals.try_reserve_exact(cap).map_err(|_| ())?;
            if has_active {
                self.slabs.try_reserve(1).map_err(|_| ())?;
            }
            Ok(IntSlab {
                keys,
                vals,
                null_vals: Vec::new(),
            })
        })?;
        if has_active {
            let full = core::mem::replace(&mut self.active, next);
            self.slabs.push(full);
        } else {
            self.active = next;
        }
        *bytes += need;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn grow_null_vals(
        &mut self,
        bytes: &mut usize,
        budget: &mut SlabBudget,
    ) -> Result<(), EngineError> {
        let add = self
            .active
            .null_vals
            .capacity()
            .clamp(16, COMPACT_SLAB_ROWS);
        let need = add * 2;
        budget.try_alloc(need, || {
            self.active.null_vals.try_reserve_exact(add).map_err(|_| ())
        })?;
        *bytes += need;
        Ok(())
    }

    #[inline(always)]
    fn push(
        &mut self,
        k: K,
        v: f64,
        is_null_val: bool,
        bytes: &mut usize,
        budget: &mut SlabBudget,
    ) -> Result<(), EngineError> {
        if self.active.keys.len() == self.active.keys.capacity() {
            self.roll(bytes, budget)?;
        }
        if is_null_val {
            if self.active.null_vals.len() == self.active.null_vals.capacity() {
                self.grow_null_vals(bytes, budget)?;
            }
            self.active.null_vals.push(self.active.vals.len() as u16);
        }
        self.active.keys.push(k);
        self.active.vals.push(v);
        Ok(())
    }
}

#[derive(Default)]
struct StrSlab {
    data: Vec<u8>,
    rows: usize,
}

#[derive(Default)]
struct CompactIntBucket {
    i32s: IntSlabSeries<i32>,
    i64s: IntSlabSeries<i64>,
    null_key_count: u64,
    null_key_sum: f64,
    null_key_has_sum: bool,
    rows: usize,
    bytes: usize,
}

impl CompactIntBucket {
    #[inline(always)]
    fn push_i32(
        &mut self,
        k: i32,
        v: f64,
        is_null_val: bool,
        budget: &mut SlabBudget,
    ) -> Result<(), EngineError> {
        self.i32s.push(k, v, is_null_val, &mut self.bytes, budget)?;
        self.rows += 1;
        Ok(())
    }

    #[inline(always)]
    fn push_i64(
        &mut self,
        k: i64,
        v: f64,
        is_null_val: bool,
        budget: &mut SlabBudget,
    ) -> Result<(), EngineError> {
        if let Ok(k32) = i32::try_from(k) {
            return self.push_i32(k32, v, is_null_val, budget);
        }
        self.i64s.push(k, v, is_null_val, &mut self.bytes, budget)?;
        self.rows += 1;
        Ok(())
    }

    #[inline(always)]
    fn push_null_key(&mut self, v: f64, is_null_val: bool) {
        self.rows += 1;
        self.null_key_count += 1;
        if !is_null_val {
            self.null_key_sum += v;
            self.null_key_has_sum = true;
        }
    }
}

#[derive(Default)]
struct CompactStrBucket {
    slabs: Vec<StrSlab>,
    active: StrSlab,
    rows: usize,
    bytes: usize,
}

impl CompactStrBucket {
    #[cold]
    #[inline(never)]
    fn roll_slab(&mut self, min_need: usize, budget: &mut SlabBudget) -> Result<(), EngineError> {
        let has_active = self.active.data.capacity() != 0;
        let cap = min_need.max(if has_active { STR_SLAB_BYTES } else { 2048 });
        let data = budget.try_alloc(cap, || {
            let mut data = Vec::new();
            data.try_reserve_exact(cap).map_err(|_| ())?;
            if has_active {
                self.slabs.try_reserve(1).map_err(|_| ())?;
            }
            Ok(data)
        })?;
        let next = StrSlab { data, rows: 0 };
        if has_active {
            let full = core::mem::replace(&mut self.active, next);
            self.slabs.push(full);
        } else {
            self.active = next;
        }
        self.bytes += cap;
        Ok(())
    }

    #[inline(always)]
    fn push_str(
        &mut self,
        key: Option<&[u8]>,
        v: f64,
        is_null_val: bool,
        budget: &mut SlabBudget,
    ) -> Result<(), EngineError> {
        let (ktag, key_bytes) = match key {
            None => (STR_TAG_NULL, 0),
            Some(b) if b.len() < STR_TAG_LONG as usize => (b.len() as u8, b.len()),
            Some(b) => (STR_TAG_LONG, 4 + b.len()),
        };
        let need = 1 + if is_null_val { 0 } else { 8 } + key_bytes;
        if self.active.data.len() + need > self.active.data.capacity() {
            self.roll_slab(need, budget)?;
        }
        let dst = &mut self.active.data;
        dst.push(if is_null_val { 0x80 } else { 0 } | ktag);
        if !is_null_val {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(b) = key {
            if ktag == STR_TAG_LONG {
                dst.extend_from_slice(&(b.len() as u32).to_le_bytes());
            }
            dst.extend_from_slice(b);
        }
        self.active.rows += 1;
        self.rows += 1;
        Ok(())
    }
}

enum CompactBucket {
    Int(CompactIntBucket),
    Str(CompactStrBucket),
}

impl CompactBucket {
    #[inline]
    const fn total_rows(&self) -> usize {
        match self {
            Self::Int(b) => b.rows,
            Self::Str(b) => b.rows,
        }
    }
    #[inline]
    const fn in_memory_bytes(&self) -> usize {
        match self {
            Self::Int(b) => b.bytes,
            Self::Str(b) => b.bytes,
        }
    }
    #[inline(always)]
    fn as_int_mut(&mut self) -> &mut CompactIntBucket {
        let Self::Int(b) = self else { unreachable!() };
        b
    }
    #[inline(always)]
    fn as_str_mut(&mut self) -> &mut CompactStrBucket {
        let Self::Str(b) = self else { unreachable!() };
        b
    }
}

#[derive(Clone, Copy)]
enum CompactRawKind {
    Int { key_col: usize, val_col: usize },
    Str { key_col: usize, val_col: usize },
}

fn compact_raw_kind(spec: &AggregateSpec, input_schema: &[LogicalType]) -> Option<CompactRawKind> {
    if spec.group_by.len() != 1 {
        return None;
    }
    let val_col = GroupAggStates::fused_count_sum_f64_col(&spec.aggs, input_schema).ok()??;
    let key_col = spec.group_by[0];
    match unwrap_dict_type(&input_schema[key_col]) {
        LogicalType::Int64 | LogicalType::Int32 | LogicalType::Date32 => {
            Some(CompactRawKind::Int { key_col, val_col })
        }
        LogicalType::Utf8 | LogicalType::Binary => Some(CompactRawKind::Str { key_col, val_col }),
        _ => None,
    }
}

#[inline(always)]
fn extract_f64_opt(vcol: &ColumnVector<'_>, phys: usize) -> (f64, bool) {
    if col_row_is_null(vcol, phys) {
        (0.0, true)
    } else {
        extract_f64(vcol, phys).map_or((0.0, true), |x| (x, false))
    }
}

/// Slab-backed compact radix partition buffer for high-cardinality single-key `[CountStar, Sum(f64)]`
/// aggregation: stores `(i32, f64)` SoA slabs (12 B/row) or packed `[len|bytes]` + `f64` slabs
/// (~24 B/row) without `StringView` or stored hash arrays, cutting 18-thread RSS by ~40–50%.
struct CompactRawPartitions {
    kind: CompactRawKind,
    buckets: Vec<CompactBucket>,
    budget: SlabBudget,
}

impl CompactRawPartitions {
    fn new(kind: CompactRawKind, reservation: MemoryReservation) -> Self {
        let buckets = (0..NUM_PARTITIONS)
            .map(|_| match kind {
                CompactRawKind::Int { .. } => CompactBucket::Int(CompactIntBucket::default()),
                CompactRawKind::Str { .. } => CompactBucket::Str(CompactStrBucket::default()),
            })
            .collect();
        Self {
            kind,
            buckets,
            budget: SlabBudget {
                staged_bytes: 0,
                reservation,
            },
        }
    }

    fn into_parts(self) -> (Vec<CompactBucket>, MemoryReservation) {
        (self.buckets, self.budget.reservation)
    }

    fn push_batch(&mut self, batch: &VectorBatch<'_>, seed: u64) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }
        let sel = batch.sel.as_deref();
        let Self {
            kind,
            buckets,
            budget,
        } = self;
        let null_b = (crate::model::columnar::hash::hash_null_key(seed) >> BUCKET_SHIFT) as usize;
        match *kind {
            CompactRawKind::Int { key_col, val_col } => {
                let (kcol, vcol) = (&batch.columns[key_col], &batch.columns[val_col]);
                if sel.is_none()
                    && kcol.is_fast_all_valid()
                    && vcol.is_fast_all_valid()
                    && let ColumnData::FlatF64(vals) = &vcol.data
                {
                    match &kcol.data {
                        ColumnData::FlatI64(ks) => {
                            for (&k, &v) in ks[..n].iter().zip(&vals[..n]) {
                                let b = (hash_i64(k, seed) >> BUCKET_SHIFT) as usize;
                                buckets[b].as_int_mut().push_i64(k, v, false, budget)?;
                            }
                            return Ok(());
                        }
                        ColumnData::FlatI32(ks) => {
                            for (&k, &v) in ks[..n].iter().zip(&vals[..n]) {
                                let b = (hash_i64(i64::from(k), seed) >> BUCKET_SHIFT) as usize;
                                buckets[b].as_int_mut().push_i32(k, v, false, budget)?;
                            }
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    let (v, v_null) = extract_f64_opt(vcol, phys);
                    if col_row_is_null(kcol, phys) {
                        buckets[null_b].as_int_mut().push_null_key(v, v_null);
                    } else {
                        let k = extract_i64(kcol, phys).unwrap_or(0);
                        let b = (hash_i64(k, seed) >> BUCKET_SHIFT) as usize;
                        buckets[b].as_int_mut().push_i64(k, v, v_null, budget)?;
                    }
                }
            }
            CompactRawKind::Str { key_col, val_col } => {
                let (kcol, vcol) = (&batch.columns[key_col], &batch.columns[val_col]);
                if sel.is_none()
                    && kcol.is_fast_all_valid()
                    && vcol.is_fast_all_valid()
                    && let ColumnData::FlatF64(vals) = &vcol.data
                {
                    #[inline(always)]
                    fn push_sv(
                        sv: &crate::model::columnar::StringView,
                        bufs: &[crate::model::columnar::BufferBacking<'_>],
                        single: Option<&[u8]>,
                        v: f64,
                        seed: u64,
                        buckets: &mut [CompactBucket],
                        budget: &mut SlabBudget,
                    ) -> Result<(), EngineError> {
                        let (h, slice) = if let Some(inl) = sv.inline_bytes() {
                            let (lo, hi) = sv.words_u64();
                            (hash_inline_words(lo, hi, seed), inl)
                        } else {
                            let off = sv.offset().unwrap_or(0) as usize;
                            let buf = single.unwrap_or_else(|| {
                                bufs[sv.buf_idx().unwrap_or(0) as usize].as_slice()
                            });
                            let s = &buf[off..off + sv.len()];
                            (hash_bytes_long(s, seed), s)
                        };
                        buckets[(h >> BUCKET_SHIFT) as usize].as_str_mut().push_str(
                            Some(slice),
                            v,
                            false,
                            budget,
                        )
                    }
                    if let ColumnData::StringView { views, buffers } = &kcol.data {
                        let bufs = buffers.as_slice();
                        let single = (bufs.len() == 1).then(|| bufs[0].as_slice());
                        for (sv, &v) in views[..n].iter().zip(&vals[..n]) {
                            push_sv(sv, bufs, single, v, seed, buckets, budget)?;
                        }
                        return Ok(());
                    }
                    if let ColumnData::Dictionary { keys, values } = &kcol.data
                        && values.is_fast_all_valid()
                        && let ColumnData::StringView { views, buffers } = &values.data
                    {
                        let bufs = buffers.as_slice();
                        let single = (bufs.len() == 1).then(|| bufs[0].as_slice());
                        for (i, &v) in vals[..n].iter().enumerate() {
                            push_sv(&views[keys.get(i)], bufs, single, v, seed, buckets, budget)?;
                        }
                        return Ok(());
                    }
                }
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    let (v, v_null) = extract_f64_opt(vcol, phys);
                    if col_row_is_null(kcol, phys) {
                        buckets[null_b]
                            .as_str_mut()
                            .push_str(None, v, v_null, budget)?;
                    } else {
                        let s = extract_bytes(kcol, phys).unwrap_or(&[]);
                        let b = (hash_bytes(s, seed) >> BUCKET_SHIFT) as usize;
                        buckets[b]
                            .as_str_mut()
                            .push_str(Some(s), v, v_null, budget)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Computes the output schema of hash aggregation (`group_by` columns followed by `aggs`).
pub(crate) fn aggregate_output_schema(
    input_schema: &[LogicalType],
    spec: &AggregateSpec,
) -> Result<Vec<LogicalType>, EngineError> {
    let n = input_schema.len();
    let mut out = Vec::with_capacity(spec.group_by.len() + spec.aggs.len());
    for &c in &spec.group_by {
        check_col(c, n)?;
        out.push(unwrap_dict_type(&input_schema[c]));
    }
    let is_num = |c: usize| {
        let ty = unwrap_dict_type(&input_schema[c]);
        ty.is_numeric() || ty == LogicalType::Variant
    };
    let sum_ty = |c: usize| match unwrap_dict_type(&input_schema[c]) {
        LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64 => Ok(LogicalType::Decimal {
            precision: 38,
            scale: 0,
        }),
        LogicalType::Decimal { scale, .. } => Ok(LogicalType::Decimal {
            precision: 38,
            scale,
        }),
        LogicalType::Float64 | LogicalType::Variant => Ok(LogicalType::Float64),
        _ => Err(EngineError::TypeMismatch("SUM requires a numeric column")),
    };
    for &agg in &spec.aggs {
        let ty = match agg {
            AggOp::CountStar => LogicalType::Int64,
            AggOp::Count(c) | AggOp::CountDistinct(c) | AggOp::ApproxCountDistinct(c) => {
                check_col(c, n)?;
                LogicalType::Int64
            }
            AggOp::Sum(c) | AggOp::SumDistinct(c) => {
                check_col(c, n)?;
                sum_ty(c)?
            }
            AggOp::Avg(c) | AggOp::AvgDistinct(c) => {
                check_col(c, n)?;
                if !is_num(c) {
                    return Err(EngineError::TypeMismatch("AVG requires a numeric column"));
                }
                LogicalType::Float64
            }
            AggOp::Min(c) | AggOp::Max(c) => {
                check_col(c, n)?;
                unwrap_dict_type(&input_schema[c])
            }
            AggOp::ApproxQuantile { col: c, .. } => {
                check_col(c, n)?;
                let _ = agg_state_kind(agg, input_schema)?;
                unwrap_dict_type(&input_schema[c])
            }
            AggOp::ApproxQuantileRel { col: c, .. } => {
                check_col(c, n)?;
                let _ = agg_state_kind(agg, input_schema)?;
                LogicalType::Float64
            }
            AggOp::GroupingOrdered { len, .. } => {
                if usize::from(len) > 63 {
                    return Err(EngineError::InvalidPlan(
                        "GROUPING bitmask supports at most 63 grouping columns",
                    ));
                }
                LogicalType::Int64
            }
            AggOp::Grouping(mask) => {
                let selected_bits = if mask == 0 {
                    spec.group_by.len()
                } else {
                    (0..spec.group_by.len().min(64))
                        .filter(|&i| ((mask >> i) & 1) != 0)
                        .count()
                };
                if selected_bits > 63 {
                    return Err(EngineError::InvalidPlan(
                        "GROUPING bitmask supports at most 63 grouping columns",
                    ));
                }
                LogicalType::Int64
            }
        };
        out.push(ty);
    }
    for gs in &spec.grouping_sets {
        for &c in gs {
            if !spec.group_by.contains(&c) {
                return Err(EngineError::InvalidPlan(
                    "GROUPING SETS column must appear in group_by",
                ));
            }
        }
    }
    Ok(out)
}

/// Worker-local grouped aggregation state handed off to the final merge phase with its
/// embedded RAII [`MemoryReservation`].
pub(crate) struct WorkerGroupedState {
    local: Option<LocalTable>,
    local_ht_limit: usize,
    rows_since_flush: usize,
    partitioned: bool,
    raw_partitions: Option<RadixPartitionStore>,
    compact_raw: Option<CompactRawPartitions>,
    partial_partitions: Option<RadixPartitionStore>,
    group_ids_scratch: Vec<u32>,
    input_schema: Vec<LogicalType>,
    partial_schema: Vec<LogicalType>,
    reservation: MemoryReservation,
}

impl WorkerGroupedState {
    pub(crate) fn new(
        spec: &AggregateSpec,
        input_schema: &[LogicalType],
        seed: u64,
        local_ht_limit: usize,
        reservation: MemoryReservation,
    ) -> Result<Self, EngineError> {
        let mut agg_kinds = Vec::with_capacity(spec.aggs.len());
        for &op in &spec.aggs {
            agg_kinds.push(agg_state_kind(op, input_schema)?);
        }
        let key_types: Vec<LogicalType> = spec
            .group_by
            .iter()
            .map(|&c| unwrap_dict_type(&input_schema[c]))
            .collect();
        let partial_schema = partial_batch_schema(&key_types, &agg_kinds);
        Ok(Self {
            local: Some(LocalTable::new(spec, input_schema, seed)?),
            local_ht_limit,
            rows_since_flush: 0,
            partitioned: false,
            raw_partitions: None,
            compact_raw: None,
            partial_partitions: None,
            group_ids_scratch: Vec::with_capacity(BATCH_SIZE),
            input_schema: input_schema.iter().map(unwrap_dict_type).collect(),
            partial_schema,
            reservation,
        })
    }

    /// Flushes accumulated local pre-aggregation groups into 64 [`RadixPartitionStore`] buckets
    /// and resets the bounded local table for periodic pre-aggregation. Switches immediately to
    /// raw partitioning when reduction is below `1.5x` so high-cardinality keys do not waste
    /// memory duplicating wider partial tuples.
    fn flush_local_to_partial(
        &mut self,
        spec: &AggregateSpec,
        seed: u64,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        self.partitioned = true;
        let Some(table) = self.local.take() else {
            return Ok(());
        };
        let groups = table.num_groups();
        let rows = core::mem::take(&mut self.rows_since_flush);
        let store_hashes = matches!(table, LocalTable::General(_));
        let partial_opt = table.into_partial_batch();
        self.reservation.set_usage(0)?;
        if let Some(pb) = partial_opt {
            let pool = self.reservation.pool().clone();
            let pstore = self.partial_partitions.get_or_insert_with(|| {
                RadixPartitionStore::new(
                    &self.partial_schema,
                    NUM_PARTITIONS,
                    pool.register_default_reservation(),
                )
            });
            let ColumnData::FlatU64(hashes) = &pb.columns[0].data else {
                unreachable!("partial batch column 0 must be FlatU64 hashes");
            };
            pstore.push_batch_with_hashes(&pb, hashes, Some(spilled_counter))?;
        }

        let low_reduction = groups >= 64 && rows.saturating_mul(2) < groups.saturating_mul(3);
        if low_reduction {
            let pool = self.reservation.pool().clone();
            if pool.spill_io().is_none()
                && let Some(kind) = compact_raw_kind(spec, &self.input_schema)
            {
                self.compact_raw = Some(CompactRawPartitions::new(
                    kind,
                    pool.register_default_reservation(),
                ));
            } else {
                let raw = RadixPartitionStore::new(
                    &self.input_schema,
                    NUM_PARTITIONS,
                    pool.register_default_reservation(),
                );
                self.raw_partitions = Some(if store_hashes {
                    raw.with_stored_hashes()
                } else {
                    raw
                });
            }
        } else {
            self.local = Some(LocalTable::new(spec, &self.input_schema, seed)?);
        }
        Ok(())
    }

    pub(crate) fn consume_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        spec: &AggregateSpec,
        seed: u64,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        if let Some(table) = self.local.as_mut() {
            table.consume_batch(batch, &mut self.group_ids_scratch)?;
            self.rows_since_flush = self.rows_since_flush.saturating_add(batch.len());
            let est = table.estimated_bytes();
            let over_budget = self.reservation.set_usage(est).is_err();
            let should_spill = self.reservation.should_spill();
            let groups = table.num_groups();
            let over_limit = groups > self.local_ht_limit;
            // Detect near-unique high-cardinality parallel streams early (at 4k groups instead of
            // 16k) so partial_partitions stays tiny (~3 MB across 18 workers).
            let early_high_card = self.local_ht_limit < usize::MAX
                && self.local_ht_limit >= 4_096
                && groups >= 4_096
                && self.rows_since_flush.saturating_mul(10) < groups.saturating_mul(11);
            if over_budget && self.reservation.pool().spill_io().is_none() {
                return Err(EngineError::OutOfMemory);
            }
            if over_limit || early_high_card || over_budget || should_spill {
                self.flush_local_to_partial(spec, seed, spilled_counter)?;
            }
            return Ok(());
        }

        if let Some(compact) = self.compact_raw.as_mut() {
            return compact.push_batch(batch, seed);
        }

        self.raw_partitions
            .as_mut()
            .expect("raw_partitions initialized")
            .push_batch_by_keys(batch, &spec.group_by, seed, Some(spilled_counter))
    }
}

fn emit_seq_batches(
    batches: Vec<OwnedBatch>,
    seq: &mut u64,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    for mut b in batches {
        b.batch_seq = *seq;
        *seq += 1;
        sink.push_batch(b)?;
    }
    Ok(())
}

#[inline]
fn check_pressure(
    table: &LocalTable,
    res: &mut MemoryReservation,
    has_spill: bool,
) -> Result<bool, EngineError> {
    let over = res.set_usage(table.estimated_bytes()).is_err();
    if over || res.should_spill() {
        if has_spill {
            return Ok(true);
        }
        if over {
            return Err(EngineError::OutOfMemory);
        }
    }
    Ok(false)
}

/// Finalizes all workers' [`WorkerGroupedState`]s, streaming output [`OwnedBatch`]es into `sink`
/// so spilled k-way external sort-merge never buffers 100% of output in RAM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_grouped_workers_into_sink(
    workers: Vec<WorkerGroupedState>,
    spec: &AggregateSpec,
    input_schema: &[LogicalType],
    out_schema: &[LogicalType],
    seed: u64,
    budget: &BudgetPool,
    spilled_counter: &AtomicU64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    if workers.is_empty() {
        return Ok(());
    }
    let has_spill = budget.spill_io().is_some();
    let key_types: Vec<LogicalType> = spec
        .group_by
        .iter()
        .map(|&c| unwrap_dict_type(&input_schema[c]))
        .collect();
    let agg_kinds: Vec<AggStateKind> = spec
        .aggs
        .iter()
        .map(|&op| agg_state_kind(op, input_schema))
        .collect::<Result<_, _>>()?;
    let partial_schema = partial_batch_schema(&key_types, &agg_kinds);
    let partial_chunk_rows = spill_chunk_rows_for_budget(&partial_schema, budget.limit());
    let flat_input_schema: Vec<LogicalType> = input_schema.iter().map(unwrap_dict_type).collect();
    let any_partitioned = workers.iter().any(|w| w.partitioned);
    let mut any_spilled = workers.iter().any(|w| {
        w.raw_partitions
            .as_ref()
            .is_some_and(|s| s.buckets().iter().any(RadixBucket::has_spilled))
            || w.partial_partitions
                .as_ref()
                .is_some_and(|s| s.buckets().iter().any(RadixBucket::has_spilled))
    });

    let flush_table_to_run = |table: &mut LocalTable,
                              res: &mut MemoryReservation,
                              runs: &mut Vec<SpillRun>,
                              appender: &mut MultiplexedSpillAppender|
     -> Result<(), EngineError> {
        let spill_io = budget.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
        let drained = core::mem::replace(table, LocalTable::new(spec, input_schema, seed)?);
        res.set_usage(0)?;
        if let Some(tb) = drained.into_partial_batch()
            && let Some(seg) = write_sorted_partial_run(
                tb,
                spec.group_by.len(),
                partial_chunk_rows,
                appender,
                &spill_io,
                spilled_counter,
            )?
        {
            runs.push(seg);
        }
        Ok(())
    };

    let finish_table_or_runs = |mut table: LocalTable,
                                mut res: MemoryReservation,
                                mut runs: Vec<SpillRun>,
                                mut appender: MultiplexedSpillAppender,
                                check_final_mem: bool,
                                seq: &mut u64,
                                out_sink: &mut dyn BatchSink|
     -> Result<(), EngineError> {
        if runs.is_empty() {
            if check_final_mem && res.set_usage(table.estimated_bytes()).is_err() {
                if !has_spill {
                    return Err(EngineError::OutOfMemory);
                }
                flush_table_to_run(&mut table, &mut res, &mut runs, &mut appender)?;
            } else {
                let batches = table.into_batches(out_schema);
                drop(res);
                return emit_seq_batches(batches, seq, out_sink);
            }
        }
        if table.num_groups() > 0 {
            flush_table_to_run(&mut table, &mut res, &mut runs, &mut appender)?;
        }
        drop((table, res, appender));
        external_sort_merge_runs_into_sink(
            runs,
            &key_types,
            &spec.aggs,
            &agg_kinds,
            out_schema,
            budget,
            spilled_counter,
            cancel,
            seq,
            out_sink,
        )
    };

    // Fast path: every worker stayed in its local hash table and nothing spilled.
    if !any_partitioned && !any_spilled {
        let mut iter = workers.into_iter();
        let Some(mut w0) = iter.next() else {
            return Ok(());
        };
        let Some(mut target) = w0.local.take() else {
            return Ok(());
        };
        let (mut target_res, mut group_ids, mut runs, mut appender) = (
            w0.reservation,
            Vec::with_capacity(BATCH_SIZE),
            Vec::<SpillRun>::new(),
            MultiplexedSpillAppender::new(),
        );
        for mut w in iter {
            if let Some(tbl) = w.local.take() {
                let pb_opt = tbl.into_partial_batch();
                drop(w.reservation);
                if let Some(pb) = pb_opt {
                    if runs.is_empty() {
                        target.merge_partial_batch(&pb, &mut group_ids)?;
                        if check_pressure(&target, &mut target_res, has_spill)? {
                            flush_table_to_run(
                                &mut target,
                                &mut target_res,
                                &mut runs,
                                &mut appender,
                            )?;
                        }
                    } else if let Some(seg) = write_sorted_partial_run(
                        pb,
                        spec.group_by.len(),
                        partial_chunk_rows,
                        &mut appender,
                        budget.spill_io().ok_or(EngineError::OutOfMemory)?,
                        spilled_counter,
                    )? {
                        runs.push(seg);
                    }
                }
            }
        }
        let mut seq = 0u64;
        return finish_table_or_runs(target, target_res, runs, appender, false, &mut seq, sink);
    }

    // Radix-partitioned merge path backed by shared `RadixPartitionStore` & compact slab buckets.
    let mut part_raw: Vec<Vec<(usize, RadixBucket)>> =
        (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
    let mut part_compact: Vec<Vec<(usize, CompactBucket)>> =
        (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
    let mut part_partial: Vec<Vec<(usize, RadixBucket)>> =
        (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
    let mut input_reservations: Vec<MemoryReservation> = Vec::new();
    let mut collect_store = |mut store: RadixPartitionStore,
                             dst: &mut [Vec<(usize, RadixBucket)>],
                             reservations: &mut Vec<MemoryReservation>|
     -> Result<(), EngineError> {
        any_spilled |= store.buckets().iter().any(RadixBucket::has_spilled);
        if any_spilled
            && has_spill
            && (budget.is_spillable_under_pressure() || budget.limit() < 2 * 1024 * 1024)
        {
            store.flush_in_memory_to_spill(Some(spilled_counter))?;
        }
        let (buckets, res) = store.into_parts();
        let res_idx = reservations.len();
        reservations.push(res);
        for (p, b) in buckets.into_iter().enumerate() {
            if b.total_rows() > 0 {
                dst[p].push((res_idx, b));
            }
        }
        Ok(())
    };

    for mut w in workers {
        if let Some(tbl) = w.local.take()
            && let Some(pb) = tbl.into_partial_batch()
        {
            let pstore = w.partial_partitions.get_or_insert_with(|| {
                RadixPartitionStore::new(
                    &partial_schema,
                    NUM_PARTITIONS,
                    budget.register_default_reservation(),
                )
            });
            let ColumnData::FlatU64(hashes) = &pb.columns[0].data else {
                unreachable!()
            };
            pstore.push_batch_with_hashes(&pb, hashes, Some(spilled_counter))?;
        }
        drop(w.reservation);
        if let Some(cstore) = w.compact_raw.take() {
            let (buckets, res) = cstore.into_parts();
            let res_idx = input_reservations.len();
            input_reservations.push(res);
            for (p, b) in buckets.into_iter().enumerate() {
                if b.total_rows() > 0 {
                    part_compact[p].push((res_idx, b));
                }
            }
        }
        if let Some(rstore) = w.raw_partitions.take() {
            collect_store(rstore, &mut part_raw, &mut input_reservations)?;
        }
        if let Some(pstore) = w.partial_partitions.take() {
            collect_store(pstore, &mut part_partial, &mut input_reservations)?;
        }
    }

    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        (budget.limit() >= 4096).then(|| Arc::new(budget.clone()) as Arc<dyn BudgetAccount>);
    let mut part_rows = [0usize; NUM_PARTITIONS];
    let mut inmem_parts = Vec::with_capacity(NUM_PARTITIONS);
    let mut spilled_parts = Vec::with_capacity(NUM_PARTITIONS);
    for p in 0..NUM_PARTITIONS {
        let rows: usize = part_raw[p]
            .iter()
            .chain(&part_partial[p])
            .map(|(_, b)| b.total_rows())
            .sum::<usize>()
            + part_compact[p]
                .iter()
                .map(|(_, b)| b.total_rows())
                .sum::<usize>();
        if rows == 0 {
            continue;
        }
        part_rows[p] = rows;
        let is_spilled = part_raw[p]
            .iter()
            .chain(&part_partial[p])
            .any(|(_, b)| b.has_spilled());
        if is_spilled {
            spilled_parts.push(p);
        } else {
            inmem_parts.push(p);
        }
    }
    inmem_parts.sort_unstable_by(|&a, &b| part_rows[b].cmp(&part_rows[a]));
    spilled_parts.sort_unstable_by(|&a, &b| part_rows[b].cmp(&part_rows[a]));

    type PartitionWork = Option<(
        Vec<(usize, RadixBucket)>,
        Vec<(usize, CompactBucket)>,
        Vec<(usize, RadixBucket)>,
    )>;
    let part_work: Vec<SyncLock<PartitionWork>> = part_raw
        .into_iter()
        .zip(part_compact)
        .zip(part_partial)
        .map(|((raw, compact), partial)| {
            SyncLock::new(
                (!raw.is_empty() || !compact.is_empty() || !partial.is_empty())
                    .then_some((raw, compact, partial)),
            )
        })
        .collect();

    let merge_one_partition_into_sink = |p: usize,
                                         part_spilled: bool,
                                         active_workers: usize,
                                         seq: &mut u64,
                                         out_sink: &mut dyn BatchSink|
     -> Result<(), EngineError> {
        let Some((raw_buckets, compact_buckets, partial_buckets)) = part_work[p].with(Option::take)
        else {
            return Ok(());
        };
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        let init_cap = if !part_spilled {
            let partial_rows: usize = partial_buckets.iter().map(|(_, b)| b.total_rows()).sum();
            let raw_rows: usize = raw_buckets
                .iter()
                .map(|(_, b)| b.total_rows())
                .sum::<usize>()
                + compact_buckets
                    .iter()
                    .map(|(_, b)| b.total_rows())
                    .sum::<usize>();
            let max_slots = (budget.limit() / active_workers.max(1) / 64).min(65_536);
            if max_slots >= 512 && (partial_rows > 0 || raw_rows > 0) {
                let est = partial_rows.max(raw_rows / 12);
                ((est.saturating_mul(4) / 3).next_power_of_two()).clamp(256, max_slots)
            } else {
                256
            }
        } else {
            256
        };
        let mut table = LocalTable::with_capacity(spec, input_schema, seed, init_cap)?;
        let mut part_res = budget.register_default_reservation();
        let mut group_ids = Vec::with_capacity(BATCH_SIZE);
        let mut runs: Vec<SpillRun> = Vec::new();
        let mut appender = MultiplexedSpillAppender::new();

        let mut drain_buckets = |buckets: Vec<(usize, RadixBucket)>,
                                 b_schema: &[LogicalType],
                                 is_partial: bool|
         -> Result<(), EngineError> {
            for (res_idx, bucket) in buckets {
                let mem_bytes = bucket.in_memory_bytes();
                bucket.drain_batches_with_hashes_into(
                    b_schema,
                    budget_acct.as_ref(),
                    |batch, hashes| {
                        if cancel.is_cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        if is_partial {
                            table.merge_partial_batch(&batch, &mut group_ids)?;
                        } else {
                            table.consume_batch_with_hashes(
                                &batch,
                                hashes.as_deref(),
                                &mut group_ids,
                            )?;
                        }
                        if check_pressure(&table, &mut part_res, has_spill)? {
                            flush_table_to_run(
                                &mut table,
                                &mut part_res,
                                &mut runs,
                                &mut appender,
                            )?;
                        }
                        Ok(())
                    },
                )?;
                if mem_bytes > 0 {
                    input_reservations[res_idx].release(mem_bytes);
                }
            }
            Ok(())
        };
        drain_buckets(partial_buckets, &partial_schema, true)?;
        drain_buckets(raw_buckets, &flat_input_schema, false)?;
        for (res_idx, bucket) in compact_buckets {
            let mem_bytes = bucket.in_memory_bytes();
            macro_rules! check_and_flush {
                () => {
                    if check_pressure(&table, &mut part_res, has_spill)? {
                        flush_table_to_run(&mut table, &mut part_res, &mut runs, &mut appender)?;
                    }
                };
            }
            match bucket {
                CompactBucket::Int(b) => {
                    macro_rules! drain_int_series {
                        ($series:expr, $conv:expr) => {
                            for slab in $series
                                .slabs
                                .into_iter()
                                .chain(core::iter::once($series.active))
                            {
                                if !slab.keys.is_empty() {
                                    if cancel.is_cancelled() {
                                        return Err(EngineError::Cancelled);
                                    }
                                    let LocalTable::Int64(t) = &mut table else {
                                        unreachable!("compact int slab requires Int64AggTable");
                                    };
                                    t.consume_compact_int_f64(
                                        &slab.keys,
                                        &slab.vals,
                                        &slab.null_vals,
                                        &mut group_ids,
                                        $conv,
                                    );
                                    check_and_flush!();
                                }
                            }
                        };
                    }
                    drain_int_series!(b.i32s, i64::from);
                    drain_int_series!(b.i64s, |x| x);
                    if b.null_key_count > 0 {
                        let LocalTable::Int64(t) = &mut table else {
                            unreachable!("compact int slab requires Int64AggTable");
                        };
                        t.consume_compact_null_keys_f64(
                            b.null_key_count,
                            b.null_key_sum,
                            b.null_key_has_sum,
                        );
                    }
                }
                CompactBucket::Str(b) => {
                    for slab in b.slabs.into_iter().chain(core::iter::once(b.active)) {
                        if slab.rows > 0 {
                            if cancel.is_cancelled() {
                                return Err(EngineError::Cancelled);
                            }
                            let LocalTable::String(t) = &mut table else {
                                unreachable!("compact str slab requires StringAggTable");
                            };
                            t.consume_compact_str_f64(&slab.data, slab.rows)?;
                            check_and_flush!();
                        }
                    }
                }
            }
            if mem_bytes > 0 {
                input_reservations[res_idx].release(mem_bytes);
            }
        }

        finish_table_or_runs(table, part_res, runs, appender, true, seq, out_sink)
    };

    let locked_sink = SyncLock::new(LockedSeqSink::new(sink));
    let run_wave = |parts: &[usize],
                    part_spilled: bool,
                    wave_workers: usize|
     -> Result<(), EngineError> {
        if parts.is_empty() {
            return Ok(());
        }
        if wave_workers <= 1 {
            return locked_sink.with(|inner| {
                for &p in parts {
                    if cancel.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    merge_one_partition_into_sink(p, part_spilled, 1, &mut inner.seq, inner.sink)?;
                }
                Ok(())
            });
        }
        let first_err: SyncLock<Option<EngineError>> = SyncLock::new(None);
        let (next_idx, aborted) = (AtomicUsize::new(0), AtomicBool::new(false));
        exec.run_parallel(wave_workers, &|_, _| {
            let mut shared_sink = SharedSeqSink {
                locked: &locked_sink,
            };
            let mut local_seq = 0u64;
            loop {
                if cancel.is_cancelled() || aborted.load(AtomicOrdering::Relaxed) {
                    break;
                }
                let idx = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                let Some(&p) = parts.get(idx) else {
                    break;
                };
                if let Err(e) = merge_one_partition_into_sink(
                    p,
                    part_spilled,
                    wave_workers,
                    &mut local_seq,
                    &mut shared_sink,
                ) {
                    aborted.store(true, AtomicOrdering::Relaxed);
                    first_err.with(|slot| {
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                    });
                    break;
                }
            }
        });
        if let Some(err) = first_err.into_inner() {
            return Err(err);
        }
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        Ok(())
    };

    // Wave 1: merge all unspilled partitions first at full concurrency so their input RAM is
    // freed before any spilled partitions reload from SpillIo.
    if !inmem_parts.is_empty() {
        let inmem_workers = budget
            .recommended_workers_with_floor(exec.parallelism().min(inmem_parts.len()), 256 * 1024);
        run_wave(&inmem_parts, false, inmem_workers)?;
    }

    // Wave 2: merge spilled partitions with bounded concurrency (never forcing serial fallback
    // when budget headroom allows > 1 concurrent worker).
    if !spilled_parts.is_empty() {
        let spill_workers = budget.recommended_workers_with_floor(
            exec.parallelism().min(spilled_parts.len()),
            512 * 1024,
        );
        run_wave(&spilled_parts, true, spill_workers)?;
    }

    drop(part_work);
    drop(input_reservations);
    Ok(())
}

/// Runs hash aggregation directly over a slice of in-memory [`VectorBatch`]es.
pub fn aggregate_batches(
    batches: &[VectorBatch<'_>],
    input_schema: &[LogicalType],
    spec: &AggregateSpec,
    budget: &BudgetPool,
    hash_seed: u64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(Vec<OwnedBatch>, u64), EngineError> {
    let out_schema = aggregate_output_schema(input_schema, spec)?;
    if spec.aggs.iter().any(|a| {
        matches!(
            a,
            AggOp::CountDistinct(_) | AggOp::SumDistinct(_) | AggOp::AvgDistinct(_)
        )
    }) {
        return aggregate_batches_with_distinct(batches, input_schema, spec, &out_schema, cancel);
    }
    fn feed_batches(
        batches: &[VectorBatch<'_>],
        cancel: &dyn CancelToken,
        mut on_batch: impl FnMut(&VectorBatch<'_>) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        for b in batches {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            on_batch(b)?;
        }
        Ok(())
    }
    if !spec.grouping_sets.is_empty() {
        let spilled = AtomicU64::new(0);
        let mut worker =
            WorkerGroupingSetsState::new(spec, input_schema, hash_seed, usize::MAX, budget)?;
        feed_batches(batches, cancel, |b| {
            worker.consume_batch(b, hash_seed, &spilled)
        })?;
        let mut collect = CollectBatchSink::new();
        merge_grouping_sets_workers_into_sink(
            vec![worker],
            spec,
            input_schema,
            &out_schema,
            hash_seed,
            budget,
            &spilled,
            exec,
            cancel,
            &mut collect,
        )?;
        return Ok((
            collect.into_batches(),
            spilled.load(AtomicOrdering::Relaxed),
        ));
    }
    if spec.group_by.is_empty() {
        let mut st = UngroupedState::new(&spec.aggs, input_schema)?;
        feed_batches(batches, cancel, |b| st.consume_batch(b))?;
        return Ok((vec![st.finish(&out_schema)], 0));
    }

    let spilled = AtomicU64::new(0);
    let local_ht_limit = if exec.parallelism() <= 1 {
        usize::MAX
    } else {
        LOCAL_HT_LIMIT
    };
    let mut worker = WorkerGroupedState::new(
        spec,
        input_schema,
        hash_seed,
        local_ht_limit,
        budget.register_default_reservation(),
    )?;
    feed_batches(batches, cancel, |b| {
        worker.consume_batch(b, spec, hash_seed, &spilled)
    })?;

    let mut collect = CollectBatchSink::new();
    merge_grouped_workers_into_sink(
        vec![worker],
        spec,
        input_schema,
        &out_schema,
        hash_seed,
        budget,
        &spilled,
        exec,
        cancel,
        &mut collect,
    )?;
    Ok((
        collect.into_batches(),
        spilled.load(AtomicOrdering::Relaxed),
    ))
}

fn aggregate_batches_with_distinct(
    batches: &[VectorBatch<'_>],
    input_schema: &[LogicalType],
    spec: &AggregateSpec,
    out_schema: &[LogicalType],
    cancel: &dyn CancelToken,
) -> Result<(Vec<OwnedBatch>, u64), EngineError> {
    use super::eval_ops::OrdScalar;
    use crate::model::columnar::ScalarValue;
    use alloc::collections::BTreeMap;

    let sets: Vec<Vec<usize>> = if spec.grouping_sets.is_empty() {
        vec![spec.group_by.clone()]
    } else {
        spec.grouping_sets.clone()
    };
    let g_len = spec.group_by.len();
    let mut out_cols: Vec<Vec<ScalarValue>> = vec![Vec::new(); out_schema.len()];

    for active in &sets {
        let mut groups: BTreeMap<Vec<OrdScalar>, Vec<Vec<ScalarValue>>> = BTreeMap::new();
        for b in batches {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            for r in 0..b.len() {
                let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                let mut key = Vec::with_capacity(g_len);
                for &gc in &spec.group_by {
                    let v = if active.contains(&gc) {
                        b.columns[gc].slice_row_typed_scalar(phys)
                    } else {
                        ScalarValue::Null
                    };
                    key.push(OrdScalar(v));
                }
                let row: Vec<ScalarValue> = b
                    .columns
                    .iter()
                    .map(|c| c.slice_row_typed_scalar(phys))
                    .collect();
                groups.entry(key).or_default().push(row);
            }
        }
        if groups.is_empty() && active.is_empty() {
            groups.insert(vec![OrdScalar(ScalarValue::Null); g_len], Vec::new());
        }
        for (key, rows) in groups {
            for (gi, k) in key.into_iter().enumerate() {
                out_cols[gi].push(k.0);
            }
            for (ai, &agg) in spec.aggs.iter().enumerate() {
                let out_ty = &out_schema[g_len + ai];
                let val = eval_group_agg(agg, &rows, input_schema, out_ty, &spec.group_by, active)?;
                out_cols[g_len + ai].push(val);
            }
        }
    }
    let nrows = out_cols.first().map_or(0, Vec::len);
    if nrows == 0 {
        return Ok((Vec::new(), 0));
    }
    let cols: Vec<ColumnVector<'static>> = out_schema
        .iter()
        .zip(&out_cols)
        .map(|(ty, vals)| crate::engine::stdlib::scalars_to_column(ty.clone(), vals))
        .collect::<Result<_, _>>()?;
    Ok((vec![OwnedBatch::dense(cols, nrows, 0)], 0))
}

fn eval_group_agg(
    agg: AggOp,
    rows: &[Vec<crate::model::columnar::ScalarValue>],
    _input_schema: &[LogicalType],
    out_ty: &LogicalType,
    full_group_by: &[usize],
    active_cols: &[usize],
) -> Result<crate::model::columnar::ScalarValue, EngineError> {
    use super::eval_ops::OrdScalar;
    use crate::model::columnar::ScalarValue;
    use alloc::collections::BTreeSet;

    let vals_for = |c: usize, distinct: bool| -> Vec<ScalarValue> {
        let iter = rows
            .iter()
            .filter(|r| !r[c].is_null_or_absent())
            .map(|r| r[c].clone());
        if distinct {
            iter.map(OrdScalar)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|o| o.0)
                .collect()
        } else {
            iter.collect()
        }
    };
    let f64_sum_count = |vals: &[ScalarValue]| {
        vals.iter()
            .filter_map(scalar_try_f64)
            .fold((0.0, 0usize), |(s, c), f| (s + f, c + 1))
    };
    let sum_vals = |vals: &[ScalarValue]| -> Result<ScalarValue, EngineError> {
        if let LogicalType::Decimal { precision, scale } = *out_ty {
            let (mut sum, mut count) = (0i128, 0usize);
            for v in vals {
                let x = match *v {
                    ScalarValue::Int32(x) => i128::from(x),
                    ScalarValue::Int64(x) => i128::from(x),
                    ScalarValue::UInt64(x) => i128::from(x),
                    ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => x,
                    _ => continue,
                };
                sum = sum.checked_add(x).ok_or(EngineError::Overflow)?;
                count += 1;
            }
            Ok(if count != 0 {
                ScalarValue::Decimal128 {
                    value: sum,
                    precision,
                    scale,
                }
            } else {
                ScalarValue::Null
            })
        } else {
            let (sum, count) = f64_sum_count(vals);
            Ok(if count != 0 {
                ScalarValue::Float64(sum)
            } else {
                ScalarValue::Null
            })
        }
    };
    let avg_vals = |vals: &[ScalarValue]| {
        let (sum, count) = f64_sum_count(vals);
        if count == 0 {
            ScalarValue::Null
        } else {
            ScalarValue::Float64(sum / count as f64)
        }
    };

    Ok(match agg {
        AggOp::CountStar => ScalarValue::Int64(rows.len() as i64),
        AggOp::Count(c) => ScalarValue::Int64(vals_for(c, false).len() as i64),
        AggOp::CountDistinct(c) | AggOp::ApproxCountDistinct(c) => {
            ScalarValue::Int64(vals_for(c, true).len() as i64)
        }
        AggOp::Sum(c) | AggOp::SumDistinct(c) => {
            sum_vals(&vals_for(c, matches!(agg, AggOp::SumDistinct(_))))?
        }
        AggOp::Avg(c) | AggOp::AvgDistinct(c) => {
            avg_vals(&vals_for(c, matches!(agg, AggOp::AvgDistinct(_))))
        }
        AggOp::Min(c) => vals_for(c, false)
            .into_iter()
            .map(OrdScalar)
            .min()
            .map_or(ScalarValue::Null, |m| m.0),
        AggOp::Max(c) => vals_for(c, false)
            .into_iter()
            .map(OrdScalar)
            .max()
            .map_or(ScalarValue::Null, |m| m.0),
        AggOp::Grouping(mask) => {
            ScalarValue::Int64(eval_grouping_bitmask(full_group_by, active_cols, mask)?)
        }
        AggOp::GroupingOrdered { args, len } => {
            ScalarValue::Int64(grouping_sets::eval_grouping_ordered(
                full_group_by,
                active_cols,
                &args[..usize::from(len).min(args.len())],
            )?)
        }
        AggOp::ApproxQuantile { col, q } | AggOp::ApproxQuantileRel { col, q, .. } => {
            let mut vals: Vec<_> = vals_for(col, false).into_iter().map(OrdScalar).collect();
            if vals.is_empty() {
                ScalarValue::Null
            } else {
                vals.sort();
                vals[(((vals.len() - 1) as f64 * q) as usize).min(vals.len() - 1)]
                    .0
                    .clone()
            }
        }
    })
}

fn scalar_try_f64(v: &crate::model::columnar::ScalarValue) -> Option<f64> {
    use crate::model::columnar::ScalarValue;
    match v {
        ScalarValue::Int32(x) => Some(f64::from(*x)),
        ScalarValue::Int64(x) => Some(*x as f64),
        ScalarValue::UInt64(x) => Some(*x as f64),
        ScalarValue::Float64(x) => Some(*x),
        ScalarValue::Decimal128 { value, scale, .. } => {
            Some(crate::engine::eval_ops::decimal_to_f64(*value, *scale))
        }
        ScalarValue::Int128(x) => Some(*x as f64),
        ScalarValue::Variant(framed) => crate::model::columnar::decode_variant_framed(framed)
            .and_then(|(m, raw)| crate::model::columnar::VariantRef::decode(m, raw))
            .and_then(crate::engine::eval_ops::decode_variant_num)
            .map(|n| match n {
                VariantNum::Int(i) => i as f64,
                VariantNum::Float(f) => f,
            }),
        _ => None,
    }
}

#[cfg(test)]
mod scaling_tests {
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel};
    use crate::model::columnar::ScalarValue;

    fn make_i64_i64_batch(keys: Vec<i64>, vals: Vec<i64>) -> OwnedBatch {
        let n = keys.len();
        VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(keys)),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals)),
            ],
            n,
            0,
        )
    }

    fn collect_kv(batches: &[OwnedBatch]) -> Vec<(i64, i64, i128)> {
        let mut rows = Vec::new();
        for b in batches {
            for r in 0..b.len() {
                let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r) else {
                    panic!("expected i64 key");
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                    panic!("expected i64 count");
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r) else {
                    panic!("expected i128 sum");
                };
                rows.push((k, c, s));
            }
        }
        rows.sort_unstable();
        rows
    }

    #[test]
    fn periodic_local_preagg_flushes_bound_table_and_match_reference() {
        let schema = [LogicalType::Int64, LogicalType::Int64];
        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let out_schema = aggregate_output_schema(&schema, &spec).unwrap();
        let n_batches = if cfg!(miri) { 4usize } else { 12usize };
        let per_batch = if cfg!(miri) { 96usize } else { 256usize };
        let mut batches = Vec::with_capacity(n_batches);
        for bi in 0..n_batches {
            let mut ks = Vec::with_capacity(per_batch);
            let mut vs = Vec::with_capacity(per_batch);
            for i in 0..per_batch {
                // 75% hot keys (0..20) + 25% rotating keys -> high local reduction (> 2x).
                let k = if i % 4 != 0 {
                    (i % 20) as i64
                } else {
                    20 + ((bi * 31 + i) % 140) as i64
                };
                ks.push(k);
                vs.push((i % 7 + 1) as i64);
            }
            batches.push(make_i64_i64_batch(ks, vs));
        }

        let budget = BudgetPool::new(64 << 20, None);
        let (ref_out, _) = aggregate_batches(
            &batches,
            &schema,
            &spec,
            &budget,
            42,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let spilled = AtomicU64::new(0);
        let mut w = WorkerGroupedState::new(
            &spec,
            &schema,
            42,
            64,
            budget.register_default_reservation(),
        )
        .unwrap();
        for b in &batches {
            w.consume_batch(b, &spec, 42, &spilled).unwrap();
        }
        assert!(w.partitioned);
        assert!(w.partial_partitions.is_some());
        assert!(
            w.raw_partitions.is_none(),
            "high-reduction skewed input must stay in periodic local pre-agg"
        );
        assert!(w.local.is_some());

        let mut sink = CollectBatchSink::new();
        merge_grouped_workers_into_sink(
            vec![w],
            &spec,
            &schema,
            &out_schema,
            42,
            &budget,
            &spilled,
            &InlineExecutor,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        assert_eq!(collect_kv(sink.batches()), collect_kv(&ref_out));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn low_reduction_unique_keys_fallback_to_raw_partitions_with_parity() {
        let schema = [LogicalType::Int64, LogicalType::Int64];
        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let out_schema = aggregate_output_schema(&schema, &spec).unwrap();
        let n_batches = 4usize;
        let per_batch = 80usize;
        let mut batches = Vec::with_capacity(n_batches);
        for bi in 0..n_batches {
            let base = (bi * per_batch) as i64;
            let ks: Vec<i64> = (base..base + per_batch as i64).collect();
            let vs = vec![3i64; per_batch];
            batches.push(make_i64_i64_batch(ks, vs));
        }

        let budget = BudgetPool::new(64 << 20, None);
        let spilled = AtomicU64::new(0);
        let mut w = WorkerGroupedState::new(
            &spec,
            &schema,
            17,
            64,
            budget.register_default_reservation(),
        )
        .unwrap();
        for b in &batches {
            w.consume_batch(b, &spec, 17, &spilled).unwrap();
        }
        assert!(w.raw_partitions.is_some());
        assert!(w.local.is_none());

        let mut sink = CollectBatchSink::new();
        merge_grouped_workers_into_sink(
            vec![w],
            &spec,
            &schema,
            &out_schema,
            17,
            &budget,
            &spilled,
            &InlineExecutor,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        let rows = collect_kv(sink.batches());
        assert_eq!(rows.len(), n_batches * per_batch);
        assert!(rows.iter().all(|&(_, c, s)| c == 1 && s == 3));
        assert_eq!(budget.used(), 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_streaming_sink_and_bounded_parallel_partial_spill_parity() {
        use crate::host::{MemSpillIo, SpillIo};

        struct SeqCheckingSink {
            expected_seq: u64,
            batches: Vec<OwnedBatch>,
        }
        impl BatchSink for SeqCheckingSink {
            fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
                assert_eq!(
                    batch.batch_seq, self.expected_seq,
                    "streamed hash_agg batch_seq must be strictly monotonic"
                );
                self.expected_seq += 1;
                self.batches.push(batch);
                Ok(())
            }
        }

        let schema = [LogicalType::Int64, LogicalType::Int64];
        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let out_schema = aggregate_output_schema(&schema, &spec).unwrap();
        let n_rows = if cfg!(miri) { 160usize } else { 2048usize };
        let b0 = make_i64_i64_batch(
            (0..n_rows as i64).map(|i| i % 200).collect(),
            (0..n_rows as i64).map(|i| (i % 11) + 1).collect(),
        );
        let b1 = make_i64_i64_batch(
            (0..n_rows as i64).map(|i| (i % 200) + 100).collect(),
            (0..n_rows as i64).map(|i| (i % 13) + 1).collect(),
        );

        let ref_budget = BudgetPool::new(64 << 20, None);
        let (ref_out, _) = aggregate_batches(
            &[b0.clone(), b1.clone()],
            &schema,
            &spec,
            &ref_budget,
            71,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let spill = Arc::new(MemSpillIo::new(32 << 20));
        // 4 MiB budget allows bounded-parallel merge (> 1 worker) even when some partitions spill.
        let budget = BudgetPool::new(4 << 20, Some(Arc::clone(&spill) as _));
        let spilled = AtomicU64::new(0);
        let mut w0 = WorkerGroupedState::new(
            &spec,
            &schema,
            71,
            32,
            budget.register_default_reservation(),
        )
        .unwrap();
        let mut w1 = WorkerGroupedState::new(
            &spec,
            &schema,
            71,
            32,
            budget.register_default_reservation(),
        )
        .unwrap();
        w0.consume_batch(&b0, &spec, 71, &spilled).unwrap();
        w1.consume_batch(&b1, &spec, 71, &spilled).unwrap();

        // Force only a subset of partitions (even buckets of w0) to spill so Wave 1 (in-memory)
        // and Wave 2 (spilled, bounded-parallel) both execute concurrently on ThreadPoolExecutor.
        if let Some(pstore) = w0.partial_partitions.as_mut() {
            let mut mask = [false; NUM_PARTITIONS];
            for (i, slot) in mask.iter_mut().enumerate() {
                *slot = i % 2 == 0;
            }
            pstore
                .flush_selected_to_spill(Some(&mask), Some(&spilled))
                .unwrap();
        }
        assert!(spilled.load(AtomicOrdering::Relaxed) > 0);

        let exec = crate::host::ThreadPoolExecutor::new(4);
        let mut sink = SeqCheckingSink {
            expected_seq: 0,
            batches: Vec::new(),
        };
        merge_grouped_workers_into_sink(
            vec![w0, w1],
            &spec,
            &schema,
            &out_schema,
            71,
            &budget,
            &spilled,
            &exec,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        assert_eq!(collect_kv(&sink.batches), collect_kv(&ref_out));
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn compact_raw_partitions_int_and_string_cover_wide_nulls_and_long_strings() {
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, StringView, ValidityBitmap,
        };

        // 1. Int64 compact raw partitions mixing i32-range keys, >i32::MAX keys, NULL keys, and NULL values.
        let int_schema = [LogicalType::Int64, LogicalType::Float64];
        let int_spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let int_out_schema = aggregate_output_schema(&int_schema, &int_spec).unwrap();
        let n_rows = if cfg!(miri) { 96usize } else { 320usize };
        let mut ks = Vec::with_capacity(n_rows);
        let mut vs = Vec::with_capacity(n_rows);
        let mut kbm = ValidityBitmap::all_valid(n_rows);
        let mut vbm = ValidityBitmap::all_valid(n_rows);
        for i in 0..n_rows {
            if i % 19 == 0 {
                kbm.set_null(i);
                ks.push(0);
            } else if i % 7 == 0 {
                ks.push(i64::from(i32::MAX) + 100 + (i as i64 % 40));
            } else {
                ks.push(i as i64);
            }
            if i % 13 == 0 {
                vbm.set_null(i);
                vs.push(0.0);
            } else {
                vs.push((i % 17) as f64 + 0.5);
            }
        }
        let b_int = VectorBatch::dense(
            vec![
                ColumnVector::with_validity(LogicalType::Int64, ColumnData::FlatI64(ks), Some(kbm)),
                ColumnVector::with_validity(
                    LogicalType::Float64,
                    ColumnData::FlatF64(vs),
                    Some(vbm),
                ),
            ],
            n_rows,
            0,
        );
        let budget = BudgetPool::new(64 << 20, None);
        let (ref_int, _) = aggregate_batches(
            core::slice::from_ref(&b_int),
            &int_schema,
            &int_spec,
            &budget,
            55,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let spilled = AtomicU64::new(0);
        let mut wi = WorkerGroupedState::new(
            &int_spec,
            &int_schema,
            55,
            32,
            budget.register_default_reservation(),
        )
        .unwrap();
        wi.consume_batch(&b_int, &int_spec, 55, &spilled).unwrap();
        wi.consume_batch(&b_int, &int_spec, 55, &spilled).unwrap();
        assert!(wi.compact_raw.is_some());
        let mut sink_i = CollectBatchSink::new();
        merge_grouped_workers_into_sink(
            vec![wi],
            &int_spec,
            &int_schema,
            &int_out_schema,
            55,
            &budget,
            &spilled,
            &InlineExecutor,
            &NeverCancel,
            &mut sink_i,
        )
        .unwrap();
        let (ref_int2, _) = aggregate_batches(
            &[b_int.clone(), b_int],
            &int_schema,
            &int_spec,
            &budget,
            55,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let collect_rows = |bs: &[OwnedBatch]| {
            let mut r = Vec::new();
            for b in bs {
                for row in 0..b.len() {
                    r.push((
                        alloc::format!("{:?}", b.columns[0].slice_row_typed_scalar(row)),
                        alloc::format!("{:?}", b.columns[1].slice_row_typed_scalar(row)),
                        alloc::format!("{:?}", b.columns[2].slice_row_typed_scalar(row)),
                    ));
                }
            }
            r.sort();
            r
        };
        assert_eq!(collect_rows(sink_i.batches()), collect_rows(&ref_int2));
        assert!(!ref_int.is_empty());
        assert_eq!(budget.used(), 0);

        // 2. String compact raw partitions mixing inline, outline (>12B), long (>126B), NULL key, NULL val.
        let str_schema = [LogicalType::Utf8, LogicalType::Float64];
        let str_out_schema = aggregate_output_schema(&str_schema, &int_spec).unwrap();
        let mut arena = Vec::new();
        let mut views = Vec::with_capacity(n_rows);
        let mut svals = Vec::with_capacity(n_rows);
        let mut skbm = ValidityBitmap::all_valid(n_rows);
        let mut svbm = ValidityBitmap::all_valid(n_rows);
        for i in 0..n_rows {
            if i % 23 == 0 {
                skbm.set_null(i);
                views.push(StringView::EMPTY);
            } else {
                let s = match i % 4 {
                    0 => alloc::format!("k{i}"),
                    1 => alloc::format!("outline_user_key_{i:05}"),
                    2 => alloc::format!("{}_{i:04}", "L".repeat(140)),
                    _ => alloc::format!("mid_key_{i:06}"),
                };
                if let Some(inl) = StringView::try_new_inline(s.as_bytes()) {
                    views.push(inl);
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(s.as_bytes());
                    views.push(StringView::new_outline(s.as_bytes(), 0, off));
                }
            }
            if i % 11 == 0 {
                svbm.set_null(i);
                svals.push(0.0);
            } else {
                svals.push((i % 9) as f64 + 0.25);
            }
        }
        let b_str = VectorBatch::dense(
            vec![
                ColumnVector::with_validity(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                    },
                    Some(skbm),
                ),
                ColumnVector::with_validity(
                    LogicalType::Float64,
                    ColumnData::FlatF64(svals),
                    Some(svbm),
                ),
            ],
            n_rows,
            0,
        );
        let mut ws = WorkerGroupedState::new(
            &int_spec,
            &str_schema,
            91,
            32,
            budget.register_default_reservation(),
        )
        .unwrap();
        ws.consume_batch(&b_str, &int_spec, 91, &spilled).unwrap();
        ws.consume_batch(&b_str, &int_spec, 91, &spilled).unwrap();
        assert!(ws.compact_raw.is_some());
        let mut sink_s = CollectBatchSink::new();
        merge_grouped_workers_into_sink(
            vec![ws],
            &int_spec,
            &str_schema,
            &str_out_schema,
            91,
            &budget,
            &spilled,
            &InlineExecutor,
            &NeverCancel,
            &mut sink_s,
        )
        .unwrap();
        let (ref_str2, _) = aggregate_batches(
            &[b_str.clone(), b_str],
            &str_schema,
            &int_spec,
            &budget,
            91,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(collect_rows(sink_s.batches()), collect_rows(&ref_str2));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn compact_raw_str_tight_budget_enforces_oom_before_slab_alloc() {
        use crate::model::columnar::{BufferBacking, BufferBackingList, StringView};

        let limit = 1 << 20; // 1 MiB strict budget
        let budget = BudgetPool::new(limit, None);
        let n_rows = if cfg!(miri) { 32usize } else { 256usize };
        let payload_len = 64 * 1024; // 64 KiB per string (~16 MiB total if unbounded)
        let mut arena = Vec::with_capacity(n_rows * payload_len);
        let mut views = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let off = arena.len() as u32;
            let prefix = alloc::format!("big_key_{i:05}_");
            arena.extend_from_slice(prefix.as_bytes());
            arena.resize(arena.len() + payload_len - prefix.len(), b'x');
            views.push(StringView::new_outline(
                &arena[off as usize..off as usize + payload_len],
                0,
                off,
            ));
        }
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                    },
                ),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![1.0; n_rows])),
            ],
            n_rows,
            0,
        );

        let mut compact = CompactRawPartitions::new(
            CompactRawKind::Str {
                key_col: 0,
                val_col: 1,
            },
            budget.register_default_reservation(),
        );
        let err = compact.push_batch(&batch, 123).unwrap_err();
        assert!(matches!(err, EngineError::OutOfMemory));
        let alloc_bytes: usize = compact
            .buckets
            .iter()
            .map(CompactBucket::in_memory_bytes)
            .sum();
        assert_eq!(alloc_bytes, compact.budget.staged_bytes);
        assert!(
            alloc_bytes <= limit,
            "slab allocation ({alloc_bytes}) must stay within 1 MiB budget ({limit})"
        );
        assert!(budget.used() <= limit);
        drop(compact);
        assert_eq!(budget.used(), 0);
    }
}
