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

mod spill;
mod state;
mod table;

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{AggOp, AggregateSpec};
use crate::model::columnar::hash::hash_col_row;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, LogicalType, OwnedBatch, ValidityBitmap,
    VectorBatch,
};

use super::budget::{BudgetPool, MemoryReservation, estimate_batch_untracked_bytes};
use super::pipeline::{BatchSink, CollectBatchSink};
use super::radix_partition::{RadixBucket, RadixPartitionStore};
use super::row_store::MultiplexedSpillAppender;
use super::sort::{
    col_row_is_null, flush_col_arena, push_default_slot, push_scalar_into_col_data,
    spill_chunk_rows_for_budget,
};
use super::{EngineError, check_col, unwrap_dict_type};
use spill::{SpillRun, external_sort_merge_runs_into_sink, write_sorted_partial_run};
use state::{
    AggStateKind, AggValueState, SKETCH_HASH_SEED, VariantNum, agg_state_kind,
    cmp_framed_variant_minmax, decimal_to_f64, extract_bool, extract_bytes, extract_f64,
    extract_i128, extract_variant_framed, extract_variant_num, f64_max, f64_min,
    partial_batch_schema,
};
use table::LocalTable;

/// Maximum distinct groups held in a worker-local hash table when multiple workers run
/// concurrently before switching to radix-partitioned aggregation.
pub(crate) const LOCAL_HT_LIMIT: usize = 16_384;
/// Number of radix partitions (`2^6`) selected by the top 6 bits of the 64-bit group hash.
pub(super) const NUM_PARTITIONS: usize = 64;
pub(super) const EMPTY_GROUP_U32: u32 = u32::MAX;
pub(super) const EMPTY_DIR_U64: u64 = u64::MAX;

/// Computes the output schema of hash aggregation (`group_by` columns followed by `aggs`).
pub fn aggregate_output_schema(
    input_schema: &[LogicalType],
    spec: &AggregateSpec,
) -> Result<Vec<LogicalType>, EngineError> {
    let n = input_schema.len();
    let mut out = Vec::with_capacity(spec.group_by.len() + spec.aggs.len());
    for &c in &spec.group_by {
        if c >= n {
            return Err(EngineError::ColumnOutOfBounds {
                index: c,
                num_columns: n,
            });
        }
        out.push(unwrap_dict_type(&input_schema[c]));
    }
    for &agg in &spec.aggs {
        let ty = match agg {
            AggOp::CountStar => LogicalType::Int64,
            AggOp::Count(c) | AggOp::CountDistinct(c) => {
                check_col(c, n)?;
                LogicalType::Int64
            }
            AggOp::Sum(c) | AggOp::SumDistinct(c) => {
                check_col(c, n)?;
                match unwrap_dict_type(&input_schema[c]) {
                    LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64 => {
                        LogicalType::Decimal {
                            precision: 38,
                            scale: 0,
                        }
                    }
                    LogicalType::Decimal { scale, .. } => LogicalType::Decimal {
                        precision: 38,
                        scale,
                    },
                    LogicalType::Float64 | LogicalType::Variant => LogicalType::Float64,
                    _ => return Err(EngineError::TypeMismatch("SUM requires a numeric column")),
                }
            }
            AggOp::Avg(c) | AggOp::AvgDistinct(c) => {
                check_col(c, n)?;
                if !matches!(
                    unwrap_dict_type(&input_schema[c]),
                    LogicalType::Int32
                        | LogicalType::Int64
                        | LogicalType::UInt64
                        | LogicalType::Float64
                        | LogicalType::Decimal { .. }
                        | LogicalType::Variant
                ) {
                    return Err(EngineError::TypeMismatch("AVG requires a numeric column"));
                }
                LogicalType::Float64
            }
            AggOp::Min(c) | AggOp::Max(c) => {
                check_col(c, n)?;
                unwrap_dict_type(&input_schema[c])
            }
            AggOp::ApproxCountDistinct(c) => {
                check_col(c, n)?;
                LogicalType::Int64
            }
            AggOp::ApproxQuantile { col: c, q } => {
                check_col(c, n)?;
                if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                    return Err(EngineError::InvalidPlan(
                        "APPROX_QUANTILE fraction q must be in [0.0, 1.0]",
                    ));
                }
                unwrap_dict_type(&input_schema[c])
            }
            AggOp::ApproxQuantileRel { col: c, q, alpha } => {
                check_col(c, n)?;
                if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                    return Err(EngineError::InvalidPlan(
                        "APPROX_QUANTILE_REL fraction q must be in [0.0, 1.0]",
                    ));
                }
                if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
                    return Err(EngineError::InvalidPlan(
                        "APPROX_QUANTILE_REL alpha must be in (0.0, 1.0)",
                    ));
                }
                if !matches!(
                    unwrap_dict_type(&input_schema[c]),
                    LogicalType::Int32
                        | LogicalType::Int64
                        | LogicalType::UInt64
                        | LogicalType::Float64
                        | LogicalType::Decimal { .. }
                        | LogicalType::Variant
                ) {
                    return Err(EngineError::TypeMismatch(
                        "APPROX_QUANTILE_REL requires a numeric column",
                    ));
                }
                LogicalType::Float64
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

// ============================================================================
// Ungrouped 4-way unrolled SIMD fast path
// ============================================================================

/// Worker-local ungrouped aggregate accumulator.
#[derive(Debug, Clone)]
pub(crate) struct UngroupedState {
    ops: Vec<AggOp>,
    slots: Vec<AggValueState>,
}

impl UngroupedState {
    pub(crate) fn new(ops: &[AggOp], input_schema: &[LogicalType]) -> Result<Self, EngineError> {
        let mut slots = Vec::with_capacity(ops.len());
        for &op in ops {
            slots.push(AggValueState::empty(agg_state_kind(op, input_schema)?));
        }
        Ok(Self {
            ops: ops.to_vec(),
            slots,
        })
    }

    pub(crate) fn consume_batch(&mut self, batch: &VectorBatch<'_>) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        let sel = batch.sel.as_deref();
        let raw_len = batch.raw_len;

        macro_rules! scan_valid {
            ($col:expr, |$phys:ident| $body:block) => {
                for i in 0..n {
                    let $phys = sel.map_or(i, |s| s[i] as usize);
                    if !col_row_is_null($col, $phys) {
                        $body
                    }
                }
            };
        }

        macro_rules! ungrouped_sum {
            ($col:expr, $sum:expr, $count:expr, $add:expr, $extract:expr, $($flat_var:ident => $fast_fn:ident),+) => {{
                if sel.is_none() && $col.is_fast_all_valid() {
                    match &$col.data {
                        $(ColumnData::$flat_var(v) => {
                            let (s, cnt) = $fast_fn(&v[..raw_len]);
                            if cnt > 0 {
                                *$sum = ($add)(*$sum, s);
                                *$count += cnt;
                            }
                            continue;
                        })+
                        _ => {}
                    }
                }
                scan_valid!($col, |phys| {
                    if let Some(v) = ($extract)($col, phys) {
                        *$sum = ($add)(*$sum, v);
                        *$count += 1;
                    }
                });
            }};
        }

        macro_rules! ungrouped_minmax {
            ($col:expr, $acc:expr, $is_max:expr, $extract:expr, $min_fn:expr, $max_fn:expr $(, flat: $var:ident, $fast_min:ident, $fast_max:ident)?) => {{
                let combine = if *$is_max { $max_fn } else { $min_fn };
                $(
                    if sel.is_none()
                        && $col.is_fast_all_valid()
                        && let ColumnData::$var(v) = &$col.data
                    {
                        if let Some(m) = if *$is_max { $fast_max(&v[..raw_len]) } else { $fast_min(&v[..raw_len]) } {
                            *$acc = Some($acc.map_or(m, |cur| combine(cur, m)));
                        }
                        continue;
                    }
                )?
                scan_valid!($col, |phys| {
                    if let Some(v) = ($extract)($col, phys) {
                        *$acc = Some($acc.map_or(v, |cur| combine(cur, v)));
                    }
                });
            }};
        }

        for (op, slot) in self.ops.iter().zip(self.slots.iter_mut()) {
            match (*op, slot) {
                (AggOp::CountStar, AggValueState::Count(c)) => *c += n as i64,
                (AggOp::Count(col_idx), AggValueState::Count(c)) => {
                    let col = &batch.columns[col_idx];
                    let simple = !matches!(
                        col.data,
                        ColumnData::Constant { .. }
                            | ColumnData::Dictionary { .. }
                            | ColumnData::Variant(_)
                    );
                    if sel.is_none() && col.is_fast_all_valid() && simple {
                        *c += raw_len as i64;
                    } else if sel.is_none()
                        && simple
                        && let Some(bm) = col.validity()
                    {
                        *c += bm.count_valid() as i64;
                    } else {
                        scan_valid!(col, |_phys| {
                            *c += 1;
                        });
                    }
                }
                (AggOp::Sum(c) | AggOp::Avg(c), AggValueState::SumAvgI128(sum, count, _, _)) => {
                    ungrouped_sum!(&batch.columns[c], sum, count, i128::wrapping_add, extract_i128, FlatI64 => sum_i64_4way, FlatU64 => sum_u64_4way, FlatI32 => sum_i32_4way);
                }
                (AggOp::Sum(c) | AggOp::Avg(c), AggValueState::SumAvgF64(sum, count, _)) => {
                    ungrouped_sum!(&batch.columns[c], sum, count, |a, b| a + b, extract_f64, FlatF64 => sum_f64_4way);
                }
                (
                    AggOp::Sum(c) | AggOp::Avg(c),
                    AggValueState::SumAvgVariant(int_sum, f64_sum, count, _),
                ) => {
                    scan_valid!(&batch.columns[c], |phys| {
                        if let Some(num) = extract_variant_num(&batch.columns[c], phys) {
                            match num {
                                VariantNum::Int(v) => {
                                    *int_sum = int_sum.wrapping_add(i128::from(v))
                                }
                                VariantNum::Float(v) => *f64_sum += v,
                            }
                            *count += 1;
                        }
                    });
                }
                (AggOp::Min(c) | AggOp::Max(c), AggValueState::MinMaxInt(val, is_max)) => {
                    let col = &batch.columns[c];
                    let combine = if *is_max { i128::max } else { i128::min };
                    if sel.is_none() && col.is_fast_all_valid() {
                        let m_opt = match &col.data {
                            ColumnData::FlatI64(v) => (if *is_max {
                                max_i64_4way(&v[..raw_len])
                            } else {
                                min_i64_4way(&v[..raw_len])
                            })
                            .map(i128::from),
                            ColumnData::FlatU64(v) => (if *is_max {
                                max_u64_4way(&v[..raw_len])
                            } else {
                                min_u64_4way(&v[..raw_len])
                            })
                            .map(i128::from),
                            ColumnData::FlatI32(v) => (if *is_max {
                                max_i32_4way(&v[..raw_len])
                            } else {
                                min_i32_4way(&v[..raw_len])
                            })
                            .map(i128::from),
                            _ => None,
                        };
                        if let Some(m) = m_opt {
                            *val = Some(val.map_or(m, |cur| combine(cur, m)));
                            continue;
                        }
                    }
                    scan_valid!(col, |phys| {
                        if let Some(v) = extract_i128(col, phys)
                            .or_else(|| extract_bool(col, phys).map(i128::from))
                        {
                            *val = Some(val.map_or(v, |cur| combine(cur, v)));
                        }
                    });
                }
                (AggOp::Min(c) | AggOp::Max(c), AggValueState::MinMaxF64(val, is_max)) => {
                    ungrouped_minmax!(
                        &batch.columns[c],
                        val,
                        is_max,
                        extract_f64,
                        f64_min,
                        f64_max,
                        flat: FlatF64,
                        min_f64_4way,
                        max_f64_4way
                    );
                }
                (
                    AggOp::Min(c) | AggOp::Max(c),
                    AggValueState::MinMaxBytes(acc, is_max, is_var),
                ) => {
                    let want = if *is_max {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    };
                    scan_valid!(&batch.columns[c], |phys| {
                        if *is_var {
                            if let Some(v) = extract_variant_framed(&batch.columns[c], phys)
                                && acc
                                    .as_deref()
                                    .is_none_or(|cur| cmp_framed_variant_minmax(&v, cur) == want)
                            {
                                *acc = Some(v);
                            }
                        } else if let Some(b) = extract_bytes(&batch.columns[c], phys)
                            && acc.as_deref().is_none_or(|cur| b.cmp(cur) == want)
                        {
                            *acc = Some(b.to_vec());
                        }
                    });
                }
                (AggOp::ApproxCountDistinct(c), AggValueState::ApproxCountDistinct(ull)) => {
                    let col = &batch.columns[c];
                    scan_valid!(col, |phys| {
                        ull.insert_hash(hash_col_row(col, phys, SKETCH_HASH_SEED));
                    });
                }
                (AggOp::ApproxQuantile { col: c, .. }, AggValueState::ApproxQuantile(kll, _)) => {
                    let col = &batch.columns[c];
                    scan_valid!(col, |phys| {
                        kll.update(col.slice_row_typed_scalar(phys));
                    });
                }
                (
                    AggOp::ApproxQuantileRel { col: c, .. },
                    AggValueState::ApproxQuantileRel(dd, _),
                ) => {
                    let col = &batch.columns[c];
                    let dec_scale = match unwrap_dict_type(&col.logical_type) {
                        LogicalType::Decimal { scale, .. } => Some(scale),
                        _ => None,
                    };
                    scan_valid!(col, |phys| {
                        let v_opt = if let Some(sc) = dec_scale {
                            extract_i128(col, phys).map(|x| decimal_to_f64(x, sc))
                        } else {
                            extract_f64(col, phys)
                        };
                        if let Some(v) = v_opt {
                            dd.update(v);
                        }
                    });
                }
                (AggOp::Grouping(_), AggValueState::Grouping(_)) => {}
                _ => {}
            }
        }
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        for (a, b) in self.slots.iter_mut().zip(other.slots.iter()) {
            a.merge(b);
        }
    }

    pub(crate) fn finish(self, out_schema: &[LogicalType]) -> OwnedBatch {
        let mut batch = VectorBatch::new_with_schema(out_schema, 1);
        for (idx, (slot, ty)) in self.slots.iter().zip(out_schema.iter()).enumerate() {
            let val = slot.to_scalar(ty);
            let mut str_arena = Vec::new();
            if val.is_null() {
                push_default_slot(&mut batch.columns[idx].data);
                batch.columns[idx].set_arrow_validity(Some(ValidityBitmap::all_null(1)));
            } else {
                push_scalar_into_col_data(&val, &mut batch.columns[idx].data, &mut str_arena);
                let _ = flush_col_arena(&mut batch.columns[idx].data, &mut str_arena, None);
            }
        }
        batch.raw_len = 1;
        batch
    }
}

macro_rules! define_sum_4way {
    ($name:ident, $elem:ty, $acc:ty, $out:ty, $zero:expr, $add:expr, $conv:expr, $fin:expr) => {
        #[inline]
        fn $name(slice: &[$elem]) -> ($out, u64) {
            let (mut s0, mut s1, mut s2, mut s3): ($acc, $acc, $acc, $acc) =
                ($zero, $zero, $zero, $zero);
            let (chunks, rem) = slice.as_chunks::<4>();
            let add = $add;
            let conv = $conv;
            for c in chunks {
                s0 = add(s0, conv(c[0]));
                s1 = add(s1, conv(c[1]));
                s2 = add(s2, conv(c[2]));
                s3 = add(s3, conv(c[3]));
            }
            let mut total: $out = ($fin)(s0, s1, s2, s3);
            for &x in rem {
                total = ($add)(total, conv(x) as $out);
            }
            (total, slice.len() as u64)
        }
    };
}

define_sum_4way!(
    sum_i64_4way,
    i64,
    i128,
    i128,
    0i128,
    i128::wrapping_add,
    i128::from,
    |a: i128, b: i128, c: i128, d: i128| a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
);
define_sum_4way!(
    sum_u64_4way,
    u64,
    i128,
    i128,
    0i128,
    i128::wrapping_add,
    i128::from,
    |a: i128, b: i128, c: i128, d: i128| a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
);
define_sum_4way!(
    sum_i32_4way,
    i32,
    i64,
    i128,
    0i64,
    |a, b| a + b,
    i64::from,
    |a: i64, b: i64, c: i64, d: i64| i128::from(a) + i128::from(b) + i128::from(c) + i128::from(d)
);
define_sum_4way!(
    sum_f64_4way,
    f64,
    f64,
    f64,
    0.0f64,
    |a, b| a + b,
    |x| x,
    |a: f64, b: f64, c: f64, d: f64| (a + b) + (c + d)
);

macro_rules! define_minmax_4way {
    ($name:ident, $ty:ty, $combine:expr) => {
        #[inline]
        fn $name(slice: &[$ty]) -> Option<$ty> {
            let first = *slice.first()?;
            let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
            let (chunks, rem) = slice.as_chunks::<4>();
            let f = $combine;
            for c in chunks {
                m0 = f(m0, c[0]);
                m1 = f(m1, c[1]);
                m2 = f(m2, c[2]);
                m3 = f(m3, c[3]);
            }
            let mut m = f(f(m0, m1), f(m2, m3));
            for &x in rem {
                m = f(m, x);
            }
            Some(m)
        }
    };
}

define_minmax_4way!(min_i64_4way, i64, i64::min);
define_minmax_4way!(max_i64_4way, i64, i64::max);
define_minmax_4way!(min_u64_4way, u64, u64::min);
define_minmax_4way!(max_u64_4way, u64, u64::max);
define_minmax_4way!(min_i32_4way, i32, i32::min);
define_minmax_4way!(max_i32_4way, i32, i32::max);
define_minmax_4way!(min_f64_4way, f64, f64_min);
define_minmax_4way!(max_f64_4way, f64, f64_max);

/// Worker-local grouped aggregation state handed off to the final merge phase with its
/// embedded RAII [`MemoryReservation`].
pub(crate) struct WorkerGroupedState {
    local: Option<LocalTable>,
    local_ht_limit: usize,
    partitioned: bool,
    raw_partitions: Option<RadixPartitionStore>,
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
            partitioned: false,
            raw_partitions: None,
            partial_partitions: None,
            group_ids_scratch: Vec::with_capacity(BATCH_SIZE),
            input_schema: input_schema.iter().map(unwrap_dict_type).collect(),
            partial_schema,
            reservation,
        })
    }

    /// Switches from worker-local hash table to 64 shared [`RadixPartitionStore`] buckets,
    /// scattering any accumulated partial groups into `partial_partitions`.
    fn transition_to_partitioned(
        &mut self,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        if self.partitioned {
            return Ok(());
        }
        self.partitioned = true;
        let pool = self.reservation.pool().clone();
        self.raw_partitions = Some(RadixPartitionStore::new(
            &self.input_schema,
            NUM_PARTITIONS,
            pool.register_default_reservation(),
        ));
        if let Some(table) = self.local.take() {
            let partial_opt = table.into_partial_batch();
            self.reservation.set_usage(0)?;
            if let Some(pb) = partial_opt {
                let mut pstore = RadixPartitionStore::new(
                    &self.partial_schema,
                    NUM_PARTITIONS,
                    pool.register_default_reservation(),
                );
                let ColumnData::FlatU64(hashes) = &pb.columns[0].data else {
                    unreachable!("partial batch column 0 must be FlatU64 hashes");
                };
                pstore.push_batch_with_hashes(&pb, hashes, Some(spilled_counter))?;
                self.partial_partitions = Some(pstore);
            }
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
        if !self.partitioned {
            if let Some(table) = self.local.as_mut() {
                table.consume_batch(batch, &mut self.group_ids_scratch);
                let est = table.estimated_bytes();
                let over_budget = self.reservation.set_usage(est).is_err();
                let should_spill = self.reservation.should_spill();
                let over_limit = table.num_groups() > self.local_ht_limit;
                if over_budget && self.reservation.pool().spill_io().is_none() {
                    return Err(EngineError::OutOfMemory);
                }
                if over_limit || over_budget || should_spill {
                    self.transition_to_partitioned(spilled_counter)?;
                }
            }
            return Ok(());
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
    let any_spilled = workers.iter().any(|w| {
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
                        target.merge_partial_batch(&pb, &mut group_ids);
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
        if runs.is_empty() {
            let batches = target.into_batches(out_schema);
            drop(target_res);
            return emit_seq_batches(batches, &mut seq, sink);
        }
        if target.num_groups() > 0 {
            flush_table_to_run(&mut target, &mut target_res, &mut runs, &mut appender)?;
        }
        drop((target, target_res));
        return external_sort_merge_runs_into_sink(
            runs,
            &key_types,
            &spec.aggs,
            &agg_kinds,
            out_schema,
            budget,
            spilled_counter,
            cancel,
            &mut seq,
            sink,
        );
    }

    // Radix-partitioned merge path backed by shared `RadixPartitionStore` buckets.
    let mut part_raw: Vec<Vec<(usize, RadixBucket)>> =
        (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
    let mut part_partial: Vec<Vec<(usize, RadixBucket)>> =
        (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
    let mut input_reservations: Vec<MemoryReservation> = Vec::new();
    let collect_store = |mut store: RadixPartitionStore,
                         dst: &mut [Vec<(usize, RadixBucket)>],
                         reservations: &mut Vec<MemoryReservation>,
                         flush_spill: bool|
     -> Result<(), EngineError> {
        if flush_spill && has_spill {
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
            let mut pstore = RadixPartitionStore::new(
                &partial_schema,
                NUM_PARTITIONS,
                budget.register_default_reservation(),
            );
            let ColumnData::FlatU64(hashes) = &pb.columns[0].data else {
                unreachable!()
            };
            pstore.push_batch_with_hashes(&pb, hashes, Some(spilled_counter))?;
            collect_store(
                pstore,
                &mut part_partial,
                &mut input_reservations,
                any_spilled,
            )?;
        }
        drop(w.reservation);
        if let Some(rstore) = w.raw_partitions.take() {
            collect_store(rstore, &mut part_raw, &mut input_reservations, any_spilled)?;
        }
        if let Some(pstore) = w.partial_partitions.take() {
            collect_store(
                pstore,
                &mut part_partial,
                &mut input_reservations,
                any_spilled,
            )?;
        }
    }

    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        (budget.limit() >= 4096).then(|| Arc::new(budget.clone()) as Arc<dyn BudgetAccount>);
    type PartitionWork = Option<(Vec<(usize, RadixBucket)>, Vec<(usize, RadixBucket)>)>;
    let part_work: Vec<SyncLock<PartitionWork>> = part_raw
        .into_iter()
        .zip(part_partial)
        .map(|(raw, partial)| {
            SyncLock::new((!raw.is_empty() || !partial.is_empty()).then_some((raw, partial)))
        })
        .collect();

    let merge_one_partition_into_sink = |p: usize,
                                         seq: &mut u64,
                                         out_sink: &mut dyn BatchSink|
     -> Result<(), EngineError> {
        let Some((raw_buckets, partial_buckets)) = part_work[p].with(Option::take) else {
            return Ok(());
        };
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        let mut table = LocalTable::new(spec, input_schema, seed)?;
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
                bucket.drain_batches_into(b_schema, budget_acct.as_ref(), |batch| {
                    if cancel.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    if is_partial {
                        table.merge_partial_batch(&batch, &mut group_ids);
                    } else {
                        table.consume_batch(&batch, &mut group_ids);
                    }
                    if check_pressure(&table, &mut part_res, has_spill)? {
                        flush_table_to_run(&mut table, &mut part_res, &mut runs, &mut appender)?;
                    }
                    Ok(())
                })?;
                if mem_bytes > 0 {
                    input_reservations[res_idx].release(mem_bytes);
                }
            }
            Ok(())
        };
        drain_buckets(partial_buckets, &partial_schema, true)?;
        drain_buckets(raw_buckets, &flat_input_schema, false)?;

        if runs.is_empty() {
            if part_res.set_usage(table.estimated_bytes()).is_err() {
                if has_spill {
                    flush_table_to_run(&mut table, &mut part_res, &mut runs, &mut appender)?;
                } else {
                    return Err(EngineError::OutOfMemory);
                }
            } else {
                let batches = table.into_batches(out_schema);
                drop(part_res);
                return emit_seq_batches(batches, seq, out_sink);
            }
        }

        if table.num_groups() > 0 {
            flush_table_to_run(&mut table, &mut part_res, &mut runs, &mut appender)?;
        }
        drop(table);
        drop(part_res);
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

    let n_workers =
        budget.recommended_workers_with_floor(exec.parallelism().min(NUM_PARTITIONS), 256 * 1024);
    let mut seq = 0u64;
    if n_workers <= 1 || any_spilled {
        for p in 0..NUM_PARTITIONS {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            merge_one_partition_into_sink(p, &mut seq, sink)?;
        }
        drop(input_reservations);
        return Ok(());
    }

    let part_outputs = SyncLock::new((0..NUM_PARTITIONS).map(|_| None).collect::<Vec<_>>());
    let worker_reservations: SyncLock<Vec<MemoryReservation>> =
        SyncLock::new(Vec::with_capacity(n_workers));
    let (next_part, aborted) = (AtomicUsize::new(0), AtomicBool::new(false));
    exec.run_parallel(n_workers, &|_, _| {
        let mut out_res = budget.register_reservation(0);
        loop {
            if cancel.is_cancelled() || aborted.load(AtomicOrdering::Relaxed) {
                break;
            }
            let p = next_part.fetch_add(1, AtomicOrdering::Relaxed);
            if p >= NUM_PARTITIONS {
                break;
            }
            let mut local_sink = CollectBatchSink::new();
            let mut local_seq = 0u64;
            let res =
                merge_one_partition_into_sink(p, &mut local_seq, &mut local_sink).and_then(|()| {
                    let batches = local_sink.into_batches();
                    let bytes: usize = batches
                        .iter()
                        .map(estimate_batch_untracked_bytes)
                        .fold(0usize, usize::saturating_add);
                    out_res.track_add(bytes)?;
                    Ok(batches)
                });
            if res.is_err() {
                aborted.store(true, AtomicOrdering::Relaxed);
            }
            part_outputs.with(|slots| slots[p] = Some(res));
        }
        if out_res.reserved() > 0 {
            worker_reservations.with(|rs| rs.push(out_res));
        }
    });

    drop(part_work);
    drop(input_reservations);
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    for res in part_outputs.into_inner().into_iter().flatten() {
        emit_seq_batches(res?, &mut seq, sink)?;
    }
    drop(worker_reservations);
    Ok(())
}

/// Computes the SQL `GROUPING(mask)` bitmask integer for one grouping set `active_cols`
/// relative to `full_group_by`.
///
/// Bit `i` of `mask` selects `full_group_by[i]`; when `mask == 0`, all `full_group_by` columns
/// are included. Output bit is `1` when the column is omitted (NULL-padded) and `0` when active.
#[inline]
pub(super) fn eval_grouping_bitmask(
    full_group_by: &[usize],
    active_cols: &[usize],
    mask: u64,
) -> Result<i64, EngineError> {
    let mut out = 0u64;
    let mut bits = 0u32;
    for (i, &col) in full_group_by.iter().enumerate() {
        let selected = if mask == 0 {
            true
        } else {
            i < 64 && ((mask >> i) & 1) != 0
        };
        if selected {
            if bits >= 63 {
                return Err(EngineError::InvalidPlan(
                    "GROUPING bitmask supports at most 63 grouping columns",
                ));
            }
            let omitted = u64::from(!active_cols.contains(&col));
            out = (out << 1) | omitted;
            bits += 1;
        }
    }
    Ok(out as i64)
}

enum GroupingSetSlot {
    Ungrouped(UngroupedState),
    Grouped(Box<WorkerGroupedState>, AggregateSpec),
}

/// Worker-local multi-set accumulator for `ROLLUP` / `CUBE` / `GROUPING SETS`.
pub(crate) struct WorkerGroupingSetsState {
    slots: Vec<GroupingSetSlot>,
}

impl WorkerGroupingSetsState {
    pub(crate) fn new(
        spec: &AggregateSpec,
        input_schema: &[LogicalType],
        seed: u64,
        local_ht_limit: usize,
        budget: &BudgetPool,
    ) -> Result<Self, EngineError> {
        let mut slots = Vec::with_capacity(spec.grouping_sets.len());
        for gs in &spec.grouping_sets {
            if gs.is_empty() {
                slots.push(GroupingSetSlot::Ungrouped(UngroupedState::new(
                    &spec.aggs,
                    input_schema,
                )?));
            } else {
                let sub_spec = AggregateSpec::new(gs.clone(), spec.aggs.clone());
                let w = WorkerGroupedState::new(
                    &sub_spec,
                    input_schema,
                    seed,
                    local_ht_limit,
                    budget.register_default_reservation(),
                )?;
                slots.push(GroupingSetSlot::Grouped(Box::new(w), sub_spec));
            }
        }
        Ok(Self { slots })
    }

    pub(crate) fn consume_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        seed: u64,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        for slot in &mut self.slots {
            match slot {
                GroupingSetSlot::Ungrouped(u) => u.consume_batch(batch),
                GroupingSetSlot::Grouped(w, sub_spec) => {
                    w.consume_batch(batch, sub_spec, seed, spilled_counter)?;
                }
            }
        }
        Ok(())
    }
}

struct GroupingSetPadSink<'a> {
    full_group_by: &'a [usize],
    active_cols: &'a [usize],
    aggs: &'a [AggOp],
    out_schema: &'a [LogicalType],
    seq: &'a mut u64,
    inner: &'a mut dyn BatchSink,
}

impl BatchSink for GroupingSetPadSink<'_> {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }
        let n_active = self.active_cols.len();
        let mut cols = Vec::with_capacity(self.out_schema.len());
        let mut src_cols: Vec<Option<ColumnVector<'static>>> =
            batch.columns.into_iter().map(Some).collect();

        for (gi, &gcol) in self.full_group_by.iter().enumerate() {
            if let Some(pos) = self.active_cols.iter().position(|&c| c == gcol) {
                let col_vec = if self.full_group_by[gi + 1..].contains(&gcol) {
                    src_cols[pos]
                        .as_ref()
                        .expect("active key column present")
                        .clone()
                } else {
                    src_cols[pos].take().expect("active key column present")
                };
                cols.push(col_vec);
            } else {
                let mut null_col = ColumnVector::new_empty(self.out_schema[gi].clone(), n);
                for _ in 0..n {
                    push_default_slot(&mut null_col.data);
                }
                null_col.set_arrow_validity(Some(ValidityBitmap::all_null(n)));
                cols.push(null_col);
            }
        }
        for (ai, &agg) in self.aggs.iter().enumerate() {
            if let AggOp::Grouping(mask) = agg {
                let val = eval_grouping_bitmask(self.full_group_by, self.active_cols, mask)?;
                cols.push(ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![val; n]),
                ));
            } else {
                cols.push(
                    src_cols[n_active + ai]
                        .take()
                        .expect("aggregate output column present"),
                );
            }
        }
        let out = VectorBatch {
            columns: cols,
            sel: None,
            raw_len: n,
            batch_seq: *self.seq,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        *self.seq += 1;
        self.inner.push_batch(out)
    }
}

/// Merges all workers' [`WorkerGroupingSetsState`]s across every grouping set and streams
/// NULL-padded, `GROUPING(...)`-annotated batches into `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_grouping_sets_workers_into_sink(
    mut workers: Vec<WorkerGroupingSetsState>,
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
    let mut seq = 0u64;
    for (s_idx, gs) in spec.grouping_sets.iter().enumerate() {
        let mut pad = GroupingSetPadSink {
            full_group_by: &spec.group_by,
            active_cols: gs,
            aggs: &spec.aggs,
            out_schema,
            seq: &mut seq,
            inner: sink,
        };
        if gs.is_empty() {
            let mut combined = UngroupedState::new(&spec.aggs, input_schema)?;
            for w in &workers {
                if let GroupingSetSlot::Ungrouped(u) = &w.slots[s_idx] {
                    combined.merge(u);
                }
            }
            let sub_out_schema = &out_schema[spec.group_by.len()..];
            pad.push_batch(combined.finish(sub_out_schema))?;
        } else {
            let sub_spec = AggregateSpec::new(gs.clone(), spec.aggs.clone());
            let sub_out_schema = aggregate_output_schema(input_schema, &sub_spec)?;
            let mut sub_workers = Vec::with_capacity(workers.len());
            for w in &mut workers {
                if let GroupingSetSlot::Grouped(gw, _) = core::mem::replace(
                    &mut w.slots[s_idx],
                    GroupingSetSlot::Ungrouped(UngroupedState::new(&[], input_schema)?),
                ) {
                    sub_workers.push(*gw);
                }
            }
            merge_grouped_workers_into_sink(
                sub_workers,
                &sub_spec,
                input_schema,
                &sub_out_schema,
                seed,
                budget,
                spilled_counter,
                exec,
                cancel,
                &mut pad,
            )?;
        }
    }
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
    if !spec.grouping_sets.is_empty() {
        let spilled = AtomicU64::new(0);
        let mut worker =
            WorkerGroupingSetsState::new(spec, input_schema, hash_seed, usize::MAX, budget)?;
        for b in batches {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            worker.consume_batch(b, hash_seed, &spilled)?;
        }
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
        for b in batches {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            st.consume_batch(b);
        }
        return Ok((vec![st.finish(&out_schema)], 0));
    }

    let spilled = AtomicU64::new(0);
    let mut worker = WorkerGroupedState::new(
        spec,
        input_schema,
        hash_seed,
        LOCAL_HT_LIMIT,
        budget.register_default_reservation(),
    )?;
    for b in batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        worker.consume_batch(b, spec, hash_seed, &spilled)?;
    }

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
    Ok((
        vec![OwnedBatch {
            columns: cols,
            sel: None,
            raw_len: nrows,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }],
        0,
    ))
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

    let distinct_vals = |c: usize| -> Vec<ScalarValue> {
        let mut set = BTreeSet::new();
        for r in rows {
            if !r[c].is_null_or_absent() {
                set.insert(OrdScalar(r[c].clone()));
            }
        }
        set.into_iter().map(|o| o.0).collect()
    };
    let f64_sum_count = |vals: &[ScalarValue]| -> (f64, usize) {
        vals.iter()
            .filter_map(scalar_try_f64)
            .fold((0.0, 0usize), |(s, c), f| (s + f, c + 1))
    };
    let sum_vals = |vals: &[ScalarValue]| -> ScalarValue {
        if let LogicalType::Decimal { precision, scale } = *out_ty {
            let (sum, count) = vals
                .iter()
                .filter_map(|v| match *v {
                    ScalarValue::Int32(x) => Some(i128::from(x)),
                    ScalarValue::Int64(x) => Some(i128::from(x)),
                    ScalarValue::UInt64(x) => Some(i128::from(x)),
                    ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => Some(x),
                    _ => None,
                })
                .fold((0i128, 0usize), |(s, c), x| (s.wrapping_add(x), c + 1));
            if count == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Decimal128 {
                    value: sum,
                    precision,
                    scale,
                }
            }
        } else {
            let (sum, count) = f64_sum_count(vals);
            if count == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Float64(sum)
            }
        }
    };
    let avg_vals = |vals: &[ScalarValue]| -> ScalarValue {
        let (sum, count) = f64_sum_count(vals);
        if count == 0 {
            ScalarValue::Null
        } else {
            ScalarValue::Float64(sum / count as f64)
        }
    };

    Ok(match agg {
        AggOp::CountStar => ScalarValue::Int64(rows.len() as i64),
        AggOp::Count(c) => {
            ScalarValue::Int64(rows.iter().filter(|r| !r[c].is_null_or_absent()).count() as i64)
        }
        AggOp::CountDistinct(c) | AggOp::ApproxCountDistinct(c) => {
            ScalarValue::Int64(distinct_vals(c).len() as i64)
        }
        AggOp::Sum(c) => {
            let vals: Vec<_> = rows
                .iter()
                .filter(|r| !r[c].is_null_or_absent())
                .map(|r| r[c].clone())
                .collect();
            sum_vals(&vals)
        }
        AggOp::SumDistinct(c) => sum_vals(&distinct_vals(c)),
        AggOp::Avg(c) => {
            let vals: Vec<_> = rows
                .iter()
                .filter(|r| !r[c].is_null_or_absent())
                .map(|r| r[c].clone())
                .collect();
            avg_vals(&vals)
        }
        AggOp::AvgDistinct(c) => avg_vals(&distinct_vals(c)),
        AggOp::Min(c) => rows
            .iter()
            .filter(|r| !r[c].is_null_or_absent())
            .map(|r| OrdScalar(r[c].clone()))
            .min()
            .map_or(ScalarValue::Null, |m| m.0),
        AggOp::Max(c) => rows
            .iter()
            .filter(|r| !r[c].is_null_or_absent())
            .map(|r| OrdScalar(r[c].clone()))
            .max()
            .map_or(ScalarValue::Null, |m| m.0),
        AggOp::Grouping(mask) => {
            ScalarValue::Int64(eval_grouping_bitmask(full_group_by, active_cols, mask)?)
        }
        AggOp::ApproxQuantile { col, q } | AggOp::ApproxQuantileRel { col, q, .. } => {
            let mut vals: Vec<_> = rows
                .iter()
                .filter(|r| !r[col].is_null_or_absent())
                .map(|r| OrdScalar(r[col].clone()))
                .collect();
            if vals.is_empty() {
                ScalarValue::Null
            } else {
                vals.sort();
                let idx = ((vals.len() - 1) as f64 * q) as usize;
                vals[idx.min(vals.len() - 1)].0.clone()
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
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, MemSpillIo, NeverCancel, SpillIo};
    use crate::model::columnar::{ColumnVector, ScalarValue, StringView};
    use alloc::sync::Arc;

    fn make_i64_f64_batch(keys: &[Option<i64>], vals: &[Option<f64>]) -> OwnedBatch {
        let n = keys.len();
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], n);
        let mut kbm = ValidityBitmap::all_valid(n);
        let mut k_null = false;
        let mut vbm = ValidityBitmap::all_valid(n);
        let mut v_null = false;
        if let ColumnData::FlatI64(kv) = &mut b.columns[0].data {
            for (i, k) in keys.iter().enumerate() {
                match k {
                    Some(x) => kv.push(*x),
                    None => {
                        kv.push(0);
                        kbm.set_null(i);
                        k_null = true;
                    }
                }
            }
        }
        if let ColumnData::FlatF64(vv) = &mut b.columns[1].data {
            for (i, v) in vals.iter().enumerate() {
                match v {
                    Some(x) => vv.push(*x),
                    None => {
                        vv.push(0.0);
                        vbm.set_null(i);
                        v_null = true;
                    }
                }
            }
        }
        b.columns[0].set_arrow_validity(k_null.then_some(kbm));
        b.columns[1].set_arrow_validity(v_null.then_some(vbm));
        b.raw_len = n;
        b
    }

    #[test]
    fn ungrouped_empty_and_4way_non_null() {
        let schema = [LogicalType::Int64, LogicalType::Float64];
        let spec = AggregateSpec {
            group_by: Vec::new(),
            aggs: vec![
                AggOp::CountStar,
                AggOp::Count(0),
                AggOp::Sum(0),
                AggOp::Avg(1),
                AggOp::Min(0),
                AggOp::Max(1),
            ],
            grouping_sets: Vec::new(),
        };
        let budget = BudgetPool::new(1 << 20, None);

        // Empty ungrouped input -> 1 row with Count=0, Sum/Avg/Min/Max=NULL.
        let (empty_out, _) = aggregate_batches(
            &[],
            &schema,
            &spec,
            &budget,
            42,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(empty_out.len(), 1);
        assert_eq!(empty_out[0].len(), 1);
        assert_eq!(
            empty_out[0].columns[0].slice_row_scalar(0),
            ScalarValue::Int64(0)
        );
        assert_eq!(
            empty_out[0].columns[2].slice_row_scalar(0),
            ScalarValue::Null
        );

        let keys: Vec<Option<i64>> = (1..=100).map(Some).collect();
        let vals: Vec<Option<f64>> = (1..=100).map(|x| Some(x as f64 * 0.5)).collect();
        let batch = make_i64_f64_batch(&keys, &vals);
        let (out, _) = aggregate_batches(
            &[batch],
            &schema,
            &spec,
            &budget,
            42,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            out[0].columns[0].slice_row_scalar(0),
            ScalarValue::Int64(100)
        );
        assert_eq!(
            out[0].columns[2].slice_row_scalar(0),
            ScalarValue::Int128(5050)
        );
        assert_eq!(
            out[0].columns[3].slice_row_scalar(0),
            ScalarValue::Float64(25.25)
        );
        assert_eq!(out[0].columns[4].slice_row_scalar(0), ScalarValue::Int64(1));
        assert_eq!(
            out[0].columns[5].slice_row_scalar(0),
            ScalarValue::Float64(50.0)
        );
    }

    #[test]
    fn grouped_null_nan_neg_zero_and_oom_without_spill() {
        let schema = [LogicalType::Float64, LogicalType::Int64];
        let mut b = VectorBatch::new_with_schema(&schema, 8);
        if let ColumnData::FlatF64(k) = &mut b.columns[0].data {
            k.extend_from_slice(&[
                -0.0,
                0.0,
                f64::NAN,
                f64::from_bits(0xffff_ffff_ffff_ffff), // negative NaN
                0.0,                                   // NULL slot
                0.0,                                   // NULL slot
            ]);
        }
        let mut bm = ValidityBitmap::all_valid(6);
        bm.set_null(4);
        bm.set_null(5);
        b.columns[0].set_arrow_validity(Some(bm));
        if let ColumnData::FlatI64(v) = &mut b.columns[1].data {
            v.extend_from_slice(&[1, 2, 10, 20, 100, 200]);
        }
        b.raw_len = 6;

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let budget = BudgetPool::new(1 << 20, None);
        let (out, _) = aggregate_batches(
            &[b.clone()],
            &schema,
            &spec,
            &budget,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let total_groups: usize = out.iter().map(VectorBatch::len).sum();
        // Exactly 3 groups: +0.0 (sum 3), NaN (sum 30), NULL (sum 300).
        assert_eq!(total_groups, 3);

        // Tiny budget without SpillIo must return OutOfMemory.
        let tiny = BudgetPool::new(128, None);
        let err = aggregate_batches(
            &[b],
            &schema,
            &spec,
            &tiny,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap_err();
        assert_eq!(err, EngineError::OutOfMemory);
    }

    #[test]
    fn grouped_spill_and_identical_key_skew_fallback_parity() {
        // Skewed identical key (key = 42) + distinct keys split across batches so tight budget
        // forces spills + external k-way merge (smaller row count under Miri for speed).
        let (num_chunks, per_chunk, tight_limit) = if cfg!(miri) {
            (4usize, 100usize, 4 * 1024)
        } else {
            (8usize, 500usize, 24 * 1024)
        };
        let total_rows = num_chunks * per_chunk;
        let expected_groups = 1 + total_rows / 2;

        let schema = [LogicalType::Int64, LogicalType::Float64];
        let mut batches = Vec::new();
        for chunk in 0..num_chunks {
            let mut ks = Vec::with_capacity(per_chunk);
            let mut vs = Vec::with_capacity(per_chunk);
            for i in 0..per_chunk {
                let idx = chunk * per_chunk + i;
                let k = if idx % 2 == 0 {
                    42i64
                } else {
                    1000 + (idx as i64 / 2)
                };
                ks.push(Some(k));
                vs.push(Some((idx % 100) as f64));
            }
            batches.push(make_i64_f64_batch(&ks, &vs));
        }

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![
                AggOp::CountStar,
                AggOp::Sum(1),
                AggOp::Min(1),
                AggOp::Max(1),
            ],
            grouping_sets: Vec::new(),
        };

        // Reference run with generous budget (no spill).
        let big_budget = BudgetPool::new(64 << 20, None);
        let (ref_batches, ref_spilled) = aggregate_batches(
            &batches,
            &schema,
            &spec,
            &big_budget,
            99,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(ref_spilled, 0);

        // Tight budget with MemSpillIo -> MUST spill and match reference bit-for-bit!
        let spill_io = Arc::new(MemSpillIo::new(32 << 20));
        let tight_budget = BudgetPool::new(tight_limit, Some(Arc::clone(&spill_io) as _));
        let (spill_batches, spilled_bytes) = aggregate_batches(
            &batches,
            &schema,
            &spec,
            &tight_budget,
            99,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(
            spilled_bytes > 0,
            "expected tight budget to spill bytes via MemSpillIo"
        );
        // All temporary spill handles must be cleaned up on completion!
        assert_eq!(spill_io.spill_bytes(), 0);
        assert_eq!(tight_budget.used(), 0);

        let collect = |bs: &[OwnedBatch]| -> Vec<(i64, i64, f64, f64, f64)> {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r) else {
                        panic!("bad key");
                    };
                    let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                        panic!("bad count");
                    };
                    let ScalarValue::Float64(s) = b.columns[2].slice_row_scalar(r) else {
                        panic!("bad sum");
                    };
                    let ScalarValue::Float64(mn) = b.columns[3].slice_row_scalar(r) else {
                        panic!("bad min");
                    };
                    let ScalarValue::Float64(mx) = b.columns[4].slice_row_scalar(r) else {
                        panic!("bad max");
                    };
                    rows.push((k, c, s, mn, mx));
                }
            }
            rows.sort_by_key(|r| r.0);
            rows
        };

        let ref_rows = collect(&ref_batches);
        let spill_rows = collect(&spill_batches);
        assert_eq!(ref_rows.len(), expected_groups);
        assert_eq!(ref_rows, spill_rows);
    }

    #[test]
    fn grouped_string_view_multi_key_and_dictionary_fast_path() {
        use crate::model::columnar::{BufferBacking, BufferBackingList, DictKeys};
        use alloc::boxed::Box;
        use alloc::string::String;

        let dict_ty = LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(LogicalType::Utf8),
        };
        let schema = [dict_ty.clone(), LogicalType::Int64];

        let mut arena = Vec::new();
        let long_a = b"long_dictionary_category_alpha_01";
        let long_b = b"long_dictionary_category_beta__02";
        let off_a = arena.len() as u32;
        arena.extend_from_slice(long_a);
        let off_b = arena.len() as u32;
        arena.extend_from_slice(long_b);

        let dict_vals = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"short"),
                    StringView::new_outline(long_a, 0, off_a),
                    StringView::new_outline(long_b, 0, off_b),
                ],
                buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
            },
        );
        let dict_col = ColumnVector::new(
            dict_ty,
            ColumnData::Dictionary {
                keys: DictKeys::U32(vec![0, 1, 2, 0, 1, 2, 1]),
                values: Arc::new(dict_vals),
            },
        );
        let val_col = ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 20, 30, 40, 50, 60, 70]),
        );
        let batch = VectorBatch {
            columns: vec![dict_col, val_col],
            sel: None,
            raw_len: 7,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let budget = BudgetPool::new(1 << 20, None);
        let (out, _) = aggregate_batches(
            &[batch],
            &schema,
            &spec,
            &budget,
            13,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let mut rows = Vec::new();
        for b in &out {
            for r in 0..b.len() {
                let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r) else {
                    panic!("expected utf8 key");
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                    panic!("expected count");
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r) else {
                    panic!("expected sum");
                };
                rows.push((k, c, s));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            rows,
            vec![
                (String::from("long_dictionary_category_alpha_01"), 3, 140),
                (String::from("long_dictionary_category_beta__02"), 2, 90),
                (String::from("short"), 2, 50),
            ]
        );
    }

    #[test]
    fn dictionary_fast_path_skips_unreferenced_entries_no_phantom_groups() {
        use crate::model::columnar::{BufferBackingList, DictKeys};
        use alloc::boxed::Box;
        use alloc::string::String;

        let dict_ty = LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(LogicalType::Utf8),
        };
        let schema = [dict_ty.clone(), LogicalType::Int64];

        // Dictionary has 4 entries, but surviving compacted rows only reference codes 1 and 3.
        // Codes 0 and 2 have zero rows and must NOT produce phantom `COUNT(*) = 0` groups.
        let dict_vals = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"unused_0"),
                    StringView::new_inline(b"used_1"),
                    StringView::new_inline(b"unused_2"),
                    StringView::new_inline(b"used_3"),
                ],
                buffers: BufferBackingList::Empty,
            },
        );
        let batch = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    dict_ty,
                    ColumnData::Dictionary {
                        keys: DictKeys::U32(vec![1, 3, 1]),
                        values: Arc::new(dict_vals),
                    },
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 30])),
            ],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let budget = BudgetPool::new(1 << 20, None);
        let (out, _) = aggregate_batches(
            &[batch],
            &schema,
            &spec,
            &budget,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let mut rows = Vec::new();
        for b in &out {
            for r in 0..b.len() {
                let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r) else {
                    panic!("expected utf8 key");
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                    panic!("expected count");
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r) else {
                    panic!("expected sum");
                };
                rows.push((k, c, s));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            rows,
            vec![
                (String::from("used_1"), 2, 40),
                (String::from("used_3"), 1, 20),
            ]
        );
    }

    #[test]
    fn sum_date32_rejected_by_schema_validation() {
        let schema = [LogicalType::Date32];
        let spec = AggregateSpec {
            group_by: Vec::new(),
            aggs: vec![AggOp::Sum(0)],
            grouping_sets: Vec::new(),
        };
        assert!(matches!(
            aggregate_output_schema(&schema, &spec),
            Err(EngineError::TypeMismatch(_))
        ));
    }

    #[test]
    fn grouped_variant_keys_and_variant_aggregates_with_spill_parity() {
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, VariantColumn, VariantMetadataBuilder, VariantRef,
            decode_variant_framed, variant_enc,
        };
        use alloc::boxed::Box;

        // Batch 1 has metadata dictionary {"k": 0}; Batch 2 has {"a": 0, "k": 1} (different ID for "k"!).
        // Also tests cross-type numeric unification (`Int64(1)` == `Float64(1.0)`), distinct strings,
        // distinct objects, and `PRIM_NULL` inside a Variant column.
        let mut mb1 = VariantMetadataBuilder::with_seed(1);
        let k1 = mb1.intern(b"k");
        let (meta1, rm1) = mb1.finish();

        let mut mb2 = VariantMetadataBuilder::with_seed(2);
        let _a2 = mb2.intern(b"a");
        let k2 = mb2.intern(b"k");
        let (meta2, rm2) = mb2.finish();

        let make_batch = |meta: Vec<u8>, k_id: u32, use_float_one: bool| -> OwnedBatch {
            let mut arena = Vec::new();
            let mut push_v = |raw: &[u8]| -> StringView {
                if let Some(inl) = StringView::try_new_inline(raw) {
                    inl
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(raw);
                    StringView::new_outline(raw, 0, off)
                }
            };

            let mut v_one = Vec::new();
            if use_float_one {
                variant_enc::encode_f64(&mut v_one, 1.0);
            } else {
                variant_enc::encode_i64(&mut v_one, 1);
            }
            let mut v_two = Vec::new();
            variant_enc::encode_i64(&mut v_two, 2);
            let mut v_str = Vec::new();
            variant_enc::encode_str(&mut v_str, b"long_variant_string_group_key_value");
            let mut v_obj = Vec::new();
            variant_enc::encode_object(&mut v_obj, &[(k_id, &v_two)]);
            let mut v_ten = Vec::new();
            variant_enc::encode_i64(&mut v_ten, 10);
            let mut v_twenty = Vec::new();
            variant_enc::encode_f64(&mut v_twenty, 20.5);

            let key_views = vec![
                push_v(&v_one),
                push_v(&v_str),
                push_v(&v_obj),
                VariantColumn::null_view(),
            ];
            let val_views = vec![
                push_v(&v_ten),
                push_v(&v_twenty),
                push_v(&v_one),
                VariantColumn::null_view(),
            ];
            let bufs = if arena.is_empty() {
                BufferBackingList::Empty
            } else {
                BufferBackingList::One(BufferBacking::from_vec(arena))
            };
            VectorBatch {
                columns: vec![
                    ColumnVector::new(
                        LogicalType::Variant,
                        ColumnData::Variant(Box::new(VariantColumn::from_parts(
                            meta.clone(),
                            key_views,
                            bufs.clone(),
                        ))),
                    ),
                    ColumnVector::new(
                        LogicalType::Variant,
                        ColumnData::Variant(Box::new(VariantColumn::from_parts(
                            meta, val_views, bufs,
                        ))),
                    ),
                ],
                sel: None,
                raw_len: 4,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            }
        };

        let b1 = make_batch(meta1, rm1[k1 as usize], false);
        let b2 = make_batch(meta2, rm2[k2 as usize], true);
        let batches = [b1, b2];
        let schema = [LogicalType::Variant, LogicalType::Variant];
        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![
                AggOp::CountStar,
                AggOp::Count(1),
                AggOp::Sum(1),
                AggOp::Avg(1),
                AggOp::Min(1),
                AggOp::Max(1),
            ],
            grouping_sets: Vec::new(),
        };

        let big_budget = BudgetPool::new(16 << 20, None);
        let (ref_out, _) = aggregate_batches(
            &batches,
            &schema,
            &spec,
            &big_budget,
            77,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let spill = Arc::new(MemSpillIo::new(16 << 20));
        let tight_budget = BudgetPool::new(512, Some(Arc::clone(&spill) as _));
        let (spill_out, spilled) = aggregate_batches(
            &batches,
            &schema,
            &spec,
            &tight_budget,
            77,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(spilled > 0);
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(tight_budget.used(), 0);

        let extract_groups = |bs: &[OwnedBatch]| -> Vec<(i64, i64, Option<f64>, Option<f64>)> {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    let ScalarValue::Int64(cs) = b.columns[1].slice_row_scalar(r) else {
                        panic!("expected count*");
                    };
                    let ScalarValue::Int64(cn) = b.columns[2].slice_row_scalar(r) else {
                        panic!("expected count(col)");
                    };
                    let sum = match b.columns[3].slice_row_scalar(r) {
                        ScalarValue::Float64(v) => Some(v),
                        ScalarValue::Null => None,
                        other => panic!("unexpected sum {other:?}"),
                    };
                    let avg = match b.columns[4].slice_row_scalar(r) {
                        ScalarValue::Float64(v) => Some(v),
                        ScalarValue::Null => None,
                        other => panic!("unexpected avg {other:?}"),
                    };
                    // Validate Variant key and Min/Max decode cleanly without corruption.
                    if let ScalarValue::Variant(ref f) = b.columns[0].slice_row_typed_scalar(r) {
                        let (m, v) = decode_variant_framed(f).expect("valid framed variant");
                        assert!(VariantRef::decode(m, v).is_some());
                    }
                    rows.push((cs, cn, sum, avg));
                }
            }
            rows.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then(a.1.cmp(&b.1))
                    .then_with(|| match (a.2, b.2) {
                        (None, None) => Ordering::Equal,
                        (None, Some(_)) => Ordering::Less,
                        (Some(_), None) => Ordering::Greater,
                        (Some(x), Some(y)) => x.total_cmp(&y),
                    })
            });
            rows
        };

        let ref_rows = extract_groups(&ref_out);
        let spill_rows = extract_groups(&spill_out);
        // Must have exactly 4 distinct groups: {1/1.0, string, {"k":2}, null} — never collapsed!
        assert_eq!(ref_rows.len(), 4);
        assert_eq!(
            ref_rows,
            vec![
                (2, 0, None, None),             // NULL group: 2 rows, 0 non-null vals
                (2, 2, Some(2.0), Some(1.0)),   // {"k": 2} group: vals 1 + 1.0 = 2.0
                (2, 2, Some(20.0), Some(10.0)), // 1 / 1.0 unified group: vals 10 + 10 = 20.0
                (2, 2, Some(41.0), Some(20.5)), // string group: vals 20.5 + 20.5 = 41.0
            ]
        );
        assert_eq!(ref_rows, spill_rows);
    }

    #[test]
    fn variant_sum_avg_preserves_i64_precision_minmax_nan_aligns_and_spill_uses_1fd_per_flush() {
        use crate::host::{InlineExecutor, IoError, MemSpillIo, NeverCancel, SpillFile, SpillIo};
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, ColumnVector, ScalarValue, StringView,
            VARIANT_EMPTY_METADATA, VariantColumn, VariantRef, variant_enc,
        };
        use alloc::boxed::Box;
        use alloc::sync::Arc;
        use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        // 1. Exact i64 accumulation past 2^53: (1<<55)+1 + -(1<<55) == 1.0 (not 0.0!).
        let big = 1i64 << 55;
        let mut arena = Vec::new();
        let mut views = Vec::new();
        let mut keys = Vec::new();
        for &(k, v) in &[(1i64, big + 1), (1, -big), (2, 10)] {
            keys.push(k);
            let mut raw = Vec::new();
            variant_enc::encode_i64(&mut raw, v);
            if let Some(inl) = StringView::try_new_inline(&raw) {
                views.push(inl);
            } else {
                let off = arena.len() as u32;
                arena.extend_from_slice(&raw);
                views.push(StringView::new_outline(&raw, 0, off));
            }
        }
        // Add NaN to group 2 to verify SQL MIN=10, MAX=NaN alignment with Float64.
        keys.push(2);
        let mut nan_raw = Vec::new();
        variant_enc::encode_f64(&mut nan_raw, f64::NAN);
        views.push(StringView::try_new_inline(&nan_raw).unwrap());

        let var_bufs = if arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(arena))
        };
        let batch = VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(keys)),
                ColumnVector::new(
                    LogicalType::Variant,
                    ColumnData::Variant(Box::new(VariantColumn::from_parts(
                        VARIANT_EMPTY_METADATA.to_vec(),
                        views,
                        var_bufs,
                    ))),
                ),
            ],
            sel: None,
            raw_len: 4,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let schema = [LogicalType::Int64, LogicalType::Variant];
        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::Sum(1), AggOp::Avg(1), AggOp::Min(1), AggOp::Max(1)],
            grouping_sets: Vec::new(),
        };
        let budget = BudgetPool::new(usize::MAX, None);
        let (out, _) = aggregate_batches(
            &[batch],
            &schema,
            &spec,
            &budget,
            19,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let ob = &out[0];
        for r in 0..ob.len() {
            let ScalarValue::Int64(k) = ob.columns[0].slice_row_scalar(r) else {
                panic!("expected i64 key");
            };
            if k == 1 {
                assert_eq!(ob.columns[1].slice_row_scalar(r), ScalarValue::Float64(1.0));
                assert_eq!(ob.columns[2].slice_row_scalar(r), ScalarValue::Float64(0.5));
            } else if k == 2 {
                let ColumnData::Variant(min_vc) = &ob.columns[3].data else {
                    panic!("expected variant min column");
                };
                assert!(matches!(min_vc.value_ref(r), Some(VariantRef::Int64(10))));
                let ColumnData::Variant(max_vc) = &ob.columns[4].data else {
                    panic!("expected variant max column");
                };
                assert!(matches!(
                    max_vc.value_ref(r),
                    Some(VariantRef::Float64(v)) if v.is_nan()
                ));
            }
        }

        // 2. decimal_to_f64_wide handles |scale| > 308 safely without NaN or premature underflow.
        assert_eq!(state::decimal_to_f64_wide(0, 400), 0.0);
        assert_eq!(state::decimal_to_f64_wide(0, -400), 0.0);
        let tiny = state::decimal_to_f64_wide(1_000_000_000_000_000_000_000_000_000_000i128, 320);
        assert!(tiny > 0.0 && tiny.is_finite());

        // 3. Multiplexed 1-FD-per-flush spill across all 64 HashAgg partitions.
        struct CountingSpillIo {
            inner: MemSpillIo,
            created: AtomicUsize,
        }
        impl SpillIo for CountingSpillIo {
            fn create_file(&self) -> Result<Box<dyn SpillFile>, IoError> {
                self.created.fetch_add(1, AtomicOrdering::Relaxed);
                self.inner.create_file()
            }
            fn spill_bytes(&self) -> u64 {
                self.inner.spill_bytes()
            }
        }
        let c_spill = Arc::new(CountingSpillIo {
            inner: MemSpillIo::new(32 << 20),
            created: AtomicUsize::new(0),
        });
        let tight = BudgetPool::new(8 * 1024, Some(Arc::clone(&c_spill) as _));
        let p_schema = [LogicalType::Int64, LogicalType::Int64];
        let p_spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };
        let n_rows = if cfg!(miri) { 128i64 } else { 512i64 };
        let big_batch = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64((0..n_rows).collect()),
                ),
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![1; n_rows as usize]),
                ),
            ],
            sel: None,
            raw_len: n_rows as usize,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut w = WorkerGroupedState::new(
            &p_spec,
            &p_schema,
            55,
            16,
            tight.register_default_reservation(),
        )
        .unwrap();
        let spilled_bytes = AtomicU64::new(0);
        w.consume_batch(&big_batch, &p_spec, 55, &spilled_bytes)
            .unwrap();
        // Single flush across all 64 partitions must create 1 SpillFile, NOT 64!
        assert_eq!(
            c_spill.created.load(AtomicOrdering::Relaxed),
            1,
            "worker partition flush must multiplex all 64 partitions into 1 SpillFile"
        );
        let out_schema = aggregate_output_schema(&p_schema, &p_spec).unwrap();
        let mut sink = CollectBatchSink::new();
        merge_grouped_workers_into_sink(
            vec![w],
            &p_spec,
            &p_schema,
            &out_schema,
            55,
            &tight,
            &spilled_bytes,
            &InlineExecutor,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink.rows() as i64, n_rows);
        assert_eq!(c_spill.spill_bytes(), 0);
        assert_eq!(tight.used(), 0);
    }

    #[test]
    fn hash_agg_multipass_bounded_merge_fanin_parity() {
        use crate::host::MemSpillIo;
        use crate::model::columnar::hash::hash_i64;

        // Create 40 spilled runs (> MAX_AGG_MERGE_FANIN = 32) sharing overlapping keys to verify
        // multi-pass bounded fan-in merge produces exact merged totals with zero leaked RAM/spill.
        let spill = Arc::new(MemSpillIo::new(32 << 20));
        let budget = BudgetPool::new(4 * 1024 * 1024, Some(Arc::clone(&spill) as _));
        let spilled = AtomicU64::new(0);
        let n_runs = if cfg!(miri) { 34usize } else { 40usize };
        let mut runs = Vec::with_capacity(n_runs);
        let spill_io: Arc<dyn SpillIo> = Arc::clone(&spill) as _;
        let mut appender = MultiplexedSpillAppender::new();
        let dec38 = LogicalType::Decimal {
            precision: 38,
            scale: 0,
        };
        for r in 0..n_runs {
            let pb = VectorBatch {
                columns: vec![
                    ColumnVector::new(
                        LogicalType::UInt64,
                        ColumnData::FlatU64(vec![hash_i64(1, 7), hash_i64(2, 7)]),
                    ),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2])),
                    ColumnVector::new(
                        dec38.clone(),
                        ColumnData::FlatI128(vec![(r as i128) + 1, 10]),
                    ),
                    ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(vec![1, 1])),
                ],
                sel: None,
                raw_len: 2,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            if let Some(seg) =
                write_sorted_partial_run(pb, 1, BATCH_SIZE, &mut appender, &spill_io, &spilled)
                    .unwrap()
            {
                runs.push(seg);
            }
        }
        drop(appender);
        let out_schema = [LogicalType::Int64, dec38];
        let mut sink = CollectBatchSink::new();
        let mut seq = 0u64;
        external_sort_merge_runs_into_sink(
            runs,
            &[LogicalType::Int64],
            &[AggOp::Sum(1)],
            &[AggStateKind::SumAvgI128(false, 0)],
            &out_schema,
            &budget,
            &spilled,
            &NeverCancel,
            &mut seq,
            &mut sink,
        )
        .unwrap();
        let mut got = Vec::new();
        for b in sink.batches() {
            for i in 0..b.len() {
                got.push((
                    b.columns[0].slice_row_scalar(i),
                    b.columns[1].slice_row_scalar(i),
                ));
            }
        }
        got.sort_by_key(|(k, _)| match k {
            ScalarValue::Int64(x) => *x,
            _ => 0,
        });
        let want_sum1 = ((n_runs * (n_runs + 1)) / 2) as i128;
        assert_eq!(
            got,
            vec![
                (ScalarValue::Int64(1), ScalarValue::Int128(want_sum1)),
                (
                    ScalarValue::Int64(2),
                    ScalarValue::Int128(10 * n_runs as i128)
                ),
            ]
        );
        assert_eq!(budget.used(), 0);
        assert_eq!(spill.spill_bytes(), 0);
    }

    #[test]
    fn scaled_decimal_avg_timestamp64_parallel_hash_and_nested_group_keys() {
        use crate::model::columnar::{ColumnVector, ScalarValue, TimeUnit};

        // 1. Ungrouped & grouped AVG on scaled Decimal (both FlatI64 and FlatI128) + FlatI128 MIN/MAX.
        let d18 = LogicalType::Decimal {
            precision: 18,
            scale: 2,
        };
        let d38 = LogicalType::Decimal {
            precision: 38,
            scale: 2,
        };
        let b_dec = VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 1, 2, 2])),
                ColumnVector::new(d18.clone(), ColumnData::FlatI128(vec![150, 250, 300, 500])),
                ColumnVector::new(d38.clone(), ColumnData::FlatI128(vec![150, 250, 300, 500])),
            ],
            sel: None,
            raw_len: 4,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let dec_schema = [LogicalType::Int64, d18.clone(), d38.clone()];
        let mut ug = UngroupedState::new(&[AggOp::Avg(1), AggOp::Avg(2)], &dec_schema).unwrap();
        ug.consume_batch(&b_dec);
        let ug_out = ug.finish(&[LogicalType::Float64, LogicalType::Float64]);
        assert_eq!(
            ug_out.columns[0].slice_row_scalar(0),
            ScalarValue::Float64(3.0)
        );
        assert_eq!(
            ug_out.columns[1].slice_row_scalar(0),
            ScalarValue::Float64(3.0)
        );

        let g_spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::Avg(1), AggOp::Avg(2), AggOp::Min(1), AggOp::Max(1)],
            grouping_sets: Vec::new(),
        };
        let pool = BudgetPool::new(1 << 20, None);
        let (g_out, _) = aggregate_batches(
            &[b_dec],
            &dec_schema,
            &g_spec,
            &pool,
            0,
            &crate::host::InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let mut rows: Vec<_> = g_out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| {
                    (
                        b.columns[0].slice_row_scalar(r),
                        b.columns[1].slice_row_scalar(r),
                        b.columns[2].slice_row_scalar(r),
                        b.columns[3].slice_row_scalar(r),
                        b.columns[4].slice_row_scalar(r),
                    )
                })
            })
            .collect();
        rows.sort_by_key(|(k, ..)| match *k {
            ScalarValue::Int64(x) => x,
            _ => 0,
        });
        assert_eq!(
            rows,
            vec![
                (
                    ScalarValue::Int64(1),
                    ScalarValue::Float64(2.0),
                    ScalarValue::Float64(2.0),
                    ScalarValue::Int64(150),
                    ScalarValue::Int64(250),
                ),
                (
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(4.0),
                    ScalarValue::Float64(4.0),
                    ScalarValue::Int64(300),
                    ScalarValue::Int64(500),
                ),
            ]
        );

        // 2. Parallel Timestamp64 group-by across partial-batch radix merge has no split groups.
        #[cfg(feature = "std")]
        {
            let ts_ty = LogicalType::Timestamp64 {
                unit: TimeUnit::Millisecond,
                tz_id: 0,
            };
            let ts_batches: Vec<_> = (0..4)
                .map(|_| VectorBatch {
                    columns: vec![
                        ColumnVector::new(
                            ts_ty.clone(),
                            ColumnData::FlatI64(vec![1000, 2000, 1000]),
                        ),
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 1, 1])),
                    ],
                    sel: None,
                    raw_len: 3,
                    batch_seq: 0,
                    batch_sub_seq: 0,
                    outlier_mask: None,
                    outlier_rows: None,
                })
                .collect();
            let exec = crate::host::ThreadPoolExecutor::new(4);
            let ts_src = crate::engine::BatchSliceSource::from_batches(&ts_batches);
            let (ts_out, _) = crate::engine::PipelineGraph::new()
                .with_sink(crate::engine::Sink::HashAggregate(AggregateSpec {
                    group_by: vec![0],
                    aggs: vec![AggOp::Sum(1)],
                    grouping_sets: Vec::new(),
                }))
                .execute(&ts_src, &exec, &NeverCancel, &crate::host::NoopClock)
                .unwrap();
            let total_groups: usize = ts_out.iter().map(VectorBatch::len).sum();
            assert_eq!(total_groups, 2);
        }

        // 3. GROUP BY on Struct and List columns preserves distinct groups.
        let st_ty = LogicalType::Struct(Arc::from(
            vec![(alloc::boxed::Box::from("k"), LogicalType::Int64)].into_boxed_slice(),
        ));
        let ls_ty = LogicalType::List(alloc::boxed::Box::new(LogicalType::Int64));
        let nested_schema = [st_ty.clone(), ls_ty.clone(), LogicalType::Int64];
        let b_nested = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    st_ty,
                    ColumnData::Struct {
                        fields: vec![(
                            alloc::boxed::Box::from("k"),
                            ColumnVector::new(
                                LogicalType::Int64,
                                ColumnData::FlatI64(vec![1, 2, 1]),
                            ),
                        )],
                        len: 3,
                    },
                ),
                ColumnVector::new(
                    ls_ty,
                    ColumnData::List {
                        offsets: vec![0, 1, 2, 3],
                        values: alloc::boxed::Box::new(ColumnVector::new(
                            LogicalType::Int64,
                            ColumnData::FlatI64(vec![10, 20, 10]),
                        )),
                    },
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![5, 7, 3])),
            ],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let (n_out, _) = aggregate_batches(
            &[b_nested],
            &nested_schema,
            &AggregateSpec {
                group_by: vec![0, 1],
                aggs: vec![AggOp::Sum(2)],
                grouping_sets: Vec::new(),
            },
            &pool,
            0,
            &crate::host::InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(n_out.iter().map(VectorBatch::len).sum::<usize>(), 2);
        let sums: Vec<i128> = n_out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| match b.columns[2].slice_row_scalar(r) {
                    ScalarValue::Int128(v) => v,
                    _ => panic!("expected i128"),
                })
            })
            .collect();
        assert!(sums.contains(&8) && sums.contains(&7));
    }
}
