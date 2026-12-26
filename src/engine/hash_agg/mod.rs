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
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, LogicalType, OwnedBatch, VectorBatch,
};

use super::budget::{BudgetPool, MemoryReservation};
use super::pipeline::{BatchSink, CollectBatchSink};
use super::radix_partition::{RadixBucket, RadixPartitionStore};
use super::row_store::MultiplexedSpillAppender;
use super::sort::spill_chunk_rows_for_budget;
use super::{EngineError, check_col, unwrap_dict_type};
use grouping_sets::eval_grouping_bitmask;
pub(crate) use grouping_sets::{WorkerGroupingSetsState, merge_grouping_sets_workers_into_sink};
use spill::{SpillRun, external_sort_merge_runs_into_sink, write_sorted_partial_run};
use state::{AggStateKind, VariantNum, agg_state_kind, partial_batch_schema};
use table::LocalTable;
pub(crate) use ungrouped::UngroupedState;

/// Maximum distinct groups held in a worker-local hash table when multiple workers run
/// concurrently before switching to radix-partitioned aggregation.
pub(crate) const LOCAL_HT_LIMIT: usize = 16_384;
/// Number of radix partitions (`2^6`) selected by the top 6 bits of the 64-bit group hash.
pub(super) const NUM_PARTITIONS: usize = 64;
pub(super) const EMPTY_GROUP_U32: u32 = u32::MAX;
pub(super) const EMPTY_DIR_U64: u64 = u64::MAX;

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
    low_reduction_flushes: u8,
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
            rows_since_flush: 0,
            low_reduction_flushes: 0,
            partitioned: false,
            raw_partitions: None,
            partial_partitions: None,
            group_ids_scratch: Vec::with_capacity(BATCH_SIZE),
            input_schema: input_schema.iter().map(unwrap_dict_type).collect(),
            partial_schema,
            reservation,
        })
    }

    /// Flushes accumulated local pre-aggregation groups into 64 [`RadixPartitionStore`] buckets
    /// and resets the bounded local table for periodic pre-aggregation. Falls back to raw
    /// partitioning only after repeated low-reduction flushes (`< 1.25x` row collapse) where
    /// near-unique keys do not benefit from pre-aggregation.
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
        let store_hashes = !matches!(table, LocalTable::Int64(_));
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

        if groups >= 64 && rows.saturating_mul(4) < groups.saturating_mul(5) {
            self.low_reduction_flushes = self.low_reduction_flushes.saturating_add(1);
        } else if groups >= 64 {
            self.low_reduction_flushes = 0;
        }

        if self.low_reduction_flushes >= 2 {
            let pool = self.reservation.pool().clone();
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
            let over_limit = table.num_groups() > self.local_ht_limit;
            if over_budget && self.reservation.pool().spill_io().is_none() {
                return Err(EngineError::OutOfMemory);
            }
            if over_limit || over_budget || should_spill {
                self.flush_local_to_partial(spec, seed, spilled_counter)?;
            }
            return Ok(());
        }

        self.raw_partitions
            .as_mut()
            .expect("raw_partitions initialized")
            .push_batch_by_keys(batch, &spec.group_by, seed, Some(spilled_counter))
    }
}

struct LockedSeqSink<'a> {
    sink: &'a mut dyn BatchSink,
    seq: u64,
}

struct SharedSeqSink<'a, 'b> {
    locked: &'a SyncLock<LockedSeqSink<'b>>,
}

impl BatchSink for SharedSeqSink<'_, '_> {
    #[inline]
    fn push_batch(&mut self, mut batch: OwnedBatch) -> Result<(), EngineError> {
        self.locked.with(|inner| {
            batch.batch_seq = inner.seq;
            inner.seq += 1;
            inner.sink.push_batch(batch)
        })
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
        if let Some(rstore) = w.raw_partitions.take() {
            any_spilled |= rstore.buckets().iter().any(RadixBucket::has_spilled);
            let flush = any_spilled
                && has_spill
                && (budget.is_spillable_under_pressure() || budget.limit() < 2 * 1024 * 1024);
            collect_store(rstore, &mut part_raw, &mut input_reservations, flush)?;
        }
        if let Some(pstore) = w.partial_partitions.take() {
            any_spilled |= pstore.buckets().iter().any(RadixBucket::has_spilled);
            let flush = any_spilled
                && has_spill
                && (budget.is_spillable_under_pressure() || budget.limit() < 2 * 1024 * 1024);
            collect_store(pstore, &mut part_partial, &mut input_reservations, flush)?;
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
            .sum();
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

    type PartitionWork = Option<(Vec<(usize, RadixBucket)>, Vec<(usize, RadixBucket)>)>;
    let part_work: Vec<SyncLock<PartitionWork>> = part_raw
        .into_iter()
        .zip(part_partial)
        .map(|(raw, partial)| {
            SyncLock::new((!raw.is_empty() || !partial.is_empty()).then_some((raw, partial)))
        })
        .collect();

    let merge_one_partition_into_sink = |p: usize,
                                         part_spilled: bool,
                                         active_workers: usize,
                                         seq: &mut u64,
                                         out_sink: &mut dyn BatchSink|
     -> Result<(), EngineError> {
        let Some((raw_buckets, partial_buckets)) = part_work[p].with(Option::take) else {
            return Ok(());
        };
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        let init_cap = if !part_spilled {
            let partial_rows: usize = partial_buckets.iter().map(|(_, b)| b.total_rows()).sum();
            let raw_rows: usize = raw_buckets.iter().map(|(_, b)| b.total_rows()).sum();
            let max_slots = (budget.limit() / active_workers.max(1) / 64).min(65_536);
            if max_slots >= 512 && partial_rows > 0 {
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

        finish_table_or_runs(table, part_res, runs, appender, true, seq, out_sink)
    };

    let locked_sink = SyncLock::new(LockedSeqSink { sink, seq: 0 });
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
}
