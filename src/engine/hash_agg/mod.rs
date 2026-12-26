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

use super::budget::{BudgetPool, MemoryReservation, estimate_batch_untracked_bytes};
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
        let store_hashes = !matches!(self.local, Some(LocalTable::Int64(_)));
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
                table.consume_batch(batch, &mut self.group_ids_scratch)?;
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

    let n_workers =
        budget.recommended_workers_with_floor(exec.parallelism().min(NUM_PARTITIONS), 256 * 1024);

    let merge_one_partition_into_sink =
        |p: usize, seq: &mut u64, out_sink: &mut dyn BatchSink| -> Result<(), EngineError> {
            let Some((raw_buckets, partial_buckets)) = part_work[p].with(Option::take) else {
                return Ok(());
            };
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }

            let init_cap = if !any_spilled {
                let partial_rows: usize = partial_buckets.iter().map(|(_, b)| b.total_rows()).sum();
                let raw_rows: usize = raw_buckets.iter().map(|(_, b)| b.total_rows()).sum();
                let max_slots = (budget.limit() / n_workers.max(1) / 64).min(65_536);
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
