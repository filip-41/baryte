//! Streaming radix-partitioned collector and bounded-RAM bucket evaluator for multi-partition
//! SQL `WINDOW` (`PARTITION BY ...`) queries backed by shared [`RadixPartitionStore`].

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{CmpMode, WindowSpec};
use crate::model::columnar::hash::hash_i64;
use crate::model::columnar::{BudgetAccount, ColumnData, LogicalType, OwnedBatch, VectorBatch};

use super::super::EngineError;
use super::super::budget::{
    BudgetPool, MemoryReservation, estimate_batch_untracked_bytes, logical_type_row_width,
};
use super::super::pipeline::BatchSink;
use super::super::radix_partition::{RadixBucket, RadixPartitionStore, materialize_buckets_owned};
use super::parallel::ChunkVecPool;
use super::{
    PARTITION_BUCKETS, SINGLE_PART_PAR_MIN_ROWS, build_partition_batches_auto,
    eval_single_partition_dispatch, hash_partition_row, partition_rows_equal, sort_subset_rows,
};

/// Per-worker streaming radix-partitioned collector for multi-partition `Sink::Window` queries.
pub(crate) struct WindowPartitionCollector {
    partition_by: Vec<usize>,
    seed: u64,
    store: RadixPartitionStore,
}

impl WindowPartitionCollector {
    pub(crate) fn new(
        schema: &[LogicalType],
        partition_by: &[usize],
        seed: u64,
        reservation: MemoryReservation,
    ) -> Self {
        Self {
            partition_by: partition_by.to_vec(),
            seed,
            store: RadixPartitionStore::new(schema, PARTITION_BUCKETS, reservation),
        }
    }

    pub(crate) fn push_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        self.store
            .push_batch_by_keys(batch, &self.partition_by, self.seed, spilled_counter)
    }
}

/// Inline-then-open-addressed grouper for one radix bucket.
pub(super) struct BucketGroupIndex {
    pub(super) groups: Vec<(u64, Vec<u32>)>,
    index_table: Vec<u32>,
    index_mask: usize,
    seed: u64,
}

impl BucketGroupIndex {
    #[inline]
    pub(super) fn new(seed: u64) -> Self {
        Self {
            groups: Vec::new(),
            index_table: Vec::new(),
            index_mask: 0,
            seed,
        }
    }

    fn rebuild(&mut self, is_raw_i64: bool) {
        let cap = (self.groups.len() * 4).next_power_of_two().max(64);
        self.index_table.clear();
        self.index_table.resize(cap, u32::MAX);
        self.index_mask = cap - 1;
        for (gid, &(k, _)) in self.groups.iter().enumerate() {
            let h = if is_raw_i64 {
                hash_i64(k as i64, self.seed)
            } else {
                k
            };
            let mut slot = (h as usize) & self.index_mask;
            while self.index_table[slot] != u32::MAX {
                slot = (slot + 1) & self.index_mask;
            }
            self.index_table[slot] = gid as u32;
        }
    }

    #[inline(always)]
    fn push_with(
        &mut self,
        key: u64,
        hash: u64,
        is_raw_i64: bool,
        row: u32,
        matches_group: impl Fn(u64, &[u32]) -> bool,
    ) {
        if self.index_table.is_empty() {
            if let Some((_, grows)) = self
                .groups
                .iter_mut()
                .find(|(gk, gr)| matches_group(*gk, gr))
            {
                grows.push(row);
            } else {
                self.groups.push((key, vec![row]));
                if self.groups.len() >= 16 {
                    self.rebuild(is_raw_i64);
                }
            }
            return;
        }
        if self.groups.len() * 2 >= self.index_table.len() {
            self.rebuild(is_raw_i64);
        }
        let mut slot = (hash as usize) & self.index_mask;
        loop {
            let entry = self.index_table[slot];
            if entry == u32::MAX {
                self.index_table[slot] = self.groups.len() as u32;
                self.groups.push((key, vec![row]));
                return;
            }
            let (gk, grows) = &mut self.groups[entry as usize];
            if matches_group(*gk, grows) {
                grows.push(row);
                return;
            }
            slot = (slot + 1) & self.index_mask;
        }
    }

    #[inline]
    pub(super) fn push_i64(&mut self, k_bits: u64, row: u32) {
        let h = hash_i64(k_bits as i64, self.seed);
        self.push_with(k_bits, h, true, row, |gk, _| gk == k_bits);
    }

    #[inline]
    pub(super) fn push_general(
        &mut self,
        batch: &OwnedBatch,
        partition_by: &[usize],
        h: u64,
        row: u32,
    ) {
        self.push_with(h, h, false, row, |gh, grows| {
            gh == h && partition_rows_equal(batch, grows[0] as usize, row as usize, partition_by)
        });
    }

    #[inline]
    pub(super) fn into_groups(self) -> Vec<(u64, Vec<u32>)> {
        self.groups
    }
}

fn eval_materialized_bucket(
    bucket_batch: OwnedBatch,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    seed: u64,
    cancel: &dyn CancelToken,
    mut pool: Option<&mut ChunkVecPool>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = bucket_batch.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut grouper = BucketGroupIndex::new(seed);
    if spec.partition_by.len() == 1
        && bucket_batch.columns[spec.partition_by[0]].is_fast_all_valid()
        && let ColumnData::FlatI64(vals) = &bucket_batch.columns[spec.partition_by[0]].data
    {
        for (r, &k) in vals[..n].iter().enumerate() {
            grouper.push_i64(k as u64, r as u32);
        }
    } else {
        for r in 0..n {
            let h = hash_partition_row(&bucket_batch, r, &spec.partition_by, seed);
            grouper.push_general(&bucket_batch, &spec.partition_by, h, r as u32);
        }
    }
    let groups = grouper.into_groups();
    let single_group = groups.len() == 1;
    let mut bucket_batches = Vec::new();
    for (_, mut rows) in groups {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let already_sorted = sort_subset_rows(&bucket_batch, &mut rows, &spec.order_by, cmp_mode);
        let ord_opt = (!(single_group && already_sorted)).then_some(rows.as_slice());
        bucket_batches.extend(build_partition_batches_auto(
            &bucket_batch,
            ord_opt,
            spec,
            cmp_mode,
            pool.as_deref_mut(),
        )?);
    }
    Ok(bucket_batches)
}

/// Finalizes streaming worker-local [`WindowPartitionCollector`]s across a single outer parallel
/// bucket-evaluation pass, freeing each bucket's staging chunks and releasing input reservations
/// as buckets complete, and streaming output batches into `sink`.
pub(crate) fn eval_window_partitioned_into_sink(
    collectors: Vec<WindowPartitionCollector>,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let Some(first) = collectors.first() else {
        return Ok(());
    };
    let (schema, seed) = (first.store.schema().to_vec(), first.seed);
    let (mut bucket_totals, mut any_spilled) = ([0usize; PARTITION_BUCKETS], false);
    for col in &collectors {
        for (b, sb) in col.store.buckets().iter().enumerate() {
            bucket_totals[b] += sb.total_rows();
            any_spilled |= sb.has_spilled();
        }
    }
    let total_rows: usize = bucket_totals.iter().sum();
    if total_rows == 0 {
        return Ok(());
    }
    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        budget.map(|b| Arc::new(b.clone()) as Arc<dyn BudgetAccount>);
    let non_empty_buckets: Vec<usize> = (0..PARTITION_BUCKETS)
        .filter(|&b| bucket_totals[b] > 0)
        .collect();

    let mut per_bucket_raw: Vec<Vec<(usize, RadixBucket)>> = (0..PARTITION_BUCKETS)
        .map(|_| Vec::with_capacity(collectors.len()))
        .collect();
    let mut input_reservations = Vec::with_capacity(collectors.len());
    for (w_idx, col) in collectors.into_iter().enumerate() {
        let (buckets, res) = col.store.into_parts();
        for (b, sb) in buckets.into_iter().enumerate() {
            if sb.total_rows() > 0 {
                per_bucket_raw[b].push((w_idx, sb));
            }
        }
        input_reservations.push(res);
    }

    if non_empty_buckets.len() == 1
        && total_rows >= SINGLE_PART_PAR_MIN_ROWS
        && exec.parallelism() > 1
    {
        let staged: Vec<RadixBucket> = core::mem::take(&mut per_bucket_raw[non_empty_buckets[0]])
            .into_iter()
            .map(|(_, sb)| sb)
            .collect();
        drop(per_bucket_raw);
        let out_row_w: usize = super::window_output_schema(&schema, spec)?
            .iter()
            .map(logical_type_row_width)
            .fold(0usize, usize::saturating_add);
        let _out_guard = if let Some(b) = budget
            && !any_spilled
        {
            Some(b.reserve(total_rows.saturating_mul(out_row_w))?)
        } else {
            None
        };
        let (bucket_batch, _reload_res) =
            materialize_buckets_owned(staged, &schema, budget, budget_acct, None)?;
        drop(input_reservations);
        let all_same = (1..bucket_batch.len())
            .all(|r| partition_rows_equal(&bucket_batch, 0, r, &spec.partition_by));
        let batches = if all_same {
            eval_single_partition_dispatch(&bucket_batch, spec, cmp_mode, exec, cancel)?
        } else {
            eval_materialized_bucket(bucket_batch, spec, cmp_mode, seed, cancel, None)?
        };
        for (seq, mut b) in batches.into_iter().enumerate() {
            b.batch_seq = seq as u64;
            sink.push_batch(b)?;
        }
        return Ok(());
    }

    let per_bucket: Vec<SyncLock<Vec<(usize, RadixBucket)>>> =
        per_bucket_raw.into_iter().map(SyncLock::new).collect();
    let num_active = non_empty_buckets.len();
    let mut work_order: Vec<usize> = (0..num_active).collect();
    work_order.sort_unstable_by(|&a, &b| {
        bucket_totals[non_empty_buckets[b]].cmp(&bucket_totals[non_empty_buckets[a]])
    });
    let raw_workers = exec.parallelism().min(num_active).max(1);
    let workers = budget.map_or(raw_workers, |b| {
        b.recommended_workers_with_floor(raw_workers, 256 * 1024)
    });

    let eval_slot = |slot: usize,
                     pool: &mut ChunkVecPool,
                     out_res: &mut Option<MemoryReservation>,
                     track_out: bool|
     -> Result<Vec<OwnedBatch>, EngineError> {
        let b_id = non_empty_buckets[slot];
        let pairs = per_bucket[b_id].with(core::mem::take);
        let (mut staged, mut freed) = (
            Vec::with_capacity(pairs.len()),
            Vec::with_capacity(pairs.len()),
        );
        for (w_idx, sb) in pairs {
            if sb.in_memory_bytes() > 0 {
                freed.push((w_idx, sb.in_memory_bytes()));
            }
            staged.push(sb);
        }
        let (bucket_batch, _reload_res) =
            materialize_buckets_owned(staged, &schema, budget, budget_acct.clone(), Some(pool))?;
        for (w_idx, bytes) in freed {
            input_reservations[w_idx].release(bytes);
        }
        let batches =
            eval_materialized_bucket(bucket_batch, spec, cmp_mode, seed, cancel, Some(pool))?;
        if track_out && let Some(res) = out_res.as_mut() {
            res.track_add(
                batches
                    .iter()
                    .map(estimate_batch_untracked_bytes)
                    .fold(0usize, usize::saturating_add),
            )?;
        }
        Ok(batches)
    };

    let mut seq = 0u64;
    if workers <= 1 || any_spilled {
        let mut pool = ChunkVecPool::default();
        let mut out_res = (!any_spilled)
            .then(|| budget.map(|b| b.register_reservation(0)))
            .flatten();
        for slot in 0..num_active {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            for mut b in eval_slot(slot, &mut pool, &mut out_res, !any_spilled)? {
                b.batch_seq = seq;
                seq += 1;
                sink.push_batch(b)?;
            }
        }
        return Ok(());
    }

    let results = SyncLock::new((0..num_active).map(|_| None).collect::<Vec<_>>());
    let (next_idx, aborted) = (AtomicUsize::new(0), AtomicBool::new(false));
    let worker_reservations: SyncLock<Vec<MemoryReservation>> =
        SyncLock::new(Vec::with_capacity(workers));
    exec.run_parallel(workers, &|_, _| {
        let mut pool = ChunkVecPool::default();
        let mut out_res = budget.map(|b| b.register_reservation(0));
        loop {
            if cancel.is_cancelled() || aborted.load(AtomicOrdering::Relaxed) {
                break;
            }
            let work_i = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
            if work_i >= num_active {
                break;
            }
            let slot = work_order[work_i];
            let res = eval_slot(slot, &mut pool, &mut out_res, true);
            if res.is_err() {
                aborted.store(true, AtomicOrdering::Relaxed);
            }
            results.with(|out| out[slot] = Some(res));
        }
        if let Some(r) = out_res
            && r.reserved() > 0
        {
            worker_reservations.with(|rs| rs.push(r));
        }
    });

    drop(per_bucket);
    drop(input_reservations);
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    for res in results.into_inner().into_iter().flatten() {
        for mut b in res? {
            b.batch_seq = seq;
            seq += 1;
            sink.push_batch(b)?;
        }
    }
    drop(worker_reservations);
    Ok(())
}
