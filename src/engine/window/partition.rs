//! Streaming radix-partitioned collector and bounded-RAM bucket evaluator for multi-partition
//! SQL `WINDOW` (`PARTITION BY ...`) queries backed by shared [`RadixPartitionStore`].

use alloc::sync::Arc;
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
    eval_single_partition_dispatch, hash_partition_row, partition_rows_equal, sort_partition_rows,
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

/// Worker-reusable 2-pass contiguous counting-scatter grouper for one radix bucket.
#[derive(Default)]
struct BucketScratch {
    row_gids: Vec<u32>,
    /// `(key_or_hash, rep_row, count_or_cursor)` per group.
    groups: Vec<(u64, u32, u32)>,
    table: Vec<u32>,
    table_mask: usize,
    row_ids: Vec<u32>,
    offsets: Vec<usize>,
}

impl BucketScratch {
    #[inline(always)]
    fn hash_key(key: u64, is_raw_i64: bool, seed: u64) -> u64 {
        if is_raw_i64 {
            hash_i64(key as i64, seed)
        } else {
            key
        }
    }

    fn rebuild(&mut self, is_raw_i64: bool, seed: u64) {
        let cap = (self.groups.len() * 4).next_power_of_two().max(64);
        self.table.clear();
        self.table.resize(cap, u32::MAX);
        self.table_mask = cap - 1;
        for (gid, &(key, _, _)) in self.groups.iter().enumerate() {
            let mut slot = (Self::hash_key(key, is_raw_i64, seed) as usize) & self.table_mask;
            while self.table[slot] != u32::MAX {
                slot = (slot + 1) & self.table_mask;
            }
            self.table[slot] = gid as u32;
        }
    }

    #[inline(always)]
    fn assign(
        &mut self,
        key: u64,
        is_raw_i64: bool,
        seed: u64,
        row: u32,
        matches: impl Fn(u64, u32) -> bool,
    ) -> u32 {
        if self.table.is_empty() {
            if let Some((gid, g)) = self
                .groups
                .iter_mut()
                .enumerate()
                .find(|(_, g)| matches(g.0, g.1))
            {
                g.2 += 1;
                return gid as u32;
            }
            let gid = self.groups.len() as u32;
            self.groups.push((key, row, 1));
            if self.groups.len() >= 16 {
                self.rebuild(is_raw_i64, seed);
            }
            return gid;
        }
        if self.groups.len() * 2 >= self.table.len() {
            self.rebuild(is_raw_i64, seed);
        }
        let mut slot = (Self::hash_key(key, is_raw_i64, seed) as usize) & self.table_mask;
        loop {
            let entry = self.table[slot];
            if entry == u32::MAX {
                let gid = self.groups.len() as u32;
                self.table[slot] = gid;
                self.groups.push((key, row, 1));
                return gid;
            }
            let g = &mut self.groups[entry as usize];
            if matches(g.0, g.1) {
                g.2 += 1;
                return entry;
            }
            slot = (slot + 1) & self.table_mask;
        }
    }

    fn scatter_contiguous(&mut self, n: usize) {
        self.offsets.clear();
        self.offsets.reserve(self.groups.len() + 1);
        let mut cur = 0usize;
        for g in &mut self.groups {
            self.offsets.push(cur);
            let cnt = g.2 as usize;
            g.2 = cur as u32;
            cur += cnt;
        }
        self.offsets.push(cur);
        self.row_ids.resize(n, 0);
        for (r, &gid) in self.row_gids.iter().enumerate() {
            let c = &mut self.groups[gid as usize].2;
            self.row_ids[*c as usize] = r as u32;
            *c += 1;
        }
    }
}

fn eval_materialized_bucket(
    bucket_batch: OwnedBatch,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    seed: u64,
    cancel: &dyn CancelToken,
    mut pool: Option<&mut ChunkVecPool>,
    sc: &mut BucketScratch,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = bucket_batch.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    sc.row_gids.clear();
    sc.groups.clear();
    sc.table.clear();
    sc.table_mask = 0;
    let single_group = if spec.partition_by.len() == 1
        && bucket_batch.columns[spec.partition_by[0]].is_fast_all_valid()
        && let ColumnData::FlatI64(vals) = &bucket_batch.columns[spec.partition_by[0]].data
    {
        let k0 = vals[0];
        if vals[1..n].iter().all(|&v| v == k0) {
            true
        } else {
            sc.row_gids.reserve(n);
            for (r, &kv) in vals[..n].iter().enumerate() {
                let k = kv as u64;
                let g = sc.assign(k, true, seed, r as u32, |gk, _| gk == k);
                sc.row_gids.push(g);
            }
            false
        }
    } else {
        sc.row_gids.reserve(n);
        for r in 0..n {
            let h = hash_partition_row(&bucket_batch, r, &spec.partition_by, seed);
            let g = sc.assign(h, false, seed, r as u32, |gh, rep| {
                gh == h && partition_rows_equal(&bucket_batch, rep as usize, r, &spec.partition_by)
            });
            sc.row_gids.push(g);
        }
        sc.groups.len() == 1
    };

    if single_group {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let sorted = sort_partition_rows(
            &bucket_batch,
            &spec.order_by,
            cmp_mode,
            &mut sc.row_ids,
            None,
        );
        return build_partition_batches_auto(
            &bucket_batch,
            (!sorted).then_some(sc.row_ids.as_slice()),
            spec,
            cmp_mode,
            pool,
        );
    }

    sc.scatter_contiguous(n);
    let mut out = Vec::new();
    for g in 0..sc.groups.len() {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let (lo, hi) = (sc.offsets[g], sc.offsets[g + 1]);
        let _ = sort_partition_rows(
            &bucket_batch,
            &spec.order_by,
            cmp_mode,
            &mut sc.row_ids,
            Some((lo, hi)),
        );
        out.extend(build_partition_batches_auto(
            &bucket_batch,
            Some(&sc.row_ids[lo..hi]),
            spec,
            cmp_mode,
            pool.as_deref_mut(),
        )?);
    }
    Ok(out)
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
    let mut per_bucket_raw: Vec<Vec<(usize, RadixBucket)>> = (0..PARTITION_BUCKETS)
        .map(|_| Vec::with_capacity(collectors.len()))
        .collect();
    let mut input_reservations = Vec::with_capacity(collectors.len());
    for (w_idx, col) in collectors.into_iter().enumerate() {
        let (buckets, res) = col.store.into_parts();
        for (b, sb) in buckets.into_iter().enumerate() {
            any_spilled |= sb.has_spilled();
            if sb.total_rows() > 0 {
                bucket_totals[b] += sb.total_rows();
                per_bucket_raw[b].push((w_idx, sb));
            }
        }
        input_reservations.push(res);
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
    let mut seq = 0u64;
    let mut push_all = |batches: Vec<OwnedBatch>| -> Result<(), EngineError> {
        for mut b in batches {
            b.batch_seq = seq;
            seq += 1;
            sink.push_batch(b)?;
        }
        Ok(())
    };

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
            let mut scratch = BucketScratch::default();
            eval_materialized_bucket(
                bucket_batch,
                spec,
                cmp_mode,
                seed,
                cancel,
                None,
                &mut scratch,
            )?
        };
        return push_all(batches);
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
                     scratch: &mut BucketScratch,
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
        let batches = eval_materialized_bucket(
            bucket_batch,
            spec,
            cmp_mode,
            seed,
            cancel,
            Some(pool),
            scratch,
        )?;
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

    if workers <= 1 || any_spilled {
        let (mut pool, mut scratch) = (ChunkVecPool::default(), BucketScratch::default());
        let mut out_res = (!any_spilled)
            .then(|| budget.map(|b| b.register_reservation(0)))
            .flatten();
        for slot in 0..num_active {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            push_all(eval_slot(
                slot,
                &mut pool,
                &mut scratch,
                &mut out_res,
                !any_spilled,
            )?)?;
        }
        return Ok(());
    }

    let results = SyncLock::new((0..num_active).map(|_| None).collect::<Vec<_>>());
    let (next_idx, aborted) = (AtomicUsize::new(0), AtomicBool::new(false));
    let worker_reservations: SyncLock<Vec<MemoryReservation>> =
        SyncLock::new(Vec::with_capacity(workers));
    exec.run_parallel(workers, &|_, _| {
        let (mut pool, mut scratch) = (ChunkVecPool::default(), BucketScratch::default());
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
            let res = eval_slot(slot, &mut pool, &mut scratch, &mut out_res, true);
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
        push_all(res?)?;
    }
    drop(worker_reservations);
    Ok(())
}
