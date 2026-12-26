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
use super::super::budget::{BudgetPool, MemoryReservation, logical_type_row_width};
use super::super::pipeline::BatchSink;
use super::super::radix_partition::{RadixBucket, RadixPartitionStore, materialize_buckets_owned};
use super::parallel::{ChunkVecPool, copy_input_columns_range};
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

/// Classifies all rows of `bucket_batch` into partition groups inside `sc`, returning `true`
/// when every row belongs to a single partition key.
fn group_bucket_rows(
    bucket_batch: &OwnedBatch,
    spec: &WindowSpec,
    seed: u64,
    sc: &mut BucketScratch,
) -> bool {
    let n = bucket_batch.len();
    sc.row_gids.clear();
    sc.groups.clear();
    sc.table.clear();
    sc.table_mask = 0;
    if spec.partition_by.len() == 1
        && bucket_batch.columns[spec.partition_by[0]].is_fast_all_valid()
        && let ColumnData::FlatI64(vals) = &bucket_batch.columns[spec.partition_by[0]].data
    {
        let k0 = vals[0];
        if vals[1..n].iter().all(|&v| v == k0) {
            return true;
        }
        sc.row_gids.reserve(n);
        for (r, &kv) in vals[..n].iter().enumerate() {
            let k = kv as u64;
            let g = sc.assign(k, true, seed, r as u32, |gk, _| gk == k);
            sc.row_gids.push(g);
        }
        return false;
    }
    sc.row_gids.reserve(n);
    for r in 0..n {
        let h = hash_partition_row(bucket_batch, r, &spec.partition_by, seed);
        let g = sc.assign(h, false, seed, r as u32, |gh, rep| {
            gh == h && partition_rows_equal(bucket_batch, rep as usize, r, &spec.partition_by)
        });
        sc.row_gids.push(g);
    }
    sc.groups.len() == 1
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
    let single_group = group_bucket_rows(&bucket_batch, spec, seed, sc);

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

struct LockedSeqSink<'a> {
    sink: &'a mut dyn BatchSink,
    seq: u64,
}

impl LockedSeqSink<'_> {
    #[inline]
    fn push_batches(&mut self, batches: Vec<OwnedBatch>) -> Result<(), EngineError> {
        for mut b in batches {
            b.batch_seq = self.seq;
            self.seq += 1;
            self.sink.push_batch(b)?;
        }
        Ok(())
    }
}

/// Evaluates a skewed heavy-hitter radix bucket (`> N/2` rows) directly through the parallel
/// single-partition fast path [`eval_single_partition_dispatch`], streaming completed batches into
/// `locked_sink`. Hash-colliding sibling partitions in the same bucket are split out so any large
/// partition still uses [`eval_single_partition_dispatch`].
#[allow(clippy::too_many_arguments)]
fn eval_heavy_hitter_bucket_into_sink(
    bucket_batch: OwnedBatch,
    spec: &WindowSpec,
    cmp_mode: CmpMode,
    seed: u64,
    out_row_w: usize,
    out_guard: Option<MemoryReservation>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    locked_sink: &SyncLock<LockedSeqSink<'_>>,
) -> Result<(), EngineError> {
    let n = bucket_batch.len();
    if n == 0 {
        return Ok(());
    }
    let mut sc = BucketScratch::default();
    if group_bucket_rows(&bucket_batch, spec, seed, &mut sc) {
        let batches = eval_single_partition_dispatch(&bucket_batch, spec, cmp_mode, exec, cancel)?;
        drop(bucket_batch);
        drop(out_guard);
        return locked_sink.with(|s| s.push_batches(batches));
    }

    sc.scatter_contiguous(n);
    for g in 0..sc.groups.len() {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let (lo, hi) = (sc.offsets[g], sc.offsets[g + 1]);
        let glen = hi - lo;
        let batches = if glen >= SINGLE_PART_PAR_MIN_ROWS && exec.parallelism() > 1 {
            let sub_cols =
                copy_input_columns_range(&bucket_batch, Some(&sc.row_ids[lo..hi]), 0, glen);
            let sub_batch = VectorBatch::dense(sub_cols, glen, 0);
            eval_single_partition_dispatch(&sub_batch, spec, cmp_mode, exec, cancel)?
        } else {
            let _ = sort_partition_rows(
                &bucket_batch,
                &spec.order_by,
                cmp_mode,
                &mut sc.row_ids,
                Some((lo, hi)),
            );
            build_partition_batches_auto(
                &bucket_batch,
                Some(&sc.row_ids[lo..hi]),
                spec,
                cmp_mode,
                None,
            )?
        };
        if let Some(guard) = out_guard.as_ref() {
            guard.release(glen.saturating_mul(out_row_w));
        }
        locked_sink.with(|s| s.push_batches(batches))?;
    }
    Ok(())
}

/// Finalizes streaming worker-local [`WindowPartitionCollector`]s across bounded-parallel bucket
/// evaluation waves, freeing each bucket's staging chunks and releasing input reservations as
/// buckets complete, delegating skewed heavy-hitter buckets (`> N/2` rows) to the parallel
/// single-partition fast path, and streaming output batches directly into `sink`.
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
    let mut bucket_totals = [0usize; PARTITION_BUCKETS];
    let mut bucket_spilled = [false; PARTITION_BUCKETS];
    let mut any_spilled = false;
    let mut per_bucket_raw: Vec<Vec<(usize, RadixBucket)>> = (0..PARTITION_BUCKETS)
        .map(|_| Vec::with_capacity(collectors.len()))
        .collect();
    let mut input_reservations = Vec::with_capacity(collectors.len());
    for (w_idx, col) in collectors.into_iter().enumerate() {
        let (buckets, res) = col.store.into_parts();
        for (b, sb) in buckets.into_iter().enumerate() {
            if sb.has_spilled() {
                bucket_spilled[b] = true;
                any_spilled = true;
            }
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

    // Delegate a skewed heavy-hitter bucket (`> N/2` rows, including single-bucket inputs) to the
    // parallel single-partition fast path rather than stranding 1 worker on multi-partition logic.
    let heavy_bucket = (exec.parallelism() > 1)
        .then(|| {
            (0..PARTITION_BUCKETS).find(|&b| {
                bucket_totals[b] > total_rows / 2 && bucket_totals[b] >= SINGLE_PART_PAR_MIN_ROWS
            })
        })
        .flatten();

    let mut inmem_buckets = Vec::with_capacity(PARTITION_BUCKETS);
    let mut spilled_buckets = Vec::with_capacity(PARTITION_BUCKETS);
    for b in 0..PARTITION_BUCKETS {
        if bucket_totals[b] == 0 || heavy_bucket == Some(b) {
            continue;
        }
        if bucket_spilled[b] {
            spilled_buckets.push(b);
        } else {
            inmem_buckets.push(b);
        }
    }
    inmem_buckets.sort_unstable_by(|&a, &b| bucket_totals[b].cmp(&bucket_totals[a]));
    spilled_buckets.sort_unstable_by(|&a, &b| bucket_totals[b].cmp(&bucket_totals[a]));

    let per_bucket: Vec<SyncLock<Vec<(usize, RadixBucket)>>> =
        per_bucket_raw.into_iter().map(SyncLock::new).collect();
    let locked_sink = SyncLock::new(LockedSeqSink { sink, seq: 0 });

    let eval_one_bucket = |b_id: usize,
                           pool: &mut ChunkVecPool,
                           scratch: &mut BucketScratch|
     -> Result<Vec<OwnedBatch>, EngineError> {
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
        eval_materialized_bucket(
            bucket_batch,
            spec,
            cmp_mode,
            seed,
            cancel,
            Some(pool),
            scratch,
        )
    };

    let run_wave = |bucket_ids: &[usize], wave_workers: usize| -> Result<(), EngineError> {
        if bucket_ids.is_empty() {
            return Ok(());
        }
        if wave_workers <= 1 {
            let (mut pool, mut scratch) = (ChunkVecPool::default(), BucketScratch::default());
            for &b_id in bucket_ids {
                if cancel.is_cancelled() {
                    return Err(EngineError::Cancelled);
                }
                let batches = eval_one_bucket(b_id, &mut pool, &mut scratch)?;
                locked_sink.with(|s| s.push_batches(batches))?;
            }
            return Ok(());
        }
        let first_err: SyncLock<Option<EngineError>> = SyncLock::new(None);
        let (next_idx, aborted) = (AtomicUsize::new(0), AtomicBool::new(false));
        exec.run_parallel(wave_workers, &|_, _| {
            let (mut pool, mut scratch) = (ChunkVecPool::default(), BucketScratch::default());
            loop {
                if cancel.is_cancelled() || aborted.load(AtomicOrdering::Relaxed) {
                    break;
                }
                let work_i = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                let Some(&b_id) = bucket_ids.get(work_i) else {
                    break;
                };
                match eval_one_bucket(b_id, &mut pool, &mut scratch)
                    .and_then(|batches| locked_sink.with(|s| s.push_batches(batches)))
                {
                    Ok(()) => {}
                    Err(e) => {
                        aborted.store(true, AtomicOrdering::Relaxed);
                        first_err.with(|slot| {
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                        });
                        break;
                    }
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

    // Wave 1: evaluate unspilled buckets at full concurrency first, streaming outputs and freeing
    // their input reservations before spilled or heavy-hitter buckets run.
    if !inmem_buckets.is_empty() {
        let raw_w = exec.parallelism().min(inmem_buckets.len()).max(1);
        let wave_w = budget.map_or(raw_w, |b| {
            b.recommended_workers_with_floor(raw_w, 256 * 1024)
        });
        run_wave(&inmem_buckets, wave_w)?;
    }

    // Wave 2: evaluate spilled buckets with bounded concurrency sized to bucket reload footprint
    // instead of dropping unconditionally to a single thread.
    if !spilled_buckets.is_empty() {
        let raw_w = exec.parallelism().min(spilled_buckets.len()).max(1);
        let max_spilled_rows = spilled_buckets
            .iter()
            .map(|&b| bucket_totals[b])
            .max()
            .unwrap_or(0);
        let row_w = schema
            .iter()
            .map(logical_type_row_width)
            .fold(0usize, usize::saturating_add)
            .max(8);
        let spill_floor = max_spilled_rows.saturating_mul(row_w).max(512 * 1024);
        let wave_w = budget.map_or(raw_w, |b| {
            b.recommended_workers_with_floor(raw_w, spill_floor)
        });
        run_wave(&spilled_buckets, wave_w)?;
    }

    // Wave 3: evaluate the skewed heavy-hitter bucket (`> N/2` rows) with full `exec` parallelism
    // now that all sibling buckets and their input reservations are released.
    if let Some(hb) = heavy_bucket {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let pairs = per_bucket[hb].with(core::mem::take);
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
        drop(per_bucket);
        let out_row_w: usize = super::window_output_schema(&schema, spec)?
            .iter()
            .map(logical_type_row_width)
            .fold(0usize, usize::saturating_add);
        let (bucket_batch, _reload_res) =
            materialize_buckets_owned(staged, &schema, budget, budget_acct, None)?;
        for (w_idx, bytes) in freed {
            input_reservations[w_idx].release(bytes);
        }
        drop(input_reservations);
        let out_guard = if let Some(b) = budget
            && !any_spilled
        {
            Some(b.reserve(bucket_totals[hb].saturating_mul(out_row_w))?)
        } else {
            None
        };
        eval_heavy_hitter_bucket_into_sink(
            bucket_batch,
            spec,
            cmp_mode,
            seed,
            out_row_w,
            out_guard,
            exec,
            cancel,
            &locked_sink,
        )?;
        return Ok(());
    }

    drop(per_bucket);
    drop(input_reservations);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, MemSpillIo, NeverCancel, SpillIo};
    use crate::ir::{FrameBound, FrameKind, SortKey, WindowFrame, WindowOp};
    use crate::model::columnar::{ColumnVector, ScalarValue};
    use alloc::vec;

    fn extract_win_rows(batches: &[OwnedBatch]) -> Vec<(i64, i64, i64, i128)> {
        let mut out = Vec::new();
        for b in batches {
            for r in 0..b.len() {
                let ScalarValue::Int64(p) = b.columns[0].slice_row_scalar(r) else {
                    panic!("p");
                };
                let ScalarValue::Int64(o) = b.columns[1].slice_row_scalar(r) else {
                    panic!("o");
                };
                let ScalarValue::Int64(rn) = b.columns[2].slice_row_scalar(r) else {
                    panic!("rn");
                };
                let ScalarValue::Int128(s) = b.columns[3].slice_row_scalar(r) else {
                    panic!("s");
                };
                out.push((p, o, rn, s));
            }
        }
        out.sort_unstable();
        out
    }

    struct SeqSink {
        next: u64,
        batches: Vec<OwnedBatch>,
    }

    impl BatchSink for SeqSink {
        fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
            assert_eq!(
                batch.batch_seq, self.next,
                "window streamed batch_seq must be strictly monotonic"
            );
            self.next += 1;
            self.batches.push(batch);
            Ok(())
        }
    }

    #[test]
    fn streaming_mixed_spill_and_inmem_buckets_inline_parity() {
        let seed = 0x517c_c1b7_2722_0a95u64;
        let n = if cfg!(miri) { 64usize } else { 512usize };
        let schema = [LogicalType::Int64, LogicalType::Int64];
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64((0..n as i64).map(|i| i % 24).collect()),
                ),
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64((0..n as i64).rev().collect()),
                ),
            ],
            n,
            0,
        );
        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::RowNumber, WindowOp::Sum(1)],
        );
        let ref_out = super::super::eval_window(
            core::slice::from_ref(&batch),
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let spill = Arc::new(MemSpillIo::new(16 << 20));
        let budget = BudgetPool::new(4 << 20, Some(Arc::clone(&spill) as _));
        let spilled = AtomicU64::new(0);
        let mut col = WindowPartitionCollector::new(
            &schema,
            &[0],
            seed,
            budget.register_default_reservation(),
        );
        col.push_batch(&batch, Some(&spilled)).unwrap();
        let mut mask = [false; PARTITION_BUCKETS];
        for (i, slot) in mask.iter_mut().enumerate() {
            *slot = i % 2 == 0;
        }
        col.store
            .flush_selected_to_spill(Some(&mask), Some(&spilled))
            .unwrap();
        assert!(spilled.load(AtomicOrdering::Relaxed) > 0);

        let mut sink = SeqSink {
            next: 0,
            batches: Vec::new(),
        };
        eval_window_partitioned_into_sink(
            vec![col],
            &spec,
            CmpMode::Sql3vl,
            Some(&budget),
            &InlineExecutor,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        assert_eq!(extract_win_rows(&sink.batches), extract_win_rows(&ref_out));
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(budget.used(), 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn skewed_heavy_hitter_bucket_streaming_and_bounded_parallel_spill_parity() {
        let seed = 0x517c_c1b7_2722_0a95u64;
        // Find a sibling key that hashes into the EXACT same radix bucket as key 0 so both the
        // heavy-hitter partition (`>= SINGLE_PART_PAR_MIN_ROWS`) and a hash-colliding sibling
        // partition coexist in the same bucket.
        let b0 = (hash_i64(0, seed) >> 56) as usize;
        let colliding_key = (1i64..100_000)
            .find(|&k| (hash_i64(k, seed) >> 56) as usize == b0)
            .expect("colliding bucket key");

        let heavy_n = if cfg!(miri) {
            64usize
        } else {
            SINGLE_PART_PAR_MIN_ROWS + 256
        };
        let other_n = if cfg!(miri) { 32usize } else { 1024usize };
        let collide_n = 16usize;
        let total = heavy_n + other_n + collide_n;

        let mut pkeys = Vec::with_capacity(total);
        let mut ords = Vec::with_capacity(total);
        for i in 0..heavy_n {
            pkeys.push(0i64);
            ords.push((heavy_n - i) as i64);
        }
        for i in 0..collide_n {
            pkeys.push(colliding_key);
            ords.push((i * 3) as i64);
        }
        for i in 0..other_n {
            pkeys.push(1 + (i % 32) as i64);
            ords.push(i as i64);
        }

        let schema = [LogicalType::Int64, LogicalType::Int64];
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(pkeys)),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ords)),
            ],
            total,
            0,
        );
        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(3),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::RowNumber, WindowOp::Sum(1)],
        );

        let ref_out = super::super::eval_window(
            core::slice::from_ref(&batch),
            &spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let exec = crate::host::ThreadPoolExecutor::new(4);

        // 1. In-memory skewed heavy-hitter with hash-colliding sibling + other buckets.
        let unlim = BudgetPool::new(usize::MAX, None);
        let mut col = WindowPartitionCollector::new(
            &schema,
            &[0],
            seed,
            unlim.register_default_reservation(),
        );
        col.push_batch(&batch, None).unwrap();
        let mut sink = SeqSink {
            next: 0,
            batches: Vec::new(),
        };
        eval_window_partitioned_into_sink(
            vec![col],
            &spec,
            CmpMode::Sql3vl,
            Some(&unlim),
            &exec,
            &NeverCancel,
            &mut sink,
        )
        .unwrap();
        assert_eq!(extract_win_rows(&sink.batches), extract_win_rows(&ref_out));
        assert_eq!(unlim.used(), 0);

        // 2. Mixed spill + in-memory buckets under bounded-parallel merge (4 MiB budget).
        let spill = Arc::new(MemSpillIo::new(32 << 20));
        let budget = BudgetPool::new(4 << 20, Some(Arc::clone(&spill) as _));
        let spilled = AtomicU64::new(0);
        let mut col_sp = WindowPartitionCollector::new(
            &schema,
            &[0],
            seed,
            budget.register_default_reservation(),
        );
        col_sp.push_batch(&batch, Some(&spilled)).unwrap();
        let mut mask = [false; PARTITION_BUCKETS];
        for (i, slot) in mask.iter_mut().enumerate() {
            *slot = i % 2 == 0;
        }
        col_sp
            .store
            .flush_selected_to_spill(Some(&mask), Some(&spilled))
            .unwrap();
        assert!(spilled.load(AtomicOrdering::Relaxed) > 0);

        let mut sink_sp = SeqSink {
            next: 0,
            batches: Vec::new(),
        };
        eval_window_partitioned_into_sink(
            vec![col_sp],
            &spec,
            CmpMode::Sql3vl,
            Some(&budget),
            &exec,
            &NeverCancel,
            &mut sink_sp,
        )
        .unwrap();
        assert_eq!(
            extract_win_rows(&sink_sp.batches),
            extract_win_rows(&ref_out)
        );
        assert_eq!(spill.spill_bytes(), 0);
        assert_eq!(budget.used(), 0);
    }
}
