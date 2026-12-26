//! External-memory [`SortCollector`], multiplexed spill runs, and multi-pass k-way run merge.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::parallel::DisjointBuf;
use crate::host::{CancelToken, Executor, SpillFile};
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::{BATCH_SIZE, BudgetAccount, LogicalType, OwnedBatch, VectorBatch};

use super::super::EngineError;
use super::super::budget::{
    BudgetPool, MemoryReservation, estimate_batch_untracked_bytes, logical_type_row_width,
};
use super::super::pipeline::{BatchSink, CollectBatchSink, take_to_owned_batch};
use super::super::row_store::{MultiplexedSpillAppender, RowBlockStore, RowLayout};
use super::super::spill::{
    SpillBatchReader, SpillBatchWriter, SpillSegment, reserve_merge_block_size,
};
use super::super::unwrap_dict_type;
use super::gather::{
    concat_to_owned_batch, concat_to_owned_batch_parallel, gather_to_owned_batch_ex,
    gather_to_owned_batches, gather_to_owned_batches_chunked, spill_chunk_rows_for_budget,
};
use super::radix::{sort_dense_indices, sort_dense_indices_parallel};
use super::{check_sort_keys, cmp_batch_rows};

/// Maximum number of sorted runs merged concurrently in one k-way merge pass.
const MAX_MERGE_FANIN: usize = 32;

#[inline]
fn finish_segments(
    writer: SpillBatchWriter,
    ranges: Vec<(u64, u64)>,
    spilled_counter: Option<&AtomicU64>,
) -> Result<Vec<SpillSegment>, EngineError> {
    let shared: Arc<dyn SpillFile> = writer.finish(spilled_counter)?;
    Ok(ranges
        .into_iter()
        .map(|(offset, len)| SpillSegment {
            file: Arc::clone(&shared),
            offset,
            len,
        })
        .collect())
}

fn estimate_sort_bytes(batches: &[VectorBatch<'_>], schema: &[LogicalType]) -> usize {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let row_width: usize = schema.iter().map(logical_type_row_width).sum();
    let buf_bytes: usize = batches
        .iter()
        .map(|b| estimate_batch_untracked_bytes(b).saturating_add(b.tracked_buffer_bytes()))
        .fold(0usize, usize::saturating_add);
    total_rows
        .saturating_mul(row_width.saturating_add(4))
        .max(buf_bytes)
}

fn sort_and_chunk_run(
    batches: Vec<OwnedBatch>,
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    chunk_rows: usize,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let combined = concat_to_owned_batch(&batches, schema);
    drop(batches);
    if combined.is_empty() {
        return Ok(Vec::new());
    }
    let order = sort_dense_indices(&combined, keys, cmp_mode)?;
    Ok(gather_to_owned_batches_chunked(
        &combined, &order, chunk_rows,
    ))
}

/// Bounded-wave multi-core gather streaming ordered [`BATCH_SIZE`] chunks directly into `sink`
/// so gather scales linearly across cores without doubling peak memory.
fn gather_into_sink_parallel(
    combined: &OwnedBatch,
    order: &[u32],
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if order.len() < 16_384 || exec.parallelism() <= 1 {
        for b in gather_to_owned_batches(combined, order) {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            sink.push_batch(b)?;
        }
        return Ok(());
    }

    let num_chunks = order.len().div_ceil(BATCH_SIZE);
    let workers = exec.parallelism().min(num_chunks).max(1);
    let est_chunk_bytes = combined
        .columns
        .iter()
        .map(|c| logical_type_row_width(&c.logical_type))
        .fold(0usize, usize::saturating_add)
        .max(8)
        .saturating_mul(BATCH_SIZE);
    let mut wave_chunks = (workers * 4).clamp(16, 128);
    if let Some(pool) = budget {
        let avail = pool.limit().saturating_sub(pool.used());
        let fit = (avail / est_chunk_bytes.max(1)).max(1);
        wave_chunks = wave_chunks.min(fit);
    }
    let mut wave_res = budget.map(|p| p.register_reservation(0));
    let mut wave_start = 0usize;
    while wave_start < num_chunks {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let wave_len = (num_chunks - wave_start).min(wave_chunks);
        let mut wave_out: Vec<Option<OwnedBatch>> = (0..wave_len).map(|_| None).collect();
        let next_idx = AtomicUsize::new(0);
        {
            let view = DisjointBuf::from_slice(&mut wave_out);
            exec.run_parallel(workers, &|_wid, _active| loop {
                let i = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                if i >= wave_len {
                    break;
                }
                let seq = wave_start + i;
                let lo = seq * BATCH_SIZE;
                let hi = (lo + BATCH_SIZE).min(order.len());
                let mut b = gather_to_owned_batch_ex(combined, &order[lo..hi], false);
                b.batch_seq = seq as u64;
                // SAFETY: each `i` in `0..wave_len` is claimed at most once via atomic `fetch_add`.
                unsafe { view.slice_mut(i, 1)[0] = Some(b) };
            });
        }
        if let Some(res) = wave_res.as_mut() {
            let wave_bytes: usize = wave_out
                .iter()
                .flatten()
                .map(estimate_batch_untracked_bytes)
                .fold(0usize, usize::saturating_add);
            let _ = res.set_usage(wave_bytes);
        }
        for b in wave_out.into_iter().flatten() {
            if let Some(res) = wave_res.as_mut() {
                res.release(estimate_batch_untracked_bytes(&b));
            }
            sink.push_batch(b)?;
        }
        if let Some(res) = wave_res.as_mut() {
            let _ = res.set_usage(0);
        }
        wave_start += wave_len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sort_and_emit_in_memory(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let combined = concat_to_owned_batch_parallel(batches, schema, exec);
    if combined.is_empty() {
        return Ok(());
    }
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let order = sort_dense_indices_parallel(&combined, keys, cmp_mode, exec)?;
    gather_into_sink_parallel(&combined, &order, budget, exec, cancel, sink)
}

/// Stateful external-memory sort collector with embedded [`MemoryReservation`], 1-FD
/// multiplexed 256 KiB block-buffered sorted run spilling, and streaming multi-pass k-way merge
/// into [`BatchSink`].
pub(crate) struct SortCollector {
    schema: Vec<LogicalType>,
    keys: Arc<[SortKey]>,
    cmp_mode: CmpMode,
    in_memory: Vec<OwnedBatch>,
    in_memory_bytes: usize,
    in_memory_tracked_bytes: usize,
    spilled_runs: Vec<SpillSegment>,
    spill_appender: MultiplexedSpillAppender,
    reservation: MemoryReservation,
}

impl SortCollector {
    /// Creates a new [`SortCollector`] backed by `reservation`.
    pub(crate) fn new(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        cmp_mode: CmpMode,
        reservation: MemoryReservation,
    ) -> Result<Self, EngineError> {
        check_sort_keys(&keys, schema.len())?;
        Ok(Self {
            schema: schema.iter().map(unwrap_dict_type).collect(),
            keys: Arc::from(keys),
            cmp_mode,
            in_memory: Vec::new(),
            in_memory_bytes: 0,
            in_memory_tracked_bytes: 0,
            spilled_runs: Vec::new(),
            spill_appender: MultiplexedSpillAppender::new(),
            reservation,
        })
    }

    /// Consumes a batch into this collector, spilling a sorted run into the shared single-FD
    /// [`SpillFile`] whenever the embedded [`MemoryReservation`] exceeds its limit or requests
    /// cooperative spill (accounting for both untracked column arrays and `TrackedBuf` buffers).
    pub(crate) fn push_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        budget_acct: Option<&Arc<dyn BudgetAccount>>,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        let clone_to_owned = || take_to_owned_batch(batch.clone(), budget_acct).ok();
        let owned = match clone_to_owned() {
            Some(b) => b,
            None if !self.in_memory.is_empty() && self.reservation.pool().spill_io().is_some() => {
                self.spill_in_memory_run(spilled_counter)?;
                clone_to_owned().ok_or(EngineError::OutOfMemory)?
            }
            None => return Err(EngineError::OutOfMemory),
        };
        self.in_memory_bytes = self
            .in_memory_bytes
            .saturating_add(estimate_batch_untracked_bytes(&owned));
        self.in_memory_tracked_bytes = self
            .in_memory_tracked_bytes
            .saturating_add(owned.tracked_buffer_bytes());
        self.in_memory.push(owned);

        let total_held = self
            .in_memory_bytes
            .saturating_add(self.in_memory_tracked_bytes);
        let over_budget = self.reservation.set_usage(self.in_memory_bytes).is_err();
        let coop_spill = self.reservation.should_spill()
            || (self.reservation.pool().is_under_pressure()
                && total_held >= self.reservation.floor());
        if over_budget || (coop_spill && total_held > 0) {
            if self.reservation.pool().spill_io().is_some() {
                self.spill_in_memory_run(spilled_counter)?;
            } else if over_budget {
                return Err(EngineError::OutOfMemory);
            }
        }
        Ok(())
    }

    /// Sorts all currently buffered in-memory batches and appends them as one sorted 256 KiB
    /// block-buffered [`SpillSegment`] run into this collector's single shared [`SpillFile`],
    /// reclaiming RAM immediately without allocating additional OS file descriptors.
    pub(crate) fn spill_in_memory_run(
        &mut self,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        if self.in_memory.is_empty() {
            return Ok(());
        }
        let spill_io = self
            .reservation
            .pool()
            .spill_io()
            .cloned()
            .ok_or(EngineError::OutOfMemory)?;
        let chunk_rows = spill_chunk_rows_for_budget(&self.schema, self.reservation.pool().limit());
        let sorted_batches = sort_and_chunk_run(
            core::mem::take(&mut self.in_memory),
            &self.schema,
            &self.keys,
            self.cmp_mode,
            chunk_rows,
        )?;
        if !sorted_batches.is_empty() {
            let seg =
                self.spill_appender
                    .append_batches(&sorted_batches, &spill_io, spilled_counter)?;
            if seg.len > 0 {
                self.spilled_runs.push(seg);
            }
        }
        self.in_memory_bytes = 0;
        self.in_memory_tracked_bytes = 0;
        self.reservation.set_usage(0)?;
        Ok(())
    }

    /// Merges multiple workers' [`SortCollector`]s and streams sorted output batches directly into
    /// `sink`, using in-memory bit-skipping radix sort when unspilled or multi-pass k-way external
    /// merge when any worker spilled (or when final sort overhead exceeds the memory budget with
    /// `SpillIo`).
    pub(crate) fn merge_and_finish_into_sink(
        mut collectors: Vec<Self>,
        spilled_counter: Option<&AtomicU64>,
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
        let (schema, keys, cmp_mode, pool) = (
            first.schema.clone(),
            Arc::clone(&first.keys),
            first.cmp_mode,
            first.reservation.pool().clone(),
        );

        if collectors.iter().all(|c| c.spilled_runs.is_empty()) {
            let mut all_batches = Vec::new();
            let mut held_res = Vec::with_capacity(collectors.len());
            for c in collectors.drain(..) {
                all_batches.extend(c.in_memory);
                held_res.push(c.reservation);
            }
            if all_batches.is_empty() {
                return Ok(());
            }
            let held_bytes = held_res
                .iter()
                .map(MemoryReservation::used)
                .fold(0usize, usize::saturating_add);
            let tracked = all_batches
                .iter()
                .map(VectorBatch::tracked_buffer_bytes)
                .fold(0usize, usize::saturating_add);
            let extra = estimate_sort_bytes(&all_batches, &schema)
                .saturating_sub(held_bytes.saturating_add(tracked));
            let sort_guard = if extra > 0 {
                match pool.reserve(extra) {
                    Ok(g) => Some(g),
                    Err(EngineError::OutOfMemory) if pool.spill_io().is_some() => {
                        let spill_io = pool.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
                        let runs = spill_batches_multiplexed(
                            all_batches,
                            &schema,
                            &keys,
                            cmp_mode,
                            (pool.limit() / 2).max(64 * 1024),
                            spill_chunk_rows_for_budget(&schema, pool.limit()),
                            &spill_io,
                            spilled_counter,
                            cancel,
                        )?;
                        drop(held_res);
                        return kway_merge_spill_runs_into_sink(
                            runs,
                            &schema,
                            &keys,
                            cmp_mode,
                            &pool,
                            spilled_counter,
                            cancel,
                            sink,
                        );
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            all_batches.sort_by_key(VectorBatch::seq);
            let res = sort_and_emit_in_memory(
                &all_batches,
                &schema,
                &keys,
                cmp_mode,
                Some(&pool),
                exec,
                cancel,
                sink,
            );
            drop((all_batches, held_res, sort_guard));
            return res;
        }

        let mut runs = Vec::new();
        for mut c in collectors {
            if !c.in_memory.is_empty() {
                c.spill_in_memory_run(spilled_counter)?;
            }
            runs.append(&mut c.spilled_runs);
        }
        if runs.is_empty() {
            return Ok(());
        }
        kway_merge_spill_runs_into_sink(
            runs,
            &schema,
            &keys,
            cmp_mode,
            &pool,
            spilled_counter,
            cancel,
            sink,
        )
    }
}

/// Groups `batches` into accumulated multi-batch sorted runs up to `run_target_bytes` and writes
/// all runs sequentially into a single multiplexed [`SpillFile`], returning one [`SpillSegment`]
/// per sorted run.
#[allow(clippy::too_many_arguments)]
pub(super) fn spill_batches_multiplexed(
    batches: Vec<OwnedBatch>,
    schema: &[LogicalType],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    run_target_bytes: usize,
    run_chunk_rows: usize,
    spill_io: &Arc<dyn crate::host::SpillIo>,
    spilled_counter: Option<&AtomicU64>,
    cancel: &dyn CancelToken,
) -> Result<Vec<SpillSegment>, EngineError> {
    let mut writer = SpillBatchWriter::new(spill_io.create_file()?);
    let (mut seg_ranges, mut acc, mut acc_bytes) = (Vec::new(), Vec::new(), 0usize);

    let mut flush_acc = |acc: &mut Vec<OwnedBatch>| -> Result<(), EngineError> {
        if acc.is_empty() {
            return Ok(());
        }
        let sorted =
            sort_and_chunk_run(core::mem::take(acc), schema, keys, cmp_mode, run_chunk_rows)?;
        if !sorted.is_empty() {
            let start = writer.bytes_written();
            for b in &sorted {
                writer.write_batch(b)?;
            }
            let len = writer.bytes_written() - start;
            if len > 0 {
                seg_ranges.push((start, len));
            }
        }
        Ok(())
    };

    for b in batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if b.is_empty() {
            continue;
        }
        let b_bytes = estimate_batch_untracked_bytes(&b);
        if !acc.is_empty() && acc_bytes.saturating_add(b_bytes) > run_target_bytes {
            flush_acc(&mut acc)?;
            acc_bytes = 0;
        }
        acc.push(b);
        acc_bytes = acc_bytes.saturating_add(b_bytes);
    }
    flush_acc(&mut acc)?;
    finish_segments(writer, seg_ranges, spilled_counter)
}

/// Zero-encoding batch-buffered cursor over one sorted [`SpillSegment`] with [`BudgetPool`]
/// accounting for the active in-memory batch.
pub(crate) struct SortRunCursor<'a> {
    reader: SpillBatchReader<'a>,
    cur_batch: Option<OwnedBatch>,
    cur_row: usize,
    batch_res: MemoryReservation,
}

impl<'a> SortRunCursor<'a> {
    pub(crate) fn new(
        seg: &'a SpillSegment,
        block_size: usize,
        pool: &BudgetPool,
        budget: Option<Arc<dyn BudgetAccount>>,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            reader: SpillBatchReader::from_segment_with_block_size(seg, block_size)?
                .with_budget(budget),
            cur_batch: None,
            cur_row: 0,
            batch_res: pool.register_reservation(0),
        })
    }

    pub(crate) fn advance(&mut self) -> Result<bool, EngineError> {
        loop {
            if let Some(batch) = &self.cur_batch {
                if self.cur_row < batch.len() {
                    self.cur_row += 1;
                    return Ok(true);
                }
                self.cur_batch = None;
                self.cur_row = 0;
                self.batch_res.set_usage(0)?;
            }
            let next = if self.batch_res.pool().limit() >= 4096 {
                self.reader.next_batch_reserved(&mut self.batch_res)?
            } else {
                let b = self.reader.next_batch()?;
                if let Some(ref batch) = b {
                    let need = estimate_batch_untracked_bytes(batch);
                    if self.batch_res.set_usage(need).is_err() {
                        let avail = self.batch_res.pool().spillable_headroom();
                        let _ = self.batch_res.set_usage(need.min(avail));
                    }
                }
                b
            };
            match next {
                Some(b) if !b.is_empty() => {
                    self.batch_res.shrink_to_fit();
                    self.cur_batch = Some(b);
                    self.cur_row = 1;
                    return Ok(true);
                }
                Some(_) => {
                    self.batch_res.set_usage(0)?;
                }
                None => return Ok(false),
            }
        }
    }

    #[inline]
    pub(crate) fn current_batch_and_phys(&self) -> Option<(&OwnedBatch, usize)> {
        let batch = self.cur_batch.as_ref()?;
        let row_idx = self.cur_row.checked_sub(1)?;
        Some((
            batch,
            batch.sel.as_ref().map_or(row_idx, |s| s[row_idx] as usize),
        ))
    }
}

pub(crate) struct RunHeap<'a> {
    pub(crate) heap: Vec<usize>,
    keys: &'a [SortKey],
    cmp_mode: CmpMode,
}

impl<'a> RunHeap<'a> {
    pub(crate) fn new(cap: usize, keys: &'a [SortKey], cmp_mode: CmpMode) -> Self {
        Self {
            heap: Vec::with_capacity(cap),
            keys,
            cmp_mode,
        }
    }

    #[inline]
    fn less(&self, a: usize, b: usize, cursors: &[SortRunCursor<'_>]) -> bool {
        let (ba, pa) = cursors[a].current_batch_and_phys().unwrap();
        let (bb, pb) = cursors[b].current_batch_and_phys().unwrap();
        cmp_batch_rows(ba, pa, bb, pb, self.keys, self.cmp_mode).then_with(|| a.cmp(&b))
            == Ordering::Less
    }

    pub(crate) fn push(&mut self, idx: usize, cursors: &[SortRunCursor<'_>]) {
        let mut pos = self.heap.len();
        self.heap.push(idx);
        while pos > 0 && self.less(self.heap[pos], self.heap[(pos - 1) >> 1], cursors) {
            let p = (pos - 1) >> 1;
            self.heap.swap(pos, p);
            pos = p;
        }
    }

    pub(crate) fn advance_root(
        &mut self,
        cursors: &mut [SortRunCursor<'_>],
    ) -> Result<(), EngineError> {
        let run_idx = self.heap[0];
        if cursors[run_idx].advance()? {
            self.sift_down(0, cursors);
        } else {
            self.heap.swap_remove(0);
            if !self.heap.is_empty() {
                self.sift_down(0, cursors);
            }
        }
        Ok(())
    }

    fn sift_down(&mut self, mut pos: usize, cursors: &[SortRunCursor<'_>]) {
        let n = self.heap.len();
        while (pos << 1) + 1 < n {
            let l = (pos << 1) + 1;
            let best = if l + 1 < n && self.less(self.heap[l + 1], self.heap[l], cursors) {
                l + 1
            } else {
                l
            };
            if !self.less(self.heap[best], self.heap[pos], cursors) {
                break;
            }
            self.heap.swap(pos, best);
            pos = best;
        }
    }
}

/// Opens `SortRunCursor`s and initializes a min-heap over `runs`, returning `(reader_res, cursors, heap)`.
pub(crate) fn open_sorted_run_merge<'a>(
    runs: &'a [SpillSegment],
    keys: &'a [SortKey],
    cmp_mode: CmpMode,
    pool: &BudgetPool,
    track_bufs: bool,
) -> Result<(MemoryReservation, Vec<SortRunCursor<'a>>, RunHeap<'a>), EngineError> {
    let fanin = runs.len();
    let (reader_res, block_size) = reserve_merge_block_size(pool, fanin);
    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        track_bufs.then(|| Arc::new(pool.clone()) as Arc<dyn BudgetAccount>);
    let mut cursors = Vec::with_capacity(fanin);
    for seg in runs {
        cursors.push(SortRunCursor::new(
            seg,
            block_size,
            pool,
            budget_acct.clone(),
        )?);
    }
    let mut rheap = RunHeap::new(fanin, keys, cmp_mode);
    for idx in 0..fanin {
        if cursors[idx].advance()? {
            rheap.push(idx, &cursors);
        }
    }
    Ok((reader_res, cursors, rheap))
}

/// Multi-pass bounded-fan-in run reducer shared by external sort and external hash aggregation.
pub(crate) fn reduce_spill_runs_multipass(
    mut runs: Vec<SpillSegment>,
    pool: &BudgetPool,
    spilled_counter: Option<&AtomicU64>,
    cancel: &dyn CancelToken,
    mut merge_chunk: impl FnMut(&[SpillSegment], &mut SpillBatchWriter) -> Result<(), EngineError>,
) -> Result<Vec<SpillSegment>, EngineError> {
    let fanin_cap = (pool.limit() / 4096).clamp(2, MAX_MERGE_FANIN);
    while runs.len() > fanin_cap {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let spill_io = pool.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
        let mut writer = SpillBatchWriter::new(spill_io.create_file()?);
        let mut next_ranges = Vec::with_capacity(runs.len().div_ceil(fanin_cap));
        for chunk in runs.chunks(fanin_cap) {
            let start = writer.bytes_written();
            merge_chunk(chunk, &mut writer)?;
            let len = writer.bytes_written() - start;
            if len > 0 {
                next_ranges.push((start, len));
            }
        }
        runs = finish_segments(writer, next_ranges, spilled_counter)?;
    }
    Ok(runs)
}

#[allow(clippy::too_many_arguments)]
fn kway_merge_group(
    runs: &[SpillSegment],
    schema: &[LogicalType],
    keys: &Arc<[SortKey]>,
    cmp_mode: CmpMode,
    pool: &BudgetPool,
    out_chunk_rows: usize,
    track_out_bufs: bool,
    cancel: &dyn CancelToken,
    mut on_batch: impl FnMut(OwnedBatch) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    if runs.is_empty() {
        return Ok(());
    }
    let (reader_res, mut cursors, mut rheap) =
        open_sorted_run_merge(runs, keys, cmp_mode, pool, true)?;
    let out_chunk_rows = out_chunk_rows.clamp(1, BATCH_SIZE);
    let max_blk = (pool.limit() / 4).clamp(256, super::super::row_store::ROW_BLOCK_BYTES);
    let mut pending =
        RowBlockStore::with_heap_block_bytes(RowLayout::with_block_bytes(schema, max_blk), max_blk);
    let mut pending_res = pool.register_reservation(0);
    let track_bufs = pool.limit() >= 4096;
    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        (track_out_bufs && track_bufs).then(|| Arc::new(pool.clone()) as Arc<dyn BudgetAccount>);
    let mut seq = 0u64;

    while !rheap.heap.is_empty() {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if let Some((batch, phys)) = cursors[rheap.heap[0]].current_batch_and_phys() {
            pending.append_row(batch, phys)?;
        }
        rheap.advance_root(&mut cursors)?;
        let need = pending.estimated_bytes();
        let over_budget = if pending_res.set_usage(need).is_err() {
            if !track_bufs {
                let avail = pool.spillable_headroom();
                let _ = pending_res.set_usage(need.min(avail));
            }
            true
        } else {
            false
        };
        if pending.len() >= out_chunk_rows || (over_budget && !pending.is_empty()) {
            let drained = pending.drain_to_batch(seq, budget_acct.as_ref())?;
            pending_res.set_usage(0)?;
            on_batch(drained)?;
            seq += 1;
        }
    }
    if !pending.is_empty() {
        let drained = pending.drain_to_batch(seq, budget_acct.as_ref())?;
        pending_res.set_usage(0)?;
        on_batch(drained)?;
    }
    drop((pending_res, cursors, reader_res));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn kway_merge_spill_runs_into_sink(
    runs: Vec<SpillSegment>,
    schema: &[LogicalType],
    keys: &Arc<[SortKey]>,
    cmp_mode: CmpMode,
    pool: &BudgetPool,
    spilled_counter: Option<&AtomicU64>,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let pass_chunk_rows = spill_chunk_rows_for_budget(schema, pool.limit());
    let runs = reduce_spill_runs_multipass(runs, pool, spilled_counter, cancel, |chunk, w| {
        kway_merge_group(
            chunk,
            schema,
            keys,
            cmp_mode,
            pool,
            pass_chunk_rows,
            true,
            cancel,
            |b| w.write_batch(&b),
        )
    })?;
    kway_merge_group(
        &runs,
        schema,
        keys,
        cmp_mode,
        pool,
        BATCH_SIZE,
        false,
        cancel,
        |b| sink.push_batch(b),
    )
}

/// Sorts all rows across `batches` according to `keys` and `cmp_mode`, enforcing an optional
/// [`BudgetPool`] ceiling, spilling sorted runs via [`SortCollector`] when `SpillIo` is attached,
/// and streaming sorted output batches into `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sort_batches_into_sink(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    spilled_counter: Option<&AtomicU64>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(());
    };
    let schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let _budget_guard = if let Some(pool) = budget {
        let est = estimate_sort_bytes(batches, &schema);
        match if est > 0 {
            pool.reserve(est).map(Some)
        } else {
            Ok(None)
        } {
            Ok(g) => g,
            Err(EngineError::OutOfMemory) if pool.spill_io().is_some() => {
                let mut collector = SortCollector::new(
                    schema,
                    keys.to_vec(),
                    cmp_mode,
                    pool.register_default_reservation(),
                )?;
                for b in batches {
                    if cancel.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    collector.push_batch(b, None, spilled_counter)?;
                }
                return SortCollector::merge_and_finish_into_sink(
                    vec![collector],
                    spilled_counter,
                    exec,
                    cancel,
                    sink,
                );
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    sort_and_emit_in_memory(batches, &schema, keys, cmp_mode, budget, exec, cancel, sink)
}

/// Sorts all rows across `batches` according to `keys` and `cmp_mode`, enforcing an optional
/// [`BudgetPool`] ceiling and leveraging parallel concatenation on `exec`.
pub(crate) fn sort_batches_with_budget(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    budget: Option<&BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let mut collect = CollectBatchSink::new();
    sort_batches_into_sink(
        batches,
        keys,
        cmp_mode,
        budget,
        None,
        exec,
        cancel,
        &mut collect,
    )?;
    Ok(collect.into_batches())
}

/// Sorts all rows across `batches` according to `keys` and `cmp_mode`.
pub fn sort_batches(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    cmp_mode: CmpMode,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    sort_batches_with_budget(batches, keys, cmp_mode, None, exec, cancel)
}
