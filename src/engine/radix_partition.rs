//! Shared vectorized hash-radix partitioning and 1-FD multiplexed spilling used by
//! `Window`, `HashAggregate`, and partitioned join operators.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::AtomicU64;

use crate::model::columnar::hash::{
    hash_bytes_long, hash_i64, hash_inline_words, hash_numeric_u64,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, LogicalType, OwnedBatch, ValidityBitmap,
    VectorBatch,
};

use super::EngineError;
use super::budget::{
    BudgetPool, MemoryReservation, estimate_batch_untracked_bytes, logical_type_row_width,
};
use super::eval_ops::hash_batch_key_cols;
use super::row_store::{MultiplexedSpillAppender, reload_segments_tracked};
use super::sort::{append_indexed_col_rows, concat_to_owned_batch, flush_col_arena};
use super::spill::{SpillBatchReader, SpillBatchWriter, SpillSegment};
use super::unwrap_dict_type;
use super::window::ChunkVecPool;

struct StagedChunk {
    columns: Vec<ColumnData<'static>>,
    valids: Vec<Option<ValidityBitmap>>,
    absents: Vec<Option<Box<ValidityBitmap>>>,
    arenas: Vec<Vec<u8>>,
    hashes: Vec<u64>,
    len: usize,
}

#[inline]
fn reserve_capped<T>(v: &mut Vec<T>, cap: usize) {
    if v.capacity() < cap {
        v.reserve_exact(cap - v.len());
    }
}

impl StagedChunk {
    fn new_empty(schema: &[LogicalType]) -> Self {
        Self {
            columns: schema
                .iter()
                .map(|ty| ColumnVector::new_empty(ty.clone(), 0).data)
                .collect(),
            valids: vec![None; schema.len()],
            absents: vec![None; schema.len()],
            arenas: vec![Vec::new(); schema.len()],
            hashes: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn ensure_cap(&mut self, needed: usize, store_hashes: bool, full_chunk: bool) {
        let cap = if full_chunk {
            BATCH_SIZE.max(needed)
        } else {
            needed.next_power_of_two().clamp(64, BATCH_SIZE).max(needed)
        };
        macro_rules! cap_flat {
            ($($var:ident),+) => {
                for data in &mut self.columns {
                    match data {
                        $(ColumnData::$var(v) => reserve_capped(v, cap),)+
                        ColumnData::StringView { views, .. } => reserve_capped(views, cap),
                        ColumnData::Variant(vc) => reserve_capped(&mut vc.values, cap),
                        _ => {}
                    }
                }
            };
        }
        cap_flat!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool);
        if store_hashes {
            reserve_capped(&mut self.hashes, cap);
        }
    }

    fn into_owned_batch_with_hashes(
        mut self,
        schema: &[LogicalType],
    ) -> Result<(OwnedBatch, Option<Vec<u64>>), EngineError> {
        let hashes = (!self.hashes.is_empty()).then_some(core::mem::take(&mut self.hashes));
        let batch = self.into_owned_batch(schema)?;
        Ok((batch, hashes))
    }

    fn into_owned_batch(mut self, schema: &[LogicalType]) -> Result<OwnedBatch, EngineError> {
        for (data, arena) in self.columns.iter_mut().zip(&mut self.arenas) {
            flush_col_arena(data, arena, None)?;
        }
        let columns = schema
            .iter()
            .zip(self.columns)
            .zip(self.valids)
            .zip(self.absents)
            .map(|(((ty, data), valid), absent)| {
                let mut col = ColumnVector::new(ty.clone(), data);
                col.set_validity_and_absent(
                    valid.filter(|b| !b.all_are_valid()),
                    absent.filter(|b| b.count_valid() > 0),
                );
                col
            })
            .collect();
        Ok(VectorBatch {
            columns,
            sel: None,
            raw_len: self.len,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        })
    }
}

/// One radix hash bucket accumulating columnar chunks in RAM and/or spilled [`SpillSegment`]s.
pub(crate) struct RadixBucket {
    chunks: Vec<StagedChunk>,
    active: Option<StagedChunk>,
    spilled_segments: Vec<SpillSegment>,
    in_memory_bytes: usize,
    total_rows: usize,
    arena_hint: usize,
}

impl RadixBucket {
    const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            active: None,
            spilled_segments: Vec::new(),
            in_memory_bytes: 0,
            total_rows: 0,
            arena_hint: 0,
        }
    }
    #[inline]
    pub(crate) const fn total_rows(&self) -> usize {
        self.total_rows
    }
    #[inline]
    pub(crate) const fn in_memory_bytes(&self) -> usize {
        self.in_memory_bytes
    }
    #[inline]
    pub(crate) fn has_spilled(&self) -> bool {
        !self.spilled_segments.is_empty()
    }
    #[inline]
    fn has_in_memory(&self) -> bool {
        !self.chunks.is_empty() || self.active.as_ref().is_some_and(|c| c.len > 0)
    }

    fn write_in_memory_to_writer(
        &mut self,
        schema: &[LogicalType],
        writer: &mut SpillBatchWriter,
    ) -> Result<(u64, u64), EngineError> {
        let start = writer.bytes_written();
        for chunk in self.chunks.drain(..).chain(self.active.take()) {
            if chunk.len > 0 {
                writer.write_batch(&chunk.into_owned_batch(schema)?)?;
            }
        }
        self.in_memory_bytes = 0;
        Ok((start, writer.bytes_written() - start))
    }

    fn push_rows(
        &mut self,
        batch: &VectorBatch<'_>,
        schema: &[LogicalType],
        mut phys_rows: &[u32],
        mut row_hashes: Option<&[u64]>,
    ) -> Result<usize, EngineError> {
        self.total_rows += phys_rows.len();
        let mut arena_added = 0usize;
        while !phys_rows.is_empty() {
            if self.active.as_ref().is_some_and(|c| c.len == BATCH_SIZE)
                && let Some(full) = self.active.take()
            {
                let max_arena = full.arenas.iter().map(Vec::len).max().unwrap_or(0);
                if max_arena > 0 {
                    self.arena_hint = max_arena.next_power_of_two().min(64 * 1024);
                }
                self.chunks.push(full);
            }
            let full_chunk = !self.chunks.is_empty();
            let arena_hint = self.arena_hint;
            let active = self.active.get_or_insert_with(|| {
                let mut c = StagedChunk::new_empty(schema);
                if full_chunk && arena_hint > 0 {
                    for (data, arena) in c.columns.iter().zip(&mut c.arenas) {
                        if matches!(data, ColumnData::StringView { .. }) {
                            arena.reserve_exact(arena_hint);
                        }
                    }
                }
                c
            });
            let take = phys_rows.len().min(BATCH_SIZE - active.len);
            let (head, tail) = phys_rows.split_at(take);
            let (start_len, new_len) = (active.len, active.len + take);
            active.ensure_cap(new_len, row_hashes.is_some(), full_chunk);
            if let Some(hs) = row_hashes {
                let (h_head, h_tail) = hs.split_at(take);
                active.hashes.extend_from_slice(h_head);
                row_hashes = Some(h_tail);
            }

            for (c_idx, src_col) in batch.columns.iter().enumerate() {
                arena_added = arena_added.saturating_add(append_indexed_col_rows(
                    src_col,
                    head,
                    start_len,
                    &mut active.columns[c_idx],
                    &mut active.valids[c_idx],
                    &mut active.absents[c_idx],
                    &mut active.arenas[c_idx],
                )?);
            }
            active.len = new_len;
            phys_rows = tail;
        }
        Ok(arena_added)
    }

    /// Streams all in-memory chunks and spilled segments of this bucket as dense [`OwnedBatch`]es.
    pub(crate) fn drain_batches_into(
        self,
        schema: &[LogicalType],
        budget_acct: Option<&Arc<dyn BudgetAccount>>,
        mut on_batch: impl FnMut(OwnedBatch) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.drain_batches_with_hashes_into(schema, budget_acct, |batch, _| on_batch(batch))
    }

    /// Streams all in-memory chunks (with optional retained 64-bit hashes) and spilled segments
    /// (`None` hashes) as dense [`OwnedBatch`]es.
    pub(crate) fn drain_batches_with_hashes_into(
        self,
        schema: &[LogicalType],
        budget_acct: Option<&Arc<dyn BudgetAccount>>,
        mut on_batch: impl FnMut(OwnedBatch, Option<Vec<u64>>) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        for chunk in self.chunks.into_iter().chain(self.active) {
            if chunk.len > 0 {
                let (batch, hashes) = chunk.into_owned_batch_with_hashes(schema)?;
                on_batch(batch, hashes)?;
            }
        }
        for seg in &self.spilled_segments {
            let mut reader = SpillBatchReader::from_segment(seg)?.with_budget(budget_acct.cloned());
            while let Some(b) = reader.next_batch()? {
                if !b.is_empty() {
                    on_batch(b, None)?;
                }
            }
        }
        Ok(())
    }
}

/// Unified streaming hash-radix partitioner with vectorized scatter, checked arena chunking,
/// embedded RAII [`MemoryReservation`], and 1-FD multiplexed [`MultiplexedSpillAppender`] spilling.
pub(crate) struct RadixPartitionStore {
    schema: Vec<LogicalType>,
    num_buckets: usize,
    bucket_shift: u32,
    row_fixed_bytes: usize,
    staged_bytes: usize,
    store_hashes: bool,
    buckets: Vec<RadixBucket>,
    bucket_ids_scratch: Vec<u8>,
    hashes_scratch: Vec<u64>,
    grouped_rows_scratch: Vec<u32>,
    grouped_hashes_scratch: Vec<u64>,
    spill_appender: MultiplexedSpillAppender,
    reservation: MemoryReservation,
}

impl RadixPartitionStore {
    pub(crate) fn new(
        schema: &[LogicalType],
        num_buckets: usize,
        reservation: MemoryReservation,
    ) -> Self {
        assert!(
            num_buckets >= 2 && num_buckets.is_power_of_two() && num_buckets <= 256,
            "radix partition count must be a power of two in 2..=256"
        );
        let flat_schema: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
        let row_fixed_bytes = flat_schema
            .iter()
            .map(logical_type_row_width)
            .fold(0usize, usize::saturating_add);
        Self {
            schema: flat_schema,
            num_buckets,
            bucket_shift: 64 - num_buckets.trailing_zeros(),
            row_fixed_bytes,
            staged_bytes: 0,
            store_hashes: false,
            buckets: (0..num_buckets).map(|_| RadixBucket::new()).collect(),
            bucket_ids_scratch: Vec::with_capacity(BATCH_SIZE),
            hashes_scratch: Vec::new(),
            grouped_rows_scratch: Vec::with_capacity(BATCH_SIZE),
            grouped_hashes_scratch: Vec::new(),
            spill_appender: MultiplexedSpillAppender::new(),
            reservation,
        }
    }

    /// Retains precomputed 64-bit hashes per in-memory staged chunk so downstream hash-table
    /// consumers avoid re-hashing variable-width string keys during partition merge.
    #[inline]
    pub(crate) fn with_stored_hashes(mut self) -> Self {
        if !self.store_hashes {
            self.store_hashes = true;
            self.row_fixed_bytes = self.row_fixed_bytes.saturating_add(8);
            self.hashes_scratch.reserve(BATCH_SIZE);
            self.grouped_hashes_scratch.reserve(BATCH_SIZE);
        }
        self
    }

    #[inline]
    pub(crate) fn schema(&self) -> &[LogicalType] {
        &self.schema
    }
    #[inline]
    pub(crate) fn buckets(&self) -> &[RadixBucket] {
        &self.buckets
    }
    #[inline]
    pub(crate) fn into_parts(self) -> (Vec<RadixBucket>, MemoryReservation) {
        (self.buckets, self.reservation)
    }

    /// Scatters `batch` into radix buckets by hashing `key_cols` under `seed`.
    pub(crate) fn push_batch_by_keys(
        &mut self,
        batch: &VectorBatch<'_>,
        key_cols: &[usize],
        seed: u64,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        let active = batch.len();
        if active == 0 {
            return Ok(());
        }
        let key_col = &batch.columns[key_cols[0]];
        if key_cols.len() == 1 && batch.sel.is_none() && key_col.is_fast_all_valid() {
            let raw_i64_hash_safe = matches!(
                key_col.logical_type,
                LogicalType::Int64
                    | LogicalType::Int32
                    | LogicalType::Date32
                    | LogicalType::Decimal { scale: 0, .. }
            );
            match &key_col.data {
                ColumnData::FlatI64(v) if raw_i64_hash_safe => {
                    return self.scatter_iter(
                        batch,
                        v[..active].iter().map(|&k| hash_i64(k, seed)),
                        spilled_counter,
                    );
                }
                ColumnData::FlatU64(v) => {
                    return self.scatter_iter(
                        batch,
                        v[..active].iter().map(|&k| hash_numeric_u64(k, seed)),
                        spilled_counter,
                    );
                }
                ColumnData::FlatI32(v) if raw_i64_hash_safe => {
                    return self.scatter_iter(
                        batch,
                        v[..active].iter().map(|&k| hash_i64(i64::from(k), seed)),
                        spilled_counter,
                    );
                }
                ColumnData::StringView { views, buffers } => {
                    let bufs = buffers.as_slice();
                    let single = (bufs.len() == 1).then(|| bufs[0].as_slice());
                    return self.scatter_iter(
                        batch,
                        views[..active].iter().map(|&sv| {
                            if sv.is_inline() {
                                let (lo, hi) = sv.words_u64();
                                hash_inline_words(lo, hi, seed)
                            } else {
                                let off = sv.offset().unwrap_or(0) as usize;
                                let b = match single {
                                    Some(b0) => b0,
                                    None => bufs[sv.buf_idx().unwrap_or(0) as usize].as_slice(),
                                };
                                hash_bytes_long(&b[off..off + sv.len()], seed)
                            }
                        }),
                        spilled_counter,
                    );
                }
                _ => {}
            }
        }
        let sel = batch.sel.as_deref();
        self.scatter_iter(
            batch,
            (0..active).map(|i| {
                hash_batch_key_cols(batch, sel.map_or(i, |s| s[i] as usize), key_cols, seed)
            }),
            spilled_counter,
        )
    }

    /// Scatters `batch` into radix buckets using precomputed 64-bit `hashes`.
    pub(crate) fn push_batch_with_hashes(
        &mut self,
        batch: &VectorBatch<'_>,
        hashes: &[u64],
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        self.scatter_iter(batch, hashes.iter().copied(), spilled_counter)
    }

    fn scatter_iter(
        &mut self,
        batch: &VectorBatch<'_>,
        hashes: impl Iterator<Item = u64>,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        let active = batch.len();
        if active == 0 {
            return Ok(());
        }
        self.bucket_ids_scratch.clear();
        self.bucket_ids_scratch.reserve(active);
        let (shift, mut counts) = (self.bucket_shift, [0u32; 256]);
        if self.store_hashes {
            self.hashes_scratch.clear();
            self.hashes_scratch.reserve(active);
            for h in hashes {
                let b = (h >> shift) as u8;
                self.bucket_ids_scratch.push(b);
                self.hashes_scratch.push(h);
                counts[b as usize] += 1;
            }
        } else {
            for h in hashes {
                let b = (h >> shift) as u8;
                self.bucket_ids_scratch.push(b);
                counts[b as usize] += 1;
            }
        }
        self.scatter_with_counts(batch, &counts[..self.num_buckets], spilled_counter)
    }

    fn scatter_with_counts(
        &mut self,
        batch: &VectorBatch<'_>,
        counts: &[u32],
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        let (active, mut starts, mut cur) = (batch.len(), [0u32; 256], 0u32);
        for (b, &cnt) in counts.iter().enumerate() {
            starts[b] = cur;
            cur += cnt;
        }
        let mut cursors = starts;
        self.grouped_rows_scratch.resize(active, 0);
        if self.store_hashes {
            self.grouped_hashes_scratch.resize(active, 0);
            for (i, &b) in self.bucket_ids_scratch.iter().enumerate() {
                let pos = cursors[b as usize] as usize;
                cursors[b as usize] += 1;
                self.grouped_rows_scratch[pos] = batch.sel.as_ref().map_or(i as u32, |s| s[i]);
                self.grouped_hashes_scratch[pos] = self.hashes_scratch[i];
            }
        } else {
            for (i, &b) in self.bucket_ids_scratch.iter().enumerate() {
                let pos = cursors[b as usize] as usize;
                cursors[b as usize] += 1;
                self.grouped_rows_scratch[pos] = batch.sel.as_ref().map_or(i as u32, |s| s[i]);
            }
        }

        let mut arena_added = 0usize;
        for (b, &cnt_u32) in counts.iter().enumerate() {
            let cnt = cnt_u32 as usize;
            if cnt == 0 {
                continue;
            }
            let lo = starts[b] as usize;
            let row_hashes = self
                .store_hashes
                .then(|| &self.grouped_hashes_scratch[lo..lo + cnt]);
            let b_arena = self.buckets[b].push_rows(
                batch,
                &self.schema,
                &self.grouped_rows_scratch[lo..lo + cnt],
                row_hashes,
            )?;
            self.buckets[b].in_memory_bytes = self.buckets[b].in_memory_bytes.saturating_add(
                cnt.saturating_mul(self.row_fixed_bytes)
                    .saturating_add(b_arena),
            );
            arena_added = arena_added.saturating_add(b_arena);
        }
        self.staged_bytes = self
            .staged_bytes
            .saturating_add(active.saturating_mul(self.row_fixed_bytes))
            .saturating_add(arena_added);

        let over = self.reservation.set_usage(self.staged_bytes).is_err();
        if over || (self.reservation.should_spill() && self.staged_bytes > 0) {
            if self.reservation.pool().spill_io().is_some() {
                self.flush_in_memory_to_spill(spilled_counter)?;
            } else if over {
                return Err(EngineError::OutOfMemory);
            }
        }
        Ok(())
    }

    /// Flushes all currently in-memory bucket chunks into ONE multiplexed [`SpillFile`] (1 FD).
    pub(crate) fn flush_in_memory_to_spill(
        &mut self,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        self.flush_selected_to_spill(None, spilled_counter)
    }

    /// Flushes in-memory chunks of buckets selected by `mask` (or all buckets when `mask` is
    /// `None`) into ONE multiplexed [`SpillFile`] (1 FD), keeping unselected buckets resident.
    pub(crate) fn flush_selected_to_spill(
        &mut self,
        mask: Option<&[bool]>,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(), EngineError> {
        let any_to_flush = self
            .buckets
            .iter()
            .enumerate()
            .any(|(i, b)| mask.is_none_or(|m| m[i]) && b.has_in_memory());
        if !any_to_flush {
            return Ok(());
        }
        let spill_io = self
            .reservation
            .pool()
            .spill_io()
            .cloned()
            .ok_or(EngineError::OutOfMemory)?;
        let (schema, buckets) = (&self.schema, &mut self.buckets);
        let (shared, ranges) =
            self.spill_appender
                .append_with_writer(&spill_io, spilled_counter, |w| {
                    let mut ranges = Vec::new();
                    for (b_idx, bucket) in buckets.iter_mut().enumerate() {
                        if mask.is_none_or(|m| m[b_idx]) && bucket.has_in_memory() {
                            let (off, len) = bucket.write_in_memory_to_writer(schema, w)?;
                            if len > 0 {
                                ranges.push((b_idx, off, len));
                            }
                        }
                    }
                    Ok(ranges)
                })?;
        for (b_idx, offset, len) in ranges {
            self.buckets[b_idx].spilled_segments.push(SpillSegment {
                file: Arc::clone(&shared),
                offset,
                len,
            });
        }
        self.staged_bytes = self
            .buckets
            .iter()
            .map(RadixBucket::in_memory_bytes)
            .fold(0usize, usize::saturating_add);
        let _ = self.reservation.set_usage(self.staged_bytes);
        Ok(())
    }
}

/// Materializes all rows across `staged_list` for one radix bucket into a single dense [`OwnedBatch`],
/// reloading any spilled segments under `budget` and recycling unspilled flat column `Vec`s into `pool`.
pub(crate) fn materialize_buckets_owned(
    staged_list: Vec<RadixBucket>,
    schema: &[LogicalType],
    budget: Option<&BudgetPool>,
    budget_acct: Option<Arc<dyn BudgetAccount>>,
    pool: Option<&mut ChunkVecPool>,
) -> Result<(OwnedBatch, Option<MemoryReservation>), EngineError> {
    let any_spilled = staged_list.iter().any(RadixBucket::has_spilled);
    let mut reload_res = any_spilled
        .then(|| budget.map(|b| b.register_reservation(0)))
        .flatten();
    let mut batches = Vec::new();
    for bucket in staged_list {
        if let Some(res) = reload_res.as_mut() {
            batches.extend(reload_segments_tracked(
                &bucket.spilled_segments,
                budget_acct.as_ref(),
                res,
            )?);
            for chunk in bucket.chunks.into_iter().chain(bucket.active) {
                if chunk.len > 0 {
                    let b = chunk.into_owned_batch(schema)?;
                    res.track_add(estimate_batch_untracked_bytes(&b))?;
                    batches.push(b);
                }
            }
        } else {
            bucket.drain_batches_into(schema, budget_acct.as_ref(), |b| {
                batches.push(b);
                Ok(())
            })?;
        }
    }
    let combined = concat_to_owned_batch(&batches, schema);
    if !any_spilled && let Some(p) = pool {
        for b in batches {
            for col in b.columns {
                p.recycle_col_data(col.data);
            }
        }
    } else {
        drop(batches);
    }
    if let Some(res) = reload_res.as_mut() {
        res.set_usage(estimate_batch_untracked_bytes(&combined))?;
    }
    Ok((combined, reload_res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::TimeUnit;

    #[test]
    fn radix_partition_hashes_timestamp64_and_scaled_decimal_consistently() {
        let pool = BudgetPool::new(1 << 20, None);
        let ts_ty = LogicalType::Timestamp64 {
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        };
        let dec_ty = LogicalType::Decimal {
            precision: 18,
            scale: 2,
        };
        for ty in [ts_ty, dec_ty] {
            let schema = [ty.clone()];
            let mut store_dense =
                RadixPartitionStore::new(&schema, 16, pool.register_reservation(0));
            let mut store_nullable =
                RadixPartitionStore::new(&schema, 16, pool.register_reservation(0));
            let vals = vec![100i64, 250, -42, 999_999, 1_234_567];
            let dense = VectorBatch {
                columns: vec![ColumnVector::new(
                    ty.clone(),
                    ColumnData::FlatI64(vals.clone()),
                )],
                sel: None,
                raw_len: vals.len(),
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            let mut with_null = vals.clone();
            with_null.push(0);
            let mut bm = ValidityBitmap::all_valid(with_null.len());
            bm.set_null(vals.len());
            let nullable = VectorBatch {
                columns: vec![ColumnVector::with_validity(
                    ty,
                    ColumnData::FlatI64(with_null),
                    Some(bm),
                )],
                sel: Some((0..vals.len() as u32).collect()),
                raw_len: vals.len() + 1,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            store_dense
                .push_batch_by_keys(&dense, &[0], 42, None)
                .unwrap();
            store_nullable
                .push_batch_by_keys(&nullable, &[0], 42, None)
                .unwrap();
            let counts_dense: Vec<usize> = store_dense
                .buckets()
                .iter()
                .map(RadixBucket::total_rows)
                .collect();
            let counts_nullable: Vec<usize> = store_nullable
                .buckets()
                .iter()
                .map(RadixBucket::total_rows)
                .collect();
            assert_eq!(counts_dense, counts_nullable);
        }
    }

    #[test]
    #[should_panic(expected = "radix partition count")]
    fn radix_partition_rejects_single_bucket() {
        let pool = BudgetPool::new(1 << 20, None);
        let _ = RadixPartitionStore::new(&[LogicalType::Int64], 1, pool.register_reservation(0));
    }
}
