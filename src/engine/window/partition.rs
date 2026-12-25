//! Streaming radix-partitioned collector and bounded-RAM bucket evaluator for multi-partition
//! SQL `WINDOW` (`PARTITION BY ...`) queries inside [`crate::engine::Pipeline`].
//!
//! Instead of buffering all input `OwnedBatch`es and concatenating a full-table copy before
//! scattering, each scan worker scatters incoming batches directly into 256 worker-local chunked
//! staging buckets (`<= 2,048` rows per chunk to avoid `Vec` doubling waste). During finalization,
//! each worker claims a bucket, materializes one compact bucket `OwnedBatch` while immediately
//! dropping its consumed staging chunks, evaluates all partitions in that bucket, and drops the
//! bucket batch before moving to the next bucket.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::WindowSpec;
use crate::model::columnar::hash::hash_i64;
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch, ValidityBitmap,
    VectorBatch,
};

use super::super::budget::{
    BudgetPool, OwnedBudgetGuard, estimate_batch_untracked_bytes, logical_type_row_width,
};
use super::super::sort::{
    col_row_is_null, copy_non_null_row, is_dense_sorted_parallel, push_default_slot,
    sort_dense_indices,
};
use super::super::{EngineError, unwrap_dict_type};
use super::parallel::{ChunkVecPool, eval_single_partition_parallel};
use super::{
    PARTITION_BUCKET_SHIFT, PARTITION_BUCKETS, SINGLE_PART_PAR_MIN_ROWS,
    build_partition_batches_auto, hash_partition_row, partition_rows_equal, sort_subset_rows,
};

/// Maximum rows stored in one staged chunk before flushing to `StagedBucket::chunks`.
const STAGE_CHUNK_ROWS: usize = BATCH_SIZE;

struct StagedChunk {
    columns: Vec<ColumnData>,
    valids: Vec<Option<ValidityBitmap>>,
    str_arena: Vec<u8>,
    len: usize,
}

impl StagedChunk {
    fn new_empty(schema: &[LogicalType]) -> Self {
        let mut columns = Vec::with_capacity(schema.len());
        for ty in schema {
            columns.push(ColumnVector::new_empty(ty.clone(), 0).data);
        }
        Self {
            columns,
            valids: vec![None; schema.len()],
            str_arena: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn ensure_cap(&mut self, needed_total: usize) {
        let target = needed_total
            .next_power_of_two()
            .clamp(64, STAGE_CHUNK_ROWS)
            .max(needed_total);
        for data in &mut self.columns {
            match data {
                ColumnData::FlatI32(v) => reserve_capped(v, target),
                ColumnData::FlatI64(v) => reserve_capped(v, target),
                ColumnData::FlatI128(v) => reserve_capped(v, target),
                ColumnData::FlatF64(v) => reserve_capped(v, target),
                ColumnData::FlatBool(v) => reserve_capped(v, target),
                ColumnData::StringView(v) => reserve_capped(v, target),
                ColumnData::Constant { .. }
                | ColumnData::Dictionary { .. }
                | ColumnData::Variant(_) => {}
            }
        }
    }
}

#[inline]
fn reserve_capped<T>(v: &mut Vec<T>, target_cap: usize) {
    if v.capacity() < target_cap {
        v.reserve_exact(target_cap - v.len());
    }
}

#[inline(always)]
fn gather_push<T: Copy>(src: &[T], dst: &mut Vec<T>, rows: &[u32]) {
    for &r in rows {
        dst.push(src[r as usize]);
    }
}

struct StagedBucket {
    chunks: Vec<StagedChunk>,
    active: Option<StagedChunk>,
    total_rows: usize,
}

impl StagedBucket {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            active: None,
            total_rows: 0,
        }
    }

    fn push_rows(
        &mut self,
        batch: &VectorBatch<'_>,
        schema: &[LogicalType],
        mut phys_rows: &[u32],
    ) -> usize {
        self.total_rows += phys_rows.len();
        let mut arena_added = 0usize;
        while !phys_rows.is_empty() {
            if self
                .active
                .as_ref()
                .is_some_and(|c| c.len == STAGE_CHUNK_ROWS)
                && let Some(full) = self.active.take()
            {
                self.chunks.push(full);
            }
            let active = self
                .active
                .get_or_insert_with(|| StagedChunk::new_empty(schema));
            let space = STAGE_CHUNK_ROWS - active.len;
            let take = phys_rows.len().min(space);
            let (head, tail) = phys_rows.split_at(take);
            let start_len = active.len;
            let arena_before = active.str_arena.len();
            active.ensure_cap(start_len + take);

            for (c_idx, src_col) in batch.columns.iter().enumerate() {
                let dst_data = &mut active.columns[c_idx];
                let dst_valid = &mut active.valids[c_idx];

                // Fast path: flat non-null source column and no nulls seen so far in this chunk.
                if src_col.is_fast_all_valid() && dst_valid.is_none() {
                    let copied = match (&src_col.data, dst_data) {
                        (ColumnData::FlatI64(s), ColumnData::FlatI64(d)) => {
                            gather_push(s, d, head);
                            true
                        }
                        (ColumnData::FlatF64(s), ColumnData::FlatF64(d)) => {
                            gather_push(s, d, head);
                            true
                        }
                        (ColumnData::FlatI32(s), ColumnData::FlatI32(d)) => {
                            gather_push(s, d, head);
                            true
                        }
                        (ColumnData::FlatI128(s), ColumnData::FlatI128(d)) => {
                            gather_push(s, d, head);
                            true
                        }
                        (ColumnData::FlatBool(s), ColumnData::FlatBool(d)) => {
                            gather_push(s, d, head);
                            true
                        }
                        _ => false,
                    };
                    if copied {
                        continue;
                    }
                }

                if let Some(bm) = dst_valid.as_mut() {
                    while bm.len() < start_len + take {
                        bm.push(true);
                    }
                }
                let dst_data = &mut active.columns[c_idx];
                for (offset, &r) in head.iter().enumerate() {
                    let phys = r as usize;
                    if col_row_is_null(src_col, phys) {
                        let bm = dst_valid
                            .get_or_insert_with(|| ValidityBitmap::all_valid(start_len + take));
                        bm.set_null(start_len + offset);
                        push_default_slot(dst_data);
                    } else {
                        copy_non_null_row(
                            src_col,
                            &batch.buffers,
                            phys,
                            dst_data,
                            &mut active.str_arena,
                        );
                    }
                }
            }

            arena_added = arena_added.saturating_add(active.str_arena.len() - arena_before);
            active.len += take;
            phys_rows = tail;
        }
        arena_added
    }
}

/// Per-worker streaming radix-partitioned collector for multi-partition `Sink::Window` queries.
pub(crate) struct WindowPartitionCollector {
    schema: Vec<LogicalType>,
    partition_by: Vec<usize>,
    seed: u64,
    single_i64_part_col: Option<usize>,
    row_fixed_bytes: usize,
    staged_bytes: usize,
    buckets: Vec<StagedBucket>,
    bucket_ids_scratch: Vec<u8>,
    grouped_rows_scratch: Vec<u32>,
}

impl WindowPartitionCollector {
    pub(crate) fn new(schema: &[LogicalType], partition_by: &[usize], seed: u64) -> Self {
        let flat_schema: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
        let row_fixed_bytes: usize = flat_schema
            .iter()
            .map(logical_type_row_width)
            .fold(0usize, usize::saturating_add);
        let single_i64_part_col = if partition_by.len() == 1
            && matches!(
                flat_schema[partition_by[0]],
                LogicalType::Int64 | LogicalType::Timestamp64 { .. }
            ) {
            Some(partition_by[0])
        } else {
            None
        };
        let buckets = (0..PARTITION_BUCKETS)
            .map(|_| StagedBucket::new())
            .collect();
        Self {
            schema: flat_schema,
            partition_by: partition_by.to_vec(),
            seed,
            single_i64_part_col,
            row_fixed_bytes,
            staged_bytes: 0,
            buckets,
            bucket_ids_scratch: Vec::with_capacity(BATCH_SIZE),
            grouped_rows_scratch: Vec::with_capacity(BATCH_SIZE),
        }
    }

    #[inline]
    pub(crate) const fn staged_bytes(&self) -> usize {
        self.staged_bytes
    }

    pub(crate) fn push_batch(&mut self, batch: &VectorBatch<'_>) {
        let active = batch.len();
        if active == 0 {
            return;
        }

        self.bucket_ids_scratch.clear();
        self.bucket_ids_scratch.resize(active, 0);
        let mut counts = [0u32; PARTITION_BUCKETS];

        // Fast path: single non-null FlatI64 partition key with dense (unselected) batch.
        let used_fast = if let Some(p_col) = self.single_i64_part_col
            && batch.sel.is_none()
            && batch.columns[p_col].is_fast_all_valid()
            && let ColumnData::FlatI64(vals) = &batch.columns[p_col].data
        {
            for (dst, &k) in self.bucket_ids_scratch.iter_mut().zip(&vals[..active]) {
                let b = (hash_i64(k, self.seed) >> PARTITION_BUCKET_SHIFT) as u8;
                *dst = b;
                counts[b as usize] += 1;
            }
            true
        } else {
            false
        };

        if !used_fast {
            for (i, dst) in self.bucket_ids_scratch.iter_mut().enumerate() {
                let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
                let h = hash_partition_row(batch, phys, &self.partition_by, self.seed);
                let b = (h >> PARTITION_BUCKET_SHIFT) as u8;
                *dst = b;
                counts[b as usize] += 1;
            }
        }

        // Prefix sum to group physical row indices by bucket in L1 cache, avoiding 256-way write
        // stream cache aliasing across columns.
        let mut starts = [0u32; PARTITION_BUCKETS];
        let mut cur = 0u32;
        for b in 0..PARTITION_BUCKETS {
            starts[b] = cur;
            cur += counts[b];
        }
        let mut cursors = starts;
        self.grouped_rows_scratch.resize(active, 0);
        match &batch.sel {
            None => {
                for (i, &b) in self.bucket_ids_scratch.iter().enumerate() {
                    let pos = cursors[b as usize] as usize;
                    cursors[b as usize] += 1;
                    self.grouped_rows_scratch[pos] = i as u32;
                }
            }
            Some(sel) => {
                for (i, &b) in self.bucket_ids_scratch.iter().enumerate() {
                    let pos = cursors[b as usize] as usize;
                    cursors[b as usize] += 1;
                    self.grouped_rows_scratch[pos] = sel[i];
                }
            }
        }

        let mut arena_added = 0usize;
        for b in 0..PARTITION_BUCKETS {
            let cnt = counts[b] as usize;
            if cnt == 0 {
                continue;
            }
            let lo = starts[b] as usize;
            let hi = lo + cnt;
            arena_added = arena_added.saturating_add(self.buckets[b].push_rows(
                batch,
                &self.schema,
                &self.grouped_rows_scratch[lo..hi],
            ));
        }
        self.staged_bytes = self
            .staged_bytes
            .saturating_add(active.saturating_mul(self.row_fixed_bytes))
            .saturating_add(arena_added);
    }
}

/// Consumes all workers' [`StagedBucket`]s for one hash bucket by value, building one compact
/// exact-capacity [`OwnedBatch`] and immediately recycling full-sized chunk `Vec`s into `pool`
/// (dropping partial chunks).
fn materialize_bucket_owned(
    staged_list: Vec<StagedBucket>,
    schema: &[LogicalType],
    total_rows: usize,
    mut pool: Option<&mut ChunkVecPool>,
) -> OwnedBatch {
    let mut out = VectorBatch::new_with_schema(schema, total_rows);
    let mut out_valids: Vec<Option<ValidityBitmap>> = vec![None; schema.len()];
    let mut row_cursor = 0usize;

    for bucket in staged_list {
        for chunk in bucket.chunks.into_iter().chain(bucket.active) {
            let clen = chunk.len;
            if clen == 0 {
                continue;
            }
            let buf_idx = if !chunk.str_arena.is_empty() {
                out.push_buffer(BufferBacking::from_vec(chunk.str_arena))
            } else {
                0
            };

            for (c_idx, (src_data, src_valid)) in
                chunk.columns.into_iter().zip(chunk.valids).enumerate()
            {
                match (&src_data, &mut out.columns[c_idx].data) {
                    (ColumnData::FlatI32(s), ColumnData::FlatI32(d)) => d.extend_from_slice(s),
                    (ColumnData::FlatI64(s), ColumnData::FlatI64(d)) => d.extend_from_slice(s),
                    (ColumnData::FlatI128(s), ColumnData::FlatI128(d)) => d.extend_from_slice(s),
                    (ColumnData::FlatF64(s), ColumnData::FlatF64(d)) => d.extend_from_slice(s),
                    (ColumnData::FlatBool(s), ColumnData::FlatBool(d)) => d.extend_from_slice(s),
                    (ColumnData::StringView(s), ColumnData::StringView(d)) => {
                        if buf_idx == 0 {
                            d.extend_from_slice(s);
                        } else {
                            for &sv in s {
                                if let Some(off) = sv.offset() {
                                    d.push(sv.with_loc(buf_idx, off));
                                } else {
                                    d.push(sv);
                                }
                            }
                        }
                    }
                    (ColumnData::Constant { len, .. }, ColumnData::Constant { len: dlen, .. }) => {
                        *dlen += *len;
                    }
                    _ => unreachable!("staged chunk schema must match bucket schema"),
                }
                if let Some(p) = pool.as_deref_mut() {
                    p.recycle_col_data(src_data);
                }

                if let Some(bm) = src_valid {
                    let dst_bm = out_valids[c_idx]
                        .get_or_insert_with(|| ValidityBitmap::all_valid(row_cursor + clen));
                    while dst_bm.len() < row_cursor + clen {
                        dst_bm.push(true);
                    }
                    for i in 0..clen {
                        if !bm.is_valid(i) {
                            dst_bm.set_null(row_cursor + i);
                        }
                    }
                } else if let Some(dst_bm) = out_valids[c_idx].as_mut() {
                    while dst_bm.len() < row_cursor + clen {
                        dst_bm.push(true);
                    }
                }
            }
            row_cursor += clen;
        }
    }

    for (c_idx, bm_opt) in out_valids.into_iter().enumerate() {
        out.columns[c_idx].set_arrow_validity(bm_opt.filter(|b| !b.all_are_valid()));
    }
    out.raw_len = row_cursor;
    out
}

/// Evaluates all partitions within one materialized bucket `OwnedBatch` and drops it on exit.
/// Inline-then-open-addressed grouper for one radix bucket (`O(N)` worst-case across high
/// partition cardinalities while staying allocation-free for tiny buckets).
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

    #[inline]
    pub(super) fn push_i64(&mut self, k_bits: u64, row: u32) {
        if self.index_table.is_empty() {
            if let Some((_, grows)) = self.groups.iter_mut().find(|(gk, _)| *gk == k_bits) {
                grows.push(row);
            } else {
                self.groups.push((k_bits, vec![row]));
                if self.groups.len() >= 16 {
                    self.rebuild(true);
                }
            }
        } else {
            if self.groups.len() * 2 >= self.index_table.len() {
                self.rebuild(true);
            }
            let mut slot = (hash_i64(k_bits as i64, self.seed) as usize) & self.index_mask;
            loop {
                let entry = self.index_table[slot];
                if entry == u32::MAX {
                    let gid = self.groups.len() as u32;
                    self.groups.push((k_bits, vec![row]));
                    self.index_table[slot] = gid;
                    break;
                }
                if self.groups[entry as usize].0 == k_bits {
                    self.groups[entry as usize].1.push(row);
                    break;
                }
                slot = (slot + 1) & self.index_mask;
            }
        }
    }

    #[inline]
    pub(super) fn push_general(
        &mut self,
        batch: &OwnedBatch,
        partition_by: &[usize],
        h: u64,
        row: u32,
    ) {
        if self.index_table.is_empty() {
            for (gh, grows) in &mut self.groups {
                if *gh == h
                    && partition_rows_equal(batch, grows[0] as usize, row as usize, partition_by)
                {
                    grows.push(row);
                    return;
                }
            }
            self.groups.push((h, vec![row]));
            if self.groups.len() >= 16 {
                self.rebuild(false);
            }
        } else {
            if self.groups.len() * 2 >= self.index_table.len() {
                self.rebuild(false);
            }
            let mut slot = (h as usize) & self.index_mask;
            loop {
                let entry = self.index_table[slot];
                if entry == u32::MAX {
                    let gid = self.groups.len() as u32;
                    self.groups.push((h, vec![row]));
                    self.index_table[slot] = gid;
                    break;
                }
                let (gh, grows) = &mut self.groups[entry as usize];
                if *gh == h
                    && partition_rows_equal(batch, grows[0] as usize, row as usize, partition_by)
                {
                    grows.push(row);
                    break;
                }
                slot = (slot + 1) & self.index_mask;
            }
        }
    }

    #[inline]
    pub(super) fn into_groups(self) -> Vec<(u64, Vec<u32>)> {
        self.groups
    }
}

fn eval_materialized_bucket(
    bucket_batch: OwnedBatch,
    spec: &WindowSpec,
    seed: u64,
    cancel: &dyn CancelToken,
    mut pool: Option<&mut ChunkVecPool>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let n = bucket_batch.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let single_i64_part_col = if spec.partition_by.len() == 1
        && bucket_batch.columns[spec.partition_by[0]].is_fast_all_valid()
        && matches!(
            bucket_batch.columns[spec.partition_by[0]].data,
            ColumnData::FlatI64(_)
        ) {
        Some(spec.partition_by[0])
    } else {
        None
    };

    let mut grouper = BucketGroupIndex::new(seed);
    if let Some(p_col) = single_i64_part_col {
        let ColumnData::FlatI64(vals) = &bucket_batch.columns[p_col].data else {
            unreachable!()
        };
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

    let mut bucket_batches = Vec::new();
    let single_group = groups.len() == 1;
    for (_, mut rows) in groups {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let already_sorted =
            sort_subset_rows(&bucket_batch, &mut rows, &spec.order_by, spec.cmp_mode);
        let ord_opt = if single_group && already_sorted {
            None
        } else {
            Some(rows.as_slice())
        };
        let part_batches =
            build_partition_batches_auto(&bucket_batch, ord_opt, spec, pool.as_deref_mut())?;
        bucket_batches.extend(part_batches);
    }
    drop(bucket_batch);
    Ok(bucket_batches)
}

/// Finalizes streaming worker-local [`WindowPartitionCollector`]s across a single outer parallel
/// bucket-evaluation pass, freeing each bucket's staging chunks as soon as it is materialized.
pub(crate) fn eval_window_partitioned(
    collectors: Vec<WindowPartitionCollector>,
    input_guards: Vec<OwnedBudgetGuard>,
    spec: &WindowSpec,
    budget: Option<&Arc<BudgetPool>>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let Some(first) = collectors.first() else {
        return Ok(Vec::new());
    };
    let schema = first.schema.clone();
    let seed = first.seed;

    let mut bucket_totals = [0usize; PARTITION_BUCKETS];
    for col in &collectors {
        for (b, sb) in col.buckets.iter().enumerate() {
            bucket_totals[b] += sb.total_rows;
        }
    }
    let total_rows: usize = bucket_totals.iter().sum();
    if total_rows == 0 {
        return Ok(Vec::new());
    }

    let non_empty_buckets: Vec<usize> = (0..PARTITION_BUCKETS)
        .filter(|&b| bucket_totals[b] > 0)
        .collect();

    // Transpose worker collectors into per-bucket lists (moving Vec headers only, zero data copy).
    let mut per_bucket_raw: Vec<Vec<StagedBucket>> = (0..PARTITION_BUCKETS)
        .map(|_| Vec::with_capacity(collectors.len()))
        .collect();
    for col in collectors {
        for (b, sb) in col.buckets.into_iter().enumerate() {
            if sb.total_rows > 0 {
                per_bucket_raw[b].push(sb);
            }
        }
    }

    // Skew protection: if every row landed in 1 bucket and all rows share one partition key,
    // leverage single-partition parallel block evaluation.
    if non_empty_buckets.len() == 1
        && total_rows >= SINGLE_PART_PAR_MIN_ROWS
        && exec.parallelism() > 1
    {
        let b_only = non_empty_buckets[0];
        let staged = core::mem::take(&mut per_bucket_raw[b_only]);
        drop(per_bucket_raw);
        let out_schema = super::window_output_schema(&schema, spec)?;
        let out_row_w: usize = out_schema
            .iter()
            .map(logical_type_row_width)
            .fold(0usize, usize::saturating_add);
        let _out_guard = if let Some(b) = budget {
            Some(b.try_reserve(total_rows.saturating_mul(out_row_w))?)
        } else {
            None
        };
        let bucket_batch = materialize_bucket_owned(staged, &schema, total_rows, None);
        drop(input_guards);
        let all_same = (1..bucket_batch.len())
            .all(|r| partition_rows_equal(&bucket_batch, 0, r, &spec.partition_by));
        if all_same {
            let already_sorted = spec.order_by.is_empty()
                || is_dense_sorted_parallel(&bucket_batch, &spec.order_by, spec.cmp_mode, exec);
            if already_sorted {
                return eval_single_partition_parallel(&bucket_batch, None, spec, exec, cancel);
            }
            let order = sort_dense_indices(&bucket_batch, &spec.order_by, spec.cmp_mode)?;
            return eval_single_partition_parallel(&bucket_batch, Some(&order), spec, exec, cancel);
        }
        let mut all = eval_materialized_bucket(bucket_batch, spec, seed, cancel, None)?;
        for (seq, b) in all.iter_mut().enumerate() {
            b.batch_seq = seq as u64;
        }
        return Ok(all);
    }

    let per_bucket: Vec<SyncLock<Vec<StagedBucket>>> =
        per_bucket_raw.into_iter().map(SyncLock::new).collect();
    let num_active = non_empty_buckets.len();
    // Schedule largest buckets first so heavy buckets finish while output memory is still low
    // and never straggle at the tail of parallel execution; output order stays indexed by `slot`.
    let mut work_order: Vec<usize> = (0..num_active).collect();
    work_order.sort_unstable_by(|&a, &b| {
        bucket_totals[non_empty_buckets[b]].cmp(&bucket_totals[non_empty_buckets[a]])
    });
    let raw_workers = exec.parallelism().min(num_active).max(1);
    let workers = budget.map_or(raw_workers, |b| {
        b.recommended_workers_with_floor(raw_workers, 256 * 1024)
    });
    type BucketOut = Option<Result<Vec<OwnedBatch>, EngineError>>;
    let results: SyncLock<Vec<BucketOut>> = SyncLock::new((0..num_active).map(|_| None).collect());
    let next_idx = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);

    let eval_slot = |slot: usize,
                     pool: &mut ChunkVecPool,
                     chunker: &mut Option<super::super::budget::BudgetChunker<'_>>|
     -> Result<Vec<OwnedBatch>, EngineError> {
        let b_id = non_empty_buckets[slot];
        let staged = per_bucket[b_id].with(core::mem::take);
        let bucket_batch =
            materialize_bucket_owned(staged, &schema, bucket_totals[b_id], Some(pool));
        let batches = eval_materialized_bucket(bucket_batch, spec, seed, cancel, Some(pool))?;
        if let Some(ch) = chunker.as_mut() {
            let out_bytes: usize = batches
                .iter()
                .map(estimate_batch_untracked_bytes)
                .fold(0usize, usize::saturating_add);
            ch.track_add(out_bytes)?;
        }
        Ok(batches)
    };

    if workers <= 1 {
        let mut pool = ChunkVecPool::default();
        let mut out_chunker = budget.map(|b| b.chunker());
        let mut all = Vec::new();
        for slot in 0..num_active {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            all.extend(eval_slot(slot, &mut pool, &mut out_chunker)?);
        }
        drop(per_bucket);
        drop(input_guards);
        drop(out_chunker);
        for (seq, b) in all.iter_mut().enumerate() {
            b.batch_seq = seq as u64;
        }
        return Ok(all);
    }

    let worker_guards: SyncLock<Vec<OwnedBudgetGuard>> = SyncLock::new(Vec::with_capacity(workers));
    exec.run_parallel(workers, &|_wid, _active| {
        let mut pool = ChunkVecPool::default();
        let mut out_chunker = budget.map(|b| b.chunker());
        loop {
            if cancel.is_cancelled() || aborted.load(AtomicOrdering::Relaxed) {
                break;
            }
            let work_i = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
            if work_i >= num_active {
                break;
            }
            let slot = work_order[work_i];
            let res = eval_slot(slot, &mut pool, &mut out_chunker);
            if res.is_err() {
                aborted.store(true, AtomicOrdering::Relaxed);
            }
            results.with(|out| {
                out[slot] = Some(res);
            });
        }
        if let (Some(b), Some(ch)) = (budget, out_chunker) {
            let raw = ch.into_raw();
            if raw > 0 {
                worker_guards.with(|gs| gs.push(OwnedBudgetGuard::from_raw(Arc::clone(b), raw)));
            }
        }
    });

    drop(per_bucket);
    drop(input_guards);
    if cancel.is_cancelled() {
        drop(worker_guards);
        return Err(EngineError::Cancelled);
    }

    let mut all = Vec::with_capacity(total_rows.div_ceil(BATCH_SIZE));
    for res in results.into_inner().into_iter().flatten() {
        all.extend(res?);
    }
    drop(worker_guards);
    for (seq, b) in all.iter_mut().enumerate() {
        b.batch_seq = seq as u64;
    }
    Ok(all)
}
